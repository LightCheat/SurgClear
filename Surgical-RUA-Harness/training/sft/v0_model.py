"""NF4 language layers only. All input and inference data stay on this host."""

import hashlib
import json
import math
import random
from collections import Counter

import bitsandbytes as bnb
import numpy as np
import peft
import torch
import transformers
from PIL import Image
from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from rua_agent.backends.base import Reply, parse, strict_json
from rua_agent.tool_schema import validate
from trajectory_collection.trajectory_schema import dump

from .encoding import images
from .probe import TARGETS
from .v0_data import BASE, DATA


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fingerprint(train):
    h = hashlib.sha256()
    for n, p in train.items():
        h.update(n.encode())
        h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def base_model(cfg):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg["quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg["double_quant"],
        llm_int8_skip_modules=["model.visual", "lm_head"],
    )
    return Qwen3VLForConditionalGeneration.from_pretrained(
        BASE,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=cfg["attention"],
        quantization_config=quant,
    )


def build(cfg, dest):
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 CUDA unavailable")
    seed_all(cfg["seed"])
    base = base_model(cfg)
    base.requires_grad_(False)
    base.config.text_config.use_cache = cfg["use_cache"]
    if cfg["gradient_checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = [(n, m) for n, m in base.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    if len(layers) != base.config.text_config.num_hidden_layers * len(cfg["targets"]) or any(
        "language_model.layers." not in n
        or n.split(".")[-1] not in cfg["targets"]
        or m.weight.quant_state.quant_type != "nf4"
        or not m.weight.quant_state.nested
        or m.compute_dtype != torch.bfloat16
        for n, m in layers
    ):
        raise RuntimeError("quantization scope")
    params = peft.LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias=cfg["bias"],
        task_type="CAUSAL_LM",
        target_modules=TARGETS,
    )
    seed_all(cfg["seed"])
    model = peft.get_peft_model(base, params)
    model.train()
    base.model.visual.eval()
    train = {n: p for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n: p for n, p in model.named_parameters() if not p.requires_grad}
    expected = {
        f"base_model.model.{n}.lora_{side}.default.weight" for n, _ in layers for side in "AB"
    }
    if (
        set(train) != expected
        or any(p.device.type != "cuda" for p in model.parameters())
        or any(p.requires_grad for p in base.model.visual.parameters())
        or not base.is_gradient_checkpointing
    ):
        raise RuntimeError("incorrect trainable parameters")
    tunable, total = model.get_nb_trainable_parameters()
    info = dict(
        total=total,
        trainable=tunable,
        percent=100 * tunable / total,
        rank=params.r,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        peft=peft.__version__,
        bitsandbytes=bnb.__version__,
        quantization=base.config.quantization_config.to_dict(),
        target_regex=TARGETS,
        adapter_initial_sha256=fingerprint(train),
        vision_frozen=True,
        merger_frozen=True,
        base_frozen=True,
        checkpointing=base.is_gradient_checkpointing,
        use_cache=base.config.text_config.use_cache,
        targets=Counter(n.split(".")[-1] for n, _ in layers),
        frozen_dtypes=Counter(str(p.dtype) for p in frozen.values()),
        trainable_dtypes=Counter(str(p.dtype) for p in train.values()),
    )
    if tunable != sum(p.numel() for p in train.values()):
        raise RuntimeError("trainable count")
    dump(dest / "model.json", info)
    inventory = dict(
        injected=[n for n, _ in layers], requires_grad=list(train), frozen=list(frozen)
    )
    dump(dest / "modules.json", inventory)
    print("model", json.dumps(info), flush=True)
    print("modules", json.dumps(inventory), flush=True)
    return model, train, frozen


def loss_sum(model, batch, training):
    # Only the preceding positions predict supervised tokens. Ignore all prefix and image logits.
    b = batch.to("cuda")
    labels = b.pop("labels")[0]
    positions = torch.where(labels != -100)[0]
    if not len(positions) or positions[0] < 1:
        raise ValueError("invalid mask")
    with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**b, use_cache=False, logits_to_keep=positions - 1)
        return torch.nn.functional.cross_entropy(
            out.logits[0].float(), labels[positions], reduction="sum"
        ), len(positions)


def parse_text(text):
    if text.startswith("<tool_call>") and text.endswith("</tool_call>"):
        text = text.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    d = parse(Reply({"content": text}, {}, "local"))
    if not d.get("finish") and validate(d["name"], d["arguments"]):
        raise ValueError("bad schema")
    return d


def compare_action(row, text):
    ref = row["messages"][-1]
    gold = (
        ref["tool_calls"][0]["function"] if ref.get("tool_calls") else strict_json(ref["content"])
    )
    predicted = None
    try:
        predicted = parse_text(text.strip())
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    same = predicted is not None and predicted.get("name", "finish") == gold.get("name", "finish")
    exact = near = False
    if same and "finish" in gold:
        exact = near = predicted["status"] == gold["status"]
    elif same:
        a, b = gold["arguments"], predicted["arguments"]
        exact = a == b

        def close(k, v):
            if k in ("delta_m", "position_m"):
                return math.dist(a[k], v) <= 0.001
            if k == "quaternion_wxyz":
                return min(math.dist(a[k], v), math.dist(a[k], [-x for x in v])) <= 0.01
            if k in ("duration_s", "speed_m_s", "level"):
                return abs(a[k] - v) <= (0.02 if k == "duration_s" else 0.001)
            return a[k] == v

        near = a.keys() == b.keys() and all(close(k, v) for k, v in b.items())
    reason = (
        "格式或参数不合法"
        if predicted is None
        else "工具或结束选择不同"
        if not same
        else "参数或结束状态不同"
        if not near
        else "在数值容差内"
        if not exact
        else "工具与参数或结束状态一致"
    )
    return dict(
        gold=gold,
        text=text,
        parsed=predicted,
        valid=predicted is not None,
        tool_correct=same,
        arguments_exact=exact,
        arguments_close=near,
        assessment=reason,
    )


@torch.inference_mode()
def generate(model, encoder, row, cfg):
    prompt = row["messages"][:-1]
    text = encoder.render(prompt, True)
    rgb = []
    for ref in images(prompt):
        with Image.open(DATA / ref) as im:
            rgb.append(im.convert("RGB"))
    batch = encoder.processor(text=[text], images=rgb or None, return_tensors="pt").to("cuda")
    n = batch["input_ids"].shape[1]
    if n != row["layout"]["label_start"]:
        raise ValueError("prompt boundary")
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seq = model.generate(
            **batch,
            max_new_tokens=cfg["max_new_tokens"],
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=encoder.tok.pad_token_id,
            logits_to_keep=1,
        )
    generated = seq[0, n:]
    result = compare_action(row, encoder.tok.decode(generated, skip_special_tokens=True))
    result.update(
        input_tokens=n,
        generated_tokens=len(generated),
        token_hash=hashlib.sha256(generated.cpu().numpy().tobytes()).hexdigest(),
    )
    return result


def examples(model, encoder, items, indices, cfg):
    return [
        dict(
            id=items[i]["id"],
            kind=items[i]["kind"],
            messages=items[i]["messages"][:-1],
            images=images(items[i]["messages"][:-1]),
            output=generate(model, encoder, items[i], cfg),
        )
        for i in indices
    ]
