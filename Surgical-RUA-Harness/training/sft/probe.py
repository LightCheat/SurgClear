"""One disposable QLoRA update on one validated training sample. No training loop."""

import sys
import time

from trajectory_collection.trajectory_schema import dump, load, rows

from .audit import DATA, OUT
from .data_validator import digest
from .download import BASE, MANIFEST, ROOT, check
from .encoding import Encoder, images

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def sample():
    valid = load(OUT / "validation.json")
    for name in ("train.jsonl", "val.jsonl", "tools.json", "dataset_report.json"):
        if digest(DATA / name) != valid["sha256"][name]:
            raise ValueError("run sft-validate again on the current dataset")
    # The longest real two-frame visual decision exercises both RGB inputs.
    row = max(
        (
            r
            for r in rows(DATA / "train.jsonl")
            if r["layout"]["images"] == 2 and r["origin"] == "visual"
        ),
        key=lambda r: r["layout"]["tokens"],
    )
    if load(DATA / "dataset_report.json")["splits"][str(row["seed"])] != "train":
        raise ValueError("training partition required")
    for p in images(row["messages"]):
        if digest(DATA / p) != (DATA / p).stem:
            raise ValueError("altered RGB")
    return row


def main():
    sys.path.insert(0, str(ROOT / ".runtime/sft"))
    import bitsandbytes as bnb
    import peft
    import torch
    import transformers
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires a CUDA device with BF16")
    torch.manual_seed(42)
    row = sample()
    batch = Encoder(DATA).batch(row)
    print("validated two-frame example", row["id"], row["layout"], flush=True)
    for name, info in MANIFEST["files"].items():
        check(BASE / name, info)
    print("checkpoint verified", flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["model.visual", "lm_head"],
    )
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        quantization_config=quant,
    )
    base.requires_grad_(False)
    base.config.text_config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    modules = [(n, m) for n, m in base.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    if len(modules) != base.config.text_config.num_hidden_layers * 7 or not all(
        "language_model.layers." in n
        and m.weight.quant_state.quant_type == "nf4"
        and m.weight.quant_state.nested
        and m.compute_dtype == torch.bfloat16
        for n, m in modules
    ):
        raise ValueError("unexpected NF4 module scope or dtype")
    cfg = peft.LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGETS,
    )
    model = peft.get_peft_model(base, cfg)
    model.train()
    base.model.visual.eval()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    frozen = [p for p in model.parameters() if not p.requires_grad]
    if (
        len(trainable) != 2 * len(modules)
        or not base.is_gradient_checkpointing
        or not all(".language_model.layers." in n and ".lora_" in n for n in trainable)
        or any(p.device.type != "cuda" for p in model.parameters())
        or any(p.requires_grad for p in base.model.visual.parameters())
    ):
        raise RuntimeError("unexpected placement or trainable parameters")
    initial = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4, weight_decay=0)
    b = batch.to("cuda")
    labels = b.pop("labels")[0]
    selected = torch.where(labels != -100)[0]
    if selected.numel() == 0 or selected.min() < 1:
        raise ValueError("no supervised assistant tokens")
    print("one forward/backward pass", len(modules), "NF4 linears", flush=True)
    # Causal next-token loss, computing LM head logits only at supervised positions.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(**b, use_cache=False, logits_to_keep=selected - 1)
        loss = torch.nn.functional.cross_entropy(out.logits[0].float(), labels[selected])
    loss.backward()
    if any(p.grad is not None for p in frozen) or any(p.grad is None for p in trainable.values()):
        raise RuntimeError("wrong gradient scope")
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(loss) or not grad_norm > 0:
        raise RuntimeError("invalid backward pass")
    optimizer.step()
    torch.cuda.synchronize()
    with torch.no_grad():
        delta = [float((p.cpu() - initial[n]).abs().max()) for n, p in trainable.items()]
        for n, p in trainable.items():
            p.copy_(initial[n])
        if not all(torch.equal(p.cpu(), initial[n]) for n, p in trainable.items()):
            raise RuntimeError("temporary adapter not restored")
    if not all(0 <= d < float("inf") for d in delta) or not max(delta) > 0:
        raise RuntimeError("missing update")
    info = dict(
        model=MANIFEST["repo"],
        revision=MANIFEST["revision"],
        device=torch.cuda.get_device_name(),
        packages=dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
            bitsandbytes=bnb.__version__,
        ),
        sample_id=row["id"],
        train_sha256=digest(DATA / "train.jsonl"),
        seed=row["seed"],
        kind=row["kind"],
        **row["layout"],
        image_grid=b["image_grid_thw"].tolist(),
        batch_size=1,
        steps=1,
        supervised_tokens=selected.numel(),
        loss=loss.item(),
        grad_norm_before_clip=grad_norm.item(),
        gradient_checkpointing=base.is_gradient_checkpointing,
        quantization="NF4 double",
        compute="bf16",
        quantized_linears=len(modules),
        lora_rank=cfg.r,
        lora_alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        lr=optimizer.param_groups[0]["lr"],
        trainable=sum(p.numel() for p in trainable.values()),
        trainable_tensors=len(trainable),
        changed_tensors=sum(d > 0 for d in delta),
        max_abs_update=max(delta),
        vision_and_merger_frozen=True,
        frozen_gradients=0,
        adapter_restored=True,
        saved_adapter=False,
        elapsed_s=time.perf_counter() - started,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
    )
    dump(OUT / "probe.json", info)
    print(info)


if __name__ == "__main__":
    main()
