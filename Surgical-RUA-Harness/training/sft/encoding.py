"""Native Qwen3-VL template and decision-only loss. Never truncate an image or a call."""

import json

from PIL import Image

from rua_agent.tool_schema import schemas

from .download import BASE

LIMIT = 4096
HEADER = "<|im_start|>assistant\n"
END = "<|im_end|>"
PAD = "<|image_pad|>"


def images(messages):
    return [
        block["image"]
        for m in messages
        if isinstance(m["content"], list)
        for block in m["content"]
        if block["type"] == "image"
    ]


class Encoder:
    def __init__(self, root):
        from transformers import AutoProcessor

        self.root = root
        self.tools = schemas()
        self._patches = {}
        self.processor = AutoProcessor.from_pretrained(str(BASE), local_files_only=True)
        self.tok = self.processor.tokenizer
        self.image_id = self.tok.convert_tokens_to_ids(PAD)

    def render(self, messages, prompt=False):
        return self.processor.apply_chat_template(
            messages, tools=self.tools, tokenize=False, add_generation_prompt=prompt
        )

    def patches(self, path):
        # Use the actual checkpoint's resize, merge and patching rules.
        if path in self._patches:
            return self._patches[path]
        with Image.open(self.root / path) as image:
            grid = self.processor.image_processor(
                images=[image.convert("RGB")], return_tensors="pt"
            )["image_grid_thw"]
        self._patches[path] = int(grid.prod()) // self.processor.image_processor.merge_size**2
        return self._patches[path]

    def layout(self, messages, *, verify=False):
        full = self.render(messages)
        head, boundary, body = full.rpartition(HEADER)
        if not boundary or not body.endswith(END + "\n"):
            raise ValueError("unknown Qwen template boundary")
        answer = messages[-1]
        if verify:
            if head + boundary != self.render(messages[:-1], True):
                raise ValueError("prefix differs from generation prompt")
            raw = body.removesuffix(END + "\n")
            if "tool_calls" in answer:
                if (
                    not raw.startswith("<tool_call>\n")
                    or not raw.endswith("\n</tool_call>")
                    or json.loads(raw.split("\n")[1]) != answer["tool_calls"][0]["function"]
                ):
                    raise ValueError("wrong rendered decision")
            elif raw != answer["content"]:
                raise ValueError("wrong finish decision")
        ids = self.tok.encode(full, add_special_tokens=False)
        suffix = self.tok.encode(body, add_special_tokens=False)
        paths = images(messages)
        if (
            ids[-len(suffix) :] != suffix
            or ids.count(self.image_id) != len(paths)
            or self.image_id in suffix
            or suffix[-2] != self.tok.convert_tokens_to_ids(END)
        ):
            raise ValueError("unsafe label boundary")
        length = len(ids) + sum(self.patches(p) - 1 for p in paths)
        return dict(
            tokens=length, label_start=length - len(suffix), label_end=length - 1, images=len(paths)
        )

    def batch(self, row):
        messages = row["messages"]
        span = self.layout(messages, verify=True)
        if span != row["layout"] or span["tokens"] > LIMIT:
            raise ValueError("invalid token layout")
        rgb = []
        for path in images(messages):
            with Image.open(self.root / path) as f:
                rgb.append(f.convert("RGB"))
        batch = self.processor(
            text=[self.render(messages)], images=rgb or None, return_tensors="pt"
        )
        ids = batch["input_ids"]
        lo, hi = span["label_start"], span["label_end"]
        suffix = self.render(messages).rpartition(HEADER)[2].removesuffix("\n")
        if ids.shape[1] != span["tokens"] or self.tok.decode(ids[0, lo:hi]) != suffix:
            raise ValueError("processor and label boundaries disagree")
        labels = ids.new_full(ids.shape, -100)
        labels[:, lo:hi] = ids[:, lo:hi]
        batch["labels"] = labels
        return batch
