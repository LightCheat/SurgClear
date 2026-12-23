"""Read-only progress from disk, no Torch or CUDA dependency."""

import json
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs/offline/v0_02"


def main():
    s = json.loads((OUT / "status.json").read_text())
    print(s["state"], "PID", s["pid"], "更新时间距今", round(time.time() - s["time"]), "秒")
    if "model" not in s:
        print(s.get("error", ""))
        return
    print(
        s["model"],
        s["job"],
        s["split"],
        s.get("i"),
        "/",
        s["n"],
        "总计",
        s.get("done"),
        "/",
        s["total"],
    )
    if s.get("error"):
        print(s["error"])
    for p in sorted(OUT.glob("*/generate_validation.jsonl"), key=lambda x: x.stat().st_mtime):
        row = [
            json.loads(line)
            for line in p.read_text().splitlines(keepends=True)
            if line.endswith("\n")
        ]
        if row:
            print(
                p.parent.name,
                "验证集生成",
                len(row),
                "条，平均",
                round(sum(x["seconds"] for x in row) / len(row), 2),
                "秒/条",
            )


if __name__ == "__main__":
    main()
