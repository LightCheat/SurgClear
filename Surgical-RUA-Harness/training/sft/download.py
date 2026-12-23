"""Pin upstream full-precision weights and verify both HF Git blobs and LFS objects."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from rua_agent.download_qwen import fetch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / ".runtime/models/Qwen3-VL-8B-Instruct"
MANIFEST = json.loads((HERE / "base_files.json").read_text())
REPO = MANIFEST["repo"]
HF = f"https://huggingface.co/{REPO}/resolve/{MANIFEST['revision']}/"
MS = f"https://modelscope.cn/models/{REPO}/resolve/master/"


def check(path, info):
    if path.stat().st_size != info["size"]:
        raise ValueError(f"wrong size: {path}")
    if info["sha256"]:
        with path.open("rb") as file:
            valid = hashlib.file_digest(file, "sha256").hexdigest() == info["sha256"]
    else:
        data = path.read_bytes()
        valid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == info["oid"]
    if not valid:
        raise ValueError(f"checksum mismatch: {path}")


def small(name):
    path = BASE / name
    info = MANIFEST["files"][name]
    if path.exists():
        check(path, info)
        return
    tmp = path.with_name(name + ".partial")
    for source in (HF, MS) * 3:
        try:
            resp = requests.get(source + name, timeout=(15, 60))
            resp.raise_for_status()
            tmp.write_bytes(resp.content)
            check(tmp, info)
            tmp.replace(path)
            print(name, "verified", flush=True)
            return
        except (requests.RequestException, ValueError) as err:
            print(name, type(err).__name__, flush=True)
            time.sleep(1)
    raise OSError(f"unable to fetch {name}")


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    files = MANIFEST["files"]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(small, [n for n in files if not n.endswith(".safetensors")]))
    for name, info in files.items():
        if name.endswith(".safetensors"):
            fetch(name, info["size"], info["sha256"], root=BASE, sources=(MS, HF), workers=10)
    print(REPO, MANIFEST["revision"], "verified")


if __name__ == "__main__":
    main()
