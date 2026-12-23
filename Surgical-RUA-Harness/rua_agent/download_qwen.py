"""Download official quantized Qwen3-VL artifacts into the project cache with SHA-256 verification."""

import concurrent.futures
import hashlib
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1] / ".runtime/models"
FILES = {
    "Qwen3VL-8B-Instruct-Q4_K_M.gguf": (
        5027784800,
        "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
    ),
    "mmproj-Qwen3VL-8B-Instruct-F16.gguf": (
        1159029824,
        "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
    ),
}
SOURCES = (
    "https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/master/",
    "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/",
)
BLOCK = 32 * 1024**2


def fetch(name, size, sha, *, root=ROOT, sources=SOURCES, workers=6):
    dest = root / name
    if not dest.exists():
        tmp = root / (name + ".parts")
        tmp.mkdir(exist_ok=True, parents=True)

        def download(start):
            end = min(size, start + BLOCK) - 1
            path = tmp / str(start)
            if path.exists() and path.stat().st_size == end - start + 1:
                return path
            for i in range(8):
                try:
                    with requests.get(
                        sources[i % len(sources)] + name,
                        stream=True,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=(15, 60),
                    ) as response:
                        if (
                            response.status_code != 206
                            or response.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{size}"
                        ):
                            raise ValueError("Range not honored")
                        with path.open("wb") as file:
                            for data in response.iter_content(1024 * 1024):
                                file.write(data)
                    if path.stat().st_size == end - start + 1:
                        return path
                except (ValueError, requests.RequestException):
                    time.sleep(1 + i)
            raise OSError(f"download failed at byte {start}")

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            chunks = list(pool.map(download, range(0, size, BLOCK)))
        partial = dest.with_suffix(".partial")
        with partial.open("wb") as out:
            for chunk in chunks:
                out.write(chunk.read_bytes())
        with partial.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != sha:
                raise ValueError("checksum mismatch")
        partial.replace(dest)
        for chunk in chunks:
            chunk.unlink()
        tmp.rmdir()
    with dest.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != sha:
            raise ValueError("checksum mismatch")
    print(name, "verified", flush=True)


if __name__ == "__main__":
    for key, info in FILES.items():
        fetch(key, *info)
