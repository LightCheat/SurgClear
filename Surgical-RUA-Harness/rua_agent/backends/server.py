"""Run a private llama.cpp inference process, pinned to loopback and local files."""

import os
import subprocess
import sysconfig
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from ..download_qwen import FILES

ROOT = Path(__file__).resolve().parents[2]
URL = "http://127.0.0.1:18171/v1"


def command():
    source = ROOT / ".runtime"
    server = source / "build/cuda/bin/llama-server"
    files = [source / "models" / name for name in FILES]
    if not server.is_file() or not all(p.is_file() for p in files):
        raise FileNotFoundError("未安装本地推理环境，请参阅 PHASE11.md")
    return [
        str(server),
        "-m",
        str(files[0]),
        "--mmproj",
        str(files[1]),
        "--host",
        "127.0.0.1",
        "--port",
        "18171",
        "--alias",
        "qwen3-vl-8b",
        "-ngl",
        "99",
        "-np",
        "4",
        "-c",
        "49152",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--jinja",
        "--no-webui",
        "-t",
        "4",
        "--no-warmup",
    ]


def environment():
    env = dict(os.environ)
    env.pop("OPENAI_API_KEY", None)
    env["LD_LIBRARY_PATH"] = (
        str(Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13/lib")
        + ":"
        + env.get("LD_LIBRARY_PATH", "")
    )
    return env


@contextmanager
def managed(enabled):
    if not enabled:
        yield
        return
    path = ROOT / "outputs/zero_shot/llama-server.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as log:
        proc = subprocess.Popen(command(), env=environment(), stdout=log, stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"本地模型服务启动失败，详见 {path}")
                try:
                    r = requests.get(URL + "/models", timeout=1)
                    if r.ok and proc.poll() is None:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("本地模型服务未就绪")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    os.execve(command()[0], command(), environment())
