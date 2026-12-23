import os
from pathlib import Path

from .base import BackendError, ChatBackend


def api_key():
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    path = Path(__file__).resolve().parents[2] / ".env"
    if not key and path.is_file():
        for line in path.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENAI_API_KEY":
                key = v.strip().strip('"').strip("'")
    if not key:
        raise BackendError("未配置 OPENAI_API_KEY，未发送请求")
    return key


class APIBackend(ChatBackend):
    def __init__(self, model="gpt-5.4"):
        super().__init__(
            "https://api.openai.com/v1", model, dict(max_completion_tokens=512, store=False)
        )
        self.session.headers["Authorization"] = "Bearer " + api_key()
