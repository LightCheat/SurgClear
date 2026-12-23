from urllib.parse import urlparse

from .base import ChatBackend


class LocalBackend(ChatBackend):
    def __init__(self, model="qwen3-vl-8b", url="http://127.0.0.1:18171/v1", slot=None):
        endpoint = urlparse(url)
        if (
            endpoint.scheme not in ("http", "https")
            or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
            or endpoint.username
        ):
            raise ValueError("本地模型端点须使用回环地址")
        settings = dict(temperature=0, max_tokens=220, cache_prompt=True)
        if slot is not None:
            settings["id_slot"] = slot
        super().__init__(url, model, settings)
