"""A backend receives only public messages, the fixed tool registry and frame bytes."""

import base64
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests


@dataclass
class Reply:
    message: dict
    usage: dict
    model: str
    stop: str = ""


class BackendError(RuntimeError):
    """Transport failure. Never include request headers, tokens or remote HTML."""


class RUAModelBackend(ABC):
    @abstractmethod
    def generate(self, messages, tools, images) -> Reply:
        pass


def with_images(messages, images):
    result = []
    for msg in messages:
        m = dict(msg)
        key = m.pop("image_ref", None)
        if key is not None:
            encoded = base64.b64encode(images[key]).decode("ascii")
            m["content"] = [
                dict(type="text", text=m["content"]),
                dict(type="image_url", image_url={"url": "data:image/png;base64," + encoded}),
            ]
        result.append(m)
    return result


class ChatBackend(RUAModelBackend):
    def __init__(self, base_url, model, options, timeout=90):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.options = options
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(self, messages, tools, images):
        payload = dict(
            model=self.model,
            messages=with_images(messages, images),
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
            stream=False,
            **self.options,
        )
        try:
            res = self.session.post(
                self.url, json=payload, timeout=(10, self.timeout), allow_redirects=False
            )
            if res.status_code != 200:
                raise BackendError(f"HTTP_{res.status_code}")
            data = res.json()
            choice = data["choices"][0]
            msg = choice["message"]
            # Only persist the externally visible completion and function requests.
            message = {k: msg[k] for k in ("role", "content", "tool_calls", "refusal") if k in msg}
            return Reply(
                message,
                data.get("usage") or {},
                data.get("model", self.model),
                choice.get("finish_reason", ""),
            )
        except requests.RequestException as exc:
            raise BackendError(type(exc).__name__) from None
        except (ValueError, KeyError, TypeError, IndexError):
            raise BackendError("INVALID_RESPONSE") from None


def strict_json(text):
    def reject(x):
        raise ValueError("nonfinite JSON")

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite JSON")
        return number

    def unique(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError("duplicate key")
            d[k] = v
        return d

    return json.loads(text, parse_float=finite, parse_constant=reject, object_pairs_hook=unique)


def parse(reply):
    msg = reply.message
    calls = msg.get("tool_calls") or []
    if reply.stop == "length" or len(calls) > 1:
        raise ValueError("ONE_CALL_REQUIRED")
    if calls:
        f = calls[0]["function"]
        return dict(name=f["name"], arguments=strict_json(f["arguments"]))
    obj = strict_json((msg.get("content") or "").strip())
    if (
        type(obj) is dict
        and obj.get("finish") is True
        and obj.get("status") in ("completed", "unable")
        and isinstance(obj.get("reason"), str)
        and set(obj) == {"finish", "status", "reason"}
    ):
        return obj
    if type(obj) is dict and set(obj) == {"name", "arguments"}:
        return obj
    raise ValueError("INVALID_DECISION")
