"""生成后端：把「模型在哪、怎么调」与 `harness` 的策略逻辑隔离开。

四种后端：
  - ``OpenAICompatBackend``：任意兼容 ``/v1/chat/completions`` 的服务（Debate 原来直连的那个）
  - ``MockBackend``：单测用，按提示词返回预置文本
  - 回放不需要后端：SC / Debate 的存档在插件层直接读（见 ``plugins/``）

真机生成（vLLM 本地加载）留到服务器上做，接口与 ``OpenAICompatBackend`` 相同。
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .. import layout


_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class BackendError(RuntimeError):
    pass


class OpenAICompatBackend:
    """兼容 OpenAI Chat Completions 的最小客户端（带指数退避重试）。"""

    name = "openai_compat"

    def __init__(self, base_url: str, model: str, *, timeout: float = 300.0,
                 retries: int = 6, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.api_key = api_key

    def chat(self, messages: list[dict], *, temperature: float = 0.0, top_p: float = 1.0,
             max_tokens: int = 1024, seed: int | None = None, stop: list[str] | None = None,
             enable_thinking: bool = False) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
        }
        if seed is not None:
            body["seed"] = seed
        if stop:
            body["stop"] = stop
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
        last: Exception | None = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                self.url, data=json.dumps(body).encode("utf-8"), headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    reply = json.load(response)
                break
            except urllib.error.HTTPError as exc:  # 4xx 直接失败，5xx/429 重试
                if exc.code < 500 and exc.code != 429:
                    raise BackendError(exc.read().decode("utf-8", "ignore")) from exc
                last = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = exc
            if attempt == self.retries - 1:
                raise BackendError(f"backend unreachable after {self.retries} tries: {last}") from last
            time.sleep(min(60.0, 5.0 * 2 ** attempt))
        else:  # pragma: no cover - 循环必然 break 或 raise
            raise BackendError("backend returned no response")

        choice = reply["choices"][0]
        message = choice.get("message") or {}
        usage = reply.get("usage") or {}
        return {
            "text": message.get("content") or "",
            # Qwen3 / vLLM 在思考模式下把推理放在独立字段中；普通模型可能没有该字段。
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason", "stop"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "model": reply.get("model", self.model),
            "backend": self.name,
        }


class MockBackend:
    """确定性后端：按顺序返回预置回复，用于单测与管线冒烟。"""

    name = "mock"

    def __init__(self, replies):
        self._replies = list(replies) if not callable(replies) else replies
        self._index = 0
        self.calls: list[dict] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if callable(self._replies):
            text = self._replies(messages, kwargs)
        else:
            if self._index >= len(self._replies):
                raise BackendError("MockBackend exhausted")
            text = self._replies[self._index]
            self._index += 1
        return {
            "text": text,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "latency_ms": 1,
            "model": "mock",
            "backend": self.name,
        }


def build_backend(cfg: dict | None):
    """按配置构造后端；``None`` / ``{"kind": "none"}`` 表示这次不需要真机生成。"""
    if not cfg or cfg.get("kind") in (None, "none"):
        return None
    load_env_defaults()
    cfg = {key: _expand_env(value) for key, value in cfg.items()}
    kind = cfg["kind"]
    if kind == "openai_compat":
        return OpenAICompatBackend(
            cfg["base_url"], cfg["model"],
            timeout=float(cfg.get("timeout", 300)),
            retries=int(cfg.get("retries", 6)),
            api_key=cfg.get("api_key"),
        )
    raise ValueError(f"未知后端类型：{kind}")


def load_env_defaults() -> None:
    """加载仓库内被忽略的 .env 文件，同时保留 shell 环境变量的优先级。"""
    for relative in (".env", "ircot/.env"):
        path = layout.resolve(relative)
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, value = line.partition("=")
            key = key.strip()
            if separator and key:
                os.environ.setdefault(key, value.strip().strip("'\""))


def _expand_env(value):
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if resolved is None:
            raise ValueError(f"模型后端缺少环境变量 {name}；请配置 shell 或 ircot/.env")
        return resolved

    return _ENV_REF.sub(replace, value)
