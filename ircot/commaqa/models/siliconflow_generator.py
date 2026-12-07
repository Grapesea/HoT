"""OpenAI-compatible chat generation through SiliconFlow's hosted API."""

import json
import os
import time
from pathlib import Path

import requests

from commaqa.inference.prompt_reader import fit_prompt_into_given_limit


DEFAULT_API_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_API_KEY_ENV = "SILICONFLOW_API_KEY"
DEFAULT_MODEL = "Qwen/Qwen3-8B"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file(path=None):
    """Load simple KEY=VALUE entries without overriding existing environment variables."""
    path = ENV_FILE if path is None else path
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class SiliconFlowGenerator:
    def __init__(
        self,
        model_name=None,
        api_base=None,
        api_key=None,
        api_key_env=DEFAULT_API_KEY_ENV,
        temperature=0.0,
        max_tokens=None,
        max_length=512,
        top_p=1.0,
        stop=None,
        enable_thinking=None,
        timeout=None,
        max_retries=None,
        retry_backoff_seconds=None,
        model_tokens_limit=30000,
        remove_method="first",
    ):
        load_env_file()
        self.model_name = model_name or os.environ.get("SILICONFLOW_MODEL", DEFAULT_MODEL)
        self.api_base = api_base or os.environ.get("SILICONFLOW_BASE_URL", DEFAULT_API_BASE)
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens if max_tokens is not None else max_length)
        self.top_p = float(top_p)
        self.stop = stop
        self.enable_thinking = (
            _env_bool("IR_SILICONFLOW_ENABLE_THINKING", False) if enable_thinking is None else enable_thinking
        )
        self.timeout = _env_float("IR_SILICONFLOW_TIMEOUT", 180) if timeout is None else float(timeout)
        self.max_retries = (
            _env_int("IR_SILICONFLOW_MAX_RETRIES", 5) if max_retries is None else int(max_retries)
        )
        self.retry_backoff_seconds = (
            _env_float("IR_SILICONFLOW_RETRY_BACKOFF_SECONDS", 2)
            if retry_backoff_seconds is None
            else float(retry_backoff_seconds)
        )
        self.model_tokens_limit = int(os.environ.get("IR_MODEL_TOKENS_LIMIT", model_tokens_limit))
        self.remove_method = remove_method

    @property
    def endpoint(self):
        base = self.api_base.rstrip("/")
        return base if base.endswith("/chat/completions") else base + "/chat/completions"

    def _get_api_key(self):
        api_key = self.api_key or os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing SiliconFlow API key. Set {self.api_key_env}=<your API key> before running IRCoT."
            )
        return api_key

    def _request(self, prompt):
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": False,
        }
        if self.stop:
            payload["stop"] = self.stop
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking

        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": "application/json",
        }

        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exception:
                if attempt == self.max_retries:
                    raise RuntimeError(f"SiliconFlow request failed after {attempt + 1} attempts") from exception
                time.sleep(self.retry_backoff_seconds * (2**attempt))
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"SiliconFlow request failed after {attempt + 1} attempts: "
                        f"HTTP {response.status_code}: {response.text[:500]}"
                    )
                time.sleep(self.retry_backoff_seconds * (2**attempt))
                continue

            if not response.ok:
                raise RuntimeError(f"SiliconFlow API error HTTP {response.status_code}: {response.text[:1000]}")

            try:
                return response.json()
            except json.JSONDecodeError as exception:
                raise RuntimeError("SiliconFlow returned a non-JSON response") from exception

    def generate_text_sequence(self, prompt):
        prompt = prompt.rstrip()
        prompt = fit_prompt_into_given_limit(
            original_prompt=prompt,
            model_length_limit=self.model_tokens_limit,
            estimated_generation_length=self.max_tokens,
            demonstration_delimiter="\n\n\n",
            shuffle=False,
            remove_method=self.remove_method,
            tokenizer_model_name="approximate",
            last_is_test_example=True,
        )

        response = self._request(prompt)
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError(f"SiliconFlow response contained no choices: {str(response)[:1000]}")

        output = []
        for index, choice in enumerate(choices):
            message = choice.get("message") or {}
            text = message.get("content")
            if text is None:
                text = choice.get("text", "")
            output.append((str(text).strip(), float(index)))
        return sorted(output, key=lambda item: item[1])
