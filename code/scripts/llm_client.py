"""Calls to the audio LLMs through OpenAI-compatible endpoints (OpenRouter, DashScope)."""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

from config import (API_MAX_TOKENS, API_RETRIES, API_TEMPERATURE, API_TIMEOUT_S,
                    DASHSCOPE_BASE_URL, MODELS, OPENROUTER_BASE_URL)

_ENDPOINTS = {
    "openrouter": (OPENROUTER_BASE_URL, "OPENROUTER_API_KEY"),
    "dashscope": (DASHSCOPE_BASE_URL, "DASHSCOPE_API_KEY"),
}
_clients: dict[str, Any] = {}
_NON_RETRYABLE = ("400", "401", "403", "404", "Unauthorized", "invalid api key",
                  "not found", "permission denied")


def _client(provider: str):
    if provider not in _clients:
        from openai import OpenAI
        base_url, var = _ENDPOINTS[provider]
        key = os.environ.get(var, "")
        if not key:
            raise RuntimeError(f"{var} is not set.")
        _clients[provider] = OpenAI(api_key=key, base_url=base_url, timeout=API_TIMEOUT_S)
    return _clients[provider]


def _with_audio(messages: list[dict], audio_path: Path, provider: str) -> list[dict]:
    """Attach the audio file to the user message as an input_audio part."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n".join(m["content"] for m in messages if m["role"] == "user")
    fmt = audio_path.suffix.lstrip(".").lower() or "wav"
    data = base64.b64encode(audio_path.read_bytes()).decode()
    if provider == "dashscope":
        data = f"data:audio/{fmt};base64,{data}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": user},
                                         {"type": "input_audio",
                                          "input_audio": {"data": data, "format": fmt}}]}]


def _complete(provider: str, model_id: str, messages: list[dict]) -> str:
    kwargs: dict[str, Any] = dict(model=model_id, messages=messages,
                                  temperature=API_TEMPERATURE, max_tokens=API_MAX_TOKENS)
    audio_model = "audio" in model_id.lower()
    qwen_omni = provider == "dashscope" and "omni" in model_id.lower()
    if audio_model or qwen_omni:
        kwargs["modalities"] = ["text"]
    else:
        kwargs["response_format"] = {"type": "json_object"}
    if provider == "openrouter" and not audio_model:
        kwargs["extra_body"] = {"provider": {"require_parameters": True}}
    client = _client(provider)
    if qwen_omni:  # DashScope Omni models only support streamed output
        stream = client.chat.completions.create(stream=True, stream_options={"include_usage": True},
                                                **kwargs)
        return "".join(ev.choices[0].delta.content or "" for ev in stream if ev.choices)
    return client.chat.completions.create(**kwargs).choices[0].message.content or ""


def model_id(model_key: str) -> str:
    return MODELS[model_key]["id"]


def call_llm(model_key: str, messages: list[dict], audio_path: Path | None = None) -> str:
    spec = MODELS[model_key]
    if audio_path is not None:
        messages = _with_audio(messages, Path(audio_path), spec["provider"])
    last = None
    for attempt in range(API_RETRIES):
        try:
            return _complete(spec["provider"], spec["id"], messages)
        except Exception as err:  # noqa: BLE001
            if any(m in str(err) for m in _NON_RETRYABLE):
                raise
            last = err
            time.sleep(2 ** attempt)
    raise RuntimeError(f"call failed after {API_RETRIES} attempts: {last}")
