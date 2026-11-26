"""
llm_client.py — Thin wrappers around the multimodal LLM APIs.

All models are reached through one of two paths:
  • Google AI Studio (`provider: "google"`) — via the google-genai SDK.
    The same `gemini-2.5-flash` model handles both text and audio prompts.
  • OpenAI-compatible chat completions (`provider: "openrouter" | "dashscope"`)
    — via the openai SDK pointed at the right base URL. Audio is attached as
    an `input_audio` content part on the user message (same format works for
    OpenRouter's gpt-4o-audio-preview and DashScope's Qwen3.5-Omni-Flash).

API keys are read from environment only — never hard-coded:
    export GOOGLE_AI_API_KEY=...
    export OPENROUTER_API_KEY=sk-or-...
    export DASHSCOPE_API_KEY=sk-...

All callers use ``call_llm(model_key, messages, audio_path=None)`` which
dispatches based on the model's provider in `config.MODELS`.
"""
from __future__ import annotations
import os
import time
import base64
from pathlib import Path
from typing import Any
from config import (
    MODELS, MODEL_GROUPS,
    OPENROUTER_BASE_URL, DASHSCOPE_BASE_URL, MULEROUTER_BASE_URL,
    API_RETRIES, API_TIMEOUT_S, API_TEMPERATURE, API_MAX_TOKENS,
)


# ── Model-key resolution ──────────────────────────────────────────────────────

def resolve_model_keys(keys: list[str]) -> list[str]:
    """Expand model group aliases (e.g. ``"all"``, ``"multimodal"``) into model keys."""
    out: list[str] = []
    valid = set(MODELS)
    for k in keys:
        if k in MODEL_GROUPS:
            out.extend(MODEL_GROUPS[k])
        elif k in valid:
            out.append(k)
        else:
            raise ValueError(
                f"Unknown model key or group: {k!r}. "
                f"Known: {sorted(valid) + list(MODEL_GROUPS)}"
            )
    # de-duplicate, preserve order
    seen, dedup = set(), []
    for k in out:
        if k not in seen:
            seen.add(k); dedup.append(k)
    return dedup


# ── Lazy clients (built once per provider, cached) ───────────────────────────
# Deferred imports so dry-runs work without the SDKs installed.

_clients: dict[str, Any] = {}

def _openai_compat_client(provider: str):
    """Return a cached OpenAI SDK client pointed at the right base URL."""
    if provider in _clients:
        return _clients[provider]

    from openai import OpenAI
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        base_url = OPENROUTER_BASE_URL
        var = "OPENROUTER_API_KEY"
    elif provider == "dashscope":
        key = os.environ.get("DASHSCOPE_API_KEY", "")
        base_url = DASHSCOPE_BASE_URL
        var = "DASHSCOPE_API_KEY"
    elif provider == "mulerouter":
        key = os.environ.get("MULEROUTER_API_KEY", "")
        base_url = MULEROUTER_BASE_URL
        var = "MULEROUTER_API_KEY"
    else:
        raise ValueError(f"Provider {provider!r} is not OpenAI-compatible.")

    if not key:
        raise RuntimeError(f"{var} not set.")
    _clients[provider] = OpenAI(api_key=key, base_url=base_url, timeout=API_TIMEOUT_S)
    return _clients[provider]


def _google_genai():
    if "google" not in _clients:
        # Accept either GOOGLE_AI_API_KEY (the original name in this codebase)
        # or GOOGLE_API_KEY (what Google's own quick-start docs use).
        key = (os.environ.get("GOOGLE_AI_API_KEY", "")
               or os.environ.get("GOOGLE_API_KEY", ""))
        if not key:
            raise RuntimeError(
                "Neither GOOGLE_AI_API_KEY nor GOOGLE_API_KEY is set."
            )
        try:
            from google import genai
            _clients["google"] = genai.Client(api_key=key)
        except ImportError as e:
            raise ImportError(
                "google-genai SDK required for Gemini. "
                "pip install google-genai"
            ) from e
    return _clients["google"]


# ── Retry helper ─────────────────────────────────────────────────────────────

_NON_RETRYABLE_MARKERS = ("401", "403", "404", "400", "Unauthorized",
                          "invalid api key", "Invalid API key",
                          "not found", "permission denied")

def _is_non_retryable(err: Exception) -> bool:
    msg = str(err)
    return any(m in msg for m in _NON_RETRYABLE_MARKERS)


def _with_retries(fn, *args, **kwargs):
    last_err = None
    for attempt in range(API_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:                          # noqa: BLE001
            if _is_non_retryable(e):
                raise           # auth / bad-request: fail fast, don't waste retries
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM call failed after {API_RETRIES} retries: {last_err}")


# ── Gemini via google-genai (handles text AND audio with one client) ─────────

def _gemini_generate(model_id: str,
                     messages: list[dict[str, str]],
                     audio_path: Path | None) -> str:
    client = _google_genai()
    system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user_text   = "\n".join(m["content"] for m in messages if m["role"] == "user")

    from google.genai import types
    contents: list = []
    if audio_path is not None:
        contents.append(types.Part.from_bytes(
            data=Path(audio_path).read_bytes(), mime_type="audio/wav",
        ))
    contents.append(user_text)

    resp = client.models.generate_content(
        model=model_id,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_text,
            temperature=API_TEMPERATURE,
            max_output_tokens=API_MAX_TOKENS,
            response_mime_type="application/json",
        ),
    )
    return resp.text or ""


# ── OpenAI-compatible call (OpenRouter / DashScope), text or audio ───────────

def _attach_audio_openai(messages: list[dict[str, str]],
                         audio_path: Path,
                         provider: str) -> list[dict[str, Any]]:
    """Rewrite messages so the user message carries text + audio content parts.

    OpenAI gpt-4o-audio wants raw base64 + a separate ``format`` field;
    DashScope Qwen-Omni wants a full ``data:audio/<fmt>;base64,...`` URI in
    the ``data`` field. Both still go inside an ``input_audio`` content part.
    """
    system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user_text   = "\n".join(m["content"] for m in messages if m["role"] == "user")
    fmt = Path(audio_path).suffix.lstrip(".").lower() or "wav"
    audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode()
    if provider == "dashscope":
        audio_part = {"type": "input_audio",
                      "input_audio": {"data": f"data:audio/{fmt};base64,{audio_b64}",
                                      "format": fmt}}
    else:
        audio_part = {"type": "input_audio",
                      "input_audio": {"data": audio_b64, "format": fmt}}
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": [
            {"type": "text", "text": user_text},
            audio_part,
        ]},
    ]


def _consume_stream(stream) -> str:
    """Concatenate text deltas from an OpenAI-compatible streamed completion."""
    chunks: list[str] = []
    for ev in stream:
        if not ev.choices:
            continue
        piece = getattr(ev.choices[0].delta, "content", None)
        if piece:
            chunks.append(piece)
    return "".join(chunks)


def _call_openai_compat(provider: str,
                        model_id: str,
                        messages: list[dict[str, str]],
                        audio_path: Path | None) -> str:
    client = _openai_compat_client(provider)
    if audio_path is not None:
        messages = _attach_audio_openai(messages, audio_path, provider)

    is_audio_variant = "audio" in model_id.lower()
    # Qwen-Omni on DashScope requires stream=True + modalities=["text"] and
    # rejects response_format, regardless of whether audio is attached.
    is_qwen_omni = provider == "dashscope" and "omni" in model_id.lower()

    kwargs: dict[str, Any] = dict(
        model=model_id,
        messages=messages,
        temperature=API_TEMPERATURE,
        max_tokens=API_MAX_TOKENS,
    )
    if is_audio_variant or is_qwen_omni:
        # *-audio* models + Qwen-Omni: explicit text-only output, no response_format.
        kwargs["modalities"] = ["text"]
    else:
        kwargs["response_format"] = {"type": "json_object"}

    # OpenRouter multiplexes a single model across several upstream providers,
    # not all of which honour response_format. require_parameters routes only
    # to providers that accept it — critical for Llama-on-OpenRouter and any
    # text-mode model where some upstreams silently drop the JSON flag.
    if provider == "openrouter" and not is_audio_variant:
        kwargs["extra_body"] = {"provider": {"require_parameters": True}}

    if is_qwen_omni:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        stream = client.chat.completions.create(**kwargs)
        return _consume_stream(stream)

    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


# ── Public dispatcher ────────────────────────────────────────────────────────

def resolved_model(model_key: str, audio: bool) -> tuple[str, str]:
    """Return (provider, concrete_model_id) that WOULD be called, for logging.

    Mirrors the id-resolution in call_llm so every response record can store the
    real model actually queried (e.g. 'openai/gpt-audio-mini'), not just the
    friendly key — critical because the key must not be reported as the model.
    """
    spec = MODELS.get(model_key)
    if spec is None:
        raise ValueError(f"Unknown model_key: {model_key!r}")
    if audio:
        mid = spec.get("audio_id") or spec.get("id")
    else:
        mid = spec.get("text_id") or spec.get("id")
    return spec.get("provider", ""), (mid or "")


def call_llm(model_key: str,
             messages: list[dict[str, str]],
             audio_path: Path | None = None) -> str:
    """Single entry point for any LLM call.

    Raises ValueError if ``audio_path`` is passed for a non-multimodal model.
    """
    spec = MODELS.get(model_key)
    if spec is None:
        raise ValueError(f"Unknown model_key: {model_key!r}")
    if audio_path is not None and not spec.get("multimodal", False):
        raise ValueError(f"Model {model_key!r} does not support audio input.")

    # Resolve the concrete model id. Some providers (notably OpenAI on
    # OpenRouter) require DIFFERENT ids for text vs audio modes — the spec
    # may then carry text_id + audio_id instead of a single id.
    if audio_path is not None:
        model_id = spec.get("audio_id") or spec.get("id")
    else:
        model_id = spec.get("text_id")  or spec.get("id")
    if not model_id:
        raise ValueError(
            f"Model {model_key!r} has no id for "
            f"{'audio' if audio_path else 'text'} mode."
        )

    if spec["provider"] == "google":
        return _with_retries(_gemini_generate, model_id, messages, audio_path)
    if spec["provider"] in ("openrouter", "dashscope", "mulerouter"):
        return _with_retries(_call_openai_compat, spec["provider"],
                             model_id, messages, audio_path)
    raise ValueError(f"Unsupported provider: {spec['provider']!r}")
