"""Thin LiteLLM wrapper. Centralises model/provider plumbing."""
from __future__ import annotations

import json
import os
from typing import Any

import litellm

from .config import settings

def wire_env() -> None:
    """Push current settings into the env vars LiteLLM reads per provider.
    Called at import time AND after the Settings page saves an updated key, so
    a new key takes effect without restarting the process."""
    for env_name, attr in (
        ("OLLAMA_API_KEY", "ollama_api_key"),
        ("OPENAI_API_KEY", "openai_api_key"),
        ("ANTHROPIC_API_KEY", "anthropic_api_key"),
        ("GROQ_API_KEY", "groq_api_key"),
    ):
        v = getattr(settings, attr, None)
        if v:
            os.environ[env_name] = v
        else:
            os.environ.pop(env_name, None)


wire_env()

# Drop unsupported params silently rather than 400 on smaller models.
litellm.drop_params = True


def _provider(model: str) -> str:
    """Return the LiteLLM provider prefix."""
    if "/" in model:
        return model.split("/", 1)[0]
    return "openai"


def _resolve_routing(model: str) -> dict[str, Any]:
    """Resolve the litellm model/api_base/api_key for a model string.

    Ollama *Cloud* (https://ollama.com) authenticates with an `Authorization:
    Bearer <key>` header, but litellm's native `ollama/` provider is built for
    *local* Ollama and never sends it — so the cloud rejects the call with
    "unauthorized". We therefore route Ollama Cloud through its OpenAI-compatible
    endpoint (`/v1` + api_key), which does send the bearer token. Local Ollama
    keeps the native provider (no auth needed).

    Non-Ollama models pass through unchanged; their keys are wired via env above.
    """
    if _provider(model) != "ollama":
        return {"model": model}

    base = (settings.llm_api_base or "").rstrip("/")
    name = model.split("/", 1)[1]

    if "ollama.com" in base and settings.ollama_api_key:
        if not base.endswith("/v1"):
            base += "/v1"
        return {
            "model": f"openai/{name}",          # OpenAI-compatible provider
            "api_base": base,
            "api_key": settings.ollama_api_key,  # -> Authorization: Bearer <key>
        }

    # Local (or unauthenticated) Ollama.
    return {"model": model, "api_base": base or "http://localhost:11434"}


def completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    response_format: dict | None = None,
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
) -> str:
    """Sync completion. Returns the text of the first choice."""
    model = model or settings.llm_model
    kwargs: dict[str, Any] = {
        **_resolve_routing(model),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if response_format is not None:
        kwargs["response_format"] = response_format
    # Reasoning models (e.g. gpt-oss) otherwise spend the whole token budget
    # "thinking" and emit empty/truncated JSON. Unsupported -> dropped by litellm.
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    resp = litellm.completion(**kwargs)
    return resp["choices"][0]["message"]["content"] or ""


def _extract_json(raw: str) -> Any:
    """Parse JSON from a model response, tolerating fences and surrounding prose."""
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("empty LLM response")
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw[:4].lower() == "json":
            raw = raw[4:]
        raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Best-effort: grab the outermost {...} block.
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def completion_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 8192,
) -> Any:
    """Force JSON output, robustly. Reasoning models intermittently return empty
    or truncated JSON, so we give a generous token budget + low reasoning effort,
    tolerate code fences, and retry once with a stricter nudge before giving up."""
    last_err: Exception | None = None
    for attempt in range(2):
        msgs = messages if attempt == 0 else (
            messages + [{"role": "user", "content": "Return ONLY the JSON object — no prose, no markdown, no thinking."}]
        )
        raw = completion(
            msgs,
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
        try:
            return _extract_json(raw)
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
    raise last_err  # type: ignore[misc]
