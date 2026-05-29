"""Persisted settings overrides edited from the UI.

`.env` provides defaults; `.clipforge_settings.json` holds UI-edited overrides
that survive restarts. API keys live encrypted (see secrets_util) so the JSON
file isn't a plaintext dump.

On startup, `load_overrides()` merges any saved values into the live `settings`
object. `save(updates)` mutates `settings`, persists, and re-wires LLM env vars
so a key change takes effect immediately without a restart.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import settings
from .secrets_util import decrypt, encrypt

_STORE_PATH = Path(".clipforge_settings.json")
_log = logging.getLogger(__name__)

# Mapping field -> ("kind", caster). Kind is "secret" for encrypted keys.
SECRET_FIELDS = {"ollama_api_key", "openai_api_key", "anthropic_api_key", "groq_api_key"}

EDITABLE: dict[str, type] = {
    # LLM
    "llm_model": str,
    "llm_api_base": str,
    "ollama_api_key": str,
    "openai_api_key": str,
    "anthropic_api_key": str,
    "groq_api_key": str,
    # Whisper
    "whisper_model": str,
    "whisper_device": str,
    "whisper_compute_type": str,
    # Render
    "vertical": bool,
    "burn_captions": bool,
    "burn_title": bool,
    "compose": bool,
    # Scoring
    "llm_weight": float,
    "audio_weight": float,
    "sensitivity": float,
    "max_clips": int,
}


def _read_raw() -> dict[str, Any]:
    if not _STORE_PATH.exists():
        return {}
    try:
        return json.loads(_STORE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        _log.warning("settings store unreadable (%s); ignoring", e)
        return {}


def _write_raw(data: dict[str, Any]) -> None:
    _STORE_PATH.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _coerce(field: str, value: Any) -> Any:
    t = EDITABLE.get(field)
    if t is None:
        return value
    if t is bool:
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes", "on")
        return bool(value)
    if t in (int, float):
        try:
            return t(value)
        except (TypeError, ValueError):
            return getattr(settings, field, t())
    return str(value) if value is not None else ""


def load_overrides() -> None:
    """Apply persisted overrides to the live `settings` object at startup."""
    data = _read_raw()
    for field, raw in data.items():
        if field not in EDITABLE:
            continue
        value = decrypt(raw) if field in SECRET_FIELDS else raw
        try:
            setattr(settings, field, _coerce(field, value))
        except (AttributeError, ValueError) as e:
            _log.warning("could not apply override %s: %s", field, e)


def save(updates: dict[str, Any]) -> dict[str, Any]:
    """Apply, encrypt-and-persist, re-wire env. Returns the public view."""
    current = _read_raw()
    for field, raw in updates.items():
        if field not in EDITABLE:
            continue
        value = _coerce(field, raw)
        # Empty secret -> leave existing (UI passes "" when the user didn't edit it).
        if field in SECRET_FIELDS and not value:
            continue
        try:
            setattr(settings, field, value)
        except (AttributeError, ValueError) as e:
            _log.warning("could not set %s: %s", field, e)
            continue
        current[field] = encrypt(value) if field in SECRET_FIELDS else value
    _write_raw(current)

    # Re-wire provider env vars so a key change takes effect mid-process.
    from . import llm
    llm.wire_env()

    return public_view()


def public_view() -> dict[str, Any]:
    """Editable settings, with secrets masked."""
    out: dict[str, Any] = {}
    for field in EDITABLE:
        v = getattr(settings, field, None)
        if field in SECRET_FIELDS:
            out[field] = "set" if v else ""
        else:
            out[field] = v
    return out
