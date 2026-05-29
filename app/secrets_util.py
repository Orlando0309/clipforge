"""Fernet-based encryption for API keys at rest.

This is *obfuscation* against casual disk access (so a leaked settings file
doesn't expose keys to anyone glancing at it), not protection against a full
disk compromise — the key file lives next to the encrypted payload by design,
since this is a local single-user dev tool. For a production deployment, swap
this for an OS keyring or a managed secrets service.
"""
from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

_KEY_PATH = Path(".clipforge_secret")
_fernet: Fernet | None = None


def _get_fernet() -> Fernet:
    global _fernet
    if _fernet is not None:
        return _fernet
    if _KEY_PATH.exists():
        key = _KEY_PATH.read_bytes()
    else:
        key = Fernet.generate_key()
        _KEY_PATH.write_bytes(key)
        try:
            os.chmod(_KEY_PATH, 0o600)
        except OSError:
            pass  # Windows or restricted FS — best effort
    _fernet = Fernet(key)
    return _fernet


def encrypt(value: str) -> str:
    if not value:
        return ""
    return _get_fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt(token: str) -> str:
    if not token:
        return ""
    try:
        return _get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return ""
