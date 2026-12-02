"""Shared encrypted credential storage for Web provider settings."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet

STORE_LOCK = threading.RLock()


def atomic_json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def provider_fernet(key_path: Path) -> Fernet:
    configured = os.getenv("AUTO_EVAL_CREDENTIAL_KEY", "").strip()
    if configured:
        try:
            return Fernet(configured.encode("ascii"))
        except ValueError:
            derived = base64.urlsafe_b64encode(hashlib.sha256(configured.encode("utf-8")).digest())
            return Fernet(derived)

    with STORE_LOCK:
        if key_path.is_file():
            return Fernet(key_path.read_bytes().strip())
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key = Fernet.generate_key()
        fd, temp_name = tempfile.mkstemp(prefix=f".{key_path.name}.", dir=key_path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(key)
            # Publish only a complete key, without overwriting another worker's.
            try:
                os.link(temp_name, key_path)
            except FileExistsError:
                return Fernet(key_path.read_bytes().strip())
        finally:
            Path(temp_name).unlink(missing_ok=True)
        return Fernet(key)
