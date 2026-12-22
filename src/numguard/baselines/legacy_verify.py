"""Adapter for the existing Seoul Tape verifier (kmarket/pipeline/verify.py), loaded read-only by path.

The legacy checker works at filing level and returns a list of suspicious strings such as
"amount ₩1.15bn" or "percent 80.1%". It is used as a baseline detector; nothing is copied or modified.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any

DEFAULT = Path(os.environ.get("KMARKET_DIR", Path.home() / "dev" / "kmarket")) / "pipeline" / "verify.py"
_mod: ModuleType | None = None


def available(path: Path = DEFAULT) -> bool:
    return path.exists()


def _load(path: Path = DEFAULT) -> ModuleType:
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("kmarket_verify_legacy", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _mod = m
    return _mod


def legacy_check(headline: str, summary: str, full: list[str], ko_text: str, title: str = "") -> list[str]:
    """Run the legacy ``check`` (numbers/dates/stance) on one summary. Returns the 'bad' list."""
    m = _load()
    tr: dict[str, Any] = {"headline": headline, "summary": summary, "full": full}
    out: list[str] = m.check(tr, ko_text, title)
    return out
