"""Append-only RESULTS.md writer. Numbers are pulled from a saved results JSON, never typed by hand."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def _get(d: Any, path: str) -> Any:
    for k in path.split("."):
        d = d[k]
    return d


def fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    return str(v)


def append_entry(
    title: str,
    setup: str,
    data_slice: str,
    results_file: str,
    keys: list[str],
    decision: str,
    results_md: Path | None = None,
    date: str | None = None,
) -> str:
    """Append one dated entry; ``keys`` are dotted paths into the JSON results file."""
    data = json.loads((ROOT / results_file).read_text())
    lines = [f"- `{k}` = {fmt(_get(data, k))}" for k in keys]
    entry = (
        f"\n## {date or dt.date.today().isoformat()} — {title}\n\n"
        f"**Setup.** {setup}\n\n**Data slice.** {data_slice}\n\n"
        f"**Numbers** (from `{results_file}`):\n" + "\n".join(lines) + f"\n\n**Decision.** {decision}\n"
    )
    p = results_md or ROOT / "RESULTS.md"
    with p.open("a") as f:
        f.write(entry)
    return entry
