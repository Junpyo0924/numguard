"""Mechanical checks on evidence-based reference labels (scripts/adjudicate.py).

Deliberately independent of the engine under test: a small parser for the English span only, plus string
search in the source. A label whose quote is not in the source, or whose arithmetic contradicts the label, is
sent to manual review instead of being used.
"""

from __future__ import annotations

import math
import re
from typing import Any

SUFFIX = {
    "tn": 1e12, "trillion": 1e12, "bn": 1e9, "billion": 1e9, "m": 1e6, "mn": 1e6, "million": 1e6,
    "k": 1e3, "thousand": 1e3,
}  # fmt: skip
NUM = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(trillion|billion|million|thousand|tn|bn|mn|m|k)?\b", re.I
)
AMOUNT = re.compile(
    r"₩|KRW|won|USD|US\$|\$|EUR|€|%|shares?\b|\b(?:tn|bn|m|trillion|billion|million)\b|\d(?:tn|bn|m)\b", re.I
)


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def english_value(span: str) -> tuple[float, float] | None:
    """(value, half a unit of the last digit shown) for an amount, count or percentage; None for dates etc."""
    if not AMOUNT.search(span):
        return None
    m = NUM.search(span)
    if not m:
        return None
    scale = SUFFIX.get((m.group(3) or "").lower(), 1.0)
    dec = len(m.group(2) or "")
    v = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
    return v * scale, 0.5 * 10**-dec * scale


def problems(span: str, rec: dict[str, Any], source: str) -> list[str]:
    """Reasons this label cannot be used without a manual look (empty list = passes)."""
    out: list[str] = []
    label, quote = rec.get("label"), rec.get("quote")
    src = squash(source)
    if label in ("unsupported", "ambiguous"):
        return ["ambiguous"] if label == "ambiguous" else []
    if not quote or squash(str(quote)) not in src:
        out.append("quote not in source")
    unit = rec.get("unit_quote")
    if unit and squash(str(unit)) not in src:
        out.append("unit not in source")
    en = english_value(span)
    sv = rec.get("source_value")
    if en is None:
        return out
    if not isinstance(sv, (int, float)) or not math.isfinite(sv):
        return [*out, "no source value"]
    v, tol = en
    s = abs(float(sv))
    agrees = abs(v - s) <= tol * (1 + 1e-6) + 1e-9
    if label == "correct" and not agrees:
        out.append("labeled correct but values differ")
    if label == "value_error" and agrees:
        out.append("labeled value_error but values agree")
    if label == "scale_error":
        ratio = v / s if s else math.inf
        k = round(math.log10(ratio)) if 0 < ratio < math.inf else 0
        if k == 0 or abs(v / 10**k - s) > tol / 10**k * (1 + 1e-6) + 1e-9:
            out.append("labeled scale_error but not a power of ten")
    return out
