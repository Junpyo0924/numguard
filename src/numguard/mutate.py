"""Synthetic numeric errors for mutation testing (Phase 9).

Each mutator takes an English span (surface text + canonical reading) and returns the replacement
surface, or None when the mutation does not apply to that span.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal

from numguard.parse.render import en_house_style
from numguard.parse.types import QType, Span

Mutator = Callable[[Span, str], str | None]
NUMRE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _num_in(surface: str) -> re.Match[str] | None:
    return NUMRE.search(surface)


def _rescale(s: Span, k: int) -> str | None:
    i = s.primary
    if i.qtype != QType.CURRENCY or i.value == 0:
        return None
    nv = i.value * Decimal(10) ** k
    if abs(nv) < 1:
        return None
    exact = not s.meta.get("scale_word")
    return en_house_style(replace(i, value=nv), exact=exact)


def scale_up_1e4(s: Span, surface: str) -> str | None:
    """만/억 confusion upward (e.g. ₩1.59tn → ₩15,900tn written in house style)."""
    return _rescale(s, 4)


def scale_down_1e4(s: Span, surface: str) -> str | None:
    return _rescale(s, -4)


def decimal_shift(s: Span, surface: str) -> str | None:
    """Move the decimal point one place to the right in the written number (1.59 → 15.9, 854 → 8540)."""
    if s.primary.qtype not in (QType.CURRENCY, QType.PERCENT, QType.COUNT, QType.PLAIN):
        return None
    m = _num_in(surface)
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    if "." in raw:
        a, b = raw.split(".")
        new = (a + b[0]).lstrip("0") or "0"
        new = new + ("." + b[1:] if len(b) > 1 else "")
    else:
        new = raw + "0"
    if "," in m.group(0) or ("." not in new and len(new) > 4):
        ip, _, fp = new.partition(".")
        new = f"{int(ip):,}" + ("." + fp if fp else "")
    return surface[: m.start()] + new + surface[m.end() :]


def digit_transposition(s: Span, surface: str) -> str | None:
    """Swap the last two distinct adjacent digits of the written number (8.54 → 8.45)."""
    if s.primary.qtype not in (QType.CURRENCY, QType.PERCENT, QType.COUNT, QType.PLAIN):
        return None
    m = _num_in(surface)
    if not m:
        return None
    t = list(m.group(0))
    pos = [i for i, c in enumerate(t) if c.isdigit()]
    for a, b in reversed(list(itertools.pairwise(pos))):
        if t[a] != t[b]:
            t[a], t[b] = t[b], t[a]
            return surface[: m.start()] + "".join(t) + surface[m.end() :]
    return None


NEG_WORDS = {
    "fell": "rose",
    "falls": "rises",
    "down": "up",
    "declined": "increased",
    "decreased": "increased",
    "dropped": "rose",
    "drops": "rises",
    "lower": "higher",
    "loss of": "profit of",
    "decline": "increase",
    "decrease": "increase",
}


def sign_flip(s: Span, surface: str, context_before: str = "") -> str | None:
    """Flip an explicit sign on the written number (+8.57% ↔ -8.57%, -₩1bn → ₩1bn, 5.99% → -5.99%)."""
    if s.primary.qtype not in (QType.CURRENCY, QType.PERCENT, QType.PP, QType.PLAIN):
        return None
    if s.primary.value == 0:
        return None
    if surface.startswith(("-", "−")):
        return surface[1:]
    if surface.startswith("+"):
        return "-" + surface[1:]
    return "-" + surface


def pct_to_pp(s: Span, surface: str) -> str | None:
    if s.primary.qtype != QType.PERCENT or not surface.rstrip().endswith("%"):
        return None
    return surface.rstrip()[:-1].rstrip() + " percentage points"


def wrong_year(s: Span, surface: str) -> str | None:
    q = s.primary.qtype
    if q not in (QType.DATE, QType.PERIOD, QType.YEAR):
        return None
    m = re.search(r"(19|20)\d{2}", surface)
    if not m:
        return None
    y = int(m.group(0)) - 1
    return surface[: m.start()] + str(y) + surface[m.end() :]


MUTATORS: dict[str, Mutator] = {
    "scale_x1e4": scale_up_1e4,
    "scale_x1e-4": scale_down_1e4,
    "decimal_shift": decimal_shift,
    "digit_transposition": digit_transposition,
    "sign_flip": sign_flip,
    "pct_to_pp": pct_to_pp,
    "wrong_year": wrong_year,
}
