"""Span alignment and verification.

For each English span, find the Korean span that best supports it. The pair cost combines numeric
error under the Korean span's allowed readings (unit headers, labels, scale words), quantity-type
mismatch, sign mismatch, and context similarity. Matching is solved with the Hungarian algorithm
per English *segment* (headline, summary, each bullet): inside one sentence distinct figures
should come from distinct source cells, while the same source figure is legitimately repeated
across headline, summary and bullets, so a single filing-wide one-to-one matching would be wrong.

Status, per English span:
  exact | within_rounding | scale_mismatch | sign_mismatch | type_mismatch | unsupported
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from numguard.parse.types import Interp, QType, Span, UnitSource


class Status(StrEnum):
    EXACT = "exact"
    WITHIN_ROUNDING = "within_rounding"
    SCALE_MISMATCH = "scale_mismatch"
    SIGN_MISMATCH = "sign_mismatch"
    TYPE_MISMATCH = "type_mismatch"
    UNSUPPORTED = "unsupported"


SUPPORTED = {Status.EXACT, Status.WITHIN_ROUNDING}
VALUE_TYPES = {QType.CURRENCY, QType.PERCENT, QType.PP, QType.RATIO, QType.COUNT, QType.PLAIN}
EPS = Decimal("1e-9")
BIG_COST = 50.0


@dataclass(slots=True)
class PairMatch:
    """Best relation between one EN span and one KO span over all interpretation pairs."""

    relation: Status
    residual: float  # relative numeric error (0 for supported); days for dates
    cost: float
    ko_interp: Interp | None = None
    en_interp: Interp | None = None
    scale_k: int = 0  # power-of-ten offset for scale mismatches


@dataclass(slots=True)
class Alignment:
    en_span_id: str
    status: Status
    residual: float
    best_candidate_id: str | None
    alignment_cost: float
    n_candidates: int  # KO spans that support this EN span within rounding
    scale_conversion_required: bool
    ko_unit_source: str
    ko_in_table: bool
    context_sim: float
    scale_k: int = 0
    extra: dict[str, float] = field(default_factory=dict)


def _compatible(e: QType, k: QType, k_src: UnitSource) -> str:
    """'ok' | 'mismatch' | 'no' for an EN/KO quantity-type pair."""
    if e == k:
        return "ok"
    if k == QType.PLAIN:
        return "ok" if e in VALUE_TYPES | {QType.YEAR, QType.ORDINAL} else "no"
    if e == QType.PLAIN:
        return "ok" if k in VALUE_TYPES | {QType.ORDINAL, QType.YEAR} else "no"
    if {e, k} == {QType.PERCENT, QType.PP}:
        return "mismatch"  # a growth rate (%) is not a difference of rates (percentage points)
    if {e, k} <= {QType.CURRENCY, QType.COUNT, QType.PERCENT, QType.RATIO}:
        return "mismatch"
    if e == QType.ORDINAL and k == QType.COUNT:
        return "ok"
    if e == QType.COUNT and k in (QType.ORDINAL,):
        return "ok"
    return "no"


def _sig(v: Decimal) -> str:
    s = format(abs(v).normalize(), "f").replace(".", "").lstrip("0").rstrip("0")
    return s


def _pair_interps(e: Span, ei: Interp, k: Span, ki: Interp) -> PairMatch | None:
    et, kt = ei.qtype, ki.qtype
    # ---- calendar types
    if et in (QType.DATE, QType.PERIOD, QType.YEAR):
        return _calendar(ei, ki)
    comp = _compatible(et, kt, ki.unit_source)
    if comp == "no":
        return None
    a, b = abs(ei.value), abs(ki.value)
    tol = ei.tol + ki.tol + EPS
    rel = float(abs(a - b) / max(b, EPS)) if b else (0.0 if a == 0 else 1e6)
    prior_pen = (1 - ki.prior) * 0.2
    if (
        et == QType.CURRENCY
        and kt == QType.CURRENCY
        and ei.currency
        and ki.currency
        and ei.currency != ki.currency
    ):
        comp = "mismatch"
    if b == 0 and a != 0:
        # a source zero (or "-" cell) never supports a non-zero figure, whatever the unit tolerance
        return PairMatch(Status.UNSUPPORTED, 1e6, 10.0 + prior_pen, ki, ei)
    if abs(a - b) <= tol:
        en_neg = e.sign < 0 or e.neg_cue
        ko_neg = ki.value < 0 or k.neg_cue
        sign_conflict = (e.sign < 0 and not ko_neg) or (ki.value < 0 and not en_neg)
        if (
            not sign_conflict
            and e.neg_cue
            and not ko_neg
            and ki.value >= 0
            and et in (QType.PERCENT, QType.PP)
            and e.sign > 0
            and a != 0
        ):
            sign_conflict = True
        if a == 0:
            sign_conflict = False
        if comp == "mismatch":
            return PairMatch(Status.TYPE_MISMATCH, 0.0, 2.0 + prior_pen, ki, ei)
        if sign_conflict:
            return PairMatch(Status.SIGN_MISMATCH, 0.0, 1.5 + prior_pen, ki, ei)
        rel_in = float(abs(a - b) / tol) if tol else 0.0
        st = Status.EXACT if a == b else Status.WITHIN_ROUNDING
        return PairMatch(st, 0.0, 0.05 * rel_in + prior_pen, ki, ei)
    # ---- scale mismatch: same significant digits, off by a power of ten
    if a > 0 and b > 0 and comp == "ok":
        lg = math.log10(float(a) / float(b))
        kk = round(lg)
        if kk != 0 and abs(kk) <= 8:
            scaled = b * Decimal(10) ** kk
            if abs(a - scaled) <= ei.tol + ki.tol * Decimal(10) ** kk + EPS:
                sa, sb = _sig(a), _sig(b)
                if len(sb) >= 2 or len(sa) >= 2 or (et == QType.CURRENCY and kt in (QType.CURRENCY,)):
                    return PairMatch(Status.SCALE_MISMATCH, rel, 3.0 + prior_pen, ki, ei, scale_k=kk)
    return PairMatch(Status.UNSUPPORTED, rel, 5.0 + min(rel, 5.0) + prior_pen, ki, ei)


def _calendar(ei: Interp, ki: Interp) -> PairMatch | None:
    et, kt = ei.qtype, ki.qtype
    prior_pen = (1 - ki.prior) * 0.2 + (1 - ei.prior) * 0.1
    ek, kk = ei.key or "", ki.key or ""
    if et == QType.DATE:
        if kt != QType.DATE:
            return None
        if ek == kk:
            return PairMatch(Status.EXACT, 0.0, prior_pen, ki, ei)
        days = abs(float(ei.value - ki.value))
        return PairMatch(Status.UNSUPPORTED, days, 5.0 + min(days / 30, 5.0) + prior_pen, ki, ei)
    if et == QType.PERIOD:
        if kt == QType.PERIOD and ek == kk:
            return PairMatch(Status.EXACT, 0.0, prior_pen, ki, ei)
        if kt == QType.DATE and len(ek) == 7 and kk.startswith(ek):  # "October 2026" ← 2026-10-27
            return PairMatch(Status.WITHIN_ROUNDING, 0.0, 0.1 + prior_pen, ki, ei)
        if ek.endswith("FY") and kt in (QType.YEAR, QType.DATE, QType.PERIOD) and kk[:4] == ek[:4]:
            return PairMatch(Status.WITHIN_ROUNDING, 0.0, 0.2 + prior_pen, ki, ei)
        if kt == QType.PERIOD:
            return PairMatch(Status.UNSUPPORTED, 1.0, 6.0 + prior_pen, ki, ei)
        return None
    if et == QType.YEAR:
        if kt in (QType.YEAR, QType.DATE, QType.PERIOD) and kk[:4] == ek:
            return PairMatch(
                Status.EXACT if kt == QType.YEAR else Status.WITHIN_ROUNDING, 0.0, 0.1 + prior_pen, ki, ei
            )
        if kt == QType.PLAIN and str(int(ki.value)) == ek:
            return PairMatch(Status.EXACT, 0.0, 0.2 + prior_pen, ki, ei)
        if kt in (QType.YEAR,):
            return PairMatch(Status.UNSUPPORTED, abs(float(ei.value - ki.value)), 6.0, ki, ei)
        return None
    return None


RATE_TYPES = {QType.PERCENT, QType.PP}


def pair_match(e: Span, k: Span) -> PairMatch | None:
    best: PairMatch | None = None
    k_has_rate = any(i.qtype in RATE_TYPES for i in k.interps)
    for ei in e.interps:
        for ki in k.interps:
            # a source cell that reads as a rate must be matched as a rate, not as a bare number
            if ei.qtype in RATE_TYPES and k_has_rate and ki.qtype == QType.PLAIN:
                continue
            pm = _pair_interps(e, ei, k, ki)
            if pm is not None and (best is None or pm.cost < best.cost):
                best = pm
    return best


# ---------------------------------------------------------------- context similarity
_TOK = re.compile(r"[A-Za-z]{2,}|\d+")


def window(text: str, s: int, e: int, n_chars: int = 60) -> str:
    return text[max(0, s - n_chars) : s] + " " + text[e : e + n_chars]


def lexical_sim(a: str, b: str) -> float:
    ta = {t.lower() for t in _TOK.findall(a)}
    tb = {t.lower() for t in _TOK.findall(b)}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


ContextSim = Callable[[Sequence[Span], Sequence[Span]], np.ndarray]


def align(
    ko_spans: Sequence[Span],
    en_spans: Sequence[Span],
    ko_text: str = "",
    en_text: str = "",
    context_sim: ContextSim | None = None,
    ctx_weight: float = 0.5,
) -> list[Alignment]:
    """Align every EN span to its best supporting KO span."""
    if not en_spans:
        return []
    nk = len(ko_spans)
    # pairwise matches
    pm: list[list[PairMatch | None]] = [[pair_match(e, k) for k in ko_spans] for e in en_spans]
    if context_sim is not None and nk:
        ctx = np.asarray(context_sim(en_spans, ko_spans), dtype=float)
    elif nk:
        ew = [window(en_text, e.start, e.end) for e in en_spans]
        kw = [window(ko_text, k.start, k.end) for k in ko_spans]
        ctx = np.array([[lexical_sim(a, b) for b in kw] for a in ew], dtype=float)
    else:
        ctx = np.zeros((len(en_spans), 0))
    cost = np.full((len(en_spans), max(nk, 1)), BIG_COST)
    for i in range(len(en_spans)):
        for j in range(nk):
            m = pm[i][j]
            if m is not None:
                cost[i, j] = m.cost + ctx_weight * (1 - ctx[i, j])

    # Hungarian per segment
    assigned: dict[int, int] = {}
    segs: dict[str, list[int]] = {}
    for i, e in enumerate(en_spans):
        segs.setdefault(e.segment, []).append(i)
    for idx in segs.values():
        if nk == 0:
            break
        sub = cost[idx, :]
        rows, cols = linear_sum_assignment(sub)
        for r, c in zip(rows, cols, strict=True):
            assigned[idx[r]] = int(c)

    out: list[Alignment] = []
    for i, e in enumerate(en_spans):
        row = pm[i]
        supports = [j for j in range(nk) if row[j] is not None and row[j].relation in SUPPORTED]  # type: ignore[union-attr]
        j_star = assigned.get(i)
        if j_star is not None and (row[j_star] is None or cost[i, j_star] >= BIG_COST):
            j_star = None
        # status comes from the best relation available; Hungarian decides among equals
        rel_rank = [
            Status.EXACT,
            Status.WITHIN_ROUNDING,
            Status.SIGN_MISMATCH,
            Status.SCALE_MISMATCH,
            Status.TYPE_MISMATCH,
            Status.UNSUPPORTED,
        ]
        best_j: int | None = None
        if supports:
            if j_star is not None and j_star in supports:
                best_j = j_star
            else:
                best_j = min(supports, key=lambda j: cost[i, j])
        else:
            cands = [j for j in range(nk) if row[j] is not None]
            if cands:
                best_j = min(cands, key=lambda j: (rel_rank.index(row[j].relation), cost[i, j]))  # type: ignore[union-attr]
        if best_j is None:
            out.append(
                Alignment(
                    e.span_id, Status.UNSUPPORTED, float("nan"), None, BIG_COST, 0, False, "none", False, 0.0
                )
            )
            continue
        m = row[best_j]
        assert m is not None
        k = ko_spans[best_j]
        ki, ei = m.ko_interp, m.en_interp
        conv = bool(
            ki and ei and ki.scale != ei.scale and ei.qtype in (QType.CURRENCY, QType.COUNT, QType.PLAIN)
        )
        out.append(
            Alignment(
                en_span_id=e.span_id,
                status=m.relation,
                residual=float(m.residual),
                best_candidate_id=k.span_id,
                alignment_cost=float(cost[i, best_j]),
                n_candidates=len(supports),
                scale_conversion_required=conv,
                ko_unit_source=(ki.unit_source.value if ki else "none"),
                ko_in_table=k.in_table,
                context_sim=float(ctx[i, best_j]) if nk else 0.0,
                scale_k=m.scale_k,
            )
        )
    return out
