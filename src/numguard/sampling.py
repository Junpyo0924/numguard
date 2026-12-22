"""Two-stage probability samples of spans for human labels (Phase 4).

Stage 1 picks summaries (filing x run) with probability proportional to size, systematically along a list
ordered by filing category (implicit stratification). Stage 2 picks up to ``k`` spans per picked summary.
With size = max(number of spans, k), every span of a run has the same inclusion probability except in
summaries large enough to be taken with certainty. No span has probability zero, which the earlier
run x category quotas did not guarantee (docs/decisions.md, 2026-12-22).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pps_inclusion(size: np.ndarray, n: int) -> np.ndarray:
    """First-order inclusion probabilities for ``n`` draws proportional to size, capped at 1."""
    size = np.asarray(size, dtype=float)
    if (size <= 0).any():
        raise ValueError("sizes must be positive")
    pi = np.ones(len(size))
    if n >= len(size):
        return pi
    certain = np.zeros(len(size), dtype=bool)
    while True:
        rest = ~certain
        pi[rest] = (n - certain.sum()) * size[rest] / size[rest].sum()
        new = rest & (pi >= 1.0)
        if not new.any():
            return pi
        certain |= new
        pi[certain] = 1.0


def systematic(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of a systematic sample with inclusion probabilities ``pi`` (list order = implicit strata)."""
    edges = np.concatenate([[0.0], np.cumsum(pi)])
    edges = np.round(edges, 9)
    ticks = rng.random() + np.arange(int(np.ceil(edges[-1])) + 1)
    hit = np.searchsorted(ticks, edges[1:], "left") > np.searchsorted(ticks, edges[:-1], "left")
    return np.flatnonzero(hit)


def two_stage(spans: pd.DataFrame, n_units: int, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample spans of ONE run and stratum. ``spans`` needs rcept_no and category; returns the picked rows
    with ``pi`` = P(summary picked) x P(span picked | summary)."""
    if spans.empty:
        empty: pd.DataFrame = spans.assign(pi=pd.Series(dtype=float))
        return empty
    units = spans.groupby("rcept_no", sort=True).agg(n=("category", "size"), cat=("category", "first"))
    units["cat"] = units["cat"].fillna("unknown")
    units["r"] = rng.random(len(units))
    units = units.sort_values(["cat", "r"])
    pi_u = pps_inclusion(np.maximum(units["n"].to_numpy(), k), n_units)
    out: list[pd.DataFrame] = []
    for i in systematic(pi_u, rng):
        sp = spans[spans["rcept_no"] == units.index[i]]
        m = min(k, len(sp))
        pick = sp.iloc[np.sort(rng.choice(len(sp), size=m, replace=False))]
        out.append(pick.assign(pi=pi_u[i] * m / len(sp)))
    picked: pd.DataFrame = pd.concat(out)
    return picked
