"""Agreement and detection metrics with filing-level cluster bootstrap CIs (Phases 4–5).

Spans in one summary are not independent (same model call, same filing), so confidence intervals resample
filings (clusters), never spans.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def kappa(a: Iterable[Any], b: Iterable[Any]) -> float:
    """Cohen's kappa over items both raters labeled (None/NaN dropped)."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if pd.notna(x) and pd.notna(y)]
    if len(pairs) < 2:
        return float("nan")
    xa, xb = zip(*pairs, strict=True)
    if len(set(xa) | set(xb)) < 2:
        return float("nan")
    return float(cohen_kappa_score(xa, xb))


def detection(
    gold: Iterable[Any], pred: Iterable[Any], weight: Iterable[Any] | None = None
) -> dict[str, Any]:
    """Precision, recall, F1 for the positive class (1 = error).

    ``weight`` = 1/π for a sample drawn with unequal inclusion probabilities (Horvitz–Thompson style
    weighted counts); unweighted when omitted. tp/fp/fn are weighted sums; ``n`` is the item count.
    """
    g, p = np.asarray(list(gold), dtype=int), np.asarray(list(pred), dtype=int)
    w = np.ones(len(g)) if weight is None else np.asarray(list(weight), dtype=float)
    tp = float(w[(g == 1) & (p == 1)].sum())
    fp = float(w[(g == 0) & (p == 1)].sum())
    fn = float(w[(g == 1) & (p == 0)].sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if (tp + fp) and (tp + fn) else float("nan"))
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "n": len(g)}


def per_class(gold: Iterable[Any], pred: Iterable[Any]) -> pd.DataFrame:
    """Per-class precision/recall/support for multi-class labels (judge vs human)."""
    g, p = pd.Series(list(gold), dtype=object), pd.Series(list(pred), dtype=object)
    rows = []
    for c in sorted(set(g) | set(p), key=str):
        tp = int(((g == c) & (p == c)).sum())
        rows.append(
            {
                "label": c,
                "support": int((g == c).sum()),
                "predicted": int((p == c).sum()),
                "precision": tp / int((p == c).sum()) if (p == c).any() else float("nan"),
                "recall": tp / int((g == c).sum()) if (g == c).any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def cluster_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    cluster: str = "rcept_no",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile CI of ``stat`` resampling whole clusters with replacement."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in df.groupby(cluster, sort=False)}
    keys = list(groups)
    point = float(stat(df))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = stat(pd.concat([groups[keys[i]] for i in pick], ignore_index=True))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"estimate": point, "lo": float("nan"), "hi": float("nan"), "n_clusters": len(keys)}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"estimate": point, "lo": float(lo), "hi": float(hi), "n_clusters": len(keys), "n_boot": len(vals)}
