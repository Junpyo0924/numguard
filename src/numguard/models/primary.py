"""Pre-registered primary analyses on a probability sample of labeled spans (docs/analysis_plan.md).

All statistics are functions of weighted sums per filing, so one filing-cluster bootstrap (multinomial
counts over filings) serves every estimate, and differences between runs or detectors use the same
resamples. With few gold errors a percentile interval can collapse to a point, so unweighted counts with
exact binomial intervals are always reported next to it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta

from numguard.labels import axis

NAN = float("nan")
AXES = ("numerical", "semantic", "unsupported")
Getter = Callable[[str], np.ndarray]


def exact_ci(x: int, n: int, alpha: float = 0.05) -> dict[str, float]:
    """Clopper–Pearson interval for x events in n (ignores clustering, so it can be too narrow)."""
    if n == 0:
        return {"x": 0, "n": 0, "estimate": NAN, "lo": NAN, "hi": NAN}
    lo = float(beta.ppf(alpha / 2, x, n - x + 1)) if x else 0.0
    hi = float(beta.ppf(1 - alpha / 2, x + 1, n - x)) if x < n else 1.0
    return {"x": x, "n": n, "estimate": x / n, "lo": lo, "hi": hi}


class ClusterBoot:
    """Filing-cluster bootstrap over column sums of ``df``."""

    def __init__(self, df: pd.DataFrame, cols: list[str], n_boot: int = 2000, seed: int = 0):
        sums = df.groupby("rcept_no", sort=True)[cols].sum().to_numpy(float)
        c = len(sums)
        counts = np.random.default_rng(seed).multinomial(c, np.full(c, 1 / c), size=n_boot)
        self.ix = {k: i for i, k in enumerate(cols)}
        self.point = sums.sum(0, keepdims=True)
        self.reps = counts @ sums

    def ci(self, f: Callable[[Getter], np.ndarray]) -> dict[str, float]:
        """``f`` gets a column getter and returns the statistic (vectorised over replicates)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            p = float(f(lambda k: self.point[:, self.ix[k]])[0])
            r = f(lambda k: self.reps[:, self.ix[k]])
        r = r[np.isfinite(r)]
        if not len(r):
            return {"estimate": p, "lo": NAN, "hi": NAN}
        lo, hi = np.quantile(r, [0.025, 0.975])
        return {"estimate": p, "lo": float(lo), "hi": float(hi)}


def _ratio(num: str, den: str) -> Callable[[Getter], np.ndarray]:
    return lambda s: s(num) / s(den)


def _gold(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["gold_err"].notna()].copy()
    g["e"] = g["gold_err"].astype(int)
    return g


def _exact_by_stratum(d: pd.DataFrame, flagged: pd.Series) -> dict[str, dict[str, float]]:
    return {
        "flagged_exact": exact_ci(int(d.loc[flagged, "e"].sum()), int(flagged.sum())),
        "unflagged_exact": exact_ci(int(d.loc[~flagged, "e"].sum()), int((~flagged).sum())),
    }


def aligner_detection(df: pd.DataFrame, n_boot: int = 2000, trim: float | None = None) -> dict[str, Any]:
    """Precision, recall and miss rate (errors among unflagged spans) of the aligner flag."""
    g = _gold(df[df["aligner_err"].notna()])
    w = g["w"].clip(upper=float(g["w"].quantile(trim))) if trim else g["w"]
    a = g["aligner_err"].astype(int)
    g["tp"], g["flag"] = w * a * g["e"], w * a
    g["fn"], g["noflag"] = w * (1 - a) * g["e"], w * (1 - a)
    b = ClusterBoot(g, ["tp", "flag", "fn", "noflag"], n_boot)
    exact = _exact_by_stratum(g, a == 1)
    return {
        "precision": b.ci(_ratio("tp", "flag")),
        "recall": b.ci(lambda s: s("tp") / (s("tp") + s("fn"))),
        "miss_rate": b.ci(_ratio("fn", "noflag")),
        **exact,
        "sample_recall": exact_ci(int(exact["flagged_exact"]["x"]), int(g["e"].sum())),
    }


def error_rates(df: pd.DataFrame, n_summaries: dict[str, int], n_boot: int = 2000) -> dict[str, Any]:
    """Per run (generator x prompt): weighted span error rate, by axis, and errors per summary."""
    out: dict[str, Any] = {}
    for run, part in _gold(df).groupby("run_id", sort=True):
        d = part.copy()
        d["we"] = d["w"] * d["e"]
        axes = d["human"].map(axis)
        for ax in AXES:
            d[f"we_{ax}"] = d["w"] * (axes == ax)
        b = ClusterBoot(d, ["w", "we", *(f"we_{ax}" for ax in AXES)], n_boot)
        rate = b.ci(_ratio("we", "w"))
        spans_per_summary = float(d["w"].sum()) / n_summaries[str(run)]
        out["|".join(str(run).split("|")[:2])] = {
            "n_gold": len(d),
            "n_err": int(d["e"].sum()),
            "few_errors": bool(d["e"].sum() < 10),  # plan: no ranking claimed below 10 gold errors
            "error_rate": rate,
            "error_rate_by_axis": {ax: b.ci(_ratio(f"we_{ax}", "w")) for ax in AXES},
            "errors_per_summary": {k: v * spans_per_summary for k, v in rate.items()},
            **_exact_by_stratum(d, d["stratum"] == "flagged"),
        }
    return out


def prompt_differences(df: pd.DataFrame, base: str = "P0", n_boot: int = 2000) -> dict[str, Any]:
    """Weighted span error rate of each prompt minus ``base``, per generator."""
    g = _gold(df)
    parts = g["run_id"].str.split("|")
    g["gen"], g["prompt"] = parts.str[0], parts.str[1].str.split("-").str[0]

    def diff(p: str) -> Callable[[Getter], np.ndarray]:
        return lambda s: s(f"e_{p}") / s(f"w_{p}") - s(f"e_{base}") / s(f"w_{base}")

    out: dict[str, Any] = {}
    for gen, part in g.groupby("gen", sort=True):
        d = part.copy()
        prompts = sorted(set(d["prompt"]))
        if base not in prompts or len(prompts) < 2:
            continue
        cols: list[str] = []
        for p in prompts:
            d[f"w_{p}"] = d["w"] * (d["prompt"] == p)
            d[f"e_{p}"] = d[f"w_{p}"] * d["e"]
            cols += [f"w_{p}", f"e_{p}"]
        b = ClusterBoot(d, cols, n_boot)
        out[str(gen)] = {f"{p}-{base}": b.ci(diff(p)) for p in prompts if p != base}
    return out


def f1_differences(df: pd.DataFrame, target: str, others: list[str], n_boot: int = 2000) -> dict[str, Any]:
    """Weighted F1 of detector ``target`` minus each other detector, on the rows where both answered."""

    def f1(s: Getter, d: str) -> np.ndarray:
        r: np.ndarray = 2 * s(f"{d}_tp") / (2 * s(f"{d}_tp") + s(f"{d}_wrong"))
        return r

    out: dict[str, Any] = {}
    for o in others:
        g = _gold(df[df[target].notna() & df[o].notna()])
        for name, c in (("t", target), ("o", o)):
            p = g[c].astype(int)
            g[f"{name}_tp"], g[f"{name}_wrong"] = g["w"] * p * g["e"], g["w"] * (p != g["e"])
        b = ClusterBoot(g, ["t_tp", "t_wrong", "o_tp", "o_wrong"], n_boot)
        out[o.removesuffix("_err")] = b.ci(lambda s: f1(s, "t") - f1(s, "o"))
    return out


def generator_test(df: pd.DataFrame) -> dict[str, Any]:
    """H4: Wald test of equal span error rates across generators (GEE logit, filing clusters, 1/π weights)."""
    import statsmodels.api as sm

    g = _gold(df)
    g["gen"] = g["run_id"].str.split("|").str[0]
    n_err = {str(k): int(v) for k, v in g.groupby("gen")["e"].sum().items()}
    if min(n_err.values()) == 0 or sum(n_err.values()) < 20:
        return {
            "fitted": False,
            "reason": "a generator has no gold error or fewer than 20 in total",
            "n_err": n_err,
        }
    g = g.sort_values("rcept_no").reset_index(drop=True)
    x = sm.add_constant(pd.get_dummies(g["gen"], drop_first=True, dtype=float))
    fit = sm.GEE(
        g["e"],
        x,
        groups=g["rcept_no"],
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Independence(),
        weights=g["w"] / g["w"].mean(),
    ).fit()
    t = fit.wald_test(np.eye(x.shape[1])[1:], scalar=True)
    return {
        "fitted": True,
        "chi2": float(t.statistic),
        "df": x.shape[1] - 1,
        "p": float(t.pvalue),
        "n_err": n_err,
    }


def primary(df: pd.DataFrame, population: dict[str, dict[str, int]], n_boot: int = 2000) -> dict[str, Any]:
    """P1–P3 and H4 of the plan. ``df`` is ``assemble`` output plus the item's ``stratum``."""
    amb = df.assign(gold_err=df["gold_err"].where(df["human"] != "ambiguous", 1))
    res: dict[str, Any] = {
        "aligner": aligner_detection(df, n_boot),
        "aligner_trimmed_p95": aligner_detection(df, n_boot, trim=0.95),
        "aligner_ambiguous_as_error": aligner_detection(amb, n_boot),
        "error_rates": error_rates(df, {r: v["summaries"] for r, v in population.items()}, n_boot),
        "prompt_differences": prompt_differences(df, n_boot=n_boot),
    }
    if df["run_id"].str.split("|").str[0].nunique() > 2:
        res["h4_generators"] = generator_test(df)
    return res


def recall_by_axis(df: pd.DataFrame, detectors: list[str], n_boot: int = 2000) -> dict[str, Any]:
    """Weighted recall of each detector for numerical, semantic and unsupported errors separately."""
    g = _gold(df)
    g = g[g["e"] == 1].copy()
    axes = g["human"].map(axis)
    out: dict[str, Any] = {}
    for ax in AXES:
        d = g[axes == ax].copy()
        out[ax] = {"n_err": len(d)}
        for det in detectors:
            x = d[d[det].notna()].copy()
            if not len(x):
                continue
            x["hit"] = x["w"] * x[det].astype(int)
            out[ax][det.removesuffix("_err")] = {
                **ClusterBoot(x, ["hit", "w"], n_boot).ci(_ratio("hit", "w")),
                "sample": f"{int(x[det].astype(int).sum())}/{len(x)}",
            }
    return out
