"""Hypotheses H1–H3, the span risk model and the review-policy table (docs/decisions.md, 2026-12-22)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from numguard.models.primary import ClusterBoot

BASE_FEATURES = [
    "aligner_flag", "log_cost", "context_sim", "scale_conversion_required", "ko_in_table", "log_candidates",
    "log_spans", "is_money", "is_percent", "is_date",
]  # fmt: skip


def design(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from the feature table; everything is known when a summary is written."""
    q = df["qtype"].astype(str)
    return pd.DataFrame(
        {
            "aligner_flag": df["aligner_flag"].astype(float),
            "log_cost": np.log1p(df["alignment_cost"].astype(float)),
            "context_sim": df["context_sim"].astype(float),
            "scale_conversion_required": df["scale_conversion_required"].astype(float),
            "ko_in_table": df["ko_in_table"].astype(float),
            "log_candidates": np.log1p(df["n_candidates"].astype(float)),
            "log_spans": np.log1p(df["n_spans_in_summary"].astype(float)),
            "is_money": q.eq("currency").astype(float),
            "is_percent": q.isin(["percent", "percentage_point"]).astype(float),
            "is_date": q.isin(["date", "period", "year"]).astype(float),
        },
        index=df.index,
    )


def holm(p: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    worst = 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, v * (len(p) - i)))
        out[k] = worst
    return out


def gee(df: pd.DataFrame, x: pd.DataFrame, terms: dict[str, str]) -> dict[str, Any]:
    """Weighted GEE logit of ``e`` on ``x``; odds ratios for the columns in ``terms`` (column -> name)."""
    import statsmodels.api as sm

    o = df["rcept_no"].argsort(kind="stable").to_numpy()
    d, xx = df.iloc[o].reset_index(drop=True), sm.add_constant(x.iloc[o].reset_index(drop=True))
    fit = sm.GEE(
        d["e"].astype(float),
        xx,
        groups=d["rcept_no"],
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Independence(),
        weights=d["w"] / d["w"].mean(),
    ).fit()
    ci = fit.conf_int()
    return {
        name: {
            "odds_ratio": float(np.exp(fit.params[c])),
            "lo": float(np.exp(ci.loc[c, 0])),
            "hi": float(np.exp(ci.loc[c, 1])),
            "p": float(fit.pvalues[c]),
        }
        for c, name in terms.items()
    }


def group_rates(df: pd.DataFrame, flag: pd.Series, n_boot: int = 2000) -> dict[str, Any]:
    """Weighted error rate with and without a property, and the difference (filing bootstrap)."""
    f = flag.astype(float)
    t = pd.DataFrame({"rcept_no": df["rcept_no"], "w1": df["w"] * f, "w0": df["w"] * (1 - f)})
    t["e1"], t["e0"] = t["w1"] * df["e"], t["w0"] * df["e"]
    b = ClusterBoot(t, ["w1", "w0", "e1", "e0"], n_boot)
    return {
        "yes": b.ci(lambda s: s("e1") / s("w1")) | {"n": int(f.sum()), "n_err": int((f * df["e"]).sum())},
        "no": b.ci(lambda s: s("e0") / s("w0"))
        | {"n": int((1 - f).sum()), "n_err": int(((1 - f) * df["e"]).sum())},
        "difference": b.ci(lambda s: s("e1") / s("w1") - s("e0") / s("w0")),
    }


def oof_scores(df: pd.DataFrame, x: pd.DataFrame, model: str, seed: int = 0) -> np.ndarray:
    """Out-of-fold error probabilities, 5 filing-grouped folds."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    y, w, a = df["e"].to_numpy(int), (df["w"] / df["w"].mean()).to_numpy(), x.to_numpy(float)
    out = np.full(len(df), np.nan)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(a, y, groups=df["rcept_no"]):
        if model == "logit":
            sc = StandardScaler().fit(a[tr])
            m = LogisticRegression(alpha=1.0, max_iter=2000).fit(
                sc.transform(a[tr]), y[tr], sample_weight=w[tr]
            )
            out[te] = m.predict_proba(sc.transform(a[te]))[:, 1]
        else:
            h = HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=20, random_state=seed
            ).fit(a[tr], y[tr], sample_weight=w[tr])
            out[te] = h.predict_proba(a[te])[:, 1]
    return out


def alert_share(score: np.ndarray, w: np.ndarray, budget: float) -> np.ndarray:
    """Share of each span that is alerted when the highest scores are taken until ``budget`` of the weight is
    used. Tied scores get the same share, i.e. the expectation under random order within the tie."""
    out = np.zeros(len(score))
    left = budget * w.sum()
    for s in np.unique(score)[::-1]:
        tie = score == s
        tot = w[tie].sum()
        share = min(1.0, left / tot)
        out[tie] = share
        left -= share * tot
        if left <= 1e-12:
            break
    return out


def recall_at(
    df: pd.DataFrame, scores: dict[str, np.ndarray], budgets: dict[str, float], base: str, n_boot: int = 2000
) -> dict[str, Any]:
    """Weighted recall of each score at each budget and its difference to ``base``.
    Thresholds are set on the whole sample, so the intervals do not include threshold uncertainty."""
    w, e = df["w"].to_numpy(float), df["e"].to_numpy(float)
    res: dict[str, Any] = {}
    for bn, bud in budgets.items():
        t = pd.DataFrame({"rcept_no": df["rcept_no"].to_numpy(), "err": w * e})
        for k, s in scores.items():
            t[k] = w * e * alert_share(s, w, bud)
        b = ClusterBoot(t, ["err", *scores], n_boot)
        res[bn] = {"budget": bud}
        for k in scores:
            res[bn][k] = b.ci(lambda s, k=k: s(k) / s("err"))  # type: ignore[misc]
            if k != base:
                res[bn][f"{k} minus {base}"] = b.ci(lambda s, k=k: (s(k) - s(base)) / s("err"))  # type: ignore[misc]
    return res


def policy_table(
    df: pd.DataFrame, policies: dict[str, pd.Series], n_summaries: int, n_boot: int = 2000
) -> dict[str, Any]:
    """Per 100 summaries: alerts, errors caught, errors left; share of alerts that are errors."""
    scale = 100 / n_summaries
    out: dict[str, Any] = {}
    for k, a in policies.items():
        f = a.astype(float)
        t = pd.DataFrame({"rcept_no": df["rcept_no"], "a": df["w"] * f, "err": df["w"] * df["e"]})
        t["hit"] = t["err"] * f
        b = ClusterBoot(t, ["a", "err", "hit"], n_boot)
        out[k] = {
            "alerts": b.ci(lambda s: s("a") * scale),
            "errors_caught": b.ci(lambda s: s("hit") * scale),
            "errors_left": b.ci(lambda s: (s("err") - s("hit")) * scale),
            "alerts_right": b.ci(lambda s: s("hit") / s("a")),
            "recall": b.ci(lambda s: s("hit") / s("err")),
        }
    return out
