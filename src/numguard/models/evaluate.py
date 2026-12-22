"""Evaluate detectors and judges against human gold labels on one labeling batch (Phases 4–5).

Rows are sampled spans. Weights are 1/π from the two-stage sample (flagged spans were taken with certainty,
unflagged ones sampled), so weighted precision/recall estimate the population of summaries, not the sample.
CIs resample filings. The Dawid–Skene label model is cross-fitted: gold labels of the other folds are
clamped, the fold being scored is not.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from numguard.labels import is_error, merge_rounded
from numguard.models.agreement import cluster_bootstrap, detection, kappa, per_class
from numguard.models.label_model import dawid_skene, majority_binary
from numguard.models.primary import f1_differences

SUPPORTED = ("exact", "within_rounding")
BIN_MAPS: dict[str, Callable[[Any], int | None]] = {
    "aligner": lambda a: int(a not in SUPPORTED),
    "judge_1": lambda a: None if a == "ambiguous" else int(is_error(a)),
    "judge_2": lambda a: None if a == "ambiguous" else int(is_error(a)),
}


def assemble(
    items: pd.DataFrame, human: pd.DataFrame, judges: dict[str, pd.DataFrame], aligner: pd.DataFrame
) -> pd.DataFrame:
    """One row per sampled span.

    items: item_id, rcept_no, run_id, en_start, en_end, pi
    human: item_id, label (latest per item), confidence
    judges: name -> item_id, label (None when missing/invalid)
    aligner: rcept_no, run_id, start, end, status (one engine version)
    """
    keep = ["item_id", "rcept_no", "run_id", "en_start", "en_end", "pi"]
    df = items[[*keep, *(["stratum"] if "stratum" in items else [])]].copy()
    df["w"] = 1.0 / df["pi"].astype(float)
    df = df.merge(
        human[["item_id", "label", "confidence"]].rename(columns={"label": "human"}), on="item_id", how="left"
    )
    df["human_rounded"] = df["human"] == "rounded"
    df["human"] = df["human"].map(lambda x: x if pd.isna(x) else merge_rounded(x))
    for name, j in judges.items():
        df = df.merge(j[["item_id", "label"]].rename(columns={"label": name}), on="item_id", how="left")
    al = aligner.rename(columns={"start": "en_start", "end": "en_end", "status": "aligner"})
    df = df.merge(
        al[["rcept_no", "run_id", "en_start", "en_end", "aligner"]],
        on=["rcept_no", "run_id", "en_start", "en_end"],
        how="left",
    )
    df["gold_err"] = df["human"].map(lambda x: None if pd.isna(x) or x == "ambiguous" else int(is_error(x)))
    for s, f in BIN_MAPS.items():
        if s in df:
            df[f"{s}_err"] = df[s].map(lambda x, f=f: None if pd.isna(x) else f(x))
    return df


def _ds_crossfit(df: pd.DataFrame, sources: list[str], folds: int = 5, seed: int = 0) -> np.ndarray:
    """P(error) per row; each fold is scored with gold clamped only on the other folds."""
    rng = np.random.default_rng(seed)
    filings = df["rcept_no"].unique()
    fold_of = dict(zip(filings, rng.integers(0, folds, len(filings)), strict=True))
    fold = df["rcept_no"].map(fold_of).to_numpy()
    votes = {s: [None if pd.isna(x) else x for x in df[s]] for s in sources}
    init = majority_binary({s: BIN_MAPS[s] for s in sources})
    out = np.full(len(df), np.nan)
    gold_col = df["gold_err"].to_numpy()
    for k in range(folds):
        gold = {
            i: int(gold_col[i])
            for i in range(len(df))
            if fold[i] != k and gold_col[i] is not None and not pd.isna(gold_col[i])
        }
        r = dawid_skene(votes, init=init, gold=gold)
        out[fold == k] = r.posterior[fold == k, 1]
    return out


def _metric(name: str) -> Callable[[pd.DataFrame], float]:
    def f(x: pd.DataFrame) -> float:
        return float(detection(x["gold_err"], x["_p"], x["w"])[name])

    return f


def run_group(run_id: str) -> str:
    """'frontier_a:claude-opus-5-5|P0-v1|0' -> 'frontier_a:claude-opus-5-5|P0-v1' (generator x prompt)."""
    return "|".join(str(run_id).split("|")[:2])


def by_group(df: pd.DataFrame, n_boot: int = 2000) -> dict[str, Any]:
    """Per generator x prompt: weighted gold error rate (filing-cluster CI) and aligner detection.

    Each run was sampled on its own, so each group's 1/π weights estimate that run's population. Small
    groups give wide intervals; ``n_err`` (unweighted gold errors) is reported so readers can see why.
    """
    g = df[df["gold_err"].notna()].copy()
    g["gold_err"] = g["gold_err"].astype(int)
    out: dict[str, Any] = {}
    for name, d in g.groupby(g["run_id"].map(run_group), sort=True):
        rate = lambda x: float((x["gold_err"] * x["w"]).sum() / x["w"].sum())  # noqa: E731
        row: dict[str, Any] = {
            "n_gold": len(d),
            "n_err": int(d["gold_err"].sum()),
            "n_filings": int(d["rcept_no"].nunique()),
            "weighted_error_rate_ci": cluster_bootstrap(d, rate, n_boot=n_boot),
        }
        if "aligner_err" in d and d["aligner_err"].notna().any():
            a = d[d["aligner_err"].notna()]
            row["aligner"] = detection(a["gold_err"], a["aligner_err"].astype(int), a["w"])
        out[str(name)] = row
    return out


def generator_model(run_id: str) -> str:
    """'open_weight:qwen3:14b|P0-v1|0' -> 'qwen3:14b'."""
    return str(run_id).split("|")[0].split(":", 1)[-1]


def evaluate(
    df: pd.DataFrame, n_boot: int = 2000, judge_models: dict[str, str] | None = None
) -> dict[str, Any]:
    """``judge_models`` (judge -> model id) adds each judge's detection on its own model's summaries vs
    the other generators' (self-preference check)."""
    g = df[df["gold_err"].notna()].copy()
    g["gold_err"] = g["gold_err"].astype(int)
    res: dict[str, Any] = {
        "n_items": len(df),
        "n_gold": len(g),
        "n_ambiguous_or_unlabeled": len(df) - len(g),
        "n_filings": int(g["rcept_no"].nunique()),
        "weighted_error_rate": float((g["gold_err"] * g["w"]).sum() / g["w"].sum()),
    }
    res["weighted_error_rate_ci"] = cluster_bootstrap(
        g, lambda d: float((d["gold_err"] * d["w"]).sum() / d["w"].sum()), n_boot=n_boot
    )
    judges = [c for c in ("judge_1", "judge_2") if c in g]
    sources = [s for s in ("aligner", *judges) if s in g]
    if sources:
        g["label_model"] = (_ds_crossfit(g, sources) > 0.5).astype(int) if len(sources) >= 2 else np.nan
    det: dict[str, Any] = {}
    for name in [*(f"{s}_err" for s in sources), "label_model"]:
        if name not in g or g[name].isna().all():
            continue
        d = g[g[name].notna()]
        pred = d[name].astype(int)
        m = detection(d["gold_err"], pred, d["w"])
        for metric in ("precision", "recall"):
            m[f"{metric}_ci"] = cluster_bootstrap(d.assign(_p=pred), _metric(metric), n_boot=n_boot)
        det[name.removesuffix("_err")] = m
    res["detection_weighted"] = det
    agree: dict[str, Any] = {}
    for j in judges:
        both = g[g[j].notna()]
        agree[j] = {
            "kappa_label": kappa(both["human"], both[j]),
            "kappa_error": kappa(both["gold_err"], both[f"{j}_err"]),
            "per_class": per_class(both["human"], both[j]).to_dict("records"),
        }
    if len(judges) == 2:
        both = g[g[judges[0]].notna() & g[judges[1]].notna()]
        agree["judge_1_vs_judge_2"] = {"kappa_label": kappa(both[judges[0]], both[judges[1]])}
    res["agreement"] = agree
    own: dict[str, Any] = {}
    for j in judges:
        mid = (judge_models or {}).get(j)
        is_own = g["run_id"].map(generator_model) == mid
        if mid is None or not is_own.any() or is_own.all():
            continue
        own[j] = {"model_id": mid}
        for part, d in (("own_generator", g[is_own]), ("other_generators", g[~is_own])):
            d = d[d[f"{j}_err"].notna()]
            own[j][part] = {
                **detection(d["gold_err"], d[f"{j}_err"].astype(int), d["w"]),
                "kappa_error": kappa(d["gold_err"], d[f"{j}_err"]),
            }
    if "label_model" in g and g["label_model"].notna().all():
        res["label_model_f1_minus"] = f1_differences(
            g, "label_model", [f"{s}_err" for s in sources], n_boot=n_boot
        )
    if own:
        res["judge_self_preference"] = own
    if df["run_id"].map(run_group).nunique() > 1:
        res["by_run"] = by_group(df, n_boot=n_boot)
    return res


def relabel_summary(items: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame) -> dict[str, Any]:
    """Compare a relabel pass with the first pass on the same spans (one labeler, ≥3 days apart).

    items: item_id, relabel_stratum, relabel_pi (π of being picked for the relabel from its stratum)
    first / second: item_id, label (latest per item)
    The second pass ran with the labeling-pace guard, so a first-pass "correct" that the second pass calls an
    error is a candidate missed error (to be adjudicated, not assumed). ``missed_est`` scales the flips in
    each stratum to the stratum's pool with 1/π, with an exact (Clopper–Pearson) 95% CI on the proportion.
    """
    from scipy.stats import beta

    df = items[["item_id", "relabel_stratum", "relabel_pi"]].merge(
        first[["item_id", "label"]].rename(columns={"label": "first"}), on="item_id", how="left"
    )
    df = df.merge(second[["item_id", "label"]].rename(columns={"label": "second"}), on="item_id", how="left")
    df = df[df["first"].notna() & df["second"].notna()].copy()

    n_rounded = {c: int((df[c] == "rounded").sum()) for c in ("first", "second")}
    for c in ("first", "second"):
        df[c] = df[c].map(merge_rounded)

    def err(x: Any) -> int | None:
        return None if x == "ambiguous" else int(is_error(x))

    df["e1"], df["e2"] = df["first"].map(err), df["second"].map(err)
    res: dict[str, Any] = {
        "n": len(df),
        "n_rounded": n_rounded,
        "label_agreement": int((df["first"] == df["second"]).sum()),
        "kappa_label": kappa(df["first"], df["second"]),
        "kappa_error": kappa(df["e1"], df["e2"]),
        "strata": {},
    }
    for name, d in df.groupby("relabel_stratum", sort=True):
        n = len(d)
        up = int(((d["e1"] == 0) & (d["e2"] == 1)).sum())  # first said correct, second says error
        down = int(((d["e1"] == 1) & (d["e2"] == 0)).sum())
        pool = round(1 / float(d["relabel_pi"].iloc[0]) * n)
        lo = float(beta.ppf(0.025, up, n - up + 1)) if up > 0 else 0.0  # meaningful for "correct" strata only
        hi = float(beta.ppf(0.975, up + 1, n - up)) if up < n else 1.0
        res["strata"][str(name)] = {
            "n": n,
            "pool": pool,
            "label_agreement": int((d["first"] == d["second"]).sum()),
            "correct_to_error": up,
            "error_to_correct": down,
            "missed_rate": {"estimate": up / n if n else float("nan"), "lo": lo, "hi": hi},
            "missed_est": {
                "estimate": up / n * pool if n else float("nan"),
                "lo": lo * pool,
                "hi": hi * pool,
            },
        }
    res["changed"] = df.loc[
        df["first"] != df["second"], ["item_id", "relabel_stratum", "first", "second"]
    ].to_dict("records")
    return res
