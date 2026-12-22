"""H1–H3, risk model and review-policy table on the reference labels (docs/decisions.md, 2026-12-22).

python scripts/analyze_errors.py   → artifacts/results/error_analysis.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_review import read_labels  # noqa: E402
from numguard.labels import is_error  # noqa: E402
from numguard.models.risk import (  # noqa: E402
    BASE_FEATURES,
    design,
    gee,
    group_rates,
    holm,
    oof_scores,
    policy_table,
    recall_at,
)  # fmt: skip

BATCHES = {"batch2_heldout": "held-out", "batch2_main": "main (development)"}


def load(version: str) -> tuple[pd.DataFrame, dict[str, int]]:
    feats = pd.read_parquet(ROOT / "data/processed/features_035.parquet")
    feats["run_id"] = feats["run_id"].astype(str)
    parts, n_sum = [], {}
    for b in BATCHES:
        s = json.loads((ROOT / f"labeling/sample/{b}.json").read_text())
        ref = json.loads((ROOT / f"artifacts/results/reference_{b}.json").read_text())[version]
        d = pd.DataFrame(s["items"])[["item_id", "rcept_no", "run_id", "span_id", "pi"]].assign(batch=b)
        d["label"] = d["item_id"].map(ref)
        for k in (1, 2):
            j = read_labels(ROOT / f"artifacts/judges/{b}__judge_{k}.jsonl")
            d[f"judge_{k}"] = [is_error(j[i]["label"]) and j[i]["label"] != "ambiguous" for i in d["item_id"]]
        parts.append(d)
        n_sum[b] = sum(v["summaries"] for v in s["population"].values())
    df = pd.concat(parts, ignore_index=True)
    n = len(df)
    df = df.merge(feats, on=["rcept_no", "run_id", "span_id"], how="left", validate="one_to_one")
    if len(df) != n or df["qtype"].isna().any() or (df["label"] == "ambiguous").any():
        raise SystemExit("labels and features do not match one to one")
    return df.assign(w=1 / df["pi"], e=df["label"].map(is_error).astype(int)), n_sum


def hypotheses(df: pd.DataFrame) -> dict[str, Any]:
    d = df[df["alignment_cost"] < df["alignment_cost"].max()] if df["alignment_cost"].max() >= 50 else df
    x = d[["scale_conversion_required", "ko_in_table"]].astype(float).assign(main=(d["batch"] == "batch2_main").astype(float))  # fmt: skip
    a = gee(d, x, {"scale_conversion_required": "H1 scale conversion", "ko_in_table": "H2 figure from a table"})  # fmt: skip
    h = df[df["batch"] == "batch2_heldout"]
    xh = pd.DataFrame({p: (h["prompt"] == p).astype(float) for p in ("P1", "P2", "P3")})
    xh["gemini"] = h["generator"].str.startswith("low_cost").astype(float)
    b = gee(h, xh, {"P2": "H3 prompt P2 vs P0"})
    tests = a | b
    adj = holm({k: v["p"] for k, v in tests.items()})
    return {
        "n_h1_h2": len(d),
        "n_err_h1_h2": int(d["e"].sum()),
        "tests": {k: v | {"p_holm": adj[k]} for k, v in tests.items()},
        "rates_scale_conversion": group_rates(d, d["scale_conversion_required"]),
        "rates_table": group_rates(d, d["ko_in_table"]),
    }


def risk(df: pd.DataFrame) -> dict[str, Any]:
    x = design(df)[BASE_FEATURES]
    gen = pd.get_dummies(df["generator"], dtype=float)
    flag = df["aligner_flag"].astype(float).to_numpy()
    scores = {
        "aligner": flag,
        "aligner_or_scale": flag + 0.5 * df["scale_conversion_required"].astype(float).to_numpy(),
        "logit": oof_scores(df, x, "logit"),
        "boosting": oof_scores(df, x, "hgb"),
        "logit_with_generator": oof_scores(df, pd.concat([x, gen], axis=1), "logit"),
    }
    w = df["w"].to_numpy()
    budgets = {"same_as_aligner": float((flag * w).sum() / w.sum()), "5%": 0.05, "10%": 0.10}
    return {
        "n": len(df),
        "n_err": int(df["e"].sum()),
        "n_filings": int(df["rcept_no"].nunique()),
        "pooled": recall_at(df, scores, budgets, "aligner"),
    }


def policies(df: pd.DataFrame, n_sum: dict[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b, d in df.groupby("batch"):
        f = d["aligner_flag"].astype(bool)
        table = policy_table(
            d,
            {
                "no check": pd.Series(False, index=d.index),
                "aligner": f,
                "claude judge": d["judge_1"],
                "gpt judge": d["judge_2"],
                "aligner or gpt judge": f | d["judge_2"],
            },
            n_sum[str(b)],
        )
        out[str(b)] = {"n_summaries": n_sum[str(b)], "policies": table}
    return out


def judge_cost() -> dict[str, float]:
    """GPT judge: measured list cost per summary with the sampled spans only (about 4.5 per call)."""
    rows = [json.loads(x) for x in (ROOT / "artifacts/llm_calls.jsonl").read_text().splitlines()]
    j = [r for r in rows if r.get("tag_role") == "judge_2" and not r.get("cached") and r.get("cost_usd")]
    inp, out = (float(np.mean([r[k] for r in j])) for k in ("input_tokens", "output_tokens"))
    return {"calls": len(j), "usd_per_summary": float(np.mean([r["cost_usd"] for r in j])), "input_tokens": inp, "output_tokens": out}  # fmt: skip


def main() -> None:
    res: dict[str, Any] = {"judge_cost": judge_cost()}
    for name, key in (("as_committed", "items"), ("with_extended_review", "items_extended")):
        df, n_sum = load(key)
        res[name] = {"hypotheses": hypotheses(df), "risk_model": risk(df), "policies": policies(df, n_sum)}
    out = ROOT / "artifacts/results/error_analysis.json"
    out.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
