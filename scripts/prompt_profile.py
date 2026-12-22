"""Phase 10, label-free part: tokens, latency and figures stated per prompt on the held-out filings.

Per generator and prompt: tokens and latency per summary (all calls of the pattern, first uncached attempt
of each; P3 = draft + check), list-price cost where a verified price is given, and the number of distinct
source figures a summary states with aligner support. Differences to P0 are paired by filing with a filing
bootstrap. Error rates are not here: they need gold labels. Aggregates only, no text is printed.

Usage: python scripts/prompt_profile.py   → artifacts/results/prompt_profile.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# USD per million tokens (input, output). Claude ran on the subscription plan, so this is a list-price
# equivalent, not spend. Gemini ran on the free tier and has no verified paid price here.
LIST_PRICE = {"claude-opus-5-5": (4.0, 20.0)}
METRICS = ("input_tokens", "output_tokens", "latency_s", "figures_stated", "n_spans")


def calls(filings: set[str]) -> pd.DataFrame:
    rows = [json.loads(x) for x in (ROOT / "artifacts/llm_calls.jsonl").read_text().splitlines() if x.strip()]
    paid: dict[str, dict] = {}
    for r in rows:
        if not r.get("cached") and r.get("cache_key"):
            paid.setdefault(r["cache_key"], r)
    used = {
        (r["model_id"], r["prompt_version"], r["tag_rcept_no"], r["cache_key"])
        for r in rows
        if r.get("tag_experiment") == "mitigation" and r["tag_rcept_no"] in filings and r["cache_key"] in paid
    }
    d = pd.DataFrame(
        [
            {"model": m, "version": v, "rcept_no": f, **{k: paid[c][k] for k in METRICS[:3]}}
            for m, v, f, c in sorted(used)
        ]
    )
    return d.groupby(["model", "version", "rcept_no"], as_index=False).sum()


def main() -> None:
    held = set(json.loads((ROOT / "artifacts/results/generation_design.json").read_text())["mitigation"])
    en = pd.read_parquet(ROOT / "data/eval_035/spans_en.parquet")
    en = en[en.rcept_no.isin(held) & en.run_id.str.endswith("|0") & (en.qtype != "ordinal")]
    parts = en.run_id.str.split("|")
    en = en.assign(model=parts.str[0].str.split(":", n=1).str[1], version=parts.str[1])
    ok = en[en.status.isin(["exact", "within_rounding"])]
    keys = ["model", "version", "rcept_no"]
    fig = ok.groupby(keys).best_candidate_id.nunique().rename("figures_stated")
    d = (
        calls(held)
        .merge(fig, on=keys, how="left")
        .merge(en.groupby(keys).size().rename("n_spans"), on=keys, how="left")
    )
    d = d.fillna({"figures_stated": 0, "n_spans": 0})
    versions = set(en.version)
    d = d[d.version.isin(versions)]
    d["prompt"] = d.version.str.split("-").str[0]
    rng = np.random.default_rng(0)
    out: dict[str, dict] = {}
    for model, g in d.groupby("model"):
        base = g[g.prompt == "P0"].set_index("rcept_no")
        for prompt, x in g.groupby("prompt"):
            x = x.set_index("rcept_no")
            row: dict = {"n_filings": len(x), "median": {m: float(x[m].median()) for m in METRICS}}
            row["mean"] = {m: round(float(x[m].mean()), 2) for m in METRICS}
            if model in LIST_PRICE:
                pi, po = LIST_PRICE[model]
                usd = (x.input_tokens * pi + x.output_tokens * po) / 1e6
                row["list_price_usd_per_100"] = round(100 * float(usd.mean()), 2)
            if prompt != "P0":
                common = x.index.intersection(base.index)
                row["diff_vs_P0"] = {}
                for m in METRICS:
                    v = (x.loc[common, m] - base.loc[common, m]).to_numpy(float)
                    b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
                    lo, hi = np.quantile(b, [0.025, 0.975])
                    row["diff_vs_P0"][m] = {
                        "mean": round(float(v.mean()), 2),
                        "lo": round(lo, 2),
                        "hi": round(hi, 2),
                    }
            out[f"{model}|{prompt}"] = row
    p = ROOT / "artifacts/results/prompt_profile.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    for k, r in out.items():
        print(
            k,
            r["n_filings"],
            r["median"],
            r.get("list_price_usd_per_100"),
            r.get("diff_vs_P0", {}).get("figures_stated"),
        )


if __name__ == "__main__":
    main()
