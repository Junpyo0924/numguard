"""Aligner "suspect" rates per generator on the Phase 3 main design (same filings for every generator).

A flagged span is any English numeric span whose status is not exact / within_rounding; a flagged filing has
at least one. These are aligner suspicions, not confirmed errors: gold labels measure the real error rate.

Usage: python scripts/flag_rates.py --spans data/interim_034 --tag 034
Output: artifacts/results/flag_rates_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OK = ["exact", "within_rounding"]
PROD = "seoultape_prod"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    design = json.loads((ROOT / "artifacts/results/generation_design.json").read_text())
    main_ids = set(design["sets"]["main"]) if "sets" in design else set(design["main"])
    en = pd.read_parquet(args.spans / "spans_en.parquet")
    gens = pd.read_parquet(args.spans / "generations.parquet")
    # main design only: greedy main_p0 runs and production (not self-consistency samples on the same filings)
    gens = gens[gens.experiment.isin(["main_p0", "production"])] if "experiment" in gens else gens
    en = en[en.run_id.isin(set(gens.run_id))]
    en = en[en.rcept_no.isin(main_ids)].assign(
        flag=lambda d: ~d.status.isin(OK), generator=lambda d: d.run_id.str.split("|").str[0]
    )
    gens = gens[gens.rcept_no.isin(main_ids)].assign(generator=lambda d: d.run_id.str.split("|").str[0])

    out: dict[str, Any] = {
        "engine_version": sorted(en.engine_version.unique().tolist()),
        "n_design_filings": len(main_ids),
        "note": "aligner suspicions, not confirmed errors",
        "generators": {},
    }
    for g, d in en.groupby("generator"):
        n_gen = int(gens[gens.generator == g].rcept_no.nunique())
        per_filing = (
            d.groupby("rcept_no")["flag"]
            .any()
            .reindex(gens[gens.generator == g].rcept_no.unique(), fill_value=False)
        )
        k, n = int(per_filing.sum()), int(per_filing.size)
        out["generators"][str(g)] = {
            "n_filings_generated": n_gen,
            "flagged_filings": k,
            "flagged_filing_share": round(k / n, 4) if n else None,
            "flagged_filing_share_wilson95": wilson(k, n),
            "n_spans": len(d),
            "spans_per_filing": round(len(d) / n, 2) if n else None,
            "flagged_spans": int(d.flag.sum()),
            "flagged_span_share": round(float(d.flag.mean()), 4),
            "flagged_spans_by_status": {
                str(s): int(c) for s, c in d.loc[d.flag, "status"].value_counts().items()
            },
        }
    path = ROOT / f"artifacts/results/flag_rates_{args.tag}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
