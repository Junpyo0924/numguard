"""Build the span-level feature table for the risk model (Phase 7) from a frozen span build.

Usage: python scripts/build_features.py [--spans data/eval_035]
Output: data/processed/features_<tag>.parquet and artifacts/results/features_<tag>_manifest.json
(row counts per run, columns, self-consistency coverage, file hash). No labels or judge outputs are read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numguard.features.build import build_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", default="data/eval_035")
    a = ap.parse_args()
    sd = ROOT / a.spans
    tag = sd.name.split("_")[-1]
    spans = pd.read_parquet(sd / "spans_en.parquet")
    df = build_features(
        spans,
        pd.read_parquet(ROOT / "data/raw/filings.parquet"),
        pd.read_parquet(sd / "text_stats.parquet"),
        pd.read_parquet(sd / "generations.parquet"),
    )
    out = ROOT / "data/processed" / f"features_{tag}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    runs = df.groupby(df["generator"] + "|" + df["prompt"])
    manifest = {
        "spans_dir": a.spans,
        "engine_version": sorted(spans["engine_version"].unique().tolist()),
        "rows": len(df),
        "columns": df.columns.tolist(),
        "rows_per_run": runs.size().to_dict(),
        "summaries_per_run": runs.apply(
            lambda g: g[["rcept_no", "run_id"]].drop_duplicates().shape[0]
        ).to_dict(),
        "self_consistency": {
            "rows_with_value": int(df["sc_available"].sum()),
            "filings": int(df.loc[df["sc_available"], "rcept_no"].nunique()),
            **{
                f"{c}_distribution": df.loc[df["sc_available"], c]
                .round(3)
                .value_counts()
                .sort_index()
                .to_dict()
                for c in ("sc_agree", "sc_contradict")
            },
        },
        "null_counts": {c: int(n) for c, n in df.isna().sum().items() if n},
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    mp = ROOT / "artifacts/results" / f"features_{tag}_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n")
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k != "columns"}, indent=1, ensure_ascii=False, default=str
        )
    )


if __name__ == "__main__":
    main()
