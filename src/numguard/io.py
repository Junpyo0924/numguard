"""Local data access shared by scripts and the labeling app (paths under the repo; data is git-ignored)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
GEN_DIR = ROOT / "artifacts" / "generations"
COLS = [
    "rcept_no",
    "generator",
    "model_id",
    "prompt_version",
    "sample_idx",
    "temperature",
    "headline",
    "summary",
    "full_json",
]


def load_generations(root: Path = ROOT) -> pd.DataFrame:
    """All summaries: production (``seoultape_prod``) plus every successful Phase 3 generation."""
    s = pd.read_parquet(root / "data/raw/summaries.parquet")
    s["sample_idx"] = 0
    s["temperature"] = None
    s["model_id"] = "unrecorded (claude -p)"
    s["experiment"] = "production"
    frames = [s[[*COLS, "experiment"]]]
    for f in sorted((root / "artifacts/generations").glob("*.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r.get("ok")]
        if rows:
            g = pd.DataFrame(rows)
            g["full_json"] = g["full"].map(lambda x: json.dumps(x, ensure_ascii=False))
            g["experiment"] = f.name.split("__")[0]  # main_p0, mitigation, selfcons
            frames.append(g[[*COLS, "experiment"]])
    out = pd.concat(frames, ignore_index=True)
    out["run_id"] = out["generator"] + "|" + out["prompt_version"] + "|" + out["sample_idx"].astype(str)
    # sampled runs (temperature > 0, self-consistency) must not share a run_id with the greedy run
    temp = pd.to_numeric(out["temperature"], errors="coerce").fillna(0.0)
    sampled = temp > 0
    if sampled.any():
        out.loc[sampled, "run_id"] = out.loc[sampled, "run_id"] + temp[sampled].map(lambda t: f"|t{t:g}")
    out["output_len"] = out["headline"].str.len() + out["summary"].str.len() + out["full_json"].str.len()
    out["n_full_items"] = out["full_json"].map(lambda x: len(json.loads(x)))
    return out
