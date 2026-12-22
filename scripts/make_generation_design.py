"""Phase 3 design: stratified filing samples (receipt numbers only) → artifacts/results/generation_design.json.

main (~300): error corpus, all four generators × P0
mitigation (~150, disjoint from main): P0–P3 on two generators
selfcons (~150, subset of main): k=3 samples at temperature > 0 from one generator
Strata: category (rare ones pooled) × receipt month × numeric-density tercile. Amendment groups never split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261214


def allocate(strata: pd.Series, n: int, rng: np.random.Generator, exclude: set[str]) -> list[str]:
    pool = strata[~strata.index.isin(exclude)]
    counts = pool.value_counts()
    quota = counts / counts.sum() * n
    take = np.floor(quota).astype(int)
    rem = (quota - take).sort_values(ascending=False)
    for k in rem.index[: n - int(take.sum())]:
        take[k] += 1
    out: list[str] = []
    for k, m in take.items():
        ids = pool[pool == k].index.to_numpy()
        out += list(rng.choice(ids, size=min(m, len(ids)), replace=False))
    return sorted(out)


def main() -> None:
    f = pd.read_parquet(ROOT / "data/raw/filings.parquet")
    ts = pd.read_parquet(ROOT / "data/interim/text_stats.parquet")
    d = f.merge(ts, on="rcept_no")
    d["group"] = d["amendment_of"].fillna(d["rcept_no"])
    cat = d["category"].fillna("unknown")
    common = cat.value_counts()
    d["cat_s"] = np.where(cat.map(common) >= 20, cat, "other")
    d["month"] = d["rcept_dt"].dt.strftime("%Y-%m")
    d["dens"] = pd.qcut(d["n_ko_spans"], 3, labels=["low", "mid", "high"]).astype(str)
    d["stratum"] = d["cat_s"] + "|" + d["month"] + "|" + d["dens"]
    # sample at the amendment-group level: one representative row per group
    g = d.sort_values("rcept_no").groupby("group").first()
    rng = np.random.default_rng(SEED)
    main_groups = allocate(g["stratum"], 300, rng, set())
    mit_groups = allocate(g["stratum"], 150, rng, set(main_groups))
    sc_groups = list(rng.choice(main_groups, size=150, replace=False))
    members = d.groupby("group")["rcept_no"].apply(list)

    def expand(gs: list[str]) -> list[str]:
        return sorted(r for x in gs for r in members[x])

    design = {
        "seed": SEED,
        "strata": "category(pooled<20) x month x numeric-density tercile; amendment groups kept whole",
        "main": expand(main_groups),
        "mitigation": expand(mit_groups),
        "selfcons": expand(sorted(sc_groups)),
    }
    for k in ("main", "mitigation", "selfcons"):
        print(k, len(design[k]))
    assert not set(design["main"]) & set(design["mitigation"])
    out = ROOT / "artifacts/results/generation_design.json"
    out.write_text(json.dumps(design, indent=1))
    print(d[d.rcept_no.isin(design["main"])].cat_s.value_counts().to_string())


if __name__ == "__main__":
    main()
