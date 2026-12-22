"""Phase 4 gold sample (Gate B): which spans the human labels. Never pre-fills labels.

Two-stage design with known inclusion probabilities (for unbiased, weighted estimates):
  stage 1 — filings: all aligner-flagged filings of the chosen runs + a category-stratified random
            sample of unflagged filings;
  stage 2 — spans: every aligner-flagged span + up to K random unflagged spans per filing.
Each item stores its inclusion probability π (weight = 1/π). Item order is shuffled within filing and
filings are shuffled, so the labeler cannot infer the aligner status from position.

  uv run python scripts/make_label_sample.py --batch batch1 --runs seoultape_prod --n-filings 100

That is the ``quota`` design (batch 1). Batch 2 uses ``--design pps`` (src/numguard/sampling.py): the quota
design gives strata whose quota rounds to zero no chance of selection, so its weights miss part of the
population when there are many runs (docs/decisions.md, 2026-12-22).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from numguard.sampling import two_stage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "labeling" / "sample"
SKIP_QTYPES = {"ordinal"}  # article numbers are not financial figures


def _item(batch: str, r: Any, pi: float, stratum: str) -> dict[str, Any]:
    return {
        "item_id": f"{batch}:{r.rcept_no}:{r.run_id}:{r.span_id}",
        "rcept_no": r.rcept_no,
        "run_id": r.run_id,
        "span_id": r.span_id,
        "en_start": int(r.start),
        "en_end": int(r.end),
        "ko_candidate": r.best_candidate_id,
        "pi": pi,
        "stratum": stratum,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument(
        "--runs", nargs="+", required=True, help="generator prefixes, e.g. seoultape_prod frontier_a"
    )
    ap.add_argument("--n-filings", type=int, default=100)
    ap.add_argument("--k-unflagged", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude-batches", nargs="*", default=[])
    ap.add_argument(
        "--spans-dir", default="data/interim", help="span build to sample from (stored in the batch)"
    )
    ap.add_argument(
        "--filings", choices=["all", "main", "mitigation"], default="all", help="generation_design.json set"
    )
    ap.add_argument("--run-regex", default=None, help="keep run_ids matching this regex (after --runs)")
    ap.add_argument(
        "--max-flagged-per-run",
        type=int,
        default=None,
        help="cap flagged units per run_id; a capped run's flagged units get pi = cap / N",
    )
    ap.add_argument(
        "--design",
        choices=["quota", "pps"],
        default="quota",
        help="quota: batch 1 design (run x category quotas; some strata can get zero). "
        "pps: two-stage, probability proportional to size, separately for flagged and unflagged spans",
    )
    ap.add_argument("--n-unflagged-units", type=int, default=5, help="pps: summaries per run")
    ap.add_argument("--n-flagged-units", type=int, default=6, help="pps: summaries per run")
    ap.add_argument("--k-flagged", type=int, default=4, help="pps: flagged spans per summary")
    ap.add_argument("--dry-run", action="store_true", help="print the design, write nothing")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    en = pd.read_parquet(ROOT / a.spans_dir / "spans_en.parquet")
    en = en[en.run_id.str.split("|").str[0].str.split(":").str[0].isin(a.runs)]
    if a.run_regex:
        en = en[en.run_id.str.contains(a.run_regex, regex=True)]
    if a.filings != "all":
        design = json.loads((ROOT / "artifacts/results/generation_design.json").read_text())
        en = en[en.rcept_no.isin(set(design[a.filings]))]
    en = en[~en.qtype.isin(SKIP_QTYPES)]
    en["flag"] = ~en.status.isin(["exact", "within_rounding"])
    f = pd.read_parquet(ROOT / "data/raw/filings.parquet")[["rcept_no", "category"]]
    units = (
        en.groupby(["rcept_no", "run_id"]).flag.any().rename("any_flag").reset_index().merge(f, on="rcept_no")
    )
    taken: set[str] = set()
    for b in a.exclude_batches:
        taken |= {x["rcept_no"] for x in json.loads((OUT / f"{b}.json").read_text())["items"]}
    units = units[~units.rcept_no.isin(taken)]

    pop: dict[str, dict[str, int]] = {}
    items: list[dict[str, Any]] = []
    if a.design == "pps":
        en = en[~en.rcept_no.isin(taken)].merge(f, on="rcept_no", how="left")
        for run, d in en.groupby("run_id", sort=True):
            r_rng = np.random.default_rng([a.seed, *str(run).encode()])  # runs are sampled independently
            parts = {
                "flagged": (d[d.flag], a.n_flagged_units, a.k_flagged),
                "unflagged": (d[~d.flag], a.n_unflagged_units, a.k_unflagged),
            }
            pop[str(run)] = {"summaries": int(d.rcept_no.nunique())}
            for name, (sp, n_u, k) in parts.items():
                pop[str(run)][f"{name}_spans"] = len(sp)
                items += [
                    _item(a.batch, r, float(r.pi), name) for r in two_stage(sp, n_u, k, r_rng).itertuples()
                ]
        n_units = len({(x["rcept_no"], x["run_id"]) for x in items})
        # summaries in random order (runs and strata mixed)
        keys = sorted({(x["rcept_no"], x["run_id"]) for x in items})
        rank = {keys[j]: i for i, j in enumerate(rng.permutation(len(keys)))}
        items.sort(key=lambda x: rank[(x["rcept_no"], x["run_id"])])
    else:
        flagged = units[units.any_flag]
        rest = units[~units.any_flag]
        pi_f: dict[tuple[str, str], float] = {}
        if a.max_flagged_per_run is not None:
            kept = []
            for _, grp in flagged.groupby("run_id", sort=True):
                m = min(a.max_flagged_per_run, len(grp))
                sel = grp.iloc[rng.choice(len(grp), size=m, replace=False)] if m < len(grp) else grp
                kept.append(sel)
                for r in sel.itertuples():
                    pi_f[(r.rcept_no, r.run_id)] = m / len(grp)
            flagged = pd.concat(kept)
        else:
            pi_f = {(r.rcept_no, r.run_id): 1.0 for r in flagged.itertuples()}
        n_rand = max(a.n_filings - len(flagged), 0)
        # stratified by run_id x category, proportional; π_filing = n_h / N_h
        stratum = rest.run_id + "#" + rest.category.fillna("unknown")
        counts = stratum.value_counts()
        # largest-remainder allocation: quotas sum exactly to n_rand (plain rounding lost units over many strata)
        exact = counts / counts.sum() * min(n_rand, int(counts.sum()))
        quota = np.floor(exact).astype(int)
        short = round(float(exact.sum())) - int(quota.sum())
        if short > 0:
            quota[(exact - quota).sort_values(ascending=False, kind="stable").index[:short]] += 1
        picks = []
        for cat, q in quota.items():
            pool = rest[stratum == cat]
            q = min(int(q), len(pool))
            if q == 0:
                continue
            sel = pool.iloc[rng.choice(len(pool), size=q, replace=False)]
            picks.append(sel)
            for r in sel.itertuples():
                pi_f[(r.rcept_no, r.run_id)] = q / len(pool)
        chosen = pd.concat([flagged, *picks])

        for u in chosen.sample(frac=1, random_state=a.seed).itertuples():
            sp = en[(en.rcept_no == u.rcept_no) & (en.run_id == u.run_id)]
            fl = sp[sp.flag]
            un = sp[~sp.flag]
            k = min(a.k_unflagged, len(un))
            un_sel = un.iloc[rng.choice(len(un), size=k, replace=False)] if k else un.iloc[:0]
            pf = pi_f[(u.rcept_no, u.run_id)]
            for s, pi_s in [(fl, 1.0), (un_sel, (k / len(un)) if len(un) else 1.0)]:
                for r in s.itertuples():
                    items.append(_item(a.batch, r, pf * pi_s, "flagged" if r.flag else "unflagged"))
        n_units = len(chosen)
    # shuffle spans within each filing, keep filings contiguous
    df = pd.DataFrame(items)
    df["_r"] = rng.random(len(df))
    order = {k: i for i, k in enumerate(dict.fromkeys(zip(df.rcept_no, df.run_id, strict=True)))}
    df["_f"] = [order[(x, y)] for x, y in zip(df.rcept_no, df.run_id, strict=True)]
    df = df.sort_values(["_f", "_r"]).drop(columns=["_r", "_f"])
    df["_run"] = df.run_id.str.split("|").str[:2].str.join("|")
    summary = df.groupby("_run").agg(
        units=("rcept_no", lambda x: len(set(zip(x, df.loc[x.index, "run_id"], strict=True)))),
        items=("item_id", "size"),
        flagged_items=("stratum", lambda x: int((x == "flagged").sum())),
    )
    df = df.drop(columns="_run")
    print(summary.to_string())
    print(f"filings {df.rcept_no.nunique()}, units {n_units}, items {len(df)}")
    if a.dry_run:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "batch": a.batch,
        "spans_dir": a.spans_dir,
        "filings_set": a.filings,
        "run_regex": a.run_regex,
        "max_flagged_per_run": a.max_flagged_per_run,
        "runs": a.runs,
        "seed": a.seed,
        "k_unflagged": a.k_unflagged,
        **(
            {
                "design": "pps",
                "n_unflagged_units": a.n_unflagged_units,
                "n_flagged_units": a.n_flagged_units,
                "k_flagged": a.k_flagged,
                "population": pop,
            }
            if a.design == "pps"
            else {}
        ),
        "n_filings": n_units,
        "n_items": len(df),
        "n_flagged_items": int((df.stratum == "flagged").sum()),
        "items": df.to_dict("records"),
    }
    (OUT / f"{a.batch}.json").write_text(json.dumps(out, indent=0, ensure_ascii=False))
    print({k: v for k, v in out.items() if k != "items"})


if __name__ == "__main__":
    main()
