"""Engine regression: compare aligner verdicts of two engine versions on the same summaries.

  uv run python scripts/engine_regression.py --old data/interim --new data/interim_033 --tag 033

Spans are matched on (rcept_no, run_id, segment, start, end) because span ids can change between
engine versions. Writes
  artifacts/results/engine_regression_<tag>.json  — counts, status transitions, filing-level flags,
                                                    flag rates per generator (new engine)
  artifacts/results/engine_regression_<tag>.csv   — one row per span whose verdict changed or that
                                                    exists in only one version (receipt number, span
                                                    surface ≤ 40 chars, statuses; no source/summary text)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "artifacts" / "results"
OK = ["exact", "within_rounding"]
KEY = ["rcept_no", "run_id", "segment", "start", "end"]
PROD = "seoultape_prod|kmarket_translate_v1|0"


def flag_rates(en: pd.DataFrame) -> dict[str, Any]:
    en = en.assign(flag=~en.status.isin(OK), generator=en.run_id.str.split("|").str[0])
    out: dict[str, Any] = {}
    for g, d in en.groupby("generator"):
        per_filing = d.groupby("rcept_no")["flag"].any()
        out[str(g)] = {
            "n_filings": int(per_filing.size),
            "flagged_filings": int(per_filing.sum()),
            "flagged_filing_share": round(float(per_filing.mean()), 4),
            "n_spans": len(d),
            "flagged_spans": int(d.flag.sum()),
            "flagged_span_share": round(float(d.flag.mean()), 4),
            "flagged_spans_by_status": d.loc[d.flag, "status"].value_counts().to_dict(),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", default=PROD, help="run_id compared between versions (default: production)")
    ap.add_argument(
        "--include-heldout",
        action="store_true",
        help="also compare the 163 held-out mitigation filings (never for engine development)",
    )
    a = ap.parse_args()
    heldout = set(json.loads((ROOT / "artifacts/results/generation_design.json").read_text())["mitigation"])

    old = pd.read_parquet(a.old / "spans_en.parquet")
    new_all = pd.read_parquet(a.new / "spans_en.parquet")
    new = new_all[new_all.run_id == a.run]
    old = old[old.run_id == a.run]
    if not a.include_heldout:  # docs/decisions.md 2026-12-15: held-out set is not inspected for development
        new = new[~new.rcept_no.isin(heldout)]
        old = old[~old.rcept_no.isin(heldout)]
    vo, vn = sorted(old.engine_version.unique()), sorted(new.engine_version.unique())

    m = old[[*KEY, "surface", "qtype", "status"]].merge(
        new[[*KEY, "surface", "qtype", "status"]],
        on=KEY,
        how="outer",
        suffixes=("_old", "_new"),
        indicator=True,
    )
    both = m[m._merge == "both"]
    trans = pd.crosstab(both.status_old, both.status_new)
    changed = m[(m._merge != "both") | (m.status_old != m.status_new)].copy()
    changed["surface"] = changed.surface_new.fillna(changed.surface_old).str.slice(0, 40)
    changed["in"] = changed._merge.map({"both": "both", "left_only": "old_only", "right_only": "new_only"})

    fo = old.assign(flag=~old.status.isin(OK)).groupby("rcept_no")["flag"].any()
    fn = new.assign(flag=~new.status.isin(OK)).groupby("rcept_no")["flag"].any()
    ff = pd.concat([fo.rename("old"), fn.rename("new")], axis=1).fillna(False).astype(bool)

    out = {
        "run_id": a.run,
        "heldout_excluded": not a.include_heldout,
        "engine_old": vo,
        "engine_new": vn,
        "n_spans_old": len(old),
        "n_spans_new": len(new),
        "n_spans_matched": len(both),
        "n_spans_old_only": int((m._merge == "left_only").sum()),
        "n_spans_new_only": int((m._merge == "right_only").sum()),
        "n_status_changed_matched": int((both.status_old != both.status_new).sum()),
        "status_old_counts": old.status.value_counts().to_dict(),
        "status_new_counts": new.status.value_counts().to_dict(),
        "status_transitions_matched": {
            f"{i}->{j}": int(trans.loc[i, j])
            for i in trans.index
            for j in trans.columns
            if trans.loc[i, j] and i != j
        },
        "flagged_filings_old": int(ff.old.sum()),
        "flagged_filings_new": int(ff.new.sum()),
        "flagged_filings_both": int((ff.old & ff.new).sum()),
        "flagged_filings_old_only": int((ff.old & ~ff.new).sum()),
        "flagged_filings_new_only": int((~ff.old & ff.new).sum()),
        "flag_rates_by_generator_new_engine": flag_rates(new_all),
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"engine_regression_{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    changed[
        [
            "rcept_no",
            "segment",
            "start",
            "end",
            "surface",
            "qtype_old",
            "qtype_new",
            "status_old",
            "status_new",
            "in",
        ]
    ].sort_values(["rcept_no", "segment", "start"]).to_csv(
        RES / f"engine_regression_{a.tag}.csv", index=False
    )
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "flag_rates_by_generator_new_engine"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
