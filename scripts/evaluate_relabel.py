"""Compare the ≥3-day relabel pass with the first pass of a batch (labeler consistency, missed errors).

Refuses to run until every relabel item has a label. Changed labels are listed by item id for the owner to
adjudicate; the first pass stays gold until then (docs/decisions.md).

Usage: python scripts/evaluate_relabel.py --batch batch1_relabel
Output: artifacts/results/relabel_eval_<batch>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numguard.models.evaluate import relabel_summary  # noqa: E402


def labels(batch: str) -> pd.DataFrame:
    rows = []
    p = ROOT / "labeling/labels" / f"{batch}.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        if r.get("kind") == "span":
            rows.append(
                {"item_id": r["key"], "label": r["label"], "ts": r["ts"], "dwell_ms": r.get("dwell_ms")}
            )
    df = pd.DataFrame(rows, columns=["item_id", "label", "ts", "dwell_ms"])
    return df.sort_values("ts").drop_duplicates("item_id", keep="last")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    a = ap.parse_args()
    sample = json.loads((ROOT / "labeling/sample" / f"{a.batch}.json").read_text())
    items = pd.DataFrame(sample["items"])
    second, first = labels(a.batch), labels(sample["relabel_of"])
    n_lab = int(items.item_id.isin(second.item_id).sum())
    print(f"{a.batch}: {n_lab}/{len(items)} items relabeled")
    if n_lab < len(items):
        print("not all items are relabeled: not evaluating")
        sys.exit(2)
    res = relabel_summary(items, first, second)
    dwell = second.loc[second.item_id.isin(items.item_id), "dwell_ms"].dropna().astype(float)
    res = {
        "batch": a.batch,
        "relabel_of": sample["relabel_of"],
        "design": sample.get("relabel_design"),
        "excluded_not_blind": sample.get("relabel_excluded", []),
        "dwell_ms_median": float(np.median(dwell)) if len(dwell) else None,
        **res,
    }
    out = ROOT / "artifacts/results" / f"relabel_eval_{a.batch}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "changed"}, indent=1, default=float))
    print(f"{len(res['changed'])} changed labels listed in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
