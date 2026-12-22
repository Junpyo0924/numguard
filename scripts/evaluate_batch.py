"""Evaluate the aligner, both judges and the label model against the owner's labels on one batch.

Refuses to run until every item in the batch has a human label (judge outputs must not be compared with a
partly labeled batch while labeling is still going on), unless --allow-partial is given.

Usage: python scripts/evaluate_batch.py --batch batch1 [--spans data/interim_035]
Spans default to the batch's own build (`spans_dir`, e.g. the frozen data/eval_035), else data/interim_035.
Only the held-out batch (filings_set "mitigation") is reported as evaluation data; every other batch saw
engine development and is marked development data.
Output: artifacts/results/batch_eval_<batch>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numguard.models.evaluate import assemble, evaluate  # noqa: E402
from numguard.models.primary import primary  # noqa: E402


def human_labels(batch: str) -> pd.DataFrame:
    rows = []
    p = ROOT / "labeling/labels" / f"{batch}.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        if r.get("kind") == "span":
            rows.append(
                {"item_id": r["key"], "label": r["label"], "confidence": r["confidence"], "ts": r["ts"]}
            )
    df = pd.DataFrame(rows, columns=["item_id", "label", "confidence", "ts"])
    return df.sort_values("ts").drop_duplicates("item_id", keep="last")  # the latest label counts


def judge_labels(batch: str, judge: str) -> pd.DataFrame:
    p = ROOT / "artifacts/judges" / f"{batch}__{judge}.jsonl"
    rows = []
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        for x in r.get("labels") or []:
            rows.append({"item_id": x["item_id"], "label": x["label"]})
    return pd.DataFrame(rows, columns=["item_id", "label"]).drop_duplicates("item_id", keep="last")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--spans", type=Path, default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument(
        "--settled",
        action="store_true",
        help="use the second look (<batch>_relabel, all of it labeled) in place of the first label where it exists",
    )
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    sample = json.loads((ROOT / "labeling/sample" / f"{a.batch}.json").read_text())
    spans = a.spans or ROOT / sample.get("spans_dir", "data/interim_035")
    items = pd.DataFrame(sample["items"])
    human = human_labels(a.batch)
    if a.settled:
        second = human_labels(f"{a.batch}_relabel")
        want = json.loads((ROOT / "labeling/sample" / f"{a.batch}_relabel.json").read_text())["items"]
        if {x["item_id"] for x in want} - set(second.item_id):
            print("the second look is not finished: not evaluating")
            sys.exit(2)
        human = pd.concat([human[~human.item_id.isin(second.item_id)], second], ignore_index=True)
    n_lab = int(items.item_id.isin(human.item_id).sum())
    print(f"{a.batch}: {n_lab}/{len(items)} items labeled")
    if n_lab < len(items) and not a.allow_partial:
        print(
            "not all items are labeled: not evaluating (use --allow-partial only after labeling has stopped)"
        )
        sys.exit(2)
    en = pd.read_parquet(
        spans / "spans_en.parquet",
        columns=["rcept_no", "run_id", "start", "end", "status", "engine_version"],
    )
    judges = {j: judge_labels(a.batch, j) for j in ("judge_1", "judge_2")}
    judges = {j: d for j, d in judges.items() if len(d)}
    df = assemble(items, human, judges, en)
    roles = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["roles"]
    res = evaluate(df, n_boot=a.n_boot, judge_models={j: roles[j]["model_id"] for j in judges})
    if "population" in sample:  # probability sample with known totals: the pre-registered analyses
        res["primary"] = primary(df, sample["population"], n_boot=a.n_boot)
    res = {
        "batch": a.batch,
        "labels": "settled" if a.settled else "first pass (preliminary)",
        "n_rounded": int(df["human_rounded"].sum()),
        "engine_version": sorted(en.engine_version.unique().tolist()),
        "spans_dir": str(spans.relative_to(ROOT)) if spans.is_relative_to(ROOT) else str(spans),
        "n_aligner_unmatched": int(df["aligner"].isna().sum()),
        # only the held-out set was kept away from engine development (docs/decisions.md, 2026-12-15)
        "development_data": sample.get("filings_set") != "mitigation",
        **res,
    }
    out = ROOT / "artifacts/results" / f"batch_eval_{a.batch}{'_settled' if a.settled else ''}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
