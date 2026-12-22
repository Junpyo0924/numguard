"""Relabel already-labeled spans, re-shuffled, at least 3 days after labeling (earlier labels hidden).

Default: N random spans (intra-rater agreement). With --n-flagged F: F aligner-flagged and N - F unflagged
spans, each a simple random sample of its stratum; every item records its inclusion probability
(`relabel_pi`) so batch-level rates can be weighted. --exclude-keys drops items that are not blind (e.g.
spans already adjudicated with the labeler).

  uv run python scripts/make_relabel_batch.py --from-batch batch1 [--n 40] [--n-flagged 30]
  uv run python scripts/make_relabel_batch.py --from-batch batch2_main --confirm-errors --n 20
Then open http://127.0.0.1:8765/?batch=batch1_relabel
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-batch", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--min-days", type=int, default=3)
    ap.add_argument("--n-flagged", type=int, default=None, help="stratify: this many flagged spans")
    ap.add_argument(
        "--confirm-errors",
        action="store_true",
        help="every span first labeled as an error plus N spans first labeled correct (half flagged), mixed",
    )
    ap.add_argument("--exclude-keys", nargs="*", default=[], help="item_ids that are not blind")
    a = ap.parse_args()
    src = json.loads((ROOT / f"labeling/sample/{a.from_batch}.json").read_text())
    labels = {}
    for line in (ROOT / f"labeling/labels/{a.from_batch}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "span":
            labels[r["key"]] = r
    cutoff = dt.datetime.now() - dt.timedelta(days=a.min_days)
    eligible = [
        it
        for it in src["items"]
        if it["item_id"] in labels and dt.datetime.fromisoformat(labels[it["item_id"]]["ts"]) <= cutoff
    ]
    unknown = set(a.exclude_keys) - {it["item_id"] for it in src["items"]}
    if unknown:
        raise SystemExit(f"--exclude-keys not in {a.from_batch}: {sorted(unknown)}")
    eligible = [it for it in eligible if it["item_id"] not in set(a.exclude_keys)]
    rng = random.Random(1234)
    if a.confirm_errors:
        missing = [it for it in src["items"] if it["item_id"] not in labels]
        if missing:
            raise SystemExit(f"{len(missing)} spans of {a.from_batch} are not labeled yet")
        fine = ("correct", "rounded")
        wrong = [it for it in eligible if labels[it["item_id"]]["label"] not in fine]
        right = [it for it in eligible if labels[it["item_id"]]["label"] in fine]
        fl = [it for it in right if it["stratum"] == "flagged"]
        un = [it for it in right if it["stratum"] != "flagged"]
        k = min(a.n // 2, len(fl))
        strata = {
            "error": (wrong, len(wrong)),
            "correct_flagged": (fl, k),
            "correct_unflagged": (un, min(a.n - k, len(un))),
        }
    elif a.n_flagged is None:
        strata = {"all": (eligible, a.n)}
    else:
        strata = {
            "flagged": ([it for it in eligible if it["stratum"] == "flagged"], a.n_flagged),
            "unflagged": ([it for it in eligible if it["stratum"] != "flagged"], a.n - a.n_flagged),
        }
    picked = []
    design = {}
    for name, (pool, k) in strata.items():
        if not 0 <= k <= len(pool):
            raise SystemExit(f"stratum {name}: asked {k}, have {len(pool)} (labels ≥{a.min_days} days old)")
        sel = rng.sample(pool, k)
        picked += [{**it, "relabel_stratum": name, "relabel_pi": k / len(pool)} for it in sel]
        design[name] = {"pool": len(pool), "n": k}
    # group by summary (filings in random order, spans in text order), as in batch 1 and the recheck
    units = list(dict.fromkeys((it["rcept_no"], it["run_id"]) for it in picked))
    rng.shuffle(units)
    rank = {u: i for i, u in enumerate(units)}
    picked.sort(key=lambda it: (rank[(it["rcept_no"], it["run_id"])], it["en_start"]))
    out = {
        **{k: v for k, v in src.items() if k != "items"},
        "batch": f"{a.from_batch}_relabel",
        "relabel_of": a.from_batch,
        "n_items": len(picked),
        "relabel_design": design,
        "relabel_excluded": sorted(a.exclude_keys),
        "relabel_min_days": a.min_days,
        "items": picked,
    }
    (ROOT / f"labeling/sample/{a.from_batch}_relabel.json").write_text(
        json.dumps(out, indent=0, ensure_ascii=False)
    )
    print(f"wrote labeling/sample/{a.from_batch}_relabel.json with {len(picked)} items")


if __name__ == "__main__":
    main()
