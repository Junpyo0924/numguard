"""Spans of a batch that need a manual look before the reference labels are used (docs/analysis_plan.md).

Reasons: a failed mechanical check; the adjudicator contradicts an error / no-error answer both judges share;
or the random audit (30 spans, seed 11, from the spans with neither reason). Sheets show the claim and the
evidence, not the aligner status or the judges' answers. They are not blind: item ids name the generator and a
failed check is visible.

--build also applies two further logs, kept apart from the protocol's reference (plan, 2026-12-22 second entry):
extended_<batch>.jsonl (every span on which the adjudicator and the judges do not all agree on error / no error)
and derived_<batch>.jsonl (figures the summary worked out itself, arithmetic right).

  python scripts/make_review.py --batch batch2_main          → data/processed/review_<batch>.jsonl (local only)
  python scripts/make_review.py --batch batch2_main --build  → artifacts/results/reference_<batch>.json
Decisions are read from labeling/reference/review_<batch>.jsonl: {"item_id", "label", "why"}.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from numguard.labels import JUDGE_LABELS, is_error  # noqa: E402
from run_judges import units  # noqa: E402


def read_labels(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["ok"]:
            out |= {x["item_id"]: x for x in r["labels"]}
    return out


def err(label: str | None) -> bool | None:
    return None if label in (None, "ambiguous") else is_error(str(label))


def reasons(batch: str) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    d = ROOT / "artifacts/judges"
    adj = read_labels(d / f"{batch}__adjudicator.jsonl")
    j1, j2 = (read_labels(d / f"{batch}__judge_{k}.jsonl") for k in (1, 2))
    items = [x["item_id"] for x in json.loads((ROOT / f"labeling/sample/{batch}.json").read_text())["items"]]
    missing = [i for i in items if i not in adj]
    if missing:
        raise SystemExit(f"{len(missing)} spans have no adjudicator label yet")
    why: dict[str, str] = {}
    for i in items:
        e, a, b = err(adj[i]["label"]), err(j1[i]["label"]), err(j2[i]["label"])
        if adj[i]["problems"]:
            why[i] = "check"
        elif a is not None and a == b and e != a:
            why[i] = "judges"
    rest = sorted(set(items) - set(why))
    why |= dict.fromkeys(random.Random(11).sample(rest, 30), "audit")
    return adj, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    adj, why = reasons(a.batch)
    print(a.batch, "to review:", dict(Counter(why.values())), "of", len(adj))
    if not a.build:
        texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
        rows = []
        for u in units(a.batch):
            src = " ".join(texts[u["rcept_no"]].split())
            for sp in u["spans"]:
                if sp["item_id"] not in why:
                    continue
                x = adj[sp["item_id"]]
                q = " ".join(str(x["quote"] or "").split())
                k = src.find(q) if q else -1
                rows.append(
                    {"item_id": sp["item_id"], "rcept_no": u["rcept_no"], "sentence": sp["sent"], "label": x["label"],
                     "quote": q, "unit": x["unit_quote"], "value": x["source_value"], "problems": x["problems"],
                     "around": src[max(0, k - 120) : k + len(q) + 60] if k >= 0 else None}
                )  # fmt: skip
        random.Random(5).shuffle(rows)
        rows.sort(key=lambda r: r["rcept_no"])
        out = ROOT / "data/processed" / f"review_{a.batch}.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        print("wrote", out.relative_to(ROOT))
        return
    log = ROOT / "labeling/reference" / f"review_{a.batch}.jsonl"
    dec = {r["item_id"]: r for r in map(json.loads, log.read_text().splitlines())}
    if set(why) != set(dec) or any(r["label"] not in JUDGE_LABELS or not r["why"] for r in dec.values()):
        raise SystemExit(
            f"review incomplete: {len(set(why) - set(dec))} missing, {len(set(dec) - set(why))} extra"
        )
    ref = {i: (dec[i]["label"] if i in dec else x["label"]) for i, x in adj.items()}
    summary: dict[str, Any] = {
        "batch": a.batch,
        "kind": "evidence-checked reference labels (LLM), not human labels",
    }
    for r in ("check", "judges", "audit"):
        ids = [i for i, w in why.items() if w == r]
        summary[r] = {
            "reviewed": len(ids),
            "label_changed": sum(ref[i] != adj[i]["label"] for i in ids),
            "error_status_changed": sum(err(ref[i]) != err(adj[i]["label"]) for i in ids),
        }
    folder = ROOT / "labeling/reference"
    j1, j2 = (read_labels(ROOT / f"artifacts/judges/{a.batch}__judge_{k}.jsonl") for k in (1, 2))
    ext = {r["item_id"]: r["label"] for r in map(json.loads, (folder / f"extended_{a.batch}.jsonl").read_text().splitlines())}  # fmt: skip
    split = {i for i in adj if len({err(x[i]["label"]) for x in (adj, j1, j2)}) > 1}
    if set(ext) != split or not set(ext.values()) <= set(JUDGE_LABELS):
        raise SystemExit("the extended log must cover exactly the spans on which the three models disagree")
    derived = [
        json.loads(x)["item_id"] for x in (folder / f"derived_{a.batch}.jsonl").read_text().splitlines()
    ]
    if any(ref[i] != "unsupported" for i in derived):
        raise SystemExit("derived figures must carry the label unsupported")
    ref_ext = ref | ext
    summary["extended"] = {
        "reviewed": len(ext),
        "error_status_changed": sum(err(ref_ext[i]) != err(adj[i]["label"]) for i in ext),
    }
    summary["labels"] = dict(Counter(ref.values()))
    summary["labels_extended"] = dict(Counter(ref_ext.values()))
    summary["derived_arithmetic_right"] = derived
    summary["items"] = ref
    summary["items_extended"] = ref_ext
    p = ROOT / "artifacts/results" / f"reference_{a.batch}.json"
    p.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print({k: v for k, v in summary.items() if not k.startswith("items")})


if __name__ == "__main__":
    main()
