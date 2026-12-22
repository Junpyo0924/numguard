"""Pre-registered analyses against the evidence-checked reference labels (docs/analysis_plan.md, amended).

  python scripts/evaluate_reference.py --batch batch2_heldout   → artifacts/results/ref_eval_<batch>.json

Judge numbers are descriptive: agreement of the two judges decides part of what was reviewed. The sensitivity
run takes the GPT judge alone as reference, which shares no model family with the adjudicator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_review import read_labels  # noqa: E402
from numguard.models.agreement import kappa  # noqa: E402
from numguard.models.evaluate import assemble  # noqa: E402
from numguard.models.primary import aligner_detection, error_rates, primary, recall_by_axis  # noqa: E402


def frame(labels: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({"item_id": list(labels), "label": list(labels.values()), "confidence": 3})


def by_generator(df: pd.DataFrame, population: dict[str, dict[str, int]], n_boot: int) -> dict[str, Any]:
    """Error rates with all prompts of a generator taken together."""
    n: dict[str, int] = {}
    for run, v in population.items():
        n[run.split("|")[0]] = n.get(run.split("|")[0], 0) + v["summaries"]
    return error_rates(df.assign(run_id=df["run_id"].str.split("|").str[0]), n, n_boot)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    sample = json.loads((ROOT / f"labeling/sample/{a.batch}.json").read_text())
    items = pd.DataFrame(sample["items"])
    ref = json.loads((ROOT / f"artifacts/results/reference_{a.batch}.json").read_text())
    d = ROOT / "artifacts/judges"
    judges = {
        f"judge_{k}": {i: x["label"] for i, x in read_labels(d / f"{a.batch}__judge_{k}.jsonl").items()}
        for k in (1, 2)
    }
    adj = {i: x["label"] for i, x in read_labels(d / f"{a.batch}__adjudicator.jsonl").items()}
    en = pd.read_parquet(
        ROOT / sample["spans_dir"] / "spans_en.parquet",
        columns=["rcept_no", "run_id", "start", "end", "status"],
    )
    jf = {k: frame(v) for k, v in judges.items()}
    df = assemble(items, frame(ref["items"]), jf, en)
    if df["aligner"].isna().any() or df["human"].isna().any():
        raise SystemExit("spans without an aligner status or a reference label")
    ext = ref["items_extended"]
    alt = {
        "extended": ext,
        "extended_derived_ok": ext | dict.fromkeys(ref["derived_arithmetic_right"], "correct"),
    }
    versions: dict[str, Any] = {}
    for name, labels in alt.items():
        x = assemble(items, frame(labels), jf, en)
        versions[name] = {
            "n_errors": int(x["gold_err"].sum()),
            "labels": x["human"].value_counts().to_dict(),
            "primary": primary(x, sample["population"], n_boot=a.n_boot),
            "by_generator": by_generator(x, sample["population"], a.n_boot),
            "recall_by_axis": recall_by_axis(x, ["aligner_err", "judge_1_err", "judge_2_err"], a.n_boot),
        }
    res: dict[str, Any] = {
        "batch": a.batch,
        "reference": ref["kind"],
        "review": {k: ref[k] for k in ("check", "judges", "audit", "extended")},
        "development_data": sample["filings_set"] != "mitigation",
        "n_items": len(df),
        "n_filings": int(df["rcept_no"].nunique()),
        "n_errors": int(df["gold_err"].sum()),
        "n_ambiguous": int((df["human"] == "ambiguous").sum()),
        "labels": df["human"].value_counts().to_dict(),
        "primary": primary(df, sample["population"], n_boot=a.n_boot),
        "by_generator": by_generator(df, sample["population"], a.n_boot),
        "recall_by_axis": recall_by_axis(df, ["aligner_err", "judge_1_err", "judge_2_err"], a.n_boot),
        "judges_descriptive": {
            j: {
                **aligner_detection(df.assign(aligner_err=df[f"{j}_err"]), a.n_boot),
                "kappa_error": kappa(df["gold_err"], df[f"{j}_err"]),
            }
            for j in ("judge_1", "judge_2")
        },
        "with_extended_review": versions["extended"],
        "extended_and_derived_not_errors": versions["extended_derived_ok"],
        "sensitivity_aligner": {
            "gpt_judge_as_reference": aligner_detection(assemble(items, jf["judge_2"], {}, en), a.n_boot),
            "adjudicator_before_review": aligner_detection(assemble(items, frame(adj), {}, en), a.n_boot),
        },
    }
    out = ROOT / "artifacts/results" / f"ref_eval_{a.batch}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
