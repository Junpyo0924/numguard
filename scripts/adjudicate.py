"""Evidence-based reference labels for a batch (docs/analysis_plan.md, 2026-12-22 amendment).

Every sampled span is labeled by the adjudicator model with a quote from the filing; code checks that quotes
exist and that the arithmetic fits the label. These are NOT human labels. Prints counts only.

  python scripts/adjudicate.py --batch batch2_heldout [--dry-run] [--cooldown 2]
Output: artifacts/judges/<batch>__adjudicator.jsonl (one row per summary; failed rows retried on the next run)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from numguard.generate.client import LLMClient, LLMRequest  # noqa: E402
from numguard.generate.patterns import SOURCE_CAP, parse_json_output  # noqa: E402
from numguard.labels import JUDGE_LABELS  # noqa: E402
from numguard.models.evidence import problems  # noqa: E402
from run_judges import build, units  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cooldown", type=float, default=2.0)
    a = ap.parse_args()
    m = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["roles"]["adjudicator"]
    prompt = yaml.safe_load((ROOT / "configs/prompts/adjudicate.yaml").read_text())
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    out = ROOT / "artifacts/judges" / f"{a.batch}__adjudicator.jsonl"
    done = set()
    for line in out.read_text().splitlines() if out.exists() else []:
        r = json.loads(line)
        if r["ok"]:
            done.add((r["rcept_no"], r["run_id"]))
    todo = [u for u in units(a.batch) if (u["rcept_no"], u["run_id"]) not in done]
    todo = todo[: a.limit] if a.limit else todo
    cut = sum(len(texts[u["rcept_no"]]) > SOURCE_CAP for u in todo)
    print(f"{m['model_id']} {a.batch}: {len(todo)} calls ({len(done)} done), {cut} sources cut at the cap")
    if a.dry_run or not todo:
        return
    from numguard.generate.providers import default_transports

    client = LLMClient()
    client.transports = default_transports()
    seen: Counter[str] = Counter()
    for i, u in enumerate(todo, 1):
        src = texts[u["rcept_no"]][:SOURCE_CAP]
        sysm, user = build(u, src, prompt)
        row = {"rcept_no": u["rcept_no"], "run_id": u["run_id"], "model_id": m["model_id"],
               "prompt_version": prompt["version"]}  # fmt: skip
        try:
            tags = {"experiment": "adjudication", "role": "adjudicator", "rcept_no": u["rcept_no"]}
            resp = client.call(
                LLMRequest(m["provider"], m["model_id"], sysm, user, prompt["version"], temperature=0.0,
                           max_tokens=8000, json_mode=True, tags=tags)
            )  # fmt: skip
            got = {str(x.get("span")): x for x in parse_json_output(resp.text).get("labels") or []}
            labels = []
            for sp in u["spans"]:
                x = got.get(sp["sid"], {})
                rec = {k: x.get(k) for k in ("label", "quote", "unit_quote", "source_value", "confidence")}
                bad = problems(sp["text"], rec, src) if rec["label"] in JUDGE_LABELS else ["no valid label"]
                labels.append({"item_id": sp["item_id"], **rec, "problems": bad})
                seen["review" if bad else "passes checks"] += 1
            row |= {"ok": all(x["problems"] != ["no valid label"] for x in labels), "labels": labels}
        except Exception as e:  # recorded and retried on the next run
            row |= {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            seen["failed calls"] += 1
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} {dict(seen)}", flush=True)
        time.sleep(a.cooldown)


if __name__ == "__main__":
    main()
