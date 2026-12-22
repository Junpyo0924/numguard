"""Phase 4 — LLM judges on a labeling batch (one call per filing × summary, every sampled span judged).

Judges are NOT gold: their accuracy is measured against the owner's labels. To keep the human labels
independent, this script prints only counts (calls, parse failures, spend), never the judges' labels.

Usage:
  python scripts/run_judges.py --batch batch1 --judge judge_2 --dry-run
  python scripts/run_judges.py --batch batch1 --judge judge_1 --workers 1 --cooldown 3
Output: artifacts/judges/<batch>__<judge>.jsonl (one row per summary; failed rows are retried on the next run)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numguard.generate.client import BudgetExceeded, LLMClient, LLMRequest, estimate_tokens  # noqa: E402
from numguard.generate.patterns import SOURCE_CAP, parse_json_output  # noqa: E402
from numguard.io import load_generations  # noqa: E402
from numguard.labels import JUDGE_LABELS  # noqa: E402
from numguard.parse.en import summary_text  # noqa: E402

OUT = ROOT / "artifacts/judges"
MAX_TOKENS = 4000
OUT_TOKENS_PER_SPAN = 40  # '{"span": "e12", "label": "metric_attribution_error", "confidence": 3}, '


def sentence_around(text: str, s: int, e: int) -> str:
    """The sentence (or bullet line) holding the span, with the span marked ⟦…⟧."""
    left = max(text.rfind("\n", 0, s), *(text.rfind(p, 0, s) for p in (". ", "; ")))
    left = 0 if left < 0 else left + 1
    rights = [i for i in (text.find("\n", e), text.find(". ", e), text.find("; ", e)) if i >= 0]
    right = min(rights) + 1 if rights else len(text)
    return re.sub(r"\s+", " ", f"{text[left:s]}⟦{text[s:e]}⟧{text[e:right]}").strip()


def units(batch: str) -> list[dict[str, Any]]:
    items = json.loads((ROOT / "labeling/sample" / f"{batch}.json").read_text())["items"]
    gens = load_generations().set_index(["rcept_no", "run_id"])
    by_unit: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in items:
        by_unit.setdefault((it["rcept_no"], it["run_id"]), []).append(it)
    out = []
    for (rid, run), its in by_unit.items():
        g = gens.loc[(rid, run)]
        en_text, _ = summary_text(g["headline"], g["summary"], json.loads(g["full_json"]))
        spans = []
        for n, it in enumerate(sorted(its, key=lambda x: x["en_start"])):
            s, e = int(it["en_start"]), int(it["en_end"])
            spans.append(
                {
                    "sid": f"e{n}",
                    "item_id": it["item_id"],
                    "text": en_text[s:e],
                    "sent": sentence_around(en_text, s, e),
                }
            )
        out.append({"rcept_no": rid, "run_id": run, "en_text": en_text, "spans": spans})
    return out


def build(u: dict[str, Any], ko_text: str, prompt: dict[str, Any]) -> tuple[str, str]:
    lines = "\n".join(f"{x['sid']} | {x['text']} | {x['sent']}" for x in u["spans"])
    user = prompt["user"].format(spans=lines, summary=u["en_text"], source=ko_text[:SOURCE_CAP])
    return prompt["system"], user


def judge_one(
    client: LLMClient, m: dict[str, Any], judge: str, pv: str, u: dict[str, Any], sysm: str, user: str
) -> dict[str, Any]:
    base = {
        "rcept_no": u["rcept_no"],
        "run_id": u["run_id"],
        "judge": judge,
        "model_id": m["model_id"],
        "prompt_version": pv,
        "n_spans": len(u["spans"]),
    }
    try:
        r = client.call(
            LLMRequest(
                m["provider"],
                m["model_id"],
                sysm,
                user,
                pv,
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                json_mode=True,
                tags={"experiment": "judges", "role": judge, "rcept_no": u["rcept_no"]},
            )
        )
        obj = parse_json_output(r.text)
        got = {str(x.get("span")): x for x in obj.get("labels") or [] if isinstance(x, dict)}
        labels = []
        for sp in u["spans"]:
            x = got.get(sp["sid"])
            lab = str(x.get("label")) if x else None
            conf = x.get("confidence") if x else None
            labels.append(
                {
                    "item_id": sp["item_id"],
                    "label": lab if lab in JUDGE_LABELS else None,
                    "raw_label": lab,
                    "confidence": conf if conf in (1, 2, 3) else None,
                }
            )
        n_missing = sum(1 for x in labels if x["label"] is None)
        return {
            **base,
            "ok": n_missing == 0,
            "n_missing_or_invalid": n_missing,
            "labels": labels,
            "cost_usd": r.cost_usd,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "latency_s": r.latency_s,
            **({} if n_missing == 0 else {"error": f"{n_missing} spans missing or invalid"}),
        }
    except BudgetExceeded:
        raise
    except Exception as e:  # malformed output and provider errors are recorded, retried next run
        return {**base, "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--judge", required=True, choices=["judge_1", "judge_2"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cooldown", type=float, default=0.0)
    a = ap.parse_args()

    m = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["roles"][a.judge]
    prompt = yaml.safe_load((ROOT / "configs/prompts/judge.yaml").read_text())
    pv = str(prompt["version"])
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    us = units(a.batch)
    if a.limit:
        us = us[: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.batch}__{a.judge}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            if d.get("ok"):
                done.add((d["rcept_no"], d["run_id"]))
    todo = [u for u in us if (u["rcept_no"], u["run_id"]) not in done]

    client = LLMClient()
    msgs = [build(u, texts[u["rcept_no"]], prompt) for u in todo]
    tin = sum(estimate_tokens(s) + estimate_tokens(x) for s, x in msgs)
    tout = sum(50 + OUT_TOKENS_PER_SPAN * len(u["spans"]) for u in todo)
    free = m["provider"] in client.FREE_PROVIDERS
    est = 0.0 if free else client.prices[m["model_id"]].cost(tin, tout) * client.mult
    print(
        f"{a.judge} {m['model_id']} {a.batch}: {len(todo)} calls ({len(done)} done), "
        f"{sum(len(u['spans']) for u in todo)} spans, ~{tin:,} in / ~{tout:,} out tokens, "
        f"est ${est:.2f}; spent ${client.spent():.2f} of cap ${client.cap:.2f}"
    )
    if a.dry_run or not todo:
        return
    if client.spent() + est > client.cap:
        print("GATE C: estimate exceeds remaining budget — not running.")
        sys.exit(2)
    from numguard.generate.providers import default_transports

    client.transports = default_transports()
    lock = threading.Lock()
    n = 0
    t0 = time.time()

    def work(i: int) -> None:
        nonlocal n
        rec = judge_one(client, m, a.judge, pv, todo[i], *msgs[i])
        if a.cooldown:
            time.sleep(a.cooldown)
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(
                    f"{a.judge} {n}/{len(todo)} {time.time() - t0:.0f}s spent=${client.spent():.2f}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for fut in [ex.submit(work, i) for i in range(len(todo))]:
            fut.result()


if __name__ == "__main__":
    main()
