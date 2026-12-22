"""Phase 9 (aligner + legacy part): inject synthetic numeric errors into production summaries and
measure detection recall per mutation type.

Only spans the aligner currently supports are mutated (one random span per mutation type per filing),
so the clean baseline is "no flag" for both detectors (the legacy verifier passes every production
summary). Output: artifacts/results/mutation_test.json and mutation_items.csv (ids + short surfaces).

  uv run python scripts/mutation_test.py [--workers 10]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from numguard.align.aligner import SUPPORTED, align
from numguard.baselines.legacy_verify import legacy_check
from numguard.mutate import MUTATORS, NEG_WORDS
from numguard.parse.en import parse_en, summary_text
from numguard.parse.ko import parse_ko
from numguard.pipeline import ENGINE_VERSION, filing_date_from_rcept

ROOT = Path(__file__).resolve().parent.parent
SEED = 99


def mutate_parts(
    parts: list[str], segs: list[tuple[int, int, str]], sp: Any, kind: str
) -> tuple[list[str], int] | None:
    seg_i = next(i for i, (a, b, _) in enumerate(segs) if a <= sp.start < b)
    a = segs[seg_i][0]
    part = parts[seg_i]
    s, e = sp.start - a, sp.end - a
    surface = part[s:e]
    if kind == "sign_flip" and sp.neg_cue:
        before = part[max(0, s - 32) : s]
        for w, pos in NEG_WORDS.items():
            m = list(re.finditer(rf"\b{re.escape(w)}\b", before, re.I))
            if m:
                k = m[-1]
                nb = before[: k.start()] + pos + before[k.end() :]
                new_part = part[: max(0, s - 32)] + nb + part[s:]
                return [*parts[:seg_i], new_part, *parts[seg_i + 1 :]], len(new_part) - len(part)
        return None
    new = MUTATORS[kind](sp, surface)
    if new is None or new == surface:
        return None
    return [*parts[:seg_i], part[:s] + new + part[e:], *parts[seg_i + 1 :]], 0


def work(job: tuple[str, str, str, str, list[str], str]) -> list[dict[str, Any]]:
    rid, ko_text, headline, summary, full, title = job
    fd = filing_date_from_rcept(rid)
    rng = random.Random(f"{SEED}|{rid}")
    ks = parse_ko(ko_text, fd, id_prefix="k")
    parts = [headline, summary, *full]
    en, segs = summary_text(headline, summary, full)
    es = parse_en(en, fd, segments=segs)
    al = {a.en_span_id: a for a in align(ks, es, ko_text, en)}
    supported = [s for s in es if al[s.span_id].status in SUPPORTED]
    out = []
    for kind in MUTATORS:
        cands = supported[:]
        rng.shuffle(cands)
        for sp in cands:
            mp = mutate_parts(parts, segs, sp, kind)
            if mp is None:
                continue
            new_parts, shift = mp
            pos = sp.start + shift
            h2, s2, f2 = new_parts[0], new_parts[1], new_parts[2:]
            en2, segs2 = summary_text(h2, s2, f2)
            es2 = parse_en(en2, fd, segments=segs2)
            al2 = {a.en_span_id: a for a in align(ks, es2, ko_text, en2)}
            # the mutated span is the one covering the original start position (offsets shift only after it)
            hit = [x for x in es2 if x.start <= pos < x.end]
            status = al2[hit[0].span_id].status.value if hit else "not_parsed"
            any_flag = any(a.status not in SUPPORTED for a in al2.values())
            base_flags = {k for k, a in al.items() if a.status not in SUPPORTED}
            new_flag_elsewhere = sum(a.status not in SUPPORTED for a in al2.values()) > len(base_flags)
            leg = legacy_check(h2, s2, f2, ko_text, title)
            out.append(
                {
                    "rcept_no": rid,
                    "kind": kind,
                    "qtype": sp.primary.qtype.value,
                    "before": sp.text[:30],
                    "after": (hit[0].text[:30] if hit else ""),
                    "aligner_span_status": status,
                    "aligner_span_detected": status not in ("exact", "within_rounding"),
                    "aligner_filing_detected": bool(any_flag and new_flag_elsewhere),
                    "legacy_filing_detected": bool(leg),
                }
            )
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument(
        "--include-heldout",
        action="store_true",
        help="also mutate the 163 held-out mitigation filings (never for engine development)",
    )
    a = ap.parse_args()
    heldout = set(json.loads((ROOT / "artifacts/results/generation_design.json").read_text())["mitigation"])
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    summ = pd.read_parquet(ROOT / "data/raw/summaries.parquet").set_index("rcept_no")
    titles = pd.read_parquet(ROOT / "data/raw/filings.parquet").set_index("rcept_no")["report_nm"]
    jobs = [
        (
            rid,
            texts[rid],
            r.headline,
            r.summary,
            json.loads(r.full_json),
            str(titles.get(rid)) if pd.notna(titles.get(rid)) else "",
        )
        for rid, r in summ.iterrows()
        if a.include_heldout or rid not in heldout  # docs/decisions.md 2026-12-15
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(work, jobs, chunksize=4):
            rows += r
    df = pd.DataFrame(rows)
    res: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "n_filings": len(jobs),
        "heldout_excluded": not a.include_heldout,
        "seed": SEED,
        "context_backend": "lexical",
        "by_kind": {},
    }
    for kind, g in df.groupby("kind"):
        res["by_kind"][kind] = {
            "n": len(g),
            "aligner_span_recall": round(float(g.aligner_span_detected.mean()), 4),
            "aligner_filing_recall": round(float(g.aligner_filing_detected.mean()), 4),
            "legacy_filing_recall": round(float(g.legacy_filing_detected.mean()), 4),
            "aligner_status": g.aligner_span_status.value_counts().to_dict(),
        }
    res["overall"] = {
        "n": len(df),
        "aligner_span_recall": round(float(df.aligner_span_detected.mean()), 4),
        "aligner_filing_recall": round(float(df.aligner_filing_detected.mean()), 4),
        "legacy_filing_recall": round(float(df.legacy_filing_detected.mean()), 4),
    }
    out = ROOT / "artifacts/results"
    (out / "mutation_test.json").write_text(json.dumps(res, indent=2))
    df.to_csv(out / "mutation_items.csv", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
