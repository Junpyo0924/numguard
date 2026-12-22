"""Phase 2 batch: parse + align every (filing, generation) pair.

Inputs : data/raw/{texts,summaries}.parquet, artifacts/generations/*.jsonl (Phase 3 outputs, optional)
Outputs: data/interim/spans_ko.parquet, spans_en.parquet, generations.parquet, text_stats.parquet
Usage  : uv run python scripts/build_spans.py [--embed] [--workers 8] [--limit N] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from numguard.align.context import DEFAULT_MODEL, STEncoder
from numguard.io import load_generations
from numguard.parse.ko import parse_ko
from numguard.pipeline import (
    ENGINE_VERSION,
    check_texts,
    en_span_records,
    filing_date_from_rcept,
    ko_span_records,
)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
GEN_DIR = ROOT / "artifacts" / "generations"


def text_stats(rid: str, text: str, ko_recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(ko_recs)
    return {
        "rcept_no": rid,
        "text_len": len(text),
        "n_ko_spans": n,
        "numeric_density": n / max(len(text), 1) * 1000,
        "table_share": sum(r["in_table"] for r in ko_recs) / n if n else 0.0,
        "n_unit_headers": len(re.findall(r"단위\s*[:：]", text)),
        "n_distinct_unit_headers": len(set(re.findall(r"단위\s*[:：]\s*([^\s)]{1,12})", text))),
        "has_triangle": "△" in text,
        "n_scale_word_spans": sum(r["scale_words"] for r in ko_recs),
    }


def _work(
    args: tuple[str, str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rid, text, gens = args
    fd = filing_date_from_rcept(rid)
    ks = parse_ko(text, fd, id_prefix="k")
    ko_recs = ko_span_records(ks, rcept_no=rid)
    en_recs: list[dict[str, Any]] = []
    for g in gens:
        res = check_texts(text, g["headline"], g["summary"], json.loads(g["full_json"]), fd, ko_spans=ks)
        en_recs += en_span_records(res, rcept_no=rid, run_id=g["run_id"])
    return ko_recs, en_recs, text_stats(rid, text, ko_recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="add multilingual-embedding context similarity")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--out",
        type=Path,
        default=INTERIM,
        help="output folder (default data/interim; use another folder for regression runs so the "
        "labeling app's frozen span ids are not overwritten)",
    )
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing build")
    a = ap.parse_args()
    out_dir: Path = a.out
    if (out_dir / "spans_en.parquet").exists() and not a.force:
        raise SystemExit(f"{out_dir} already holds a build (label batches point at it); use another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = pd.read_parquet(RAW / "texts.parquet").set_index("rcept_no")["text_ko"]
    gens = load_generations()
    by_rid: dict[str, list[dict[str, Any]]] = {}
    for r in gens.to_dict("records"):
        by_rid.setdefault(r["rcept_no"], []).append(r)
    rids = [r for r in texts.index if r in by_rid]
    if a.limit:
        rids = rids[: a.limit]
    t0 = time.time()
    ko_all: list[dict[str, Any]] = []
    en_all: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    if a.embed:
        enc = STEncoder(DEFAULT_MODEL, cache_dir=ROOT / "artifacts" / "cache" / "emb")
        for i, rid in enumerate(rids):
            fd = filing_date_from_rcept(rid)
            ks = parse_ko(texts[rid], fd, id_prefix="k")
            kr = ko_span_records(ks, rcept_no=rid)
            ko_all += kr
            stats.append(text_stats(rid, texts[rid], kr))
            for g in by_rid[rid]:
                res = check_texts(
                    texts[rid],
                    g["headline"],
                    g["summary"],
                    json.loads(g["full_json"]),
                    fd,
                    encoder=enc,
                    ko_spans=ks,
                )
                en_all += en_span_records(res, rcept_no=rid, run_id=g["run_id"])
            if i % 50 == 0:
                print(f"{i}/{len(rids)} {time.time() - t0:.0f}s", flush=True)
    else:
        jobs = [(rid, texts[rid], by_rid[rid]) for rid in rids]
        with ProcessPoolExecutor(a.workers) as ex:
            for kr, er, st in ex.map(_work, jobs, chunksize=4):
                ko_all += kr
                en_all += er
                stats.append(st)
    ko = pd.DataFrame(ko_all)
    en = pd.DataFrame(en_all)
    en["engine_version"] = ENGINE_VERSION
    en["context_backend"] = f"lexical+{DEFAULT_MODEL}" if a.embed else "lexical"
    ko.to_parquet(out_dir / "spans_ko.parquet", index=False)
    en.to_parquet(out_dir / "spans_en.parquet", index=False)
    gens.drop(columns=["headline", "summary", "full_json"]).to_parquet(
        out_dir / "generations.parquet", index=False
    )
    pd.DataFrame(stats).to_parquet(out_dir / "text_stats.parquet", index=False)
    print(
        f"ko spans {len(ko):,}  en spans {len(en):,}  runs {gens.run_id.nunique()}  {time.time() - t0:.0f}s"
    )
    print(en.groupby("status").size().to_string())


if __name__ == "__main__":
    main()
