"""Phase 1 ingest: read-only copy of Seoul Tape files into data/raw/*.parquet with a manifest.

Never writes anything under the kmarket folder. Never reads .env.
Usage: uv run python scripts/ingest.py --kmarket ~/dev/kmarket
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

SOURCES = {
    "translations": "data/translations.json",
    "doc_text": "data/cache/doc_text.json",
    "verify": "data/verify.json",
    "companies": "data/companies.json",
    "live": "data/live.json",
    "rejected": "data/translations_rejected.json",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> Any:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmarket", type=Path, default=Path.home() / "dev" / "kmarket")
    ap.add_argument("--force", action="store_true", help="replace the existing snapshot")
    a = ap.parse_args()
    if (RAW / "manifest.json").exists() and not a.force:
        raise SystemExit("data/raw already holds the 2026-12-14 snapshot every result uses; not replacing it")
    km: Path = a.kmarket.expanduser()
    RAW.mkdir(parents=True, exist_ok=True)

    files = {k: km / v for k, v in SOURCES.items()}
    weekly = sorted((km / "data" / "weekly").glob("*.json"))
    manifest: dict[str, Any] = {"source_root": "~/dev/kmarket", "inputs": {}, "outputs": {}}
    for k, p in [*files.items(), *((f"weekly/{w.name}", w) for w in weekly)]:
        manifest["inputs"][k] = {
            "path": str(p.relative_to(km)),
            "sha256": sha256(p),
            "bytes": p.stat().st_size,
        }

    # ---- filing metadata (union of company pages, weekly notable filings, live feed)
    meta: dict[str, dict[str, Any]] = {}
    comp = load(files["companies"])
    for c in comp["companies"]:
        base = {
            "corp_code": c["corp_code"],
            "stock_code": c["code"],
            "corp_name_ko": c["name_ko"],
            "corp_name_en": c["name_en"],
            "top100_rank": int(c["rank"]),
        }
        for f in c["filings"]:
            row = {**base, "rcept_no": f["rcept_no"], "report_nm": f["report_nm"], "category": f["category"]}
            meta.setdefault(f["rcept_no"], {**row, "meta_source": "companies", "amendment_of": None})
            if f.get("corrected"):
                cr = f["corrected"]["rcept_no"]
                meta[cr] = {
                    **row,
                    "rcept_no": cr,
                    "meta_source": "companies_corrected",
                    "amendment_of": f["rcept_no"],
                }
    texts_weekly: dict[str, str] = {}
    for w in weekly:
        for f in load(w).get("notable_filings", []):
            if f.get("text_ko"):
                texts_weekly.setdefault(f["rcept_no"], f["text_ko"])
            meta.setdefault(
                f["rcept_no"],
                {
                    "rcept_no": f["rcept_no"],
                    "report_nm": f["report_nm"],
                    "category": f["category"],
                    "corp_code": f.get("corp_code"),
                    "stock_code": f.get("stock_code"),
                    "corp_name_ko": f.get("corp_name"),
                    "corp_name_en": f.get("name_en"),
                    "top100_rank": None,
                    "meta_source": "weekly",
                    "amendment_of": None,
                },
            )
    for f in load(files["live"]).get("items", []):
        meta.setdefault(
            f["rcept_no"],
            {
                "rcept_no": f["rcept_no"],
                "report_nm": f["report_nm"],
                "category": f["category"],
                "corp_code": f.get("corp_code"),
                "stock_code": f.get("stock_code"),
                "corp_name_ko": f.get("corp_name"),
                "corp_name_en": f.get("name_en"),
                "top100_rank": None,
                "meta_source": "live",
                "amendment_of": None,
            },
        )

    trs: dict[str, Any] = load(files["translations"])
    doc = load(files["doc_text"])
    ver = load(files["verify"])

    # ---- filings: one row per filing that has an English summary (the study population)
    rows = []
    for rid in trs:
        m = meta.get(rid, {"rcept_no": rid, "meta_source": "missing", "amendment_of": None})
        rows.append({**m, "rcept_no": rid, "rcept_dt": rid[:8]})
    filings = pd.DataFrame(rows)
    filings["rcept_dt"] = pd.to_datetime(filings["rcept_dt"], format="%Y%m%d")
    filings["top100_rank"] = filings["top100_rank"].astype("Int64")

    # ---- Korean source texts
    trows = []
    for rid in trs:
        if rid in doc and doc[rid].get("v"):
            trows.append({"rcept_no": rid, "text_ko": doc[rid]["v"], "text_source": "doc_text_cache"})
        elif rid in texts_weekly:
            trows.append({"rcept_no": rid, "text_ko": texts_weekly[rid], "text_source": "weekly"})
    texts = pd.DataFrame(trows)

    # ---- English summaries (production generator)
    srows = []
    for rid, t in trs.items():
        srows.append(
            {
                "rcept_no": rid,
                "generator": "seoultape_prod",
                "prompt_version": "kmarket_translate_v1",
                "headline": t.get("headline", ""),
                "summary": t.get("summary", ""),
                "full_json": json.dumps(t.get("full", []), ensure_ascii=False),
                "n_full_items": len(t.get("full", [])),
                "partial": bool(t.get("partial", False)),
            }
        )
    summaries = pd.DataFrame(srows)

    vrows = [
        {
            "rcept_no": rid,
            "ok": v.get("ok"),
            "bad_json": json.dumps(v.get("bad", []), ensure_ascii=False),
            "n_bad": len(v.get("bad", [])),
            "n_style": len(v.get("style", [])),
        }
        for rid, v in ver.items()
    ]
    verifier = pd.DataFrame(vrows)

    rej = load(files["rejected"])
    rrows = [
        {
            "rcept_no": rid,
            "attempt": i + 1,
            "bad_json": json.dumps(h["bad"], ensure_ascii=False),
            "headline": h["headline"],
        }
        for rid, r in rej.items()
        for i, h in enumerate(r["history"])
    ]
    rejected = pd.DataFrame(rrows)

    for name, df in [
        ("filings", filings),
        ("texts", texts),
        ("summaries", summaries),
        ("verifier", verifier),
        ("rejected", rejected),
    ]:
        out = RAW / f"{name}.parquet"
        df.to_parquet(out, index=False)
        manifest["outputs"][name] = {
            "path": str(out.relative_to(ROOT)),
            "rows": len(df),
            "sha256": sha256(out),
        }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    # A copy without hashes of raw text is safe to commit
    (ROOT / "artifacts" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "results" / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2))
    for k, v in manifest["outputs"].items():
        print(f"{k:10s} {v['rows']:6d} rows")


if __name__ == "__main__":
    main()
