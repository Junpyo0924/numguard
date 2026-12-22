"""Local labeling app (Gate B). Run: `make label-app` → http://127.0.0.1:8765/?batch=batch1

Blind by design: the browser never receives the generator, prompt pattern, aligner status, stratum or
inclusion weight. It shows the Korean source with a *suggested* source location and the English summary
with the span to judge. Labels autosave to labeling/labels/<batch>.jsonl (append-only; last write wins).

Pace guard (optional): label keys can stay locked for N seconds after each item appears (`&min=N` in the
URL; default 0 since 2026-12-22, owner decision), the same for every item; each label records `dwell_ms`.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from numguard.io import load_generations
from numguard.labels import SCHEMA_VERSION, SPAN_LABEL_DEFS, SPAN_LABELS
from numguard.parse.en import summary_text

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "labeling" / "sample"
LABELS = ROOT / "labeling" / "labels"

app = FastAPI(title="NumGuard labeling")


@lru_cache(maxsize=8)
def _read_batch(path: str, mtime_ns: int) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(Path(path).read_text())
    return d


def batch(name: str) -> dict[str, Any]:
    p = SAMPLE / f"{name}.json"
    if not p.exists():
        raise HTTPException(404, f"no batch {name}")
    return _read_batch(str(p), p.stat().st_mtime_ns)  # a replaced sample file is picked up at once


def token(it: dict[str, Any]) -> str:
    """Opaque item id for the browser: proves a label belongs to the item shown, reveals nothing about it."""
    return hashlib.sha256(it["item_id"].encode()).hexdigest()[:12]


def _checked_item(batch_name: str, idx: int, tok: str | None) -> dict[str, Any]:
    items = batch(batch_name)["items"]
    if not 0 <= idx < len(items) or (tok is not None and tok != token(items[idx])):
        raise HTTPException(409, "the item on screen is not the item at this position; reload the page")
    it: dict[str, Any] = items[idx]
    return it


@lru_cache(maxsize=2)
def sources(spans_dir: str = "data/interim") -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Source texts, summaries and Korean spans; spans come from the batch's own build (`spans_dir`)."""
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    gens = load_generations().set_index(["rcept_no", "run_id"])
    ko = pd.read_parquet(
        ROOT / spans_dir / "spans_ko.parquet", columns=["rcept_no", "span_id", "start", "end"]
    )
    return texts, gens, ko.set_index(["rcept_no", "span_id"])


def _labels_path(b: str) -> Path:
    LABELS.mkdir(parents=True, exist_ok=True)
    return LABELS / f"{b}.jsonl"


def current_labels(b: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    spans: dict[str, dict[str, Any]] = {}
    filings: dict[str, dict[str, Any]] = {}
    p = _labels_path(b)
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            (filings if r.get("kind") == "filing" else spans)[r["key"]] = r
    return spans, filings


def _filing_key(it: dict[str, Any]) -> str:
    return f"{it['rcept_no']}|{it['run_id']}"


@app.get("/api/schema")
def schema() -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "labels": [{"name": d.name, "key": d.key, "axis": d.axis, "ko": d.ko} for d in SPAN_LABEL_DEFS],
    }


@app.get("/api/item/{idx}")
def item(idx: int, batch_name: str = "batch1") -> dict[str, Any]:
    b = batch(batch_name)
    items = b["items"]
    if not 0 <= idx < len(items):
        raise HTTPException(404)
    it = items[idx]
    texts, gens, ko = sources(b.get("spans_dir", "data/interim"))
    g = gens.loc[(it["rcept_no"], it["run_id"])]
    en_text, _ = summary_text(g["headline"], g["summary"], json.loads(g["full_json"]))
    cand = None
    if it.get("ko_candidate") and (it["rcept_no"], it["ko_candidate"]) in ko.index:
        r = ko.loc[(it["rcept_no"], it["ko_candidate"])]
        cand = [int(r["start"]), int(r["end"])]
    spans, filings = current_labels(batch_name)
    fk = _filing_key(it)
    first_of_filing = idx == 0 or _filing_key(items[idx - 1]) != fk
    n_in_filing = sum(1 for x in items if _filing_key(x) == fk)
    pos_in_filing = sum(1 for x in items[:idx] if _filing_key(x) == fk) + 1
    todo = [i for i, x in enumerate(items) if x["item_id"] not in spans]
    return {
        "idx": idx,
        "token": token(it),
        "next_unlabeled": next((i for i in todo if i > idx), todo[0] if todo else None),
        "total": len(items),
        "n_labeled": sum(1 for x in items if x["item_id"] in spans),
        "rcept_no": it["rcept_no"],
        "ko_text": texts[it["rcept_no"]],
        "ko_candidate": cand,
        "en_text": en_text,
        "en_span": [it["en_start"], it["en_end"]],
        "label": spans.get(it["item_id"]),
        "filing_label": filings.get(fk),
        "first_of_filing": first_of_filing,
        "pos_in_filing": pos_in_filing,
        "n_in_filing": n_in_filing,
    }


class SpanLabel(BaseModel):
    batch: str
    idx: int
    label: str
    confidence: int
    note: str = ""
    token: str | None = None
    dwell_ms: int | None = None  # time from the item appearing to the label key (labeling-pace QA)


class FilingLabel(BaseModel):
    batch: str
    idx: int
    key_figure_omitted: bool
    token: str | None = None


@app.post("/api/label")
def save_label(x: SpanLabel) -> dict[str, Any]:
    if x.label not in SPAN_LABELS or x.confidence not in (1, 2, 3):
        raise HTTPException(400, "bad label")
    it = _checked_item(x.batch, x.idx, x.token)
    rec = {
        "kind": "span",
        "key": it["item_id"],
        "label": x.label,
        "schema": SCHEMA_VERSION,
        "confidence": x.confidence,
        "note": x.note,
        "dwell_ms": x.dwell_ms,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with _labels_path(x.batch).open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.post("/api/filing_label")
def save_filing_label(x: FilingLabel) -> dict[str, Any]:
    it = _checked_item(x.batch, x.idx, x.token)
    rec = {
        "kind": "filing",
        "key": _filing_key(it),
        "key_figure_omitted": x.key_figure_omitted,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with _labels_path(x.batch).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "index.html").read_text()
