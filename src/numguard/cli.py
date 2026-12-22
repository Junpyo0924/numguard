"""Command line interface.

  numguard check --source ko.txt --summary en.txt [--date 2026-10-27] [--json]

``--summary`` accepts plain text or a JSON object with headline / summary / full.
The decision uses the deterministic aligner only: the risk model tested on the reference labels did not beat
it (RESULTS.md, 2026-12-22), and no guarantee is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from numguard.align.aligner import SUPPORTED
from numguard.pipeline import ENGINE_VERSION, check_texts

LIMIT = "Checks figures against the source, not whose, which item or which period they belong to."


def _read_summary(p: Path) -> tuple[str, str, list[str]]:
    t = p.read_text()
    try:
        d = json.loads(t)
        if isinstance(d, dict):
            return str(d.get("headline", "")), str(d.get("summary", "")), [str(x) for x in d.get("full", [])]
    except json.JSONDecodeError:
        pass
    return "", t, []


def check(
    source: str, headline: str, summary: str, full: list[str], filing_date: date | None
) -> dict[str, Any]:
    res = check_texts(source, headline, summary, full, filing_date)
    by = {a.en_span_id: a for a in res.alignments}
    spans = []
    for s in res.en_spans:
        a = by[s.span_id]
        p = s.primary
        spans.append(
            {
                "span_id": s.span_id,
                "text": s.text,
                "segment": s.segment,
                "qtype": p.qtype.value,
                "value": format(p.value, "f") if p.key is None else p.key,
                "currency": p.currency,
                "status": a.status.value,
                "residual": a.residual,
                "source_text": next((k.text for k in res.ko_spans if k.span_id == a.best_candidate_id), None),
                "risk": None,
                "flag": a.status not in SUPPORTED,
            }
        )
    flagged = sum(1 for x in spans if x["flag"])
    return {
        "engine_version": ENGINE_VERSION,
        "n_spans": len(spans),
        "n_flagged": flagged,
        "action": "review" if flagged else "publish",
        "decision_rule": "aligner flag",
        "guarantee": "none",
        "limit": LIMIT,
        "spans": spans,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="verify every number in an English summary against a Korean source")
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--summary", type=Path, required=True)
    c.add_argument(
        "--date", type=date.fromisoformat, default=None, help="filing date (resolves dates w/o year)"
    )
    c.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        h, s, f = _read_summary(a.summary)
        out = check(a.source.read_text(), h, s, f, a.date)
        if a.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(f"{out['action'].upper()}  ({out['n_flagged']} of {out['n_spans']} numbers flagged)")
            for x in out["spans"]:
                if x["flag"]:
                    print(f"  {x['status']:16s} {x['text']!r:24s} source: {x['source_text']!r}")
            print(LIMIT)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
