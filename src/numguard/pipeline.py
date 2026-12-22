"""High-level entry point: parse a Korean source and an English summary, align, and flatten to records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from numguard.align.aligner import Alignment, align
from numguard.align.context import ContextScorer, Encoder
from numguard.parse.en import parse_en, summary_text
from numguard.parse.ko import parse_ko
from numguard.parse.types import Span

ENGINE_VERSION = "0.3.5"  # bump when parser/aligner behaviour changes (feature versioning)


@dataclass
class CheckResult:
    ko_text: str
    en_text: str
    ko_spans: list[Span]
    en_spans: list[Span]
    alignments: list[Alignment]


def filing_date_from_rcept(rcept_no: str) -> date:
    return date(int(rcept_no[:4]), int(rcept_no[4:6]), int(rcept_no[6:8]))


def check_texts(
    ko_text: str,
    headline: str = "",
    summary: str = "",
    full: list[str] | None = None,
    filing_date: date | None = None,
    encoder: Encoder | None = None,
    ko_spans: list[Span] | None = None,
) -> CheckResult:
    en_text, segs = summary_text(headline, summary, full or [])
    ks = ko_spans if ko_spans is not None else parse_ko(ko_text, filing_date)
    es = parse_en(en_text, filing_date, segments=segs)
    scorer = ContextScorer(ko_text, en_text, encoder) if encoder is not None else None
    al = align(ks, es, ko_text, en_text, context_sim=scorer)
    return CheckResult(ko_text, en_text, ks, es, al)


def _num(v: Any) -> str:
    return format(v, "f")


def ko_span_records(spans: list[Span], **keys: Any) -> list[dict[str, Any]]:
    out = []
    for s in spans:
        p = s.primary
        out.append(
            {
                **keys,
                "span_id": s.span_id,
                "start": s.start,
                "end": s.end,
                "surface": s.text[:40],
                "qtype": p.qtype.value,
                "value": _num(p.value) if p.key is None else None,
                "key": p.key,
                "tol": _num(p.tol),
                "currency": p.currency,
                "scale": _num(p.scale),
                "unit_source": p.unit_source.value,
                "n_interps": len(s.interps),
                "interp_qtypes": ",".join(sorted({i.qtype.value for i in s.interps})),
                "sign": s.sign,
                "neg_cue": s.neg_cue,
                "in_table": s.in_table,
                "is_range_part": s.is_range_part,
                "digits": s.digits,
                "decimals": s.decimals,
                "scale_words": s.meta.get("scale_words") == "1",
                "is_dash": s.meta.get("dash") == "1",
                "year_inferred": s.meta.get("year_inferred") == "1",
            }
        )
    return out


def en_span_records(res: CheckResult, **keys: Any) -> list[dict[str, Any]]:
    by_id = {a.en_span_id: a for a in res.alignments}
    out = []
    n = len(res.en_spans)
    for idx, s in enumerate(res.en_spans):
        p = s.primary
        a = by_id[s.span_id]
        ad = asdict(a)
        ad.pop("extra", None)
        ad["status"] = a.status.value
        out.append(
            {
                **keys,
                "span_id": s.span_id,
                "segment": s.segment,
                "segment_kind": s.segment.split(":")[0],
                "start": s.start,
                "end": s.end,
                "position": idx / max(n - 1, 1),
                "surface": s.text[:40],
                "qtype": p.qtype.value,
                "value": _num(p.value) if p.key is None else None,
                "key": p.key,
                "tol": _num(p.tol),
                "currency": p.currency,
                "scale": _num(p.scale),
                "scale_word": s.meta.get("scale_word", ""),
                "sign": s.sign,
                "neg_cue": s.neg_cue,
                "digits": s.digits,
                "decimals": s.decimals,
                "is_range_part": s.is_range_part,
                "year_inferred": s.meta.get("year_inferred") == "1",
                **{k: v for k, v in ad.items() if k != "en_span_id"},
            }
        )
    return out
