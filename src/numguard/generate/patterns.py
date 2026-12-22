"""Prompt patterns P0–P3 and the deterministic renderer for P2 (numbers-as-data)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from numguard.parse.render import en_house_style
from numguard.parse.types import Interp, QType, Span, UnitSource

ROOT = Path(__file__).resolve().parents[3]
PROMPTS = ROOT / "configs" / "prompts"
SOURCE_CAP = 40_000  # same cap as the production pipeline
FIGURE_TYPES = {
    QType.CURRENCY,
    QType.PERCENT,
    QType.PP,
    QType.RATIO,
    QType.COUNT,
    QType.PLAIN,
    QType.DATE,
    QType.PERIOD,
    QType.YEAR,
}
MAX_FIGURES = 250
# any {{id}}: declared ids (n1, n2, ...) and, since 2026-12-17, figure ids written directly ({{k12}})
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z]\w*)\s*\}\}")
# a model may write "₩{{n1}}", "Q{{n2}}", "{{n3}}%" although the renderer adds the sign or unit itself
AFFIX_FIXES = [
    (re.compile(r"₩\s*₩"), "₩"),
    (re.compile(r"\b(USD|EUR|JPY|CNY)\s+\1 "), r"\1 "),
    (re.compile(r"\b(Q|H|FY)\1(\d)"), r"\1\2"),
    (re.compile(r"%\s*(?:%|percent\b|per cent\b)"), "%"),
    (re.compile(r"percentage points\s*(?:percentage points|pp\b|%p|%)"), "percentage points"),
    (re.compile(r"(\d(?:bn|tn|m))\s+(?:billion|trillion|million)\b"), r"\1"),
    (re.compile(r"(nine months of \d{4})\s+months\b(?:\s+of\s+the\s+year)?"), r"\1"),
]


def load_prompt(name: str) -> dict[str, Any]:
    d: dict[str, Any] = yaml.safe_load((PROMPTS / f"{name}.yaml").read_text())
    return d


def prompt_version(pattern: str) -> str:
    name = {"P0": "p0_baseline", "P1": "p1_facts", "P2": "p2_placeholders", "P3": "p3_selfcheck"}[pattern]
    return str(load_prompt(name)["version"])


@dataclass
class Figure:
    fid: str
    label: str
    span: Span
    rounded: str
    exact: str


def _label(text: str, s: Span, n: int = 18) -> str:
    left = text[max(0, s.start - n) : s.start]
    left = re.sub(r"\s+", " ", left).strip()
    return left[-n:]


def figure_interp(s: Span) -> Interp | None:
    """The reading offered to the model for a source figure, or None when it is ambiguous.

    A table under "단위 : 억원, %" gives every cell both a money and a rate reading (and column labels such as
    "증감율(%)" add another), so the highest-prior reading is not reliable there. The number's shape decides:
    a decimal below 1,000 is a rate ("3.3", "-0.9"), a number with a comma or >= 1,000 is money ("11,799");
    a small integer stays ambiguous and is left out rather than offered with a guessed unit.
    """
    ints = [i for i in s.interps if i.qtype in FIGURE_TYPES]
    if not ints:
        return None
    inline = [i for i in ints if i.unit_source == UnitSource.INLINE]
    if inline:
        return max(inline, key=lambda i: i.prior)
    money = [i for i in ints if i.qtype == QType.CURRENCY]
    rate = [i for i in ints if i.qtype in (QType.PERCENT, QType.PP)]
    if money and rate:
        raw = abs(rate[0].value)
        if s.decimals > 0 and raw < 1000:
            return max(rate, key=lambda i: i.prior)
        if raw >= 1000 or "," in s.text:
            return max(money, key=lambda i: i.prior)
        return None
    return max(ints, key=lambda i: i.prior)


def figures(ko_text: str, ko_spans: list[Span]) -> list[Figure]:
    """Source figures offered to P1/P2, deduplicated by surface reading, within the source cap."""
    out: list[Figure] = []
    seen: set[tuple[str, str]] = set()
    for s in ko_spans:
        if s.start >= SOURCE_CAP or s.meta.get("dash") == "1":
            continue
        fi = figure_interp(s)
        if fi is None:
            continue
        i = fi
        rounded = en_house_style(i, exact=False)
        exact = en_house_style(i, exact=True)
        key = (exact, _label(ko_text, s, 8))
        if key in seen:
            continue
        seen.add(key)
        out.append(Figure(s.span_id, _label(ko_text, s), s, rounded, exact))
        if len(out) >= MAX_FIGURES:
            break
    return out


def build_messages(
    pattern: str, ko_text: str, ko_spans: list[Span] | None = None, draft: str | None = None
) -> tuple[str, str]:
    common = load_prompt("common")
    src = ko_text[:SOURCE_CAP]
    system = common["system"]
    if pattern == "P0" or (pattern == "P3" and draft is None):
        return system, load_prompt("p0_baseline")["user"].format(
            output_schema=common["output_schema"], source=src
        )
    if pattern == "P1":
        figs = figures(ko_text, ko_spans or [])
        facts = "\n".join(
            f"- {f.label} → {f.rounded}" + (f" | bullet form: {f.exact}" if f.rounded != f.exact else "")
            for f in figs
        )
        return system, load_prompt("p1_facts")["user"].format(
            output_schema=common["output_schema"], facts=facts, source=src
        )
    if pattern == "P2":
        figs = figures(ko_text, ko_spans or [])
        lines = "\n".join(f"{f.fid} | {f.label} | {f.exact}" for f in figs)
        return system, load_prompt("p2_placeholders")["user"].format(figures=lines, source=src)
    if pattern == "P3":
        return system, load_prompt("p3_selfcheck")["user_check"].format(source=src, draft=draft)
    raise ValueError(pattern)


SUMMARY_KEYS = ("headline", "summary", "full")  # every generation prompt (P0–P3) asks for these keys


def _strip_fence(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


def json_objects(text: str) -> list[dict[str, Any]]:
    """Every complete top-level JSON object in the text, in order (prose and broken objects skipped)."""
    dec = json.JSONDecoder()
    out: list[dict[str, Any]] = []
    i = 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        i = end
    return out


def parse_json_output(text: str, required: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Parse a model's JSON answer.

    Without `required` (judges): the whole text, else the span from the first "{" to the last "}".
    With `required` (generation, decision 2026-12-17): the whole text if it parses, else the LAST complete
    object that has all required keys. Applied the same way to every generator; a model that writes a draft
    and then a corrected object ("Correction, full response: {...}") is read by its final answer.
    """
    t = _strip_fence(text)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        if required is not None:
            found = [o for o in json_objects(t) if all(k in o for k in required)]
            if not found:
                raise
            return found[-1]
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def json_output_form(text: str, required: tuple[str, ...] = SUMMARY_KEYS) -> str:
    """Format-compliance class of a raw answer (counts only; the text itself is not kept).

    clean: the whole text is one JSON object with the required keys. fenced: the same inside a ``` fence.
    wrapped: exactly one usable object, with other text around it. multiple: more than one usable object.
    missing_keys: parses, but without the required keys. unparseable: no usable object.
    """
    for form, t in (("clean", text.strip()), ("fenced", _strip_fence(text))):
        try:
            obj = json.loads(t)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(k in obj for k in required):
            return form
        return "missing_keys"
    found = [o for o in json_objects(_strip_fence(text)) if all(k in o for k in required)]
    if len(found) == 1:
        return "wrapped"
    return "multiple" if found else "unparseable"


@dataclass
class P2Render:
    headline: str
    summary: str
    full: list[str]
    n_placeholders: int = 0
    n_unresolved: int = 0
    n_digits_leaked: int = 0
    n_affix_fixed: int = 0  # sign/unit the model wrote next to a placeholder that the renderer also wrote
    n_direct_ids: int = 0  # placeholder named a listed figure id directly ({{k12}}), skipping "numbers"
    problems: list[str] = field(default_factory=list)


def render_p2(obj: dict[str, Any], ko_spans: list[Span]) -> P2Render:
    """Replace {{nX}} with code-rendered figures. Unknown IDs are left visible as [?] (counted).

    A placeholder that names a listed figure id directly ({{k12}}) is rendered in the default style for its
    part and counted in n_direct_ids (decision 2026-12-17; same rule for every generator).
    """
    by_id = {s.span_id: s for s in ko_spans}
    nums: dict[str, Any] = obj.get("numbers") or {}
    res = P2Render("", "", [])

    def sub(text: str, part: str) -> str:
        res.n_digits_leaked += len(re.findall(r"\d", PLACEHOLDER.sub("", text)))

        def rep(m: re.Match[str]) -> str:
            res.n_placeholders += 1
            spec = nums.get(m.group(1))
            if spec is None and m.group(1) in by_id:
                res.n_direct_ids += 1
                spec = {"source": m.group(1)}
            src = by_id.get(str(spec.get("source"))) if isinstance(spec, dict) else None
            if src is None or not isinstance(spec, dict):
                res.n_unresolved += 1
                res.problems.append(f"{part}:{m.group(1)}")
                return "[?]"
            i = figure_interp(src) or src.primary
            style = spec.get("style", "rounded" if part != "full" else "exact")
            out = en_house_style(i, exact=(style == "exact"))
            if spec.get("abs") and out.startswith("-"):
                out = out[1:]
            return out

        out = PLACEHOLDER.sub(rep, text)
        for pat, repl in AFFIX_FIXES:
            out, n = pat.subn(repl, out)
            res.n_affix_fixed += n
        return out

    res.headline = sub(str(obj.get("headline", "")), "headline")
    res.summary = sub(str(obj.get("summary", "")), "summary")
    res.full = [sub(str(x), "full") for x in (obj.get("full") or [])]
    return res
