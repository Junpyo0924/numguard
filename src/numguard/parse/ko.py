"""Korean numeric grammar → canonical spans.

Handles Arabic digits with commas, Korean scale words (만/억/조 with 천/백/십 multipliers),
table-level unit headers ("단위 : 백만원, %") and field-label units ("계약금액(원)"), negatives
(△, ▲ when the filing defines it as negative, parentheses in tables, minus), %, %p, 배,
dates in five notations, quarters/halves/date-range periods, years and ordinal references
(제60조, 제58기) which must not be read as amounts ("제176조" is an article, not ₩176tn).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from numguard.parse.types import (
    ISO_CODES,
    Interp,
    QType,
    Span,
    UnitSource,
    count_decimals,
    half_step,
    sig_digits,
    to_decimal,
)

NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
NUM_RE = re.compile(rf"(?<![\d.,])(?:{NUM})")

SMALL = {"십": Decimal(10), "백": Decimal(100), "천": Decimal(1000)}
BIG = {"만": Decimal(10) ** 4, "억": Decimal(10) ** 8, "조": Decimal(10) ** 12}

# unit word → (qtype, currency, scale)
UNIT_WORDS: list[tuple[str, QType, str | None, Decimal]] = [
    ("%포인트", QType.PP, None, Decimal(1)),
    ("퍼센트포인트", QType.PP, None, Decimal(1)),
    ("%p", QType.PP, None, Decimal(1)),
    ("%P", QType.PP, None, Decimal(1)),
    ("%", QType.PERCENT, None, Decimal(1)),
    ("％", QType.PERCENT, None, Decimal(1)),
    ("퍼센트", QType.PERCENT, None, Decimal(1)),
    ("조원", QType.CURRENCY, "KRW", Decimal(10) ** 12),
    ("억원", QType.CURRENCY, "KRW", Decimal(10) ** 8),
    ("백만원", QType.CURRENCY, "KRW", Decimal(10) ** 6),
    ("천만원", QType.CURRENCY, "KRW", Decimal(10) ** 7),
    ("만원", QType.CURRENCY, "KRW", Decimal(10) ** 4),
    ("천원", QType.CURRENCY, "KRW", Decimal(10) ** 3),
    ("원", QType.CURRENCY, "KRW", Decimal(1)),
    ("백만달러", QType.CURRENCY, "USD", Decimal(10) ** 6),
    ("천달러", QType.CURRENCY, "USD", Decimal(10) ** 3),
    ("만달러", QType.CURRENCY, "USD", Decimal(10) ** 4),
    ("억달러", QType.CURRENCY, "USD", Decimal(10) ** 8),
    ("달러", QType.CURRENCY, "USD", Decimal(1)),
    ("백만불", QType.CURRENCY, "USD", Decimal(10) ** 6),
    ("천불", QType.CURRENCY, "USD", Decimal(10) ** 3),
    ("만불", QType.CURRENCY, "USD", Decimal(10) ** 4),
    ("억불", QType.CURRENCY, "USD", Decimal(10) ** 8),
    ("불", QType.CURRENCY, "USD", Decimal(1)),
    ("리알", QType.CURRENCY, "SAR", Decimal(1)),
    ("파운드", QType.CURRENCY, "GBP", Decimal(1)),
    ("유로", QType.CURRENCY, "EUR", Decimal(1)),
    ("위안", QType.CURRENCY, "CNY", Decimal(1)),
    ("엔", QType.CURRENCY, "JPY", Decimal(1)),
    ("배", QType.RATIO, None, Decimal(1)),
    ("천주", QType.COUNT, None, Decimal(10) ** 3),
    ("만주", QType.COUNT, None, Decimal(10) ** 4),
    ("주", QType.COUNT, None, Decimal(1)),
    ("명", QType.COUNT, None, Decimal(1)),
    ("건", QType.COUNT, None, Decimal(1)),
    ("개", QType.COUNT, None, Decimal(1)),
    ("대", QType.COUNT, None, Decimal(1)),
    ("톤", QType.COUNT, None, Decimal(1)),
    ("개월", QType.COUNT, None, Decimal(1)),
    ("일", QType.COUNT, None, Decimal(1)),
    ("년", QType.COUNT, None, Decimal(1)),
    # bare multipliers after a number: "USD 216,286천에서", "[13,304]백만 원" is handled above
    ("백만", QType.PLAIN, None, Decimal(10) ** 6),
    ("천", QType.PLAIN, None, Decimal(10) ** 3),
]
JOSA = set("에으이가을를의과와로은는도만까부") | set(" )],.~") | {""}
CODE_UNITS = {
    "KRW": ("KRW", Decimal(1)),
    "USD": ("USD", Decimal(1)),
    "EUR": ("EUR", Decimal(1)),
    "JPY": ("JPY", Decimal(1)),
    "CNY": ("CNY", Decimal(1)),
    "GBP": ("GBP", Decimal(1)),
    "HKD": ("HKD", Decimal(1)),
    "SGD": ("SGD", Decimal(1)),
    "천USD": ("USD", Decimal(10) ** 3),
    "백만USD": ("USD", Decimal(10) ** 6),
    "천EUR": ("EUR", Decimal(10) ** 3),
}
KO_ISO_CODES = [*ISO_CODES, "AUD"]
CUR_PREFIX_RE = re.compile(
    r"(USD|US\$|EUR|JPY|CNY|GBP|HKD|SGD|KRW|미화|\$|€|¥|" + "|".join(KO_ISO_CODES) + r")\s*$"
)
CUR_PREFIX = {
    **{c: c for c in KO_ISO_CODES},
    "USD": "USD",
    "US$": "USD",
    "$": "USD",
    "미화": "USD",
    "EUR": "EUR",
    "€": "EUR",
    "JPY": "JPY",
    "¥": "JPY",
    "CNY": "CNY",
    "GBP": "GBP",
    "HKD": "HKD",
    "SGD": "SGD",
    "KRW": "KRW",
}

HEADER_RE = re.compile(
    r"[(\[<]?\s*단위\s*[:：]?\s*((?:[가-힣A-Za-z%$]{1,6}\s*[,/·ㆍ]\s*){0,4}[가-힣A-Za-z%$]{1,6})"
)
FOOTNOTE_UNIT_RE = re.compile(
    r"(?:상기|위|표의?)\s*(?:금액|수치|숫자)?\s*(?:의\s*)?단위\s*(?:는|:)?\s*[\'\"\u2018\u2019\u201c\u201d]?"
    r"(백만원|천원|억원|조원|원)"
)
UNIT_ONLY_RE = re.compile(r"(?<![\d,.])(조원|억원|천만원|백만원|천원|만원)\s*(?=미만|이하|이상|단위)")
SECTION_RE = re.compile(r"(?:^|\s)\d{1,2}\.\s+[가-힣]")
LABEL_RE = re.compile(
    r"\(\s*(원|천원|백만원|억원|조원|%|주|명|USD|달러|원/주|%p|배|천주|건|개|대|톤|천USD|백만USD|백만불|천불|백만달러|천달러)"
    r"\s*(?:,[^()]{0,14})?\)"
)
YEAR_YY_RE = re.compile(r"'(?P<y>\d{2})(?=\s*(?:년|~|∼))")
YEAR_RANGE_RE = re.compile(
    r"(?<![\d.'])(?P<a>(?:19|20)\d{2}|'\d{2})\s*[~∼\-]\s*'?(?P<b>(?:19|20)?\d{2})\s*년"
)
YM_DOT_RE = re.compile(
    r"(?<![\d.'])(?P<y>(?:19|20)\d{2})\s*[.\-/]\s*(?P<m>0?[1-9]|1[0-2])(?![\d]|\s*[.\-/]\s*\d)"
)
MONTH_ONLY_RE = re.compile(r"(?<![\d년.'~])(?P<m>1[0-2]|0?[1-9])\s*월(?!\s*\d{1,2}\s*일)(?!\s*\d)")
# "+" marks a spread only in a sum of rates ("금리 + 1.0%", "(1.175%) + 연 1.500%"), not a growth rate "(+7%)"
SPREAD_BEFORE_RE = re.compile(r"(?:(?:가산금리|스프레드|가산)\s*\(?|(?:금리|%\s*\)?)\s*\+)\s*(?:연\s*)?$")
NEG_AFTER_RE = re.compile(r"^\s*(?:감소|하락|축소|줄어|줄었|역성장|적자)")
DATE_PATTERNS = [
    re.compile(r"(?<!\d)(?P<y>(?:19|20)\d{2})\s*[-.]\s*(?P<m>\d{1,2})\s*[-.]\s*(?P<d>\d{1,2})(?!\d)\.?"),
    re.compile(r"(?<!\d)(?P<y>(?:19|20)\d{2})\s*년\s*(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일"),
    re.compile(r"'(?P<yy>\d{2})\s*\.\s*(?P<m>\d{1,2})\s*\.\s*(?P<d>\d{1,2})(?!\d)"),
    re.compile(r"(?<![\d.,])(?P<y>(?:19|20)\d{2})(?P<m>[01]\d)(?P<d>[0-3]\d)(?![\d,])"),
]
MD_RE = re.compile(r"(?<![\d년.])(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일")
YM_RE = re.compile(r"(?<![\d'])(?P<y>(?:19|20)\d{2}|'\d{2})\s*년\s*(?P<m>\d{1,2})\s*월(?!\s*\d{1,2}\s*일)")
YEAR_RE = re.compile(r"(?<![\d.,'])(?P<y>(?:19|20)\d{2})\s*(?:년|사업연도|회계연도)(?!\s*\d{1,2}\s*월)")
YEAR_END_RE = re.compile(r"\s*(?:도\s*)?(?:말|기말)(?![가-힣])")
QUARTER_RE = re.compile(r"(?:(?P<y>(?:19|20)\d{2})\s*년\s*)?(?:제\s*)?(?P<q>[1-4])\s*분기")
HALF_RE = re.compile(r"(?:(?P<y>(?:19|20)\d{2})\s*년\s*)?(?P<h>상반기|하반기|반기)")
ORDINAL_RE = re.compile(r"제\s*(?P<n>\d+)\s*(?P<k>조|항|호|기|회|차|장|절|관)")
LAW_ARTICLE_RE = re.compile(r"(?:법|령|규칙|규정|정관|약관)\s*(?P<n>\d+)\s*조(?:의\s*\d+)?")
QNOTE_RE = re.compile(r"(?<![\d.])(?P<y>(?:19|20)?\d{2})\s*[.']?\s*(?P<q>[1-4])\s*Q\b")
DASH_RE = re.compile(r"(?<=\s)-(?=\s|$)")
RATE_RE = re.compile(r"\s*/\s*(?:\$|USD|달러)")
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
SKIP_RES = [
    re.compile(r"\d{2,4}-\d{3,4}-\d{4}"),  # phone
    re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*:\s*[0-5]\d(?:\s*:\s*[0-5]\d)?(?!\d)"),  # time 14:00
    re.compile(r"(?:https?://|www\.)\S+"),  # url
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),  # email
]
NEG_CUE_RE = re.compile(r"(손실|적자|감소|하락|순손실|마이너스|역성장)[^\d]{0,12}$")
TRIANGLE_NEG_LEGEND = re.compile(r"▲\s*[:는은=]?\s*(감소|손실|음수|마이너스|부\(負\))")


@dataclass
class _Scope:
    start: int
    end: int
    units: list[tuple[QType, str | None, Decimal, str]]  # (qtype, currency, scale, token)


def _unit_from_token(tok: str) -> tuple[QType, str | None, Decimal] | None:
    tok = tok.strip()
    if tok in CODE_UNITS:
        code, mult = CODE_UNITS[tok]
        return QType.CURRENCY, code, mult
    for w, qt, cur, sc in UNIT_WORDS:
        if tok == w:
            return qt, cur, sc
    if tok in ("%,", "퍼센트"):
        return QType.PERCENT, None, Decimal(1)
    return None


def _match_unit(rest: str) -> tuple[tuple[QType, str | None, Decimal], int] | None:
    """Match a unit word at the start of ``rest`` (after optional spaces or a closing bracket),
    tolerating spaces inside Korean unit words ("백만 원")."""
    k = 0
    while k < len(rest) and rest[k] in " ]":
        k += 1
    for w, qt, cur, sc in UNIT_WORDS:
        pat = r"\s?".join(re.escape(c) for c in w) if len(w) > 1 and re.match(r"[가-힣]", w) else re.escape(w)
        m = re.match(pat, rest[k:])
        if not m:
            continue
        after = rest[k + m.end() : k + m.end() + 1]
        if w == "엔" and re.match(r"[가-힣]", after):
            continue
        # bare "불" is a dollar only when attached to the number: "7 불참(명)" is not USD 7
        if w == "불" and (k > 0 or (re.match(r"[가-힣]", after) and after not in JOSA)):
            continue
        if (
            w in ("일", "년", "대", "개", "주", "명", "건")
            and re.match(r"[가-힣]", after)
            and after not in JOSA
        ):
            continue
        if qt == QType.COUNT and re.match(r"\d+\)", rest[k + m.end() :]):  # footnote marker "주2)"
            continue
        if qt == QType.PLAIN and after not in JOSA:  # bare 천/백만 must end the word
            continue
        return (qt, cur, sc), k + m.end()
    return None


def _header_scopes(text: str) -> list[_Scope]:
    scopes: list[_Scope] = []
    heads = list(HEADER_RE.finditer(text))
    for i, h in enumerate(heads):
        toks = re.split(r"[,/·ㆍ]", h.group(1))
        units = []
        for t in toks:
            # header tokens may be followed by column words ("백만원 구분") → take the leading unit
            t = t.strip().split(" ")[0]
            u = _unit_from_token(t)
            if u:
                units.append((*u, t))
        if not units:
            continue
        end = len(text)
        if i + 1 < len(heads):
            end = heads[i + 1].start()
        sec = SECTION_RE.search(text, h.end() + 5)
        if sec and sec.start() < end:
            end = sec.start()
        scopes.append(_Scope(h.end(), min(end, h.end() + 4000), units))
    # footnotes that define the unit of the table *above*: "주2) 상기 금액 단위는 백만원 기준입니다"
    for f in FOOTNOTE_UNIT_RE.finditer(text):
        u = _unit_from_token(f.group(1))
        if not u:
            continue
        prev_end = max((sc.end for sc in scopes if sc.end <= f.start()), default=0)
        start = max(prev_end, f.start() - 2500)
        # the footnote describes the table it follows: start at that table's title "【...】" if there is one
        title = text.rfind("【", start, f.start())
        if title >= 0:
            start = title
        scopes.append(_Scope(start, f.start(), [(*u, f.group(1))]))
    # row labels with a scaled or foreign unit govern the rows that follow: "수주(백만불, 누계기준) 19,897 ..."
    for lb in LABEL_RE.finditer(text):
        u = _unit_from_token(lb.group(1))
        if u and (u[2] > 1 or (u[1] not in (None, "KRW"))):
            end = min(
                [*[x.start() for x in HEADER_RE.finditer(text, lb.end())][:1], lb.end() + 800, len(text)]
            )
            sec = SECTION_RE.search(text, lb.end())
            if sec:
                end = min(end, sec.start())
            scopes.append(_Scope(lb.end(), end, [(*u, lb.group(1))]))
    scopes.sort(key=lambda sc: (sc.start, -sc.end))
    return scopes


def _in_skip(spans: list[tuple[int, int]], s: int, e: int) -> bool:
    return any(a <= s and e <= b for a, b in spans) or any(a < e and s < b for a, b in spans)


def _parse_compound(text: str, pos: int) -> tuple[int, Decimal, Decimal, int, str] | None:
    """Parse a Korean compound number starting at ``pos``.

    Returns (end, value_in_units, tol, decimals, digits) where value is in the unit implied by
    the scale words (no currency multiplier). Returns None when no scale word is involved.
    """
    i = pos
    total = Decimal(0)
    last_big = Decimal(10) ** 20
    used_big = False
    decs = 0
    first_digits = ""
    min_scale = Decimal(1)
    while True:
        m = NUM_RE.match(text, i)
        if not m:
            break
        n = to_decimal(m.group(0))
        d = count_decimals(m.group(0))
        if not first_digits:
            first_digits = sig_digits(m.group(0))
            decs = d
        j = m.end()
        k = j
        while k < len(text) and text[k] == " ":
            k += 1
        mult = Decimal(1)
        if (
            k < len(text)
            and text[k] in SMALL
            and not text.startswith("천원", k)
            and not text.startswith("백만원", k)
        ):
            nxt = text[k + 1 : k + 2]
            if nxt in BIG or nxt in ("원", "주", "명", "달", " "):
                mult = SMALL[text[k]]
                k += 1
        kk = k
        while kk < len(text) and text[kk] == " ":
            kk += 1
        big_ch = text[kk] if kk < len(text) else ""
        if big_ch in BIG and _big_ok(text, pos, kk, big_ch) and BIG[big_ch] < last_big:
            scale = BIG[big_ch] * mult
            total += n * scale
            min_scale = scale
            last_big = BIG[big_ch]
            used_big = True
            i = kk + 1
            while i < len(text) and text[i] == " ":
                i += 1
            continue
        if used_big:
            # trailing part after the last big unit, e.g. "3만 2천" → +2000
            if mult != 1 or (n < last_big and text[k : k + 1] in ("원", "주", "명", "달")):
                total += n * mult
                min_scale = mult
                i = k
            break
        break
    if not used_big:
        return None
    tol = half_step(decs, min_scale) if decs or min_scale > 1 else Decimal(0)
    return i, total, tol, decs, first_digits


def _big_ok(text: str, num_start: int, k: int, ch: str) -> bool:
    after = text[k + 1 : k + 3]
    if ch == "조":
        if re.search(r"제\s*$", text[max(0, num_start - 3) : num_start]):
            return False
        if re.match(r"\s*(\(|의\s*\d|제\s*\d|에\s*(의|따))", text[k + 1 : k + 8]):
            return False
        return bool(re.match(r"(\s*\d|원|달러|억|만|천|규모|\s|$|[,.)])", after) or after == "")
    if ch == "만":
        if re.match(r"(기|료|큼|에|약|일|족|원짜)", after):
            return after.startswith("원짜")
        return bool(
            re.match(r"(\s*\d|원|달러|불|주|명|천|건|개|톤|대|장|여|\s|$|[,.()~])", after) or after == ""
        )
    if ch == "억":
        return bool(
            re.match(r"(\s*\d|원|달러|불|리|파|주|만|천|명|엔|위|유|규|여|대|개|\s|$|[,.()~])", after)
            or after == ""
        )
    return False


def _date_ok(y: int, m: int, d: int) -> bool:
    try:
        date(y, m, d)
    except ValueError:
        return False
    return 1900 <= y <= 2100


def _range_period(d1: date, d2: date) -> str | None:
    """Map a date range to a period key: 2026Q3, 2026H1, 2026M9 (Jan–Sep), 2026FY."""
    if d1.day != 1 or d1.year != d2.year:
        return None
    months = (d2.month - d1.month) + 1
    if d2.day < 28:
        return None
    y = d1.year
    if months == 3 and d1.month in (1, 4, 7, 10):
        return f"{y}Q{(d1.month - 1) // 3 + 1}"
    if months == 6 and d1.month in (1, 7):
        return f"{y}H{1 if d1.month == 1 else 2}"
    if months == 12 and d1.month == 1:
        return f"{y}FY"
    if d1.month == 1 and months in (9,):
        return f"{y}M9"
    return None


def parse_ko(text: str, filing_date: date | None = None, id_prefix: str = "ko") -> list[Span]:
    """Parse every numeric expression in a Korean filing text."""
    spans: list[Span] = []
    taken: list[tuple[int, int]] = []
    skip = [(m.start(), m.end()) for r in SKIP_RES for m in r.finditer(text)]
    fy = filing_date.year if filing_date else None
    triangle_neg = bool(TRIANGLE_NEG_LEGEND.search(text))

    def add(s: int, e: int, interps: list[Interp], **kw: object) -> Span:
        sp = Span(
            span_id=f"{id_prefix}{len(spans)}", lang="ko", start=s, end=e, text=text[s:e], interps=interps
        )
        for k, v in kw.items():
            setattr(sp, k, v)
        spans.append(sp)
        taken.append((s, e))
        return sp

    # ---- 1. dates (full), with ranges → periods
    date_hits: list[tuple[int, int, date]] = []
    for pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            if _in_skip(taken, m.start(), m.end()) or _in_skip(skip, m.start(), m.end()):
                continue
            g = m.groupdict()
            y = int(g["y"]) if g.get("y") else 2000 + int(g["yy"])
            mo, d = int(g["m"]), int(g["d"])
            if not _date_ok(y, mo, d):
                continue
            dt = date(y, mo, d)
            key = dt.isoformat()
            add(m.start(), m.end(), [Interp(QType.DATE, Decimal(dt.toordinal()), key=key)], digits=key)
            date_hits.append((m.start(), m.end(), dt))
    date_hits.sort()
    for (s1, e1, d1), (s2, e2, d2) in itertools.pairwise(date_hits):
        between = text[e1:s2]
        if re.fullmatch(r"\s*[~∼～\-]\s*|\s*부터\s*|\s*에서\s*", between):
            pk = _range_period(d1, d2)
            if pk:
                sp = Span(
                    f"{id_prefix}{len(spans)}", "ko", s1, e2, text[s1:e2], [Interp(QType.PERIOD, key=pk)]
                )
                sp.digits = pk
                spans.append(sp)  # overlaps the two dates on purpose; not added to `taken`

    # ---- 2. month-day without year (resolved against filing-year context)
    years_in_text = sorted({int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?=\s*[년.\-])", text)})
    for m in MD_RE.finditer(text):
        if _in_skip(taken, m.start(), m.end()):
            continue
        mo, d = int(m.group("m")), int(m.group("d"))
        cands: list[Interp] = []
        ys = ([fy] if fy else []) + [y for y in years_in_text if y != fy]
        for j, y in enumerate(ys[:4]):
            if _date_ok(y, mo, d):
                dt = date(y, mo, d)
                cands.append(
                    Interp(
                        QType.DATE, Decimal(dt.toordinal()), key=dt.isoformat(), prior=1.0 if j == 0 else 0.5
                    )
                )
        if cands:
            add(m.start(), m.end(), cands, digits=f"{mo:02d}-{d:02d}", meta={"year_inferred": "1"})

    # ---- 3. year-month, quarters, halves, years, ordinals
    for m in YM_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()) and 1 <= int(m.group("m")) <= 12:
            yv = m.group("y")
            key = f"{2000 + int(yv[1:]) if yv.startswith(chr(39)) else int(yv)}-{int(m.group('m')):02d}"
            add(m.start(), m.end(), [Interp(QType.PERIOD, key=key)], digits=key)
    for m in QUARTER_RE.finditer(text):
        if _in_skip(taken, m.start(), m.end()):
            continue
        q = m.group("q")
        ys = [int(m.group("y"))] if m.group("y") else ([fy, fy - 1] if fy else [])
        interps = [
            Interp(QType.PERIOD, key=f"{y}Q{q}", prior=1.0 if i == 0 else 0.5) for i, y in enumerate(ys)
        ]
        if interps:
            add(m.start(), m.end(), interps, digits=f"Q{q}")
    for m in HALF_RE.finditer(text):
        if _in_skip(taken, m.start(), m.end()):
            continue
        h = "2" if m.group("h") == "하반기" else "1"
        ys = [int(m.group("y"))] if m.group("y") else ([fy, fy - 1] if fy else [])
        interps = [
            Interp(QType.PERIOD, key=f"{y}H{h}", prior=1.0 if i == 0 else 0.5) for i, y in enumerate(ys)
        ]
        if interps:
            add(m.start(), m.end(), interps, digits=f"H{h}")
    for m in YEAR_RANGE_RE.finditer(text):
        if _in_skip(taken, m.start(), m.end()):
            continue
        a = m.group("a")
        ya = 2000 + int(a[1:]) if a.startswith("'") else int(a)
        b = m.group("b")
        yb = int(b) if len(b) == 4 else (ya // 100) * 100 + int(b)
        if ya <= yb <= ya + 30:
            for y, (s0, e0) in ((ya, m.span("a")), (yb, m.span("b"))):
                add(s0, e0, [Interp(QType.YEAR, Decimal(y), key=str(y))], digits=str(y))
    for m in YEAR_YY_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()):
            ys_ = str(2000 + int(m.group("y")))
            add(m.start(), m.end(), [Interp(QType.YEAR, Decimal(ys_), key=ys_)], digits=ys_)
    for m in YM_DOT_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()):
            key = f"{int(m.group('y'))}-{int(m.group('m')):02d}"
            add(m.start(), m.end(), [Interp(QType.PERIOD, key=key, prior=0.8)], digits=key)
    for m in MONTH_ONLY_RE.finditer(text):
        if _in_skip(taken, m.start(), m.end()):
            continue
        ys = ([fy] if fy else []) + [y for y in years_in_text if y != fy]
        interps = [
            Interp(QType.PERIOD, key=f"{y}-{int(m.group('m')):02d}", prior=0.7 if i == 0 else 0.4)
            for i, y in enumerate(ys[:4])
        ]
        if interps:
            add(m.start(), m.end(), interps, digits=m.group("m"), meta={"year_inferred": "1"})
    for m in YEAR_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()):
            yr = m.group("y")
            yi: list[Interp] = [Interp(QType.YEAR, Decimal(yr), key=yr)]
            if YEAR_END_RE.match(text, m.end()):  # "2025년 말" = 2025-12-31 (also a year)
                ye = date(int(yr), 12, 31)
                yi.append(Interp(QType.DATE, Decimal(ye.toordinal()), key=ye.isoformat(), prior=0.8))
            add(m.start(), m.end(), yi, digits=yr)
    for m in LAW_ARTICLE_RE.finditer(text):
        s0 = m.start("n")
        if not _in_skip(taken, s0, m.end()):
            add(s0, m.end(), [Interp(QType.ORDINAL, Decimal(m.group("n")))], digits=m.group("n"))
    for m in QNOTE_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()):
            yv = m.group("y")
            y = int(yv) if len(yv) == 4 else 2000 + int(yv)
            add(
                m.start(),
                m.end(),
                [Interp(QType.PERIOD, key=f"{y}Q{m.group('q')}")],
                digits=f"Q{m.group('q')}",
            )
    for m in ORDINAL_RE.finditer(text):
        if not _in_skip(taken, m.start(), m.end()):
            add(m.start(), m.end(), [Interp(QType.ORDINAL, Decimal(m.group("n")))], digits=m.group("n"))
    for m in re.finditer(f"[{CIRCLED}]", text):
        add(m.start(), m.end(), [Interp(QType.ORDINAL, Decimal(CIRCLED.index(m.group(0)) + 1))])

    for m in UNIT_ONLY_RE.finditer(text):
        u = _unit_from_token(m.group(1))
        if u and not _in_skip(taken, m.start(), m.end()):
            add(
                m.start(),
                m.end(),
                [Interp(u[0], u[2], currency=u[1], scale=u[2], unit_source=UnitSource.INLINE, prior=0.7)],
                digits="1",
            )

    # ---- 4. amounts, percentages, counts, plain numbers
    scopes = _header_scopes(text)
    labels = list(LABEL_RE.finditer(text))
    for m in NUM_RE.finditer(text):
        s = m.start()
        if _in_skip(taken, s, m.end()) or _in_skip(skip, s, m.end()):
            continue
        comp = _parse_compound(text, s)
        if comp:
            end, val, tol, decs, digits = comp
            scale_words = True
        else:
            end, val = m.end(), to_decimal(m.group(0))
            decs = count_decimals(m.group(0))
            tol = half_step(decs, Decimal(1)) if decs else Decimal(0)
            digits = sig_digits(m.group(0))
            scale_words = False
        # inline unit after the number
        rest = text[end : end + 12]
        inline: tuple[QType, str | None, Decimal] | None = None
        ulen = 0
        um = _match_unit(rest)
        if um:
            inline, ulen = um
        if inline is None:
            cm = re.match(r"\s?(천USD|백만USD|KRW|USD|EUR|JPY|CNY|GBP|HKD|SGD)\b", rest)
            if cm:
                cur, sc = CODE_UNITS[cm.group(1)]
                inline = (QType.CURRENCY, cur, sc)
                ulen = cm.end()
        pm = CUR_PREFIX_RE.search(text[max(0, s - 6) : s])
        prefix_cur = CUR_PREFIX[pm.group(1)] if pm else None
        if inline is None and RATE_RE.match(text[end : end + 6]):  # "@1,359.6/$" → won per dollar
            inline = (QType.CURRENCY, "KRW", Decimal(1))
        if prefix_cur and (inline is None or inline[0] in (QType.CURRENCY, QType.PLAIN)):
            sc = inline[2] if inline else Decimal(1)
            inline = (QType.CURRENCY, prefix_cur, sc)
        span_end = end + ulen

        # sign
        before = text[max(0, s - 3) : s]
        sign = 1
        if (
            re.search(r"[△▽]\s*$", before)
            or (triangle_neg and re.search(r"▲\s*$", before))
            or re.search(rf"(?:^|[\s(:~\[{CIRCLED}])[-−]$", text[max(0, s - 2) : s])
        ):
            sign = -1
        covering = [sc_ for sc_ in scopes if sc_.start <= s < sc_.end]
        scope = max(covering, key=lambda sc_: sc_.start) if covering else None  # innermost
        paren = text[s - 1 : s] == "(" and text[span_end : span_end + 1] == ")"
        if (
            paren
            and scope
            and (("," in m.group(0)) or len(digits) >= 4)
            and not re.fullmatch(r"(19|20)\d{2}", m.group(0))
        ):
            sign = -1
        neg_cue = (
            bool(NEG_CUE_RE.search(text[max(0, s - 30) : s]))
            or bool(NEG_AFTER_RE.match(text[span_end : span_end + 8]))
        ) and sign > 0

        interps = []
        in_table = scope is not None
        if inline:
            qt, cur_, sc = inline
            interps.append(
                Interp(qt, val * sc * sign, tol * sc, currency=cur_, scale=sc, unit_source=UnitSource.INLINE)
            )
        else:
            label = None
            for lb in labels:
                if (
                    lb.end() <= s
                    and s - lb.end() <= 25
                    and not re.search(r"\d", text[lb.end() : s].replace(" ", ""))
                ):
                    label = lb
            # label may also govern the second value in "보통주식 1,000 종류주식 1,050"
            if label is None:
                for lb in labels:
                    gap = text[lb.end() : s]
                    if (
                        lb.end() <= s
                        and s - lb.end() <= 45
                        and len(NUM_RE.findall(gap)) <= 1
                        and "(" not in gap
                    ):
                        label = lb
            if label is not None:
                u = _unit_from_token(label.group(1).replace("원/주", "원"))
                if u:
                    qt, cur_, sc = u
                    interps.append(
                        Interp(
                            qt,
                            val * sc * sign,
                            tol * sc,
                            currency=cur_,
                            scale=sc,
                            unit_source=UnitSource.LABEL,
                        )
                    )
                    in_table = True
            # item numbers ("12. 기타", "주2)") do not take the table's unit
            is_marker = bool(
                re.fullmatch(r"\d{1,2}", m.group(0))
                and not comp
                and (
                    (
                        re.match(r"\.(?!\d)", text[end : end + 1])
                        and re.search(r"(?:^|[\s\"'“‘])$", text[max(0, s - 1) : s])
                    )
                    or (text[s - 1 : s] == "주" and text[end : end + 1] == ")")
                )
            )
            if scope is not None and not is_marker:
                for qt, cur_, sc, _tok in scope.units:
                    t2 = half_step(decs, sc) if (sc > 1 or decs) else Decimal(0)
                    interps.append(
                        Interp(
                            qt,
                            val * sc * sign,
                            t2,
                            currency=cur_,
                            scale=sc,
                            unit_source=UnitSource.HEADER,
                            prior=0.9 if len(scope.units) > 1 else 1.0,
                        )
                    )
            if scale_words:
                interps.append(
                    Interp(QType.PLAIN, val * sign, tol, scale=Decimal(1), unit_source=UnitSource.INLINE)
                )
            # the bare reading is always available, but less plausible inside a table
            interps.append(Interp(QType.PLAIN, val * sign, tol, prior=0.5 if interps else 1.0))
        add(
            s,
            span_end,
            interps,
            sign=sign,
            neg_cue=neg_cue,
            in_table=in_table,
            digits=digits,
            decimals=decs,
            meta={"scale_words": "1"} if scale_words else {},
        )

    # "-" cells inside tables mean zero / none ("처분(-) 0" is written "-")
    for m in DASH_RE.finditer(text):
        if any(sc_.start <= m.start() < sc_.end for sc_ in scopes) and not _in_skip(
            taken, m.start(), m.end()
        ):
            add(
                m.start(),
                m.end(),
                [Interp(QType.PLAIN, Decimal(0), prior=0.3)],
                digits="0",
                in_table=True,
                meta={"dash": "1"},
            )

    # ranges: "1,000 ~ 2,000원" → left side inherits the unit of the right side
    spans.sort(key=lambda x: x.start)
    for a, b in itertools.pairwise(spans):
        if re.fullmatch(r"\s*[~∼～]\s*", text[a.end : b.start]):
            a.is_range_part = b.is_range_part = True
            if (
                a.primary.qtype == QType.PLAIN
                and b.primary.unit_source == UnitSource.INLINE
                and b.primary.qtype
                not in (
                    QType.DATE,
                    QType.PERIOD,
                )
            ):
                bi = b.primary
                base = a.primary.value / a.primary.scale if a.primary.scale else a.primary.value
                a.interps.insert(
                    0,
                    Interp(
                        bi.qtype,
                        base * bi.scale,
                        a.primary.tol * bi.scale,
                        currency=bi.currency,
                        scale=bi.scale,
                        unit_source=UnitSource.INLINE,
                    ),
                )
    # a spread added to a reference rate is a difference of rates: "가산금리(1.175%)", "+ 연 1.500%"
    for sp in spans:
        if sp.primary.qtype == QType.PERCENT and SPREAD_BEFORE_RE.search(
            text[max(0, sp.start - 12) : sp.start]
        ):
            p0 = sp.primary
            sp.interps.append(Interp(QType.PP, p0.value, p0.tol, unit_source=p0.unit_source, prior=0.8))
    for i, sp in enumerate(spans):
        sp.span_id = f"{id_prefix}{i}"
    return spans
