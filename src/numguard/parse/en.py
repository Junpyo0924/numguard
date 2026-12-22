"""English numeric grammar → canonical spans.

₩ / KRW / won and other currencies, scale words (trillion/tn, billion/bn, million/mn/m, k),
percent vs percentage points, ratios (x, times), counts (shares, people), ISO and written dates,
quarters / halves / nine-month periods / fiscal years, bare years, ordinal references, and
sign cues ("loss of", "down", "fell", "decline", leading minus).
"""

from __future__ import annotations

import itertools
import re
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
SCALE = {
    "trillion": Decimal(10) ** 12,
    "tn": Decimal(10) ** 12,
    "trn": Decimal(10) ** 12,
    "billion": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "b": Decimal(10) ** 9,
    "million": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "mln": Decimal(10) ** 6,
    "m": Decimal(10) ** 6,
    "thousand": Decimal(10) ** 3,
    "k": Decimal(10) ** 3,
    "": Decimal(1),
}
SCALE_RE = (
    r"(?:[ \u00a0]?(?P<scale>trillion|billion|million|thousand|trn|tn|bn|mln|mn)\b|(?P<scale1>[mk])\b)?"
)
CUR_SYMBOL = {
    "₩": "KRW",
    "krw": "KRW",
    "us$": "USD",
    "usd": "USD",
    "$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "jpy": "JPY",
    "¥": "JPY",
    "cny": "CNY",
    "rmb": "CNY",
    "gbp": "GBP",
    "£": "GBP",
    "hkd": "HKD",
    "sgd": "SGD",
    "a$": "AUD",
    "aud": "AUD",
    **{c.lower(): c for c in ISO_CODES},
}
CUR_WORD = {
    "won": "KRW",
    "krw": "KRW",
    "dollars": "USD",
    "usd": "USD",
    "euros": "EUR",
    "euro": "EUR",
    "eur": "EUR",
    "yen": "JPY",
    "jpy": "JPY",
    "yuan": "CNY",
    "cny": "CNY",
    **{c.lower(): c for c in ISO_CODES},
}

PREFIX_CUR_RE = re.compile(
    rf"(?P<neg>[-−]\s?)?(?P<cur>₩|KRW|US\$|USD|A\$|AUD|\$|EUR|€|JPY|¥|CNY|RMB|GBP|£|HKD|SGD|KZT|VND|IDR|INR|THB|PLN|CAD|CHF|SAR|AED|QAR|MXN|BRL|TRY|PHP|MYR|TWD|NZD|SEK|NOK|DKK|CZK|HUF|KWD|ZAR)\s?(?P<neg2>[-−])?(?P<num>{NUM}){SCALE_RE}",
    re.I,
)
SUFFIX_CUR_RE = re.compile(
    rf"(?<![\w.,])(?P<neg>[-−])?(?P<num>{NUM}){SCALE_RE}\s?(?P<cur>won|KRW|dollars|USD|euros?|EUR|yen|JPY|yuan|CNY|KZT|VND|IDR|INR|THB|PLN|CAD|CHF|SAR|AED|QAR|MXN|BRL|TRY|PHP|MYR|TWD|NZD|SEK|NOK|DKK|CZK|HUF|KWD|ZAR)\b",
    re.I,
)
PP_RE = re.compile(
    rf"(?<![\w.,])(?P<neg>[-−+])?(?P<num>{NUM})\s?(?:percentage[-\s]points?|pct\.?\s?points?|ppts?|pp|%\s?p(?:ts?)?\b|%\s?points?|% pt)",
    re.I,
)
PCT_RE = re.compile(rf"(?<![\w.,])(?P<neg>[-−+])?(?P<num>{NUM})\s?(?:%|per\s?cent\b|percent\b)", re.I)
RATIO_RE = re.compile(rf"(?<![\w.,])(?P<num>{NUM})\s?(?:x\b|times\b|-fold\b|×)", re.I)
COUNT_RE = re.compile(
    rf"(?<![\w.,])(?P<neg>[-−])?(?P<num>{NUM}){SCALE_RE}\s?(?P<unit>(?:common |preferred |treasury |new |ordinary |class [a-z] )?shares?|people|persons|employees|directors|members|units|cases|tonnes|tons|vehicles|households|accounts|days|months|years|weeks)\b",
    re.I,
)
SCALED_PLAIN_RE = re.compile(
    rf"(?<![\w.,])(?P<neg>[-−])?(?P<num>{NUM})\s?(?P<scale>trillion|billion|million|thousand)\b", re.I
)
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]
    )
}
MON_RE = r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
DATE_RES = [
    re.compile(r"(?<![\d-])(?P<y>(?:19|20)\d{2})-(?P<m>\d{2})-(?P<d>\d{2})(?![\d-])"),
    re.compile(rf"{MON_RE}\s(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s(?P<y>(?:19|20)\d{{2}})\b"),
    re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s{MON_RE}\s(?P<y>(?:19|20)\d{{2}})\b"),
    re.compile(r"(?<![\d.])(?P<y>(?:19|20)\d{2})[./](?P<m>\d{1,2})[./](?P<d>\d{1,2})(?![\d.])"),
]
MD_NUM_RE = re.compile(r"(?<![\d\-./])(?P<m>0?[1-9]|1[0-2])-(?P<d>[0-3]\d)(?![\d\-])")
QNOTE_RE = re.compile(r"(?<![\d.])(?P<y>(?:19|20)?\d{2})\s?[.']?\s?(?P<q>[1-4])Q\b")
MD_EN_RE = re.compile(rf"\b{MON_RE}\s(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?!,?\s(?:19|20)\d{{2}})(?![,.]?\d|/)")
YM_ISO_RE = re.compile(r"(?<![\d-])(?P<y>(?:19|20)\d{2})-(?P<m>0[1-9]|1[0-2])(?![\d-])")
YEAR_RANGE_RE = re.compile(r"(?<![\w.,])(?P<a>(?:19|20)\d{2})\s?[-–~]\s?(?P<b>(?:19|20)\d{2})(?![\w,])")
MONTH_YEAR_RE = re.compile(rf"\b{MON_RE}\s(?P<y>(?:19|20)\d{{2}})\b")
QUARTER_RES = [
    re.compile(r"\bQ(?P<q>[1-4])(?:[ ]?(?P<y>(?:19|20)\d{2})|'(?P<yy>\d{2})|[ ]?FY(?P<y3>\d{2,4}))\b"),
    re.compile(r"\b(?P<q2>[1-4])Q[ ']?(?P<yy>\d{2})\b"),
    re.compile(r"'(?P<yy>\d{2})[ ]?Q(?P<q>[1-4])\b"),
    re.compile(r"\b(?P<y>(?:19|20)\d{2})\s?Q(?P<q>[1-4])\b"),
    re.compile(
        r"\b(?P<ord>first|second|third|fourth|1st|2nd|3rd|4th)[-\s]quarter(?:\sof)?\s(?P<y>(?:19|20)\d{2})\b",
        re.I,
    ),
    re.compile(r"\bQ(?P<q>[1-4])\b(?![ ]?(?:(?:19|20)\d{2}\b|'\d{2}\b|FY))"),
    re.compile(
        r"\b(?P<ord>first|second|third|fourth|1st|2nd|3rd|4th)[-\s]quarter\b(?!\sof\s(?:19|20)\d{2})", re.I
    ),
]
HALF_RES = [
    re.compile(r"\b(?:H(?P<h>[12])|(?P<h2>[12])H)\s?(?P<y>(?:19|20)?\d{2})\b"),
    re.compile(r"\b(?P<ord>first|second)[-\s]half(?:\sof)?\s(?P<y>(?:19|20)\d{2})\b", re.I),
    re.compile(r"\b(?P<ord>first|second)[-\s]half\b(?!\sof\s(?:19|20)\d{2})", re.I),
]
NINE_M_RE = re.compile(
    r"(?<![\w.,])(?:(?i:nine[-\s]months?|9 months|first three quarters|year[-\s]to[-\s]date)|9M|YTD)\b"
    r"(?:\s(?:of\s)?(?P<y>(?:19|20)\d{2}))?"
)
FY_RE = re.compile(r"\b(?:FY\s?|fiscal\s(?:year\s)?)(?P<y>(?:19|20)\d{2}|\d{2})\b", re.I)
YEAR_RE = re.compile(r"(?<![\w.,₩$€£¥-])(?P<y>(?:19|20)\d{2})(?!\w|,\d|\.\d|-\d|\s?%)")
ORD_RE = re.compile(
    r"\b(?:Article|Art\.|Paragraph|Item|Clause|No\.|Series|Round|Term)\s(?P<n>\d+)(?:\((?P<p>\d+)\))?", re.I
)
ORDN_RE = re.compile(r"\b(?P<n>\d+)(?:st|nd|rd|th)\b")
SKIP_RES = [
    re.compile(r"\+?\d{1,3}[-\s]\d{1,4}[-\s]\d{3,4}[-\s]\d{4}|\b\d{2,4}-\d{3,4}-\d{4}\b"),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]\.?m\.?)?", re.I),
    re.compile(r"(?:https?://|www\.)\S+"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"\b(?:K-IFRS|IFRS)\s?\d+", re.I),
]
NUM_RE = re.compile(rf"(?<![\w.,])(?P<neg>[-−])?(?P<num>{NUM})(?![\w])")
NEG_BEFORE_RE = re.compile(
    r"\b(?:(?:net |operating |pre-tax |quarterly |a )?loss(?:es)?(?: attributable to [a-z ,'’-]{1,45}?)?(?: of| was| widened to| narrowed to| at)?|deficit of|down(?: by)?|fell(?: by)?|falls?(?: by)?|falling(?: by)?|drops?(?: by)?|dropping(?: by)?|shortfall(?: of)?|less|deduct(?:ed|ion of|ions of)?|impairment(?: loss(?:es)?)?(?: of)?|declined?(?: by)?|decreased?(?: by)?|dropped(?: by)?|lower by|shr[aui]nk(?: by)?|negative|minus|slid|slumped(?: by)?|contracted(?: by)?)\s*$",
    re.I,
)
NEG_AFTER_RE = re.compile(
    r"^\s*(?:loss|net loss|operating loss|decline|decrease|drop|lower|down|deficit|below)\b", re.I
)


DEDUCTION_LIST_RE = re.compile(r"\b(?:sales |revenue )?(?:deductions?|losses)\s*:", re.I)
KO_AMOUNT_RE = re.compile(
    r"(?<![\w.,])\d[\d,]*(?:\.\d+)?\s?"
    r"(?:조(?:\s?\d[\d,]*\s?억)?(?:\s?\d[\d,]*\s?만)?|억(?:\s?\d[\d,]*\s?만)?|백만|천|만)?\s?원"
)


def _date_ok(y: int, m: int, d: int) -> bool:
    try:
        date(y, m, d)
    except ValueError:
        return False
    return True


def _ord_q(s: str) -> int:
    return {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}[
        s.lower()
    ]


def _year(y: str, fy: int | None) -> int:
    if len(y) == 2:
        return 2000 + int(y)
    return int(y)


def _neg_cue(text: str, s: int, e: int) -> bool:
    before = text[max(0, s - 72) : s]
    before = re.sub(r"[₩$€£¥]\s?$|(?:KRW|USD|EUR)\s?$", "", before)
    return bool(NEG_BEFORE_RE.search(before)) or bool(NEG_AFTER_RE.match(text[e : e + 20]))


def parse_en(
    text: str,
    filing_date: date | None = None,
    id_prefix: str = "en",
    segments: list[tuple[int, int, str]] | None = None,
) -> list[Span]:
    """Parse every numeric expression in an English text.

    ``segments`` optionally labels character ranges (headline / summary / full:N).
    """
    spans: list[Span] = []
    taken: list[tuple[int, int]] = []
    skip = [(m.start(), m.end()) for r in SKIP_RES for m in r.finditer(text)]
    fy = filing_date.year if filing_date else None

    def free(s: int, e: int) -> bool:
        return not any(a < e and s < b for a, b in taken) and not any(a < e and s < b for a, b in skip)

    def add(s: int, e: int, interps: list[Interp], **kw: object) -> None:
        sp = Span(span_id="", lang="en", start=s, end=e, text=text[s:e], interps=interps)
        for k, v in kw.items():
            setattr(sp, k, v)
        if segments:
            for a, b, lab in segments:
                if a <= s < b:
                    sp.segment = lab
                    break
        spans.append(sp)
        taken.append((s, e))

    # ---- dates and periods first (they contain digits that must not be read as amounts)
    for pat in DATE_RES:
        for m in pat.finditer(text):
            if not free(m.start(), m.end()):
                continue
            g = m.groupdict()
            mo = MONTHS[_full_month(g["mon"])] if g.get("mon") else int(g["m"])
            y, d = int(g["y"]), int(g["d"])
            if _date_ok(y, mo, d):
                dt = date(y, mo, d)
                add(
                    m.start(),
                    m.end(),
                    [Interp(QType.DATE, Decimal(dt.toordinal()), key=dt.isoformat())],
                    digits=dt.isoformat(),
                )
    for m in MD_EN_RE.finditer(text):
        if free(m.start(), m.end()) and fy:
            mo, d = MONTHS[_full_month(m.group("mon"))], int(m.group("d"))
            if _date_ok(fy, mo, d):
                dt = date(fy, mo, d)
                add(
                    m.start(),
                    m.end(),
                    [Interp(QType.DATE, Decimal(dt.toordinal()), key=dt.isoformat(), prior=0.8)],
                    digits=dt.isoformat(),
                    meta={"year_inferred": "1"},
                )
    for m in YM_ISO_RE.finditer(text):
        if free(m.start(), m.end()):
            key = f"{m.group('y')}-{m.group('m')}"
            add(m.start(), m.end(), [Interp(QType.PERIOD, key=key)], digits=key)
    for m in YEAR_RANGE_RE.finditer(text):
        if free(m.start(), m.end()) and int(m.group("a")) <= int(m.group("b")):
            for grp in ("a", "b"):
                s0, e0 = m.span(grp)
                add(
                    s0, e0, [Interp(QType.YEAR, Decimal(m.group(grp)), key=m.group(grp))], digits=m.group(grp)
                )
    for m in MD_NUM_RE.finditer(text):
        if free(m.start(), m.end()) and fy and _date_ok(fy, int(m.group("m")), int(m.group("d"))):
            dt = date(fy, int(m.group("m")), int(m.group("d")))
            add(
                m.start(),
                m.end(),
                [Interp(QType.DATE, Decimal(dt.toordinal()), key=dt.isoformat(), prior=0.8)],
                digits=dt.isoformat(),
                meta={"year_inferred": "1"},
            )
    for m in QNOTE_RE.finditer(text):
        if free(m.start(), m.end()):
            yv = m.group("y")
            y = int(yv) if len(yv) == 4 else 2000 + int(yv)
            add(
                m.start(),
                m.end(),
                [Interp(QType.PERIOD, key=f"{y}Q{m.group('q')}")],
                digits=f"Q{m.group('q')}",
            )
    for m in MONTH_YEAR_RE.finditer(text):
        if free(m.start(), m.end()):
            key = f"{int(m.group('y'))}-{MONTHS[_full_month(m.group('mon'))]:02d}"
            add(m.start(), m.end(), [Interp(QType.PERIOD, key=key)], digits=key)
    for pat in QUARTER_RES:
        for m in pat.finditer(text):
            if not free(m.start(), m.end()):
                continue
            g = m.groupdict()
            q = int(g.get("q") or g.get("q2") or _ord_q(g["ord"]))
            yv = g.get("y") or g.get("yy") or g.get("y3")
            ys = [_year(yv, fy)] if yv else ([fy] if fy else [])
            if ys:
                add(
                    m.start(),
                    m.end(),
                    [Interp(QType.PERIOD, key=f"{ys[0]}Q{q}", prior=1.0 if yv else 0.8)],
                    digits=f"Q{q}",
                    meta={} if yv else {"year_inferred": "1"},
                )
    for pat in HALF_RES:
        for m in pat.finditer(text):
            if not free(m.start(), m.end()):
                continue
            g = m.groupdict()
            h = int(g.get("h") or g.get("h2") or (1 if g["ord"].lower() == "first" else 2))
            ys = [_year(g["y"], fy)] if g.get("y") else ([fy] if fy else [])
            if ys:
                add(m.start(), m.end(), [Interp(QType.PERIOD, key=f"{ys[0]}H{h}")], digits=f"H{h}")
    for m in NINE_M_RE.finditer(text):
        if free(m.start(), m.end()):
            y9 = int(m.group("y")) if m.group("y") else fy
            if y9:
                add(m.start(), m.end(), [Interp(QType.PERIOD, key=f"{y9}M9", prior=0.8)], digits="M9")
    for m in FY_RE.finditer(text):
        if free(m.start(), m.end()):
            y = _year(m.group("y"), fy)
            add(
                m.start(),
                m.end(),
                [Interp(QType.PERIOD, key=f"{y}FY"), Interp(QType.YEAR, Decimal(y), key=str(y), prior=0.8)],
                digits=str(y),
            )
    for m in ORD_RE.finditer(text):
        if free(m.start(), m.end()):
            add(
                m.start(),
                m.start() + len(m.group(0).split("(")[0]),
                [Interp(QType.ORDINAL, Decimal(m.group("n")))],
                digits=m.group("n"),
            )
            if m.group("p"):
                ps = m.start() + m.group(0).index("(") + 1
                add(
                    ps,
                    ps + len(m.group("p")),
                    [Interp(QType.ORDINAL, Decimal(m.group("p")))],
                    digits=m.group("p"),
                )

    # ---- Korean-unit amounts written inside English text, e.g. "(14,903억원)", "1조 2,000억 원"
    for m in KO_AMOUNT_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        from numguard.parse.ko import parse_ko  # local import: ko is the heavier module

        sub = [
            k
            for k in parse_ko(m.group(0), filing_date, id_prefix="x")
            if any(i.qtype == QType.CURRENCY for i in k.interps)
        ]
        if len(sub) == 1:
            k = sub[0]
            ks, ke = m.start() + k.start, m.start() + k.end
            add(ks, ke, k.interps, digits=k.digits, decimals=k.decimals, sign=k.sign,
                neg_cue=_neg_cue(text, ks, ke), meta={"ko_unit_in_en": "1"})  # fmt: skip

    # ---- amounts
    def amount(m: re.Match[str], qt: QType, cur: str | None) -> None:
        if not free(m.start(), m.end()):
            return
        g = m.groupdict()
        num = g["num"]
        scale_word = (g.get("scale") or g.get("scale1") or "").lower()
        sc = SCALE[scale_word]
        if scale_word in ("m", "k") and qt != QType.CURRENCY:
            sc = Decimal(1)
        v = to_decimal(num)
        decs = count_decimals(num)
        sign = -1 if (g.get("neg") in ("-", "−") or g.get("neg2") in ("-", "−")) else 1
        tol = half_step(decs, sc) if (decs or sc > 1) else Decimal(0)
        e = m.end()
        if not scale_word and qt == QType.CURRENCY:
            # "₩1,445" — tolerance from integer display
            tol = Decimal(0) if decs == 0 else tol
        add(
            m.start(),
            e,
            [Interp(qt, v * sc * sign, tol, currency=cur, scale=sc, unit_source=UnitSource.INLINE)],
            sign=sign,
            neg_cue=_neg_cue(text, m.start(), e),
            digits=sig_digits(num),
            decimals=decs,
            meta={"scale_word": scale_word},
        )

    for m in PREFIX_CUR_RE.finditer(text):
        amount(m, QType.CURRENCY, CUR_SYMBOL[m.group("cur").lower()])
    for m in SUFFIX_CUR_RE.finditer(text):
        amount(
            m,
            QType.CURRENCY,
            CUR_WORD[
                m.group("cur").lower().rstrip("s")
                if m.group("cur").lower() == "euros"
                else m.group("cur").lower()
            ],
        )
    for m in PP_RE.finditer(text):
        amount(m, QType.PP, None)
    for m in PCT_RE.finditer(text):
        amount(m, QType.PERCENT, None)
    for m in RATIO_RE.finditer(text):
        amount(m, QType.RATIO, None)
    for m in COUNT_RE.finditer(text):
        amount(m, QType.COUNT, None)
    for m in SCALED_PLAIN_RE.finditer(text):
        amount(m, QType.PLAIN, None)
    for m in YEAR_RE.finditer(text):
        if free(m.start(), m.end()):
            add(
                m.start(),
                m.end(),
                [Interp(QType.YEAR, Decimal(m.group("y")), key=m.group("y"))],
                digits=m.group("y"),
            )
    for m in ORDN_RE.finditer(text):
        if free(m.start(), m.end()):
            add(m.start(), m.end(), [Interp(QType.ORDINAL, Decimal(m.group("n")))], digits=m.group("n"))
    for m in NUM_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        num = m.group("num")
        decs = count_decimals(num)
        v = to_decimal(num)
        pre = text[m.start() - 1 : m.start()] if m.start() else ""
        sign = -1 if m.group("neg") and (pre == "" or pre in " (:/[\n") else 1
        add(
            m.start(),
            m.end(),
            [Interp(QType.PLAIN, v * sign, half_step(decs, Decimal(1)) if decs else Decimal(0))],
            sign=sign,
            neg_cue=_neg_cue(text, m.start(), m.end()),
            digits=sig_digits(num),
            decimals=decs,
        )
    spans.sort(key=lambda x: x.start)
    # a list headed "Sales deductions: Korea ₩110.2bn, China ₩237.4bn" states amounts that are negative in
    # the source; the header word carries the sign for every amount up to the end of the sentence
    for m in DEDUCTION_LIST_RE.finditer(text):
        end = re.search(r"\.(?:\s|$)|;|\n", text[m.end() :])
        stop = m.end() + (end.start() if end else len(text))
        for sp in spans:
            if m.end() <= sp.start < stop and sp.qtype == QType.CURRENCY:
                sp.neg_cue = True
    # coordinated changes inherit a decline cue: "down 7.8% from October and 5.7% from a year earlier",
    # also across the base amounts in between: "down 8.4% from ₩76.310bn in October and 8.1% from ₩76.111bn"
    last_rate: dict[tuple[str, QType], Span] = {}
    for b in spans:
        if b.qtype not in (QType.PERCENT, QType.PP):
            continue
        a = last_rate.get((b.segment, b.qtype))
        if (
            a is not None
            and a.neg_cue
            and not b.neg_cue
            and b.sign > 0
            and b.start - a.end < 80
            and not re.search(
                r"\b(?:up\b|rose|rise|rising|increas|gain|grew|grow|higher|but\b|while\b|whereas\b)|[;.]\s",
                text[a.end : b.start],
                re.I,
            )
            # a direction word right after the figure: "and 151.9% higher", "a 9.0% increase"
            and not re.match(
                r"\s*(?:up|higher|more|increase|rise|growth|gain)\b", text[b.end : b.end + 20], re.I
            )
        ):
            b.neg_cue = True
        last_rate[(b.segment, b.qtype)] = b
    # ranges "₩1bn-₩2bn", "1,000 to 2,000 shares"
    for a, b in itertools.pairwise(spans):
        if re.fullmatch(r"\s*(?:-|–|~|to)\s*", text[a.end : b.start]):
            a.is_range_part = b.is_range_part = True
            if a.primary.qtype == QType.PLAIN and b.primary.qtype in (
                QType.CURRENCY,
                QType.PERCENT,
                QType.COUNT,
            ):
                bi = b.primary
                a.interps.insert(
                    0,
                    Interp(
                        bi.qtype,
                        a.primary.value * bi.scale,
                        a.primary.tol * bi.scale,
                        currency=bi.currency,
                        scale=bi.scale,
                        unit_source=UnitSource.INLINE,
                    ),
                )
    for i, sp in enumerate(spans):
        sp.span_id = f"{id_prefix}{i}"
    return spans


def _full_month(s: str) -> str:
    s = s.lower().rstrip(".")
    for full in MONTHS:
        if full.startswith(s[:3]):
            return full
    raise ValueError(s)


def summary_text(headline: str, summary: str, full: list[str]) -> tuple[str, list[tuple[int, int, str]]]:
    """Concatenate the parts of a generated summary and return segment ranges."""
    parts = [("headline", headline), ("summary", summary)] + [(f"full:{i}", x) for i, x in enumerate(full)]
    out, segs, pos = [], [], 0
    for lab, t in parts:
        out.append(t)
        segs.append((pos, pos + len(t), lab))
        pos += len(t) + 1
    return "\n".join(out), segs
