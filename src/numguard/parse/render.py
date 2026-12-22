"""Render canonical values back to Korean or English notation.

Used for (1) property-based round-trip tests, (2) the P1 prompt (facts pre-converted to English
notation) and (3) the P2 pattern, where code — not the LLM — writes every number.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from numguard.parse.types import Interp, QType

KO_BIG = [(Decimal(10) ** 12, "조"), (Decimal(10) ** 8, "억"), (Decimal(10) ** 4, "만")]


def _commas(v: Decimal, decimals: int = 0) -> str:
    q = Decimal(1).scaleb(-decimals) if decimals else Decimal(1)
    v = v.quantize(q, rounding=ROUND_HALF_UP)
    return f"{v:,.{decimals}f}"


def ko_compound(v: Decimal) -> str:
    """Integer amount → '1조 2,345억 6,789만 1,234' (no unit). Zero groups are skipped."""
    if v != v.to_integral_value():
        raise ValueError("compound notation needs an integer")
    n = int(abs(v))
    parts: list[str] = []
    for unit, ch in KO_BIG:
        u = int(unit)
        if n >= u:
            parts.append(f"{n // u:,}{ch}")
            n %= u
    if n or not parts:
        parts.append(f"{n:,}")
    return ("-" if v < 0 else "") + " ".join(parts)


def ko_render(v: Decimal, style: str, currency_unit: str = "원") -> str:
    """Render a won amount in Korean notation.

    styles: plain ("1,234원"), compound ("1조 2,345억원"), eok ("12,345억원"), mn ("1,234백만원"),
    triangle ("△1,234원" for negatives).
    """
    neg = v < 0
    a = abs(v)
    if style == "plain":
        body = _commas(a, _decs(a))
        return ("-" if neg else "") + body + currency_unit
    if style == "triangle":
        return ("△" if neg else "") + _commas(a, _decs(a)) + currency_unit
    if style == "compound":
        return ("-" if neg else "") + ko_compound(a) + currency_unit
    if style == "eok":
        x = a / Decimal(10) ** 8
        return ("-" if neg else "") + _commas(x, _decs(x)) + "억" + currency_unit
    if style == "mn":
        x = a / Decimal(10) ** 6
        return ("-" if neg else "") + _commas(x, _decs(x)) + "백만" + currency_unit
    raise ValueError(style)


def _decs(v: Decimal) -> int:
    t = v.normalize().as_tuple()
    exp = t.exponent if isinstance(t.exponent, int) else 0
    return max(0, -exp)


EN_SCALES = {"tn": Decimal(10) ** 12, "bn": Decimal(10) ** 9, "mn": Decimal(10) ** 6, "m": Decimal(10) ** 6}


def en_render(v: Decimal, style: str, decimals: int | None = None, symbol: str = "₩") -> str:
    """Render a won amount in English notation.

    styles: plain ("₩1,234,567"), tn / bn / mn / m ("₩1.23tn"), words ("KRW 1.2 trillion"),
    suffix ("1.2 trillion won"). With ``decimals=None`` the exact value is written.
    """
    neg = v < 0
    a = abs(v)
    sign = "-" if neg else ""
    if style == "plain":
        return f"{sign}{symbol}{_commas(a, _decs(a) if decimals is None else decimals)}"
    if style in EN_SCALES:
        x = a / EN_SCALES[style]
        d = _decs(x) if decimals is None else decimals
        return f"{sign}{symbol}{_commas(x, d)}{style}"
    if style in ("words", "suffix"):
        for name, sc in (("trillion", 10**12), ("billion", 10**9), ("million", 10**6)):
            if a >= sc:
                x = a / Decimal(sc)
                d = _decs(x) if decimals is None else decimals
                num = _commas(x, d)
                return f"{sign}KRW {num} {name}" if style == "words" else f"{sign}{num} {name} won"
        return (
            f"{sign}KRW {_commas(a, _decs(a))}" if style == "words" else f"{sign}{_commas(a, _decs(a))} won"
        )
    raise ValueError(style)


def en_house_style(i: Interp, exact: bool = False) -> str:
    """House style for generated summaries (matches the Seoul Tape prompt):
    headline/summary: <₩1bn as ₩Xm, <₩1tn as ₩X.Xbn, else ₩X.XXtn; exact: bn with full precision."""
    q = i.qtype
    v = i.value
    if q == QType.CURRENCY:
        sym = {"KRW": "₩", "USD": "USD ", "EUR": "EUR ", "JPY": "JPY ", "CNY": "CNY "}.get(
            i.currency or "KRW", ""
        )
        if i.currency and i.currency != "KRW":
            if exact:
                return f"{'-' if v < 0 else ''}{sym}{_commas(abs(v), _decs(abs(v)))}"
            a = abs(v)
            if a >= 10**9:
                return f"{'-' if v < 0 else ''}{sym}{_commas(a / Decimal(10**9), 2)}bn"
            if a >= 10**6:
                return f"{'-' if v < 0 else ''}{sym}{_commas(a / Decimal(10**6), 1)}m"
            return f"{'-' if v < 0 else ''}{sym}{_commas(a, _decs(a))}"
        a = abs(v)
        if exact:
            return en_render(v, "bn") if a >= 10**9 else en_render(v, "plain")
        if a >= 10**12:
            return en_render(v, "tn", 2)
        if a >= 10**9:
            return en_render(v, "bn", 1)
        if a >= 10**6:
            return en_render(v, "m", 0)
        return en_render(v, "plain")
    if q == QType.PERCENT:
        return f"{_commas(v, _decs(v))}%"
    if q == QType.PP:
        return f"{_commas(v, _decs(v))} percentage points"
    if q == QType.RATIO:
        return f"{_commas(v, _decs(v))}x"
    if q in (QType.COUNT, QType.PLAIN, QType.ORDINAL):
        return _commas(v, _decs(v))
    if q in (QType.DATE, QType.YEAR):
        return i.key or ""
    if q == QType.PERIOD:
        k = i.key or ""
        if "Q" in k:
            y, qq = k.split("Q")
            return f"Q{qq} {y}"
        if "H" in k:
            y, h = k.split("H")
            return f"H{h} {y}"
        if k.endswith("M9"):
            return f"nine months of {k[:4]}"
        if k.endswith("FY"):
            return f"FY{k[:4]}"
        return k
    return str(v)
