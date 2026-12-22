"""Canonical numeric span representation shared by both language parsers.

A *span* is a numeric expression at a location in a text. Because a Korean number in a table can
mean different things depending on the unit header that governs it ("1,234" under "단위: 백만원, %"
is either ₩1,234m or 1,234%), a span carries one or more *interpretations*. The aligner chooses
among them; the English side normally has exactly one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum


class QType(StrEnum):
    CURRENCY = "currency"
    PERCENT = "percent"
    PP = "percentage_point"
    RATIO = "ratio"  # 배, x
    COUNT = "count"  # shares, people, units
    PLAIN = "plain"  # bare number, unit unknown
    DATE = "date"
    PERIOD = "period"  # 2026Q3, 2026H1, 2026FY, 2026M9 (nine months)
    YEAR = "year"
    ORDINAL = "ordinal"  # 제60조, Article 60, 제58기, 3rd


class UnitSource(StrEnum):
    INLINE = "inline"  # unit written next to the number (5억원, ₩1.2bn, 8.5%)
    HEADER = "header"  # table-level "단위 : 백만원"
    LABEL = "label"  # field label such as "계약금액(원)"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class Interp:
    """One reading of a span. ``value`` is in base units (won, dollars, percent units, shares)."""

    qtype: QType
    value: Decimal = Decimal(0)
    # absolute half-step implied by displayed precision, in base units (0 for exact integers)
    tol: Decimal = Decimal(0)
    currency: str | None = None  # ISO 4217 code for CURRENCY
    scale: Decimal = Decimal(1)  # multiplier applied to the written digits (1e8 for 억, 1e6 for 백만원)
    unit_source: UnitSource = UnitSource.NONE
    key: str | None = None  # canonical key for DATE (YYYY-MM-DD), PERIOD (2026Q3), YEAR (2026)
    prior: float = 1.0  # how plausible this reading is (1 = explicit, <1 = inferred)

    @property
    def signed_value(self) -> Decimal:
        return self.value


@dataclass(slots=True)
class Span:
    span_id: str
    lang: str  # "ko" | "en"
    start: int
    end: int
    text: str
    interps: list[Interp]
    sign: int = 1  # explicit numeric sign of the written number (−, △, parentheses)
    neg_cue: bool = False  # a nearby word says loss/decline/적자/감소
    in_table: bool = False
    segment: str = ""  # en: headline | summary | full:N ; ko: section label
    digits: str = ""  # the significant digits as written, for transposition checks
    decimals: int = 0  # displayed decimals
    is_range_part: bool = False
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def primary(self) -> Interp:
        return max(self.interps, key=lambda i: i.prior)

    @property
    def qtype(self) -> QType:
        return self.primary.qtype

    @property
    def effective_negative(self) -> bool:
        return self.sign < 0 or self.neg_cue


def half_step(decimals: int, scale: Decimal) -> Decimal:
    """Half of the last displayed digit, in base units. ``1.23`` × 1e12 → 0.005e12."""
    return (Decimal(5) * Decimal(10) ** (-(decimals + 1))) * scale


def to_decimal(s: str) -> Decimal:
    return Decimal(s.replace(",", "").replace(" ", ""))


def count_decimals(s: str) -> int:
    s = s.replace(",", "")
    return len(s.split(".", 1)[1]) if "." in s else 0


def sig_digits(s: str) -> str:
    return s.replace(",", "").replace(".", "").lstrip("0") or "0"


# ISO 4217 codes recognised as currency prefixes/suffixes beyond the common ones (USD, EUR, JPY, ...)
ISO_CODES: list[str] = [
    "KZT", "VND", "IDR", "INR", "THB", "PLN", "CAD", "CHF", "SAR", "AED", "QAR", "MXN", "BRL",
    "TRY", "PHP", "MYR", "TWD", "NZD", "SEK", "NOK", "DKK", "CZK", "HUF", "KWD", "ZAR",
]  # fmt: skip
