"""English parser: notation seen in generated summaries."""

from datetime import date
from decimal import Decimal

import pytest

from numguard.parse.en import parse_en, summary_text
from numguard.parse.types import QType

FD = date(2026, 10, 27)


def first(text: str):  # type: ignore[no-untyped-def]
    return parse_en(text, FD)[0]


@pytest.mark.parametrize(
    ("text", "value", "tol"),
    [
        ("₩1.59tn", Decimal("1590000000000"), Decimal("5000000000")),
        ("₩12,028,356mn", Decimal("12028356000000"), Decimal("500000")),
        ("₩285,611,040,000", Decimal("285611040000"), Decimal(0)),
        ("₩240m", Decimal("240000000"), Decimal("500000")),
        ("KRW 1.2 trillion", Decimal("1200000000000"), Decimal("50000000000")),
        ("12 trillion won", Decimal("12000000000000"), Decimal("500000000000")),
        ("₩5,257,339 million", Decimal("5257339000000"), Decimal("500000")),
    ],
)
def test_currency(text: str, value: Decimal, tol: Decimal) -> None:
    i = first(text).primary
    assert i.qtype == QType.CURRENCY and i.value == value and i.tol == tol


def test_foreign_currency() -> None:
    assert first("USD 210,240,000").primary.currency == "USD"
    assert first("JPY 12bn").primary.value == Decimal(12_000_000_000)
    assert first("USD 261,069 thousand").primary.value == Decimal(261_069_000)


def test_single_letter_scale_not_across_newline() -> None:
    text, segs = summary_text("h", "A. price: ₩449,919", ["B. other"])
    s = parse_en(text, FD, segments=segs)
    assert s[0].primary.value == Decimal(449919)


@pytest.mark.parametrize(
    ("text", "qt"),
    [
        ("8.54%", QType.PERCENT),
        ("1.2 percentage points", QType.PP),
        ("0.3pp", QType.PP),
        ("1.5x", QType.RATIO),
        ("2,053,430 treasury shares", QType.COUNT),
    ],
)
def test_types(text: str, qt: QType) -> None:
    assert first(text).primary.qtype == qt


@pytest.mark.parametrize(
    ("text", "neg_cue", "sign"),
    [
        ("net loss of ₩502.3bn", True, 1),
        ("profit fell 5.99%", True, 1),
        ("profit fell to ₩1.2bn", False, 1),
        ("Q3 operating profit falls 70.9%", True, 1),
        ("-₩502.256bn", False, -1),
        ("(-5.99% QoQ)", False, -1),
        ("a 5.99% decrease", True, 1),
    ],
)
def test_sign_cues(text: str, neg_cue: bool, sign: int) -> None:
    s = next(x for x in parse_en(text, FD) if x.primary.qtype not in (QType.PERIOD,))
    assert s.neg_cue == neg_cue and s.sign == sign


def test_coordinated_decline_cue() -> None:
    s = parse_en("down 7.8% from October and 5.7% from a year earlier", FD)
    pct = [x for x in s if x.primary.qtype == QType.PERCENT]
    assert all(x.neg_cue for x in pct)


def test_section_dash_is_not_minus() -> None:
    s = parse_en("section 17(1)-2", FD)
    assert all(x.sign == 1 for x in s)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("2026-10-06", "2026-10-06"),
        ("October 6, 2026", "2026-10-06"),
        ("6 October 2026", "2026-10-06"),
        ("Q3 2026", "2026Q3"),
        ("3Q26", "2026Q3"),
        ("'26 Q3", "2026Q3"),
        ("third quarter of 2025", "2025Q3"),
        ("first half of 2026", "2026H1"),
        ("nine months", "2026M9"),
        ("FY2025", "2025FY"),
        ("December 2026", "2026-12"),
        ("1983-08", "1983-08"),
        ("12-31", "2026-12-31"),
    ],
)
def test_calendar(text: str, key: str) -> None:
    assert first(text).primary.key == key


def test_month_day_not_price() -> None:
    s = parse_en("Jun 5,850/5,160", FD)
    assert [x.primary.value for x in s] == [Decimal(5850), Decimal(5160)]


def test_quarter_does_not_eat_following_number() -> None:
    s = parse_en("pre-tax profit Q3 83.98% to -71.68%", FD)
    assert [x.text for x in s] == ["Q3", "83.98%", "-71.68%"]


def test_year_range_and_ordinals() -> None:
    s = parse_en("buybacks in 2027-2030 under Article 60(1), 3rd series", FD)
    assert [(x.primary.qtype, x.primary.value) for x in s if x.primary.qtype == QType.YEAR] == [
        (QType.YEAR, Decimal(2027)),
        (QType.YEAR, Decimal(2030)),
    ]
    assert [x.primary.value for x in s if x.primary.qtype == QType.ORDINAL] == [
        Decimal(60),
        Decimal(1),
        Decimal(3),
    ]


def test_skips_phone_time_url() -> None:
    assert parse_en("call 02-6360-3077 at 14:00, see www.x.com/1", FD) == []


def test_segments() -> None:
    text, segs = summary_text("₩1bn deal", "Worth ₩1bn.", ["Amount: ₩1,000,000,000."])
    s = parse_en(text, FD, segments=segs)
    assert [x.segment for x in s] == ["headline", "summary", "full:0"]


def test_korean_unit_amount_inside_english() -> None:
    sp = parse_en("Revenue is ₩1.49tn (14,903억원), loss of 3,500억 원.", None, "e")
    got = {s.text: s for s in sp}
    assert got["14,903억원"].primary.value == 1_490_300_000_000
    assert got["14,903억원"].primary.currency == "KRW"
    assert got["3,500억 원"].neg_cue
    assert "14" not in got


@pytest.mark.parametrize(
    ("text", "surface", "neg"),
    [
        ("about ₩1,871 per share, 77.2% below the exchange price", "77.2%", True),
        ("the loss attributable to owners of the parent was ₩6.8bn", "₩6.8bn", True),
        ("Sales deductions: Korea ₩110.2bn, China ₩237.4bn. Net sales ₩3.0tn", "₩237.4bn", True),
        ("Sales deductions: Korea ₩110.2bn, China ₩237.4bn. Net sales ₩3.0tn", "₩3.0tn", False),
    ],
)
def test_negative_cues_v033(text: str, surface: str, neg: bool) -> None:
    (sp,) = [s for s in parse_en(text, None, "e") if s.text == surface]
    assert sp.neg_cue is neg


def test_iso_currency_code_and_year_before_comma() -> None:
    got = {s.text: s for s in parse_en("equivalent to KZT 403.200bn. In 2023, it launched", None, "e")}
    assert got["KZT 403.200bn"].primary.currency == "KZT"
    assert got["2023"].primary.qtype == QType.YEAR


def test_coordinated_decline_cue_across_base_amounts_v035() -> None:
    s = parse_en("down 8.4% from ₩76.310bn in October and 8.1% from ₩76.111bn a year earlier", FD)
    rates = [x for x in s if x.qtype == QType.PERCENT]
    assert [x.neg_cue for x in rates] == [True, True]
    for text in [
        "down 8.4% from ₩76.310bn in October but 8.1% higher than a year earlier",
        "decreased by 27.9% quarter-on-quarter and increased by 8.9% year-on-year",
        "down 37.47% from Q2 and 151.90% higher than a year earlier",
        "down 21.1% from Q2 2026 and 223.7% up from Q3 2025",
        "a 4.7% decrease in Korean sales to ₩963bn and a 9.0% increase in China sales",
    ]:
        rates2 = [x for x in parse_en(text, FD) if x.qtype == QType.PERCENT]
        assert [x.neg_cue for x in rates2] == [True, False], text
