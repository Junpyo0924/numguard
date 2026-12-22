"""Korean parser: real formats seen in DART filings (short excerpts only)."""

from datetime import date
from decimal import Decimal

import pytest

from numguard.parse.ko import parse_ko
from numguard.parse.types import QType, UnitSource

FD = date(2026, 10, 27)


def spans(text: str):  # type: ignore[no-untyped-def]
    return parse_ko(text, FD)


def values(text: str, qtype: QType | None = None) -> list[Decimal]:
    out = []
    for s in spans(text):
        i = s.primary
        if qtype is None or i.qtype == qtype:
            out.append(i.value)
    return out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1조 2,345억원", Decimal("1234500000000")),
        ("5천억원", Decimal("500000000000")),
        ("4,500억원", Decimal("450000000000")),
        ("1억 5,000만원", Decimal("150000000")),
        ("2,779,350천원", Decimal("2779350000")),
        ("12,345백만원", Decimal("12345000000")),
        ("약 2.2조원", Decimal("2200000000000")),
        ("[13,304]백만 원", Decimal("13304000000")),
    ],
)
def test_korean_amounts(text: str, expected: Decimal) -> None:
    assert expected in values(text, QType.CURRENCY)


def test_compound_count() -> None:
    assert values("3만 2천주", QType.COUNT) == [Decimal(32000)]


def test_article_is_not_trillion() -> None:
    s = spans("자본시장법 제176조 및 상법 376조에 따라")
    assert all(x.primary.qtype == QType.ORDINAL for x in s)
    assert [x.primary.value for x in s] == [Decimal(176), Decimal(376)]


def test_unit_header_propagates_with_alternatives() -> None:
    s = spans("1. 연결실적내용 단위 : 백만원, % 구분 매출액 12,028,356 2.02 2. 정보제공내역 7")
    big = next(x for x in s if x.text == "12,028,356")
    cur = [i for i in big.interps if i.qtype == QType.CURRENCY]
    assert cur[0].value == Decimal("12028356000000") and cur[0].unit_source == UnitSource.HEADER
    assert any(i.qtype == QType.PERCENT for i in next(x for x in s if x.text == "2.02").interps)
    # header scope ends at the next numbered section
    last = next(x for x in s if x.text == "7")
    assert not last.in_table


def test_footnote_unit_applies_backwards() -> None:
    s = spans("취득금액 한도 1,814,641 주2) 상기 금액 단위는 백만원 기준입니다.")
    x = next(x for x in s if x.text.startswith("1,814,641"))
    assert any(i.value == Decimal("1814641000000") for i in x.interps)


def test_label_units() -> None:
    s = spans("계약금액(원) 285,611,040,000 매출액대비(%) 2.5 참석(명) 7")
    assert s[0].primary.qtype == QType.CURRENCY and s[0].primary.unit_source == UnitSource.LABEL
    assert s[1].primary.qtype == QType.PERCENT
    assert s[2].primary.qtype == QType.COUNT


def test_row_label_scope_foreign_currency() -> None:
    s = spans("수주(백만불, 누계기준) 1,842 1,566 - - 652 182.52")
    x = next(x for x in s if x.text == "652")
    assert any(i.currency == "USD" and i.value == Decimal(652_000_000) for i in x.interps)


@pytest.mark.parametrize(
    ("text", "neg"),
    [("영업이익 △1,234", True), ("증감율 266,348 -35.77 -", True), ("③-4.25", True), ("1-2-3", False)],
)
def test_signs(text: str, neg: bool) -> None:
    s = [x for x in spans(text) if x.primary.qtype not in (QType.ORDINAL,)]
    target = s[-1] if text != "1-2-3" else s[1]
    assert (target.sign < 0) == neg


def test_parentheses_negative_only_in_tables() -> None:
    assert spans("(단위 : 억원) 순이익 (2,345)")[0].sign == -1
    assert all(x.sign == 1 for x in spans("다음과 같다 (1) 첫째"))


def test_decline_cue_after_number() -> None:
    s = spans("서비스수익은 전년동기대비 0.5% 감소하였습니다")
    assert s[0].neg_cue


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("2026-10-06", "2026-10-06"),
        ("2026.10.06", "2026-10-06"),
        ("2026. 12. 11", "2026-12-11"),
        ("2026년 10월 6일", "2026-10-06"),
        ("'25.7.1", "2025-07-01"),
        ("11월 12일", "2026-11-12"),
        ("1949.12.23", "1949-12-23"),
    ],
)
def test_dates(text: str, key: str) -> None:
    assert spans(text)[0].primary.key == key


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("2026-07-01 ~ 2026-09-30", "2026Q3"),
        ("2026-01-01 ~ 2026-06-30", "2026H1"),
        ("2026-01-01 ~ 2026-09-30", "2026M9"),
        ("2025-01-01 ~ 2025-12-31", "2025FY"),
        ("2026년 3분기", "2026Q3"),
        ("26.3Q", "2026Q3"),
    ],
)
def test_periods(text: str, key: str) -> None:
    assert key in {i.key for s in spans(text) for i in s.interps if i.qtype == QType.PERIOD}


def test_quarter_without_year_uses_filing_year() -> None:
    keys = [i.key for i in spans("3분기 실적")[0].interps]
    assert keys[0] == "2026Q3"


def test_percent_pp_ratio() -> None:
    s = spans("10.5%p 상승, 1.5배, 8.54%")
    assert [x.primary.qtype for x in s] == [QType.PP, QType.RATIO, QType.PERCENT]


def test_foreign_currency_prefix_and_scale() -> None:
    s = spans("JPY 120억(약 1,006억원), USD 216,286천에서, USD 약 35억불")
    cur = [(i.currency, i.value) for x in s for i in x.interps if i.qtype == QType.CURRENCY]
    assert ("JPY", Decimal(12_000_000_000)) in cur
    assert ("KRW", Decimal(100_600_000_000)) in cur
    assert ("USD", Decimal(216_286_000)) in cur
    assert ("USD", Decimal(3_500_000_000)) in cur


def test_skips_phone_time_and_url() -> None:
    s = spans("전화번호 02-6360-3077 시간 14:00 www.shinhangroup.com")
    assert s == []


def test_ratio_colon_is_not_time() -> None:
    assert [x.primary.value for x in spans("63:37")] == [Decimal(63), Decimal(37)]


def test_years_and_ranges() -> None:
    keys = {i.key for s in spans("'28년 이익, 2027~2030년") for i in s.interps}
    assert {"2028", "2027", "2030"} <= keys


def test_table_dash_is_zero() -> None:
    s = spans("(단위 : 주) 기초 3,436,397 처분 - 소각 -")
    assert sum(1 for x in s if x.meta.get("dash")) == 2


def test_won_per_dollar_rate() -> None:
    s = spans("매매기준환율(@1,359.6/$)을 적용")
    assert s[0].primary.qtype == QType.CURRENCY and s[0].primary.currency == "KRW"


def test_year_end_reads_as_date_too() -> None:
    from datetime import date as _d

    (sp,) = parse_ko("최근매출액은 2025년 말 연결재무제표 기준임", _d(2026, 10, 19), "k")
    assert {i.key for i in sp.interps} == {"2025", "2025-12-31"}
    (sp2,) = parse_ko("2025년 말레이시아 법인", _d(2026, 10, 19), "k")
    assert {i.key for i in sp2.interps} == {"2025"}


def test_quoted_footnote_unit_and_spread_v033() -> None:
    from numguard.parse.types import QType as _Q

    sp = parse_ko("자본금의 액 1,629,676 주2) 상기 금액 단위는 '백만원' 기준입니다.", None, "k")
    v = next(s for s in sp if s.text.startswith("1,629,676"))
    assert any(i.value == 1_629_676_000_000 for i in v.interps)
    sp2 = parse_ko("등급민평금리 + 가산금리(1.175%) + 연 1.500%(최초)", None, "k")
    for s in sp2:
        if s.primary.qtype == _Q.PERCENT:
            assert any(i.qtype == _Q.PP for i in s.interps)
    sp3 = parse_ko("계약금액 KZT 403,200,000,209", None, "k")
    assert any(i.currency == "KZT" for s in sp3 for i in s.interps)


def test_footnote_unit_scope_v034() -> None:
    """Footnote unit starts at the table title, skips item numbers and counts; '7 불참' is not USD."""
    text = (
        "7. 이사회결의일 참석(명) 7 불참(명) 0 9. 취득예정주식(주) 4,389,173 "
        "【자기주식 취득금액 한도】 항 목 금 액 1. 순자산액 5,257,339 12. 기타 - "
        "주2) 상기 금액 단위는 '백만원' 기준입니다."
    )
    sp = {s.text: s for s in parse_ko(text, None, "k")}
    # before the table title: no ₩ million reading
    assert not any(i.scale == 10**6 for i in sp["4,389,173"].interps)
    # inside the table: amounts take the unit, item numbers do not
    assert any(i.value == 5_257_339_000_000 for i in sp["5,257,339"].interps)
    assert not any(i.qtype == QType.CURRENCY for i in sp["12"].interps)
    assert not any(i.qtype == QType.CURRENCY for i in sp["1"].interps)
    # "7 불참" is a count, not USD 7
    assert not any(i.currency == "USD" for i in sp["7"].interps)
    assert any(i.currency == "USD" for s in parse_ko("단가 7불", None, "k") for i in s.interps)


@pytest.mark.parametrize(
    "text",
    ["자본총계 : 120,039억원 (+7%)", "전년동기누계대비증감율 : +7.8%", "전년 대비 +6.0% 증가"],
)
def test_growth_rate_with_plus_is_not_spread_v034(text: str) -> None:
    sp = next(s for s in parse_ko(text, None, "k") if s.primary.qtype == QType.PERCENT)
    assert all(i.qtype != QType.PP for i in sp.interps)


def test_rate_sum_plus_is_spread_v034() -> None:
    sp = [s for s in parse_ko("민평금리 + 1.0%", None, "k") if s.primary.qtype == QType.PERCENT]
    assert any(i.qtype == QType.PP for i in sp[0].interps)
