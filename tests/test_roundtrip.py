"""Property tests: render a random value in Korean / English notation → parse → same value."""

from datetime import date
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from numguard.align.aligner import Status, align
from numguard.parse.en import parse_en
from numguard.parse.ko import parse_ko
from numguard.parse.render import en_render, ko_compound, ko_render
from numguard.parse.types import QType

FD = date(2026, 10, 27)
won = st.integers(min_value=1, max_value=99_999_999_999_999).map(Decimal)


def ko_value(text: str) -> Decimal:
    s = [x for x in parse_ko(text, FD) if x.primary.qtype == QType.CURRENCY]
    assert len(s) == 1, (text, [x.text for x in parse_ko(text, FD)])
    return s[0].primary.value


def en_value(text: str) -> Decimal:
    s = parse_en(text, FD)
    assert len(s) == 1, (text, [x.text for x in s])
    return s[0].primary.value


@settings(max_examples=300, deadline=None)
@given(won, st.sampled_from(["plain", "compound"]))
def test_ko_integer_roundtrip(v: Decimal, style: str) -> None:
    assert ko_value(ko_render(v, style)) == v


@settings(max_examples=200, deadline=None)
@given(st.integers(min_value=1, max_value=999_999), st.sampled_from(["eok", "mn"]))
def test_ko_scaled_roundtrip(n: int, style: str) -> None:
    v = Decimal(n) * (Decimal(10) ** 8 if style == "eok" else Decimal(10) ** 6)
    assert ko_value(ko_render(v, style)) == v


@settings(max_examples=200, deadline=None)
@given(won)
def test_ko_triangle_negative(v: Decimal) -> None:
    assert ko_value(ko_render(-v, "triangle")) == -v


@settings(max_examples=300, deadline=None)
@given(won, st.sampled_from(["plain", "tn", "bn", "mn", "words", "suffix"]))
def test_en_exact_roundtrip(v: Decimal, style: str) -> None:
    assert en_value(en_render(v, style)) == v


@settings(max_examples=200, deadline=None)
@given(won, st.sampled_from(["tn", "bn", "m"]), st.integers(min_value=0, max_value=2))
def test_en_rounded_within_tolerance(v: Decimal, style: str, d: int) -> None:
    s = parse_en(en_render(v, style, decimals=d), FD)[0].primary
    assert abs(s.value - v) <= s.tol


@settings(max_examples=150, deadline=None)
@given(won, st.sampled_from(["plain", "compound"]), st.sampled_from(["plain", "bn", "tn"]))
def test_cross_lingual_alignment_supports_correct_rendering(v: Decimal, ko_style: str, en_style: str) -> None:
    ko = f"계약금액 {ko_render(v, ko_style)} 이다"
    en = f"The amount is {en_render(v, en_style, decimals=None if en_style == 'plain' else 2)}."
    a = align(parse_ko(ko, FD), parse_en(en, FD), ko, en)
    assert a[0].status in (Status.EXACT, Status.WITHIN_ROUNDING)


@settings(max_examples=150, deadline=None)
@given(st.integers(min_value=10, max_value=99_999).map(Decimal), st.sampled_from([1, 2, 3, 4]))
def test_scale_errors_are_detected(n: Decimal, k: int) -> None:
    v = n * Decimal(10) ** 8  # n억원
    ko = f"계약금액 {ko_render(v, 'eok')}"
    en = f"The amount is {en_render(v * Decimal(10) ** k, 'plain')}."
    a = align(parse_ko(ko, FD), parse_en(en, FD), ko, en)
    assert a[0].status == Status.SCALE_MISMATCH


def test_compound_skips_zero_groups() -> None:
    assert ko_compound(Decimal(1_0000_0000_0005)) == "1조 5"
