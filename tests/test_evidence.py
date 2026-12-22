"""Evidence checks: quotes must exist and arithmetic must fit the label (independent of the engine)."""

from __future__ import annotations

from numguard.models.evidence import english_value, problems

SRC = "실적내용 단위 : 억원, % 구분 당기실적 매출액 당해실적 46,856 38,765 20.9 영업이익 2,867 순손실 -106"


def _r(
    label: str, value: float | None, quote: str | None = "당해실적 46,856", unit: str | None = "단위 : 억원"
):
    return {"label": label, "source_value": value, "quote": quote, "unit_quote": unit}


def test_english_value() -> None:
    v, tol = english_value("₩4.68tn") or (0, 0)
    assert abs(v - 4.68e12) < 1 and abs(tol - 5e9) < 1
    assert english_value("162,615 ordinary shares") == (162615.0, 0.5)
    assert english_value("20.9%") is not None
    assert english_value("2026-09-30") is None and english_value("Q3 2026") is None


def test_rounding_and_truncation() -> None:
    assert problems("₩4.69tn", _r("correct", 4.6856e12), SRC) == []
    assert problems("₩4.68tn", _r("value_error", 4.6856e12), SRC) == []
    assert problems("₩4.68tn", _r("correct", 4.6856e12), SRC) == ["labeled correct but values differ"]
    assert problems("₩4.69tn", _r("value_error", 4.6856e12), SRC) == ["labeled value_error but values agree"]


def test_scale_errors_need_a_power_of_ten() -> None:
    q = "영업이익 2,867"
    assert problems("₩2,867bn", _r("scale_error", 2.867e11, q), SRC) == []
    assert problems("₩2,867bn", _r("correct", 2.867e11, q), SRC) != []
    assert problems("₩2,900bn", _r("scale_error", 2.867e11, q), SRC) != []


def test_quotes_must_be_in_the_source() -> None:
    assert problems("₩4.69tn", _r("correct", 4.6856e12, quote="매출액 46,857"), SRC) == [
        "quote not in source"
    ]
    assert "unit not in source" in problems("₩4.69tn", _r("correct", 4.6856e12, unit="단위 : 백만원"), SRC)
    assert (
        problems("₩10.6bn", _r("correct", -1.06e10, quote="순손실 -106"), SRC) == []
    )  # sign is the label's job
    assert problems("₩1.15bn", _r("unsupported", None, None, None), SRC) == []
    assert problems("₩4.69tn", _r("correct", None), SRC) == ["no source value"]
