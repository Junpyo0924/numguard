from datetime import date

import pytest

from numguard.align.aligner import Status, align
from numguard.parse.en import parse_en, summary_text
from numguard.parse.ko import parse_ko

FD = date(2026, 10, 27)
KO = (
    "1. 연결실적내용 단위 : 백만원, % 구분 당기실적 전기실적 전기대비 매출액 당해실적 12,028,356 11,790,413 2.02 "
    "영업이익 당해실적 1,591,702 1,693,081 -5.99 당기순이익 당해실적 1,225,635 1,301,581 -5.83 "
    "2. 정보제공내역 2026년 10월 27일"
)


def run(en: str):  # type: ignore[no-untyped-def]
    text, segs = summary_text(en, "", [])
    e = parse_en(text, FD, segments=segs)
    return {x.text: a for x, a in zip(e, align(parse_ko(KO, FD), e, KO, text), strict=True)}


@pytest.mark.parametrize(
    ("en", "span", "status"),
    [
        ("Operating profit ₩1.59tn", "₩1.59tn", Status.WITHIN_ROUNDING),
        ("Operating profit ₩1,591,702mn", "₩1,591,702mn", Status.EXACT),
        ("Operating profit ₩15.9tn", "₩15.9tn", Status.SCALE_MISMATCH),
        ("Operating profit fell 5.99%", "5.99%", Status.EXACT),
        ("Operating profit rose 5.99%", "5.99%", Status.SIGN_MISMATCH),
        ("Operating profit +5.99%", "+5.99%", Status.SIGN_MISMATCH),
        ("Operating profit ₩1.62tn", "₩1.62tn", Status.UNSUPPORTED),
        ("Results on 2026-10-27", "2026-10-27", Status.EXACT),
        ("Results on 2026-10-28", "2026-10-28", Status.UNSUPPORTED),
        ("Revenue up 2.02 percentage points", "2.02 percentage points", Status.TYPE_MISMATCH),
    ],
)
def test_status(en: str, span: str, status: Status) -> None:
    assert run(en)[span].status == status


def test_conversion_flag_and_candidates() -> None:
    a = run("Net profit ₩1.23tn and ₩1,225,635mn")
    assert a["₩1.23tn"].scale_conversion_required
    assert not a["₩1,225,635mn"].scale_conversion_required
    assert a["₩1.23tn"].n_candidates >= 1


def test_hungarian_assigns_distinct_cells_within_segment() -> None:
    ko = "단위 : 백만원 매출 1,000 이익 1,000"
    text, segs = summary_text("Revenue ₩1,000mn and profit ₩1,000mn", "", [])
    e = parse_en(text, FD, segments=segs)
    a = align(parse_ko(ko, FD), e, ko, text)
    assert a[0].best_candidate_id != a[1].best_candidate_id


def test_unsupported_when_no_source() -> None:
    a = align([], parse_en("₩1bn", FD))
    assert a[0].status == Status.UNSUPPORTED and a[0].best_candidate_id is None


def test_source_zero_never_supports_nonzero_v034() -> None:
    ko = "(단위 : 백만원) 기타 0 매출 1,000"
    text, segs = summary_text("Reference figure 368,858; revenue of ₩1,000mn", "", [])
    e = parse_en(text, FD, segments=segs)
    a = {x.text: r for x, r in zip(e, align(parse_ko(ko, FD), e, ko, text), strict=True)}
    assert a["368,858"].status not in (Status.EXACT, Status.WITHIN_ROUNDING)
    assert a["₩1,000mn"].status == Status.EXACT
