import json
from datetime import date

import pytest

from numguard.generate.patterns import (
    SUMMARY_KEYS,
    build_messages,
    figures,
    json_output_form,
    parse_json_output,
    prompt_version,
    render_p2,
)
from numguard.parse.ko import parse_ko

KO = "계약금액(원) 285,611,040,000 매출액대비(%) 2.5 계약기간 시작일 2027-01-01 영업손실 △1,234억원"
KS = parse_ko(KO, date(2026, 10, 6), id_prefix="k")


def test_prompt_versions() -> None:
    assert [prompt_version(p) for p in ("P0", "P1", "P2", "P3")] == ["P0-v1", "P1-v2", "P2-v2", "P3-v1"]


def test_messages_contain_source_and_figures() -> None:
    _, u0 = build_messages("P0", KO)
    _, u1 = build_messages("P1", KO, KS)
    _, u2 = build_messages("P2", KO, KS)
    _, u3 = build_messages("P3", KO, KS, draft='{"headline": "x"}')
    assert KO in u0 and "→ ₩285.6bn | bullet form: ₩285.61104bn" in u1 and "rounded:" not in u1
    assert "k0 |" in u2 and "{{n1}}" in u2
    assert '{"headline": "x"}' in u3


def test_figures_rendered_in_english() -> None:
    f = {x.fid: x for x in figures(KO, KS)}
    assert f["k0"].rounded == "₩285.6bn"
    assert f["k1"].exact == "2.5%"


def test_parse_json_output_handles_fences() -> None:
    assert parse_json_output('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_output('Here: {"a": 2} done') == {"a": 2}


def test_render_p2() -> None:
    neg = next(s for s in KS if s.sign < 0)
    obj = {
        "headline": "Contract worth {{n1}}",
        "summary": "Equal to {{n2}} of revenue; loss of {{n3}}; bad {{n9}}; leaked 7",
        "full": ["Amount: {{n4}}"],
        "numbers": {
            "n1": {"source": "k0", "style": "rounded"},
            "n2": {"source": "k1"},
            "n3": {"source": neg.span_id, "abs": True},
            "n4": {"source": "k0", "style": "exact"},
        },
    }
    r = render_p2(obj, KS)
    assert r.headline == "Contract worth ₩285.6bn"
    assert "2.5%" in r.summary and "loss of ₩123.4bn" in r.summary and "[?]" in r.summary
    assert r.full == ["Amount: ₩285.61104bn"]
    assert r.n_unresolved == 1 and r.n_digits_leaked == 1 and r.n_placeholders == 5


def test_multi_unit_table_reading_by_number_shape() -> None:
    """'단위 : 억원, %' gives every cell both readings; a column label '증감율(%)' adds a rate reading."""
    ko = "1. 실적내용 단위 : 억원, % 구분 당기실적 전기실적 증감율(%) 매출액 당해실적 11,799 11,418 3.3 영업이익 2,845 2,870 -0.9 기타 5"
    ks = parse_ko(ko, date(2026, 10, 27), id_prefix="k")
    f = {x.span.text: x for x in figures(ko, ks)}
    assert f["11,799"].rounded == "₩1.18tn"
    assert f["3.3"].rounded == "3.3%"
    assert f["0.9"].rounded == "-0.9%"  # the sign is outside the span text
    assert "5" not in f  # small integer: ambiguous, not offered


def test_render_p2_removes_duplicated_affixes() -> None:
    obj = {
        "headline": "Revenue ₩{{n1}} in Q{{n2}}",
        "summary": "Margin {{n3}}% and USD {{n4}}",
        "full": [],
        "numbers": {
            "n1": {"source": "k0"},
            "n2": {"source": "k0"},
            "n3": {"source": "k1"},
            "n4": {"source": "k0"},
        },
    }
    ko = "계약금액(원) 285,611,040,000 매출액대비(%) 2.5"
    ks = parse_ko(ko, date(2026, 10, 6), id_prefix="k")
    r = render_p2(obj, ks)
    assert "₩₩" not in r.headline and "2.5%%" not in r.summary and r.summary.startswith("Margin 2.5% ")
    assert r.n_affix_fixed >= 2


def test_render_p2_period_with_extra_months() -> None:
    from numguard.generate.patterns import AFFIX_FIXES

    t = "Revenue for the first nine months of 2026 months of the year"
    for pat, repl in AFFIX_FIXES:
        t = pat.sub(repl, t)
    assert t == "Revenue for the first nine months of 2026"


def _obj(h: str, full: list[str] | None = None) -> str:
    return json.dumps({"headline": h, "summary": "s", "full": full or []})


def test_parse_json_output_takes_last_complete_object_with_required_keys() -> None:
    text = _obj("draft") + "\n\nCorrection, full response:\n\n" + _obj("final", ["x"])
    assert parse_json_output(text, SUMMARY_KEYS)["headline"] == "final"
    # without required keys (judges) the old behaviour stays: this text is rejected
    with pytest.raises(json.JSONDecodeError):
        parse_json_output(text)


def test_parse_json_output_skips_objects_without_required_keys() -> None:
    text = _obj("answer") + ' note: {"comment": "ignore me"}'
    assert parse_json_output(text, SUMMARY_KEYS)["headline"] == "answer"
    with pytest.raises(json.JSONDecodeError):
        parse_json_output('{"comment": 1} and {"headline": "cut off', SUMMARY_KEYS)


def test_parse_json_output_same_result_on_single_objects() -> None:
    for text in (_obj("a"), "```json\n" + _obj("b") + "\n```", "Here: " + _obj("c") + " done"):
        assert parse_json_output(text, SUMMARY_KEYS) == parse_json_output(text)


def test_json_output_form() -> None:
    assert json_output_form(_obj("a")) == "clean"
    assert json_output_form("```json\n" + _obj("a") + "\n```") == "fenced"
    assert json_output_form("Sure. " + _obj("a")) == "wrapped"
    assert json_output_form(_obj("a") + " Correction: " + _obj("b")) == "multiple"
    assert json_output_form('{"title": "x"}') == "missing_keys"
    assert json_output_form('{"headline": "cut off') == "unparseable"


def test_render_p2_direct_figure_ids_and_unknown_ids() -> None:
    ks = parse_ko(KO, date(2026, 12, 1), id_prefix="k")
    kid = ks[0].span_id
    obj = {"headline": f"Deal {{{{{kid}}}}}", "summary": "x {{zz9}}", "full": [], "numbers": {}}
    r = render_p2(obj, ks)
    assert r.n_direct_ids == 1 and r.n_placeholders == 2
    assert r.n_unresolved == 1 and "[?]" in r.summary
    assert "{{" not in r.headline and r.n_digits_leaked == 0
