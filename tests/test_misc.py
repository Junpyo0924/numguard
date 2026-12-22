import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numguard import io as ngio
from numguard.align.context import ContextScorer
from numguard.baselines import legacy_verify
from numguard.mutate import MUTATORS
from numguard.parse.en import parse_en
from numguard.parse.render import en_house_style, en_render, ko_render
from numguard.parse.types import Interp, QType
from numguard.pipeline import check_texts, en_span_records, filing_date_from_rcept, ko_span_records
from numguard.reporting.results_log import append_entry

FD = date(2026, 10, 27)


def one(text: str):  # type: ignore[no-untyped-def]
    return parse_en(text, FD)[0]


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        ("scale_x1e4", "₩1.59tn", "₩15,900.00tn"),
        ("scale_x1e-4", "₩1.59tn", "₩159m"),
        ("decimal_shift", "₩1.59tn", "₩15.9tn"),
        ("decimal_shift", "8.54%", "85.4%"),
        ("digit_transposition", "8.54%", "8.45%"),
        ("sign_flip", "+8.57%", "-8.57%"),
        ("sign_flip", "5.99%", "-5.99%"),
        ("pct_to_pp", "8.57%", "8.57 percentage points"),
        ("wrong_year", "2026-10-27", "2025-10-27"),
        ("wrong_year", "Q3 2026", "Q3 2025"),
    ],
)
def test_mutators(kind: str, text: str, expected: str) -> None:
    assert MUTATORS[kind](one(text), text) == expected


def test_mutators_not_applicable() -> None:
    assert MUTATORS["pct_to_pp"](one("₩1bn"), "₩1bn") is None
    assert MUTATORS["wrong_year"](one("₩1bn"), "₩1bn") is None
    assert MUTATORS["digit_transposition"](one("11%"), "11%") is None


class FakeEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        v = np.array([[1.0, float("profit" in t or "이익" in t)] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_context_scorer_and_pipeline_records() -> None:
    ko = "영업이익 1,000억원 매출 1,000억원"
    res = check_texts(ko, "Operating profit ₩100bn", "", [], FD, encoder=FakeEncoder())
    assert res.alignments[0].status.value == "within_rounding" or res.alignments[0].status.value == "exact"
    sim = ContextScorer(ko, res.en_text, FakeEncoder())(res.en_spans, res.ko_spans)
    assert sim.shape == (1, 2)
    kr = ko_span_records(res.ko_spans, rcept_no="x")
    er = en_span_records(res, rcept_no="x", run_id="r")
    assert kr[0]["qtype"] == "currency" and er[0]["status"] in ("exact", "within_rounding")
    assert filing_date_from_rcept("20261027800215") == FD


def test_renderers() -> None:
    assert ko_render(Decimal(-1234), "triangle") == "△1,234원"
    assert en_render(Decimal(1234), "words") == "KRW 1,234"
    assert en_render(Decimal(1234), "suffix") == "1,234 won"
    assert en_house_style(Interp(QType.CURRENCY, Decimal(240_000_000), currency="KRW")) == "₩240m"
    assert en_house_style(Interp(QType.CURRENCY, Decimal(7_500_000_000_000), currency="KRW")) == "₩7.50tn"
    assert en_house_style(Interp(QType.CURRENCY, Decimal(46_548_083), currency="USD")) == "USD 46.5m"
    assert en_house_style(Interp(QType.CURRENCY, Decimal(2_500_000_000), currency="USD")) == "USD 2.50bn"
    assert en_house_style(Interp(QType.PP, Decimal("1.2"))) == "1.2 percentage points"
    assert en_house_style(Interp(QType.RATIO, Decimal("1.5"))) == "1.5x"
    assert en_house_style(Interp(QType.PERIOD, key="2026Q3")) == "Q3 2026"
    assert en_house_style(Interp(QType.PERIOD, key="2026H1")) == "H1 2026"
    assert en_house_style(Interp(QType.PERIOD, key="2026M9")) == "nine months of 2026"
    assert en_house_style(Interp(QType.PERIOD, key="2025FY")) == "FY2025"
    assert en_house_style(Interp(QType.DATE, key="2026-10-27")) == "2026-10-27"
    with pytest.raises(ValueError):
        ko_render(Decimal(1), "nope")


def test_results_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numguard.reporting.results_log as rl

    monkeypatch.setattr(rl, "ROOT", tmp_path)
    (tmp_path / "r.json").write_text(json.dumps({"a": {"b": 0.123456}, "c": {"x": 1}}))
    md = tmp_path / "RESULTS.md"
    e = append_entry("t", "s", "d", "r.json", ["a.b", "c"], "keep", results_md=md, date="2026-01-01")
    assert "`a.b` = 0.1235" in e and "x: 1" in e and md.read_text() == e


def test_legacy_adapter_with_fake_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "verify.py"
    fake.write_text("def check(tr, ko, title=''):\n    return ['amount x'] if '9' in tr['summary'] else []\n")
    monkeypatch.setattr(legacy_verify, "_mod", None)
    monkeypatch.setattr(legacy_verify, "DEFAULT", fake)
    monkeypatch.setattr(legacy_verify._load, "__defaults__", (fake,))
    assert legacy_verify.available(fake)
    assert legacy_verify.legacy_check("", "₩9bn", [], "원문") == ["amount x"]
    assert legacy_verify.legacy_check("", "₩1bn", [], "원문") == []


def test_load_generations(tmp_path: Path) -> None:
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "artifacts/generations").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "rcept_no": "1",
                "generator": "seoultape_prod",
                "prompt_version": "v",
                "headline": "h",
                "summary": "s",
                "full_json": "[]",
            }
        ]
    ).to_parquet(tmp_path / "data/raw/summaries.parquet")
    rows = [
        {
            "ok": True,
            "rcept_no": "1",
            "generator": "g:m",
            "model_id": "m",
            "prompt_version": "P0-v1",
            "sample_idx": 0,
            "temperature": 0.0,
            "headline": "h",
            "summary": "s",
            "full": ["a"],
        },
        {"ok": False, "rcept_no": "1"},
    ]
    (tmp_path / "artifacts/generations/x.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    g = ngio.load_generations(tmp_path)
    assert list(g.run_id) == ["seoultape_prod|v|0", "g:m|P0-v1|0"] and list(g.n_full_items) == [0, 1]


def test_sampled_runs_do_not_share_run_id_with_greedy(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json as _json

    import pandas as _pd

    from numguard.io import load_generations

    (tmp_path / "data/raw").mkdir(parents=True)
    _pd.DataFrame(
        {
            "rcept_no": ["1"],
            "generator": ["seoultape_prod"],
            "prompt_version": ["kmarket_translate_v1"],
            "headline": ["h"],
            "summary": ["s"],
            "full_json": ["[]"],
        }
    ).to_parquet(tmp_path / "data/raw/summaries.parquet")
    gen = tmp_path / "artifacts/generations"
    gen.mkdir(parents=True)
    row = {"rcept_no": "1", "generator": "open_weight:q", "prompt_version": "P0-v1", "ok": True}
    row |= {"headline": "h", "summary": "s", "full": [], "model_id": "q"}
    (gen / "main_p0__open_weight__P0.jsonl").write_text(
        _json.dumps(row | {"sample_idx": 0, "temperature": 0.0})
    )
    (gen / "selfcons__open_weight__P0.jsonl").write_text(
        _json.dumps(row | {"sample_idx": 0, "temperature": 0.7})
    )
    g = load_generations(tmp_path)
    assert not g.duplicated(["rcept_no", "run_id"]).any()
    assert set(g.experiment) == {"production", "main_p0", "selfcons"}
    assert "open_weight:q|P0-v1|0|t0.7" in set(g.run_id)


def test_confirm_errors_batch_mixes_all_errors_with_correct_spans(tmp_path, monkeypatch) -> None:
    """Every error label is re-shown among spans labeled correct; the batch file itself says nothing of it."""
    import importlib.util
    import json as js
    import sys as _sys
    from pathlib import Path as P

    spec = importlib.util.spec_from_file_location(
        "mrb", P(__file__).resolve().parents[1] / "scripts/make_relabel_batch.py"
    )
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "labeling/sample").mkdir(parents=True)
    (tmp_path / "labeling/labels").mkdir()
    items = [
        {"item_id": f"b:{i}", "rcept_no": f"f{i % 6}", "run_id": "r", "en_start": i,
         "stratum": "flagged" if i % 3 == 0 else "unflagged"}
        for i in range(30)
    ]  # fmt: skip
    rows = [
        {"kind": "span", "key": f"b:{i}", "label": "scale_error" if i in (3, 4) else "correct",
         "ts": "2026-01-01T00:00:00"}
        for i in range(30)
    ]  # fmt: skip
    (tmp_path / "labeling/sample/b.json").write_text(js.dumps({"batch": "b", "items": items}))
    lab = tmp_path / "labeling/labels/b.jsonl"
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(_sys, "argv", ["x", "--from-batch", "b", "--confirm-errors", "--n", "8"])
    lab.write_text("\n".join(js.dumps(r) for r in rows[:-1]))
    with pytest.raises(SystemExit):
        m.main()  # refuses while labeling is unfinished
    lab.write_text("\n".join(js.dumps(r) for r in rows))
    m.main()
    d = js.loads((tmp_path / "labeling/sample/b_relabel.json").read_text())
    got = {x["item_id"] for x in d["items"]}
    assert {"b:3", "b:4"} <= got and len(got) == d["n_items"] == 10
    assert sum(x["relabel_stratum"] == "correct_flagged" for x in d["items"]) == 4
