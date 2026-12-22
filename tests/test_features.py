"""Risk-model feature table: self-consistency rules and row selection (synthetic spans)."""

from __future__ import annotations

import math

import pandas as pd

from numguard.features.build import build_features, run_parts, self_consistency

Q = "open_weight:qwen3:14b|P0-v1"


def _span(
    run: str, sid: str, qtype: str, value: str | None, key: str | None, tol: str, cand: str | None, **kw
):
    return {
        "rcept_no": "f1", "run_id": run, "span_id": sid, "qtype": qtype, "value": value, "key": key, "tol": tol,
        "currency": kw.get("currency", "KRW" if qtype == "currency" else None), "best_candidate_id": cand,
        "segment_kind": "full", "start": 0, "end": 1, "position": 0.5, "decimals": 0, "sign": 1,
        "neg_cue": False, "is_range_part": False, "year_inferred": False, "scale_conversion_required": False,
        "ko_in_table": False, "alignment_cost": 0.2, "n_candidates": 1, "context_sim": 0.5, "scale_k": 0,
        "status": kw.get("status", "exact"), "residual": 0.0,
    }  # fmt: skip


def _spans() -> pd.DataFrame:
    rows = [
        # greedy (sample 0): a precise amount, a date, an amount nobody else wrote, an ordinal
        _span(f"{Q}|0", "e0", "currency", "10149973542580", None, "0", "k40"),
        _span(f"{Q}|0", "e1", "date", None, "2026-12-07", "0", "k1"),
        _span(
            f"{Q}|0", "e2", "currency", "11692000000000", None, "500000000", "k69", status="scale_mismatch"
        ),
        _span(f"{Q}|0", "e3", "ordinal", "3", None, "0", None),
        # sample 0|t0.7: rounded version of e0 (agrees), same date (agrees), e2's source figure at 1,000x less
        _span(f"{Q}|0|t0.7", "e0", "currency", "10150000000000", None, "5000000000", "k40"),
        _span(f"{Q}|0|t0.7", "e1", "date", None, "2026-12-07", "0", "k1"),
        _span(f"{Q}|0|t0.7", "e2", "currency", "11692000000", None, "500000", "k69"),
        # sample 1|t0.7: a different date only
        _span(f"{Q}|1|t0.7", "e0", "date", None, "2026-12-08", "0", "k1"),
        # sample 2|t0.7 has no figures at all (generated, but nothing parsed)
    ]
    return pd.DataFrame(rows)


def test_run_parts() -> None:
    p = run_parts(pd.Series(["frontier_a:claude-opus-5-5|P2-v2|0", f"{Q}|1|t0.7"]))
    assert p["generator"].tolist() == ["frontier_a:claude-opus-5-5", "open_weight:qwen3:14b"]
    assert p["prompt"].tolist() == ["P2", "P0"] and p["sample"].tolist() == ["0", "1|t0.7"]


def test_self_consistency_agreement_and_contradiction() -> None:
    s = _spans()
    sc = self_consistency(s, {("f1", "open_weight:qwen3:14b"): 3})
    g = sc.loc[s.index[s["run_id"] == f"{Q}|0"]]
    e0, e1, e2 = (
        g.loc[s.index[(s["run_id"] == f"{Q}|0") & (s["span_id"] == k)][0]] for k in ("e0", "e1", "e2")
    )
    assert (
        abs(e0["sc_agree"] - 1 / 3) < 1e-9 and e0["sc_contradict"] == 0
    )  # pairwise tolerance: ₩10.15tn agrees
    assert (
        abs(e1["sc_agree"] - 1 / 3) < 1e-9
    )  # sample 1 wrote a different date (other source candidate: same k1)
    assert abs(e1["sc_contradict"] - 1 / 3) < 1e-9
    assert e2["sc_agree"] == 0 and abs(e2["sc_contradict"] - 1 / 3) < 1e-9  # same source figure, 1,000x apart
    # extra-sample rows get no value
    assert sc.loc[s.index[s["run_id"] != f"{Q}|0"]].isna().all().all()
    # without n_extra the denominator is the number of samples that have figures (2)
    sc2 = self_consistency(s)
    assert abs(sc2.loc[s.index[0], "sc_agree"] - 1 / 2) < 1e-9


def test_build_features_rows_and_columns() -> None:
    s = pd.concat(
        [
            _spans(),
            pd.DataFrame(
                [_span("frontier_a:claude-opus-5-5|P0-v1|0", "e0", "percent", "5.1", None, "0.05", "k2")]
            ),
        ]
    )
    s = s.reset_index(drop=True)
    gens = pd.DataFrame(
        {
            "rcept_no": "f1",
            "run_id": [
                f"{Q}|0",
                f"{Q}|0|t0.7",
                f"{Q}|1|t0.7",
                f"{Q}|2|t0.7",
                "frontier_a:claude-opus-5-5|P0-v1|0",
            ],
            "output_len": 100,
            "n_full_items": 5,
        }
    )
    filings = pd.DataFrame(
        {"rcept_no": ["f1"], "category": ["earnings"], "amendment_of": [None], "rcept_dt": ["20261201"]}
    )
    ts = pd.DataFrame({"rcept_no": ["f1"], "text_len": [1000], "numeric_density": [0.1]})
    df = build_features(s, filings, ts, gens)
    assert len(df) == 4  # 3 Qwen greedy (ordinal dropped) + 1 Claude; no extra-sample rows
    assert set(df["generator"]) == {"open_weight:qwen3:14b", "frontier_a:claude-opus-5-5"}
    claude = df[df["generator"] == "frontier_a:claude-opus-5-5"].iloc[0]
    assert not claude["sc_available"] and math.isnan(claude["sc_agree"])
    qwen_e0 = df[(df["generator"] == "open_weight:qwen3:14b") & (df["span_id"] == "e0")].iloc[0]
    assert abs(qwen_e0["sc_agree"] - 1 / 3) < 1e-9 and qwen_e0["n_spans_in_summary"] == 3
    assert abs(qwen_e0["log_magnitude"] - math.log10(10149973542580)) < 1e-9
    assert df["aligner_flag"].tolist().count(True) == 1 and not df["is_amendment"].any()
    for leak in ("label", "judge_1", "judge_2", "gold_err"):
        assert leak not in df.columns
