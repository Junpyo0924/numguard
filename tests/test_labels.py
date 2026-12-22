from __future__ import annotations

import yaml

from numguard.labels import (
    JUDGE_LABELS,
    NUMERICAL_ERRORS,
    ROOT_JUDGE_PROMPT,
    SEMANTIC_ERRORS,
    SPAN_LABEL_DEFS,
    SPAN_LABELS,
    V1_LABELS,
    axis,
    is_error,
    merge_rounded,
    to_v1,
)


def test_keys_and_names_unique() -> None:
    assert len({d.key for d in SPAN_LABEL_DEFS}) == len(SPAN_LABEL_DEFS)
    assert len(set(SPAN_LABELS)) == len(SPAN_LABELS)


def test_every_label_maps_to_brief_schema() -> None:
    for name in SPAN_LABELS:
        assert to_v1(name) in V1_LABELS
    for v1 in V1_LABELS:
        assert to_v1(v1) == v1
    assert to_v1("ownership_share_error") == "value_error"
    assert to_v1("period_attribution_error") == "date_or_period_error"


def test_axes() -> None:
    assert axis("correct") == "correct"
    assert "scale_error" in NUMERICAL_ERRORS and "entity_attribution_error" in SEMANTIC_ERRORS
    assert not NUMERICAL_ERRORS & SEMANTIC_ERRORS
    assert is_error("unsupported") and is_error("metric_attribution_error")
    assert not is_error("correct") and not is_error("ambiguous")


def test_judge_prompt_lists_exactly_the_schema() -> None:
    d = yaml.safe_load(ROOT_JUDGE_PROMPT.read_text())
    body = d["user"]
    for name in JUDGE_LABELS:
        assert name in body, name
    assert set(SPAN_LABELS) - set(JUDGE_LABELS) == {"rounded"}


def test_rounded_counts_as_correct() -> None:
    assert not is_error("rounded") and axis("rounded") == "correct" and to_v1("rounded") == "correct"
    assert merge_rounded("rounded") == "correct" and merge_rounded("value_error") == "value_error"
