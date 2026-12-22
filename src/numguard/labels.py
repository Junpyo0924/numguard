"""Span label schema v2 — single source of truth for the labeling app, judges and analysis.

Two evaluation axes (decision 2026-12-15, docs/decisions.md):

- numerical fidelity: is the figure itself right (value, scale, currency/unit, sign, date)?
- semantic fidelity: is a figure that does exist in the source bound to the right item (metric),
  entity, share and period?

v2 refines the brief's schema (PROJECT_BRIEF.md Phase 4): every v2 label maps to exactly one v1 label
(`to_v1`), so analyses specified on the brief's schema still run unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SCHEMA_VERSION = "labels-v2.1"  # v2.1 adds "rounded" for the human labeler (2026-12-22)
ROOT_JUDGE_PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "judge.yaml"

Axis = Literal["correct", "numerical", "semantic", "unsupported", "ambiguous"]


@dataclass(frozen=True)
class LabelDef:
    name: str
    key: str  # keyboard key in the labeling app
    axis: Axis
    ko: str  # short Korean name shown on the button
    v1: str  # the brief's label this refines


SPAN_LABEL_DEFS: tuple[LabelDef, ...] = (
    LabelDef("correct", "1", "correct", "정확", "correct"),
    # right at the displayed precision, not exact: counted as correct, kept apart (decision 2026-12-22)
    LabelDef("rounded", "r", "correct", "반올림만 다름", "correct"),
    # numerical fidelity: the figure itself is wrong
    LabelDef("value_error", "2", "numerical", "값", "value_error"),
    LabelDef("scale_error", "3", "numerical", "단위 배수", "scale_error"),
    LabelDef("currency_or_unit_error", "4", "numerical", "통화/단위", "currency_or_unit_error"),
    LabelDef("sign_or_direction_error", "5", "numerical", "부호/방향", "sign_or_direction_error"),
    LabelDef("date_or_period_error", "6", "numerical", "날짜/기간 표기", "date_or_period_error"),
    # semantic fidelity: a figure from the source, bound to the wrong thing
    LabelDef("metric_attribution_error", "7", "semantic", "다른 항목", "value_error"),
    LabelDef("entity_attribution_error", "8", "semantic", "다른 주체", "value_error"),
    LabelDef("ownership_share_error", "9", "semantic", "전체↔몫", "value_error"),
    LabelDef("period_attribution_error", "0", "semantic", "다른 기간", "date_or_period_error"),
    # other
    LabelDef("unsupported", "u", "unsupported", "원문에 없음", "unsupported"),
    LabelDef("ambiguous", "a", "ambiguous", "판단 불가", "ambiguous"),
)

SPAN_LABELS: tuple[str, ...] = tuple(d.name for d in SPAN_LABEL_DEFS)
JUDGE_LABELS: tuple[str, ...] = tuple(x for x in SPAN_LABELS if x != "rounded")  # judges answer "correct"
_BY_NAME = {d.name: d for d in SPAN_LABEL_DEFS}
NUMERICAL_ERRORS = frozenset(d.name for d in SPAN_LABEL_DEFS if d.axis == "numerical")
SEMANTIC_ERRORS = frozenset(d.name for d in SPAN_LABEL_DEFS if d.axis == "semantic")
V1_LABELS = (
    "correct",
    "value_error",
    "scale_error",
    "currency_or_unit_error",
    "sign_or_direction_error",
    "date_or_period_error",
    "unsupported",
    "ambiguous",
)


def axis(label: str) -> Axis:
    return _BY_NAME[label].axis


def to_v1(label: str) -> str:
    """Map a v2 label to the brief's v1 schema (v1 labels map to themselves)."""
    if label in V1_LABELS:
        return label
    return _BY_NAME[label].v1


def merge_rounded(label: str) -> str:
    """The judges' vocabulary: a correctly rounded figure is `correct`."""
    return "correct" if label == "rounded" else label


def is_error(label: str) -> bool:
    """Binary target used for detection metrics: any numerical, semantic or unsupported error.

    `ambiguous` is not an error and is excluded from detection metrics by the caller.
    """
    return axis(label) in ("numerical", "semantic", "unsupported")
