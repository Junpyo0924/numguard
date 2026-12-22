"""Span-level features for the risk model (Phase 7), shared by training and serving.

Inference-time inputs only: the parsed spans and the deterministic aligner's output, the source filing's
text statistics, generation metadata, and (Qwen on the self-consistency filings only) agreement with
extra samples. No gold label, judge output or later-dated information enters a feature. ``rcept_dt``
is carried as the time-split key, not as a feature.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SUPPORTED = ("exact", "within_rounding")
SKIP_QTYPES = ("ordinal",)  # article numbers are not financial figures (same rule as the label sample)
KEY = ["rcept_no", "run_id", "span_id"]
SPAN_COLS = [
    "qtype", "segment_kind", "position", "decimals", "sign", "neg_cue", "is_range_part", "year_inferred",
    "scale_conversion_required", "ko_in_table", "alignment_cost", "n_candidates", "context_sim", "scale_k",
]  # fmt: skip


def run_parts(run_id: pd.Series) -> pd.DataFrame:
    """'frontier_a:claude-opus-5-5|P2-v2|0' -> generator 'frontier_a:claude-opus-5-5', prompt 'P2', sample '0'."""
    p = run_id.str.split("|")
    return pd.DataFrame(
        {
            "generator": p.str[0],
            "prompt": p.str[1].str.split("-").str[0],
            "sample": p.str[2:].str.join("|"),
        },
        index=run_id.index,
    )


def self_consistency(spans: pd.DataFrame, n_extra: dict[tuple[str, str], int] | None = None) -> pd.DataFrame:
    """``sc_agree``: share of the extra samples (run_ids ending in '|t0.7') of the same generator and filing that contain a
    figure agreeing with the span: same quantity type and currency, and the same canonical key (dates,
    periods, years) or values within the coarser of the two figures' displayed-precision tolerances. NaN where no extra samples
    exist. Indexed like ``spans``; only sample-0 rows get a value. ``n_extra`` (filing, generator) -> number
    of extra samples generated, so a sample without any figure counts as disagreeing; by default the number
    of extra samples that have spans.

    ``sc_contradict``: share of the extra samples that render the same source figure (same aligner candidate
    and quantity type) but with no agreeing value. It separates "another sample wrote this figure differently"
    from "another sample did not mention it", which ``sc_agree`` alone counts the same way.
    """
    out = pd.DataFrame({"sc_agree": np.nan, "sc_contradict": np.nan}, index=spans.index)
    rp = run_parts(spans["run_id"])
    v_all = pd.to_numeric(spans["value"], errors="coerce").astype(float)
    tol_all = pd.to_numeric(spans["tol"], errors="coerce").astype(float).fillna(0.0)
    cur_all = spans["currency"].fillna("").astype(str)
    extra_mask = spans["run_id"].str.endswith("|t0.7")
    if not extra_mask.any():
        return out
    pools: dict[tuple[str, str], list[pd.Index]] = {}
    ex = spans[extra_mask]
    for (rid, gen, _smp), grp in ex.groupby(
        [ex["rcept_no"], rp.loc[ex.index, "generator"], rp.loc[ex.index, "sample"]]
    ):
        pools.setdefault((str(rid), str(gen)), []).append(grp.index)
    base = spans.index[(rp["sample"] == "0").to_numpy()]
    for idx in base:
        k = (str(spans.at[idx, "rcept_no"]), str(rp.at[idx, "generator"]))
        samples = pools.get(k)
        if not samples:
            continue
        denom = (n_extra or {}).get(k, len(samples))
        qt, cur, key, v, tol, cand = (
            spans.at[idx, "qtype"],
            cur_all.at[idx],
            spans.at[idx, "key"],
            v_all.at[idx],
            tol_all.at[idx],
            spans.at[idx, "best_candidate_id"],
        )
        hits = contra = 0
        for si in samples:
            m = (spans.loc[si, "qtype"] == qt) & (cur_all.loc[si] == cur)
            if pd.notna(key):
                ok = bool((m & (spans.loc[si, "key"] == key)).any())
            elif math.isfinite(v):
                # agree within the coarser of the two displayed precisions (₩10.15tn vs ₩10,149,973,542,580)
                tol_pair = np.maximum(tol_all.loc[si], tol)
                ok = bool((m & ((v_all.loc[si] - v).abs() <= tol_pair + 1e-9)).any())
            else:
                ok = False
            hits += ok
            if not ok and pd.notna(cand):
                same_src = (spans.loc[si, "best_candidate_id"] == cand) & (spans.loc[si, "qtype"] == qt)
                contra += bool(same_src.any())
        out.at[idx, "sc_agree"] = hits / denom
        out.at[idx, "sc_contradict"] = contra / denom
    return out


def build_features(
    spans: pd.DataFrame, filings: pd.DataFrame, text_stats: pd.DataFrame, generations: pd.DataFrame
) -> pd.DataFrame:
    """One row per sample-0 span (production and every experiment run), ordinals excluded."""
    spans = spans[~spans["qtype"].isin(SKIP_QTYPES)].copy()
    g_rp = run_parts(generations["run_id"])
    ex = generations[generations["run_id"].str.endswith("|t0.7")]
    sizes = ex.groupby([ex["rcept_no"], g_rp.loc[ex.index, "generator"]]).size()
    n_extra = {
        (str(r), str(g)): int(n) for (r, g), n in zip(sizes.index.tolist(), sizes.tolist(), strict=True)
    }
    spans[["sc_agree", "sc_contradict"]] = self_consistency(spans, n_extra)
    rp = run_parts(spans["run_id"])
    keep = rp["sample"] == "0"
    df = spans.loc[
        keep,
        [
            *KEY,
            "start",
            "end",
            *SPAN_COLS,
            "status",
            "residual",
            "value",
            "currency",
            "sc_agree",
            "sc_contradict",
        ],
    ]
    df = pd.concat([df, rp.loc[keep, ["generator", "prompt"]]], axis=1)
    v = pd.to_numeric(df["value"], errors="coerce").astype(float).abs()
    df["log_magnitude"] = pd.Series(np.log10(v.where(v > 0)), index=df.index).fillna(-1.0)
    df["has_currency"] = df["currency"].notna()
    df["aligner_flag"] = ~df["status"].isin(SUPPORTED)
    df["log_residual"] = np.log1p(df["residual"].abs().fillna(0.0))
    df["sc_available"] = df["sc_agree"].notna()
    df = df.drop(columns=["value", "currency", "residual"])
    n_spans = df.groupby(["rcept_no", "run_id"])["span_id"].transform("size")
    df["n_spans_in_summary"] = n_spans
    gen = generations[["rcept_no", "run_id", "output_len", "n_full_items"]]
    df = df.merge(gen, on=["rcept_no", "run_id"], how="left")
    fil = filings[["rcept_no", "category", "amendment_of", "rcept_dt"]].copy()
    fil["is_amendment"] = fil["amendment_of"].notna() & (fil["amendment_of"].astype(str) != "")
    df = df.merge(fil.drop(columns="amendment_of"), on="rcept_no", how="left")
    df = df.merge(text_stats, on="rcept_no", how="left")
    return df.reset_index(drop=True)
