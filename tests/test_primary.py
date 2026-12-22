"""Pre-registered analyses recover known error rates from samples drawn with the batch 2 design (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from numguard.models.primary import (
    error_rates,
    exact_ci,
    f1_differences,
    generator_test,
    primary,
    recall_by_axis,
)
from numguard.sampling import two_stage

RUNS = {"a:m1|P0-v1|0": 0.02, "a:m1|P2-v2|0": 0.005, "b:m2|P0-v1|0": 0.06}


def _population(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for run, rate in RUNS.items():
        for f in range(150):
            for s in range(int(rng.integers(5, 60))):
                e = int(rng.random() < rate)
                flag = int(rng.random() < (0.8 if e else 0.01))
                human = ("scale_error" if s % 2 else "unsupported") if e else "correct"
                rows.append((f"f{f:03d}", run, f"c{f % 5}", f"{run}-{f}-{s}", e, flag, human))
    return pd.DataFrame(
        rows, columns=["rcept_no", "run_id", "category", "item_id", "gold_err", "aligner_err", "human"]
    )


def _sample(pop: pd.DataFrame, seed: int, nu: int = 5, nf: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for _, d in pop.groupby("run_id"):
        parts.append(two_stage(d[d.aligner_err == 1], nf, 4, rng).assign(stratum="flagged"))
        parts.append(two_stage(d[d.aligner_err == 0], nu, 7, rng).assign(stratum="unflagged"))
    s = pd.concat(parts)
    return s.assign(w=1 / s["pi"])


def _totals(pop: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {str(r): {"summaries": int(d.rcept_no.nunique())} for r, d in pop.groupby("run_id")}


def test_exact_ci_with_zero_events_has_an_upper_bound() -> None:
    c = exact_ci(0, 275)
    assert c["lo"] == 0 and 0.012 < c["hi"] < 0.015  # about 3.7 / n
    assert exact_ci(5, 5)["hi"] == 1.0 and np.isnan(exact_ci(0, 0)["hi"])


def test_estimates_average_to_the_population_values() -> None:
    pop = _population()
    n_sum = {r: v["summaries"] for r, v in _totals(pop).items()}
    truth = pop.groupby("run_id").gold_err.agg(["mean", "sum"])
    got: dict[str, list[float]] = {r: [] for r in RUNS}
    per: list[float] = []
    for s in range(300):
        r = error_rates(_sample(pop, s, nu=8, nf=8), n_sum, n_boot=2)
        for run in RUNS:
            got[run].append(r["|".join(run.split("|")[:2])]["error_rate"]["estimate"])
        per.append(r["b:m2|P0-v1"]["errors_per_summary"]["estimate"])
    for run in RUNS:
        se = np.std(got[run]) / np.sqrt(300)
        assert abs(np.mean(got[run]) - truth.loc[run, "mean"]) < 4 * se + 1e-4
    want = truth.loc["b:m2|P0-v1|0", "sum"] / 150
    assert abs(np.mean(per) - want) < 0.15 * want


def test_primary_on_a_large_sample() -> None:
    pop = _population(1)
    r = primary(_sample(pop, 3, nu=60, nf=60), _totals(pop), n_boot=300)
    tp = int(((pop.gold_err == 1) & (pop.aligner_err == 1)).sum())
    for k, want in {"precision": tp / pop.aligner_err.sum(), "recall": tp / pop.gold_err.sum()}.items():
        assert r["aligner"][k]["lo"] <= want <= r["aligner"][k]["hi"]
    d = r["prompt_differences"]["a:m1"]["P2-P0"]
    assert d["lo"] < d["estimate"] < 0  # P2 has the lower error rate
    assert list(r["prompt_differences"]) == ["a:m1"]
    ax = r["error_rates"]["b:m2|P0-v1"]
    assert np.isclose(
        sum(v["estimate"] for v in ax["error_rate_by_axis"].values()), ax["error_rate"]["estimate"]
    )
    assert "h4_generators" not in r  # two generators only


def test_generator_test_detects_differences_and_refuses_sparse_data() -> None:
    s = _sample(_population(2), 0, nu=60, nf=60)
    t = generator_test(s)
    assert t["fitted"] and t["df"] == 1 and t["p"] < 0.01
    none = s.assign(gold_err=np.where(s.run_id.str.startswith("a"), 0, s.gold_err))
    assert not generator_test(none)["fitted"]


def test_f1_difference_sign() -> None:
    s = _sample(_population(3), 0, nu=60, nf=60).assign(perfect_err=lambda x: x.gold_err)
    d = f1_differences(s, "perfect_err", ["aligner_err"], n_boot=200)["aligner"]
    assert d["lo"] > 0


def test_recall_by_axis_separates_error_kinds() -> None:
    s = _sample(_population(4), 0, nu=60, nf=60)
    s["aligner_err"] = ((s.gold_err == 1) & (s.human == "scale_error")).astype(
        int
    )  # sees only numerical errors
    r = recall_by_axis(s, ["aligner_err"], n_boot=100)
    assert r["numerical"]["aligner"]["estimate"] == 1.0 and r["unsupported"]["aligner"]["estimate"] == 0.0
    assert r["semantic"] == {"n_err": 0}
