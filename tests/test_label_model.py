"""Label model and agreement metrics on synthetic data with known truth (no real labels involved)."""

import numpy as np
import pandas as pd
import pytest

from numguard.models.agreement import cluster_bootstrap, detection, kappa, per_class
from numguard.models.label_model import dawid_skene, majority_binary


def _synthetic(n: int = 3000, seed: int = 1):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)  # 15% errors
    # aligner: high recall, many false alarms on correct spans; answers in its own vocabulary
    al = np.where(
        y == 1,
        rng.choice(["scale_mismatch", "unsupported", "exact"], n, p=[0.5, 0.4, 0.1]),
        rng.choice(["exact", "within_rounding", "unsupported"], n, p=[0.8, 0.1, 0.1]),
    )
    # judge 1: good; judge 2: noisier and abstains 20% of the time
    j1 = np.where(rng.random(n) < 0.9, y, 1 - y)
    j2 = np.where(rng.random(n) < 0.75, y, 1 - y).astype(object)
    j2[rng.random(n) < 0.2] = None
    lab = {0: "correct", 1: "value_error"}
    return y, {
        "aligner": list(al),
        "judge_1": [lab[v] for v in j1],
        "judge_2": [lab[v] if v is not None else None for v in j2],
    }


MAPS = {
    "aligner": lambda a: int(a not in ("exact", "within_rounding")),
    "judge_1": lambda a: int(a != "correct"),
    "judge_2": lambda a: int(a != "correct"),
}


def test_dawid_skene_recovers_source_quality_and_beats_majority() -> None:
    y, votes = _synthetic()
    r = dawid_skene(votes, init=majority_binary(MAPS))
    assert r.converged
    assert abs(r.prior[1] - 0.15) < 0.03
    # judge_1 accuracy ≈ 0.9 on both classes
    assert abs(r.confusion["judge_1"]["correct"][0] - 0.9) < 0.03
    assert abs(r.confusion["judge_1"]["value_error"][1] - 0.9) < 0.04
    ds_acc = ((r.posterior[:, 1] > 0.5).astype(int) == y).mean()
    mv = np.array([majority_binary(MAPS)({s: votes[s][i] for s in votes}) for i in range(len(y))])
    mv = np.where(mv == None, 0, mv).astype(int)  # noqa: E711
    assert ds_acc > (mv == y).mean()
    assert ds_acc > (np.array([MAPS["judge_1"](a) for a in votes["judge_1"]]) == y).mean()


def test_gold_items_are_clamped() -> None:
    y, votes = _synthetic(500)
    gold = {i: int(1 - y[i]) for i in range(10)}  # deliberately the opposite class
    r = dawid_skene(votes, init=majority_binary(MAPS), gold=gold)
    for i, c in gold.items():
        assert r.posterior[i, c] == 1.0


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        dawid_skene({"a": [1, 0], "b": [1]})


def test_kappa_and_detection() -> None:
    assert kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert np.isnan(kappa(["a", "a"], ["a", "a"]))
    assert kappa(["a", None, "b", "a"], ["a", "b", "b", None]) == pytest.approx(1.0)
    d = detection([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert (d["tp"], d["fp"], d["fn"]) == (2, 1, 1)
    assert d["precision"] == pytest.approx(2 / 3) and d["recall"] == pytest.approx(2 / 3)
    pc = per_class(["x", "x", "y"], ["x", "y", "y"]).set_index("label")
    assert pc.loc["x", "recall"] == 0.5 and pc.loc["y", "precision"] == 0.5


def test_cluster_bootstrap_resamples_filings() -> None:
    rng = np.random.default_rng(0)
    # 60 filings; within a filing all spans share the outcome → strong clustering
    rows = []
    for f in range(60):
        v = int(rng.random() < 0.3)
        rows += [{"rcept_no": f"f{f}", "err": v} for _ in range(10)]
    df = pd.DataFrame(rows)
    ci = cluster_bootstrap(df, lambda d: float(d.err.mean()), n_boot=500)
    assert ci["lo"] < ci["estimate"] < ci["hi"] and ci["n_clusters"] == 60
    # resampling spans as if independent would give a much narrower interval
    naive = 1.96 * np.sqrt(ci["estimate"] * (1 - ci["estimate"]) / len(df))
    assert (ci["hi"] - ci["lo"]) / 2 > 2 * naive


def test_evaluate_on_synthetic_batch() -> None:
    from numguard.models.evaluate import assemble, evaluate

    y, votes = _synthetic(1200, seed=3)
    n = len(y)
    items = pd.DataFrame(
        {
            "item_id": [f"i{i}" for i in range(n)],
            "rcept_no": [f"f{i // 8}" for i in range(n)],
            "run_id": "r",
            "en_start": range(n),
            "en_end": [i + 1 for i in range(n)],
            "pi": [1.0 if votes["aligner"][i] not in ("exact", "within_rounding") else 0.5 for i in range(n)],
        }
    )
    human = pd.DataFrame(
        {"item_id": items.item_id, "label": ["value_error" if v else "correct" for v in y], "confidence": 3}
    )
    judges = {j: pd.DataFrame({"item_id": items.item_id, "label": votes[j]}) for j in ("judge_1", "judge_2")}
    aligner = pd.DataFrame(
        {
            "rcept_no": items.rcept_no,
            "run_id": "r",
            "start": items.en_start,
            "end": items.en_end,
            "status": votes["aligner"],
        }
    )
    df = assemble(items, human, judges, aligner)
    r = evaluate(df, n_boot=200)
    assert r["n_gold"] == n and r["n_filings"] == n // 8
    j1 = r["detection_weighted"]["judge_1"]
    assert 0.8 < j1["recall"] < 1.0 and j1["recall_ci"]["lo"] < j1["recall"] < j1["recall_ci"]["hi"]
    assert r["agreement"]["judge_1"]["kappa_error"] > r["agreement"]["judge_2"]["kappa_error"]
    # the cross-fitted label model is at least as good as the best single source on F1
    lm = r["detection_weighted"]["label_model"]["f1"]
    assert lm >= max(r["detection_weighted"][s]["f1"] for s in ("aligner", "judge_1", "judge_2")) - 0.02


def test_by_group_splits_runs_and_weights() -> None:
    from numguard.models.evaluate import by_group, run_group

    assert run_group("frontier_a:claude-opus-5-5|P2-v2|0") == "frontier_a:claude-opus-5-5|P2-v2"
    # run A: 2 errors among 4 weight-1 spans plus 4 correct spans of weight 3 -> 2 / (4 + 12)
    # run B: no errors; both runs share filings (prompt runs on the same filings)
    rows = []
    for i in range(8):
        rows.append(
            ("A|P0|0", f"f{i % 4}", int(i < 2), 1.0 if i < 4 else 1 / 3, "unsupported" if i < 3 else "exact")
        )
        rows.append(("B|P0|0", f"f{i % 4}", 0, 1.0, "exact"))
    df = pd.DataFrame(rows, columns=["run_id", "rcept_no", "gold_err", "pi", "aligner"])
    df["w"] = 1 / df["pi"]
    df["aligner_err"] = (df["aligner"] != "exact").astype(int)
    r = by_group(df, n_boot=50)
    assert set(r) == {"A|P0", "B|P0"}
    assert r["A|P0"]["n_err"] == 2 and r["A|P0"]["n_filings"] == 4
    assert abs(r["A|P0"]["weighted_error_rate_ci"]["estimate"] - 2 / 16) < 1e-9
    assert r["A|P0"]["aligner"]["recall"] == 1.0 and abs(r["A|P0"]["aligner"]["precision"] - 2 / 3) < 1e-9
    assert r["B|P0"]["weighted_error_rate_ci"]["estimate"] == 0.0


def test_relabel_summary_counts_flips_per_stratum() -> None:
    from numguard.models.evaluate import relabel_summary

    items = pd.DataFrame(
        {
            "item_id": [f"i{k}" for k in range(6)],
            "relabel_stratum": ["flagged"] * 4 + ["unflagged"] * 2,
            "relabel_pi": [0.4] * 4 + [0.01] * 2,  # pools of 10 and 200
        }
    )
    first = pd.DataFrame({"item_id": items.item_id, "label": ["correct"] * 5 + ["value_error"]})
    second = pd.DataFrame(
        {
            "item_id": items.item_id,
            "label": ["value_error", "correct", "correct", "ambiguous", "correct", "value_error"],
        }
    )
    r = relabel_summary(items, first, second)
    assert r["n"] == 6 and r["label_agreement"] == 4
    f = r["strata"]["flagged"]
    assert f["pool"] == 10 and f["correct_to_error"] == 1 and f["error_to_correct"] == 0
    assert (
        abs(f["missed_est"]["estimate"] - 2.5) < 1e-9
        and 0 < f["missed_rate"]["lo"] < 0.25 < f["missed_rate"]["hi"]
    )
    u = r["strata"]["unflagged"]
    assert u["pool"] == 200 and u["correct_to_error"] == 0 and u["missed_rate"]["lo"] == 0.0
    assert {c["item_id"] for c in r["changed"]} == {"i0", "i3"}


def test_judge_self_preference_split() -> None:
    from numguard.models.evaluate import evaluate, generator_model

    assert generator_model("open_weight:qwen3:14b|P0-v1|0") == "qwen3:14b"
    rows = []
    for i in range(40):
        own = i < 20
        run = "frontier_a:claude-x|P0-v1|0" if own else "low_cost:gem-y|P0-v1|0"
        err = i % 4 == 0
        # the judge misses every error in its own model's summaries, catches all others
        j = "correct" if own or not err else "value_error"
        rows.append((f"i{i}", f"f{i % 10}", run, 1.0, "value_error" if err else "correct", j))
    df = pd.DataFrame(rows, columns=["item_id", "rcept_no", "run_id", "pi", "human", "judge_1"])
    df["w"] = 1.0
    df["gold_err"] = (df["human"] != "correct").astype(int)
    df["judge_1_err"] = (df["judge_1"] != "correct").astype(int)
    r = evaluate(df, n_boot=20, judge_models={"judge_1": "claude-x"})
    sp = r["judge_self_preference"]["judge_1"]
    assert sp["own_generator"]["recall"] == 0.0 and sp["other_generators"]["recall"] == 1.0
