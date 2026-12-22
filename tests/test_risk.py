import numpy as np
import pandas as pd

from numguard.models.risk import alert_share, gee, holm, oof_scores, policy_table, recall_at


def frame(n=400, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    return pd.DataFrame(
        {"rcept_no": (np.arange(n) // 5).astype(str), "w": r.uniform(1, 50, n), "x": x,
         "e": (r.uniform(size=n) < 1 / (1 + np.exp(-(-2 + 2 * x)))).astype(int)}
    )  # fmt: skip


def test_alert_share_uses_the_budget_and_splits_ties():
    s, w = np.array([1.0, 1.0, 0.0, 0.0]), np.array([1.0, 1.0, 4.0, 4.0])
    assert np.allclose(alert_share(s, w, 0.1), [0.5, 0.5, 0, 0])
    a = alert_share(s, w, 0.6)
    assert np.allclose(a, [1, 1, 0.5, 0.5]) and np.isclose((a * w).sum(), 0.6 * w.sum())


def test_holm():
    p = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(p["a"], 0.03) and np.isclose(p["c"], 0.06) and np.isclose(p["b"], 0.06)


def test_gee_recovers_the_effect():
    d = frame(4000)
    r = gee(d, d[["x"]], {"x": "x"})["x"]
    assert r["lo"] < np.exp(2) < r["hi"] and r["p"] < 1e-6


def test_useful_score_beats_constant_and_folds_cover_all():
    d = frame()
    s = oof_scores(d, d[["x"]], "logit")
    assert np.isfinite(s).all()
    r = recall_at(d, {"none": np.zeros(len(d)), "logit": s}, {"b": 0.2}, "none", 200)["b"]
    assert np.isclose(r["none"]["estimate"], 0.2) and r["logit minus none"]["lo"] > 0


def test_policy_table_counts_per_100_summaries():
    d = pd.DataFrame({"rcept_no": ["a", "b"], "w": [10.0, 30.0], "e": [1, 1]})
    t = policy_table(d, {"p": pd.Series([True, False])}, 200, 50)["p"]
    assert (
        t["alerts"]["estimate"] == 5
        and t["errors_left"]["estimate"] == 15
        and t["recall"]["estimate"] == 0.25
    )
