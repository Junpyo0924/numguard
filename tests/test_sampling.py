"""Label sampling: every span can be drawn and 1/pi weights recover the population."""

from __future__ import annotations

import numpy as np
import pandas as pd

from numguard.sampling import pps_inclusion, systematic, two_stage


def _population(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(60):
        n = int(rng.integers(1, 60)) if f else 400  # one summary large enough to be taken with certainty
        p = rng.beta(0.3, 6)
        for s in range(n):
            rows.append((f"f{f:02d}", f"c{f % 7}" if f % 9 else None, s, int(rng.random() < p)))
    return pd.DataFrame(rows, columns=["rcept_no", "category", "span", "err"])


def test_pps_inclusion_sums_to_n_and_caps_at_one() -> None:
    pi = pps_inclusion(np.array([100, 1, 1, 1, 1]), 3)
    assert pi[0] == 1.0 and np.allclose(pi[1:], 0.5) and np.isclose(pi.sum(), 3)
    assert (pps_inclusion(np.array([1, 2]), 5) == 1).all()


def test_systematic_hits_certainty_units_and_target_size() -> None:
    pi = pps_inclusion(np.array([100, 3, 2, 4, 1, 5]), 3)
    for s in range(200):
        got = systematic(pi, np.random.default_rng(s))
        assert 0 in got and len(got) == 3


def test_two_stage_is_unbiased_and_covers_every_span() -> None:
    pop = _population()
    reps = 4000
    hits, tot, err, psum = np.zeros(len(pop)), [], [], np.full(len(pop), np.nan)
    for s in range(reps):
        d = two_stage(pop, 8, 6, np.random.default_rng(s))
        hits[d.index] += 1
        psum[d.index] = d["pi"]
        tot.append((1 / d["pi"]).sum())
        err.append((d["err"] / d["pi"]).sum())
    assert (hits > 0).all()  # no zero-probability span
    assert abs(np.mean(tot) / len(pop) - 1) < 0.02
    assert abs(np.mean(err) / pop["err"].sum() - 1) < 0.05
    z = (hits / reps - psum) / np.sqrt(psum * (1 - psum) / reps)
    assert abs(z.mean()) < 0.5 and np.abs(z).max() < 6  # empirical frequencies match the stated pi
    small = pop.groupby("rcept_no").span.transform("size") < 400
    assert np.allclose(psum[small], psum[small][0])  # self-weighting outside certainty units


def test_two_stage_empty_stratum() -> None:
    assert two_stage(_population().iloc[:0], 5, 4, np.random.default_rng(0)).empty
