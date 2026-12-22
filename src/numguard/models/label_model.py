"""Weak supervision: a Dawid–Skene label model over heterogeneous sources (Phase 4).

Each source s answers with its own vocabulary (aligner statuses, judge labels, self-consistency buckets) and
may abstain (None). The latent truth has K classes (default binary: 0 = correct, 1 = error). Dawid–Skene
learns, by EM, the class prior and a confusion matrix P(answer | true class) per source, and returns a
posterior P(true class | answers) for every item.

Gold labels can be clamped (semi-supervised EM): those items keep their known class in every M-step.
Evaluation on gold must use items that were NOT clamped (cross-fitting in the caller).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Answer = Hashable | None


@dataclass
class DSResult:
    posterior: np.ndarray  # (n_items, K)
    prior: np.ndarray  # (K,)
    confusion: dict[str, dict[Hashable, np.ndarray]]  # source -> answer -> P(answer | class), shape (K,)
    n_iter: int
    converged: bool
    log_likelihood: float


def dawid_skene(
    votes: Mapping[str, Sequence[Answer]],
    k: int = 2,
    init: Callable[[dict[str, Answer]], int | None] | None = None,
    gold: Mapping[int, int] | None = None,
    smoothing: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> DSResult:
    """Fit Dawid–Skene.

    votes: source -> list of answers (one per item, None = abstain); all lists the same length.
    init: maps one item's answers to an initial class (e.g. a majority vote); default uniform.
    gold: item index -> known class, clamped during EM.
    smoothing: Dirichlet pseudo-count added to every confusion cell and prior (keeps rare answers finite).
    """
    sources = list(votes)
    if not sources:
        raise ValueError("no sources")
    n = len(votes[sources[0]])
    if any(len(votes[s]) != n for s in sources):
        raise ValueError("all sources need one answer per item")
    gold = dict(gold or {})
    vocab = {s: sorted({a for a in votes[s] if a is not None}, key=repr) for s in sources}
    idx = {s: {a: i for i, a in enumerate(vocab[s])} for s in sources}
    codes = {s: np.array([idx[s][a] if a is not None else -1 for a in votes[s]]) for s in sources}

    # initial responsibilities
    t = np.full((n, k), 1.0 / k)
    if init is not None:
        for i in range(n):
            c = init({s: votes[s][i] for s in sources})
            if c is not None:
                t[i] = 0.0
                t[i, c] = 1.0
    for i, c in gold.items():
        t[i] = 0.0
        t[i, c] = 1.0

    prev_ll = -np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (it is reported as n_iter)
        # M-step
        prior = (t.sum(0) + smoothing) / (n + k * smoothing)
        conf: dict[str, np.ndarray] = {}
        for s in sources:
            m = np.full((k, len(vocab[s])), smoothing)
            ans = codes[s]
            for j in range(len(vocab[s])):
                m[:, j] += t[ans == j].sum(0)
            conf[s] = m / m.sum(1, keepdims=True)
        # E-step
        logp = np.tile(np.log(prior), (n, 1))
        for s in sources:
            ans = codes[s]
            seen = ans >= 0
            logp[seen] += np.log(conf[s][:, ans[seen]]).T
        mx = logp.max(1, keepdims=True)
        ll = float((mx.squeeze(1) + np.log(np.exp(logp - mx).sum(1))).sum())
        t = np.exp(logp - mx)
        t /= t.sum(1, keepdims=True)
        for i, c in gold.items():
            t[i] = 0.0
            t[i, c] = 1.0
        if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
            converged = True
            break
        prev_ll = ll
    confusion = {s: {a: conf[s][:, j] for a, j in idx[s].items()} for s in sources}
    return DSResult(t, prior, confusion, it, converged, ll)


def majority_binary(
    maps: Mapping[str, Callable[[Answer], int | None]],
) -> Callable[[dict[str, Answer]], int | None]:
    """Initialiser: map each source's answer to 0/1 (None = no opinion) and take the majority (ties → None)."""

    def f(item: dict[str, Answer]) -> int | None:
        raw = [maps[s](a) for s, a in item.items() if a is not None and s in maps]
        vs = [v for v in raw if v is not None]
        if not vs:
            return None
        m = sum(vs) / len(vs)
        return None if m == 0.5 else int(m > 0.5)

    return f
