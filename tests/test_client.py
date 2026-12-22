import json
from pathlib import Path

import pytest

from numguard.generate.client import (
    BudgetExceeded,
    LLMClient,
    LLMRequest,
    OfflineCacheMiss,
    Price,
    estimate_tokens,
)


def make(tmp_path: Path, transport, cap: float = 1.0, offline: bool = False) -> LLMClient:  # type: ignore[no-untyped-def]
    return LLMClient(
        transports={"fake": transport, "ollama": transport},
        cache_dir=tmp_path / "cache",
        log_path=tmp_path / "calls.jsonl",
        cap_usd=cap,
        prices={"m1": Price(1.0, 2.0)},
        max_retries=1,
        offline=offline,
    )


def req(user: str = "hello", model: str = "m1", provider: str = "fake") -> LLMRequest:
    return LLMRequest(provider, model, "sys", user, "P0-v1", max_tokens=100)


def test_cache_and_cost_log(tmp_path: Path) -> None:
    calls = []

    def t(r: LLMRequest) -> tuple[str, int, int]:
        calls.append(r)
        return "out", 1000, 500

    c = make(tmp_path, t)
    r1 = c.call(req())
    r2 = c.call(req())
    assert len(calls) == 1 and not r1.cached and r2.cached
    assert r1.cost_usd == pytest.approx(1000 / 1e6 * 1 + 500 / 1e6 * 2)
    log = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [x["cached"] for x in log] == [False, True]
    assert c.spent() == pytest.approx(r1.cost_usd)


def test_budget_cap_refuses_before_calling(tmp_path: Path) -> None:
    c = make(tmp_path, lambda r: ("x", 1, 1), cap=1e-9)
    with pytest.raises(BudgetExceeded):
        c.call(req())


def test_unknown_price_refused(tmp_path: Path) -> None:
    c = make(tmp_path, lambda r: ("x", 1, 1))
    with pytest.raises(BudgetExceeded):
        c.call(req(model="unknown"))


def test_ollama_is_free(tmp_path: Path) -> None:
    c = make(tmp_path, lambda r: ("x", 10, 10), cap=0.0)
    assert c.call(req(provider="ollama", model="local")).cost_usd == 0.0


def test_offline_cache_miss(tmp_path: Path) -> None:
    c = make(tmp_path, lambda r: ("x", 1, 1), offline=True)
    with pytest.raises(OfflineCacheMiss):
        c.call(req())


def test_retry_then_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    n = {"i": 0}

    def t(r: LLMRequest) -> tuple[str, int, int]:
        n["i"] += 1
        if n["i"] == 1:
            raise RuntimeError("transient")
        return "ok", 1, 1

    assert make(tmp_path, t).call(req()).text == "ok"


def test_cache_key_depends_on_sample_tag() -> None:
    a = LLMRequest("p", "m", "s", "u", "v", temperature=0.7, seed_tag="1")
    b = LLMRequest("p", "m", "s", "u", "v", temperature=0.7, seed_tag="2")
    assert a.cache_key() != b.cache_key()


def test_estimate_tokens_counts_hangul_heavier() -> None:
    assert estimate_tokens("가" * 100) > estimate_tokens("a" * 100)
