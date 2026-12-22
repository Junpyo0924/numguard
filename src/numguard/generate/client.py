"""The single gateway for every LLM call in the project.

* content-hash cache: identical (provider, model, messages, params) → no API call, $0 on rerun
* hard budget cap from configs/budget.yaml, checked *before* each call with a worst-case estimate
* JSONL log of provider, exact model id, prompt version, tokens, cost, latency, cache hit
* retries with exponential backoff; NUMGUARD_OFFLINE=1 refuses any network call (CI, make reproduce)
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]


class BudgetExceeded(RuntimeError):
    pass


class OfflineCacheMiss(RuntimeError):
    pass


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, tin: int, tout: int) -> float:
        return tin / 1e6 * self.input_per_mtok + tout / 1e6 * self.output_per_mtok


@dataclass
class LLMRequest:
    provider: str
    model_id: str
    system: str
    user: str
    prompt_version: str
    temperature: float = 0.0
    max_tokens: int = 4096
    json_mode: bool = False
    seed_tag: str = ""  # distinguishes repeated samples at temperature > 0
    tags: dict[str, str] = field(default_factory=dict)

    def cache_key(self) -> str:
        payload = {k: v for k, v in asdict(self).items() if k != "tags"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool
    model_id: str


Transport = Callable[[LLMRequest], tuple[str, int, int]]


_LOG_LOCK = threading.Lock()


def estimate_tokens(text: str) -> int:
    """Conservative token estimate without a tokenizer: Hangul ≈ 1 token/char, other text ≈ 1 token/3.5 chars."""
    hangul = sum(1 for c in text if "가" <= c <= "힣")
    return int(hangul * 1.0 + (len(text) - hangul) / 3.5) + 8


def load_budget(path: Path | None = None) -> dict[str, Any]:
    p = path or ROOT / "configs" / "budget.yaml"
    cfg: dict[str, Any] = yaml.safe_load(p.read_text())
    return cfg


def load_prices(path: Path | None = None) -> dict[str, Price]:
    p = path or ROOT / "configs" / "models.yaml"
    cfg = yaml.safe_load(p.read_text()) or {}
    out: dict[str, Price] = {}
    for mid, pr in (cfg.get("prices") or {}).items():
        out[mid] = Price(float(pr["input_per_mtok"]), float(pr["output_per_mtok"]))
    return out


class LLMClient:
    def __init__(
        self,
        transports: dict[str, Transport] | None = None,
        cache_dir: Path | None = None,
        log_path: Path | None = None,
        cap_usd: float | None = None,
        prices: dict[str, Price] | None = None,
        max_retries: int = 4,
        offline: bool | None = None,
    ):
        budget = load_budget()
        self.cap = float(cap_usd if cap_usd is not None else budget["cap_usd"])
        self.mult = float(budget.get("estimate_multiplier", 1.3))
        self.log_path = log_path or ROOT / budget.get("log_path", "artifacts/llm_calls.jsonl")
        self.cache_dir = cache_dir or ROOT / "artifacts" / "cache" / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.prices = prices if prices is not None else load_prices()
        self.transports = transports or {}
        self.max_retries = max_retries
        self.offline = offline if offline is not None else os.environ.get("NUMGUARD_OFFLINE") == "1"

    # ------------------------------------------------------------------ budget
    def spent(self) -> float:
        if not self.log_path.exists():
            return 0.0
        total = 0.0
        for line in self.log_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("cached"):
                    total += float(r.get("cost_usd", 0.0))
        return total

    # providers with no per-call charge: local Ollama, and Claude via the user's subscription plan
    FREE_PROVIDERS = frozenset({"ollama", "claude_cli"})

    def price(self, req: LLMRequest) -> Price:
        if req.provider in self.FREE_PROVIDERS:
            return Price(0.0, 0.0)
        if req.model_id not in self.prices:
            raise BudgetExceeded(
                f"no verified price for {req.model_id}; add it to configs/models.yaml before calling"
            )
        return self.prices[req.model_id]

    def estimate(self, req: LLMRequest, expected_output_tokens: int | None = None) -> float:
        tin = estimate_tokens(req.system) + estimate_tokens(req.user)
        tout = expected_output_tokens if expected_output_tokens is not None else req.max_tokens
        return self.price(req).cost(tin, tout) * self.mult

    # ------------------------------------------------------------------ call
    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def call(self, req: LLMRequest) -> LLMResponse:
        key = req.cache_key()
        cp = self._cache_path(key)
        if cp.exists():
            c = json.loads(cp.read_text())
            resp = LLMResponse(
                c["text"], c["input_tokens"], c["output_tokens"], c["cost_usd"], 0.0, True, req.model_id
            )
            self._log(req, resp, key)
            return resp
        if self.offline:
            raise OfflineCacheMiss(f"offline mode and no cache for {req.model_id} {req.prompt_version}")
        worst = self.estimate(req)
        if self.spent() + worst > self.cap:
            raise BudgetExceeded(
                f"spent ${self.spent():.2f} + worst case ${worst:.3f} would exceed cap ${self.cap:.2f}"
            )
        transport = self.transports.get(req.provider)
        if transport is None:
            raise RuntimeError(f"no transport configured for provider {req.provider}")
        delay = 2.0
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                text, tin, tout = transport(req)
                lat = time.time() - t0
                cost = self.price(req).cost(tin, tout)
                resp = LLMResponse(text, tin, tout, cost, lat, False, req.model_id)
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(
                    json.dumps(
                        {
                            "text": text,
                            "input_tokens": tin,
                            "output_tokens": tout,
                            "cost_usd": cost,
                            "model_id": req.model_id,
                        },
                        ensure_ascii=False,
                    )
                )
                self._log(req, resp, key)
                return resp
            except Exception as e:  # provider errors are retried, then re-raised
                last = e
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2
        assert last is not None
        raise last

    def _log(self, req: LLMRequest, resp: LLMResponse, key: str) -> None:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "provider": req.provider,
            "model_id": req.model_id,
            "prompt_version": req.prompt_version,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": round(resp.cost_usd, 6),
            "latency_s": round(resp.latency_s, 3),
            "cached": resp.cached,
            "cache_key": key,
            **{f"tag_{k}": v for k, v in req.tags.items()},
        }
        with _LOG_LOCK, self.log_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
