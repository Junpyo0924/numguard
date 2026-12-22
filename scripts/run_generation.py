"""Phase 3 generator runner with dry-run cost estimate, caching and resumability.

  uv run python scripts/run_generation.py configs/experiments/main_p0.yaml --dry-run
  uv run python scripts/run_generation.py configs/experiments/main_p0.yaml [--roles open_weight] [--limit N]

Outputs one JSONL per (role, pattern) in artifacts/generations/ (git-ignored). Already-written
(rcept_no, sample) rows are skipped, and every LLM call is cached, so reruns cost $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from numguard.generate.client import BudgetExceeded, LLMClient, LLMRequest, estimate_tokens
from numguard.generate.patterns import (
    SUMMARY_KEYS,
    build_messages,
    parse_json_output,
    prompt_version,
    render_p2,
)
from numguard.parse.ko import parse_ko
from numguard.pipeline import filing_date_from_rcept

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "artifacts" / "generations"


def models_cfg() -> dict[str, Any]:
    d: dict[str, Any] = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    return d


def plan(cfg: dict[str, Any], roles: list[str]) -> list[dict[str, Any]]:
    design = json.loads((ROOT / "artifacts/results/generation_design.json").read_text())
    rids = design[cfg["filings"]]
    return [
        {"rcept_no": r, "role": role, "pattern": p, "sample_idx": k}
        for role in roles
        for p in cfg["patterns"]
        for r in rids
        for k in range(cfg["samples"])
    ]


def dry_run(cfg: dict[str, Any], jobs: list[dict[str, Any]], client: LLMClient, mc: dict[str, Any]) -> float:
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    summ = pd.read_parquet(ROOT / "data/raw/summaries.parquet").set_index("rcept_no")
    total = 0.0
    rows = []
    for (role, pattern), grp in pd.DataFrame(jobs).groupby(["role", "pattern"]):
        m = mc["roles"][role]
        tin = tout = 0
        for r in grp.rcept_no:
            src = texts[r][:40_000]
            # P1/P2 add a figure list (≈ +35% input); P3 = P0 call + check call (source + draft)
            base_in = estimate_tokens(src) + 450
            out_t = estimate_tokens(
                summ.loc[r, "headline"] + summ.loc[r, "summary"] + summ.loc[r, "full_json"]
            )
            if pattern in ("P1", "P2"):
                base_in = int(base_in * 1.35)
            if pattern == "P3":
                base_in = base_in * 2 + out_t
                out_t *= 2
            tin += base_in
            tout += out_t
        free = m["provider"] in client.FREE_PROVIDERS
        price = None if free else client.prices.get(m["model_id"] or "", None)
        cost = (price.cost(tin, tout) * client.mult) if price else (0.0 if free else float("nan"))
        total += 0.0 if cost != cost else cost
        rows.append(
            {
                "role": role,
                "model_id": m["model_id"],
                "pattern": pattern,
                "calls": len(grp),
                "in_tok": tin,
                "out_tok": tout,
                "est_usd": round(cost, 2),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        f"estimated total (×{client.mult} margin): ${total:.2f}; spent so far ${client.spent():.2f}; cap ${client.cap:.2f}"
    )
    if any(r["est_usd"] != r["est_usd"] for r in rows):
        print("Some prices are not verified yet (NaN) → run `make models` first.")
    return total


def run(
    cfg: dict[str, Any],
    jobs: list[dict[str, Any]],
    client: LLMClient,
    mc: dict[str, Any],
    workers: int = 1,
    cooldown: float = 0.0,
    rerender: bool = False,
) -> None:
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    GEN.mkdir(parents=True, exist_ok=True)
    for (role, pattern), grp in pd.DataFrame(jobs).groupby(["role", "pattern"], sort=False):
        m = mc["roles"][role]
        if not m["model_id"]:
            print(f"skip {role}: no verified model id in configs/models.yaml")
            continue
        run_group(
            cfg,
            client,
            m,
            str(role),
            str(pattern),
            list(grp.itertuples()),
            texts,
            workers,
            cooldown,
            rerender,
        )


def run_group(
    cfg: dict[str, Any],
    client: LLMClient,
    m: dict[str, Any],
    role: str,
    pattern: str,
    rows: list[Any],
    texts: pd.Series,
    workers: int,
    cooldown: float = 0.0,
    rerender: bool = False,
) -> None:
    out = GEN / f"{cfg['name']}__{role}__{pattern}.jsonl"
    if rerender and out.exists():  # rebuild every row from the cache; the old file is kept as .bak
        out.rename(out.with_name(out.name + ".bak"))
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            if d.get("ok"):  # failed rows are retried on the next run
                done.add((d["rcept_no"], d["sample_idx"]))
    pv = prompt_version(pattern)
    t0 = time.time()
    todo = [j for j in rows if (j.rcept_no, j.sample_idx) not in done]
    if (
        m["provider"] == "ollama"
    ):  # short filings first: the context window grows at most twice (fewer reloads)
        todo.sort(key=lambda j: len(texts[j.rcept_no]))
    lock = threading.Lock()
    n_done = 0

    def work(j: Any) -> None:
        nonlocal n_done
        rec = generate_one(client, m, role, pattern, pv, j.rcept_no, j.sample_idx, texts[j.rcept_no], cfg)
        if cooldown:
            time.sleep(cooldown)  # lets a laptop GPU cool between local calls
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % 10 == 0 or n_done == len(todo):
                print(
                    f"{role} {pattern} {n_done}/{len(todo)} {time.time() - t0:.0f}s spent=${client.spent():.2f}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for fut in [ex.submit(work, j) for j in todo]:
            fut.result()  # re-raises BudgetExceeded


def generate_one(
    client: LLMClient,
    m: dict[str, Any],
    role: str,
    pattern: str,
    pv: str,
    rid: str,
    k: int,
    text: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    ks = parse_ko(text, filing_date_from_rcept(rid), id_prefix="k")
    temp = float(cfg["temperature"])
    base = {
        "rcept_no": rid,
        "generator": f"{role}:{m['model_id']}",
        "role": role,
        "model_id": m["model_id"],
        "provider": m["provider"],
        "prompt_version": pv,
        "pattern": pattern,
        "sample_idx": k,
        "temperature": temp,
    }

    def ask(system: str, user: str, tag: str) -> tuple[str, float, float, int, int]:
        r = client.call(
            LLMRequest(
                m["provider"],
                m["model_id"],
                system,
                user,
                pv,
                temperature=temp,
                max_tokens=int(cfg["max_tokens"]),
                json_mode=True,
                seed_tag=f"{rid}|{k}|{tag}" if temp > 0 else "",
                tags={"experiment": cfg["name"], "role": role, "rcept_no": rid, "step": tag},
            )
        )
        return r.text, r.cost_usd, r.latency_s, r.input_tokens, r.output_tokens

    try:
        sysm, user = build_messages(pattern, text, ks)
        raw, cost, lat, tin, tout = ask(sysm, user, "gen")
        meta: dict[str, Any] = {}
        if pattern == "P3":
            draft = raw
            sysm, user = build_messages("P3", text, ks, draft=draft)
            raw, c2, l2, i2, o2 = ask(sysm, user, "check")
            cost, lat, tin, tout = cost + c2, lat + l2, tin + i2, tout + o2
            meta["draft"] = parse_json_output(draft, SUMMARY_KEYS)
        obj = parse_json_output(raw, SUMMARY_KEYS)
        if pattern == "P2":
            r2 = render_p2(obj, ks)
            headline, summary, full = r2.headline, r2.summary, r2.full
            meta.update(
                {
                    "n_placeholders": r2.n_placeholders,
                    "n_unresolved": r2.n_unresolved,
                    "n_digits_leaked": r2.n_digits_leaked,
                    "n_affix_fixed": r2.n_affix_fixed,
                    "n_direct_ids": r2.n_direct_ids,
                }
            )
        else:
            headline, summary, full = (
                str(obj.get("headline", "")),
                str(obj.get("summary", "")),
                [str(x) for x in obj.get("full") or []],
            )
        return {
            **base,
            "ok": True,
            "headline": headline,
            "summary": summary,
            "full": full,
            "cost_usd": cost,
            "latency_s": lat,
            "input_tokens": tin,
            "output_tokens": tout,
            "meta": meta,
        }
    except BudgetExceeded:
        raise
    except Exception as e:  # malformed output etc. are recorded, not fatal
        return {**base, "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--roles", nargs="*")
    ap.add_argument("--patterns", nargs="*", help="subset of the config's patterns (e.g. P0 P3)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="parallel calls per (role, pattern)")
    ap.add_argument(
        "--cooldown", type=float, default=0.0, help="seconds to pause after each call (laptop heat)"
    )
    ap.add_argument(
        "--rerender",
        action="store_true",
        help="re-parse and re-render every row from cached answers only (no API calls); old file -> .bak",
    )
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    mc = models_cfg()
    roles = a.roles or cfg["roles"]
    if a.patterns:
        unknown = set(a.patterns) - set(cfg["patterns"])
        if unknown:
            sys.exit(f"patterns not in {a.config.name}: {sorted(unknown)}")
        cfg["patterns"] = [p for p in cfg["patterns"] if p in a.patterns]
    jobs = plan(cfg, roles)
    if a.limit:
        keep = sorted({j["rcept_no"] for j in jobs})[: a.limit]
        jobs = [j for j in jobs if j["rcept_no"] in keep]
    if a.rerender:
        run(cfg, jobs, LLMClient(offline=True), mc, workers=1, rerender=True)
        return
    client = LLMClient()
    est = dry_run(cfg, jobs, client, mc)
    if a.dry_run:
        return
    if client.spent() + est > client.cap:
        print("GATE C: estimate exceeds remaining budget — not running.")
        sys.exit(2)
    from numguard.generate.providers import default_transports

    client.transports = default_transports()
    run(cfg, jobs, client, mc, workers=a.workers, cooldown=a.cooldown)


if __name__ == "__main__":
    main()
