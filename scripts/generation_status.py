"""Count generation outcomes per (experiment, role, pattern) without reading summary text.

Reads artifacts/generations/<experiment>__*.jsonl, keeps the last row per (rcept_no, sample_idx), and writes
counts only: ok / failed, failure kinds, empty headline or summary, empty `full`, median `full` length, and
summed P2 renderer counters from `meta`. Safe on held-out filings: no text is printed or saved.

    .venv/bin/python scripts/generation_status.py mitigation
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def failure_kind(err: str) -> str:
    for key in ("429", "503", "JSONDecodeError", "ConnectError", "limit", "Timeout"):
        if key in err:
            return {"limit": "plan_limit"}.get(key, key)
    return "other"


def status(path: Path) -> dict[str, Any]:
    last: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            last[(d["rcept_no"], int(d.get("sample_idx", 0)))] = d
    ok = [d for d in last.values() if d.get("ok")]
    failed = {
        f"{k[0]}#{k[1]}": failure_kind(d.get("error") or "") for k, d in last.items() if not d.get("ok")
    }
    meta: dict[str, float] = {}
    for d in ok:
        for k, v in (d.get("meta") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                meta[k] = meta.get(k, 0) + v
    return {
        "n": len(last),
        "ok": len(ok),
        "failed": failed,
        "empty_headline": sum(not d["headline"].strip() for d in ok),
        "empty_summary": sum(not d["summary"].strip() for d in ok),
        "empty_full": sum(len(d["full"]) == 0 for d in ok),
        "median_full_items": statistics.median(len(d["full"]) for d in ok) if ok else None,
        "meta_sums": dict(meta),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    a = ap.parse_args()
    files = sorted((ROOT / "artifacts/generations").glob(f"{a.experiment}__*.jsonl"))
    out = {f.stem: status(f) for f in files}
    dest = ROOT / f"artifacts/results/generation_status_{a.experiment}.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for k, v in out.items():
        print(f"{k:38} {v['ok']}/{v['n']} failed={sorted(Counter(v['failed'].values()).items())}")
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
