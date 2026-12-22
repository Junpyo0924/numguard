"""Output-format compliance per generator, from the cached raw answers (counts only, no text kept).

Every generation prompt asks for one JSON object with headline / summary / full. This script classifies each
raw answer with `json_output_form` (clean, fenced, wrapped, multiple, missing_keys, unparseable) for the
final runs in artifacts/generations (main_p0, mitigation, selfcons), steps `gen` and `check` (P3).

JSON mode (API-enforced JSON) was on for OpenAI, Gemini and Ollama and is not available through `claude -p`,
so Claude's raw compliance is not comparable one-to-one; the `json_mode` column records this.

    .venv/bin/python scripts/format_compliance.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from numguard.generate.patterns import json_output_form

ROOT = Path(__file__).resolve().parents[1]
JSON_MODE = {"openai": True, "google": True, "ollama": True, "claude_cli": False}
FORMS = ("clean", "fenced", "wrapped", "multiple", "missing_keys", "unparseable")


def final_runs() -> dict[tuple[str, str, str], set[str]]:
    """(experiment, role, prompt_version) -> rcept_no of the final generation files."""
    runs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for f in sorted((ROOT / "artifacts/generations").glob("*.jsonl")):
        exp = f.stem.split("__")[0]
        for line in f.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                runs[(exp, d["role"], d["prompt_version"])].add(d["rcept_no"])
    return runs


def main() -> None:
    runs = final_runs()
    seen: set[str] = set()
    forms: dict[tuple[str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    for line in (ROOT / "artifacts/llm_calls.jsonl").read_text().splitlines():
        d = json.loads(line)
        step = d.get("tag_step")
        key = (d.get("tag_experiment"), d.get("tag_role"), d.get("prompt_version"))
        if step not in ("gen", "check") or d["cache_key"] in seen:
            continue
        if d.get("tag_rcept_no") not in runs.get(key, set()):  # pilots, older prompt versions
            continue
        seen.add(d["cache_key"])
        p = ROOT / "artifacts/cache/llm" / d["cache_key"][:2] / f"{d['cache_key']}.json"
        if not p.exists():
            forms[(*key, step, d["provider"])]["no_cache"] += 1
            continue
        forms[(*key, step, d["provider"])][json_output_form(json.loads(p.read_text())["text"])] += 1

    rows: list[dict[str, Any]] = []
    for (exp, role, pv, step, provider), c in sorted(forms.items()):
        n = sum(c.values())
        rows.append(
            {
                "experiment": exp,
                "role": role,
                "prompt_version": pv,
                "step": step,
                "provider": provider,
                "json_mode": JSON_MODE.get(provider),
                "n_responses": n,
                **{f: c.get(f, 0) for f in (*FORMS, "no_cache")},
                "clean_share": c["clean"] / n,
                "usable_share": sum(c[f] for f in ("clean", "fenced", "wrapped", "multiple")) / n,
            }
        )
    dest = ROOT / "artifacts/results/format_compliance.json"
    dest.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"{'run':44} jm    n  clean fenced wrap multi miss unp")
    for r in rows:
        name = f"{r['experiment']}/{r['role']}/{r['prompt_version']}/{r['step']}"
        print(
            f"{name:44} {'Y' if r['json_mode'] else 'N'} {r['n_responses']:4} {r['clean']:6} {r['fenced']:6}"
            f" {r['wrapped']:4} {r['multiple']:5} {r['missing_keys']:4} {r['unparseable']:3}"
        )
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
