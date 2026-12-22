"""Report which API-key variables are set in .env. Prints variable NAMES only, never values."""

from __future__ import annotations

import sys
from pathlib import Path

# Decision (2026-12-14): Claude runs through the user's Claude plan via the `claude` CLI (no API key);
# OpenAI (prepaid) is frontier B + judge 2; Gemini free tier is the low-cost generator; Ollama is open-weight.
REQUIRED = {
    "OPENAI_API_KEY": "OpenAI (prepaid) — frontier generator B + judge 2",
    "GEMINI_API_KEY": "Google Gemini (free tier) — low-cost generator",
}
OPTIONAL = {
    "ANTHROPIC_API_KEY": "not needed: Claude runs via the claude CLI on the user's plan",
}


def present_names(path: Path) -> set[str]:
    names: set[str] = set()
    if not path.exists():
        return names
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v.strip().strip("'\""):
            names.add(k.strip().removeprefix("export ").strip())
    return names


def main() -> int:
    env = Path(__file__).resolve().parent.parent / ".env"
    names = present_names(env)
    print(f".env exists: {env.exists()}")
    missing = [
        k for k in REQUIRED if k not in names and not (k == "GEMINI_API_KEY" and "GOOGLE_API_KEY" in names)
    ]
    for k, why in REQUIRED.items():
        print(f"  {k:20s} {'set' if k not in missing else 'MISSING'}  ({why})")
    for k, why in OPTIONAL.items():
        print(f"  {k:20s} {'set' if k in names else '-'}  ({why})")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
