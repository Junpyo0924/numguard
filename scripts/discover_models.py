"""List the models each configured key (and local Ollama) can reach. Free list endpoints only, no generation.

Writes artifacts/results/available_models.json (model IDs only). Choosing roles and verifying prices
against the providers' official pricing pages is a separate, recorded step in configs/models.yaml.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from numguard.generate.providers import load_env

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    load_env()
    out: dict[str, Any] = {}
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic

        out["anthropic"] = sorted(m.id for m in anthropic.Anthropic().models.list(limit=100))
    if os.environ.get("OPENAI_API_KEY"):
        import openai

        out["openai"] = sorted(m.id for m in openai.OpenAI().models.list())
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        from google import genai

        c = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        out["google"] = sorted(str(m.name) for m in c.models.list())
    try:
        r = httpx.get(os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/api/tags", timeout=5)
        out["ollama"] = sorted(m["name"] for m in r.json().get("models", []))
    except httpx.HTTPError:
        out["ollama"] = "not running"
    p = ROOT / "artifacts/results/available_models.json"
    p.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, (len(v) if isinstance(v, list) else v))


if __name__ == "__main__":
    main()
