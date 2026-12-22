"""Provider transports. Keys are read from the environment (loaded from .env, never printed)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from numguard.generate.client import ROOT, LLMRequest, Transport


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env into os.environ without echoing anything."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        v = v.strip().strip("'\"")
        if v and k not in os.environ:
            os.environ[k] = v


def anthropic_transport() -> Transport:
    import anthropic

    client = anthropic.Anthropic()

    def call(req: LLMRequest) -> tuple[str, int, int]:
        kw: dict[str, Any] = {
            "model": req.model_id,
            "max_tokens": req.max_tokens,
            "system": req.system,
            "messages": [{"role": "user", "content": req.user}],
        }
        if req.temperature is not None:
            kw["temperature"] = req.temperature
        r = client.messages.create(**kw)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens

    return call


def openai_transport() -> Transport:
    import openai

    client = openai.OpenAI()

    def call(req: LLMRequest) -> tuple[str, int, int]:
        kw: dict[str, Any] = {
            "model": req.model_id,
            "max_completion_tokens": req.max_tokens,
            "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": req.user}],
        }
        if req.temperature:
            kw["temperature"] = req.temperature
        if req.json_mode:
            kw["response_format"] = {"type": "json_object"}
        r = client.chat.completions.create(**kw)
        u = r.usage
        return (
            r.choices[0].message.content or "",
            u.prompt_tokens if u else 0,
            u.completion_tokens if u else 0,
        )

    return call


def google_transport() -> Transport:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    def call(req: LLMRequest) -> tuple[str, int, int]:
        cfg = types.GenerateContentConfig(
            system_instruction=req.system,
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
            response_mime_type="application/json" if req.json_mode else None,
        )
        r = client.models.generate_content(model=req.model_id, contents=req.user, config=cfg)
        um = r.usage_metadata
        tin = (um.prompt_token_count or 0) if um else 0
        tout = ((um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)) if um else 0
        return r.text or "", tin, tout

    return call


def claude_cli_transport(binary: str | None = None) -> Transport:
    """Claude through the user's Claude plan (`claude -p`), no API key; actual spend is $0.

    Runs with no tools, no MCP servers, no settings/CLAUDE.md and no saved session, from an empty
    temp directory, so the prompt is the only context. Temperature cannot be set (CLI default).
    """
    exe = binary or shutil.which("claude") or str(Path.home() / ".local/bin/claude")

    def call(req: LLMRequest) -> tuple[str, int, int]:
        cmd = [
            exe, "-p", "--model", req.model_id, "--output-format", "json",
            "--system-prompt", req.system, "--tools", "", "--no-session-persistence",
            "--strict-mcp-config", "--setting-sources", "",
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as cwd:
            r = subprocess.run(cmd, input=req.user, capture_output=True, text=True, cwd=cwd, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"claude -p exited {r.returncode}: {(r.stderr or r.stdout)[-300:]}")
        d = json.loads(r.stdout)
        if d.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(d.get('result'))[:300]}")
        served = list(d.get("modelUsage") or {})
        if served and not any(m.startswith(req.model_id) for m in served):
            raise RuntimeError(f"claude -p served {served}, not the pinned {req.model_id}")
        u = d.get("usage", {})
        tin = int(u.get("input_tokens", 0)) + int(u.get("cache_creation_input_tokens", 0))
        tin += int(u.get("cache_read_input_tokens", 0))
        return str(d.get("result", "")), tin, int(u.get("output_tokens", 0))

    return call


OLLAMA_CTX_STEPS = (8192, 16384, 40960)


def ollama_ctx(req: LLMRequest) -> int:
    """Smallest context window that fits prompt + output (less memory than always 40k).

    Uses the conservative Hangul token estimate; a few long filings still get 40960.
    """
    from numguard.generate.client import estimate_tokens

    need = int((estimate_tokens(req.system) + estimate_tokens(req.user)) * 1.15) + req.max_tokens + 256
    return next((c for c in OLLAMA_CTX_STEPS if c >= need), OLLAMA_CTX_STEPS[-1])


def ollama_transport(host: str | None = None) -> Transport:
    base = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def call(req: LLMRequest) -> tuple[str, int, int]:
        body: dict[str, Any] = {
            "model": req.model_id,
            "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": req.user}],
            "stream": False,
            "think": False,  # hybrid reasoning models (e.g. qwen3): answer directly, like the other generators
            "options": {
                "temperature": req.temperature,
                "num_predict": req.max_tokens,
                "num_ctx": ollama_ctx(req),
            },
        }
        if req.seed_tag:
            body["options"]["seed"] = abs(hash(req.seed_tag)) % (2**31)
        if req.json_mode:
            body["format"] = "json"
        r = httpx.post(f"{base}/api/chat", json=body, timeout=1800)
        r.raise_for_status()
        d = r.json()
        return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)

    return call


def default_transports() -> dict[str, Transport]:
    load_env()
    out: dict[str, Transport] = {"ollama": ollama_transport(), "claude_cli": claude_cli_transport()}
    if os.environ.get("ANTHROPIC_API_KEY"):
        out["anthropic"] = anthropic_transport()
    if os.environ.get("OPENAI_API_KEY"):
        out["openai"] = openai_transport()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        out["google"] = google_transport()
    return out
