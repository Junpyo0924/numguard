"""Check that the frozen evaluation build and the engine code behind it have not changed.

Compares the frozen span build with the hashes in artifacts/results/engine_freeze_035.json and the
parser/aligner code with the frozen commit. Exit code 1 on any difference. Read-only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ["src/numguard/parse", "src/numguard/align", "src/numguard/pipeline.py"]


def main() -> None:
    d = json.loads((ROOT / "artifacts/results/engine_freeze_035.json").read_text())
    base = ROOT / d["spans_dir"]
    changed = [
        f for f, h in d["files_sha256"].items() if hashlib.sha256((base / f).read_bytes()).hexdigest() != h
    ]
    cmd = ["git", "diff", "--name-only", d["code_commit"], "--", *ENGINE]
    changed += subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout.split()
    if changed:
        print("CHANGED:", *changed)
        sys.exit(1)
    print(f"frozen build {d['spans_dir']} and engine code match commit {d['code_commit']}")


if __name__ == "__main__":
    main()
