#!/usr/bin/env bash
# Fail if a secret-looking file or key pattern is staged.
set -euo pipefail
staged=$(git diff --cached --name-only || true)
if echo "$staged" | grep -E '(^|/)\.env$|\.p8$|\.p12$' >/dev/null; then
  echo "refusing to commit secret file"; exit 1; fi
if git diff --cached -U0 | grep -E '^\+.*(sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})' >/dev/null; then
  echo "refusing to commit API-key-like string"; exit 1; fi
