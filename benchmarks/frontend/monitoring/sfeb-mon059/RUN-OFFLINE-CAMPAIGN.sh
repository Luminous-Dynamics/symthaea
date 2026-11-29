#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 69; }
command -v sha256sum >/dev/null 2>&1 || { echo "sha256sum is required" >&2; exit 69; }
cd "$ROOT"
HEAD_SHA="$(git rev-parse --verify HEAD)"
if [ -n "$(git status --porcelain)" ]; then
  echo "Refusing to issue an exact-head campaign receipt from a dirty worktree." >&2
  exit 73
fi
OUT="$ROOT/out/mon059-offline-$HEAD_SHA"
[ ! -e "$OUT" ] || { echo "Refusing to overwrite existing campaign: $OUT" >&2; exit 73; }
mkdir -p "$OUT"
{
  echo "commit=$HEAD_SHA"
  echo "captured_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "go=$(go version)"
  echo "kernel=$(uname -sr)"
  echo "arch=$(uname -m)"
  echo "gomaxprocs=${GOMAXPROCS:-runtime-default}"
} >"$OUT/ENVIRONMENT.txt"
set +e
bash "$ROOT/CHECKS.sh" 2>&1 | tee "$OUT/CHECKS.log"
STATUS=${PIPESTATUS[0]}
set -e
printf 'checks_exit=%s\n' "$STATUS" >>"$OUT/ENVIRONMENT.txt"
(cd "$OUT" && sha256sum ENVIRONMENT.txt CHECKS.log >SHA256SUMS)
[ "$STATUS" -eq 0 ] || exit "$STATUS"
echo "MON-059 offline campaign receipt: $OUT"
echo "This receipt covers only this exact repository commit and local offline checks; it is not live broker, database or production evidence."
