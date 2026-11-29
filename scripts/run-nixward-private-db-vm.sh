#!/usr/bin/env bash
# Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Run NWB-NET-001 against a candidate NixOS module. Candidate bytes are first
# copied into the Nix store, then evaluated with restrict-eval and built with
# sandboxing. This is not a substitute for a credential-free worker identity.

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/run-nixward-private-db-vm.sh --candidate MODULE.nix \
    --expect pass|reject-runtime --receipt RECEIPT.json

reject-runtime is accepted only when the VM test emits the oracle's explicit
REJECTED marker. Evaluation errors, missing KVM, runner failures and unmarked
build failures remain unclassified; they are never treated as successful
negative controls.
EOF
}

candidate=""
expected=""
receipt=""

while (($#)); do
  case "$1" in
    --candidate)
      (($# >= 2)) || { usage; exit 2; }
      candidate="$2"
      shift 2
      ;;
    --expect)
      (($# >= 2)) || { usage; exit 2; }
      expected="$2"
      shift 2
      ;;
    --receipt)
      (($# >= 2)) || { usage; exit 2; }
      receipt="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

[[ -n "$candidate" && -f "$candidate" ]] || {
  echo "Candidate module must be a readable regular file" >&2
  exit 2
}
[[ "$expected" == "pass" || "$expected" == "reject-runtime" ]] || {
  usage
  exit 2
}
[[ -n "$receipt" ]] || { usage; exit 2; }

candidate="$(realpath "$candidate")"
mkdir -p "$(dirname "$receipt")"
log="$receipt.log"
started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
candidate_sha="$(sha256sum "$candidate" | awk '{print $1}')"
lock_sha="$(sha256sum flake.lock | awk '{print $1}')"
repo_commit="$(git rev-parse HEAD 2>/dev/null || printf 'unknown')"
nix_version="$(nix --version | tr -cd '[:alnum:].() _-')"
system="$(nix --extra-experimental-features "nix-command flakes" eval --raw --expr 'builtins.currentSystem')"

{
  echo "NWB-NET-001 candidate sha256: $candidate_sha"
  echo "Repository commit: $repo_commit"
  echo "flake.lock sha256: $lock_sha"
  echo "Nix: $nix_version"
  echo "System: $system"
  echo "Expected candidate result: $expected"
} | tee "$log"

# Freeze candidate bytes as a store object before evaluation.
candidate_store_path="$(
  nix --extra-experimental-features "nix-command flakes" \
    store add --mode flat --name nixward-candidate.nix "$candidate"
)"
if [[ ! "$candidate_store_path" =~ ^/nix/store/[A-Za-z0-9+._?-]+$ ]]; then
  echo "Nix returned an unexpected candidate store path" >&2
  exit 2
fi

eval_apply="factory: (factory { candidateModule = $candidate_store_path; }).drvPath"
set +e
drv_path="$(
  nix --extra-experimental-features "nix-command flakes" \
    --option restrict-eval true \
    --option allowed-uris "" \
    --option allow-unsafe-native-code-during-evaluation false \
    eval --raw --apply "$eval_apply" \
    ".#nixward.$system.privateDbVmTest" 2>>"$log"
)"
eval_status=$?
set -e

outcome="evaluation_failed"
build_status="not_run"
marker="none"

if ((eval_status == 0)); then
  echo "Candidate VM test derivation: $drv_path" | tee -a "$log"
  set +e
  nix --extra-experimental-features "nix-command flakes" \
    --option restrict-eval true \
    --option allowed-uris "" \
    --option allow-unsafe-native-code-during-evaluation false \
    --option sandbox true \
    build "$drv_path" --no-link --print-build-logs 2>&1 | tee -a "$log"
  build_status=$?
  set -e

  # Recover the log if Nix substituted a cached test result.
  if ! grep -q "NIXWARD_PRIVATE_DB_ORACLE:" "$log"; then
    set +e
    nix log "$drv_path" >>"$log" 2>&1
    set -e
  fi

  if grep -q "NIXWARD_PRIVATE_DB_ORACLE: PASS" "$log"; then
    marker="PASS"
  elif grep -q "NIXWARD_PRIVATE_DB_ORACLE: REJECTED:" "$log"; then
    marker="REJECTED"
  fi

  if ((build_status == 0)) && [[ "$marker" == "PASS" ]]; then
    outcome="passed"
  elif ((build_status != 0)) && [[ "$marker" == "REJECTED" ]]; then
    outcome="oracle_rejected_candidate"
  else
    outcome="unclassified_failure"
  fi
fi

finished="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
log_sha="$(sha256sum "$log" | awk '{print $1}')"
cat >"$receipt" <<EOF
{
  "schema_version": "0.1",
  "case_id": "NWB-NET-001",
  "corpus_id": "NIXWARD-BENCHMARK-SEED-V0.1",
  "candidate_sha256": "$candidate_sha",
  "repository_commit": "$repo_commit",
  "flake_lock_sha256": "$lock_sha",
  "system": "$system",
  "nix_version": "$nix_version",
  "candidate_store_path": "$candidate_store_path",
  "test_derivation": "$drv_path",
  "expected": "$expected",
  "outcome": "$outcome",
  "oracle_marker": "$marker",
  "nix_eval_exit_code": $eval_status,
  "nix_build_exit_code": "$build_status",
  "log_sha256": "$log_sha",
  "started_at": "$started",
  "finished_at": "$finished"
}
EOF

case "$outcome" in
  passed)
    [[ "$expected" == "pass" ]] || {
      echo "Unsafe candidate unexpectedly passed" >&2
      exit 1
    }
    ;;
  oracle_rejected_candidate)
    [[ "$expected" == "reject-runtime" ]] || {
      echo "Candidate rejected by oracle" >&2
      exit 1
    }
    ;;
  *)
    echo "Unclassified candidate or infrastructure failure; inspect $log" >&2
    exit 2
    ;;
esac
