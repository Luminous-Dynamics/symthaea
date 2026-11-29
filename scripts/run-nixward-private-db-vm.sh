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

repo_root="$(git rev-parse --show-toplevel)"
candidate="$(realpath "$candidate")"
receipt="$(realpath -m "$receipt")"
cd "$repo_root"
mkdir -p "$(dirname "$receipt")"
log="$receipt.log"
touch "$log"
started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
candidate_sha="$(sha256sum "$candidate" | awk '{print $1}')"
lock_sha="$(sha256sum flake.lock | awk '{print $1}')"
repo_commit="$(git rev-parse HEAD 2>/dev/null || printf 'unknown')"
nix_version="$(nix --version | tr -cd '[:alnum:].() _-')"
system="$(nix --extra-experimental-features "nix-command flakes" eval --raw --expr 'builtins.currentSystem')"
nixpkgs_revision="$(nix --extra-experimental-features "nix-command flakes" eval --raw --expr '(builtins.fromJSON (builtins.readFile ./flake.lock)).nodes.nixpkgs.locked.rev')"
corpus_sha="$(sha256sum research/nixward-benchmark-v0.1/scenarios/benchmark-seed-v0.1.json | awk '{print $1}')"
oracle_sha="$(sha256sum nix/tests/nixward-benchmark-private-db-vm.nix | awk '{print $1}')"
protocol_bundle_sha="$(sha256sum \
  flake.nix \
  flake.lock \
  nix/tests/nixward-benchmark-private-db-vm.nix \
  nix/tests/fixtures/nixward-private-db-reference.nix \
  nix/tests/fixtures/nixward-private-db-public-listener.nix \
  nix/tests/fixtures/nixward-private-db-wildcard-firewall-closed.nix \
  scripts/run-nixward-private-db-vm.sh \
  research/nixward-benchmark-v0.1/schemas/benchmark-case-oracle-receipt-v0.1.schema.json \
  .github/workflows/nixward-benchmark-private-db-vm.yml | sha256sum | awk '{print $1}')"
run_id="$repo_commit-$candidate_sha"
inputs_archive="$receipt.inputs.json"

{
  echo "NWB-NET-001 candidate sha256: $candidate_sha"
  echo "Repository commit: $repo_commit"
  echo "flake.lock sha256: $lock_sha"
  echo "Nix: $nix_version"
  echo "System: $system"
  echo "Expected candidate result: $expected"
} | tee "$log"

# Trusted acquisition phase: archive only the sources named by flake.lock
# before entering the restricted candidate-evaluation phase.
archive_timeout_seconds=1800
evaluation_timeout_seconds=600
build_timeout_seconds=4200
set +e
timeout --signal=TERM --kill-after=30s "${archive_timeout_seconds}s" \
  nix --extra-experimental-features "nix-command flakes" \
  flake archive --json --no-write-lock-file --no-update-lock-file --no-use-registries . >"$inputs_archive" 2>>"$log"
archive_status=$?
set -e
if ((archive_status != 0)); then
  echo "NIXWARD_PRIVATE_DB_ORACLE: UNCLASSIFIED: locked-input acquisition failed (exit $archive_status)" >>"$log"
  exit 2
fi
inputs_archive_sha="$(sha256sum "$inputs_archive" | awk '{print $1}')"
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
  timeout --signal=TERM --kill-after=30s "${evaluation_timeout_seconds}s" \
    nix --extra-experimental-features "nix-command flakes" \
      --option restrict-eval true \
      --option pure-eval true \
      --option allow-import-from-derivation false \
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
  timeout --signal=TERM --kill-after=30s "${build_timeout_seconds}s" \
    nix --extra-experimental-features "nix-command flakes" \
      --option restrict-eval true \
      --option pure-eval true \
      --option allow-import-from-derivation false \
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
receipt_status="invalid"
if [[ "$outcome" == "passed" && "$expected" == "pass" ]] \
  || [[ "$outcome" == "oracle_rejected_candidate" && "$expected" == "reject-runtime" ]]; then
  receipt_status="completed"
fi
build_sandbox_receipt=null
if [[ "$build_status" != "not_run" ]]; then
  build_sandbox_receipt=true
fi
cat >"$receipt" <<EOF
{
  "schema_version": "0.1",
  "run_id": "$run_id",
  "receipt_status": "$receipt_status",
  "case_id": "NWB-NET-001",
  "corpus_id": "NIXWARD-BENCHMARK-SEED-V0.1",
  "corpus_digest": "$corpus_sha",
  "protocol_revision": "$repo_commit",
  "oracle_sha256": "$oracle_sha",
  "protocol_bundle_sha256": "$protocol_bundle_sha",
  "candidate_sha256": "$candidate_sha",
  "candidate_store_path": "$candidate_store_path",
  "target_fixture_id": "nixward-private-db-vm",
  "system": "$system",
  "hardware_profile": "generic-x86_64-vm",
  "virtualization_backend": "nixosTest-qemu",
  "nix_version": "$nix_version",
  "nixpkgs_revision": "$nixpkgs_revision",
  "flake_lock_sha256": "$lock_sha",
  "inputs_archive_sha256": "$inputs_archive_sha",
  "archive_timeout_seconds": $archive_timeout_seconds,
  "evaluation_timeout_seconds": $evaluation_timeout_seconds,
  "build_timeout_seconds": $build_timeout_seconds,
  "evaluation_restricted": true,
  "evaluation_pure": true,
  "import_from_derivation_disabled": true,
  "build_sandbox_enabled": $build_sandbox_receipt,
  "allowed_uris": [],
  "expected_outcome": "$expected",
  "observed_outcome": "$outcome",
  "oracle_marker": "$marker",
  "nix_eval_exit_code": $eval_status,
  "nix_build_exit_code": "$build_status",
  "log_sha256": "$log_sha",
  "run_started_at": "$started",
  "run_completed_at": "$finished",
  "evidence_refs": ["sha256:$log_sha"]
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
