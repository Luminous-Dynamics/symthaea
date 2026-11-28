#!/usr/bin/env bash
# Adversarial mutations for the financial evidence-v2 cross-binding gate.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_RESEARCH="$DIR/dev-example.evidence-v2.json"
SOURCE_QUANT="$DIR/../quant-strategy-v1/dev-example.observations-v2.json"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

expect_rejected_research() {
  local name="$1"
  local filter="$2"
  local mutated="$TMP/research.json"
  jq "$filter" "$SOURCE_RESEARCH" > "$mutated"
  if FIN_V2_RESEARCH_MANIFEST="$mutated" bash "$DIR/validate-v2-examples.sh" >/dev/null 2>&1; then
    echo "FAIL: validator accepted research mutation: $name" >&2
    exit 1
  fi
  echo "PASS: rejected research mutation: $name"
}

expect_rejected_quant() {
  local name="$1"
  local filter="$2"
  local mutated="$TMP/quant.json"
  jq "$filter" "$SOURCE_QUANT" > "$mutated"
  if FIN_V2_QUANT_MANIFEST="$mutated" bash "$DIR/validate-v2-examples.sh" >/dev/null 2>&1; then
    echo "FAIL: validator accepted quant mutation: $name" >&2
    exit 1
  fi
  echo "PASS: rejected quant mutation: $name"
}

expect_rejected_research "missing root retrieved_at" \
  '.artifacts[0] |= del(.retrieved_at)'

expect_rejected_research "root and availability-binding retrieval time differ" \
  '.artifacts[0].availability.proof.binding.retrieved_at = "2026-09-30T09:16:00Z"'

expect_rejected_research "synthetic proof promoted to historical qualification" \
  '(.qualification = "historical_confirmation") | (.artifacts[0].qualification = "historical_confirmation")'

expect_rejected_research "artifact qualification differs from manifest qualification" \
  '.artifacts[0].qualification = "historical_confirmation"'

expect_rejected_research "tampered availability JCS binding digest" \
  '.artifacts[0].availability.proof.binding_sha256 = ("0" * 64)'

expect_rejected_research "availability proof principal substitution" \
  '.artifacts[0].availability.proof.binding.principal_id = "principal:substituted"'

expect_rejected_research "rights proof profile substitution" \
  '.artifacts[0].rights_authorization.proof.binding.rights_profile_id = "rights:substituted"'

expect_rejected_research "source-version substitution" \
  '.artifacts[0].rights_authorization.proof.binding.source_version_id = "SYN-OTHER-VERSION"'

expect_rejected_quant "quant root and proof retrieval time differ" \
  '.observations[0].evidence.retrieved_at = "2026-01-05T16:00:00Z"'

expect_rejected_quant "quant synthetic proof promoted to prospective shadow" \
  '(.qualification = "prospective_shadow") | (.observations[0].evidence.qualification = "prospective_shadow")'

echo "PASS: all 10 v2 binding mutations were rejected."
