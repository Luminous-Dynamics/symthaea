#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
EXPECTED="$ROOT/../sfeb-mon058/fixtures/EXPECTED-POSITIVE-v0.1.json"
FILTER="$ROOT/../sfeb-mon058/evaluate-cdc.jq"
FIX="$ROOT/../sfeb-mon058/fixtures"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

run_eval() {
  local expected_file="$1" observed_file="$2"
  jq -n --arg batch offline --slurpfile expected "$expected_file" \
    --slurpfile observed "$observed_file" -f "$FILTER"
}

positive="$(run_eval "$EXPECTED" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == true and .expected_count == 2 and .exact_duplicate_deliveries == 0' <<<"$positive" >/dev/null

missing="$(run_eval "$EXPECTED" "$FIX/CDC-MISSING-v0.1.jsonl")"
jq -e '.equal == false and (.missing_event_ids | length) == 1' <<<"$missing" >/dev/null

conflict="$(run_eval "$EXPECTED" "$FIX/CDC-CONFLICT-v0.1.jsonl")"
jq -e '.equal == false and (.conflicting_event_ids | length) == 1' <<<"$conflict" >/dev/null

# Exact duplicate transport delivery is visible but must not create a false block.
{ cat "$FIX/CDC-POSITIVE-v0.1.jsonl"; head -n 1 "$FIX/CDC-POSITIVE-v0.1.jsonl"; } >"$tmp/duplicate.jsonl"
duplicate="$(run_eval "$EXPECTED" "$tmp/duplicate.jsonl")"
jq -e '.equal == true and .exact_duplicate_deliveries == 1' <<<"$duplicate" >/dev/null

jq '.ledger_without_source_xid_count = 1' "$EXPECTED" >"$tmp/missing-source-xid.json"
missing_xid="$(run_eval "$tmp/missing-source-xid.json" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == false' <<<"$missing_xid" >/dev/null

jq '.ledger_outbox_xid_mismatch_count = 1' "$EXPECTED" >"$tmp/xid-mismatch.json"
xid_mismatch="$(run_eval "$tmp/xid-mismatch.json" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == false' <<<"$xid_mismatch" >/dev/null

jq '.ledger_outbox_batch_mismatch_count = 1' "$EXPECTED" >"$tmp/batch-mismatch.json"
batch_mismatch="$(run_eval "$tmp/batch-mismatch.json" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == false' <<<"$batch_mismatch" >/dev/null

jq '.outbox_payload_mismatch_count = 1' "$EXPECTED" >"$tmp/payload-mismatch.json"
payload_mismatch="$(run_eval "$tmp/payload-mismatch.json" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == false' <<<"$payload_mismatch" >/dev/null

jq '.outbox_without_ledger_count = 1' "$EXPECTED" >"$tmp/orphan-outbox.json"
orphan="$(run_eval "$tmp/orphan-outbox.json" "$FIX/CDC-POSITIVE-v0.1.jsonl")"
jq -e '.equal == false' <<<"$orphan" >/dev/null

echo "MON-058 offline oracle: positive, missing, conflicting, duplicate-delivery, missing-XID, XID-mismatch, batch-mismatch, payload-mismatch and orphan-outbox controls passed."
