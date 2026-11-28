#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPECTED="$ROOT/../sfeb-mon058/fixtures/EXPECTED-POSITIVE-v0.1.json"
FILTER="$ROOT/../sfeb-mon058/evaluate-cdc.jq"
FIX="$ROOT/../sfeb-mon058/fixtures"
positive="$(jq -n --arg batch offline --slurpfile expected "$EXPECTED" --slurpfile observed "$FIX/CDC-POSITIVE-v0.1.jsonl" -f "$FILTER")"
jq -e '.equal == true and .expected_count == 2 and .exact_duplicate_deliveries == 0' <<<"$positive" >/dev/null
missing="$(jq -n --arg batch offline --slurpfile expected "$EXPECTED" --slurpfile observed "$FIX/CDC-MISSING-v0.1.jsonl" -f "$FILTER")"
jq -e '.equal == false and (.missing_event_ids | length) == 1' <<<"$missing" >/dev/null
conflict="$(jq -n --arg batch offline --slurpfile expected "$EXPECTED" --slurpfile observed "$FIX/CDC-CONFLICT-v0.1.jsonl" -f "$FILTER")"
jq -e '.equal == false and (.conflicting_event_ids | length) == 1' <<<"$conflict" >/dev/null
echo "MON-058 jq oracle positive, missing-event and conflicting-identity controls passed."
