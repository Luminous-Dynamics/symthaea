#!/usr/bin/env bash
# Validate cross-schema bindings in the public synthetic v2 research and quant examples.
# This is a semantic conformance gate, not a full JSON Schema 2020-12 implementation.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_MANIFEST="${FIN_V2_RESEARCH_MANIFEST:-$DIR/dev-example.evidence-v2.json}"
QUANT_MANIFEST="${FIN_V2_QUANT_MANIFEST:-$DIR/../quant-strategy-v1/dev-example.observations-v2.json}"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

command -v jq >/dev/null || fail "jq is required"
command -v sha256sum >/dev/null || fail "sha256sum is required"
test -s "$RESEARCH_MANIFEST" || fail "research example manifest is missing"
test -s "$QUANT_MANIFEST" || fail "quant example manifest is missing"

# Check that the committed schemas declare the qualification and retrieval rules.
jq -e '
  .["$schema"] == "https://json-schema.org/draft/2020-12/schema"
  and .additionalProperties == false
  and (.required | index("retrieved_at")) != null
  and any(.allOf[];
    .if.properties.qualification.enum == ["historical_confirmation", "prospective_shadow"]
    and .then.properties.availability.properties.precision.const == "exact_instant"
    and .then.properties.availability.properties.proof.properties.state.const == "verified"
    and .then.properties.rights_authorization.properties.proof.properties.state.const == "verified"
  )
' "$DIR/evidence-v2.schema.json" >/dev/null || fail "evidence-v2 schema is missing required retrieval/proof qualification constraints"

for schema in \
  "$DIR/evidence-manifest-v2.schema.json" \
  "$DIR/evidence-proof-binding-v1.schema.json" \
  "$DIR/../quant-strategy-v1/observation-manifest-v2.schema.json"; do
  jq -e '.["$schema"] == "https://json-schema.org/draft/2020-12/schema"' "$schema" >/dev/null \
    || fail "invalid or unsupported schema header: $schema"
done

# Validate identity and cross-object agreement that JSON Schema cannot express.
validate_manifest() {
  local manifest_path="$1"
  local kind="$2"

  jq -e --arg kind "$kind" '
    . as $manifest
    | (if $kind == "research" then
         $manifest.schema_version == "luminous.financial-research-evidence-manifest.v2"
         and ($manifest.artifacts | type) == "array"
         and ($manifest.artifacts | length) > 0
         and $manifest.artifacts
       elif $kind == "quant" then
         $manifest.schema_version == "luminous.quant-observation-manifest.v2"
         and ($manifest.observations | type) == "array"
         and ($manifest.observations | length) > 0
         and [$manifest.observations[].evidence]
       else false end) as $evidence
    | ($manifest.qualification == "synthetic_development_only"
       or $manifest.qualification == "historical_confirmation"
       or $manifest.qualification == "prospective_shadow")
    and ([$evidence[].evidence_id] | length) == ([$evidence[].evidence_id] | unique | length)
    and (
      if $kind == "quant" then
        ([$manifest.observations[].observation_id] | length)
        == ([$manifest.observations[].observation_id] | unique | length)
      else true end
    )
    and all($evidence[];
      . as $e
      | $e.schema_version == "luminous.financial-research-evidence.v2"
      and $e.qualification == $manifest.qualification
      and ($e.retrieved_at | type) == "string"
      and ($e.retrieved_at | length) > 0
      and $e.retrieved_at == $e.availability.proof.binding.retrieved_at
      and $e.availability.principal_id == $manifest.principal_id
      and $e.rights_authorization.principal_id == $manifest.principal_id
      and $e.rights_authorization.rights_profile_id == $manifest.rights_profile_id
      and $e.availability.proof.binding.binding_type == "availability"
      and $e.availability.proof.binding.domain == "luminous.financial.availability-proof-binding.v1"
      and $e.availability.proof.binding.evidence_id == $e.evidence_id
      and $e.availability.proof.binding.source_id == $e.source_id
      and $e.availability.proof.binding.source_record_id == $e.source_record_id
      and $e.availability.proof.binding.source_version_id == $e.source_version_id
      and $e.availability.proof.binding.content_sha256 == $e.content_sha256
      and $e.availability.proof.binding.principal_id == $manifest.principal_id
      and $e.availability.proof.binding.rights_profile_id == $manifest.rights_profile_id
      and $e.availability.proof.binding.precision == $e.availability.precision
      and $e.availability.proof.binding.known_at == $e.availability.known_at
      and $e.availability.proof.binding.interval == $e.availability.interval
      and $e.rights_authorization.proof.binding.binding_type == "rights"
      and $e.rights_authorization.proof.binding.domain == "luminous.financial.rights-proof-binding.v1"
      and $e.rights_authorization.proof.binding.evidence_id == $e.evidence_id
      and $e.rights_authorization.proof.binding.source_id == $e.source_id
      and $e.rights_authorization.proof.binding.source_record_id == $e.source_record_id
      and $e.rights_authorization.proof.binding.source_version_id == $e.source_version_id
      and $e.rights_authorization.proof.binding.content_sha256 == $e.content_sha256
      and $e.rights_authorization.proof.binding.principal_id == $manifest.principal_id
      and $e.rights_authorization.proof.binding.rights_profile_id == $manifest.rights_profile_id
      and $e.rights_authorization.proof.binding.disposition == $e.rights_authorization.disposition
      and $e.rights_authorization.proof.binding.valid_from == $e.rights_authorization.valid_from
      and $e.rights_authorization.proof.binding.valid_until == $e.rights_authorization.valid_until
      and (
        if $e.qualification == "synthetic_development_only" then true
        else
          $e.availability.precision == "exact_instant"
          and $e.availability.proof.state == "verified"
          and $e.rights_authorization.proof.state == "verified"
        end
      )
    )
  ' "$manifest_path" >/dev/null || fail "cross-schema evidence binding rejected: $kind ($manifest_path)"

  # Binding preimages are flat/recursive ASCII-keyed objects containing only
  # strings and nulls (no floating-point numbers). Under that declared subset,
  # jq's sorted compact JSON equals the committed JCS byte representation.
  while IFS= read -r evidence; do
    for binding in availability rights; do
      local jq_path expected actual
      if [[ "$binding" == "availability" ]]; then
        jq_path='.availability.proof.binding'
        expected="$(printf '%s' "$evidence" | jq -r '.availability.proof.binding_sha256')"
      else
        jq_path='.rights_authorization.proof.binding'
        expected="$(printf '%s' "$evidence" | jq -r '.rights_authorization.proof.binding_sha256')"
      fi

      printf '%s' "$evidence" | jq -e '
        def jcs_safe:
          if type == "object" then
            all(to_entries[]; (.key | test("^[ -~]+$")) and (.value | jcs_safe))
          elif type == "array" then all(.[]; jcs_safe)
          else type == "string" or type == "null" end;
        '"$jq_path"' | jcs_safe
      ' >/dev/null || fail "proof binding contains values outside the documented JCS-safe subset"

      actual="$(printf '%s' "$evidence" | jq -cS "$jq_path" | tr -d '\n' | sha256sum | awk '{print $1}')"
      [[ "$actual" == "$expected" ]] || fail "JCS binding digest mismatch for $(printf '%s' "$evidence" | jq -r '.evidence_id') ($binding)"
    done
  done < <(
    jq -c '
      if .schema_version == "luminous.financial-research-evidence-manifest.v2"
      then .artifacts[]
      else .observations[].evidence
      end
    ' "$manifest_path"
  )
}

validate_manifest "$RESEARCH_MANIFEST" research
validate_manifest "$QUANT_MANIFEST" quant

echo "PASS: v2 research and quant examples satisfy cross-schema identity, qualification, retrieval and JCS binding checks."
