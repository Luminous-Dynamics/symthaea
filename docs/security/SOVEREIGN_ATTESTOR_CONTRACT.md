# Symthaea Sovereign Attestor security contract

## Scope

The current `pqcrypto_dilithium::dilithium5` API is retained as a legacy
Dilithium5 implementation. This code makes no FIPS 204 ML-DSA-87 conformance
or interoperability claim. A migration to standardized ML-DSA requires a
separate provider/dependency change, vectors and compatibility plan.

## Fail-closed behavior

Process attestation requires both
`SYMTHAEA_ATTESTOR_PUBLIC_KEY_HEX` and
`SYMTHAEA_ATTESTOR_SECRET_KEY_HEX`. Missing, malformed, partial or
mismatched material now returns an error; no process-random replacement key is
silently generated. The configured pair is checked by signing and verifying a
fixed domain-separated challenge.

Signing returns `Result`. Failure is not converted into an empty signature.
The verified-generation caller preserves the formal-verification result but
leaves the optional attestation absent and emits a warning when the process
attestor is unavailable.

## Transcript and verification

Protocol v2 signs a domain-separated, length-prefixed transcript of the
protocol/scheme identifiers, label, SMT-LIB2 digest, explicit binary-hash
presence/value and verdict.

Verification requires an independently trusted expected public key. The
embedded public key is only transport metadata and is not its own trust anchor.
When an attestation contains a binary hash, the verifier must supply the binary;
omitting it fails closed.

## Remaining work

- Migrate from legacy `dilithium5` to a reviewed FIPS 204 ML-DSA provider.
- Add known-answer and cross-implementation vectors for the selected provider.
- Add dedicated tests for missing/mismatched environment keys, transcript
  mutation, wrong trust anchor, missing binary and modified binary.
- Add key custody/HSM integration and external review.
