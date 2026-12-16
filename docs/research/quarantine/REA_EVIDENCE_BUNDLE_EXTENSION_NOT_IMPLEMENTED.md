# REA EvidenceBundle extension — not implemented

**Status:** Unimplemented extension, discovered 2026-12-16.

The original `symthaea-rea-compat/src/lib.rs` declared `pub mod bundle;`, but no `src/bundle.rs` or `src/bundle/mod.rs` exists in the repository tree or path history. No in-repository consumer imports `rea_compat::bundle`.

The crate now exposes only the implemented strict Evidence-envelope admission and semantic-identity verification API. The missing EvidenceBundle/residual-unknown graph API is explicitly not part of the crate contract until source, fixtures, tests, and independent verification requirements exist.

This note prevents the removed declaration from being mistaken for a completed capability.
