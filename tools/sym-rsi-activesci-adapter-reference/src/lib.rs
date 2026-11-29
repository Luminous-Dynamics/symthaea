//! Offline compatibility and decision contracts for a pinned ActiveSciBench subset.
//!
//! This crate does not execute the upstream Python runner, call an oracle, expose
//! hidden mechanism truth, schedule experiments, authenticate evaluator identities,
//! or claim reproduction of the full paper task sets. It validates exact public
//! manifest fixtures and candidate-visible query/prospective-prediction structures.

pub mod manifest;
pub mod query;

pub use manifest::{
    CompatibilityManifestV0, ManifestValidationError, validate_compatibility_fixtures,
};
pub use query::{
    AcquisitionSemantics, CandidateQueryV1, IdentifiabilityDisposition,
    MechanismForecast, MechanismHypothesisRef, ObservationReceiptV1,
    PermittedQueryOfferV1, PredictiveFitDisposition, QueryRegime,
};
