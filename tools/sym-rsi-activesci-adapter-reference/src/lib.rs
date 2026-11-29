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
    AcquisitionMathEvidenceV1, AcquisitionSemantics, CandidateQueryV1,
    IdentifiabilityDisposition, MechanismAdjudicationRefV1, MechanismForecast,
    MechanismHypothesisRef, ObservationDisposition, ObservationReceiptV1,
    ParameterConstraintV1, PermittedQueryOfferV1, PredictiveFitDisposition,
    PredictedOutcomeV1, QueryKind, QueryParameterValueV1, QueryRegime, TaskDomain,
};
