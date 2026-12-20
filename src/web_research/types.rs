// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Core types for the Web Research Integration module.
//!
//! This module contains the core type definitions used throughout
//! the epistemic consciousness system. The actual implementations
//! are in their respective modules (researcher, verifier, integrator, etc.).

use super::extractor::ExtractedClaim;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

// ============================================================================
// Enums
// ============================================================================

/// Source type for research material
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResearchSource {
    /// General web sources
    #[default]
    Web,
    /// Official documentation (language docs, API docs, etc.)
    Documentation,
    /// Academic papers and preprints (arXiv, PubMed, etc.)
    Academic,
}

impl ResearchSource {
    /// Human-readable label for this source type
    pub fn label(&self) -> &'static str {
        match self {
            Self::Web => "Web",
            Self::Documentation => "Documentation",
            Self::Academic => "Academic",
        }
    }
}

/// Status of a research operation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResearchStatus {
    /// All planned acquisition stages completed and at least one source was captured.
    #[default]
    Success,
    /// Some sources were captured, but one or more acquisition attempts failed or were truncated.
    PartialSuccess,
    /// Search completed without finding a candidate source.
    NoResults,
    /// No usable source was captured because acquisition was incomplete.
    RetrievalIncomplete,
    /// An unexpected research-pipeline error occurred.
    Error,
    /// A request was rate-limited by a source.
    RateLimited,
}

impl ResearchStatus {
    /// Whether the result contains usable research content.
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Success | Self::PartialSuccess)
    }

    /// Whether a caller may reasonably retry the acquisition.
    pub fn is_retriable(&self) -> bool {
        matches!(
            self,
            Self::PartialSuccess | Self::RateLimited | Self::RetrievalIncomplete
        )
    }
}

/// Stage at which a research acquisition attempt was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AcquisitionStage {
    SearchQuery,
    SearchProvider,
    ArxivApi,
    OpenReviewApi,
    DuckDuckGo,
    HeuristicSeeds,
    PageFetch,
}

/// Outcome of one acquisition attempt. Failed attempts remain in the report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AcquisitionOutcome {
    ResultsFound,
    NoResults,
    Fetched,
    FetchedTruncated,
    Timeout,
    RateLimited,
    ProviderFailed,
    HttpError,
    UnsupportedMedia,
    ReadFailed,
    ExtractionFailed,
    BudgetExceeded,
    DuplicateSuppressed,
}

impl AcquisitionOutcome {
    /// Whether this outcome means evidence acquisition was incomplete.
    pub fn is_incomplete(&self) -> bool {
        matches!(
            self,
            Self::FetchedTruncated
                | Self::Timeout
                | Self::RateLimited
                | Self::ProviderFailed
                | Self::HttpError
                | Self::UnsupportedMedia
                | Self::ReadFailed
                | Self::ExtractionFailed
                | Self::BudgetExceeded
        )
    }
}

/// Append-only diagnostic for one search, page fetch or budget disposition.
///
/// The content SHA-256 is the captured response-body digest for DuckDuckGo
/// HTML and fetched pages. Configured JSON search adapters and heuristic seeds
/// hash their canonical URL-list output, not the original provider response
/// bytes. The digest and byte count are integrity/diagnostic commitments, not
/// source authentication or proof of claim entailment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionReceipt {
    pub attempt_id: String,
    pub query_rank: usize,
    pub source_rank: Option<usize>,
    pub stage: AcquisitionStage,
    pub provider: Option<String>,
    pub query: String,
    pub requested_url: Option<String>,
    pub final_url: Option<String>,
    pub http_status: Option<u16>,
    pub content_type: Option<String>,
    pub captured_bytes: usize,
    pub content_sha256: Option<String>,
    pub outcome: AcquisitionOutcome,
    pub reason_code: Option<String>,
    pub reason: Option<String>,
    pub elapsed_ms: u64,
    pub captured_at_unix_ms: u64,
    pub extractor_version: Option<String>,
}

/// Metadata retained from one successfully parsed source page.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourceExtractionMetadata {
    pub author: Option<String>,
    pub published_date: Option<String>,
    pub site_name: Option<String>,
    /// Extractor classification label; does not authenticate a source.
    pub extracted_content_type: String,
}

/// Disposition for a source-local extraction record. Failed or empty
/// parser attempts remain represented by AcquisitionReceipt outcomes and do
/// not produce a SourceExtractionRecord.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceParseDisposition {
    Extracted,
}

/// Report-local source extraction record. Raw response and parsed normalized
/// text digests are distinct. Neither digest is asserted to be a durable
/// custody reference or publisher-authentication proof.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceExtractionRecord {
    /// Stable within this research report; includes query/source rank and body digest.
    pub source_record_id: String,
    /// Joins this record to the matching PageFetch acquisition receipt.
    pub acquisition_attempt_id: String,
    pub query_rank: usize,
    pub source_rank: usize,
    pub query: String,
    pub requested_url: String,
    pub final_url: Option<String>,
    /// Digest of fetched raw response bytes, as recorded by acquisition.
    pub raw_response_sha256: Option<String>,
    pub raw_response_bytes: usize,
    pub http_content_type: Option<String>,
    /// Exact parser-derived normalized text used by ExtractedClaim byte offsets.
    pub normalized_body_text: String,
    pub normalized_body_text_sha256: String,
    pub extractor_version: Option<String>,
    pub parse_disposition: SourceParseDisposition,
    pub title: String,
    pub summary: String,
    pub metadata: SourceExtractionMetadata,
    pub claim_spans: Vec<ExtractedClaim>,
    pub extraction_quality: f32,
}

/// Detailed research output, including acquisition dispositions and
/// source-local parser output. Legacy result and receipt fields remain intact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebResearchReport {
    pub result: WebResearchResult,
    pub acquisition_receipts: Vec<AcquisitionReceipt>,
    /// Report-local extracted records; never presented as durable artifact refs.
    #[serde(default)]
    pub source_extractions: Vec<SourceExtractionRecord>,
}

/// Failure while checking a report-local source extraction against its exact
/// page-fetch receipt and normalized parser output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceExtractionValidationError {
    NonPageFetchReceipt,
    ReceiptNotFetched,
    ReceiptIdentityMismatch,
    MissingOrMalformedRawResponseDigest,
    SourceRecordIdentityMismatch,
    NormalizedBodyDigestMismatch,
    InvalidClaimSpan,
}

/// A read-only capability proving that a source-local extraction record passed
/// its exact PageFetch receipt, digest, identity, and UTF-8 span checks.
///
/// The fields are private so callers cannot construct this value without running
/// the validator. This capability proves byte integrity and acquisition linkage
/// only; it does not establish durable custody, source identity, entailment,
/// truth, source independence, or decision usability.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedSourceExtraction<'a> {
    record: &'a SourceExtractionRecord,
    receipt: &'a AcquisitionReceipt,
}

impl<'a> ValidatedSourceExtraction<'a> {
    /// The source-local record whose integrity and receipt linkage were checked.
    pub fn record(&self) -> &'a SourceExtractionRecord {
        self.record
    }

    /// The exact acquisition receipt used to validate the record.
    pub fn receipt(&self) -> &'a AcquisitionReceipt {
        self.receipt
    }
}

/// Validate the source-local record before using it as an input to any
/// higher-level evidence projection.
///
/// This checks byte identity and acquisition linkage only. It does not prove
/// publisher authenticity, source independence, semantic entailment, truth,
/// or downstream decision usability.
impl SourceExtractionRecord {
    /// Backwards-compatible validation API. New projection code should prefer
    /// `validated_against_receipt` so the successful check is represented in
    /// the type system and cannot be accidentally omitted downstream.
    pub fn validate_against_receipt(
        &self,
        receipt: &AcquisitionReceipt,
    ) -> Result<(), SourceExtractionValidationError> {
        self.validated_against_receipt(receipt).map(|_| ())
    }

    /// Validate this record and return a read-only capability bound to the
    /// exact source record and PageFetch receipt that were checked.
    ///
    /// Consumers that project source extraction into another evidence model
    /// should accept `ValidatedSourceExtraction`, not an arbitrary record.
    /// This does not establish durable artifact custody or qualify any
    /// semantic claim/source relation.
    pub fn validated_against_receipt<'a>(
        &'a self,
        receipt: &'a AcquisitionReceipt,
    ) -> Result<ValidatedSourceExtraction<'a>, SourceExtractionValidationError> {
        if receipt.stage != AcquisitionStage::PageFetch {
            return Err(SourceExtractionValidationError::NonPageFetchReceipt);
        }
        if receipt.outcome != AcquisitionOutcome::Fetched {
            return Err(SourceExtractionValidationError::ReceiptNotFetched);
        }

        let raw_digest = receipt
            .content_sha256
            .as_deref()
            .filter(|digest| {
                digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
            .ok_or(SourceExtractionValidationError::MissingOrMalformedRawResponseDigest)?;

        if self.acquisition_attempt_id != receipt.attempt_id
            || self.query_rank != receipt.query_rank
            || receipt.source_rank != Some(self.source_rank)
            || self.query != receipt.query
            || receipt.requested_url.as_deref() != Some(self.requested_url.as_str())
            || self.final_url != receipt.final_url
            || self.raw_response_sha256.as_deref() != Some(raw_digest)
            || self.raw_response_bytes != receipt.captured_bytes
            || self.http_content_type != receipt.content_type
            || self.extractor_version != receipt.extractor_version
        {
            return Err(SourceExtractionValidationError::ReceiptIdentityMismatch);
        }

        if self.normalized_body_text_sha256
            != source_extraction_sha256(self.normalized_body_text.as_bytes())
        {
            return Err(SourceExtractionValidationError::NormalizedBodyDigestMismatch);
        }

        let expected_source_record_id = format!(
            "q{}-s{}-{}",
            self.query_rank,
            self.source_rank,
            &self.normalized_body_text_sha256[..16]
        );
        if self.source_record_id != expected_source_record_id {
            return Err(SourceExtractionValidationError::SourceRecordIdentityMismatch);
        }

        for span in &self.claim_spans {
            if span.byte_start >= span.byte_end
                || self
                    .normalized_body_text
                    .get(span.byte_start..span.byte_end)
                    != Some(span.text.as_str())
            {
                return Err(SourceExtractionValidationError::InvalidClaimSpan);
            }
        }

        Ok(ValidatedSourceExtraction {
            record: self,
            receipt,
        })
    }
}

fn source_extraction_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut output, "{byte:02x}");
    }
    output
}

/// Epistemic status of a verified claim
///
/// Ranges from high confidence to known false, with gradations
/// for uncertainty and insufficient evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EpistemicStatus {
    /// Claim is well-supported by multiple reliable sources
    HighConfidence,
    /// Claim is supported but with some caveats
    #[default]
    ModerateConfidence,
    /// Claim has limited supporting evidence
    LowConfidence,
    /// Not enough information to assess the claim
    InsufficientEvidence,
    /// Sources actively contradict the claim
    Contradicted,
    /// Claim is demonstrably false
    False,
}

impl EpistemicStatus {
    /// Numeric confidence score (0.0 - 1.0) for this status level
    pub fn confidence_score(&self) -> f32 {
        match self {
            Self::HighConfidence => 0.95,
            Self::ModerateConfidence => 0.70,
            Self::LowConfidence => 0.40,
            Self::InsufficientEvidence => 0.20,
            Self::Contradicted => 0.10,
            Self::False => 0.0,
        }
    }

    /// Suggested hedge phrase when presenting a claim at this level
    pub fn hedge_phrase(&self) -> &'static str {
        match self {
            Self::HighConfidence => "According to multiple reliable sources,",
            Self::ModerateConfidence => "Evidence suggests that",
            Self::LowConfidence => "Some sources indicate that",
            Self::InsufficientEvidence => "I have limited information, but",
            Self::Contradicted => "Sources disagree, however",
            Self::False => "This appears to be incorrect;",
        }
    }

    /// Whether this status indicates the claim is trustworthy
    pub fn is_trustworthy(&self) -> bool {
        matches!(self, Self::HighConfidence | Self::ModerateConfidence)
    }

    /// Whether this status indicates uncertainty
    pub fn is_uncertain(&self) -> bool {
        matches!(self, Self::LowConfidence | Self::InsufficientEvidence)
    }
}

// ============================================================================
// Core Structs
// ============================================================================

/// A query to perform web research
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WebResearchQuery {
    /// The natural-language query text
    pub query: String,
    /// Preferred source types (empty means all)
    pub preferred_sources: Vec<ResearchSource>,
    /// Maximum number of results to return
    pub max_results: usize,
    /// Minimum relevance score (0.0 - 1.0) for inclusion
    pub min_relevance: f32,
    /// Optional domain restrictions (e.g. "rust-lang.org")
    pub domain_filter: Vec<String>,
}

impl WebResearchQuery {
    /// Create a new query with sensible defaults
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            preferred_sources: Vec::new(),
            max_results: 10,
            min_relevance: 0.3,
            domain_filter: Vec::new(),
        }
    }

    /// Set the maximum number of results
    pub fn with_max_results(mut self, n: usize) -> Self {
        self.max_results = n;
        self
    }

    /// Restrict to specific source types
    pub fn with_sources(mut self, sources: Vec<ResearchSource>) -> Self {
        self.preferred_sources = sources;
        self
    }

    /// Set minimum relevance threshold
    pub fn with_min_relevance(mut self, threshold: f32) -> Self {
        self.min_relevance = threshold.clamp(0.0, 1.0);
        self
    }
}

/// A single research result with source, content, and relevance
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WebResearchResult {
    /// Title of the source page or document
    pub title: String,
    /// URL of the source
    pub url: String,
    /// Extracted content (clean text, not raw HTML)
    pub content: String,
    /// Short summary of the content
    pub summary: String,
    /// Source type classification
    pub source_type: ResearchSource,
    /// Relevance score (0.0 - 1.0) relative to the query
    pub relevance: f32,
    /// Overall confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Epistemic status after verification
    pub epistemic_status: EpistemicStatus,
    /// Status of the research operation
    pub status: ResearchStatus,
    /// Individual verified claims extracted from this result
    pub claims: Vec<VerifiedClaim>,
}

impl WebResearchResult {
    /// Create an empty result with the given status
    pub fn with_status(status: ResearchStatus) -> Self {
        Self {
            status,
            ..Default::default()
        }
    }

    /// Whether this result has usable content
    pub fn has_content(&self) -> bool {
        self.status.is_success() && !self.content.is_empty()
    }

    /// Whether the result is epistemically trustworthy
    pub fn is_trustworthy(&self) -> bool {
        self.epistemic_status.is_trustworthy() && self.confidence > 0.5
    }
}

/// A claim extracted from research, with epistemic verification
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerifiedClaim {
    /// The claim text
    pub text: String,
    /// Epistemic status of this claim
    pub status: EpistemicStatus,
    /// Confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Sources supporting this claim
    pub supporting_sources: Vec<String>,
    /// Sources contradicting this claim
    pub contradicting_sources: Vec<String>,
    /// Suggested hedge phrase for presenting this claim
    pub hedge: String,
}

impl VerifiedClaim {
    /// Create a new unverified claim
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            status: EpistemicStatus::InsufficientEvidence,
            confidence: 0.0,
            supporting_sources: Vec::new(),
            contradicting_sources: Vec::new(),
            hedge: EpistemicStatus::InsufficientEvidence
                .hedge_phrase()
                .to_string(),
        }
    }

    /// Create a verified claim with high confidence
    pub fn verified(text: impl Into<String>, sources: Vec<String>) -> Self {
        Self {
            text: text.into(),
            status: EpistemicStatus::HighConfidence,
            confidence: 0.9,
            supporting_sources: sources,
            contradicting_sources: Vec::new(),
            hedge: EpistemicStatus::HighConfidence.hedge_phrase().to_string(),
        }
    }

    /// Whether this claim is trustworthy
    pub fn is_trustworthy(&self) -> bool {
        self.status.is_trustworthy()
    }
}

/// Configuration for the web research system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebResearchConfig {
    /// Maximum concurrent requests
    pub max_concurrent_requests: usize,
    /// Request timeout in milliseconds
    pub request_timeout_ms: u64,
    /// Maximum content length captured per page (bytes).
    pub max_content_length: usize,
    /// Maximum distinct page sources fetched for one research query.
    #[serde(default = "default_max_sources_per_research")]
    pub max_sources_per_research: usize,
    /// Maximum number of planned search queries executed for one research query.
    #[serde(default = "default_max_search_queries_per_research")]
    pub max_search_queries_per_research: usize,
    /// End-to-end wall-clock budget for search and page acquisition (milliseconds).
    #[serde(default = "default_max_research_duration_ms")]
    pub max_research_duration_ms: u64,
    /// User agent string for HTTP requests
    pub user_agent: String,
    /// Enable epistemic verification of claims
    pub verify_claims: bool,
    /// Minimum confidence threshold for including results
    pub confidence_threshold: f32,
    /// Enable meta-learning (self-improving verification)
    pub meta_learning_enabled: bool,
    /// Source credibility scores (domain -> score)
    pub source_credibility: HashMap<String, f32>,
    /// Optional external search provider (serper|brave|searxng)
    pub search_provider: Option<String>,
    /// API key for the search provider (if required)
    pub search_api_key: Option<String>,
    /// Override endpoint for the search provider
    pub search_endpoint: Option<String>,
    /// Enable arXiv API search
    pub enable_arxiv_api: bool,
    /// arXiv API endpoint
    pub arxiv_endpoint: String,
    /// Enable OpenReview API search
    pub enable_openreview_api: bool,
    /// OpenReview API endpoint
    pub openreview_endpoint: String,
    /// OpenReview access token (optional)
    pub openreview_token: Option<String>,
}

fn default_max_sources_per_research() -> usize {
    20
}

fn default_max_search_queries_per_research() -> usize {
    8
}

fn default_max_research_duration_ms() -> u64 {
    60_000
}

impl Default for WebResearchConfig {
    fn default() -> Self {
        Self {
            max_concurrent_requests: 5,
            request_timeout_ms: 10_000,
            max_content_length: 100_000,
            max_sources_per_research: default_max_sources_per_research(),
            max_search_queries_per_research: default_max_search_queries_per_research(),
            max_research_duration_ms: default_max_research_duration_ms(),
            user_agent: "Symthaea-HLB/0.2 (Epistemic Research Agent)".to_string(),
            verify_claims: true,
            confidence_threshold: 0.3,
            meta_learning_enabled: false,
            source_credibility: HashMap::new(),
            search_provider: Some(
                std::env::var("SYMTHAEA_SEARCH_PROVIDER").unwrap_or_else(|_| "searxng".to_string()),
            ),
            search_api_key: std::env::var("SYMTHAEA_SEARCH_API_KEY").ok(),
            search_endpoint: Some(
                std::env::var("SYMTHAEA_SEARCH_ENDPOINT")
                    .unwrap_or_else(|_| "http://127.0.0.1:8888".to_string()),
            ),
            enable_arxiv_api: env_flag("SYMTHAEA_ARXIV_API_ENABLED", true),
            arxiv_endpoint: std::env::var("SYMTHAEA_ARXIV_API_ENDPOINT")
                .unwrap_or_else(|_| "https://export.arxiv.org/api/query".to_string()),
            enable_openreview_api: env_flag("SYMTHAEA_OPENREVIEW_API_ENABLED", true),
            openreview_endpoint: std::env::var("SYMTHAEA_OPENREVIEW_API_ENDPOINT")
                .unwrap_or_else(|_| "https://api2.openreview.net/notes/search".to_string()),
            openreview_token: std::env::var("SYMTHAEA_OPENREVIEW_TOKEN").ok(),
        }
    }
}

impl WebResearchConfig {
    /// Create a new config with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable meta-learning
    pub fn with_meta_learning(mut self) -> Self {
        self.meta_learning_enabled = true;
        self
    }

    /// Set request timeout
    pub fn with_timeout(mut self, timeout_ms: u64) -> Self {
        self.request_timeout_ms = timeout_ms;
        self
    }

    /// Set confidence threshold
    pub fn with_confidence_threshold(mut self, threshold: f32) -> Self {
        self.confidence_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Configure an external search provider
    pub fn with_search_provider(
        mut self,
        provider: impl Into<String>,
        api_key: Option<String>,
        endpoint: Option<String>,
    ) -> Self {
        self.search_provider = Some(provider.into());
        self.search_api_key = api_key;
        self.search_endpoint = endpoint;
        self
    }
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().map(|v| v.to_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "true" | "yes" | "on") => true,
        Some(v) if matches!(v.as_str(), "0" | "false" | "no" | "off") => false,
        Some(_) => default,
        None => default,
    }
}

/// Result of integrating research into the knowledge graph
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IntegrationResult {
    /// Number of claims successfully integrated
    pub claims_integrated: usize,
    /// Number of new nodes added to the knowledge graph
    pub nodes_added: usize,
    /// Number of new edges added to the knowledge graph
    pub edges_added: usize,
    /// Phi value before integration
    pub phi_before: f64,
    /// Phi value after integration
    pub phi_after: f64,
    /// Consciousness improvement (phi_after - phi_before)
    pub phi_gain: f64,
}

impl IntegrationResult {
    /// Whether the integration improved consciousness (positive phi gain)
    pub fn improved_consciousness(&self) -> bool {
        self.phi_gain > 0.0
    }

    /// Get a summary of the integration
    pub fn summary(&self) -> String {
        format!(
            "Integrated {} claims, {} nodes, {} edges. Phi: {:.3} -> {:.3} (gain: {:.3})",
            self.claims_integrated,
            self.nodes_added,
            self.edges_added,
            self.phi_before,
            self.phi_after,
            self.phi_gain
        )
    }
}

/// Outcome of a verification for meta-learning tracking
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerificationOutcome {
    /// The claim that was verified
    pub claim: String,
    /// Source domain
    pub source_domain: String,
    /// Source type
    pub source_type: ResearchSource,
    /// Whether verification was correct (ground truth)
    pub was_correct: bool,
    /// Predicted confidence at verification time
    pub predicted_confidence: f32,
    /// Topic/domain of the claim
    pub domain: String,
}

impl VerificationOutcome {
    /// Create a new verification outcome
    pub fn new(
        claim: impl Into<String>,
        source_domain: impl Into<String>,
        was_correct: bool,
    ) -> Self {
        Self {
            claim: claim.into(),
            source_domain: source_domain.into(),
            source_type: ResearchSource::Web,
            was_correct,
            predicted_confidence: 0.5,
            domain: String::new(),
        }
    }

    /// Set the topic domain
    pub fn with_domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = domain.into();
        self
    }

    /// Set the source type
    pub fn with_source_type(mut self, source_type: ResearchSource) -> Self {
        self.source_type = source_type;
        self
    }

    /// Set the predicted confidence
    pub fn with_confidence(mut self, confidence: f32) -> Self {
        self.predicted_confidence = confidence.clamp(0.0, 1.0);
        self
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn source_extraction_fixture() -> (SourceExtractionRecord, AcquisitionReceipt) {
        let body = "Rust is safe.";
        let body_sha256 = source_extraction_sha256(body.as_bytes());
        let raw_sha256 = "a".repeat(64);
        let receipt = AcquisitionReceipt {
            attempt_id: "attempt-1".to_owned(),
            query_rank: 0,
            source_rank: Some(0),
            stage: AcquisitionStage::PageFetch,
            provider: Some("test-provider".to_owned()),
            query: "Rust safety".to_owned(),
            requested_url: Some("https://example.test/".to_owned()),
            final_url: Some("https://example.test/article".to_owned()),
            http_status: Some(200),
            content_type: Some("text/html".to_owned()),
            captured_bytes: 7,
            content_sha256: Some(raw_sha256.clone()),
            outcome: AcquisitionOutcome::Fetched,
            reason_code: None,
            reason: None,
            elapsed_ms: 1,
            captured_at_unix_ms: 1_000,
            extractor_version: Some("test-extractor-v1".to_owned()),
        };
        let record = SourceExtractionRecord {
            source_record_id: format!("q0-s0-{}", &body_sha256[..16]),
            acquisition_attempt_id: receipt.attempt_id.clone(),
            query_rank: 0,
            source_rank: 0,
            query: receipt.query.clone(),
            requested_url: receipt.requested_url.clone().unwrap(),
            final_url: receipt.final_url.clone(),
            raw_response_sha256: Some(raw_sha256),
            raw_response_bytes: receipt.captured_bytes,
            http_content_type: receipt.content_type.clone(),
            normalized_body_text: body.to_owned(),
            normalized_body_text_sha256: body_sha256,
            extractor_version: receipt.extractor_version.clone(),
            parse_disposition: SourceParseDisposition::Extracted,
            title: "Example".to_owned(),
            summary: "A test source".to_owned(),
            metadata: SourceExtractionMetadata {
                author: None,
                published_date: None,
                site_name: Some("Example".to_owned()),
                extracted_content_type: "article".to_owned(),
            },
            claim_spans: vec![ExtractedClaim {
                text: body.to_owned(),
                byte_start: 0,
                byte_end: body.len(),
            }],
            extraction_quality: 0.8,
        };
        (record, receipt)
    }

    #[test]
    fn validated_source_extraction_is_bound_to_the_checked_receipt() {
        let (record, receipt) = source_extraction_fixture();
        let validated = record
            .validated_against_receipt(&receipt)
            .expect("matching source record and receipt should validate");

        assert_eq!(validated.record().source_record_id, record.source_record_id);
        assert_eq!(validated.receipt().attempt_id, receipt.attempt_id);
        assert_eq!(validated.receipt().stage, AcquisitionStage::PageFetch);
    }

    #[test]
    fn validated_source_extraction_rejects_a_mismatched_receipt() {
        let (record, mut receipt) = source_extraction_fixture();
        receipt.attempt_id = "different-attempt".to_owned();

        assert_eq!(
            record.validated_against_receipt(&receipt).unwrap_err(),
            SourceExtractionValidationError::ReceiptIdentityMismatch
        );
    }

    #[test]
    fn test_epistemic_status() {
        assert_eq!(EpistemicStatus::HighConfidence.confidence_score(), 0.95);
        assert!(EpistemicStatus::HighConfidence.is_trustworthy());
        assert!(!EpistemicStatus::InsufficientEvidence.is_trustworthy());
        assert!(EpistemicStatus::InsufficientEvidence.is_uncertain());
    }

    #[test]
    fn test_research_query() {
        let query = WebResearchQuery::new("What is Rust?")
            .with_max_results(5)
            .with_min_relevance(0.5);

        assert_eq!(query.max_results, 5);
        assert_eq!(query.min_relevance, 0.5);
    }

    #[test]
    fn test_verified_claim() {
        let claim = VerifiedClaim::verified(
            "Rust is memory safe",
            vec!["https://rust-lang.org".to_string()],
        );

        assert!(claim.is_trustworthy());
        assert_eq!(claim.status, EpistemicStatus::HighConfidence);
    }

    #[test]
    fn test_integration_result() {
        let result = IntegrationResult {
            claims_integrated: 5,
            nodes_added: 6,
            edges_added: 10,
            phi_before: 0.3,
            phi_after: 0.5,
            phi_gain: 0.2,
        };

        assert!(result.improved_consciousness());
        assert!(result.summary().contains("0.200"));
    }
}
