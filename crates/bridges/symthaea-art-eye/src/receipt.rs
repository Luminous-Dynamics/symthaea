// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Local integrity and replay receipts for the existing symthaea-art-eye rasterizer.
//!
//! These receipts bind exact SVG bytes, a declared rasterization profile, caller-supplied
//! scene/generator context, the pinned renderer-stack profile, and the resulting RGBA8 bytes.
//! They support local integrity checks and same-host replay diagnostics.
//!
//! Trust boundary: this module does not attest the executing binary or OS, sandbox arbitrary
//! renderer code, prove that caller-supplied context fields are truthful, or authorize cache
//! reuse. Production reuse still requires independently verified host attestation and complete
//! render-input closure.

use crate::{ArtEyeError, Raster, rasterize_svg, rasterize_svg_exact};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

/// Stable receipt schema identifier.
pub const RASTER_RECEIPT_SCHEMA_V1: &str = "symthaea.art-eye.raster-receipt.v1";
/// Renderer stack resolved by the repository Cargo.lock at this source revision.
pub const RASTERIZER_ID: &str = "resvg/usvg/tiny-skia";
pub const RASTERIZER_PROFILE: &str =
    "resvg-0.45.1/usvg-0.45.1/tiny-skia-0.11.4/default-options-v1";
/// Pixel byte contract emitted by symthaea-art-eye::Raster.
pub const PIXEL_FORMAT: &str = "rgba8-straight-alpha";
/// Explicit claim ceiling for this receipt type.
pub const RECEIPT_TRUST_SCOPE: &str = "local-integrity-only-no-sandbox-attestation";

/// Existing rasterization entrypoint profiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RasterizationProfile {
    /// Preserve aspect ratio and scale the longest SVG side to max_dim pixels.
    FitLongestSide { max_dim: u32 },
    /// Scale to fit, center, and use the existing black letterbox behavior.
    ExactLetterbox { width: u32, height: u32 },
}

impl RasterizationProfile {
    fn validate(&self) -> Result<(), RasterReceiptError> {
        match self {
            Self::FitLongestSide { max_dim: 0 } => {
                Err(RasterReceiptError::InvalidProfile("max_dim must be nonzero"))
            }
            Self::ExactLetterbox { width: 0, .. }
            | Self::ExactLetterbox { height: 0, .. } => {
                Err(RasterReceiptError::InvalidProfile(
                    "exact width and height must be nonzero",
                ))
            }
            _ => Ok(()),
        }
    }
}

/// Caller-declared identities that are bound into a receipt but not independently measured
/// by this library. Presence does not imply attestation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterReceiptContext {
    /// Digest of the source SceneNode or other canonical scene representation.
    pub scene_sha256: Option<String>,
    /// Digest of the canonical upstream render-input closure (prompt, conditioning,
    /// model/checkpoint, assets, camera, colour pipeline, and other render inputs).
    pub render_input_manifest_sha256: Option<String>,
    /// Source revision or generator build identity.
    pub generator_revision: Option<String>,
    /// Deterministic generation seed, when available.
    pub generator_seed: Option<u64>,
    /// Caller-supplied renderer executable or build digest.
    pub renderer_binary_sha256: Option<String>,
    /// Caller-supplied environment closure digest, such as Nix or OCI manifest.
    pub environment_sha256: Option<String>,
}

impl RasterReceiptContext {
    fn validate(&self) -> Result<(), RasterReceiptError> {
        for (field, value) in [
            ("scene_sha256", self.scene_sha256.as_deref()),
            ("render_input_manifest_sha256", self.render_input_manifest_sha256.as_deref()),
            ("renderer_binary_sha256", self.renderer_binary_sha256.as_deref()),
            ("environment_sha256", self.environment_sha256.as_deref()),
        ] {
            if let Some(value) = value {
                if !is_sha256(value) {
                    return Err(RasterReceiptError::InvalidContextDigest(field));
                }
            }
        }
        if self
            .generator_revision
            .as_deref()
            .is_some_and(|revision| revision.trim().is_empty())
        {
            return Err(RasterReceiptError::InvalidContextValue(
                "generator_revision must not be empty",
            ));
        }
        Ok(())
    }

    /// Whether all optional caller identity fields required by a complete local recipe exist.
    /// This is descriptive only and does not confer trust.
    pub fn identity_fields_complete(&self) -> bool {
        self.scene_sha256.is_some()
            && self.render_input_manifest_sha256.is_some()
            && self.generator_revision.is_some()
            && self.renderer_binary_sha256.is_some()
            && self.environment_sha256.is_some()
    }
}

/// SHA-256 of the SceneNode's serde_json byte representation for this schema/build.
/// This binds the scene used by Art Eye's perceptual feature extractor; it does not
/// prove that a caller-supplied SVG was rendered from that scene.
pub fn scene_sha256(scene: &symthaea_canvas::SceneNode) -> Result<String, RasterReceiptError> {
    let serialized = serde_json::to_vec(scene)
        .map_err(|error| RasterReceiptError::Serialization(error.to_string()))?;
    Ok(sha256_hex(&serialized))
}

/// Versioned, serializable receipt for one rasterized SVG artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterReceiptV1 {
    pub schema: String,
    pub rasterizer_id: String,
    pub rasterizer_profile: String,
    pub art_eye_package_version: String,
    pub input_svg_sha256: String,
    pub profile: RasterizationProfile,
    pub context: RasterReceiptContext,
    pub width: u32,
    pub height: u32,
    pub pixel_format: String,
    pub output_rgba_sha256: String,
    pub output_rgba_byte_length: usize,
    pub trust_scope: String,
    /// SHA-256 over the canonical JSON encoding of all preceding fields.
    pub receipt_sha256: String,
}

#[derive(Serialize)]
struct ReceiptDigestPayload<'a> {
    schema: &'a str,
    rasterizer_id: &'a str,
    rasterizer_profile: &'a str,
    art_eye_package_version: &'a str,
    input_svg_sha256: &'a str,
    profile: &'a RasterizationProfile,
    context: &'a RasterReceiptContext,
    width: u32,
    height: u32,
    pixel_format: &'a str,
    output_rgba_sha256: &'a str,
    output_rgba_byte_length: usize,
    trust_scope: &'a str,
}

impl RasterReceiptV1 {
    fn digest_payload(&self) -> ReceiptDigestPayload<'_> {
        ReceiptDigestPayload {
            schema: &self.schema,
            rasterizer_id: &self.rasterizer_id,
            rasterizer_profile: &self.rasterizer_profile,
            art_eye_package_version: &self.art_eye_package_version,
            input_svg_sha256: &self.input_svg_sha256,
            profile: &self.profile,
            context: &self.context,
            width: self.width,
            height: self.height,
            pixel_format: &self.pixel_format,
            output_rgba_sha256: &self.output_rgba_sha256,
            output_rgba_byte_length: self.output_rgba_byte_length,
            trust_scope: &self.trust_scope,
        }
    }

    fn calculate_receipt_digest(&self) -> Result<String, RasterReceiptError> {
        let canonical = serde_json::to_vec(&self.digest_payload())
            .map_err(|error| RasterReceiptError::Serialization(error.to_string()))?;
        Ok(sha256_hex(&canonical))
    }

    /// Validate structure and the receipt self-digest.
    pub fn validate(&self) -> Result<(), RasterReceiptError> {
        if self.schema != RASTER_RECEIPT_SCHEMA_V1 {
            return Err(RasterReceiptError::UnsupportedSchema);
        }
        if self.rasterizer_id != RASTERIZER_ID
            || self.rasterizer_profile != RASTERIZER_PROFILE
            || self.art_eye_package_version != env!("CARGO_PKG_VERSION")
            || self.pixel_format != PIXEL_FORMAT
            || self.trust_scope != RECEIPT_TRUST_SCOPE
        {
            return Err(RasterReceiptError::RendererIdentityMismatch);
        }
        if !is_sha256(&self.input_svg_sha256) || !is_sha256(&self.output_rgba_sha256) {
            return Err(RasterReceiptError::InvalidReceiptDigest);
        }
        self.profile.validate()?;
        self.context.validate()?;
        let expected_length = checked_rgba_byte_length(self.width, self.height)?;
        if self.output_rgba_byte_length != expected_length {
            return Err(RasterReceiptError::PixelLengthMismatch);
        }
        if !is_sha256(&self.receipt_sha256)
            || self.receipt_sha256 != self.calculate_receipt_digest()?
        {
            return Err(RasterReceiptError::ReceiptDigestMismatch);
        }
        Ok(())
    }

    /// Verify that this receipt refers to these exact SVG bytes and raster pixels.
    /// This does not rerender or attest the process that made them.
    pub fn verify(&self, svg: &str, raster: &Raster) -> Result<(), RasterReceiptError> {
        self.validate()?;
        if self.input_svg_sha256 != sha256_hex(svg.as_bytes()) {
            return Err(RasterReceiptError::InputSvgMismatch);
        }
        if (self.width, self.height) != (raster.width, raster.height) {
            return Err(RasterReceiptError::RasterDimensionsMismatch);
        }
        if raster.rgba.len() != self.output_rgba_byte_length {
            return Err(RasterReceiptError::PixelLengthMismatch);
        }
        if self.output_rgba_sha256 != sha256_hex(&raster.rgba) {
            return Err(RasterReceiptError::OutputPixelMismatch);
        }
        Ok(())
    }

    /// Rerender using the same profile and caller context, then compare complete receipts.
    /// This is a same-host replay check, not proof of cross-host determinism or hermeticity.
    pub fn replay(&self, svg: &str) -> Result<Raster, RasterReceiptError> {
        let (raster, replayed) =
            rasterize_svg_with_receipt(svg, self.profile.clone(), self.context.clone())?;
        if &replayed != self {
            return Err(RasterReceiptError::ReplayMismatch);
        }
        Ok(raster)
    }

    /// Serialize a validated receipt for an evidence package.
    pub fn to_json(&self) -> Result<String, RasterReceiptError> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|error| RasterReceiptError::Serialization(error.to_string()))
    }

    /// Parse and validate a persisted receipt.
    pub fn from_json(json: &str) -> Result<Self, RasterReceiptError> {
        let receipt: Self = serde_json::from_str(json)
            .map_err(|error| RasterReceiptError::Serialization(error.to_string()))?;
        receipt.validate()?;
        Ok(receipt)
    }
}

/// Receipt construction errors. Rasterizer failures retain the original ArtEyeError text
/// without widening the existing ArtEyeError API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RasterReceiptError {
    Rasterization(String),
    InvalidProfile(&'static str),
    InvalidContextDigest(&'static str),
    InvalidContextValue(&'static str),
    SceneDigestMismatch,
    UnsupportedSchema,
    RendererIdentityMismatch,
    InvalidReceiptDigest,
    ReceiptDigestMismatch,
    InputSvgMismatch,
    RasterDimensionsMismatch,
    PixelLengthMismatch,
    OutputPixelMismatch,
    ReplayMismatch,
    Serialization(String),
}

impl fmt::Display for RasterReceiptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rasterization(message) => write!(f, "rasterization failed: {message}"),
            Self::InvalidProfile(message) => write!(f, "invalid rasterization profile: {message}"),
            Self::InvalidContextDigest(field) => write!(f, "invalid context digest: {field}"),
            Self::InvalidContextValue(field) => write!(f, "invalid context value: {field}"),
            Self::SceneDigestMismatch => write!(f, "declared scene digest does not match the perceived SceneNode"),
            Self::UnsupportedSchema => write!(f, "unsupported raster receipt schema"),
            Self::RendererIdentityMismatch => write!(f, "renderer identity mismatch"),
            Self::InvalidReceiptDigest => write!(f, "invalid receipt digest field"),
            Self::ReceiptDigestMismatch => write!(f, "receipt self-digest mismatch"),
            Self::InputSvgMismatch => write!(f, "input SVG digest mismatch"),
            Self::RasterDimensionsMismatch => write!(f, "raster dimensions mismatch"),
            Self::PixelLengthMismatch => write!(f, "RGBA byte length mismatch"),
            Self::OutputPixelMismatch => write!(f, "output RGBA digest mismatch"),
            Self::ReplayMismatch => write!(f, "same-host replay differs from receipt"),
            Self::Serialization(message) => write!(f, "receipt serialization failed: {message}"),
        }
    }
}

impl std::error::Error for RasterReceiptError {}

/// Rasterize through an existing Art Eye entrypoint and emit a local integrity/replay receipt.
pub fn rasterize_svg_with_receipt(
    svg: &str,
    profile: RasterizationProfile,
    context: RasterReceiptContext,
) -> Result<(Raster, RasterReceiptV1), RasterReceiptError> {
    profile.validate()?;
    context.validate()?;

    let raster = match profile {
        RasterizationProfile::FitLongestSide { max_dim } => rasterize_svg(svg, max_dim),
        RasterizationProfile::ExactLetterbox { width, height } => {
            rasterize_svg_exact(svg, width, height)
        }
    }
    .map_err(|error: ArtEyeError| RasterReceiptError::Rasterization(error.to_string()))?;

    let mut receipt = RasterReceiptV1 {
        schema: RASTER_RECEIPT_SCHEMA_V1.to_owned(),
        rasterizer_id: RASTERIZER_ID.to_owned(),
        rasterizer_profile: RASTERIZER_PROFILE.to_owned(),
        art_eye_package_version: env!("CARGO_PKG_VERSION").to_owned(),
        input_svg_sha256: sha256_hex(svg.as_bytes()),
        profile,
        context,
        width: raster.width,
        height: raster.height,
        pixel_format: PIXEL_FORMAT.to_owned(),
        output_rgba_sha256: sha256_hex(&raster.rgba),
        output_rgba_byte_length: raster.rgba.len(),
        trust_scope: RECEIPT_TRUST_SCOPE.to_owned(),
        receipt_sha256: String::new(),
    };
    receipt.receipt_sha256 = receipt.calculate_receipt_digest()?;
    receipt.verify(svg, &raster)?;
    Ok((raster, receipt))
}

fn checked_rgba_byte_length(width: u32, height: u32) -> Result<usize, RasterReceiptError> {
    if width == 0 || height == 0 {
        return Err(RasterReceiptError::RasterDimensionsMismatch);
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(RasterReceiptError::PixelLengthMismatch)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(64);
    for byte in digest {
        use fmt::Write as _;
        let _ = write!(&mut output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
        <rect width="32" height="32" fill="#ff0000"/>
    </svg>"##;
    const BLUE_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
        <rect width="32" height="32" fill="#0000ff"/>
    </svg>"##;

    fn context() -> RasterReceiptContext {
        RasterReceiptContext {
            scene_sha256: Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into()),
            render_input_manifest_sha256: Some("dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".into()),
            generator_revision: Some("atelier-test-revision".into()),
            generator_seed: Some(42),
            renderer_binary_sha256: Some(
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
            ),
            environment_sha256: Some(
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".into(),
            ),
        }
    }

    #[test]
    fn receipt_binds_exact_svg_profile_and_rgba() {
        let profile = RasterizationProfile::ExactLetterbox { width: 64, height: 64 };
        let (raster, receipt) =
            rasterize_svg_with_receipt(RED_SVG, profile, context()).expect("receipt");
        receipt.verify(RED_SVG, &raster).expect("verification");
        assert_eq!((receipt.width, receipt.height), (64, 64));
        assert_eq!(receipt.output_rgba_byte_length, 64 * 64 * 4);
        assert_eq!(receipt.trust_scope, RECEIPT_TRUST_SCOPE);
    }

    #[test]
    fn identical_input_replays_to_identical_receipt() {
        let profile = RasterizationProfile::FitLongestSide { max_dim: 96 };
        let first = rasterize_svg_with_receipt(RED_SVG, profile.clone(), context()).unwrap();
        let second = rasterize_svg_with_receipt(RED_SVG, profile, context()).unwrap();
        assert_eq!(first.0.rgba, second.0.rgba);
        assert_eq!(first.1, second.1);
        first.1.replay(RED_SVG).expect("same-host replay");
    }

    #[test]
    fn different_svg_changes_input_and_receipt_digest() {
        let profile = RasterizationProfile::FitLongestSide { max_dim: 96 };
        let red = rasterize_svg_with_receipt(RED_SVG, profile.clone(), context()).unwrap();
        let blue = rasterize_svg_with_receipt(BLUE_SVG, profile, context()).unwrap();
        assert_ne!(red.1.input_svg_sha256, blue.1.input_svg_sha256);
        assert_ne!(red.1.receipt_sha256, blue.1.receipt_sha256);
        assert_ne!(red.1.output_rgba_sha256, blue.1.output_rgba_sha256);
    }

    #[test]
    fn svg_substitution_is_rejected() {
        let (raster, receipt) = rasterize_svg_with_receipt(
            RED_SVG,
            RasterizationProfile::FitLongestSide { max_dim: 64 },
            context(),
        )
        .unwrap();
        assert_eq!(
            receipt.verify(BLUE_SVG, &raster),
            Err(RasterReceiptError::InputSvgMismatch)
        );
    }

    #[test]
    fn output_pixel_tampering_is_rejected() {
        let (mut raster, receipt) = rasterize_svg_with_receipt(
            RED_SVG,
            RasterizationProfile::FitLongestSide { max_dim: 64 },
            context(),
        )
        .unwrap();
        raster.rgba[0] ^= 0xff;
        assert_eq!(
            receipt.verify(RED_SVG, &raster),
            Err(RasterReceiptError::OutputPixelMismatch)
        );
    }

    #[test]
    fn receipt_field_tampering_is_rejected() {
        let (_, mut receipt) = rasterize_svg_with_receipt(
            RED_SVG,
            RasterizationProfile::FitLongestSide { max_dim: 64 },
            context(),
        )
        .unwrap();
        receipt.context.generator_seed = Some(43);
        assert_eq!(
            receipt.validate(),
            Err(RasterReceiptError::ReceiptDigestMismatch)
        );
    }

    #[test]
    fn context_changes_receipt_even_when_svg_is_unchanged() {
        let profile = RasterizationProfile::FitLongestSide { max_dim: 64 };
        let first = rasterize_svg_with_receipt(RED_SVG, profile.clone(), context()).unwrap();
        let mut second_context = context();
        second_context.generator_seed = Some(43);
        let second = rasterize_svg_with_receipt(RED_SVG, profile, second_context).unwrap();
        assert_eq!(first.0.rgba, second.0.rgba);
        assert_ne!(first.1.receipt_sha256, second.1.receipt_sha256);
    }

    #[test]
    fn upstream_render_input_closure_changes_receipt_identity() {
        let profile = RasterizationProfile::FitLongestSide { max_dim: 64 };
        let first = rasterize_svg_with_receipt(RED_SVG, profile.clone(), context()).unwrap();
        let mut changed_context = context();
        changed_context.render_input_manifest_sha256 =
            Some("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into());
        let second = rasterize_svg_with_receipt(RED_SVG, profile, changed_context).unwrap();
        assert_eq!(first.0.rgba, second.0.rgba);
        assert_ne!(first.1.receipt_sha256, second.1.receipt_sha256);
    }

    #[test]
    fn receipt_json_roundtrip_is_stable() {
        let (_, receipt) = rasterize_svg_with_receipt(
            RED_SVG,
            RasterizationProfile::FitLongestSide { max_dim: 64 },
            context(),
        )
        .unwrap();
        let json = receipt.to_json().unwrap();
        let restored = RasterReceiptV1::from_json(&json).unwrap();
        assert_eq!(receipt, restored);
        assert!(json.contains(RASTER_RECEIPT_SCHEMA_V1));
    }

    #[test]
    fn missing_external_identity_is_not_fabricated() {
        let (_, receipt) = rasterize_svg_with_receipt(
            RED_SVG,
            RasterizationProfile::FitLongestSide { max_dim: 64 },
            RasterReceiptContext::default(),
        )
        .unwrap();
        assert!(!receipt.context.identity_fields_complete());
        assert_eq!(receipt.trust_scope, RECEIPT_TRUST_SCOPE);
    }

    #[test]
    fn invalid_profile_and_context_fail_closed() {
        assert!(matches!(
            rasterize_svg_with_receipt(
                RED_SVG,
                RasterizationProfile::FitLongestSide { max_dim: 0 },
                context(),
            ),
            Err(RasterReceiptError::InvalidProfile(_))
        ));
        let mut invalid_context = context();
        invalid_context.scene_sha256 = Some("not-a-digest".into());
        assert!(matches!(
            rasterize_svg_with_receipt(
                RED_SVG,
                RasterizationProfile::FitLongestSide { max_dim: 64 },
                invalid_context,
            ),
            Err(RasterReceiptError::InvalidContextDigest(_))
        ));
    }
}
