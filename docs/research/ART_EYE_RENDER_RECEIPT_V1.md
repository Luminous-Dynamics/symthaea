# Art Eye Raster Receipt v1

**Status:** additive local integrity contract; not a production execution attestation.
**Integration point:** `crates/bridges/symthaea-art-eye`.

## Why this belongs here

The repository already has the complete local visual path:

`Atelier SceneNode -> symthaea_canvas::render_svg -> symthaea_art_eye::rasterize_svg -> RenderPercept -> Atelier critic`.

This increment does not create another renderer or generator. It adds a serializable receipt around the existing Art Eye rasterization boundary.

## Receipt fields

The receipt binds:
- exact UTF-8 SVG input SHA-256;
- caller-supplied canonical scene digest, generator revision and seed, when available;
- optional caller-supplied renderer-binary and environment digests;
- exact rasterization profile (`FitLongestSide` or `ExactLetterbox`);
- pinned resvg/usvg/tiny-skia compatibility profile;
- output width, height, RGBA8 straight-alpha format, byte length and pixel SHA-256;
- a deterministic receipt self-digest.

The public API is `rasterize_svg_with_receipt(svg, profile, context)`. Persist with `to_json`; restore with `from_json`; verify original input and output pixels with `verify`; rerender locally with `replay`. The Art Eye convenience entry point `see_with_receipt(scene, svg, profile, context)` computes the SceneNode serde_json digest used by perceptual comparison, fills it when absent, and rejects a conflicting caller-supplied digest. This binds the measured scene but does not prove that an externally supplied SVG was rendered from that scene. Prefer `see_scene_with_receipt(scene, consciousness_level, profile, context)` when using the existing Canvas renderer: it produces the SVG from that exact SceneNode before rasterization. Neither entry point attests the executing binary or environment; the upstream render-input manifest remains responsible for generator/conditioning identity.

## Claim ceiling and security boundary

This receipt is **local integrity and same-host replay evidence only**.

It does not establish that caller-supplied scene, binary or environment digests are truthful; prove that arbitrary code read only declared inputs; measure or attest the running binary or OS; prove cross-host or cross-device bitwise determinism; authorize cache reuse or production publication; or replace C2PA or another signed provenance system.

Production reuse must still require separate host-side sandbox/attestation verification and complete dependency closure. The receipt contains no timestamp so identical inputs can produce identical receipts.

## Validation added

Fourteen unit tests cover exact input/profile/output binding, deterministic receipt replay, SVG substitution, pixel tampering, receipt-field tampering, context and upstream input-closure sensitivity, JSON roundtrip, missing external identity, and fail-closed digest/profile validation.

## Next benchmark

Compare direct Art Eye rasterization, receipt wrapping, same-host replay, independently built environments, and intentionally modified SVG/dimensions/generator context/binary/environment digests. Report exact-pixel match, perceptual-feature delta, receipt-validation rate and replay time separately. Do not average integrity failures into perceptual quality.
