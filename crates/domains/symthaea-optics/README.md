# symthaea-optics

Geometric optics and first-order digital-camera imaging-quality models for Symthaea.
Angles are radians; SI optical dimensions are metres.

Pure std, zero dependencies, no symthaea-core link.

## Geometric optics

- Thin-lens/mirror imaging (image distance, magnification).
- Snell's law refraction + total internal reflection (critical angle).
- Diffraction-grating orders.

## Sampled-camera imaging-quality budget

The imaging_quality module computes a first-order, monochromatic, paraxial budget:

- Ideal incoherent circular-pupil diffraction cutoff and MTF.
- Airy first-zero radius.
- Pixel-lattice Nyquist frequency.
- Rectangular pixel-aperture MTF.
- Directional uniform-motion-blur MTF.
- A separable component-product MTF at sensor Nyquist and numerical MTF50 estimate.
- A heuristic sampling-regime classification comparing sensor Nyquist with ideal diffraction cutoff.

Example:

\`\`\`rust
use symthaea_optics::imaging_quality::evaluate_sampling_budget;

let budget = evaluate_sampling_budget(
    550e-9,  // wavelength: 550 nm
    4.0,     // f-number
    3.45e-6, // pixel pitch: 3.45 um
    None,    // None assumes pixel aperture equals pitch (100% fill)
    5e-6,    // projected motion blur: 5 um
).unwrap();

assert!(budget.combined_mtf_at_nyquist >= 0.0);
\`\`\`

The product model assumes monochromatic incoherent imaging, an ideal circular pupil, paraxial f-number, a one-dimensional regular pixel lattice, a rectangular aperture, uniform linear motion projected onto the evaluated frequency direction, and separable linear shift-invariant components.

It excludes aberrations, field-dependent defocus, vignetting, CFA/demosaicing, sharpening, compression, sensor noise and nonlinear ISP. Regime labels are design diagnostics, not claims of measured resolution. Actual digital-camera performance must be characterized with measured SFR; ISO 12233:2024 explicitly distinguishes pixel count from spatial-frequency response and notes that camera MTF is only approximated through SFR for sampled, nonlinear camera pipelines.

\`\`\`bash
cargo test -p symthaea-optics
cargo clippy -p symthaea-optics -- -D warnings
\`\`\`
