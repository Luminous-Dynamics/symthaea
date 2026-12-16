# symthaea-optics

Geometric optics and first-order sampled-camera imaging-quality and rolling-shutter timing models for Symthaea.
Angles are radians; optical dimensions are SI metres; image coordinates are pixels; timestamps are seconds.

Pure std, zero dependencies, no symthaea-core link.

## Geometric optics

- Thin-lens/mirror imaging (image distance, magnification).
- Snell's law refraction + total internal reflection (critical angle).
- Diffraction-grating orders.

## Sampled-camera imaging-quality budget

The `imaging_quality` module computes an idealized monochromatic, paraxial, incoherent one-dimensional budget:

- Ideal incoherent circular-pupil diffraction cutoff and MTF.
- Airy first-zero radius.
- Pixel-lattice Nyquist frequency and rectangular pixel-aperture MTF.
- Directional uniform-motion-blur MTF.
- A separable component-product MTF at sensor Nyquist and numerical MTF50 estimate.
- A heuristic sampling-regime classification comparing sensor Nyquist with ideal diffraction cutoff.

Example:

```rust
use symthaea_optics::imaging_quality::evaluate_sampling_budget;

let budget = evaluate_sampling_budget(
    550e-9,  // wavelength: 550 nm
    4.0,     // f-number
    3.45e-6, // pixel pitch: 3.45 um
    None,    // None assumes pixel aperture equals pitch (100% fill)
    5e-6,    // projected motion blur: 5 um
).unwrap();

assert!(budget.combined_mtf_at_nyquist >= 0.0);
```

The optical product model assumes monochromatic incoherent imaging, an ideal circular pupil, paraxial f-number, a one-dimensional regular pixel lattice, a rectangular aperture, uniform linear motion projected onto the evaluated frequency direction, and separable linear shift-invariant components. It excludes aberrations, field-dependent defocus, vignetting, CFA/demosaicing, sharpening, compression, sensor noise and nonlinear ISP. It is a design budget, not measured camera SFR or ISO 12233 conformity.

## Rolling-shutter timing and covariance

The `rolling_shutter` module provides:

- Row exposure-midpoint timestamps for top-to-bottom and bottom-to-top readout.
- Constant image-plane-velocity projection with an implicit row/time solution.
- Motion correction from row time to a declared common reference time.
- Independent row-time uncertainty combination from clock, line-period and exposure terms.
- First-order location covariance addition, `Sigma_time = sigma_t^2 * v * v^T`.

The current model assumes a uniform line period and constant image-plane velocity. It does not model acceleration, rotation, depth-dependent motion, nonuniform line clocks, blanking intervals, staggered exposures or full rolling-shutter bundle adjustment. Correlated timing and calibration uncertainties require a joint covariance model.

## Verification

Actual camera performance requires measured spatial-frequency response under ISO 12233:2024 and physical timing validation with an independent timebase.

```bash
cargo fmt -p symthaea-optics -- --check
cargo test -p symthaea-optics
cargo clippy -p symthaea-optics -- -D warnings
```
