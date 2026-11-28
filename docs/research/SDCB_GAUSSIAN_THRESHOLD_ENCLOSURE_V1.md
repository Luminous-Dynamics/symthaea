# SDCB Gaussian threshold-probability enclosure v1

**Status:** dependency-free fixed-point Rust reference authored; not compiled, executed or CI-qualified. Synthetic Gaussian-noise and calibration-offset fixtures only. The analytic means originate from the #14003 model and are not empirical sensor measurements.

## Purpose and dependency boundary

This is the numerical bridge requested by #14311. It consumes the two sensor-inlet step-response means already specified by #14003 and encloses the Gaussian threshold-event probabilities. It does not add a physical response model, a minimax solver, a sequential-test theorem, a planner or an evidence authority.

The source is stacked on the exact #14003 response-reference head:
- PR #14003 head: 32ed97333ce383ab4c604ee558bb642341872f3e
- Response source blob: f43f284b57c8573b501291b92343d83b4b05e57b
- The existing response API is imported with a path module; the response equations are not copied.

## Frozen analytic response fixture

| Quantity | Value |
|---|---:|
| World A response mean at t=0.5 | 0.864664716763387308106000505028 |
| World B response mean at t=0.5 | 0.117503097415404597135107856771 |
| Response gap | 0.747161619347982710970892648257 |
| Midpoint threshold | 0.4910839070893959526205541808995 |
| Synthetic Gaussian sigma | 0.5 |
| Shared offset contract | one fixed b per complete episode, |b| <= B |

The means are analytic known-answer values under the declared pole assignments. They are not a calibrated device, reference-collocation result or metrological traceability claim. Sigma is a declared dimensionless synthetic fixture, not an inferred physical noise level.

## Statistical contract

For a threshold event X=1[Y>threshold],

p_w(b,sigma) = Phi((m_w+b-c)/sigma).

The persistent offset b is held fixed throughout an episode. Conditional on that fixed b and fixed sigma, the threshold observations in this M0 channel are Bernoulli with one fixed probability. The implementation does not redraw b per observation and does not replace the persistent offset with an iid marginal mixture.

For a symmetric nuisance set |b|<=B, the one-sided least-favourable endpoints are

p0* = Phi((m0+B-c)/sigma),
p1* = Phi((m1-B-c)/sigma).

For the midpoint threshold, the probability families touch at

B* = (m1-m0)/2 = 0.3735808096739913554854463241285.

Below this boundary the coarse binary channel is provably ordered; at or above it, the robust worst-case endpoints no longer certify separation. This conclusion is about this threshold event only. It is not a claim that the full continuous Gaussian observation distributions become identical.

## Numerical method and enclosure argument

The Rust reference uses signed 18-decimal fixed-point intervals backed by checked i128 integer arithmetic. Every addition, subtraction, multiplication, division, square root and reciprocal widens outwards. It does not call libm, exp, erf, a platform normal-CDF implementation or an external crate.

The normalizing constants are enclosed as follows:
1. pi is enclosed using Machin's identity, pi=16 atan(1/5)-4 atan(1/239), with alternating rational series and a one-fixed-point-unit remainder bound.
2. sqrt(1/2) and sqrt(pi) are enclosed by integer square roots of scaled integer endpoints.
3. The reciprocal square roots are enclosed by directed integer division.

For 0<=x<=1.698, the implementation uses

erf(x) = 2/sqrt(pi) * sum[n=0..infinity] (-1)^n x^(2n+1)/(n!(2n+1)).

The terms decrease over the declared domain. The partial sum through n=31 is a lower bound and the partial sum through n=32 is an upper bound. Terms are updated by the ratio x^2(2n+1)/((n+1)(2n+3)) to avoid explicitly forming large powers and factorials. Each term and accumulation is rounded outwards. Since Phi is monotone, evaluating the lower and upper standardized-mean endpoints encloses the whole probability interval.

The certified implementation domain is |z|<=2.4, where z=(m+b-c)/sigma. Since x=|z|/sqrt(2)<=1.698, the alternating terms decrease throughout the supported interval. Inputs outside this domain, nonpositive sigma, negative/non-point offset radii, arithmetic overflow or invalid intervals fail closed. Tail-specialized enclosures and broad physical parameter families remain follow-on work.

## Frozen synthetic operating points

The reference probabilities below were independently computed at high precision and are used as enclosure known answers.

| B | Worst null probability p0* | Worst alternative probability p1* | Result |
|---:|---:|---:|---|
| 0 | 0.227483004316177227870175804514 | 0.772516995683822772129824195486 | separated |
| 0.1 | 0.292133850874122700109433481399 | 0.707866149125877299890566518601 | separated |
| 0.373580809673991355 | 0.5 | 0.5 | overlap / unresolved |
| 0.4 | 0.521069659569831275213504087845 | 0.478930340430168724786495912155 | overlap / unresolved |

At B=0.1, the certified worst-case probability gap is approximately 0.4157322982517546. At B=0.4, the worst-case ordering reverses. No sample-size or statistical-power claim is made by these probability-only fixtures.

## Required next integrations

- Feed only these certified endpoints to #14225 / #14218, retaining their exact finite-family and TV-ball authorities.
- Connect to #14310 only after its Bernoulli channel contract is replaced by these probability enclosures; preserve the distinction between conditional iid sampling at fixed b and a changing/adaptive b trajectory.
- Extend the domain with tail-safe interval methods and a declared sigma interval.
- Reuse #13904 / #14230 for device drift, reference uncertainty, history-adaptive offsets and correlated trajectories. Do not make a rectangular independent-noise approximation.
- Compare continuous Gaussian likelihood, multiple frozen thresholds and multi-bin channels under identical reference and sampling budgets.
- Keep the full continuous observation as the primary comparator; the threshold channel is a lossy adapter, not a sufficient statistic by assumption.

## Validation ledger

- Source artifacts authored, committed and fetched back from GitHub: completed.
- Independent high-precision probability references: authoring-runtime check completed.
- Rust compilation and tests: pending; Rust is not available in the authoring environment.
- Hosted CI, strict Clippy and PR governance: pending.
- Physical calibration, traceability and held-out device/site/season transfer: not established.
- SOTA/industry superiority: not established.
