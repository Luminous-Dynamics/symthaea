# Branch-unlock robust lookahead reference v0.1

This standalone Rust crate is a fixture-only benchmark baseline. It is not the production Symthaea research policy, a general scheduler, Bayesian oracle, evaluator, or scientific-discovery result.

It consumes only the public candidate bundle, public ResearchState/evidence/source bytes, and episode manifest in the branch-unlock-v1 fixture directory.

## Objective

Select a contingent plan that minimizes worst-case terminal decision loss over the public surviving-hypothesis set. Ties are resolved by component-wise Pareto resource dominance. If equally good plans have incomparable resource vectors and no conversion has been declared, the policy abstains rather than inventing scalar trade-off weights.

No prior distribution is invented. No likelihood is assumed where the offer does not supply one. The robust objective is not labelled EIG or EVSI.

The fixture demonstrates the key distinction:
- probe_nuisance has four equiprobable outcomes and two bits of conditional outcome entropy.
- Its outcome distribution and surviving hypothesis support are identical under every hypothesis, so mutual information about the hypothesis is exactly zero.
- probe_branch separates the support set and unlocks a branch-specific follow-up.
- The two-step contingent path reaches zero worst-case terminal decision loss within the declared compute and experiment budgets.

The reference should therefore choose probe_branch and its conditional follow-ups, not the high-entropy nuisance measurement. A modified loss table that makes the terminal decision independent of the hypothesis should cause the policy to stop without probing.

## Integrity and cost

Before evaluation, the crate checks exact candidate-bundle digest and byte length, public ResearchState/evidence/source digests, episode identity, every action payload digest, upstream allowlist, state-specific action permissions, outcome support coverage, probability normalization, and loss-table completeness.

One selected offer consumes one tool call. Offer costs consume the declared compute and experiment dimensions. Wall-clock limits are enforced by the outer process; delay_steps is not silently converted into seconds.

The output binds the input digests, selected contingent plan, root alternatives, terminal loss, and per-outcome resource-path receipts.

## Run

From the repository root:

    cargo fmt --manifest-path research/branch-unlock-robust-lookahead/Cargo.toml -- --check
    cargo test --manifest-path research/branch-unlock-robust-lookahead/Cargo.toml --locked --all-targets
    cargo run --manifest-path research/branch-unlock-robust-lookahead/Cargo.toml --locked
    cargo clippy --manifest-path research/branch-unlock-robust-lookahead/Cargo.toml --locked --all-targets -- -D warnings

## Limits

This reference solves only the small public synthetic fixture. It does not establish a production candidate policy, adaptive general-science competence, calibrated probabilities, causal validity, novelty, a sealed evaluator, independent custody, physical validity, or benchmark superiority. The production callable remains owned by issue #11171 and must be compared with StateGuard B0, #11060 finite policies, EIG/EVSI/robust baselines only where their assumptions hold, and evaluator-only sequential oracles under matched budgets.
