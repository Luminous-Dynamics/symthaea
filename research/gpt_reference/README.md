# QCG-GPT-001 — finite operational reconstruction reference v0.1

This exact, standard-library-only reference kernel builds a few discriminating operational examples across classical, real-quantum, complex-quantum and no-signalling box-world models.

## Implemented finite checks

- Classical deterministic binary-input response strategies attain CHSH maximum 2.
- A PR-box distribution is normalized and no-signalling, and attains CHSH = 4.
- The complex-qubit local operator space is dimension 4; its two-qubit Hermitian space is dimension 16 and is locally tomographic (4×4=16).
- The real-qubit local symmetric operator space is dimension 3; the two-rebit global symmetric operator space is dimension 10 while local products span only 9. An explicit global direction G = J ⊗ J is invisible to every product of local real-symmetric effects, but a valid global projector distinguishes two normalized positive real states with exact probabilities 3/4 and 1/4.

## Run

    python -m unittest discover -s tests -v
    python gpt_reference.py

No third-party Python dependency is required.

## Claim ceiling

This is a finite operational counterexample/reference kernel, not a complete GPT reconstruction. It does not prove that nature uses complex Hilbert space or any alternative; it shows exactly which finite operational properties distinguish the declared model classes. Purification, continuous reversibility, interference order, and global tomographic postulates require separately stated composite-theory assumptions and formal proofs.


## Exact Bell-state witness and Tsirelson saturation (v0.2 delta)

The initial reference reported the quantum CHSH value as a floating-point constant. The updated kernel constructs a concrete Bell-state strategy and evaluates it exactly in the field Q(sqrt(2)):

- State: `|Phi+> = (|00> + |11>)/sqrt(2)`.
- Alice: `A0=Z`, `A1=X`.
- Bob: `B0=(Z+X)/sqrt(2)`, `B1=(Z-X)/sqrt(2)`.
- Exact correlators: `E00=E01=E10=+sqrt(2)/2`, `E11=-sqrt(2)/2`.
- Exact CHSH value: `2*sqrt(2)`.

The full outcome probabilities are represented as rational-plus-radical expressions. Tests verify normalization for all four input-setting pairs, no-signalling marginals, and that each observable squares to identity. The Bell strategy therefore attains—not merely cites—the quantum CHSH value.

The same reference records the operator identity
`S^2 = 4 I - [A0,A1] tensor [B0,B1]`.
For Hermitian dichotomic observables acting on separate tensor factors, each commutator has operator norm at most 2, so `||S||^2 <= 8` and `|CHSH| <= 2*sqrt(2)`. The explicit Bell strategy saturates this bound. This is an algebraic finite-dimensional derivation under the stated operator assumptions, not evidence that nature realizes a particular GPT ontology.

The change removes the previous float-only gap: the returned value is derived from an explicit state/effect construction in Q(sqrt(2)). The package now has 14 unit tests; unittest, pytest, compileall and the standalone JSON CLI pass locally.

## Next SOTA qualification gates

This remains a finite reference example, not a general GPT reconstruction tournament. Next comparisons should use exact convex-polytope references for classical and box-world models, independent real/complex matrix calculations and semidefinite bounds for quantum models, plus axiom-ablation tasks that return all surviving theories rather than forcing a unique answer. Quantum SDKs such as Qiskit or PyZX are useful for circuit/process implementation and rewrite performance, but do not replace state-space, composite-system or operational-axiom correctness. No external benchmark superiority is claimed here.
