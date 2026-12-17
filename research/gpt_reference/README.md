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
