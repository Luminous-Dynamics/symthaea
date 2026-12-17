# Optional BoolForge sampler audit

This adapter calls the pinned upstream BoolForge API; it does not vendor or reimplement the sampler. It compares function-uniform sampling with the uncorrected parameterization-sampling control. The latter samples canalized-output parameters without rejection correction and is biased toward more symmetric canalizing structures.

Pinned BoolForge release: v1.0.1, commit adae76be218eb8761e02d3c14a1d994764441102. Uniform sampler reproduction artifact: v1.1, commit ed88f70936a8ec7277172428d887f896c68b0ea2, Zenodo DOI 10.5281/zenodo.23506680. The v1.1 repository contains reproduction scripts, not a separate Python package.

Install the pinned requirements, then run boolforge_sampler_audit.py with the desired n, k, seed and sample count. The adapter checks the installed package version and fails closed. Monte Carlo diagnostics do not prove uniformity; repeat independent seeds and preregister distributional checks before using samples as scientific null ensembles.
