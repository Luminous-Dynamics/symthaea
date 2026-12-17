# BoolForge uniform-sampler integration contract

Checked 17 December 2026.

Equivalent parameterizations can cause parameter-uniform sampling to differ from function-uniform sampling. Ghosh and Kadelka (2026), arXiv:2606.05196, describe corrected function-uniform samplers for canalizing Boolean functions.

The v0.7 exact four-node pilot enumerates all 16 two-input truth tables at each node exactly once. It is function-uniform over that finite family, but does not generalize to higher indegree or canalizing-depth-conditioned samples.

Upstream pins: BoolForge v1.0.1 commit adae76be218eb8761e02d3c14a1d994764441102; sampler reproduction repository KadelkaLab/boolforge-uniform-samplers v1.1 commit ed88f70936a8ec7277172428d887f896c68b0ea2; Zenodo DOI 10.5281/zenodo.23506680. The sampler repository is a reproduction-script artifact, not an importable package. The BoolForge API random_k_canalizing_function accepts uniform_over_functions. True samples uniformly over Boolean functions matching the constraints; False samples canalized-output parameters without rejection correction and is biased toward more symmetric structures. The v1.1 commit is unsigned; a pinned SHA provides provenance, not a signature.

Four adapter tests are mocked API-contract tests. Actual sampling was not run because BoolForge is not installed in the local runtime. No sampler statistics are claimed. Next steps: reproduce upstream distributional checks, repeat independent seeds, factor topology separately, and only then connect the ensembles to held-out tasks and control-cost benchmarks.
