"""Optional adapter around pinned upstream BoolForge samplers."""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
from typing import Any
import numpy as np

BOOLFORGE_VERSION = "1.0.1"
BOOLFORGE_COMMIT = "adae76be218eb8761e02d3c14a1d994764441102"
SAMPLER_REPO = "https://github.com/KadelkaLab/boolforge-uniform-samplers"
SAMPLER_TAG = "v1.1"
SAMPLER_COMMIT = "ed88f70936a8ec7277172428d887f896c68b0ea2"
SAMPLER_DOI = "10.5281/zenodo.23506680"

class BoolForgeUnavailable(RuntimeError):
    pass

def load_boolforge() -> Any:
    try:
        import boolforge
    except ImportError as exc:
        raise BoolForgeUnavailable("Pinned BoolForge package is not installed") from exc
    if getattr(boolforge, "__version__", "unknown") != BOOLFORGE_VERSION:
        raise BoolForgeUnavailable(f"Expected BoolForge {BOOLFORGE_VERSION}")
    if not callable(getattr(boolforge, "random_k_canalizing_function", None)):
        raise BoolForgeUnavailable("Pinned BoolForge generator API is missing")
    return boolforge

def record_function(fn: Any) -> dict[str, Any]:
    truth = tuple(int(x) for x in fn.f.tolist())
    layer_info = fn.get_layer_structure()
    layers = layer_info.get("LayerStructure") if isinstance(layer_info, dict) else None
    return {
        "truth_table": "".join(map(str, truth)),
        "canalizing_depth": int(fn.get_canalizing_depth()),
        "average_sensitivity": float(fn.get_average_sensitivity(exact=True, normalized=False)),
        "layer_structure": list(layers) if layers is not None else None,
        "bias": float(sum(truth) / len(truth)),
        "essential_inputs": int(fn.get_number_of_essential_variables()),
    }

def sample_mode(bf: Any, *, n: int, k: int, samples: int, exact_depth: bool,
                uniform_over_functions: bool, seed: int) -> dict[str, Any]:
    if n < 1 or k < 0 or k > n or samples < 1:
        raise ValueError("Require n >= 1, 0 <= k <= n, samples >= 1")
    if exact_depth and k == n - 1:
        raise ValueError("No Boolean functions have exact canalizing depth n-1")
    rng = np.random.default_rng(seed)
    records = [
        record_function(bf.random_k_canalizing_function(
            n=n, k=k, exact_depth=exact_depth,
            uniform_over_functions=uniform_over_functions, rng=rng
        ))
        for _ in range(samples)
    ]
    counts = collections.Counter(r["truth_table"] for r in records)
    layers = collections.Counter(tuple(r["layer_structure"] or []) for r in records)
    return {
        "mode": "function_uniform" if uniform_over_functions else "uncorrected_parameterization_control",
        "parameters": {"n": n, "k": k, "samples": samples, "exact_depth": exact_depth,
                       "uniform_over_functions": uniform_over_functions, "seed": seed},
        "diagnostics": {
            "unique_functions": len(counts),
            "unique_fraction": len(counts) / samples,
            "maximum_multiplicity": max(counts.values()),
            "mean_sensitivity": float(np.mean([r["average_sensitivity"] for r in records])),
            "mean_depth": float(np.mean([r["canalizing_depth"] for r in records])),
            "mean_bias": float(np.mean([r["bias"] for r in records])),
            "mean_essential_inputs": float(np.mean([r["essential_inputs"] for r in records])),
            "layer_counts": {",".join(map(str, k)): v for k, v in sorted(layers.items())},
            "most_common_truth_tables": [{"truth_table": f, "count": c} for f,c in counts.most_common(10)]
        },
        "functions": records,
    }

def run_audit(*, n: int, k: int, samples: int, exact_depth: bool, seed: int) -> dict[str, Any]:
    bf = load_boolforge()
    return {
        "upstream": {"version": BOOLFORGE_VERSION, "commit": BOOLFORGE_COMMIT,
                     "sampler_repository": SAMPLER_REPO, "sampler_tag": SAMPLER_TAG,
                     "sampler_commit": SAMPLER_COMMIT, "sampler_zenodo_doi": SAMPLER_DOI},
        "function_uniform": sample_mode(bf, n=n, k=k, samples=samples,
            exact_depth=exact_depth, uniform_over_functions=True, seed=seed),
        "uncorrected_parameterization_control": sample_mode(bf, n=n, k=k, samples=samples,
            exact_depth=exact_depth, uniform_over_functions=False, seed=seed),
        "interpretation": "Monte Carlo diagnostics do not prove uniformity; repeat independent seeds and preregister distributional tests.",
        "claim_boundary": ["requires pinned BoolForge", "not biological data", "not proof of uniformity"],
    }

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--exact-depth", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results/boolforge_sampler_audit.json"))
    a = p.parse_args()
    result = run_audit(n=a.n, k=a.k, samples=a.samples, exact_depth=a.exact_depth, seed=a.seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(a.output)}, indent=2))

if __name__ == "__main__":
    main()
