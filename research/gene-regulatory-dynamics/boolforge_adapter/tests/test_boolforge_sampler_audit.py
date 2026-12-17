import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
path = Path(__file__).resolve().parents[1] / "boolforge_sampler_audit.py"
spec = importlib.util.spec_from_file_location("audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class FakeFunction:
    def __init__(self, values): self.f = np.asarray(values, dtype=np.uint8)
    def get_canalizing_depth(self): return 1
    def get_average_sensitivity(self, exact=True, normalized=False):
        assert exact and not normalized
        return 1.25
    def get_layer_structure(self): return {"LayerStructure": [1]}
    def get_number_of_essential_variables(self): return 2

def test_missing_package_fails_closed(monkeypatch):
    import builtins
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == "boolforge": raise ImportError("missing")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(audit.BoolForgeUnavailable): audit.load_boolforge()

def test_wrong_package_version_fails_closed(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "boolforge", SimpleNamespace(__version__="0"))
    with pytest.raises(audit.BoolForgeUnavailable): audit.load_boolforge()

def test_explicit_uniform_mode_and_rng_are_passed():
    calls = []
    def sampler(**kwargs):
        calls.append(kwargs)
        return FakeFunction([0,1,1,1])
    bf = SimpleNamespace(random_k_canalizing_function=sampler)
    result = audit.sample_mode(bf, n=2, k=1, samples=4, exact_depth=False,
        uniform_over_functions=True, seed=7)
    assert len(calls) == 4
    assert all(x["uniform_over_functions"] for x in calls)
    assert result["diagnostics"]["unique_functions"] == 1

def test_forbidden_exact_depth_is_rejected():
    bf = SimpleNamespace(random_k_canalizing_function=lambda **kwargs: None)
    with pytest.raises(ValueError, match="n-1"):
        audit.sample_mode(bf, n=4, k=3, samples=5, exact_depth=True,
            uniform_over_functions=True, seed=2)
