import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "function_uniform_exact_ensemble.py"
spec = importlib.util.spec_from_file_location("function_uniform_exact_ensemble", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_all_two_input_truth_tables_are_enumerated_once():
    assert len(module.FUNCTIONS) == 16
    assert len(set(module.FUNCTIONS)) == 16


def test_only_xor_and_xnor_are_non_canalizing_among_two_input_functions():
    non_canalizing = [fn for fn in module.FUNCTIONS if not module.is_canalizing(fn)]
    assert non_canalizing == [6, 9]


def test_truth_table_indexing_is_explicit_little_endian():
    # Function id 1 has output 1 only for regulator inputs (0, 0).
    assert module.f_eval(1, 0, 0) == 1
    assert module.f_eval(1, 1, 0) == 0
    assert module.f_eval(1, 0, 1) == 0
    assert module.f_eval(1, 1, 1) == 0


def test_constant_zero_network_has_one_attractor_and_full_basin():
    transition = module.build_transition((0, 0, 0, 0))
    cycles, basins = module.attractor_census(transition)
    assert cycles == [(0,)]
    assert basins == [16]


def test_exact_single_bit_derrida_is_zero_for_constant_zero_network():
    transition = module.build_transition((0, 0, 0, 0))
    assert module.derrida_value(transition) == 0.0


def test_network_metrics_report_all_initial_states_in_basins():
    transition = module.build_transition((6, 9, 6, 9))
    _, basins = module.attractor_census(transition)
    assert sum(basins) == 16
