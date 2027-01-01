"""Independent strategy configuration checks."""

from saealib.strategy.gb import GenerationBasedStrategy
from saealib.strategy.ps import PreSelectionStrategy


def test_gen_ctrl_stored() -> None:
    strategy = GenerationBasedStrategy(gen_ctrl=5)
    assert strategy.gen_ctrl == 5


def test_preselection_parameters_stored() -> None:
    strategy = PreSelectionStrategy(n_candidates=20, n_select=5)
    assert strategy.n_candidates == 20
    assert strategy.n_select == 5
