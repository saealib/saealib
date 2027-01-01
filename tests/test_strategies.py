"""Independent strategy configuration checks."""

from saealib.strategy.gb import GenerationBased
from saealib.strategy.ps import PreSelection


def test_gen_ctrl_stored() -> None:
    strategy = GenerationBased(gen_ctrl=5)
    assert strategy.gen_ctrl == 5


def test_preselection_parameters_stored() -> None:
    strategy = PreSelection(n_candidates=20, n_select=5)
    assert strategy.n_candidates == 20
    assert strategy.n_select == 5
