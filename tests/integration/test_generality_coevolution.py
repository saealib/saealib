from pathlib import Path

from _example_loader import load_example_module


def _load_example():
    path = Path(__file__).parents[2] / "examples" / "generality_coevolution.py"
    return load_example_module("generality_coevolution", path)


def test_coevolution_optimizes_all_coordinate_blocks():
    example = _load_example()
    _context, states, trace = example.main()

    assert all(state.gen > 1 for state in states)
    assert all(state.fe == example.EVALUATION_BUDGET for state in states)
    assert all(len(state.archive) > len(state.population) for state in states)
    assert trace[-1] < trace[0]
