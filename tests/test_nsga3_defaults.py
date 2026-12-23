import inspect

import numpy as np

from saealib.comparators.comparators import (
    Comparator,
    NSGA3Comparator,
    RNSGA2Comparator,
)
from saealib.problem import Problem


def _problem(n_obj: int = 3, dim: int = 3, n_ref: int = 13) -> Problem:
    reference_points = np.full((n_ref, n_obj), 1.0 / n_obj)
    return Problem(
        func=lambda x: np.sum(x) * np.ones(n_obj),
        dim=dim,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def test_comparator_exposes_reference_points_without_resolving_population_size() -> (
    None
):
    reference_points = np.full((13, 3), 1.0 / 3.0)
    comparator = NSGA3Comparator(reference_points=reference_points)
    assert hasattr(comparator, "reference_points")
    assert not hasattr(comparator, "default_hints")

    module = inspect.getmodule(NSGA3Comparator)
    assert module is not None
    source = inspect.getsource(module)
    assert "saealib._defaults" not in source


def test_reference_point_alignment_is_a_comparator_fact() -> None:
    assert Comparator.aligns_population_to_reference_points is False
    assert RNSGA2Comparator.aligns_population_to_reference_points is False
    assert NSGA3Comparator.aligns_population_to_reference_points is True
