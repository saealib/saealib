"""What is refused, warned about, and shown before the first evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import RecordingComparison, ScalingEncoder
from _support.transform_probes import probe_optimizer, probe_problem

from saealib import ConfigurationError
from saealib.acquisition import WinRate
from saealib.surrogate.manager import Pairwise
from saealib.surrogate.training_set import PairwiseComparison
from saealib.transform import (
    BoundsScaling,
    Log,
    RangeScaling,
    Transform,
)


class _Square(Transform):
    def apply(self, values: np.ndarray) -> np.ndarray:
        return values**2


def _refusal(optimizer: Any) -> str:
    """Return the text of the only error, which comes before the run exists."""
    with pytest.raises(ConfigurationError) as refusal:
        optimizer.create_runtime(seed=0)
    codes = [d.code for d in refusal.value.diagnostics if d.severity.name == "ERROR"]
    assert codes == ["transform_not_applicable"]
    return str(refusal.value)


@pytest.mark.parametrize(
    "steps, message",
    [
        (Log(), "Log has no finite value for -200 in column 1"),
        ([Log([0]), Log()], "in column 1"),
        (BoundsScaling([2]), "does not fit 2 columns, which are numbered from 0"),
        ([_Square(), BoundsScaling()], "not strictly increasing or decreasing"),
    ],
    ids=["logarithm", "second step", "column", "not monotone"],
)
@pytest.mark.parametrize("place", ["optimizer", "surrogate"])
def test_steps_that_do_not_suit_the_bounds_are_refused(
    steps: Any, message: str, place: str
) -> None:
    optimizer = probe_optimizer()
    held = optimizer
    if place == "surrogate":
        held = optimizer.strategy.surrogate_manager.surrogate
    held.with_transform(x=steps)
    text = _refusal(optimizer)
    assert message in text and " at strategy." in text


def test_bounds_scaling_of_encoded_variables_is_refused() -> None:
    optimizer = probe_optimizer(feature_encoder=ScalingEncoder([1.0, 2.0]))
    optimizer.strategy.surrogate_manager.with_transform(x=BoundsScaling())
    text = _refusal(optimizer)
    assert "needs the bounds of the variables" in text
    assert (
        "Apply transform.Transform inside the feature_encoder, or use "
        "transform.RangeScaling() or transform.StandardScaling()"
    ) in text


def test_objective_steps_for_a_surrogate_that_learns_labels_are_refused() -> None:
    surrogate = RecordingComparison().with_transform(f=RangeScaling())
    manager = Pairwise(surrogate, PairwiseComparison(6))
    optimizer = probe_optimizer(manager=manager, acquisition=WinRate())
    assert "does not learn objective values" in _refusal(optimizer)


def _found(optimizer: Any, code: str) -> list[tuple[str, str]]:
    return [(str(d.path), d.message) for d in optimizer.diagnose() if d.code == code]


def test_a_logarithm_of_positive_bounds_is_accepted() -> None:
    problem = probe_problem(lower=np.array([1.0, 1e-3]), upper=np.array([2.0, 1.0]))
    optimizer = probe_optimizer(problem=problem)
    optimizer.with_transform(x=[Log(), BoundsScaling()])
    assert not _found(optimizer, "transform_not_applicable")
