"""The steps that change values right before a component reads them."""

from __future__ import annotations

import numpy as np
import pytest

from saealib.transforms import (
    BoundsScaling,
    LogTransform,
    RangeScaling,
    Scaling,
    StandardScaling,
    Transform,
)

ROWS = np.array([[1.0, 5.0], [3.0, 5.0], [8.0, 5.0]])


def test_bounds_scaling_measures_the_bounds_and_leaves_open_columns_alone() -> None:
    lower = np.array([2.0, -np.inf, 0.0])
    upper = np.array([10.0, 3.0, np.inf])
    shift, width = BoundsScaling().fit(np.empty((0, 3)), (lower, upper))
    np.testing.assert_array_equal(shift, [2.0, 0.0, 0.0])
    np.testing.assert_array_equal(width, [8.0, 1.0, 1.0])


def test_range_and_standard_scaling_measure_each_column() -> None:
    shift, width = RangeScaling().fit(ROWS, None)
    np.testing.assert_array_equal(shift, [1.0, 5.0])
    np.testing.assert_array_equal(width, [7.0, 0.0])
    shift, width = StandardScaling().fit(ROWS, None)
    np.testing.assert_allclose(shift, [4.0, 5.0])
    np.testing.assert_allclose(width, [np.sqrt(26.0 / 3.0), 0.0])


def test_one_unit_of_the_logarithm_is_a_factor_of_ten() -> None:
    values = LogTransform().apply(np.array([[0.01, 1000.0]]))
    np.testing.assert_allclose(values, [[-2.0, 3.0]])


@pytest.mark.parametrize("step", [BoundsScaling, RangeScaling, LogTransform])
def test_a_step_shows_the_columns_it_changes(step: type) -> None:
    assert repr(step()) == f"{step.__name__}()"
    assert repr(step(columns=[0, 2])) == f"{step.__name__}(columns=(0, 2))"


@pytest.mark.parametrize("base", [Scaling, Transform])
def test_the_two_bases_cannot_be_used_themselves(base: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        base()
