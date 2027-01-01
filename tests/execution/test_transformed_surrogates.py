"""A surrogate reads transformed variables; everything around it does not."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder
from _support.transform_probes import (
    LOWER,
    UPPER,
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
    to_unit,
)

from saealib import ConfigurationError, PreSelectionStrategy, ValidationError
from saealib.surrogate.base import ComparisonSurrogate
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    PairwiseSurrogateManager,
)
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.training_set import PairwiseComparisonSet
from saealib.transform import (
    BoundsScaling,
    LogTransform,
    RangeScaling,
    Scaling,
    StandardScaling,
    Transform,
)


class Minus(Transform):
    """Turn the order of the values around."""

    def apply(self, values: np.ndarray) -> np.ndarray:
        return -values


class Endless(Transform):
    """Return no finite value."""

    def apply(self, values: np.ndarray) -> np.ndarray:
        return np.full_like(values, np.inf)


class Narrow(Scaling):
    """Return a width of the wrong shape."""

    def fit(self, values, bounds):
        return np.zeros(1), np.ones(1)


def _run(checked_runtime: Any, optimizer: Any):
    """Run and return the first fit, the question after it, and the archive rows."""
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        archive = run.optimizer.observation.archive
        surrogate = run.optimizer.strategy.surrogate_manager.surrogate
        x, f = np.array(archive.x), np.array(archive.f)
    train_x, train_y = surrogate.fitted[0]
    rows = len(train_x)
    return train_x, train_y, surrogate.asked[0], x[:rows], f[:rows]


LOG_LOWER, LOG_UPPER = np.array([1.0, 0.01]), np.array([5.0, 100.0])


@pytest.mark.parametrize(
    "steps, expected",
    [
        (BoundsScaling(), to_unit),
        (None, lambda x: x),
        (
            [Minus(), BoundsScaling()],
            lambda x: 1.0 - to_unit(x),
        ),
        (
            BoundsScaling(columns=[1]),
            lambda x: np.column_stack([x[:, 0], to_unit(x)[:, 1]]),
        ),
        (
            RangeScaling(),
            lambda x: (x - x.min(axis=0)) / np.ptp(x, axis=0),
        ),
    ],
    ids=["bounds", "off", "decreasing", "one column", "range"],
)
def test_steps_change_what_the_surrogate_is_trained_on(
    steps: Any, expected: Any, checked_runtime: Any
) -> None:
    surrogate = ProbeSurrogate().with_transform(x=steps)
    train_x, _, _, x, _ = _run(checked_runtime, probe_optimizer(surrogate))
    np.testing.assert_allclose(train_x, expected(x))


@pytest.mark.parametrize("scaled", [True, False])
def test_a_later_bounds_step_uses_the_transformed_bounds(
    scaled: bool, checked_runtime: Any
) -> None:
    steps: list[Any] = [LogTransform(columns=[1])]
    if scaled:
        steps.append(BoundsScaling())
    optimizer = probe_optimizer(
        ProbeSurrogate().with_transform(x=steps),
        problem=probe_problem(lower=LOG_LOWER, upper=LOG_UPPER),
    )
    train_x, _, _, x, _ = _run(checked_runtime, optimizer)
    expected = np.column_stack([x[:, 0], np.log10(x[:, 1])])
    if scaled:
        expected = (expected - [1.0, -2.0]) / [4.0, 4.0]
    np.testing.assert_allclose(train_x, expected)


def test_a_question_is_transformed_like_the_training_rows(checked_runtime: Any) -> None:
    acquisition = ProbeAcquisition().with_transform(x=None, f=None)
    optimizer = probe_optimizer(
        ProbeSurrogate().with_transform(x=RangeScaling()), acquisition=acquisition
    )
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        strategy = run.optimizer.strategy
        rows = strategy.surrogate_manager.surrogate.fitted[0][0]
        asked = strategy.surrogate_manager.surrogate.asked[0]
        candidates = strategy.acquisition.seen[0]["candidates"]
        known = np.array(run.optimizer.observation.archive.x)[: len(rows)]
    expected = (candidates - known.min(axis=0)) / np.ptp(known, axis=0)
    np.testing.assert_allclose(asked, expected)


class _Pairs(ComparisonSurrogate):
    def __init__(self) -> None:
        self.fitted: list[np.ndarray] = []

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.fitted.append(np.array(train_x))

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.fitted.append(np.array(test_x))
        return SurrogatePrediction.objective(np.full((len(test_x), 1), 0.5))


def test_both_halves_of_a_pair_are_transformed_alike(checked_runtime: Any) -> None:
    surrogate = _Pairs().with_transform(x=BoundsScaling())
    manager = PairwiseSurrogateManager(surrogate, PairwiseComparisonSet(6))
    optimizer = probe_optimizer(
        strategy=PreSelectionStrategy(12, 3, surrogate_manager=manager)
    )
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        seen = run.optimizer.strategy.surrogate_manager.surrogate.fitted
    assert seen
    for pairs in seen:
        assert pairs.shape[1] == 4
        assert pairs.min() >= 0.0 and pairs.max() <= 1.0
    assert max(np.ptp(pairs[:, 3]) for pairs in seen) > 0.5


class _ScaledByDefault(ProbeSurrogate):
    default_transform: ClassVar = {"x": BoundsScaling()}


def test_encoded_variables_are_left_alone_and_have_no_bounds(
    checked_runtime: Any,
) -> None:
    encoder = ScalingEncoder([3.0, 1.0])
    optimizer = probe_optimizer(_ScaledByDefault(), feature_encoder=encoder)
    train_x, _, _, x, _ = _run(checked_runtime, optimizer)
    np.testing.assert_allclose(train_x, x * [3.0, 1.0])
    optimizer = probe_optimizer(
        ProbeSurrogate().with_transform(x=StandardScaling()), feature_encoder=encoder
    )
    train_x, _, _, _, _ = _run(checked_runtime, optimizer)
    np.testing.assert_allclose(train_x.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(train_x.std(axis=0), 1.0)
    optimizer = probe_optimizer(
        ProbeSurrogate().with_transform(x=BoundsScaling()), feature_encoder=encoder
    )
    with (
        pytest.raises(ConfigurationError, match="needs the bounds of the variables"),
        optimizer.create_runtime(seed=0) as run,
    ):
        run.run()


@pytest.mark.parametrize(
    "step, message",
    [
        (Endless(), "Endless has no finite value for"),
        (Narrow(), r"Narrow.fit\(\) must return two finite arrays of shape \(2,\)"),
        (BoundsScaling(columns=[2]), r"columns=\(2,\)\) does not fit 2 columns"),
    ],
)
def test_a_step_that_cannot_be_applied_is_named(step: Any, message: str) -> None:
    optimizer = probe_optimizer(ProbeSurrogate().with_transform(x=step))
    with (
        pytest.raises((ValidationError, ConfigurationError), match=message),
        optimizer.create_runtime(seed=0) as run,
    ):
        run.run()


def test_a_call_outside_a_run_uses_the_values_as_given_and_says_so() -> None:
    surrogate = ProbeSurrogate().with_transform(x=BoundsScaling())
    rows = np.array([LOWER, UPPER])
    with pytest.warns(UserWarning, match=r"ProbeSurrogate.fit\(\) was called outside"):
        surrogate.fit(rows, np.zeros((2, 1)))
    np.testing.assert_array_equal(surrogate.fitted[0][0], rows)
    ProbeSurrogate().fit(rows, np.zeros((2, 1)))


class _Circular(ProbeSurrogate):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[Any] = []
        self.history.append({"all": self.history})


def test_a_list_that_holds_itself_is_searched_once(checked_runtime: Any) -> None:
    optimizer = probe_optimizer(_Circular().with_transform(x=BoundsScaling()))
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        surrogate = run.optimizer.strategy.surrogate_manager.surrogate
        assert surrogate.fitted[0][0].max() <= 1.0


class _ByName(GlobalSurrogateManager):
    """Call the surrogate with its arguments by name."""

    predicts = "objective"
    provides_uncertainty = True

    def predict(self, candidates_x, archive, *, refit=True, **options):
        self.surrogate.fit(train_y=archive.f, train_x=archive.x)
        return self.surrogate.predict(test_x=candidates_x)


@pytest.mark.parametrize("manager", [GlobalSurrogateManager, _ByName])
def test_arguments_are_replaced_by_place_and_by_name(
    manager: Any, checked_runtime: Any
) -> None:
    surrogate = ProbeSurrogate().with_transform(x=BoundsScaling(), f=RangeScaling())
    optimizer = probe_optimizer(manager=manager(surrogate))
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        surrogate = run.optimizer.strategy.surrogate_manager.surrogate
        train_x, train_y = surrogate.fitted[0]
    assert train_x.min() >= 0.0 and 0.5 < train_x.max() <= 1.0
    assert (train_y.min(), train_y.max()) == (0.0, 1.0)
    assert surrogate.asked[0].min() >= 0.0 and surrogate.asked[0].max() <= 1.0
