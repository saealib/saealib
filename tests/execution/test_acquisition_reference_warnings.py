"""Acquisition reference feasibility warnings in direct and driven calls."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller
from _support.component_fakes import TwoCandidatesAlgorithm
from _support.component_fixtures import FixedRows

from saealib import (
    IndividualBasedStrategy,
    InequalityConstraint,
    Optimizer,
    Problem,
    SerialEvaluator,
    max_gen,
    standalone,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    ExpectedImprovement,
)
from saealib.execution.driving import StepStatus
from saealib.execution.islands import Islands
from saealib.feedback import MixedFeedback
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import (
    PredictionChannel,
    RegressionSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.accuracy_evaluator import KFoldAccuracyEvaluator
from saealib.surrogate.manager import SurrogateManager
from saealib.surrogate.metric import RMSE


class _FixedObjectiveManager(SurrogateManager):
    predicts = "unknown"
    provides_uncertainty = False

    def fit(self, archive, **options):
        del archive, options

    def predict(self, candidates_x, archive, **options):
        del archive, options
        count = len(candidates_x)
        return SurrogatePrediction(
            channels={
                "objective": PredictionChannel(np.zeros((count, 1)), kind="objective")
            }
        )


_CALLS: list[int] = []
_OBSERVATIONS: list[tuple[float | None, float, float | None]] = []
_PROBE_REFERENCES: list[float] = []
_INITIAL_ROWS = [
    [0.1, 0.1],
    [0.2, 0.1],
    [-0.5, -0.5],
    [-0.2, -0.2],
]


def _finite_baseline_values(archive: Any) -> tuple[float, float | None]:
    f = np.asarray(archive.get_array("f"), dtype=float).reshape(len(archive), -1)
    finite = np.isfinite(f).all(axis=1)
    if "in_bounds" in archive.schema:
        finite &= np.asarray(archive.get_array("in_bounds"), dtype=bool)
    feasible = finite
    if "g" in archive.schema:
        g = np.asarray(archive.get_array("g"), dtype=float).reshape(len(archive), -1)
        feasible = finite & (g <= 0.0).all(axis=1)
    all_rows = f[:, 0][finite]
    feasible_rows = f[:, 0][feasible]
    return (
        float(all_rows.min()),
        float(feasible_rows.min()) if feasible_rows.size else None,
    )


class _InnerReferenceAcquisition(AcquisitionFunction):
    accepts = ("objective",)
    requires_uncertainty = False
    direction_sensitive = False

    def __init__(self, *, local: bool) -> None:
        self.inner = None if local else ExpectedImprovement(xi=0.0)
        self.local = local

    def evaluate(  # ty: ignore[incompatible-method-override]
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ) -> AcquisitionResult:
        del prediction, rng, prepared
        inner = ExpectedImprovement(xi=0.0) if self.local else self.inner
        assert inner is not None
        reference = inner.compute_reference(archive)
        all_finite, feasible = _finite_baseline_values(archive)
        observed = (
            None
            if reference is None
            else float(np.asarray(reference, dtype=float).reshape(-1)[0])
        )
        _OBSERVATIONS.append((observed, all_finite, feasible))
        _CALLS.append(len(candidates_x))
        return AcquisitionResult(scores=np.zeros(len(candidates_x), dtype=np.float64))


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(np.sum(np.asarray(x, dtype=float))))
        ],
    )


def _inner_strategy(*, local: bool) -> IndividualBasedStrategy:
    return IndividualBasedStrategy(
        0.5,
        algorithm=TwoCandidatesAlgorithm([[0.25, 0.25], [-0.25, 0.25], [0.1, -0.3]]),
        surrogate_manager=_FixedObjectiveManager(),
        acquisition=_InnerReferenceAcquisition(local=local),
        feedback_builder=MixedFeedback(),
    )


def _runtime_warnings(caught: list[Any]) -> list[str]:
    return [str(item.message) for item in caught if item.category is RuntimeWarning]


def _reference_warnings(caught: list[Any]) -> list[str]:
    return [
        message
        for message in _runtime_warnings(caught)
        if "feasibility cannot be checked" in message
    ]


def _assert_no_reference_warning(caught: list[Any]) -> None:
    assert _runtime_warnings(caught) == []


def _assert_created_inside_reference_warning(
    caught: list[Any], *, expected_count: int
) -> None:
    runtime = _runtime_warnings(caught)
    assert len(runtime) == expected_count
    assert _reference_warnings(caught) == runtime
    assert runtime
    for message in runtime:
        assert "infeasible rows may have been used" in message
        assert "attribute" in message.lower()
        assert "standalone(acquisition, problem=problem)" in message


def _assert_uses_all_finite_rows() -> None:
    assert _OBSERVATIONS
    for observed, all_finite, feasible in _OBSERVATIONS:
        assert feasible is not None
        assert all_finite < feasible
        assert observed is not None
        assert observed == pytest.approx(all_finite)


def _assert_uses_feasible_rows() -> None:
    assert _OBSERVATIONS
    for observed, all_finite, feasible in _OBSERVATIONS:
        assert feasible is not None
        assert all_finite < feasible
        assert observed is not None
        assert observed == pytest.approx(feasible)


@pytest.mark.parametrize("local", [False, True])
def test_reference_warning_for_acquisition_held_or_created_inside_a_run(
    checked_runtime: Any, local: bool
) -> None:
    _CALLS.clear()
    _OBSERVATIONS.clear()
    problem = _constrained_problem()
    optimizer = Optimizer(
        problem,
        strategy=_inner_strategy(local=local),
        initializer=FixedRows(_INITIAL_ROWS),
        termination=max_gen(2),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with checked_runtime(optimizer, seed=3) as runtime:
            runtime.run()
    assert _CALLS
    if local:
        _assert_uses_all_finite_rows()
        _assert_created_inside_reference_warning(
            caught, expected_count=len(_OBSERVATIONS)
        )
    else:
        _assert_uses_feasible_rows()
        _assert_no_reference_warning(caught)


@pytest.mark.parametrize("local", [False, True])
def test_reference_warning_for_acquisition_held_or_created_inside_an_island(
    checked_runtime: Any, local: bool
) -> None:
    _CALLS.clear()
    _OBSERVATIONS.clear()
    problem = _constrained_problem()
    islands = [
        Optimizer(
            strategy=_inner_strategy(local=local),
            initializer=FixedRows(_INITIAL_ROWS),
            termination=max_gen(1),
            problem=problem.derive(),
        )
        for _ in range(2)
    ]
    root = Islands(islands, problem=problem, migration_interval=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with checked_runtime(root, seed=3) as runtime:
            runtime.run()
    assert _CALLS
    if local:
        _assert_uses_all_finite_rows()
        _assert_created_inside_reference_warning(
            caught, expected_count=len(_OBSERVATIONS)
        )
    else:
        _assert_uses_feasible_rows()
        _assert_no_reference_warning(caught)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("mode", ["solve", "branch"])
def test_reference_warning_for_acquisition_held_or_created_inside_solve_or_branch(
    mode: str, local: bool
) -> None:
    _CALLS.clear()
    _OBSERVATIONS.clear()
    problem = _constrained_problem()

    def action(caller: Caller, progress: Any) -> None:
        del progress
        inner_problem = _constrained_problem()
        if mode == "solve":
            caller.solve(
                caller.inner,
                key="child",
                problem=inner_problem,
                evaluator=SerialEvaluator(),
            )
        else:
            child = caller.branch(
                caller.inner,
                key="child",
                problem=inner_problem,
                evaluator=SerialEvaluator(),
            )
            while child.step_once() is not StepStatus.FINISHED:
                pass

    caller = Caller(action)
    caller.inner = Optimizer(
        strategy=_inner_strategy(local=local),
        initializer=FixedRows(_INITIAL_ROWS),
        termination=max_gen(1),
    )
    optimizer = Optimizer(
        problem,
        strategy=caller,
        initializer=FixedRows([[0.0, 0.0]]),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        runtime = _runtime_configured(optimizer, problem, SerialEvaluator(), seed=3)
        try:
            runtime.run()
        finally:
            runtime.close()
    assert _CALLS
    if local:
        _assert_uses_all_finite_rows()
        _assert_created_inside_reference_warning(
            caught, expected_count=len(_OBSERVATIONS)
        )
    else:
        _assert_uses_feasible_rows()
        _assert_no_reference_warning(caught)


class _ProbeSurrogate(RegressionSurrogate):
    calls = 0

    def __init__(self, *, local: bool) -> None:
        self.local = local
        self.acquisition = None if local else ExpectedImprovement(xi=0.0)

    def fit(self, train_x, train_y) -> None:
        del train_x, train_y

    def predict(self, test_x) -> SurrogatePrediction:
        type(self).calls += 1
        attributes = [
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("g", np.float64, (1,)),
            PopulationAttribute("cv", np.float64, ()),
        ]
        archive = Archive(attributes, init_capacity=4)
        archive.add(
            x=np.zeros(2),
            f=np.asarray([1.0]),
            g=np.asarray([1.0]),
            cv=1.0,
        )
        archive.add(
            x=np.ones(2),
            f=np.asarray([2.0]),
            g=np.asarray([-1.0]),
            cv=0.0,
        )
        acquisition = ExpectedImprovement(xi=0.0) if self.local else self.acquisition
        assert acquisition is not None
        reference = acquisition.compute_reference(archive)
        _PROBE_REFERENCES.append(
            float(np.asarray(reference, dtype=float).reshape(-1)[0])
        )
        rows = len(np.atleast_2d(test_x))
        return SurrogatePrediction.objective(
            value=np.zeros((rows, 1)), x=np.atleast_2d(test_x)
        )


@pytest.mark.parametrize("local", [False, True])
def test_reference_warning_for_acquisition_held_or_created_inside_predict(
    local: bool,
) -> None:
    _ProbeSurrogate.calls = 0
    _PROBE_REFERENCES.clear()
    surrogate = _ProbeSurrogate(local=local)
    problem = Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(np.sum(np.asarray(x, dtype=float))))
        ],
    )
    train_x = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 0.5], [0.5, -1.0]])
    train_y = np.sum(train_x**2, axis=1, keepdims=True)
    with (
        standalone(surrogate, problem=problem, rng=np.random.default_rng(0)),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2).evaluate(
            surrogate, train_x, train_y
        )
    assert _ProbeSurrogate.calls > 0
    assert _PROBE_REFERENCES
    assert len(_PROBE_REFERENCES) == _ProbeSurrogate.calls
    expected_reference = 1.0 if local else 2.0
    for reference in _PROBE_REFERENCES:
        assert reference == pytest.approx(expected_reference)
    if local:
        _assert_created_inside_reference_warning(
            caught, expected_count=len(_PROBE_REFERENCES)
        )
    else:
        _assert_no_reference_warning(caught)
