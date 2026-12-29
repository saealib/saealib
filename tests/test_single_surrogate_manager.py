"""SingleSurrogateManager for f and g full columns with IB, PS, and GB."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    EmptyRows,
    IndependentStateForbiddenModel,
    RecordingScaledModel,
    archive_with_columns,
)
from _support.problems import (
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)

import saealib as sl
from saealib import (
    ConfigurationError,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    PreSelectionStrategy,
    ValidationError,
    max_fe,
    standalone,
)
from saealib.surrogate import (
    AllRows,
    F,
    G,
    NearestRows,
    PerCandidate,
    RBFSurrogate,
    Shared,
    SklearnGPRSurrogate,
)
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.surrogate.single import SingleSurrogateManager

ARCHIVE_X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.5, 0.5]])
ARCHIVE_F = np.array([[1.0], [2.0], [3.0], [4.0]])
ARCHIVE_G = np.array([[0.1], [0.2], [0.3], [0.4]])


def _optimizer(problem: Any, manager: Any, strategy: str) -> Optimizer:
    if strategy == "IB":
        choice = IndividualBasedStrategy(0.1, surrogate_manager=manager)
    elif strategy == "PS":
        choice = PreSelectionStrategy(6, 2, surrogate_manager=manager)
    else:
        choice = GenerationBasedStrategy(2, surrogate_manager=manager)
    return Optimizer(
        problem,
        strategy=choice,
        initializer=LHSInitializer(10, 10),
        termination=max_fe(32),
    )


def _model() -> RBFSurrogate:
    return RBFSurrogate(GaussianKernel())


def test_manager_imports_from_its_public_module_and_declares_models() -> None:
    assert SingleSurrogateManager.__module__ == "saealib.surrogate.single"
    assert not hasattr(sl, "SingleSurrogateManager")
    assert sl.NearestRows is NearestRows
    assert sl.PerCandidate is PerCandidate
    assert RBFSurrogate.independent_outputs is True
    assert SklearnGPRSurrogate.independent_outputs is True
    assert F(0).accuracy_target is True
    assert G(0).accuracy_target is False
    model = _model()
    manager = SingleSurrogateManager(model, targets=["f"])
    assert manager.surrogate is model
    assert isinstance(manager.fit_scope, Shared)
    assert manager.fit_scope.one_fit is True


@pytest.mark.parametrize("strategy", ["IB", "PS", "GB"])
def test_full_objective_targets_run_through_each_strategy(
    checked_runtime: Any, strategy: str
) -> None:
    problem = multi_objective_sphere_problem(1)
    manager = SingleSurrogateManager(
        _model(), targets=["f"], rows=AllRows(), fit_scope="shared"
    )
    optimizer = _optimizer(problem, manager, strategy)
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        archive = runtime.result().archive
    assert len(archive) > 10
    assert np.isfinite(archive.get_array("f")).all()


@pytest.mark.parametrize("strategy", ["IB", "PS", "GB"])
def test_full_objective_and_constraint_targets_run_per_candidate(
    checked_runtime: Any, strategy: str
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = SingleSurrogateManager(
        _model(),
        targets=["f", "g"],
        rows=NearestRows(3),
        fit_scope="candidate",
    )
    optimizer = _optimizer(problem, manager, strategy)
    with checked_runtime(optimizer, seed=2) as runtime:
        runtime.run()
        archive = runtime.result().archive
    assert len(archive) > 10
    assert np.isfinite(archive.get_array("f")).all()
    assert archive.get_array("g").shape[1] == 1


def test_named_channels_hold_all_objective_and_constraint_columns() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F, g=ARCHIVE_G)
    manager = SingleSurrogateManager(
        _model(), targets=["f", "g"], rows=AllRows(), fit_scope="shared"
    )
    candidates = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
        manager.fit(archive)
        prediction = manager.predict(candidates, archive, refit=False)
    assert set(prediction.channels) == {"objective", "constraint"}
    assert prediction.channels["objective"].value.shape == (2, 1)
    assert prediction.channels["constraint"].value.shape == (2, 1)
    assert prediction.channels["objective"].kind == "objective"
    assert prediction.channels["constraint"].kind == "constraint"
    assert np.isfinite(prediction.value).all()


def test_shared_manager_fits_once_for_repeated_predictions() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    model = RecordingScaledModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    candidates = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        manager.fit(archive)
        first = manager.predict(candidates, archive, refit=False)
        second = manager.predict(candidates, archive, refit=False)
    assert len(model.seen_y) == 1
    np.testing.assert_allclose(model.seen_y[0].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(first.value, second.value)
    np.testing.assert_allclose(first.value, np.full((2, 1), ARCHIVE_F.mean()))


def test_candidate_scope_fits_once_per_candidate_group() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    model = RecordingScaledModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=NearestRows(2), fit_scope="candidate"
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(7)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert len(model.seen_y) == 2
    assert prediction.value.shape == (2, 1)
    assert np.isfinite(prediction.value).all()


def test_candidate_scope_with_string_works_and_feeds_rows() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    manager = SingleSurrogateManager(
        _model(), targets=["f"], rows=NearestRows(2), fit_scope="candidate"
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert prediction.value.shape == (2, 1)
    assert np.isfinite(prediction.value).all()


def test_invalid_targets_scopes_and_shared_candidate_rows_are_refused() -> None:
    with pytest.raises(ValidationError):
        SingleSurrogateManager(_model(), targets=[])
    with pytest.raises(ValidationError):
        SingleSurrogateManager(_model(), targets=["missing"])
    with pytest.raises(ConfigurationError):
        SingleSurrogateManager(_model(), targets=["f"], fit_scope="other")
    manager = SingleSurrogateManager(
        _model(), targets=["f"], rows=NearestRows(2), fit_scope="shared"
    )
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(6)),
        pytest.raises(ConfigurationError, match="needs candidates"),
    ):
        manager.fit(archive)


def test_empty_row_selection_warns_and_refuses_before_prediction() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    manager = SingleSurrogateManager(
        _model(), targets=["f"], rows=EmptyRows(), fit_scope="candidate"
    )
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(8)),
        pytest.warns(RuntimeWarning, match="returned no rows"),
        pytest.raises(ValidationError, match="cannot be predicted"),
    ):
        manager.predict(np.array([[0.0, 0.0]]), archive, refit=True)


def test_candidate_scope_predicts_immediately_without_state_data() -> None:
    problem = multi_objective_sphere_problem(2)
    values = np.array([[1.0, 10.0], [np.inf, 20.0], [3.0, 30.0], [4.0, np.inf]])
    archive = archive_with_columns(ARCHIVE_X, values)
    model = IndependentStateForbiddenModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=NearestRows(2), fit_scope="candidate"
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(9)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert len(model.seen_y) == 4
    assert prediction.value.shape == (2, 2)
    assert np.isfinite(prediction.value).all()
