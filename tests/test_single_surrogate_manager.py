"""Single for f and g full columns with IB, PS, and GB."""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    AlternatingGroups,
    EmptyRows,
    IndependentRecordingModel,
    IndependentStateForbiddenModel,
    JointScaledModel,
    OverridingFitDeclaredModel,
    OverridingFitModel,
    OverridingPredictModel,
    RecordingGPR,
    RecordingScaledModel,
    archive_with_columns,
)
from _support.problems import (
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.surrogate_fixtures import FixedAccuracyEvaluator
from _support.transform_probes import probe_optimizer, probe_problem

import saealib as sl
from saealib import (
    ConfigurationError,
    EqualityConstraint,
    InequalityConstraint,
    Optimizer,
    Problem,
    ValidationError,
    max_fe,
    standalone,
)
from saealib.initializer import LHS
from saealib.strategy import (
    GenerationBased,
    IndividualBased,
    PreSelection,
)
from saealib.surrogate import (
    RBF,
    PerObjective,
    PostFitSurrogate,
    SklearnGPR,
)
from saealib.surrogate.accuracy_evaluator import LOO
from saealib.surrogate.fit_scope import (
    FitScope,
    PerCandidate,
    Shared,
)
from saealib.surrogate.manager import Local, Single
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.rows import (
    AllRows,
    Nearest,
)
from saealib.surrogate.training_set import KNNConstraintObjective

ARCHIVE_X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.5, 0.5]])
ARCHIVE_F = np.array([[1.0], [2.0], [3.0], [4.0]])
ARCHIVE_G = np.array([[0.1], [0.2], [0.3], [0.4]])


def _optimizer(problem: Any, manager: Any, strategy: str) -> Optimizer:
    if strategy == "IB":
        choice = IndividualBased(0.1, surrogate_manager=manager)
    elif strategy == "PS":
        choice = PreSelection(6, 2, surrogate_manager=manager)
    else:
        choice = GenerationBased(2, surrogate_manager=manager)
    return Optimizer(
        problem,
        strategy=choice,
        initializer=LHS(10, 10),
        termination=max_fe(32),
    )


def _model() -> RBF:
    return RBF(Gaussian())


def test_manager_imports_from_its_public_module_and_declares_models() -> None:
    import saealib.surrogate as surrogate
    import saealib.surrogate.manager as manager

    assert manager.Single is Single
    assert "Single" in manager.__all__
    assert "Single" not in surrogate.__all__
    assert not hasattr(surrogate, "Single")
    assert "F" not in surrogate.__all__ and not hasattr(surrogate, "F")
    assert "G" not in surrogate.__all__ and not hasattr(surrogate, "G")
    assert not hasattr(sl, "Single")
    assert sl.surrogate.rows.Nearest is Nearest
    assert sl.surrogate.fit_scope.PerCandidate is PerCandidate
    assert RBF.independent_outputs is True
    assert SklearnGPR.independent_outputs is True
    model = _model()
    manager = Single(model, targets=["f"])
    assert manager.surrogate is model
    assert isinstance(manager.fit_scope, Shared)
    assert manager.fit_scope.one_fit is True
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F, g=ARCHIVE_G)
    evaluator = FixedAccuracyEvaluator(0.8)
    objective = Single(
        RecordingScaledModel(),
        targets=["f"],
        rows=AllRows(),
        accuracy_evaluator=evaluator,
    )
    with standalone(objective, problem=problem, rng=np.random.default_rng(18)):
        objective.fit(archive)
    assert objective.last_accuracy is not None
    with pytest.raises(ConfigurationError, match="no accuracy target") as error:
        Single(
            RecordingScaledModel(),
            targets=["g"],
            rows=AllRows(),
            accuracy_evaluator=evaluator,
        )
    assert "include 'f'" in str(error.value)


def test_accuracy_evaluator_checks_the_accuracy_target_flag(monkeypatch: Any) -> None:
    from saealib.surrogate.training_set import (
        F,
        G,
    )

    evaluator = FixedAccuracyEvaluator(0.8)
    monkeypatch.setattr(G, "accuracy_target", True)
    constrained = Single(_model(), targets=["g"], accuracy_evaluator=evaluator)
    assert constrained.accuracy_evaluator is evaluator
    monkeypatch.setattr(F, "accuracy_target", False)
    with pytest.raises(ConfigurationError, match="no accuracy target"):
        Single(_model(), targets=["f"], accuracy_evaluator=evaluator)


@pytest.mark.parametrize("strategy", ["IB", "PS", "GB"])
def test_full_objective_targets_run_through_each_strategy(
    checked_runtime: Any, strategy: str
) -> None:
    problem = multi_objective_sphere_problem(1)
    manager = Single(_model(), targets=["f"], rows=AllRows(), fit_scope="shared")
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
    manager = Single(
        _model(),
        targets=["f", "g"],
        rows=Nearest(3),
        fit_scope="candidate",
    )
    optimizer = _optimizer(problem, manager, strategy)
    with checked_runtime(optimizer, seed=2) as runtime:
        runtime.run()
        archive = runtime.result().archive
    assert len(archive) > 10
    assert np.isfinite(archive.get_array("f")).all()
    assert archive.get_array("g").shape[1] == 1


def test_named_quantities_hold_all_objective_and_constraint_columns() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F, g=ARCHIVE_G)
    manager = Single(_model(), targets=["f", "g"], rows=AllRows(), fit_scope="shared")
    candidates = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
        manager.fit(archive)
        prediction = manager.predict(candidates, archive, refit=False)
    assert set(prediction.quantities) == {"objective", "constraint"}
    assert prediction.quantities["objective"].value.shape == (2, 1)
    assert prediction.quantities["constraint"].value.shape == (2, 1)
    assert prediction.quantities["objective"].kind == "objective"
    assert prediction.quantities["constraint"].kind == "constraint"
    assert np.isfinite(prediction.value).all()


def test_shared_manager_fits_once_for_repeated_predictions() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    model = RecordingScaledModel()
    manager = Single(model, targets=["f"], rows=AllRows(), fit_scope=Shared())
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
    manager = Single(model, targets=["f"], rows=Nearest(2), fit_scope="candidate")
    with standalone(manager, problem=problem, rng=np.random.default_rng(7)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert len(model.seen_y) == 2
    assert prediction.value.shape == (2, 1)
    assert np.isfinite(prediction.value).all()


def test_candidate_scope_fits_each_candidate_with_its_own_nearest_rows() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    offsets = np.arange(27, dtype=float)[:, None] * 0.01
    x = np.vstack(
        [
            np.hstack([-4.0 + offsets, -4.0 + offsets]),
            np.hstack([4.0 + offsets, 4.0 + offsets]),
        ]
    )
    archive = archive_from_rows(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.ones((len(x), 1)),
    )
    query = np.array([[-4.0, -4.0], [4.0, 4.0]])
    model = RecordingScaledModel()
    optimizer = Optimizer(
        problem,
        strategy=IndividualBased(0.5),
        surrogate=model,
        initializer=LHS(1, 1),
        termination=max_fe(1),
    )
    manager = optimizer.strategy.surrogate_manager
    with standalone(manager, problem=problem, rng=np.random.default_rng(9)):
        prediction = manager.predict(query, archive, refit=True)
    expected = [
        np.argsort(np.linalg.norm(x - candidate, axis=1), kind="stable")[:50]
        for candidate in query
    ]
    assert len(model.seen_x) == 2
    np.testing.assert_array_equal(model.seen_x[0], x[expected[0]])
    np.testing.assert_array_equal(model.seen_x[1], x[expected[1]])
    assert prediction.quantities["objective"].value.shape == (2, 1)
    assert prediction.quantities["constraint"].value.shape == (2, 1)


def test_candidate_scope_with_string_works_and_feeds_rows() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    manager = Single(_model(), targets=["f"], rows=Nearest(2), fit_scope="candidate")
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert prediction.value.shape == (2, 1)
    assert np.isfinite(prediction.value).all()


def test_invalid_targets_scopes_and_shared_candidate_rows_are_refused() -> None:
    with pytest.raises(ValidationError):
        Single(_model(), targets=[])
    with pytest.raises(ValidationError):
        Single(_model(), targets=["missing"])
    with pytest.raises(ConfigurationError):
        Single(_model(), targets=["f"], fit_scope="other")
    manager = Single(_model(), targets=["f"], rows=Nearest(2), fit_scope="shared")
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(6)),
        pytest.raises(ConfigurationError, match="needs candidates"),
    ):
        manager.fit(archive)


def test_empty_row_selection_is_refused_without_warning() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_from_rows(ARCHIVE_X, f=ARCHIVE_F)
    manager = Single(_model(), targets=["f"], rows=EmptyRows(), fit_scope="candidate")
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(8)),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        with pytest.raises(ValidationError, match="row selector returned no rows"):
            manager.predict(np.array([[0.0, 0.0]]), archive, refit=True)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_candidate_scope_predicts_immediately_without_state_data() -> None:
    problem = multi_objective_sphere_problem(2)
    values = np.array([[1.0, 10.0], [np.inf, 20.0], [3.0, 30.0], [4.0, np.inf]])
    archive = archive_with_columns(ARCHIVE_X, values)
    model = IndependentStateForbiddenModel()
    manager = Single(model, targets=["f"], rows=Nearest(2), fit_scope="candidate")
    with standalone(manager, problem=problem, rng=np.random.default_rng(9)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    assert len(model.seen_y) == 4
    assert prediction.value.shape == (2, 2)
    assert np.isfinite(prediction.value).all()


def test_per_objective_gpr_children_receive_standardized_targets() -> None:
    pytest.importorskip("sklearn")
    problem = multi_objective_sphere_problem(2)
    objectives = np.array(
        [
            [5000.0, 0.020],
            [5200.0, 0.022],
            [5100.0, 0.018],
            [5400.0, 0.024],
        ]
    )
    archive = archive_with_columns(ARCHIVE_X, objectives)
    children = [RecordingGPR(), RecordingGPR()]
    manager = Single(PerObjective(children), targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(11)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    for child in children:
        seen = child.seen_y[0]
        assert seen.shape[1] == 1
        np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)
    assert prediction.quantities["objective"].value.shape == (2, 2)
    assert np.isfinite(prediction.value).all()


def test_post_fit_gpr_inner_receives_standardized_targets() -> None:
    pytest.importorskip("sklearn")
    problem = multi_objective_sphere_problem(1)
    objectives = np.array([[5000.0], [5300.0], [5600.0], [5100.0]])
    archive = archive_with_columns(ARCHIVE_X, objectives)
    inner = RecordingGPR()
    manager = Single(PostFitSurrogate(inner), targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(12)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    seen = inner.seen_y[0]
    np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)
    assert prediction.value.shape == (2, 1)
    assert np.isfinite(prediction.value).all()


def test_combined_objective_and_constraint_columns_are_scaled_separately() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    objectives = np.array([[5000.0], [5200.0], [5100.0], [5400.0]])
    constraints = np.array([[0.020], [0.024], [0.016], [0.028]])
    archive = archive_from_rows(ARCHIVE_X, f=objectives, g=constraints)
    model = RecordingScaledModel()
    manager = Single(model, targets=["f", "g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(13)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    seen = model.seen_y[0]
    assert seen.shape == (4, 2)
    np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        prediction.quantities["objective"].value,
        np.broadcast_to(objectives.mean(axis=0), (2, 1)),
    )
    np.testing.assert_allclose(
        prediction.quantities["constraint"].value,
        np.broadcast_to(constraints.mean(axis=0), (2, 1)),
    )


def test_per_objective_children_scale_combined_objective_and_constraint() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    objectives = np.array([[5000.0], [5200.0], [5100.0], [5400.0]])
    constraints = np.array([[0.020], [0.024], [0.016], [0.028]])
    archive = archive_from_rows(ARCHIVE_X, f=objectives, g=constraints)
    children = [RecordingScaledModel(), RecordingScaledModel()]
    manager = Single(PerObjective(children), targets=["f", "g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(15)):
        prediction = manager.predict(
            np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True
        )
    for child in children:
        seen = child.seen_y[0]
        np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        prediction.quantities["objective"].value,
        np.broadcast_to(objectives.mean(axis=0), (2, 1)),
    )
    np.testing.assert_allclose(
        prediction.quantities["constraint"].value,
        np.broadcast_to(constraints.mean(axis=0), (2, 1)),
    )


def test_checked_runtime_scales_per_objective_children_and_restores_units(
    checked_runtime: Any,
) -> None:
    children = [RecordingScaledModel(), RecordingScaledModel()]
    manager = Single(PerObjective(children), targets=["f"], rows=AllRows())
    optimizer = probe_optimizer(manager=manager, problem=probe_problem(2))
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager.surrogate
        seen = [np.array(child.seen_y[0], copy=True) for child in live.surrogates]
        values = np.array(
            runtime.optimizer.strategy.acquisition.seen[0]["value"], copy=True
        )
    for column in seen:
        np.testing.assert_allclose(column.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(column.std(axis=0), 1.0, atol=1e-12)
    assert values.shape[1] == 2
    assert not np.allclose(values, 0.0)


def test_multi_column_covariance_that_cannot_be_rescaled_is_refused() -> None:
    problem = multi_objective_sphere_problem(2)
    objectives = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    archive = archive_with_columns(ARCHIVE_X, objectives)
    manager = Single(JointScaledModel(), targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(14)),
        pytest.raises(ValidationError, match="cannot be rescaled"),
    ):
        manager.predict(np.array([[0.0, 0.0], [1.0, 1.0]]), archive, refit=True)


def test_candidate_or_custom_group_scope_refuses_accuracy_evaluator() -> None:
    evaluator = FixedAccuracyEvaluator(0.8)

    class OneFitScope(FitScope):
        one_fit = True

        def groups(self, data: Any) -> np.ndarray:
            return np.zeros(len(data.candidates), dtype=np.intp)

    with pytest.raises(ConfigurationError, match="accuracy_evaluator"):
        Single(
            _model(),
            targets=["f"],
            rows=Nearest(2),
            fit_scope="candidate",
            accuracy_evaluator=evaluator,
        )
    with pytest.raises(ConfigurationError, match="accuracy_evaluator"):
        Single(
            _model(),
            targets=["f"],
            fit_scope=AlternatingGroups(),
            accuracy_evaluator=evaluator,
        )
    scope = OneFitScope()
    manager = Single(
        _model(), targets=["f"], fit_scope=scope, accuracy_evaluator=evaluator
    )
    assert manager.fit_scope is scope
    assert manager.accuracy_evaluator is evaluator


def test_repeated_targets_are_refused_at_construction() -> None:
    for targets in (["f", "f"], ["g", "g"], ["f", "g", "f"]):
        with pytest.raises(ValidationError, match="must not repeat"):
            Single(_model(), targets=targets)


def test_fit_override_drops_inherited_independent_outputs() -> None:
    assert IndependentRecordingModel.independent_outputs is True
    assert getattr(OverridingFitModel, "independent_outputs", False) is False
    assert OverridingFitDeclaredModel.independent_outputs is True
    assert OverridingPredictModel.independent_outputs is True

    problem = multi_objective_sphere_problem(2)
    values = np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, 30.0], [4.0, np.inf]])
    archive = archive_with_columns(ARCHIVE_X, values)
    grouped = OverridingFitModel()
    manager = Single(grouped, targets=["f"], fit_scope=Shared())
    with standalone(manager, problem=problem, rng=np.random.default_rng(16)):
        manager.predict(np.array([[0.0, 0.0]]), archive, refit=True)
    assert len(grouped.seen_y) == 1
    assert grouped.seen_y[0].shape == (2, 2)

    declared = OverridingFitDeclaredModel()
    manager = Single(declared, targets=["f"], fit_scope=Shared())
    with standalone(manager, problem=problem, rng=np.random.default_rng(17)):
        manager.predict(np.array([[0.0, 0.0]]), archive, refit=True)
    assert len(declared.seen_y) == 2
    assert all(seen.shape == (3, 1) for seen in declared.seen_y)


def test_local_accuracy_fit_excludes_computed_constraint_columns() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=np.column_stack([100.0 + np.arange(4.0), -100.0 - np.arange(4.0)]),
    )
    seen: list[tuple[int, ...]] = []

    class RecordingColumns(RecordingScaledModel):
        def fit(self, train_x: Any, train_y: Any) -> None:
            seen.append(np.asarray(train_y).shape)
            super().fit(train_x, train_y)

    manager = Local(
        RecordingColumns(),
        KNNConstraintObjective(3),
        LOO(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(22)):
        manager.fit(archive)
    assert seen
    assert all(shape[-1] == 1 for shape in seen)

    computed_only = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            EqualityConstraint(lambda x: float(x[0]), computed=True),
        ],
    )
    computed_archive = _archive(
        x,
        f=np.sum(x**2, axis=1, keepdims=True),
        g=x[:, :1],
    )
    refused = Local(
        RecordingScaledModel(),
        KNNConstraintObjective(3),
        LOO(),
    )
    with (
        standalone(refused, problem=computed_only, rng=np.random.default_rng(23)),
        pytest.raises(ValidationError, match="computed"),
    ):
        refused.fit(computed_archive)


def test_custom_single_manager_can_read_computed_constraint_predictions(
    checked_runtime: Any,
) -> None:
    class Margin(Single):
        predicts = cast(
            Any,
            {"objective": "objective", "constraint": "constraint"},
        )
        provides_uncertainty = False

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            prediction = super().predict(candidates_x, archive, **options)
            prediction.quantities["constraint"].value[:] += 0.1
            return prediction

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]), computed=True)],
    )
    archive = _archive(
        ARCHIVE_X,
        ARCHIVE_F,
        np.array([[0.1], [0.2], [0.3], [0.4]]),
    )
    manager = Margin(_model(), targets=["f", "g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(31)):
        prediction = manager.predict(np.array([[0.25, 0.5]]), archive)
    assert "constraint" in prediction.quantities
    assert prediction.quantities["constraint"].value.shape == (1, 1)

    optimizer = Optimizer(
        problem,
        strategy=IndividualBased(0.5),
        surrogate=Margin(_model(), targets=["f", "g"], rows=AllRows()),
        initializer=LHS(8, 8),
        termination=max_fe(16),
    )
    with checked_runtime(optimizer, seed=31) as runtime:
        runtime.run()
        assert runtime.result().fe >= 16


def test_learned_and_computed_constraints_keep_a_constraint_prediction() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            InequalityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    archive = _archive(
        ARCHIVE_X,
        ARCHIVE_F,
        np.column_stack((ARCHIVE_X[:, 0], ARCHIVE_X[:, 1])),
    )
    manager = Single(_model(), targets=["f", "g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(32)):
        prediction = manager.predict(np.array([[0.25, 0.5]]), archive)
    constraint = prediction.quantities["constraint"]
    assert constraint.kind == "constraint"
    assert constraint.value.shape == (1, 2)
    assert np.isfinite(constraint.value[0, 0])
    np.testing.assert_allclose(constraint.value[0, 1], 0.5)


def test_shared_g_manager_with_only_computed_constraints_reports_empty_accuracy(
    monkeypatch: Any,
) -> None:
    from saealib.surrogate.training_set import G

    monkeypatch.setattr(G, "accuracy_target", True)
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            EqualityConstraint(lambda x: float(x[0] - x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = _archive(
        x,
        f=np.zeros((4, 1)),
        g=(x[:, 0] - x[:, 1])[:, None],
    )
    model = RecordingScaledModel()
    manager = Single(
        model,
        targets=["g"],
        rows=AllRows(),
        fit_scope=Shared(),
        accuracy_evaluator=LOO(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(36)):
        manager.fit(archive)
    assert manager.last_accuracy is not None
    assert manager.last_accuracy.metrics == {}
    assert manager.last_accuracy.n_samples == 0
    assert model.seen_y == []


def _archive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> Any:
    return archive_from_rows(x, f=f, g=g)
