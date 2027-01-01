"""Target columns keep their problem objective numbers regardless of order."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    IndependentRecordingModel,
    PostFitRecordingModel,
    RecordingScaledModel,
    archive_with_columns,
)
from _support.problems import optional_constraint_sphere_problem
from _support.surrogate_fixtures import FixedAccuracyEvaluator

from saealib import (
    HeldOutAccuracyEvaluator,
    InequalityConstraint,
    LOOAccuracyEvaluator,
    Problem,
    standalone,
)
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import SklearnGPRSurrogate
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    SingleSurrogateManager,
)
from saealib.surrogate.rows import AllRows
from saealib.surrogate.training_set import ConstraintObjectiveSet
from saealib.transform import StandardScaling

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
F = np.array([[10.0, 1000.0], [20.0, 2000.0], [30.0, 3000.0], [40.0, 4000.0]])
G = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0], [4.0, 400.0]])


def _two_and_two_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(x[0]), float(x[1])]),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0] - 1.5)),
            InequalityConstraint(lambda x: float(x[1] - 1.5)),
        ],
    )


def _archive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> Archive:
    matrix = np.asarray(x, dtype=float)
    objectives = np.asarray(f, dtype=float)
    constraints = np.asarray(g, dtype=float)
    attrs = [
        PopulationAttribute("x", np.float64, (matrix.shape[1],)),
        PopulationAttribute("f", np.float64, (objectives.shape[1],)),
        PopulationAttribute("g", np.float64, (constraints.shape[1],)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    archive = Archive(attrs, init_capacity=len(matrix) + 4)
    for index in range(len(matrix)):
        archive.add(
            x=matrix[index],
            f=objectives[index],
            g=constraints[index],
            cv=0.0,
        )
    return archive


def _standardized(values: np.ndarray) -> np.ndarray:
    return (values - values.mean(axis=0)) / values.std(axis=0)


def test_column_transform_follows_problem_objective_for_each_target_order() -> None:
    problem = _two_and_two_problem()
    archive = _archive(X, F, G)
    candidates = np.array([[0.0, 0.0], [1.0, 1.0]])
    predictions: dict[tuple[str, ...], Any] = {}
    for order in (("f", "g"), ("g", "f")):
        model = RecordingScaledModel().with_transform(f=StandardScaling(columns=(0,)))
        manager = SingleSurrogateManager(model, targets=list(order), rows=AllRows())
        with standalone(manager, problem=problem, rng=np.random.default_rng(0)):
            predictions[order] = manager.predict(candidates, archive, refit=True)
        seen = model.seen_y[0]
        f0 = _standardized(F[:, :1])
        if order == ("f", "g"):
            expected = np.column_stack([f0, F[:, 1:], G])
        else:
            expected = np.column_stack([G, f0, F[:, 1:]])
        np.testing.assert_allclose(seen, expected)
    for channel in ("objective", "constraint"):
        np.testing.assert_allclose(
            predictions[("f", "g")].channels[channel].value,
            predictions[("g", "f")].channels[channel].value,
        )
    np.testing.assert_allclose(
        predictions[("f", "g")].channels["objective"].value,
        np.broadcast_to(F.mean(axis=0), (2, 2)),
    )
    np.testing.assert_allclose(
        predictions[("f", "g")].channels["constraint"].value,
        np.broadcast_to(G.mean(axis=0), (2, 2)),
    )


def test_constraint_only_targets_apply_unrestricted_transforms_to_all_columns() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(X, f=F[:, :1], g=G[:, :1])
    model = RecordingScaledModel()
    manager = SingleSurrogateManager(model, targets=["g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(1)):
        manager.fit(archive)
    seen = model.seen_y[0]
    np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)

    class BareRecorder(RecordingScaledModel):
        default_transform: ClassVar = {}

    bare = BareRecorder().with_transform(f=StandardScaling())
    manager = SingleSurrogateManager(bare, targets=["g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(2)):
        manager.fit(archive)
    seen = bare.seen_y[0]
    np.testing.assert_allclose(seen.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(seen.std(axis=0), 1.0, atol=1e-12)


def test_training_set_constraint_rows_remain_unscaled() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(X, f=F[:, :1], g=G[:, :1])
    model = RecordingScaledModel()
    manager = GlobalSurrogateManager(model, ConstraintObjectiveSet())
    with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
        manager.fit(archive)
    seen = model.seen_y[0]
    np.testing.assert_allclose(seen, G[:, :1])


def test_split_learning_groups_map_columns_to_problem_objective_numbers() -> None:
    problem = Problem(
        func=lambda x: np.asarray([float(x[0]), float(x[1])]),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )
    f = np.array([[np.nan, 10.0], [np.nan, 20.0], [30.0, np.nan], [40.0, np.nan]])
    g = np.array([[1.0], [2.0], [3.0], [4.0]])
    archive = _archive(X, f, g)
    model = IndependentRecordingModel().with_transform(f=StandardScaling(columns=(1,)))
    manager = SingleSurrogateManager(model, targets=["g", "f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        manager.fit(archive)
    groups = [array.ravel() for array in model.seen_y]
    assert len(groups) == 3
    assert any(
        group.shape == (4,) and np.allclose(group, [1.0, 2.0, 3.0, 4.0])
        for group in groups
    )
    assert any(
        group.shape == (2,) and np.allclose(group, [30.0, 40.0]) for group in groups
    )
    assert any(
        group.shape == (2,) and np.allclose(group, [-1.0, 1.0]) for group in groups
    )


def _accuracy_archive() -> tuple[Problem, Archive]:
    problem = _two_and_two_problem()
    xs = np.array([[i * 0.1, j * 0.1] for i in range(4) for j in range(3)])
    f = np.column_stack(
        [
            5000.0 + 1000.0 * xs[:, 0] + 50.0 * xs[:, 1],
            0.02 + 0.005 * xs[:, 1],
        ]
    )
    g = np.column_stack([50.0 + 20.0 * xs[:, 0], 0.5 + 0.1 * xs[:, 1]])
    return problem, _archive(xs, f, g)


@pytest.mark.parametrize("targets", [["f"], ["f", "g"], ["g", "f"]])
def test_accuracy_is_measured_only_on_objective_targets_in_any_order(
    targets: list[str],
) -> None:
    problem, archive = _accuracy_archive()
    model = SklearnGPRSurrogate(optimizer=None, random_state=0)
    manager = SingleSurrogateManager(
        model,
        targets=targets,
        rows=AllRows(),
        accuracy_evaluator=LOOAccuracyEvaluator(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        manager.fit(archive)
        prediction = manager.predict(
            np.array([[0.0, 0.0], [0.1, 0.2]]), archive, refit=False
        )
    accuracy = manager.last_accuracy
    assert accuracy is not None
    assert accuracy.n_samples == len(archive)
    assert accuracy.metrics["spearman"] > 0.9
    assert np.isfinite(prediction.channels["objective"].value).all()
    if targets != ["f"]:
        assert np.isfinite(prediction.channels["constraint"].value).all()


def test_accuracy_and_predictions_do_not_depend_on_target_order() -> None:
    problem, archive = _accuracy_archive()
    candidates = np.array([[0.0, 0.0], [0.1, 0.2]])
    results = {}
    for order in (["f", "g"], ["g", "f"]):
        model = SklearnGPRSurrogate(optimizer=None, random_state=0)
        manager = SingleSurrogateManager(
            model,
            targets=order,
            rows=AllRows(),
            accuracy_evaluator=LOOAccuracyEvaluator(),
        )
        with standalone(manager, problem=problem, rng=np.random.default_rng(6)):
            manager.fit(archive)
            prediction = manager.predict(candidates, archive, refit=False)
        results[tuple(order)] = (manager.last_accuracy, prediction)
    first, second = results[("f", "g")], results[("g", "f")]
    assert first[0] is not None and second[0] is not None
    assert first[0].n_samples == second[0].n_samples
    for metric, value in first[0].metrics.items():
        assert second[0].metrics[metric] == pytest.approx(value, rel=1e-12, abs=1e-12)
    for channel in ("objective", "constraint"):
        np.testing.assert_allclose(
            first[1].channels[channel].value,
            second[1].channels[channel].value,
        )


def _missing_accuracy_archive() -> tuple[Problem, Archive, np.ndarray, np.ndarray]:
    problem = _two_and_two_problem()
    xs = np.array([[i * 0.1, j * 0.1] for i in range(4) for j in range(3)])
    f = np.column_stack(
        [
            5000.0 + 1000.0 * xs[:, 0] + 50.0 * xs[:, 1],
            0.02 + 0.005 * xs[:, 1],
        ]
    )
    f[0, 0] = np.nan
    f[5, 1] = np.nan
    f[6, 1] = np.nan
    g = np.column_stack([50.0 + 20.0 * xs[:, 0], 0.5 + 0.1 * xs[:, 1]])
    held_x = np.array(
        [[-0.1, -0.1], [0.4, 0.2], [0.8, 0.5], [-0.4, 0.7], [0.2, 0.9], [0.6, -0.2]]
    )
    held_y = np.column_stack(
        [
            5000.0 + 1000.0 * held_x[:, 0] + 50.0 * held_x[:, 1],
            0.02 + 0.005 * held_x[:, 1],
        ]
    )
    return problem, _archive(xs, f, g), held_x, held_y


def test_accuracy_on_missing_targets_uses_common_rows_in_every_order() -> None:
    problem, archive, held_x, held_y = _missing_accuracy_archive()
    evaluators = [
        ("loo", lambda: LOOAccuracyEvaluator()),
        ("held", lambda: HeldOutAccuracyEvaluator(held_x, held_y)),
    ]
    for name, make_evaluator in evaluators:
        results: dict[tuple[str, ...], Any] = {}
        for order in (("f",), ("f", "g"), ("g", "f")):
            manager = SingleSurrogateManager(
                SklearnGPRSurrogate(optimizer=None, random_state=0),
                targets=list(order),
                rows=AllRows(),
                accuracy_evaluator=make_evaluator(),
            )
            with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
                manager.fit(archive)
            assert manager.last_accuracy is not None
            results[order] = manager.last_accuracy
        baseline = results[("f",)]
        assert baseline.n_samples == 9
        for order, accuracy in results.items():
            assert accuracy.n_samples == baseline.n_samples, (name, order)
            assert accuracy.metrics.keys() == baseline.metrics.keys()
            for metric, value in baseline.metrics.items():
                assert accuracy.metrics[metric] == pytest.approx(
                    value, rel=1e-12, abs=1e-12
                ), (name, order, metric)


def test_no_common_objective_rows_reports_empty_accuracy() -> None:
    problem = _two_and_two_problem()
    full = archive_with_columns(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    split = archive_with_columns(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[1.0, np.nan], [np.nan, 2.0]]),
    )
    manager = SingleSurrogateManager(
        IndependentRecordingModel(),
        targets=["f"],
        rows=AllRows(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.8),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(7)):
        manager.fit(full)
        assert manager.last_accuracy is not None
        assert manager.last_accuracy.n_samples == 2
        manager.fit(split)
    assert manager.last_accuracy is not None
    assert manager.last_accuracy.metrics == {}
    assert manager.last_accuracy.n_samples == 0


def test_relearning_for_accuracy_calls_post_fit_like_the_first_fit() -> None:
    problem, archive = _accuracy_archive()
    model = PostFitRecordingModel()
    manager = SingleSurrogateManager(
        model,
        targets=["f", "g"],
        rows=AllRows(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.5),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(8)):
        manager.fit(archive)
    assert model.fit_columns == [4, 2]
    assert model.post_fit_columns == model.fit_columns


def test_no_objective_columns_reports_empty_accuracy() -> None:
    problem = Problem(
        func=lambda x: np.empty(0),
        dim=2,
        n_obj=0,
        direction=np.empty(0),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    archive = archive_with_columns(np.array([[0.0, 0.0], [1.0, 1.0]]), np.empty((2, 0)))
    manager = SingleSurrogateManager(
        RecordingScaledModel().with_transform(f=None),
        targets=["f"],
        rows=AllRows(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.8),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(9)):
        manager.fit(archive)
    assert manager.last_accuracy is not None
    assert manager.last_accuracy.metrics == {}
    assert manager.last_accuracy.n_samples == 0
