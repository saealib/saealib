"""Integration checks for SingleSurrogateManager in the driven runtime."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
from _support.branch_templates import Caller
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import AuditedNearestRows
from _support.problems import (
    branch_sphere_problem,
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.run_copies import run_copy
from _support.strategy_builders import baseline_ga
from _support.surrogate_integration import (
    InPlaceRngModel,
    MixedEncoder,
    OutOfOrderSerialEvaluator,
    RefillingPreSelection,
    mixed_problem,
)

from saealib import (
    AsyncEvaluator,
    ConfigurationError,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    PerObjectiveSurrogate,
    PostFitSurrogate,
    PreSelectionStrategy,
    RandomInitializer,
    ReplaceComponent,
    load_preset,
    max_fe,
    max_gen,
    registry,
    save_preset,
    standalone,
)
from saealib.execution.driving import StepStatus
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.fit_scope import (
    PerCandidate,
    Shared,
)
from saealib.surrogate.manager import SingleSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.rows import NearestRows
from saealib.transform import (
    BoundsScaling,
    StandardScaling,
)


def _strategy(problem: Any, manager: Any, kind: str = "IB", **options: Any) -> Any:
    if kind == "IB":
        return IndividualBasedStrategy(
            0.1,
            algorithm=baseline_ga(problem),
            surrogate_manager=manager,
            **options,
        )
    if kind == "PS":
        return PreSelectionStrategy(
            6,
            2,
            algorithm=baseline_ga(problem),
            surrogate_manager=manager,
            **options,
        )
    return RefillingPreSelection(
        6,
        2,
        algorithm=baseline_ga(problem),
        surrogate_manager=manager,
        **options,
    )


def _optimizer(
    problem: Any, manager: Any, *, kind: str = "IB", fe: int = 16, **options: Any
) -> Optimizer:
    return Optimizer(
        problem,
        strategy=_strategy(problem, manager, kind, **options),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(fe),
    )


def _run_until_done(runtime: Any, limit: int = 30) -> list[Any]:
    statuses: list[Any] = []
    for _ in range(limit):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def _retry_run(
    checked_runtime: Any, failure: str | None
) -> tuple[tuple[np.ndarray, ...], list[str], int]:
    problem = optional_constraint_sphere_problem()
    model = InPlaceRngModel()
    if failure == "fit":
        model.gate.fit_failures = 1
    elif failure == "predict":
        model.gate.predict_failures = 1
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = _optimizer(problem, manager, kind="IB", fe=16)
    errors: list[str] = []
    with checked_runtime(optimizer, seed=3) as runtime:
        for _ in range(20):
            try:
                status = runtime.step()
            except RuntimeError as error:
                errors.append(str(error))
                continue
            if status is StepStatus.FINISHED:
                break
        archive = runtime.result().archive
        rows = len(archive)
        values = tuple(
            np.array(archive.get_array(name)[:rows], copy=True)
            for name in ("id", "x", "f", "g", "cv")
        )
        fits = int(runtime.optimizer.strategy.surrogate_manager.surrogate.fit_count)
    return values, errors, fits


@pytest.mark.parametrize("failure", ["fit", "predict"])
def test_failed_step_retry_matches_clean_run_with_in_place_model(
    checked_runtime: Any, failure: str
) -> None:
    clean, clean_errors, clean_fits = _retry_run(checked_runtime, None)
    failed, errors, failed_fits = _retry_run(checked_runtime, failure)
    assert clean_errors == []
    assert errors == [
        f"injected {failure} failure"
        if failure == "fit"
        else "injected prediction failure"
    ]
    assert clean_fits >= 1 and failed_fits == clean_fits
    for left, right in zip(clean, failed, strict=True):
        np.testing.assert_array_equal(left, right)


def test_branch_and_solve_run_child_single_managers(
    checked_runtime: Any,
) -> None:
    inner_problem = optional_constraint_sphere_problem()
    box: dict[str, Any] = {}

    def inner() -> Optimizer:
        return Optimizer(
            inner_problem,
            strategy=_strategy(
                inner_problem,
                SingleSurrogateManager(InPlaceRngModel(), targets=["f"]),
                kind="IB",
            ),
            initializer=LHSInitializer(6, 6),
            termination=max_fe(12),
        )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        copied = strategy.branch(strategy.inner, key="branch", problem=inner_problem)
        for _ in range(20):
            if copied.step_once() is StepStatus.FINISHED:
                break
        box["branch"] = (len(copied.observation.archive), copied.observation.fe)
        result = strategy.solve(
            strategy.inner,
            key="solve",
            problem=optional_constraint_sphere_problem(),
        )
        box["solve"] = (len(result.archive), result.fe)

    caller = Caller(action)
    caller.inner = inner()
    outer_problem = branch_sphere_problem(2)
    root = Optimizer(
        outer_problem,
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with checked_runtime(root, seed=3) as runtime:
        runtime.run()
    assert box["branch"][0] > 0 and box["branch"][1] > 0
    assert box["solve"][0] > 0 and box["solve"][1] > 0


def test_mixed_variables_encode_for_single_surrogate_manager(
    checked_runtime: Any,
) -> None:
    problem = mixed_problem()
    model = InPlaceRngModel()
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = Optimizer(
        problem,
        strategy=_strategy(problem, manager, kind="IB", feature_encoder=MixedEncoder()),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(20),
    )
    with checked_runtime(optimizer, seed=2) as runtime:
        result = runtime.run()
        live_model = runtime.optimizer.strategy.surrogate_manager.surrogate
        assert live_model.width == 5
        assert live_model.fit_count > 0
    assert len(result.archive) > 6


def test_mixed_variables_row_selector_distances_use_its_transform(
    checked_runtime: Any,
) -> None:
    problem = mixed_problem()
    manager = SingleSurrogateManager(
        InPlaceRngModel(),
        targets=["f"],
        rows=AuditedNearestRows(3).with_transform(x=StandardScaling()),
        fit_scope="candidate",
    )
    optimizer = _optimizer(
        problem, manager, kind="IB", fe=20, feature_encoder=MixedEncoder()
    )
    with checked_runtime(optimizer, seed=2) as runtime:
        result = runtime.run()
        rows = runtime.optimizer.strategy.surrogate_manager.rows
    assert isinstance(rows, AuditedNearestRows)
    assert rows.max_difference is not None
    assert rows.max_difference < 1e-12
    assert len(result.archive) > 6


def test_mixed_variables_row_selector_bounds_transform_is_refused() -> None:
    problem = mixed_problem()
    manager = SingleSurrogateManager(
        InPlaceRngModel(),
        targets=["f"],
        rows=NearestRows(3).with_transform(x=BoundsScaling()),
        fit_scope="candidate",
    )
    optimizer = _optimizer(
        problem, manager, kind="IB", fe=20, feature_encoder=MixedEncoder()
    )
    errors = [
        item for item in optimizer.diagnose() if item.code == "transform_not_applicable"
    ]
    assert len(errors) == 1
    assert "NearestRows" in errors[0].message
    assert "needs the bounds of the variables" in errors[0].message
    with (
        pytest.raises(ConfigurationError, match="needs the bounds of the variables"),
        optimizer.create_runtime(seed=2) as runtime,
    ):
        runtime.run()


def test_save_and_load_single_manager_spec_and_preset(
    checked_runtime: Any, tmp_path: Any
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = SingleSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        targets=["f", "g"],
        rows=NearestRows(3),
        fit_scope=PerCandidate(),
    )
    spec = registry.to_spec(manager)
    rebuilt = registry.build(spec)
    assert isinstance(rebuilt, SingleSurrogateManager)
    assert rebuilt.targets == ["f", "g"]
    assert rebuilt.rows.k == 3
    assert isinstance(rebuilt.fit_scope, PerCandidate)

    optimizer = _optimizer(problem, manager, kind="IB", fe=20)
    path = save_preset(optimizer, tmp_path / "single.yaml")
    loaded = Optimizer(problem, **load_preset(path))
    loaded_manager = loaded.strategy.surrogate_manager
    assert isinstance(loaded_manager, SingleSurrogateManager)
    assert loaded_manager.targets == ["f", "g"]
    assert loaded_manager.rows.k == 3
    assert isinstance(loaded_manager.fit_scope, PerCandidate)

    with checked_runtime(optimizer, seed=4) as first:
        first_result = first.run()
    with checked_runtime(loaded, seed=4) as second:
        second_result = second.run()
    first_archive = first_result.archive
    second_archive = second_result.archive
    assert len(first_archive) == len(second_archive)
    for name in ("x", "f", "g", "cv"):
        np.testing.assert_array_equal(
            first_archive.get_array(name)[: len(first_archive)],
            second_archive.get_array(name)[: len(second_archive)],
        )


def test_runtime_replacement_of_single_manager(checked_runtime: Any) -> None:
    problem = multi_objective_sphere_problem(1)
    initial = SingleSurrogateManager(
        InPlaceRngModel(), targets=["f"], fit_scope=Shared()
    )
    replacement = SingleSurrogateManager(
        InPlaceRngModel(offset=1.0),
        targets=["f"],
        rows=NearestRows(2),
        fit_scope="candidate",
    )
    optimizer = _optimizer(problem, initial, kind="PS", fe=20)
    with checked_runtime(optimizer, seed=5) as runtime:
        assert runtime.step() in (StepStatus.ADVANCED, StepStatus.WAITING)
        runtime.step()
        runtime.request(ReplaceComponent("strategy.surrogate_manager", replacement))
        _run_until_done(runtime)
        copied = run_copy(runtime, replacement)
        live = runtime.optimizer.strategy.surrogate_manager
        assert live is copied
        assert live.targets == ["f"]
        assert isinstance(live.rows, NearestRows)
        assert live.rows.k == 2
        assert isinstance(live.fit_scope, PerCandidate)
        assert len(runtime.result().archive) > 8


def test_actual_parallel_requests_complete_out_of_order(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    model = InPlaceRngModel()
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = _optimizer(problem, manager, kind="ASYNC", fe=24)
    inner = OutOfOrderSerialEvaluator()
    evaluator = AsyncEvaluator(inner, max_workers=2)
    try:
        with checked_runtime(optimizer, seed=3, evaluator=evaluator) as runtime:
            for _ in range(300):
                status = runtime.step()
                if status is StepStatus.FINISHED:
                    break
                time.sleep(0.002)
            else:
                raise AssertionError("the asynchronous run did not finish")
            result = runtime.result()
            live_model = runtime.optimizer.strategy.surrogate_manager.surrogate
            assert live_model.fit_count > 0
    finally:
        evaluator.close()
    assert inner.submissions >= 2
    assert inner.completion_order[:2] == [1, 0]
    assert len(result.archive) > 8


def test_per_objective_children_run_through_single_manager(
    checked_runtime: Any,
) -> None:
    problem = multi_objective_sphere_problem(2)
    model = PerObjectiveSurrogate([InPlaceRngModel(), InPlaceRngModel(offset=1.0)])
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = _optimizer(problem, manager, kind="IB", fe=20)
    with checked_runtime(optimizer, seed=6) as runtime:
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager.surrogate
        assert [child.fit_count for child in live.surrogates] == [
            live.surrogates[0].fit_count,
            live.surrogates[1].fit_count,
        ]
        assert all(child.fit_count > 0 for child in live.surrogates)
    assert len(result.archive) > 8
    assert np.isfinite(result.archive.get_array("f")[: len(result.archive)]).all()


def test_post_fit_child_runs_through_single_manager(checked_runtime: Any) -> None:
    problem = optional_constraint_sphere_problem()
    hooks: list[int] = []

    def hook(train_x: Any, train_y: Any, rng: Any) -> None:
        del train_x, rng
        hooks.append(len(train_y))

    model = PostFitSurrogate(InPlaceRngModel(), hooks=(hook,))
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = _optimizer(problem, manager, kind="PS", fe=20)
    with checked_runtime(optimizer, seed=7) as runtime:
        result = runtime.run()
    assert len(hooks) >= 1
    assert len(result.archive) > 8
    assert np.isfinite(result.archive.get_array("f")[: len(result.archive)]).all()


def test_previous_learned_result_is_unchanged_after_refit() -> None:
    problem = optional_constraint_sphere_problem()
    archive_a = archive_from_rows(
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        f=np.array([[1.0], [2.0], [3.0]]),
    )
    archive_b = archive_from_rows(
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        f=np.array([[10.0], [20.0], [30.0]]),
    )
    model = InPlaceRngModel()
    manager = SingleSurrogateManager(model, targets=["f"], fit_scope=Shared())
    query = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(10)):
        manager.fit(archive_a)
        old_learned = manager._learned
        old_values = old_learned(query)[0].copy()
        manager.fit(archive_b)
        live_state = model._state.copy()
        new_values = manager._learned(query)[0].copy()
        assert not np.allclose(old_values, new_values)
        restored = old_learned(query)[0]
        np.testing.assert_allclose(restored, old_values)
        np.testing.assert_array_equal(model._state, live_state)
        predicted = manager.predict(query, archive_b, refit=False)
        np.testing.assert_allclose(predicted.value, new_values)
        np.testing.assert_array_equal(model._state, live_state)


def _archive_of_run(
    checked_runtime: Any, problem: Any, model: Any, *, kind: str = "IB", seed: int = 3
) -> tuple[tuple[np.ndarray, ...], list[str]]:
    manager = SingleSurrogateManager(model, targets=["f"])
    optimizer = _optimizer(problem, manager, kind=kind, fe=16)
    errors: list[str] = []
    with checked_runtime(optimizer, seed=seed) as runtime:
        for _ in range(20):
            try:
                status = runtime.step()
            except RuntimeError as error:
                errors.append(str(error))
                continue
            if status is StepStatus.FINISHED:
                break
        archive = runtime.result().archive
        rows = len(archive)
        values = tuple(
            np.array(archive.get_array(name)[:rows], copy=True)
            for name in ("x", "f", "g", "cv")
        )
    return values, errors


def test_failed_step_retry_with_post_fit_child(checked_runtime: Any) -> None:
    hooks: list[int] = []

    def hook(train_x: Any, train_y: Any, rng: Any) -> None:
        del train_x, rng
        hooks.append(len(train_y))

    problem = optional_constraint_sphere_problem()
    clean_inner = InPlaceRngModel()
    clean_model = PostFitSurrogate(clean_inner, hooks=(hook,))
    clean_values, clean_errors = _archive_of_run(checked_runtime, problem, clean_model)
    failed_inner = InPlaceRngModel()
    failed_model = PostFitSurrogate(failed_inner, hooks=(hook,))
    failed_inner.gate.fit_failures = 1
    failed_values, errors = _archive_of_run(checked_runtime, problem, failed_model)
    assert clean_errors == []
    assert errors == ["injected fit failure"]
    for left, right in zip(clean_values, failed_values, strict=True):
        np.testing.assert_array_equal(left, right)
    assert len(hooks) >= 2


def test_failed_step_retry_with_per_objective_children(checked_runtime: Any) -> None:
    problem = multi_objective_sphere_problem(2)

    clean_children = [InPlaceRngModel(), InPlaceRngModel(offset=1.0)]
    clean_model = PerObjectiveSurrogate(clean_children)
    clean_values, clean_errors = _archive_of_run(checked_runtime, problem, clean_model)
    failed_children = [InPlaceRngModel(), InPlaceRngModel(offset=1.0)]
    failed_model = PerObjectiveSurrogate(failed_children)
    failed_children[0].gate.predict_failures = 1
    failed_values, errors = _archive_of_run(checked_runtime, problem, failed_model)
    assert clean_errors == []
    assert errors == ["injected prediction failure"]
    for left, right in zip(clean_values, failed_values, strict=True):
        np.testing.assert_array_equal(left, right)
