"""Short-lived inner optimizations with a given evaluator."""

from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller, branch_template, run_branch_template
from _support.counting import CountingList, CountingSet
from _support.problems import branch_sphere_problem, shifted_maximise_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.strategy_nodes import ScriptedStrategy

from saealib import Problem, RandomInitializer, SerialEvaluator, max_fe, max_gen
from saealib.callback import (
    PostAskEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunStartEvent,
)
from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.component.position import Position
from saealib.diagnostics import DIAGNOSTIC_CODES
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution import _branch as branch_module
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.population import Population
from saealib.problem import ProblemView
from saealib.space import PermutationSpace
from saealib.space.representation import RepresentationSpec
from saealib.strategies import OptimizationStrategy


class _Holder(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, child: Optimizer) -> None:
        self.child = child

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.child.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population


@runtime_parameters("shift")
class _ParamsStrategy(ScriptedStrategy):
    def __init__(self, n: int = 1) -> None:
        super().__init__(n=n)
        self.shift = 0.0


def test_solve_maximizes_acquisition_with_given_evaluator() -> None:
    inner_problem = shifted_maximise_sphere_problem()
    inner = branch_template(2, 2)
    results: list[Any] = []
    calls = {"n": 0}

    def score(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([-float(np.sum((np.asarray(x, dtype=float) - 0.25) ** 2))])

    scored = branch_sphere_problem(2, direction=1.0, func=score)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner,
                    key="acquisition",
                    problem=scored,
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        statuses = drive_to_finish(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        assert len(results) == 1
        result = results[0]
        x = result.archive.get_array("x")[: len(result.archive)]
        f = result.archive.get_array("f")[: len(result.archive), 0]
        expected = np.array(
            [-float(np.sum((np.asarray(v, dtype=float) - 0.25) ** 2)) for v in x]
        )
        np.testing.assert_allclose(f, expected)
        assert np.isfinite(f).all()
        assert result.fe == len(x) > 0
        assert result.problem is not inner_problem
        assert result.problem.n_obj == 1
        assert result.finish_reason == "termination"
        assert runtime.ledger.charged == 1
        assert calls["n"] >= result.fe
    finally:
        runtime.close()


def test_branch_compare_with_common_matches_streams_independently() -> None:
    def run_pair() -> tuple[Any, ...]:
        results: list[Any] = []
        templates = {"left": branch_template(2, 2), "right": branch_template(2, 2)}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                results.append(
                    strategy.solve(
                        strategy.left,
                        key="left",
                        common="pair",
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )
                results.append(
                    strategy.solve(
                        strategy.right,
                        key="right",
                        common="pair",
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"left": templates["left"], "right": templates["right"]},
            generations=1,
        )
        try:
            drive_to_finish(runtime)
            return tuple(
                (
                    r.archive.get_array("x")[: len(r.archive)].tolist(),
                    r.archive.get_array("f")[: len(r.archive)].tolist(),
                    r.fe,
                )
                for r in results
            )
        finally:
            runtime.close()

    left, right = run_pair()
    assert left == right

    single: list[Any] = []
    inner = branch_template(2, 2)

    def action_single(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            single.append(
                strategy.solve(
                    strategy.inner,
                    key="left",
                    common="pair",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action_single, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        drive_to_finish(runtime)
        r = single[0]
        assert (
            r.archive.get_array("x")[: len(r.archive)].tolist(),
            r.archive.get_array("f")[: len(r.archive)].tolist(),
            r.fe,
        ) == left
    finally:
        runtime.close()


def test_trust_region_branch_uses_narrower_bounds_each_step() -> None:
    bounds = [(1.0, 1.5), (0.5, 1.0), (0.0, 0.5)]
    results: list[Any] = []
    seen_bounds: list[tuple[float, float]] = []
    inner = branch_template(1, 2, vary=False)

    def action(strategy: Caller, progress: Any) -> None:
        if 1 <= progress.step <= 3:
            lb, ub = bounds[progress.step - 1]
            problem = branch_sphere_problem(
                2,
                direction=1.0,
                func=lambda x: np.array([-float(np.sum(np.asarray(x) ** 2))]),
                lb=[lb] * 2,
                ub=[ub] * 2,
            )
            result = strategy.solve(
                strategy.inner,
                key=f"tr-{progress.step}",
                problem=problem,
                evaluator=SerialEvaluator(),
            )
            results.append(result)
            seen_bounds.append((lb, ub))
            x = result.archive.get_array("x")[: len(result.archive)]
            assert np.all(x >= lb - 1e-12) and np.all(x <= ub + 1e-12)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=3
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 3
        assert seen_bounds == bounds
        widths = [
            r.archive.get_array("x")[: len(r.archive)].max(axis=0)
            - r.archive.get_array("x")[: len(r.archive)].min(axis=0)
            for r in results
        ]
        assert all(np.all(w > 0) for w in widths)
    finally:
        runtime.close()


def test_evaluator_overriding_submit_is_refused_before_evaluation() -> None:
    calls = {"n": 0}

    class Overriding(SerialEvaluator):
        def submit(self, request: Any, problem: Any) -> Any:
            calls["n"] += 1
            return super().submit(request, problem)

    inner = branch_template(1, 1)
    evaluator = Overriding()

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="k",
                problem=shifted_maximise_sphere_problem(),
                evaluator=evaluator,
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError, match="overriding submit") as info:
            runtime.step()
        assert "submit" in str(info.value)
        assert calls["n"] == 0
    finally:
        runtime.close()


def test_duplicate_key_in_one_step_is_refused_and_next_step_reuses_it() -> None:
    inner = branch_template(1, 1)
    external: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="same",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
        elif progress.step == 2:
            strategy.solve(
                strategy.inner,
                key="same",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            try:
                strategy.solve(
                    strategy.inner,
                    key="same",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            except ConfigurationError as error:
                external["duplicate"] = str(error)
        elif progress.step == 3:
            other = strategy.other
            strategy.solve(
                strategy.inner,
                key="shared-name",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            strategy.solve(
                other,
                key="shared-name",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            strategy.solve(
                strategy.inner,
                key="another",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"inner": inner, "other": branch_template(1, 1)},
        generations=3,
    )
    try:
        drive_to_finish(runtime)
        assert "same" in external["duplicate"]
        assert "strategy.inner" in external["duplicate"]
    finally:
        runtime.close()


def test_templates_at_different_positions_and_keys_use_independent_streams() -> None:
    def run(common: Any) -> tuple[Any, Any]:
        results: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                results.append(
                    strategy.solve(
                        strategy.left,
                        key="a",
                        common=common,
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )
                results.append(
                    strategy.solve(
                        strategy.right,
                        key="b",
                        common=common,
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"left": branch_template(1, 2), "right": branch_template(1, 2)},
            generations=1,
        )
        try:
            drive_to_finish(runtime)
            return tuple(
                r.archive.get_array("x")[: len(r.archive)].tolist() for r in results
            )
        finally:
            runtime.close()

    assert run("pair")[0] == run("pair")[1]
    assert run(None)[0] != run(None)[1]


def test_same_template_different_keys_without_common_differ() -> None:
    results: list[Any] = []
    inner = branch_template(1, 2)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            for key in ("left", "right"):
                results.append(
                    strategy.solve(
                        strategy.inner,
                        key=key,
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        drive_to_finish(runtime)
        left = results[0].archive.get_array("x")[: len(results[0].archive)]
        right = results[1].archive.get_array("x")[: len(results[1].archive)]
        assert left.tolist() != right.tolist()
    finally:
        runtime.close()


def test_explicit_component_seed_matches_across_branch_keys_and_derived_differs() -> (
    None
):
    class DrawingStrategy(ScriptedStrategy):
        def __init__(self) -> None:
            super().__init__(n=1)
            self.draws: list[list[float]] = []

        def _propose(self, population: Any, limit: Any) -> Any:
            self.draws.append([float(value) for value in self.rng.random(4)])
            return super()._propose(population, limit)

    def run(seeded: bool) -> tuple[list[list[float]], list[list[float]]]:
        strategy = DrawingStrategy()
        if seeded:
            strategy.seed = 5
        template = Optimizer(
            strategy=strategy,
            initializer=RandomInitializer(1, 1, seed=33),
            termination=max_gen(2),
        )
        seen: list[list[list[float]]] = []

        def action(caller: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            for key in ("left", "right"):
                copied = caller.branch(
                    caller.tmpl,
                    key=key,
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
                while copied.step_once() is not StepStatus.FINISHED:
                    pass
                seen.append(list(copied.strategy.draws))

        runtime, _, _, _ = run_branch_template(
            action, branch_sphere_problem(2), attrs={"tmpl": template}, generations=1
        )
        try:
            drive_to_finish(runtime)
        finally:
            runtime.close()
        return seen[0], seen[1]

    seeded_left, seeded_right = run(True)
    assert seeded_left and seeded_left == seeded_right
    expected = (
        np.random.default_rng(5)
        .random(4 * len(seeded_left))
        .reshape(4 * len(seeded_left))
    )
    np.testing.assert_array_equal(np.asarray(seeded_left).reshape(-1), expected)
    omitted_left, omitted_right = run(False)
    assert omitted_left and omitted_left != omitted_right


def test_released_branch_refuses_advance_and_keeps_observation_readable() -> None:
    inner = branch_template(3, 2)
    saved: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            run = strategy.branch(
                strategy.inner,
                key="held",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            assert run.step_once() is StepStatus.ADVANCED
            saved["handle"] = run
            saved["observation"] = run.observation

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        drive_to_finish(runtime)
        handle = saved["handle"]
        observation = saved["observation"]
        assert observation.step == 0
        assert len(observation.archive) == 2
        with pytest.raises(ConfigurationError, match="step that created") as info:
            handle.step_once()
        assert "not bound" in str(info.value)
        with pytest.raises(ConfigurationError, match="step that created"):
            handle.observation
        with pytest.raises(ConfigurationError, match="not bound"):
            handle.strategy.rng
        assert observation.step == 0
        assert len(observation.archive) == 2
        assert observation.archive.get_array("x")[:2].shape == (2, 2)
    finally:
        runtime.close()


def test_cleanup_releases_template_copy_and_leaves_run_streams_and_ledger() -> None:
    inner = branch_template(1, 2)
    external: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            run = strategy.branch(
                strategy.inner,
                key="weak",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            external["weak"] = weakref.ref(run)
            external["observation"] = run.observation
            run.step_once()

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        runtime.step()
        streams_before = runtime.streams.export_state()
        charged_before = runtime.ledger.charged
        runtime.step()
        observation = external.pop("observation")
        assert observation.archive.get_array("x").shape[1] == 2
        assert observation.tree.root_position == Position.parse("strategy.inner")
        del observation
        gc.collect()
        assert external["weak"]() is None
        assert runtime.streams.export_state() == streams_before
        assert runtime.ledger.charged == charged_before
        assert runtime.tree is not None
    finally:
        runtime.close()


def test_solve_unbinds_copied_components_before_returning() -> None:
    captured: list[Any] = []

    class Capture(ScriptedStrategy):
        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            captured.append(self)
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

    inner = Optimizer(
        strategy=Capture(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="unbind",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    enabled = gc.isenabled()
    gc.disable()
    try:
        runtime, _, _, _ = run_branch_template(
            action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
        )
        try:
            runtime.step()
            runtime.step()
            assert len(captured) == 1
            with pytest.raises(ConfigurationError, match="not bound"):
                captured[0].rng
            with pytest.raises(ConfigurationError, match="not bound"):
                captured[0].problem
        finally:
            runtime.close()
    finally:
        if enabled:
            gc.enable()


def test_template_with_max_fe_and_no_problem_is_legal_and_narrow_bounds_run() -> None:
    inner = Optimizer(
        strategy=ScriptedStrategy(n=2, vary=False),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(2),
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner,
                    key="budget",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        drive_to_finish(runtime)
        assert results[0].fe == 2
        assert results[0].finish_reason in {"termination", "empty_proposal"}
    finally:
        runtime.close()


def test_template_point_and_value_changes_are_copied_committed_not_pending() -> None:
    @runtime_parameters("shift")
    class ShiftStrategy(ScriptedStrategy):
        def __init__(self, shift: float = 0.0) -> None:
            super().__init__(n=1)
            self.shift = shift

    inner = Optimizer(
        strategy=ShiftStrategy(0.0),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    seen: list[float] = []
    external: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            if progress.step == 1:
                inner_strategy = strategy.inner.strategy
                assert inner_strategy is not None
                inner_strategy.pending.shift = 2.5
            result = strategy.solve(
                strategy.inner,
                key="copy",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            inner_strategy = strategy.inner.strategy
            assert inner_strategy is not None
            seen.append(float(inner_strategy.shift))
            external[progress.step] = result

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        runtime.step()
        runtime.step()
        assert inner.strategy.shift == 0.0
        runtime.step()
        assert inner.strategy.shift == 2.5
        assert seen == [0.0, 2.5]
    finally:
        runtime.close()


def test_template_problem_test_and_run_ledger_refusal() -> None:
    outer = branch_sphere_problem(2)
    derived = outer.derive()
    unrelated = branch_sphere_problem(2, func=outer.func)
    inner = branch_template(1, 1)
    external: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            for name, problem in (
                ("same", None),
                ("derived", derived),
                ("unrelated", unrelated),
            ):
                try:
                    strategy.solve(
                        strategy.inner,
                        key=name,
                        problem=problem,
                        evaluator=SerialEvaluator(),
                    )
                except ConfigurationError as error:
                    external[name] = str(error)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert set(external) == {"same", "derived", "unrelated"}
        assert runtime.ledger.charged == 1
        assert inner.observation.finish_reason is None
    finally:
        runtime.close()


def test_template_component_checked_against_branch_problem_at_creation() -> None:
    class VectorStrategy(ScriptedStrategy):
        _representation_requirement = RepresentationSpec(kind="vector")

    inner = Optimizer(
        strategy=VectorStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    permutation = branch_sphere_problem(2, space=PermutationSpace(2), func=lambda x: x)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="bad",
                problem=permutation,
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError, match="representation") as info:
            runtime.step()
        assert any(
            "strategy" in str(diagnostic.path) for diagnostic in info.value.diagnostics
        )
    finally:
        runtime.close()


def test_template_advanced_as_child_is_refused() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    external: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.child.step_once()
            try:
                strategy.solve(
                    strategy.child,
                    key="copy",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            except ConfigurationError as error:
                external["error"] = str(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"child": child}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert "advanced" in external["error"]
        assert "strategy.child" in external["error"]
    finally:
        runtime.close()


def test_branch_outside_role_and_in_callback_is_refused() -> None:
    inner = branch_template(1, 1)
    caller = Caller(lambda strategy, progress: None)
    caller.inner = inner
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=4
    )
    external: dict[str, Any] = {}
    try:
        with pytest.raises(ConfigurationError, match="initialize, propose") as info:
            caller.branch(
                inner,
                key="x",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
        assert "strategy" in str(info.value)

        def on_start(event: Any) -> None:
            try:
                caller.branch(
                    inner,
                    key="x",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            except ConfigurationError as error:
                external["callback"] = str(error)

        runtime.callbacks.register(RunStartEvent, on_start)
        runtime.run()
        assert "initialize, propose" in external["callback"]
    finally:
        runtime.close()


def test_function_exception_retries_streams_and_keeps_counts() -> None:
    failure = RuntimeError("inner evaluation failed")

    def run(fail: bool) -> tuple[Any, dict[str, Any], Any]:
        state = {"count": 0, "raised": False}

        def score(x: Any) -> np.ndarray:
            state["count"] += 1
            if fail and not state["raised"] and state["count"] >= 2:
                state["raised"] = True
                raise failure
            return np.array([-float(np.sum(np.asarray(x, dtype=float) ** 2))])

        given = branch_sphere_problem(2, direction=1.0, func=score)
        results: list[Any] = []
        inner = branch_template(1, 2)

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                results.append(
                    strategy.solve(
                        strategy.inner,
                        key="retry",
                        problem=given,
                        evaluator=SerialEvaluator(),
                    )
                )

        runtime, _, _, _ = run_branch_template(
            action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
        )
        raised: Any = None
        try:
            runtime.step()
            if fail:
                try:
                    runtime.step()
                except BaseException as error:
                    raised = error
                assert raised is failure
                runtime.step()
            else:
                runtime.step()
            assert len(results) == 1
            return results[0], state, raised
        finally:
            runtime.close()

    clean, clean_state, clean_raised = run(False)
    failed, failed_state, raised = run(True)
    assert clean_raised is None and raised is failure
    assert clean.fe == 4
    assert failed.fe == 6
    assert (
        failed.archive.get_array("x")[: len(failed.archive)].tolist()
        == clean.archive.get_array("x")[: len(clean.archive)].tolist()
    )
    assert (
        failed.archive.get_array("f")[: len(failed.archive)].tolist()
        == clean.archive.get_array("f")[: len(clean.archive)].tolist()
    )
    assert failed_state["count"] > clean_state["count"]


@pytest.mark.parametrize("target", ["archive", "population"])
@pytest.mark.parametrize("steps_before", [0, 1])
def test_exception_of_a_received_row_propagates_and_the_step_is_retried(
    target: str, steps_before: int
) -> None:
    failure = RuntimeError("the received row failed")
    received = [0.5, 0.25]

    def run(fail: bool) -> tuple[Any, ...]:
        state = {"fail": fail}

        def score(x: Any) -> np.ndarray:
            if state["fail"] and np.array_equal(x, received):
                state["fail"] = False
                raise failure
            return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

        given = branch_sphere_problem(2, func=score)
        found: list[tuple[Any, ...]] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            copied = strategy.branch(
                strategy.inner, key="r", problem=given, evaluator=SerialEvaluator()
            )
            for _ in range(steps_before):
                copied.step_once()
            copied.receive(received, target=target)
            copied.step_once()
            observation = copied.observation
            found.append(
                (
                    observation.fe,
                    observation.archive.get_array("x").tolist(),
                    observation.population.get_array("x").tolist(),
                )
            )

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"inner": branch_template(1, 3)},
            generations=1,
        )
        try:
            runtime.step()
            if fail:
                with pytest.raises(RuntimeError) as raised:
                    runtime.step()
                assert raised.value is failure
            runtime.step()
            return found[0]
        finally:
            runtime.close()

    clean = run(False)
    failed = run(True)
    assert received in clean[1]
    assert clean[0] == (4 if steps_before == 0 else 7)
    assert failed[0] == (5 if steps_before == 0 else 11)
    assert failed[1:] == clean[1:]


def test_parent_catching_a_branch_failure_still_fails_the_step() -> None:
    failure = RuntimeError("branch failed")

    def score(x: Any) -> np.ndarray:
        raise failure

    given = branch_sphere_problem(2, direction=1.0, func=score)
    inner = branch_template(1, 1)
    caught: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            try:
                strategy.solve(
                    strategy.inner,
                    key="catches",
                    problem=given,
                    evaluator=SerialEvaluator(),
                )
            except BaseException as error:
                caught.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(RuntimeError, match="branch failed") as info:
            runtime.step()
        assert info.value is failure
        assert caught and caught[0] is failure
    finally:
        runtime.close()


def test_shared_problem_count_spans_steps_and_hard_budget() -> None:
    problem = shifted_maximise_sphere_problem().derive()
    results: list[Any] = []
    inner = branch_template(1, 2)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            results.append(
                strategy.solve(
                    strategy.inner,
                    key=f"step-{progress.step}",
                    problem=problem,
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 2
        assert results[1].fe > results[0].fe
        assert results[1].fe == 8
    finally:
        runtime.close()

    budgeted = shifted_maximise_sphere_problem().derive(hard_max_fe=6)
    bounded = branch_template(1, 2)
    results2: list[Any] = []

    def action2(strategy: Caller, progress: Any) -> None:
        if progress.step in (1, 2):
            results2.append(
                strategy.solve(
                    strategy.inner,
                    key=f"b-{progress.step}",
                    problem=budgeted,
                    evaluator=SerialEvaluator(),
                )
            )

    runtime2, _, _, _ = run_branch_template(
        action2, branch_sphere_problem(2), attrs={"inner": bounded}, generations=2
    )
    try:
        drive_to_finish(runtime2)
        assert results2[0].fe == 4
        assert results2[1].fe == 6
        assert results2[1].finish_reason == "hard_max_fe"
    finally:
        runtime2.close()


def test_problem_exception_counts_are_kept_before_retry_of_same_step() -> None:
    failing = RuntimeError("boom")
    state: dict[str, Any] = {"failed": False}
    results: list[Any] = []
    inner = branch_template(1, 2)

    def score(x: Any) -> np.ndarray:
        if not state["failed"] and state.get("calls", 0) >= 1:
            state["failed"] = True
            raise failing
        state["calls"] = state.get("calls", 0) + 1
        return np.array([-float(np.sum(np.asarray(x, dtype=float) ** 2))])

    failing_problem = branch_sphere_problem(2, direction=1.0, func=score)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner,
                    key="counts",
                    problem=failing_problem,
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(RuntimeError, match="boom"):
            runtime.step()
        runtime.step()
        assert len(results) == 1
        assert results[0].fe == 6
    finally:
        runtime.close()


def test_branch_events_carry_template_position_and_wait_for_root_publication() -> None:
    inner = branch_template(1, 2)
    events: list[Any] = []
    during_role: list[Any] = []
    template_position: list[Position] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            template_position.append(strategy.inner.observation.position)
            baseline = len(events)
            strategy.solve(
                strategy.inner,
                key="events",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            during_role.extend(events[baseline:])

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    runtime.callbacks.register(PostEvaluationEvent, events.append)
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    runtime.callbacks.register(PostAskEvent, events.append)
    try:
        runtime.step()
        before = len(events)
        runtime.step()
        assert template_position
        branch_events = events[before:]
        publication_events = [
            event
            for event in branch_events
            if isinstance(event, (PostEvaluationEvent, PostEvaluationRequestEvent))
        ]
        assert publication_events
        assert all(
            event.ctx.position == template_position[0] for event in branch_events
        )
        assert not any(
            isinstance(event, (PostEvaluationEvent, PostEvaluationRequestEvent))
            for event in during_role
        )
        assert runtime.ledger.charged == 1
    finally:
        runtime.close()


def test_nested_branch_and_branch_inside_branch() -> None:
    nested_results: list[Any] = []
    inner = branch_template(1, 1)

    class Nesting(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, inner: Optimizer) -> None:
            self.inner = inner

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step == 1:
                nested_results.append(
                    self.solve(
                        self.inner,
                        key="nested",
                        problem=self.problem,
                        evaluator=SerialEvaluator(),
                    )
                )
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    outer_template = Optimizer(
        strategy=Nesting(inner),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    outer_results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            outer_results.append(
                strategy.solve(
                    strategy.outer,
                    key="outer",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"outer": outer_template}, generations=1
    )
    try:
        drive_to_finish(runtime)
        assert len(outer_results) == 1
        assert outer_results[0].problem.n_obj == 1
        assert len(nested_results) == 1
        assert nested_results[0].archive.get_array("x").shape[1] == 2
    finally:
        runtime.close()


def test_a_failed_step_closes_a_branch_created_inside_a_branch() -> None:
    held: list[Any] = []

    def nest(strategy: Caller, progress: Any) -> None:
        run = strategy.branch(
            strategy.inner,
            key="nested",
            problem=shifted_maximise_sphere_problem(),
            evaluator=SerialEvaluator(),
        )
        run.step_once()
        held.append(run)
        raise RuntimeError("stop")

    nesting = Caller(nest)
    nesting.inner = branch_template(3, 1)
    outer = Optimizer(
        strategy=nesting, initializer=RandomInitializer(1, 1), termination=max_gen(2)
    )

    def action(strategy: Caller, progress: Any) -> None:
        strategy.solve(
            strategy.outer,
            key="outer",
            problem=shifted_maximise_sphere_problem(),
            evaluator=SerialEvaluator(),
        )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"outer": outer}
    )
    try:
        with pytest.raises(RuntimeError, match="stop"):
            drive_to_finish(runtime)
        assert held
        with pytest.raises(ConfigurationError, match="step that created"):
            held[0].observation
    finally:
        runtime.close()


def test_failed_step_after_a_branch_retries_to_the_uninterrupted_result() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        state = {"armed": fail}
        results: list[Any] = []
        inner = branch_template(1, 2)
        given = shifted_maximise_sphere_problem()

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                result = strategy.solve(
                    strategy.inner,
                    key="retry-after-branch",
                    problem=given,
                    evaluator=SerialEvaluator(),
                )
                if state["armed"]:
                    state["armed"] = False
                    raise RuntimeError("failed after the branch")
                results.append(result)

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"inner": inner},
            generations=1,
            seed=9,
        )
        failed = False
        try:
            runtime.step()
            while True:
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    assert "failed after the branch" in str(error)
                    failed = True
                    continue
                if status is StepStatus.FINISHED:
                    break
            assert failed is fail
            result = results[-1]
            return (
                result.fe,
                result.archive.get_array("x")[: len(result.archive)].tolist(),
                result.archive.get_array("f")[: len(result.archive)].tolist(),
                runtime.ledger.charged,
            )
        finally:
            runtime.close()

    failed = run(True)
    clean = run(False)
    assert failed[0] == 2 * clean[0]
    assert failed[1:] == clean[1:]


def test_template_transition_and_max_fe_without_problem_is_legal() -> None:
    from saealib.execution.commit import ReplaceComponent
    from saealib.execution.transition import Transition

    class Look(Transition):
        def __init__(self) -> None:
            self.contexts: list[Any] = []

        def apply(self, tctx: Any) -> Any:
            self.contexts.append(tctx)

    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(5),
    )
    caller = Caller(lambda strategy, progress: None)
    caller.child = child
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=13
    )
    look = Look()
    try:
        runtime.step()
        child_strategy_position = runtime.tree.position_of(child.strategy)
        runtime.request(
            ReplaceComponent(
                child_strategy_position, ScriptedStrategy(n=1), transition=look
            )
        )
        runtime.step()
        assert look.contexts
        assert child.observation.step == 0
    finally:
        runtime.close()


def test_non_optimization_template_is_refused_with_position() -> None:
    class Slot(Component):
        pass

    inner = branch_template(1, 1)
    slot = Slot()

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.slot,
                key="bad",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"slot": slot, "inner": inner},
        generations=1,
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError, match="optimization role") as info:
            runtime.step()
        assert "strategy.slot" in str(info.value)
    finally:
        runtime.close()


class _ChildCaller(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, inner: Optimizer, results: list[Any]) -> None:
        self.inner = inner
        self.results = results

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        result = self.solve(
            self.inner,
            key="acq",
            common="pair",
            problem=shifted_maximise_sphere_problem(),
            evaluator=SerialEvaluator(),
        )
        self.results.append(
            result.archive.get_array("x")[: len(result.archive)].tolist()
        )
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population


def test_child_step_and_caller_position_enter_the_branch_stream_seed() -> None:
    results_left: list[Any] = []
    results_right: list[Any] = []
    left = Optimizer(
        strategy=_ChildCaller(branch_template(1, 2), results_left),
        initializer=None,
        termination=max_gen(10),
    )
    right = Optimizer(
        strategy=_ChildCaller(branch_template(1, 2), results_right),
        initializer=None,
        termination=max_gen(10),
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            for _ in range(2):
                strategy.left.step_once()
            for _ in range(2):
                strategy.right.step_once()

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"left": left, "right": right},
        generations=1,
    )
    try:
        runtime.step()
        runtime.step()
        assert len(results_left) == len(results_right) == 1
        assert results_left[0] != results_right[0]

        per_step: list[Any] = []
        child = Optimizer(
            strategy=_ChildCaller(branch_template(1, 2), per_step),
            initializer=None,
            termination=max_gen(10),
        )

        def action_steps(strategy: Caller, progress: Any) -> None:
            if progress.step == 1:
                for _ in range(3):
                    strategy.child.step_once()

        runtime2, _, _, _ = run_branch_template(
            action_steps,
            branch_sphere_problem(2),
            attrs={"child": child},
            generations=1,
        )
        try:
            runtime2.step()
            runtime2.step()
            assert len(per_step) == 2
            assert per_step[0] != per_step[1]
        finally:
            runtime2.close()
    finally:
        runtime.close()


def test_nested_template_optimizer_keeps_its_own_problem() -> None:
    child_problem = branch_sphere_problem(3, direction=1.0, lb=[0.0] * 3, ub=[1.0] * 3)
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=child_problem,
    )
    seen: list[Any] = []

    class Nesting(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, child: Optimizer) -> None:
            self.child = child

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step == 1:
                seen.append(self.child.problem)
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    outer = Optimizer(
        strategy=Nesting(inner),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.outer,
                    key="outer",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"outer": outer}, generations=1
    )
    try:
        drive_to_finish(runtime)
        assert results
        assert len(seen) == 1
        assert isinstance(seen[0], ProblemView)
        assert seen[0]._identity is child_problem._identity
        assert seen[0] is not child_problem
    finally:
        runtime.close()


def test_many_short_branches_are_released_and_flat() -> None:
    inner = Optimizer(
        strategy=ScriptedStrategy(n=1), initializer=None, termination=max_gen(0)
    )
    weak_refs: list[Any] = []
    branch_visits: list[int] = []
    key_visits: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            owner = runtime._tables.optimization
            branches = CountingList(owner._branches)
            keys = CountingSet(owner._used_keys)
            owner._branches = branches
            owner._used_keys = keys
            for batch in range(10):
                before_branches = branches.reads
                before_keys = keys.reads
                for offset in range(25):
                    run = strategy.branch(
                        strategy.inner,
                        key=batch * 25 + offset,
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                    )
                    weak_refs.append(weakref.ref(run))
                    run.step_once()
                branch_visits.append(branches.reads - before_branches)
                key_visits.append(keys.reads - before_keys)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        gc.collect()
        assert sum(ref() is not None for ref in weak_refs) == 0
        assert len(runtime._tables.optimization._branches) == 0
        assert len(runtime._tables.optimization._used_keys) == 0
        assert len(branch_visits) == 10
        assert len(key_visits) == 10
        assert sum(branch_visits[-3:]) <= 4 * sum(branch_visits[:3])
        assert sum(key_visits[-3:]) <= 4 * sum(key_visits[:3])
    finally:
        runtime.close()


def test_nested_optimization_with_run_problem_is_refused_before_evaluation() -> None:
    calls = {"p": 0}

    def score(x: Any) -> np.ndarray:
        calls["p"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    run_problem = branch_sphere_problem(2, func=score, hard_max_fe=4)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=run_problem,
    )
    template = Optimizer(
        strategy=_Holder(child),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    seen: dict[str, int] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen["calls"] = calls["p"]
            strategy.solve(
                strategy.inner,
                key="nested",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action, run_problem, attrs={"inner": template}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        message = str(info.value)
        assert "strategy.inner.strategy.child" in message
        assert "own Problem" in message
        assert "without that one as its source" in message
        assert calls["p"] == seen["calls"]
    finally:
        runtime.close()


def test_solve_with_explicit_termination_none_is_refused_before_evaluation() -> None:
    calls = {"n": 0}

    def score(x: Any) -> np.ndarray:
        calls["n"] += 1
        raise RuntimeError("first evaluation sentinel")

    inner = Optimizer(
        branch_sphere_problem(2, func=score),
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=None,
    )
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            try:
                strategy.solve(strategy.inner, key="no-stop")
            except ConfigurationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert len(errors) == 1
        message = str(errors[0])
        assert message.startswith("strategy.inner: ")
        assert "give the template a termination" in message
        assert "branch()" in message
        assert calls["n"] == 0
    finally:
        runtime.close()


def test_branch_with_explicit_termination_none_can_be_stepped_by_caller() -> None:
    calls = {"n": 0}

    def score(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    inner = Optimizer(
        branch_sphere_problem(2, func=score),
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=None,
    )
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copy = strategy.branch(strategy.inner, key="no-stop")
            seen["status"] = copy.step_once()
            seen["fe"] = copy.observation.fe
            seen["finish"] = copy.observation.finish_reason

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert seen["status"] is StepStatus.ADVANCED
        assert seen["fe"] == calls["n"] > 0
        assert seen["finish"] is None
    finally:
        runtime.close()


def test_solve_allows_a_component_that_stops_itself_without_termination() -> None:
    calls = {"n": 0}

    def score(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    class SelfStopping(Optimizer):
        def should_stop(self, observation: Any) -> bool:
            del observation
            return True

    inner = SelfStopping(
        branch_sphere_problem(2, func=score),
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=None,
    )
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(strategy.solve(strategy.inner, key="self-stop"))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 1
        assert results[0].finish_reason == "termination"
        assert calls["n"] > 0
    finally:
        runtime.close()


def test_solve_allows_a_strategy_less_component_without_termination() -> None:
    class Holder(Optimizer):
        _required_children = ()

        def __init__(self) -> None:
            super().__init__(strategy=None, initializer=None, termination=None)

        def initialize(self, population, archive, pareto_archive, *, limit) -> Proposal:
            del archive, pareto_archive, limit
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit) -> Proposal:
            del archive, pareto_archive, limit
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, pareto_archive
        ) -> Population:
            del results, archive, pareto_archive
            return population

    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(strategy.solve(strategy.inner, key="holder"))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": Holder()}, generations=1
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 1
        assert results[0].finish_reason == "empty_proposal"
    finally:
        runtime.close()


def test_run_child_after_branch_counting_same_problem_refused_before_eval() -> None:
    calls = {"q": 0}

    def score(x: Any) -> np.ndarray:
        calls["q"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = branch_sphere_problem(2, func=score, hard_max_fe=6)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_fe(100),
        problem=problem,
    )
    inner = branch_template(2, 2)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen["branch"] = strategy.solve(
                strategy.inner,
                key="first",
                problem=problem,
                evaluator=SerialEvaluator(),
            )
            seen["after_branch"] = calls["q"]
        if progress.step == 2:
            seen["before_child"] = calls["q"]
            strategy.child.step_once()

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"child": child, "inner": inner},
        generations=2,
    )
    try:
        runtime.step()
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert "strategy.child" in str(info.value)
        assert "own Problem" in str(info.value)
        assert seen["branch"].fe == 6
        assert calls["q"] == seen["after_branch"] == seen["before_child"] > 0
    finally:
        runtime.close()


def test_branch_after_run_child_counting_same_problem_refused_before_eval() -> None:
    calls = {"q": 0}

    def score(x: Any) -> np.ndarray:
        calls["q"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = branch_sphere_problem(2, func=score, hard_max_fe=6)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_fe(100),
        problem=problem,
    )
    inner = branch_template(2, 2)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.child.step_once()
            seen["after_child"] = calls["q"]
            strategy.solve(
                strategy.inner,
                key="reuse",
                problem=problem,
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"child": child, "inner": inner},
        generations=1,
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert "strategy.inner" in str(info.value)
        assert "own Problem" in str(info.value)
        assert calls["q"] == seen["after_child"]
    finally:
        runtime.close()


def test_nested_child_sharing_branch_problem_and_max_fe_is_refused_at_creation() -> (
    None
):
    problem = shifted_maximise_sphere_problem()
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_fe(5),
        problem=problem,
    )
    template = Optimizer(
        strategy=_Holder(child),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="shared",
                problem=problem,
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": template}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert info.value.code == "shared_problem_with_max_fe"
        assert "strategy.inner.strategy.child" in str(info.value)
        assert "max_fe" in str(info.value)
    finally:
        runtime.close()


def test_nested_own_problem_count_is_kept_after_failed_outer_step() -> None:
    outer_given = shifted_maximise_sphere_problem()

    class Nested(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, child: Optimizer) -> None:
            self.child = child

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            if self.progress.step >= 1 and self.child.observation.finish_reason is None:
                self.child.step_once()
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    def run(fail: bool) -> tuple[dict[str, Any], Any, Any, list[str]]:
        nested_problem = branch_sphere_problem(2, hard_max_fe=4)
        child = Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(2),
            problem=nested_problem,
        )
        template = Optimizer(
            strategy=Nested(child),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(2),
        )
        box: dict[str, Any] = {}
        state = {"fail": fail}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            first = strategy.solve(
                strategy.tmpl,
                key="b1",
                problem=outer_given,
                evaluator=SerialEvaluator(),
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("after branch one")
            second = strategy.solve(
                strategy.tmpl,
                key="b2",
                problem=nested_problem,
                evaluator=SerialEvaluator(),
            )
            box["r1"] = (first.fe, first.finish_reason)
            box["r2"] = (
                second.fe,
                second.finish_reason,
                len(second.archive),
                second.step,
            )

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"tmpl": template},
            generations=2,
            seed=8,
        )
        failures: list[str] = []
        try:
            for _ in range(30):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            count = (
                runtime._problem_counts[nested_problem._identity].value
                if nested_problem._identity in runtime._problem_counts
                else None
            )
            return box, count, runtime.ledger.charged, failures
        finally:
            runtime.close()

    clean_box, clean_count, clean_charged, clean_failures = run(False)
    failed_box, failed_count, failed_charged, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["after branch one"]
    assert clean_box == {
        "r1": (1, "termination"),
        "r2": (4, "hard_max_fe", 1, 1),
    }
    assert failed_box == {
        "r1": (2, "termination"),
        "r2": (4, "hard_max_fe", 0, 0),
    }
    assert failed_count == clean_count == 4
    assert failed_charged == clean_charged


def test_pending_write_in_branch_copy_names_copy_and_no_pending_change() -> None:
    class PendingStrategy(ScriptedStrategy):
        def __init__(self, n: int = 1) -> None:
            super().__init__(n=n)
            self.shift = 0.0

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            self.shift = float(self.pending.shift) + 1.0
            self.pending.shift = self.shift
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

    inner = Optimizer(
        strategy=PendingStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                strategy.inner,
                key="pending",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        message = str(info.value)
        assert "copy made by branch() or solve()" in message
        assert "takes no pending change" in message
        assert "keeps what it adapts in its own attributes" in message
    finally:
        runtime.close()


def test_set_params_on_branch_copy_outside_its_role_names_copy() -> None:
    inner = Optimizer(
        strategy=_ParamsStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copied = strategy.branch(
                strategy.inner,
                key="params",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            try:
                copied.strategy.set_params(shift=2.0)
            except ConfigurationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert len(errors) == 1
        message = str(errors[0])
        assert "copy made by branch() or solve()" in message
        assert "takes no pending change" in message
        assert "keeps what it adapts in its own attributes" in message
    finally:
        runtime.close()


def test_strategy_adapting_an_own_attribute_matches_standalone_after_retry() -> None:
    class Adaptive(ScriptedStrategy):
        def __init__(self, n: int = 1) -> None:
            super().__init__(n=n)
            self.shift = 0.0
            self.seen: list[tuple[int, float]] = []

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            self.seen.append((self.progress.step, float(self.shift)))
            self.shift += 1.0
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    def build() -> Optimizer:
        strategy = Adaptive(n=2)
        strategy.seed = 31
        strategy.generator.seed = 32
        return Optimizer(
            strategy=strategy,
            initializer=RandomInitializer(2, 2, seed=33),
            termination=max_gen(3),
        )

    given = shifted_maximise_sphere_problem()
    standalone_template = build()
    runtime = _runtime_configured(standalone_template, given, SerialEvaluator(), seed=1)
    try:
        runtime.run()
        observation = standalone_template.observation
        assert standalone_template.strategy is not None
        expected = (
            observation.finish_reason,
            observation.fe,
            observation.step,
            observation.archive.get_array("x")[: len(observation.archive)].tolist(),
            observation.archive.get_array("f")[: len(observation.archive)].tolist(),
            list(standalone_template.strategy.seen),
        )
    finally:
        runtime.close()

    def run(fail: bool) -> tuple[list[Any], Any]:
        template = build()
        snapshots: list[Any] = []
        state = {"fail": fail}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            copied = strategy.branch(
                strategy.tmpl,
                key="adapt",
                problem=given,
                evaluator=SerialEvaluator(),
            )
            while copied.step_once() is not StepStatus.FINISHED:
                pass
            observation = copied.observation
            snapshots.append(
                (
                    observation.finish_reason,
                    observation.fe,
                    observation.step,
                    observation.archive.get_array("x")[
                        : len(observation.archive)
                    ].tolist(),
                    observation.archive.get_array("f")[
                        : len(observation.archive)
                    ].tolist(),
                    list(copied.strategy.seen),
                )
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("outer failed after branch")

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"tmpl": template},
            generations=1,
            seed=1,
        )
        failures: list[str] = []
        try:
            for _ in range(20):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            assert template.strategy is not None
            assert template.strategy.seen == []
            assert template.strategy.shift == 0.0
            return snapshots, failures
        finally:
            runtime.close()

    clean, clean_failures = run(False)
    failed, failed_failures = run(True)
    assert clean_failures == []
    assert failed_failures == ["outer failed after branch"]
    assert len(clean) == 1 and len(failed) == 2
    assert clean[0] == expected
    assert failed[0] == expected
    failed_second = failed[1]
    assert failed_second[:1] == expected[:1]
    assert failed_second[2:] == expected[2:]
    assert failed_second[1] == 2 * expected[1]


def test_set_params_inside_a_copy_role_matches_standalone() -> None:
    class RecordedParams(_ParamsStrategy):
        def __init__(self, n: int = 1) -> None:
            super().__init__(n=n)
            self.seen: list[tuple[int, float]] = []

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            self.seen.append((self.progress.step, float(self.shift)))
            self.set_params(shift=float(self.shift) + 1.0)
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    def build() -> Optimizer:
        strategy = RecordedParams(n=2)
        strategy.seed = 31
        strategy.generator.seed = 32
        return Optimizer(
            strategy=strategy,
            initializer=RandomInitializer(2, 2, seed=33),
            termination=max_gen(3),
        )

    given = shifted_maximise_sphere_problem()
    standalone_template = build()
    runtime = _runtime_configured(standalone_template, given, SerialEvaluator(), seed=1)
    try:
        runtime.run()
        assert standalone_template.strategy is not None
        expected = list(standalone_template.strategy.seen)
    finally:
        runtime.close()

    template = build()
    seen: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copied = strategy.branch(
                strategy.tmpl,
                key="params",
                problem=given,
                evaluator=SerialEvaluator(),
            )
            while copied.step_once() is not StepStatus.FINISHED:
                pass
            seen.append(list(copied.strategy.seen))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"tmpl": template}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert seen == [expected]
    finally:
        runtime.close()


def test_template_problem_dependent_checks_run_once_at_branch_creation() -> None:
    calls: list[Any] = []

    class Counting(ScriptedStrategy):
        def check_problem(self, problem: Any, population_size: Any) -> Any:
            calls.append(problem)
            return ()

    inner = Optimizer(
        strategy=Counting(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            calls.clear()
            strategy.solve(
                strategy.inner,
                key="once",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            calls.append("after")

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert len(calls) == 2
        assert calls[1] == "after"
    finally:
        runtime.close()


@pytest.mark.parametrize("invalid", [42, "x", object()])
def test_non_problem_argument_is_refused_with_position_before_copy(
    invalid: Any,
) -> None:
    copied = {"value": False}

    class NoCopy(ScriptedStrategy):
        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            copied["value"] = True
            raise AssertionError("template copied")

    inner = Optimizer(
        strategy=NoCopy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    errors: list[ValidationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            try:
                strategy.solve(
                    strategy.inner,
                    key="bad-problem",
                    problem=invalid,
                    evaluator=SerialEvaluator(),
                )
            except ValidationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert not copied["value"]
        assert len(errors) == 1
        message = str(errors[0])
        assert "strategy.inner" in message
        assert type(invalid).__name__ in message
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("key", None),
        ("key", True),
        ("key", 1.5),
        ("key", np.int64(1)),
        ("key", b"x"),
        ("key", (1,)),
        ("common", True),
        ("common", 1.5),
        ("common", np.int64(1)),
        ("common", b"x"),
        ("common", (1,)),
    ],
)
def test_branch_name_argument_of_wrong_type_is_refused_with_position(
    argument: str, value: Any
) -> None:
    inner = branch_template(1, 1)
    errors: list[ValidationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            try:
                strategy.solve(
                    strategy.inner,
                    key="k" if argument == "common" else value,
                    common=value if argument == "common" else None,
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            except ValidationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert len(errors) == 1
        message = str(errors[0])
        assert message.startswith("strategy: ")
        assert "string or an integer" in message
    finally:
        runtime.close()


@pytest.mark.parametrize("argument", ["key", "common"])
def test_branch_name_argument_lone_surrogate_is_refused(argument: str) -> None:
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            try:
                strategy.solve(
                    strategy.inner,
                    key="k" if argument == "common" else "\ud800",
                    common="\ud800" if argument == "common" else None,
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                )
            except ConfigurationError as error:
                errors.append(error)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert len(errors) == 1
        assert errors[0].code == "invalid_branch_id"
        assert str(errors[0]).startswith("strategy: ")
        assert "UTF-8" in str(errors[0])
    finally:
        runtime.close()


def test_every_branch_diagnostic_code_is_registered() -> None:
    source = Path(branch_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    constants = {
        name: value for name, value in vars(branch_module).items() if type(value) is str
    }

    def text(node: ast.expr) -> str | None:
        if isinstance(node, ast.Constant) and type(node.value) is str:
            return node.value
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        return None

    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "_refuse"
            and len(node.args) >= 3
        ):
            code = text(node.args[2])
            if code is not None:
                codes.add(code)
        for keyword in node.keywords:
            if keyword.arg == "code":
                code = text(keyword.value)
                if code is not None:
                    codes.add(code)
    assert {
        "invalid_branch_id",
        "template_role",
        "template_advanced",
        "branch_template_copy_failed",
        "branch_evaluator_not_immediate",
        "branch_key_reused",
    } <= codes
    assert codes
    for code in sorted(codes):
        descriptor = DIAGNOSTIC_CODES.get(code)
        assert descriptor is not None
        assert descriptor.description


def test_islands_with_migration_as_template_matches_standalone_after_retry() -> None:
    def build(base: Problem) -> Islands:
        islands = []
        for index in range(2):
            strategy = ScriptedStrategy(n=2)
            strategy.seed = 31 + index
            strategy.generator.seed = 41 + index
            islands.append(
                Optimizer(
                    strategy=strategy,
                    initializer=RandomInitializer(2, 2, seed=51 + index),
                    termination=max_gen(2),
                    problem=base.derive(),
                )
            )
        return Islands(
            islands,
            topology="ring",
            migration_interval=1,
            migration_size=1,
        )

    def snapshot(root: Islands) -> tuple[Any, ...]:
        observations = []
        for island in root.islands:
            observation = island.observation
            population = observation.population
            archive = observation.archive
            observations.append(
                (
                    observation.step,
                    observation.gen,
                    observation.fe,
                    observation.finish_reason,
                    population.get_array("x")[: len(population)].tolist(),
                    population.get_array("f")[: len(population)].tolist(),
                    archive.get_array("x")[: len(archive)].tolist(),
                    archive.get_array("f")[: len(archive)].tolist(),
                )
            )
        return tuple(observations), tuple(root.migration_events)

    given = shifted_maximise_sphere_problem()
    standalone = build(given)
    runtime = _runtime_configured(standalone, given, SerialEvaluator(), seed=7)
    try:
        runtime.run()
        expected = snapshot(standalone)
    finally:
        runtime.close()
    assert expected[1]

    def run(fail: bool) -> tuple[list[Any], list[str], Any]:
        template = build(given)
        snapshots: list[Any] = []
        state = {"fail": fail}

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            copied = strategy.branch(
                strategy.tmpl,
                key="islands",
                problem=given,
                evaluator=SerialEvaluator(),
            )
            while copied.step_once() is not StepStatus.FINISHED:
                pass
            snapshots.append(snapshot(copied))
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("outer failed")

        runtime, _, _, _ = run_branch_template(
            action,
            branch_sphere_problem(2),
            attrs={"tmpl": template},
            generations=1,
            seed=7,
        )
        failures: list[str] = []
        try:
            for _ in range(20):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            assert template.migration_events == []
            assert all(
                island.strategy is not None and not island.strategy.calls
                for island in template.islands
            )
            return snapshots, failures, template
        finally:
            runtime.close()

    clean, clean_failures, _ = run(False)
    failed, failed_failures, _ = run(True)
    assert clean_failures == []
    assert failed_failures == ["outer failed"]
    assert clean == [expected]
    assert failed[0] == expected
    failed_second = failed[1]
    assert failed_second[1] == expected[1]
    for got, want in zip(failed_second[0], expected[0], strict=True):
        assert got[:2] == want[:2]
        assert got[2] == 2 * want[2]
        assert got[3:] == want[3:]


def test_a_branch_takes_the_candidates_its_caller_hands_over() -> None:
    inner = branch_template(2, 2)
    found: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        run = strategy.branch(
            strategy.inner,
            key="seeded",
            problem=shifted_maximise_sphere_problem(),
            evaluator=SerialEvaluator(),
        )
        run.step_once()
        run.receive([0.0] * run.observation.problem.dim)
        run.step_once()
        found.append((run.observation.fe, run.observation.archive.get_array("x")))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    try:
        drive_to_finish(runtime)
    finally:
        runtime.close()
    assert found
    for fe, x in found:
        assert fe == 5
        assert (x == 0.0).all(axis=1).any()


def _shared_recording_strategy(
    seen: list[tuple[Any, dict[str, Any]]],
    label: Any,
    reads: tuple[str, ...] = ("v",),
    writes: tuple[str, ...] = ("v",),
) -> OptimizationStrategy:
    read_paths = (
        *(f"shared.{name}" for name in reads),
        "progress.step",
        "progress.fe",
        "progress.gen",
        "progress.decision_count",
    )
    write_paths = tuple(f"shared.{name}" for name in writes)

    class SharedRecordingStrategy(ScriptedStrategy):
        reads = read_paths
        writes = write_paths

        def _propose(self, population: Any, limit: Any) -> Proposal:
            current_label = label["value"] if isinstance(label, dict) else label
            seen.append(
                (
                    current_label,
                    {
                        name: (
                            self.shared[name].copy()
                            if isinstance(self.shared[name], np.ndarray)
                            else self.shared[name]
                        )
                        for name in reads
                    },
                )
            )
            for name in writes:
                self.shared[name] = self.shared[name] + 1
            return super()._propose(population, limit)

    return SharedRecordingStrategy(n=2)


def test_solve_and_branch_shared_overrides_leave_template_values(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[Any, dict[str, Any]]] = []
    template = Optimizer(
        strategy=_shared_recording_strategy(
            seen, "copy", reads=("v", "label"), writes=("v",)
        ),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        shared={"v": 5, "label": "template"},
    )
    branches: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        strategy.solve(
            strategy.template,
            key="solve",
            shared={"v": 7},
        )
        copied = strategy.branch(
            strategy.template,
            key="branch",
            shared={"v": 9},
        )
        branches.append(copied)
        while copied.step_once() is not StepStatus.FINISHED:
            pass

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(2),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 20, "label": "outer"},
    )
    with checked_runtime(outer, seed=1, evaluator=SerialEvaluator()) as runtime:
        drive_to_finish(runtime)
        assert runtime.optimizer._shared_values == {"v": 20, "label": "outer"}
        assert runtime.optimizer.strategy.template._shared_values == {
            "v": 5,
            "label": "template",
        }
    assert template._shared_values == {"v": 5, "label": "template"}
    solve_records = [
        values
        for entry_label, values in seen
        if entry_label == "copy" and values["v"] == 7
    ]
    branch_records = [
        values
        for entry_label, values in seen
        if entry_label == "copy" and values["v"] == 9
    ]
    assert solve_records and solve_records[0]["label"] == "template"
    assert branch_records and branch_records[0]["label"] == "template"
    assert all(values["label"] != "outer" for _, values in seen)
    assert branches and branches[0]._shared_values["v"] == 9


def test_failed_solve_call_keeps_template_shared_values_and_retry_same(
    checked_runtime: Any,
) -> None:
    def run(fail: bool) -> tuple[Any, list[str], list[Any], dict[str, Any]]:
        seen: list[tuple[Any, dict[str, Any]]] = []
        calls = {"n": 0}

        def score(x: Any) -> np.ndarray:
            if fail and calls["n"] == 0:
                calls["n"] += 1
                raise RuntimeError("inner evaluation failed")
            calls["n"] += 1
            return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

        inner_problem = branch_sphere_problem(2, func=score)
        template = Optimizer(
            strategy=_shared_recording_strategy(
                seen, "copy", reads=("v", "label"), writes=("v",)
            ),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={"v": 5, "label": "template"},
        )
        results: list[Any] = []

        def action(strategy: Caller, progress: Any) -> None:
            if progress.step != 1:
                return
            results.append(
                strategy.solve(
                    strategy.template,
                    key="retry",
                    problem=inner_problem,
                    shared={"v": 7},
                )
            )

        caller = Caller(action)
        caller.template = template
        outer = Optimizer(
            branch_sphere_problem(2),
            strategy=caller,
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )
        failures: list[str] = []
        with checked_runtime(outer, seed=2, evaluator=SerialEvaluator()) as runtime:
            for _ in range(10):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
            result = results[-1]
            count = len(result.archive)
            snapshot = (
                result.fe,
                result.finish_reason,
                result.archive.get_array("x")[:count].round(9).tolist(),
                result.archive.get_array("f")[:count].round(9).tolist(),
            )
            template_values = dict(runtime.optimizer.strategy.template._shared_values)
        assert template._shared_values == {"v": 5, "label": "template"}
        return snapshot, failures, seen, template_values

    clean_snapshot, clean_failures, clean_seen, clean_template = run(False)
    failed_snapshot, failed_failures, failed_seen, failed_template = run(True)
    assert clean_failures == []
    assert failed_failures == ["inner evaluation failed"]
    assert failed_snapshot[1:] == clean_snapshot[1:]
    assert clean_template == failed_template == {"v": 5, "label": "template"}
    assert clean_seen and failed_seen
    assert all(values["v"] == 7 for _, values in clean_seen)
    assert all(values["v"] == 7 for _, values in failed_seen)
    assert failed_seen[0] == clean_seen[0]


def test_solve_and_branch_refuse_shared_name_missing_in_template(
    checked_runtime: Any,
) -> None:
    template = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 0},
    )
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        for method in ("solve", "branch"):
            try:
                if method == "solve":
                    strategy.solve(strategy.template, key=method, shared={"missing": 1})
                else:
                    strategy.branch(
                        strategy.template, key=method, shared={"missing": 1}
                    )
            except ConfigurationError as error:
                errors.append(error)

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(2),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with checked_runtime(outer, seed=3, evaluator=SerialEvaluator()) as runtime:
        drive_to_finish(runtime)
        assert runtime.optimizer.strategy.template._shared_values == {"v": 0}
    assert template._shared_values == {"v": 0}
    assert len(errors) == 2
    for error in errors:
        assert error.code == "unknown_shared_value"
        assert "missing" in str(error)
        assert "['v']" in str(error)


@pytest.mark.parametrize(
    "shared",
    [
        pytest.param([], id="list-container"),
        pytest.param("values", id="string-container"),
        pytest.param({"": 1}, id="empty-name"),
        pytest.param({"v": [1, 2]}, id="list-value"),
        pytest.param({"v": {"a": 1}}, id="dict-value"),
        pytest.param({"v": np.array(["x"])}, id="string-array"),
    ],
)
def test_solve_and_branch_refuse_shared_values_outside_optimizer_rules(
    shared: Any, checked_runtime: Any
) -> None:
    template = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 0},
    )
    errors: list[ValidationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        for method in ("solve", "branch"):
            try:
                if method == "solve":
                    strategy.solve(strategy.template, key=method, shared=shared)
                else:
                    strategy.branch(strategy.template, key=method, shared=shared)
            except ValidationError as error:
                errors.append(error)

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(2),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with checked_runtime(outer, seed=4, evaluator=SerialEvaluator()) as runtime:
        drive_to_finish(runtime)
        assert runtime.optimizer.strategy.template._shared_values == {"v": 0}
    assert len(errors) == 2
    assert template._shared_values == {"v": 0}


def test_solve_and_branch_copy_shared_arrays_read_only_and_keep_tuples(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[Any, ...]] = []

    class ArrayProbe(ScriptedStrategy):
        reads = (
            "shared.arr",
            "shared.pair",
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

        def _propose(self, population: Any, limit: Any) -> Proposal:
            arr = self.shared["arr"]
            pair = self.shared["pair"]
            locked = False
            try:
                arr[0] = 99
            except ValueError:
                locked = True
            seen.append(
                (
                    arr.tolist(),
                    str(arr.dtype),
                    arr.shape,
                    arr.flags.writeable,
                    locked,
                    type(pair) is tuple,
                    type(pair[1]) is np.ndarray,
                    pair[1].tolist(),
                    pair[1].flags.writeable,
                )
            )
            return super()._propose(population, limit)

    template = Optimizer(
        strategy=ArrayProbe(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={
            "arr": np.array([0, 0], dtype=np.int32),
            "pair": (1, np.array([2.0], dtype=np.float64)),
        },
    )
    first = np.array([1, 2], dtype=np.int32)
    second = np.array([4, 5], dtype=np.int32)
    tuple_value = (2, np.array([3.0], dtype=np.float64))
    branches: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        strategy.solve(
            strategy.template,
            key="solve",
            shared={"arr": first, "pair": tuple_value},
        )
        first[0] = 77
        copied = strategy.branch(
            strategy.template,
            key="branch",
            shared={"arr": second, "pair": tuple_value},
        )
        second[0] = 88
        tuple_value[1][0] = 66
        branches.append(copied)
        while copied.step_once() is not StepStatus.FINISHED:
            pass

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(2),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with checked_runtime(outer, seed=5, evaluator=SerialEvaluator()) as runtime:
        drive_to_finish(runtime)
        assert runtime.optimizer.strategy.template._shared_values["arr"].tolist() == [
            0,
            0,
        ]
    assert template._shared_values["arr"].tolist() == [0, 0]
    assert [item[0] for item in seen[:2]] == [[1, 2], [4, 5]]
    for item in seen:
        assert item[1] == "int32"
        assert item[2] == (2,)
        assert item[3] is False
        assert item[4] is True
        assert item[5] is True
        assert item[6] is True
        assert item[7] == [3.0]
        assert item[8] is False
    assert branches[0]._shared_values["arr"].tolist() == [4, 5]
    assert branches[0]._shared_values["pair"][1].tolist() == [3.0]


def test_branch_shared_values_are_per_call_when_a_later_step_reuses_the_key(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[Any, dict[str, Any]]] = []
    label = {"value": "step-1"}
    template = Optimizer(
        strategy=_shared_recording_strategy(
            seen, label, reads=("v", "tag"), writes=("v",)
        ),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 5, "tag": "template"},
    )

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            label["value"] = "step-1"
            copied = strategy.branch(strategy.template, key="same", shared={"v": 8})
        elif progress.step == 2:
            label["value"] = "step-2"
            copied = strategy.branch(strategy.template, key="same")
        elif progress.step == 3:
            label["value"] = "step-3"
            copied = strategy.branch(strategy.template, key="same", shared={"v": 11})
        else:
            return
        while copied.step_once() is not StepStatus.FINISHED:
            pass

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        branch_sphere_problem(2),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(3),
        shared={"v": 20, "tag": "outer"},
    )
    with checked_runtime(outer, seed=6, evaluator=SerialEvaluator()) as runtime:
        drive_to_finish(runtime)
        assert runtime.optimizer.strategy.template._shared_values["v"] == 5
    first_by_step = {}
    for entry_label, values in seen:
        first_by_step.setdefault(entry_label, values)
    assert first_by_step["step-1"] == {"v": 8, "tag": "template"}
    assert first_by_step["step-2"] == {"v": 5, "tag": "template"}
    assert first_by_step["step-3"] == {"v": 11, "tag": "template"}
    assert template._shared_values == {"v": 5, "tag": "template"}
