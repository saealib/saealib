"""Column declarations and root facts read at the commit point."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    ChildContainerComponent,
    ColumnSource,
    DeclaringActionComponent,
    NamedChildComponent,
    NamedScoreColumns,
    ScoreColumns,
)
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.narrowing import require
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import ScaledStrategy

from saealib.component.parameters import runtime_parameters
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus
from saealib.population import PopulationAttribute
from saealib.problem import InequalityConstraint


class TwoScores(ScoreColumns):
    """Declare two columns, the second with an unusable specification."""

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [
            PopulationAttribute("first_new", np.float64, (), default=0.0),
            PopulationAttribute("second_new", object, (), default=None),
        ]


class ReadsName(ScoreColumns):
    """Declare a column named after its child."""

    def __init__(self) -> None:
        self.child = NamedChildComponent("childcol")

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute(self.child.name, np.float64, (), default=0.0)]


class ReadsProblem(ScoreColumns):
    """Read ``self.problem`` while declaring, when armed."""

    def __init__(self) -> None:
        self.armed = False

    def get_required_attrs(self, problem: Any) -> list[Any]:
        if self.armed:
            return [
                PopulationAttribute(
                    f"dim_{self.problem.dim}", np.float64, (), default=0.0
                )
            ]
        return []


def test_a_parent_declaration_reads_its_new_child() -> None:
    box = ChildContainerComponent(second=ReadsName())
    runtime = commit_runtime(first=box)
    try:
        runtime.request(
            ReplaceComponent(
                "strategy.first.second.child", NamedChildComponent("newcol")
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "newcol" in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_one_of_two_declarers_leaving_keeps_the_column() -> None:
    box = ChildContainerComponent(
        second=NamedScoreColumns("shared"),
        parts=(NamedScoreColumns("shared"), NamedChildComponent("other")),
    )
    runtime = commit_runtime(first=box)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            ReplaceComponent("strategy.first.parts[0]", NamedChildComponent("plain"))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "shared" in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_the_last_declarer_leaving_drops_the_column() -> None:
    box = ChildContainerComponent(second=NamedScoreColumns("alone"))
    runtime = commit_runtime(first=box)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert "alone" in runtime.optimization.published.population.schema
        runtime.request(
            ReplaceComponent("strategy.first.second", NamedChildComponent("plain"))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "alone" not in runtime.optimization.published.population.schema
        assert "alone" not in runtime.optimization.published.archive.schema
        assert "alone" not in runtime.optimization.published.pareto_archive.schema
    finally:
        runtime.close()


def test_a_drop_applies_only_to_the_collections_that_carry_the_column() -> None:
    box = ChildContainerComponent(second=NamedScoreColumns("partial"))
    runtime = commit_runtime(first=box)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.optimization.published.archive.drop_columns(["partial"])
        runtime.request(
            ReplaceComponent("strategy.first.second", NamedChildComponent("plain"))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "partial" not in runtime.optimization.published.population.schema
        assert "partial" not in runtime.optimization.published.archive.schema
    finally:
        runtime.close()


def test_an_incompatible_existing_column_is_a_rejection_at_its_declaring_position() -> (
    None
):
    box = ChildContainerComponent(second=NamedScoreColumns("score"))
    runtime = commit_runtime(first=box, on_rejection="stop")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        replacement = NamedScoreColumns("score")
        replacement.get_required_attrs = lambda problem: [
            PopulationAttribute("score", np.int64, (), default=0)
        ]
        runtime.request(ReplaceComponent("strategy.first.second", replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert raised.value.diagnostics[0].path == runtime.tree.position_of(
            box
        ).child_attribute("second")
    finally:
        runtime.close()


class FirstNew(ScoreColumns):
    """Declare one valid new column."""

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute("first_new", np.float64, (), default=0.0)]


class BadNew(ScoreColumns):
    """Declare one column ``add_columns`` cannot create."""

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute("second_new", object, (), default=None)]


def test_an_invalid_default_in_the_second_new_column_reports_its_position() -> None:
    box = ChildContainerComponent()
    runtime = commit_runtime(first=box, on_rejection="stop")
    bad = BadNew()
    try:
        runtime.request(ReplaceComponent("strategy.first.second", FirstNew()))
        runtime.request(ReplaceComponent("strategy.first.parts[0]", bad))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert raised.value.diagnostics[0].path == runtime.tree.position_of(
            box
        ).child_attribute("parts").child_index(0)
    finally:
        runtime.close()


def test_a_lazy_declaration_reports_the_earlier_conflict_first_at_run_start() -> None:
    class Conflicting(ScoreColumns):
        def get_required_attrs(self, problem: Any) -> Any:
            return self._items()

        def _items(self) -> Any:
            yield PopulationAttribute("score", np.int64, (), 0)
            raise RuntimeError("later element")

    box = ChildContainerComponent(
        first=NamedScoreColumns("score"), second=Conflicting()
    )
    with pytest.raises(ConfigurationError, match="conflicting column"):
        commit_runtime(first=box)


def test_the_declaration_guard_refuses_problem_at_run_start_and_lifts_afterwards() -> (
    None
):
    reader = ReadsProblem()
    reader.armed = True
    box = ChildContainerComponent(second=reader)
    with pytest.raises(ConfigurationError) as raised:
        commit_runtime(first=box)
    assert raised.value.code == "declaration_reads_bound_name"


def test_the_declaration_guard_refuses_problem_at_a_commit_point() -> None:
    reader = ReadsProblem()
    box = ChildContainerComponent(second=reader)
    runtime = commit_runtime(first=box, on_rejection="stop")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        vars(reader)["armed"] = True
        runtime.request(
            ReplaceComponent("strategy.generator", NamedChildComponent("generator"))
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "declaration_reads_bound_name"
        assert reader.problem is not None
    finally:
        runtime.close()


@runtime_parameters("completion")
class FactNode(ScaledStrategy):
    """Declare the completion fact of the run."""

    def __init__(self, completion: str = "complete_batch") -> None:
        super().__init__()
        self.completion = completion


def test_an_invalid_completion_is_refused_at_run_start_and_at_a_commit_point() -> None:
    with pytest.raises(Exception):
        _runtime_configured(
            ScriptedOptimizer(strategy=FactNode(completion="bad")),
            sphere_problem_bounded_by_five(),
            SerialEvaluator(),
            seed=11,
        )
    node = FactNode()
    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    old = runtime.optimization.completion
    try:
        node.pending.completion = "bad"
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert node.completion == "bad"
        assert runtime.optimization.completion is old
    finally:
        runtime.close()


class PartNode(ScaledStrategy):
    """Keep a container whose length a root fact reads."""

    def __init__(self) -> None:
        super().__init__()
        self.parts = (NamedChildComponent("p0"),)


def test_a_new_container_with_the_same_components_publishes_a_taller_fact() -> None:
    from saealib.callback import ConfigurationCommittedEvent

    class LengthRoot(ScriptedOptimizer):
        @property
        def refill(self) -> bool:
            return len(require(self.strategy).parts) > 1

    node = PartNode()
    runtime = _runtime_configured(
        LengthRoot(strategy=node),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
        max_pending=4,
    )
    seen: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    version = runtime.configuration_version
    try:
        keep = node.parts[0]
        runtime.request(ReplaceComponent("strategy.parts", (keep, None)))
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version == version
        assert seen == []
        assert runtime.optimization.refill is True
        from saealib.component.position import Position

        assert runtime.tree[Position.parse("strategy.parts[0]")] is keep
    finally:
        runtime.close()


def test_a_stopiteration_from_a_declaration_propagates_unchanged() -> None:
    original = StopIteration("declaration exception")

    def fail() -> None:
        raise original

    with pytest.raises(StopIteration) as raised:
        commit_runtime(first=DeclaringActionComponent(fail))
    assert raised.value is original


def test_the_root_facts_are_stored_as_the_getters_return_them() -> None:
    refill = np.bool_(True)

    class Root(ScriptedOptimizer):
        @property
        def refill(self) -> Any:
            return refill

    for max_pending in (None, 2):
        runtime = _runtime_configured(
            Root(strategy=ScaledStrategy(first=ChildContainerComponent())),
            sphere_problem_bounded_by_five(),
            SerialEvaluator(),
            seed=11,
            max_pending=max_pending,
        )
        try:
            assert runtime.optimization.refill is refill
            runtime.request(
                ReplaceComponent("strategy.first.first", NamedChildComponent("new"))
            )
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.optimization.refill is refill
        finally:
            runtime.close()


class BadDefault:
    """Refuse the numeric conversion a column default asks for."""

    def __float__(self) -> float:
        raise LookupError("column default conversion")


class InvalidDeclarer(DeclaringActionComponent):
    """Declare one column whose default cannot be converted."""

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute("failing_column", float, (), BadDefault())]


def test_an_invalid_column_default_precedes_an_invalid_rejection_mode() -> None:
    from saealib.component._bindings import _binding_of

    for mode in ("continue", "bad"):
        child = InvalidDeclarer()
        root = ScriptedOptimizer(strategy=ScaledStrategy(first=child))
        with pytest.raises(LookupError, match="column default conversion"):
            _runtime_configured(
                root,
                sphere_problem_bounded_by_five(),
                SerialEvaluator(),
                seed=11,
                on_rejection=mode,
            )
        assert _binding_of(root) is None
        assert _binding_of(child) is None


def test_an_old_root_fact_is_kept_until_the_commit_point_ends() -> None:
    import gc

    observed: list[bool] = []
    runtime: Any = None

    class Refill:
        def __bool__(self) -> bool:
            return False

        def __del__(self) -> None:
            observed.append(runtime is not None and runtime._commit is not None)

    class Root(ScriptedOptimizer):
        @property
        def refill(self) -> Any:
            return Refill()

    runtime = _runtime_configured(
        Root(strategy=ScaledStrategy(first=ChildContainerComponent())),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    try:
        runtime.request(
            ReplaceComponent("strategy.first.first", NamedChildComponent("new"))
        )
        assert runtime.step() is StepStatus.ADVANCED
        gc.collect()
        assert observed
        assert not any(observed)
    finally:
        runtime.close()


class DeapColumns(ColumnSource):
    """Declare the columns of a DEAP algorithm."""

    def __init__(self, algorithm: Any) -> None:
        self.algorithm = algorithm

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return self.algorithm.get_required_attrs(problem)


def test_an_unsupported_deap_problem_is_refused_at_run_initialization() -> None:
    pytest.importorskip("deap")
    from deap import cma

    from saealib.algorithms import DeapGenerateUpdateAlgorithm

    problem = sphere_problem_bounded_by_five()
    constrained = type(problem)(
        func=problem.func,
        dim=problem.dim,
        n_obj=problem.n_obj,
        direction=problem.direction,
        lb=problem.lb,
        ub=problem.ub,
        constraints=[InequalityConstraint(lambda x: float(sum(x)) - 0.5)],
    )
    algorithm = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.0] * problem.dim, 1.0, lambda_=6)
    )
    with pytest.raises(ConfigurationError, match="unconstrained"):
        _runtime_configured(
            ScriptedOptimizer(strategy=ScaledStrategy(first=DeapColumns(algorithm))),
            constrained,
            SerialEvaluator(),
            seed=11,
        )


def test_a_close_from_a_declaration_iter_stops_before_the_next_element() -> None:
    holder: list[Any] = []
    pulled: list[int] = []

    class Commands:
        def __iter__(self) -> Any:
            if not holder:
                return iter(())
            holder[0].close()
            return self

        def __next__(self) -> Any:
            pulled.append(1)
            raise StopIteration

    class Declares(ColumnSource):
        def get_required_attrs(self, problem: Any) -> Any:
            return Commands()

    box = ChildContainerComponent(second=Declares())
    runtime = commit_runtime(first=box)
    holder.append(runtime)
    try:
        runtime.request(
            ReplaceComponent("strategy.first.first", NamedChildComponent("new"))
        )
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert pulled == []
    finally:
        runtime.close()


def test_a_close_from_a_column_comparison_stops_before_the_next_read() -> None:
    holder: list[Any] = []
    compared: list[int] = []

    class ClosingDefault:
        def __array__(self, dtype: Any = None) -> Any:
            del dtype
            compared.append(1)
            holder[0].close()
            return np.zeros(())

    class First(ScoreColumns):
        def get_required_attrs(self, problem: Any) -> list[Any]:
            return [PopulationAttribute("score", float, (), 0.0)]

    class Closing(ScoreColumns):
        def get_required_attrs(self, problem: Any) -> list[Any]:
            return [PopulationAttribute("score", float, (), ClosingDefault())]

    box = ChildContainerComponent(second=First())
    runtime = commit_runtime(first=box)
    holder.append(runtime)
    try:
        runtime.request(ReplaceComponent("strategy.first.second", Closing()))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert compared
    finally:
        runtime.close()
