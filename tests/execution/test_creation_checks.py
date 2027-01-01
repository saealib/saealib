"""Configurations refused when a runtime or an inner optimization is created."""

from __future__ import annotations

from typing import Any

import pytest
from _support.branch_templates import counting_branch_problem, run_branch_template
from _support.problems import sphere_problem_bounded_by_five
from _support.runtime_control import drive_to_finish
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import (
    baseline_ga,
    individual_strategy,
    rbf_surrogate_manager,
)
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    DirectStrategy,
    DuplicateElimination,
    GenerationBasedStrategy,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    RandomInitializer,
    RatioEvaluation,
    SequentialSelection,
    SerialEvaluator,
    max_gen,
)
from saealib.acquisition import LowerConfidenceBound
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluation_planner import EvaluationPlan
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import Proposal
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import CompositeSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel


def _optimizer(problem: Any, strategy: Any, **options: Any) -> Optimizer:
    parts: dict[str, Any] = {
        "initializer": RandomInitializer(6, 4),
        "termination": max_gen(3),
        **options,
    }
    return Optimizer(problem, strategy=strategy, **parts)


def _ga_with(name: str, component: Any) -> Any:
    algorithm = baseline_ga()
    setattr(algorithm, name, component)
    return algorithm


def test_creation_reports_every_error_and_evaluates_nothing() -> None:
    problem = sphere_problem_bounded_by_five()
    evaluator = ScriptedEvaluator()
    algorithm = _ga_with("crossover", MutationUniform(prob_var=0.5))
    manager = rbf_surrogate_manager()
    manager.training_set = MeanPrediction()
    optimizer = _optimizer(
        problem, individual_strategy(problem, algorithm=algorithm, manager=manager)
    )
    reported = optimizer.validate()
    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=1, evaluator=evaluator)
    diagnostics = refused.value.diagnostics
    assert {str(item.path) for item in diagnostics} == {
        "strategy.algorithm.crossover",
        "strategy.surrogate_manager.training_set",
    }
    assert [str(item) for item in diagnostics] == reported
    for item in diagnostics:
        assert item.message in str(refused.value)
    assert evaluator.submitted == []


@pytest.mark.parametrize(
    "name",
    (
        "crossover",
        "mutation",
        "parent_selection",
        "survivor_selection",
        "duplicate_elimination",
        "integer_crossover",
        "integer_mutation",
        "categorical_crossover",
        "categorical_mutation",
    ),
)
def test_an_operator_of_another_role_is_refused_at_its_place(name: str) -> None:
    wrong = MeanPrediction()
    problem = sphere_problem_bounded_by_five()
    optimizer = _optimizer(problem, DirectStrategy(algorithm=_ga_with(name, wrong)))
    with pytest.raises(ConfigurationError, match="MeanPrediction") as refused:
        optimizer.create_runtime(seed=1)
    (diagnostic,) = refused.value.diagnostics
    assert diagnostic.code == "component_protocol_mismatch"
    assert diagnostic.path == Position.parse(f"strategy.algorithm.{name}")


@pytest.mark.parametrize("value", (None, []))
def test_an_empty_operator_place_is_refused(value: Any) -> None:
    problem = sphere_problem_bounded_by_five()
    incomplete = _ga_with("parent_selection", value)
    place = "strategy.algorithm.parent_selection"
    with pytest.raises(ConfigurationError, match="is empty") as refused:
        _optimizer(problem, DirectStrategy(algorithm=incomplete)).create_runtime()
    assert [str(item.path) for item in refused.value.diagnostics] == [place]
    optimizer = _optimizer(problem, DirectStrategy(algorithm=baseline_ga()))
    with optimizer.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        for command in (
            ReplaceComponent("strategy.algorithm", incomplete),
            ReplaceComponent(place, value),
        ):
            runtime.request(command)
            with pytest.raises(ReplacementRejectedError) as rejected:
                runtime.step()
            assert rejected.value.recoverable is True
            assert [str(item.path) for item in rejected.value.diagnostics] == [place]
        runtime.run()


def test_a_manager_part_of_another_role_is_refused_at_its_place() -> None:
    problem = sphere_problem_bounded_by_five()
    manager = rbf_surrogate_manager()
    manager.surrogate = SequentialSelection()
    optimizer = _optimizer(problem, individual_strategy(problem, manager=manager))
    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=1)
    assert Position.parse("strategy.surrogate_manager.surrogate") in {
        item.path for item in refused.value.diagnostics
    }


def test_a_warning_does_not_refuse_the_creation() -> None:
    class Undeclared(RBFSurrogate):
        provides_uncertainty: Any = None

    problem = sphere_problem_bounded_by_five()
    optimizer = _optimizer(
        problem,
        individual_strategy(
            problem,
            manager=rbf_surrogate_manager(Undeclared(GaussianKernel())),
            acquisition=LowerConfidenceBound(),
        ),
    )
    assert "cannot_verify_surrogate_uncertainty" in {
        item.code for item in optimizer.diagnose() if item.severity is Severity.WARNING
    }
    assert optimizer.validate() == []
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.step()
        assert runtime.result().fe == 6


@pytest.mark.parametrize("entry", ("solve", "branch"))
def test_an_inner_optimization_is_checked_like_a_runtime(entry: str) -> None:
    inner = _optimizer(
        None, DirectStrategy(2, algorithm=_ga_with("crossover", MeanPrediction()))
    )
    inner_problem, calls = counting_branch_problem()
    refused: list[ConfigurationError] = []

    def action(caller: Any, progress: Any) -> None:
        del progress
        with pytest.raises(ConfigurationError) as raised:
            getattr(caller, entry)(
                caller.inner,
                key="inner",
                problem=inner_problem,
                evaluator=SerialEvaluator(),
            )
        refused.append(raised.value)

    runtime, _, caller, _ = run_branch_template(
        action, sphere_problem_bounded_by_five(), attrs={"inner": inner}
    )
    try:
        drive_to_finish(runtime)
    finally:
        runtime.close()
    assert refused
    for error in refused:
        (diagnostic,) = error.diagnostics
        assert diagnostic.code == "component_protocol_mismatch"
        assert str(diagnostic.path).endswith("inner.strategy.algorithm.crossover")
    assert calls["n"] == 0
    assert caller.inner.strategy.algorithm.crossover.__class__ is MeanPrediction


def _managers(value: Any) -> Any:
    manager = CompositeSurrogateManager({"objective": rbf_surrogate_manager()})
    manager.managers = value
    return manager


@pytest.mark.parametrize(
    ("place", "value"),
    (
        ("algorithm.mutation", [MutationUniform(prob_var=0.5)]),
        ("algorithm.mutation", {"a": MutationUniform(prob_var=0.5)}),
        ("algorithm.mutation", object()),
        ("algorithm.duplicate_elimination", [DuplicateElimination()]),
        ("algorithm", [baseline_ga()]),
        ("surrogate_manager", [rbf_surrogate_manager()]),
        ("surrogate_manager", object()),
        ("surrogate_manager.managers", [rbf_surrogate_manager()]),
        ("surrogate_manager.managers", rbf_surrogate_manager()),
        ("surrogate_manager.managers", {}),
        ('surrogate_manager.managers["objective"]', None),
        ('surrogate_manager.managers["objective"]', [rbf_surrogate_manager()]),
    ),
)
def test_a_value_of_another_form_is_refused_at_its_place(
    place: str, value: Any
) -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = individual_strategy(
        problem,
        manager=_managers({"objective": rbf_surrogate_manager()}),
        acquisition=MeanPrediction(),
    )
    owner, _, name = place.removesuffix('["objective"]').rpartition(".")
    holder = getattr(strategy, owner) if owner else strategy
    before = getattr(holder, name)
    setattr(holder, name, {"objective": value} if place.endswith("]") else value)
    path = f"strategy.{place}"
    with pytest.raises(ConfigurationError, match="needs") as refused:
        _optimizer(problem, strategy).create_runtime(seed=1)
    # An unreadable manager also leaves the acquisition without its channel.
    found = {str(item.path) for item in refused.value.diagnostics}
    assert found - {"strategy.acquisition"} == {str(Position.parse(path))}
    if type(value) is object:
        return
    setattr(holder, name, before)
    with _optimizer(problem, strategy).create_runtime(
        seed=1, on_rejection="stop"
    ) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent(path, value))
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert rejected.value.recoverable is True
        assert Position.parse(path) in {
            item.path for item in rejected.value.diagnostics
        }
        runtime.run()


class _Portfolio(ScriptedStrategy):
    """Ask two algorithms in turn, one per generation."""

    def __init__(self, algorithm: Any) -> None:
        super().__init__()
        self.algorithm = algorithm

    def propose(self, population, archive, *, limit, comparator=None):
        algorithm = self.algorithm[self.progress.gen % 2]
        candidates = algorithm.ask(
            population, archive, n_offspring=2, comparator=comparator
        )
        plan = EvaluationPlan.of(candidates.get_array("id"))
        return Proposal(candidates=candidates, plan=plan)

    reads = ("progress.gen", "progress.step", "progress.fe", "progress.decision_count")


def test_a_custom_strategy_can_hold_several_algorithms_in_one_slot() -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = _Portfolio([baseline_ga(), baseline_ga()])
    optimizer = _optimizer(problem, strategy)
    assert optimizer.validate() == []
    place = "strategy.algorithm[1]"
    with optimizer.create_runtime(seed=7, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent(place, MeanPrediction()))
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert [str(item.path) for item in rejected.value.diagnostics] == [place]
        runtime.request(ReplaceComponent(place, baseline_ga()))
        runtime.request(ReplaceComponent("strategy.algorithm[0]", baseline_ga()))
        runtime.run()
        assert runtime.result().gen == 3
    strategy.algorithm = [baseline_ga(), MeanPrediction()]
    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=7)
    assert [str(item.path) for item in refused.value.diagnostics] == [place]


@pytest.mark.parametrize("value", ([], object()))
def test_a_custom_strategy_still_needs_what_it_requires(value: Any) -> None:
    class _Requiring(_Portfolio):
        _required_children = ("algorithm",)

    problem = sphere_problem_bounded_by_five()
    with pytest.raises(ConfigurationError, match="algorithm is not set"):
        _optimizer(problem, _Requiring(value)).create_runtime(seed=1)


class _WithSpare(GenerationBasedStrategy):
    """Hold further components that the strategy does not read."""

    spare: Any = None


@pytest.mark.parametrize("missing", ("surrogate_manager", "acquisition", "both"))
@pytest.mark.parametrize("gen_ctrl", (0, 2))
def test_a_generation_strategy_needs_the_parts_it_reads(
    gen_ctrl: int, missing: str
) -> None:
    problem = sphere_problem_bounded_by_five()
    names = ("surrogate_manager", "acquisition") if missing == "both" else (missing,)
    strategy = _WithSpare(
        gen_ctrl,
        algorithm=baseline_ga(),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=RatioEvaluation(0.5),
    )
    strategy.spare = [rbf_surrogate_manager(), MeanPrediction()]
    codes = {"missing_surrogate_manager": "surrogate_manager"}
    codes["missing_acquisition" if gen_ctrl else "unresolved_input"] = "acquisition"
    with _optimizer(problem, strategy).create_runtime(
        seed=1, on_rejection="stop"
    ) as runtime:
        runtime.step()
        for name in names:
            runtime.request(ReplaceComponent(f"strategy.{name}", None))
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        found = [codes[item.code] for item in rejected.value.diagnostics]
        assert sorted(found) == sorted(names)
        runtime.run()
