"""Evaluation counts and hard budgets that belong to the problem."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.driven_runtimes import scripted_runtime
from _support.evaluation_plans import grouped_plan
from _support.ledger_evaluators import LedgerScriptedEvaluator
from _support.ledger_helpers import CandidateRows, ledger_owner, sequence_candidate_rows
from _support.narrowing import event_context
from _support.problems import constrained_sphere_problem, symbol_sequence_problem
from _support.strategy_builders import baseline_ga
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, SerialEvaluator, max_fe, max_gen
from saealib.callback import GenerationEndEvent, PostAskEvent
from saealib.component.position import Position
from saealib.exceptions import (
    BudgetExhaustedError,
    CheckpointError,
    ValidationError,
)
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import _EvaluationLedger
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.execution.observation import OptimizationState
from saealib.problem import InequalityConstraint, Problem
from saealib.space import SearchSpace, ServiceRegistry, VectorSpace
from saealib.space.representation import RepresentationSpec
from saealib.strategies.direct import DirectStrategy
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)


def _vector_problem(
    *,
    n_obj: int = 1,
    hard_max_fe: int | None = None,
    constraints: list[InequalityConstraint] | None = None,
    source: Problem | None = None,
) -> Problem:
    return Problem(
        func=lambda x: np.full(n_obj, float(np.sum(np.asarray(x, dtype=float) ** 2))),
        dim=2,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
        source=source,
        hard_max_fe=hard_max_fe,
    )


def _registered(
    evaluator: Any,
    root_problem: Problem,
    *others: tuple[Position, Problem],
    **options: Any,
) -> _EvaluationLedger:
    ledger = _EvaluationLedger(evaluator, root_problem, namespace="counts", **options)
    ledger.register_problem(Position.root(), root_problem)
    for position, problem in others:
        ledger.register_problem(position, problem)
    return ledger


class _ProblemRecordingEvaluator(LedgerScriptedEvaluator):
    """Record the problems passed to submit and reattach."""

    def __init__(self) -> None:
        super().__init__()
        self.submit_problems: list[Problem] = []
        self.reattach_problems: list[Problem] = []

    def submit(self, request: Any, problem: Problem) -> Any:
        self.submit_problems.append(problem)
        return super().submit(request, problem)

    def reattach(self, pending: Any, problem: Problem) -> Any:
        self.reattach_problems.append(problem)
        return super().reattach(pending, problem)


class _RunOut:
    def __init__(self, runtime: _Runtime) -> None:
        self.runtime = runtime

    def __enter__(self) -> _Runtime:
        return self.runtime

    def __exit__(self, *exc: Any) -> None:
        self.runtime.close()


def _run_out(runtime: _Runtime) -> _RunOut:
    return _RunOut(runtime)


def test_problem_validates_source_and_budget_and_keeps_them_read_only() -> None:
    base = _vector_problem()
    assert base.source is None
    assert base.hard_max_fe is None

    derived = _vector_problem(source=base, hard_max_fe=3)
    assert derived.source is base
    assert derived.hard_max_fe == 3

    with pytest.raises(ValidationError, match="source must be a Problem"):
        _vector_problem(source=object())  # ty: ignore[invalid-argument-type]
    for bad in (-1, True, 1.5, "2"):
        with pytest.raises(ValidationError, match="hard_max_fe"):
            _vector_problem(hard_max_fe=bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(AttributeError):
        setattr(derived, "source", derived)
    with pytest.raises(AttributeError):
        setattr(derived, "hard_max_fe", 8)


def test_derive_keeps_evaluation_gives_its_own_budget_and_leaves_original() -> None:
    constraint = InequalityConstraint(lambda x: float(x[0]) - 1.0)
    base = _vector_problem(hard_max_fe=5, constraints=[constraint])
    derived = base.derive(lb=[1.0, 1.0], ub=[2.0, 2.0], hard_max_fe=10)

    assert derived.source is base
    assert derived.hard_max_fe == 10
    assert base.hard_max_fe == 5
    assert base.source is None
    np.testing.assert_array_equal(base.lb, [-5.0, -5.0])
    np.testing.assert_array_equal(derived.lb, [1.0, 1.0])
    np.testing.assert_array_equal(derived.ub, [2.0, 2.0])
    assert derived.constraints == base.constraints
    point = np.array([1.5, 1.5])
    np.testing.assert_allclose(derived.evaluate(point), base.evaluate(point))

    same_bounds = base.derive(hard_max_fe=7)
    np.testing.assert_array_equal(same_bounds.lb, base.lb)
    np.testing.assert_array_equal(same_bounds.ub, base.ub)
    assert same_bounds.source is base
    assert same_bounds.hard_max_fe == 7

    copied_budget = base.derive()
    assert copied_budget.source is base
    assert copied_budget.hard_max_fe is None

    with pytest.raises(ValidationError, match="hard_max_fe"):
        base.derive(hard_max_fe=-2)


def test_derive_preserves_mixed_variables_constraints_and_spaces() -> None:
    variables: list[Variable] = [
        ContinuousVariable(0.0, 2.0),
        IntegerVariable(1, 5),
        CategoricalVariable(["a", "b", "c"]),
    ]
    constraints = [InequalityConstraint(lambda x: float(x[0]) - 1.5)]
    base = Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float)))]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=variables,
        constraints=constraints,
    )
    derived = base.derive(lb=[0.5, 2.0, 0.0], ub=[1.5, 4.0, 2.0])

    assert [type(v) for v in derived.variables] == [
        ContinuousVariable,
        IntegerVariable,
        CategoricalVariable,
    ]
    assert [v.lb for v in derived.variables] == [0.5, 2.0, 0.0]
    assert [v.ub for v in derived.variables] == [1.5, 4.0, 2.0]
    np.testing.assert_array_equal(derived.continuous_mask, [True, False, False])
    np.testing.assert_array_equal(derived.integer_mask, [False, True, False])
    np.testing.assert_array_equal(derived.categorical_mask, [False, False, True])
    np.testing.assert_array_equal(derived.n_categories, [0, 0, 3])
    assert derived.constraints == constraints
    np.testing.assert_array_equal(base.lb, [0.0, 1.0, 0.0])
    with pytest.raises(ValidationError, match="categorical"):
        base.derive(lb=[0.5, 2.0, 1.0], ub=[1.5, 4.0, 2.0])

    rounded = base.derive(lb=[0.2, 1.5, 0.0], ub=[1.8, 3.7, 2.0])
    assert (rounded.variables[0].lb, rounded.variables[0].ub) == (0.2, 1.8)
    assert (rounded.variables[1].lb, rounded.variables[1].ub) == (2.0, 3.0)
    assert (rounded.lb[1], rounded.ub[1]) == (2.0, 3.0)
    np.testing.assert_array_equal(rounded.continuous_mask, base.continuous_mask)
    np.testing.assert_array_equal(rounded.integer_mask, base.integer_mask)
    np.testing.assert_array_equal(rounded.categorical_mask, base.categorical_mask)
    np.testing.assert_array_equal(rounded.n_categories, base.n_categories)
    with pytest.raises(ValidationError, match="lb must be <= ub"):
        base.derive(lb=[0.2, 3.1, 0.0], ub=[1.8, 3.9, 2.0])

    class MyContinuous(ContinuousVariable):
        pass

    class MyInteger(IntegerVariable):
        pass

    with pytest.raises(ValidationError, match="ContinuousVariable subclass"):
        MyContinuous(0.0, 1.0)._with_bounds(0.2, 0.8)
    with pytest.raises(ValidationError, match="IntegerVariable subclass"):
        MyInteger(0, 5)._with_bounds(1, 4)

    class MyVariable(Variable):
        lb = 0.0
        ub = 1.0

        def repair(self, x: Any) -> np.ndarray:
            return np.asarray(x)

    with pytest.raises(ValidationError, match="MyVariable cannot rebuild"):
        MyVariable()._with_bounds(0.2, 0.8)
    with pytest.raises(ValidationError, match="ContinuousVariable subclass"):
        Problem(
            func=lambda x: np.asarray([float(np.sum(x))]),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[MyContinuous(0.0, 1.0)],
        ).derive(lb=[0.2], ub=[0.8])

    space = symbol_sequence_problem()
    same = space.derive(hard_max_fe=4)
    assert same.space is space.space
    assert same.source is space
    assert same.hard_max_fe == 4
    with pytest.raises(ValidationError):
        space.derive(lb=[1, 1], ub=[2, 2])

    class BatchProblem(Problem):
        def evaluate_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            values = np.sum(np.asarray(x, dtype=float) ** 2, axis=1, keepdims=True)
            return values, np.zeros((len(x), 0), dtype=float)

    batch = BatchProblem(
        func=lambda x: np.asarray([float(np.sum(x**2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    batch_derived = batch.derive(lb=[-1.0, -1.0], ub=[1.0, 1.0])
    assert type(batch_derived) is BatchProblem
    result = batch_derived.evaluate_batch(np.array([[0.5, 0.5]]))
    assert result is not None
    assert result[0].shape == (1, 1)

    pymoo = pytest.importorskip("pymoo")
    del pymoo
    from pymoo.problems import get_problem

    from saealib import PymooProblem

    wrapped = PymooProblem(get_problem("sphere", n_var=2))
    wrapped_derived = wrapped.derive(lb=[1.0, 1.0], ub=[2.0, 2.0])
    assert type(wrapped_derived) is PymooProblem
    np.testing.assert_array_equal(wrapped.lb, [0.0, 0.0])
    point = np.array([1.5, 1.5])
    np.testing.assert_allclose(wrapped_derived.evaluate(point), wrapped.evaluate(point))


def test_derive_keeps_space_services_and_refuses_customized_ones() -> None:
    class Encoder:
        def encode(self, genomes: Any) -> np.ndarray:
            return np.asarray(genomes.array)

    base = _vector_problem()
    encoder = Encoder()
    base.space.services.register("FeatureEncoder", encoder)
    derived = base.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])
    assert derived.space.services.get("FeatureEncoder") is encoder
    assert isinstance(derived.space, VectorSpace)
    assert isinstance(base.space, VectorSpace)
    assert derived.space.atol == base.space.atol
    assert derived.space.rtol == base.space.rtol

    for name in ("SamplingService", "ValidationService", "BoundsService"):
        custom = _vector_problem()
        service = SimpleNamespace(bounds=custom.space.services.get(name))
        custom.space.services.register(name, service)
        with pytest.raises(ValidationError, match=f"custom {name}"):
            custom.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])

    class CustomSpace(VectorSpace):
        pass

    spaced = Problem(
        func=lambda x: np.asarray([float(np.sum(x**2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=CustomSpace(2, [-5.0, -5.0], [5.0, 5.0]),
    )
    with pytest.raises(ValidationError, match="_with_bounds"):
        spaced.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])

    class MinimalSpace:
        def __init__(self) -> None:
            self._representation = RepresentationSpec(kind="vector", parameters=())
            self._services = ServiceRegistry()

        @property
        def representation(self) -> RepresentationSpec:
            return self._representation

        @property
        def services(self) -> ServiceRegistry:
            return self._services

        def sample(self, n: int, rng: Any = None) -> Any:
            raise NotImplementedError

        def validate(self, genomes: Any) -> Any:
            raise NotImplementedError

    minimal = MinimalSpace()
    assert isinstance(minimal, SearchSpace)
    minimal_problem = Problem(
        func=lambda x: np.asarray([float(np.sum(x**2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=minimal,
    )
    assert minimal_problem.derive(hard_max_fe=4).hard_max_fe == 4
    with pytest.raises(ValidationError, match="MinimalSpace cannot change its bounds"):
        minimal_problem.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])


def test_derived_problems_share_source_counts_and_unrelated_ones_do_not() -> None:
    base = _vector_problem(hard_max_fe=20)
    left = base.derive(hard_max_fe=20)
    right = base.derive(hard_max_fe=20)
    other = _vector_problem()
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(
        evaluator,
        left,
        (Position.parse("strategy.right"), right),
        (Position.parse("strategy.other"), other),
    )
    ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=left,
    )
    ledger.issue(
        grouped_plan([3, 4, 5]),
        CandidateRows([3, 4, 5]),
        owner=ledger_owner(),
        step=1,
        problem=right,
    )
    ledger.issue(
        grouped_plan([6]),
        CandidateRows([6]),
        owner=ledger_owner(),
        step=2,
        problem=other,
    )

    assert ledger.charged == 2
    assert ledger.charged_for(left) == 2
    assert ledger.charged_for(right) == 3
    assert ledger.charged_for(base) == 5
    assert ledger.charged_for(other) == 1
    assert ledger.remaining_fe(base) == 15
    assert ledger.remaining_fe(other) is None


def test_three_problem_chain_charges_every_source() -> None:
    first = _vector_problem(hard_max_fe=10)
    second = first.derive(hard_max_fe=10)
    third = second.derive(hard_max_fe=10)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, third)
    ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=third,
    )

    assert ledger.charged_for(first) == 2
    assert ledger.charged_for(second) == 2
    assert ledger.charged_for(third) == 2
    assert ledger.remaining_fe(third) == 8
    entries = ledger.export_state()["problems"]
    assert [(entry["key"], entry["fe"]) for entry in entries] == [
        (["", 0], 2),
        (["", 1], 2),
        (["", 2], 2),
    ]


def test_smallest_chain_remainder_refuses_before_submitting_without_a_charge() -> None:
    base = _vector_problem(hard_max_fe=2)
    left = base.derive(hard_max_fe=5)
    right = base.derive(hard_max_fe=5)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, left, (Position.parse("strategy.right"), right))
    ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=left,
    )
    assert len(evaluator.submitted) == 1
    assert ledger.charged_for(base) == 2

    ledger.issue(
        grouped_plan([3]),
        CandidateRows([3]),
        owner=ledger_owner(),
        step=1,
        problem=right,
    )
    assert len(evaluator.submitted) == 1
    assert ledger.charged_for(base) == 2
    assert ledger.charged_for(right) == 0
    assert ledger.remaining_fe(right) == 0

    tight_base = _vector_problem(hard_max_fe=5)
    tight = tight_base.derive(hard_max_fe=3)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, tight)
    ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=tight,
    )
    ledger.issue(
        grouped_plan([3, 4]),
        CandidateRows([3, 4]),
        owner=ledger_owner(),
        step=1,
        problem=tight,
    )
    assert len(evaluator.submitted) == 1
    assert ledger.charged_for(tight) == 2
    assert ledger.charged_for(tight_base) == 2
    assert ledger.remaining_fe(tight) == 1


def test_holds_and_failures_are_counted_per_chain_problem() -> None:
    base = _vector_problem(hard_max_fe=3)
    derived = base.derive(hard_max_fe=10)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, derived)
    hold = ledger.hold_budget(2, problem=derived)
    assert ledger.remaining_fe(derived) == 1
    with pytest.raises(BudgetExhaustedError):
        ledger.hold_budget(2, problem=derived)
    assert ledger.charged_for(base) == 0

    ledger.issue(
        grouped_plan([1]),
        CandidateRows([1]),
        owner=ledger_owner(),
        step=0,
        problem=derived,
        hold=hold,
    )
    assert ledger.charged_for(base) == 1
    assert ledger.charged_for(derived) == 1
    assert ledger.remaining_fe(derived) == 1
    ledger.release(hold)
    assert ledger.remaining_fe(derived) == 2

    split_base = _vector_problem(hard_max_fe=2)
    split = split_base.derive(hard_max_fe=20)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, split)
    ledger.hold_budget(2, problem=split)
    with pytest.raises(ValidationError, match="another problem"):
        ledger.issue(
            grouped_plan([1]),
            CandidateRows([1]),
            owner=ledger_owner(),
            step=0,
            problem=split_base,
            hold=ledger.holds[0],
        )

    free_holder = _vector_problem()
    budgeted = _vector_problem(hard_max_fe=10)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(
        evaluator,
        free_holder,
        (Position.parse("strategy.budgeted"), budgeted),
    )
    free_hold = ledger.hold_budget(1, problem=free_holder)
    assert not free_hold.limits
    with pytest.raises(ValidationError, match="another problem"):
        ledger.issue(
            grouped_plan([1]),
            CandidateRows([1]),
            owner=ledger_owner(),
            step=0,
            problem=budgeted,
            hold=free_hold,
        )

    failed_base = _vector_problem(hard_max_fe=10)
    failed = failed_base.derive(hard_max_fe=10)
    failed_evaluator = LedgerScriptedEvaluator()
    failed_evaluator.steps[1] = [("fail", 0)]
    failed_ledger = _registered(failed_evaluator, failed, retry_limit=1)
    failed_ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=failed,
    )
    failed_evaluator.available = 1
    arrivals = failed_ledger.poll()
    assert not arrivals[-1].final
    assert failed_ledger.charged_for(failed) == 4
    assert failed_ledger.charged_for(failed_base) == 4
    failed_evaluator.available = 1
    arrivals = failed_ledger.poll()
    assert arrivals[-1].final
    assert failed_ledger.charged_for(failed) == 4
    assert failed_ledger.charged_for(failed_base) == 4


def test_counts_belong_to_the_run_not_to_the_problem() -> None:
    problem = _vector_problem(hard_max_fe=5)
    first = _registered(LedgerScriptedEvaluator(), problem)
    first.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=problem,
    )
    assert first.charged_for(problem) == 2

    second = _registered(LedgerScriptedEvaluator(), problem)
    assert second.charged_for(problem) == 0
    assert second.remaining_fe(problem) == 5


def test_request_problem_drives_validation_codec_submit_and_reattach() -> None:
    root = _vector_problem(n_obj=1)
    other = _vector_problem(n_obj=2)
    evaluator = _ProblemRecordingEvaluator()
    ledger = _registered(evaluator, root, (Position.parse("strategy.inner"), other))
    ticket = ledger.issue(
        grouped_plan([1]),
        CandidateRows([1]),
        owner=ledger_owner(),
        step=0,
        problem=other,
    )
    assert evaluator.submit_problems == [other]
    record = ticket.requests[0]
    assert record.handle is not None
    assert record.handle.backend_token[1] is other
    evaluator.available = 1
    arrival = ledger.poll()[0]
    assert arrival.f.shape == (1, 2)
    assert arrival.final

    live = _ProblemRecordingEvaluator()
    live_ledger = _registered(live, root, (Position.parse("strategy.inner"), other))
    live_ledger.issue(
        grouped_plan([1]),
        CandidateRows([1]),
        owner=ledger_owner(),
        step=0,
        problem=other,
    )
    state = live_ledger.export_state()
    restored = _EvaluationLedger.from_state(
        state,
        live,
        {
            ("", 0): root,
            ("strategy.inner", 0): other,
        },
    )
    assert live.reattach_problems == [other]
    restored_ticket = restored._tickets[0]
    handle = restored_ticket.requests[0].handle
    assert handle is not None
    assert handle.backend_token[1] is other

    sequence = symbol_sequence_problem()
    codec_ledger = _registered(
        LedgerScriptedEvaluator(),
        root,
        (Position.parse("strategy.sequence"), sequence),
    )
    codec_ledger.issue(
        grouped_plan([1, 2]),
        sequence_candidate_rows(),
        owner=ledger_owner(),
        step=0,
        problem=sequence,
    )
    exported = codec_ledger.export_state()
    assert exported["records"][0]["payload"] == {"items": [["a"], ["b", "a"]]}


def test_export_and_restore_keep_several_problem_counts_budgets_and_live_work() -> None:
    base = _vector_problem(hard_max_fe=3)
    left = base.derive(hard_max_fe=8)
    right = base.derive(hard_max_fe=8)
    evaluator = LedgerScriptedEvaluator()
    ledger = _registered(evaluator, left, (Position.parse("strategy.right"), right))
    ledger.issue(
        grouped_plan([1, 2]),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
        problem=left,
    )
    ledger.issue(
        grouped_plan([3]),
        CandidateRows([3]),
        owner=ledger_owner(),
        step=1,
        problem=right,
    )
    state = ledger.export_state()
    problems = {("", 0): left, ("", 1): base, ("strategy.right", 0): right}
    assert [
        (item["key"], item["fe"], item["hard_max_fe"]) for item in state["problems"]
    ] == [
        (["", 0], 2, 8),
        (["", 1], 3, 3),
        (["strategy.right", 0], 1, 8),
    ]
    assert all("problem" in item for item in state["records"])

    restored = _EvaluationLedger.from_state(state, evaluator, problems)
    assert restored.charged_for(left) == 2
    assert restored.charged_for(base) == 3
    assert restored.charged_for(right) == 1
    assert restored.remaining_fe(left) == 0
    assert restored.remaining_fe(right) == 0
    evaluator.available = 2
    arrivals = restored.poll()
    assert len(arrivals) == 2
    restored.issue(
        grouped_plan([4]),
        CandidateRows([4]),
        owner=ledger_owner(),
        step=2,
        problem=right,
    )
    assert restored.charged_for(right) == 1
    assert restored.charged_for(base) == 3

    with pytest.raises(CheckpointError, match="missing problem"):
        _EvaluationLedger.from_state(state, evaluator, {("", 0): left, ("", 1): base})
    without_source = dict(state)
    without_source["problems"] = [
        item for item in state["problems"] if item["key"] != ["", 1]
    ]
    with pytest.raises(CheckpointError, match=r"source problem.*missing"):
        _EvaluationLedger.from_state(without_source, evaluator, problems)
    wrong_budget = base.derive(hard_max_fe=9)
    with pytest.raises(CheckpointError, match="budget"):
        _EvaluationLedger.from_state(
            state,
            evaluator,
            {("", 0): left, ("", 1): base, ("strategy.right", 0): wrong_budget},
        )
    unknown_version = dict(state)
    unknown_version["version"] = 4
    with pytest.raises(CheckpointError):
        _EvaluationLedger.from_state(unknown_version, evaluator, problems)


def test_problem_must_be_registered_and_arguments_are_required() -> None:
    problem = _vector_problem()
    other = _vector_problem()
    ledger = _EvaluationLedger(SerialEvaluator(), problem, namespace="counts")
    with pytest.raises(TypeError):
        ledger.issue(
            grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0
        )  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        ledger.hold_budget(1)  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        ledger.identities(
            grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0
        )  # ty: ignore[missing-argument]
    with pytest.raises(ValidationError, match="not registered"):
        ledger.issue(
            grouped_plan([1]),
            CandidateRows([1]),
            owner=ledger_owner(),
            step=0,
            problem=problem,
        )
    ledger.register_problem(Position.root(), problem)
    ledger.register_problem(Position.root(), other)
    assert ledger._record_for(other).key == ("", 1)
    with pytest.raises(TypeError):
        _EvaluationLedger(SerialEvaluator(), problem, namespace="counts", hard_max_fe=1)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        _runtime_configured(object(), problem, SerialEvaluator(), hard_max_fe=1)


def test_runtime_fe_progress_events_history_and_remaining_budget() -> None:
    node = ScriptedStrategy(n=2)
    runtime = scripted_runtime(
        node,
        hard_max_fe=4,
        history_channels=("summary", "evaluation"),
    )
    seen: list[tuple[int, int | None]] = []
    try:
        runtime.callbacks.register(
            GenerationEndEvent,
            lambda event: seen.append(
                (event_context(event).fe, event_context(event).remaining_fe)
            ),
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.observation.fe == 2
        assert runtime.optimization.observation.remaining_fe == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        final = runtime.optimization.observation
        assert final.fe == 4
        assert final.remaining_fe == 0
        assert final.finish_reason == "hard_max_fe"
        assert [call[1].fe for call in node.calls] == [0, 2]
        assert seen == [(4, 0)]
        assert runtime.optimization.history is not None
        summary = runtime.optimization.history.channel("summary")
        assert summary["fe"].tolist() == [2, 4]
        evaluation = runtime.optimization.history.channel("evaluation")
        assert evaluation["fe_before"].tolist() == [0, 2]
        assert evaluation["fe_after"].tolist() == [2, 4]
        assert runtime.ledger.remaining_fe(runtime.optimization.problem) == 0
    finally:
        runtime.close()


def test_optimization_state_requires_remaining_fe() -> None:
    problem = constrained_sphere_problem()
    with pytest.raises(TypeError):
        OptimizationState(  # ty: ignore[missing-argument]
            step=0,
            gen=0,
            fe=0,
            decision_count=0,
            population=SimpleNamespace(),
            archive=SimpleNamespace(),
            pareto_archive=SimpleNamespace(),
            problem=problem,
            direction=problem.direction,
            n_obj=problem.n_obj,
            entropy=0,
            seed=0,
            data={},
            position=Position.root(),
        )


def test_role_event_context_reports_remaining_fe() -> None:
    problem = constrained_sphere_problem().derive(hard_max_fe=6)
    root = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=baseline_ga(problem)),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(3),
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=1)
    seen: list[tuple[int, int | None]] = []
    try:
        runtime.callbacks.register(
            PostAskEvent,
            lambda event: seen.append(
                (event_context(event).fe, event_context(event).remaining_fe)
            ),
        )
        for _ in range(10):
            if runtime.step() is StepStatus.FINISHED:
                break
        assert (2, 4) in seen
        assert all(remaining == 6 - fe for fe, remaining in seen)
    finally:
        runtime.close()


def test_runtime_uses_the_smallest_budget_in_the_chain_and_keeps_max_fe() -> None:
    base = constrained_sphere_problem()
    source = base.derive(hard_max_fe=6)
    problem = source.derive(hard_max_fe=10)
    evaluator = SerialEvaluator()
    root = Optimizer(
        strategy=DirectStrategy(n_offspring=4, algorithm=baseline_ga(problem)),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(99),
    )
    with _run_out(_runtime_configured(root, problem, evaluator, seed=1)) as runtime:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.fe == 6
        assert observation.remaining_fe == 0
        assert observation.finish_reason == "hard_max_fe"
        assert runtime.ledger.charged_for(problem) == 6
        assert runtime.ledger.charged_for(source) == 6
        assert runtime.ledger.charged_for(base) == 6

    unbounded = constrained_sphere_problem()
    budgeted = unbounded.derive(hard_max_fe=10)
    root = Optimizer(
        strategy=DirectStrategy(n_offspring=4, algorithm=baseline_ga(budgeted)),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(99),
    )
    with _run_out(
        _runtime_configured(root, budgeted, SerialEvaluator(), seed=1)
    ) as runtime:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.fe == 10
        assert observation.remaining_fe == 0
        assert observation.finish_reason == "hard_max_fe"

    capped_problem = constrained_sphere_problem()
    root = Optimizer(
        strategy=DirectStrategy(n_offspring=4, algorithm=baseline_ga(capped_problem)),
        initializer=RandomInitializer(4, 4),
        termination=max_fe(10),
    )
    with _run_out(
        _runtime_configured(root, capped_problem, SerialEvaluator(), seed=1)
    ) as runtime:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.fe == 12
        assert observation.remaining_fe is None
        assert observation.finish_reason == "termination"
