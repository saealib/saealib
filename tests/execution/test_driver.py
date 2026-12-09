"""Behaviour of the runtime that drives a root optimization node."""

from __future__ import annotations

import collections.abc
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import saealib.execution.driver as driver_module
from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.bindings import _BindingStore
from saealib.component.boundary import _assign_ids
from saealib.component.config import _construction_of
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution.driver import _Runtime
from saealib.execution.driving import (
    OptimizationStrategy,
    Progress,
    Proposal,
    StepStatus,
    StopRequest,
)
from saealib.execution.evaluator import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    SerialEvaluator,
)
from saealib.execution.ledger import EvaluationPlan, PlannedEvaluation, _TicketState
from saealib.policies.evaluation import _aggregate_repeated_updates
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.termination import (
    Termination,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)

# --------------------------------------------------------------------- setup


class CandidateSource(Component):
    """A component whose role method fills a population of candidate rows."""

    def fill(self, candidates: Population) -> None:
        """Fill the rows of ``candidates``."""
        raise NotImplementedError


register_role(
    CandidateSource,
    Role(
        name="candidate_source",
        methods=(
            RoleMethod(
                name="fill",
                parameters=(ParameterSpec("candidates"),),
                returns="nothing; the argument holds the new rows",
            ),
        ),
    ),
)


class ColumnSource(Component):
    """A component that declares population columns for the run."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the columns the component needs."""
        raise NotImplementedError


register_role(
    ColumnSource,
    Role(
        name="column_source",
        methods=(
            RoleMethod(
                "get_required_attrs",
                (ParameterSpec("problem"),),
                "the column declarations",
            ),
        ),
    ),
)


class ScoreColumns(ColumnSource):
    """Declare one extra float column."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        return [PopulationAttribute("score", np.float64, (), default=np.nan)]


class IntegerScoreColumns(ColumnSource):
    """Declare the same column with another dtype."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        return [PopulationAttribute("score", np.int64, (), default=0)]


class Drawer(CandidateSource):
    """Draw the genomes of a candidate population from the bound stream."""

    def fill(self, candidates: Population) -> None:
        genomes = self.problem.space.sample(len(candidates), self.rng)
        candidates.update_array("x", np.asarray(genomes.array, dtype=float))


@runtime_parameters("refuse")
class CountedDrawer(CandidateSource):
    """Draw one number from the bound stream and count the calls."""

    def __init__(self, refuse: bool = False) -> None:
        self.calls = 0
        self.draws: list[float] = []
        self.refuse = refuse

    def fill(self, candidates: Population) -> None:
        self.calls += 1
        if self.refuse:
            raise RuntimeError("the child refused")
        self.draws.append(float(self.rng.normal()))


@runtime_parameters("value")
class Recorder(Component):
    """Record the values external writes assign to ``value``."""

    def __init__(self, refuse: int = 0) -> None:
        self._value = 0
        self.refuse = refuse
        self.log: list[int] = []

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        if self.refuse > 0:
            self.refuse -= 1
            raise RuntimeError("the setter refused")
        self.log.append(int(value))
        self._value = int(value)


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _keep(population: Population, source: Population, rows: Any) -> None:
    """Append evaluated candidate rows to ``population`` with their IDs."""
    for row in rows:
        population._append_internal(
            {
                "genome": source.genomes.take([int(row)]),
                "f": np.asarray(source.get_array("f")[int(row)], dtype=float),
                "g": np.asarray(source.get_array("g")[int(row)], dtype=float),
                "cv": float(source.get_array("cv")[int(row)]),
                "id": int(source.get_array("id")[int(row)]),
                "objective_source": int(source.get_array("objective_source")[int(row)]),
            },
            preserve_ids=True,
        )


@runtime_parameters("marker", "write_target", "n", "plan_factory", "stop")
class Strategy(OptimizationStrategy):
    """A small generational node over the problem's vector space."""

    def __init__(
        self,
        *,
        n: int = 4,
        completion: str = "complete_batch",
        plan_factory: Any = None,
        children: int = 0,
        target: Component | None = None,
        vary: bool = False,
        alternate: bool = False,
        generations: int = 1,
    ) -> None:
        self.n = n
        self.completion = completion
        self.plan_factory = plan_factory
        self.generator = Drawer()
        self.children = [CountedDrawer() for _ in range(children)]
        self.spy: CountedDrawer | None = None
        self.columns: ColumnSource | None = None
        self.target = Recorder() if target is None else target
        self.vary = vary
        self.alternate = alternate
        self.generations = generations
        self.stop_reason = "enough"
        self.calls: list[tuple[str, Progress, int | None]] = []
        self.applied: list[dict[str, Any]] = []
        self.proposals: list[Any] = []
        self.attempts: list[int] = []
        self.fail_on_call: dict[int, BaseException] = {}
        self.fail_apply_on: dict[int, BaseException] = {}
        self.write_target = False
        self.stop = False
        self.marker = 0

    # -- proposal path

    def _candidates(self, population: Population, attempt: int) -> Population:
        offspring = population.empty_like(capacity=self.n)
        for _ in range(self.n):
            offspring.append({})
        for child in self.children:
            child.fill(offspring)
        self.generator.fill(offspring)
        if self.spy is not None:
            self.spy.fill(offspring)
        if (self.vary and attempt > 1) or (self.alternate and attempt % 2 == 0):
            shifted = np.asarray(offspring.get_array("x")[: len(offspring)]) + 0.5
            offspring.update_array("x", shifted)
        return offspring

    def _plan(self, offspring: Population) -> EvaluationPlan:
        if self.plan_factory is not None:
            return self.plan_factory(self, offspring)
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        return EvaluationPlan.of(ids)

    def _propose(
        self,
        population: Population,
        archive: Any,
        progress: Progress,
        limit: int | None,
    ) -> Proposal:
        role = "propose" if progress.step else "initialize"
        self.calls.append((role, progress, limit))
        self.attempts.append(progress.step)
        attempt = self.attempts.count(progress.step)
        call = len(self.attempts)
        if self.write_target:
            self.target.value = 1
            self.target.value = 2
            assert self.other is not None
            self.other.value = 3
        if call in self.fail_on_call:
            self.marker = progress.step
            self.rng.normal(size=3)
            raise self.fail_on_call[call]
        offspring = self._candidates(population, attempt)
        plan = self._plan(offspring)
        self.proposals.append(plan)
        return Proposal(
            candidates=offspring,
            plan=plan,
            predictions=(progress.step, limit),
            plan_state={"step": progress.step},
            generations=self.generations,
        )

    def initialize(self, population, archive, *, progress, limit):
        return self._propose(population, archive, progress, limit)

    def propose(self, population, archive, *, progress, limit):
        return self._propose(population, archive, progress, limit)

    # -- result path

    def apply_results(self, results, population, archive, *, progress):
        arrived = np.asarray(results.evaluated, dtype=bool) & np.asarray(
            results.arrived, dtype=bool
        )
        rows = np.flatnonzero(arrived)
        self.applied.append(
            {
                "step": progress.step,
                "ids": np.asarray(
                    results.candidates.get_array("id")[: len(results.candidates)]
                ).tolist(),
                "x": np.asarray(
                    results.candidates.get_array("x")[: len(results.candidates)]
                )
                .round(9)
                .tolist(),
                "evaluated": np.asarray(results.evaluated, dtype=bool).tolist(),
                "arrived": np.asarray(results.arrived, dtype=bool).tolist(),
                "final": results.final,
                "predictions": results.predictions,
                "plan_state": results.plan_state,
            }
        )
        _keep(population, results.candidates, rows)
        if len(self.applied) in self.fail_apply_on:
            raise self.fail_apply_on[len(self.applied)]
        return StopRequest(reason=self.stop_reason) if self.stop else None


class ScriptedEvaluator(Evaluator):
    """Deliver prepared update blocks for the requests a run submits."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = []
        self.updates: list[EvaluationUpdate] = []
        self.script: dict[int, list[tuple[str, int]]] = {}
        self.default_script: list[tuple[str, int]] = [("complete", 0)]
        self.delays: dict[int, int] = {}
        self.applied: dict[int, set[int]] = {}
        self.fail_submit: BaseException | None = None
        self.fail_requests: set[int] = set()
        self.fail_collect: BaseException | None = None
        self.fail_ack: BaseException | None = None
        self.malformed = False
        self.cancelled: list[int] = []
        self.collects = 0

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if self.fail_submit is not None:
            error, self.fail_submit = self.fail_submit, None
            raise error
        if int(request.request_id) in self.fail_requests:
            raise RuntimeError("the queued request failed")
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        if self.fail_ack is not None:
            error, self.fail_ack = self.fail_ack, None
            raise error
        super().acknowledge(handle, sequence)

    def cancel(self, handle: EvaluationHandle) -> bool:
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        self.collects += 1
        if self.fail_collect is not None:
            error, self.fail_collect = self.fail_collect, None
            raise error
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        remaining = self.delays.get(request_id, 0)
        if remaining:
            self.delays[request_id] = remaining - 1
            return []
        steps = self.script.setdefault(request_id, list(self.default_script))
        kind, count = steps.pop(0) if steps else ("complete", 0)
        if kind == "silent":
            return []
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        done = set(self.applied.get(request_id, ()))
        remaining_ids = [
            int(value) for value in request.candidate_ids if int(value) not in done
        ]
        if kind in {"fail", "missing"}:
            if self.malformed:
                remaining_ids = [int(value) + 1000 for value in request.candidate_ids]
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                np.asarray(remaining_ids, dtype=np.int64),
                None,
                EvaluationErrorInfo("Boom", "scripted failure"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        ids = np.asarray(
            remaining_ids[: max(1, count)] if kind == "partial" else remaining_ids,
            dtype=np.int64,
        )
        self.applied[request_id] = done | set(ids.tolist())
        update = EvaluationUpdate(
            request.request_id,
            (
                EvaluationStatus.PARTIAL
                if kind == "partial"
                else EvaluationStatus.COMPLETED
            ),
            ids,
            self._result(request, ids, problem),
            None,
            sequence,
        )
        self.updates.append(update)
        return [update]

    def _result(
        self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
    ) -> EvaluationResult:
        rows = [int(np.flatnonzero(request.candidate_ids == value)[0]) for value in ids]
        nested = EvaluationRequest(
            request.request_id,
            ids,
            request.payload.take(np.asarray(rows, dtype=np.intp)),
            request.outputs,
            request.metadata,
        )
        result = SerialEvaluator().evaluate_request(nested, problem)
        result.candidate_ids = np.array(ids, dtype=np.int64)
        result.__post_init__()
        return result


def _make(
    strategy: Strategy | None = None,
    evaluator: Evaluator | None = None,
    **options: Any,
) -> _Runtime:
    node = Strategy() if strategy is None else strategy
    return _Runtime(
        node,
        _problem(),
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 11),
        **options,
    )


def _fail_step(runtime: _Runtime, error: BaseException, cap: int = 10) -> None:
    """Drive the open trial until the scripted failure is raised."""
    for _ in range(cap):
        try:
            runtime.step()
        except BaseException as raised:
            assert raised is error, raised
            return
    raise AssertionError("the failure never surfaced")


def _settle(runtime: _Runtime) -> StepStatus:
    """Drive the open trial to its next status."""
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _run(runtime: _Runtime, steps: int) -> list[StepStatus]:
    """Drive published steps, waiting while a trial stays open."""
    statuses: list[StepStatus] = []
    published = 0
    for _ in range(steps * 20 + 20):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            break
        if status is StepStatus.ADVANCED:
            published += 1
            if published >= steps:
                break
    return statuses


def _rows(collection: Any) -> dict[str, Any]:
    size = len(collection)
    return {
        "id": np.asarray(collection.get_array("id")[:size]).tolist(),
        "x": np.asarray(collection.get_array("x")[:size]).round(12).tolist(),
        "f": np.asarray(collection.get_array("f")[:size]).round(12).tolist(),
        "cv": np.asarray(collection.get_array("cv")[:size]).round(12).tolist(),
    }


def _published(runtime: _Runtime) -> dict[str, Any]:
    return {
        "population": _rows(runtime.population),
        "archive": _rows(runtime.archive),
        "pareto_archive": _rows(runtime.pareto_archive),
        "decision_count": runtime.decision_count,
        "step": runtime.step_index,
    }


def _holds(rows: list[list[float]], row: list[float]) -> bool:
    """Return whether ``rows`` holds a row equal to ``row`` up to rounding."""
    return any(np.allclose(candidate, row, rtol=0.0, atol=1e-6) for candidate in rows)


def _step_calls(node: Strategy) -> dict[int, tuple[Any, ...]]:
    """Return the progress and limit the node saw, once per step."""
    seen: dict[int, tuple[Any, ...]] = {}
    for _, progress, limit in node.calls:
        seen[progress.step] = (
            progress.step,
            progress.fe,
            progress.decision_count,
            limit,
        )
    return seen


def _roles(runtime: _Runtime) -> list[tuple[str, str, str]]:
    trace = runtime.hooks.trace or []
    return [(str(record.position), record.method, record.status) for record in trace]


# ------------------------------------------------------------ the step table


def test_a_step_publishes_once_and_advances() -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 1
        assert runtime.decision_count == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 2
        assert runtime.decision_count == 1
        assert len(runtime.population) == 8
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_a_stop_request_finishes_the_run() -> None:
    node = Strategy()
    node.stop = True
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finished
        assert runtime.finish_reason == "enough"
        assert runtime.step_index == 1
        assert runtime.step() is StepStatus.FINISHED
        assert len(node.applied) == 1
    finally:
        runtime.close()


def test_an_empty_proposal_finishes_the_run() -> None:
    node = Strategy(n=0, plan_factory=lambda strategy, offspring: EvaluationPlan())
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "empty_proposal"
        assert runtime.ledger.charged == 0
        assert runtime.step_index == 1
        assert runtime.step() is StepStatus.FINISHED
    finally:
        runtime.close()


def test_a_zero_row_request_counts_as_a_decision() -> None:
    node = Strategy(n=0)
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.decision_count == 1
        assert runtime.ledger.charged == 0
    finally:
        runtime.close()


def test_a_candidates_only_step_applies_without_evaluating() -> None:
    node = Strategy(plan_factory=lambda strategy, offspring: EvaluationPlan())
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        recorded = node.applied[-1]
        assert recorded["final"] is True
        assert not any(recorded["evaluated"])
        assert not any(recorded["arrived"])
        assert runtime.ledger.charged == 0
        assert runtime.decision_count == 0
    finally:
        runtime.close()


def test_the_hard_budget_of_zero_finishes_without_a_role_call() -> None:
    node = Strategy()
    runtime = _make(node, hard_max_fe=0)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "hard_max_fe"
        assert node.calls == []
        assert runtime.step() is StepStatus.FINISHED
    finally:
        runtime.close()


def test_a_refilling_run_with_no_budget_left_finishes_with_hard_max_fe() -> None:
    class Root(Strategy):
        refill = True

    node = Root(n=2)
    evaluator = ScriptedEvaluator()
    runtime = _make(node, evaluator, max_pending=1, hard_max_fe=0)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "hard_max_fe"
        assert node.calls == []
        assert runtime.ledger.charged == 0
        assert evaluator.submitted == []
    finally:
        runtime.close()


def _published_deltas(
    *,
    apply_failure: bool = False,
    propose_failure: bool = False,
    collect_failure: bool = False,
    pending_collect: bool = False,
    target: int = 3,
) -> list[tuple[int, list[int], list[float], list[int], int, int, int]]:
    """Run to *target* published steps and return each step's published delta.

    A delta is the step index, the archive rows added with their values, the
    population ids, ``decision_count``, the physical submits and the distinct
    evaluated rows since the previous publication.
    """
    attempts: list[int] = []

    class Naming(Strategy):
        def _propose(self, population, archive, progress, limit):
            proposal = super()._propose(population, archive, progress, limit)
            attempts.append(1)
            if propose_failure and len(attempts) == 1:
                ids = np.insert(
                    np.asarray(proposal.plan.requests[0].candidate_ids), 0, 10_000
                )
                return Proposal(
                    candidates=proposal.candidates,
                    plan=type(proposal.plan).of(ids),
                    predictions=proposal.predictions,
                    plan_state=proposal.plan_state,
                )
            return proposal

    node = Naming(n=2)
    if apply_failure:
        node.fail_apply_on[1] = RuntimeError("the delivery refused")
    evaluator = ScriptedEvaluator()
    if collect_failure:
        evaluator.delays[1] = 1
        evaluator.fail_collect = ValueError("the collector refused")
    if pending_collect:
        evaluator.script[1] = [("partial", 1)]
        evaluator.fail_collect = ValueError("the collector refused")
    runtime = _make(node, evaluator, seed=41)
    deltas: list[tuple[int, list[int], list[float], list[int], int, int, int]] = []
    seen: set[int] = set()
    submits = 0
    evaluated: set[int] = set()
    open_at_raise: list[bool] = []
    try:
        for _ in range(60):
            try:
                status = runtime.step()
            except (RuntimeError, ValueError, ValidationError):
                open_at_raise.append(runtime.open_step is not None)
                continue
            if runtime.step_index > len(deltas):
                ids = [
                    int(value)
                    for value in runtime.archive.get_array("id")[: len(runtime.archive)]
                ]
                values = [
                    float(np.asarray(value).reshape(-1)[0])
                    for value in runtime.archive.get_array("f")[: len(runtime.archive)]
                ]
                by_id = dict(zip(ids, values))
                added = [value for value in ids if value not in seen]
                population = [
                    int(value)
                    for value in runtime.population.get_array("id")[
                        : len(runtime.population)
                    ]
                ]
                deltas.append(
                    (
                        runtime.step_index,
                        added,
                        [by_id[v] for v in added],
                        population,
                        runtime.decision_count,
                        len(evaluator.submitted) - submits,
                        len(
                            {
                                int(value)
                                for entry in node.applied
                                for value in entry["evaluated"]
                            }
                            - evaluated
                        ),
                    )
                )
                submits = len(evaluator.submitted)
                evaluated = {
                    int(value) for entry in node.applied for value in entry["evaluated"]
                }
                seen.update(ids)
            if runtime.step_index >= target or status is StepStatus.FINISHED:
                break
        assert open_at_raise or not (
            apply_failure or propose_failure or collect_failure or pending_collect
        ), "an injected failure did not raise"
        if collect_failure or pending_collect:
            assert all(open_at_raise), (
                "a collect failure keeps the step waiting",
                open_at_raise,
            )
        else:
            assert not any(open_at_raise), (
                "a rolled-back call leaves the step idle",
                open_at_raise,
            )
        return deltas
    finally:
        runtime.close()


def test_a_rolled_back_run_publishes_what_the_uninterrupted_run_publishes() -> None:
    base = _published_deltas()
    assert base
    assert _published_deltas(apply_failure=True) == base
    assert _published_deltas(propose_failure=True) == base
    assert _published_deltas(collect_failure=True) == base
    assert _published_deltas(pending_collect=True) == base


def test_an_unsettled_trial_waits_and_the_next_call_continues_it() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 1
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.WAITING
        assert runtime.open_step == 0
        assert len(node.calls) == 1
        assert node.applied == []
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.open_step is None
        assert len(node.applied) == 1
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_waiting_holds_external_writes_for_the_next_commit_point() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 3
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.WAITING
        node.marker = 7
        assert node.marker == 0
        assert len(runtime.held_writes) == 1
        status = runtime.step()
        for _ in range(20):
            if status is not StepStatus.WAITING:
                break
            assert node.marker == 0
            assert len(runtime.held_writes) == 1
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert node.marker == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert node.marker == 7
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_a_role_failure_rolls_back_and_the_next_call_retries_the_step() -> None:
    node = Strategy()
    node.fail_on_call[1] = RuntimeError("the node refused")
    runtime = _make(node, trace=True)
    try:
        before = _published(runtime)
        allocator = runtime.allocator.next_value
        streams = runtime.streams.export_state()
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _published(runtime) == before
        assert runtime.step_index == 0
        assert runtime.open_step is None
        assert runtime.allocator.next_value == allocator
        assert runtime.streams.export_state() == streams
        assert runtime.ledger.charged == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_a_child_failure_rolls_back_the_trial() -> None:
    node = Strategy(children=1)
    runtime = _make(node, trace=True)
    child = node.children[0]
    try:
        before = _roles(runtime)
        streams = runtime.streams.export_state()
        child.refuse = True
        with pytest.raises(RuntimeError, match="the child refused"):
            runtime.step()
        assert runtime.step_index == 0
        assert runtime.streams.export_state() == streams
        assert runtime.allocator.next_value == 0
        assert runtime.ledger.charged == 0
        child_records = [entry for entry in _roles(runtime) if entry[1] == "fill"]
        assert child_records[-1][2] == "failed"
        assert len(_roles(runtime)) > len(before)
        assert child.calls == 0
        child.refuse = False
        assert runtime.step() is StepStatus.ADVANCED
        assert child.calls == 1
    finally:
        runtime.close()


@runtime_parameters("refuse")
class DuplicatingNode(Strategy):
    """Propose a population whose assigned IDs repeat next to an open row."""

    def __init__(self) -> None:
        super().__init__(n=2, children=1)
        self.refuse = True

    def _candidates(self, population: Population, attempt: int) -> Population:
        offspring = super()._candidates(population, attempt)
        if self.refuse:
            self.children[0].fill(_mixed_population())
        return offspring


def test_a_duplicate_candidate_id_rolls_back_the_trial() -> None:
    node = DuplicatingNode()
    runtime = _make(node, trace=True)
    try:
        allocator = runtime.allocator.next_value
        streams = runtime.streams.export_state()
        with pytest.raises(ValidationError, match="duplicate assigned"):
            runtime.step()
        assert runtime.step_index == 0
        assert runtime.allocator.next_value == allocator
        assert runtime.streams.export_state() == streams
        assert runtime.ledger.charged == 0
        assert runtime.open_step is None
        node.refuse = False
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def _mixed_population() -> Population:
    """Return a population with two duplicate assigned rows and one open row."""
    population = Population(
        [
            PopulationAttribute("id", np.int64, (), -1),
            PopulationAttribute("x", float, (2,), default=np.nan),
        ],
        4,
        space=_problem().space,
    )
    population._extend_internal(
        {
            "id": np.array([5, 5, -1], dtype=np.int64),
            "x": np.zeros((3, 2)),
        },
        preserve_ids=True,
        allow_duplicate_ids=True,
    )
    return population


def test_the_boundary_reports_the_duplicate_id_of_a_mixed_population() -> None:
    node = Strategy(children=1)
    runtime = _make(node, trace=True)
    child = node.children[0]
    try:
        mixed = _mixed_population()
        with pytest.raises(ValidationError, match="duplicate assigned"):
            child.fill(mixed)
        assert list(mixed.get_array("id")[:3]) == [5, 5, -1]
    finally:
        runtime.close()


def test_a_collect_failure_is_raised_and_the_trial_stays_open() -> None:
    evaluator = ScriptedEvaluator()
    error = RuntimeError("the backend refused")
    evaluator.fail_collect = error
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step == 0
        assert node.applied == []
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.open_step is None
        assert len(node.applied) == 1
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_an_acknowledge_failure_is_raised_and_the_arrival_comes_next_call() -> None:
    evaluator = ScriptedEvaluator()
    error = RuntimeError("the acknowledgement did not reach the backend")
    evaluator.fail_ack = error
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step == 0
        assert node.applied == []
        assert runtime.step() is StepStatus.ADVANCED
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is True
    finally:
        runtime.close()


def test_a_malformed_update_makes_the_run_fatal() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.malformed = True
    evaluator.default_script = [("missing", 0)]
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        with pytest.raises(EvaluationFatalError):
            runtime.step()
    finally:
        runtime.close()


def test_a_finished_run_does_no_work() -> None:
    node = Strategy(n=0, plan_factory=lambda strategy, offspring: EvaluationPlan())
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        calls = list(node.calls)
        assert runtime.step() is StepStatus.FINISHED
        assert node.calls == calls
    finally:
        runtime.close()


def test_a_component_declares_the_columns_of_the_collections() -> None:
    node = Strategy()
    node.columns = ScoreColumns()
    runtime = _make(node)
    try:
        for collection in (runtime.population, runtime.archive, runtime.pareto_archive):
            assert "score" in collection.schema
        assert runtime.step() is StepStatus.ADVANCED
        assert "score" in runtime.archive.schema
        assert runtime.archive.schema["score"].dtype == np.float64
    finally:
        runtime.close()


def test_conflicting_column_declarations_are_refused() -> None:
    node = Strategy()
    node.columns = ScoreColumns()
    node.other = IntegerScoreColumns()
    for _ in range(2):
        with pytest.raises(ConfigurationError, match="score"):
            _make(node)


def test_the_root_must_be_an_optimization_strategy() -> None:
    class Plain(Component):
        pass

    with pytest.raises(ConfigurationError, match="Plain"):
        _Runtime(Plain(), _problem(), ScriptedEvaluator(), seed=1)


# ------------------------------------------------------------ determinism


def _compare_publication(first: _Runtime, second: _Runtime) -> None:
    """Assert that two runs published the same step exactly."""
    for name in ("population", "archive", "pareto_archive"):
        left = getattr(first, name)
        right = getattr(second, name)
        assert len(left) == len(right)
        for field in left.schema:
            np.testing.assert_array_equal(
                left.get_array(field)[: len(left)],
                right.get_array(field)[: len(right)],
            )
    assert first.streams.export_state() == second.streams.export_state()
    assert first.ledger.charged == second.ledger.charged
    assert first.decision_count == second.decision_count
    assert first.step_index == second.step_index


def _lockstep(evaluator_factory: Any, *, delay: int = 0, steps: int = 20) -> int:
    """Publish ``steps`` steps in two runs and compare every publication."""
    runtimes: list[_Runtime] = []
    for _ in range(2):
        evaluator = evaluator_factory()
        if delay:
            evaluator.delays[1] = delay
        runtimes.append(_make(Strategy(children=2), evaluator, seed=42))
    waits = 0
    try:
        for _ in range(steps):
            for runtime in runtimes:
                for _ in range(8):
                    status = runtime.step()
                    if status is StepStatus.ADVANCED:
                        break
                    assert status is StepStatus.WAITING
                    waits += 1
                assert status is StepStatus.ADVANCED
            _compare_publication(*runtimes)
    finally:
        for runtime in runtimes:
            runtime.close()
    return waits


def test_two_synchronous_runs_with_the_same_seed_publish_the_same_values() -> None:
    assert _lockstep(SerialEvaluator) == 0


def test_two_asynchronous_runs_with_the_same_seed_publish_the_same_values() -> None:
    def factory() -> ScriptedEvaluator:
        evaluator = ScriptedEvaluator()
        evaluator.default_script = [("partial", 1), ("complete", 0)]
        return evaluator

    assert _lockstep(factory, delay=1) > 0


def test_adding_a_component_position_does_not_change_other_draws() -> None:
    plain = _make(Strategy(children=1), seed=31)
    try:
        _run(plain, 6)
        expected = _published(plain)
    finally:
        plain.close()
    extra = Strategy(children=1)
    extra.spy = CountedDrawer()
    runtime = _make(extra, seed=31)
    try:
        _run(runtime, 6)
        assert _published(runtime) == expected
        assert extra.spy.calls == 6
    finally:
        runtime.close()


# ---------------------------------------------------------------- rollback


def test_a_retry_publishes_what_an_uninterrupted_run_publishes() -> None:
    reference = _make(Strategy(), seed=41)
    try:
        _run(reference, 4)
        expected = _published(reference)
        expected_calls = _step_calls(reference.root)
    finally:
        reference.close()
    node = Strategy()
    node.fail_on_call[2] = RuntimeError("the node refused")
    runtime = _make(node, seed=41)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            _run(runtime, 4)
        _run(runtime, 3)
        assert _published(runtime) == expected
        assert _step_calls(node) == expected_calls
    finally:
        runtime.close()


def test_a_retry_after_a_child_failure_publishes_the_uninterrupted_values() -> None:
    reference = _make(Strategy(children=1), seed=43)
    try:
        _run(reference, 3)
        expected = _published(reference)
    finally:
        reference.close()
    node = Strategy(children=1)
    runtime = _make(node, seed=43)
    child = node.children[0]
    try:
        child.refuse = True
        with pytest.raises(RuntimeError, match="the child refused"):
            runtime.step()
        child.refuse = False
        _run(runtime, 3)
        assert _published(runtime) == expected
    finally:
        runtime.close()


def test_a_retry_after_a_result_failure_publishes_the_uninterrupted_values() -> None:
    reference = _make(Strategy(), seed=47)
    try:
        _run(reference, 4)
        expected = _published(reference)
        expected_calls = _step_calls(reference.root)
    finally:
        reference.close()
    node = Strategy()
    node.fail_apply_on[2] = RuntimeError("the node refused")
    runtime = _make(node, seed=47)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            _run(runtime, 4)
        _run(runtime, 3)
        assert _published(runtime) == expected
        assert _step_calls(node) == expected_calls
        assert node.applied[1] == node.applied[2]
    finally:
        runtime.close()


def test_a_retry_keeps_the_limit_of_its_first_attempt_under_a_budget() -> None:
    node = Strategy(n=3)
    node.fail_apply_on[2] = RuntimeError("the node refused")
    runtime = _make(node, seed=53, hard_max_fe=10)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            _run(runtime, 3)
        _run(runtime, 2)
        limits = [limit for _, progress, limit in node.calls if progress.step == 1]
        assert limits == [7, 7]
        assert runtime.ledger.charged <= 10
    finally:
        runtime.close()


# --------------------------------------------------------- failed attempts


def test_a_submission_failure_is_adopted_and_never_evaluated_again() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.fail_submit = RuntimeError("the backend refused")
    node = Strategy(n=3)
    runtime = _make(node, evaluator, seed=59)
    try:
        with pytest.raises(RuntimeError, match="the backend refused"):
            runtime.step()
        assert runtime.ledger.charged == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 0
        assert node.applied[-1]["evaluated"] == [False, False, False]
        assert runtime.ledger.charged == 3
        assert len(runtime.population) == 0
    finally:
        runtime.close()


def test_an_interrupted_run_differs_only_by_the_unknown_rows() -> None:
    reference = _make(Strategy(n=3), seed=61)
    try:
        _run(reference, 3)
        expected_archive = _rows(reference.archive)["id"]
        expected_population = _rows(reference.population)["id"]
        first_applied = reference.root.applied[0]["evaluated"]
        expected_charged = reference.ledger.charged
        assert first_applied == [True, True, True]
    finally:
        reference.close()
    evaluator = ScriptedEvaluator()
    evaluator.fail_submit = RuntimeError("the backend refused")
    node = Strategy(n=3)
    runtime = _make(node, evaluator, seed=61)
    try:
        with pytest.raises(RuntimeError, match="the backend refused"):
            runtime.step()
        _run(runtime, 3)
        unknown = node.applied[0]["ids"]
        assert node.applied[0]["evaluated"] == [False, False, False]
        assert _rows(runtime.archive)["id"] == [
            value for value in expected_archive if value not in unknown
        ]
        assert _rows(runtime.population)["id"] == [
            value for value in expected_population if value not in unknown
        ]
        assert runtime.ledger.charged == expected_charged
    finally:
        runtime.close()


def test_a_live_request_of_a_failed_attempt_is_adopted_not_submitted_again() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=67)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert node.applied[0]["arrived"] == [True, False]
        assert len(evaluator.submitted) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 1
        assert node.applied[1] == node.applied[0]
        assert node.applied[-1]["final"] is True
    finally:
        runtime.close()


def test_delivered_arrivals_are_replayed_in_order() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [
        ("partial", 1),
        ("silent", 0),
        ("partial", 1),
        ("silent", 0),
        ("complete", 0),
    ]
    node = Strategy(n=3, completion="partial_allowed")
    node.fail_apply_on[3] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=71)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert [record["arrived"] for record in node.applied] == [
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ]
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[3:6] == node.applied[0:3]
        assert node.applied[5]["final"] is True
        assert len(evaluator.submitted) == 1
    finally:
        runtime.close()


def test_budget_mode_keeps_orphan_rows_in_the_archives_only() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
    node = Strategy(n=4, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=73, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        orphan_rows = node.applied[0]["x"][:2]
        archived = _rows(runtime.archive)
        population = _rows(runtime.population)["x"]
        mapping = runtime.orphan_ids(0)
        kept = [row for row in archived["x"] if not _holds(population, row)]
        for row in orphan_rows:
            assert _holds(archived["x"], row)
            assert not _holds(population, row)
        for record in node.applied[1:]:
            for row in record["x"]:
                assert row not in kept
        assert len(kept) == len(mapping) == 4
        assert len(archived["id"]) == len(population) + len(kept)
        assert len(archived["id"]) == len(set(archived["id"]))
        assert node.applied[0]["ids"] and set(node.applied[0]["ids"]) == set(
            node.applied[-1]["ids"]
        )
        assert set(mapping.values()).issubset(set(archived["id"]))
        assert not set(mapping.values()).intersection(archived["id"][: len(population)])
        assert _rows(runtime.pareto_archive) == _pareto_from_rows(runtime, archived)
    finally:
        runtime.close()


def test_a_kept_record_row_receives_a_candidate_id_of_its_own() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=113, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        assert len(mapping) == 2
        reclaimed = set(mapping.values())
        retry_ids = set(node.applied[-1]["ids"])
        assert not reclaimed.intersection(retry_ids)
        archive_ids = _rows(runtime.archive)["id"]
        assert reclaimed.issubset(set(archive_ids))
        assert len(archive_ids) == len(set(archive_ids))
    finally:
        runtime.close()


def _pareto_from_rows(runtime: _Runtime, rows: dict[str, Any]) -> dict[str, Any]:
    """Return the Pareto archive that adding ``rows`` in order produces."""
    source = runtime.pareto_archive
    reference = source.empty_like(capacity=max(1, len(rows["id"])))
    for name in (
        "direction",
        "dominator",
        "eps_cv",
        "constraints",
        "key_attr",
        "atol",
        "rtol",
        "duplicate_policy",
    ):
        value = getattr(source, name, None)
        if name == "constraints":
            value = list(value) if value else None
        setattr(reference, name, value)
    for index, candidate_id in enumerate(rows["id"]):
        reference.add(
            {
                "x": np.asarray(rows["x"][index], dtype=float),
                "f": np.asarray(rows["f"][index], dtype=float),
                "cv": float(rows["cv"][index]),
                "id": int(candidate_id),
            }
        )
    return _rows(reference)


def test_a_retry_that_adopts_everything_publishes_the_same_values_in_both_modes() -> (
    None
):
    published: list[dict[str, Any]] = []
    charges: list[int] = []
    for mode in ("reproducible", "budget"):
        node = Strategy(n=3)
        node.fail_apply_on[1] = RuntimeError("the node refused")
        runtime = _make(node, seed=79, failed_trial_results=mode)
        try:
            with pytest.raises(RuntimeError, match="refused"):
                runtime.step()
            _run(runtime, 3)
            published.append(_published(runtime))
            charges.append(runtime.ledger.charged)
        finally:
            runtime.close()
    assert published[0] == published[1]
    assert charges[0] == charges[1]


# -------------------------------------------------------------- completion


def test_complete_batch_gets_one_delivery_per_plan() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("complete", 0)]
    node = Strategy(n=2)
    runtime = _make(node, evaluator, seed=83)
    try:
        _run(runtime, 2)
        assert [record["final"] for record in node.applied] == [True, True]
        assert node.applied[0]["arrived"] == [True, True]
        assert len(node.applied) == 2
    finally:
        runtime.close()


def test_partial_allowed_delivers_each_poll_of_a_single_request_plan() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [
        ("partial", 1),
        ("silent", 0),
        ("partial", 1),
        ("silent", 0),
        ("complete", 0),
    ]
    node = Strategy(n=3, completion="partial_allowed")
    runtime = _make(node, evaluator, seed=89)
    try:
        _run(runtime, 1)
        assert [record["final"] for record in node.applied] == [False, False, True]
        assert [record["arrived"] for record in node.applied] == [
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ]
    finally:
        runtime.close()


def test_partial_allowed_delivers_a_multi_request_plan_once() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=4, completion="partial_allowed", plan_factory=_two_requests)
    runtime = _make(node, evaluator, seed=97)
    try:
        _run(runtime, 1)
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is True
        assert node.applied[0]["arrived"] == [True, True, True, True]
    finally:
        runtime.close()


def _two_requests(strategy: Strategy, offspring: Population) -> EvaluationPlan:
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=ids[:2]),
            PlannedEvaluation(candidate_ids=ids[2:]),
        )
    )


def _replicate_requests(strategy: Strategy, offspring: Population) -> EvaluationPlan:
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=ids,
                replicates=2,
                metadata={"replicate": 0, "plan_id": 1},
            ),
        )
    )


def test_a_replicate_plan_is_delivered_folded_once() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=3, plan_factory=_replicate_requests)
    runtime = _make(node, evaluator, seed=101)
    try:
        _run(runtime, 1)
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is True
        assert node.applied[0]["arrived"] == [True, True, True]
        written = np.asarray(runtime.population.get_array("f")[:3])
        expected = _aggregate(evaluator, node.proposals[-1], node.applied[0]["ids"])
        assert written.round(12).tolist() == expected.round(12).tolist()
    finally:
        runtime.close()


def test_a_replicate_plan_with_a_failed_replicate_writes_no_folded_value() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script = {1: [("complete", 0)], 2: [("fail", 0)]}
    node = Strategy(n=3, plan_factory=_replicate_requests)
    runtime = _make(node, evaluator, seed=103)
    try:
        _run(runtime, 1)
        assert len(node.applied) == 1
        assert node.applied[0]["evaluated"] == [False, False, False]
        assert node.applied[0]["arrived"] == [False, False, False]
        expected = _aggregate(evaluator, node.proposals[-1], node.applied[0]["ids"])
        assert expected.size == 0
        assert len(runtime.population) == 0
    finally:
        runtime.close()


def _aggregate(
    evaluator: ScriptedEvaluator, plan: EvaluationPlan, ids: list[int]
) -> np.ndarray:
    """Return the folded objectives of a replicate plan's delivered updates."""
    updates: dict[int, list[EvaluationUpdate]] = {}
    for update in evaluator.updates:
        updates.setdefault(int(update.request_id), []).append(update)
    requests = tuple(
        SimpleNamespace(
            candidate_ids=np.asarray(record.candidate_ids, dtype=np.int64),
            request_id=np.int64(record.request_id),
        )
        for record in _records(evaluator)
    )
    if not requests:
        return np.empty((0, 1))
    final = [update for update in evaluator.updates][-1]
    folded = _aggregate_repeated_updates(
        SimpleNamespace(requests=requests), updates, final
    )
    if folded.result is None:
        return np.empty((0, 1))
    return np.asarray(folded.result.f, dtype=float)


def _records(evaluator: ScriptedEvaluator) -> list[EvaluationRequest]:
    return list(evaluator.submitted)


# ------------------------------------------------------------------- split


def test_a_request_larger_than_the_pending_capacity_is_split() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=5)
    runtime = _make(node, evaluator, seed=107, max_pending=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        sizes = [len(request.candidate_ids) for request in evaluator.submitted]
        assert sizes == [3, 2]
        assert runtime.ledger.charged == 5
    finally:
        runtime.close()


def test_a_retry_reuses_the_split_of_its_first_attempt() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=5)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=109, max_pending=2)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(evaluator.submitted) == 2
        submitted = [
            (str(record.metadata["external_id"]), len(record.candidate_ids))
            for record in evaluator.submitted
        ]
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 2
        assert [
            (str(record.metadata["external_id"]), len(record.candidate_ids))
            for record in evaluator.submitted
        ] == submitted
        assert [size for _, size in submitted] == [3, 2]
        assert runtime.ledger.charged == 5
    finally:
        runtime.close()


# ---------------------------------------------------------- external writes


def test_an_external_write_applies_at_once_when_no_trial_is_open() -> None:
    node = Strategy()
    runtime = _make(node)
    try:
        node.target.value = 4
        assert node.target.value == 4
        assert node.target.log == [4]
    finally:
        runtime.close()


def test_held_writes_apply_once_per_component_and_name_at_the_commit() -> None:
    first = Recorder()
    second = Recorder()
    node = Strategy(target=first)
    node.other = second
    node.write_target = True
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert first.log == []
        assert second.log == []
        assert len(runtime.held_writes) == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert first.log == [2]
        assert second.log == [3]
        assert len(runtime.held_writes) == 3
        node.write_target = False
        assert runtime.step() is StepStatus.ADVANCED
        assert first.log == [2, 2]
        assert second.log == [3, 3]
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_held_writes_survive_a_rollback() -> None:
    first = Recorder()
    second = Recorder()
    node = Strategy(target=first)
    node.other = second
    node.write_target = True
    node.fail_on_call[1] = RuntimeError("the node refused")
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert first.log == []
        assert len(runtime.held_writes) == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert first.log == [2]
        assert second.log == [3]
        assert len(runtime.held_writes) == 3
        node.write_target = False
        assert runtime.step() is StepStatus.ADVANCED
        assert first.log == [2, 2]
        assert second.log == [3, 3]
        assert not runtime.held_writes
    finally:
        runtime.close()


# ------------------------------------------------- budgets and the boundary


def test_the_limit_is_the_remaining_budget() -> None:
    node = Strategy(n=2)
    runtime = _make(node, seed=137, hard_max_fe=5)
    try:
        _run(runtime, 3)
        limits = [limit for _, progress, limit in node.calls]
        assert limits[:3] == [5, 3, 1]
        assert runtime.ledger.charged <= 5
        assert runtime.ledger.charged == 4
    finally:
        runtime.close()


def test_the_initialization_step_is_charged_and_shows_in_the_next_progress() -> None:
    node = Strategy(n=3)
    runtime = _make(node, seed=127)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 3
        assert runtime.step() is StepStatus.ADVANCED
        progress = {entry.step: entry for _, entry, _ in node.calls}
        assert progress[0].fe == 0
        assert progress[1].fe == 3
    finally:
        runtime.close()


def test_a_failed_initialization_retries_the_same_step() -> None:
    node = Strategy(n=2)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, seed=131)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step_index == 0
        assert runtime.ledger.charged == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 1
        assert node.applied[0] == node.applied[1]
        assert len(runtime.population) == 2
        assert runtime.ledger.charged == 2
        assert runtime.step() is StepStatus.ADVANCED
        progress = {entry.step: entry for _, entry, _ in node.calls}
        assert progress[1].fe == 2
    finally:
        runtime.close()


def test_a_result_failure_rolls_back_the_published_state() -> None:
    node = Strategy()
    node.fail_apply_on[2] = RuntimeError("the node refused")
    runtime = _make(node, seed=149)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = _published(runtime)
        streams = runtime.streams.export_state()
        allocator = runtime.allocator.next_value
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _published(runtime) == before
        assert runtime.streams.export_state() == streams
        assert runtime.allocator.next_value == allocator
        assert runtime.open_step is None
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_charges_are_equal_in_both_failure_modes() -> None:
    charges: list[int] = []
    for mode in ("reproducible", "budget"):
        evaluator = ScriptedEvaluator()
        evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
        node = Strategy(n=4, completion="partial_allowed", vary=True)
        node.fail_apply_on[1] = RuntimeError("the node refused")
        runtime = _make(node, evaluator, seed=139, failed_trial_results=mode)
        try:
            with pytest.raises(RuntimeError, match="refused"):
                runtime.step()
            _run(runtime, 2)
            charges.append(runtime.ledger.charged)
        finally:
            runtime.close()
    assert charges[0] == charges[1]


def test_a_failing_commit_point_drops_every_pending_write_and_runs_no_trial() -> None:
    first = Recorder(refuse=1)
    second = Recorder()
    node = Strategy(target=first)
    node.other = second
    node.write_target = True
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        calls = len(node.calls)
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(node.calls) == calls
        assert runtime.step_index == 1
        assert (first.value, second.value) == (0, 0)
        assert not runtime.held_writes
        node.write_target = False
        assert runtime.step() is StepStatus.ADVANCED
        assert (first.value, second.value) == (0, 0)
    finally:
        runtime.close()


def test_a_call_with_unassigned_rows_and_bad_arguments_assigns_nothing() -> None:
    node = Strategy(children=1)
    runtime = _make(node, trace=True)
    child = node.children[0]
    try:
        candidates = runtime.population.empty_like(capacity=2)
        candidates.append({})
        candidates.append({})
        allocator = runtime.allocator.next_value
        with pytest.raises(TypeError):
            child.fill(candidates, candidates)
        assert runtime.allocator.next_value == allocator
        assert list(candidates.get_array("id")[:2]) == [-1, -1]
        failed = [
            record for record in runtime.hooks.trace or [] if record.status == "failed"
        ]
        assert len(failed) == 1
        assert failed[0].method == "fill"
        assert failed[0].input_ids == ()
    finally:
        runtime.close()


def test_the_boundary_type_error_does_not_depend_on_a_subscriber() -> None:
    node = Strategy(children=1)
    runtime = _make(node)
    child = node.children[0]
    events: list[Any] = []
    try:
        first_ids = runtime.population.empty_like(capacity=1)
        first_ids.append({})
        with pytest.raises(TypeError) as unsubscribed:
            child.fill(first_ids, first_ids)
        runtime.hooks.subscribe(events.append, role="candidate_source")
        second_ids = runtime.population.empty_like(capacity=1)
        second_ids.append({})
        with pytest.raises(TypeError) as subscribed:
            child.fill(second_ids, second_ids)
        assert str(unsubscribed.value) == str(subscribed.value)
        assert events == []
        assert list(second_ids.get_array("id")[:1]) == [-1]
        assert runtime.allocator.next_value == 0
    finally:
        runtime.close()


def test_the_boundary_delivers_a_successful_call() -> None:
    node = Strategy(children=1)
    runtime = _make(node)
    child = node.children[0]
    events: list[Any] = []
    runtime.hooks.subscribe(events.append, role="candidate_source")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert [event.phase for event in events] == [
            "before",
            "after",
            "before",
            "after",
        ]
        assert all(event.method == "fill" for event in events)
        assert child.calls == 1
    finally:
        runtime.close()


# ------------------------------------------------ states and failed attempts


@runtime_parameters("refuse")
class AmountNode(Strategy):
    """Write a property whose setter changes a second attribute."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0
        self._amount = 1
        self.removable = "stored"
        self.refuse = True

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        self._amount = value
        self.count += 1

    def initialize(self, population, archive, *, progress, limit):
        self.amount = 9
        del self.removable
        proposal = super().initialize(
            population, archive, progress=progress, limit=limit
        )
        if self.refuse:
            raise RuntimeError("after the writes")
        return proposal


@runtime_parameters("gain")
class GainNode(Strategy):
    """Change a declared runtime parameter inside the role."""

    def __init__(self, gain: int = 1) -> None:
        super().__init__()
        self.gain = gain

    def initialize(self, population, archive, *, progress, limit):
        self.set_params(gain=2)
        raise RuntimeError("after the parameter change")


class ChainNode(Strategy):
    """Write two properties where the second setter writes the first."""

    def __init__(self) -> None:
        super().__init__()
        self._first = 1
        self._second = 2

    @property
    def first(self) -> int:
        return self._first

    @first.setter
    def first(self, value: int) -> None:
        self._first = value

    @property
    def second(self) -> int:
        return self._second

    @second.setter
    def second(self, value: int) -> None:
        self._second = value
        self.first = 0

    def initialize(self, population, archive, *, progress, limit):
        self.first = 7
        self.second = 5
        super().initialize(population, archive, progress=progress, limit=limit)
        raise RuntimeError("after the chain")


class RefusingNode(Strategy):
    """Change a property whose setter refuses to restore the old value."""

    def __init__(self) -> None:
        super().__init__()
        self.marker = 0
        self._amount = 1

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        if value == 1:
            raise ValueError("the setter refused the old value")
        self._amount = value

    def initialize(self, population, archive, *, progress, limit):
        self.marker = 2
        self.amount = 9
        super().initialize(population, archive, progress=progress, limit=limit)
        raise RuntimeError("the trial failed")


def test_a_role_restores_a_deleted_attribute() -> None:
    node = AmountNode()
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="after the writes"):
            runtime.step()
        assert node.removable == "stored"
        assert node.amount == 1
        assert node.count == 0
        node.refuse = False
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_a_setter_side_attribute_is_restored_after_its_property() -> None:
    node = AmountNode()
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="after the writes"):
            runtime.step()
        assert (node.amount, node.count) == (1, 0)
    finally:
        runtime.close()


def test_two_properties_are_restored_before_their_backing_fields() -> None:
    node = ChainNode()
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="after the chain"):
            runtime.step()
        assert (node.first, node.second) == (1, 2)
    finally:
        runtime.close()


def test_a_parameter_change_restores_its_construction_record() -> None:
    node = GainNode(1)
    runtime = _make(node)
    try:
        before = _construction_of(node).arguments[0].value
        with pytest.raises(RuntimeError, match="parameter change"):
            runtime.step()
        assert node.gain == 1
        assert _construction_of(node).arguments[0].value == before
    finally:
        runtime.close()


def test_two_parameter_changes_restore_the_first_record() -> None:
    class Twice(GainNode):
        def initialize(self, population, archive, *, progress, limit):
            self.set_params(gain=2)
            self.set_params(gain=3)
            raise RuntimeError("after both changes")

    node = Twice(1)
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="both changes"):
            runtime.step()
        assert node.gain == 1
        assert _construction_of(node).arguments[0].value == 1
    finally:
        runtime.close()


class OrderedNode(Strategy):
    """Write two properties that append to one list when they are restored."""

    def __init__(self) -> None:
        super().__init__()
        self._first = 1
        self._second = 2
        self.log: list[tuple[str, int]] = []

    @property
    def first(self) -> int:
        return self._first

    @first.setter
    def first(self, value: int) -> None:
        self._first = value
        self.log.append(("first", value))

    @property
    def second(self) -> int:
        return self._second

    @second.setter
    def second(self, value: int) -> None:
        self._second = value
        self.log.append(("second", value))

    def initialize(self, population, archive, *, progress, limit):
        self.first = 7
        self.second = 8
        raise RuntimeError("after the writes")


def test_a_rollback_restores_attributes_in_reverse_write_order() -> None:
    node = OrderedNode()
    runtime = _make(node)
    try:
        node.log.clear()
        with pytest.raises(RuntimeError, match="after the writes"):
            runtime.step()
        assert node.log[:2] == [("first", 7), ("second", 8)]
        assert node.log[2:] == [("second", 2), ("first", 1)]
        assert (node.first, node.second) == (1, 2)
    finally:
        runtime.close()


def test_a_refusing_restore_setter_makes_the_run_fatal() -> None:
    node = RefusingNode()
    runtime = _make(node)
    try:
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert isinstance(raised.value.trial_error, RuntimeError)
        assert isinstance(raised.value.__cause__, ValueError)
        assert runtime.open_step is None
        assert node.marker == 0
        assert runtime.allocator.next_value == 0
        assert runtime.fatal
        with pytest.raises(TrialRollbackError) as again:
            runtime.step()
        assert again.value is raised.value
    finally:
        runtime.close()


def test_a_fatal_ledger_is_checked_before_the_budget_exit() -> None:
    from saealib.exceptions import EvaluationFatalError, EvaluationProtocolError

    runtime = _make(hard_max_fe=0)
    try:
        runtime.ledger._mark_fatal(EvaluationProtocolError("unexpected channel"))
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal
    finally:
        runtime.close()


def test_a_fatal_ledger_state_rolls_back_the_open_trial() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy()
    node.marker = 5
    runtime = _make(node, evaluator)
    handler_state: list[int] = []
    runtime.hooks.subscribe(
        lambda event: handler_state.append(runtime.root.marker), role="optimization"
    )
    try:
        evaluator.malformed = True
        evaluator.default_script = [("missing", 0)]
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.open_step is None
        assert node.marker == 5
        assert node.applied == []
        assert len(runtime.population) == 0
    finally:
        runtime.close()


def test_a_handler_failure_during_a_delivery_rolls_back_the_trial() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 1
    node = Strategy(n=2, completion="partial_allowed")
    runtime = _make(node, evaluator)
    error = RuntimeError("the handler refused")
    fired: list[str] = []

    def handler(event: Any) -> None:
        if event.method == "apply_results" and event.phase == "after" and not fired:
            fired.append(event.phase)
            node.marker = 3
            raise error

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        assert runtime.step() is StepStatus.WAITING
        published = (runtime.population, runtime.archive, runtime.pareto_archive)
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step is None
        assert node.marker == 0
        assert (
            runtime.population,
            runtime.archive,
            runtime.pareto_archive,
        ) == published
        assert runtime.step() is StepStatus.ADVANCED
        assert len(node.applied) == 2
        assert node.applied[0] == node.applied[1]
    finally:
        runtime.close()


def test_a_submit_failure_inside_poll_rolls_back_the_trial() -> None:
    error = RuntimeError("the queued submit failed")

    class FailsLater(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def submit(self, request, problem):
            self.calls += 1
            if self.calls == 2:
                raise error
            return super().submit(request, problem)

    evaluator = FailsLater()
    node = Strategy(n=2)
    runtime = _make(node, evaluator, max_pending=1)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step is None
        assert node.applied == []
        assert runtime.step() is StepStatus.ADVANCED
        assert len(node.applied) == 1
        assert node.applied[0]["evaluated"] == [True, False]
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()


# ------------------------------------------------- released records and tails


def test_a_closed_record_without_a_value_is_adopted_and_replayed() -> None:
    node = Strategy(n=2)
    runtime = _make(node, max_pending=1, hard_max_fe=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 1
        assert node.applied[-1]["evaluated"] == [True, False]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "hard_max_fe"
    finally:
        runtime.close()


def test_a_candidates_only_retry_replays_the_rewound_arrivals() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return EvaluationPlan.of(offspring.get_array("id")[:1])
        return EvaluationPlan()

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    node = Strategy(n=2, plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the delivery refused")
    runtime = _make(node, evaluator, seed=293, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.ledger.rewind()
        assert runtime.ledger.outstanding() == 0
        statuses = [runtime.step() for _ in range(5)]
        assert statuses[-1] is StepStatus.ADVANCED
        assert runtime.open_step is None
        assert runtime.step_index >= 2
        assert runtime.orphan_ids(0) == {(1, 0): 2}
    finally:
        runtime.close()


def test_a_native_replicate_orphan_is_folded_once() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return EvaluationPlan.of(offspring.get_array("id")[:1], replicates=2)
        return EvaluationPlan.of(offspring.get_array("id")[:1])

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [("complete", 0)]
    evaluator.script[3] = [("complete", 0)]
    node = Strategy(n=2, plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the delivery refused")
    runtime = _make(node, evaluator, seed=73, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        archive = runtime.archive
        ids = [int(value) for value in archive.get_array("id")[: len(archive)]]
        values = [
            float(np.asarray(value).reshape(-1)[0])
            for value in archive.get_array("f")[: len(archive)]
        ]
        assert len(mapping) == 1
        assert list(mapping.values()) == [2]
        assert ids == [0, 2]
        replicates = [
            float(np.asarray(update.result.f).reshape(-1)[0])
            for update in evaluator.updates
            if int(update.request_id) in (1, 2)
        ]
        assert values[1] == pytest.approx(sum(replicates) / len(replicates))
    finally:
        runtime.close()


def test_a_budget_exhausted_record_is_replayed_as_unevaluated() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=2)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, max_pending=1, hard_max_fe=1)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.ledger.charged == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[-1]["evaluated"] == [True, False]
        assert len(evaluator.submitted) == 1
    finally:
        runtime.close()


def test_a_timeout_replays_the_partial_value_and_leaves_the_rest_unevaluated() -> None:
    from time import sleep

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 20
    node = Strategy(n=2, completion="partial_allowed")
    node.fail_apply_on[2] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, timeout=0.1)
    try:
        assert runtime.step() is StepStatus.WAITING
        sleep(0.11)
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 1
        replayed = node.applied[2:]
        assert replayed[0]["arrived"] == [True, False]
        assert replayed[-1]["final"] is True
        assert node.applied[-1]["evaluated"] == [True, False]
    finally:
        runtime.close()


def test_a_submission_failure_records_a_failed_terminal_arrival() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.fail_submit = RuntimeError("the backend refused")
    node = Strategy(n=2)
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(RuntimeError, match="backend refused"):
            runtime.step()
        arrival = runtime.ledger._records[0].arrivals[-1]
        assert arrival.status[0] is EvaluationStatus.FAILED
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[-1]["evaluated"] == [False, False]
    finally:
        runtime.close()


def test_a_stop_request_before_the_plan_settles_publishes_the_tail() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.stop = True
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is False
        published = _rows(runtime.population)
        assert published["id"] == [0]
        assert evaluator.cancelled
        assert runtime.finished
        assert runtime.step() is StepStatus.FINISHED
        assert _rows(runtime.population) == published
    finally:
        runtime.close()


def test_closing_a_running_trial_rolls_it_back_and_rejects_later_calls() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    node = Strategy()
    runtime = _make(node, evaluator)
    assert runtime.step() is StepStatus.WAITING
    node.marker = 4
    assert node.marker == 0
    assert len(runtime.held_writes) == 1
    runtime.close()
    assert runtime.closed
    assert node.marker == 0
    assert evaluator.cancelled
    with pytest.raises(ConfigurationError) as raised:
        runtime.step()
    assert raised.value.code == "runtime_closed"


def test_a_released_record_is_waited_for_before_the_final_delivery() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 10
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(node.applied) == 1
        assert runtime.step() is StepStatus.WAITING
        assert len(node.applied) == 1
        assert runtime.orphan_ids(0) == {}
        evaluator.script[1] = [("complete", 0)]
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(node.applied) == 2
        assert node.applied[-1]["final"] is True
        assert node.applied[-1]["evaluated"] == [True, True]
        assert len(runtime.orphan_ids(0)) == 2
        assert runtime.ledger.pending_arrivals() == 0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_failed_publication_leaves_the_released_mapping_unchanged() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        before = runtime.orphan_ids(0)
        node.fail_apply_on[len(node.applied) + 1] = RuntimeError("the archive write")
        with pytest.raises(RuntimeError, match="archive write"):
            runtime.step()
        assert runtime.orphan_ids(0) == before
        assert runtime.open_step is None
        assert _settle(runtime) is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        assert len(mapping) == 2
        assert set(mapping.values()).issubset(set(_rows(runtime.archive)["id"]))
    finally:
        runtime.close()


def test_a_released_plan_is_cancelled_and_its_late_result_ignored() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 20
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        published = _settle(runtime)
        assert published is StepStatus.ADVANCED
        assert evaluator.cancelled
        assert runtime.orphan_ids(0) == {}
        released = node.applied[0]["x"]
        evaluator.script[1] = [("complete", 0)]
        _settle(runtime)
        archived = _rows(runtime.archive)["x"]
        for row in released:
            assert not _holds(archived, row)
    finally:
        runtime.close()


def test_a_kept_row_keeps_its_declared_columns() -> None:
    class WithColumn(Strategy):
        def __init__(self) -> None:
            super().__init__(n=2, vary=True)
            self.columns = ScoreColumns()

        def _candidates(self, population: Population, attempt: int) -> Population:
            output = super()._candidates(population, attempt)
            output.update_array("score", np.array([10.0, 20.0]))
            return output

    node = WithColumn()
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _settle(runtime) is StepStatus.ADVANCED
        scores = runtime.archive.get_array("score").tolist()
        assert scores[-2:] == [10.0, 20.0]
        assert len(runtime.orphan_ids(0)) == 2
    finally:
        runtime.close()


def test_a_partly_submitted_plan_is_cancelled_at_publish() -> None:
    error = RuntimeError("the second submission failed")

    class FailsSecond(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def submit(self, request, problem):
            self.calls += 1
            if self.calls == 2:
                raise error
            return super().submit(request, problem)

    evaluator = FailsSecond()
    node = Strategy(n=4, plan_factory=_two_requests, vary=True)
    runtime = _make(node, evaluator)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        old = raised.value.ticket
        assert _settle(runtime) is StepStatus.ADVANCED
        assert old.state is _TicketState.CANCELLED
        assert runtime.orphan_ids(0) == {}
    finally:
        runtime.close()


def test_another_tickets_submit_failure_does_not_release_its_record() -> None:
    error = RuntimeError("the physical retry failed")

    class FailsPhysicalRetry(ScriptedEvaluator):
        def submit(self, request, problem):
            if request.metadata["attempt"] == 1:
                raise error
            return super().submit(request, problem)

    evaluator = FailsPhysicalRetry()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("fail", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="node refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(10):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert len(runtime.orphan_ids(0)) == 1
        assert set(runtime.orphan_ids(0).values()).issubset(
            set(_rows(runtime.archive)["id"])
        )
    finally:
        runtime.close()


def test_a_released_plan_gets_no_physical_retry_and_no_pending_publication() -> None:
    class FailsPhysicalRetry(ScriptedEvaluator):
        def submit(self, request, problem):
            if request.metadata["attempt"] == 1:
                raise RuntimeError("the released retry failed")
            return super().submit(request, problem)

    evaluator = FailsPhysicalRetry()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("complete", 0)]
    node = Strategy(n=3, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _settle(runtime) is StepStatus.ADVANCED
        attempts = [int(record.metadata["attempt"]) for record in evaluator.submitted]
        assert 1 not in attempts
        assert node.applied[-1]["final"] is True
        assert node.applied[-1]["evaluated"] == [True, True, True]
        assert len(runtime.orphan_ids(0)) == 3
        assert set(runtime.orphan_ids(0).values()).issubset(
            set(_rows(runtime.archive)["id"])
        )
        assert runtime.ledger.pending_arrivals() == 0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_run_does_not_change_the_global_random_states() -> None:
    before = _global_states()
    runtime = _make(Strategy(children=1), seed=5)
    try:
        _run(runtime, 3)
    finally:
        runtime.close()
    assert before == _global_states()


# --------------------------------------------------------- managed state


def test_a_failed_trial_leaves_the_published_collections_untouched() -> None:
    node = Strategy()
    runtime = _make(node, seed=157)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = (
            _rows(runtime.population),
            _rows(runtime.archive),
            _rows(runtime.pareto_archive),
        )
        node.fail_apply_on[2] = RuntimeError("the node refused")
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert (
            _rows(runtime.population),
            _rows(runtime.archive),
            _rows(runtime.pareto_archive),
        ) == before
        assert runtime.decision_count == 0
    finally:
        runtime.close()


def test_a_failed_trial_restores_the_consumed_serial() -> None:
    node = Strategy()
    runtime = _make(node, seed=163)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = runtime._consumed_serial
        node.fail_apply_on[2] = RuntimeError("the node refused")
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime._consumed_serial == before
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime._consumed_serial > before
    finally:
        runtime.close()


def test_a_retry_applies_the_first_chunk_count_to_the_plan_it_returns() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        size = 2 if len(strategy.attempts) == 1 else len(offspring)
        ids = np.asarray(offspring.get_array("id")[:size], dtype=np.int64)
        return EvaluationPlan.of(ids)

    evaluator = ScriptedEvaluator()
    node = Strategy(n=5, plan_factory=plan)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=109, max_pending=5)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert [len(record.candidate_ids) for record in evaluator.submitted] == [1, 1]
        assert runtime.step() is StepStatus.ADVANCED
        assert [len(record.candidate_ids) for record in evaluator.submitted] == [
            1,
            1,
            3,
            2,
        ]
        assert node.applied[-1]["evaluated"] == [True] * 5
    finally:
        runtime.close()


# ---------------------------------------------------------------- rollback


# --------------------------------------------------------- failed attempts


# -------------------------------------------------------------- completion


# ------------------------------------------------------------------- split


# ---------------------------------------------------------- external writes


# ------------------------------------------------- budgets and the boundary


# ------------------------------------------------ states and failed attempts


# ------------------------------------------------- released records and tails


# --------------------------------------------------------- managed state


# ---------------------------------------------------------------- rollback


# --------------------------------------------------------- failed attempts


# -------------------------------------------------------------- completion


# ------------------------------------------------------------------- split


# ---------------------------------------------------------- external writes


# ------------------------------------------------- budgets and the boundary


# ------------------------------------------------ states and failed attempts


# ------------------------------------------------- released records and tails


# --------------------------------------------------------- managed state


# ------------------------------------------------------- adoption and replay


def test_a_reevaluated_candidate_keeps_the_archived_value() -> None:
    from types import SimpleNamespace

    from saealib.execution.archive_rows import append_archive_rows
    from saealib.stages import ArchiveUpdateStage

    runtime = _make(Strategy(), seed=173)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        owner = runtime.population.extract([0])
        ident = int(owner.get_array("id")[0])
        genome = owner.get_array("x")[0]
        old_archive = runtime.archive.empty_like()
        old_pareto = runtime.pareto_archive.empty_like()
        for archive in (old_archive, old_pareto):
            archive.add(
                {
                    "x": np.array(genome),
                    "f": np.array([1.0]),
                    "g": np.empty(0),
                    "cv": 0.0,
                    "id": ident,
                }
            )
        stage_archive = old_archive.extract(slice(None))
        stage_pareto = old_pareto.extract(slice(None))
        state = SimpleNamespace(
            evaluation_plan=None,
            evaluated_offspring=owner,
            archive=stage_archive,
            pareto_archive=stage_pareto,
            replace=lambda **_: None,
        )
        ArchiveUpdateStage().execute(state)
        driver_archive = old_archive.extract(slice(None))
        driver_pareto = old_pareto.extract(slice(None))
        append_archive_rows(driver_archive, driver_pareto, owner, [0])
        assert _rows(stage_pareto) == _rows(driver_pareto)
        assert _rows(stage_archive) == _rows(driver_archive)
        assert _rows(driver_pareto)["f"] == [[1.0]]
    finally:
        runtime.close()


def test_a_retry_adopts_the_earliest_matching_record() -> None:
    node = Strategy(n=2)
    runtime = _make(node, seed=179)
    try:
        trial = runtime._begin(
            0,
            None,
            None,
        )
        candidates = trial.population.empty_like(capacity=2)
        for _ in range(2):
            candidates.append({})
        _assign_ids(
            runtime.hooks,
            (runtime.position, "optimization", "propose"),
            [candidates],
            False,
        )
        ids = np.asarray(candidates.get_array("id")[:2], dtype=np.int64)
        plan = EvaluationPlan.of(ids)
        first = runtime.ledger.issue(plan, candidates, owner=runtime.position, step=0)
        second = runtime.ledger.issue(plan, candidates, owner=runtime.position, step=0)
        records = runtime._adoptable(plan, candidates, 0, set())
        assert len(records) == 1
        assert records[0] is first.requests[0]
        assert second.requests[0] is not records[0]
    finally:
        runtime.close()


def test_a_retry_replays_one_poll_as_one_delivery() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [
        ("partial", 1),
        ("partial", 1),
        ("silent", 0),
        ("complete", 0),
    ]
    node = Strategy(n=3, completion="partial_allowed")
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=191)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(node.applied) == 1
        assert node.applied[0]["arrived"] == [True, True, False]
        assert node.applied[0]["final"] is False
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[1] == node.applied[0]
        assert node.applied[-1]["final"] is True
        assert node.applied[-1]["arrived"] == [False, False, True]
        assert len(evaluator.submitted) == 1
    finally:
        runtime.close()


def test_a_retry_replays_a_replicate_poll_in_delivery_order() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script = {1: [("complete", 0)], 2: [("fail", 0)]}
    node = Strategy(n=3, plan_factory=_replicate_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=197)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert node.applied[0]["evaluated"] == [False, False, False]
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[1] == node.applied[0]
        assert len(node.applied) == 2
    finally:
        runtime.close()


def test_a_replicate_plan_is_never_split() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=5, plan_factory=_replicate_requests)
    runtime = _make(node, evaluator, seed=199, max_pending=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 2
        assert [len(record.candidate_ids) for record in evaluator.submitted] == [5, 5]
        assert node.applied[-1]["evaluated"] == [True] * 5
    finally:
        runtime.close()


def test_a_staggered_replicate_plan_is_delivered_once_after_the_fold() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("complete", 0)]
    evaluator.delays[2] = 3
    node = Strategy(n=2, completion="partial_allowed", plan_factory=_replicate_requests)
    runtime = _make(node, evaluator, seed=211)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is True
        assert node.applied[0]["evaluated"] == [True, True]
    finally:
        runtime.close()


def test_a_split_plan_validates_the_estimated_cost_like_an_unsplit_one() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        return EvaluationPlan.of(ids, metadata={"estimated_cost": "invalid"})

    for max_pending in (None, 2):
        node = Strategy(n=4, plan_factory=plan)
        runtime = _make(node, seed=223, max_pending=max_pending)
        try:
            with pytest.raises(ValidationError, match="estimated_cost"):
                runtime.step()
            assert runtime.ledger.charged == 0
            assert runtime.step_index == 0
        finally:
            runtime.close()


def test_a_role_call_without_a_population_never_assigns_ids() -> None:
    from saealib.component import boundary as boundary_module

    node = Strategy()
    node.columns = ScoreColumns()
    calls: list[int] = []
    original = boundary_module._assign_ids

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    boundary_module._assign_ids = counting
    runtime = None
    try:
        runtime = _make(node)
    finally:
        boundary_module._assign_ids = original
    assert runtime is not None
    try:
        assert calls == []
    finally:
        runtime.close()


def test_published_archive_rows_carry_the_true_objective_source() -> None:
    node = Strategy()
    runtime = _make(node, seed=227)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archive = np.asarray(
            runtime.archive.get_array("objective_source")[: len(runtime.archive)]
        )
        pareto = np.asarray(
            runtime.pareto_archive.get_array("objective_source")[
                : len(runtime.pareto_archive)
            ]
        )
        assert archive.tolist() == [0] * len(archive)
        assert pareto.tolist() == [0] * len(pareto)
        node.fail_apply_on[2] = RuntimeError("the node refused")
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        archive = np.asarray(
            runtime.archive.get_array("objective_source")[: len(runtime.archive)]
        )
        assert archive.tolist() == [0] * len(archive)
    finally:
        runtime.close()


def test_a_maximizing_run_publishes_the_best_row_of_its_pareto_archive() -> None:
    problem = _problem()
    problem.direction[:] = 1.0
    runtime = _Runtime(Strategy(n=4), problem, SerialEvaluator(), seed=11)
    try:
        _run(runtime, 3)
        values = np.asarray(runtime.archive.get_array("f")[:, 0])
        pareto = np.asarray(runtime.pareto_archive.get_array("f")[:, 0])
        assert pareto.tolist() == [float(values.max())]
    finally:
        runtime.close()


def test_a_permutation_space_run_builds_and_publishes_its_collections() -> None:
    from saealib import Problem
    from saealib.space import PermutationSpace

    space = PermutationSpace(4)
    problem = Problem(
        lambda genome: np.array(
            [float(sum(value * (index + 1) for index, value in enumerate(genome)))]
        ),
        dim=4,
        space=space,
        n_obj=1,
        direction=np.array([-1.0]),
    )

    class PermutationNode(Strategy):
        def __init__(self) -> None:
            super().__init__(n=2, children=1)

        def _candidates(self, population: Population, attempt: int) -> Population:
            offspring = population.empty_like(capacity=self.n)
            genomes = self.problem.space.sample(self.n, self.rng)
            for index in range(self.n):
                offspring.append({"genome": genomes.take([index])})
            self.children[0].fill(offspring)
            return offspring

        def apply_results(self, results, population, archive, *, progress):
            return None

    runtime = _Runtime(PermutationNode(), problem, SerialEvaluator(), seed=11)
    try:
        assert _run(runtime, 2)[-1] is StepStatus.ADVANCED
        assert runtime.pareto_archive.key_attr == "id"
        assert len(runtime.archive) == 4
        assert len(runtime.pareto_archive) == 1
    finally:
        runtime.close()


@runtime_parameters("refuse")
class CrossWriter(Strategy):
    """Write a property whose setter changes another bound component."""

    def __init__(self) -> None:
        super().__init__()
        self._amount = 1
        self.refuse = True
        self.target = Recorder()

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        self._amount = value
        self.target.value = value

    def initialize(self, population, archive, *, progress, limit):
        self.amount = 9
        proposal = super().initialize(
            population, archive, progress=progress, limit=limit
        )
        if self.refuse:
            raise ValueError("after the property write")
        return proposal


def test_a_restore_setter_writes_through_the_external_write_handler() -> None:
    node = CrossWriter()
    runtime = _make(node)
    try:
        with pytest.raises(ValueError, match="property write"):
            runtime.step()
        assert node.amount == 1
        assert node.target.value == 0
        assert [write.value for write in runtime.held_writes] == [9, 1]
        node.refuse = False
        assert runtime.step() is StepStatus.ADVANCED
        assert node.target.value == 1
        assert [write.value for write in runtime.held_writes] == [9]
    finally:
        runtime.close()


def test_a_restore_outside_a_trial_reports_the_external_write() -> None:
    from saealib.component.bindings import _binding_of, _ExternalWrite

    node = CrossWriter()
    seen: list[tuple[str, int]] = []
    store = _BindingStore()

    def handle(operation: Any) -> None:
        seen.append((operation.name, int(operation.value)))
        operation.apply()

    store.bind(node, rng=None, problem=None, on_external_write=handle)
    store.bind(node.target, rng=None, problem=None, on_external_write=handle)
    try:
        write = _ExternalWrite(node, "amount", 9, _binding_of(node).generation)
        write.previous()
        write.apply()
        seen.clear()
        write.restore()
        assert seen == [("value", 1)]
        assert node.target.value == 1
    finally:
        store.close()


def test_a_poll_failure_keeps_its_exception_object_without_formatting_it() -> None:
    class BrokenTextError(RuntimeError):
        def __str__(self) -> str:
            raise ValueError("the text raised")

    error = BrokenTextError()
    evaluator = ScriptedEvaluator()
    evaluator.fail_collect = error
    runtime = _make(evaluator=evaluator)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step == 0
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_close_releases_the_handle_of_a_settled_record() -> None:
    evaluator = ScriptedEvaluator()
    error = RuntimeError("the acknowledgement failed")
    evaluator.fail_ack = error
    runtime = _make(evaluator=evaluator)
    entry = None
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        entry = runtime.plans[0]
        record = entry.ticket.requests[0]
        assert entry.ticket.settled
        assert record.state.value == "settled-open"
        assert record.handle is not None
        runtime.close()
        assert record.state.value == "closed"
        assert record.handle is None
        assert evaluator.cancelled == [1]
        assert runtime.closed
    finally:
        runtime.close()


def test_closing_from_a_handler_publishes_nothing() -> None:
    node = Strategy(n=2)
    runtime = _make(node)
    closed: list[bool] = []

    def on_role(event: Any) -> None:
        if event.method == "apply_results" and event.phase == "after":
            runtime.close()
            closed.append(True)

    runtime.hooks.subscribe(on_role, role="optimization")
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert closed
        assert runtime.closed
        assert runtime.step_index == 0
        assert len(runtime.population) == 0
        with pytest.raises(ConfigurationError):
            runtime.step()
    finally:
        runtime.close()


class RefusingRestore(Strategy):
    """Refuse to restore the property value the journal recorded."""

    def __init__(self) -> None:
        super().__init__()
        self._amount = 1

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        if value == 1:
            raise ValueError("the setter refused the old value")
        self._amount = value

    def initialize(self, population, archive, *, progress, limit):
        self.amount = 9
        return super().initialize(population, archive, progress=progress, limit=limit)


def test_closing_with_a_refusing_restore_reports_the_rollback_failure() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    node = RefusingRestore()
    runtime = _make(node, evaluator)
    assert runtime.step() is StepStatus.WAITING
    try:
        with pytest.raises(TrialRollbackError) as raised:
            runtime.close()
        assert isinstance(raised.value.__cause__, ValueError)
        assert raised.value.trial_error is None
        assert runtime.closed
        assert evaluator.cancelled
        with pytest.raises(ConfigurationError) as later:
            runtime.step()
        assert later.value.code == "runtime_closed"
    finally:
        runtime.close()


def test_close_rolls_back_the_open_trial() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    node = AmountNode()
    node.refuse = False
    runtime = _make(node, evaluator)
    streams = runtime.streams.export_state()
    try:
        assert runtime.step() is StepStatus.WAITING
        assert node.amount == 9
        assert node.count == 1
        assert runtime.allocator.next_value > 0
        node.marker = 7
        assert node.marker == 0
        assert len(runtime.held_writes) == 1
        runtime.close()
        assert node.amount == 1
        assert node.count == 0
        assert runtime.allocator.next_value == 0
        assert runtime.streams.export_state() == streams
        assert node.marker == 0
        assert runtime.closed
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_a_plain_attribute_restore_keeps_the_reverse_order() -> None:
    class Deleting(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.first = 1
            self.second = 2

        def initialize(self, population, archive, *, progress, limit):
            del self.first
            del self.second
            raise RuntimeError("after the deletes")

    node = Deleting()
    runtime = _make(node)
    try:
        with pytest.raises(RuntimeError, match="after the deletes"):
            runtime.step()
        names = [name for name in vars(node) if name in {"first", "second"}]
        assert names == ["second", "first"]
        assert (node.first, node.second) == (1, 2)
    finally:
        runtime.close()


def test_the_fatal_ledger_is_checked_before_the_finished_return() -> None:
    node = Strategy(n=0, plan_factory=lambda strategy, offspring: EvaluationPlan())
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        from saealib.exceptions import EvaluationProtocolError

        runtime.ledger._mark_fatal(EvaluationProtocolError("unexpected channel"))
        with pytest.raises(EvaluationFatalError):
            runtime.step()
    finally:
        runtime.close()


def test_a_zero_row_record_is_adopted_by_the_retry() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=ids),
                PlannedEvaluation(candidate_ids=np.empty(0, dtype=np.int64)),
            )
        )

    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=plan)
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, seed=229)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        first = runtime.ledger.export_state()["records"]
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        second = runtime.ledger.export_state()["records"]
        assert len(second) == len(first) == 2
        assert [record["request_id"] for record in second] == [
            record["request_id"] for record in first
        ]
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[-1]["evaluated"] == [True, True]
    finally:
        runtime.close()


def test_a_live_record_is_adopted_through_step() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        return EvaluationPlan.of(offspring.get_array("id")[:1])

    node = Strategy(n=4, completion="partial_allowed", plan_factory=plan)
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, max_pending=1, seed=233)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        states = [
            (int(record.request_id), record.state.value)
            for record in runtime.ledger._records
        ]
        assert states == [(1, "live")]
        assert runtime.ledger.outstanding() == 1
        evaluator.script[1] = [("complete", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 1
        assert runtime.ledger.outstanding() == 0
        assert node.applied[-1]["evaluated"][0] is True
    finally:
        runtime.close()


def test_a_replicate_request_with_zero_rows_delivers_one_empty_result() -> None:
    node = Strategy(n=0, plan_factory=_replicate_requests)
    runtime = _make(node, seed=239)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(node.applied) == 1
        assert node.applied[0]["final"] is True
        assert node.applied[0]["evaluated"] == []
        assert runtime.ledger.charged == 0
        assert runtime.decision_count == 0
    finally:
        runtime.close()


def test_a_retry_that_returns_replicates_is_never_split() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return EvaluationPlan.of(offspring.get_array("id"))
        return _replicate_requests(strategy, offspring)

    evaluator = ScriptedEvaluator()
    node = Strategy(n=5, plan_factory=plan, completion="partial_allowed")
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=241, max_pending=2)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [3, 2]
        assert _settle(runtime) is StepStatus.ADVANCED
        retry = [len(request.candidate_ids) for request in evaluator.submitted[2:]]
        assert retry == [5, 5]
        assert node.applied[-1]["evaluated"] == [True] * 5
    finally:
        runtime.close()


def test_the_archive_update_keeps_its_field_selection_for_declared_columns() -> None:
    from types import SimpleNamespace

    from saealib.population import Archive, ParetoArchive
    from saealib.stages import ArchiveUpdateStage

    base = [
        PopulationAttribute("x", float, (2,)),
        PopulationAttribute("f", float, (1,)),
        PopulationAttribute("g", float, (0,)),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    for target_dtype, wanted in ((np.float64, -7.0), (np.int64, -7)):
        owner = Population(
            [*base, PopulationAttribute("score", np.float64, (), default=np.nan)], 4
        )
        owner._append_internal(
            dict(
                x=np.array([0.0, 1.0]),
                f=np.array([9.0]),
                g=np.empty(0),
                cv=0.0,
                id=1,
                score=42.0,
            ),
            preserve_ids=True,
        )
        target = [*base, PopulationAttribute("score", target_dtype, (), default=-7)]
        state = SimpleNamespace(
            evaluation_plan=None,
            evaluated_offspring=owner,
            archive=Archive(target, 4),
            pareto_archive=ParetoArchive(target, 4),
            replace=lambda **_: None,
        )
        ArchiveUpdateStage().execute(state)
        assert state.archive.get_array("score").tolist() == [wanted]
        assert state.pareto_archive.get_array("score").tolist() == [wanted]


class AlternatingNode(Strategy):
    """Propose shifted genomes on every even attempt."""

    def _candidates(self, population: Population, attempt: int) -> Population:
        offspring = super()._candidates(population, attempt)
        if attempt % 2 == 0:
            shifted = np.asarray(offspring.get_array("x")[: len(offspring)]) + 0.5
            offspring.update_array("x", shifted)
        return offspring


def test_an_earlier_retry_can_still_adopt_before_the_step_releases_records() -> None:
    evaluator = ScriptedEvaluator()
    node = AlternatingNode(n=2)
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, seed=251)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        submitted = [int(record.request_id) for record in evaluator.submitted]
        assert len(submitted) == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert [int(record.request_id) for record in evaluator.submitted] == submitted
        assert node.applied[-1]["evaluated"] == [True, True]
        assert not any(key[0] == 1 for key in runtime.orphan_ids(0))
    finally:
        runtime.close()


def test_a_collect_failure_for_a_released_record_keeps_the_trial_open() -> None:
    error = RuntimeError("the released handle refused")

    class FailsOrphanCollect(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def collect(self, handle: Any, *, wait: bool = True) -> Any:
            if int(handle.request_id) == 1:
                self.calls += 1
                if self.calls == 3:
                    raise error
            return super().collect(handle, wait=wait)

    evaluator = FailsOrphanCollect()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        with pytest.raises(RuntimeError) as raised:
            for _ in range(6):
                runtime.step()
        assert raised.value is error
        assert runtime.open_step == 0
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert len(runtime.orphan_ids(0)) == 2
    finally:
        runtime.close()


def test_a_released_record_that_ends_failed_keeps_only_its_delivered_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("fail", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert len(runtime.orphan_ids(0)) == 1
        archived = _rows(runtime.archive)
        kept = [
            value
            for value in archived["id"]
            if value in set(runtime.orphan_ids(0).values())
        ]
        assert len(kept) == 1
    finally:
        runtime.close()


def test_released_rows_enter_the_archive_in_delivery_order() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=3, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        assert len(mapping) == 3
        archived = _rows(runtime.archive)
        positions = [archived["id"].index(mapping[key]) for key in sorted(mapping)]
        assert positions == sorted(positions)
        kept = np.asarray([archived["x"][position] for position in positions])
        assert np.allclose(kept, np.asarray(node.applied[0]["x"]), atol=1e-6)
    finally:
        runtime.close()


def test_a_released_replicate_record_is_folded_into_one_row_set() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _replicate_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        assert len(mapping) == 2
        archived = set(_rows(runtime.archive)["id"])
        assert set(mapping.values()).issubset(archived)
    finally:
        runtime.close()


def test_a_candidates_only_retry_waits_for_its_released_records() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return EvaluationPlan.of(offspring.get_array("id"))
        return EvaluationPlan()

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 10
    node = Strategy(n=2, completion="partial_allowed", plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.WAITING
        evaluator.script[1] = [("complete", 0)]
        assert _settle(runtime) is StepStatus.ADVANCED
        assert node.applied[-1]["final"] is True
        assert not any(node.applied[-1]["evaluated"])
        assert len(runtime.orphan_ids(0)) == 2
    finally:
        runtime.close()


def test_a_stop_request_with_released_records_finishes_with_delivered_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 10
    evaluator.script[2] = [("partial", 1), ("silent", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.stop = True
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finished
        assert len(runtime.orphan_ids(0)) == 1
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_an_empty_proposal_with_released_records_finishes() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 10
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        node.n = 0
        node.plan_factory = lambda strategy, offspring: EvaluationPlan()
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "empty_proposal"
        assert len(runtime.orphan_ids(0)) == 1
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_a_failure_after_the_final_delivery_lets_the_retry_adopt() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        submitted = [int(record.request_id) for record in evaluator.submitted]
        assert runtime.step() is StepStatus.ADVANCED
        assert [int(record.request_id) for record in evaluator.submitted] == submitted
        assert node.applied[-1]["evaluated"] == [True, True]
        assert not any(key[0] == 1 for key in runtime.orphan_ids(0))
    finally:
        runtime.close()


def test_a_released_row_keeps_its_snapshot_when_the_strategy_loses_rows() -> None:
    attempt_candidates: list[Population] = []

    class LosesRows(Strategy):
        def __init__(self) -> None:
            super().__init__(n=3, completion="partial_allowed", vary=True)
            self.apply_calls: list[int] = []

        def _propose(self, population, archive, progress, limit):
            proposal = super()._propose(population, archive, progress, limit)
            if len(self.attempts) == 1 and progress.step == 0:
                attempt_candidates.append(proposal.candidates)
            return proposal

        def apply_results(self, results, population, archive, *, progress):
            outcome = super().apply_results(
                results, population, archive, progress=progress
            )
            self.apply_calls.append(1)
            if len(self.apply_calls) == 1:
                raise RuntimeError("the node refused")
            if len(self.apply_calls) == 2 and attempt_candidates:
                attempt_candidates[0].truncate(1)
            return outcome

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = LosesRows()
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(runtime.ledger.rewind()) == 1
        evaluator.script[1] = [("complete", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 1
        mapping = runtime.orphan_ids(0)
        assert mapping
        assert set(mapping.values()).issubset(set(_rows(runtime.archive)["id"]))
    finally:
        runtime.close()


def test_closing_while_waiting_for_a_released_record_releases_it() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 10
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.WAITING
        runtime.close()
        assert runtime.closed
        assert evaluator.cancelled
        with pytest.raises(ConfigurationError):
            runtime.step()
    finally:
        runtime.close()


class RefusingEvaluator(ScriptedEvaluator):
    """Refuse to cancel or detach a submitted request."""

    def cancel(self, handle: Any) -> bool:
        return False

    def detach(self, handle: Any) -> bool:
        return False


def test_nothing_is_published_while_an_arrival_of_the_step_is_pending() -> None:
    error = RuntimeError("the acknowledgement failed")
    evaluator = ScriptedEvaluator()
    evaluator.fail_ack = error
    node = Strategy(n=2)
    runtime = _make(node, evaluator, seed=257)
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.ledger.pending_arrivals() > 0
        assert runtime.step_index == 0
        assert len(runtime.population) == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.pending_arrivals() == 0
        assert runtime.ledger.rewind() == []
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_released_record_makes_no_physical_work_when_cancel_is_refused() -> None:
    evaluator = RefusingEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        attempts = [int(record.metadata["attempt"]) for record in evaluator.submitted]
        assert attempts == [0, 0]
        assert len(runtime.orphan_ids(0)) == 2
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_a_refused_cancellation_is_consumed_and_discarded() -> None:
    evaluator = RefusingEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert _settle(runtime) is StepStatus.ADVANCED
        released = node.applied[0]["x"]
        assert runtime.orphan_ids(0) == {}
        status = runtime.step()
        for _ in range(6):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        attempts = [int(record.metadata["attempt"]) for record in evaluator.submitted]
        assert 1 not in attempts
        archived = _rows(runtime.archive)["x"]
        for row in released:
            assert not _holds(archived, row)
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_a_cancelled_released_record_ends_budget_exhausted_without_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, hard_max_fe=2, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status in {StepStatus.ADVANCED, StepStatus.FINISHED}
        assert runtime.ledger.charged <= 2
        for archived_id in runtime.orphan_ids(0).values():
            assert archived_id in set(_rows(runtime.archive)["id"])
    finally:
        runtime.close()


@runtime_parameters("runtime")
class ClosingNode(Strategy):
    """Close the runtime from inside the role the runtime is calling."""

    def __init__(self, runtime: _Runtime | None = None, role: str = "propose") -> None:
        super().__init__(n=2)
        self.runtime = runtime
        self.role = role

    def _close(self, role: str) -> None:
        if self.runtime is not None and self.role == role:
            self.runtime.close()

    def initialize(self, population, archive, *, progress, limit):
        self._close("initialize")
        return super().initialize(population, archive, progress=progress, limit=limit)

    def propose(self, population, archive, *, progress, limit):
        self._close("propose")
        return super().propose(population, archive, progress=progress, limit=limit)

    def apply_results(self, results, population, archive, *, progress):
        self._close("apply_results")
        return super().apply_results(results, population, archive, progress=progress)


def _closing_runtime(role: str) -> tuple[ClosingNode, _Runtime]:
    node = ClosingNode(role=role)
    runtime = _make(node)
    node.runtime = runtime
    return node, runtime


def test_closing_from_initialize_issues_nothing_and_reports_the_state() -> None:
    _node, runtime = _closing_runtime("initialize")
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 0
        assert runtime.ledger.charged == 0
        assert runtime.ledger.outstanding() == 0
        assert all(entry.ticket is None for entry in runtime.plans)
    finally:
        runtime.close()


def test_closing_from_propose_issues_nothing_and_reports_the_state() -> None:
    _node, runtime = _closing_runtime("propose")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 1
        assert runtime.ledger.charged == 2
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def test_closing_from_apply_results_publishes_nothing() -> None:
    _node, runtime = _closing_runtime("apply_results")
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 0
        assert len(runtime.population) == 0
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def test_closing_from_the_commit_point_stops_the_remaining_writes() -> None:
    @runtime_parameters("runtime")
    class ClosingRecorder(Recorder):
        def __init__(self) -> None:
            super().__init__()
            self.runtime: _Runtime | None = None

        @Recorder.value.setter
        def value(self, value: int) -> None:
            assert self.runtime is not None
            self.runtime.close()
            self._value = int(value)

    target = ClosingRecorder()
    node = Strategy(target=target)
    node.other = Recorder()
    node.write_target = True
    runtime = _make(node)
    target.runtime = runtime
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.held_writes) == 3
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 1
        assert len(node.calls) == 1
    finally:
        runtime.close()


def test_closing_from_an_evaluator_method_stops_the_trial() -> None:
    class ClosingEvaluator(ScriptedEvaluator):
        def __init__(self, runtime: _Runtime | None = None) -> None:
            super().__init__()
            self.runtime = runtime

        def submit(self, request: Any, problem: Any) -> Any:
            if self.runtime is not None:
                self.runtime.close()
            return super().submit(request, problem)

    evaluator = ClosingEvaluator()
    node = Strategy(n=2)
    runtime = _make(node, evaluator)
    evaluator.runtime = runtime
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_an_interrupt_in_the_drivers_wait_keeps_the_trial_open() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 3
    node = Strategy(n=2)
    runtime = _make(node, evaluator)
    error = KeyboardInterrupt()
    original = driver_module.time.sleep
    try:
        assert runtime.step() is StepStatus.WAITING
        driver_module.time.sleep = _raiser(error)
        with pytest.raises(KeyboardInterrupt) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step == 0
        driver_module.time.sleep = original
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step_index == 1
    finally:
        driver_module.time.sleep = original
        runtime.close()


def _raiser(error: BaseException) -> Any:
    def raised(*args: Any, **kwargs: Any) -> None:
        raise error

    return raised


def test_a_write_to_a_read_only_property_changes_nothing() -> None:
    class ReadOnly(Strategy):
        @property
        def readonly(self) -> int:
            return 42

        def initialize(self, population, archive, *, progress, limit):
            self.readonly = 99
            return super().initialize(
                population, archive, progress=progress, limit=limit
            )

    node = ReadOnly()
    runtime = _make(node)
    try:
        with pytest.raises(AttributeError):
            runtime.step()
        assert not runtime.fatal
        assert runtime.open_step is None
        assert node.readonly == 42
        assert node.applied == []
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_the_boundary_checks_the_arguments_before_any_id_diagnostic() -> None:
    node = Strategy(children=1)
    runtime = _make(node, trace=True)
    child = node.children[0]
    try:
        wrong = Population([PopulationAttribute("id", float, (), -1.0)], 2)
        wrong.append({})
        mixed = _mixed_population()
        with pytest.raises(TypeError) as raised:
            child.fill(wrong, unexpected=True)
        assert "unexpected keyword argument" in str(raised.value)
        assert list(wrong.get_array("id")[:1]) == [-1.0]
        assert list(mixed.get_array("id")[:3]) == [5, 5, -1]
        assert runtime.allocator.next_value == 0
        with pytest.raises(TypeError):
            child.fill(mixed, wrong, unexpected=True)
        assert list(mixed.get_array("id")[:3]) == [5, 5, -1]
        assert runtime.hooks.trace is not None
        assert runtime.hooks.trace[-1].status == "failed"
    finally:
        runtime.close()


class RefusingCancelEvaluator(ScriptedEvaluator):
    """Refuse to cancel or detach a submitted request."""

    def cancel(self, handle: Any) -> bool:
        return False

    def detach(self, handle: Any) -> bool:
        return False


def test_a_released_record_that_fails_ends_without_a_retry() -> None:
    evaluator = RefusingCancelEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("fail", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        status = runtime.step()
        for _ in range(10):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert runtime.ledger.outstanding() == 0
        assert [int(record.metadata["attempt"]) for record in evaluator.submitted] == [
            0,
            0,
        ]
        assert len(runtime.orphan_ids(0)) == 1
    finally:
        runtime.close()


def test_a_released_record_in_reproducible_mode_leaves_nothing_outstanding() -> None:
    evaluator = RefusingCancelEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3 + [("fail", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, retry_limit=1)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        _run(runtime, 2)
        assert runtime.ledger.outstanding() == 0
        assert runtime.orphan_ids(0) == {}
        attempts = [int(record.metadata["attempt"]) for record in evaluator.submitted]
        assert 1 not in attempts
    finally:
        runtime.close()


class FrozenFirstAttempt(Strategy):
    """Freeze the candidate objective column of the first attempt."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    def _candidates(self, population: Population, attempt: int) -> Population:
        candidates = super()._candidates(population, attempt)
        if attempt == 1:
            candidates._data["f"].setflags(write=False)
        return candidates


def _single_row_requests(strategy: Strategy, offspring: Population) -> EvaluationPlan:
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=tuple(
            PlannedEvaluation(candidate_ids=ids[index : index + 1])
            for index in range(len(ids))
        )
    )


def test_a_poll_of_another_tickets_failure_delivers_nothing() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _single_row_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node = FrozenFirstAttempt(
        n=2, completion="partial_allowed", plan_factory=plan, vary=True
    )
    runtime = _make(node, evaluator, seed=291, max_pending=1)
    try:
        with pytest.raises(Exception):
            runtime.step()
        evaluator.fail_requests = {2}
        evaluator.script[1] = [("complete", 0)]
        evaluator.script[3] = [("complete", 0)]
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        for record in node.applied:
            if not record["final"]:
                assert any(record["arrived"])
                assert any(record["evaluated"])
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_a_replayed_plan_delivers_once_in_both_completion_modes() -> None:
    for completion in ("complete_batch", "partial_allowed"):
        evaluator = ScriptedEvaluator()
        node = Strategy(n=2, completion=completion)
        node.fail_apply_on[1] = RuntimeError("the node refused")
        runtime = _make(node, evaluator, seed=263)
        try:
            with pytest.raises(RuntimeError, match="refused"):
                runtime.step()
            assert runtime.step() is StepStatus.ADVANCED
            assert len(node.applied) == 2
            assert node.applied[1]["final"] is True
            assert node.applied[1] == node.applied[0]
        finally:
            runtime.close()


def test_a_replayed_replicate_plan_delivers_once() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=_replicate_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=269)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert len(node.applied) == 2
        assert node.applied[1]["final"] is True
        assert node.applied[1]["evaluated"] == [True, True]
    finally:
        runtime.close()


def test_a_failed_retry_leaves_its_unadopted_records_adoptable() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=2)
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, seed=271)
    try:
        _fail_step(runtime, error)
        _fail_step(runtime, error)
        assert not evaluator.cancelled
        submitted = [int(record.request_id) for record in evaluator.submitted]
        assert runtime.step() is StepStatus.ADVANCED
        assert [int(record.request_id) for record in evaluator.submitted] == submitted
    finally:
        runtime.close()


def test_a_candidates_only_retry_releases_before_the_next_poll() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return EvaluationPlan.of(offspring.get_array("id")[:1])
        return EvaluationPlan()

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node = Strategy(n=2, completion="partial_allowed", plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(
        node, evaluator, seed=293, max_pending=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.ledger.outstanding() == 1
        evaluator.script[1] = [("complete", 0)]
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 1
    finally:
        runtime.close()


def test_a_publication_leaves_no_arrival_unread_in_both_modes() -> None:
    for mode in ("budget", "reproducible"):
        evaluator = ScriptedEvaluator()
        evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 4 + [("fail", 0)]
        node = Strategy(n=2, completion="partial_allowed", vary=True)
        node.fail_apply_on[1] = RuntimeError("the node refused")
        runtime = _make(node, evaluator, seed=277, failed_trial_results=mode)
        try:
            with pytest.raises(RuntimeError, match="refused"):
                runtime.step()
            status = runtime.step()
            for _ in range(10):
                if status is not StepStatus.WAITING:
                    break
                status = runtime.step()
            assert runtime.ledger.rewind() == []
            assert runtime.ledger.pending_arrivals() == 0
            _run(runtime, 2)
            assert runtime.ledger.rewind() == []
        finally:
            runtime.close()


def test_closing_releases_a_settled_handle_of_a_published_step() -> None:
    evaluator = ScriptedEvaluator()
    error = RuntimeError("the acknowledgement failed")
    evaluator.fail_ack = error
    node = Strategy(n=2)
    runtime = _make(node, evaluator, seed=281)
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert not runtime.plans
        assert evaluator.cancelled == []
        runtime.close()
        assert evaluator.cancelled == [1]
        assert runtime.closed
    finally:
        runtime.close()


def test_a_replicate_record_folds_once_while_a_record_is_awaited() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 8
    node = Strategy(n=2, completion="partial_allowed", plan_factory=_replicate_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=287, failed_trial_results="budget")
    folds: list[int] = []
    original = driver_module._replicate_rows

    def counting(entry: Any, arrivals: Any) -> Any:
        folds.append(entry.key)
        return original(entry, arrivals)

    driver_module._replicate_rows = counting
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        for _ in range(4):
            if runtime.step() is not StepStatus.WAITING:
                break
        driver_module._replicate_rows = original
        assert len(folds) == len(set(folds))
        assert folds
    finally:
        driver_module._replicate_rows = original
        runtime.close()


def test_a_failed_wait_for_a_released_record_leaves_it_adoptable() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 8
    node = AlternatingNode(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, seed=307, failed_trial_results="budget")
    try:
        _fail_step(runtime, error)
        _fail_step(runtime, error)
        evaluator.script[1] = [("complete", 0)]
        submitted = [int(record.request_id) for record in evaluator.submitted]
        _run(runtime, 1)
        assert runtime.step_index == 1
        assert [int(record.request_id) for record in evaluator.submitted] == submitted
        assert node.applied[-1]["evaluated"] == [True, True]
        assert not any(key[0] == 1 for key in runtime.orphan_ids(0))
    finally:
        runtime.close()


def test_a_released_replicate_record_keeps_its_folded_values() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _replicate_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=311, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        mapping = runtime.orphan_ids(0)
        assert len(mapping) == 2
        request_id = next(iter(mapping))[0]
        assert {key[0] for key in mapping} == {request_id}
        archived = _rows(runtime.archive)
        kept = [
            archived["f"][archived["id"].index(archived_id)]
            for archived_id in mapping.values()
        ]
        assert kept
        assert any(value != [0.0] for value in kept)
        pareto_ids = set(_rows(runtime.pareto_archive)["id"])
        assert pareto_ids.issubset(set(archived["id"]))
        assert pareto_ids
    finally:
        runtime.close()


def _replicated(ids: Any) -> EvaluationPlan:
    """Return a plan that evaluates every row twice."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=np.asarray(ids, dtype=np.int64),
                replicates=2,
                metadata={"replicate": 0},
            ),
        )
    )


def _promotion(ids: Any) -> EvaluationPlan:
    """Return a plan that promotes rows from the low to a higher fidelity."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=np.asarray(ids, dtype=np.int64),
                metadata={"fidelity": 0, "next_fidelity": 1, "promotion_count": 1},
            ),
        ),
        completion_rule="fidelity_promotion",
    )


def _promotion_requests(strategy: Strategy, offspring: Population) -> EvaluationPlan:
    """Return the promotion plan of one proposal."""
    return _promotion(offspring.get_array("id")[: len(offspring)])


def _mean_values(
    evaluator: ScriptedEvaluator, request_ids: set[int]
) -> dict[int, np.ndarray]:
    """Return the mean objectives one set of requests delivered, by candidate ID."""
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for update in evaluator.updates:
        if int(update.request_id) not in request_ids or update.result is None:
            continue
        for row, key in enumerate(update.candidate_ids):
            value = np.asarray(update.result.f[row], dtype=np.float64)
            sums[int(key)] = sums.get(int(key), 0.0) + value
            counts[int(key)] = counts.get(int(key), 0) + 1
    return {key: sums[key] / counts[key] for key in sums}


def _kept_objectives(
    runtime: _Runtime, mapping: dict[tuple[int, int], int]
) -> list[Any]:
    """Return the archived objectives of the kept rows, in mapping order."""
    archived = _rows(runtime.archive)
    return [
        archived["f"][archived["id"].index(archived_id)]
        for archived_id in mapping.values()
    ]


def _assert_kept_rows(
    runtime: _Runtime,
    evaluator: ScriptedEvaluator,
    request_ids: set[int],
    request_id: int,
    *,
    archived_ids: bool = True,
) -> None:
    """Check the kept rows and their mapping against what the requests delivered."""
    mapping = runtime.orphan_ids(0)
    expected = _mean_values(evaluator, request_ids)
    assert len(mapping) == len(expected) > 0
    assert {key[0] for key in mapping} == {request_id}
    assert [key[1] for key in mapping] == sorted(expected)
    archived = _rows(runtime.archive)
    if archived_ids:
        assert set(mapping.values()).issubset(set(archived["id"]))
        np.testing.assert_allclose(
            np.asarray(_kept_objectives(runtime, mapping), dtype=np.float64),
            np.asarray([expected[key[1]] for key in mapping], dtype=np.float64),
        )
        return
    recorded = [np.asarray(row, dtype=np.float64) for row in archived["f"]]
    for key in mapping:
        assert any(np.allclose(value, expected[key[1]]) for value in recorded), (
            f"the archive holds no row with the folded values of candidate {key[1]}"
        )


class EmptyRetry(Strategy):
    """Propose one plan, then an empty proposal after the failed attempt."""

    def _propose(
        self, population: Population, archive: Any, progress: Any, limit: int | None
    ) -> Proposal:
        if self.attempts:
            return Proposal(candidates=population.empty_like(capacity=0))
        return super()._propose(population, archive, progress, limit)


def _replanned(
    strategy: Strategy, offspring: Population, second: Any
) -> EvaluationPlan:
    """Return the plain plan, or the second-attempt variant on that attempt."""
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    if strategy.attempts.count(strategy.attempts[-1]) == 2:
        return second(ids)
    return EvaluationPlan.of(ids)


def test_an_empty_close_keeps_a_released_replicate_record_s_rows() -> None:
    evaluator = ScriptedEvaluator()
    node = EmptyRetry(n=2, plan_factory=_replicate_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=331, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        assert _settle(runtime) is StepStatus.FINISHED
        request_ids = {int(record.request_id) for record in evaluator.submitted}
        _assert_kept_rows(runtime, evaluator, request_ids, min(request_ids))
    finally:
        runtime.close()


def test_an_empty_close_keeps_a_released_promotion_record_s_rows() -> None:
    evaluator = ScriptedEvaluator()
    node = EmptyRetry(n=2, plan_factory=_promotion_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=337, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        assert _settle(runtime) is StepStatus.FINISHED
        request_ids = {int(record.request_id) for record in evaluator.submitted}
        _assert_kept_rows(runtime, evaluator, request_ids, min(request_ids))
    finally:
        runtime.close()


def test_a_partial_close_keeps_a_released_replicate_record_s_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node = Strategy(
        n=2,
        completion="partial_allowed",
        plan_factory=lambda strategy, offspring: _replanned(
            strategy, offspring, _replicated
        ),
    )
    node.fail_apply_on[1] = RuntimeError("the node refused")
    node.fail_apply_on[2] = RuntimeError("the node refused")
    node.stop = True
    runtime = _make(node, evaluator, seed=347, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        _fail_step(runtime, node.fail_apply_on[2])
        assert _settle(runtime) is StepStatus.FINISHED
        request_ids = {int(record.request_id) for record in evaluator.submitted[1:3]}
        _assert_kept_rows(
            runtime, evaluator, request_ids, min(request_ids), archived_ids=False
        )
    finally:
        runtime.close()


def test_a_partial_close_keeps_a_released_promotion_record_s_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node = Strategy(
        n=2,
        completion="partial_allowed",
        plan_factory=lambda strategy, offspring: _replanned(
            strategy, offspring, _promotion
        ),
    )
    node.fail_apply_on[1] = RuntimeError("the node refused")
    node.fail_apply_on[2] = RuntimeError("the node refused")
    node.stop = True
    runtime = _make(node, evaluator, seed=349, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        _fail_step(runtime, node.fail_apply_on[2])
        assert _settle(runtime) is StepStatus.FINISHED
        request_ids = {int(record.request_id) for record in evaluator.submitted[1:3]}
        _assert_kept_rows(
            runtime, evaluator, request_ids, min(request_ids), archived_ids=False
        )
    finally:
        runtime.close()


def test_a_replicate_fold_with_a_failed_status_keeps_no_rows() -> None:
    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=_replicate_requests)
    runtime = _make(node, evaluator, seed=353)
    captured: list[tuple[Any, list[Any], Any]] = []
    original = driver_module._replicate_rows

    def capture(entry: Any, arrivals: Any, **options: Any) -> Any:
        folded = original(entry, arrivals, **options)
        if not captured:
            captured.append((entry, list(arrivals), folded))
        return folded

    driver_module._replicate_rows = capture
    try:
        _run(runtime, 1)
    finally:
        driver_module._replicate_rows = original
    entry, arrivals, folded = captured[0]
    assert folded is not None
    ids, f, _, _ = folded
    expected = _mean_values(evaluator, {int(value.request_id) for value in arrivals})
    np.testing.assert_allclose(
        np.asarray(f, dtype=np.float64),
        np.asarray([expected[int(key)] for key in ids], dtype=np.float64),
    )
    again = driver_module._replicate_rows(entry, arrivals)
    np.testing.assert_array_equal(again[1], f)
    completed = driver_module._replicate_rows(
        entry, arrivals, final_status=EvaluationStatus.COMPLETED
    )
    np.testing.assert_array_equal(completed[1], f)
    for status in (EvaluationStatus.FAILED, EvaluationStatus.CANCELLED):
        assert (
            driver_module._replicate_rows(entry, arrivals, final_status=status) is None
        )


def test_a_component_without_the_role_declares_no_columns() -> None:
    class Plain(Component):
        def get_required_attrs(self, problem: Problem) -> list[Any]:
            raise AssertionError("an unregistered method must not be called")

    node = Strategy()
    node.columns = Plain()
    runtime = _make(node)
    try:
        assert "score" not in runtime.archive.schema
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_the_limit_subtracts_the_rows_a_budget_hold_keeps() -> None:
    node = Strategy(n=2)
    runtime = _make(node, seed=313, hard_max_fe=10)
    try:
        runtime.ledger.hold_budget(2)
        assert runtime.step() is StepStatus.ADVANCED
        assert node.calls[0][2] == 8
        assert runtime.step() is StepStatus.ADVANCED
        assert node.calls[1][2] == 6
    finally:
        runtime.close()


def test_a_released_record_ends_when_its_retry_is_refused() -> None:
    evaluator = ScriptedEvaluator()
    error = RuntimeError("the node refused")
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = error
    runtime = _make(
        node, evaluator, seed=317, retry_limit=1, failed_trial_results="budget"
    )
    try:
        _fail_step(runtime, error)
        _run(runtime, 1)
        assert runtime.step_index == 1
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.pending_arrivals() == 0
    finally:
        runtime.close()


def test_a_candidates_only_step_with_no_released_records_issues_nothing() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        return EvaluationPlan()

    node = Strategy(n=2, plan_factory=plan)
    runtime = _make(node, seed=319)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_second_submission_failure_never_publishes_with_an_arrival_unread() -> None:
    class FailsQueued(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def submit(self, request: Any, problem: Any) -> Any:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("the queued request failed")
            return super().submit(request, problem)

    evaluator = FailsQueued()
    evaluator.script[1] = [("partial", 1), ("silent", 0)]
    node = FrozenFirstAttempt(
        n=4, completion="partial_allowed", plan_factory=_two_requests, vary=True
    )
    runtime = _make(node, evaluator, seed=331, max_pending=1)
    try:
        with pytest.raises(Exception):
            runtime.step()
        status = runtime.step()
        for _ in range(8):
            if status is not StepStatus.WAITING:
                break
            assert runtime.ledger.rewind() == [] or runtime.step_index == 0
            status = runtime.step()
        assert runtime.ledger.pending_arrivals() == 0
        if runtime.step_index:
            assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_released_record_that_ends_over_budget_keeps_no_rows() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _two_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3
    evaluator.script[2] = [("silent", 0)] * 6
    node = Strategy(n=4, completion="partial_allowed", plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(
        node,
        evaluator,
        seed=337,
        max_pending=1,
        hard_max_fe=3,
        failed_trial_results="budget",
    )
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        status = runtime.step()
        for _ in range(10):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert runtime.ledger.charged <= 3
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


class ScaledEvaluator(ScriptedEvaluator):
    """Scale every result row by a per-request factor."""

    def __init__(self, factors: dict[int, float] | None = None) -> None:
        super().__init__()
        self.factors = {} if factors is None else dict(factors)

    def _result(
        self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
    ) -> EvaluationResult:
        result = super()._result(request, ids, problem)
        factor = self.factors.get(int(request.request_id), 1.0)
        scaled = np.asarray(result.f, dtype=np.float64) * factor
        return EvaluationResult(
            scaled,
            result.g,
            result.cv,
            candidate_ids=np.array(ids, dtype=np.int64),
        )


def test_a_replicate_plan_is_folded_after_every_replay_round() -> None:
    evaluator = ScaledEvaluator({1: 1.0, 2: 3.0})
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [("silent", 0), ("silent", 0), ("complete", 0)]
    node = Strategy(n=2, plan_factory=_replicate_requests)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=339)
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        _run(runtime, 1)
        assert runtime.step_index == 1
        archived = _rows(runtime.archive)
        assert archived["f"]
        values = [row[0] for row in archived["f"]]
        candidates = [
            float(np.sum(np.asarray(genome) ** 2)) for genome in archived["x"]
        ]
        assert all(
            abs(value - 2.0 * candidate) < 1e-6
            for value, candidate in zip(values, candidates, strict=True)
        )
    finally:
        runtime.close()


def test_a_released_record_that_ends_best_enters_the_pareto_archive() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _two_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScaledEvaluator()
    evaluator.script[1] = [("partial", 1)] + [("silent", 0)] * 3
    evaluator.script[2] = [("silent", 0)] * 6
    node = Strategy(n=4, completion="partial_allowed", plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=343, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        evaluator.factors = {3: 100.0, 4: 100.0}
        status = runtime.step()
        for _ in range(10):
            if status is not StepStatus.WAITING:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        archived = _rows(runtime.archive)
        best = min(row[0] for row in archived["f"])
        pareto = _rows(runtime.pareto_archive)
        assert pareto["f"]
        assert min(row[0] for row in pareto["f"]) == best
        assert best in {row[0] for row in pareto["f"]}
    finally:
        runtime.close()


def test_a_replicate_released_record_is_keyed_by_its_first_request() -> None:
    def plan(strategy: Strategy, offspring: Population) -> EvaluationPlan:
        if len(strategy.attempts) == 1:
            return _replicate_requests(strategy, offspring)
        return EvaluationPlan.of(offspring.get_array("id"))

    evaluator = ScriptedEvaluator()
    node = Strategy(n=2, plan_factory=plan, vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=347, failed_trial_results="budget")
    try:
        _fail_step(runtime, node.fail_apply_on[1])
        _run(runtime, 1)
        mapping = runtime.orphan_ids(0)
        first = int(evaluator.submitted[0].request_id)
        assert mapping
        assert {key[0] for key in mapping} == {first}
    finally:
        runtime.close()


def test_a_closed_run_reports_closing_before_its_fatal_state() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.malformed = True
    evaluator.default_script = [("missing", 0)]
    runtime = _make(evaluator=evaluator)
    try:
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal
        runtime.close()
        assert runtime.closed
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
    finally:
        runtime.close()


def _constant_problem() -> Problem:
    """Return a single-objective problem whose value never changes."""
    return Problem(
        func=lambda x: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _fields(observation: Any) -> dict[str, Any]:
    """Return every observation field in a comparable form."""

    def rows(collection: Any) -> dict[str, Any]:
        size = len(collection)
        return {
            name: np.asarray(collection.get_array(name)[:size]).tolist()
            for name in ("id", "x", "f", "cv")
        }

    return {
        "step": observation.step,
        "gen": observation.gen,
        "fe": observation.fe,
        "decision_count": observation.decision_count,
        "population": rows(observation.population),
        "archive": rows(observation.archive),
        "pareto_archive": rows(observation.pareto_archive),
        "direction": np.asarray(observation.direction).tolist(),
        "n_obj": observation.n_obj,
        "entropy": observation.entropy,
        "seed": observation.seed,
        "resumed": observation.resumed,
        "finish_reason": observation.finish_reason,
    }


def _assert_frozen(array: Any) -> None:
    """Assert that an array and every reachable base refuse to become writable."""
    current: Any = array
    for _ in range(10):
        if current is None:
            return
        if isinstance(current, np.ndarray):
            with pytest.raises(ValueError):
                current.setflags(write=True)
        current = getattr(current, "base", None)
    raise AssertionError("the base chain of a frozen array is unexpectedly long")


def _capped(limit: int) -> Any:
    """Return a condition that raises after ``limit`` evaluations of itself."""
    calls: list[int] = []

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        if len(calls) > limit:
            raise RuntimeError("the run exceeded its step cap")
        return False

    return condition


class CappedEvaluator(ScriptedEvaluator):
    """Raise after a fixed number of submissions so a runaway run stops."""

    def __init__(self, limit: int = 8) -> None:
        super().__init__()
        self.limit = limit
        self.submissions = 0

    def submit(self, request, problem):
        self.submissions += 1
        if self.submissions > self.limit:
            raise RuntimeError("the run exceeded its evaluation cap")
        return super().submit(request, problem)


def _collect(runtime: _Runtime, cap: int = 100) -> tuple[list[Any], Any]:
    """Drain `iterate` and return the observations it yielded and its result."""
    iterator = runtime.iterate()
    yielded: list[Any] = []
    for _ in range(cap):
        try:
            yielded.append(next(iterator))
        except StopIteration as stop:
            return yielded, stop.value
    raise AssertionError("iterate did not finish within the cap")


def test_the_observation_reports_every_field_of_its_publication() -> None:
    runtime = _make(Strategy(), seed=7)
    try:
        iterator = runtime.iterate()
        first = next(iterator)
        second = next(iterator)
        assert first.step == 0
        assert first.gen == 0
        assert first.fe == 4
        assert first.decision_count == 0
        assert not isinstance(first.problem, type(runtime.problem))
        assert first.problem.dim == runtime.problem.dim
        assert first.problem.n_obj == first.n_obj == 1
        assert np.asarray(first.problem.direction).tolist() == [-1.0]
        assert first.n_obj == 1
        assert np.asarray(first.direction).tolist() == [-1.0]
        assert first.seed == 7
        assert first.entropy == runtime.streams.entropy
        assert first.data is runtime.data
        assert first.resumed is False
        assert first.finish_reason is None
        assert len(first.population) == 4
        assert len(first.archive) == 4
        assert len(first.pareto_archive) == len(runtime.pareto_archive)
        assert second.step == 1
        assert second.gen == 1
        assert second.fe == 8
        assert second.decision_count == 1
    finally:
        runtime.close()


def test_the_observation_keeps_the_values_of_its_own_step() -> None:
    runtime = _make(Strategy(), seed=3)
    try:
        iterator = runtime.iterate()
        first = next(iterator)
        snapshot = _fields(first)
        published = first.population
        for _ in range(3):
            next(iterator)
        assert _fields(first) == snapshot
        assert first.population is published
        assert len(runtime.population) > len(published)
    finally:
        runtime.close()


_REMOVED_COLLECTION_MEMBERS = (
    "add",
    "update_array",
    "add_columns",
    "drop_columns",
    "delete",
    "attrs",
    "constraints",
    "dominator",
    "empty_like",
    "genomes",
    "get_cache",
    "schema",
    "space",
)


def test_the_observation_refuses_writes() -> None:
    supplied_seed = np.array([42, 51])
    runtime = _make(Strategy(), seed=supplied_seed)
    try:
        observation = next(runtime.iterate())
        assert observation.data is runtime.data
        runtime.data["note"] = 1
        assert observation.data["note"] == 1
        with pytest.raises(AttributeError):
            observation.step = 3
        for collection in (
            observation.population,
            observation.archive,
            observation.pareto_archive,
        ):
            for name in _REMOVED_COLLECTION_MEMBERS:
                with pytest.raises(AttributeError):
                    getattr(collection, name)
            with pytest.raises(TypeError):
                list(collection)
            with pytest.raises(TypeError):
                collection[0]
            assert isinstance(collection, collections.abc.Sized)
            backing = getattr(collection, "_ReadOnlyCollection__collection")
            assert backing is not None
            for name in ("get_array", "get", "extract"):
                method = getattr(collection, name)
                assert method.__self__ is collection
                assert getattr(method, "__closure__", None) is None
            _assert_frozen(collection.get("f"))
            _assert_frozen(collection.get_array("x"))
            with pytest.raises(TypeError):
                collection.columns["f"] = np.zeros(1, dtype=float)
            values = collection.get_array("f")
            _assert_frozen(values)
            with pytest.raises(ValueError):
                values[0] = 0.0
            for column in collection.columns.values():
                _assert_frozen(column)
            _assert_frozen(collection.candidate_ids)
            copy = collection.extract([0])
            assert len(copy) == 1
            copy.add_columns([PopulationAttribute("visible", np.float64)])
            assert "visible" not in runtime.archive.schema
        _assert_frozen(observation.direction)
        with pytest.raises(ValueError):
            observation.direction[0] = 1.0
        observation.direction.shape = ()
        assert np.asarray(observation.direction).shape == (1,)
        assert observation.problem.direction.shape == (1,)
        assert runtime.problem.direction.tolist() == [-1.0]
        with pytest.raises(AttributeError):
            observation.problem.n_obj = 9
        assert observation.problem.n_obj == observation.n_obj == 1
        probe = np.array([-100.0, 100.0])
        assert np.array_equal(
            observation.problem.repair(probe), runtime.problem.repair(probe)
        )
        _assert_frozen(observation.seed)
        observation.seed.shape = (1, 2)
        assert observation.seed.tolist() == [42, 51]
        observation.problem.direction.shape = ()
        assert observation.problem.direction.shape == (1,)
        assert np.asarray(observation.problem.direction).tolist() == [-1.0]
        _assert_frozen(observation.pareto_archive.direction)
        with pytest.raises(AttributeError):
            del observation.step
        with pytest.raises(AttributeError):
            del observation._step
        supplied_seed[0] = 0
        assert observation.seed.tolist() == [42, 51]
        assert runtime.problem.n_obj == 1
    finally:
        runtime.close()
    runtime = _make(Strategy(), seed=[1, 2])
    try:
        observation = runtime.observation
        assert observation.seed == (1, 2)
        with pytest.raises(AttributeError):
            observation.seed.append(3)
    finally:
        runtime.close()
    runtime = _make(Strategy(), seed=np.array([4, 5], dtype=object))
    try:
        assert runtime.observation.seed == (4, 5)
    finally:
        runtime.close()


def test_closing_the_gate_settles_a_record_the_evaluator_will_not_cancel() -> None:
    evaluator = RefusingEvaluator()
    evaluator.script[2] = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    error = RuntimeError("the partial delivery failed")
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, failed_trial_results="reproducible")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        ticket = runtime.plans[0].ticket
        assert ticket is not None and not ticket.complete
        runtime._stop_predicate_held = True
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "termination"
        assert runtime.observation.step == 0
        assert runtime.ledger.outstanding() == 0
        assert ticket.complete
        assert runtime.ledger.pending_arrivals(ticket) == 0
        assert runtime.step() is StepStatus.FINISHED
    finally:
        runtime.close()


def test_object_columns_are_returned_as_read_only_copies() -> None:
    class ObjectFields(ColumnSource):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            return [
                PopulationAttribute("opaque", object, default="plain"),
                PopulationAttribute(
                    "record",
                    np.dtype([("opaque", object)]),
                    default=("plain",),
                ),
            ]

    node = Strategy(n=2)
    node.columns = ObjectFields()
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.observation
        for name in ("opaque", "record"):
            values = observation.population.get_array(name)
            assert not values.flags.writeable
            assert values.dtype == runtime.population.schema[name].dtype
            assert values.base is None
        opaque = observation.population.get_array("opaque")
        opaque.setflags(write=True)
        opaque[0] = "changed"
        assert runtime.population.get_array("opaque")[0] == "plain"
    finally:
        runtime.close()


def test_the_same_seed_publishes_the_same_observations() -> None:
    runs: list[list[dict[str, Any]]] = []
    before = _global_states()
    for _ in range(2):
        runtime = _make(Strategy(), seed=41, termination=max_steps(10))
        try:
            yielded, final = _collect(runtime)
            runs.append([_fields(item) for item in (*yielded, final)])
            runs[-1].append(_facts(yielded[0]))
            runs[-1].append(_facts(final))
        finally:
            runtime.close()
    assert [item["step"] for item in runs[0][:-2]] == [*range(11), 10]
    assert runs[0] == runs[1]
    assert before == _global_states()


def test_an_unseeded_run_reports_the_entropy_that_reproduces_it() -> None:
    first = _make(Strategy(), seed=None, termination=max_steps(3))
    try:
        yielded, final = _collect(first)
        entropy = first.streams.entropy
        assert isinstance(entropy, int)
        published = [_fields(item) for item in yielded]
        last = _fields(final)
    finally:
        first.close()
    second = _make(Strategy(), seed=entropy, termination=max_steps(3))
    try:
        repeated, repeated_final = _collect(second)
    finally:
        second.close()
    assert second.observation.entropy == entropy

    def without_seed(fields: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in fields.items() if key != "seed"}

    assert [without_seed(item) for item in published] == [
        without_seed(_fields(item)) for item in repeated
    ]
    assert without_seed(last) == without_seed(_fields(repeated_final))


# --------------------------------------------------- stopping and iterating


def test_a_stop_condition_that_holds_finishes_before_the_next_trial() -> None:
    node = Strategy()
    runtime = _make(node, termination=max_steps(1))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime._proposals_allowed()
        assert runtime.step() is StepStatus.ADVANCED
        calls = list(node.calls)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "termination"
        assert runtime.observation.finish_reason == "termination"
        assert runtime.step_index == 2
        assert node.calls == calls
        assert not runtime._proposals_allowed()
        assert not runtime.plans
        assert runtime.open_step is None
        assert runtime.step() is StepStatus.FINISHED
    finally:
        runtime.close()


def test_the_stop_condition_is_not_consulted_before_the_initial_step() -> None:
    calls: list[int] = []

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        raise AssertionError("consulted before the initial step")

    runtime = _make(termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == []
        with pytest.raises(AssertionError, match="initial step"):
            runtime.step()
        assert runtime.open_step is None
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_raising_stop_condition_leaves_the_run_idle() -> None:
    calls: list[int] = []
    error = RuntimeError("the condition broke")

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        if len(calls) == 1:
            raise error
        return False

    runtime = _make(termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.open_step is None
        assert runtime.step_index == 1
        assert not runtime.plans
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_the_stop_condition_is_not_consulted_while_a_trial_is_open() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("silent", 0), ("complete", 0)]
    calls: list[int] = []

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        return False

    runtime = _make(Strategy(n=2), evaluator, termination=condition)
    try:
        assert runtime.step() is StepStatus.WAITING
        assert calls == []
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == []
        assert runtime.step() is StepStatus.WAITING
        assert calls == [0]
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == [0]
        assert runtime.step() is StepStatus.WAITING
        assert calls == [0, 1]
    finally:
        runtime.close()


def test_a_stop_request_reports_its_reason_on_the_observation() -> None:
    node = Strategy()
    node.stop = True
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "enough"
        assert runtime.observation.finish_reason == "enough"
        assert runtime.observation.step == 0
    finally:
        runtime.close()


def test_a_stop_request_without_a_reason_reports_stop_request() -> None:
    node = Strategy()
    node.stop = True
    node.stop_reason = ""
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "stop_request"
        assert runtime.observation.finish_reason == "stop_request"
    finally:
        runtime.close()


def test_a_stop_request_from_a_partial_delivery_reports_stop_request() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.stop = True
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "enough"
        assert runtime.observation.finish_reason == "enough"
        assert node.applied[0]["final"] is False
    finally:
        runtime.close()


def test_an_empty_proposal_reports_empty_proposal() -> None:
    node = Strategy(n=0, plan_factory=lambda strategy, offspring: EvaluationPlan())
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "empty_proposal"
        assert runtime.observation.finish_reason == "empty_proposal"
    finally:
        runtime.close()


def test_a_spent_budget_reports_hard_max_fe() -> None:
    runtime = _make(hard_max_fe=4)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "hard_max_fe"
        assert runtime.observation.finish_reason == "hard_max_fe"
        assert runtime.observation.step == 0
    finally:
        runtime.close()


def test_a_run_without_budget_publishes_nothing_and_still_reports_an_observation() -> (
    None
):
    runtime = _make(hard_max_fe=0, evaluator=CappedEvaluator(3), termination=_capped(3))
    try:
        final = runtime.run()
        assert runtime.finished
        assert final.step == 0
        assert final.fe == 0
        assert final.finish_reason == "hard_max_fe"
    finally:
        runtime.close()


def test_iterate_yields_only_publications_and_returns_the_last_observation() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("silent", 0), ("complete", 0)]
    runtime = _make(Strategy(n=2), evaluator, termination=max_steps(1))
    try:
        yielded, final = _collect(runtime)
        assert [item.step for item in yielded] == [0, 1]
        assert final is runtime.observation
        assert final is not yielded[-1]
        assert final.finish_reason == "termination"
        assert yielded[-1].finish_reason is None
    finally:
        runtime.close()


def test_iterate_propagates_a_failure_and_a_new_iteration_continues() -> None:
    node = Strategy(n=2)
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    runtime = _make(node, termination=max_steps(2))
    try:
        broken = runtime.iterate()
        with pytest.raises(RuntimeError) as raised:
            next(broken)
        assert raised.value is error
        with pytest.raises(StopIteration):
            next(broken)
        assert runtime.open_step is None
        assert runtime.step_index == 0
        yielded, final = _collect(runtime)
        assert [item.step for item in yielded] == [0, 1, 2]
        assert final.finish_reason == "termination"
    finally:
        runtime.close()


def test_run_returns_the_last_observation() -> None:
    runtime = _make(
        Strategy(n=2),
        CappedEvaluator(6),
        termination=_capped(5) | max_steps(2),
    )
    try:
        final = runtime.run()
        assert runtime.finished
        assert final is runtime.observation
        assert final.step == 2
        assert final.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_termination_condition_that_cannot_be_called_is_refused() -> None:
    with pytest.raises(ValidationError, match="termination"):
        _make(termination=42)


# -------------------------------------------------------------- generations


def test_a_proposal_counts_the_generations_it_reports() -> None:
    node = Strategy(n=2, generations=3)
    runtime = _make(node)
    try:
        iterator = runtime.iterate()
        assert [next(iterator).gen for _ in range(3)] == [0, 3, 6]
        assert runtime.gen == 6
    finally:
        runtime.close()


def test_a_candidates_only_step_counts_its_generations() -> None:
    node = Strategy(n=2, generations=2)
    node.plan_factory = lambda strategy, offspring: EvaluationPlan()
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.gen == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.gen == 2
        assert runtime.observation.decision_count == 0
    finally:
        runtime.close()


def test_a_retried_step_counts_its_generations_once() -> None:
    error = RuntimeError("the node refused")
    node = Strategy(n=2, generations=2)
    node.fail_apply_on[2] = error
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        _fail_step(runtime, error)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.step == 1
        assert runtime.observation.gen == 2
    finally:
        runtime.close()


def test_the_progress_of_a_step_carries_the_generation_count() -> None:
    node = Strategy(n=2, generations=2)
    runtime = _make(node)
    try:
        _run(runtime, 3)
        assert [(progress.step, progress.gen) for _, progress, _ in node.calls] == [
            (0, 0),
            (1, 0),
            (2, 2),
        ]
    finally:
        runtime.close()


def test_a_proposal_refuses_generation_counts_that_are_not_a_count() -> None:
    for value in (-1, 1.5, True, "2"):
        with pytest.raises(ValidationError, match="generations"):
            Proposal(candidates=None, generations=value)  # type: ignore[arg-type]


def test_progress_requires_the_generation_count() -> None:
    with pytest.raises(TypeError):
        Progress(step=0, fe=0, decision_count=0)  # type: ignore[call-arg]


# --------------------------------------------------------------- user data


def test_user_data_is_written_at_once_and_survives_a_rollback() -> None:
    error = RuntimeError("the handler refused")
    runtime = _make(Strategy(n=2))
    fired: list[bool] = []

    def handler(event: Any) -> None:
        if event.phase == "after" and not fired:
            fired.append(True)
            runtime.data["written"] = 1
            raise error

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.data == {"written": 1}
        assert runtime.observation.data is runtime.data
        assert runtime.observation.data["written"] == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.data == {"written": 1}
    finally:
        runtime.close()


def test_user_data_is_not_an_argument_of_a_role() -> None:
    runtime = _make(Strategy(n=2))
    seen: list[dict[str, Any]] = []

    def handler(event: Any) -> None:
        if event.phase == "before":
            seen.append(dict(event.inputs))

    runtime.hooks.subscribe(handler, role="optimization")
    runtime.data["marker"] = object()
    try:
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()
    assert seen
    for inputs in seen:
        assert "data" not in inputs
        assert all(value is not runtime.data for value in inputs.values())


# ------------------------------------------------------------ waiting state


def test_waiting_on_names_the_open_plan_and_reports_none_when_idle() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("silent", 0)]
    runtime = _make(Strategy(n=2), evaluator)
    try:
        assert runtime.waiting_on is None
        assert runtime.step() is StepStatus.WAITING
        assert runtime.open_step == 0
        assert runtime.waiting_on == "evaluations"
    finally:
        runtime.close()


def test_waiting_on_names_the_released_records_of_a_budget_step() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), *[("silent", 0)] * 6, ("complete", 0)]
    evaluator.script[2] = [("complete", 0)]
    node = Strategy(n=4, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = _make(node, evaluator, seed=73, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.waiting_on is None
        assert runtime.step() is StepStatus.WAITING
        assert runtime.open_step == 0
        assert runtime.waiting_on == "orphans"
        evaluator.script[1] = [("complete", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.waiting_on is None
        assert runtime.orphan_ids(0)
    finally:
        runtime.close()


# ---------------------------------------------------- termination conditions


def test_max_fe_stops_at_the_charged_row_count() -> None:
    runtime = _make(Strategy(), termination=max_fe(4))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 1
        assert runtime.observation.fe == 4
        assert runtime.observation.finish_reason == "termination"
    finally:
        runtime.close()


def test_max_fe_counts_charged_rows_of_a_failed_evaluation() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    runtime = _make(Strategy(), evaluator, termination=max_fe(4))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 4
        assert len(runtime.archive) == 0
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.observation.fe == 4
    finally:
        runtime.close()


def test_max_gen_stops_at_the_reported_generations() -> None:
    runtime = _make(Strategy(n=2), termination=max_gen(2))
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.observation.step == 2
        assert runtime.observation.gen == 2
        assert runtime.step_index == 3
    finally:
        runtime.close()


def test_max_steps_stops_after_the_same_number_of_published_steps() -> None:
    runtime = _make(Strategy(n=2), termination=max_steps(2))
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 3
        assert runtime.observation.step == 2
    finally:
        runtime.close()


def test_f_target_stops_when_the_best_value_reaches_the_target() -> None:
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=f_target(0.5),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 1
        assert runtime.observation.finish_reason == "termination"
    finally:
        runtime.close()


def test_stalled_stops_after_the_window_without_improvement() -> None:
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=stalled(2),
    )
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 3
        assert runtime.observation.gen == 2
    finally:
        runtime.close()


def test_stalled_repeats_its_answer_at_one_generation() -> None:
    condition = stalled(1)
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.observation
        assert [condition(observation) for _ in range(3)] == [False, False, False]
        assert runtime.step() is StepStatus.ADVANCED
        later = runtime.observation
        assert [condition(later) for _ in range(3)] == [True, True, True]
    finally:
        runtime.close()


def test_stalled_with_a_zero_window_changes_its_answer_at_one_generation() -> None:
    condition = stalled(0)
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.observation
        assert [condition(observation) for _ in range(2)] == [False, True]
    finally:
        runtime.close()


def test_composed_termination_conditions_stop_the_run() -> None:
    runtime = _make(Strategy(n=2), termination=max_steps(1) | max_fe(100))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 2
    finally:
        runtime.close()
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=max_steps(2) & f_target(0.5),
    )
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 3
    finally:
        runtime.close()
    runtime = _make(Strategy(n=2), termination=~max_steps(3))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_termination_object_and_its_combinations_stop_the_run() -> None:
    runtime = _make(
        Strategy(n=2), termination=Termination.any_of(max_steps(1), max_fe(100))
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 2
    finally:
        runtime.close()
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=Termination.all_of(max_steps(2), f_target(0.5)),
    )
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 3
    finally:
        runtime.close()
    runtime = _make(Strategy(n=2), termination=Termination.not_(max_steps(3)))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_plain_callable_stops_the_run() -> None:
    runtime = _make(
        Strategy(n=2), termination=lambda observation: observation.step >= 1
    )
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 2
        assert runtime.observation.step == 1
        assert runtime.observation.finish_reason == "termination"
    finally:
        runtime.close()


class ArrayHolder(Drawer):
    """Draw candidates and let a trial change the arrays a component holds."""

    def __init__(self) -> None:
        self.first = np.zeros(3)
        self.second = np.ones(2)
        self.mode = "replace"

    def fill(self, candidates: Population) -> None:
        if self.mode == "replace":
            self.first = self.first + 1.0
            self.second = self.second - 1.0
        super().fill(candidates)


# ------------------------------------ the stop decision per publication


def test_the_stop_condition_is_decided_once_per_observation() -> None:
    calls: list[int] = []

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        return False

    error = RuntimeError("the node refused")
    node = Strategy(n=2)
    node.fail_apply_on[2] = error
    runtime = _make(node, termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        _fail_step(runtime, error)
        assert calls == [0]
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == [0]
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == [0, 1]
    finally:
        runtime.close()


def test_a_zero_window_condition_is_decided_once_per_observation() -> None:
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=stalled(0),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.step == 1
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.observation.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_retried_step_publishes_what_an_uninterrupted_run_publishes() -> None:
    def run(with_retry: bool) -> list[dict[str, Any]]:
        node = Strategy(n=2)
        runtime = _Runtime(
            node,
            _constant_problem(),
            ScriptedEvaluator(),
            seed=11,
            termination=stalled(0),
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            if with_retry:
                node.fail_apply_on[2] = RuntimeError("the node refused")
                with pytest.raises(RuntimeError, match="refused"):
                    runtime.step()
                assert runtime.observation.step == 0
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.observation.step == 1
            return [_fields(runtime.observation)]
        finally:
            runtime.close()

    assert run(True) == run(False)


def test_a_holding_condition_wins_over_a_spent_budget() -> None:
    runtime = _make(Strategy(n=2), hard_max_fe=2, termination=max_steps(0))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "termination"
        assert runtime.observation.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_stop_iteration_from_a_condition_becomes_a_runtime_error() -> None:
    error = StopIteration("the condition stopped")

    def condition(observation: Any) -> bool:
        raise error

    runtime = _make(termination=condition)
    try:
        iterator = runtime.iterate()
        assert next(iterator).step == 0
        with pytest.raises(RuntimeError) as raised:
            next(iterator)
        assert raised.value.__cause__ is error
        assert runtime.open_step is None
    finally:
        runtime.close()


def test_a_stop_iteration_from_a_role_fails_run() -> None:
    class Stopping(Strategy):
        def apply_results(self, results, population, archive, *, progress):
            raise StopIteration("the node stopped")

    runtime = _make(Stopping(n=2), CappedEvaluator(3), termination=_capped(3))
    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.run()
        assert isinstance(raised.value.__cause__, StopIteration)
    finally:
        runtime.close()


def test_a_truth_conversion_failure_propagates_from_an_idle_runtime() -> None:
    error = RuntimeError("the truth conversion failed")

    class Outcome:
        def __bool__(self) -> bool:
            raise error

    runtime = _make(termination=lambda observation: Outcome())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
    finally:
        runtime.close()


def test_closing_from_the_stop_condition_closes_before_any_proposal() -> None:
    for answer in (True, False, "raise"):
        node = Strategy(n=2)
        box: dict[str, Any] = {}

        def condition(observation: Any, answer: Any = answer) -> bool:
            box["runtime"].close()
            if answer == "raise":
                raise RuntimeError("the condition raised after closing")
            return bool(answer)

        runtime = _make(node, termination=condition)
        box["runtime"] = runtime
        try:
            assert runtime.step() is StepStatus.ADVANCED
            calls = len(node.calls)
            with pytest.raises(ConfigurationError) as raised:
                runtime.step()
            assert raised.value.code == "runtime_closed"
            if answer == "raise":
                assert isinstance(raised.value.__cause__, RuntimeError)
            assert len(node.calls) == calls
            assert runtime.closed
        finally:
            runtime.close()


def test_closing_the_gate_at_idle_releases_the_failed_attempt() -> None:
    for mode in ("reproducible", "budget"):
        evaluator = ScriptedEvaluator()
        evaluator.script[2] = [("partial", 1), ("silent", 0), ("complete", 0)]
        node = Strategy(n=2, completion="partial_allowed")
        error = RuntimeError("the partial delivery failed")
        node.fail_apply_on[2] = error
        runtime = _make(node, evaluator, failed_trial_results=mode)
        try:
            assert runtime.step() is StepStatus.ADVANCED
            with pytest.raises(RuntimeError) as raised:
                runtime.step()
            assert raised.value is error
            ticket = runtime.plans[0].ticket
            assert ticket is not None and not ticket.complete
            requests = list(ticket.request_ids)
            ledger = runtime.ledger
            before = [arrival.serial for arrival in ledger.rewind()]
            runtime._stop_predicate_held = True
            assert runtime.step() is StepStatus.FINISHED
            assert runtime.finish_reason == "termination"
            assert runtime.observation.step == 0
            assert ledger.charged == 4
            assert runtime.observation.fe == 2
            assert ledger.outstanding() == 0
            assert ledger.pending_arrivals(ticket) == 0
            assert ticket.closed
            assert evaluator.cancelled == requests
            delivered = [arrival.serial for arrival in ledger.rewind()]
            assert delivered[: len(before)] == before
            assert len(delivered) == len(before) + 1
            assert runtime.step() is StepStatus.FINISHED
            assert [arrival.serial for arrival in ledger.rewind()] == delivered
        finally:
            runtime.close()


# -------------------------------- the published collections and facts


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id")[: len(collection)]).tolist()


class DropsFirstRow(Strategy):
    """Keep every row in the archive but drop the first from the population."""

    def apply_results(self, results, population, archive, *, progress):
        evaluated = np.asarray(results.evaluated, dtype=bool) & np.asarray(
            results.arrived, dtype=bool
        )
        rows = np.flatnonzero(evaluated)[1:]
        _keep(population, results.candidates, rows)
        return StopRequest(reason=self.stop_reason) if self.stop else None


def test_the_observation_reports_the_three_published_collections_separately() -> None:
    runtime = _make(DropsFirstRow(n=3))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.observation
        assert _ids(observation.population) == _ids(runtime.population)
        assert _ids(observation.archive) == _ids(runtime.archive)
        assert _ids(observation.pareto_archive) == _ids(runtime.pareto_archive)
        assert _ids(observation.population) != _ids(observation.archive)
    finally:
        runtime.close()


class DefaultGenerations(Strategy):
    """Build a proposal without a generation count."""

    def _propose(self, population, archive, progress, limit):
        proposal = super()._propose(population, archive, progress, limit)
        return Proposal(candidates=proposal.candidates, plan=proposal.plan)


def test_a_proposal_without_a_generation_count_adds_one() -> None:
    assert Proposal(candidates=None).generations == 1
    runtime = _make(DefaultGenerations(n=2))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.gen == 1
    finally:
        runtime.close()


def test_a_proposal_with_no_generations_adds_nothing() -> None:
    assert Proposal(candidates=None, generations=0).generations == 0
    runtime = _make(Strategy(n=2, generations=0))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.observation.step == 1
        assert runtime.observation.gen == 0
    finally:
        runtime.close()


def test_two_live_runtimes_keep_their_user_data_apart() -> None:
    first = _make(Strategy(n=2))
    second = _make(Strategy(n=2))
    try:
        assert first.data == {}
        assert second.data == {}
        first.data["owner"] = "first"
        assert second.data == {}
        assert second.observation.data == {}
        assert first.observation.data == {"owner": "first"}
    finally:
        first.close()
        second.close()


def test_the_stop_condition_sees_the_state_after_the_commit_point() -> None:
    seen: list[int] = []
    node = Strategy()
    node.other = Recorder()
    node.write_target = True

    def condition(observation: Any) -> bool:
        seen.append(node.target.value)
        return observation.step >= 1

    runtime = _make(node, termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert node.target.value == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert node.target.value == 2
        assert runtime.step() is StepStatus.FINISHED
        assert seen == [2, 2]
    finally:
        runtime.close()


def test_an_and_condition_needs_both_operands() -> None:
    runtime = _Runtime(
        Strategy(n=2),
        _constant_problem(),
        ScriptedEvaluator(),
        seed=11,
        termination=(max_steps(1) & f_target(-1000.0)) | max_steps(3),
    )
    try:
        ended = _run(runtime, 10)
        assert ended[-1] is StepStatus.FINISHED
        assert runtime.step_index == 4
        assert runtime.observation.step == 3
    finally:
        runtime.close()


def test_two_unseeded_runs_draw_different_entropy() -> None:
    first = _make(Strategy(n=2), seed=None)
    second = _make(Strategy(n=2), seed=None)
    try:
        assert first.streams.entropy != second.streams.entropy
        assert first.observation.entropy != second.observation.entropy
    finally:
        first.close()
        second.close()


def _global_states() -> tuple[Any, Any]:
    state = np.random.get_state()  # noqa: NPY002
    return random.getstate(), (state[0], state[1].tolist(), *state[2:])


def _facts(observation: Any) -> dict[str, Any]:
    return {
        "n_obj": observation.n_obj,
        "direction": np.asarray(observation.direction).tolist(),
        "problem": (
            observation.problem.dim,
            observation.problem.n_obj,
            np.asarray(observation.problem.direction).tolist(),
        ),
    }


def test_a_failed_trial_repeats_the_values_of_an_uninterrupted_run() -> None:
    def run(with_retry: bool) -> list[dict[str, Any]]:
        node = Strategy(n=3, generations=3, children=2)
        node.generator = ArrayHolder()
        error = RuntimeError("the node refused")
        if with_retry:
            node.fail_apply_on[2] = error
        runtime = _make(node, termination=max_steps(2), seed=851)
        try:
            iterator = runtime.iterate()
            first = next(iterator)
            if with_retry:
                with pytest.raises(RuntimeError) as raised:
                    next(iterator)
                assert raised.value is error
                assert runtime.observation is first
                assert runtime.open_step is None
                assert runtime.gen == 0
            yielded, final = _collect(runtime)
            return [_fields(item) for item in (*yielded, final)]
        finally:
            runtime.close()

    baseline = run(False)
    assert run(True) == baseline


# -------------------------------------------- close, reentry, and retries


def test_a_raising_stop_condition_keeps_the_data_it_wrote() -> None:
    error = RuntimeError("the condition failed")

    def condition(observation: Any) -> bool:
        observation.data["written"] = True
        raise error

    runtime = _make(termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.data == {"written": True}
        assert runtime.open_step is None
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_step_reentered_from_the_stop_condition_is_refused() -> None:
    box: dict[str, Any] = {}
    seen: list[int] = []

    def condition(observation: Any) -> bool:
        seen.append(observation.step)
        with pytest.raises(ConfigurationError) as raised:
            box["runtime"].step()
        assert raised.value.code == "runtime_reentered"
        assert box["runtime"].ledger.outstanding() == 0
        return False

    runtime = _make(termination=condition)
    box["runtime"] = runtime
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == [0]
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == [0, 1]
        assert runtime.step_index == 3
    finally:
        runtime.close()


def test_a_step_reentered_from_the_truth_conversion_is_refused() -> None:
    box: dict[str, Any] = {}

    class Outcome:
        def __bool__(self) -> bool:
            with pytest.raises(ConfigurationError) as raised:
                box["runtime"].step()
            assert raised.value.code == "runtime_reentered"
            return False

    runtime = _make(termination=lambda observation: Outcome())
    box["runtime"] = runtime
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_a_failing_observation_build_leaves_the_attempt_adoptable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), *[("silent", 0)] * 10, ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", alternate=True)
    first_failure = RuntimeError("the first partial delivery failed")
    build_failure = RuntimeError("the observation build failed")
    node.fail_apply_on[1] = first_failure
    runtime = _make(node, evaluator)
    real = driver_module.OptimizationState

    def failing_build(**kwargs: Any) -> Any:
        raise build_failure

    try:
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is first_failure
        first_ticket = runtime.plans[0].ticket
        assert first_ticket is not None and not first_ticket.complete
        monkeypatch.setattr(driver_module, "OptimizationState", failing_build)
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is build_failure
        assert runtime.step_index == 0
        assert runtime.open_step is None
        assert 0 not in runtime.ledger._published_steps
        assert first_ticket.state is not _TicketState.CANCELLED
        assert evaluator.cancelled == []
        assert len(runtime.archive) == 0
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        evaluator.script[1] = [("complete", 0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step_index == 1
        assert node.applied[-1]["evaluated"] == [True, True]
    finally:
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        runtime.close()


class UnprintableError(Exception):
    """A failure whose message cannot be formatted."""

    def __str__(self) -> str:
        raise OSError("the failure cannot be formatted")


class WritesOwnAttribute(Strategy):
    """Journal one property write of its own attribute per proposal."""

    def __init__(self) -> None:
        super().__init__(n=2)
        self._own = 0
        self.refuse = False

    @property
    def own(self) -> int:
        return self._own

    @own.setter
    def own(self, value: int) -> None:
        if self.refuse:
            raise UnprintableError()
        self._own = int(value)

    def _propose(self, population, archive, progress, limit):
        self.own = progress.step
        return super()._propose(population, archive, progress, limit)


def test_a_close_cleanup_with_a_failing_setter_still_releases_the_run() -> None:
    node = WritesOwnAttribute()
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [("silent", 0)]
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        assert runtime._journal is not None and runtime._journal._entries
        object.__setattr__(node, "refuse", True)
        with pytest.raises(TrialRollbackError) as raised:
            runtime.close()
        assert isinstance(raised.value.__cause__, UnprintableError)
        assert runtime.closed
        second = _make(node)
        second.close()
    finally:
        runtime.close()


# ------------------------------------------ settling, closing paths, and caps


def test_a_close_during_observation_work_is_honoured_before_publishing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver_module.OptimizationState
    calls: list[int] = []
    box: dict[str, Any] = {}

    def closing(**kwargs: Any) -> Any:
        calls.append(kwargs["step"])
        if len(calls) > 1:
            box["runtime"].close()
        return real(**kwargs)

    monkeypatch.setattr(driver_module, "OptimizationState", closing)
    runtime = _make(Strategy(n=2))
    box["runtime"] = runtime
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 0
        assert len(runtime.archive) == 0
        assert 0 not in runtime.ledger._published_steps
        second = _make(runtime.root)
        second.close()
    finally:
        runtime.close()


def _settling_runtime(
    mode: str,
    evaluator: ScriptedEvaluator,
    script: list[tuple[str, int]],
) -> tuple[_Runtime, RuntimeError]:
    evaluator.script[2] = script
    node = Strategy(n=2, completion="partial_allowed")
    error = RuntimeError("the partial delivery failed")
    node.fail_apply_on[2] = error
    runtime = _make(node, evaluator, failed_trial_results=mode)
    return runtime, error


def test_settling_waits_for_the_terminal_arrival_one_poll_per_call() -> None:
    for mode in ("reproducible", "budget"):
        evaluator = RefusingEvaluator()
        runtime, error = _settling_runtime(
            mode,
            evaluator,
            [("partial", 1), *[("silent", 0)] * 30, ("complete", 0)],
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            with pytest.raises(RuntimeError) as raised:
                runtime.step()
            assert raised.value is error
            runtime._stop_predicate_held = True
            statuses: list[StepStatus] = []
            for _ in range(40):
                statuses.append(runtime.step())
                if statuses[-1] is StepStatus.FINISHED:
                    break
            assert statuses[0] is StepStatus.WAITING
            assert all(status is StepStatus.WAITING for status in statuses[:-1])
            assert statuses[-1] is StepStatus.FINISHED
            assert runtime.finish_reason == "termination"
            assert runtime.observation.step == 0
            assert runtime.ledger.outstanding() == 0
            assert runtime.waiting_on is None
            assert runtime.step() is StepStatus.FINISHED
        finally:
            runtime.close()


def test_settling_resumes_after_a_transient_collect_failure() -> None:
    for mode in ("reproducible", "budget"):
        evaluator = RefusingEvaluator()
        runtime, error = _settling_runtime(
            mode, evaluator, [("partial", 1), ("silent", 0), ("complete", 0)]
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            with pytest.raises(RuntimeError) as raised:
                runtime.step()
            assert raised.value is error
            collect_error = OSError("the collector failed once")
            evaluator.fail_collect = collect_error
            runtime._stop_predicate_held = True
            with pytest.raises(OSError) as raised:
                runtime.step()
            assert raised.value is collect_error
            assert runtime.open_step is None
            assert runtime.waiting_on == "evaluations"
            assert runtime.ledger.outstanding() == 1
            status = runtime.step()
            for _ in range(5):
                if status is not StepStatus.WAITING:
                    break
                status = runtime.step()
            assert status is StepStatus.FINISHED
            assert runtime.finish_reason == "termination"
            assert runtime.ledger.outstanding() == 0
        finally:
            runtime.close()


def test_a_close_during_the_settle_release_stops_before_the_second_cancel() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("partial", 1), *[("silent", 0)] * 5]
    evaluator.script[3] = [("partial", 1), *[("silent", 0)] * 5]
    node = Strategy(n=2, completion="partial_allowed", alternate=True)
    node.fail_apply_on[2] = RuntimeError("the first attempt failed")
    node.fail_apply_on[3] = RuntimeError("the second attempt failed")
    runtime = _make(node, evaluator)
    original = evaluator.cancel

    def closing_cancel(handle: Any) -> bool:
        runtime.close()
        return original(handle)

    log: list[tuple[bool, bool]] = []

    def tracking_cancel(handle: Any) -> bool:
        log.append((runtime._close_requested, runtime._closed))
        return closing_cancel(handle)

    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="first attempt"):
            runtime.step()
        with pytest.raises(RuntimeError, match="second attempt"):
            runtime.step()
        assert len(runtime.plans) == 2
        evaluator.cancel = tracking_cancel
        runtime._stop_predicate_held = True
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert (False, False) in log
        assert not any(
            close_requested and not closed for close_requested, closed in log
        )
    finally:
        runtime.close()


def test_a_close_during_the_settling_poll_closes_the_run() -> None:
    evaluator = RefusingEvaluator()
    runtime, error = _settling_runtime(
        "reproducible", evaluator, [("partial", 1), ("silent", 0), ("complete", 0)]
    )
    original = evaluator.collect
    armed: list[bool] = []

    def closing_collect(handle: Any, *, wait: bool = True) -> Any:
        if armed:
            armed.clear()
            runtime.close()
        return original(handle, wait=wait)

    try:
        evaluator.collect = closing_collect
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        runtime._stop_predicate_held = True
        armed.append(True)
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.finished is False
        assert runtime.finish_reason is None
        assert runtime.waiting_on is None
    finally:
        runtime.close()


def test_a_failing_build_cancels_nothing_on_a_closing_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_failure = RuntimeError("the observation build failed")
    real = driver_module.OptimizationState

    def failing(**kwargs: Any) -> Any:
        raise build_failure

    def live_tickets(runtime: _Runtime) -> list[Any]:
        return [
            entry.ticket
            for entry in runtime.plans
            if entry.ticket is not None and not entry.ticket.complete
        ]

    def case(kind: str) -> None:
        evaluator = ScriptedEvaluator()
        evaluator.script[1] = [("partial", 1), *[("silent", 0)] * 5]
        evaluator.script[2] = [("partial", 1), *[("silent", 0)] * 5]
        node = Strategy(n=2, completion="partial_allowed", alternate=True)
        runtime = _make(node, evaluator)
        try:
            if kind == "partial":
                node.stop = True
                monkeypatch.setattr(driver_module, "OptimizationState", failing)
                with pytest.raises(RuntimeError, match="observation build failed"):
                    runtime.step()
            else:
                node.fail_apply_on[1] = RuntimeError("the first attempt failed")
                with pytest.raises(RuntimeError):
                    runtime.step()
                assert runtime.step_index == 0
                if kind == "empty":
                    node.n = 0
                    node.plan_factory = lambda strategy, offspring: EvaluationPlan()
                else:
                    node.stop = True
                    evaluator.script[2] = [("complete", 0)]
                monkeypatch.setattr(driver_module, "OptimizationState", failing)
                with pytest.raises(RuntimeError, match="observation build failed"):
                    runtime.step()
                if kind == "stop":
                    assert node.applied[-1]["final"] is True
            live = live_tickets(runtime)
            assert live
            assert evaluator.cancelled == []
            assert all(ticket.state is not _TicketState.CANCELLED for ticket in live)
        finally:
            monkeypatch.setattr(driver_module, "OptimizationState", real)
            runtime.close()

    for kind in ("empty", "stop", "partial"):
        case(kind)


def test_a_close_during_a_closing_observation_cancels_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver_module.OptimizationState
    events: list[str] = []
    box: dict[str, Any] = {}

    def closing(**kwargs: Any) -> Any:
        events.append("close")
        box["runtime"].close()
        return real(**kwargs)

    cancels: list[tuple[bool, bool]] = []

    class TrackingEvaluator(ScriptedEvaluator):
        def cancel(self, handle: Any) -> bool:
            cancels.append((box["runtime"]._close_requested, box["runtime"]._closed))
            return super().cancel(handle)

    evaluator = TrackingEvaluator()
    evaluator.script[1] = [("partial", 1), *[("silent", 0)] * 5]
    node = Strategy(n=2, completion="partial_allowed")
    node.stop = True
    runtime = _make(node, evaluator)
    box["runtime"] = runtime
    try:
        monkeypatch.setattr(driver_module, "OptimizationState", closing)
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert events == ["close"]
        assert all(closed for _, closed in cancels)
    finally:
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        runtime.close()


def test_a_condition_that_raised_is_evaluated_again_and_can_stop_the_run() -> None:
    calls: list[int] = []
    error = RuntimeError("the condition failed")

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        if len(calls) == 1:
            raise error
        return True

    runtime = _make(termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "termination"
        assert calls == [0, 0]
    finally:
        runtime.close()


class EmptyAtStep(Strategy):
    """Return an empty proposal from a chosen step on."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.empty_at: int | None = None
        self.empty_generations = 1

    def _propose(self, population, archive, progress, limit):
        if self.empty_at is not None and progress.step >= self.empty_at:
            return Proposal(
                candidates=population.empty_like(capacity=1),
                plan=EvaluationPlan(),
                generations=self.empty_generations,
            )
        return super()._propose(population, archive, progress, limit)


def test_an_empty_proposal_counts_the_generations_it_reports() -> None:
    node = EmptyAtStep(n=2, generations=0)
    node.empty_at = 1
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.finish_reason == "empty_proposal"
        assert runtime.observation.step == 1
        assert runtime.observation.gen == 1
    finally:
        runtime.close()
    node = EmptyAtStep(n=2, generations=0)
    node.empty_at = 1
    node.empty_generations = 0
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.observation.step == 1
        assert runtime.observation.gen == 0
    finally:
        runtime.close()


def test_a_zero_dimensional_object_seed_is_refused() -> None:
    with pytest.raises(ConfigurationError) as raised:
        _make(Strategy(n=2), seed=np.array(42, dtype=object))
    assert raised.value.code == "invalid_seed"


def test_settling_applies_held_writes_once_and_consults_no_stop_condition() -> None:
    calls: list[int] = []

    def condition(observation: Any) -> bool:
        calls.append(observation.step)
        return False

    evaluator = RefusingEvaluator()
    evaluator.script[2] = [("partial", 1), *[("silent", 0)] * 5, ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.other = Recorder()
    node.write_target = True
    node.fail_apply_on[2] = RuntimeError("the partial delivery failed")
    runtime = _make(node, evaluator, termination=condition)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="partial delivery"):
            runtime.step()
        assert calls == [0]
        assert runtime.held_writes
        runtime._stop_predicate_held = True
        assert runtime.step() is StepStatus.WAITING
        assert runtime.waiting_on == "evaluations"
        assert not runtime.held_writes
        for _ in range(3):
            assert runtime.step() is StepStatus.WAITING
        assert calls == [0]
    finally:
        runtime.close()


def test_the_observation_view_refuses_copy_and_pickle() -> None:
    import copy
    import pickle

    runtime = _make(Strategy(n=2))
    try:
        view = runtime.observation.population
        for action in (copy.copy, copy.deepcopy):
            with pytest.raises(TypeError, match="cannot be copied or pickled"):
                action(view)
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            pickle.dumps(view)
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            view.__getstate__()
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            view.__reduce__()
    finally:
        runtime.close()


def test_settling_does_not_reenter_the_release_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = _Runtime._enter_settling

    def counting(self: _Runtime, step: int) -> StepStatus:
        calls.append(step)
        return original(self, step)

    monkeypatch.setattr(_Runtime, "_enter_settling", counting)
    evaluator = RefusingEvaluator()
    evaluator.script[2] = [("partial", 1), *[("silent", 0)] * 5, ("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed")
    node.fail_apply_on[2] = RuntimeError("the partial delivery failed")
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="partial delivery"):
            runtime.step()
        runtime._stop_predicate_held = True
        assert runtime.step() is StepStatus.WAITING
        assert calls == [1]
        for _ in range(3):
            assert runtime.step() is StepStatus.WAITING
        assert calls == [1]
    finally:
        runtime.close()


def test_a_budget_retry_after_a_failed_build_still_releases_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_failure = RuntimeError("the observation build failed")
    real = driver_module.OptimizationState
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("fail", 0), ("complete", 0)]
    evaluator.script[2] = [("complete", 0)]
    node = Strategy(n=2, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the first attempt failed")

    def failing(**kwargs: Any) -> Any:
        raise build_failure

    runtime = _make(node, evaluator, retry_limit=1, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="first attempt"):
            runtime.step()
        entry = runtime.plans[0]
        ticket = entry.ticket
        assert ticket is not None
        assert entry.orphan is False
        assert ticket.closed is False
        node.n = 0
        node.plan_factory = lambda strategy, offspring: EvaluationPlan()
        monkeypatch.setattr(driver_module, "OptimizationState", failing)
        with pytest.raises(RuntimeError, match="observation build failed"):
            runtime.step()
        assert entry.orphan is False
        assert ticket.closed is False
        assert runtime.step_index == 0
        node.n = 2
        node.plan_factory = None
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        status = runtime.step()
        for _ in range(5):
            if status is StepStatus.ADVANCED:
                break
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert entry.orphan is True
        assert ticket.closed is True
        issued = sum(len(record.candidate_ids) for record in evaluator.submitted)
        assert runtime.ledger.charged == issued == 5
        assert [len(record.candidate_ids) for record in evaluator.submitted] == [
            2,
            2,
            1,
        ]
    finally:
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        runtime.close()


def test_close_gives_each_handle_back_once_when_the_evaluator_interrupts() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    evaluator.delays[2] = 20
    runtime = _make(Strategy(n=4, plan_factory=_two_requests), evaluator)
    marker = KeyboardInterrupt("interrupted close")
    calls: list[int] = []
    original = evaluator.cancel

    def cancel(handle: Any) -> bool:
        calls.append(int(handle.request_id))
        if len(calls) == 1:
            raise marker
        return original(handle)

    try:
        assert runtime.step() is StepStatus.WAITING
        evaluator.cancel = cancel
        with pytest.raises(KeyboardInterrupt) as raised:
            runtime.close()
        assert raised.value is marker
        assert calls == [1, 2]
        assert [record.handle is not None for record in runtime.ledger._records] == [
            True,
            False,
        ]
        runtime.close()
        assert calls == [1, 2, 1]
        assert all(record.handle is None for record in runtime.ledger._records)
    finally:
        evaluator.cancel = original
        runtime.close()


def test_close_from_a_controller_finalizer_does_not_repeat_the_cleanup() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    runtime = _make(Strategy(n=2), evaluator)
    original = evaluator.cancel
    events: list[str] = []
    calls: list[int] = []
    box: dict[str, Any] = {}

    class Closing:
        def decide(self, observation: Any) -> tuple[Any, ...]:
            return ()

        def __del__(self) -> None:
            events.append("finalized")
            box["runtime"].close()

    def refusing(handle: Any) -> bool:
        calls.append(int(handle.request_id))
        return False

    box["runtime"] = runtime
    try:
        runtime.add_controller(Closing())
        assert runtime.step() is StepStatus.WAITING
        evaluator.cancel = refusing
        runtime.close()
        assert events == ["finalized"]
        assert calls == [1]
        assert runtime.closed
    finally:
        evaluator.cancel = original
        runtime.close()


def test_close_keeps_the_first_interrupt_when_releasing_the_bindings_fails() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays.update({1: 20, 2: 20})
    runtime = _make(Strategy(n=4, plan_factory=_two_requests), evaluator)
    first = SystemExit("cancel stopped")
    marker = KeyboardInterrupt("interrupted bindings")
    original_cancel = evaluator.cancel
    original_close = runtime.store.close
    calls: list[int] = []
    fired: list[bool] = []

    def cancel(handle: Any) -> bool:
        calls.append(int(handle.request_id))
        if len(calls) == 1:
            raise first
        return original_cancel(handle)

    def interrupt_bindings() -> None:
        if not fired:
            fired.append(True)
            raise marker
        original_close()

    try:
        assert runtime.step() is StepStatus.WAITING
        assert runtime.store._bindings
        evaluator.cancel = cancel
        runtime.store.close = interrupt_bindings
        caught: BaseException | None = None
        try:
            runtime.close()
        except BaseException as raised:
            caught = raised
        assert caught is first
        assert caught.__context__ is marker
        assert runtime.store._bindings
        runtime.store.close = original_close
        runtime.close()
        assert not runtime.store._bindings
        assert calls == [1, 2, 1]
    finally:
        runtime.store.close = original_close
        runtime.close()


def test_an_evaluator_cancel_in_close_sees_no_open_trial() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    runtime = _make(Strategy(n=2), evaluator)
    original = evaluator.cancel
    seen: list[int | None] = []

    def inspect(handle: Any) -> bool:
        seen.append(runtime.open_step)
        return original(handle)

    try:
        assert runtime.step() is StepStatus.WAITING
        evaluator.cancel = inspect
        runtime.close()
        assert seen == [None]
        assert runtime.closed
        assert runtime.open_step is None
    finally:
        evaluator.cancel = original
        runtime.close()


def test_close_rolls_back_the_trial_before_a_cancel_interrupt() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    node = AmountNode()
    node.refuse = False
    runtime = _make(node, evaluator)
    streams = runtime.streams.export_state()
    original = runtime.ledger._apply_arrival
    marker = KeyboardInterrupt("interrupted bookkeeping")
    fired: list[bool] = []

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        if not fired:
            fired.append(True)
            raise marker
        return original(*args, **kwargs)

    try:
        assert runtime.step() is StepStatus.WAITING
        runtime.ledger._apply_arrival = interrupted
        caught: BaseException | None = None
        try:
            runtime.close()
        except BaseException as raised:
            caught = raised
        assert caught is marker
        assert runtime._trial is None
        assert node.amount == 1
        assert node.count == 0
        assert runtime.streams.export_state() == streams
        runtime.ledger._apply_arrival = original
        runtime.close()
        assert runtime.closed
        assert all(record.handle is None for record in runtime.ledger._records)
    finally:
        runtime.ledger._apply_arrival = original
        runtime.close()


def test_a_close_interrupted_while_starting_is_finished_by_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 20
    runtime = _make(Strategy(n=2), evaluator)
    marker = KeyboardInterrupt("interrupted before the cleanup")
    fired: list[bool] = []
    original = driver_module._HandleWalk.__init__

    def interrupted(self: Any, **kwargs: Any) -> None:
        if not fired:
            fired.append(True)
            raise marker
        original(self, **kwargs)

    try:
        assert runtime.step() is StepStatus.WAITING
        monkeypatch.setattr(driver_module._HandleWalk, "__init__", interrupted)
        caught: BaseException | None = None
        try:
            runtime.close()
        except BaseException as raised:
            caught = raised
        assert caught is marker
        assert runtime._closing is False
        assert runtime.open_step == 0
        runtime.close()
        assert runtime.closed
        assert runtime.open_step is None
        assert all(record.handle is None for record in runtime.ledger._records)
    finally:
        runtime.close()


def test_a_collect_interrupt_keeps_the_trial_open() -> None:
    evaluator = ScriptedEvaluator()
    error = KeyboardInterrupt("the backend stopped")
    evaluator.fail_collect = error
    node = Strategy()
    runtime = _make(node, evaluator)
    try:
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert caught is error
        assert runtime.open_step == 0
        assert node.applied == []
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.open_step is None
        assert len(node.applied) == 1
    finally:
        runtime.close()


@pytest.mark.parametrize("misreported", [False, True])
def test_a_collect_interrupt_is_classified_before_its_ticket(
    misreported: bool,
) -> None:
    class InterruptWithTicketProperty(KeyboardInterrupt):
        def __init__(self) -> None:
            super().__init__("the backend stopped")
            self.ticket_reads = 0

        @property
        def ticket(self) -> Any:
            self.ticket_reads += 1
            raise RuntimeError("the backend has no ticket metadata")

    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 2
    node = Strategy(n=2, vary=True)
    runtime = _make(node, evaluator)
    try:
        assert runtime.step() is StepStatus.WAITING
        marker: Any
        if misreported:
            marker = InterruptWithTicketProperty()
        else:
            marker = KeyboardInterrupt("tagged collect interruption")
            marker.ticket = next(iter(runtime._plans.values())).ticket
        evaluator.fail_collect = marker
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert caught is marker
        assert runtime.open_step == 0
        if misreported:
            assert marker.ticket_reads == 0
        for _ in range(5):
            if runtime.step() is StepStatus.ADVANCED:
                break
        assert runtime.step_index == 1
        assert node.attempts == [0]
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()
