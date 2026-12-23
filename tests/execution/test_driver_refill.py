"""Refilling runs and promotion continuation on the root driver."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.narrowing import event_context, random_state_tuple, require
from _support.warnings import allows_skipped_evaluation

import saealib.execution._driver as driver_module
from saealib.callback import (
    GenerationEndEvent,
    GenerationStartEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.parameters import runtime_parameters
from saealib.evaluators import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    SerialEvaluator,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._driver import (
    _Optimization,
    _Runtime,
)
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
)
from saealib.execution.driving import (
    Optimizer,
    Progress,
    Proposal,
    StepStatus,
)
from saealib.planning import (
    FidelityPromotion,
    _combine_plan_updates,
)
from saealib.population import Population
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem
from saealib.strategies import OptimizationStrategy

# --------------------------------------------------------------------- setup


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


class Generator(Component):
    """Fill a candidate population with genomes drawn from the bound stream."""

    def fill(self, candidates: Population) -> None:
        """Draw one genome per row of ``candidates``."""
        raise NotImplementedError


register_role(
    Generator,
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


class Drawer(Generator):
    """Draw the genomes of a candidate population from the bound stream."""

    def fill(self, candidates: Population) -> None:
        genomes = self.problem.space.sample(len(candidates), self.rng)
        candidates.update_array("x", np.asarray(genomes.array, dtype=float))


@runtime_parameters("value")
class Recorder(Component):
    """Record the values external writes assign to ``value``."""

    def __init__(self) -> None:
        self._value = 0
        self.log: list[int] = []

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self.log.append(int(value))
        self._value = int(value)


def _replicated_plan(ids: np.ndarray, *, replicates: int = 2) -> EvaluationPlan:
    """Return a plan with one request evaluated several times."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=ids,
                replicates=replicates,
                metadata={"replicate": 0},
            ),
        )
    )


@runtime_parameters("fail_on_propose", "fail_on_apply")
class Node(OptimizationStrategy):
    """A small node that draws one candidate batch per step."""

    supports_async_refill = True

    def __init__(
        self,
        *,
        n: int = 1,
        completion: str = "complete_batch",
        plan_factory: Any = None,
    ) -> None:
        self.n = n
        self.completion = completion
        self.plan_factory = plan_factory
        self.applied: list[dict[str, Any]] = []
        self.proposed: list[int] = []
        self.fail_on_propose: dict[int, BaseException] = {}
        self.fail_on_apply: dict[int, BaseException] = {}
        self.log: list[tuple[str, int, int]] = []
        self.progress_seen: list[tuple[int, int, int]] = []
        self.generator = Drawer()
        self.recorder = Recorder()

    def _draw(self, population: Population) -> Population:
        offspring = population.empty_like(capacity=self.n)
        for _ in range(self.n):
            offspring.append({})
        self.generator.fill(offspring)
        return offspring

    def _proposal(
        self, population: Population, progress: Progress, limit: int | None
    ) -> Proposal:
        call = len(self.proposed) + 1
        self.proposed.append(progress.step)
        self.progress_seen.append((progress.step, progress.fe, progress.decision_count))
        self.log.append(("propose", progress.step, progress.step))
        if call in self.fail_on_propose:
            raise self.fail_on_propose[call]
        offspring = self._draw(population)
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        plan = (
            EvaluationPlan.of(ids)
            if self.plan_factory is None
            else self.plan_factory(ids, progress)
        )
        return Proposal(
            candidates=offspring,
            plan=plan,
            predictions=progress.step,
            plan_state={"step": progress.step, "limit": limit},
        )

    def initial_proposal(self, population, archive, *, progress, limit):
        """Return the step-0 proposal the test optimizer asks for."""
        return self._proposal(population, progress, limit)

    def propose(self, population, archive, *, progress, limit, comparator=None):
        if not progress.step:
            return self.initial_proposal(
                population, archive, progress=progress, limit=limit
            )
        return self._proposal(population, progress, limit)

    def apply_results(self, results, population, archive, *, progress, comparator=None):
        if len(self.applied) + 1 in self.fail_on_apply:
            raise self.fail_on_apply[len(self.applied) + 1]
        evaluated = np.asarray(results.evaluated, dtype=bool)
        arrived = np.asarray(results.arrived, dtype=bool)
        ids = np.asarray(results.candidates.get_array("id")[: len(results.candidates)])
        self.applied.append(
            {
                "step": progress.step,
                "plan": results.predictions,
                "final": results.final,
                "plan_state": results.plan_state,
                "fe": progress.fe,
                "ids": ids.tolist(),
                "evaluated": ids[evaluated].tolist(),
                "arrived": ids[arrived].tolist(),
                "f": np.asarray(
                    results.candidates.get_array("f")[: len(results.candidates)]
                ).tolist(),
            }
        )
        label = results.predictions
        self.log.append(("deliver", -1 if label is None else int(label), progress.step))
        _keep(population, results.candidates, np.flatnonzero(arrived))


class PollEvaluator(Evaluator):
    """Complete each request after a fixed number of silent polls."""

    def __init__(self, *, delay: int = 1) -> None:
        self.delay = delay
        self.waiting: dict[int, int] = {}
        self.script: dict[int, list[str]] = {}
        self.submitted: list[EvaluationRequest] = []
        self.updates: list[EvaluationUpdate] = []
        self.failed: set[int] = set()
        self.default_script: list[str] = ["complete"]
        self.fail_fidelity: set[int] = set()
        self.fail_submit: BaseException | None = None
        self.fail_promotion: BaseException | None = None
        self.cancelled: list[int] = []
        self.applied: dict[int, set[int]] = {}
        self.hold: dict[int, int] = {}
        self.advantage = 100.0

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if self.fail_promotion is not None and "promotion_of" in request.metadata:
            error, self.fail_promotion = self.fail_promotion, None
            raise error
        if self.fail_submit is not None:
            error, self.fail_submit = self.fail_submit, None
            raise error
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def cancel(self, handle: EvaluationHandle) -> bool:
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        left = self.waiting.get(request_id, self.delay)
        if left > 0:
            self.waiting[request_id] = left - 1
            return []
        held = self.hold.get(request_id, 0)
        if held:
            self.hold[request_id] = held - 1
            return []
        kinds = self.script.setdefault(request_id, list(self.default_script))
        kind = kinds.pop(0) if len(kinds) > 1 else "complete"
        if kind == "silent":
            return []
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        fidelity = int(request.metadata.get("fidelity", 0))
        if request_id in self.failed or fidelity in self.fail_fidelity:
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                ids,
                None,
                EvaluationErrorInfo("Boom", "request failed"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        done = self.applied.get(request_id, set())
        remaining = [int(value) for value in ids if int(value) not in done]
        ids = np.asarray(remaining, dtype=np.int64)
        if kind == "fail":
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                ids,
                None,
                EvaluationErrorInfo("Boom", "the scripted request failed"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        if kind == "partial":
            ids = ids[:1]
        self.applied[request_id] = set(done) | set(ids.tolist())
        result = self._result(request, ids, problem, fidelity)
        update = EvaluationUpdate(
            request.request_id,
            (
                EvaluationStatus.PARTIAL
                if kind == "partial"
                else EvaluationStatus.COMPLETED
            ),
            ids,
            result,
            None,
            sequence,
        )
        self.updates.append(update)
        return [update]

    def _result(
        self,
        request: EvaluationRequest,
        ids: np.ndarray,
        problem: Problem,
        fidelity: int,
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
        result.f = np.asarray(result.f, dtype=np.float64) + self.advantage * fidelity
        result.candidate_ids = np.array(ids, dtype=np.int64)
        result.__post_init__()
        return result


class ScriptedOptimizer(Optimizer):
    """Run a test strategy, whose own proposal shapes step 0 as well.

    The runtime asks the optimizer for step 0; the built-in optimizer would ask
    an initializer for the candidates and evaluate all of them in one request,
    while these tests script the rows and the plan through the strategy.
    """

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        assert self.strategy is not None
        return self.strategy.propose(
            population, archive, progress=progress, limit=limit
        )

    def apply_results(self, results, population, archive, pareto_archive, *, progress):
        assert self.strategy is not None
        self.strategy.apply_results(results, population, archive, progress=progress)


def _make(
    node: Node,
    evaluator: Evaluator | None = None,
    termination: Any = None,
    **options: Any,
) -> _Runtime:
    root = (
        node
        if isinstance(node, Optimizer)
        else ScriptedOptimizer(strategy=node, termination=termination)
    )
    problem = _problem()
    hard_max_fe = options.pop("hard_max_fe", None)
    if hard_max_fe is not None:
        problem = problem.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        root,
        problem,
        PollEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 13),
        **options,
    )


def _rows(collection: Any) -> dict[str, Any]:
    size = len(collection)
    return {
        "id": np.asarray(collection.get_array("id")[:size]).tolist(),
        "x": np.asarray(collection.get_array("x")[:size]).tolist(),
        "f": np.asarray(collection.get_array("f")[:size]).tolist(),
        "cv": np.asarray(collection.get_array("cv")[:size]).tolist(),
    }


def _published(runtime: _Runtime) -> dict[str, Any]:
    return {
        "population": _rows(runtime.optimization.published.population),
        "archive": _rows(runtime.optimization.published.archive),
        "pareto_archive": _rows(runtime.optimization.published.pareto_archive),
        "decision_count": runtime.optimization.decision_count,
        "step": runtime.optimization.step_index,
    }


def _promotion_plan(
    ids: np.ndarray,
    progress: Progress,
    *,
    fidelity: int = 0,
    next_fidelity: int = 1,
    promotion_count: int = 1,
) -> EvaluationPlan:
    """Return a fidelity plan that promotes the best rows to another level."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=ids,
                fidelity=fidelity,
                metadata={
                    "next_fidelity": next_fidelity,
                    "promotion_count": promotion_count,
                },
            ),
        ),
        completion_rule="fidelity_promotion",
    )


def _step_until(
    runtime: _Runtime, status: StepStatus, cap: int = 40
) -> list[StepStatus]:
    """Call the runtime until it returns *status*; return the statuses seen."""
    seen: list[StepStatus] = []
    for _ in range(cap):
        status_now = runtime.step()
        seen.append(status_now)
        if status_now is status:
            return seen
    raise AssertionError(f"the run never returned {status}")


def _to_step(runtime: _Runtime, step: int, cap: int = 60) -> None:
    """Drive the run until it published *step* steps."""
    for _ in range(cap):
        if runtime.optimization.step_index >= step:
            return
        runtime.step()
    raise AssertionError(
        f"the run reached step {runtime.optimization.step_index}, not {step}"
    )


def _promotions(
    evaluator: PollEvaluator,
) -> tuple[list[EvaluationRequest], list[EvaluationRequest]]:
    """Return the low-fidelity and the continuing high-fidelity requests."""
    lows = [
        request
        for request in evaluator.submitted
        if "next_fidelity" in request.metadata
        and "promotion_of" not in request.metadata
    ]
    highs = [
        request for request in evaluator.submitted if "promotion_of" in request.metadata
    ]
    return lows, highs


def _plain(values: Any) -> list[list[Any]]:
    """Return an objective table with its unset values as ``None``."""
    return [
        [None if np.isnan(value) else float(value) for value in row]
        for row in np.asarray(values, dtype=np.float64)
    ]


def _last_update(evaluator: PollEvaluator, request_id: int) -> EvaluationUpdate:
    """Return the last update with a result for one request."""
    found = [
        update
        for update in evaluator.updates
        if int(update.request_id) == request_id and update.result is not None
    ]
    if not found:
        found = [
            update
            for update in evaluator.updates
            if int(update.request_id) == request_id
        ]
    assert found
    return found[-1]


# ------------------------------------------------------------- refill rows


def test_a_refilling_step_publishes_without_waiting_for_its_plan() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=2)
    runtime = _make(node, evaluator, max_pending=2)
    try:
        assert runtime.optimization.refill
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 2
        assert node.proposed == [0, 1]
        assert runtime.optimization.decision_count == 1
        assert (
            runtime.optimization.plans and not runtime.optimization.plans[-1].complete
        )
        waiting = runtime.optimization.plans[-1]
        waiting_ids = {
            int(value)
            for value in waiting.candidates.get_array("id")[: len(waiting.candidates)]
        }
        published_ids = {
            int(value)
            for value in runtime.optimization.published.population.get_array("id")[
                : len(runtime.optimization.published.population)
            ]
        }
        assert not (waiting_ids & published_ids)
        assert runtime.ledger.rewind() == []
        assert _rows(runtime.optimization.published.archive)["id"] == [0]
        assert _rows(runtime.optimization.published.population)["id"] == [0]
    finally:
        runtime.close()


def test_a_refilling_trial_delivers_an_outstanding_plan_before_it_proposes() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=1), max_pending=2)
    try:
        _to_step(runtime, 4)
        assert node.log[:7] == [
            ("propose", 0, 0),
            ("deliver", 0, 0),
            ("propose", 1, 1),
            ("propose", 2, 2),
            ("deliver", 1, 3),
            ("deliver", 2, 3),
            ("propose", 3, 3),
        ]
        assert node.proposed[3] == 3
    finally:
        runtime.close()


def test_a_refilling_trial_waits_when_a_poll_brings_nothing() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=3), max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.step() is StepStatus.ADVANCED
        waiting = 0
        for _ in range(8):
            status = runtime.step()
            if status is not StepStatus.WAITING:
                break
            waiting += 1
            assert runtime.optimization.open_step == 2
            assert runtime.optimization.step_index == 2
        assert status is StepStatus.ADVANCED
        assert waiting == 3
        assert runtime.optimization.step_index == 3
        assert node.proposed == [0, 1, 2]
    finally:
        runtime.close()


def test_a_closed_gate_publishes_what_the_closing_trial_delivered() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, max_pending=2, hard_max_fe=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.hold[2] = 3
        assert runtime.step() is StepStatus.ADVANCED
        assert _rows(runtime.optimization.published.population)["id"] == [0]
        assert runtime.ledger.outstanding() == 1
        status = StepStatus.WAITING
        for _ in range(20):
            before = _rows(runtime.optimization.published.population)
            status = runtime.step()
            if status is StepStatus.FINISHED:
                break
        assert status is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert _rows(runtime.optimization.published.population)["id"] == before[
            "id"
        ] + [1]
        assert runtime.ledger.rewind() == []
        assert runtime.ledger.outstanding() == 0
        assert [entry["plan"] for entry in node.applied] == [0, 1]
    finally:
        runtime.close()


def test_a_rollback_keeps_the_carried_arrivals_of_a_published_plan() -> None:
    def run(inject: bool) -> tuple[str | None, int, dict[str, Any]]:
        node = Node(n=2)
        evaluator = PollEvaluator(delay=0)
        runtime = _make(node, evaluator, max_pending=3, hard_max_fe=8)
        held = injected = False
        try:
            for _ in range(80):
                if not held and len(evaluator.submitted) >= 3:
                    held_id = sorted(int(r.request_id) for r in evaluator.submitted)[2]
                    evaluator.hold[held_id] = 6
                    held = True
                if (
                    inject
                    and not injected
                    and runtime.optimization.step_index == 3
                    and runtime.optimization.open_step is None
                ):
                    node.fail_on_propose[len(node.proposed) + 1] = RuntimeError("boom")
                    injected = True
                try:
                    status = runtime.step()
                except RuntimeError:
                    continue
                if status is StepStatus.FINISHED:
                    break
            return (
                runtime.optimization.finish_reason,
                len(node.applied),
                _published(runtime),
            )
        finally:
            runtime.close()

    reason, _count, published = run(False)
    failed_reason, _failed_count, failed = run(True)
    assert reason == failed_reason == "hard_max_fe"
    assert published["population"] == failed["population"]
    assert published["archive"] == failed["archive"]
    assert published["decision_count"] == failed["decision_count"]


def test_a_delivery_failure_restores_every_outstanding_plan_and_its_rows() -> None:
    reference_node = Node(n=1)
    reference = _make(reference_node, PollEvaluator(delay=1), max_pending=2, seed=21)
    try:
        _to_step(reference, 4)
        expected = _published(reference)
        expected_deliveries = [
            (entry["plan"], entry["final"]) for entry in reference_node.applied
        ]
    finally:
        reference.close()

    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=1), max_pending=2, seed=21)
    try:
        _to_step(runtime, 3)
        assert runtime.optimization.step_index == 3
        assert len(runtime.optimization.plans) == 2

        def snapshot() -> list[dict[str, Any]]:
            return [
                {
                    "key": plan.key,
                    "step": plan.step,
                    "f": _plain(plan.candidates.get_array("f")[: len(plan.candidates)]),
                    "arrivals": len(plan.arrivals),
                    "seen": len(plan.seen),
                    "known": int(
                        np.isfinite(
                            np.asarray(
                                plan.candidates.get_array("f")[: len(plan.candidates)],
                                dtype=float,
                            ).reshape(len(plan.candidates), -1)
                        )
                        .all(axis=1)
                        .sum()
                    ),
                }
                for plan in runtime.optimization.plans
            ]

        before = snapshot()
        before_rows = _published(runtime)
        error = RuntimeError("the delivery refused")
        node.pending.fail_on_apply = {2: error}
        with pytest.raises(RuntimeError) as raised:
            for _ in range(10):
                runtime.step()
        assert raised.value is error
        assert runtime.optimization.open_step is None
        assert snapshot() == before
        assert _published(runtime) == before_rows
        assert runtime.ledger.rewind()
        node.pending.fail_on_apply = {}
        _to_step(runtime, 4)
        assert _published(runtime) == expected
        assert [(entry["plan"], entry["final"]) for entry in node.applied] == (
            expected_deliveries
        )
    finally:
        runtime.close()


def require_payload_array(payload: Any) -> np.ndarray:
    assert isinstance(payload, DenseVectorBatch)
    return np.asarray(payload.array)


def _submissions(evaluator: PollEvaluator) -> list[tuple[int, list[int], Any]]:
    return [
        (
            int(request.request_id),
            np.asarray(request.candidate_ids, dtype=np.int64).tolist(),
            np.asarray(require_payload_array(request.payload)).tolist(),
        )
        for request in evaluator.submitted
    ]


def test_a_refilling_run_with_the_same_seed_publishes_the_same_values() -> None:
    random_state = random.getstate()
    numpy_state = random_state_tuple(np.random.get_state())  # noqa: NPY002
    for max_pending in (1, 2, 4):
        nodes = [Node(n=1), Node(n=1)]
        evaluators = [PollEvaluator(delay=1), PollEvaluator(delay=1)]
        runtimes = [
            _make(nodes[index], evaluators[index], max_pending=max_pending, seed=5)
            for index in range(2)
        ]
        published = 0
        try:
            for _ in range(400):
                first = runtimes[0].step()
                second = runtimes[1].step()
                assert first is second
                assert _published(runtimes[0]) == _published(runtimes[1])
                assert nodes[0].applied == nodes[1].applied
                assert nodes[0].proposed == nodes[1].proposed
                assert nodes[0].progress_seen == nodes[1].progress_seen
                assert _submissions(evaluators[0]) == _submissions(evaluators[1])
                assert runtimes[0].streams.export_state() == (
                    runtimes[1].streams.export_state()
                )
                assert runtimes[0].ledger.charged == runtimes[1].ledger.charged
                assert runtimes[0].ledger.rewind() == [] or (
                    runtimes[0].optimization.open_step is not None
                )
                if first is StepStatus.ADVANCED:
                    published += 1
                if published >= 30:
                    break
                assert first is not StepStatus.FINISHED
            assert published == 30
        finally:
            for runtime in runtimes:
                runtime.close()
    assert random.getstate() == random_state
    after = random_state_tuple(np.random.get_state())  # noqa: NPY002
    assert numpy_state[0] == after[0]
    np.testing.assert_array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]


def test_a_candidates_only_refill_publishes_its_proposal_in_its_own_trial() -> None:
    class Candidates(Node):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            proposal = self._proposal(population, progress, limit)
            return Proposal(candidates=proposal.candidates)

    node = Candidates(n=2)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=2)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 2
        delivers = [entry for entry in node.applied[-1:]]
        assert len(delivers) == 1
        assert delivers[0]["plan"] is None
        assert delivers[0]["final"] is True
        assert len(delivers[0]["ids"]) == 2
        assert delivers[0]["evaluated"] == []
        assert runtime.ledger.outstanding() == 0
        assert runtime.optimization.plans == ()
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_refill_limit_is_decided_after_queued_rows_are_submitted() -> None:
    class Recording(Node):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self.limits: list[tuple[int, int, int | None]] = []

        def _proposal(self, population, progress, limit):
            self.limits.append((progress.step, progress.fe, limit))
            return super()._proposal(population, progress, limit)

    node = Recording(n=3)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=1, hard_max_fe=10, seed=5)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert node.limits
        assert any(
            fe + int(limit) < 10 for _, fe, limit in node.limits if limit is not None
        )
    finally:
        runtime.close()


def test_a_proposal_reports_the_rows_charged_at_its_trial_begin() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=1), max_pending=2)
    try:
        for _ in range(40):
            fresh = runtime.optimization.open_step is None
            charged = runtime.ledger.charged
            before = len(node.progress_seen)
            runtime.step()
            if fresh and len(node.progress_seen) > before:
                assert node.progress_seen[before][1] == charged
        assert node.progress_seen
    finally:
        runtime.close()


def test_a_refilling_run_keeps_the_outstanding_requests_within_capacity() -> None:
    for max_pending in (1, 2, 4):
        node = Node(n=1)
        runtime = _make(node, PollEvaluator(delay=2), max_pending=max_pending)
        try:
            for _ in range(120):
                idle = (
                    runtime.optimization.open_step is None
                    and runtime.optimization.step_index >= 1
                )
                outstanding = runtime.ledger.outstanding()
                assert outstanding <= max_pending
                status = runtime.step()
                assert runtime.ledger.outstanding() <= max_pending
                if idle and outstanding < max_pending:
                    assert status is StepStatus.ADVANCED
                if runtime.optimization.step_index >= 12:
                    break
        finally:
            runtime.close()


def test_a_step_without_the_refill_declaration_waits_for_its_own_plan() -> None:
    class Waiting(Node):
        supports_async_refill = False

    node = Waiting(n=1)
    runtime = _make(node, PollEvaluator(delay=2), max_pending=2)
    try:
        assert not runtime.optimization.refill
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.optimization.plans == ()
        assert runtime.step() is StepStatus.WAITING
        assert runtime.optimization.step_index == 1
        assert runtime.optimization.open_step == 1
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 2
        for entry in node.applied:
            assert entry["step"] == entry["plan"]
        assert runtime.optimization.plans == ()
    finally:
        runtime.close()


def test_a_non_refilling_run_leaves_nothing_outstanding_at_every_publication() -> None:
    class Waiting(Node):
        supports_async_refill = False

    node = Waiting(n=1, completion="partial_allowed")
    runtime = _make(node, PollEvaluator(delay=0), max_pending=2)
    try:
        for _ in range(30):
            status = runtime.step()
            if status is StepStatus.ADVANCED:
                assert runtime.optimization.plans == ()
                assert runtime.ledger.outstanding() == 0
                assert runtime.ledger.rewind() == []
            if runtime.optimization.step_index >= 6:
                break
        assert runtime.optimization.step_index == 6
    finally:
        runtime.close()


# ------------------------------------------------------- plan continuation


def _promotion_records(requests: list[EvaluationRequest]) -> Any:
    """Return the issued request fields used to combine promotion results."""
    return tuple(
        SimpleNamespace(
            request_id=request.request_id,
            candidate_ids=np.asarray(request.candidate_ids, dtype=np.int64),
            fidelity=request.metadata.get("fidelity"),
        )
        for request in requests
    )


class Promoting(Node):
    """A node that asks for a fidelity promotion from step 1 on."""

    supports_async_refill = False

    def __init__(self, *, n: int = 2, promotion_count: int = 1) -> None:
        super().__init__(
            n=n,
            plan_factory=lambda ids, progress: (
                _promotion_plan(ids, progress, promotion_count=promotion_count)
                if progress.step
                else EvaluationPlan.of(ids)
            ),
        )


def test_a_promotion_plan_is_continued_and_delivered_once() -> None:
    node = Promoting()
    evaluator = PollEvaluator(delay=1)
    runtime = _make(node, evaluator, seed=17)
    try:
        _to_step(runtime, 2)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert len(highs) == 1
        low, high = lows[0], highs[0]
        assert high.metadata["promotion_of"] == int(low.request_id)
        assert int(high.metadata["fidelity"]) == 1
        assert len(high.candidate_ids) == 1
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 2
        low_update = _last_update(evaluator, int(low.request_id))
        high_update = _last_update(evaluator, int(high.request_id))
        combined = _combine_plan_updates(
            _promotion_records([low, high]),
            {
                int(low.request_id): [low_update],
                int(high.request_id): [high_update],
            },
            high_update,
        )
        positions = {
            int(candidate): row for row, candidate in enumerate(delivers[0]["ids"])
        }
        written = np.asarray(delivers[0]["f"], dtype=np.float64)
        for row, candidate in enumerate(combined.candidate_ids):
            assert combined.result is not None
            np.testing.assert_allclose(
                written[positions[int(candidate)]], combined.result.f[row]
            )
        promoted = int(high.candidate_ids[0])
        low_row = int(np.flatnonzero(low.candidate_ids == promoted)[0])
        np.testing.assert_allclose(
            written[positions[promoted]],
            require(low_update.result).f[low_row] + 100.0,
        )
    finally:
        runtime.close()


@allows_skipped_evaluation
def test_a_promotion_plan_without_a_low_result_is_not_continued() -> None:
    node = Promoting()
    evaluator = PollEvaluator(delay=0)
    evaluator.fail_fidelity = {0}
    runtime = _make(node, evaluator, seed=19, on_failure="skip")
    try:
        _to_step(runtime, 2)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert highs == []
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert delivers[0]["evaluated"] == []
    finally:
        runtime.close()


def test_a_promotion_count_larger_than_the_rows_promotes_every_row() -> None:
    node = Promoting(promotion_count=10)
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=23)
    try:
        _to_step(runtime, 2)
        _, highs = _promotions(evaluator)
        assert len(highs) == 1
        high = highs[0]
        assert len(high.candidate_ids) == 2
        assert int(high.metadata["fidelity"]) == 1
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        high_update = _last_update(evaluator, int(high.request_id))
        positions = {
            int(candidate): row for row, candidate in enumerate(delivers[0]["ids"])
        }
        written = np.asarray(delivers[0]["f"], dtype=np.float64)
        for row, candidate in enumerate(high_update.candidate_ids):
            np.testing.assert_allclose(
                written[positions[int(candidate)]], require(high_update.result).f[row]
            )
    finally:
        runtime.close()


def test_a_promotion_with_lower_next_fidelity_keeps_the_planned_fidelity_order() -> (
    None
):
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: (
            _promotion_plan(ids, progress, fidelity=1, next_fidelity=0)
            if progress.step
            else EvaluationPlan.of(ids)
        ),
    )
    node.supports_async_refill = False
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=17)
    try:
        _to_step(runtime, 2)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert len(highs) == 1
        low = lows[0]
        high = highs[0]
        low_update = _last_update(evaluator, int(low.request_id))
        high_update = _last_update(evaluator, int(high.request_id))
        low_result = low_update.result
        high_result = high_update.result
        assert low_result is not None
        assert high_result is not None
        promoted = int(high.candidate_ids[0])
        low_row = int(np.flatnonzero(low.candidate_ids == promoted)[0])
        high_row = int(np.flatnonzero(high.candidate_ids == promoted)[0])
        assert (low_result.f[low_row] != high_result.f[high_row]).any()
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        positions = {
            int(candidate): row for row, candidate in enumerate(delivers[0]["ids"])
        }
        written = np.asarray(delivers[0]["f"], dtype=np.float64)
        for row, candidate in enumerate(low_update.candidate_ids):
            np.testing.assert_allclose(
                written[positions[int(candidate)]], low_result.f[row]
            )
    finally:
        runtime.close()


def test_a_refilling_root_refuses_a_promotion_plan() -> None:
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: (
            _promotion_plan(ids, progress)
            if progress.step == 1
            else EvaluationPlan.of(ids[:1])
        ),
    )
    runtime = _make(node, PollEvaluator(delay=0), max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        with pytest.raises(ConfigurationError, match="fidelity_promotion"):
            runtime.step()
        assert runtime.optimization.open_step is None
        assert runtime.optimization.step_index == 1
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.charged == 1
    finally:
        runtime.close()


def test_a_continuation_submission_failure_delivers_the_low_fidelity_rows() -> None:
    node = Promoting()
    evaluator = PollEvaluator(delay=0)
    evaluator.fail_promotion = RuntimeError("the promotion was refused")
    runtime = _make(node, evaluator, seed=31)
    try:
        _to_step(runtime, 2)
        assert runtime.optimization.step_index == 2
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert highs == []
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 2
        assert np.asarray(delivers[0]["f"], dtype=np.float64).max() < 100.0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_refused_continuation_by_the_budget_keeps_the_low_fidelity_rows() -> None:
    node = Promoting()
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=37, hard_max_fe=4)
    try:
        _to_step(runtime, 2)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert highs == []
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert len(delivers[0]["evaluated"]) == 2
        assert np.asarray(delivers[0]["f"], dtype=np.float64).max() < 100.0
        assert runtime.ledger.charged == 4
    finally:
        runtime.close()


def test_a_retry_adopts_the_continuation_request_without_resubmitting() -> None:
    node = Promoting()
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=41)
    try:
        error = RuntimeError("the delivery refused")
        node.pending.fail_on_apply = {2: error}
        with pytest.raises(RuntimeError) as raised:
            for _ in range(10):
                runtime.step()
        assert raised.value is error
        assert len(evaluator.submitted) == 3
        node.pending.fail_on_apply = {}
        _to_step(runtime, 2)
        assert len(evaluator.submitted) == 3
        _, highs = _promotions(evaluator)
        assert len(highs) == 1
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert len(delivers[0]["evaluated"]) == 2
        assert np.asarray(delivers[0]["f"], dtype=np.float64).max() >= 100.0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_promotion_plan_is_never_split() -> None:
    node = Promoting(n=3, promotion_count=2)
    node.supports_async_refill = False
    node.plan_factory = lambda ids, progress: (
        _promotion_plan(ids, progress, promotion_count=2)
        if progress.step == 1
        else EvaluationPlan.of(ids)
    )
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, max_pending=1, seed=43)
    try:
        _to_step(runtime, 3)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert len(lows[0].candidate_ids) == 3
        assert len(highs) == 1
        assert len(highs[0].candidate_ids) == 2
        assert highs[0].metadata["promotion_of"] == int(lows[0].request_id)
    finally:
        runtime.close()


def test_a_closing_run_releases_the_outstanding_plans_of_every_step() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=4)
    runtime = _make(node, evaluator, max_pending=2)
    try:
        _to_step(runtime, 3, cap=20)
        assert runtime.optimization.step_index == 3
        assert (
            len([plan for plan in runtime.optimization.plans if not plan.complete]) == 2
        )
        runtime.close()
        assert runtime.closed
        assert evaluator.cancelled
        assert runtime.ledger.outstanding() == 0
        with pytest.raises(ConfigurationError):
            runtime.step()
    finally:
        runtime.close()


def test_a_refilling_run_reads_every_arrival_before_it_publishes() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=0)
    evaluator.default_script = ["partial", "silent", "complete"]
    runtime = _make(node, evaluator, max_pending=2)
    try:
        for _ in range(200):
            status = runtime.step()
            if runtime.optimization.open_step is None:
                assert runtime.ledger.rewind() == []
                assert runtime.ledger.pending_arrivals() == 0
            if runtime.optimization.step_index >= 8 or status is StepStatus.FINISHED:
                break
        assert runtime.optimization.step_index == 8
    finally:
        runtime.close()


# --------------------------------------------------------------- admission


def _capacity_plan(kind: str) -> Any:
    def factory(ids: np.ndarray, progress: Progress) -> EvaluationPlan:
        if progress.step == 0:
            return EvaluationPlan.of(ids[:1])
        if kind == "split":
            return EvaluationPlan.of(ids)
        if kind == "multi":
            return EvaluationPlan(
                requests=tuple(
                    PlannedEvaluation(candidate_ids=ids[index : index + 1])
                    for index in range(len(ids))
                )
            )
        return EvaluationPlan.of(ids, replicates=3)

    return factory


@pytest.mark.parametrize("kind", ["split", "multi", "replicate"])
def test_a_refilling_run_admits_a_proposal_whose_requests_exceed_capacity(
    kind: str,
) -> None:
    node = Node(n=3, plan_factory=_capacity_plan(kind))
    runtime = _make(node, PollEvaluator(delay=1), max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 2
        assert runtime.ledger.outstanding() == 3
        proposed = len(node.proposed)
        for _ in range(40):
            runtime.step()
            if (
                runtime.ledger.outstanding() >= 1
                and runtime.optimization.step_index == 2
            ):
                assert len(node.proposed) == proposed
            if (
                runtime.optimization.step_index >= 2
                and runtime.ledger.outstanding() == 0
            ):
                break
        for _ in range(10):
            if len(node.proposed) > proposed:
                break
            runtime.step()
        assert len(node.proposed) > proposed
    finally:
        runtime.close()


def test_a_refilling_run_refuses_partial_delivery() -> None:
    node = Node(n=1, completion="partial_allowed")
    with pytest.raises(ConfigurationError, match="partial_allowed"):
        _make(node, PollEvaluator(delay=0), max_pending=1)


def test_a_refilling_run_refuses_a_promotion_planner_held_in_an_attribute() -> None:
    class Holder(Node):
        def __init__(self) -> None:
            super().__init__(n=1)
            self.planner = FidelityPromotion(next_fidelity=1)

    with pytest.raises(ConfigurationError, match="fidelity_promotion"):
        _make(Holder(), PollEvaluator(delay=0), max_pending=1)


def test_a_refill_replicate_delivery_publishes_the_mean() -> None:
    class Varying(PollEvaluator):
        def _result(self, request, ids, problem, fidelity):
            result = super()._result(request, ids, problem, fidelity)
            result.f = np.asarray(result.f, dtype=np.float64) + 5.0 * int(
                request.request_id % 2
            )
            return result

    node = Node(
        n=2,
        plan_factory=lambda ids, progress: (
            EvaluationPlan.of(ids, replicates=2)
            if progress.step == 1
            else EvaluationPlan.of(ids[:1])
        ),
    )
    evaluator = Varying(delay=0)
    runtime = _make(node, evaluator, max_pending=4)
    try:
        _to_step(runtime, 3)
        published = {
            int(identifier): float(np.asarray(value).reshape(-1)[0])
            for identifier, value in zip(
                runtime.optimization.published.population.get_array("id")[
                    : len(runtime.optimization.published.population)
                ],
                runtime.optimization.published.population.get_array("f")[
                    : len(runtime.optimization.published.population)
                ],
            )
        }
        per_candidate: dict[int, list[float]] = {}
        for update in evaluator.updates:
            if update.result is None:
                continue
            for position, identifier in enumerate(update.candidate_ids):
                per_candidate.setdefault(int(identifier), []).append(
                    float(np.asarray(update.result.f)[position][0])
                )
        replicated = {
            identifier: values
            for identifier, values in per_candidate.items()
            if len(values) > 1 and identifier in published
        }
        assert replicated
        for identifier, values in replicated.items():
            mean = sum(values) / len(values)
            assert abs(published[identifier] - mean) < 1e-9
    finally:
        runtime.close()


def test_a_refilling_step_with_no_budget_left_finishes_at_that_step() -> None:
    node = Node(n=2)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=1, hard_max_fe=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()


def test_a_class_level_promotion_planner_is_refused_under_a_refill_root() -> None:
    class Holder(Node):
        planner = FidelityPromotion(next_fidelity=1)

        def __init__(self) -> None:
            super().__init__(n=1)

    with pytest.raises(ConfigurationError, match="fidelity_promotion"):
        _make(Holder(), PollEvaluator(delay=0), max_pending=1)


def test_a_promotion_planner_on_a_base_class_is_refused() -> None:
    class Base(Node):
        planner = FidelityPromotion(next_fidelity=1)

    class Holder(Base):
        def __init__(self) -> None:
            super().__init__(n=1)

    with pytest.raises(ConfigurationError, match="fidelity_promotion"):
        _make(Holder(), PollEvaluator(delay=0), max_pending=1)


def test_a_multi_request_plan_refuses_a_replicated_request() -> None:
    def plan(ids: np.ndarray, progress: Any) -> EvaluationPlan:
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=np.asarray(ids[:1]), replicates=2),
                PlannedEvaluation(candidate_ids=np.asarray(ids[1:2])),
            )
        )

    node = Node(n=2, plan_factory=plan)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=2)
    try:
        with pytest.raises(ValidationError, match="replicated"):
            runtime.step()
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.charged == 0
    finally:
        runtime.close()


def test_finishing_leaves_no_plan_or_step_behind() -> None:
    release = False

    class Holding(PollEvaluator):
        def __init__(self, **options):
            super().__init__(**options)
            self.refused = False

        def submit(self, request, problem):
            if int(request.request_id) == 4 and not self.refused:
                self.refused = True
                raise ValueError("second chunk failed")
            return super().submit(request, problem)

        def collect(self, handle, *, wait=True):
            rid = int(handle.request_id)
            if rid in (2, 3) and not release:
                return []
            return super().collect(handle, wait=wait)

    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step < 2 else ids
        ),
    )
    evaluator = Holding(delay=0)
    target = [0]
    runtime = _make(
        node,
        evaluator,
        max_pending=3,
        termination=lambda observation: len(node.applied) >= target[0] > 0,
    )
    try:
        _to_step(runtime, 2)
        with pytest.raises(ValueError):
            runtime.step()
        release = True
        target[0] = len(node.applied) + 1
        assert _step_until(runtime, StepStatus.FINISHED)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.plans == ()
        assert runtime.optimization._step_plans == {}
        assert runtime.optimization._memory == {}
        assert runtime.optimization._arrivals == []
    finally:
        runtime.close()


def test_a_promotion_retry_submits_the_high_request_once() -> None:
    release = False

    class Eval(PollEvaluator):
        def collect(self, handle, *, wait=True):
            if int(handle.request_id) == 2 and 2 in self.applied and not release:
                return []
            return super().collect(handle, wait=wait)

    node = Node(
        n=2,
        plan_factory=lambda ids, progress: (
            _promotion_plan(ids, progress)
            if progress.step
            else EvaluationPlan.of(ids[:1])
        ),
    )
    node.supports_async_refill = False
    evaluator = Eval(delay=0)
    evaluator.script[2] = ["partial", "complete"]
    runtime = _make(node, evaluator, max_pending=1)
    try:
        _to_step(runtime, 1)
        assert runtime.step() is StepStatus.WAITING
        release = True
        initial = runtime.optimization.step_index
        node.fail_on_apply[2] = ValueError("promotion delivery interrupted")
        with pytest.raises(ValueError):
            runtime.step()
        node.fail_on_apply.clear()
        _to_step(runtime, initial + 1)
        assert [r.candidate_ids.tolist() for r in _promotions(evaluator)[1]] == [[3]]
        assert runtime.ledger.charged == 4
    finally:
        runtime.close()


def _varying_promoting() -> Any:
    class Varying(Promoting):
        def _draw(self, population):
            offspring = super()._draw(population)
            if len(self.proposed) == 3:
                offspring = super()._draw(population)
            return offspring

    return Varying(n=2)


def test_a_promotion_orphan_keeps_the_combined_row() -> None:
    node = _varying_promoting()
    evaluator = PollEvaluator(delay=0)
    evaluator.advantage = -100.0
    runtime = _make(node, evaluator, seed=47, failed_trial_results="budget")
    try:
        _to_step(runtime, 1)
        node.fail_on_apply[2] = RuntimeError("the promotion delivery failed")
        with pytest.raises(RuntimeError, match="promotion delivery failed"):
            runtime.step()
        node.fail_on_apply.clear()
        _to_step(runtime, 2)
        mapping = runtime.optimization.orphan_ids(1)
        archive_ids = [
            int(value)
            for value in runtime.optimization.published.archive.get_array("id")[
                : len(runtime.optimization.published.archive)
            ]
        ]
        archive_values = [
            float(np.asarray(value).reshape(-1)[0])
            for value in runtime.optimization.published.archive.get_array("f")[
                : len(runtime.optimization.published.archive)
            ]
        ]
        assert mapping
        assert set(mapping.values()) <= set(archive_ids)
        fidelity = {
            int(request.request_id): int(request.metadata.get("fidelity", 0))
            for request in evaluator.submitted
        }
        high = {
            int(update.request_id): float(np.asarray(update.result.f).reshape(-1)[0])
            for update in evaluator.updates
            if update.result is not None
            and fidelity.get(int(update.request_id), 0) == 1
        }
        kept = [
            value
            for identifier, value in zip(archive_ids, archive_values)
            if identifier in set(mapping.values())
        ]
        assert any(
            abs(value - expected) < 1e-9 for value in kept for expected in high.values()
        )
    finally:
        runtime.close()


def test_a_continued_promotion_plan_publishes_the_high_values() -> None:
    node = Promoting(n=2)
    evaluator = PollEvaluator(delay=0)
    evaluator.advantage = -100.0
    runtime = _make(node, evaluator, seed=47)
    try:
        _to_step(runtime, 2)
        fidelity = {
            int(request.request_id): int(request.metadata.get("fidelity", 0))
            for request in evaluator.submitted
        }
        physical: dict[tuple[int, int], float] = {}
        for update in evaluator.updates:
            if update.result is None:
                continue
            level = fidelity.get(int(update.request_id), 0)
            for position, identifier in enumerate(update.candidate_ids):
                physical[(level, int(identifier))] = float(
                    np.asarray(update.result.f)[position][0]
                )
        published_ids = [
            int(value)
            for value in runtime.optimization.published.population.get_array("id")[
                : len(runtime.optimization.published.population)
            ]
        ]
        published_values = [
            float(np.asarray(value).reshape(-1)[0])
            for value in runtime.optimization.published.population.get_array("f")[
                : len(runtime.optimization.published.population)
            ]
        ]
        published = dict(zip(published_ids, published_values))
        high_ids = {identifier for (level, identifier) in physical if level == 1}
        assert high_ids
        for identifier in high_ids:
            assert identifier in published
            assert abs(published[identifier] - physical[(1, identifier)]) < 1e-9
            if (0, identifier) in physical:
                mean = (physical[(0, identifier)] + physical[(1, identifier)]) / 2
                assert abs(published[identifier] - mean) > 1e-9
    finally:
        runtime.close()


def test_a_deferred_submit_reaches_the_commit_point() -> None:
    last: Any = None

    class Eval(PollEvaluator):
        def collect(self, handle, *, wait=True):
            if int(handle.request_id) == 2 and last is not None:
                return [last]
            return super().collect(handle, wait=wait)

        def acknowledge(self, handle, sequence):
            nonlocal last
            if int(handle.request_id) == 2 and last is None:
                last = self.updates[-1]
                raise ValueError("one missed low acknowledgement")
            return super().acknowledge(handle, sequence)

        def submit(self, request, problem):
            if "promotion_of" in request.metadata:
                raise RuntimeError("queued high failed")
            return super().submit(request, problem)

    node = Node(
        n=2,
        plan_factory=lambda ids, progress: (
            _promotion_plan(ids, progress)
            if progress.step
            else EvaluationPlan.of(ids[:1])
        ),
    )
    node.supports_async_refill = False
    runtime = _make(node, Eval(delay=0), max_pending=1)
    try:
        _to_step(runtime, 1)
        for _ in range(4):
            try:
                runtime.step()
            except (RuntimeError, ValueError):
                continue
        assert [entry["plan"] for entry in node.applied] == [0, 1, 2, 3]
    finally:
        runtime.close()


def test_a_budget_exception_from_a_promotion_leaves_no_pending_arrival() -> None:
    from saealib.exceptions import BudgetExhaustedError

    class Eval(PollEvaluator):
        def submit(self, request, problem):
            if "promotion_of" in request.metadata:
                raise BudgetExhaustedError("backend budget")
            return super().submit(request, problem)

    node = Promoting()
    runtime = _make(node, Eval(delay=0))
    try:
        _to_step(runtime, 2)
        assert runtime.optimization.step_index == 2
        assert runtime.ledger.pending_arrivals() == 0
        assert runtime.ledger.rewind() == []
        assert [entry["plan"] for entry in node.applied] == [0, 1]
    finally:
        runtime.close()


def test_the_archive_receives_the_rows_in_role_call_order() -> None:
    from test_driver_refill import _replicated_plan

    observations: list[tuple[int | None, list[int]]] = []
    release = False

    class Eval(PollEvaluator):
        def collect(self, handle, *, wait=True):
            if int(handle.request_id) >= 2 and not release:
                return []
            return super().collect(handle, wait=wait)

    class Root(Node):
        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            observations.append(
                (
                    results.predictions,
                    archive.get_array("id")[: len(archive)].tolist(),
                )
            )
            return super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )

    node = Root(
        plan_factory=lambda ids, progress: (
            _replicated_plan(ids) if progress.step == 2 else EvaluationPlan.of(ids)
        )
    )
    runtime = _make(node, Eval(delay=0), max_pending=3)
    try:
        _to_step(runtime, 3)
        release = True
        runtime.step()
        assert [ids for _, ids in observations] == [[0], [0, 1], [0, 1, 2]]
        assert runtime.optimization.published.population.get_array("id")[
            : len(runtime.optimization.published.population)
        ].tolist() == [
            0,
            1,
            2,
        ]
    finally:
        runtime.close()


def test_a_mixed_adoption_cancels_the_record_a_retry_did_not_adopt() -> None:
    node: Node | None = None

    class Eval(PollEvaluator):
        def __init__(self, **options):
            super().__init__(**options)
            self.refused = False

        def submit(self, request, problem):
            if int(request.request_id) == 3 and not self.refused:
                self.refused = True
                raise ValueError("second request failed")
            return super().submit(request, problem)

        def collect(self, handle, *, wait=True):
            if int(handle.request_id) == 2 and not release:
                return []
            return super().collect(handle, wait=wait)

        def _result(self, request, ids, problem, fidelity):
            return super()._result(
                request, ids, problem, int(request.metadata.get("variant", 0))
            )

    release = False

    def plan(ids: np.ndarray, progress: Any) -> EvaluationPlan:
        if progress.step == 0:
            return EvaluationPlan.of(ids[:1])
        if progress.step == 1:
            assert node is not None
            return EvaluationPlan(
                requests=(
                    PlannedEvaluation(
                        candidate_ids=ids[:1],
                        metadata={"variant": len(node.proposed) != 2},
                    ),
                    PlannedEvaluation(candidate_ids=ids[1:]),
                )
            )
        return EvaluationPlan.of(ids[:1])

    node = Node(n=2, plan_factory=plan)
    evaluator = Eval(delay=0)
    runtime = _make(node, evaluator, max_pending=2)
    try:
        _to_step(runtime, 1)
        with pytest.raises(ValueError, match="second request failed"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.cancelled == [2]
        assert runtime.ledger.outstanding() == 2
        plan_entry = next(
            entry for entry in runtime.optimization.plans if entry.step == 1
        )
        assert plan_entry.ticket is not None
        assert plan_entry.ticket.request_ids == (4, 3)
    finally:
        runtime.close()


def test_a_mixed_adoption_keeps_only_the_replacing_value() -> None:
    node: Node | None = None

    class Eval(PollEvaluator):
        def __init__(self, **options):
            super().__init__(**options)
            self.refused = False

        def submit(self, request, problem):
            if int(request.request_id) == 3 and not self.refused:
                self.refused = True
                raise ValueError("second request failed")
            return super().submit(request, problem)

        def collect(self, handle, *, wait=True):
            if int(handle.request_id) == 2 and not release:
                return []
            return super().collect(handle, wait=wait)

        def _result(self, request, ids, problem, fidelity):
            return super()._result(
                request, ids, problem, int(request.metadata.get("variant", 0))
            )

    release = False

    def plan(ids: np.ndarray, progress: Any) -> EvaluationPlan:
        if progress.step == 0:
            return EvaluationPlan.of(ids[:1])
        if progress.step == 1:
            assert node is not None
            return EvaluationPlan(
                requests=(
                    PlannedEvaluation(
                        candidate_ids=ids[:1],
                        metadata={"variant": len(node.proposed) != 2},
                    ),
                    PlannedEvaluation(candidate_ids=ids[1:]),
                )
            )
        return EvaluationPlan.of(ids[:1])

    node = Node(n=2, plan_factory=plan)
    evaluator = Eval(delay=0)
    runtime = _make(node, evaluator, max_pending=2)
    try:
        _to_step(runtime, 1)
        with pytest.raises(ValueError, match="second request failed"):
            runtime.step()
        node.fail_on_propose[3] = ValueError("intermediate proposal failed")
        with pytest.raises(ValueError, match="intermediate"):
            runtime.step()
        release = True
        assert runtime.step() is StepStatus.ADVANCED
        _to_step(runtime, 3)
        values = [
            float(np.asarray(value).reshape(-1)[0])
            for value in runtime.optimization.published.archive.get_array("f")[
                : len(runtime.optimization.published.archive)
            ]
        ]
        physical = {
            int(update.request_id): float(np.asarray(update.result.f).reshape(-1)[0])
            for update in evaluator.updates
            if update.result is not None
        }
        assert physical[4] in values
        assert physical[2] not in values
        assert physical[1] in values
    finally:
        runtime.close()


class _OneShot(Node):
    """A node that raises on chosen delivery calls, once each."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.calls = 0
        self.shots: dict[int, BaseException] = {}

    def apply_results(self, results, population, archive, *, progress, comparator=None):
        self.calls += 1
        if self.calls in self.shots:
            raise self.shots.pop(self.calls)
        return super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )


def _replay_twice(shots: dict[int, BaseException]) -> tuple[dict[str, Any], list[Any]]:
    node = _OneShot(n=3, completion="partial_allowed")
    node.shots = dict(shots)
    evaluator = PollEvaluator(delay=0)
    evaluator.default_script = ["partial", "silent", "complete"]
    runtime = _make(node, evaluator, seed=5)
    raised = 0
    try:
        for _ in range(60):
            try:
                status = runtime.step()
            except RuntimeError:
                raised += 1
                continue
            if status is StepStatus.FINISHED or runtime.optimization.step_index >= 3:
                break
        published = _published(runtime)
        return (
            {
                "published": published,
                "submitted": len(evaluator.submitted),
                "charged": runtime.ledger.charged,
                "raised": raised,
            },
            [
                (a["plan"], a["final"], a["arrived"], a["evaluated"])
                for a in node.applied
            ],
        )
    finally:
        runtime.close()


def test_two_failures_in_a_row_replay_the_poll_groups() -> None:
    base, _ = _replay_twice({})
    injected, _ = _replay_twice({3: RuntimeError("a"), 4: RuntimeError("b")})
    assert injected["raised"] == 2
    assert injected["published"] == base["published"]
    assert injected["submitted"] == base["submitted"]
    assert injected["charged"] == base["charged"]


class _Gate(Node):
    """A node that refuses one plan once, with a stop that closes the gate."""

    raise_plan: int | None = None

    def __init__(self) -> None:
        super().__init__(n=1)
        self.refusals: list[int] = []

    def apply_results(self, results, population, archive, *, progress, comparator=None):
        super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )
        if results.predictions == self.raise_plan:
            self.refusals.append(1)
            if len(self.refusals) == 1:
                raise RuntimeError("b refused")


def _gate_run(holds: dict[int, int], stop_step: int, raise_plan: int | None = None):
    node = _Gate()
    node.raise_plan = raise_plan
    evaluator = PollEvaluator(delay=0)
    for request_id, polls in holds.items():
        evaluator.hold[request_id] = polls
    runtime = _make(
        node,
        evaluator,
        max_pending=3,
        termination=lambda observation: observation.step >= stop_step,
    )
    return node, evaluator, runtime


def test_a_delivery_with_the_gate_closed_publishes_without_advancing() -> None:
    node, _, runtime = _gate_run({2: 3, 3: 6, 4: 99}, 3)
    try:
        for _ in range(4):
            assert runtime.step() is StepStatus.ADVANCED
        status = None
        while len(node.applied) < 2:
            status = runtime.step()
        assert status is StepStatus.WAITING
        assert runtime.optimization.step_index == 4
        assert runtime.optimization.open_step is None
        assert runtime.ledger._published_mark == 3
        assert 4 not in runtime.optimization._memory
        assert [entry["plan"] for entry in node.applied] == [0, 1]
    finally:
        runtime.close()


def test_a_stop_does_not_block_a_delivery_already_due() -> None:
    node, _, runtime = _gate_run({2: 3, 3: 3, 4: 99}, 3)
    try:
        for _ in range(4):
            assert runtime.step() is StepStatus.ADVANCED
        status = None
        while len(node.applied) < 2:
            status = runtime.step()
        assert status is StepStatus.WAITING
        assert [entry["plan"] for entry in node.applied] == [0, 1, 2]
        assert runtime.optimization.step_index == 4
        assert runtime.optimization.open_step is None
    finally:
        runtime.close()


def test_a_rollback_forgets_the_stop_of_its_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver_module.OptimizationState
    failing = [False]

    def building(**kwargs: Any) -> Any:
        if failing[0]:
            failing[0] = False
            raise RuntimeError("the observation build failed")
        return real(**kwargs)

    monkeypatch.setattr(driver_module, "OptimizationState", building)
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=1, hard_max_fe=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        failing[0] = True
        with pytest.raises(RuntimeError, match="observation build failed"):
            runtime.step()
        assert runtime.optimization._stop_cause is None
        assert runtime.optimization.finish_reason is None
        assert runtime.optimization.open_step is None
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
    finally:
        monkeypatch.setattr(driver_module, "OptimizationState", real)
        runtime.close()


def test_a_refilling_run_cannot_keep_the_rows_of_a_failed_trial() -> None:
    with pytest.raises(ConfigurationError, match="failed_trial_results"):
        _runtime_configured(
            ScriptedOptimizer(strategy=Node(n=1)),
            _problem(),
            PollEvaluator(),
            max_pending=2,
            failed_trial_results="budget",
        )


# ------------------------------------------------------------ retries and closing


class _InterruptedEvaluator(PollEvaluator):
    """Interrupt the cancellation of the first chunk of a split plan."""

    def __init__(self, *, delay: int) -> None:
        super().__init__(delay=delay)
        self.interrupted = False

    def supports_batch_rollback(self) -> bool:
        return True

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if int(request.request_id) == 3 and not self.interrupted:
            raise ValueError("the second chunk could not be submitted")
        return super().submit(request, problem)

    def cancel(self, handle: EvaluationHandle) -> bool:
        if int(handle.request_id) == 2 and not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt("interrupted while cancelling")
        return super().cancel(handle)


def test_a_retry_proposes_when_a_wave_interrupt_leaves_one_slot() -> None:
    evaluator = _InterruptedEvaluator(delay=10)
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step == 0 else ids
        ),
    )
    runtime = _make(node, evaluator, max_pending=2, on_failure="skip")
    try:
        _to_step(runtime, 1)
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.ledger.outstanding() == 1
        assert runtime.optimization._refill_capacity() == 1
        assert runtime.ledger.fatal is False
        assert runtime.step() is StepStatus.ADVANCED
        assert node.proposed == [0, 1, 1]
    finally:
        runtime.close()


def test_a_retry_proposes_when_no_capacity_is_free() -> None:
    evaluator = PollEvaluator(delay=10)
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step == 0 else ids
        ),
    )
    runtime = _make(node, evaluator, max_pending=2)
    payloads = runtime.optimization._refill_payloads
    may_propose = _Optimization._may_propose
    capacity: list[int] = []

    def recording(self: _Optimization, trial: Any) -> bool:
        capacity.append(self._refill_capacity())
        return may_propose(self, trial)

    failure = RuntimeError("the preparation failed")

    def failing(trial: Any) -> Any:
        raise failure

    try:
        _to_step(runtime, 1)
        runtime.optimization._refill_payloads = failing
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is failure
        assert runtime.ledger.outstanding() == runtime.ledger.max_pending
        assert runtime.optimization._refill_capacity() == 0
        assert runtime.ledger.charged == 3
        submitted = len(evaluator.submitted)
        runtime.optimization._refill_payloads = payloads
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_Optimization, "_may_propose", recording)
            assert runtime.step() is StepStatus.ADVANCED
        assert capacity[-1] == 0
        assert len(evaluator.submitted) == submitted
        assert runtime.ledger.charged == 3
        assert node.proposed == [0, 1, 1]
    finally:
        runtime.optimization._refill_payloads = payloads
        runtime.close()


def test_a_retry_keeps_the_limit_of_the_attempt_that_proposed() -> None:
    evaluator = _InterruptedEvaluator(delay=10)
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step == 0 else ids
        ),
    )
    runtime = _make(node, evaluator, max_pending=2, hard_max_fe=3, on_failure="skip")
    try:
        _to_step(runtime, 1)
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.ledger.charged == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert node.proposed == [0, 1, 1]
    finally:
        runtime.close()


def test_a_closing_step_releases_the_records_a_failed_attempt_left() -> None:
    release = False

    class Holding(PollEvaluator):
        def submit(
            self, request: EvaluationRequest, problem: Problem
        ) -> EvaluationHandle:
            if int(request.request_id) == 4:
                raise ValueError("the second chunk of the step failed")
            return super().submit(request, problem)

        def collect(
            self, handle: EvaluationHandle, *, wait: bool = True
        ) -> list[EvaluationUpdate]:
            request_id = int(handle.request_id)
            if request_id == 2 and not release:
                return []
            if request_id == 3:
                return []
            return super().collect(handle, wait=wait)

    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step < 2 else ids
        ),
    )
    evaluator = Holding(delay=0)
    runtime = _make(node, evaluator, max_pending=3)
    try:
        _to_step(runtime, 2)
        with pytest.raises(ValueError):
            runtime.step()
        node.fail_on_propose[len(node.proposed) + 1] = ValueError("second attempt")
        with pytest.raises(ValueError):
            runtime.step()
        release = True
        object.__setattr__(node, "n", 0)
        object.__setattr__(node, "plan_factory", lambda ids, progress: EvaluationPlan())
        assert _step_until(runtime, StepStatus.FINISHED)[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert evaluator.cancelled
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


# ------------------------------------------------- waiting and external work


def test_a_refill_declaration_without_a_pending_limit_waits_like_one_trial() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=2))
    try:
        assert not runtime.optimization._refilling_run
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.WAITING
        assert runtime.optimization.step_index == 1
        assert runtime.optimization.open_step == 1
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 2
        assert runtime.optimization.plans == ()
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def test_a_pending_write_waits_for_the_next_trial_after_a_refill_wait() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=2), max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        assert runtime.optimization.open_step is not None
        node.recorder.pending.value = 7
        assert runtime._records
        assert node.recorder.value == 0
        for _ in range(20):
            if runtime.optimization.open_step is None:
                break
            runtime.step()
            assert node.recorder.value == 0
        assert runtime.optimization.open_step is None
        assert node.recorder.value == 0
        runtime.step()
        assert node.recorder.value == 7
    finally:
        runtime.close()


def test_a_refill_wait_sleeps_between_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr(driver_module, "time", SimpleNamespace(sleep=slept.append))
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=3), max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.step() is StepStatus.ADVANCED
        slept.clear()
        assert runtime.step() is StepStatus.WAITING
        assert slept == [0.001]
    finally:
        monkeypatch.undo()
        runtime.close()


# ------------------------------------------------------- repeated deliveries


def test_a_repeated_plan_refills_after_a_silent_poll() -> None:
    node = Node(
        n=1,
        plan_factory=lambda ids, progress: (
            _replicated_plan(ids) if progress.step == 1 else EvaluationPlan.of(ids)
        ),
    )
    evaluator = PollEvaluator(delay=0)
    evaluator.hold = {2: 2, 3: 2}
    runtime = _make(node, evaluator, max_pending=3)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 2
        plan = next(entry for entry in runtime.optimization.plans if entry.step == 1)
        assert plan.replicate and not plan.complete
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 3
        assert node.proposed[:3] == [0, 1, 2]
        for _ in range(30):
            if [entry for entry in node.applied if entry["plan"] == 1]:
                break
            runtime.step()
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 1
    finally:
        runtime.close()


def test_a_stop_keeps_delivering_a_plan_that_is_still_outstanding() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=1)
    evaluator.hold = {3: 4}
    runtime = _make(
        node,
        evaluator,
        max_pending=2,
        termination=lambda observation: len(node.applied) >= 2,
    )
    try:
        statuses = []
        for _ in range(40):
            status = runtime.step()
            statuses.append(status)
            if status is StepStatus.FINISHED:
                break
        assert StepStatus.FINISHED in statuses
        assert statuses[-1] is StepStatus.FINISHED
        assert len([entry for entry in node.applied if entry["plan"] == 1]) == 1
        assert len([entry for entry in node.applied if entry["plan"] == 2]) == 1
        assert node.applied[0]["plan"] == 0
        stops = [entry for entry in node.applied if entry["plan"] == 1]
        assert stops[0]["step"] == 3
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


# ------------------------------------------------------- delivery contents


def test_a_delivery_carries_the_state_of_its_proposal() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=1), max_pending=2)
    try:
        _to_step(runtime, 3)
        assert node.applied
        for entry in node.applied:
            assert entry["plan_state"]["step"] == entry["plan"]
    finally:
        runtime.close()


def test_a_delivery_reports_the_rows_charged_at_its_trial_begin() -> None:
    node = Node(n=1)
    runtime = _make(node, PollEvaluator(delay=1), max_pending=2)
    try:
        for _ in range(30):
            begins = runtime.optimization.open_step is None
            charged = runtime.ledger.charged
            before = len(node.applied)
            runtime.step()
            if begins and len(node.applied) > before:
                assert node.applied[before]["fe"] == charged
        assert node.applied
    finally:
        runtime.close()


def test_a_publication_reads_the_arrival_a_refused_request_queued() -> None:
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step == 0 else ids
        ),
    )
    runtime = _make(node, PollEvaluator(delay=0), max_pending=2, hard_max_fe=2)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        for _ in range(40):
            status = runtime.step()
            if runtime.optimization.open_step is None:
                assert runtime.ledger.rewind() == []
                assert runtime.ledger.pending_arrivals() == 0
            if status is StepStatus.FINISHED:
                break
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert [entry["plan"] for entry in node.applied] == [0, 1]
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()


def test_a_rollback_restores_the_undelivered_arrivals_of_a_plan() -> None:
    node = Node(n=2)
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, max_pending=1)
    try:
        _to_step(runtime, 2)
        plan = next(entry for entry in runtime.optimization.plans if entry.step == 1)
        assert plan.ticket is not None
        assert len(plan.ticket.requests) == 2
        for _ in range(20):
            if plan.arrivals:
                break
            runtime.step()
        assert plan.arrivals
        error = RuntimeError("the delivery refused")
        node.pending.fail_on_apply = {len(node.applied) + 1: error}
        with pytest.raises(RuntimeError) as raised:
            for _ in range(20):
                runtime.step()
        assert raised.value is error
        assert plan.arrivals
        node.pending.fail_on_apply = {}
        for _ in range(30):
            if [entry for entry in node.applied if entry["plan"] == 1]:
                break
            runtime.step()
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert len(delivers[0]["evaluated"]) == 2
    finally:
        runtime.close()


def test_a_rollback_restores_the_fold_of_a_repeated_plan() -> None:
    node = Node(n=1, plan_factory=lambda ids, progress: _replicated_plan(ids))
    runtime = _make(node, PollEvaluator(delay=0), max_pending=3)
    try:
        _to_step(runtime, 2)
        plan = next(entry for entry in runtime.optimization.plans if entry.step == 1)
        assert plan.replicate
        error = RuntimeError("the delivery refused")
        archived = _rows(runtime.optimization.published.archive)["id"]
        node.pending.fail_on_apply = {2: error}
        with pytest.raises(RuntimeError) as raised:
            for _ in range(20):
                runtime.step()
        assert raised.value is error
        assert _rows(runtime.optimization.published.archive)["id"] == archived
        node.pending.fail_on_apply = {}
        for _ in range(30):
            if [entry for entry in node.applied if entry["plan"] == 1]:
                break
            runtime.step()
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 1
        values = np.asarray(delivers[0]["f"], dtype=np.float64)
        assert np.isfinite(values).all()
    finally:
        runtime.close()


# ------------------------------------------------------- promotion values


def test_a_promotion_plan_writes_its_combined_values_once() -> None:
    node = Promoting(n=2)
    evaluator = PollEvaluator(delay=0)
    evaluator.advantage = -100.0
    runtime = _make(node, evaluator, seed=47)
    try:
        _to_step(runtime, 2)
        low, high = (items[0] for items in _promotions(evaluator))
        low_update = _last_update(evaluator, int(low.request_id))
        high_update = _last_update(evaluator, int(high.request_id))
        combined = _combine_plan_updates(
            _promotion_records([low, high]),
            {
                int(low.request_id): [low_update],
                int(high.request_id): [high_update],
            },
            high_update,
        )
        positions = {
            int(candidate): row for row, candidate in enumerate(combined.candidate_ids)
        }
        assert combined.result is not None
        for name in ("population", "archive"):
            collection = getattr(runtime.optimization.published, name)
            identifiers = np.asarray(collection.get_array("id")[: len(collection)])
            values = np.asarray(collection.get_array("f")[: len(collection)])
            cvs = np.asarray(collection.get_array("cv")[: len(collection)])
            from saealib.execution._derivation import aggregate_violations

            source_population = runtime.optimization.published.population
            source_ids = list(source_population.get_array("id"))
            source_x = np.asarray(source_population.get_array("x"), dtype=float)
            combined_x = np.asarray(
                [
                    source_x[source_ids.index(int(cid))]
                    for cid in combined.candidate_ids
                ],
                dtype=float,
            )
            expected_cv = aggregate_violations(
                None,
                runtime.optimization.problem.constraints,
                combined.result.g,
                combined_x,
            )
            for candidate, row in positions.items():
                found = np.flatnonzero(identifiers == candidate)
                assert len(found) == 1
                np.testing.assert_allclose(values[found[0]], combined.result.f[row])
                np.testing.assert_allclose(cvs[found[0]], expected_cv[row])
        pareto = runtime.optimization.published.pareto_archive
        identifiers = np.asarray(pareto.get_array("id")[: len(pareto)])
        values = np.asarray(pareto.get_array("f")[: len(pareto)])
        assert len(identifiers) == 1
        promoted = int(high.candidate_ids[0])
        row = positions[promoted]
        np.testing.assert_allclose(values[0], combined.result.f[row])
        assert int(identifiers[0]) == promoted
        assert float(combined.result.f[row][0]) < 0.0
    finally:
        runtime.close()


def test_a_promotion_plan_is_not_delivered_before_it_is_complete() -> None:
    node = Promoting()
    node.completion = "partial_allowed"
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=53)
    try:
        for _ in range(40):
            runtime.step()
            delivers = [entry for entry in node.applied if entry["plan"] == 1]
            if delivers:
                break
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 2
        assert len(_promotions(evaluator)[1]) == 1
    finally:
        runtime.close()


def test_the_promoted_rows_follow_the_selection_order() -> None:
    node = Promoting(n=3, promotion_count=2)
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, seed=59)
    try:
        _to_step(runtime, 2)
        low, high = (items[0] for items in _promotions(evaluator))
        low_update = _last_update(evaluator, int(low.request_id))
        order = np.argsort(require(low_update.result).f[:, 0], kind="stable")[:2]
        expected = np.asarray(low_update.candidate_ids, dtype=np.int64)[order]
        np.testing.assert_array_equal(high.candidate_ids, expected)
        assert len(np.unique(high.candidate_ids)) == 2
    finally:
        runtime.close()


@allows_skipped_evaluation
def test_a_promotion_uses_the_last_usable_low_update() -> None:
    node = Promoting(n=2)
    evaluator = PollEvaluator(delay=0)
    evaluator.script[2] = ["partial", "fail", "complete"]
    runtime = _make(node, evaluator, seed=61, on_failure="skip")
    try:
        _to_step(runtime, 2)
        lows, highs = _promotions(evaluator)
        assert len(lows) == 1
        assert len(highs) == 1
        assert highs[0].metadata["promotion_of"] == int(lows[0].request_id)
        usable = _last_update(evaluator, int(lows[0].request_id))
        assert usable.status is EvaluationStatus.PARTIAL
        np.testing.assert_array_equal(highs[0].candidate_ids, usable.candidate_ids)
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert len(delivers[0]["evaluated"]) == 1
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "terminal", [EvaluationStatus.FAILED, EvaluationStatus.CANCELLED]
)
def test_a_terminal_high_request_delivers_the_low_values_once(
    terminal: EvaluationStatus,
) -> None:
    class Terminal(PollEvaluator):
        def collect(
            self, handle: EvaluationHandle, *, wait: bool = True
        ) -> list[EvaluationUpdate]:
            request, _ = handle.backend_token
            if "promotion_of" in request.metadata:
                sequence = handle._acknowledged_sequence + 1
                handle._delivered_sequence = sequence
                return [
                    EvaluationUpdate(
                        request.request_id,
                        terminal,
                        np.asarray(request.candidate_ids, dtype=np.int64),
                        None,
                        EvaluationErrorInfo("Unavailable", "the high request ended"),
                        sequence,
                    )
                ]
            return super().collect(handle, wait=wait)

    node = Promoting()
    evaluator = Terminal(delay=0)
    runtime = _make(node, evaluator, seed=67)
    try:
        _to_step(runtime, 2)
        low, _high = (items[0] for items in _promotions(evaluator))
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert len(delivers[0]["evaluated"]) == 2
        expected = require(
            _last_update(evaluator, int(low.request_id)).result
        ).f.tolist()
        assert delivers[0]["f"] == expected
    finally:
        runtime.close()


def test_a_failed_continuation_is_not_issued_again() -> None:
    attempted: list[int] = []

    class Refusing(PollEvaluator):
        def submit(
            self, request: EvaluationRequest, problem: Problem
        ) -> EvaluationHandle:
            if "promotion_of" in request.metadata:
                attempted.append(int(request.request_id))
                raise ValueError("the high request was refused")
            return super().submit(request, problem)

    node = Promoting()
    runtime = _make(node, Refusing(delay=0), seed=71)
    try:
        _to_step(runtime, 1)
        node.fail_on_apply[2] = ValueError("the fallback delivery failed")
        with pytest.raises(ValueError):
            runtime.step()
        node.fail_on_apply.clear()
        tickets = runtime.ledger._next_ticket_id
        _to_step(runtime, 2)
        assert attempted == [3]
        assert runtime.ledger._next_ticket_id == tickets + 1
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert len(delivers[0]["evaluated"]) == 2
    finally:
        runtime.close()


def test_a_failed_step_delivers_nothing_before_its_retry_evaluates_the_request() -> (
    None
):
    node = Node(n=1)
    evaluator = PollEvaluator(delay=1)
    runtime = _make(node, evaluator, max_pending=1)
    try:
        _to_step(runtime, 1)
        evaluator.fail_submit = ValueError("the own request failed")
        with pytest.raises(ValueError):
            runtime.step()
        assert [entry["plan"] for entry in node.applied] == [0]
        assert runtime.step() is StepStatus.ADVANCED
        proposed = node.log.index(("propose", 1, 1))
        for index, entry in enumerate(node.log):
            if entry[0] == "deliver" and entry[1] == 1:
                assert index > proposed
        _to_step(runtime, 3)
        delivers = [entry for entry in node.applied if entry["plan"] == 1]
        assert len(delivers) == 1
        assert delivers[0]["final"] is True
        assert delivers[0]["evaluated"] == [1]
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_an_empty_refill_proposal_finishes_in_the_same_call() -> None:
    class Empty(Node):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            if not progress.step:
                return super().propose(
                    population,
                    archive,
                    progress=progress,
                    limit=limit,
                    comparator=comparator,
                )
            return Proposal(candidates=population.empty_like())

    node = Empty(n=1)
    runtime = _make(node, PollEvaluator(delay=0), max_pending=2)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.step_index == 1
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.optimization.plans == ()
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


# ------------------------------------------------------------------- close


def test_a_close_requested_by_the_continuation_submission_stops_the_run() -> None:
    holder: dict[str, _Runtime] = {}

    class Closing(PollEvaluator):
        def submit(
            self, request: EvaluationRequest, problem: Problem
        ) -> EvaluationHandle:
            if "promotion_of" in request.metadata:
                holder["runtime"].close()
            return super().submit(request, problem)

    node = Promoting()
    runtime = _make(node, Closing(delay=0))
    holder["runtime"] = runtime
    try:
        with pytest.raises(ConfigurationError):
            _to_step(runtime, 2)
        assert runtime.closed
    finally:
        runtime.close()


@pytest.mark.parametrize("closing", [True, False])
def test_a_collect_failure_follows_the_close_request_of_the_evaluator(
    closing: bool,
) -> None:
    original = ValueError("the collector raised")
    trigger = [False]
    holder: dict[str, _Runtime] = {}

    class Failing(PollEvaluator):
        def collect(
            self, handle: EvaluationHandle, *, wait: bool = True
        ) -> list[EvaluationUpdate]:
            if int(handle.request_id) == 2 and trigger[0]:
                if closing:
                    holder["runtime"].close()
                raise original
            return super().collect(handle, wait=wait)

    node = Node(n=1)
    runtime = _make(node, Failing(delay=0), max_pending=1)
    holder["runtime"] = runtime
    try:
        _to_step(runtime, 2)
        before = _published(runtime)
        trigger[0] = True
        if closing:
            with pytest.raises(ConfigurationError):
                runtime.step()
            assert runtime.closed
        else:
            with pytest.raises(ValueError) as raised:
                runtime.step()
            assert raised.value is original
            assert runtime.optimization.open_step == 2
        assert _published(runtime) == before
    finally:
        trigger[0] = False
        runtime.close()


# ------------------------------------------------------- single-trial paths


def test_a_single_trial_budget_run_prunes_the_released_plan_after_publication() -> None:
    from test_driver import ScriptedEvaluator, Strategy
    from test_driver import _make as make_single

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
    node = Strategy(n=4, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = make_single(node, evaluator, seed=73, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.plans == ()
        assert runtime.optimization.orphan_ids(0)
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def test_publications_leave_no_arrival_unread_in_failed_and_closing_trials() -> None:
    node = Node(n=1)
    node.fail_on_propose = {3: ValueError("the third proposal failed")}
    runtime = _make(
        node,
        PollEvaluator(delay=0),
        max_pending=2,
        termination=lambda observation: len(node.applied) >= 3,
    )
    try:
        for _ in range(60):
            try:
                status = runtime.step()
            except ValueError:
                continue
            if runtime.optimization.open_step is None:
                assert runtime.ledger.rewind() == []
                assert runtime.ledger.pending_arrivals() == 0
            if status is StepStatus.FINISHED:
                break
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


def test_a_plan_failure_after_a_terminal_publication_keeps_finished_and_ends() -> None:
    node = Node(n=1)
    runtime = _make(
        node,
        PollEvaluator(delay=2),
        max_pending=1,
        termination=lambda observation: observation.step >= 1,
    )
    error = RuntimeError("terminal plan observer")
    delivered: list[tuple[int, str | None, bool]] = []
    ended: list[str | None] = []

    def plan(event: Any) -> None:
        delivered.append(
            (
                event_context(event).step,
                event_context(event).finish_reason,
                runtime.optimization.finished,
            )
        )
        raise error

    runtime.callbacks.register(PostEvaluationEvent, plan)
    runtime.callbacks.register(
        RunEndEvent, lambda event: ended.append(event_context(event).finish_reason)
    )
    try:
        raised_error: RuntimeError | None = None
        for _ in range(30):
            try:
                status = runtime.step()
            except RuntimeError as raised:
                raised_error = raised
                break
            assert status is not StepStatus.FINISHED
        assert raised_error is error
        assert delivered == [(1, "termination", True)]
        assert ended == ["termination"]
        assert runtime.optimization.finished is True
        assert runtime.optimization.finish_reason == "termination"
        applied = len(node.applied)
        assert runtime.step() is StepStatus.FINISHED
        assert ended == ["termination"]
        assert len(node.applied) == applied
    finally:
        runtime.close()


def test_a_refill_plan_whose_record_never_arrives_stays_undelivered() -> None:
    node = Node(n=1)
    evaluator = PollEvaluator(delay=0)
    runtime = _make(node, evaluator, max_pending=1)
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        evaluator.hold = {2: 100}
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.step_index == 2
        for _ in range(10):
            assert runtime.step() is StepStatus.WAITING
            assert runtime.optimization.step_index == 2
        assert [entry["plan"] for entry in node.applied] == [0]
        pending = [entry for entry in runtime.optimization.plans if entry.step == 1]
        assert len(pending) == 1
        assert pending[0].records
        assert runtime.ledger.rewind() == []
    finally:
        runtime.close()


# ------------------------------------------------- stop condition and observation


def test_a_stop_condition_stops_refilling_and_delivers_every_published_plan() -> None:
    node = Node(n=1)
    proposals_at_stop: list[int] = []

    def condition(observation: Any) -> bool:
        if observation.step >= 2:
            proposals_at_stop.append(len(node.proposed))
            return True
        return False

    class Staggered(PollEvaluator):
        def submit(self, request: EvaluationRequest, problem: Problem) -> Any:
            handle = super().submit(request, problem)
            self.waiting[int(request.request_id)] = 3 * len(self.submitted)
            return handle

    runtime = _make(node, Staggered(), max_pending=3, termination=condition)
    try:
        rows: list[tuple[StepStatus, bool, int, int]] = []
        for _ in range(200):
            before = runtime.optimization.observation
            status = runtime.step()
            after = runtime.optimization.observation
            rows.append((status, after is not before, after.step, after.gen))
            if status is StepStatus.WAITING:
                assert runtime.optimization.waiting_on == "evaluations"
            if status is StepStatus.FINISHED:
                break
        assert rows[-1][0] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.observation.finish_reason == "termination"
        assert len(node.proposed) == proposals_at_stop[0] == 3
        assert sorted(entry["plan"] for entry in node.applied) == node.proposed
        assert runtime.ledger.outstanding() == 0
        assert runtime.optimization.waiting_on is None
        delivery_only = [row for row in rows if row[0] is StepStatus.WAITING and row[1]]
        assert delivery_only
        assert all(step == 2 and gen == 2 for _, _, step, gen in delivery_only)
        for status, _, step, gen in rows:
            if status is StepStatus.ADVANCED:
                assert gen == step
    finally:
        runtime.close()


def test_run_on_a_refilling_run_returns_the_stopped_observation() -> None:
    node = Node(n=1)
    runtime = _make(
        node,
        PollEvaluator(delay=2),
        max_pending=2,
        termination=lambda observation: observation.step >= 3,
    )
    try:
        yielded = [observation.step for observation in _bounded(runtime.iterate())]
        assert yielded == [0, 1, 2, 3]
        final = runtime.optimization.observation
        assert final.finish_reason == "termination"
        assert final.step == 3
        assert final.fe == runtime.ledger.charged
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def _bounded(iterator: Any, cap: int = 200) -> Any:
    for _ in range(cap):
        try:
            yield next(iterator)
        except StopIteration:
            return
    raise AssertionError("the run did not finish")


def test_a_stopped_refilling_run_reports_each_delivery_and_ends_once() -> None:
    node = Node(n=1)

    class Staggered(PollEvaluator):
        def submit(self, request: EvaluationRequest, problem: Problem) -> Any:
            handle = super().submit(request, problem)
            self.waiting[int(request.request_id)] = 3 * len(self.submitted)
            return handle

    runtime = _make(
        node,
        Staggered(),
        max_pending=3,
        termination=lambda observation: observation.step >= 2,
    )
    events: list[tuple[str, int, Any]] = []
    for kind in (
        RunStartEvent,
        GenerationStartEvent,
        PostEvaluationRequestEvent,
        PostEvaluationEvent,
        GenerationEndEvent,
        RunEndEvent,
    ):
        runtime.callbacks.register(
            kind,
            lambda event, kind=kind: events.append(
                (
                    kind.__name__,
                    event_context(event).step,
                    require(event.candidate_ids).tolist()
                    if isinstance(event, PostEvaluationEvent)
                    else None,
                )
            ),
        )
    try:
        assert _step_until(runtime, StepStatus.FINISHED, cap=200)[-1] is (
            StepStatus.FINISHED
        )

        assert [name for name, _, _ in events] == [
            "PostEvaluationRequestEvent",
            "RunStartEvent",
            "GenerationStartEvent",
            "GenerationEndEvent",
            "GenerationStartEvent",
            "GenerationEndEvent",
            "PostEvaluationEvent",
            "PostEvaluationRequestEvent",
            "PostEvaluationEvent",
            "PostEvaluationRequestEvent",
            "RunEndEvent",
        ]
        delivered = [ids for name, _, ids in events if name == "PostEvaluationEvent"]
        assert delivered == [entry["ids"] for entry in node.applied[1:]]
        assert events[-1][1] == 2
        assert runtime.optimization.observation.finish_reason == "termination"
    finally:
        runtime.close()


def test_an_empty_refilling_proposal_counts_its_reported_generations() -> None:
    class EmptyAfterInitialization(Node):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            if not progress.step:
                return super().propose(
                    population,
                    archive,
                    progress=progress,
                    limit=limit,
                    comparator=comparator,
                )
            return Proposal(candidates=population.empty_like(), generations=7)

    runtime = _make(
        EmptyAfterInitialization(n=1), PollEvaluator(delay=0), max_pending=2
    )
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        assert runtime.optimization.observation.gen == 0

        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.optimization.observation.gen == 7
    finally:
        runtime.close()


@pytest.mark.parametrize("sizes", [[1, 2, 1], [1, 0, 1]])
def test_a_failed_refill_publication_keeps_the_records_a_retry_adopts(
    monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> None:
    real = driver_module.OptimizationState
    failures = [0]

    def building(**kwargs: Any) -> Any:
        if failures[0]:
            failures[0] -= 1
            raise RuntimeError("observation build")
        return real(**kwargs)

    drawn: list[int] = []

    class Varying(Node):
        def _proposal(
            self, population: Population, progress: Progress, limit: int | None
        ) -> Proposal:
            size = drawn.pop(0) if drawn else 1
            if size == 0:
                self.proposed.append(progress.step)
                return Proposal(candidates=population.empty_like(capacity=0))
            self.n = size
            return super()._proposal(population, progress, limit)

    monkeypatch.setattr(driver_module, "OptimizationState", building)
    node = Varying(n=1)
    runtime = _make(node, PollEvaluator(delay=5), max_pending=4)
    try:
        _to_step(runtime, 1)
        drawn.extend(sizes)
        failures[0] = 2
        for _ in range(2):
            with pytest.raises(RuntimeError, match="observation build"):
                runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        for _ in range(60):
            if any(entry["plan"] == 1 for entry in node.applied):
                break
            runtime.step()

        (step_one,) = [entry for entry in node.applied if entry["plan"] == 1]
        assert step_one["evaluated"] == step_one["ids"]
        assert not np.isnan(step_one["f"]).any()
        archived = runtime.optimization.published.archive.get_array("id")[
            : len(runtime.optimization.published.archive)
        ].tolist()
        assert set(step_one["ids"]) <= set(archived)
    finally:
        runtime.close()


def test_a_draining_run_does_not_consult_the_stop_condition_again() -> None:
    node = Node(n=1)
    calls: list[tuple[int, int]] = []

    def condition(observation: Any) -> bool:
        calls.append((observation.step, len(node.applied)))
        return observation.step >= 2

    class Staggered(PollEvaluator):
        def submit(self, request: EvaluationRequest, problem: Problem) -> Any:
            handle = super().submit(request, problem)
            self.waiting[int(request.request_id)] = 2 + 4 * len(self.submitted)
            return handle

    runtime = _make(node, Staggered(delay=0), max_pending=3, termination=condition)
    try:
        statuses = _step_until(runtime, StepStatus.FINISHED, cap=200)

        assert statuses[-1] is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert calls == [(0, 1), (1, 1), (2, 1)]
        assert len(node.applied) == 3
        assert calls[-1][1] < len(node.applied)
    finally:
        runtime.close()


@pytest.mark.parametrize("hard_max_fe", [None, 3])
def test_a_retry_before_the_stop_adopts_its_plan_without_charging_again(
    monkeypatch: pytest.MonkeyPatch, hard_max_fe: int | None
) -> None:
    real = driver_module.OptimizationState
    failing = [False]

    def building(**kwargs: Any) -> Any:
        if failing[0]:
            failing[0] = False
            raise RuntimeError("observation build")
        return real(**kwargs)

    class Delayed(PollEvaluator):
        def __init__(self) -> None:
            super().__init__(delay=0)
            self.delays = [0, 1, 5, 5]

        def submit(self, request: EvaluationRequest, problem: Problem) -> Any:
            index = len(self.submitted)
            self.delay = self.delays[index] if index < len(self.delays) else 0
            return super().submit(request, problem)

    monkeypatch.setattr(driver_module, "OptimizationState", building)
    node = Node(n=1)
    runtime = _make(
        node,
        Delayed(),
        max_pending=4,
        hard_max_fe=hard_max_fe,
        termination=lambda observation: observation.step >= 2,
    )
    try:
        _step_until(runtime, StepStatus.ADVANCED)
        _step_until(runtime, StepStatus.ADVANCED)
        for _ in range(2):
            failing[0] = True
            with pytest.raises(RuntimeError, match="observation build"):
                runtime.step()
        runtime.step()
        assert runtime.ledger.charged == 3
        for _ in range(30):
            if any(entry["plan"] == 2 for entry in node.applied):
                break
            runtime.step()

        (step_two,) = [entry for entry in node.applied if entry["plan"] == 2]
        assert step_two["evaluated"] == step_two["ids"]
        archived = runtime.optimization.published.archive.get_array("id")[
            : len(runtime.optimization.published.archive)
        ].tolist()
        assert set(step_two["ids"]) <= set(archived)
    finally:
        runtime.close()


def test_close_cancels_the_continuation_ticket_of_a_later_plan() -> None:
    marker = KeyboardInterrupt("interrupted orphan cancellation")
    cancelled: list[int] = []

    class InterruptFirstCancel(PollEvaluator):
        def submit(
            self, request: EvaluationRequest, problem: Problem
        ) -> EvaluationHandle:
            if int(request.request_id) == 3:
                raise ValueError("the second request of the first plan was rejected")
            return super().submit(request, problem)

        def collect(
            self, handle: EvaluationHandle, *, wait: bool = True
        ) -> list[EvaluationUpdate]:
            if int(handle.request_id) in {2, 5}:
                return []
            return super().collect(handle, wait=wait)

        def cancel(self, handle: EvaluationHandle) -> bool:
            ident = int(handle.request_id)
            cancelled.append(ident)
            if ident == 2 and cancelled.count(2) == 1:
                raise marker
            return super().cancel(handle)

    def plan(ids: np.ndarray, progress: Progress) -> EvaluationPlan:
        if progress.step == 0:
            return EvaluationPlan.of(ids[:1])
        if len(node.proposed) == 2:
            return EvaluationPlan.of(ids)
        return _promotion_plan(ids, progress)

    node = Node(n=2, plan_factory=plan)
    node.supports_async_refill = False
    runtime = _make(node, InterruptFirstCancel(delay=0), max_pending=4)
    try:
        _to_step(runtime, 1)
        with pytest.raises(ValueError):
            runtime.step()
        assert runtime.step() is StepStatus.WAITING
        high = list(runtime.optimization._plans.values())[-1].continuation_ticket
        assert high is not None
        record = high.requests[0]
        assert record.state.value == "live"
        caught: BaseException | None = None
        try:
            runtime.close()
        except BaseException as raised:
            caught = raised
        assert caught is marker
        assert cancelled == [2, 5]
        assert high.state.value == "cancelled"
        assert record.state.value == "unknown"
        assert record.handle is None
        assert record.final_produced is True
    finally:
        runtime.close()


def test_a_refill_poll_propagates_a_deferred_submit_interrupt() -> None:
    error = SystemExit("interrupted deferred submission")

    class InterruptDeferredSubmit(PollEvaluator):
        def submit(
            self, request: EvaluationRequest, problem: Problem
        ) -> EvaluationHandle:
            if int(request.request_id) == 3:
                raise error
            return super().submit(request, problem)

    evaluator = InterruptDeferredSubmit(delay=0)
    node = Node(
        n=2,
        plan_factory=lambda ids, progress: EvaluationPlan.of(
            ids[:1] if progress.step == 0 else ids
        ),
    )
    runtime = _make(node, evaluator, max_pending=1)
    try:
        _to_step(runtime, 1)
        assert runtime.step() is StepStatus.ADVANCED
        submitted = [int(request.request_id) for request in evaluator.submitted]
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert caught is error
        assert [int(request.request_id) for request in evaluator.submitted] == submitted
    finally:
        runtime.close()


@pytest.mark.parametrize("evaluated_first", [True, False])
def test_a_refilling_run_takes_evaluated_rows_and_drops_the_others_at_its_end(
    evaluated_first: bool,
) -> None:
    from test_injection import _command
    from test_injection_evaluation import _request, _x_values

    runtime = _make(
        Node(n=1),
        PollEvaluator(delay=4),
        termination=lambda state: state.step >= 1,
        max_pending=2,
    )
    try:
        while runtime.optimization.step_index < 2:
            runtime.step()
        requests = [_command(target="population"), _request([0.25, -0.5])]
        for command in requests if evaluated_first else reversed(requests):
            runtime.request(command)
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        archived = _x_values(observation.archive)
        assert observation.finish_reason == "termination"
        assert archived.count([1.0, 1.0]) == 1
        assert [0.25, -0.5] not in archived
        assert observation.fe == runtime.ledger.charged == 2
    finally:
        runtime.close()
