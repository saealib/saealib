"""Behaviour of a request that adds rows already carrying their values."""

from __future__ import annotations

import contextlib
from copy import deepcopy
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import test_driver_refill as refill
from _evaluator_limits import _runtime_configured
from _support.narrowing import root_strategy

import saealib.execution._driver as driver
from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.parameters import runtime_parameters
from saealib.evaluators import (
    EvaluationUpdate,
    SerialEvaluator,
)
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import EvaluationPlan
from saealib.execution.commit import (
    ReplaceComponent,
    SetParameter,
    _AppendEvaluatedRows,
)
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.initializers import Initializer
from saealib.population import Population, PopulationAttribute
from saealib.population.genome import (
    DenseVectorBatch,
    ObjectBatch,
    PermutationBatch,
    VariableLengthBatch,
)
from saealib.problem import Problem
from saealib.problem.constraint import InequalityConstraint
from saealib.space import PermutationSpace, SequenceSpace
from saealib.space.services import DenseNumericView, GenomeCodec
from saealib.strategies import OptimizationStrategy

_UNKNOWN_CANDIDATE = 10_000


class CandidateSource(Component):
    """A component whose role method fills a population of candidate rows."""

    def fill(self, candidates: Population) -> None:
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


class Drawer(CandidateSource):
    """Fill the rows of a candidate population from the bound stream."""

    def fill(self, candidates: Population) -> None:
        genomes = self.problem.space.sample(len(candidates), self.rng)
        candidates.update_array("x", np.asarray(genomes.array, dtype=float))


@runtime_parameters("scale")
class Tuned(Component):
    """Hold one runtime parameter."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale


class Node(OptimizationStrategy):
    """Propose two small random rows per step and record what the run passed."""

    def __init__(self, size: int = 2) -> None:
        self.size = size
        self.generator = Drawer()
        self.first = Tuned()
        self.calls = 0
        self.applied = 0
        self.received: list[list[int]] = []

    def _propose(self, population: Population) -> Proposal:
        self.calls += 1
        offspring = population.empty_like(capacity=self.size)
        for _ in range(self.size):
            offspring.append({})
        self.generator.fill(offspring)
        ids = np.asarray(offspring.get_array("id")[: self.size], dtype=np.int64)
        return Proposal(candidates=offspring, plan=EvaluationPlan.of(ids))

    def propose(self, population, archive, *, progress, limit, comparator=None):
        self.received.append(
            np.asarray(population.get_array("id")[: len(population)]).tolist()
        )
        return self._propose(population)

    def apply_results(
        self, results: Any, population: Any, archive: Any, *, progress, comparator=None
    ):
        self.applied += 1


class FailOnce(Node):
    """Fail ``apply_results`` on every call a flag marks."""

    def __init__(self, size: int = 2) -> None:
        super().__init__(size)
        self.failures: list[bool] = []

    def apply_results(
        self, results: Any, population: Any, archive: Any, *, progress, comparator=None
    ):
        if self.failures:
            self.failures.pop()
            raise RuntimeError("the node failed after charging")
        super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )


class ScriptedOptimizer(Optimizer):
    """Run a test node, whose own proposal shapes step 0 as well."""

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        assert self.strategy is not None
        return self.strategy.propose(
            population, archive, progress=progress, limit=limit
        )

    def propose(self, population, archive, pareto_archive, *, progress, limit):
        assert self.strategy is not None
        return self.strategy.propose(
            population, archive, progress=progress, limit=limit
        )

    def apply_results(self, results, population, archive, pareto_archive, *, progress):
        assert self.strategy is not None
        self.strategy.apply_results(results, population, archive, progress=progress)


class Scripted:
    """A controller that records its decisions and returns prepared commands."""

    def __init__(self, *commands: Any) -> None:
        self.commands = list(commands)
        self.marks = 0

    def decide(self, observation: Any) -> list[Any]:
        self.marks += 1
        return list(self.commands)


class Holding(SerialEvaluator):
    """Deliver the synchronous result only after one empty poll."""

    def __init__(self) -> None:
        self.held: set[int] = set()

    def submit(self, request: Any, problem: Problem) -> Any:
        handle = super().submit(request, problem)
        self.held.add(int(handle.request_id))
        return handle

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        if request_id in self.held:
            self.held.discard(request_id)
            return []
        return super().collect(handle, wait=wait)


class Recording(SerialEvaluator):
    """Record every submitted request."""

    def __init__(self) -> None:
        self.submitted: list[tuple[int, list[int]]] = []

    def submit(self, request: Any, problem: Problem) -> Any:
        self.submitted.append((int(request.request_id), request.candidate_ids.tolist()))
        return super().submit(request, problem)


class Malformed(Holding):
    """Hold one poll, then name a candidate the request does not carry."""

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        updates = super().collect(handle, wait=wait)
        if not updates:
            return updates
        return [
            EvaluationUpdate(
                update.request_id,
                update.status,
                np.array([_UNKNOWN_CANDIDATE], dtype=np.int64),
                update.result,
                update.error,
                update.sequence,
            )
            for update in updates
        ]


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]) - 1.0)],
    )


def _sequence_problem() -> Problem:
    return Problem(
        func=lambda genome: np.array([float(len(genome))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=SequenceSpace(["A", "B"], min_length=2, max_length=2),
    )


def _permutation_problem() -> Problem:
    return Problem(
        func=lambda genome: np.array([float(sum(genome))]),
        dim=4,
        n_obj=1,
        direction=np.array([-1.0]),
        space=PermutationSpace(4),
    )


def _make(
    problem: Problem | None = None,
    *,
    evaluator: Any = None,
    hard_max_fe: int | None = None,
    on_rejection: str = "continue",
) -> _Runtime:
    chosen = _problem() if problem is None else problem
    if hard_max_fe is not None:
        chosen = chosen.derive(hard_max_fe=hard_max_fe)
    return _runtime_configured(
        ScriptedOptimizer(strategy=Node()),
        chosen,
        SerialEvaluator() if evaluator is None else evaluator,
        seed=11,
        on_rejection=on_rejection,
    )


def _settle(runtime: _Runtime) -> StepStatus:
    """Drive the run until it publishes the next step."""
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _genomes(*rows: list[float]) -> DenseVectorBatch:
    return DenseVectorBatch(np.array(rows, dtype=float))


def _values(collection: Any, name: str) -> list[Any]:
    return np.asarray(collection.get_array(name)).tolist()


def _count_values(rows: list[Any], values: list[float]) -> int:
    return sum(1 for row in rows if row in ([value] for value in values))


def _command(f: float = -999.0, target: str = "archive") -> _AppendEvaluatedRows:
    return _AppendEvaluatedRows(_genomes([1.0, 1.0]), np.array([[f]]), target=target)


# ------------------------------------------------------------------ applying


def test_an_archive_row_request_records_the_rows_without_charging() -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        population_rows = len(runtime.optimization.published.population)
        runtime.request(_command())
        window: list[tuple[Any, Any]] = []
        intake = driver._append_evaluated_rows

        def observe(*args: Any, **kwargs: Any) -> Any:
            before = (
                runtime.ledger.export_state(),
                runtime.streams.export_state(),
                runtime.optimization.decision_count,
            )
            result = intake(*args, **kwargs)
            window.append(
                (
                    before,
                    (
                        runtime.ledger.export_state(),
                        runtime.streams.export_state(),
                        runtime.optimization.decision_count,
                    ),
                )
            )
            return result

        with patch.object(driver, "_append_evaluated_rows", observe):
            assert runtime.step() is StepStatus.ADVANCED
        before, after = window[0]
        assert after == before
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 1
        )
        assert len(runtime.optimization.published.population) == population_rows
    finally:
        runtime.close()


def test_a_population_row_request_appends_the_rows_under_allocated_ids() -> None:
    runtime = _make()
    node = root_strategy(runtime, Node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        rows = len(runtime.optimization.published.population)
        first = runtime.allocator.next_value
        runtime.request(
            _AppendEvaluatedRows(
                genomes=_genomes([1.0, 1.0], [2.0, 2.0]),
                f=np.array([[-999.0], [-998.0]]),
                target="population",
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.published.population
        ids = _values(population, "id")[rows:]
        assert ids == [first, first + 1]
        assert _values(population, "f")[rows:] == [[-999.0], [-998.0]]
        assert _values(population, "x")[rows:] == [[1.0, 1.0], [2.0, 2.0]]
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0, -998.0]
            )
            == 2
        )
        assert node.applied == 2
        assert set(ids) <= set(node.received[-1])
    finally:
        runtime.close()


def test_a_row_request_made_while_a_step_runs_lands_in_the_next_trial_publication() -> (
    None
):
    runtime = _make(evaluator=Holding())
    injected = [-999.0, -998.0]
    try:
        assert runtime.step() is StepStatus.WAITING
        runtime.request(
            _AppendEvaluatedRows(
                genomes=_genomes([1.0, 1.0], [2.0, 2.0]),
                f=np.array([[-999.0], [-998.0]]),
            )
        )
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), injected
            )
            == 0
        )
        assert _settle(runtime) is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), injected
            )
            == 0
        )
        assert _settle(runtime) is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), injected
            )
            == 2
        )
    finally:
        runtime.close()


def test_a_queued_row_request_and_a_parameter_change_land_with_the_trial() -> None:
    runtime = _make()
    tuned = root_strategy(runtime, Node).first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("strategy.first", "scale", 3.0))
        runtime.request(_command())
        applied: list[float] = []
        intake = driver._intake

        def observe(*args: Any, **kwargs: Any) -> None:
            applied.append(tuned.scale)
            intake(*args, **kwargs)

        with patch.object(driver, "_intake", observe):
            assert runtime.step() is StepStatus.ADVANCED
        assert applied and set(applied) == {3.0}
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 1
        )
    finally:
        runtime.close()


def test_an_observation_published_before_the_commit_point_keeps_its_collections() -> (
    None
):
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        archived = len(observation.archive)
        population_rows = len(observation.population)
        runtime.request(_command(target="population"))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(observation.archive) == archived
        assert len(observation.population) == population_rows
        assert len(runtime.optimization.observation.archive) >= archived + 1
        assert len(runtime.optimization.observation.population) == population_rows + 1
    finally:
        runtime.close()


def test_a_row_request_owns_the_values_and_genomes_it_was_given() -> None:
    runtime = _make(_constrained_problem())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        source = runtime.optimization.published.archive
        kept = np.asarray(source.get_array("x")[: len(source)]).copy()
        f = np.full((len(source), 1), -999.0)
        g = np.full((len(source), 1), 2.0)
        cv = np.full(len(source), 2.0)
        runtime.request(
            _AppendEvaluatedRows(source.genomes, f, g, cv, target="population")
        )
        source.update_array("x", np.full((len(source), 2), 5.0))
        f[:, 0], g[:, 0], cv[:] = -555.0, 7.0, 8.0
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.published.population
        assert _count_values(_values(population, "f"), [-555.0]) == 0
        added = [
            (index, row)
            for index, row in enumerate(_values(population, "f"))
            if row == [-999.0]
        ]
        assert len(added) == len(source)
        assert _values(population, "x")[added[0][0] :][: len(source)] == kept.tolist()
        for index, _ in added:
            assert _values(population, "g")[index] == [2.0]
            assert _values(population, "cv")[index] == 2.0
    finally:
        runtime.close()


def test_a_row_request_without_rows_changes_nothing() -> None:
    asked = _two_steps_with_a_row_request(0)
    plain = _two_steps_with_a_row_request(None)
    assert asked == plain


def _two_steps_with_a_row_request(rows: int | None) -> dict[str, Any]:
    """Drive two steps and report what a row request of ``rows`` rows changed.

    ``None`` makes no request.  The report holds the sizes of the intake calls
    the second step makes, the next candidate ID, the charge, the row queue, and
    the published collections.
    """
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        if rows is not None:
            runtime.request(
                _AppendEvaluatedRows(
                    DenseVectorBatch(np.empty((rows, 2))),
                    np.empty((rows, 1)),
                    target="population",
                )
            )
        sizes: list[int] = []
        intake = driver._intake

        def record(owner: Any, chosen: Any, *args: Any, **kwargs: Any) -> None:
            sizes.append(len(chosen))
            intake(owner, chosen, *args, **kwargs)

        with patch.object(driver, "_intake", record):
            assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        return {
            "intake": sizes,
            "next_id": runtime.allocator.next_value,
            "charged": runtime.ledger.charged,
            "queued": list(runtime._rows),
            "population_id": _values(observation.population, "id"),
            "population_f": _values(observation.population, "f"),
            "archive_id": _values(observation.archive, "id"),
            "pareto_archive_id": _values(observation.pareto_archive, "id"),
        }
    finally:
        runtime.close()


def _initializer_row(problem: Problem) -> _Runtime:
    """Return a run whose initializer proposes one row that already carries a value.

    The row population carries an ID and an objective value only, so it declares
    no constraint column whatever the problem constrains.
    """

    class InitialRows(Initializer):
        def initial_candidates(self, population, archive, *, progress, limit):
            rows = Population(
                [
                    PopulationAttribute("id", np.int64, default=-1),
                    PopulationAttribute("f", float, (1,)),
                ],
                1,
                genomes=DenseVectorBatch(np.empty((0, 2))),
                dense_numeric_view=population.space.services.require(
                    "DenseNumericView"
                ),
            )
            rows.append({"x": np.array([1.0, 1.0]), "f": np.array([-99.0])})
            return rows

    class Strategy(OptimizationStrategy):
        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            return None

    return _runtime_configured(
        Optimizer(strategy=Strategy(), initializer=InitialRows()),
        problem,
        SerialEvaluator(),
    )


def test_an_initializer_row_without_constraint_columns_reaches_both_archives() -> None:
    runtime = _initializer_row(_problem())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 0
        for collection in (
            runtime.optimization.observation.archive,
            runtime.optimization.observation.pareto_archive,
        ):
            assert _values(collection, "f") == [[-99.0]]
            assert _values(collection, "cv") == [0.0]
    finally:
        runtime.close()


def test_a_constrained_archive_needs_the_constraint_values_of_an_intake_row() -> None:
    runtime = _initializer_row(_constrained_problem())
    try:
        with pytest.raises(ValidationError, match="'g' and 'cv'"):
            runtime.step()
        assert runtime.ledger.charged == 0
        assert not len(runtime.optimization.observation.archive)
    finally:
        runtime.close()


def test_a_trial_interrupted_while_recording_the_rows_rolls_it_back() -> None:
    runtime = _make()
    tuned = root_strategy(runtime, Node).first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.optimization.published
        allocated = runtime.allocator.next_value
        archived = _values(runtime.optimization.published.archive, "f")
        runtime.request(SetParameter("strategy.first", "scale", 3.0))
        runtime.request(_command())
        runtime.request(
            _AppendEvaluatedRows(_genomes([2.0, 2.0]), np.array([[-998.0]]))
        )
        intake = driver._intake
        for stop in (1, 2):
            calls: list[int] = []

            def interrupt(*args: Any, **kwargs: Any) -> None:
                calls.append(0)
                if len(calls) == stop:
                    raise KeyboardInterrupt
                intake(*args, **kwargs)

            with (
                patch.object(driver, "_intake", interrupt),
                pytest.raises(KeyboardInterrupt),
            ):
                runtime.step()
            assert len(calls) == stop
            assert tuned.scale == 3.0
            assert runtime.allocator.next_value == allocated
            assert runtime.optimization.published is published
            assert len(runtime._rows) == 2
            assert (
                _count_values(
                    _values(runtime.optimization.published.archive, "f"), [-999.0]
                )
                == 0
            )
            assert archived[0] in _values(runtime.optimization.published.archive, "f")
        assert runtime.step() is StepStatus.ADVANCED
        assert tuned.scale == 3.0
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 1
        )
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-998.0]
            )
            == 1
        )
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_refused_commit_point_keeps_the_collections_and_the_allocator() -> None:
    runtime = _make(on_rejection="stop")
    node = root_strategy(runtime, Node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.optimization.published
        allocated = runtime.allocator.next_value
        archived = _values(runtime.optimization.published.archive, "f")
        runtime.request(_command())
        runtime.request(ReplaceComponent("strategy.generator", node.first))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert runtime.optimization.published is published
        assert runtime.allocator.next_value == allocated
        assert runtime._records
        assert len(runtime._rows) == 1
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 0
        )
        del node.pending.generator
        assert not runtime._records
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 1
        )
        assert archived[0] in _values(runtime.optimization.published.archive, "f")
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_held_place_record_does_not_block_the_queued_rows_of_a_retry() -> None:
    evaluator = Recording()
    node = FailOnce()
    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node),
        _problem(),
        evaluator,
        seed=11,
        failed_trial_results="budget",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        node.failures.append(True)
        with pytest.raises(RuntimeError, match="after charging"):
            runtime.step()
        submitted = deepcopy(evaluator.submitted)
        runtime.request(_command())
        runtime.request(ReplaceComponent("strategy.generator", node.first))
        assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.submitted == submitted
        assert runtime._records
        assert len(runtime._rows) == 1
        del node.pending.generator
        assert not runtime._records
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-999.0]
            )
            == 1
        )
    finally:
        runtime.close()


# ------------------------------------------------------------- unpublished plan


def _failed_trial(mode: str) -> tuple[_Runtime, FailOnce, Recording, list[Any]]:
    """Run step 0, drop a row before the next trial, and fail it after charging."""
    evaluator = Recording()
    node = FailOnce()
    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node),
        _problem(),
        evaluator,
        seed=11,
        failed_trial_results=mode,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(_AppendEvaluatedRows(_genomes([2.0, 2.0]), [[-999.0]]))
        node.failures.append(True)
        with pytest.raises(RuntimeError, match="after charging"):
            runtime.step()
        submitted = deepcopy(evaluator.submitted)
        assert len(submitted) == 2
        assert len(runtime._rows) == 1
        return runtime, node, evaluator, submitted
    finally:
        pass


@pytest.mark.parametrize("mode", ["reproducible", "budget"])
def test_a_retry_reapplies_the_rows_the_failed_trial_took(mode: str) -> None:
    runtime, _node, evaluator, submitted = _failed_trial(mode)
    try:
        charged = runtime.ledger.charged
        row_id = runtime.allocator.next_value
        runtime.request(_AppendEvaluatedRows(_genomes([3.0, 3.0]), [[-998.0]]))
        assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.submitted == submitted
        assert runtime.ledger.charged == charged
        assert (
            _values(runtime.optimization.observation.archive, "id").count(row_id) == 1
        )
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-999.0]
            )
            == 1
        )
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 0
        )
        assert len(runtime._rows) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 1
        )
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_row_requested_after_the_failure_waits_for_the_next_step() -> None:
    runtime, _node, evaluator, submitted = _failed_trial("reproducible")
    try:
        runtime.request(_AppendEvaluatedRows(_genomes([3.0, 3.0]), [[-998.0]]))
        assert len(runtime._rows) == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.submitted == submitted
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 0
        )
        assert len(runtime._rows) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 1
        )
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_row_requested_during_the_intake_waits_for_the_next_trial() -> None:
    problem = _problem()
    view = problem.space.services.require("DenseNumericView")
    assert isinstance(view, DenseNumericView)
    asked: list[bool] = []

    class ReentrantView:
        def get_view(self, genomes: Any) -> Any:
            output = view.get_view(genomes)
            if (
                not asked
                and np.shape(output) == (1, 2)
                and np.array_equal(output[0], [1.0, 1.0])
            ):
                asked.append(True)
                runtime.request(_AppendEvaluatedRows(_genomes([3.0, 3.0]), [[-997.0]]))
            return output

    problem.space.services.register("DenseNumericView", ReentrantView())
    runtime = _make(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(_command())
        runtime.request(_AppendEvaluatedRows(_genomes([2.0, 2.0]), [[-998.0]]))
        assert runtime.step() is StepStatus.ADVANCED
        assert asked
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-997.0]
            )
            == 0
        )
        assert len(runtime._rows) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-997.0]
            )
            == 1
        )
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_refill_retry_reapplies_the_rows_the_failed_trial_took() -> None:
    evaluator = refill.PollEvaluator(delay=2)
    runtime = refill._make(refill.Node(n=1), evaluator, max_pending=1)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        runtime.request(_AppendEvaluatedRows(_genomes([2.0, 2.0]), [[-999.0]]))
        with (
            patch.object(
                runtime.optimization,
                "_prepare_refill",
                side_effect=RuntimeError("fail after issue"),
            ),
            pytest.raises(RuntimeError, match="after issue"),
        ):
            _settle(runtime)
        submitted = [list(request.candidate_ids) for request in evaluator.submitted]
        assert len(runtime._rows) == 1
        charged = runtime.ledger.charged
        runtime.request(_AppendEvaluatedRows(_genomes([3.0, 3.0]), [[-998.0]]))
        assert len(runtime._rows) == 2
        assert _settle(runtime) is StepStatus.ADVANCED
        assert [list(request.candidate_ids) for request in evaluator.submitted] == (
            submitted
        )
        assert runtime.ledger.charged == charged
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-999.0]
            )
            == 1
        )
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 0
        )
        assert len(runtime._rows) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-998.0]
            )
            == 1
        )
        assert not runtime._rows
    finally:
        runtime.close()


class EmptyAtTwo(refill.Node):
    """A refilling node that proposes nothing at step 2."""

    def propose(self, population, archive, *, progress, limit, comparator=None):
        if progress.step == 2:
            return Proposal(candidates=population.empty_like())
        return super().propose(
            population, archive, progress=progress, limit=limit, comparator=comparator
        )


def test_a_request_queued_after_a_refill_publication_lands_in_the_next_trial() -> None:
    evaluator = refill.PollEvaluator(delay=0)
    runtime = refill._make(EmptyAtTwo(), evaluator, max_pending=2)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert _settle(runtime) is StepStatus.ADVANCED
        pending = int(evaluator.submitted[-1].request_id)
        evaluator.hold[pending] = 100
        assert runtime.step() is StepStatus.WAITING
        assert runtime.optimization.open_step is None
        assert runtime.optimization.step_index == 2
        assert runtime.optimization.waiting_on == "evaluations"
        runtime.request(_command(target="population"))
        evaluator.hold[pending] = 0
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert not runtime._rows
        assert (
            _count_values(
                _values(runtime.optimization.observation.population, "f"), [-999.0]
            )
            == 1
        )
        assert (
            _count_values(
                _values(runtime.optimization.observation.archive, "f"), [-999.0]
            )
            == 1
        )
    finally:
        runtime.close()


def test_a_trial_failing_before_its_registration_leaves_no_row_range() -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        error = RuntimeError("collection copy failed")
        with (
            patch.object(driver, "_copy_collection", side_effect=error),
            pytest.raises(RuntimeError) as raised,
        ):
            runtime.step()
        assert raised.value is error
        assert runtime.optimization.open_step is None
        runtime.request(_command(target="population"))
        assert runtime.step() is StepStatus.ADVANCED
        assert not runtime._rows
        assert (
            _count_values(
                _values(runtime.optimization.observation.population, "f"), [-999.0]
            )
            == 1
        )
    finally:
        runtime.close()


def test_a_run_without_row_requests_calls_no_extra_codec() -> None:
    calls: list[str] = []
    problem = _problem()
    delegate = problem.space.services.require("GenomeCodec")
    assert isinstance(delegate, GenomeCodec)

    class TracedCodec:
        def encode(self, genomes: Any) -> Any:
            calls.append("encode")
            return delegate.encode(genomes)

        def decode(self, value: Any) -> Any:
            return delegate.decode(value)

    problem.space.services.register("GenomeCodec", TracedCodec())
    node = FailOnce()
    node_calls: list[str] = []
    propose = Node.propose

    def traced(self: Any, population: Any, archive: Any, *, progress: Any, limit: Any):
        node_calls.append("propose")
        return propose(self, population, archive, progress=progress, limit=limit)

    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=node), problem, SerialEvaluator(), seed=11
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        node.failures.append(True)
        with pytest.raises(RuntimeError, match="after charging"):
            runtime.step()
        calls.clear()
        node_calls.clear()
        with patch.object(Node, "propose", traced):
            assert runtime.step() is StepStatus.ADVANCED
        assert node_calls == ["propose"]
        assert calls == ["encode", "encode"]
    finally:
        runtime.close()


def test_a_genome_changed_while_the_values_convert_is_not_stored() -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        source = runtime.optimization.published.archive
        borrowed = source.genomes
        assert runtime.optimization.problem.space.validate(borrowed).valid

        class ObjectiveArray:
            def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
                source.update_array("x", np.array([[50.0, 50.0], [60.0, 60.0]]))
                return np.array([[-999.0], [-998.0]], dtype=dtype)

        runtime.request(
            _AppendEvaluatedRows(borrowed, ObjectiveArray(), target="population")
        )
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.published.population
        assert _values(population, "x")[-2:] != [[50.0, 50.0], [60.0, 60.0]]
        assert runtime.optimization.problem.space.validate(population.genomes).valid
    finally:
        runtime.close()


def test_a_fatal_ledger_left_by_the_intake_rolls_the_trial_back() -> None:
    class Empty(Node):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            if progress.step:
                return Proposal(candidates=population.empty_like())
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=Empty()), _problem(), SerialEvaluator(), seed=11
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        previous = runtime.optimization.published
        allocated = runtime.allocator.next_value
        runtime.request(_command(target="population"))
        intake = driver._intake

        def fatal(*args: Any, **kwargs: Any) -> None:
            intake(*args, **kwargs)
            runtime.ledger._mark_fatal(
                EvaluationProtocolError("fatal during the intake")
            )

        with (
            patch.object(driver, "_intake", fatal),
            pytest.raises(EvaluationFatalError),
        ):
            runtime.step()
        assert runtime.fatal
        assert runtime.optimization.open_step is None
        assert runtime.optimization.published is previous
        assert runtime.allocator.next_value == allocated
        assert len(runtime._rows) == 1
        assert not _count_values(
            _values(runtime.optimization.published.archive, "f"), [-999.0]
        )
    finally:
        runtime.close()


def test_a_fatal_ledger_found_by_the_request_leaves_the_trial_to_the_driver() -> None:
    runtime = _make(evaluator=Malformed())
    try:
        assert runtime.step() is StepStatus.WAITING
        trial = runtime.optimization._trial
        assert trial is not None

        class FailureDuringConversion:
            def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
                with contextlib.suppress(EvaluationProtocolError):
                    runtime.ledger.poll(wait=False)
                return np.array([[-999.0]], dtype=dtype)

        with pytest.raises(EvaluationFatalError):
            runtime.request(
                _AppendEvaluatedRows(_genomes([1.0, 1.0]), FailureDuringConversion())
            )
        assert runtime.ledger.fatal
        assert runtime.optimization._trial is trial
        assert not runtime.fatal
        assert not runtime._rows
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.optimization.open_step is None
    finally:
        runtime.close()


# ------------------------------------------------------------ final observation


def test_a_run_takes_the_evaluated_rows_before_it_finishes() -> None:
    spent = _make(hard_max_fe=0)
    try:
        earlier = spent.optimization.observation
        spent.request(_command(target="population"))
        finished = spent.run()
        assert _values(finished.archive, "id") == [0]
        assert _values(finished.population, "id") == [0]
        assert _values(finished.population, "f") == [[-999.0]]
        assert finished.archive is not earlier.archive
        assert finished.population is not earlier.population
        assert finished.finish_reason == "hard_max_fe"
        assert spent.optimization.finish_reason == "hard_max_fe"
        assert spent._rows == []
        assert spent.allocator.next_value == 1
        assert spent.step() is StepStatus.FINISHED
    finally:
        spent.close()
    stopped = _runtime_configured(
        ScriptedOptimizer(strategy=Node(), termination=lambda state: True),
        _problem(),
        SerialEvaluator(),
        seed=11,
    )
    try:
        assert stopped.step() is StepStatus.ADVANCED
        earlier = stopped.optimization.observation
        stopped.request(_command())
        assert stopped.step() is StepStatus.FINISHED
        finished = stopped.optimization.observation
        assert finished.finish_reason == "termination"
        assert finished.gen == earlier.gen
        assert _count_values(_values(finished.archive, "f"), [-999.0]) == 1
        assert _count_values(_values(earlier.archive, "f"), [-999.0]) == 0
        assert stopped._rows == []
    finally:
        stopped.close()


# ------------------------------------------------------------------ refusing


def test_a_controller_cannot_add_rows() -> None:
    runtime = _make()
    controller = Scripted(_command())
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archived = _values(runtime.optimization.published.archive, "f")
        with pytest.raises(ValidationError, match="SetParameter"):
            runtime.step()
        assert _values(runtime.optimization.published.archive, "f") == archived
        controller.commands = []
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 0
        )
    finally:
        runtime.close()


def test_a_controller_cannot_request_rows_while_it_decides() -> None:
    class Requester(Scripted):
        def __init__(self, runtime: _Runtime, command: Any) -> None:
            super().__init__()
            self.runtime = runtime
            self.command = command

        def decide(self, observation: Any) -> list[Any]:
            super().decide(observation)
            if self.command is not None:
                self.runtime.request(self.command)
            return []

    runtime = _make()
    requester = Requester(runtime, _command())
    runtime.add_controller(requester)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archived = _values(runtime.optimization.published.archive, "f")
        with pytest.raises(ValidationError) as raised:
            runtime.step()
        assert "cannot add rows" in str(raised.value)
        assert "_AppendEvaluatedRows" not in str(raised.value)
        assert not runtime._rows
        assert _values(runtime.optimization.published.archive, "f") == archived
        requester.command = None
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 0
        )
    finally:
        runtime.close()


def test_a_command_that_is_not_a_request_keeps_the_base_message() -> None:
    runtime = _make()
    try:
        with pytest.raises(ValidationError) as raised:
            runtime.request(4)
        assert str(raised.value) == (
            "a run accepts SetParameter and ReplaceComponent requests, not int"
        )
        assert not runtime._records
    finally:
        runtime.close()


def test_a_row_request_is_refused_on_a_closed_and_on_a_fatal_run() -> None:
    runtime = _make()
    try:
        runtime.request(_command())
        assert len(runtime._rows) == 1
        runtime.close()
        assert not runtime._rows
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(_command())
        assert raised.value.code == "runtime_closed"
        assert not runtime._records
    finally:
        runtime.close()
    fatal = _make(evaluator=Malformed())
    try:
        assert fatal.step() is StepStatus.WAITING
        with pytest.raises(EvaluationProtocolError):
            fatal.ledger.poll(wait=False)
        with pytest.raises(EvaluationFatalError):
            fatal.request(_command())
        assert not fatal._records
        assert not fatal._rows
    finally:
        fatal.close()


def test_a_row_request_on_a_finished_run_is_kept_and_never_applied() -> None:
    runtime = _make(hard_max_fe=0)
    try:
        assert runtime.step() is StepStatus.FINISHED
        archived = _values(runtime.optimization.published.archive, "f")
        runtime.request(_command())
        assert len(runtime._rows) == 1
        assert runtime.step() is StepStatus.FINISHED
        assert _values(runtime.optimization.published.archive, "f") == archived
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            lambda problem: {"genomes": np.zeros((2, 2)), "f": np.zeros((2, 1))},
            "requires DenseVectorBatch",
        ),
        (
            lambda problem: {
                "genomes": DenseVectorBatch(np.zeros((2, 1))),
                "f": np.zeros((2, 1)),
            },
            "dimension mismatch",
        ),
        (
            lambda problem: {
                "genomes": ObjectBatch([["x", "y"]]),
                "f": np.zeros((1, 1)),
            },
            "requires DenseVectorBatch",
        ),
        (
            lambda problem: {
                "genomes": ObjectBatch([[1, 2], [3]]),
                "f": np.zeros((2, 1)),
            },
            "requires DenseVectorBatch",
        ),
        (
            lambda problem: {
                "genomes": _genomes([1.0, 1.0], [2.0, 2.0]),
                "f": np.zeros((2, 2)),
            },
            "shape",
        ),
        (
            lambda problem: {
                "genomes": _genomes([1.0, 1.0]),
                "f": np.zeros((2, 1)),
            },
            "shape",
        ),
        (
            lambda problem: {
                "genomes": _genomes([1.0, 1.0], [2.0, 2.0]),
                "f": np.array([[-999.0], [np.nan]]),
            },
            "NaN",
        ),
        (
            lambda problem: {
                "genomes": _genomes([1.0, 1.0], [2.0, 2.0]),
                "f": np.zeros((2, 1)),
                "g": np.zeros((2, 1)),
            },
            "unconstrained",
        ),
    ],
)
def test_a_misshaped_row_request_is_refused_when_it_is_made(
    build: Any, match: str
) -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archived = _values(runtime.optimization.published.archive, "f")
        allocated = runtime.allocator.next_value
        queued = list(runtime._rows)
        command = _AppendEvaluatedRows(**build(runtime.optimization.problem))
        with pytest.raises(ValidationError, match=match):
            runtime.request(command)
        assert not runtime._records
        assert runtime._rows == queued
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.allocator.next_value > allocated
        assert (
            _count_values(
                _values(runtime.optimization.published.archive, "f"), [-999.0]
            )
            == 0
        )
        assert archived[0] in _values(runtime.optimization.published.archive, "f")
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"genomes": _genomes([1.0, 1.0]), "f": np.zeros((1, 1))}, "'g'"),
        (
            {
                "genomes": _genomes([1.0, 1.0]),
                "f": np.zeros((1, 1)),
                "g": np.zeros((1, 2)),
                "cv": np.zeros(1),
            },
            "shape",
        ),
        (
            {
                "genomes": _genomes([1.0, 1.0]),
                "f": np.zeros((1, 1)),
                "g": np.zeros((1, 1)),
            },
            "'cv'",
        ),
    ],
)
def test_a_constrained_problem_needs_its_constraint_values(
    values: Any, match: str
) -> None:
    runtime = _make(_constrained_problem())
    try:
        queued = list(runtime._rows)
        with pytest.raises(ValidationError, match=match):
            runtime.request(_AppendEvaluatedRows(**values))
        assert not runtime._records
        assert runtime._rows == queued
    finally:
        runtime.close()


def test_a_constrained_row_request_records_the_constraint_values() -> None:
    runtime = _make(_constrained_problem())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            _AppendEvaluatedRows(
                genomes=_genomes([1.0, 1.0], [2.0, 2.0]),
                f=np.array([[-999.0], [-998.0]]),
                g=np.array([[7.0], [8.0]]),
                cv=np.array([1.5, 2.5]),
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        archived = runtime.optimization.published.archive
        values = _values(archived, "f")
        rows = [index for index, row in enumerate(values) if row == [-999.0]]
        assert len(rows) == 1
        assert _values(archived, "g")[rows[0]] == [7.0]
        assert _values(archived, "cv")[rows[0]] == 1.5
    finally:
        runtime.close()


def test_a_permutation_batch_of_the_wrong_shape_is_refused() -> None:
    runtime = _make(_permutation_problem())
    try:
        queued = list(runtime._rows)
        batch = PermutationBatch(np.array([[0, 1, 2]]))
        with pytest.raises(ValidationError, match="expected length"):
            runtime.request(
                _AppendEvaluatedRows(batch, np.full((len(batch), 1), -999.0))
            )
        assert not runtime._records
        assert runtime._rows == queued
        assert runtime.allocator.next_value == 0
    finally:
        runtime.close()


def test_a_batch_the_problem_space_marks_invalid_is_refused() -> None:
    sequences = _make(_sequence_problem())
    try:
        queued = list(sequences._rows)
        with pytest.raises(ValidationError, match="problem space accepts"):
            sequences.request(
                _AppendEvaluatedRows(
                    VariableLengthBatch([("A",)]), np.array([[-999.0]])
                )
            )
        assert sequences._rows == queued
    finally:
        sequences.close()
    runtime = _make()
    try:
        queued = list(runtime._rows)
        with pytest.raises(ValidationError, match="problem space accepts"):
            runtime.request(_AppendEvaluatedRows(_genomes([50.0, 50.0]), [[-999.0]]))
        assert runtime._rows == queued
    finally:
        runtime.close()


def test_a_close_during_the_request_conversion_refuses_it() -> None:
    runtime = _make()

    class ClosingArray:
        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            runtime.close()
            return np.array([[-999.0]], dtype=dtype)

    try:
        command = _AppendEvaluatedRows(_genomes([1.0, 1.0]), ClosingArray())
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(command)
        assert raised.value.code == "runtime_closed"
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_close_during_the_trial_intake_rolls_the_trial_back() -> None:
    runtime = _make()
    node = root_strategy(runtime, Node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        previous = runtime.optimization.published
        allocated = runtime.allocator.next_value
        archived = _values(runtime.optimization.published.archive, "f")
        runtime.request(_command())
        add = type(previous.archive).add

        def closing(archive: Any, entry: Any) -> None:
            runtime.close()
            add(archive, entry)

        with (
            patch.object(type(previous.archive), "add", closing),
            pytest.raises(ConfigurationError) as raised,
        ):
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert node.calls == 1
        assert runtime.optimization.published is previous
        assert runtime.allocator.next_value == allocated
        assert not runtime.optimization.finished
        assert _values(runtime.optimization.published.archive, "f") == archived
        assert not runtime._rows
    finally:
        runtime.close()


def test_a_row_request_with_an_unknown_target_is_refused() -> None:
    with pytest.raises(ValidationError, match="targets"):
        _AppendEvaluatedRows(_genomes([1.0, 1.0]), np.zeros((1, 1)), target="both")
