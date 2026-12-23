"""Step 0 of a driven run: built-in initializers and the comparison component."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import visible_collection_ids
from _support.driven_runtimes import recording_initializer_runtime
from _support.problems import (
    SPHERE_LOWER,
    SPHERE_UPPER,
    multi_objective_sphere_problem,
    unweighted_permutation_problem,
)
from _support.recording_strategies import RecordingStepStrategy
from _support.scripted_evaluators import ScriptedEvaluator
from _support.warnings import allows_skipped_evaluation

import saealib.initializers.initializer as initializer_module
from saealib.comparators import (
    FeasibilityFirst,
    NSGA3Comparator,
    SingleObjectiveComparator,
    SPEA2Comparator,
)
from saealib.component._bindings import _BindingStore
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.evaluators import (
    EvaluationResult,
    SerialEvaluator,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._driver import _Runtime
from saealib.execution.commit import SetParameter
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.initializers import (
    GenomeInitializer,
    Initializer,
    LHSInitializer,
    RandomInitializer,
    SobolInitializer,
)
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem

# ------------------------------------------------------------------ problems


def _maximize() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float)))]),
        dim=2,
        n_obj=1,
        direction=np.array([1.0]),
        lb=SPHERE_LOWER,
        ub=SPHERE_UPPER,
    )


def _attributes(problem: Problem) -> list[PopulationAttribute]:
    return [
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]


# --------------------------------------------------------------- components


def _compare_pair(component, fa, fb, cv_a=0.0, cv_b=0.0):
    attrs = [
        PopulationAttribute("f", float, (len(fa),), default=np.nan),
        PopulationAttribute("g", float, (0,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
    ]
    pop = Population(attrs, 2)
    pop._extend_internal(
        {
            "f": np.asarray([fa, fb], dtype=float),
            "g": np.zeros((2, 0)),
            "cv": np.array([cv_a, cv_b], dtype=float),
        },
        preserve_ids=True,
    )
    return component.compare_population(pop, 0, 1)


class RecordingRoot(Optimizer):
    """Record the deliveries the built-in root receives."""

    def __init__(self, strategy, initializer, *, comparator=None) -> None:
        super().__init__(
            strategy=strategy, initializer=initializer, comparator=comparator
        )
        self.deliveries: list[tuple[int, bool]] = []

    def apply_results(
        self, results, population, archive, pareto_archive, *, progress
    ) -> None:
        self.deliveries.append((progress.step, bool(results.final)))
        super().apply_results(
            results, population, archive, pareto_archive, progress=progress
        )


class PreparedRows(Initializer):
    """Return prepared candidate rows in the order a test gives them."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def initial_candidates(self, population, archive, *, progress, limit):
        candidates = population.empty_like(capacity=len(self.rows))
        for _ in self.rows:
            candidates.append({})
        candidates.update_array(
            "x", np.asarray([row["x"] for row in self.rows], dtype=float)
        )
        candidates.update_array(
            "f", np.asarray([row["f"] for row in self.rows], dtype=float)
        )
        candidates.update_array(
            "cv", np.asarray([row.get("cv", 0.0) for row in self.rows], dtype=float)
        )
        return candidates


class CountingComparator(SingleObjectiveComparator):
    """Record the size of every ranking it answers, and refuse the first one."""

    def __init__(self, sizes: list[int], *, refuse: bool = False) -> None:
        super().__init__(direction=-1.0)
        self.sizes = sizes
        self.refuse = refuse

    def sort_population(self, population: Population) -> np.ndarray:
        self.sizes.append(len(population))
        if self.refuse and len(self.sizes) == 1:
            raise RuntimeError("the comparison refused")
        return super().sort_population(population)


class ReversingRank(SingleObjectiveComparator):
    """Order the rows from the last one to the first, ignoring their values."""

    def __init__(self) -> None:
        super().__init__(direction=-1.0)

    def rank_population(self, population: Population) -> np.ndarray:
        return np.arange(len(population))[::-1]


class DuplicatingRank(SingleObjectiveComparator):
    """Return the first row index once per row instead of a permutation."""

    def __init__(self) -> None:
        super().__init__(direction=-1.0)

    def sort_population(self, population: Population) -> np.ndarray:
        return np.zeros(len(population), dtype=np.int64)


class FractionalRank(SingleObjectiveComparator):
    """Return fractional indices that truncate to a permutation."""

    def __init__(self) -> None:
        super().__init__(direction=-1.0)

    def sort_population(self, population: Population) -> np.ndarray:
        return np.arange(len(population))[::-1] + 0.9


REFS = np.array([[1.0, 0.0], [0.0, 1.0]])


class NanViolationEvaluator(ScriptedEvaluator):
    """Deliver a completed value whose constraint violation is not a number."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        replacement = EvaluationResult(
            result.f,
            result.g,
            candidate_ids=result.candidate_ids,
        )
        return replacement


class NanObjectiveEvaluator(ScriptedEvaluator):
    """Deliver a completed value whose objective value is not a number."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        replacement = EvaluationResult(
            np.full_like(result.f, np.nan),
            result.g,
            candidate_ids=result.candidate_ids,
        )
        return replacement


class RowRecorder(ScriptedEvaluator):
    """Record the rows every submitted request evaluates."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[np.ndarray] = []

    def submit(self, request, problem):
        payload = np.asarray(getattr(request.payload, "array", request.payload))
        self.rows.append(np.atleast_2d(payload).astype(float).copy())
        return super().submit(request, problem)


# ---------------------------------------------------- the built-in plain run


@pytest.mark.parametrize(
    "initializer",
    [
        RandomInitializer(6, 3, seed=5),
        LHSInitializer(6, 3, seed=5),
        SobolInitializer(8, 3, seed=5),
    ],
    ids=["random", "lhs", "sobol"],
)
def test_a_builtin_initializer_publishes_step_zero_and_hands_step_one_its_population(
    initializer: Any,
) -> None:
    node, runtime = recording_initializer_runtime(initializer)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        assert (observation.step, observation.gen, observation.decision_count) == (
            0,
            0,
            0,
        )
        assert runtime.ledger.charged == initializer.n_init_archive
        assert len(runtime.optimization.published.archive) == initializer.n_init_archive
        assert (
            len(runtime.optimization.published.population)
            == initializer.n_init_population
        )
        adopted = visible_collection_ids(runtime.optimization.published.population)
        assert runtime.step() is StepStatus.FINISHED
        assert node.proposed == [(1, adopted)]
        assert node.applied == []
    finally:
        runtime.close()


def test_a_genome_run_samples_the_space_without_an_x_column() -> None:
    node, runtime = recording_initializer_runtime(
        GenomeInitializer(6, 3, seed=5), unweighted_permutation_problem()
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 6
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert "x" not in collection.schema
            assert len(collection.genomes) == len(collection)
        assert len(runtime.optimization.published.population) == 3
        assert runtime.step() is StepStatus.FINISHED
        assert node.proposed == [
            (1, visible_collection_ids(runtime.optimization.published.population))
        ]
    finally:
        runtime.close()


def test_a_spea2_run_declares_its_fitness_at_the_comparator_position() -> None:
    comparator = SPEA2Comparator(direction=np.array([-1.0, -1.0]))
    _, runtime = recording_initializer_runtime(
        LHSInitializer(6, 3, seed=5),
        multi_objective_sphere_problem(2),
        comparator=comparator,
    )
    try:
        position = Position.parse("comparator")
        assert runtime.optimization._declared_names[position] == frozenset(
            {"spea2_fitness"}
        )
        assert runtime.step() is StepStatus.ADVANCED
        archive = runtime.optimization.published.archive
        population = runtime.optimization.published.population
        fitness = dict(
            zip(
                visible_collection_ids(archive),
                archive.get_array("spea2_fitness")[: len(archive)],
            )
        )
        adopted = dict(
            zip(
                visible_collection_ids(population),
                population.get_array("spea2_fitness")[: len(population)],
            )
        )
        assert adopted
        for candidate_id, value in adopted.items():
            assert np.isfinite(value)
            assert fitness[candidate_id] == value
    finally:
        runtime.close()


def test_the_pareto_archive_keys_every_built_in_run_by_candidate_id() -> None:
    for initializer, problem in (
        (LHSInitializer(4, 2, seed=5), multi_objective_sphere_problem(2)),
        (GenomeInitializer(4, 2, seed=5), unweighted_permutation_problem()),
    ):
        _, runtime = recording_initializer_runtime(initializer, problem)
        try:
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.optimization.published.pareto_archive.key_attr == "id"
        finally:
            runtime.close()


def test_a_duplicate_genome_keeps_the_first_row_while_pareto_keeps_by_id() -> None:
    x = [1.0, 1.0]
    _, kept = recording_initializer_runtime(
        PreparedRows([{"x": x, "f": [99.0]}, {"x": x, "f": [0.0]}])
    )
    try:
        assert kept.step() is StepStatus.ADVANCED
        assert kept.ledger.charged == 0
        assert len(kept.optimization.published.archive) == 1
        assert kept.optimization.published.archive.get_array("f")[:1].tolist() == [
            [99.0]
        ]
        pareto = kept.optimization.published.pareto_archive
        assert visible_collection_ids(pareto) == [1]
        assert pareto.get_array("f")[:1].tolist() == [[0.0]]
    finally:
        kept.close()
    _, tied = recording_initializer_runtime(
        PreparedRows([{"x": x, "f": [99.0]}, {"x": x, "f": [99.0]}])
    )
    try:
        assert tied.step() is StepStatus.ADVANCED
        assert len(tied.optimization.published.archive) == 1
        assert visible_collection_ids(tied.optimization.published.pareto_archive) == [
            0,
            1,
        ]
    finally:
        tied.close()


def test_the_step_zero_reorder_keeps_every_archive_id() -> None:
    rows = [
        {"x": [0.0, 0.0], "f": [3.0]},
        {"x": [1.0, 1.0], "f": [1.0]},
        {"x": [2.0, 2.0], "f": [2.0]},
    ]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), multi_objective_sphere_problem()
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        ids = visible_collection_ids(runtime.optimization.published.archive)
        assert ids == [1, 2, 0]
        assert sorted(ids) == [0, 1, 2]
        assert visible_collection_ids(runtime.optimization.published.population) == ids
    finally:
        runtime.close()


# ------------------------------------------------------------- the budgets


def _refuse_to_sample(*args: Any) -> None:
    raise AssertionError("the sampler was called")


def test_a_budget_below_the_initial_population_refuses_the_built_run_before_drawing(
    monkeypatch,
) -> None:
    monkeypatch.setattr(initializer_module, "_lhs_samples", _refuse_to_sample)
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError, match="needs 3 initial evaluations"):
        recording_initializer_runtime(
            LHSInitializer(6, 3, seed=5), evaluator=evaluator, hard_max_fe=2
        )
    assert evaluator.submitted == []


@pytest.mark.parametrize(("budget", "rows"), [(3, 3), (4, 4), (6, 6)])
def test_a_budget_below_the_archive_size_limits_the_sample(
    budget: int, rows: int
) -> None:
    evaluator = ScriptedEvaluator()
    _, runtime = recording_initializer_runtime(
        LHSInitializer(6, 3, seed=5), evaluator=evaluator, hard_max_fe=budget
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == rows
        assert (
            sum(len(request.candidate_ids) for request in evaluator.submitted) == rows
        )
        assert len(runtime.optimization.published.archive) == rows
        assert len(runtime.optimization.published.population) == min(rows, 3)
    finally:
        runtime.close()


def test_a_zero_budget_finishes_without_calling_the_initialization_role() -> None:
    evaluator = ScriptedEvaluator()
    _, runtime = recording_initializer_runtime(
        LHSInitializer(6, 3, seed=5), evaluator=evaluator, hard_max_fe=0, trace=True
    )
    try:
        before = runtime.streams.export_state()
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert evaluator.submitted == []
        assert runtime.ledger.charged == 0
        assert runtime.streams.export_state() == before
        assert [record.method for record in runtime.hooks.trace or []].count(
            "initial_candidates"
        ) == 0
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("initializer", "sampler", "problem"),
    [
        (RandomInitializer(0, 0, seed=5), "_uniform_samples", None),
        (LHSInitializer(0, 0, seed=5), "_lhs_samples", None),
        (SobolInitializer(0, 0, seed=5), "_sobol_samples", None),
        (GenomeInitializer(0, 0, seed=5), "_sampled_genomes", "genome"),
    ],
    ids=["random", "lhs", "sobol", "genome"],
)
def test_a_zero_count_initializer_proposes_nothing(
    monkeypatch, initializer: Any, sampler: str, problem: Any
) -> None:
    monkeypatch.setattr(initializer_module, sampler, _refuse_to_sample)
    evaluator = ScriptedEvaluator()
    target = (
        unweighted_permutation_problem()
        if problem == "genome"
        else multi_objective_sphere_problem()
    )
    _, runtime = recording_initializer_runtime(initializer, target, evaluator=evaluator)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.ledger.charged == 0
        assert evaluator.submitted == []
        assert len(runtime.optimization.published.population) == 0
    finally:
        runtime.close()


def test_only_the_issued_rows_are_billed_and_every_valid_row_is_adopted() -> None:
    evaluator = ScriptedEvaluator()
    _, runtime = recording_initializer_runtime(
        PreparedRows(
            [
                {"x": [0.0, 0.0], "f": [1.0]},
                {"x": [1.0, 1.0], "f": [np.nan]},
                {"x": [2.0, 2.0], "f": [np.nan]},
            ]
        ),
        evaluator=evaluator,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 2
        assert len(runtime.optimization.published.archive) == 3
        adopted = runtime.optimization.published.population
        assert visible_collection_ids(adopted) == visible_collection_ids(
            runtime.optimization.published.archive
        )
        assert adopted.get_array("f")[:3].tolist() == [[1.0], [2.0], [8.0]]
    finally:
        runtime.close()


@allows_skipped_evaluation
def test_a_failed_evaluation_leaves_the_archive_empty_and_ranks_nothing() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    sizes: list[int] = []
    _, runtime = recording_initializer_runtime(
        PreparedRows(
            [
                {"x": [0.0, 0.0], "f": [np.nan]},
                {"x": [1.0, 1.0], "f": [np.nan]},
            ]
        ),
        comparator=CountingComparator(sizes),
        evaluator=evaluator,
        on_failure="skip",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 2
        assert len(runtime.optimization.published.archive) == 0
        assert len(runtime.optimization.published.population) == 0
        assert sizes == []
    finally:
        runtime.close()


def test_a_partial_delivery_reaches_the_root_and_the_final_one_ranks_once() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    strategy = RecordingStepStrategy()
    strategy.completion = "partial_allowed"
    sizes: list[int] = []
    root = RecordingRoot(
        strategy, LHSInitializer(4, 2, seed=5), comparator=CountingComparator(sizes)
    )
    runtime = _runtime_configured(
        root, multi_objective_sphere_problem(), evaluator, seed=91
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert root.deliveries == [(0, False), (0, True)]
        assert sizes == [4]
        assert strategy.applied == []
        assert len(runtime.optimization.published.population) == 2
    finally:
        runtime.close()


def _evaluated_rows(problem: Problem) -> list[dict[str, Any]]:
    values = [np.nan] * problem.n_obj
    return [
        {"x": [0.0, 0.0], "f": list(values)},
        {"x": [1.0, 1.0], "f": list(values)},
    ]


def _assert_step_zero_refused(
    runtime: _Runtime,
    error: str,
    charged: int,
    *,
    error_type: type[Exception] = ValidationError,
) -> None:
    with pytest.raises(error_type, match=error):
        runtime.step()
    assert runtime.optimization.step_index == 0
    assert runtime.optimization.open_step is None
    assert runtime.ledger.charged == charged
    assert len(runtime.optimization.published.population) == 0
    assert len(runtime.optimization.published.archive) == 0
    assert len(runtime.optimization.published.pareto_archive) == 0


@pytest.mark.parametrize(
    ("n_obj", "evaluator_class"),
    [
        (1, NanObjectiveEvaluator),
    ],
    ids=["objective-single"],
)
def test_a_nan_evaluation_delivery_is_refused_at_step_zero(
    n_obj: int, evaluator_class: type
) -> None:
    problem = multi_objective_sphere_problem(n_obj)
    evaluator = evaluator_class()
    evaluator.default_script = [("complete", 0)]
    _, runtime = recording_initializer_runtime(
        PreparedRows(_evaluated_rows(problem)), problem, evaluator=evaluator
    )
    try:
        _assert_step_zero_refused(
            runtime,
            r"NaN in objective",
            2,
            error_type=ValueError,
        )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "comparator",
    [DuplicatingRank(), FractionalRank()],
    ids=["repeated-index", "fractional-index"],
)
def test_an_order_that_is_not_a_permutation_is_refused_at_step_zero(
    comparator: CountingComparator,
) -> None:
    _, runtime = recording_initializer_runtime(
        PreparedRows(_evaluated_rows(multi_objective_sphere_problem())),
        comparator=comparator,
    )
    try:
        _assert_step_zero_refused(runtime, "full permutation", 2)
    finally:
        runtime.close()


def test_an_order_shorter_than_the_archive_is_refused_at_step_zero() -> None:
    class ShortRank(SingleObjectiveComparator):
        def __init__(self) -> None:
            super().__init__(direction=-1.0)

        def sort_population(self, population: Population) -> np.ndarray:
            return np.arange(len(population) - 1)

    rows = [
        {"x": [0.0, 0.0], "f": [1.0]},
        {"x": [1.0, 1.0], "f": [2.0]},
    ]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), comparator=ShortRank()
    )
    try:
        _assert_step_zero_refused(runtime, "full permutation", 0)
    finally:
        runtime.close()


# --------------------------------------------------- positions and settings


def test_an_initializer_seed_gives_the_same_candidates_under_other_masters() -> None:
    collected: list[list[list[float]]] = []
    for seed in (91, 92):
        _, runtime = recording_initializer_runtime(
            LHSInitializer(6, 3, seed=5), seed=seed
        )
        try:
            assert runtime.step() is StepStatus.ADVANCED
            collected.append(
                np.asarray(runtime.optimization.published.archive.get_array("x")[:6])
                .round(12)
                .tolist()
            )
        finally:
            runtime.close()
    assert collected[0] == collected[1]


def test_an_explicit_comparator_seed_ranks_the_niche_tie_from_its_position() -> None:
    reference_points = np.array([[1.0, 0.0], [0.0, 1.0]])
    direction = np.array([-1.0, -1.0])
    rows = [
        {"x": [0.0, 1.0], "f": [0.0, 1.0]},
        {"x": [1.0, 0.0], "f": [1.0, 0.0]},
    ]
    bound_states: list[Any] = []
    orders: list[list[int]] = []
    for master in (91, 92):
        comparator = NSGA3Comparator(reference_points, direction=direction, seed=0)
        _, runtime = recording_initializer_runtime(
            PreparedRows(rows),
            multi_objective_sphere_problem(2),
            comparator=comparator,
            seed=master,
        )
        try:
            position = str(Position.parse("comparator"))
            bound = runtime.optimization.root.comparator
            assert bound.seed == 0
            before = runtime.streams.export_state()
            initial = bound.rng.bit_generator.state
            assert runtime.step() is StepStatus.ADVANCED
            after = runtime.streams.export_state()
            assert _stream_state(before, position) != _stream_state(after, position)
            assert {
                entry["position"]: entry["state"]
                for entry in before["streams"]
                if entry["position"] != position
            } == {
                entry["position"]: entry["state"]
                for entry in after["streams"]
                if entry["position"] != position
            }
            bound_states.append(_stream_state(before, position))
            order = visible_collection_ids(runtime.optimization.published.archive)
            probe = NSGA3Comparator(reference_points, direction=direction, seed=0)
            generator = np.random.default_rng()
            generator.bit_generator.state = initial
            probe._rng = generator
            intake = runtime.optimization.published.archive.extract(
                np.argsort(
                    visible_collection_ids(runtime.optimization.published.archive)
                )
            )
            assert [order.index(value) for value in visible_collection_ids(intake)] == (
                probe.sort_population(intake).tolist()
            )
            orders.append(order)
        finally:
            runtime.close()
    assert bound_states[0] == bound_states[1]
    assert orders[0] == orders[1]


@pytest.mark.parametrize(
    "initializer",
    [LHSInitializer(8, 3, seed=5), SobolInitializer(8, 3, seed=5)],
    ids=["lhs", "sobol"],
)
def test_a_qmc_run_exports_its_streams_and_repeats_its_sample_after_a_failure(
    initializer: Any,
) -> None:
    sizes: list[int] = []
    evaluator = RowRecorder()
    _, runtime = recording_initializer_runtime(
        initializer,
        comparator=CountingComparator(sizes, refuse=True),
        evaluator=evaluator,
    )
    try:
        before = runtime.streams.export_state()
        with pytest.raises(RuntimeError, match="comparison refused"):
            runtime.step()
        assert runtime.optimization.step_index == 0
        assert runtime.ledger.charged == 8
        assert len(runtime.optimization.published.archive) == 0
        assert runtime.streams.export_state() == before
        assert runtime.step() is StepStatus.ADVANCED
        assert sizes == [8, 8]
        assert len(evaluator.rows) == 1
        assert len(evaluator.submitted) == 1
        drawn = np.asarray(runtime.optimization.published.archive.get_array("x")[:8])
        order = np.argsort(
            visible_collection_ids(runtime.optimization.published.archive)
        )
        assert np.allclose(drawn[order], evaluator.rows[0])
        assert runtime.streams.export_state()["streams"]
    finally:
        runtime.close()


def test_a_tolerance_change_before_step_zero_flips_the_adopted_order() -> None:
    comparator = SingleObjectiveComparator(direction=-1.0)
    root = Optimizer(
        strategy=RecordingStepStrategy(),
        initializer=PreparedRows(
            [
                {"x": [0.0, 0.0], "f": [1.0], "cv": 1.0},
                {"x": [1.0, 1.0], "f": [2.0], "cv": 0.0},
            ]
        ),
        comparator=comparator,
    )
    runtime = _runtime_configured(
        root, multi_objective_sphere_problem(), ScriptedEvaluator(), seed=91
    )
    try:
        position = Position.parse("comparator.constraint_rule")
        runtime.request(SetParameter(position, "eps_cv", 2.0))
        assert runtime.step() is StepStatus.ADVANCED
        adopted = runtime.optimization.published.population
        assert adopted.get_array("cv")[:2].tolist() == [1.0, 0.0]
        assert adopted.get_array("f")[:2].tolist() == [[1.0], [2.0]]
        component = root.comparator
        assert component is not None
        assert component.constraint_rule.eps_cv == 2.0
        assert component.eps_obj == comparator.eps_obj
    finally:
        runtime.close()


def test_a_one_sided_tolerance_write_keeps_the_other_tolerance() -> None:
    problem = multi_objective_sphere_problem()
    component = SingleObjectiveComparator(direction=-1.0)
    store = _BindingStore()
    store.bind(
        component,
        position=Position.root(),
        rng=np.random.default_rng(7),
        problem=problem,
    )
    try:
        population = Population(_attributes(problem), 4, space=problem.space)
        population.extend({"f": np.array([[1.0], [2.0]]), "cv": np.array([1.0, 0.0])})
        assert component.rank_population(population).tolist() == [1, 0]
        component.set_params(eps_obj=0.5)
        assert component.eps_obj == 0.5
        assert component.constraint_rule.eps_cv == 0.0
        assert _compare_pair(component, np.array([1.0]), np.array([1.4])) == 0
        component.constraint_rule.set_params(eps_cv=2.0)
        assert component.constraint_rule.eps_cv == 2.0
        assert component.eps_obj == 0.5
        assert _compare_pair(component, np.array([1.0]), np.array([1.4])) == 0
        assert _compare_pair(component, np.array([1.0]), np.array([0.6])) == 0
        component.set_params(eps_obj=1e-6)
        assert _compare_pair(component, np.array([1.0]), np.array([1.4])) == -1
        assert _compare_pair(component, np.array([1.0]), np.array([0.6])) == 1
        assert component.rank_population(population).tolist() == [0, 1]
    finally:
        store.close()


def test_a_nsga3_ranking_reuses_its_cache_and_follows_a_tolerance_change() -> None:
    problem = multi_objective_sphere_problem(2)
    component = NSGA3Comparator(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        direction=np.array([-1.0, -1.0]),
    )
    store = _BindingStore()
    store.bind(
        component,
        position=Position.root(),
        rng=np.random.default_rng(11),
        problem=problem,
    )
    try:
        population = Population(_attributes(problem), 4, space=problem.space)
        population.extend(
            {
                "f": np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
                "cv": np.array([0.5, 0.0, 0.0, 0.0]),
            }
        )
        assert component.rank_population(population).tolist() == [1, 2, 3, 0]
        keys = list(population._cache)
        assert component.rank_population(population).tolist() == [1, 2, 3, 0]
        assert list(population._cache) == keys
        component.constraint_rule.set_params(eps_cv=1.0)
        assert component.rank_population(population).tolist() == [0, 1, 2, 3]
        assert set(population._cache) != set(keys)
    finally:
        store.close()


def test_a_ranking_uses_the_comparators_own_rank_population() -> None:
    rows = [
        {"x": [0.0, 0.0], "f": [1.0]},
        {"x": [1.0, 1.0], "f": [2.0]},
        {"x": [2.0, 2.0], "f": [3.0]},
    ]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), comparator=ReversingRank()
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert visible_collection_ids(runtime.optimization.published.population) == [
            2,
            1,
            0,
        ]
    finally:
        runtime.close()


@pytest.mark.parametrize("maximization", [False, True], ids=["minimize", "maximize"])
def test_the_comparator_uses_its_configured_tolerances(maximization: bool) -> None:
    problem = _maximize() if maximization else multi_objective_sphere_problem()
    comparator = SingleObjectiveComparator(
        direction=1.0 if maximization else -1.0,
        eps_obj=0.25,
        constraint_rule=FeasibilityFirst(eps_cv=0.5),
    )
    rows = [
        {"x": [0.0, 0.0], "f": [1.0], "cv": 0.25},
        {"x": [1.0, 1.0], "f": [2.0], "cv": 0.0},
    ]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), problem, comparator=comparator
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        component = runtime.optimization.root.comparator
        assert component.constraint_rule.eps_cv == 0.5
        assert component.eps_obj == 0.25
        assert _compare_pair(component, np.array([1.0]), np.array([1.2])) == 0
        assert _compare_pair(component, np.array([1.0]), np.array([1.3])) == (
            1 if maximization else -1
        )
        adopted = runtime.optimization.published.population.get_array("f")[:2].tolist()
        assert adopted == ([[2.0], [1.0]] if maximization else [[1.0], [2.0]])
    finally:
        runtime.close()


def test_a_nsga3_ranking_keys_its_order_by_the_generator_of_its_position() -> None:
    problem = multi_objective_sphere_problem(2)
    public = NSGA3Comparator(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        direction=np.array([-1.0, -1.0]),
    )
    from copy import copy

    first = copy(public)
    second = copy(public)
    first_rng = np.random.default_rng(3)
    second_rng = np.random.default_rng(3)
    stores = (_BindingStore(), _BindingStore())
    for component, store, rng in (
        (first, stores[0], first_rng),
        (second, stores[1], second_rng),
    ):
        store.bind(component, position=Position.root(), rng=rng, problem=problem)
    try:
        population = Population(_attributes(problem), 4, space=problem.space)
        population.extend({"f": np.array([[0.0, 1.0], [1.0, 0.0]]), "cv": np.zeros(2)})
        first_order = first.rank_population(population)
        first_keys = set(population._cache)
        advanced = first_rng.bit_generator.state["state"]["state"]
        assert first.rank_population(population).tolist() == first_order.tolist()
        assert first_rng.bit_generator.state["state"]["state"] == advanced
        second.rank_population(population)
        assert len(set(population._cache) - first_keys) > 0
        assert public._rng is None
        assert (
            second_rng.bit_generator.state["state"]["state"]
            != np.random.default_rng(3).bit_generator.state["state"]["state"]
        )
        same = Population(_attributes(problem), 4, space=problem.space)
        same.extend({"f": np.array([[0.0, 1.0], [1.0, 0.0]]), "cv": np.zeros(2)})
        seeded = NSGA3Comparator(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            direction=np.array([-1.0, -1.0]),
            seed=3,
        )
        assert seeded.sort_population(same).tolist() == first_order.tolist()
    finally:
        for store in stores:
            store.close()


def _stream_state(state: dict[str, Any], position: str) -> Any:
    return next(
        entry["state"] for entry in state["streams"] if entry["position"] == position
    )


class TradeoffEvaluator(ScriptedEvaluator):
    """Deliver non-dominated objectives, so the niche order draws a tie."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        rows = np.asarray(ids, dtype=float)
        return EvaluationResult(
            np.column_stack((rows, 5.0 - rows)),
            result.g,
            candidate_ids=result.candidate_ids,
        )


def test_a_failure_in_the_publication_preparation_restores_the_step(
    monkeypatch,
) -> None:
    evaluator = TradeoffEvaluator()
    root = RecordingRoot(
        RecordingStepStrategy(),
        LHSInitializer(6, 3, seed=5),
        comparator=NSGA3Comparator(REFS, direction=np.array([-1.0, -1.0]), seed=0),
    )
    runtime = _runtime_configured(
        root, multi_objective_sphere_problem(2), evaluator, seed=91
    )
    try:
        before = runtime.streams.export_state()
        adopted: list[int] = []

        def fail_before_commit(trial, entry, cancel):
            assert runtime.optimization._trial is trial
            assert len(trial.population) == 3
            assert len(trial.archive) == 6
            after = runtime.streams.export_state()
            assert _stream_state(after, "comparator") != _stream_state(
                before, "comparator"
            )
            adopted.extend(visible_collection_ids(trial.population))
            raise RuntimeError("the publication preparation refused")

        with monkeypatch.context() as context:
            context.setattr(
                runtime.optimization, "_publication_payloads", fail_before_commit
            )
            with pytest.raises(RuntimeError, match="publication preparation refused"):
                runtime.step()
        assert len(adopted) == 3
        assert runtime.optimization.step_index == 0
        assert runtime.optimization.open_step is None
        assert runtime.ledger.charged == 6
        assert runtime.allocator.next_value == 0
        assert runtime.streams.export_state() == before
        assert len(evaluator.submitted) == 1
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert len(collection) == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert root.deliveries == [(0, True), (0, True)]
        assert (
            visible_collection_ids(runtime.optimization.published.population) == adopted
        )
        assert len(evaluator.submitted) == 1
        assert runtime.ledger.charged == 6
        assert len(runtime.optimization.published.archive) == 6
    finally:
        runtime.close()


def test_a_root_another_run_binds_is_refused_before_preparation() -> None:
    root = Optimizer(
        strategy=RecordingStepStrategy(), initializer=LHSInitializer(4, 2, seed=5)
    )
    first = _runtime_configured(
        root, multi_objective_sphere_problem(), ScriptedEvaluator(), seed=91
    )
    try:
        with pytest.raises(ConfigurationError) as refused:
            _runtime_configured(
                root, multi_objective_sphere_problem(), ScriptedEvaluator(), seed=92
            )
        assert refused.value.code == "component_already_bound"
        assert first.optimization.root is root
        assert root.comparator is not None
    finally:
        first.close()


def test_a_prepared_root_does_not_export_a_configuration_spec() -> None:
    _, runtime = recording_initializer_runtime(LHSInitializer(6, 3, seed=5))
    try:
        with pytest.raises(
            ValidationError, match=r"no argument refers to \(comparator"
        ):
            capture_configuration(build_tree(runtime.optimization.root)).to_spec()
    finally:
        runtime.close()


def test_a_closed_root_chooses_its_comparator_again_for_another_problem() -> None:
    rows = [{"x": [0.0, 0.0], "f": [1.0]}, {"x": [2.0, 2.0], "f": [2.0]}]
    root = Optimizer(strategy=RecordingStepStrategy(), initializer=PreparedRows(rows))
    runtime = _runtime_configured(root, _maximize(), ScriptedEvaluator(), seed=91)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.published.population.get_array("f")[
            :2
        ].tolist() == [
            [2.0],
            [1.0],
        ]
    finally:
        runtime.close()
    runtime = _runtime_configured(
        root, multi_objective_sphere_problem(), ScriptedEvaluator(), seed=91
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.published.population.get_array("f")[
            :2
        ].tolist() == [
            [1.0],
            [2.0],
        ]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("direction", "expected"),
    [(None, [[1.0], [2.0]]), (1.0, [[2.0], [1.0]])],
    ids=["no-direction", "maximize"],
)
def test_an_explicit_comparator_enters_the_run_as_its_own_copy(
    direction: Any, expected: list[list[float]]
) -> None:
    comparator = SingleObjectiveComparator(direction=direction)
    rows = [{"x": [0.0, 0.0], "f": [1.0]}, {"x": [2.0, 2.0], "f": [2.0]}]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), multi_objective_sphere_problem(), comparator=comparator
    )
    try:
        if direction is None:
            assert comparator.direction is None
        else:
            assert comparator.direction.tolist() == [direction]
        component = runtime.optimization.root.comparator
        settings = component
        assert settings is not comparator
        assert settings.direction.tolist() == [1.0 if direction is not None else -1.0]
        comparator.direction = np.array([-1.0])
        comparator.constraint_rule.eps_cv = 9.0
        assert settings.direction.tolist() == [1.0 if direction is not None else -1.0]
        assert component.constraint_rule.eps_cv == 0.0
        assert comparator.direction.tolist() == [-1.0]
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            runtime.optimization.published.population.get_array("f")[:2].tolist()
            == expected
        )
        assert runtime.optimization.published.population.get_array("cv")[
            :2
        ].tolist() == [0.0, 0.0]
    finally:
        runtime.close()


def test_a_custom_initializer_that_varies_after_a_failure_adopts_only_the_retry() -> (
    None
):
    attempted: list[int] = []

    class Varying(Initializer):
        def initial_candidates(self, population, archive, *, progress, limit):
            attempted.append(len(attempted) + 1)
            base = float(attempted[-1])
            candidates = population.empty_like(capacity=2)
            for _ in range(2):
                candidates.append({})
            candidates.update_array("x", np.array([[base, base], [base + 1.0, base]]))
            candidates.update_array("f", np.array([[np.nan], [np.nan]]))
            return candidates

    evaluator = ScriptedEvaluator()
    sizes: list[int] = []
    _, runtime = recording_initializer_runtime(
        Varying(),
        comparator=CountingComparator(sizes, refuse=True),
        evaluator=evaluator,
        failed_trial_results="budget",
    )
    try:
        with pytest.raises(RuntimeError, match="comparison refused"):
            runtime.step()
        assert attempted == [1]
        assert runtime.step() is StepStatus.ADVANCED
        assert attempted == [1, 2]
        assert sizes == [2, 2]
        adopted = runtime.optimization.published.population
        assert len(adopted) == 2
        assert adopted.get_array("x")[:2, 0].tolist() == [2.0, 3.0]
        assert len(runtime.optimization.published.archive) > len(adopted)
    finally:
        runtime.close()


# ------------------------------------------------- the two initializer entries

FIXED = np.array(
    [
        [0.5, -1.5],
        [-2.0, 0.25],
        [3.0, 3.0],
        [-4.0, 1.0],
        [1.25, -2.5],
        [2.0, -4.0],
    ]
)


def _fixed_samples(problem, rng, count):
    """Return fixed rows in place of the uniform sampler both entries call."""
    return FIXED[:count]


class RecordingEvaluator(SerialEvaluator):
    """Record the rows each evaluation entry receives."""

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    @staticmethod
    def _rows(x) -> np.ndarray:
        values = np.asarray(getattr(x, "array", x), dtype=float)
        return np.atleast_2d(values).copy()

    def evaluate_batch(self, x, problem):
        self.inputs.append(self._rows(x))
        return super().evaluate_batch(x, problem)

    def evaluate_request(self, request, problem):
        self.inputs.append(self._rows(request.payload))
        return super().evaluate_request(request, problem)


def test_fixed_samples_supply_the_initial_rows(monkeypatch) -> None:
    problem = multi_objective_sphere_problem()
    monkeypatch.setattr(initializer_module, "_uniform_samples", _fixed_samples)

    driven_evaluator = RecordingEvaluator()
    _, runtime = recording_initializer_runtime(
        RandomInitializer(6, 3, seed=5), problem, evaluator=driven_evaluator
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(driven_evaluator.inputs) == 1
        assert np.array_equal(driven_evaluator.inputs[0], FIXED)
        archive = runtime.optimization.published.archive
        population = runtime.optimization.published.population
        assert runtime.ledger.charged == 6
        assert len(archive) == 6
        assert len(population) == 3
        np.testing.assert_array_equal(
            archive.x[np.argsort(archive.get_array("id")[: len(archive)])], FIXED
        )
    finally:
        runtime.close()


def test_the_runtime_prepares_a_comparator_for_the_built_in_root() -> None:
    root = Optimizer(
        strategy=RecordingStepStrategy(), initializer=LHSInitializer(4, 2, seed=5)
    )
    assert root.comparator is None
    runtime = _runtime_configured(
        root, multi_objective_sphere_problem(2), ScriptedEvaluator(), seed=91
    )
    try:
        assert root.comparator is not None
        assert Position.parse("comparator") in runtime.optimization._declared_names
    finally:
        runtime.close()


def test_the_chosen_default_ranks_a_multi_objective_archive_by_pareto_front() -> None:
    rows = [
        {"x": [0.0, 0.0], "f": [0.0, 4.0]},
        {"x": [0.1, 0.0], "f": [2.0, 2.0]},
        {"x": [0.2, 0.0], "f": [4.0, 0.0]},
        {"x": [0.3, 0.0], "f": [9.0, 9.0]},
    ]
    _, runtime = recording_initializer_runtime(
        PreparedRows(rows), multi_objective_sphere_problem(2)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimization.published.population.get_array("f")[
            :4
        ].tolist() == [
            [0.0, 4.0],
            [4.0, 0.0],
            [2.0, 2.0],
            [9.0, 9.0],
        ]
    finally:
        runtime.close()


def test_a_public_nsga3_subclass_keeps_its_own_helper_method_names() -> None:
    class UserComparator(NSGA3Comparator):
        def __init__(self) -> None:
            super().__init__(REFS, direction=np.array([-1.0, -1.0]), seed=0)

        def _ranked(self, indices):
            return list(enumerate(indices))

    problem = multi_objective_sphere_problem(2)
    population = Population(_attributes(problem), 4, space=problem.space)
    population.extend({"f": np.array([[0.0, 0.0], [1.0, 1.0]]), "cv": np.zeros(2)})
    comparator = UserComparator()
    assert comparator.sort_population(population).tolist() == [0, 1]
    assert comparator._rng is not None


def test_extend_keeps_evaluated_ids_only_in_the_originating_run() -> None:
    def collections():
        _, runtime = recording_initializer_runtime(RandomInitializer(6, 3, seed=5))
        try:
            assert runtime.step() is StepStatus.ADVANCED
            return runtime.optimization.published
        finally:
            runtime.close()

    first = collections()
    second = collections()
    rows = first.archive.extract([2, 0])
    target = first.population.empty_like()
    target.extend(rows)
    np.testing.assert_array_equal(target.id, rows.id)
    np.testing.assert_array_equal(target.x, rows.x)
    with pytest.raises(ValidationError, match="Duplicate candidate id"):
        target.extend(rows)
    with pytest.raises(ValidationError, match="explicit 'id'"):
        target.extend(second.archive.extract([1]))
    with pytest.raises(ValidationError, match="explicit 'id'"):
        target.extend({"x": rows.x, "id": rows.id + 100})
    np.testing.assert_array_equal(target.id, rows.id)
    np.testing.assert_array_equal(target.x, rows.x)
