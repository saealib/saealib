"""End-to-end driven runs of pure roles, surrogate roles and sequence spaces."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import collection_ids, role_call_methods
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import algorithm_runtime as _genome_runtime
from _support.driven_runtimes import strategy_runtime_context as _bo_runtime
from _support.narrowing import root_strategy
from _support.operator_fixtures import (
    WatchingParentSelection,
    WatchingSurvivorSelection,
)
from _support.problems import sequence_sum_value, sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import (
    direct_strategy_for_algorithm,
    individual_strategy,
    sequence_genome_algorithm,
)

from saealib import GA, CrossoverBLXAlpha, MutationUniform, max_gen
from saealib._observations import SURROGATE, TRUE
from saealib.acquisition import MeanPrediction
from saealib.algorithm.base import Algorithm
from saealib.algorithm.genome_ga import GenomeGA
from saealib.component.parameters import runtime_parameters
from saealib.evaluator import SerialEvaluator
from saealib.exceptions import ValidationError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    MixedFeedback,
)
from saealib.initializer import (
    GenomeInitializer,
    RandomInitializer,
)
from saealib.population import (
    DenseVectorBatch,
    PopulationAttribute,
    VariableLengthBatch,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem, ProblemView
from saealib.space import SequenceSpace
from saealib.space.services import BoundsService
from saealib.strategy.direct import DirectStrategy
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import ArchiveObjectiveSet

_TRUE = int(OBJECTIVE_SOURCE_CODES[TRUE])
_SURROGATE = int(OBJECTIVE_SOURCE_CODES[SURROGATE])


def _compare_pair(template, first, first_idx, second, second_idx, comparator):
    pop = template.empty_like(capacity=2)
    data = {}
    for attr in pop.schema.values():
        name = attr.name
        if name == "id":
            first_id = max(int(first.get_array(name)[first_idx]), 0)
            second_id = max(int(second.get_array(name)[second_idx]), 0)
            data[name] = np.array([first_id, second_id], dtype=np.int64)
            continue
        if name not in first.schema or name not in second.schema:
            continue
        a = np.asarray(first.get_array(name)[first_idx])
        b = np.asarray(second.get_array(name)[second_idx])
        if a.shape != b.shape:
            continue
        data[name] = np.stack([a, b])
    pop._extend_internal(data, preserve_ids=True, allow_duplicate_ids=True)
    return comparator.compare_population(pop, 0, 1)


@runtime_parameters("F", "CR")
class _PlainDE(Algorithm):
    """Differential evolution that carries each trial's target in a column."""

    def __init__(self, *, bounds: Any, f: float = 0.5, cr: float = 0.9) -> None:
        self.bounds = bounds
        self.F = f
        self.CR = cr
        self.asked_ids: list[list[int]] = []
        self.used_F: list[float] = []

    def get_required_attrs(self, problem: Any) -> list[PopulationAttribute]:
        del problem
        return [PopulationAttribute("target_idx", np.int64, (), default=-1)]

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, comparator
        self.used_F.append(float(self.F))
        x = np.asarray(population.get_array("x"), dtype=float)
        n, dim = x.shape
        count = n if n_offspring is None else n_offspring
        rng = self.rng
        trials = np.empty((count, dim), dtype=float)
        targets = np.empty(count, dtype=np.int64)
        lower, upper = self.bounds.bounds
        for row in range(count):
            target = row % n
            a, b, c = rng.choice(n, size=3, replace=False)
            cross = rng.random(dim) < self.CR
            trial = x[a] + self.F * (x[b] - x[c])
            trials[row] = np.clip(np.where(cross, trial, x[target]), lower, upper)
            targets[row] = target
        candidates = population.empty_like(capacity=count)
        candidates.extend({"x": trials, "target_idx": targets})
        self.asked_ids.append(
            np.asarray(candidates.get_array("id"), dtype=np.int64).tolist()
        )
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback
        targets = np.asarray(offspring.get_array("target_idx"), dtype=np.int64)
        n = len(population)
        choice = np.arange(n, dtype=np.intp)
        for row in range(len(offspring)):
            target = int(targets[row])
            if (
                _compare_pair(
                    population, offspring, row, population, target, comparator
                )
                < 0
            ):
                choice[target] = n + row
        pool = population.empty_like(capacity=n + len(offspring))
        pool._extend_internal(population, preserve_ids=True)
        pool._extend_internal(offspring, preserve_ids=True)
        population.clear()
        population._extend_internal(pool.extract(choice), preserve_ids=True)
        return population


@runtime_parameters("sigma")
class _PlainCMAES(Algorithm):
    """Reduced CMA-ES-like search without a covariance matrix."""

    def __init__(self, *, bounds: Any, pop_size: int = 6, sigma: float = 0.5) -> None:
        self.bounds = bounds
        self.pop_size = pop_size
        self.sigma = sigma
        self.mu = max(1, pop_size // 2)
        raw = np.log(self.mu + 1.0) - np.log(np.arange(1, self.mu + 1, dtype=float))
        self.weights = raw / raw.sum()
        self.mean: np.ndarray | None = None

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, comparator
        x = np.asarray(population.get_array("x"), dtype=float)
        if self.mean is None:
            self.mean = np.mean(x, axis=0)
        count = self.pop_size if n_offspring is None else n_offspring
        noise = self.rng.standard_normal((count, len(self.mean)))
        lower, upper = self.bounds.bounds
        candidates_x = np.clip(self.mean + self.sigma * noise, lower, upper)
        candidates = population.empty_like(capacity=count)
        candidates.extend({"x": candidates_x})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback
        x = np.asarray(offspring.get_array("x"), dtype=float)
        order = comparator.sort_population(offspring)
        selected = x[order[: self.mu]]
        self.mean = self.weights @ selected
        population.clear()
        population._extend_internal(offspring, preserve_ids=True)
        return population


class _RecordingTrainingSet(ArchiveObjectiveSet):
    target_kind = "objective"

    def __init__(self) -> None:
        self.comparators: list[Any] = []

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        self.comparators.append(comparator)
        return super().build(
            archive,
            population,
            candidate_x,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )


class _WatchingAcquisition(MeanPrediction):
    def __init__(self) -> None:
        super().__init__()
        self.preparations: list[tuple[Any, Any]] = []

    def prepare(self, archive, rng=None):  # ty: ignore[incompatible-method-override]
        self.preparations.append((self.progress, rng))
        return super().prepare(archive, rng=rng)

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _WatchingFeedback(MixedFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.comparators: list[Any] = []

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        self.comparators.append(comparator)
        return super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )


class _RecordingSequenceSpace(SequenceSpace):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sampled: list[tuple[tuple[Any, ...], ...]] = []
        self.validations: list[tuple[tuple[tuple[Any, ...], ...], bool]] = []
        self.events: list[tuple[str, Any]] = []

    def sample(self, n, rng=None):
        genomes = super().sample(n, rng)
        self.sampled.append(genomes.sequences)
        self.events.append(("sample", n))
        return genomes

    def validate(self, genomes):
        result = super().validate(genomes)
        self.validations.append((genomes.sequences, bool(result.valid)))
        self.events.append(("validate", bool(result.valid)))
        return result


class _InvalidSamplingSequenceSpace(SequenceSpace):
    def sample(self, n, rng=None):
        del rng
        rows = tuple((self.alphabet[0],) * (self.max_length + 1) for _ in range(n))
        return VariableLengthBatch(rows)


class _ReadingGenomeGA(GenomeGA):
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.facts: list[tuple[int, int, tuple[float, ...], type, Any]] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        self.facts.append(
            (
                self.problem.dim,
                self.problem.n_obj,
                tuple(np.asarray(self.problem.direction, dtype=float).tolist()),
                type(self.problem.space),
                self.problem.space,
            )
        )
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class _RecordingEvaluator(ScriptedEvaluator):
    def __init__(self, events: list[tuple[str, Any]]) -> None:
        super().__init__()
        self.events = events

    def submit(self, request, problem):
        self.events.append(("submit", len(request.candidate_ids)))
        return super().submit(request, problem)


def test_a_plain_de_run_reaches_the_roles_without_numbering_or_polling() -> None:
    problem = sphere_problem_bounded_by_five()
    bounds = problem.space.services.require("BoundsService")
    assert isinstance(bounds, BoundsService)
    algorithm = _PlainDE(bounds=bounds)
    strategy = DirectStrategy(n_offspring=None, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(6, 5), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=4, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert role_call_methods(runtime, "algorithm") == []

        def check_published() -> None:
            population = runtime.optimization.published.population
            archive = runtime.optimization.published.archive
            population_ids = collection_ids(population)
            archive_ids = collection_ids(archive)
            assert len(set(population_ids)) == len(population_ids)
            assert len(set(archive_ids)) == len(archive_ids)
            assert set(population_ids) <= set(archive_ids)
            assert all(value >= 0 for value in (*population_ids, *archive_ids))
            f = np.asarray(population.get_array("f"), dtype=float)
            x = np.asarray(population.get_array("x"), dtype=float)
            expected = np.asarray([problem.func(row) for row in x])
            np.testing.assert_allclose(f, expected)
            sources = np.asarray(
                population.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
            ).tolist()
            assert set(sources) == {_TRUE}
            archive_sources = np.asarray(
                archive.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
            ).tolist()
            assert set(archive_sources) == {_TRUE}
            assert "target_idx" in population.schema

        counters = []
        check_published()
        counters.append(
            (
                runtime.optimization.observation.gen,
                runtime.optimization.decision_count,
                runtime.ledger.charged,
            )
        )
        seen_archive_ids = set(collection_ids(runtime.optimization.published.archive))
        seen_population_ids = set(
            collection_ids(runtime.optimization.published.population)
        )

        assert runtime.step() is StepStatus.ADVANCED
        check_published()
        counters.append(
            (
                runtime.optimization.observation.gen,
                runtime.optimization.decision_count,
                runtime.ledger.charged,
            )
        )
        assert role_call_methods(runtime, "algorithm") == ["ask", "tell"]
        new_archive_ids = (
            set(collection_ids(runtime.optimization.published.archive))
            - seen_archive_ids
        )
        new_population_ids = (
            set(collection_ids(runtime.optimization.published.population))
            - seen_population_ids
        )
        assert seen_archive_ids <= set(
            collection_ids(runtime.optimization.published.archive)
        )
        assert new_population_ids and new_population_ids <= new_archive_ids

        seen_archive_ids = set(collection_ids(runtime.optimization.published.archive))
        seen_population_ids = set(
            collection_ids(runtime.optimization.published.population)
        )
        assert algorithm.F == 0.5
        runtime.request(SetParameter("strategy.algorithm", "F", 0.2))
        assert runtime.step() is StepStatus.ADVANCED
        check_published()
        counters.append(
            (
                runtime.optimization.observation.gen,
                runtime.optimization.decision_count,
                runtime.ledger.charged,
            )
        )
        assert algorithm.F == 0.2
        assert algorithm.used_F == [0.5, 0.2]
        assert role_call_methods(runtime, "algorithm") == ["ask", "tell", "ask", "tell"]
        assert len(algorithm.asked_ids) == 2
        assert all(set(ids) == {-1} for ids in algorithm.asked_ids)
        new_archive_ids = (
            set(collection_ids(runtime.optimization.published.archive))
            - seen_archive_ids
        )
        new_population_ids = (
            set(collection_ids(runtime.optimization.published.population))
            - seen_population_ids
        )
        assert seen_archive_ids <= set(
            collection_ids(runtime.optimization.published.archive)
        )
        assert new_population_ids and new_population_ids <= new_archive_ids
        assert counters == [(0, 0, 6), (1, 1, 11), (2, 2, 16)]

        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert isinstance(algorithm.problem, ProblemView)
        assert algorithm.problem is runtime.optimization.observation.problem
        assert algorithm.bounds is bounds
        assert not hasattr(algorithm, "allocator")
        assert not hasattr(algorithm, "evaluator")
    finally:
        runtime.close()


def test_a_bo_run_lends_the_root_comparator_to_selection_prediction_and_feedback() -> (
    None
):
    problem = sphere_problem_bounded_by_five()
    parent_selection = WatchingParentSelection()
    survivor_selection = WatchingSurvivorSelection()
    training_set = _RecordingTrainingSet()
    builder = _WatchingFeedback()
    acquisition = _WatchingAcquisition()
    algorithm = GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.5),
        parent_selection=parent_selection,
        survivor_selection=survivor_selection,
    )
    manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()), training_set=training_set
    )
    strategy = individual_strategy(
        problem,
        algorithm=algorithm,
        manager=manager,
        acquisition=acquisition,
        feedback_builder=builder,
    )
    with _bo_runtime(problem, strategy, seed=17) as run:
        before = []
        counters = []
        population_sources: list[int] = []
        for _ in range(3):
            before.append(
                (
                    run.optimization.step_index,
                    run.ledger.charged,
                    run.optimization.decision_count,
                    run.optimization.gen,
                )
            )
            assert run.step() is StepStatus.ADVANCED
            counters.append(
                (
                    run.optimization.observation.gen,
                    run.optimization.decision_count,
                    run.ledger.charged,
                )
            )
            population_sources.extend(
                np.asarray(
                    run.optimization.observation.population.get_array(
                        OBJECTIVE_SOURCE_COLUMN
                    ),
                    dtype=np.uint8,
                ).tolist()
            )
        assert counters == [(0, 0, 8), (1, 1, 10), (2, 2, 12)]
        assert run.step() is StepStatus.FINISHED
        root_comparator = run.optimization.root.comparator
        assert parent_selection.comparators
        assert all(
            comparator is root_comparator for comparator in parent_selection.comparators
        )
        assert survivor_selection.comparators
        assert all(
            comparator is root_comparator
            for comparator in survivor_selection.comparators
        )
        assert training_set.comparators
        assert all(
            comparator is root_comparator for comparator in training_set.comparators
        )
        assert builder.comparators
        assert all(comparator is root_comparator for comparator in builder.comparators)
        assert acquisition.preparations
        prepared = [
            (progress.step, progress.fe, progress.decision_count, progress.gen)
            for progress, _ in acquisition.preparations
        ]
        assert prepared == before[1:]
        assert all(rng is acquisition.rng for _, rng in acquisition.preparations)
        population = run.optimization.observation.population
        population_ids = collection_ids(population)
        assert len(set(population_ids)) == len(population_ids)
        assert all(value >= 0 for value in population_ids)
        assert _SURROGATE in population_sources
        for collection in (
            run.optimization.observation.archive,
            run.optimization.observation.pareto_archive,
        ):
            archive_ids = collection_ids(collection)
            assert len(set(archive_ids)) == len(archive_ids)
            assert all(value >= 0 for value in archive_ids)
            sources = np.asarray(
                collection.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
            ).tolist()
            assert all(source == _TRUE for source in sources)


def test_a_sequence_run_relates_the_space_sampling_to_what_the_component_reads() -> (
    None
):
    space = _RecordingSequenceSpace(tuple(range(8)), 2, 6)
    problem = Problem(
        func=sequence_sum_value,
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    base = sequence_genome_algorithm(problem)
    algorithm = _ReadingGenomeGA(
        crossover=base.crossover,
        mutation=base.mutation,
        parent_selection=base.parent_selection,
        survivor_selection=base.survivor_selection,
    )
    evaluator = _RecordingEvaluator(space.events)
    runtime = _genome_runtime(
        problem,
        evaluator,
        direct_strategy_for_algorithm(algorithm),
        initializer=GenomeInitializer(8, 5),
    )

    def check_published() -> None:
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert SequenceSpace.validate(space, collection.genomes).valid
            sources = np.asarray(
                collection.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
            ).tolist()
            assert all(source == _TRUE for source in sources)

    try:
        mark = len(space.events)
        assert runtime.step() is StepStatus.ADVANCED
        assert space.events[mark:] == [
            ("sample", 8),
            ("validate", True),
            ("submit", 8),
        ]
        assert space.validations == [(space.sampled[-1], True)]
        genomes = runtime.optimization.published.archive.genomes
        assert isinstance(genomes, VariableLengthBatch)
        published_sequences = {tuple(sequence) for sequence in genomes.sequences}
        assert published_sequences == set(space.sampled[-1])
        check_published()
        facts = (
            problem.dim,
            problem.n_obj,
            tuple(np.asarray(problem.direction, dtype=float).tolist()),
            type(space),
            space,
        )
        for generation in range(2):
            mark = len(space.events)
            assert runtime.step() is StepStatus.ADVANCED
            step_events = space.events[mark:]
            validated = [
                index
                for index, event in enumerate(step_events)
                if event[0] == "validate"
            ]
            submitted = [
                index for index, event in enumerate(step_events) if event[0] == "submit"
            ]
            assert validated and submitted
            assert validated[0] < submitted[0]
            assert step_events[validated[0]] == ("validate", True)
            assert algorithm.facts[-1][:4] == facts[:4]
            assert algorithm.facts[-1][4] is facts[4]
            assert len(algorithm.facts) == generation + 1
            check_published()
        assert runtime.step() is StepStatus.FINISHED

        bad_space = _InvalidSamplingSequenceSpace(tuple(range(8)), 2, 6)
        bad_problem = Problem(
            func=sequence_sum_value,
            dim=bad_space.dim,
            n_obj=1,
            direction=np.array([-1.0]),
            space=bad_space,
        )
        bad_algorithm = sequence_genome_algorithm(bad_problem)
        bad_evaluator = ScriptedEvaluator()
        bad_runtime = _genome_runtime(
            bad_problem,
            bad_evaluator,
            direct_strategy_for_algorithm(bad_algorithm),
            initializer=GenomeInitializer(8, 5),
        )
        try:
            with pytest.raises(
                ValidationError,
                match=r"SearchSpace\.sample returned invalid genomes",
            ):
                bad_runtime.step()
            assert bad_evaluator.submitted == []
            assert bad_runtime.ledger.charged == 0
        finally:
            bad_runtime.close()
    finally:
        runtime.close()


def test_a_plain_cmaes_run_completes_and_improves_on_a_sphere() -> None:
    problem = sphere_problem_bounded_by_five()
    bounds = problem.space.services.require("BoundsService")
    assert isinstance(bounds, BoundsService)
    algorithm = _PlainCMAES(bounds=bounds, pop_size=6, sigma=0.5)
    strategy = DirectStrategy(n_offspring=None, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(6, 5), termination=max_gen(5)
    )
    with closing(
        _runtime_configured(root, problem, SerialEvaluator(), seed=4)
    ) as runtime:
        status = runtime.step()
        assert status is StepStatus.ADVANCED
        initial = np.asarray(
            runtime.optimization.published.population.get_array("f"), dtype=float
        ).min()
        while status is StepStatus.ADVANCED:
            status = runtime.step()
        assert status is StepStatus.FINISHED
        final = np.asarray(
            runtime.optimization.observation.population.get_array("f"), dtype=float
        ).min()
        assert final < initial


def test_a_changed_step_size_changes_the_next_candidate_spread() -> None:
    problem = sphere_problem_bounded_by_five()
    bounds = problem.space.services.require("BoundsService")
    assert isinstance(bounds, BoundsService)
    rows = [
        [0.2, -0.1],
        [-0.3, 0.4],
        [0.1, 0.2],
        [-0.1, -0.2],
        [0.0, 0.3],
        [0.3, 0.0],
    ]
    algorithm = _PlainCMAES(bounds=bounds, pop_size=6, sigma=0.25)
    unchanged = _PlainCMAES(bounds=bounds, pop_size=6, sigma=0.25)
    changed_evaluator = ScriptedEvaluator()
    unchanged_evaluator = ScriptedEvaluator()
    changed = _runtime_configured(
        Optimizer(
            strategy=DirectStrategy(n_offspring=None, algorithm=algorithm),
            initializer=FixedRows(rows),
            termination=max_gen(3),
        ),
        problem,
        changed_evaluator,
        seed=9,
    )
    unchanged_run = _runtime_configured(
        Optimizer(
            strategy=DirectStrategy(n_offspring=None, algorithm=unchanged),
            initializer=FixedRows(rows),
            termination=max_gen(3),
        ),
        problem,
        unchanged_evaluator,
        seed=9,
    )
    with closing(changed), closing(unchanged_run):
        for run in (changed, unchanged_run):
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
        position = changed.tree.position_of(algorithm)
        changed.request(SetParameter(position, "sigma", 1.0))
        assert changed.step() is StepStatus.ADVANCED
        assert unchanged_run.step() is StepStatus.ADVANCED
        assert algorithm.sigma == 1.0
        assert unchanged.sigma == 0.25
        changed_payload = changed_evaluator.submitted[-1].payload
        assert isinstance(changed_payload, DenseVectorBatch)
        unchanged_payload = unchanged_evaluator.submitted[-1].payload
        assert isinstance(unchanged_payload, DenseVectorBatch)
        changed_x = np.asarray(changed_payload.array, dtype=float)
        unchanged_x = np.asarray(unchanged_payload.array, dtype=float)
        changed_spread = float(
            np.sqrt(np.mean(np.sum((changed_x - changed_x.mean(axis=0)) ** 2, axis=1)))
        )
        unchanged_spread = float(
            np.sqrt(
                np.mean(np.sum((unchanged_x - unchanged_x.mean(axis=0)) ** 2, axis=1))
            )
        )
        assert changed_spread > unchanged_spread


def test_a_population_size_change_rebuilds_the_algorithm_and_recomputes_weights() -> (
    None
):
    problem = sphere_problem_bounded_by_five()
    bounds = problem.space.services.require("BoundsService")
    assert isinstance(bounds, BoundsService)
    algorithm = _PlainCMAES(bounds=bounds, pop_size=6, sigma=0.5)
    strategy = DirectStrategy(n_offspring=None, algorithm=algorithm)
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(6, 5), termination=max_gen(3)
    )
    with closing(
        _runtime_configured(root, problem, SerialEvaluator(), seed=4)
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(algorithm)
        version = runtime.configuration_version
        weights = algorithm.weights.copy()
        runtime.request(SetParameter(position, "pop_size", 8))
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt = root_strategy(runtime, DirectStrategy).algorithm
        assert rebuilt is not algorithm
        assert rebuilt.pop_size == 8
        assert rebuilt.sigma == pytest.approx(0.5)
        np.testing.assert_array_equal(rebuilt.bounds.bounds[0], bounds.bounds[0])
        np.testing.assert_array_equal(rebuilt.bounds.bounds[1], bounds.bounds[1])
        assert rebuilt.mu == 4
        assert rebuilt.weights.shape == (4,)
        assert rebuilt.weights.sum() == pytest.approx(1.0)
        assert algorithm.pop_size == 6
        np.testing.assert_array_equal(algorithm.weights, weights)
        assert runtime.configuration_version > version
