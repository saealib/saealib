"""Progress counters of components inside a driven run."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.scripted_evaluators import HeldEvaluator

from saealib import (
    GA,
    ArchiveObjectiveSet,
    ConfigurationError,
    CrossoverSBX,
    DirectStrategy,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    Islands,
    MeanPrediction,
    MutationPolynomial,
    Optimizer,
    Population,
    PopulationAttribute,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    SingleObjectiveComparator,
    TerminationCondition,
    TournamentSelection,
    TruncationSelection,
    max_gen,
    max_steps,
    standalone,
)
from saealib.algorithms import Algorithm
from saealib.callback import ConfigurationCommittedEvent
from saealib.execution import ReplaceComponent
from saealib.execution.driving import Progress, StepStatus
from saealib.surrogate.accuracy import RMSE, KFoldAccuracyEvaluator
from saealib.surrogate.rbf_kernels import GaussianKernel


def _problem(dim: int = 3) -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * dim,
        ub=[1.0] * dim,
    )


def _ga(mutation: Any = None) -> GA:
    return GA(
        CrossoverSBX(prob=0.9, eta=15),
        MutationPolynomial(eta=20) if mutation is None else mutation,
        TournamentSelection(2),
        TruncationSelection(),
    )


def _gb(mutation: Any = None) -> GenerationBasedStrategy:
    return GenerationBasedStrategy(
        2,
        algorithm=_ga(mutation),
        acquisition=MeanPrediction(),
        surrogate_manager=GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
        ),
    )


def test_progress_fe_in_ask_and_tell_counts_step_start_and_evaluated_rows(
    checked_runtime: Any,
) -> None:
    events: list[tuple[str, int, int, int, int]] = []

    class RecordingMutation(MutationPolynomial):
        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            counters = self.progress
            events.append(
                (
                    "ask",
                    counters.step,
                    counters.fe,
                    counters.gen,
                    counters.decision_count,
                )
            )
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    class RecordingGA(GA):
        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> None:
            counters = self.progress
            events.append(
                (
                    "tell",
                    counters.step,
                    counters.fe,
                    counters.gen,
                    counters.decision_count,
                )
            )
            super().tell(population, offspring, feedback, comparator=comparator)

    class RecordingStrategy(DirectStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator: Any = None,
        ) -> None:
            counters = self.progress
            events.append(
                (
                    "apply",
                    counters.step,
                    counters.fe,
                    counters.gen,
                    counters.decision_count,
                )
            )
            super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )

    optimizer = Optimizer(
        _problem(),
        strategy=RecordingStrategy(
            algorithm=RecordingGA(
                CrossoverSBX(prob=0.9, eta=15),
                RecordingMutation(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
            )
        ),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
    assert events == [
        ("ask", 1, 4, 0, 0),
        ("apply", 1, 8, 0, 0),
        ("tell", 1, 8, 0, 0),
        ("ask", 2, 8, 1, 1),
        ("apply", 2, 12, 1, 1),
        ("tell", 2, 12, 1, 1),
    ]


def test_progress_fe_includes_rows_still_in_flight(checked_runtime: Any) -> None:
    evaluator = HeldEvaluator()
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
    )
    with checked_runtime(optimizer, seed=0, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert runtime.step() is StepStatus.WAITING
        progress = runtime.optimizer.strategy.algorithm.mutation.progress
        assert progress.fe == 8
        for request_id in list(evaluator.held):
            evaluator.release(request_id)
        evaluator.held.clear()
        assert runtime.step() is StepStatus.ADVANCED


def test_termination_reads_the_same_counters_as_the_state(
    checked_runtime: Any,
) -> None:
    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []

    class ProbeTermination(TerminationCondition):
        def __init__(self) -> None:
            pass

        def is_terminated(self, state: Any) -> bool:
            counters = self.progress
            pairs.append(
                (
                    (
                        counters.step,
                        counters.fe,
                        counters.gen,
                        counters.decision_count,
                    ),
                    (state.step, state.fe, state.gen, state.decision_count),
                )
            )
            return state.step >= 2

    optimizer = Optimizer(
        _problem(),
        strategy=_gb(),
        initializer=RandomInitializer(4, 4),
        termination=ProbeTermination(),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert [state for _, state in pairs] == [
        (0, 4, 0, 0),
        (1, 8, 3, 1),
        (2, 12, 6, 2),
    ]
    assert all(progress == state for progress, state in pairs)


def test_progress_outside_a_step_and_for_an_unstarted_island(
    checked_runtime: Any,
) -> None:
    problem = _problem(2)

    def island() -> Optimizer:
        return Optimizer(
            problem.derive(),
            initializer=RandomInitializer(4, 4),
            strategy=DirectStrategy(algorithm=_ga()),
            termination=max_steps(5),
        )

    root = Islands([island(), island()], problem=problem, migration_interval=0)
    with checked_runtime(root, seed=0) as runtime:
        assert runtime.optimizer.progress == Progress(
            step=0, fe=0, decision_count=0, gen=0
        )
        mutation = runtime.optimizer.islands[0].strategy.algorithm.mutation
        with pytest.raises(ConfigurationError) as refused:
            mutation.progress
        assert refused.value.code == "component_unbound"
        assert "has not started" in str(refused.value)
        assert runtime.step() is StepStatus.ADVANCED
        assert mutation.progress.step == 0
        assert mutation.progress.gen == 0
    with pytest.raises(ConfigurationError) as closed:
        mutation.progress
    assert closed.value.code == "component_unbound"


def test_a_component_attached_to_islands_reads_the_islands_counters(
    checked_runtime: Any,
) -> None:
    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []

    class ProbeTermination(TerminationCondition):
        def __init__(self) -> None:
            pass

        def is_terminated(self, state: Any) -> bool:
            counters = self.progress
            pairs.append(
                (
                    (
                        counters.step,
                        counters.fe,
                        counters.gen,
                        counters.decision_count,
                    ),
                    (state.step, state.fe, state.gen, state.decision_count),
                )
            )
            return state.step >= 2

    class ProbeIslands(Islands):
        def __init__(self, *arguments: Any, **options: Any) -> None:
            super().__init__(*arguments, **options)
            self.termination = ProbeTermination()

    problem = _problem(2)

    def island() -> Optimizer:
        return Optimizer(
            problem.derive(),
            initializer=RandomInitializer(4, 4),
            strategy=DirectStrategy(algorithm=_ga()),
            termination=max_steps(5),
        )

    root = ProbeIslands([island(), island()], problem=problem, migration_interval=0)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert [state for _, state in pairs] == [
        (0, 8, 0, 0),
        (1, 16, 1, 0),
        (2, 24, 2, 0),
    ]
    assert all(progress == state for progress, state in pairs)


def test_controller_and_commit_event_read_the_published_gen_at_a_commit_point(
    checked_runtime: Any,
) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=_gb(),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(5),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        controller_reads: list[tuple[int, int, int]] = []
        event_reads: list[tuple[int, int, int]] = []

        class Replacing:
            replaced = False

            def decide(self, state: Any) -> list[Any]:
                gen = runtime.optimizer.strategy.algorithm.mutation.progress.gen
                controller_reads.append((state.step, state.gen, gen))
                if state.step == 1 and not self.replaced:
                    self.replaced = True
                    return [
                        ReplaceComponent(
                            "strategy.algorithm.mutation",
                            MutationPolynomial(eta=21),
                        )
                    ]
                return []

        runtime.add_controller(Replacing())

        def on_commit(event: ConfigurationCommittedEvent) -> None:
            gen = runtime.optimizer.strategy.algorithm.mutation.progress.gen
            context: Any = event.ctx
            event_reads.append((context.step, context.gen, gen))

        runtime.callbacks.register(ConfigurationCommittedEvent, on_commit)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert controller_reads == [(0, 0, 0), (1, 3, 3)]
    assert event_reads == [(1, 3, 3)]


def test_generation_based_strategy_reports_finished_generations_in_order(
    checked_runtime: Any,
) -> None:
    generations: list[int] = []
    steps: list[int] = []
    counts: list[int] = []

    class RecordingMutation(MutationPolynomial):
        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            counters = self.progress
            generations.append(counters.gen)
            steps.append(counters.step)
            counts.append(counters.fe)
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    optimizer = Optimizer(
        _problem(),
        strategy=_gb(RecordingMutation(eta=20)),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
    assert generations == [0, 1, 2, 3, 4, 5]
    assert steps == [1, 1, 1, 2, 2, 2]
    assert counts == [4, 4, 4, 8, 8, 8]


def test_progress_fe_advances_inside_ask_when_solve_evaluates_the_same_problem(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[int, int]] = []
    problem = _problem()

    class SolvingGA(GA):
        def __init__(self, template: Optimizer) -> None:
            super().__init__(
                CrossoverSBX(prob=0.9, eta=15),
                MutationPolynomial(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
            )
            self.template = template

        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: int | None,
            comparator: Any,
        ) -> Any:
            before = self.progress.fe
            self.solve(self.template, key="a")
            after = self.progress.fe
            seen.append((before, after))
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    template = Optimizer(
        initializer=RandomInitializer(2, 2),
        strategy=DirectStrategy(),
        termination=max_gen(1),
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=SolvingGA(template)),
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
    assert seen == [(4, 8), (12, 16)]


def test_a_retried_step_restarts_the_inner_generation_count(
    checked_runtime: Any,
) -> None:
    events: list[tuple[str, int]] = []

    class FailingMutation(MutationPolynomial):
        calls = 0

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            type(self).calls += 1
            events.append(("mutation", self.progress.gen))
            if type(self).calls == 2:
                raise RuntimeError("inner generation failed")
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    class RecordingManager(GlobalSurrogateManager):
        def fit(
            self,
            archive: Any,
            *,
            population: Any = None,
            comparator: Any = None,
            feature_encoder: Any = None,
            progress: Any = None,
        ) -> None:
            events.append(("fit", self.progress.gen))
            super().fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
                progress=progress,
            )

    strategy = GenerationBasedStrategy(
        2,
        algorithm=_ga(FailingMutation(eta=20)),
        acquisition=MeanPrediction(),
        surrogate_manager=RecordingManager(
            RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
        ),
    )
    optimizer = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(4, 4),
        termination=max_steps(2),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="inner generation failed"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
    assert events == [
        ("fit", 0),
        ("mutation", 0),
        ("mutation", 1),
        ("fit", 0),
        ("mutation", 0),
        ("mutation", 1),
        ("mutation", 2),
    ]


def test_generation_based_strategy_reports_nothing_without_an_open_trial() -> None:
    class EmptyAlgorithm(Algorithm):
        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: int | None,
            comparator: Any,
        ) -> Any:
            del archive, n_offspring, comparator
            return population.empty_like(capacity=0)

        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> None:
            del population, offspring, feedback, comparator

    class NoOpManager(GlobalSurrogateManager):
        def fit(
            self,
            archive: Any,
            *,
            population: Any = None,
            comparator: Any = None,
            feature_encoder: Any = None,
            progress: Any = None,
        ) -> None:
            del archive, population, comparator, feature_encoder, progress

    strategy = GenerationBasedStrategy(
        2,
        algorithm=EmptyAlgorithm(),
        acquisition=MeanPrediction(),
        surrogate_manager=NoOpManager(
            RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
        ),
    )
    problem = _problem(2)
    population = Population([PopulationAttribute("x", np.float64, (2,))], 2)
    population.extend({"x": np.array([[0.0, 0.0], [0.5, 0.5]])})
    with standalone(strategy, problem=problem, rng=np.random.default_rng(0)):
        proposal = strategy.propose(
            population,
            None,
            progress=Progress(step=1, fe=0, decision_count=0, gen=0),
            limit=8,
            comparator=SingleObjectiveComparator(),
        )
    assert len(proposal.candidates) == 0


def test_accuracy_copies_read_the_original_progress(checked_runtime: Any) -> None:
    seen: list[Progress] = []

    class ReadingSurrogate(RBFSurrogate):
        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            seen.append(self.progress)
            super().fit(train_x, train_y)

    train_x = np.arange(12.0).reshape(6, 2)
    train_y = np.sum(train_x**2, axis=1, keepdims=True)
    surrogate = ReadingSurrogate(GaussianKernel())
    with standalone(
        surrogate,
        rng=np.random.default_rng(0),
        step=3,
        fe=17,
        gen=2,
        decision_count=4,
    ):
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2).evaluate(
            surrogate, train_x, train_y
        )
    assert seen
    assert all(
        progress == Progress(step=3, fe=17, decision_count=4, gen=2)
        for progress in seen
    )

    seen.clear()
    surrogate = ReadingSurrogate(GaussianKernel())
    optimizer = Optimizer(
        _problem(),
        strategy=IndividualBasedStrategy(
            0.5,
            algorithm=_ga(),
            surrogate_manager=GlobalSurrogateManager(
                surrogate,
                accuracy_evaluator=KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2),
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(6, 6),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.step()
        runtime.step()
    assert len(seen) > 1
    assert all(progress == seen[0] for progress in seen)
    assert seen[0].step == 1
