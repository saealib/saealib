"""Progress counters of components inside a driven run."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.branch_templates import Caller
from _support.scripted_evaluators import HeldEvaluator

from saealib import (
    GA,
    PSO,
    ArchiveObjectiveSet,
    ConfigurationError,
    CrossoverSBX,
    DirectStrategy,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    Islands,
    LHSInitializer,
    MeanPrediction,
    MutationPolynomial,
    NSGA3Comparator,
    Optimizer,
    Population,
    PopulationAttribute,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    SingleObjectiveComparator,
    Termination,
    TerminationCondition,
    TournamentSelection,
    TruncationSelection,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    runtime_parameters,
    stalled,
    standalone,
)
from saealib.algorithms import Algorithm
from saealib.callback import ConfigurationCommittedEvent
from saealib.evaluators import EvaluationLimits, Evaluator, SerialEvaluator
from saealib.exceptions import ReplacementRejectedError
from saealib.execution import ReplaceComponent, SetParameter
from saealib.execution.driving import Progress, StepStatus
from saealib.execution.transition import EvaluateRequest, Transition
from saealib.planning import EvaluationPlan, EvaluationPlanner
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


class _MaxFeMutation(MutationPolynomial):
    reads = ("progress.max_fe",)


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


def test_post_fit_function_receives_the_manager_progress(
    checked_runtime: Any,
) -> None:
    seen: list[Progress] = []

    def hook(train_x: np.ndarray, train_y: np.ndarray, ctx: Any) -> None:
        del train_x, train_y
        seen.append(ctx)

    surrogate = RBFSurrogate(GaussianKernel()).with_post_fit(hook)
    manager = GlobalSurrogateManager(surrogate, ArchiveObjectiveSet())
    strategy = GenerationBasedStrategy(
        2,
        algorithm=_ga(),
        acquisition=MeanPrediction(),
        surrogate_manager=manager,
    )
    optimizer = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(4, 4),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert seen
    assert all(isinstance(ctx, Progress) for ctx in seen)
    assert all(ctx.step == 1 and ctx.fe == 4 and ctx.gen == 0 for ctx in seen)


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

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    class RecordingGA(GA):
        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> Population:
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
            population = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    class RecordingStrategy(DirectStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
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
            population = super().apply_results(
                results,
                population,
                archive,
                comparator=comparator,
            )
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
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

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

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

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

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

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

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

        reads = (
            "progress.fe",
            "progress.step",
            "progress.gen",
            "progress.decision_count",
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

        reads = (
            "progress.gen",
            "progress.step",
            "progress.fe",
            "progress.decision_count",
        )

    class RecordingManager(GlobalSurrogateManager):
        def fit(
            self,
            archive: Any,
            *,
            population: Any = None,
            comparator: Any = None,
            feature_encoder: Any = None,
        ) -> None:
            events.append(("fit", self.progress.gen))
            super().fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )

        reads = (
            "progress.gen",
            "progress.step",
            "progress.fe",
            "progress.decision_count",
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
        ) -> Population:
            del offspring, feedback, comparator
            return population

    class NoOpManager(GlobalSurrogateManager):
        def fit(
            self,
            archive: Any,
            *,
            population: Any = None,
            comparator: Any = None,
            feature_encoder: Any = None,
        ) -> None:
            del archive, comparator, feature_encoder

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

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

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


class _CustomTerminationCondition(TerminationCondition):
    def __init__(self) -> None:
        pass

    def is_terminated(self, state: Any) -> bool:
        return False


class _InheritedTermination(Termination):
    pass


class _OverriddenTermination(Termination):
    def is_terminated(self, state: Any) -> bool:
        return super().is_terminated(state)


_MAX_FE_CASES = [
    ("max_fe", lambda: max_fe(100), 100),
    ("max_gen", lambda: max_gen(5), None),
    ("max_steps", lambda: max_steps(5), None),
    ("f_target", lambda: f_target(0.5), None),
    ("stalled", lambda: stalled(3), None),
    ("termination_conditions", lambda: Termination(max_fe(80), max_fe(120)), 80),
    ("termination_mixed", lambda: Termination(max_gen(5), max_fe(100)), 100),
    ("termination_unknown", lambda: Termination(max_gen(5), max_gen(8)), None),
    (
        "termination_with_nested_or",
        lambda: Termination(max_fe(80), max_fe(100) | max_fe(60)),
        60,
    ),
    ("or_conditions", lambda: max_fe(100) | max_fe(200), 100),
    ("or_unknown_side", lambda: max_fe(100) | max_gen(5), 100),
    ("or_unknown_both", lambda: max_gen(5) | max_gen(8), None),
    ("and_conditions", lambda: max_fe(100) & max_fe(200), 200),
    ("and_unknown_right", lambda: max_fe(100) & max_gen(5), None),
    ("and_unknown_left", lambda: max_gen(5) & max_fe(100), None),
    ("not_condition", lambda: ~max_fe(100), None),
    ("nested_or_under_and", lambda: (max_fe(100) | max_fe(200)) & max_fe(150), 150),
    ("nested_and_under_or", lambda: max_fe(100) | (max_fe(200) & max_fe(300)), 100),
    (
        "nested_or_under_and_unknown",
        lambda: max_fe(100) & (max_fe(200) | max_gen(5)),
        200,
    ),
    ("custom_condition", lambda: _CustomTerminationCondition(), None),
    (
        "termination_with_custom",
        lambda: Termination(_CustomTerminationCondition()),
        None,
    ),
    ("inherited_termination", lambda: _InheritedTermination(max_fe(70)), 70),
    ("overridden_termination", lambda: _OverriddenTermination(max_fe(70)), None),
]


def _budget_problem(
    hard_max_fe: int | None = None,
    *,
    source: Problem | None = None,
) -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * 3,
        ub=[1.0] * 3,
        source=source,
        hard_max_fe=hard_max_fe,
    )


@pytest.mark.parametrize(
    ("termination", "expected"),
    [
        pytest.param(termination, expected, id=name)
        for name, termination, expected in _MAX_FE_CASES
    ],
)
def test_progress_max_fe_combines_the_termination_conditions(
    checked_runtime: Any,
    termination: Any,
    expected: int | None,
) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(_MaxFeMutation(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=termination(),
    )
    if expected is None:
        with (
            pytest.raises(ConfigurationError) as refused,
            checked_runtime(optimizer, seed=0),
        ):
            pass
        assert refused.value.code == "unknown_max_fe"
    else:
        with checked_runtime(optimizer, seed=0) as runtime:
            progress = runtime.optimizer.strategy.algorithm.mutation.progress
            assert progress.max_fe == expected


_PROBLEM_BUDGET_CASES = [
    (
        "hard_limit",
        lambda: max_gen(5),
        lambda: _budget_problem(80),
        80,
    ),
    (
        "termination_smaller_than_hard",
        lambda: max_fe(100),
        lambda: _budget_problem(200),
        100,
    ),
    (
        "hard_smaller_than_termination",
        lambda: max_fe(100),
        lambda: _budget_problem(50),
        50,
    ),
    (
        "source_chain_smallest",
        lambda: max_fe(200),
        lambda: _budget_problem(150, source=_budget_problem(90)),
        90,
    ),
    (
        "termination_smaller_than_source_chain",
        lambda: max_fe(80),
        lambda: _budget_problem(150, source=_budget_problem(90)),
        80,
    ),
    (
        "derived_problem_keeps_source",
        lambda: max_gen(5),
        lambda: _budget_problem(140).derive(hard_max_fe=100),
        100,
    ),
    (
        "derived_problem_without_hard_uses_source",
        lambda: max_gen(5),
        lambda: _budget_problem(70).derive(),
        70,
    ),
    (
        "derived_problem_own_hard",
        lambda: max_gen(5),
        lambda: _budget_problem().derive(hard_max_fe=140),
        140,
    ),
    (
        "unknown_termination_with_hard",
        lambda: max_fe(100) & max_gen(5),
        lambda: _budget_problem(70),
        70,
    ),
    (
        "not_condition_with_hard",
        lambda: ~max_fe(100),
        lambda: _budget_problem(30),
        30,
    ),
    (
        "all_unknown",
        lambda: max_gen(5),
        lambda: _budget_problem().derive(),
        None,
    ),
]


@pytest.mark.parametrize(
    ("termination", "problem", "expected"),
    [
        pytest.param(termination, problem, expected, id=name)
        for name, termination, problem, expected in _PROBLEM_BUDGET_CASES
    ],
)
def test_progress_max_fe_combines_the_problem_source_chain(
    checked_runtime: Any,
    termination: Any,
    problem: Any,
    expected: int | None,
) -> None:
    optimizer = Optimizer(
        problem(),
        strategy=DirectStrategy(algorithm=_ga(_MaxFeMutation(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=termination(),
    )
    if expected is None:
        with (
            pytest.raises(ConfigurationError) as refused,
            checked_runtime(optimizer, seed=0),
        ):
            pass
        assert refused.value.code == "unknown_max_fe"
    else:
        with checked_runtime(optimizer, seed=0) as runtime:
            progress = runtime.optimizer.strategy.algorithm.mutation.progress
            assert progress.max_fe == expected


def test_progress_max_fe_does_not_come_from_the_remaining_budget(
    checked_runtime: Any,
) -> None:
    reads: list[tuple[int, int]] = []

    class FirstThree(EvaluationPlanner):
        def plan(
            self,
            candidates: Any,
            acquisition: Any,
            *,
            limit: Any = None,
            ratio: Any = None,
            k: Any = None,
        ) -> EvaluationPlan:
            del acquisition, limit, ratio, k
            ids = np.asarray(
                candidates.get_array("id")[: len(candidates)], dtype=np.int64
            )[:3]
            return EvaluationPlan.of(ids) if len(ids) else EvaluationPlan()

    class RecordingTransition(Transition):
        def __init__(self, ids: np.ndarray) -> None:
            self.ids = ids
            self.outcomes: list[Any] = []

        def apply(self, tctx: Any) -> Any:
            outcome = yield EvaluateRequest(self.ids)
            self.outcomes.append(outcome)

    class ReadingEvaluator(Evaluator):
        def __init__(self) -> None:
            self.runtime: Any = None

        @property
        def evaluation_limits(self) -> EvaluationLimits:
            return EvaluationLimits(max_pending=1)

        def evaluate_batch(self, x: Any, problem: Any) -> Any:
            return SerialEvaluator().evaluate_batch(x, problem)

        def submit(self, request: Any, problem: Any) -> Any:
            progress = self.runtime.optimizer.progress
            reads.append((progress.max_fe, progress.fe))
            return super().submit(request, problem)

        def collect(self, handle: Any, *, wait: bool = True) -> Any:
            return super().collect(handle, wait=wait)

        def acknowledge(self, handle: Any, sequence: int) -> None:
            super().acknowledge(handle, sequence)

    class ReadingOptimizer(Optimizer):
        reads = ("progress.step", "progress.max_fe")

    evaluator = ReadingEvaluator()
    optimizer = ReadingOptimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=PSO(), evaluation_planner=FirstThree()),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(100),
    )
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        evaluator.runtime = runtime
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimizer.observation.population
        f = np.asarray(population.get_array("f")[: len(population), 0])
        ids = np.asarray(population.get_array("id")[: len(population)], dtype=np.int64)[
            np.isnan(f)
        ]
        assert len(ids) > 1
        baseline = len(reads)
        transition = RecordingTransition(ids)
        runtime.request(
            ReplaceComponent("strategy.algorithm", PSO(), transition=transition)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert len(reads) > baseline
        assert transition.outcomes
        assert len(transition.outcomes[0].candidate_ids) == len(ids)
        assert all(max_fe_value == 100 for max_fe_value, _ in reads)


def test_create_runtime_refuses_a_reader_of_an_unknown_max_fe(
    checked_runtime: Any,
) -> None:
    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

    unknown = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(unknown, seed=0),
    ):
        pass
    assert refused.value.code == "unknown_max_fe"
    assert any(
        diagnostic.code == "unknown_max_fe"
        and "hard_max_fe" in diagnostic.message
        and "reads_max_fe = False" not in diagnostic.message
        and all(
            "reads_max_fe = False" not in resolution
            for resolution in diagnostic.resolutions
        )
        for diagnostic in refused.value.diagnostics
    )

    for problem, termination, expected in (
        (_problem(), max_fe(20), 20),
        (_budget_problem(30), max_gen(2), 30),
    ):
        allowed = Optimizer(
            problem,
            strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
            initializer=RandomInitializer(2, 2),
            termination=termination,
        )
        with checked_runtime(allowed, seed=0) as runtime:
            assert (
                runtime.optimizer.strategy.algorithm.mutation.progress.max_fe
                == expected
            )


def test_commit_point_refuses_unknown_max_fe_after_a_change(
    checked_runtime: Any,
) -> None:
    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

    @runtime_parameters("enabled")
    class ToggleReads(MutationPolynomial):
        def __init__(self, enabled: bool = False) -> None:
            super().__init__(eta=20)
            self.enabled = enabled

        @property
        def reads(self) -> tuple[str, ...]:
            return ("progress.max_fe",) if self.enabled else ()

    def optimizer(mutation: Any, termination: Any) -> Optimizer:
        return Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=_ga(mutation)),
            initializer=RandomInitializer(2, 2),
            termination=termination,
        )

    cases = [
        (
            optimizer(ReadsMaxFe(eta=20), max_fe(20)),
            lambda: ReplaceComponent("termination", max_gen(2)),
        ),
        (
            optimizer(MutationPolynomial(eta=20), max_gen(2)),
            lambda: ReplaceComponent("strategy.algorithm.mutation", ReadsMaxFe(eta=20)),
        ),
    ]
    for current, command in cases:
        with checked_runtime(current, seed=0, on_rejection="stop") as runtime:
            assert runtime.step() is StepStatus.ADVANCED
            observation = runtime.optimizer.observation
            termination = runtime.optimizer.termination
            mutation = runtime.optimizer.strategy.algorithm.mutation
            request = command()
            runtime.request(request)
            with pytest.raises(ReplacementRejectedError) as rejected:
                runtime.step()
            assert rejected.value.recoverable is True
            assert [d.code for d in rejected.value.diagnostics] == ["unknown_max_fe"]
            assert runtime.optimizer.observation is observation
            assert runtime.optimizer.termination is termination
            assert runtime.optimizer.strategy.algorithm.mutation is mutation
            assert getattr(mutation, "enabled", False) is False


def test_solve_and_branch_templates_check_max_fe_at_the_call(
    checked_runtime: Any,
) -> None:
    reads: list[int] = []

    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

        def mutate_batch(
            self, candidates_batch: Any, mutate_range: Any, rng: Any = None
        ) -> Any:
            reads.append(self.progress.max_fe)
            return super().mutate_batch(candidates_batch, mutate_range, rng)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    def template() -> Optimizer:
        return Optimizer(
            strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )

    for method in ("solve", "branch"):
        caller = Caller(lambda strategy, progress: None)
        caller.inner = template()

        def action(strategy: Caller, progress: Any, method: str = method) -> None:
            if progress.step == 1:
                getattr(strategy, method)(strategy.inner, key="a")

        caller.action = action
        outer = Optimizer(
            _problem(),
            strategy=caller,
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
        )
        with checked_runtime(outer, seed=0) as runtime:
            assert runtime.step() is StepStatus.ADVANCED
            with pytest.raises(ConfigurationError) as refused:
                runtime.step()
            assert refused.value.code == "unknown_max_fe"
            assert any(
                diagnostic.code == "unknown_max_fe"
                for diagnostic in refused.value.diagnostics
            )

    reads.clear()
    caller = Caller(lambda strategy, progress: None)
    caller.inner = template()

    def run_known(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(strategy.inner, key="a")

    caller.action = run_known
    outer = Optimizer(
        _budget_problem(20),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with checked_runtime(outer, seed=0) as runtime:
        runtime.run()
    assert reads == [20]


def test_set_parameter_changes_max_fe_and_nested_conditions_for_later_reads(
    checked_runtime: Any,
) -> None:
    reads: list[int] = []

    class RecordingMutation(MutationPolynomial):
        def mutate_batch(
            self, candidates_batch: Any, mutate_range: Any, rng: Any = None
        ) -> Any:
            reads.append(self.progress.max_fe)
            return super().mutate_batch(candidates_batch, mutate_range, rng)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    def optimizer(termination: Any) -> Optimizer:
        return Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=_ga(RecordingMutation(eta=20))),
            initializer=RandomInitializer(2, 2),
            termination=termination,
        )

    def run(
        termination: Any,
        commands: list[tuple[SetParameter, int]],
    ) -> None:
        reads.clear()
        with checked_runtime(optimizer(termination), seed=0) as runtime:
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
            for command, expected_after in commands:
                runtime.request(command)
                assert runtime.step() is StepStatus.ADVANCED
                assert reads[-1] == expected_after
            assert len(reads) == 1 + len(commands)

    run(
        max_fe(100),
        [(SetParameter("termination", "value", 60), 60)],
    )
    run(
        Termination(max_fe(100) | max_fe(200)),
        [
            (SetParameter("termination.conditions[0].left", "value", 40), 40),
            (
                SetParameter("termination.conditions[0].right", "value", 30),
                30,
            ),
        ],
    )
    run(
        Termination(max_fe(100) & max_fe(200)),
        [
            (
                SetParameter("termination.conditions[0].left", "value", 250),
                250,
            ),
            (
                SetParameter("termination.conditions[0].right", "value", 300),
                300,
            ),
        ],
    )


def test_an_island_reads_its_own_termination_and_problem_chain(
    checked_runtime: Any,
) -> None:
    def mutation_with_log(log: list[int]) -> MutationPolynomial:
        class IslandMutation(MutationPolynomial):
            def __init__(self, eta: int = 20) -> None:
                super().__init__(eta=eta)

            def mutate_batch(
                self, candidates_batch: Any, mutate_range: Any, rng: Any = None
            ) -> Any:
                log.append(self.progress.max_fe)
                return super().mutate_batch(candidates_batch, mutate_range, rng)

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
                "progress.max_fe",
            )

        return IslandMutation(eta=20)

    first_reads: list[int] = []
    second_reads: list[int] = []
    root_problem = _budget_problem(60)
    first = Optimizer(
        root_problem.derive(hard_max_fe=50),
        strategy=DirectStrategy(algorithm=_ga(mutation_with_log(first_reads))),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(20),
    )
    second = Optimizer(
        root_problem.derive(hard_max_fe=90),
        strategy=DirectStrategy(algorithm=_ga(mutation_with_log(second_reads))),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(75),
    )
    root = Islands([first, second], problem=root_problem, migration_interval=0)
    root.termination = max_steps(2)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert first_reads and set(first_reads) == {20}
    assert second_reads and set(second_reads) == {60}


def test_template_max_fe_changes_are_decided_at_the_call_problem(
    checked_runtime: Any,
) -> None:
    reads: list[tuple[Any, int]] = []

    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

        def mutate_batch(
            self, candidates_batch: Any, mutate_range: Any, rng: Any = None
        ) -> Any:
            reads.append((self.eta, self.progress.max_fe))
            return super().mutate_batch(candidates_batch, mutate_range, rng)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    def template(problem: Problem | None = None) -> Optimizer:
        return Optimizer(
            problem,
            strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )

    results: list[Any] = []
    caller = Caller(lambda strategy, progress: None)
    caller.inner = template()

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner,
                    key="a",
                    problem=_budget_problem(50),
                )
            )

    caller.action = action
    outer = Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    with checked_runtime(outer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            SetParameter("strategy.inner.strategy.algorithm.mutation", "eta", 5)
        )
        runtime.request(SetParameter("strategy.inner.termination", "value", 2))
        assert runtime.step() is StepStatus.ADVANCED
        assert results and results[0].fe > 0
        assert reads and set(reads) == {(5, 50)}

    caller_with_problem = Caller(lambda strategy, progress: None)
    caller_with_problem.inner = template(_problem())
    outer_with_problem = Optimizer(
        _problem(),
        strategy=caller_with_problem,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(outer_with_problem, seed=0),
    ):
        pass
    assert refused.value.code == "unknown_max_fe"


def test_islands_without_problem_check_max_fe_before_run_and_commit(
    checked_runtime: Any,
) -> None:
    calls = {"n": 0}
    reads: list[int] = []

    def problem(hard_max_fe: int | None = None) -> Problem:
        def score(x: Any) -> float:
            calls["n"] += 1
            return float(np.sum(np.asarray(x, dtype=float) ** 2))

        return Problem(
            score,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            hard_max_fe=hard_max_fe,
        )

    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

        def mutate_batch(
            self, candidates_batch: Any, mutate_range: Any, rng: Any = None
        ) -> Any:
            reads.append(self.progress.max_fe)
            return super().mutate_batch(candidates_batch, mutate_range, rng)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    def island(mutation: Any = None) -> Optimizer:
        return Optimizer(
            strategy=DirectStrategy(
                algorithm=_ga(ReadsMaxFe(eta=20)) if mutation is None else _ga(mutation)
            ),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(3),
        )

    unknown_problem = problem()
    root = Islands([island()], problem=unknown_problem, migration_interval=0)
    diagnostics = root.diagnose()
    assert any(
        diagnostic.code == "unknown_max_fe"
        and str(diagnostic.path) == "islands[0].strategy.algorithm.mutation"
        for diagnostic in diagnostics
    )
    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(root, seed=0),
    ):
        pass
    assert refused.value.code == "unknown_max_fe"
    assert calls["n"] == 0

    explicit = island()
    explicit._requested_problem = unknown_problem.derive()
    explicit_root = Islands([explicit], problem=unknown_problem, migration_interval=0)
    with (
        pytest.raises(ConfigurationError) as refused_explicit,
        checked_runtime(explicit_root, seed=0),
    ):
        pass
    assert refused_explicit.value.code == "unknown_max_fe"
    assert calls["n"] == 0

    nested_root = Islands(
        [Islands([island()], migration_interval=0)],
        problem=problem(),
        migration_interval=0,
    )
    nested_diagnostics = nested_root.diagnose()
    assert any(
        diagnostic.code == "unknown_max_fe"
        and str(diagnostic.path) == "islands[0].islands[0].strategy.algorithm.mutation"
        for diagnostic in nested_diagnostics
    )
    with (
        pytest.raises(ConfigurationError) as refused_nested,
        checked_runtime(nested_root, seed=0),
    ):
        pass
    assert refused_nested.value.code == "unknown_max_fe"
    assert calls["n"] == 0

    known_root = Islands([island()], problem=problem(100), migration_interval=0)
    known_root.termination = max_gen(1)
    with checked_runtime(known_root, seed=0) as runtime:
        runtime.run()
    assert reads and set(reads) == {100}

    calls["n"] = 0
    commit_root = Islands(
        [island(MutationPolynomial(eta=20))],
        problem=problem(),
        migration_interval=0,
    )
    commit_root.termination = max_gen(1)
    with checked_runtime(commit_root, seed=0, on_rejection="stop") as runtime:
        runtime.request(
            ReplaceComponent(
                "islands[0].strategy.algorithm.mutation", ReadsMaxFe(eta=20)
            )
        )
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert [d.code for d in rejected.value.diagnostics] == ["unknown_max_fe"]
    assert calls["n"] == 0


def test_optimizer_subclass_template_solve_reads_max_fe_from_the_call_problem(
    checked_runtime: Any,
) -> None:
    reads: list[int] = []
    solved: list[int] = []

    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

        def mutate_batch(
            self, candidates_batch: Any, mutate_range: Any, rng: Any = None
        ) -> Any:
            reads.append(self.progress.max_fe)
            return super().mutate_batch(candidates_batch, mutate_range, rng)

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    def template() -> Optimizer:
        return Optimizer(
            strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )

    class OuterWithTemplate(Optimizer):
        def __init__(
            self, problem: Problem, *, template: Optimizer, **options: Any
        ) -> None:
            super().__init__(problem, **options)
            self.template = template

        def propose(
            self,
            population: Any,
            archive: Any,
            pareto_archive: Any,
            *,
            limit: int | None,
        ) -> Any:
            result = self.solve(
                self.template, key="template", problem=_budget_problem(30)
            )
            solved.append(result.fe)
            return super().propose(
                population,
                archive,
                pareto_archive,
                limit=limit,
            )

    optimizer = OuterWithTemplate(
        _problem(),
        template=template(),
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert solved and solved[0] > 0
    assert reads and set(reads) == {30}


def test_islands_own_termination_decides_max_fe_although_should_stop_is_overridden(
    checked_runtime: Any,
) -> None:
    reads: list[int] = []

    class ReaderCondition(TerminationCondition):
        def __init__(self) -> None:
            pass

        def is_terminated(self, state: Any) -> bool:
            reads.append(self.progress.max_fe)
            return False

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "progress.max_fe",
        )

    problem = _problem()
    islands = [
        Optimizer(
            problem.derive(),
            initializer=RandomInitializer(4, 4),
            strategy=DirectStrategy(algorithm=_ga()),
            termination=max_gen(2),
        )
        for _ in range(2)
    ]
    root = Islands(islands, problem=problem, migration_interval=0)
    root.termination = Termination(max_fe(24), ReaderCondition())
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert reads and set(reads) == {24}


def test_island_comparator_change_before_first_step_is_refused(
    checked_runtime: Any,
) -> None:
    problem = Problem(
        lambda x: np.array(
            [
                float(np.sum((np.asarray(x, dtype=float) - 0.5) ** 2)),
                float(np.sum((np.asarray(x, dtype=float) + 0.5) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )

    def island() -> Optimizer:
        return Optimizer(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )

    optimizer = Islands([island(), island()], problem=problem, migration_interval=0)
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        runtime.request(
            ReplaceComponent("islands[0].comparator", NSGA3Comparator(np.eye(3)))
        )
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert [d.code for d in refused.value.diagnostics] == [
            "reference_points_dimension_mismatch"
        ]
        assert runtime.step() is StepStatus.ADVANCED


def test_unstarted_island_termination_losing_max_fe_is_refused(
    checked_runtime: Any,
) -> None:
    calls = {"n": 0}

    def problem() -> Problem:
        def score(x: Any) -> float:
            calls["n"] += 1
            return float(np.sum(np.asarray(x, dtype=float) ** 2))

        return Problem(
            score,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
        )

    class ReadsMaxFe(MutationPolynomial):
        reads = ("progress.max_fe",)

    island = Optimizer(
        strategy=DirectStrategy(algorithm=_ga(ReadsMaxFe(eta=20))),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(100),
    )
    optimizer = Islands([island], problem=problem(), migration_interval=0)
    optimizer.termination = max_gen(1)
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        runtime.request(ReplaceComponent("islands[0].termination", max_gen(2)))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert [d.code for d in refused.value.diagnostics] == ["unknown_max_fe"]
        assert calls["n"] == 0
