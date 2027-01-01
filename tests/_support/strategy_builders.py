"""Factories that assemble strategies and their algorithms for tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from _support.component_fakes import FaultyGlobalManager
from _support.operator_fixtures import MeanCrossover, PairSwapCrossover, ShiftMutation
from _support.problems import Problem
from saealib import (
    GA,
    PSO,
    CrossoverBLXAlpha,
    GenerationBasedStrategy,
    GenomeGA,
    IndividualBasedStrategy,
    MutationUniform,
    PreSelectionStrategy,
    RandomInitializer,
    SequentialSelection,
    TournamentSelection,
    TruncationSelection,
)
from saealib.acquisition import MeanPrediction
from saealib.component.position import Position
from saealib.crossover import OrderCrossover
from saealib.crossover.crossover import Crossover
from saealib.diagnostics import Severity
from saealib.execution.driving import Optimizer
from saealib.execution.preparation import preparation_diagnostics
from saealib.mutation import SequenceMutation, SwapMutation
from saealib.mutation.mutation import Mutation
from saealib.strategy.direct import DirectStrategy
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.termination import max_gen

GA_OPERATOR_FIELDS = (
    "crossover",
    "mutation",
    "parent_selection",
    "survivor_selection",
    "integer_crossover",
    "integer_mutation",
    "categorical_crossover",
    "categorical_mutation",
    "duplicate_elimination",
    "variation_execution",
)


def baseline_ga(
    problem: Problem | None = None,
    *,
    cls: type = GA,
    deterministic: bool = False,
    **options: Any,
) -> Any:
    crossover = (
        MeanCrossover() if deterministic else CrossoverBLXAlpha(prob=1.0, alpha=0.4)
    )
    mutation = ShiftMutation() if deterministic else MutationUniform(prob_var=0.5)
    base = GA(crossover, mutation, SequentialSelection(), TruncationSelection())
    values = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}
    return base if cls is GA and not options else cls(**values, **options)


def plain_ga(*, crossover: Any = None, mutation: Any = None) -> GA:
    return GA(
        crossover=(
            CrossoverBLXAlpha(prob=1.0, alpha=0.4) if crossover is None else crossover
        ),
        mutation=MutationUniform(prob_var=0.5) if mutation is None else mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def tournament_genome_algorithm(problem: Problem) -> Any:
    return GenomeGA(
        OrderCrossover(), SwapMutation(), TournamentSelection(2), TruncationSelection()
    )


def partial_population_pso(problem: Problem) -> Any:
    base = PSO()

    class ShortSwarm(PSO):
        _requires_full_population = True

        def ask(self, population, archive, *, n_offspring, comparator):
            full = super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )
            return full.extract(np.arange(1))

    return ShortSwarm(w=base.w, c1=base.c1, c2=base.c2, v_max=base.v_max)


def rbf_surrogate_manager(
    surrogate: Any = None, *, recording: bool = False, end_failures: Any = ()
) -> Any:
    surrogate = RBFSurrogate(GaussianKernel()) if surrogate is None else surrogate
    base = GlobalSurrogateManager(surrogate)
    if recording or end_failures:
        return FaultyGlobalManager(
            surrogate=base.surrogate,
            training_set=base.training_set,
            accuracy_evaluator=base.accuracy_evaluator,
            end_failures=end_failures,
        )
    return base


def individual_strategy(
    problem: Problem,
    *,
    algorithm: Any = None,
    manager: Any = None,
    acquisition: Any = None,
    ratio: float = 0.4,
    **options: Any,
) -> IndividualBasedStrategy:
    return IndividualBasedStrategy(
        ratio,
        algorithm=baseline_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=rbf_surrogate_manager() if manager is None else manager,
        acquisition=MeanPrediction() if acquisition is None else acquisition,
        **options,
    )


def preparation_errors(strategy: Any, problem: Problem) -> tuple[Any, ...]:
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return tuple(d for d in diagnostics if d.severity is Severity.ERROR)


def encoder_diagnostics(strategy: Any, problem: Problem) -> tuple[Any, ...]:
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(8, 5), termination=max_gen(2)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return tuple(
        d
        for d in diagnostics
        if d.code
        in {
            "feature_encoder_default_selected",
            "component_protocol_mismatch",
            "unresolved_service",
        }
        and d.path == Position.parse("strategy")
    )


_DEFAULT = object()


def generation_strategy(
    problem: Any,
    *,
    gen_ctrl: Any = 2,
    algorithm: Any = None,
    manager: Any = _DEFAULT,
    acquisition: Any = _DEFAULT,
    **options: Any,
) -> Any:
    return GenerationBasedStrategy(
        gen_ctrl,
        algorithm=baseline_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=rbf_surrogate_manager() if manager is _DEFAULT else manager,
        acquisition=MeanPrediction() if acquisition is _DEFAULT else acquisition,
        **options,
    )


def preselection_strategy(
    problem,
    *,
    algorithm=None,
    manager=None,
    acquisition=None,
    n_candidates: Any = 10,
    n_select: Any = 3,
    **options: Any,
):
    return PreSelectionStrategy(
        n_candidates,
        n_select,
        algorithm=baseline_ga(problem) if algorithm is None else algorithm,
        surrogate_manager=rbf_surrogate_manager() if manager is None else manager,
        acquisition=MeanPrediction() if acquisition is None else acquisition,
        **options,
    )


def genome_ga(crossover: Any = None, mutation: Any = None) -> GenomeGA:
    return GenomeGA(
        OrderCrossover() if crossover is None else crossover,
        SwapMutation() if mutation is None else mutation,
        SequentialSelection(),
        TruncationSelection(),
    )


def genome_algorithm(problem: Problem, mutation: Any = None) -> Any:
    return genome_ga(mutation=mutation)


def sequence_genome_algorithm(problem: Problem) -> Any:
    return GenomeGA(
        PairSwapCrossover(),
        SequenceMutation(alphabet=tuple(range(8)), min_length=2, max_length=6),
        SequentialSelection(),
        TruncationSelection(),
    )


def configured_swarm(problem: Problem, cls: type = PSO, **options: Any) -> Any:
    """Return a driven swarm of ``cls`` with the settings given to ``PSO``."""
    component = PSO(**options)
    if cls is PSO:
        return component
    return cls(
        w=component.w,
        c1=component.c1,
        c2=component.c2,
        v_max=component.v_max,
    )


def direct_strategy_for_algorithm(
    algorithm: Any, n_offspring: int | None = 3, **options: Any
) -> Any:
    return DirectStrategy(n_offspring=n_offspring, algorithm=algorithm, **options)


def direct_ga(
    *,
    crossover: Crossover | None = None,
    mutation: Mutation | None = None,
) -> GA:
    return GA(
        crossover=MeanCrossover() if crossover is None else crossover,
        mutation=ShiftMutation() if mutation is None else mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def driven_direct_strategy(
    problem: Problem,
    *,
    n_offspring: int | None = 3,
    crossover: Crossover | None = None,
    mutation: Mutation | None = None,
    algorithm: Any = None,
    **options: Any,
) -> Any:
    if algorithm is None:
        algorithm = direct_ga(crossover=crossover, mutation=mutation)
    return DirectStrategy(n_offspring=n_offspring, algorithm=algorithm, **options)


def strategy_of_kind(kind: str, problem: Problem) -> Any:
    if kind == "direct":
        return DirectStrategy(n_offspring=3, algorithm=baseline_ga(problem))
    if kind == "ib":
        return individual_strategy(problem)
    if kind == "ps":
        return preselection_strategy(problem, algorithm=baseline_ga(problem))
    assert kind == "gb"
    return generation_strategy(problem, gen_ctrl=0, manager=None, acquisition=None)


def diagnostics_root(strategy, initializer=None):
    return Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5) if initializer is None else initializer,
        termination=max_gen(2),
    )


def diagnostics_for_code(
    root: Optimizer,
    problem: Problem,
    code: str,
    *,
    evaluator: object | None = None,
) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem, evaluator=evaluator)
    return [item for item in diagnostics if item.code == code]
