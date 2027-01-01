"""Strategies that record the calls of their algorithms and swarms."""

from __future__ import annotations

from typing import Any

from _support.collection_helpers import collection_ids, visible_collection_ids
from _support.sticky import StickyList
from _support.strategy_builders import GA_OPERATOR_FIELDS, plain_ga
from saealib.algorithm import (
    GA,
    PSO,
)
from saealib.execution.driving import Proposal
from saealib.problem import Problem
from saealib.strategy import OptimizationStrategy


class RecordingStepStrategy(OptimizationStrategy):
    """Record the step and the population each generation is asked for."""

    def __init__(self) -> None:
        self.proposed: list[tuple[int, list[int]]] = StickyList()
        self.applied: list[int] = StickyList()

    def propose(self, population, archive, *, limit, comparator=None):
        self.proposed.append((self.progress.step, visible_collection_ids(population)))
        return Proposal(candidates=population.empty_like(capacity=0))

    def apply_results(self, results, population, archive, *, comparator=None):
        self.applied.append(self.progress.step)
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def recording_ga(
    problem: Problem, *, fail_ask_at: Any = (), fail_tell_at: Any = ()
) -> RecordingGA:
    """Return a recording driven algorithm of the standard settings."""
    settings = plain_ga()
    return RecordingGA(
        **{name: getattr(settings, name) for name in GA_OPERATOR_FIELDS},
        fail_ask_at=fail_ask_at,
        fail_tell_at=fail_tell_at,
    )


class RecordingGA(GA):
    """Record the asks and tells of a driven algorithm and fail on request.

    Both records are lists and a failure is queued by the ordinal of the call:
    a run journals attribute writes, so a counter would be rolled back with the
    failed trial the test counts.
    """

    def __init__(
        self, *, fail_ask_at: Any = (), fail_tell_at: Any = (), **options: Any
    ) -> None:
        super().__init__(**options)
        self.fail_ask_at = StickyList(fail_ask_at)
        self.fail_tell_at = StickyList(fail_tell_at)
        self.asks: list[int] = StickyList()
        self.probs: list[float] = StickyList()
        self.tells: list[list[int]] = StickyList()

    def ask(self, population, archive, *, n_offspring, comparator):
        self.asks.append(int(n_offspring))
        self.probs.append(float(self.crossover.prob))
        candidates = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        if self.fail_ask_at and self.fail_ask_at[0] == len(self.asks):
            self.fail_ask_at.pop(0)
            raise RuntimeError("the generation refused")
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        self.tells.append(collection_ids(offspring))
        if self.fail_tell_at and self.fail_tell_at[0] == len(self.tells):
            self.fail_tell_at.pop(0)
            raise RuntimeError("the feedback was refused")
        return population


class CountingSwarm(PSO):
    """Record the asks of a driven swarm."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.asks: list[int] = StickyList()

    def ask(self, population, archive, *, n_offspring, comparator):
        self.asks.append(1)
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class RecordingSwarm(PSO):
    _takes_rows_without_value = True

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.tells = 0

    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        self.tells += 1
        return population
