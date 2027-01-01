"""Strategies with scripted proposals and recordings for runtime tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from _support.collection_helpers import keep_evaluated_rows
from _support.component_fixtures import (
    ColumnSource,
    CountedDrawer,
    DerivedParameterComponent,
    Drawer,
    ScaledParameterComponent,
    WriteRecordingComponent,
)
from _support.sticky import StickyDict, StickyList
from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.evaluation_planner import EvaluationPlan
from saealib.execution.driving import Progress, Proposal
from saealib.population import Population
from saealib.strategy import OptimizationStrategy


@runtime_parameters("marker", "write_target", "n", "plan_factory")
class ScriptedStrategy(OptimizationStrategy):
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
        self.target = WriteRecordingComponent() if target is None else target
        self.vary = vary
        self.alternate = alternate
        self.generations = generations
        self.calls: list[tuple[str, Progress, int | None]] = StickyList()
        self.applied: list[dict[str, Any]] = StickyList()
        self.proposals: list[Any] = StickyList()
        self.attempts: list[int] = StickyList()
        self.fail_on_call: dict[int, BaseException] = StickyDict()
        self.fail_apply_on: dict[int, BaseException] = StickyDict()
        self.write_target = False
        self.marker = 0
        self.other: Any = None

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
            shrunk = np.asarray(offspring.get_array("x")[: len(offspring)]) * 0.5
            offspring.update_array("x", shrunk)
        return offspring

    def _plan(self, offspring: Population) -> EvaluationPlan:
        if self.plan_factory is not None:
            return self.plan_factory(self, offspring)
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        return EvaluationPlan.of(ids)

    def _propose(self, population: Population, limit: int | None) -> Proposal:
        progress = self.progress
        role = "propose" if progress.step else "initialize"
        self.calls.append((role, progress, limit))
        self.attempts.append(progress.step)
        attempt = self.attempts.count(progress.step)
        call = len(self.attempts)
        if self.write_target:
            self.target.pending.value = 1
            self.target.pending.value = 2
            assert self.other is not None
            self.other.pending.value = 3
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

    def initial_proposal(self, population, archive, *, limit):
        """Return the step-0 proposal the test optimizer asks for."""
        return self._propose(population, limit)

    def propose(self, population, archive, *, limit, comparator=None):
        if not self.progress.step:
            return self.initial_proposal(population, archive, limit=limit)
        return self._propose(population, limit)

    def apply_results(self, results, population, archive, *, comparator=None):
        progress = self.progress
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
        next_population = population.empty_like(capacity=len(population) + len(rows))
        next_population._extend_internal(population, preserve_ids=True)
        keep_evaluated_rows(next_population, results.candidates, rows)
        if len(self.applied) in self.fail_apply_on:
            raise self.fail_apply_on[len(self.applied)]
        return next_population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


@runtime_parameters("fail_on_propose", "fail_on_apply")
class RefillingStrategy(OptimizationStrategy):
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
        self.applied: list[dict[str, Any]] = StickyList()
        self.proposed: list[int] = StickyList()
        self.fail_on_propose: dict[int, BaseException] = StickyDict()
        self.fail_on_apply: dict[int, BaseException] = StickyDict()
        self.log: list[tuple[str, int, int]] = StickyList()
        self.progress_seen: list[tuple[int, int, int]] = StickyList()
        self.generator = Drawer()
        self.recorder = WriteRecordingComponent()

    def _draw(self, population: Population) -> Population:
        offspring = population.empty_like(capacity=self.n)
        for _ in range(self.n):
            offspring.append({})
        self.generator.fill(offspring)
        return offspring

    def _proposal(self, population: Population, limit: int | None) -> Proposal:
        progress = self.progress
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

    def initial_proposal(self, population, archive, *, limit):
        """Return the step-0 proposal the test optimizer asks for."""
        return self._proposal(population, limit)

    def propose(self, population, archive, *, limit, comparator=None):
        if not self.progress.step:
            return self.initial_proposal(population, archive, limit=limit)
        return self._proposal(population, limit)

    def apply_results(self, results, population, archive, *, comparator=None):
        progress = self.progress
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
        selected = np.flatnonzero(arrived)
        next_population = population.empty_like(
            capacity=len(population) + len(selected)
        )
        next_population._extend_internal(population, preserve_ids=True)
        keep_evaluated_rows(next_population, results.candidates, selected)
        return next_population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class ScaledStrategy(OptimizationStrategy):
    """Propose a small random population and record what the run did."""

    def __init__(
        self,
        first: Component | None = None,
        second: Component | None = None,
        *,
        size: int = 2,
        fail_on: list[int] | None = None,
    ) -> None:
        self.size = size
        self.generator = Drawer()
        self.first: Any = DerivedParameterComponent() if first is None else first
        self.second: Any = DerivedParameterComponent() if second is None else second
        self.fail_on = StickyList(fail_on or ())
        self.calls = 0
        self.applied = 0
        self.samples: list[np.ndarray] = StickyList()

    def _propose(self, population: Population) -> Proposal:
        self.calls += 1
        if self.fail_on and self.calls == self.fail_on[0]:
            self.fail_on.pop(0)
            raise RuntimeError("the node refused")
        offspring = population.empty_like(capacity=self.size)
        for _ in range(self.size):
            offspring.append({})
        self.generator.fill(offspring)
        drawn = np.asarray(offspring.get_array("x")[: self.size], dtype=float)
        # The divisor keeps every scale the tests set inside the bounds.
        scaled = drawn * float(np.asarray(getattr(self.first, "scale", 1.0))) / 1000.0
        offspring.update_array("x", scaled)
        self.samples.append(scaled.copy())
        ids = np.asarray(offspring.get_array("id")[: self.size], dtype=np.int64)
        return Proposal(candidates=offspring, plan=EvaluationPlan.of(ids))

    def initial_proposal(self, population, archive, *, limit):
        return self._propose(population)

    def propose(self, population, archive, *, limit, comparator=None):
        if not self.progress.step:
            return self.initial_proposal(population, archive, limit=limit)
        return self._propose(population)

    def apply_results(self, results, population, archive, *, comparator=None):
        self.applied += 1
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class CapturingStrategy(OptimizationStrategy):
    """Propose two small random rows per step and record what the run passed."""

    def __init__(self, size: int = 2) -> None:
        self.size = size
        self.generator = Drawer()
        self.first = ScaledParameterComponent()
        self.calls = 0
        self.applied = 0
        self.received: list[list[int]] = StickyList()

    def _propose(self, population: Population) -> Proposal:
        self.calls += 1
        offspring = population.empty_like(capacity=self.size)
        for _ in range(self.size):
            offspring.append({})
        self.generator.fill(offspring)
        ids = np.asarray(offspring.get_array("id")[: self.size], dtype=np.int64)
        return Proposal(candidates=offspring, plan=EvaluationPlan.of(ids))

    def propose(self, population, archive, *, limit, comparator=None):
        self.received.append(
            np.asarray(population.get_array("id")[: len(population)]).tolist()
        )
        return self._propose(population)

    def apply_results(
        self, results: Any, population: Any, archive: Any, *, comparator=None
    ):
        self.applied += 1
        return population


_UNSET = object()


class CallbackStrategy(OptimizationStrategy):
    """A strategy whose propose and apply_results run small test callbacks."""

    reads = ()

    def __init__(
        self,
        *,
        state: dict[str, Any] | None = None,
        on_propose: Callable[[CallbackStrategy, Any, Any], Any] | None = None,
        on_apply: Callable[[CallbackStrategy, Any, Any, Any], Any] | None = None,
        error: BaseException | str | None = None,
        raise_on: str = "propose",
        return_value: Any = _UNSET,
    ) -> None:
        for name, value in (state or {}).items():
            setattr(self, name, value)
        self._on_propose = on_propose
        self._on_apply = on_apply
        self._error = error
        self._raise_on = raise_on
        self._return_value = return_value

    def _finish(self, method: str) -> None:
        if self._error is None or self._raise_on != method:
            return
        error = self._error
        if isinstance(error, BaseException):
            raise error
        raise RuntimeError(error)

    def propose(self, population, archive, *, limit, comparator=None):
        del limit, comparator
        if self._on_propose is not None:
            self._on_propose(self, population, archive)
        self._finish("propose")
        return population

    def apply_results(self, results, population, archive, *, comparator=None):
        if self._on_apply is not None:
            self._on_apply(self, results, population, archive)
        self._finish("apply")
        if self._return_value is not _UNSET:
            return self._return_value
        return population


class FixedStrategy(ScriptedStrategy):
    """Advance the generation without changing the population."""

    def apply_results(self, results, population, archive, *, comparator=None):
        del results, archive, comparator
        return population


class ProbeStrategy(ScriptedStrategy):
    def __init__(self, action, *, empty: bool = False, **children: object) -> None:
        super().__init__()
        self.action = action
        self.empty = empty
        self.outcomes: list[object] = StickyList()
        for name, child in children.items():
            setattr(self, name, child)

    def propose(self, population, archive, *, limit, comparator=None):
        outcome = self.action(self, self.progress, comparator)
        if outcome is not None:
            self.outcomes.append(outcome)
        if self.empty:
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        return super().propose(population, archive, limit=limit, comparator=comparator)

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")
