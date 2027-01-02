"""Small public-API components whose failures and side actions follow a script."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from _support.sticky import StickyDefaultDict, StickyList
from saealib import (
    ConfigurationError,
    Optimizer,
    Problem,
    ValidationError,
    max_gen,
)
from saealib.algorithm.base import Algorithm
from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.controller import Controller
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import Serial
from saealib.feedback import OBJECTIVE_SOURCE_CODES
from saealib.initializer import LHS
from saealib.problem import InequalityConstraint
from saealib.strategy import OptimizationStrategy, Proposal

GUESS = 9.0


class InjectedError(RuntimeError):
    """A failure a test placed in a component, a handler or an evaluation."""


class MissingValueError(InjectedError):
    """Stands for an evaluation that returns NaN instead of raising."""


class Script:
    """Failures and actions shared by every copy of the scripted components."""

    def __init__(self) -> None:
        self.failures: dict[str, list[BaseException | None]] = StickyDefaultDict(list)
        self.actions: dict[str, list[Callable[[], Any]]] = StickyDefaultDict(list)
        self.proposed: list[np.ndarray] = StickyList()
        self.outcomes: list[Any] = StickyList()
        self.events: list[tuple[str, int]] = StickyList()
        self.consulted: list[tuple[str, int]] = StickyList()
        self.request_sizes: list[int] = StickyList()
        self.evaluating = threading.local()

    def __deepcopy__(self, memo: Any) -> Script:
        return self

    def reach(self, place: str) -> None:
        """Run the next action of ``place``, then raise its next failure."""
        if self.actions[place]:
            self.actions[place].pop(0)()
        if self.failures[place]:
            failure = self.failures[place].pop(0)
            if failure is not None:
                raise failure


class Part(Component):
    """A child of `Source` that has no effect on its rows."""


@runtime_parameters("scale")
class Source(Algorithm):
    """Write ``scale`` into the first variable and a random draw into the second."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.part = Part()

    @property
    def scale(self) -> float:
        return self._scale

    @scale.setter
    def scale(self, value: float) -> None:
        # Write before checking, so that a refusal has something to undo.
        self._scale = value
        if not value > 0:
            raise ValidationError("scale must be positive")

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, comparator
        rows = population.empty_like(capacity=n_offspring)
        draws = self.rng.uniform(-1.0, 1.0, n_offspring)
        x = np.column_stack([np.full(n_offspring, self.scale), draws])
        rows.extend({"x": x})
        return rows

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback, comparator
        next_population = population.extract(np.arange(len(population), dtype=np.intp))
        next_population.extend(offspring)
        return next_population


class ProblemRefusingSource(Source):
    """Refuse every problem when the component enters a run."""

    def check_problem(self, problem, population_size):
        del problem, population_size
        raise ConfigurationError("this source solves no problem")


class AppendingStrategy(OptimizationStrategy):
    """Append each step's evaluated rows, and ``guesses`` imputed ones."""

    requires_surrogate = False

    def __init__(self, script: Script, source: Any = None, guesses: int = 0) -> None:
        self.script, self.guesses = script, guesses
        self.source = Source() if source is None else source

    def _misuse_the_problem(self) -> None:
        """Try an uncounted evaluation and a changed limit; neither may work."""
        with contextlib.suppress(AttributeError):
            self.problem.evaluate(np.zeros(2))
        for limit in self.problem.constraints:
            with contextlib.suppress(AttributeError):
                limit.threshold = 2.0

    def propose(self, population, archive, *, limit, comparator=None):
        self._misuse_the_problem()
        count = 2 if limit is None else min(2, limit)
        rows = self.source.ask(
            population,
            archive,
            n_offspring=count + self.guesses,
            comparator=comparator,
        )
        self.script.proposed.append(np.array(rows.get_array("x")))
        self.script.reach("propose")
        ids = np.asarray(rows.get_array("id"), dtype=np.int64)
        return Proposal(candidates=rows, plan=EvaluationPlan.of(ids[:count]))

    def apply_results(self, results, population, archive, *, comparator=None):
        del archive, comparator
        rows, count = results.candidates, len(results.candidates)
        keep = np.asarray(results.evaluated, dtype=bool).copy()
        if self.guesses:
            guessed = np.arange(count) >= count - self.guesses
            f = np.array(rows.get_array("f"))
            source = np.array(rows.get_array("objective_source"))
            f[guessed], source[guessed] = GUESS, OBJECTIVE_SOURCE_CODES["imputed"]
            rows.update_array("f", f)
            rows.update_array("objective_source", source)
            cv = np.array(rows.get_array("cv"))
            cv[guessed] = 0.0
            rows.update_array("cv", cv)
            keep |= guessed
        selected = np.flatnonzero(keep)
        next_population = population.empty_like(
            capacity=len(population) + len(selected)
        )
        next_population._extend_internal(population, preserve_ids=True)
        next_population._extend_internal(rows.extract(selected), preserve_ids=True)
        self.script.reach("apply")
        return next_population


class LiveAppendingStrategy(AppendingStrategy):
    """Write a shared value and a named archive while a run advances."""

    reads = ("shared.counter", "archives.elite")
    writes = ("shared.counter", "archives.elite")

    def __init__(self, script: Script, source: Any = None, guesses: int = 0) -> None:
        super().__init__(script, source, guesses)
        self.proposals: list[int] = []

    def _check_archive_access(self, rows: Any) -> None:
        """Neither undeclared archive access may succeed."""
        for access in (
            lambda: self.archives["pareto"],
            lambda: self.archives.__setitem__("hidden", rows),
        ):
            try:
                access()
            except ConfigurationError:
                continue
            raise AssertionError("an undeclared archive access was accepted")

    def propose(self, population, archive, *, limit, comparator=None):
        self._check_archive_access(population)
        assert not self.archives["elite"].get_array("x").flags.writeable
        before = self.shared["counter"]
        self.shared["counter"] = before + 1
        return super().propose(population, archive, limit=limit, comparator=comparator)

    def apply_results(self, results, population, archive, *, comparator=None):
        self.archives["elite"] = results.candidates
        next_population = super().apply_results(
            results, population, archive, comparator=comparator
        )
        self.proposals.append(len(self.proposals))
        return next_population


class ScriptedInitializer(LHS):
    """Draw three rows for step 0 and keep the best two."""

    def __init__(self, script: Script) -> None:
        super().__init__(3, 2)
        self.script = script

    def initial_candidates(self, population, archive, *, limit):
        rows = super().initial_candidates(population, archive, limit=limit)
        self.script.proposed.append(np.array(rows.get_array("x")))
        self.script.reach("propose")
        return rows


class ScopedEvaluator(Serial):
    """Mark the evaluating thread, so that checks never reach a scripted failure."""

    def __init__(self, script: Script, **options: Any) -> None:
        super().__init__(**options)
        self.script = script

    def evaluate_request(self, request, problem):
        self.script.evaluating.active = True
        self.script.request_sizes.append(len(request.candidate_ids))
        try:
            return super().evaluate_request(request, problem)
        finally:
            self.script.evaluating.active = False


class ScriptedController(Controller):
    """Yield or request the commands of ``decisions`` in order."""

    def __init__(self, script: Script, name: str, decide: Callable[[], Any]) -> None:
        self.script, self.name, self._decide = script, name, decide

    def decide(self, state):
        self.script.consulted.append((self.name, int(state.step)))
        self.script.reach("controller")
        return self._decide()


def scripted_problem(
    script: Script,
    *,
    direction: float = -1.0,
    constrained: bool = False,
    constant: bool = False,
    hard_max_fe: int | None = None,
    n_obj: int = 1,
) -> Problem:
    """Return a two-variable problem whose evaluations follow the script."""

    def objective(x: Any) -> np.ndarray:
        value = 0.0 if constant else float(np.sum((np.asarray(x) - 0.25) ** 2))
        if getattr(script.evaluating, "active", False):
            try:
                script.reach("evaluate")
            except MissingValueError:
                value = float("nan")
        return np.array([value, -value][:n_obj])

    limits = StickyList([InequalityConstraint(lambda x: float(x[1]), threshold=0.5)])
    return Problem(
        objective,
        dim=2,
        n_obj=n_obj,
        direction=np.full(n_obj, direction),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=limits if constrained else [],
        hard_max_fe=hard_max_fe,
    )


def scripted_optimizer(
    script: Script,
    problem: Problem | None,
    *,
    generations: int = 4,
    guesses: int = 0,
    strategy: Any = None,
    live: bool = False,
) -> Optimizer:
    """Return an optimizer built from the scripted components."""
    if strategy is None:
        strategy = (
            LiveAppendingStrategy(script, guesses=guesses)
            if live
            else AppendingStrategy(script, guesses=guesses)
        )
    options = {"shared": {"counter": 0}} if live else {}
    return Optimizer(
        problem,
        strategy=strategy,
        initializer=ScriptedInitializer(script),
        termination=max_gen(generations),
        **options,
    )
