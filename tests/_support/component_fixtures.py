"""Component fixtures shared by component and commit-point tests."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from _support.sticky import StickyList
from saealib.algorithm.base import Algorithm
from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.parameters import runtime_parameters, updates
from saealib.exceptions import ConfigurationError
from saealib.initializer import Initializer, Random
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.repair import Repair
from saealib.strategy import OptimizationStrategy


class CandidateSource(Component):
    """A component whose role method fills a population of candidate rows."""

    def fill(self, candidates: Population) -> None:
        """Fill the rows of ``candidates``."""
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


class ColumnSource(Component):
    """A component that declares population columns for the run."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the columns the component needs."""
        raise NotImplementedError


register_role(
    ColumnSource,
    Role(
        name="column_source",
        methods=(
            RoleMethod(
                "get_required_attrs",
                (ParameterSpec("problem"),),
                "the column declarations",
            ),
        ),
    ),
)


class ScoreColumns(ColumnSource):
    """Declare one extra float column."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        return [PopulationAttribute("score", np.float64, (), default=np.nan)]


class NoColumns(ColumnSource):
    """Declare no column."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        del problem
        return []


class IntegerScoreColumns(ColumnSource):
    """Declare the same column with another dtype."""

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        return [PopulationAttribute("score", np.int64, (), default=0)]


class Drawer(CandidateSource):
    """Draw the genomes of a candidate population from the bound stream."""

    def fill(self, candidates: Population) -> None:
        genomes = self.problem.space.sample(len(candidates), self.rng)
        candidates.update_array("x", np.asarray(genomes.array, dtype=float))


@runtime_parameters("refuse")
class CountedDrawer(CandidateSource):
    """Draw one number from the bound stream and count the calls."""

    def __init__(self, refuse: bool = False) -> None:
        self.calls = 0
        self.draws: list[float] = StickyList()
        self.refuse = refuse

    def fill(self, candidates: Population) -> None:
        self.calls += 1
        if self.refuse:
            raise RuntimeError("the child refused")
        self.draws.append(float(self.rng.normal()))


@runtime_parameters("value")
class WriteRecordingComponent(Component):
    """Record the values external writes assign to ``value``."""

    def __init__(self, refuse: int = 0) -> None:
        self._value = 0
        self.refuse = refuse
        self.log: list[int] = StickyList()

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        if self.refuse > 0:
            self.refuse -= 1
            raise RuntimeError("the setter refused")
        self.log.append(int(value))
        self._value = int(value)


class DrawingInitializer(Initializer):
    """Draw a fixed number of candidate rows for step 0."""

    def __init__(self, n: int = 3) -> None:
        self.n = n

    def initial_candidates(self, population, archive, *, limit):
        candidates = population.empty_like(capacity=self.n)
        for _ in range(self.n):
            candidates.append({})
        candidates.update_array(
            "x", np.asarray([[float(i), 0.0] for i in range(self.n)])
        )
        return candidates


@runtime_parameters("scale")
class DerivedParameterComponent(Component):
    """Hold a plain runtime parameter and a value derived from it."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.derived = scale * 2.0


@runtime_parameters("scale")
class ScaledParameterComponent(Component):
    """Hold one runtime parameter."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale


class FailingHandlerComponent(Component):
    """Raise a prepared error from the handler of its runtime parameter."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.level = 1
        self.error = error

    @updates("level")
    def _level(self, level: int) -> None:
        self.level = level
        if self.error is not None:
            raise self.error


class PairedRangeComponent(Component):
    """Change two names through one handler."""

    def __init__(self) -> None:
        self.lo = 1
        self.hi = 2
        self.applied: list[tuple[int, int]] = StickyList()

    @updates("lo", "hi")
    def _range(self, lo: int, hi: int) -> None:
        if lo >= hi:
            raise ConfigurationError("inverted range")
        self.applied.append((lo, hi))
        self.lo, self.hi = lo, hi


class Scripted:
    """A controller that records its decisions and returns prepared commands."""

    def __init__(
        self,
        *commands: Any,
        name: str = "controller",
        order: list[str] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.commands = list(commands)
        self.name = name
        self.order = order
        self.error = error
        self.observations: list[Any] = StickyList()
        self.marks = 0

    def decide(self, observation: Any) -> list[Any]:
        self.marks += 1
        self.observations.append(observation)
        if self.order is not None:
            self.order.append(self.name)
        if self.error is not None:
            raise self.error
        return list(self.commands)


class NamedScoreColumns(ScoreColumns):
    """Declare one float column."""

    def __init__(self, name: str = "score") -> None:
        self.name = name

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute(self.name, np.float64, (), default=0.0)]


class NamedChildComponent(Component):
    """A child component with a name and a place for another child."""

    def __init__(self, name: str = "leaf") -> None:
        self.name = name
        self.child = NamedChildComponent("leaf-child") if name != "leaf-child" else None


class ChildContainerComponent(Component):
    """Hold children in attributes and in built-in containers."""

    def __init__(
        self,
        first: Any = None,
        second: Any = None,
        parts: Any = None,
    ) -> None:
        self.first = NamedChildComponent("first") if first is None else first
        self.second = NamedChildComponent("second") if second is None else second
        self.parts = (
            (NamedChildComponent("p0"), NamedChildComponent("p1"))
            if parts is None
            else parts
        )
        self.mapping = {"kept": NamedChildComponent("kept")}
        self.empty = None


@runtime_parameters("scale")
class SeededComponent(Component):
    """A component with a configurable explicit seed and a value."""

    def __init__(self, seed: Any = None, scale: int = 1) -> None:
        self.seed = seed
        self.scale = scale


class DeclaringActionComponent(ScoreColumns):
    """Run one prepared action while its declaration is read."""

    def __init__(self, action: Any = None) -> None:
        self.action = action

    def get_required_attrs(self, problem: Any) -> list[Any]:
        if self.action is not None:
            self.action()
        return []


class SlotComponent(Component):
    pass


class NoInjectedRowsAlgorithm(Algorithm):
    _assumptions: ClassVar[dict[str, bool]] = {
        "population.accepts_injected_rows": False
    }


class PartialFeedbackRequiringAlgorithm(Algorithm):
    _required_runtime_capabilities = ("partial_feedback",)


class _RequiringStrategy(OptimizationStrategy):
    requires_surrogate = True


class InnerOptimizationStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(
        self,
        inner: Any = None,
        *,
        extra: Any = None,
        algorithm: Any = None,
        completion: str = "complete_batch",
    ) -> None:
        self.inner = inner
        self.extra = extra
        self.algorithm = algorithm
        self.completion = completion


class FixedRows(Initializer):
    """Return prepared dense rows for step 0 and let the run evaluate them."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        return candidates


class FixedInitializer(Initializer):
    """Return fixed design rows as the initial population."""

    def __init__(self, rows: Any) -> None:
        self.rows = np.asarray(rows, dtype=float)

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        candidates = population.empty_like(capacity=len(self.rows))
        for _ in range(len(self.rows)):
            candidates.append({})
        candidates.update_array("x", self.rows)
        return candidates


class FixedDrawer(CandidateSource):
    """Return a fixed row for each proposed candidate, advancing on each call."""

    def __init__(self, row: Any, spacing: Any = 100.0) -> None:
        self.row = np.asarray(row, dtype=float)
        self.spacing = np.asarray(spacing, dtype=float)
        self.index = 0

    def fill(self, candidates) -> None:
        values = np.asarray(
            [
                self.row + self.spacing * (self.index + offset)
                for offset in range(len(candidates))
            ],
            dtype=float,
        )
        self.index += len(candidates)
        candidates.update_array("x", values)


class PropertyCheckingInitializer(Random):
    @property
    def hidden(self) -> None:
        return None


class HalvingRepair(Repair):
    """Halve every coordinate of a candidate."""

    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        return 0.5 * np.asarray(x, dtype=float)
