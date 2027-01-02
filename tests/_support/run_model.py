"""An independent model of one run, fed by the script of its components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from _support.run_components import (
    InjectedError,
    ProblemRefusingSource,
    Script,
    Source,
)
from saealib import (
    ReplaceComponent,
    SetParameter,
)
from saealib.exceptions import EvaluationFatalError, ReplacementRejectedError
from saealib.execution.step_status import StepStatus
from saealib.transition import (
    EvaluateRows,
    Transition,
)

SOURCE = "strategy.source"
PART = "strategy.source.part"
REFUSED = ("missing strategy", "refusing source", "negative scale")


@dataclass
class Change:
    """One queued command and the effect the model expects from it."""

    kind: str
    scale: float = 0.0
    source: Any = None
    fail: str = ""

    @property
    def place(self) -> str:
        if self.kind in ("set", "negative scale"):
            return "scale"
        if self.kind in ("part", "unknown name"):
            return self.kind
        return "strategy" if self.kind == "missing strategy" else "source"

    def command(self, script: Script) -> Any:
        if self.kind in ("set", "negative scale"):
            return SetParameter(SOURCE, "scale", self.scale)
        if self.kind == "missing strategy":
            return ReplaceComponent("strategy", None)
        if self.kind == "unknown name":
            return SetParameter(SOURCE, "no_such_name", 1.0)
        if self.kind == "refusing source":
            self.source = self.source or ProblemRefusingSource()
            return ReplaceComponent(SOURCE, self.source)
        if self.kind == "part":
            return ReplaceComponent(PART, self.source)
        if self.source is None:
            self.source = Source(self.scale)
        transition = None
        if self.kind == "evaluate":
            transition = Transition.from_function(self._evaluate(script))
        return ReplaceComponent(SOURCE, self.source, transition)

    def _evaluate(self, script: Script) -> Any:
        def apply(tctx: Any) -> Any:
            if self.fail == "before":
                raise InjectedError("the transition failed before evaluating")
            ids = np.asarray(tctx.observation.population.get_array("id"))
            script.outcomes.append((yield EvaluateRows(ids)))
            if self.fail == "after":
                raise InjectedError("the transition failed after evaluating")

        return apply


@dataclass
class Rule:
    """What one controller asks for, at every consultation or only ``once``."""

    name: str
    yields: list[Change] = field(default_factory=list)
    requests: list[Change] = field(default_factory=list)
    once: bool = False

    @property
    def refused(self) -> bool:
        return any(c.kind == "unknown name" for c in self.yields)


class RunModel:
    """Predict the published state of a run without reading the runtime.

    It reads only what the scripted components recorded about their own calls.
    """

    def __init__(
        self,
        script: Script,
        options: dict[str, Any],
        *,
        budget: int | None,
        guesses: int,
        generations: int,
        on_rejection: str,
        on_failure: str,
    ) -> None:
        self.script, self.options = script, options
        self.budget, self.guesses, self.generations = budget, guesses, generations
        self.on_rejection, self.on_failure = on_rejection, on_failure
        self.step, self.fe, self.version, self.calls = -1, 0, 0, 0
        self.shared_count = 0
        self.elite: list[tuple[float, ...]] = []
        self.component: Any = None
        # The part each source holds in the run, by the source handed in.
        self.parts: dict[int, tuple[Any, Any]] = {}
        self.published_fe = 0
        self.scale = 1.0
        self.queue: list[Change] = []
        self.rules: list[Rule] = []
        self.consulted_step = -1
        self.population: list[tuple[tuple[float, ...], bool]] = []
        self.archive: list[tuple[float, ...]] = []
        # Rows computed before a failure, which the retry uses again.
        self.bank: list[tuple[float, ...]] = []
        self.unused: list[tuple[float, ...]] = []
        self.skipped: list[tuple[float, ...]] = []
        # ``short``: the model stopped following the run; only limits are compared.
        self.retrying = self.short = False
        self.finished = self.stopped = self.closed = False
        self.failed = self.recharged = self.lost_rows = False
        self.stop_error: type[Exception] = Exception
        self.failures: dict[str, list[BaseException | None]] = {
            "propose": [], "apply": [], "evaluate": [], "controller": [],
            "request": [], "generation": [], "commit": [], "end": [],
        }  # fmt: skip
        self.follow_ups: dict[str, list[Any]] = {name: [] for name in self.failures}
        self.taken = 0
        self.events: list[tuple[str, int]] = []
        self.consulted: list[tuple[str, int]] = []
        self.committed: list[Change] = []
        self.journal: list[tuple[list[Change], list[Any]]] = []
        self.refusals = 0
        self.refused: list[Change] = []

    @property
    def remaining(self) -> int | None:
        return None if self.budget is None else self.budget - self.fe

    def _reach(self, place: str) -> None:
        if self.follow_ups[place]:
            self.follow_ups[place].pop(0)()
        if self.failures[place]:
            failure = self.failures[place].pop(0)
            if failure is not None:
                self.failed = True
                raise failure

    def _deliver(self, *places: str) -> None:
        """Reach every place, then raise the first failure."""
        failures: list[BaseException] = []
        for place in places:
            try:
                self._reach(place)
            except (Exception, KeyboardInterrupt) as error:
                failures.append(error)
        if failures:
            raise failures[0]

    @property
    def refusal_waits(self) -> bool:
        return any(change.kind in REFUSED for change in self.queue)

    def part_of(self, source: Any) -> Any:
        """Return the part ``source`` holds, as the object handed in."""
        return self.parts.setdefault(id(source), (source, source.part))[1]

    @property
    def parameter_waits(self) -> bool:
        return any(change.place == "scale" for change in self.queue)

    def _attempt(self) -> Any:
        """Predict one call of ``step``."""
        if self.closed:
            return "runtime_closed"
        if self.stopped:
            return self.stop_error
        if self.finished:
            return StepStatus.FINISHED
        if self.short or self._retry_exceeds_budget():
            return object
        refused = self._commit()
        if refused is not None:
            return refused
        spent = self.remaining == 0 and not self.retrying
        if self.step >= self.generations or spent:
            self.finished = True
            self.events.append(("end", max(self.step, 0)))
            self._reach("end")
            return "runtime_closed" if self.closed else StepStatus.FINISHED
        self._trial()
        self.step += 1
        self.published_fe = self.fe
        if self.step:
            self.events.append(("generation", self.step))
            self._deliver("request", "generation")
        return "runtime_closed" if self.closed else StepStatus.ADVANCED

    def _retry_exceeds_budget(self) -> bool:
        """Return whether the budget no longer covers the rows left to retry."""
        if not self.retrying or self.budget is None:
            return False
        waits = [change.scale for change in self.queue if change.place == "scale"]
        scale = (waits or [self.scale])[-1]
        first = self.step < 0
        settled = [x for x in self.bank + self.skipped if first or x[0] == scale]
        left = self.budget - self.published_fe
        missing = min(3 if first else 2, left) - len(settled)
        self.short = bool(missing > self.budget - self.fe)
        return self.short

    def _commit(self) -> Any:
        batch = self._last_of_each_place(self.queue)
        waiting = []
        if self.retrying:
            # A replacement waits until the rows of the failed trial are used.
            waiting = [change for change in batch if change.place != "scale"]
            batch = [change for change in batch if change.place == "scale"]
        if self.rules and self.step >= 0 and self.consulted_step != self.step:
            self.consulted_step = self.step
            for rule in self.rules:
                self.consulted.append((rule.name, self.step))
                self._reach("controller")
                refused, yields = rule.refused, rule.yields
                if rule.once:
                    rule.yields = []
                if not refused:
                    batch += yields + rule.requests
                    continue
                self.refusals += 1
                if self.on_rejection == "stop":
                    self.queue = waiting
                    self.refused = self._last_of_each_place([*batch, *yields])
                    return ReplacementRejectedError
        batch = self._last_of_each_place(batch)
        if any(change.kind in REFUSED for change in batch):
            self.refusals += 1
            self.queue = waiting
            if self.on_rejection == "stop":
                self.refused = batch
                return ReplacementRejectedError
            return None
        self.queue = waiting
        placed = [change for change in batch if change.place == "source"]
        component, scale = self.component, self.scale
        part = self.part_of(component)
        for change in sorted(batch, key=lambda change: change.kind == "set"):
            if change.kind == "part":
                self.part_of(component)
                self.parts[id(component)] = (component, change.source)
                continue
            scale = change.scale
            if change.kind != "set":
                component = change.source
        evaluating = placed[-1] if placed else None
        if evaluating is not None and evaluating.kind == "evaluate":
            if evaluating.fail != "before":
                self._evaluate_guesses()
            if evaluating.fail:
                self.stopped = True
                self.stop_error = ReplacementRejectedError
                return ReplacementRejectedError
        if component is not self.component:
            kind = evaluating.kind if evaluating is not None else "replace"
            # A value set at an earlier commit point left with the component.
            self.committed = [c for c in self.committed if c.kind != "set"]
            self.committed.append(Change(kind, scale))
        elif scale != self.scale:
            self.committed.append(Change("set", scale))
        self.scale = scale
        if component is not self.component or self.part_of(component) is not part:
            self.component = component
            self.version += 1
            self.events.append(("commit", self.version))
            self._reach("commit")
            if self.closed:
                return "runtime_closed"
        return None

    @staticmethod
    def _last_of_each_place(changes: list[Change]) -> list[Change]:
        kept: dict[str, Change] = {}
        for change in changes:
            kept.pop(change.place, None)
            kept[change.place] = change
        return list(kept.values())

    def _evaluate_guesses(self) -> None:
        rows = [x for x, true in self.population if not true]
        if self.remaining is not None and len(rows) > self.remaining:
            return
        self.fe += len(rows)
        for _ in rows:
            self.calls += 1
            try:
                self._reach("evaluate")
            except BaseException:
                self.stopped = self.short = True
                self.stop_error = EvaluationFatalError
                raise
        self.published_fe = self.fe
        self.archive += rows
        self.population = [(x, True) for x, _ in self.population]

    def _trial(self) -> None:
        rows = [tuple(map(float, x)) for x in self.script.proposed[self.taken]]
        self.taken += 1
        first = self.step < 0
        limit = self.remaining
        if self.retrying and limit is not None:
            limit += self.fe - self.published_fe
        wanted = 3 if first else 2
        count = wanted if limit is None else min(wanted, limit)
        guessed = 0 if first else self.guesses
        assert len(rows) == count + guessed
        if not first:
            assert {x[0] for x in rows} == {self.scale}
        self.retrying = True
        self._reach("propose")
        true = rows[:count]
        settled = [*self.bank, *self.skipped]
        self._evaluate([x for x in true if x not in settled])
        lost = [x for x in self.skipped if x in true]
        if first:
            population = self._best(true, lost)
        else:
            population = [(x, True) for x in true if x not in lost]
            population += [(x, False) for x in rows[count:]]
            self._reach("apply")
        self.population += population
        self.archive += [x for x in true if x in self.bank]
        self.unused += [x for x in self.bank if x not in true]
        self.bank, self.skipped, self.retrying = [], [], False
        if not first:
            self.shared_count += 1
            self.elite = [tuple(map(float, x)) for x in rows]
        self.journal.append((self.committed, rows))
        self.committed = []

    def _evaluate(self, rows: list[Any]) -> None:
        """Charge the missing rows, and keep the ones computed before a failure."""
        self.fe += len(rows)
        done = []
        for x in rows:
            self.calls += 1
            try:
                self._reach("evaluate")
            except BaseException as error:
                self.recharged = True
                if self.on_failure == "skip" and isinstance(error, Exception):
                    self.skipped.append(x)
                    self.lost_rows = True
                    continue
                if isinstance(error, Exception):
                    self.bank += done
                else:
                    self.unused += done
                raise
            done.append(x)
        self.bank += done

    def _best(self, rows: list[Any], lost: list[Any]) -> list[Any]:
        """Return the two best evaluated rows: feasible first, then by objective."""

        def key(x: Any) -> tuple[float, float]:
            violation = max(0.0, x[1] - 0.5) if self.options["constrained"] else 0.0
            value = 0.0 if self.options["constant"] else sum((v - 0.25) ** 2 for v in x)
            return violation, -value * self.options["direction"]

        return [(x, True) for x in sorted((x for x in rows if x not in lost), key=key)][
            :2
        ]


def same(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: the run has {actual!r}, expected {expected!r}")
