"""Optimizations inside optimizations, with a count model of each of them."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from _support.run_components import (
    AppendingStrategy,
    InjectedError,
    ScopedEvaluator,
    Script,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_model import same
from _support.values import check_publication, recorded_problem
from saealib import (
    GenerationEndEvent,
    Islands,
)
from saealib.evaluator import Async
from saealib.execution.step_status import StepStatus

GENERATIONS = 2


class ScriptedIslands(Islands):
    """Reach ``parent`` after every island of a round has advanced."""

    def __init__(self, optimizers: Any = (), script: Any = None, **options: Any):
        super().__init__(optimizers, **options)
        self.script = script
        self.migrated_row_ids: dict[int, set[int]] = {}

    def initialize(self, population, archive, pareto_archive, *, limit):
        proposal = super().initialize(population, archive, pareto_archive, limit=limit)
        self.script.reach("parent")
        return proposal

    def propose(self, population, archive, pareto_archive, *, limit):
        proposal = super().propose(population, archive, pareto_archive, limit=limit)
        self.script.reach("parent")
        return proposal

    def _migrate_ready(self) -> None:
        best = []
        for island in self.islands:
            rows = island.observation.population
            f = rows.get_array("f")[: len(rows), 0]
            best.append(rows.get_array("id")[np.argmin(f)] if len(rows) else None)
        known = len(self.migration_events)
        before = [
            set(
                island.observation.archive.get_array("id")[
                    : len(island.observation.archive)
                ]
            )
            for island in self.islands
        ]
        super()._migrate_ready()
        for source, target in self.migration_events[known:]:
            held = self.islands[target].observation.archive
            if best[source] not in held.get_array("id")[: len(held)]:
                raise AssertionError("a migrated row did not reach its target")
        for index, island in enumerate(self.islands):
            after = set(
                island.observation.archive.get_array("id")[
                    : len(island.observation.archive)
                ]
            )
            moved = after - before[index]
            if moved:
                evaluated_elsewhere = set().union(
                    *(rows for other, rows in enumerate(before) if other != index)
                )
                if not moved <= evaluated_elsewhere:
                    raise AssertionError(
                        "a migrated row was not evaluated by another island"
                    )
                self.migrated_row_ids.setdefault(index, set()).update(
                    int(candidate_id) for candidate_id in moved
                )


class InnerRunStrategy(AppendingStrategy):
    """Run a copy of ``template`` in every step before proposing."""

    def __init__(
        self, script: Script, template: Any, *, solving: bool, catching: bool
    ) -> None:
        super().__init__(script)
        self.template, self.solving, self.catching = template, solving, catching

    def _run_inner(self) -> None:
        if self.solving:
            self.script.outcomes.append(self.solve(self.template, key="inner"))
            return
        copy = self.branch(self.template, key="inner")
        assert copy.strategy.held is self.template.strategy.held
        while copy.step_once() is not StepStatus.FINISHED:
            pass
        self.script.outcomes.append(copy.observation)

    def propose(self, population, archive, *, limit, comparator=None):
        try:
            self._run_inner()
        except RuntimeError:
            if not self.catching:
                raise
        self.script.reach("parent")
        return super().propose(population, archive, limit=limit, comparator=comparator)


@dataclass
class Node:
    """The expected counters of one optimization that evaluates rows."""

    optimizer: Any
    group: int
    derived: bool = False
    step: int = -1
    fe: int = 0
    done: bool = False
    kept: int = 0
    inner: Node | None = None
    migration_owner: Any = None
    migration_index: int | None = None


class NestedRun:
    """Drive nested optimizations and compare each publication with the model."""

    def __init__(
        self,
        shape: str,
        problems: tuple[str, ...],
        *,
        migrating: bool = False,
        catching: bool = False,
        asynchronous: bool = False,
    ) -> None:
        self.arguments = (shape, problems)
        self.options = {
            "migrating": migrating,
            "catching": catching,
            "asynchronous": asynchronous,
        }
        self.shape, self.script, self.catching = shape, Script(), catching
        shared, first = recorded_problem(scripted_problem(self.script))
        other, second = recorded_problem(
            scripted_problem(self.script, direction=1.0, n_obj=2)
        )
        self.recorders = (first, second)
        choices = {"shared": None, "other": other}
        children = [
            scripted_optimizer(
                self.script,
                shared.derive() if kind == "derived" else choices[kind],
                generations=GENERATIONS,
            )
            for kind in problems
        ]
        interval = 1 if migrating else 0
        if shape == "islands":
            root: Any = ScriptedIslands(
                children[:2], self.script, migration_interval=interval, problem=shared
            )
        elif shape == "nested islands":
            inner = ScriptedIslands(
                children[1:], self.script, migration_interval=interval
            )
            root = ScriptedIslands(
                [children[0], inner],
                self.script,
                migration_interval=0,
                problem=shared,
            )
        else:
            # A problem that only a component holds is counted once, so copies share it.
            holder: Any = children[0].strategy
            holder.held = other
            strategy = InnerRunStrategy(
                self.script,
                children[0],
                solving=shape == "solve",
                catching=catching,
            )
            root = scripted_optimizer(
                self.script, shared, generations=GENERATIONS, strategy=strategy
            )
        scoped = ScopedEvaluator(self.script)
        evaluator = Async(scoped, max_workers=1) if asynchronous else scoped
        self.runtime = root.create_runtime(
            seed=1,
            evaluator=evaluator,
            record={re.compile(".*"): ("summary",)},
        )
        live: Any = self.runtime.optimizer
        if shape == "islands":
            held = list(live.islands)
            migration = [(live, index) for index in range(len(held))]
        elif shape == "nested islands":
            held = [live.islands[0], *live.islands[1].islands]
            migration = [(live, 0)] + [
                (live.islands[1], index)
                for index in range(len(live.islands[1].islands))
            ]
        else:
            held = [live]
            migration = [(None, None)]
        self.nodes = [
            Node(
                optimizer,
                int(kind == "other"),
                kind == "derived",
                migration_owner=owner,
                migration_index=index,
            )
            for optimizer, kind, (owner, index) in zip(
                held, problems, migration, strict=False
            )
        ]
        if shape in ("solve", "branch"):
            self.nodes[0] = Node(live, 0)
            self.nodes[0].inner = Node(None, int(problems[0] == "other"))
        self.charged, self.calls = [0, 0], [0, 0]
        self.rounds, self.failed = -1, False
        self.closed = False
        self.sound = True
        self.published: list[tuple[str, int]] = []
        self.runtime.callbacks.register(
            GenerationEndEvent,
            lambda event: self.published.append(
                (str(event.ctx.position), int(event.ctx.step))
            ),
        )

    # ------------------------------------------------------------ prediction

    def fail(self, place: str, *failures: BaseException | None) -> None:
        self.script.failures[place].extend(failures)

    def _evaluate(self, node: Node, rows: int, plan: Any, calls: Any) -> None:
        """Charge the rows not kept from a failed attempt of the same step."""
        missing, before = rows - node.kept, node.kept
        self.charged[node.group] += missing
        for _ in range(missing):
            self.calls[node.group] += 1
            try:
                self._reach("evaluate", plan, calls)
            except KeyboardInterrupt:
                if not self.options["asynchronous"]:
                    node.kept = before
                raise
            node.kept += 1

    def _reach(self, place: str, plan: Any, calls: Counter[str]) -> None:
        """Raise the failure the script holds for this call of ``place``."""
        calls[place] += 1
        failure = dict(enumerate(plan[place], 1)).get(calls[place])
        if failure is not None:
            raise failure

    def _advance(self, node: Node, plan: Any, calls: Counter[str]) -> None:
        if node.done:
            return
        if node.step >= GENERATIONS:
            node.done = True
            return
        if node.inner is not None and node.step >= 0:
            inner = node.inner
            for step in range(-1, GENERATIONS):
                part = Node(None, inner.group, kept=self.inner_kept.get(step, 0))
                try:
                    self._propose(part, step, plan, calls)
                finally:
                    self.inner_kept[step] = part.kept
            self._reach("parent", plan, calls)
        self._propose(node, node.step, plan, calls)
        node.step += 1
        node.fe = self.charged[node.group]
        if node.derived:
            node.fe = 3 + 2 * node.step

    def _propose(self, node: Node, step: int, plan: Any, calls: Counter[str]) -> None:
        self._reach("propose", plan, calls)
        self._evaluate(node, 3 if step < 0 else 2, plan, calls)
        if step >= 0:
            self._reach("apply", plan, calls)

    def _predict(self, plan: Any) -> BaseException | None:
        """Advance the model by one round; return the failure that stops it."""
        saved = [(node.step, node.fe, node.done) for node in self.nodes]
        calls: Counter[str] = Counter()
        nested = self.shape == "nested islands"
        try:
            for index, node in enumerate(self.nodes):
                self._advance(node, plan, calls)
                last = index == len(self.nodes) - 1
                if last and nested:
                    self._reach("parent", plan, calls)
            islands = self.shape in ("islands", "nested islands")
            if islands:
                self._reach("parent", plan, calls)
        except (InjectedError, KeyboardInterrupt) as failure:
            for node, (step, fe, done) in zip(self.nodes, saved, strict=True):
                node.step, node.fe, node.done = step, fe, done
            return failure
        self.inner_kept: dict[int, int] = {}
        for node in self.nodes:
            node.kept = 0
        return None

    inner_kept: dict[int, int]

    # ------------------------------------------------------------ operations

    @property
    def done(self) -> bool:
        return all(node.done for node in self.nodes)

    def advance_once(self) -> StepStatus:
        """Return the first status after the evaluations of the step arrived."""
        while (status := self.runtime.step()) is StepStatus.WAITING:
            pass
        return status

    def advance(self) -> None:
        """Run one step; a failed one must leave every publication as it was."""
        self.sound = False
        if self.rounds < 0 and not hasattr(self, "inner_kept"):
            self.inner_kept = {}
        plan = {place: list(items) for place, items in self.script.failures.items()}
        plan = {**dict.fromkeys(("propose", "evaluate", "apply", "parent"), ()), **plan}
        before, events = self.snapshot(), len(self.published)
        finished = self.done
        if finished:
            self.rounds += self.advance_once() is StepStatus.ADVANCED
            self.check()
            return
        expected = self._predict(plan)
        try:
            self.advance_once()
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, AssertionError):
                raise
            assert error is expected, (error, expected)
            self.failed = True
            same("publications after a failure", self.snapshot(), before)
            same("events after a failure", self.published[events:], [])
        else:
            assert expected is None, "a failure inside the step was lost"
            self.rounds += 1
        for failures in self.script.failures.values():
            failures.clear()
        self.check()

    def close(self) -> None:
        self.runtime.close()
        self.closed = True
        self.check()

    def snapshot(self) -> list[Any]:
        """Return every value the held optimizations publish."""
        values: list[Any] = []
        for node in self.nodes:
            state = node.optimizer.observation if not self.closed else None
            if state is None:
                continue
            values.append(
                (
                    state.step,
                    state.gen,
                    state.fe,
                    state.finish_reason,
                    *(
                        rows.get_array(name).tolist()
                        for rows in (state.population, state.archive)
                        for name in ("id", "x", "f")
                    ),
                )
            )
        records = [
            (str(entry.position), entry.step, entry.key, _generations(entry))
            for entry in self.runtime.histories
        ]
        return [*values, records]

    # ---------------------------------------------------------------- checks

    def check(self) -> None:
        self.sound = False
        for index, recorder in enumerate(self.recorders):
            same("evaluations", len(recorder.objective_calls), self.calls[index])
        if self.closed:
            assert self.runtime.histories
            self.sound = True
            return
        for node in self.nodes:
            state = node.optimizer.observation
            same("child step", state.step, max(node.step, 0))
            same("child finished", state.finish_reason is not None, node.done)
            rows = 3 + 2 * node.step if node.step >= 0 else 0
            if self.failed:
                assert len(state.archive) >= rows
                assert state.fe <= self.charged[node.group]
            else:
                received = self._migrated_rows(node)
                same("child archive rows", len(state.archive), rows + received)
                same("child fe", state.fe, node.fe)
            if node.step >= 0:
                check_publication(state, self.recorders[node.group])
                same("child result", self.runtime.result(node.optimizer).fe, state.fe)
                direction = self.recorders[node.group].problem.direction
                same("direction", state.direction.tolist(), direction.tolist())
        copies = [entry for entry in self.runtime.histories if entry.key is not None]
        if self.nodes[0].inner is not None:
            steps = [entry.step for entry in copies]
            same("inner histories", steps, list(range(1, self.nodes[0].step + 1)))
            for entry in copies:
                generations = list(range(GENERATIONS + 1))
                same("inner generations", _generations(entry), generations)
            self._check_outcomes(self.nodes[0].inner.group)
        else:
            assert not copies
        self.sound = True

    def _check_outcomes(self, group: int) -> None:
        """Check the state each new inner run returned: the one of its last step."""
        while self.script.outcomes:
            state = self.script.outcomes.pop()
            same("inner step", state.step, GENERATIONS)
            same("inner finished", state.finish_reason is not None, True)
            same("inner archive rows", len(state.archive), 3 + 2 * GENERATIONS)
            check_publication(state, self.recorders[group])

    def _migrated_rows(self, node: Node) -> int:
        if node.migration_owner is None or node.migration_index is None:
            return 0
        received_ids = node.migration_owner.migrated_row_ids.get(
            node.migration_index, set()
        )
        archive_ids = {
            int(candidate_id)
            for candidate_id in node.optimizer.observation.archive.get_array("id")[
                : len(node.optimizer.observation.archive)
            ]
        }
        if not received_ids <= archive_ids:
            raise AssertionError(
                "a row received from another island is absent from the archive"
            )
        if not self.options["migrating"]:
            same("unmigrated child archive IDs", sorted(received_ids), [])
        return len(received_ids)

    def finish(self) -> None:
        """Retry to a success, then compare with a run that never failed."""
        if not self.closed:
            if not self.done:
                self.advance()
            retried = self.snapshot()
            self.close()
            if self.failed:
                shape, problems = self.arguments
                clean = NestedRun(shape, problems, **self.options)
                for _ in range(self.rounds + 1):
                    clean.advance_once()
                retried = _canonical_collections(retried)
                clean_snapshot = _canonical_collections(clean.snapshot())
                for left, right in zip(retried, clean_snapshot, strict=True):
                    if isinstance(left, tuple):
                        left = left[:2] + left[3:]
                        right = right[:2] + right[3:]
                    same("a retried run and a clean one", left, right)
                clean.runtime.close()


def _canonical_collections(snapshot: list[Any]) -> list[Any]:
    """Sort population and archive rows by ID to compare collections by content.

    A failure can change the receipt order of rows, and the comparator breaks
    rank ties in input order, so the row order of either collection may differ
    between a retried run and a clean one while their rows and IDs match.
    """

    def ordered(
        ids: list[int], x: list[Any], f: list[Any]
    ) -> tuple[list[int], list[Any], list[Any]]:
        order = sorted(range(len(ids)), key=lambda index: int(ids[index]))
        return (
            [ids[index] for index in order],
            [x[index] for index in order],
            [f[index] for index in order],
        )

    canonical: list[Any] = []
    for item in snapshot:
        if isinstance(item, tuple) and len(item) == 10:
            step, gen, fe, reason, pid, px, pf, aid, ax, af = item
            item = (
                step,
                gen,
                fe,
                reason,
                *ordered(pid, px, pf),
                *ordered(aid, ax, af),
            )
        canonical.append(item)
    return canonical


def _generations(entry: Any) -> list[int]:
    history = entry.history
    if not history.is_enabled("summary"):
        return []
    return np.asarray(history.table("summary")["gen"]).tolist()
