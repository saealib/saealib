"""One real run, driven next to the model that predicts what it publishes."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from _support.run_components import (
    MissingValueError,
    ScopedEvaluator,
    Script,
    ScriptedController,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_model import SOURCE, Change, Rule, RunModel, same
from _support.sticky import StickyDict, StickyList
from _support.values import check_publication, recorded_problem, verify_run
from _support.values_recording import Published
from saealib import (
    ConfigurationCommittedEvent,
    ConfigurationError,
    GenerationEndEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.exceptions import (
    EvaluationFatalError,
    ReplacementRejectedError,
    TrialRollbackError,
)
from saealib.execution.commit import SetParameter
from saealib.execution.step_status import StepStatus


def _target(command: Any) -> tuple[str, str]:
    """Return the place and the exact value of a command, without its transition."""
    if isinstance(command, SetParameter):
        return f"{command.position}.{command.name}", repr(command.value)
    return str(command.position), str(id(command.component))


class CheckedRun(RunModel):
    """Drive a runtime, and compare everything a user can read with the model."""

    def __init__(
        self,
        *,
        budget: int | None = None,
        on_rejection: str = "continue",
        on_failure: str = "raise",
        guesses: int = 0,
        generations: int = 4,
        live: bool = True,
        **options: Any,
    ) -> None:
        self.live = live
        options = {
            "direction": -1.0, "constrained": False, "constant": False, **options
        }  # fmt: skip
        super().__init__(
            Script(),
            options,
            budget=budget,
            guesses=guesses,
            generations=generations,
            on_rejection=on_rejection,
            on_failure=on_failure,
        )
        problem = scripted_problem(self.script, hard_max_fe=budget, **options)
        self.problem, self.recorder = recorded_problem(problem)
        self.optimizer: Any = scripted_optimizer(
            self.script,
            self.problem,
            generations=generations,
            guesses=guesses,
            live=live,
        )
        self.original = self.optimizer.strategy.source
        self.runtime: Any = self.optimizer.create_runtime(
            seed=1,
            evaluator=ScopedEvaluator(self.script, on_failure=on_failure),
            on_rejection=on_rejection,
        )
        self.component = self.runtime.optimizer.strategy.source
        self.part_copies: dict[int, tuple[Any, Any]] = StickyDict()
        self.snapshots: list[Published] = StickyList()
        self.recorder.watch(self.runtime)
        self.starts, self.sound = 0, True
        self.heard: list[tuple[str, int]] = StickyList()
        callbacks = self.runtime.callbacks
        for kind, name in (
            (RunStartEvent, "start"),
            (ConfigurationCommittedEvent, "commit"),
            (GenerationEndEvent, "generation"),
            (RunEndEvent, "end"),
        ):
            callbacks.register(kind, lambda event, name=name: self._saw(name, event))
            callbacks.register(kind, lambda event, name=name: self._heard(name, event))
        callbacks.register(
            PostEvaluationRequestEvent, lambda event: self.script.reach("request")
        )

    def _saw(self, name: str, event: Any) -> None:
        number = event.version if name == "commit" else event.ctx.step
        if name == "start":
            self.starts += 1
        else:
            self.script.events.append((name, int(number)))
        if name != "commit":
            calls = len(self.recorder.objective_calls)
            self.snapshots.append(Published(event.ctx, calls))
        self.script.reach(name)

    def _heard(self, name: str, event: Any) -> None:
        """Record what arrives after the handler that may have failed."""
        number = event.version if name == "commit" else event.ctx.step
        if name != "start":
            self.heard.append((name, int(number)))

    def fail(self, place: str, *failures: BaseException | None) -> None:
        """Make the next calls of ``place`` fail, both in the run and the model."""
        self.failures[place].extend(failures)
        self.script.failures[place].extend(failures)

    def inside(self, place: str, effect: Any, action: Any) -> None:
        """Run ``action`` at the next call of ``place``, and ``effect`` in the model."""
        self.follow_ups[place].append(effect)
        self.script.actions[place].append(action)

    def _refused_after_the_end(self, change: Change) -> None:
        try:
            self.runtime.request(change.command(self.script))
        except ConfigurationError as error:
            assert error.code == "runtime_finished", error
        else:
            raise AssertionError("a finished run took a request")

    def request_inside(self, place: str, change: Change) -> None:
        if place == "end":
            self.inside(
                place, lambda: None, lambda: self._refused_after_the_end(change)
            )
            return
        self.inside(
            place,
            lambda: self.queue.append(change),
            lambda: self.runtime.request(change.command(self.script)),
        )

    # ------------------------------------------------------------ operations

    def request(self, change: Change) -> None:
        if (
            self.closed
            or self.stopped
            or self.finished
            or change.kind == "unknown name"
        ):
            try:
                self.runtime.request(change.command(self.script))
            except Exception as error:
                if self.closed:
                    assert getattr(error, "code", None) == "runtime_closed"
                elif self.finished and not self.stopped:
                    assert getattr(error, "code", None) == "runtime_finished"
                elif not self.stopped:
                    assert isinstance(error, ConfigurationError)
            else:
                raise AssertionError("the request was not refused")
        else:
            self.runtime.request(change.command(self.script))
            self.queue.append(change)
        self.check()

    def add_controller(self, rule: Rule) -> None:
        def decide() -> Any:
            try:
                for change in rule.yields:
                    yield change.command(self.script)
            finally:
                for change in rule.requests:
                    self.runtime.request(change.command(self.script))

        controller = ScriptedController(self.script, rule.name, decide)
        if self.closed:
            try:
                self.runtime.add_controller(controller)
            except ConfigurationError as error:
                assert error.code == "runtime_closed"
                return
            raise AssertionError("a closed run accepted a controller")
        self.runtime.add_controller(controller)
        self.rules.append(rule)

    def close(self) -> None:
        self.runtime.close()
        self.closed = True
        self.check()

    def advance(self, how: str = "step") -> Any:
        """Drive the run, and compare its outcome with the predicted one."""
        self.sound = False
        refusals = self.refusals
        actual: Any = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if how == "step":
                    actual = self.runtime.step()
                elif how == "iterate":
                    actual = next(self.runtime.iterate(), StepStatus.FINISHED)
                    if actual is not StepStatus.FINISHED:
                        assert actual.step == self.step + 1
                        actual = StepStatus.ADVANCED
                else:
                    self.runtime.run()
                    actual = StepStatus.FINISHED
            except (Exception, KeyboardInterrupt) as error:
                actual = error
        if isinstance(actual, AssertionError):
            raise actual
        expected: Any = None
        while expected is None or (how == "run" and expected is StepStatus.ADVANCED):
            try:
                expected = self._attempt()
            except (Exception, KeyboardInterrupt) as error:
                if isinstance(error, AssertionError):
                    raise
                expected = error
        if self.short and not self.stopped:
            fatal = (EvaluationFatalError, TrialRollbackError)
            assert not isinstance(actual, fatal), actual
        if isinstance(expected, type):
            assert isinstance(actual, expected), (expected, actual)
        elif isinstance(expected, MissingValueError):
            assert type(actual) is ValueError, (expected, actual)
            assert str(actual).startswith("NaN in objective 0 of candidate"), actual
        elif isinstance(expected, str):
            assert getattr(actual, "code", None) == expected, (expected, actual)
        else:
            assert actual is expected, (expected, actual)
        if isinstance(actual, ReplacementRejectedError) and actual.recoverable:
            asked = [change.command(self.script) for change in self.refused]
            assert list(map(_target, actual.commands)) == list(map(_target, asked))
        if isinstance(actual, BaseException):
            for note in getattr(actual, "__notes__", ()):
                assert "AssertionError" not in note, note
        messages = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        if self.on_failure == "raise":
            assert bool(messages) == (
                self.on_rejection == "continue" and self.refusals > refusals
            ), messages
        self.check()
        return actual

    # ---------------------------------------------------------------- checks

    def check(self) -> None:
        """Compare everything a user can read with the model."""
        self.sound = False
        state, done = self.runtime.optimizer.observation, max(self.step, 0)
        if self.short:
            if self.budget is not None:
                calls = len(self.recorder.objective_calls)
                assert max(calls, state.fe) <= self.budget
            check_publication(state, self.recorder)
            self.sound = True
            return
        assert self.starts == (self.step >= 0 or self.finished)
        same("events", self.script.events, self.events)
        if not self.closed:
            same("events after a failed handler", self.heard, self.events)
        same("consultations", self.script.consulted, self.consulted)
        same("finished", state.finish_reason is not None, self.finished)
        same("step and gen", (state.step, state.gen), (done, done))
        same("evaluations", len(self.recorder.objective_calls), self.calls)
        if self.step < 0:
            assert len(state.archive) == len(state.population) == 0
            self._check_empty_result()
            self.sound = True
            return
        same("fe", state.fe, self.published_fe)
        if self.budget is not None:
            assert self.calls <= self.budget
            left = self.budget - self.published_fe
            same("remaining fe", state.remaining_fe, left)
        x = [tuple(map(float, row)) for row in state.population.get_array("x")]
        true = np.asarray(state.population.get_array("objective_source")) == 0
        found = list(zip(x, true.tolist(), strict=True))
        if self.options["constant"]:
            assert sorted(found[2:]) == sorted(self.population[2:])
            assert len(found) == len(self.population)
        else:
            same("population", found, self.population)
        stored = [tuple(map(float, row)) for row in state.archive.get_array("x")]
        stored = [x for x in stored if x in self.archive or x not in self.unused]
        same("archive", sorted(stored), sorted(self.archive))
        for rows in (state.population, state.archive):
            ids = rows.get_array("id").tolist()
            assert len(set(ids)) == len(ids) and min(ids, default=0) >= 0
        placed = state.tree[_position(state.tree, SOURCE)]
        same("published scale", placed.scale, self.scale)
        part = self.part_of(self.component)
        _, copied = self.part_copies.setdefault(id(part), (part, placed.part))
        assert placed.part is copied, "a part in use was copied again"
        if self.live and not self.closed:
            same(
                "shared value",
                self.runtime.optimizer.strategy.shared["counter"],
                self.shared_count,
            )
        elite = state.archives.get("elite")
        assert (elite is not None) == self.live, "the method archive is missing"
        if elite is not None:
            found_elite = [tuple(map(float, row)) for row in elite.get_array("x")]
            same("elite archive", found_elite, self.elite)
        if self.live:
            own_proposals = len(self.runtime.optimizer.strategy.proposals)
            same("strategy proposal list length", own_proposals, self.shared_count)
        check_publication(state, self.recorder)
        for entry in self.runtime.histories:
            gens = np.asarray(entry.history.table("summary")["gen"]).tolist()
            same("history generations", gens, list(range(self.step + 1)))
        if self.archive:
            assert self.runtime.result().fe == state.fe
        else:
            self._check_empty_result()
        assert self.optimizer.strategy.source is self.original
        assert self.original.scale == 1.0
        self.sound = True

    def _check_empty_result(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.runtime.result()
        assert any(
            issubclass(item.category, RuntimeWarning)
            and "no true answer" in str(item.message)
            for item in caught
        )
        assert result.x is None and result.f is None
        assert result.best() is None and result.feasible is False
        assert len(result.pareto_archive) == 0
        lost = [e for e in self.recorder.failures if isinstance(e, Exception)]
        if self.on_failure == "skip" and lost:
            assert f"{type(lost[0]).__name__}: {lost[0]}" in str(caught[-1].message)

    # -------------------------------------------------------------- finishing

    def cancel_refused(self) -> None:
        """Take back every queued change, as a user leaves a refused one."""
        root = self.runtime.optimizer
        del root.pending.strategy
        del root.strategy.pending.source
        del root.strategy.source.pending.scale
        del root.strategy.source.pending.part
        self.queue = StickyList([])

    def finish(self) -> None:
        """Replace a component, step, close, and compare with a clean run."""
        usable = not (self.short or self.finished or self.stopped or self.closed)
        if usable:
            for place in self.failures:
                for store in (self.failures, self.follow_ups):
                    store[place].clear()
                self.script.failures[place].clear()
                self.script.actions[place].clear()
            if self.refusal_waits:
                if self.on_rejection == "stop":
                    self.cancel_refused()
                self.advance()
            if self.parameter_waits or self.retrying:
                self.advance()
            if not (self.finished or self.short):
                self.request(Change("replace", scale=0.7))
                self.advance()
                self.advance()
        complete = not (self.bank or self.short) and set(self.unused) <= set(
            self.archive
        )
        if self.archive and complete and not self.stopped:
            for call in self.recorder.objective_calls:
                if not call.failed and np.isnan(call.value).any():
                    call.failed = True
                    self.recorder.failures.append(MissingValueError())
            verify_run(self.runtime, self.recorder, snapshots=self.snapshots)
        self.close()
        self.close()
        self.advance()
        if (self.failed or self.refusals) and not self._incomparable():
            self._compare_with_clean_run()

    def _incomparable(self) -> str:
        """Name why a run without the failures would publish other values."""
        commits = [
            sum(change.kind != "set" for change in changes)
            for changes, _ in self.journal
        ]
        if self.short or not self.journal:
            return "the model does not follow the run to its end"
        if self.stopped:
            return "a transition stopped the run"
        if self.lost_rows:
            return "a failed row was dropped"
        if (self.recharged or self.unused) and self.budget is not None:
            return "evaluations without a published row used the budget"
        if self.committed:
            return "a change without a later step"
        if max(commits) > 1:
            return "two commits before one step"
        return ""

    def _compare_with_clean_run(self) -> None:
        script = Script()
        problem = scripted_problem(script, hard_max_fe=self.budget, **self.options)
        optimizer = scripted_optimizer(
            script, problem, generations=self.generations, guesses=self.guesses
        )
        evaluator = ScopedEvaluator(script)
        with optimizer.create_runtime(seed=1, evaluator=evaluator) as runtime:
            for changes, rows in self.journal:
                for change in changes:
                    runtime.request(change.command(script))
                runtime.step()
                clean = [tuple(map(float, x)) for x in script.proposed[-1]]
                same("proposed rows of a retried run and a clean one", rows, clean)
            left, right = self.runtime.optimizer.observation, runtime.optimizer
            retried_population, clean_population = (
                left.population,
                right.observation.population,
            )
            for name in ("x", "f", "g", "cv", "objective_source"):
                if name in retried_population.schema:
                    np.testing.assert_array_equal(
                        retried_population.get_array(name),
                        clean_population.get_array(name),
                    )
            retried_ids = np.asarray(retried_population.get_array("id"))
            clean_ids = np.asarray(clean_population.get_array("id"))
            assert len(set(retried_ids.tolist())) == len(retried_ids)
            assert len(set(clean_ids.tolist())) == len(clean_ids)
            population_identity = {
                int(clean_id): int(retried_id)
                for clean_id, retried_id in zip(clean_ids, retried_ids, strict=True)
            }
            assert len(population_identity) == len(clean_ids)
            assert len(set(population_identity.values())) == len(population_identity)

            retried_archive, clean_archive = left.archive, right.observation.archive
            retried_x = [
                tuple(map(float, row)) for row in retried_archive.get_array("x")
            ]
            clean_x = [tuple(map(float, row)) for row in clean_archive.get_array("x")]
            assert len(set(retried_x)) == len(retried_x)
            assert len(set(clean_x)) == len(clean_x)
            retried_row_by_point = {point: row for row, point in enumerate(retried_x)}
            clean_row_by_point = {point: row for row, point in enumerate(clean_x)}
            assert set(clean_row_by_point) <= set(retried_row_by_point)
            matched = [retried_row_by_point[point] for point in clean_x]
            retried_archive_ids = np.asarray(retried_archive.get_array("id"))
            clean_archive_ids = np.asarray(clean_archive.get_array("id"))
            assert len(set(retried_archive_ids.tolist())) == len(retried_archive_ids)
            assert len(set(clean_archive_ids.tolist())) == len(clean_archive_ids)
            archive_identity = {
                int(clean_archive_ids[clean_row]): int(retried_archive_ids[retried_row])
                for clean_row, retried_row in zip(
                    range(len(clean_x)), matched, strict=True
                )
            }
            assert len(archive_identity) == len(clean_x)
            assert len(set(archive_identity.values())) == len(archive_identity)
            for name in ("f", "g", "cv", "objective_source"):
                if name in retried_archive.schema:
                    np.testing.assert_array_equal(
                        retried_archive.get_array(name)[matched],
                        clean_archive.get_array(name),
                    )
            retried_point_by_id = {
                int(candidate_id): point
                for candidate_id, point in zip(
                    retried_archive_ids.tolist(), retried_x, strict=True
                )
            }
            for candidate_id, row_x in zip(
                retried_ids.tolist(),
                retried_population.get_array("x"),
                strict=True,
            ):
                point = retried_point_by_id.get(int(candidate_id))
                if point is not None:
                    assert point == tuple(map(float, row_x))
            matched_rows = set(matched)
            unused = {tuple(map(float, point)) for point in self.unused}
            for row in range(len(retried_archive)):
                if row in matched_rows:
                    continue
                assert retried_x[row] in unused
                assert int(retried_archive_ids[row]) not in population_identity.values()


def _position(tree: Any, text: str) -> Any:
    return next(position for position in tree if str(position) == text)
