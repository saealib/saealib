"""Shared checks on published runtime state and public notifications."""

from contextlib import contextmanager

import numpy as np
import pytest

from _support.values import (
    ValuePolicy,
    Verification,
    check_publication,
    recorded_problem,
    verify_run,
)
from _support.values_recording import (
    Published,
    pending_evaluations,
    refuse_process_evaluator,
)
from saealib import ConfigurationError, ValidationError
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.core import RoleCallEvent


def assert_pareto_rows_in_archive(archive, pareto_archive):
    """Check that every Pareto row is an archive row with the same values."""
    archive_ids = np.asarray(archive.get_array("id"), dtype=np.int64)
    columns = tuple(name for name in ("f", "g", "cv") if name in pareto_archive.schema)
    pareto_columns = {
        name: np.asarray(pareto_archive.get_array(name))[: len(pareto_archive)]
        for name in columns
    }
    archive_columns = {
        name: np.asarray(archive.get_array(name))[: len(archive)] for name in columns
    }
    for row in range(len(pareto_archive)):
        candidate_id = int(pareto_archive.get_array("id")[row])
        matches = np.flatnonzero(archive_ids == candidate_id)
        assert len(matches), f"pareto row id={candidate_id} is missing from the archive"
        same = any(
            all(
                np.array_equal(archive_columns[name][index], pareto_columns[name][row])
                for name in columns
            )
            for index in matches
        )
        assert same, (
            f"pareto row id={candidate_id} differs from the archive row with that id"
        )


def assert_published(state):
    """Check the budget and the row identity contract at a publication."""
    assert state.fe >= 0
    remaining = state.remaining_fe
    if remaining is not None:
        assert remaining >= 0
    limit = state.problem.hard_max_fe
    if limit is not None:
        assert state.fe <= limit
        assert remaining is not None and remaining <= limit - state.fe
        if state.problem.source is None:
            assert remaining == limit - state.fe

    for rows in (state.population, state.archive):
        ids = rows.candidate_ids
        assert ids.shape == (len(rows),)
        assert len(np.unique(ids)) == len(rows)
        np.testing.assert_array_equal(ids, rows.get_array("id"))
        assert not ids.flags.writeable
    archives = state.archives
    assert archives["main"] is state.archive
    assert archives["pareto"] is state.pareto_archive
    for name, view in archives.items():
        ids = np.asarray(view.get_array("id"))
        assert ids.shape == (len(view),), name
        assert ids.min(initial=0) >= 0, name
        for column in view.schema:
            try:
                values = view.get_array(column)
            except ValidationError as error:
                assert np.dtype(view.schema[column].dtype).hasobject, (name, column)
                assert (
                    "object column values in a published collection must be copyable"
                    in str(error)
                )
                continue
            if isinstance(values, np.ndarray):
                assert not values.flags.writeable, (name, column)
        if name == "evaluations":
            failed = np.asarray(view.get_array("failed"))
            assert failed.shape == (len(view),), name
            assert failed.dtype == bool, name
    if getattr(state.archive, "duplicate_policy", None) != "replace":
        assert_pareto_rows_in_archive(state.archive, state.pareto_archive)


def assert_same_publication(left, right):
    """Compare independent seeded runs or snapshots across a failed attempt."""
    assert (left.step, left.gen, left.fe, left.decision_count) == (
        right.step,
        right.gen,
        right.fe,
        right.decision_count,
    )
    for a, b in ((left.population, right.population), (left.archive, right.archive)):
        assert set(a.schema) == set(b.schema)
        for name in a.schema:
            np.testing.assert_array_equal(a.get_array(name), b.get_array(name))


@contextmanager
def observe_run(
    optimizer,
    *,
    recorder=None,
    policy=None,
    aggregate=None,
    verification=None,
    _runtime_factory=None,
    **options,
):
    """Subscribe before the first step and verify cleanup after leaving the run."""
    if recorder is not None:
        refuse_process_evaluator(options.get("evaluator"))
    value_policy = ValuePolicy() if policy is None else policy
    checked = Verification() if verification is None else verification
    snapshots = []
    requests = set()
    versions = []
    endings = []

    def capture(observation):
        if recorder is None:
            return
        check_publication(
            observation,
            recorder,
            policy=value_policy,
            aggregate=aggregate,
            verification=checked,
        )
        key = (int(observation.gen), int(observation.fe))
        if (
            not snapshots
            or (int(snapshots[-1].observation.gen), int(snapshots[-1].observation.fe))
            != key
        ):
            snapshots.append(Published(observation, len(recorder.objective_calls)))

    def request(event):
        assert event.request_id is not None and event.request_id not in requests
        requests.add(event.request_id)
        assert event.candidate_ids is not None
        assert event.size == len(event.candidate_ids)
        assert_published(event.ctx)

    def generation(event):
        assert_published(event.ctx)
        capture(event.ctx)

    def configuration(event):
        if versions:
            assert event.version == versions[-1] + 1
        versions.append(event.version)

    def role(event):
        assert event.phase in ("before", "after")
        assert event.role and event.method
        if event.phase == "before":
            assert event.output is None

    def ending(event):
        endings.append(event)
        capture(event.ctx)

    runtime_factory = (
        optimizer.create_runtime if _runtime_factory is None else _runtime_factory
    )
    with runtime_factory(**options) as runtime:
        runtime.callbacks.register(GenerationEndEvent, generation)
        runtime.callbacks.register(ConfigurationCommittedEvent, configuration)
        runtime.callbacks.register(PostEvaluationRequestEvent, request)
        runtime.callbacks.register(RoleCallEvent, role)
        runtime.callbacks.register(RunEndEvent, ending)
        if recorder is not None:
            recorder.watch(runtime)
            runtime.callbacks.register(RunStartEvent, lambda event: capture(event.ctx))
        yield runtime
        state = runtime.optimizer.observation
        assert_published(state)
        if recorder is not None:
            verify_run(
                runtime,
                recorder,
                policy=value_policy,
                aggregate=aggregate,
                snapshots=snapshots,
                pending_requests=pending_evaluations(options.get("evaluator")),
                verification=checked,
            )
    runtime.close()
    assert len(endings) == int(state.finish_reason is not None)
    with pytest.raises(ConfigurationError) as exc:
        runtime.step()
    assert exc.value.code == "runtime_closed"


@contextmanager
def checked_public_entry(monkeypatch):
    """Run public entry points through the shared runtime checks."""
    from saealib.execution.optimizer import Optimizer
    from saealib.problem import Problem

    with monkeypatch.context() as patch:
        original = Optimizer.create_runtime

        @contextmanager
        def create_runtime(self, **options):
            problem = getattr(self, "_requested_problem", None)
            recorder = None
            if isinstance(problem, Problem):
                wrapped, recorder = recorded_problem(problem)
                self._requested_problem = wrapped
            try:
                with observe_run(
                    self,
                    recorder=recorder,
                    _runtime_factory=lambda **kwargs: original(self, **kwargs),
                    **options,
                ) as runtime:
                    yield runtime
            finally:
                if recorder is not None:
                    self._requested_problem = problem

        patch.setattr(Optimizer, "create_runtime", create_runtime)
        yield
