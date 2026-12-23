"""Shared checks on published runtime state and public notifications."""

from contextlib import contextmanager

import numpy as np
import pytest

from _support.values import (
    ValuePolicy,
    Verification,
    check_publication,
    verify_run,
)
from _support.values_recording import (
    Published,
    pending_evaluations,
    refuse_process_evaluator,
)
from saealib import ConfigurationError, RoleCallEvent
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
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
        elif (
            recorder is not None
            and event.component is runtime.optimizer
            and event.method in ("initialize", "apply_results")
        ):
            recorder.deliver(event)

    def ending(event):
        endings.append(event)
        capture(event.ctx)

    with optimizer.create_runtime(**options) as runtime:
        runtime.callbacks.register(GenerationEndEvent, generation)
        runtime.callbacks.register(ConfigurationCommittedEvent, configuration)
        runtime.callbacks.register(PostEvaluationRequestEvent, request)
        runtime.callbacks.register(RoleCallEvent, role)
        runtime.callbacks.register(RunEndEvent, ending)
        if recorder is not None:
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
