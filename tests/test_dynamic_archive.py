"""Named environment archives can be managed through public observations."""

from __future__ import annotations

import logging

import numpy as np

from saealib import DirectStrategy, Problem, max_fe, max_gen
from saealib.algorithms.pso import PSO
from saealib.callback import GenerationStartEvent, logging_generation
from saealib.execution.driving import Optimizer
from saealib.initializers import RandomInitializer


def _environment_optimizer(shift: float) -> Optimizer:
    problem = Problem(
        func=lambda x, shift=shift: np.asarray(
            [float(np.sum((np.asarray(x) - shift) ** 2))]
        ),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[shift - 2.0, shift - 2.0],
        ub=[shift + 2.0, shift + 2.0],
    )
    return Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
        initializer=RandomInitializer(4, 2),
        termination=max_fe(20),
    )


def test_environment_archives_are_distinct_and_keep_distinct_rows(
    checked_runtime,
) -> None:
    first = _environment_optimizer(0.0)
    second = _environment_optimizer(10.0)
    with (
        checked_runtime(first, seed=0) as first_runtime,
        checked_runtime(second, seed=10) as second_runtime,
    ):
        first_runtime.run()
        second_runtime.run()
        archives = {
            "env_0": first_runtime.result().ctx.archive,
            "env_10": second_runtime.result().ctx.archive,
        }

    assert archives["env_0"] is not archives["env_10"]
    assert len(archives["env_0"]) > 0
    assert len(archives["env_10"]) > 0
    assert not np.array_equal(
        archives["env_0"].get_array("x"), archives["env_10"].get_array("x")
    )


def test_active_archive_selection_steps_only_the_selected_runtime(
    checked_runtime,
) -> None:
    first = _environment_optimizer(0.0)
    second = _environment_optimizer(10.0)
    with (
        checked_runtime(first, seed=0) as first_runtime,
        checked_runtime(second, seed=10) as second_runtime,
    ):
        assert first_runtime.step().value == "advanced"
        assert second_runtime.step().value == "advanced"
        observations = {
            "env_0": first_runtime.result(),
            "env_10": second_runtime.result(),
        }
        selected_name = min(
            observations,
            key=lambda name: abs(float(name.removeprefix("env_")) - 9.0),
        )
        selected_runtime = {
            "env_0": first_runtime,
            "env_10": second_runtime,
        }[selected_name]
        untouched_runtime = (
            first_runtime if selected_name == "env_10" else second_runtime
        )
        selected_before = observations[selected_name]
        untouched_before = observations[
            "env_0" if selected_name == "env_10" else "env_10"
        ]
        total_before = sum(result.fe for result in observations.values())

        assert selected_name == "env_10"
        assert selected_runtime.step().value == "advanced"
        selected_after = selected_runtime.result()
        untouched_after = untouched_runtime.result()

    assert selected_after.fe > selected_before.fe
    assert len(selected_after.ctx.archive) > len(selected_before.ctx.archive)
    assert untouched_after.fe == untouched_before.fe
    assert np.array_equal(untouched_after.ctx.archive.x, untouched_before.ctx.archive.x)
    assert selected_after.fe + untouched_after.fe > total_before
    assert (
        selected_after.fe + untouched_after.fe - total_before
        == selected_after.fe - selected_before.fe
    )


def test_logging_generation_allows_an_empty_single_objective_archive(
    checked_runtime, caplog
) -> None:
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        hard_max_fe=0,
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=PSO()),
        initializer=RandomInitializer(0, 0),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        state = runtime.run()

    assert state.finish_reason == "hard_max_fe"
    assert len(state.archive) == 0
    with caplog.at_level(logging.INFO, logger="saealib"):
        logging_generation(GenerationStartEvent(ctx=state))
    assert "Best f: n/a" in caplog.text
