"""Required component slots are refused when emptied at the commit point."""

from __future__ import annotations

from typing import Any

import pytest
from _support.branch_templates import Caller, branch_template
from _support.composite_optimizers import island_optimizer
from _support.problems import branch_sphere_problem
from _support.problems import islands_sphere_problem as _island_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import max_gen
from saealib.evaluator import Serial
from saealib.exceptions import ReplacementRejectedError
from saealib.execution._step_execution import _Runtime
from saealib.execution.commit import ReplaceComponent
from saealib.execution.islands import Islands
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.initializer import Random


def _assert_required_slot_refused(
    runtime: _Runtime, position: Any, owner: Any, name: str
) -> None:
    version = runtime.configuration_version
    published = runtime.optimization.published
    observation = runtime.optimization.observation
    charged = runtime.ledger.charged
    original = getattr(owner, name)
    runtime.request(ReplaceComponent(position, None))
    with pytest.raises(ReplacementRejectedError) as raised:
        runtime.step()
    assert raised.value.recoverable is True
    assert raised.value.diagnostics[0].code == "missing_required_component"
    assert runtime.configuration_version == version
    assert runtime.optimization.published is published
    assert runtime.optimization.observation is observation
    assert runtime.ledger.charged == charged
    assert getattr(owner, name) is original


@pytest.mark.parametrize("name", ("strategy", "comparator"))
def test_replacing_a_required_slot_with_none_is_refused_for_an_optimizer(
    name: str,
) -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=Random(2, 2),
        termination=max_gen(3),
    )
    runtime = _Runtime(
        root, branch_sphere_problem(2), Serial(), seed=1, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        _assert_required_slot_refused(
            runtime, runtime.tree.position_of(getattr(root, name)), root, name
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("name", ("strategy", "comparator"))
def test_replacing_a_required_slot_with_none_is_refused_for_a_template(
    name: str,
) -> None:
    inner = branch_template(1, 1)
    caller = Caller(lambda strategy, progress: None)
    caller.inner = inner
    root = Optimizer(strategy=caller, initializer=Random(1, 1), termination=max_gen(3))
    runtime = _Runtime(
        root, branch_sphere_problem(2), Serial(), seed=1, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        _assert_required_slot_refused(
            runtime, runtime.tree.position_of(getattr(inner, name)), inner, name
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("name", ("comparator", "strategy"))
def test_replacing_a_required_slot_with_none_is_refused_for_an_island(
    name: str,
) -> None:
    base = _island_problem()
    first = island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 0.0]], generations=3)
    second = island_optimizer(base.derive(), [[2.0, 0.0], [3.0, 0.0]], generations=3)
    root = Islands(
        [first, second],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _Runtime(root, base, ScriptedEvaluator(), seed=1, on_rejection="stop")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        _assert_required_slot_refused(
            runtime, runtime.tree.position_of(getattr(first, name)), first, name
        )
    finally:
        runtime.close()


def test_a_refused_empty_required_slot_keeps_the_run_usable() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=Random(2, 2),
        termination=max_gen(3),
    )
    runtime = _Runtime(root, branch_sphere_problem(2), Serial(), seed=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        columns = tuple(runtime.optimization.published.archive.schema)
        original = root.comparator
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(root.comparator), None)
        )
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert runtime.configuration_version == version
        assert tuple(runtime.optimization.published.archive.schema) == columns
        assert root.comparator is original
        assert runtime.step() in (StepStatus.ADVANCED, StepStatus.FINISHED)
    finally:
        runtime.close()
