"""``diagnose()`` names the transforms in effect and the settings that do nothing."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
from _support.strategy_builders import baseline_ga
from _support.transform_probes import ProbeSurrogate, probe_optimizer

from saealib.transform import (
    BoundsScaling,
    RangeScaling,
    StandardScaling,
)


def _found(optimizer: Any, code: str) -> list[tuple[str, str]]:
    return [(str(d.path), d.message) for d in optimizer.diagnose() if d.code == code]


def test_the_transforms_in_effect_are_shown_with_their_origin() -> None:
    optimizer = probe_optimizer(ProbeSurrogate().with_transform(f=StandardScaling()))
    optimizer.with_transform(x=BoundsScaling())
    ((_, message),) = _found(optimizer, "transform_selected")
    surrogate = "strategy.surrogate_manager.surrogate"
    assert f"{surrogate}: x = BoundsScaling() [set on Optimizer]" in message
    assert f"{surrogate}: f = StandardScaling() [own setting]" in message
    assert "strategy.acquisition: x = BoundsScaling() [set on Optimizer]" in message


def test_nothing_is_shown_when_everything_is_switched_off() -> None:
    optimizer = probe_optimizer().with_transform(x=None, f=None)
    assert not _found(optimizer, "transform_selected")


class _Default(ProbeSurrogate):
    default_transform: ClassVar = {"f": RangeScaling()}


@pytest.mark.parametrize("place", ["optimizer", "surrogate"])
def test_switching_off_a_class_default_from_above_is_warned_about(place: str) -> None:
    optimizer = probe_optimizer(_Default())
    held = optimizer
    if place == "surrogate":
        held = optimizer.strategy.surrogate_manager.surrogate
    held.with_transform(f=None)
    found = _found(optimizer, "transform_default_switched_off")
    if place == "surrogate":
        assert not found
        return
    ((path, message),) = found
    assert path == "strategy.surrogate_manager.surrogate"
    assert message.startswith("f=None (set on Optimizer) also switches off RangeSc")


@pytest.mark.parametrize("name", ["x", "f"])
def test_a_setting_that_nothing_reads_is_warned_about(name: str) -> None:
    optimizer = probe_optimizer(algorithm=baseline_ga())
    optimizer.strategy.algorithm.with_transform(**{name: RangeScaling()})
    ((path, message),) = _found(optimizer, "transform_without_effect")
    assert path == "strategy.algorithm"
    assert f"with_transform({name}=...) on algorithm.GA has no effect" in message
    used = probe_optimizer().with_transform(**{name: RangeScaling()})
    assert not _found(used, "transform_without_effect")
