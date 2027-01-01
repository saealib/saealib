"""Specs and configurations carry what ``with_transform`` was told."""

from __future__ import annotations

from typing import Any

import pytest

from saealib import RBFSurrogate, SklearnGPRSurrogate, ValidationError
from saealib.component.config import build_from_spec, capture_configuration
from saealib.component.tree import build_tree
from saealib.registry import build, to_spec
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import ArchiveObjectiveSet
from saealib.transform import (
    BoundsScaling,
    LogTransform,
    StandardScaling,
)


def _surrogate(**setting: Any) -> RBFSurrogate:
    surrogate = RBFSurrogate(GaussianKernel())
    return surrogate.with_transform(**setting) if setting else surrogate


SETTING = {"x": [LogTransform([0]), BoundsScaling()], "f": StandardScaling()}


def test_a_spec_holds_the_setting_and_builds_it_again() -> None:
    spec = to_spec(_surrogate(**SETTING))
    assert spec["transform"] == {
        "x": [
            {"type": "LogTransform", "params": {"columns": [0]}},
            {"type": "BoundsScaling", "params": {"columns": None}},
        ],
        "f": [{"type": "StandardScaling", "params": {"columns": None}}],
    }
    assert to_spec(build(spec)) == spec
    assert "transform" not in to_spec(_surrogate())


def test_a_spec_written_by_hand_may_switch_off_the_scaling() -> None:
    spec = to_spec(_surrogate())
    spec["transform"] = {"x": None}
    assert to_spec(build(spec))["transform"] == {"x": []}


def test_a_wrong_step_in_a_spec_is_refused() -> None:
    spec = to_spec(_surrogate())
    spec["transform"] = {"f": {"type": "LogTransform", "params": {}}}
    with pytest.raises(ValidationError, match="cannot be changed back exactly"):
        build(spec)


def test_a_captured_configuration_tells_settings_apart_and_rebuilds_them() -> None:
    def manager(**setting: Any) -> GlobalSurrogateManager:
        surrogate = SklearnGPRSurrogate()
        if setting:
            surrogate.with_transform(**setting)
        return GlobalSurrogateManager(surrogate, ArchiveObjectiveSet())

    def captured(**setting: Any) -> Any:
        return capture_configuration(build_tree(manager(**setting)))

    plain, scaled, other = captured(), captured(**SETTING), captured(x=BoundsScaling())
    assert len({c.fingerprint() for c in (plain, scaled, other)}) == 3
    assert scaled.fingerprint() == captured(**SETTING).fingerprint()
    rebuilt: Any = build_from_spec(scaled.to_spec())
    expected = to_spec(manager(**SETTING))["params"]["surrogate"]["transform"]
    assert to_spec(rebuilt.surrogate)["transform"] == expected
