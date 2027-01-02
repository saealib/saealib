"""Specs and configurations carry what ``with_transform`` was told."""

from __future__ import annotations

from typing import Any

import pytest

from saealib import ValidationError
from saealib.core import (
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.registry import build, to_spec
from saealib.surrogate import (
    RBF,
    SklearnGPR,
)
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import ArchiveObjective
from saealib.transform import (
    BoundsScaling,
    Log,
    StandardScaling,
)


def _surrogate(**setting: Any) -> RBF:
    surrogate = RBF(Gaussian())
    return surrogate.with_transform(**setting) if setting else surrogate


SETTING = {"x": [Log([0]), BoundsScaling()], "f": StandardScaling()}


def test_a_spec_holds_the_setting_and_builds_it_again() -> None:
    spec = to_spec(_surrogate(**SETTING))
    assert spec["transform"] == {
        "x": [
            {"type": "transform.Log", "params": {"columns": [0]}},
            {"type": "transform.BoundsScaling", "params": {"columns": None}},
        ],
        "f": [{"type": "transform.StandardScaling", "params": {"columns": None}}],
    }
    assert to_spec(build(spec)) == spec
    assert "transform" not in to_spec(_surrogate())


def test_a_spec_written_by_hand_may_switch_off_the_scaling() -> None:
    spec = to_spec(_surrogate())
    spec["transform"] = {"x": None}
    assert to_spec(build(spec))["transform"] == {"x": []}


def test_a_wrong_step_in_a_spec_is_refused() -> None:
    spec = to_spec(_surrogate())
    spec["transform"] = {"f": {"type": "transform.Log", "params": {}}}
    with pytest.raises(ValidationError, match="cannot be changed back exactly"):
        build(spec)


def test_a_captured_configuration_tells_settings_apart_and_rebuilds_them() -> None:
    def manager(**setting: Any) -> Global:
        surrogate = SklearnGPR()
        if setting:
            surrogate.with_transform(**setting)
        return Global(surrogate, ArchiveObjective())

    def captured(**setting: Any) -> Any:
        return capture_configuration(build_tree(manager(**setting)))

    plain, scaled, other = captured(), captured(**SETTING), captured(x=BoundsScaling())
    assert len({c.fingerprint() for c in (plain, scaled, other)}) == 3
    assert scaled.fingerprint() == captured(**SETTING).fingerprint()
    rebuilt: Any = build_from_spec(scaled.to_spec())
    expected = to_spec(manager(**SETTING))["params"]["surrogate"]["transform"]
    assert to_spec(rebuilt.surrogate)["transform"] == expected
