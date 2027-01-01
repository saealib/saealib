"""What ``with_transform`` accepts and keeps on a component."""

from __future__ import annotations

import copy
import gc
import pickle
import weakref
from typing import Any, ClassVar

import pytest

from saealib import ConfigurationError, RBFSurrogate, ValidationError
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.transform import (
    BoundsScaling,
    LogTransform,
    RangeScaling,
    Scaling,
    StandardScaling,
)


def _surrogate() -> RBFSurrogate:
    return RBFSurrogate(GaussianKernel())


def test_it_returns_the_component_and_keeps_parts_that_are_not_given() -> None:
    first = _surrogate()
    assert first.with_transform(x=[LogTransform([0]), BoundsScaling()]) is first
    held = repr(first.__dict__)
    assert "LogTransform(columns=(0,)), BoundsScaling()" in held
    first.with_transform(f=StandardScaling())
    held = repr(first.__dict__)
    assert "BoundsScaling()" in held and "StandardScaling()" in held
    first.with_transform(x=None)
    assert "BoundsScaling()" not in repr(first.__dict__)


@pytest.mark.parametrize(
    "given, message",
    [
        ({"x": 3}, r"x takes None, one step such as BoundsScaling\(\), or a list"),
        ({"x": BoundsScaling}, r"got <class .*BoundsScaling'> \(call the class\)"),
        ({"x": [BoundsScaling(), "log"]}, "got 'log'"),
        ({"f": LogTransform()}, "cannot be changed back exactly"),
        ({"f": BoundsScaling()}, "objectives have no bounds"),
    ],
)
def test_a_wrong_value_is_refused_and_changes_nothing(
    given: dict[str, Any], message: str
) -> None:
    component = _surrogate().with_transform(x=RangeScaling())
    before = repr(component.__dict__)
    with pytest.raises(ValidationError, match=message):
        component.with_transform(**given)
    assert repr(component.__dict__) == before


def test_copies_keep_the_setting_and_do_not_share_the_step() -> None:
    step = StandardScaling()
    first, second = _surrogate(), _surrogate()
    first.with_transform(f=step)
    second.with_transform(f=step)
    step.columns = (5,)
    for held in (
        first,
        second,
        copy.deepcopy(first),
        pickle.loads(pickle.dumps(first)),
    ):
        assert "StandardScaling()" in repr(held.__dict__)


def test_a_class_default_is_checked_when_the_class_is_defined() -> None:
    class Good(RBFSurrogate):
        default_transform: ClassVar = {"f": StandardScaling()}

    assert Good.default_transform
    with pytest.raises(ConfigurationError, match=r"with the keys 'x' and 'f'"):

        class _WrongKey(RBFSurrogate):
            default_transform: ClassVar = {"y": StandardScaling()}

    with pytest.raises(ValidationError, match="cannot be changed back exactly"):

        class _WrongStep(RBFSurrogate):
            default_transform: ClassVar = {"f": LogTransform()}


class Doubled(Scaling):
    """Divide by a given width; a step of a user."""

    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width

    def fit(self, values, bounds):
        raise NotImplementedError


def test_a_step_of_a_user_is_accepted() -> None:
    component = _surrogate().with_transform(f=Doubled(2.0))
    assert "Doubled" in repr(component.__dict__)


def test_component_transform_cache_does_not_keep_class_alive() -> None:
    def make() -> weakref.ref[type]:
        class Temporary(RBFSurrogate):
            pass

        component = Temporary(GaussianKernel())
        component.with_transform(x=None)
        return weakref.ref(Temporary)

    reference = make()
    gc.collect()
    assert reference() is None
