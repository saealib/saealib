"""Read lazy class and method annotations without evaluating undefined names."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from saealib.exceptions import ConfigurationError


def _exec_source(source: str, *, future: bool) -> dict[str, Any]:
    prefix = "from __future__ import annotations\n" if future else ""
    namespace: dict[str, Any] = {"__name__": "_lazy_annotations_test"}
    code = compile(prefix + source, "<lazy-annotations>", "exec", dont_inherit=True)
    exec(code, namespace)
    return namespace


def _skip_without_future(future: bool) -> None:
    if not future and sys.version_info < (3, 14):
        pytest.skip("PEP 649 lazy annotations require Python 3.14 or newer")


@pytest.mark.parametrize("future", [False, True])
def test_class_annotation_reserved_rng_is_read(future: bool) -> None:
    source = """\
import saealib as sl

class Bad(sl.component.Component):
    rng: int
"""
    with pytest.raises(ConfigurationError) as raised:
        _exec_source(source, future=future)
    assert raised.value.code == "reserved_attribute"


@pytest.mark.parametrize("future", [False, True])
def test_class_annotation_retired_feedback_builder_is_read(future: bool) -> None:
    source = """\
import saealib as sl

class Custom(sl.strategy.Direct):
    feedback_builder: object
"""
    with pytest.raises(ConfigurationError) as raised:
        _exec_source(source, future=future)
    assert raised.value.code == "unknown_declared_value"
    assert "feedback_builder" in str(raised.value)
    assert "feedback" in str(raised.value)


@pytest.mark.parametrize("future", [False, True])
def test_class_annotation_undefined_type_checking_name_is_read(future: bool) -> None:
    _skip_without_future(future)
    source = """\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

class Custom(sl.strategy.Direct):
    note: NDArray
"""
    namespace = _exec_source(source, future=future)
    from saealib.execution._composition_defaults import _strategy_accepts_slot

    strategy = namespace["Custom"].__new__(namespace["Custom"])
    assert _strategy_accepts_slot(strategy, "note") is True


@pytest.mark.parametrize("future", [False, True])
def test_class_annotation_undefined_type_checking_reserved_name(
    future: bool,
) -> None:
    _skip_without_future(future)
    source = """\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

class Bad(sl.component.Component):
    rng: NDArray
"""
    with pytest.raises(ConfigurationError) as raised:
        _exec_source(source, future=future)
    assert raised.value.code == "reserved_attribute"


@pytest.mark.parametrize("future", [False, True])
def test_component_method_annotations_with_undefined_names(future: bool) -> None:
    _skip_without_future(future)
    source = """\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

class Mine(sl.mutation.Uniform):
    def mutate_batch(
        self, candidates_batch: NDArray, mutate_range, rng=None
    ) -> NDArray:
        return candidates_batch.copy()
"""
    namespace = _exec_source(source, future=future)
    assert namespace["Mine"].__name__ == "Mine"


@pytest.mark.parametrize("future", [False, True])
def test_strategy_method_annotations_with_undefined_names(future: bool) -> None:
    _skip_without_future(future)
    source = """\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

class Mine(sl.strategy.Direct):
    def propose(
        self, population, archive, *, limit, comparator=None
    ) -> NDArray:
        return super().propose(
            population, archive, limit=limit, comparator=comparator
        )
"""
    namespace = _exec_source(source, future=future)
    assert namespace["Mine"].__name__ == "Mine"


@pytest.mark.parametrize("future", [False, True])
def test_registered_function_annotations_with_undefined_names(future: bool) -> None:
    _skip_without_future(future)
    name = "LazyAnnotatedFunctionForTest"
    source = f"""\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

@sl.register({name!r})
def custom(value: NDArray) -> NDArray:
    return value
"""
    _exec_source(source, future=future)
    from saealib.registry import _REGISTRY, _inject_params

    try:
        injected = _inject_params({"type": name, "params": {}}, value=3)
        assert injected["params"] == {"value": 3}
    finally:
        _REGISTRY.pop(name, None)
