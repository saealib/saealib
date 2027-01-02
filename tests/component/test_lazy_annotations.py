"""Read lazy class and method annotations without evaluating undefined names."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest

import saealib as sl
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
    optimizer = sl.Optimizer(
        sl.benchmarks.rastrigin(n_var=3),
        strategy=namespace["Custom"](),
        algorithm=sl.algorithm.PSO(),
        termination=sl.max_fe(30),
    )
    assert optimizer.create_runtime(seed=0).run().fe >= 30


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
    component = namespace["Mine"]()
    values = np.array([[0.2, 0.3]])
    bounds = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    np.testing.assert_array_equal(
        component.mutate_batch(values, bounds),
        values,
    )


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
    optimizer = sl.Optimizer(
        sl.benchmarks.rastrigin(n_var=2),
        strategy=namespace["Mine"](),
        algorithm=sl.algorithm.PSO(),
        termination=sl.max_fe(20),
    )
    assert optimizer.create_runtime(seed=0).run().fe >= 20


@pytest.mark.parametrize("future", [False, True])
def test_registered_function_annotations_with_undefined_names(future: bool) -> None:
    _skip_without_future(future)
    name = f"LazyAnnotatedFunctionForTest{int(future)}"
    source = f"""\
import typing
import saealib as sl

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray

@sl.register({name!r})
def custom(self, value: NDArray) -> NDArray:
    self.value = value

class Holder(sl.component.Component):
    __init__ = custom
"""
    namespace = _exec_source(source, future=future)
    holder = namespace["Holder"](3)
    assert holder.value == 3
