"""Shared values on components, reserved names, declarations, and standalone."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from saealib import MutationPolynomial, Optimizer, runtime_parameters, standalone
from saealib.component import Component, updates
from saealib.exceptions import ConfigurationError, ValidationError


def _mutation_range() -> tuple[np.ndarray, np.ndarray]:
    return np.full(2, -1.0), np.full(2, 1.0)


def _assert_shared_value(actual: Any, expected: Any) -> None:
    assert type(actual) is type(expected)
    if type(expected) is np.ndarray:
        assert actual.flags.writeable is False
        np.testing.assert_array_equal(actual, expected)
    elif type(expected) is tuple:
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_shared_value(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(3, 3, id="int"),
        pytest.param(1.5, 1.5, id="float"),
        pytest.param(True, True, id="bool"),
        pytest.param(1 + 2j, 1 + 2j, id="complex"),
        pytest.param("text", "text", id="str"),
        pytest.param(None, None, id="none"),
        pytest.param(np.int64(4), 4, id="numpy-int"),
        pytest.param(np.float32(2.5), 2.5, id="numpy-float"),
        pytest.param(np.bool_(False), False, id="numpy-bool"),
        pytest.param(np.complex64(1 + 2j), 1 + 2j, id="numpy-complex"),
        pytest.param(
            np.array([1, 2], dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            id="array",
        ),
        pytest.param(
            (1, "a", None, np.array([2.0])),
            (1, "a", None, np.array([2.0])),
            id="tuple",
        ),
    ],
)
def test_shared_values_allow_numbers_strings_none_numeric_arrays_and_tuples(
    value: Any, expected: Any
) -> None:
    optimizer = Optimizer(shared={"v": value})

    _assert_shared_value(optimizer._shared_values["v"], expected)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([1, 2], id="list"),
        pytest.param({"a": 1}, id="dict"),
        pytest.param(b"bytes", id="bytes"),
        pytest.param(bytearray(b"x"), id="bytearray"),
        pytest.param(memoryview(b"x"), id="memoryview"),
        pytest.param(np.array(["x"]), id="string-array"),
        pytest.param(np.array([object()], dtype=object), id="object-array"),
        pytest.param(np.ma.array([1.0], mask=[False]), id="masked-array"),
        pytest.param(np.datetime64("2020-01-01"), id="datetime-scalar"),
        pytest.param(np.str_("x"), id="numpy-string"),
        pytest.param(object(), id="object"),
    ],
)
def test_shared_values_refuse_unsupported_kinds_with_the_entry_name(
    value: Any,
) -> None:
    with pytest.raises(ValidationError, match="'v'") as refused_optimizer:
        Optimizer(shared={"v": value})
    assert "shared value" in str(refused_optimizer.value)

    component = MutationPolynomial(eta=20)
    with (
        pytest.raises(ValidationError, match="'v'"),
        standalone(component, rng=np.random.default_rng(0), shared={"v": value}),
    ):
        pass
    with pytest.raises(ConfigurationError) as unbound:
        component.rng
    assert unbound.value.code == "component_unbound"


@pytest.mark.parametrize(
    "shared",
    [
        pytest.param([], id="list"),
        pytest.param("values", id="str"),
        pytest.param(MappingProxyType({}), id="mapping-proxy"),
        pytest.param({1: 2}, id="int-name"),
        pytest.param({"": 1}, id="empty-name"),
    ],
)
def test_shared_container_must_be_a_dict_with_nonempty_string_names(
    shared: Any,
) -> None:
    with pytest.raises(ValidationError, match="shared"):
        Optimizer(shared=shared)

    component = MutationPolynomial(eta=20)
    with (
        pytest.raises(ValidationError, match="shared"),
        standalone(component, rng=np.random.default_rng(0), shared=shared),
    ):
        pass
    with pytest.raises(ConfigurationError) as unbound:
        component.rng
    assert unbound.value.code == "component_unbound"

    assert Optimizer(shared=None)._shared_values == {}
    assert Optimizer(shared={})._shared_values == {}


def test_shared_is_a_reserved_name_on_components() -> None:
    declarations = [
        {"shared": 1},
        {"shared": property(lambda self: 1)},
        {"shared": lambda self: 1},
        {"__annotations__": {"shared": int}},
        {"__slots__": ("shared",)},
    ]
    for namespace in declarations:
        with pytest.raises(ConfigurationError) as refused:
            type("ReservedShared", (Component,), namespace)
        assert refused.value.code == "reserved_attribute"

    component = Component()
    with pytest.raises(ConfigurationError) as assigned:
        component.shared = 1
    assert assigned.value.code == "reserved_attribute"
    with pytest.raises(ConfigurationError) as deleted:
        del component.shared
    assert deleted.value.code == "reserved_attribute"

    with pytest.raises(ConfigurationError) as class_assigned:
        setattr(Component, "shared", 1)
    assert class_assigned.value.code == "reserved_attribute"
    with pytest.raises(ConfigurationError) as class_deleted:
        delattr(Component, "shared")
    assert class_deleted.value.code == "reserved_attribute"


def test_shared_cannot_be_a_runtime_parameter_or_handler() -> None:
    with pytest.raises(ConfigurationError) as refused:
        runtime_parameters("shared")
    assert refused.value.code == "reserved_attribute"

    with pytest.raises(ConfigurationError) as handler_refused:

        class ReservedHandler(Component):
            @updates("shared")
            def _set(self, **options: Any) -> None:
                self.options = options

    assert handler_refused.value.code == "reserved_attribute"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("used", id="str"),
        pytest.param(["v"], id="list"),
        pytest.param(("",), id="empty-entry"),
        pytest.param(("v", 1), id="non-string-entry"),
        pytest.param(None, id="none"),
        pytest.param(1, id="int"),
    ],
)
def test_shared_declarations_must_be_tuple_of_nonempty_strings_or_property(
    value: Any,
) -> None:
    for name in ("reads_shared", "writes_shared"):
        with pytest.raises(ConfigurationError) as refused:
            type("InvalidSharedDeclaration", (Component,), {name: value})
        assert refused.value.code == "unknown_declared_value"

    class PropertyDeclaration(Component):
        @property
        def reads_shared(self) -> tuple[str, ...]:
            return ("v",)

        @property
        def writes_shared(self) -> tuple[str, ...]:
            return ("w",)

    assert PropertyDeclaration.reads_shared.fget is not None
    with pytest.raises(ConfigurationError) as assignment_refused:
        setattr(PropertyDeclaration, "reads_shared", value)
    assert assignment_refused.value.code == "unknown_declared_value"


def test_shared_view_offers_only_declared_names() -> None:
    observed: list[tuple[Any, ...]] = []

    class ViewReader(MutationPolynomial):
        reads_shared = ("b",)
        writes_shared = ("a", "b")

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            view = self.shared
            observed.append(
                (
                    list(view),
                    len(view),
                    "a" in view,
                    "b" in view,
                    "z" in view,
                    view["a"],
                    view["b"],
                    hasattr(view, "keys"),
                    hasattr(view, "items"),
                )
            )
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    component = ViewReader(eta=20)
    with standalone(
        component,
        rng=np.random.default_rng(0),
        shared={"a": 1, "b": 2, "unused": 3},
    ):
        component.mutate_batch(
            np.zeros((2, 2)), _mutation_range(), rng=np.random.default_rng(1)
        )
    assert observed == [(["b", "a"], 2, True, True, False, 1, 2, False, False)]


def test_reading_undeclared_shared_value_refuses_with_declaration_line() -> None:
    class UndeclaredReader(MutationPolynomial):
        reads_shared = ("b",)

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            del candidates_batch, mutate_range, rng
            return self.shared["v"]

    component = UndeclaredReader(eta=20)
    with (
        standalone(component, rng=np.random.default_rng(0), shared={"b": 1, "v": 2}),
        pytest.raises(ConfigurationError) as refused,
    ):
        component.mutate_batch(
            np.zeros((2, 2)), _mutation_range(), rng=np.random.default_rng(1)
        )
    assert refused.value.code == "undeclared_shared_value"
    assert "reads_shared" in str(refused.value)
    assert "'v'" in str(refused.value)


def test_writing_undeclared_shared_value_refuses_with_declaration_line() -> None:
    class UndeclaredWriter(MutationPolynomial):
        writes_shared = ("b",)

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            del candidates_batch, mutate_range, rng
            self.shared["v"] = 1
            return np.zeros((0, 2))

    component = UndeclaredWriter(eta=20)
    with (
        standalone(component, rng=np.random.default_rng(0), shared={"b": 1, "v": 2}),
        pytest.raises(ConfigurationError) as refused,
    ):
        component.mutate_batch(
            np.zeros((2, 2)), _mutation_range(), rng=np.random.default_rng(1)
        )
    assert refused.value.code == "undeclared_shared_value"
    assert "writes_shared" in str(refused.value)
    assert "'v'" in str(refused.value)


def test_standalone_writes_shared_values_and_leaves_caller_values_unchanged() -> None:
    class SharedWriter(MutationPolynomial):
        reads_shared = ("v", "n")
        writes_shared = ("v", "n")

        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            values = self.shared["v"]
            assert values.flags.writeable is False
            assert values.tolist() == [1.0, 2.0]
            assert self.shared["n"] == 1
            self.shared["v"] = values + 1
            self.shared["n"] = self.shared["n"] + 1
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    array = np.array([1.0, 2.0])
    caller = {"v": array, "n": 1}
    component = SharedWriter(eta=20)
    with standalone(component, rng=np.random.default_rng(0), shared=caller) as yielded:
        assert yielded is component
        array[0] = 99.0
        caller["n"] = 50
        component.mutate_batch(
            np.zeros((2, 2)), _mutation_range(), rng=np.random.default_rng(1)
        )
        assert component.shared["v"].tolist() == [2.0, 3.0]
        assert component.shared["n"] == 2
        array[0] = 1.0
        caller["n"] = 1

    assert caller["n"] == 1
    assert caller["v"] is array
    np.testing.assert_array_equal(array, [1.0, 2.0])
    assert array.flags.writeable is True
    with pytest.raises(ConfigurationError) as unbound:
        component.shared
    assert unbound.value.code == "component_unbound"
