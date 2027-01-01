"""Class attributes that state what a method of a component does."""

from __future__ import annotations

import abc
import functools
import pickle
from dataclasses import dataclass, field
from typing import Any

import pytest
from joblib.externals import cloudpickle

from saealib.component import Component
from saealib.component._declared import Declared
from saealib.exceptions import ConfigurationError


class _Rule(Component):
    unit = Declared(
        {"rows": "one row each", "pairs": "two rows each"},
        about=("build", "refine"),
        meaning="what it builds",
    )
    strict = Declared(
        {True: "refuses gaps", False: "skips gaps"},
        about=("check",),
        meaning="how it treats gaps",
    )

    def build(self) -> Any:
        raise NotImplementedError

    def refine(self) -> Any:
        raise NotImplementedError

    def check(self) -> Any:
        raise NotImplementedError


class _Rows(_Rule):
    unit = "rows"

    def build(self) -> Any:
        return "rows"


class _Pairs(_Rule):
    unit = "pairs"

    def build(self) -> Any:
        return "pairs"


def _build(self) -> Any:
    return "own"


def _refused(define: Any, code: str = "missing_declaration") -> str:
    with pytest.raises(ConfigurationError) as refusal:
        define()
    assert refusal.value.code == code
    return str(refusal.value)


def test_the_message_names_every_missing_attribute_with_its_lines() -> None:
    message = _refused(
        lambda: type("Own", (_Rule,), {"check": _build, "build": _build})
    )
    assert message.splitlines() == [
        "Own defines build() but does not declare what it builds. "
        "Add one of these lines to the class:",
        "    unit = 'rows'  # one row each",
        "    unit = 'pairs'  # two rows each",
        "Own defines check() but does not declare how it treats gaps. "
        "Add one of these lines to the class:",
        "    strict = True  # refuses gaps",
        "    strict = False  # skips gaps",
    ]


class _Mixture(Component):
    holds = Declared(
        {"rows": "rows of numbers", "names": "names"},
        about=("mix",),
        meaning="what it holds",
        several=True,
    )

    def mix(self) -> Any:
        raise NotImplementedError


def test_the_message_for_several_values_shows_tuples() -> None:
    message = _refused(lambda: type("Own", (_Mixture,), {"mix": _build}))
    assert message.splitlines() == [
        "Own defines mix() but does not declare what it holds. Add one of these "
        "lines to the class, or several values in one tuple like ('rows', 'names'):",
        "    holds = ('rows',)  # rows of numbers",
        "    holds = ('names',)  # names",
        "    holds = ()  # none of these",
    ]


@pytest.mark.parametrize("value", [(), ("rows",), ("names", "rows")])
def test_any_number_of_known_values_is_accepted(value: Any) -> None:
    own: Any = type("Own", (_Mixture,), {"mix": _build, "holds": value})
    assert own().holds == value


@pytest.mark.parametrize("value", ["columns", ["rows"], ("rows", "columns"), None])
def test_anything_but_a_tuple_of_known_values_is_refused(value: Any) -> None:
    message = _refused(
        lambda: type("Own", (_Mixture,), {"mix": _build, "holds": value}),
        "unknown_declared_value",
    )
    assert message == f"Own.holds is {value!r}; use a tuple of 'rows', 'names'"


def test_a_single_value_without_a_tuple_is_shown_as_one() -> None:
    message = _refused(
        lambda: type("Own", (_Mixture,), {"mix": _build, "holds": "rows"}),
        "unknown_declared_value",
    )
    assert "Own.holds is 'rows', which is written holds = ('rows',)" in message


class _Source(Component):
    gives = Declared(
        {"rows": "rows of numbers", "names": "names"},
        about=("give",),
        meaning="what it gives",
        by_quantity=True,
        derived=True,
    )

    def give(self) -> Any:
        return "default"


def test_a_derived_value_is_asked_for_only_with_the_method_replaced() -> None:
    class Kept(_Source):
        pass

    assert Kept().gives is None
    message = _refused(lambda: type("Own", (Kept,), {"give": _build}))
    assert message.splitlines() == [
        "Own defines give() but does not declare what it gives. Add one of these "
        "lines to the class, or a mapping from quantity names like "
        "{'objective': 'rows'}:",
        "    gives = 'rows'  # rows of numbers",
        "    gives = 'names'  # names",
    ]


@pytest.mark.parametrize("value", ["rows", {"a": "rows", "b": "names"}])
def test_one_value_or_one_per_quantity_is_accepted(value: Any) -> None:
    own: Any = type("Own", (_Source,), {"give": _build, "gives": value})
    assert own().gives == value


@pytest.mark.parametrize(
    "value", ["columns", {}, {"a": "columns"}, {1: "rows"}, {"": "rows"}, None]
)
def test_an_unknown_value_or_quantity_name_is_refused(value: Any) -> None:
    message = _refused(
        lambda: type("Own", (_Source,), {"give": _build, "gives": value}),
        "unknown_declared_value",
    )
    assert message == (
        f"Own.gives is {value!r}; use one of 'rows', 'names', or a mapping from "
        "quantity names to them"
    )


def test_a_value_is_inherited_only_with_the_methods_it_is_about() -> None:
    class Tuned(_Rows):
        def helper(self) -> None: ...

    assert Tuned.unit == "rows"
    for name in ("build", "refine"):
        assert f"Own defines {name}()" in _refused(
            functools.partial(type, "Own", (Tuned,), {name: _build})
        )


def test_a_build_that_only_calls_super_states_the_value() -> None:
    def define() -> None:
        class Own(_Rows):
            def build(self) -> Any:
                return super().build()

    assert "Own defines build()" in _refused(define)


def test_a_decorated_method_counts_as_defined() -> None:
    def logged(method: Any) -> Any:
        @functools.wraps(method)
        def call(self) -> Any:
            return method(self)

        return call

    assert "Own defines build()" in _refused(
        lambda: type("Own", (_Rows,), {"build": logged(_build)})
    )


def test_equal_values_of_another_type_are_unknown() -> None:
    message = _refused(
        lambda: type("Own", (_Rule,), {"check": _build, "strict": 1}),
        "unknown_declared_value",
    )
    assert message == "Own.strict is 1; use one of True, False"


@pytest.mark.parametrize("wrap", (lambda f: f, staticmethod, classmethod))
def test_a_method_is_no_value(wrap: Any) -> None:
    _refused(
        lambda: type("Own", (_Rows,), {"unit": wrap(lambda self: "rows")}),
        "unknown_declared_value",
    )


def test_a_mixin_states_the_value_when_it_comes_before_the_method() -> None:
    class Paired:
        unit = "pairs"

    class First(Paired, _Rows):
        pass

    class Last(_Rows, Paired):
        pass

    assert (First.unit, Last.unit) == ("pairs", "rows")


def test_a_method_of_a_mixin_does_not_take_the_value_of_the_base() -> None:
    class Building:
        def build(self) -> Any:
            return "mixin"

    assert "Own takes build() from Building but does not" in _refused(
        lambda: type("Own", (Building, _Rows), {})
    )

    class Stated(Building, _Rows):
        unit = "pairs"

    assert Stated().unit == "pairs"


def test_the_first_base_gives_both_the_method_and_the_value() -> None:
    class Both(_Pairs, _Rows):
        pass

    assert (Both().build(), Both().unit) == ("pairs", "pairs")


def test_a_value_beside_the_method_of_another_base_is_refused() -> None:
    class Refined(_Rule):
        unit = "pairs"

        def refine(self) -> Any:
            return "refined"

    class Tuned(Refined):
        pass

    for first in (Refined, Tuned):
        message = _refused(functools.partial(type, "Own", (first, _Rows), {}))
        assert message.startswith(
            "Own takes build() from _Rows and unit from Refined, so it does not "
            "declare what it builds. Add one of these lines to the class:\n"
        )

    class Stated(Refined, _Rows):
        unit = "rows"

    class Child(Stated):
        pass

    assert Stated.unit == Child.unit == "rows"


def test_a_base_without_a_method_only_holds_the_value() -> None:
    class Holder(_Rule):
        unit = "pairs"

    class Held(Holder, _Rows):
        pass

    assert Held().unit == "pairs"


def test_a_value_held_by_the_instance_is_checked_when_it_is_read() -> None:
    held = _Rows()
    held.unit = "bad"
    message = _refused(lambda: _Rule.unit.read(held), "unknown_declared_value")
    assert message == "_Rows.unit is 'bad'; use one of 'rows', 'pairs'"


def test_an_abstract_class_leaves_the_value_to_its_first_concrete_subclass() -> None:
    class Abstract(_Rule):
        def build(self) -> Any:
            return self.source()

        @abc.abstractmethod
        def source(self) -> Any: ...

    assert "Own takes build() from Abstract but does not" in _refused(
        lambda: type("Own", (Abstract,), {"source": _build})
    )

    class Concrete(Abstract):
        unit = "pairs"

        def source(self) -> Any:
            return "pairs"

    assert Concrete().unit == "pairs"


def test_an_abstract_class_cannot_state_an_unknown_value() -> None:
    _refused(
        lambda: type(
            "Own", (_Rule,), {"unit": "row", "source": abc.abstractmethod(_build)}
        ),
        "unknown_declared_value",
    )


def test_a_dataclass_states_the_value_as_an_attribute_or_a_field() -> None:
    @dataclass
    class Plain(_Rule):
        size: int = 3
        unit = "rows"

        def build(self) -> Any: ...

    @dataclass
    class Field(_Rule):
        unit: str = field(default="rows")

        def build(self) -> Any: ...

    @dataclass(slots=True)
    class Slots(_Rule):
        unit: str = "rows"

        def build(self) -> Any: ...

    assert [cls().unit for cls in (Plain, Field, Slots)] == ["rows"] * 3
    assert Field("pairs").unit == Slots("pairs").unit == "pairs"


def test_an_annotation_alone_states_nothing() -> None:
    def define() -> None:
        @dataclass
        class Own(_Rule):
            unit: str

            def build(self) -> Any: ...

    assert "Own defines build()" in _refused(define)


def test_reading_a_value_that_no_class_states_names_the_lines() -> None:
    message = _refused(lambda: _Rule().unit)
    assert message.startswith("_Rule does not declare what it builds.")
    assert "    unit = 'rows'  # one row each" in message


def test_instances_and_classes_survive_pickling() -> None:
    held = _Rows()
    held.unit = "pairs"
    assert pickle.loads(pickle.dumps(held)).unit == "pairs"
    assert pickle.loads(pickle.dumps(_Rows())).unit == "rows"

    class Local(_Rule):
        unit = "pairs"

        def build(self) -> Any:
            return "local"

    copied = cloudpickle.loads(cloudpickle.dumps(Local()))
    assert (copied.unit, copied.build()) == ("pairs", "local")
