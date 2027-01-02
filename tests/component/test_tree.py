"""The component tree inferred from the instance attributes of components."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from saealib.component import Component
from saealib.core import (
    ComponentTree,
    Position,
    build_tree,
)
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError


class Leaf(Component):
    def __init__(self, label: str = "leaf") -> None:
        self.label = label


class Branch(Component):
    def __init__(self) -> None:
        self.child = Leaf("child")


def _positions(tree: ComponentTree) -> list[str]:
    return [str(position) for position in tree]


def _messages(diagnostics: tuple[Diagnostic, ...]) -> list[str]:
    return [diagnostic.message for diagnostic in diagnostics]


def test_a_component_in_an_instance_attribute_is_a_child() -> None:
    root = Branch()

    tree = build_tree(root)

    child = Position().child_attribute("child")
    assert _positions(tree) == ["", "child"]
    assert tree.root is root
    assert tree[child] is root.child
    assert tree.position_of(root) == Position.root()
    assert tree.position_of(root.child) == child
    assert tree.parent_of(child) == Position.root()
    assert tree.parent_of(Position.root()) is None
    assert tree.children_of(Position.root()) == (child,)
    assert tree.children_of(child) == ()
    assert len(tree) == 2
    assert child in tree


def test_a_child_inside_a_container_is_owned_by_the_component() -> None:
    class Nested(Component):
        def __init__(self) -> None:
            self.held = [{"x": Leaf()}]
            self.table = {"named": Leaf(), 3: Leaf()}

    tree = build_tree(Nested())

    assert _positions(tree) == [
        "",
        'held[0]["x"]',
        "table[int:3]",
        'table["named"]',
    ]
    held = Position.parse('held[0]["x"]')
    assert tree.parent_of(held) == Position.root()
    assert tree.children_of(Position.root()) == (
        held,
        Position.parse("table[int:3]"),
        Position.parse('table["named"]'),
    )
    assert tree.children_of(held) == ()
    for position in tree:
        owner = tree.parent_of(position)
        if owner is not None:
            assert position in tree.children_of(owner)
    assert [row["parent"] for row in tree.describe()] == [None, "", "", ""]


def test_components_nested_in_lists_tuples_and_dicts_get_position_segments() -> None:
    class Nested(Component):
        def __init__(self) -> None:
            self.items = (Leaf(), [Leaf(), (Leaf(),)])
            self.table = {"named": Leaf(), 3: Leaf()}

    tree = build_tree(Nested())

    assert _positions(tree) == [
        "",
        "items[0]",
        "items[1][0]",
        "items[1][1][0]",
        "table[int:3]",
        'table["named"]',
    ]
    assert tree.parent_of(Position.parse('table["named"]')) == Position.root()


def test_a_container_may_mix_components_with_plain_values() -> None:
    class Mixed(Component):
        def __init__(self) -> None:
            self.items = [Leaf(), 3, "text", None, {"key": Leaf()}, (2.5, {1, 2})]

    tree = build_tree(Mixed())

    assert _positions(tree) == ["", "items[0]", 'items[4]["key"]']
    assert tree.diagnostics == ()


class Lists(list[Any]):
    pass


class Mappings(dict[str, Any]):
    pass


class Tuples(tuple[Any, ...]):
    pass


@pytest.mark.parametrize(
    "hold",
    [
        pytest.param(lambda child: {child}, id="set"),
        pytest.param(lambda child: frozenset({child}), id="frozenset"),
        pytest.param(lambda child: collections.deque([child]), id="deque"),
        pytest.param(lambda child: np.array([child], dtype=object), id="object-array"),
        pytest.param(lambda child: Lists([child]), id="list-subclass"),
        pytest.param(lambda child: Tuples((child,)), id="tuple-subclass"),
        pytest.param(lambda child: Mappings(key=child), id="dict-subclass"),
    ],
)
def test_a_component_in_a_container_the_tree_cannot_place_is_an_error(
    hold: Any,
) -> None:
    class Holder(Component):
        def __init__(self) -> None:
            self.held = hold(Leaf())

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    assert info.value.code == "unsupported_container"
    (diagnostic,) = info.value.diagnostics
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position().child_attribute("held")


def test_a_plain_container_without_components_is_ignored() -> None:
    class Plain(Component):
        def __init__(self) -> None:
            self.values = {1, 2, 3}
            self.array = np.zeros(3)
            self.queue = collections.deque([1, 2])
            self.derived = Lists([1, 2])

    tree = build_tree(Plain())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()


@pytest.mark.parametrize(
    "key",
    [pytest.param((1, 2), id="tuple"), pytest.param(True, id="bool")],
)
def test_a_dictionary_key_that_cannot_be_a_position_is_an_error(key: Any) -> None:
    class Holder(Component):
        def __init__(self) -> None:
            self.table = {key: Leaf()}

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    assert info.value.code == "unsupported_container"
    (diagnostic,) = info.value.diagnostics
    assert diagnostic.path == Position().child_attribute("table")
    assert type(key).__name__ in diagnostic.message


def test_a_key_that_cannot_be_a_position_is_ignored_without_a_component() -> None:
    class Plain(Component):
        def __init__(self) -> None:
            self.table = {(1, 2): "value"}

    tree = build_tree(Plain())

    assert _positions(tree) == [""]


def test_unsupported_keys_of_one_dictionary_share_one_diagnostic() -> None:
    class Forward(Component):
        def __init__(self) -> None:
            self.table = {(1, 2): Leaf(), True: Leaf()}

    class Backward(Component):
        def __init__(self) -> None:
            self.table = {True: Leaf(), (1, 2): Leaf()}

    messages: list[list[str]] = []
    for component in (Forward(), Backward()):
        with pytest.raises(ConfigurationError) as info:
            build_tree(component)
        (diagnostic,) = info.value.diagnostics
        messages.append([str(diagnostic)])
        assert diagnostic.path == Position().child_attribute("table")
    assert messages[0] == messages[1]
    assert "bool, tuple" in messages[0][0]


def test_the_same_instance_at_two_positions_reports_both_positions() -> None:
    class Duplicated(Component):
        def __init__(self) -> None:
            shared = Leaf()
            self.first = shared
            self.table = {"a": shared, 1: [shared]}

    with pytest.raises(ConfigurationError) as info:
        build_tree(Duplicated())

    codes = [diagnostic.code for diagnostic in info.value.diagnostics]
    assert codes == ["duplicate_component_placement"] * 2
    assert info.value.code == "duplicate_component_placement"
    placements = [
        (str(diagnostic.path), [str(position) for position in diagnostic.related])
        for diagnostic in info.value.diagnostics
    ]
    assert placements == [
        ("table[int:1][0]", ["first"]),
        ('table["a"]', ["first"]),
    ]


def test_a_shared_container_outside_the_path_reports_a_duplicate_placement() -> None:
    class Shared(Component):
        def __init__(self) -> None:
            shared = [Leaf()]
            self.first = shared
            self.second = shared

    with pytest.raises(ConfigurationError) as info:
        build_tree(Shared())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "duplicate_component_placement"
    assert str(diagnostic.path) == "second[0]"
    assert diagnostic.related == (Position.parse("first[0]"),)


def test_a_component_that_contains_itself_reports_the_cycle() -> None:
    class SelfContaining(Component):
        def __init__(self) -> None:
            self.child: Any = None

    root = SelfContaining()
    root.child = [root]

    with pytest.raises(ConfigurationError) as info:
        build_tree(root)

    assert info.value.code == "component_cycle"
    (diagnostic,) = info.value.diagnostics
    assert str(diagnostic.path) == "child[0]"
    assert diagnostic.related == (Position.root(),)


def test_a_container_cycle_without_a_component_is_ignored() -> None:
    class Cyclic(Component):
        def __init__(self) -> None:
            items: list[Any] = []
            items.append(items)
            self.items = items
            self.after = Leaf()

    tree = build_tree(Cyclic())

    assert _positions(tree) == ["", "after"]
    assert tree.diagnostics == ()


def test_a_container_cycle_with_a_component_is_reported_and_the_walk_continues() -> (
    None
):
    class Cyclic(Component):
        def __init__(self) -> None:
            items: list[Any] = []
            items.append(items)
            items.append(Leaf())
            self.items = items
            self.after = Leaf()

    with pytest.raises(ConfigurationError) as info:
        build_tree(Cyclic())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert str(diagnostic.path) == "items[0]"
    assert "contains itself" in diagnostic.message


def test_a_dictionary_cycle_with_a_component_is_reported() -> None:
    class Cyclic(Component):
        def __init__(self) -> None:
            table: dict[str, Any] = {}
            table["self"] = table
            table["leaf"] = Leaf()
            self.table = table

    with pytest.raises(ConfigurationError) as info:
        build_tree(Cyclic())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert str(diagnostic.path) == 'table["self"]'


def test_a_mixin_that_redeclares_the_base_reserved_descriptor_is_rejected() -> None:
    class Mixin:
        rng = Component.rng

    class Combined(Mixin, Component):
        pass

    class Outer(Component):
        def __init__(self) -> None:
            self.reserved = Combined()

    with pytest.raises(ConfigurationError) as info:
        build_tree(Outer())

    assert info.value.code == "reserved_attribute"
    (diagnostic,) = info.value.diagnostics
    assert diagnostic.path == Position().child_attribute("reserved")
    assert "Mixin" in diagnostic.message
    assert "'rng'" in diagnostic.message


def test_a_reserved_name_added_to_a_class_after_creation_is_rejected() -> None:
    class Changed(Component):
        pass

    type.__setattr__(Changed, "problem", 1)

    with pytest.raises(ConfigurationError) as info:
        build_tree(Changed())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "reserved_attribute"
    assert "Changed declares the reserved attribute 'problem'" in diagnostic.message


def test_a_mixin_that_gains_a_reserved_name_after_creation_is_rejected() -> None:
    class Mixin:
        pass

    class Combined(Mixin, Component):
        pass

    type.__setattr__(Mixin, "rng", 1)

    with pytest.raises(ConfigurationError) as info:
        build_tree(Combined())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "reserved_attribute"
    assert "'rng'" in diagnostic.message
    assert "from Mixin" in diagnostic.message


def test_an_annotation_for_a_reserved_name_in_a_dataclass_mixin_is_rejected() -> None:
    @dataclasses.dataclass
    class Mixin:
        rng: Any

    class Combined(Mixin, Component):
        def __init__(self) -> None:
            pass

    with pytest.raises(ConfigurationError) as info:
        build_tree(Combined())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "reserved_attribute"
    assert "'rng'" in diagnostic.message


@pytest.mark.parametrize(
    "slots",
    [
        pytest.param(("child",), id="tuple"),
        pytest.param(["child"], id="list"),
        pytest.param({"child": "documentation"}, id="dict"),
    ],
)
def test_a_slots_class_reports_that_its_slot_attributes_are_not_read(
    slots: Any,
) -> None:
    class Slotted(Component):
        __slots__ = slots

        def __init__(self) -> None:
            self.child = Leaf()

    tree = build_tree(Slotted())

    assert _positions(tree) == [""]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert warning.severity is Severity.WARNING
    assert warning.path == Position.root()
    assert "__slots__" in warning.message
    assert "child" in warning.message


def test_a_component_that_hides_its_instance_dictionary_is_reported() -> None:
    calls: list[str] = []

    class Hidden(Component):
        @property
        def __dict__(self) -> Any:
            calls.append("__dict__")
            raise AttributeError("the instance dictionary is hidden")

    tree = build_tree(Hidden())

    assert _positions(tree) == [""]
    assert any(
        "defines its own __dict__ descriptor" in message
        for message in _messages(tree.diagnostics)
    )
    assert calls == []


def test_a_component_with_its_own_getattribute_is_reported_and_not_read() -> None:
    calls: list[str] = []

    class Guarded(Component):
        def __getattribute__(self, name: str) -> Any:
            calls.append(name)
            raise AssertionError("the attribute lookup ran")

    component = Guarded()

    tree = build_tree(component)

    assert _positions(tree) == [""]
    assert any(
        "defines __getattribute__" in message for message in _messages(tree.diagnostics)
    )
    assert calls == []


def test_a_class_attribute_that_holds_a_component_is_reported() -> None:
    class Shared(Component):
        child = Leaf()

    tree = build_tree(Shared())

    assert _positions(tree) == [""]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert warning.path == Position.root()
    assert "Shared.child" in warning.message


def test_a_property_is_reported_without_being_executed() -> None:
    calls: list[str] = []

    class Proxied(Component):
        @property
        def child(self) -> Leaf:
            calls.append("child")
            raise AssertionError("the property must not run")

    tree = build_tree(Proxied())

    assert _positions(tree) == [""]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert "Proxied.child" in warning.message
    assert calls == []


def test_a_wrapper_holding_a_component_directly_is_reported() -> None:
    class Wrapper:
        def __init__(self, child: object) -> None:
            self.child = child

    class Wrapped(Component):
        def __init__(self) -> None:
            self.direct = Wrapper(Leaf())

    tree = build_tree(Wrapped())

    assert _positions(tree) == [""]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert warning.path == Position.parse("direct")
    assert "Wrapper" in warning.message


def test_a_component_with_a_delegating_getattribute_still_places_children() -> None:
    class Delegating(Component):
        def __getattribute__(self, name: str) -> Any:
            return object.__getattribute__(self, name)

        def __init__(self) -> None:
            self.child = Leaf()

    tree = build_tree(Delegating())

    assert _positions(tree) == ["", "child"]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert "defines __getattribute__" in warning.message


def test_a_custom_container_with_a_delegating_getattribute_reports_its_slot() -> None:
    class Stored(collections.abc.Sequence[Any]):
        __slots__ = ("parts",)

        def __init__(self, parts: object) -> None:
            self.parts = parts

        def __getattribute__(self, name: str) -> Any:
            return object.__getattribute__(self, name)

        def __getitem__(self, index: int | slice) -> Any:
            raise AssertionError("the index ran")

        def __len__(self) -> int:
            raise AssertionError("the length ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.held = Stored([Leaf()])

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert "Stored" in diagnostic.message


def test_a_builtin_container_subclass_reports_a_component_in_its_storage() -> None:
    class Stored(list[Any]):
        def __init__(self) -> None:
            super().__init__()
            self.data = [Leaf()]

        def __iter__(self) -> Any:
            return iter(self.data)

    class Holder(Component):
        def __init__(self) -> None:
            self.held = Stored()

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert "Stored" in diagnostic.message


def _array_with_object_dtype() -> Any:
    value = np.empty(1, dtype=object)
    value[0] = Leaf()
    return value


def _array_with_object_field() -> Any:
    value = np.zeros(1, dtype=[("part", object), ("n", float)])
    value["part"][0] = Leaf()
    return value


def _array_with_subarray_field() -> Any:
    value = np.zeros(1, dtype=[("part", object, (2,))])
    value["part"][0][1] = Leaf()
    return value


def _array_with_nested_field() -> Any:
    value = np.zeros(1, dtype=[("inner", [("x", object)])])
    value["inner"]["x"][0] = Leaf()
    return value


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(_array_with_object_dtype, id="object-dtype"),
        pytest.param(_array_with_object_field, id="object-field"),
        pytest.param(_array_with_subarray_field, id="object-subarray"),
        pytest.param(_array_with_nested_field, id="nested-object-field"),
    ],
)
def test_an_array_with_an_object_field_reports_its_component(build: Any) -> None:
    value = build()

    class Holder(Component):
        def __init__(self) -> None:
            self.held = value

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert diagnostic.path == Position().child_attribute("held")


def test_a_structured_array_without_a_component_is_ignored() -> None:
    class Plain(Component):
        def __init__(self) -> None:
            self.held = np.zeros(2, dtype=[("part", object), ("n", float)])
            self.other = np.zeros(1, dtype=[("part", object, (2,))])

    tree = build_tree(Plain())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()


def test_a_wrapper_with_a_values_method_is_still_a_wrapper() -> None:
    class Lookup:
        def __init__(self, child: object) -> None:
            self.child = child

        def values(self) -> list[object]:
            return [self.child]

    class Wrapped(Component):
        def __init__(self) -> None:
            self.held = Lookup(Leaf())

    tree = build_tree(Wrapped())

    assert _positions(tree) == [""]
    (warning,) = tree.diagnostics
    assert warning.code == "uninferable_attribute"
    assert "Lookup" in warning.message


def test_a_wrapper_with_a_custom_dict_descriptor_is_not_read() -> None:
    calls: list[str] = []

    class Wrapper:
        @property
        def __dict__(self) -> Any:
            calls.append("__dict__")
            raise AssertionError("the descriptor ran")

    class Wrapped(Component):
        def __init__(self) -> None:
            self.held = Wrapper()

    tree = build_tree(Wrapped())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()
    assert calls == []


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(lambda wrapper: wrapper(wrapper(Leaf())), id="nested-wrapper"),
        pytest.param(lambda wrapper: wrapper([Leaf()]), id="list-in-wrapper"),
    ],
)
def test_a_wrapper_is_not_entered(held: Any) -> None:
    class Wrapper:
        def __init__(self, child: object) -> None:
            self.child = child

    class Wrapped(Component):
        def __init__(self) -> None:
            self.held = held(Wrapper)

    tree = build_tree(Wrapped())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()


def test_a_custom_container_with_a_component_is_an_error() -> None:
    calls: list[str] = []

    class IterableStorage:
        def __init__(self, data: object) -> None:
            self.data = data

        def __iter__(self) -> Any:
            calls.append("__iter__")
            raise AssertionError("the iteration ran")

        def __len__(self) -> int:
            calls.append("__len__")
            raise AssertionError("the length ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.held = IterableStorage([Leaf()])

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert diagnostic.path == Position().child_attribute("held")
    assert "IterableStorage" in diagnostic.message
    assert calls == []


def test_a_custom_container_with_a_component_in_a_slot_is_an_error() -> None:
    calls: list[str] = []

    class SlotSequence(collections.abc.Sequence[Any]):
        __slots__ = ("stored",)

        def __init__(self, stored: object) -> None:
            self.stored = stored

        def __getitem__(self, index: int | slice) -> Any:
            calls.append("__getitem__")
            raise AssertionError("the index ran")

        def __len__(self) -> int:
            calls.append("__len__")
            raise AssertionError("the length ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.held = SlotSequence(Leaf())

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unsupported_container"
    assert "SlotSequence" in diagnostic.message
    assert calls == []


def test_a_custom_container_without_a_component_is_ignored() -> None:
    class Stored:
        def __init__(self) -> None:
            self.data = [1, 2]

        def __len__(self) -> int:
            return len(self.data)

    class Plain(Component):
        def __init__(self) -> None:
            self.held = Stored()

    tree = build_tree(Plain())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()


def test_a_custom_container_is_not_entered_through_a_wrapper_object() -> None:
    class Wrapper:
        def __init__(self, child: object) -> None:
            self.child = child

    class Stored:
        def __init__(self) -> None:
            self.data = Wrapper(Leaf())

        def __len__(self) -> int:
            return 1

    class Plain(Component):
        def __init__(self) -> None:
            self.held = Stored()

    tree = build_tree(Plain())

    assert _positions(tree) == [""]
    assert tree.diagnostics == ()


def test_a_subclass_that_overrides_a_write_hook_is_reported() -> None:
    class Setting(Component):
        def __setattr__(self, name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

    class Deleting(Component):
        def __delattr__(self, name: str) -> None:
            object.__delattr__(self, name)

    setting = build_tree(Setting())
    deleting = build_tree(Deleting())

    for tree, override in (
        (setting, "Setting.__setattr__"),
        (deleting, "Deleting.__delattr__"),
    ):
        (warning,) = tree.diagnostics
        assert warning.code == "uninferable_attribute"
        assert override in warning.message


def test_the_checks_of_one_component_report_in_a_fixed_order() -> None:
    class Crowded(Component):
        __slots__ = ("slot_value",)
        child = Leaf()

        def __setattr__(self, name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        @property
        def hidden(self) -> None:
            return None

    first = build_tree(Crowded())
    second = build_tree(Crowded())

    messages = _messages(first.diagnostics)
    assert messages == _messages(second.diagnostics)
    assert [message.split()[0] for message in messages] == [
        "Crowded.child",
        "Crowded.hidden",
        "Crowded.__setattr__",
        "__slots__",
    ]


def test_components_held_under_a_name_that_cannot_be_a_position_are_reported() -> None:
    class Unaddressable(Component):
        def __init__(self) -> None:
            setattr(self, "bad-name", 42)
            setattr(self, "bad-child", Leaf())
            self.good = Leaf()

    with pytest.raises(ConfigurationError) as info:
        build_tree(Unaddressable())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unaddressable_attribute"
    assert diagnostic.path == Position.root()
    assert "'bad-child'" in diagnostic.message
    assert "bad-name" not in diagnostic.message


def test_a_wrapper_under_a_name_that_cannot_be_a_position_is_reported() -> None:
    class Wrapper:
        def __init__(self, child: object) -> None:
            self.child = child

    class Unaddressable(Component):
        def __init__(self) -> None:
            setattr(self, "bad-wrap", Wrapper(Leaf()))

    with pytest.raises(ConfigurationError) as info:
        build_tree(Unaddressable())

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unaddressable_attribute"


def test_components_under_unaddressable_names_report_in_name_order() -> None:
    class Forward(Component):
        def __init__(self) -> None:
            setattr(self, "bad-z", Leaf())
            setattr(self, "bad-a", Leaf())

    class Backward(Component):
        def __init__(self) -> None:
            setattr(self, "bad-a", Leaf())
            setattr(self, "bad-z", Leaf())

    messages: list[list[str]] = []
    for component in (Forward(), Backward()):
        with pytest.raises(ConfigurationError) as info:
            build_tree(component)
        diagnostics = info.value.diagnostics
        assert [diagnostic.code for diagnostic in diagnostics] == [
            "unaddressable_attribute"
        ] * 2
        messages.append([str(diagnostic) for diagnostic in diagnostics])
    assert messages[0] == messages[1]
    assert "'bad-a'" in messages[0][0]
    assert "'bad-z'" in messages[0][1]


def test_a_plain_value_under_a_name_that_cannot_be_a_position_is_ignored() -> None:
    class Plain(Component):
        def __init__(self) -> None:
            setattr(self, "bad-name", 42)
            self.good = Leaf()

    tree = build_tree(Plain())

    assert _positions(tree) == ["", "good"]
    assert tree.diagnostics == ()


def test_the_canonical_order_does_not_depend_on_insertion_order() -> None:
    class Forward(Component):
        def __init__(self) -> None:
            self.zeta = Leaf()
            self.alpha = Leaf()
            self.table = {"b": Leaf(), 5: Leaf(), "a": Leaf()}

    class Backward(Component):
        def __init__(self) -> None:
            self.table = {"a": Leaf(), "b": Leaf(), 5: Leaf()}
            self.alpha = Leaf()
            self.zeta = Leaf()

    forward = build_tree(Forward())
    backward = build_tree(Backward())

    expected = ["", "alpha", "table[int:5]", 'table["a"]', 'table["b"]', "zeta"]
    assert _positions(forward) == expected
    assert _positions(backward) == expected
    assert [(row["position"], row["parent"]) for row in forward.describe()] == [
        (row["position"], row["parent"]) for row in backward.describe()
    ]


def test_a_component_without_hash_finds_its_position_by_identity() -> None:
    class Unhashable(Component):
        def __eq__(self, other: object) -> bool:
            return self is other

    class Holder(Component):
        def __init__(self) -> None:
            self.child = Unhashable()

    root = Holder()

    tree = build_tree(root)

    assert tree.position_of(root.child) == Position.parse("child")
    assert tree[Position.parse("child")] is root.child
    with pytest.raises(KeyError):
        tree.position_of(Unhashable())


def test_a_component_that_equals_everything_is_found_by_identity() -> None:
    class AlwaysEqual(Component):
        def __eq__(self, other: object) -> bool:
            return True

    class Holder(Component):
        def __init__(self) -> None:
            self.first = AlwaysEqual()
            self.second = AlwaysEqual()

    root = Holder()

    tree = build_tree(root)

    assert tree.position_of(root.first) == Position.parse("first")
    assert tree.position_of(root.second) == Position.parse("second")
    assert tree[Position.parse("first")] is root.first


def test_a_component_whose_comparison_fails_is_found_by_identity() -> None:
    class FailingCompare(Component):
        def __eq__(self, other: object) -> bool:
            raise AssertionError("the comparison ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.first = FailingCompare()
            self.second = FailingCompare()

    root = Holder()

    tree = build_tree(root)

    assert tree.position_of(root.first) == Position.parse("first")
    assert tree.position_of(root.second) == Position.parse("second")
    assert tree.children_of(Position.root()) == (
        Position.parse("first"),
        Position.parse("second"),
    )


def test_a_position_that_is_not_in_the_tree_is_refused() -> None:
    tree = build_tree(Branch())

    with pytest.raises(KeyError):
        tree.parent_of(Position.parse("missing"))
    with pytest.raises(KeyError):
        tree.children_of(Position.parse("missing"))


def test_the_described_rows_are_plain_and_survive_json() -> None:
    tree = build_tree(Branch())

    rows = tree.describe()

    assert rows == [
        {
            "position": "",
            "class": f"{Branch.__module__}.{Branch.__qualname__}",
            "parent": None,
        },
        {
            "position": "child",
            "class": f"{Leaf.__module__}.{Leaf.__qualname__}",
            "parent": "",
        },
    ]
    assert json.loads(json.dumps(rows)) == rows


def test_a_nested_component_class_is_described_with_its_qualified_name() -> None:
    class Outer(Component):
        class Inner(Component):
            pass

    class Holder(Component):
        def __init__(self) -> None:
            self.child = Outer.Inner()

    tree = build_tree(Holder())

    described = tree.describe()[1]["class"]
    assert described == f"{Outer.Inner.__module__}.{Outer.Inner.__qualname__}"
    assert described is not None and described.endswith("Outer.Inner")


def test_the_walk_calls_no_component_hook() -> None:
    calls: list[str] = []

    class Guarded(Component):
        @property
        def __class__(self) -> Any:
            calls.append("__class__")
            raise AssertionError("the __class__ property ran")

        def __init__(self) -> None:
            object.__setattr__(self, "child", Leaf())

        def __getattr__(self, name: str) -> Any:
            calls.append(f"__getattr__ {name}")
            raise AssertionError("the attribute fallback ran")

        def __repr__(self) -> str:
            calls.append("__repr__")
            raise AssertionError("the representation ran")

        @property
        def payload(self) -> Any:
            calls.append("payload")
            raise AssertionError("the property ran")

        def compute(self) -> None:
            calls.append("compute")
            raise AssertionError("the method ran")

    root = Guarded()

    tree = build_tree(root)

    assert _positions(tree) == ["", "child"]
    assert calls == []


def test_a_type_is_compared_by_identity_and_not_by_equality() -> None:
    calls: list[str] = []

    class ComparingMeta(type):
        def __eq__(cls, other: object) -> bool:
            calls.append("__eq__")
            raise AssertionError("the type comparison ran")

        def __hash__(cls) -> int:
            return type.__hash__(cls)

    class Weird(metaclass=ComparingMeta):
        pass

    class Holder(Component):
        def __init__(self) -> None:
            self.plain = Weird()
            self.child = Leaf()

    tree = build_tree(Holder())

    assert _positions(tree) == ["", "child"]
    assert calls == []


def test_a_type_that_equals_everything_is_not_taken_for_a_component() -> None:
    class AlwaysEqualMeta(type):
        def __eq__(cls, other: object) -> bool:
            return True

        def __hash__(cls) -> int:
            return type.__hash__(cls)

    class Weird(metaclass=AlwaysEqualMeta):
        pass

    class Holder(Component):
        def __init__(self) -> None:
            self.plain = Weird()
            self.child = Leaf()

    tree = build_tree(Holder())

    assert _positions(tree) == ["", "child"]


def test_a_string_subclass_attribute_name_is_not_looked_up_again() -> None:
    calls: list[str] = []

    class Name(str):
        def __hash__(self) -> int:
            calls.append("__hash__")
            return str.__hash__(self)

    class Holder(Component):
        def __init__(self) -> None:
            object.__setattr__(self, Name("child"), Leaf())

    component = Holder()
    calls.clear()

    with pytest.raises(ConfigurationError) as info:
        build_tree(component)

    (diagnostic,) = info.value.diagnostics
    assert diagnostic.code == "unaddressable_attribute"
    assert "Name" in diagnostic.message
    assert calls == []


def test_a_message_never_represents_a_component() -> None:
    calls: list[str] = []

    class Quiet(Component):
        def __repr__(self) -> str:
            calls.append("__repr__")
            raise AssertionError("the representation ran")

    class Duplicated(Component):
        def __init__(self) -> None:
            shared = Quiet()
            self.first = shared
            self.second = shared

    with pytest.raises(ConfigurationError) as info:
        build_tree(Duplicated())

    assert info.value.code == "duplicate_component_placement"
    assert calls == []


def test_an_array_subclass_is_read_through_the_base_type() -> None:
    calls: list[str] = []

    class GuardedArray(np.ndarray):
        @property
        def dtype(self) -> Any:
            calls.append("dtype")
            raise AssertionError("the dtype property ran")

        if TYPE_CHECKING:
            flat: Any
        else:

            @property
            def flat(self) -> Any:
                calls.append("flat")
                raise AssertionError("the flat property ran")

    class Holder(Component):
        def __init__(self) -> None:
            value = np.zeros(1, dtype=[("part", object)])
            value["part"][0] = Leaf()
            self.held = value.view(GuardedArray)

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    assert info.value.code == "unsupported_container"
    assert calls == []


def test_a_builtin_container_subclass_is_read_through_the_base_type() -> None:
    calls: list[str] = []

    class GuardedList(list[Any]):
        def __iter__(self) -> Any:
            calls.append("__iter__")
            raise AssertionError("the iteration ran")

        def __len__(self) -> int:
            calls.append("__len__")
            raise AssertionError("the length ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.held = GuardedList([Leaf()])

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    assert info.value.code == "unsupported_container"
    assert calls == []


def test_a_dictionary_key_is_never_represented() -> None:
    calls: list[str] = []

    class QuietKey:
        def __repr__(self) -> str:
            calls.append("__repr__")
            raise AssertionError("the representation ran")

    class Holder(Component):
        def __init__(self) -> None:
            self.table = {QuietKey(): Leaf()}

    with pytest.raises(ConfigurationError) as info:
        build_tree(Holder())

    assert info.value.code == "unsupported_container"
    assert "QuietKey" in info.value.diagnostics[0].message
    assert calls == []


def test_every_error_is_collected_and_the_first_code_names_the_error() -> None:
    class Mixin:
        rng = Component.rng

    class Reserved(Mixin, Component):
        pass

    class Broken(Component):
        def __init__(self) -> None:
            shared = Leaf()
            self.second = shared
            self.bag = {Leaf()}
            self.first = shared
            self.reserved = Reserved()
            setattr(self, "bad-child", Leaf())

    with pytest.raises(ConfigurationError) as info:
        build_tree(Broken())

    diagnostics = info.value.diagnostics
    assert [diagnostic.code for diagnostic in diagnostics] == [
        "unaddressable_attribute",
        "unsupported_container",
        "reserved_attribute",
        "duplicate_component_placement",
    ]
    assert info.value.code == "unaddressable_attribute"
    assert "4 errors" in str(info.value)
    assert diagnostics[3].related == (Position.parse("first"),)


def test_a_value_that_is_not_a_component_is_not_a_tree() -> None:
    with pytest.raises(ValidationError, match="built from a component"):
        build_tree(cast(Any, object()))


def test_the_tree_can_be_built_from_its_placements() -> None:
    root = Branch()
    child = Position.parse("child")

    tree = ComponentTree(
        root,
        [(Position.root(), None, root), (child, Position.root(), root.child)],
    )

    assert list(tree) == [Position.root(), child]
    assert tree.parent_of(child) == Position.root()
    assert tree.children_of(Position.root()) == (child,)


def test_the_tree_requires_each_owner_to_be_the_nearest_placed_ancestor() -> None:
    root, child, grandchild = Leaf(), Leaf(), Leaf()
    root_position = Position.root()
    child_position = Position.parse("child")
    grandchild_position = Position.parse("child.grandchild")

    tree = ComponentTree(
        root,
        [
            (root_position, None, root),
            (child_position, root_position, child),
            (grandchild_position, child_position, grandchild),
        ],
    )

    assert tree.parent_of(grandchild_position) == child_position
    assert tree.children_of(child_position) == (grandchild_position,)

    with pytest.raises(ValidationError, match="nearest placed ancestor"):
        ComponentTree(
            root,
            [
                (root_position, None, root),
                (child_position, root_position, child),
                (grandchild_position, root_position, grandchild),
            ],
        )


def test_the_tree_requires_one_attribute_and_container_items_below_the_owner() -> None:
    root = Leaf()
    root_position = Position.root()

    with pytest.raises(ValidationError, match="place an attribute below its owner"):
        ComponentTree(
            root,
            [
                (root_position, None, root),
                (Position.parse("[0]"), root_position, Leaf()),
            ],
        )
    with pytest.raises(ValidationError, match="through one attribute and container"):
        ComponentTree(
            root,
            [
                (root_position, None, root),
                (Position.parse("child"), root_position, Leaf()),
                (Position.parse("child.a.b"), Position.parse("child"), Leaf()),
            ],
        )


def test_the_tree_refuses_placements_that_do_not_form_one_tree() -> None:
    root = Leaf()
    child = Leaf()
    position = Position.parse("child")
    valid = [(Position.root(), None, root), (position, Position.root(), child)]

    with pytest.raises(ValidationError, match="root at the root position"):
        ComponentTree(child, valid)
    with pytest.raises(ValidationError, match="each position once"):
        ComponentTree(root, [*valid, valid[1]])
    with pytest.raises(ValidationError, match="each component once"):
        ComponentTree(root, [*valid, (Position.parse("other"), Position.root(), root)])
    with pytest.raises(ValidationError, match="owns it"):
        ComponentTree(root, [valid[0], (position, Position.parse("missing"), child)])
    with pytest.raises(ValidationError, match="owns it"):
        ComponentTree(root, [valid[0], (position, None, child)])
    with pytest.raises(ValidationError, match="nearest placed ancestor"):
        ComponentTree(
            root,
            [
                valid[0],
                (Position.parse("b"), Position.root(), child),
                (Position.parse("a"), Position.parse("b"), Leaf()),
            ],
        )
