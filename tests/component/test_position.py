"""Positions of components in a component tree."""

from __future__ import annotations

import copy
import pickle
from typing import Any, cast

import pytest

from saealib.core import (
    Attribute,
    Index,
    Key,
    Position,
)
from saealib.exceptions import ValidationError


def test_the_root_position_is_empty_and_has_no_parent() -> None:
    root = Position.root()

    assert str(root) == ""
    assert root.parts == ()
    assert root.parent is None
    assert len(root) == 0


def test_attributes_render_with_dots_and_container_items_with_brackets() -> None:
    position = (
        Position()
        .child_attribute("surrogate_manager")
        .child_attribute("surrogates")
        .child_index(0)
        .child_key("ridge")
    )

    assert str(position) == 'surrogate_manager.surrogates[0]["ridge"]'
    assert position.parts == (
        Attribute(name="surrogate_manager"),
        Attribute(name="surrogates"),
        Index(value=0),
        Key(value="ridge"),
    )


def test_container_items_render_each_segment_kind_differently() -> None:
    parent = Position().child_attribute("items")

    assert str(parent.child_index(1)) == "items[1]"
    assert str(parent.child_key(1)) == "items[int:1]"
    assert str(parent.child_key(-1)) == "items[int:-1]"
    assert str(parent.child_key("1")) == 'items["1"]'
    assert str(parent.child_index(0).child_key(-2)) == "items[0][int:-2]"


@pytest.mark.parametrize(
    "position",
    [
        Position.root(),
        Position().child_attribute("algorithm"),
        Position().child_attribute("strategy").child_attribute("algorithm"),
        Position().child_attribute("surrogates").child_index(0),
        Position().child_attribute("surrogates").child_key("ridge"),
        Position().child_attribute("surrogates").child_key("key with spaces"),
        Position().child_attribute("surrogates").child_key('quote " and \\'),
        Position().child_attribute("surrogates").child_key(1),
        Position().child_attribute("surrogates").child_key(-1),
        Position().child_attribute("surrogates").child_index(0).child_key(-2),
        Position().child_attribute("items").child_index(0).child_key(2),
        Position().child_attribute("items").child_index(0).child_key("2"),
        Position().child_index(0).child_attribute("mutation"),
        Position().child_key(7),
    ],
)
def test_a_position_round_trips_through_its_text(position: Position) -> None:
    assert Position.parse(str(position)) == position


def test_a_string_key_with_escapes_and_surrogates_round_trips() -> None:
    key = 'quote " backslash \\ pair \ud83d\ude00 single \U0001f600'
    position = Position().child_key(key)

    text = str(position)

    assert text == (
        '["quote \\" backslash \\\\ pair \\ud83d\\ude00 single \U0001f600"]'
    )
    assert Position.parse(text) == position


def test_a_string_key_escapes_a_lone_surrogate_apart_from_its_pair() -> None:
    surrogate_pair = Position().child_key("\ud83d\ude00")
    single_code_point = Position().child_key("\U0001f600")

    assert str(surrogate_pair) == '["\\ud83d\\ude00"]'
    assert str(single_code_point) == '["\U0001f600"]'
    assert Position.parse(str(surrogate_pair)) == surrogate_pair
    assert Position.parse(str(single_code_point)) == single_code_point


def test_a_long_integer_renders_and_parses_without_a_digit_limit() -> None:
    huge = 10**4300

    index = Position().child_index(huge)
    integer_key = Position().child_key(huge)
    negative_key = Position().child_key(-huge)

    assert str(index) == "[" + "1" + "0" * 4300 + "]"
    assert str(integer_key) == "[int:1" + "0" * 4300 + "]"
    assert str(negative_key) == "[int:-1" + "0" * 4300 + "]"
    assert Position.parse(str(index)) == index
    assert Position.parse(str(integer_key)) == integer_key
    assert Position.parse(str(negative_key)) == negative_key


def test_an_unicode_attribute_name_round_trips() -> None:
    position = Position.parse("交叉[0]")

    assert position.parts == (Attribute(name="交叉"), Index(value=0))
    assert str(position) == "交叉[0]"
    assert Position.parse(str(position)) == position


def test_parsing_a_position_keeps_segment_kinds() -> None:
    position = Position.parse('a[0]["0"][int:1][int:-1]')

    assert position.parts == (
        Attribute(name="a"),
        Index(value=0),
        Key(value="0"),
        Key(value=1),
        Key(value=-1),
    )


def test_a_string_key_accepts_json_escapes() -> None:
    parent = Position().child_attribute("a")

    assert Position.parse('a["\\/"]') == parent.child_key("/")
    assert Position.parse('a["line\\nbreak"]') == parent.child_key("line\nbreak")
    assert Position.parse('a["\\u0041"]') == parent.child_key("A")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (".a", "cannot start with"),
        ("a.", "Expected an attribute name"),
        ("a..b", "Expected an attribute name"),
        ("a b", "Expected an attribute name"),
        ("a[", "Expected a container index"),
        ("a[]", "Expected a container index"),
        ("a[-1]", "must not be negative"),
        ("a[0", "not closed by ']'"),
        ('a["k"', "not closed by ']'"),
        ('a["k" 0]', "not closed by ']'"),
        ('a["k"]x', "Expected '.' or '\\['"),
        ("a[int:]", "Expected a container index"),
        ("a[int: 1]", "Expected a container index"),
        ("a[int:1x]", "not closed by ']'"),
        ('a["\\q"]', "not supported"),
        ('a["\\u12"]', "four hexadecimal"),
        ('a["unterminated', "not closed"),
        ('a["line\nbreak"]', "control character"),
        ('a["nul\x00"]', "control character"),
        ('a["tab\there"]', "control character"),
    ],
)
def test_parsing_rejects_malformed_positions(text: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        Position.parse(text)


def test_parsing_requires_a_string() -> None:
    with pytest.raises(ValidationError, match="parsed from a string"):
        Position.parse(cast(Any, 0))


def test_container_indices_and_dictionary_keys_never_collide() -> None:
    index = Position().child_index(1)
    integer_key = Position().child_key(1)
    string_key = Position().child_key("1")

    assert index != integer_key
    assert integer_key != string_key
    assert index != string_key
    assert len({index, integer_key, string_key}) == 3


def test_canonical_order_uses_segment_kind_then_natural_value_order() -> None:
    parent = Position().child_attribute("a")
    expected = [
        parent,
        parent.child_attribute("b"),
        parent.child_index(0),
        parent.child_index(2),
        parent.child_index(10),
        parent.child_key(-1),
        parent.child_key(2),
        parent.child_key(10),
        parent.child_key("1"),
        parent.child_key("10"),
        Position().child_attribute("b"),
    ]
    forward = dict.fromkeys(expected)
    backward = dict.fromkeys(reversed(expected))

    assert sorted(forward) == expected
    assert sorted(backward) == expected


def test_an_integer_key_sorts_before_a_string_key() -> None:
    integer_key = Position.parse("a").child_key(2)
    string_key = Position.parse("a").child_key("1")

    assert integer_key < string_key


def test_a_position_is_an_ancestor_of_every_position_that_extends_it() -> None:
    root = Position.root()
    child = root.child_attribute("strategy")
    grandchild = child.child_index(0)

    assert root.is_ancestor_of(child)
    assert root.is_ancestor_of(grandchild)
    assert child.is_ancestor_of(grandchild)
    assert not child.is_ancestor_of(child)
    assert not grandchild.is_ancestor_of(child)
    assert not child.child_index(0).is_ancestor_of(child.child_index(1))


def test_a_position_is_hashable_and_immutable() -> None:
    position = Position().child_attribute("algorithm")
    mapping = {position: "algorithm"}

    assert hash(position) == hash(Position.parse("algorithm"))
    with pytest.raises(AttributeError):
        setattr(position, "count", 1)
    with pytest.raises(AttributeError):
        delattr(position, "_segments")
    with pytest.raises(AttributeError):
        delattr(position, "count")

    position.__init__(Attribute(name="other"))

    assert position.parts == (Attribute(name="algorithm"),)
    assert hash(position) == hash(Position.parse("algorithm"))
    assert mapping[Position.parse("algorithm")] == "algorithm"


def test_reinitializing_a_segment_keeps_a_position_unchanged() -> None:
    attribute = Attribute(name="algorithm")
    index = Index(value=1)
    key = Key(value=1)
    position = Position(attribute, index, key)
    mapping = {position: "stored"}

    with pytest.raises(AttributeError):
        setattr(attribute, "name", "other")
    with pytest.raises(AttributeError):
        delattr(attribute, "name")
    with pytest.raises(AttributeError):
        setattr(index, "value", 0)
    with pytest.raises(AttributeError):
        delattr(index, "value")
    with pytest.raises(AttributeError):
        setattr(key, "value", "other")
    with pytest.raises(AttributeError):
        delattr(key, "value")

    attribute.__init__(name="other")
    index.__init__(value=2)
    key.__init__(value="2")

    parts = position.parts
    cast(Attribute, parts[0]).__init__(name="other")
    cast(Index, parts[1]).__init__(value=3)
    cast(Key, parts[2]).__init__(value=-1)

    assert position.parts == (
        Attribute(name="algorithm"),
        Index(value=1),
        Key(value=1),
    )
    assert str(position) == "algorithm[1][int:1]"
    assert hash(position) == hash(Position.parse("algorithm[1][int:1]"))
    assert mapping[position] == "stored"
    assert mapping[Position.parse("algorithm[1][int:1]")] == "stored"


def test_copy_and_pickle_rebuild_a_position() -> None:
    position = Position.parse('items[0][int:-1]["ridge"]')

    for rebuilt in (
        copy.copy(position),
        copy.deepcopy(position),
        pickle.loads(pickle.dumps(position)),
    ):
        assert type(rebuilt) is Position
        assert rebuilt == position
        assert rebuilt.parts == position.parts


def test_positions_reject_untyped_or_derived_segments() -> None:
    class DerivedAttribute(Attribute):
        pass

    class DerivedIndex(Index):
        pass

    class WideInt(int):
        def __format__(self, format_spec: str) -> str:
            return "wide"

    with pytest.raises(ValidationError, match="Attribute, Index, or Key"):
        Position(cast(Any, "algorithm"))
    with pytest.raises(ValidationError, match="Attribute, Index, or Key"):
        Position(DerivedAttribute(name="algorithm"))
    with pytest.raises(ValidationError, match="Attribute, Index, or Key"):
        Position(DerivedIndex(value=0))
    with pytest.raises(ValidationError, match="must be an integer"):
        Index(value=WideInt(1))
    with pytest.raises(ValidationError, match="string or an integer"):
        Key(value=WideInt(1))


def test_an_attribute_requires_a_plain_identifier_string() -> None:
    class DerivedStr(str):
        pass

    with pytest.raises(ValidationError, match="Python identifier"):
        Attribute(name="not an identifier")
    with pytest.raises(ValidationError, match="Python identifier"):
        Attribute(name=DerivedStr("algorithm"))
    with pytest.raises(ValidationError, match="must be an integer"):
        Index(value=cast(Any, "0"))
    with pytest.raises(ValidationError, match="must be an integer"):
        Index(value=True)
    with pytest.raises(ValidationError, match="must not be negative"):
        Index(value=-1)
    with pytest.raises(ValidationError, match="string or an integer"):
        Key(value=cast(Any, 1.5))
    with pytest.raises(ValidationError, match="string or an integer"):
        Key(value=True)
    with pytest.raises(ValidationError, match="string or an integer"):
        Key(value=DerivedStr("ridge"))
