"""Derivation of per-position random streams and the run's stream table."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from saealib.component import Position
from saealib.diagnostics import DIAGNOSTIC_CODES, DiagnosticCodeDescriptor
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.random_streams import (
    _DERIVATION_VERSION,
    _BranchStep,
    _derive_generator,
    _external_seed,
    _normalize_seed,
    _RandomStreams,
    _stream_key,
)

_DERIVATION_SCRIPT = """
import json

from saealib.component import Position
from saealib.execution.random_streams import _BranchStep, _RandomStreams, _stream_key

table = _RandomStreams(seed=2024)
island = Position().child_attribute("island")
positions = [
    Position().child_attribute("algorithm"),
    Position().child_key("kernel"),
    Position().child_key(1),
    Position().child_index(0).child_attribute("crossover"),
]
branch = (_BranchStep(parent=island, branch_id="north"),)
numbers = {((), island): 1}
print(
    json.dumps(
        {
            "draws": [
                [float(value) for value in table.stream(position).random(3)]
                for position in positions
            ],
            "branch_key": list(
                _stream_key(
                    branch,
                    positions[0],
                    lambda path, position: numbers.get((path, position), 0),
                )
            ),
        }
    )
)
"""


def _algorithm() -> Position:
    return Position().child_attribute("algorithm")


def _surrogate() -> Position:
    return Position().child_attribute("surrogate")


def _number_source(numbers):
    def number(branch, position):
        return numbers.get((branch, position), 0)

    return number


def _derivation_output(hash_seed: str) -> str:
    environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
    completed = subprocess.run(
        [sys.executable, "-c", _DERIVATION_SCRIPT],
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
        check=True,
    )
    return completed.stdout


def test_request_order_does_not_change_the_draws() -> None:
    positions = [
        _algorithm(),
        _surrogate().child_key("kernel"),
        Position().child_index(2),
    ]
    forwards = _RandomStreams(seed=17)
    backwards = _RandomStreams(seed=17)
    expected = {
        str(position): forwards.stream(position).random(4) for position in positions
    }
    observed = {
        str(position): backwards.stream(position).random(4)
        for position in reversed(positions)
    }
    for position in positions:
        np.testing.assert_array_equal(observed[str(position)], expected[str(position)])


def test_derivation_is_identical_across_processes_and_hash_seeds() -> None:
    first = _derivation_output("0")
    second = _derivation_output("12345")
    assert json.loads(first)
    assert first == second


def test_distinct_segment_kinds_get_distinct_streams() -> None:
    positions = [
        Position().child_index(1),
        Position().child_key(1),
        Position().child_key("1"),
        Position().child_attribute("a"),
        Position().child_key("a"),
    ]
    keys = {_stream_key((), position, _number_source({})) for position in positions}
    assert len(keys) == len(positions)
    table = _RandomStreams(seed=18)
    draws = {tuple(table.stream(position).random(3).tolist()) for position in positions}
    assert len(draws) == len(positions)


def test_a_position_and_its_parent_get_distinct_streams() -> None:
    parent = _algorithm()
    child = parent.child_attribute("crossover")
    assert _stream_key((), parent, _number_source({})) != _stream_key(
        (), child, _number_source({})
    )
    table = _RandomStreams(seed=19)
    assert not np.array_equal(
        table.stream(parent).random(3), table.stream(child).random(3)
    )


def test_a_branch_and_the_run_tree_get_distinct_streams() -> None:
    root = Position.root()
    position = _algorithm()
    string_step = _BranchStep(parent=root, branch_id="island")
    integer_step = _BranchStep(parent=root, branch_id=1)
    assert _stream_key((), position, _number_source({})) != _stream_key(
        (string_step,), position, _number_source({})
    )
    string_one = _BranchStep(parent=root, branch_id="1")
    assert _stream_key((string_step,), position, _number_source({})) != _stream_key(
        (string_one,), position, _number_source({})
    )
    assert _stream_key((string_one,), position, _number_source({})) != _stream_key(
        (integer_step,), position, _number_source({})
    )


def test_a_bumped_ancestor_of_a_branch_parent_re_keys_the_branch() -> None:
    replaced = _algorithm()
    branch = (
        _BranchStep(parent=replaced.child_attribute("crossover"), branch_id="north"),
    )
    position = Position().child_attribute("mutation")
    assert _stream_key(branch, position, _number_source({})) != _stream_key(
        branch, position, _number_source({((), replaced): 1})
    )


def test_branch_ids_of_different_kinds_give_different_draws() -> None:
    root = Position.root()
    position = _algorithm()
    string_key = _stream_key(
        (_BranchStep(parent=root, branch_id="1"),), position, _number_source({})
    )
    integer_key = _stream_key(
        (_BranchStep(parent=root, branch_id=1),), position, _number_source({})
    )
    assert string_key != integer_key
    assert not np.array_equal(
        _derive_generator(11, string_key).random(4),
        _derive_generator(11, integer_key).random(4),
    )


def test_a_branch_value_must_have_an_exact_plain_type() -> None:
    class TextId(str):
        pass

    class DerivedPosition(Position):
        pass

    root = Position.root()
    with pytest.raises(ValidationError):
        _BranchStep(parent=root, branch_id=TextId("island"))
    with pytest.raises(ValidationError):
        _BranchStep(parent=root, branch_id=True)
    with pytest.raises(ValidationError):
        _BranchStep(parent=DerivedPosition(), branch_id=1)


def test_a_string_branch_id_must_be_encodable_as_utf8() -> None:
    root = Position.root()
    with pytest.raises(ConfigurationError) as pair:
        _BranchStep(parent=root, branch_id="\ud83d\ude00")
    assert pair.value.code == "invalid_branch_id"
    with pytest.raises(ConfigurationError) as lone:
        _BranchStep(parent=root, branch_id="\ud800")
    assert lone.value.code == "invalid_branch_id"


def test_drawing_from_one_position_does_not_change_another() -> None:
    busy = _surrogate()
    quiet = _algorithm()
    first = _RandomStreams(seed=21)
    second = _RandomStreams(seed=21)
    first.stream(busy).random(500)
    np.testing.assert_array_equal(
        first.stream(quiet).random(5), second.stream(quiet).random(5)
    )


def test_two_generators_with_one_key_are_separate_but_identical() -> None:
    key = _stream_key((), _algorithm(), _number_source({}))
    first = _derive_generator(11, key)
    second = _derive_generator(11, key)
    assert first is not second
    first_draws = first.random(4)
    np.testing.assert_array_equal(first_draws, second.random(4))
    assert not np.array_equal(first.random(4), first_draws)


def test_an_explicit_seed_gives_the_same_stream_at_any_position_and_entropy() -> None:
    first = _RandomStreams(seed=41)
    second = _RandomStreams(seed=None)
    one = _algorithm()
    other = _surrogate().child_index(0)
    np.testing.assert_array_equal(
        first.stream(one, explicit_seed=5).random(5),
        second.stream(other, explicit_seed=5).random(5),
    )


def test_the_exported_state_holds_only_primitives_and_round_trips_through_json() -> (
    None
):
    table = _RandomStreams(seed=52)
    explicit = Position().child_key("kernel")
    table.stream(_algorithm()).random(3)
    table.stream(explicit, explicit_seed=4).random(2)
    exported = table.export_state()

    def check(value: object) -> None:
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert type(value) in (int, str) or value is None

    check(exported)
    resumed = _RandomStreams.from_state(json.loads(json.dumps(exported)))
    expected_explicit = table.stream(explicit, explicit_seed=4).random(3)
    np.testing.assert_array_equal(
        resumed.stream(explicit, explicit_seed=4).random(3), expected_explicit
    )
    expected_derived = table.stream(_algorithm()).random(3)
    np.testing.assert_array_equal(
        resumed.stream(_algorithm()).random(3), expected_derived
    )


def test_from_state_continues_every_key_identically() -> None:
    table = _RandomStreams(seed=53)
    positions = [
        _algorithm(),
        _surrogate().child_key("kernel"),
        Position().child_index(0),
    ]
    for position in positions:
        table.stream(position).random(2)
    state = table.export_state()
    resumed = _RandomStreams.from_state(json.loads(json.dumps(state)))
    for position in positions:
        np.testing.assert_array_equal(
            table.stream(position).random(3), resumed.stream(position).random(3)
        )


def test_an_exported_state_has_no_branch_field() -> None:
    table = _RandomStreams(seed=54)
    table.stream(_algorithm(), explicit_seed=3).random(2)
    streams = table.export_state()["streams"]
    assert streams
    assert all("branch" not in entry for entry in streams)
    assert all("branch" not in entry for entry in table.record()["explicit_seeds"])


def test_the_exported_order_does_not_depend_on_request_order() -> None:
    positions = [
        _surrogate(),
        _algorithm(),
        Position().child_index(0),
        Position().child_key("kernel"),
    ]
    forwards = _RandomStreams(seed=55)
    backwards = _RandomStreams(seed=55)
    for position in positions:
        forwards.stream(position)
    for position in reversed(positions):
        backwards.stream(position)
    forward_order = [entry["position"] for entry in forwards.export_state()["streams"]]
    backward_order = [
        entry["position"] for entry in backwards.export_state()["streams"]
    ]
    assert forward_order == backward_order


def test_record_returns_native_values_and_reproduces_the_table() -> None:
    table = _RandomStreams(seed=None)
    derived = _algorithm()
    seeded_position = _surrogate()
    explicit_generator = table.stream(seeded_position, explicit_seed=(1, 2))
    record = table.record()
    assert type(record["entropy"]) is int
    assert record["derivation_version"] == _DERIVATION_VERSION
    seeds = {entry["position"]: entry["seed"] for entry in record["explicit_seeds"]}
    assert seeds == {str(seeded_position): (1, 2)}
    assert type(seeds[str(seeded_position)]) is tuple
    rebuilt = _RandomStreams(seed=record["entropy"])
    fresh = _RandomStreams(seed=table.entropy)
    np.testing.assert_array_equal(
        rebuilt.stream(derived).random(4), fresh.stream(derived).random(4)
    )
    np.testing.assert_array_equal(
        rebuilt.stream(
            seeded_position, explicit_seed=seeds[str(seeded_position)]
        ).random(4),
        explicit_generator.random(4),
    )


def test_record_lists_the_explicit_seeds_in_canonical_order() -> None:
    table = _RandomStreams(seed=61)
    table.stream(_surrogate(), explicit_seed=3)
    table.stream(_algorithm(), explicit_seed=4)
    record = table.record()
    assert record["entropy"] == 61
    seeds = {entry["position"]: entry["seed"] for entry in record["explicit_seeds"]}
    assert seeds == {str(_surrogate()): 3, str(_algorithm()): 4}
    exported_order = [entry["position"] for entry in table.export_state()["streams"]]
    recorded_order = [entry["position"] for entry in record["explicit_seeds"]]
    assert recorded_order == [
        position for position in exported_order if position in seeds
    ]


def test_fresh_entropy_differs_between_tables_and_reproduces_the_draws() -> None:
    first = _RandomStreams(seed=None)
    second = _RandomStreams(seed=None)
    assert first.entropy != second.entropy
    position = _algorithm()
    rebuilt = _RandomStreams(seed=first.entropy)
    np.testing.assert_array_equal(
        first.stream(position).random(4), rebuilt.stream(position).random(4)
    )


@pytest.mark.parametrize("seed", [-1, True, np.bool_(True), 1.5, "3", [], [1, -2]])
def test_an_unsupported_seed_is_refused(seed: object) -> None:
    with pytest.raises(ConfigurationError) as error:
        _RandomStreams(seed=seed)
    assert error.value.code == "invalid_seed"


def test_a_missing_seed_is_refused_where_one_is_required() -> None:
    with pytest.raises(ConfigurationError) as error:
        _normalize_seed(None)
    assert error.value.code == "invalid_seed"


def test_a_multi_dimensional_seed_array_is_refused() -> None:
    with pytest.raises(ConfigurationError) as error:
        _RandomStreams(seed=np.array([[1, 2], [3, 4]]))
    assert error.value.code == "invalid_seed"


@pytest.mark.parametrize(
    "seed", [np.timedelta64(1, "s"), np.array([np.timedelta64(1, "s")])]
)
def test_a_timedelta_seed_is_refused(seed: object) -> None:
    with pytest.raises(ConfigurationError) as error:
        _RandomStreams(seed=seed)
    assert error.value.code == "invalid_seed"


def test_a_seed_sequence_or_generator_is_not_a_seed() -> None:
    for seed in (np.random.SeedSequence(1), np.random.default_rng(1)):
        with pytest.raises(ConfigurationError) as error:
            _RandomStreams(seed=seed)
        assert error.value.code == "invalid_seed"
    table = _RandomStreams(seed=91)
    with pytest.raises(ConfigurationError) as explicit:
        table.stream(_algorithm(), explicit_seed=np.random.SeedSequence(1))
    assert explicit.value.code == "invalid_seed"


def test_an_explicit_seed_follows_the_shared_seed_rule() -> None:
    table = _RandomStreams(seed=71)
    position = _algorithm()
    first = table.stream(position, explicit_seed=[1, 2])
    assert table.stream(position, explicit_seed=(1, 2)) is first
    assert table.stream(position, explicit_seed=np.array([1, 2])) is first
    np.testing.assert_array_equal(
        table.stream(_surrogate(), explicit_seed=(1, 2)).random(4),
        _RandomStreams(seed=99).stream(_surrogate(), explicit_seed=[1, 2]).random(4),
    )
    with pytest.raises(ConfigurationError) as changed:
        table.stream(position, explicit_seed=[1, 3])
    assert changed.value.code == "explicit_seed_changed"
    with pytest.raises(ConfigurationError) as dropped:
        table.stream(position)
    assert dropped.value.code == "explicit_seed_changed"


def test_an_explicit_seed_sequence_survives_export_and_from_state() -> None:
    table = _RandomStreams(seed=72)
    position = _algorithm()
    generator = table.stream(position, explicit_seed=[1, 2])
    exported = table.export_state()
    assert exported["streams"][0]["explicit_seed"] == ["1", "2"]
    resumed = _RandomStreams.from_state(json.loads(json.dumps(exported)))
    np.testing.assert_array_equal(
        resumed.stream(position, explicit_seed=[1, 2]).random(4),
        generator.random(4),
    )


@pytest.mark.parametrize("seed", [-1, True, 1.5, [], [1, -2]])
def test_an_unsupported_explicit_seed_is_refused(seed: object) -> None:
    table = _RandomStreams(seed=73)
    with pytest.raises(ConfigurationError) as error:
        table.stream(_algorithm(), explicit_seed=seed)
    assert error.value.code == "invalid_seed"


def test_integral_and_sequence_seeds_are_normalised() -> None:
    position = _algorithm()
    integral = _RandomStreams(seed=np.int64(5))
    plain = _RandomStreams(seed=5)
    assert integral.entropy == 5
    assert type(integral.entropy) is int
    np.testing.assert_array_equal(
        integral.stream(position).random(4), plain.stream(position).random(4)
    )
    array_seeded = _RandomStreams(seed=np.array([1, 2]))
    list_seeded = _RandomStreams(seed=[1, 2])
    tuple_seeded = _RandomStreams(seed=(1, 2))
    assert array_seeded.entropy == (1, 2)
    assert list_seeded.entropy == (1, 2)
    assert tuple_seeded.entropy == (1, 2)
    np.testing.assert_array_equal(
        list_seeded.stream(position).random(4),
        tuple_seeded.stream(position).random(4),
    )
    exported = list_seeded.export_state()
    assert exported["entropy"] == ["1", "2"]
    resumed = _RandomStreams.from_state(json.loads(json.dumps(exported)))
    assert resumed.entropy == (1, 2)
    np.testing.assert_array_equal(
        resumed.stream(position).random(4), list_seeded.stream(position).random(4)
    )


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"streams": []},
        {"derivation_version": 0, "entropy": "3", "streams": []},
    ],
)
def test_a_state_without_a_supported_derivation_version_is_refused(
    state: dict[str, object],
) -> None:
    with pytest.raises(ConfigurationError) as error:
        _RandomStreams.from_state(state)
    assert error.value.code == "unsupported_derivation_version"


def test_a_malformed_stream_entry_is_refused() -> None:
    state = {
        "derivation_version": _DERIVATION_VERSION,
        "entropy": "3",
        "streams": [{"position": 3, "number": 0, "explicit_seed": None, "state": None}],
    }
    with pytest.raises(ConfigurationError) as error:
        _RandomStreams.from_state(state)
    assert error.value.code == "random_streams_state_mismatch"


def test_an_external_seed_is_an_unsigned_32_bit_integer() -> None:
    table = _RandomStreams(seed=75)
    generator = table.stream(_algorithm())
    values = [_external_seed(generator) for _ in range(50)]
    assert all(type(value) is int for value in values)
    assert all(0 <= value < 2**32 for value in values)


def test_a_position_subclass_is_refused() -> None:
    class DerivedPosition(Position):
        pass

    table = _RandomStreams(seed=84)
    with pytest.raises(ConfigurationError) as error:
        table.stream(DerivedPosition())
    assert error.value.code == "invalid_stream_position"


def test_an_explicit_seed_is_fixed_for_its_position() -> None:
    table = _RandomStreams(seed=42)
    position = _algorithm()
    table.stream(position, explicit_seed=7)
    with pytest.raises(ConfigurationError) as changed:
        table.stream(position, explicit_seed=8)
    assert changed.value.code == "explicit_seed_changed"
    with pytest.raises(ConfigurationError) as dropped:
        table.stream(position)
    assert dropped.value.code == "explicit_seed_changed"
    derived = _surrogate()
    table.stream(derived)
    with pytest.raises(ConfigurationError) as added:
        table.stream(derived, explicit_seed=9)
    assert added.value.code == "explicit_seed_changed"


def test_large_integers_travel_as_decimal_text() -> None:
    position = _algorithm()
    big = 10**4400
    explicit = _RandomStreams(seed=85)
    explicit_generator = explicit.stream(position, explicit_seed=big)
    explicit_generator.random(2)
    entropy_table = _RandomStreams(seed=big)
    entropy_generator = entropy_table.stream(position)
    entropy_generator.random(2)

    explicit_state = json.loads(json.dumps(explicit.export_state()))
    assert isinstance(explicit_state["streams"][0]["explicit_seed"], str)
    np.testing.assert_array_equal(
        explicit_generator.random(3),
        _RandomStreams.from_state(explicit_state)
        .stream(position, explicit_seed=big)
        .random(3),
    )

    entropy_state = json.loads(json.dumps(entropy_table.export_state()))
    assert isinstance(entropy_state["entropy"], str)
    np.testing.assert_array_equal(
        entropy_generator.random(3),
        _RandomStreams.from_state(entropy_state).stream(position).random(3),
    )


def test_a_stream_that_spawned_children_cannot_be_exported() -> None:
    table = _RandomStreams(seed=86)
    table.stream(_algorithm()).spawn(1)
    with pytest.raises(ConfigurationError) as error:
        table.export_state()
    assert error.value.code == "random_stream_spawned"


def _assert_matches_exported_state(table: _RandomStreams) -> None:
    state = table.export_state()
    resumed = _RandomStreams.from_state(json.loads(json.dumps(state)))
    seeds = {
        Position.parse(entry["position"]): entry["seed"]
        for entry in table.record()["explicit_seeds"]
    }
    for entry in state["streams"]:
        if entry["state"] is None:
            continue
        position = Position.parse(entry["position"])
        seed = seeds.get(position)
        np.testing.assert_array_equal(
            table.stream(position, explicit_seed=seed).random(2),
            resumed.stream(position, explicit_seed=seed).random(2),
        )


def test_a_seeded_operation_sequence_stays_equal_to_its_exported_state() -> None:
    positions = [
        Position.root(),
        _algorithm(),
        _algorithm().child_attribute("crossover"),
        Position().child_index(0),
        Position().child_key("kernel"),
        Position().child_key(1),
    ]
    chooser = np.random.default_rng(20261207)
    seed_choices: list[object] = [None, 5, (1, 2)]
    for _ in range(2000):
        table = _RandomStreams(seed=int(chooser.integers(0, 2**32)))
        held: list[np.random.Generator] = []
        for _ in range(int(chooser.integers(3, 9))):
            choice = int(chooser.integers(0, 4))
            position = positions[int(chooser.integers(0, len(positions)))]
            seed = seed_choices[int(chooser.integers(0, len(seed_choices)))]
            if choice == 0:
                try:
                    held.append(table.stream(position, explicit_seed=seed))
                except ConfigurationError as error:
                    assert error.code == "explicit_seed_changed"
            elif choice == 1 and held:
                held[int(chooser.integers(0, len(held)))].random(1)
            else:
                _assert_matches_exported_state(table)
        _assert_matches_exported_state(table)


@pytest.mark.parametrize(
    "code",
    [
        "invalid_branch_id",
        "invalid_seed",
        "invalid_stream_position",
        "explicit_seed_changed",
        "random_streams_state_mismatch",
        "unsupported_derivation_version",
        "random_stream_spawned",
    ],
)
def test_each_stream_diagnostic_code_is_registered(code: str) -> None:
    descriptor = DIAGNOSTIC_CODES.get(code)
    assert isinstance(descriptor, DiagnosticCodeDescriptor)
    assert descriptor.description
    assert "\n" not in descriptor.description
