"""Derivation of per-position random streams and the run's stream table."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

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


def _numbers(table: _RandomStreams) -> dict[str, int]:
    return {
        entry["position"]: entry["number"] for entry in table.export_state()["streams"]
    }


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


def test_commit_advances_only_the_listed_position() -> None:
    table = _RandomStreams(seed=31)
    twin = _RandomStreams(seed=31)
    root = Position.root()
    replaced = _algorithm()
    descendant = replaced.child_attribute("crossover")
    sibling = _surrogate()
    twin.stream(replaced)
    generators = {
        position: table.stream(position)
        for position in (root, replaced, descendant, sibling)
    }
    twin_sibling = twin.stream(sibling)
    generators[sibling].random(2)
    twin_sibling.random(2)
    staged = table.stage([replaced])
    provisional = staged.stream(replaced)
    provisional_descendant = staged.stream(descendant)
    assert provisional is not generators[replaced]
    assert provisional_descendant is not generators[descendant]
    assert staged.stream(sibling) is generators[sibling]
    assert staged.stream(root) is generators[root]
    assert table.stream(replaced) is generators[replaced]
    staged.commit()
    assert table.stream(replaced) is provisional
    assert table.stream(descendant) is provisional_descendant
    assert table.stream(sibling) is generators[sibling]
    assert table.stream(root) is generators[root]
    np.testing.assert_array_equal(generators[sibling].random(3), twin_sibling.random(3))
    numbers = _numbers(table)
    assert numbers[str(replaced)] == 1
    assert numbers[str(descendant)] == 0
    assert numbers[str(root)] == 0


def test_discard_rolls_back_draws_and_export_in_place() -> None:
    table = _RandomStreams(seed=32)
    twin = _RandomStreams(seed=32)
    replaced = _algorithm()
    sibling = _surrogate()
    held = table.stream(sibling)
    original = table.stream(replaced)
    twin_held = twin.stream(sibling)
    twin.stream(replaced)
    before = table.export_state()
    staged = table.stage([replaced])
    provisional = staged.stream(replaced)
    held.random(4)
    provisional.random(3)
    staged.discard()
    assert table.export_state() == before
    assert table.stream(replaced) is original
    assert table.stream(replaced) is not provisional
    np.testing.assert_array_equal(held.random(5), twin_held.random(5))


def test_discard_restores_numbers_and_explicit_seeds() -> None:
    table = _RandomStreams(seed=33)
    replaced = _algorithm()
    seeded_position = _surrogate()
    seeded = table.stream(seeded_position, explicit_seed=5)
    before = table.export_state()
    staged = table.stage([replaced])
    staged.stream(replaced).random(2)
    assert staged.stream(seeded_position, explicit_seed=5) is seeded
    staged.discard()
    assert table.export_state() == before
    assert table.stream(seeded_position, explicit_seed=5) is seeded
    assert _numbers(table).get(str(replaced), 0) == 0


def test_two_committed_stages_reach_number_two_and_a_new_stream() -> None:
    table = _RandomStreams(seed=34)
    position = _algorithm()
    draws_at_zero = table.stream(position).random(3)
    first = table.stage([position, position])
    draws_at_one = first.stream(position).random(3)
    first.commit()
    assert _numbers(table)[str(position)] == 1
    second = table.stage([position])
    draws_at_two = second.stream(position).random(3)
    second.commit()
    assert _numbers(table)[str(position)] == 2
    assert not np.array_equal(draws_at_zero, draws_at_two)
    assert not np.array_equal(draws_at_one, draws_at_two)


def test_an_explicit_seed_gives_the_same_stream_at_any_position_and_entropy() -> None:
    first = _RandomStreams(seed=41)
    second = _RandomStreams(seed=None)
    one = _algorithm()
    other = _surrogate().child_index(0)
    np.testing.assert_array_equal(
        first.stream(one, explicit_seed=5).random(5),
        second.stream(other, explicit_seed=5).random(5),
    )


def test_an_explicit_seed_changes_only_through_a_replacement() -> None:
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
    table.stage([position]).commit()
    replacement = table.stream(position, explicit_seed=8)
    assert replacement is table.stream(position, explicit_seed=8)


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


def test_a_staged_explicit_seed_follows_the_shared_seed_rule() -> None:
    table = _RandomStreams(seed=74)
    position = _algorithm()
    staged = table.stage([position])
    generator = staged.stream(position, explicit_seed=[1, 2])
    assert staged.stream(position, explicit_seed=(1, 2)) is generator
    with pytest.raises(ConfigurationError) as changed:
        staged.stream(position, explicit_seed=[2, 1])
    assert changed.value.code == "explicit_seed_changed"
    staged.discard()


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


def test_export_and_new_streams_are_refused_while_an_attempt_is_open() -> None:
    table = _RandomStreams(seed=76)
    replaced = _algorithm()
    sibling = _surrogate()
    table.stream(replaced)
    held = table.stream(sibling)
    new_position = Position().child_attribute("population")
    staged = table.stage([replaced])
    with pytest.raises(ConfigurationError) as exported:
        table.export_state()
    assert exported.value.code == "random_streams_stage_open"
    with pytest.raises(ConfigurationError) as table_stream:
        table.stream(new_position)
    assert table_stream.value.code == "random_streams_stage_open"
    with pytest.raises(ConfigurationError) as staged_stream:
        staged.stream(new_position)
    assert staged_stream.value.code == "random_streams_stage_open"
    assert table.stream(sibling) is held
    assert staged.stream(sibling) is held
    staged.discard()
    assert table.stream(new_position) is not None


def test_another_attempt_is_refused_while_one_is_open() -> None:
    table = _RandomStreams(seed=77)
    position = _algorithm()
    staged = table.stage([position])
    with pytest.raises(ConfigurationError) as second:
        table.stage([position])
    assert second.value.code == "random_streams_stage_open"
    staged.discard()


def test_a_finished_attempt_cannot_be_used_again() -> None:
    table = _RandomStreams(seed=78)
    position = _algorithm()
    staged = table.stage([position])
    staged.discard()
    with pytest.raises(ConfigurationError) as reused:
        staged.stream(position)
    assert reused.value.code == "random_streams_stage_closed"
    with pytest.raises(ConfigurationError) as committed:
        staged.commit()
    assert committed.value.code == "random_streams_stage_closed"


def test_a_new_unaffected_key_is_refused_and_available_after_finishing() -> None:
    for finish in ("discard", "commit"):
        table = _RandomStreams(seed=79)
        replaced = _algorithm()
        new_position = Position().child_attribute("population")
        staged = table.stage([replaced])
        with pytest.raises(ConfigurationError) as refused:
            staged.stream(new_position)
        assert refused.value.code == "random_streams_stage_open"
        getattr(staged, finish)()
        created = table.stream(new_position)
        assert created is table.stream(new_position)


def test_the_table_side_never_creates_a_key_during_an_attempt() -> None:
    for finish in ("commit", "discard"):
        table = _RandomStreams(seed=87)
        ancestor = _algorithm()
        descendant = ancestor.child_attribute("mutation")
        staged = table.stage([ancestor])
        with pytest.raises(ConfigurationError) as error:
            table.stream(descendant)
        assert error.value.code == "random_streams_stage_open"
        with pytest.raises(ConfigurationError) as seeded:
            table.stream(descendant, explicit_seed=9)
        assert seeded.value.code == "random_streams_stage_open"
        assert table.record()["explicit_seeds"] == []
        getattr(staged, finish)()
        assert all(
            entry["position"] != str(descendant)
            for entry in table.export_state()["streams"]
        )


def test_replacing_an_ancestor_keeps_or_drops_a_descendant_explicit_seed() -> None:
    for finish in ("commit", "discard"):
        table = _RandomStreams(seed=88)
        ancestor = _algorithm()
        descendant = ancestor.child_attribute("crossover")
        seeded = table.stream(descendant, explicit_seed=5)
        staged = table.stage([ancestor])
        staged.stream(ancestor)
        getattr(staged, finish)()
        if finish == "discard":
            assert table.stream(descendant, explicit_seed=5) is seeded
            with pytest.raises(ConfigurationError) as dropped:
                table.stream(descendant)
            assert dropped.value.code == "explicit_seed_changed"
        else:
            created = table.stream(descendant)
            assert created is not seeded
            assert table.record()["explicit_seeds"] == []


def test_a_committed_affected_key_replaces_the_old_generator() -> None:
    table = _RandomStreams(seed=80)
    replaced = _algorithm()
    original = table.stream(replaced)
    staged = table.stage([replaced])
    provisional = staged.stream(replaced)
    staged.commit()
    assert provisional is not original
    assert table.stream(replaced) is provisional


def test_commit_keeps_the_consumed_state_of_a_provisional_stream() -> None:
    table = _RandomStreams(seed=63)
    root = Position.root()
    staged = table.stage([root])
    provisional = staged.stream(root)
    reference = _derive_generator(
        table.entropy, _stream_key((), root, _number_source({((), root): 1}))
    )
    for _ in range(4):
        provisional.random()
        reference.random()
    staged.commit()
    assert table.stream(root) is provisional
    np.testing.assert_array_equal(provisional.random(5), reference.random(5))


def test_commit_keeps_draws_on_existing_generators() -> None:
    table = _RandomStreams(seed=64)
    replaced = _algorithm()
    sibling = _surrogate()
    held = table.stream(sibling)
    held.random(3)
    staged = table.stage([replaced])
    staged.stream(replaced)
    staged.commit()
    resumed = _RandomStreams.from_state(table.export_state())
    np.testing.assert_array_equal(held.random(4), resumed.stream(sibling).random(4))


def test_a_replaced_iterable_cannot_open_another_attempt() -> None:
    table = _RandomStreams(seed=81)
    left = Position().child_attribute("left")
    right = Position().child_attribute("right")

    def replaced():
        table.stage([left])
        yield right

    with pytest.raises(ConfigurationError) as error:
        table.stage(replaced())
    assert error.value.code == "random_streams_stage_open"
    assert table.export_state()["streams"] == []


def test_staging_is_exclusive_while_the_replaced_iterable_is_consumed() -> None:
    table = _RandomStreams(seed=82)
    left = Position().child_attribute("left")
    right = Position().child_attribute("right")
    observed: list[tuple[str, str]] = []

    def entries():
        actions = (
            ("stage", lambda: table.stage([left])),
            ("export", table.export_state),
            ("stream", lambda: table.stream(Position().child_attribute("new"))),
        )
        for name, action in actions:
            try:
                action()
            except ConfigurationError as error:
                observed.append((name, error.code))
        yield right

    staged = table.stage(entries())
    assert [code for _, code in observed] == ["random_streams_stage_open"] * 3
    staged.commit()
    assert _numbers(table) == {str(right): 1}


def test_every_operation_is_refused_with_the_stage_open_code() -> None:
    table = _RandomStreams(seed=90)
    position = _algorithm()
    snapshot = table.snapshot()
    new_position = Position().child_attribute("population")
    staged = table.stage([position])
    actions = (
        lambda: table.stage([position]),
        table.export_state,
        table.snapshot,
        lambda: table.restore(snapshot),
        lambda: staged.stream(new_position),
        lambda: table.stream(new_position),
    )
    for action in actions:
        with pytest.raises(ConfigurationError) as info:
            action()
        assert info.value.code == "random_streams_stage_open"
    staged.discard()


def test_another_attempt_is_refused_while_the_table_state_is_captured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _RandomStreams(seed=91)
    outer = _algorithm()
    inner = _surrogate()
    outcomes: list[str] = []
    capture = _RandomStreams._capture

    def reentering_capture(self: _RandomStreams) -> Any:
        if not outcomes:
            outcomes.append("reentering")
            try:
                self.stage([inner])
            except ConfigurationError as error:
                outcomes.append(error.code)
            else:
                outcomes.append("accepted")
        return capture(self)

    monkeypatch.setattr(_RandomStreams, "_capture", reentering_capture)
    staged = table.stage([outer])
    assert outcomes == ["reentering", "random_streams_stage_open"]
    staged.commit()
    assert _numbers(table) == {str(outer): 1}


def test_a_failing_replaced_iterable_leaves_the_table_unchanged() -> None:
    table = _RandomStreams(seed=83)
    position = _algorithm()
    held = table.stream(_surrogate())
    before = table.export_state()
    twin = _RandomStreams(seed=83)
    twin.stream(_algorithm())
    twin_held = twin.stream(_surrogate())

    def entries():
        held.random(3)
        yield position
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        table.stage(entries())
    assert table.export_state() == before
    np.testing.assert_array_equal(held.random(4), twin_held.random(4))
    staged = table.stage([position])
    staged.commit()
    assert _numbers(table)[str(position)] == 1


def test_a_position_subclass_is_refused() -> None:
    class DerivedPosition(Position):
        pass

    table = _RandomStreams(seed=84)
    position = _algorithm()
    with pytest.raises(ConfigurationError) as table_error:
        table.stream(DerivedPosition())
    assert table_error.value.code == "invalid_stream_position"
    staged = table.stage([position])
    with pytest.raises(ConfigurationError) as staged_error:
        staged.stream(DerivedPosition())
    assert staged_error.value.code == "invalid_stream_position"
    staged.discard()
    with pytest.raises(ConfigurationError) as stage_error:
        table.stage([DerivedPosition()])
    assert stage_error.value.code == "invalid_stream_position"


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
        staged = None
        before = None
        for _ in range(int(chooser.integers(3, 9))):
            choice = int(chooser.integers(0, 8))
            position = positions[int(chooser.integers(0, len(positions)))]
            seed = seed_choices[int(chooser.integers(0, len(seed_choices)))]
            if staged is None:
                if choice == 0:
                    try:
                        held.append(table.stream(position, explicit_seed=seed))
                    except ConfigurationError as error:
                        assert error.code == "explicit_seed_changed"
                elif choice == 1 and held:
                    held[int(chooser.integers(0, len(held)))].random(1)
                elif choice in (2, 3):
                    before = table.export_state()
                    targets = [position]
                    if choice == 3:
                        targets.append(
                            positions[int(chooser.integers(0, len(positions)))]
                        )
                    staged = table.stage(targets)
                else:
                    _assert_matches_exported_state(table)
            else:
                if choice == 0:
                    try:
                        held.append(staged.stream(position, explicit_seed=seed))
                    except ConfigurationError as error:
                        assert error.code in {
                            "random_streams_stage_open",
                            "explicit_seed_changed",
                        }
                elif choice == 1 and held:
                    held[int(chooser.integers(0, len(held)))].random(1)
                elif choice == 2:
                    try:
                        held.append(table.stream(position, explicit_seed=seed))
                    except ConfigurationError as error:
                        assert error.code in {
                            "random_streams_stage_open",
                            "explicit_seed_changed",
                        }
                elif choice == 3:
                    staged.commit()
                    staged = None
                else:
                    staged.discard()
                    assert table.export_state() == before
                    staged = None
        if staged is not None:
            staged.discard()
            assert table.export_state() == before
        _assert_matches_exported_state(table)


@pytest.mark.parametrize(
    "code",
    [
        "invalid_branch_id",
        "invalid_seed",
        "invalid_stream_position",
        "explicit_seed_changed",
        "random_streams_stage_closed",
        "random_streams_stage_open",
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
