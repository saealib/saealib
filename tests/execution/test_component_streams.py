"""Binding a component tree to the streams of a run, and the standalone block."""

from __future__ import annotations

import gc
from typing import Any, cast

import numpy as np
import pytest
from _support.component_bindings import BINDING_STORES, close_bindings  # noqa: F401
from _support.component_doubles import SingleObjectiveProblemStub
from _support.narrowing import require

from saealib.component import Component
from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.core import (
    Position,
    ProblemView,
    build_tree,
)
from saealib.exceptions import ConfigurationError
from saealib.execution._component_streams import (
    _bind_tree,
    _standalone,
)
from saealib.execution._random_streams import _RandomStreams
from saealib.space import PermutationSpace, SequenceSpace, VectorSpace


class Leaf(Component):
    """A component without children."""

    def __init__(self, label: str = "leaf") -> None:
        self.label = label


class Pair(Component):
    """A component with two children in named attributes."""

    def __init__(self) -> None:
        self.first = Leaf("first")
        self.second = Leaf("second")


class Deep(Component):
    """A component whose child has children of its own."""

    def __init__(self) -> None:
        self.leaf = Leaf("top")
        self.pair = Pair()


class Collected(Component):
    """A component that holds its children in a list."""

    def __init__(self, count: int = 2) -> None:
        self.items = [Leaf(f"item{index}") for index in range(count)]


class Seeded(Component):
    """A component with an explicit seed and a derived child."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.leaf = Leaf("derived")


class SeededPair(Component):
    """Two components that ask for the same explicit seed."""

    def __init__(self) -> None:
        self.left = Seeded(5)
        self.right = Seeded(5)


class Branch(Component):
    """A component that holds the leaf it is given."""

    def __init__(self, leaf: Leaf) -> None:
        self.leaf = leaf


class Root(Component):
    """A component with a branch and a leaf of its own."""

    branch: Any

    def __init__(self, branch: Branch, other: Leaf) -> None:
        self.branch = branch
        self.other = other


class Two(Component):
    """A component that holds the two leaves it is given."""

    def __init__(self, first: Leaf, second: Leaf) -> None:
        self.first = first
        self.second = second


class FinalizingProblem:
    """A problem whose finalizer binds a component to another store."""

    direction = (-1.0,)
    n_obj = 1

    def __init__(self, target: Leaf, store: _BindingStore, codes: list[str]) -> None:
        self.target = target
        self.store = store
        self.codes = codes

    def __del__(self) -> None:
        try:
            _bind_all(
                self.store,
                build_tree(self.target),
                _RandomStreams(1),
                SingleObjectiveProblemStub(),
            )
        except ConfigurationError as error:
            self.codes.append(require(error.code))


class ReenteringCycle:
    """Cyclic garbage whose finalizer binds a component inside a bind window."""

    def __init__(
        self, target: Leaf, foreign: _BindingStore, attempts: list[str]
    ) -> None:
        self.target = target
        self.foreign = foreign
        self.attempts = attempts
        self.cycle = self

    def __del__(self) -> None:
        if _binding_of(self.target) is not None:
            return
        self.attempts.append("reentered during bind")
        try:
            _bind_all(
                self.foreign,
                build_tree(self.target),
                _RandomStreams(seed=2),
                SingleObjectiveProblemStub(),
            )
        except ConfigurationError as error:
            self.attempts.append(require(error.code))


class Drawing(Component):
    """A component whose method draws from the stream of its child."""

    def __init__(self) -> None:
        self.child = Leaf("child")

    def draw_child(self, count: int) -> list[float]:
        """Draw from the child's stream."""
        return [float(value) for value in self.child.rng.random(count)]


class HeldWrites:
    """Notifier that keeps each write for a commit point."""

    def __init__(self) -> None:
        self.pending: list[Any] = []

    def __call__(self, operation: Any) -> None:
        self.pending.append(operation)


def _bind_all(
    store: _BindingStore,
    tree: Any,
    streams: _RandomStreams,
    problem: object,
    **options: Any,
) -> None:
    _bind_tree(
        store,
        tree,
        streams,
        {position: problem for position in tree},
        **options,
    )


def _store() -> _BindingStore:
    """Return a store that lives until the test ends."""
    store = _BindingStore()
    BINDING_STORES.append(store)
    return store


def _position(text: str) -> Position:
    return Position.root() if text == "" else Position.parse(text)


def _draw(component: Component, count: int) -> list[float]:
    return [float(value) for value in component.rng.random(count)]


def _draws(tree: Any, count: int = 4) -> dict[str, list[float]]:
    return {str(position): _draw(tree[position], count) for position in tree}


def _bound_deep(seed: int) -> Any:
    tree = build_tree(Deep())
    _bind_all(_store(), tree, _RandomStreams(seed=seed), SingleObjectiveProblemStub())
    return tree


def test_every_component_gets_the_generator_and_the_problem_of_its_position() -> None:
    tree = build_tree(Deep())
    streams = _RandomStreams(seed=11)
    problem = SingleObjectiveProblemStub()

    _bind_all(_store(), tree, streams, problem)

    views = {id(tree[position].problem) for position in tree}
    assert len(views) == 1
    for position in tree:
        assert tree[position].rng is streams.stream(position)
        assert isinstance(tree[position].problem, ProblemView)


def test_children_inside_a_container_are_bound_at_their_positions() -> None:
    tree = build_tree(Collected(2))
    streams = _RandomStreams(seed=12)
    problem = SingleObjectiveProblemStub()

    _bind_all(_store(), tree, streams, problem)

    assert [str(position) for position in tree] == ["", "items[0]", "items[1]"]
    views = {id(tree[position].problem) for position in tree}
    assert len(views) == 1
    for position in tree:
        assert tree[position].rng is streams.stream(position)
        assert isinstance(tree[position].problem, ProblemView)


@pytest.mark.parametrize(
    "drawn", ["", "leaf", "pair", "pair.first", "pair.second"], ids=str
)
def test_draws_of_one_component_leave_every_other_stream_unchanged(
    drawn: str,
) -> None:
    baseline = _draws(_bound_deep(seed=7))

    tree = _bound_deep(seed=7)
    tree[_position(drawn)].rng.random(11)

    for position in tree:
        if str(position) == drawn:
            continue
        assert _draw(tree[position], 4) == baseline[str(position)]


def test_an_explicit_seed_draws_the_same_values_at_any_position_and_run_seed() -> None:
    left = Position.root().child_attribute("left")
    right = Position.root().child_attribute("right")
    left_leaf = left.child_attribute("leaf")
    right_leaf = right.child_attribute("leaf")

    first = build_tree(SeededPair())
    _bind_all(_store(), first, _RandomStreams(seed=1), SingleObjectiveProblemStub())
    second = build_tree(SeededPair())
    _bind_all(_store(), second, _RandomStreams(seed=2), SingleObjectiveProblemStub())

    seeded = _draw(first[left], 4)
    assert seeded == _draw(first[right], 4)
    assert seeded == _draw(second[left], 4)

    derived = _draw(first[left_leaf], 4)
    assert derived != _draw(first[right_leaf], 4)
    assert derived != _draw(second[left_leaf], 4)


def test_the_same_tree_and_seed_reproduce_every_draw() -> None:
    assert _draws(_bound_deep(seed=2024)) == _draws(_bound_deep(seed=2024))


def test_an_attribute_renamed_binds_a_different_stream() -> None:
    class Renamed(Component):
        def __init__(self, name: str) -> None:
            setattr(self, name, Leaf("child"))

    def draw(name: str) -> list[float]:
        tree = build_tree(Renamed(name))
        _bind_all(_store(), tree, _RandomStreams(seed=8), SingleObjectiveProblemStub())
        return _draw(tree[Position.root().child_attribute(name)], 4)

    assert draw("alpha") != draw("beta")


def test_a_component_bound_elsewhere_is_refused_before_anything_is_bound() -> None:
    foreign_root = Pair()
    foreign_streams = _RandomStreams(seed=5)
    _bind_all(
        _store(),
        build_tree(foreign_root),
        foreign_streams,
        SingleObjectiveProblemStub(),
    )
    foreign_leaf = foreign_root.second

    root = Pair()
    root.second = foreign_leaf
    tree = build_tree(root)

    with pytest.raises(ConfigurationError) as info:
        _bind_all(_store(), tree, _RandomStreams(seed=6), SingleObjectiveProblemStub())

    assert info.value.code == "component_already_bound"
    assert str(Position.root().child_attribute("second")) in str(info.value)

    for position in tree:
        if tree[position] is foreign_leaf:
            continue
        with pytest.raises(ConfigurationError) as unbound:
            tree[position].rng
        assert unbound.value.code == "component_unbound"

    second = build_tree(foreign_root).position_of(foreign_leaf)
    assert foreign_leaf.rng is foreign_streams.stream(second)


def test_a_failed_binding_keeps_the_bindings_and_writes_of_the_same_store() -> None:
    notifier = HeldWrites()
    root = Pair()
    tree = build_tree(root)
    store = _store()
    streams = _RandomStreams(seed=9)
    _bind_all(
        store, tree, streams, SingleObjectiveProblemStub(), on_external_write=notifier
    )

    root.first.label = "changed"
    assert [operation.name for operation in notifier.pending] == ["label"]

    foreign = Pair()
    _bind_all(
        _store(),
        build_tree(foreign),
        _RandomStreams(seed=10),
        SingleObjectiveProblemStub(),
    )

    mixed = Pair()
    mixed.first = root.first
    mixed.second = foreign.second

    with pytest.raises(ConfigurationError) as info:
        _bind_all(
            store,
            build_tree(mixed),
            _RandomStreams(seed=11),
            SingleObjectiveProblemStub(),
        )

    assert info.value.code == "component_already_bound"
    assert root.first.rng is streams.stream(Position.root().child_attribute("first"))

    notifier.pending[0].apply()
    assert root.first.label == "changed"


def test_a_finalizer_of_a_replaced_binding_runs_after_the_bind_loop() -> None:
    first, second = Leaf("first"), Leaf("second")
    store, foreign = _store(), _store()
    streams = _RandomStreams(seed=2)
    held = HeldWrites()
    codes: list[str] = []
    _bind_all(
        store,
        build_tree(first),
        streams,
        FinalizingProblem(second, foreign, codes),
        on_external_write=held,
    )
    original_stream = first.rng
    first.label = "held"

    _bind_all(
        store, build_tree(Two(first, second)), streams, SingleObjectiveProblemStub()
    )

    assert first.rng is streams.stream(Position.parse("first"))
    assert first.rng is not original_stream
    assert second.rng is streams.stream(Position.parse("second"))
    assert codes == ["component_already_bound"]
    with pytest.raises(ConfigurationError) as info:
        held.pending[0].apply()
    assert info.value.code == "stale_component_write"


def test_no_cyclic_collection_runs_between_the_checks_and_the_binds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Pair()
    tree = build_tree(root)
    store, foreign = _store(), _store()
    streams = _RandomStreams(seed=1)
    attempts: list[str] = []
    thresholds = gc.get_threshold()
    bind = _BindingStore.bind
    binds = 0

    def injecting_bind(self: _BindingStore, component: Any, **options: Any) -> None:
        nonlocal binds
        bind(self, component, **options)
        binds += 1
        if binds == 1:
            ReenteringCycle(root.second, foreign, attempts)
            gc.set_threshold(1, 1, 1)
            garbage = [object() for _ in range(3)]
            del garbage

    monkeypatch.setattr(_BindingStore, "bind", injecting_bind)
    gc.enable()
    try:
        _bind_all(store, tree, streams, SingleObjectiveProblemStub())
        attempts_inside = list(attempts)
        enabled_after = gc.isenabled()
    finally:
        gc.set_threshold(*thresholds)
        gc.collect()

    assert enabled_after
    assert attempts_inside == []
    assert binds == len(tree)
    assert root.rng is streams.stream(Position.root())
    assert root.first.rng is streams.stream(Position.parse("first"))
    assert root.second.rng is streams.stream(Position.parse("second"))


def test_the_collector_is_enabled_again_when_a_bind_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Pair()
    bind = _BindingStore.bind

    def failing_bind(self: _BindingStore, component: Any, **options: Any) -> None:
        if component is root.second:
            raise ConfigurationError("refused", code="component_already_bound")
        bind(self, component, **options)

    monkeypatch.setattr(_BindingStore, "bind", failing_bind)
    gc.enable()

    with pytest.raises(ConfigurationError):
        _bind_all(
            _store(),
            build_tree(root),
            _RandomStreams(seed=1),
            SingleObjectiveProblemStub(),
        )

    assert gc.isenabled()


def test_a_subtree_bound_at_its_absolute_position_uses_its_stream() -> None:
    branch = Position.parse("branch")
    leaf = Position.parse("branch.leaf")
    streams = _RandomStreams(seed=23)
    candidate = Branch(Leaf("leaf"))

    _bind_all(
        _store(),
        build_tree(candidate),
        streams,
        SingleObjectiveProblemStub(),
        at=branch,
    )

    assert candidate.rng is streams.stream(branch)
    assert candidate.leaf.rng is streams.stream(leaf)


def test_binding_only_the_new_components_keeps_an_unchanged_binding() -> None:
    reused, other = Leaf("reused"), Leaf("other")
    store = _store()
    streams = _RandomStreams(seed=29)
    problem = SingleObjectiveProblemStub()
    held = HeldWrites()
    _bind_all(
        store,
        build_tree(Root(Branch(reused), other)),
        streams,
        problem,
        on_external_write=held,
    )
    other.label = "held"
    reused.label = "held_reused"
    assert [operation.name for operation in held.pending] == ["label", "label"]
    unchanged_stream = reused.rng
    branch = Position.parse("branch")

    replacement = Branch(reused)
    _bind_all(
        store,
        build_tree(replacement),
        streams,
        problem,
        at=branch,
        positions=[Position.root()],
    )
    assert replacement.rng is streams.stream(branch)
    assert reused.rng is unchanged_stream
    held.pending[0].apply()
    held.pending[1].apply()
    assert other.label == "held"
    assert reused.label == "held_reused"
    assert reused.rng is unchanged_stream


def test_the_foreign_binding_check_covers_only_the_selected_positions() -> None:
    foreign_leaf = Leaf("foreign")
    _bind_all(
        _store(),
        build_tree(foreign_leaf),
        _RandomStreams(seed=3),
        SingleObjectiveProblemStub(),
    )
    branch = Position.parse("branch")

    unselected = Branch(foreign_leaf)
    _bind_all(
        _store(),
        build_tree(unselected),
        _RandomStreams(seed=4),
        SingleObjectiveProblemStub(),
        at=branch,
        positions=[Position.root()],
    )
    assert unselected.rng is not None

    selected = Branch(foreign_leaf)
    with pytest.raises(ConfigurationError) as info:
        _bind_all(
            _store(),
            build_tree(selected),
            _RandomStreams(seed=5),
            SingleObjectiveProblemStub(),
            at=branch,
            positions=[Position.parse("leaf")],
        )

    assert info.value.code == "component_already_bound"
    assert "branch.leaf" in str(info.value)


def test_a_position_that_the_tree_does_not_hold_is_refused() -> None:
    tree = build_tree(Pair())

    with pytest.raises(ConfigurationError) as info:
        _bind_all(
            _store(),
            tree,
            _RandomStreams(seed=1),
            SingleObjectiveProblemStub(),
            positions=[Position.parse("missing")],
        )

    assert info.value.code == "invalid_stream_position"
    with pytest.raises(ConfigurationError) as unbound:
        tree.root.rng
    assert unbound.value.code == "component_unbound"


@pytest.mark.parametrize("positions", ["", b"", "leaf", b"leaf"])
def test_a_string_is_not_a_collection_of_positions(
    positions: str | bytes,
) -> None:
    tree = build_tree(Pair())

    with pytest.raises(ConfigurationError) as info:
        _bind_all(
            _store(),
            tree,
            _RandomStreams(seed=1),
            SingleObjectiveProblemStub(),
            positions=cast(Any, positions),
        )

    assert info.value.code == "invalid_stream_position"
    with pytest.raises(ConfigurationError) as unbound:
        tree.root.rng
    assert unbound.value.code == "component_unbound"


def test_the_root_of_a_bound_tree_must_be_a_position() -> None:
    with pytest.raises(ConfigurationError) as info:
        _bind_all(
            _store(),
            build_tree(Leaf()),
            _RandomStreams(seed=1),
            SingleObjectiveProblemStub(),
            at=cast(Any, "branch"),
        )

    assert info.value.code == "invalid_stream_position"


def test_standalone_binds_for_the_block_and_unbinds_on_exit() -> None:
    root = Deep()
    problem = SingleObjectiveProblemStub()

    with _standalone(root, problem, seed=5) as streams:
        tree = build_tree(root)
        views = {id(tree[position].problem) for position in tree}
        assert len(views) == 1
        for position in tree:
            assert tree[position].rng is streams.stream(position)
            assert isinstance(tree[position].problem, ProblemView)

    for position in tree:
        with pytest.raises(ConfigurationError) as info:
            tree[position].rng
        assert info.value.code == "component_unbound"


def test_standalone_unbinds_when_the_body_raises() -> None:
    root = Pair()

    with (
        pytest.raises(RuntimeError),
        _standalone(root, SingleObjectiveProblemStub(), seed=5),
    ):
        raise RuntimeError("body")

    with pytest.raises(ConfigurationError) as info:
        root.first.rng
    assert info.value.code == "component_unbound"


def test_two_standalone_blocks_with_one_seed_draw_the_same_values() -> None:
    def draws() -> list[float]:
        root = Deep()
        with _standalone(root, SingleObjectiveProblemStub(), seed=41):
            return _draw(root.pair.first, 7)

    assert draws() == draws()


def test_an_unseeded_block_records_entropy_that_reproduces_its_draws() -> None:
    root = Deep()
    with _standalone(root, SingleObjectiveProblemStub()) as streams:
        drawn = _draw(root.pair.first, 6)
        entropy = streams.record()["entropy"]

    replay = Deep()
    with _standalone(replay, SingleObjectiveProblemStub(), seed=entropy):
        assert _draw(replay.pair.first, 6) == drawn

    other = Deep()
    with _standalone(other, SingleObjectiveProblemStub()):
        assert _draw(other.pair.first, 6) != drawn


def test_calls_inside_one_block_continue_the_same_stream() -> None:
    root = Drawing()
    with _standalone(root, SingleObjectiveProblemStub(), seed=13):
        drawn = root.draw_child(3) + root.draw_child(3)

    replay = Drawing()
    with _standalone(replay, SingleObjectiveProblemStub(), seed=13):
        assert _draw(replay.child, 6) == drawn


def test_standalone_refuses_a_bound_component_and_leaves_it_bound() -> None:
    root = Pair()
    streams = _RandomStreams(seed=21)
    _bind_all(_store(), build_tree(root), streams, SingleObjectiveProblemStub())

    with (
        pytest.raises(ConfigurationError) as info,
        _standalone(root, SingleObjectiveProblemStub(), seed=22),
    ):
        pass

    assert info.value.code == "component_already_bound"
    assert root.rng is streams.stream(Position.root())


def test_unseeded_vector_samples_draw_fresh_values_per_call() -> None:
    space = VectorSpace(dim=2, lb=[0.0, 0.0], ub=[1.0, 1.0])

    assert not np.array_equal(space.sample(4).array, space.sample(4).array)


def test_unseeded_permutation_samples_draw_fresh_values_per_call() -> None:
    space = PermutationSpace(6)

    assert not np.array_equal(space.sample(4).array, space.sample(4).array)


def test_unseeded_sequence_samples_draw_fresh_values_per_call() -> None:
    space = SequenceSpace(("a", "b", "c"), min_length=2, max_length=4)

    assert space.sample(6).sequences != space.sample(6).sequences


def test_a_seeded_generator_decides_a_vector_sample() -> None:
    lower, upper = np.array([-1.0, 0.0]), np.array([1.0, 4.0])
    space = VectorSpace(dim=2, lb=lower, ub=upper)
    expected_generator = np.random.default_rng(5)
    expected = expected_generator.uniform(lower, upper, size=(3, 2))
    generator = np.random.default_rng(5)

    batch = space.sample(3, generator)

    np.testing.assert_array_equal(batch.array, expected)
    assert generator.bit_generator.state == expected_generator.bit_generator.state


def test_a_seeded_generator_decides_a_permutation_sample() -> None:
    space = PermutationSpace(4)
    expected_generator = np.random.default_rng(7)
    expected = np.empty((3, 4), dtype=np.int64)
    for index in range(3):
        expected[index] = expected_generator.permutation(4)
    generator = np.random.default_rng(7)

    batch = space.sample(3, generator)

    np.testing.assert_array_equal(batch.array, expected)
    assert generator.bit_generator.state == expected_generator.bit_generator.state


def test_a_seeded_generator_decides_a_sequence_sample() -> None:
    alphabet = ("a", "b", "c")
    space = SequenceSpace(alphabet, min_length=1, max_length=3)
    expected_generator = np.random.default_rng(11)
    expected: list[tuple[object, ...]] = []
    for _ in range(5):
        length = int(expected_generator.integers(1, 4))
        indices = expected_generator.integers(0, len(alphabet), size=length)
        expected.append(tuple(alphabet[int(index)] for index in indices))
    generator = np.random.default_rng(11)

    batch = space.sample(5, generator)

    assert batch.sequences == tuple(expected)
    assert generator.bit_generator.state == expected_generator.bit_generator.state


def test_an_unseeded_sample_takes_its_generator_from_the_stream_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def generator() -> np.random.Generator:
        calls.append(1)
        return np.random.default_rng(0)

    monkeypatch.setattr(
        "saealib.execution._random_streams._standalone_generator", generator
    )

    VectorSpace(dim=2, lb=[0.0, 0.0], ub=[1.0, 1.0]).sample(2)
    PermutationSpace(3).sample(2)
    SequenceSpace(("a", "b"), min_length=1, max_length=2).sample(2)

    assert len(calls) == 3
