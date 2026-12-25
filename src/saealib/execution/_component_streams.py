"""Binding a component tree to the random streams of a run.

`_bind_tree` gives every component of a tree the generator of its position from
a run's stream table, so each component draws from a stream of its own.  A
caller that holds only a subtree names the absolute position of its root in the
run, and may bind a subset of its positions.

`_standalone` supplies the same objects to a component that no run owns: it
builds the tree below the component, binds it to fresh streams for the duration
of a ``with`` block, and closes those bindings on exit.  The block installs role
hooks of its own, so the candidate IDs a role call assigns start from the first
value of a fresh allocator.

Both are internal to the runtime.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from typing import Any, Protocol

import numpy as np

from saealib.component._bindings import (
    _already_bound,
    _BindingStore,
    _bound_elsewhere,
    _ExternalWrite,
    _stored_binding,
)
from saealib.component.base import Component
from saealib.component.boundary import _RoleHooks
from saealib.component.position import Position
from saealib.component.tree import ComponentTree, build_tree
from saealib.exceptions import ConfigurationError
from saealib.execution._random_streams import (
    _INVALID_STREAM_POSITION,
    _RandomStreams,
    _SeedInput,
)


class _StreamSource(Protocol):
    """A source that returns one generator per position."""

    def stream(
        self,
        position: Position,
        *,
        explicit_seed: _SeedInput | None = None,
    ) -> np.random.Generator: ...


def _absolute(root: Position, position: Position) -> Position:
    """Return the absolute position of ``position`` below ``root``."""
    return Position(*root.parts, *position.parts)


def _selected(
    tree: ComponentTree, positions: Iterable[Position] | None
) -> list[Position]:
    """Return the tree positions to bind, in canonical order."""
    if positions is None:
        return sorted(tree)
    if isinstance(positions, (str, bytes)):
        raise ConfigurationError(
            "Positions to bind must be given as Position values",
            code=_INVALID_STREAM_POSITION,
        )
    selected: set[Position] = set()
    for position in positions:
        if type(position) is not Position:
            raise ConfigurationError(
                "A position to bind must be a Position",
                code=_INVALID_STREAM_POSITION,
            )
        if position not in tree:
            raise ConfigurationError(
                f"{position} is not a position in this component tree",
                code=_INVALID_STREAM_POSITION,
            )
        selected.add(position)
    return sorted(selected)


def _bind_tree(
    store: _BindingStore,
    tree: ComponentTree,
    streams: _StreamSource,
    problems: Mapping[Position, object],
    *,
    at: Position = Position.root(),
    positions: Iterable[Position] | None = None,
    on_external_write: Callable[[_ExternalWrite], None] | None = None,
    notify_previous: bool = True,
    on_set_params: Callable[[Component, Mapping[str, Any]], None] | None = None,
    on_set_params_check: Callable[[], None] | None = None,
    on_pending: object | None = None,
    another_run: bool = True,
) -> None:
    """Bind components of ``tree`` to the stream of their absolute position.

    Parameters
    ----------
    store : _BindingStore
        Store of the run that receives the bindings.
    tree : ComponentTree
        Tree to bind, iterated in canonical position order.
    streams : _StreamSource
        Stream table of the run.
    problems : mapping of Position to object
        Problem each tree position is bound to.
    at : Position, optional
        Absolute position of the root of ``tree`` in the run.  A tree position
        is bound at ``at`` joined with it, and its stream is requested there.
    positions : iterable of Position, optional
        Tree-relative positions to bind.  Every position of the tree is bound
        when omitted.
    on_external_write : callable, optional
        Notifier of external writes, as accepted by `_BindingStore.bind`.
    notify_previous : bool, optional
        Whether the notifier is handed the value a write replaces, as accepted
        by `_BindingStore.bind`.
    on_set_params : callable, optional
        Capture hook of ``Component.set_params``, as accepted by
        `_BindingStore.bind`.
    on_set_params_check : callable, optional
        Check hook of ``Component.set_params``, as accepted by
        `_BindingStore.bind`.
    on_pending : object, optional
        Holder the ``pending`` view of a bound component asks for the run's
        held records, as accepted by `_BindingStore.bind`.
    another_run : bool, optional
        Whether such a holder is a run, named in the refusal of an already
        bound component.

    Raises
    ------
    ConfigurationError
        If ``at`` or a position of ``positions`` is not a usable tree position
        (``invalid_stream_position``), if an explicit seed of a component is not
        usable (``invalid_seed``), or if a selected component is bound to
        another store (``component_already_bound``); the refusal names the
        absolute position.

    Notes
    -----
    Everything that can fail happens before the first binding: the generators
    are requested from ``streams`` and every selected component is looked up
    against the other stores.  Binding replaces a binding the same store already
    holds and ends the writes recorded for it, so a failure part way through
    cannot be undone and must not happen.  Nothing runs a finalizer between the
    checks and the binds in this thread: the bindings this call replaces stay
    alive until the last binding is in place, and the cyclic collector is paused
    from the checks to the last binding.  The stream table and the binding store
    of a run are driven from one thread; the collector state is process-wide, so
    one thread binds at a time.
    """
    if type(at) is not Position:
        raise ConfigurationError(
            "The root position of a bound tree must be a Position",
            code=_INVALID_STREAM_POSITION,
        )
    planned: list[tuple[Position, Component, np.random.Generator, object]] = []
    for position in _selected(tree, positions):
        component = tree[position]
        absolute = _absolute(at, position)
        generator = streams.stream(absolute, explicit_seed=component.seed)
        bound_problem = problems[position]
        planned.append((absolute, component, generator, bound_problem))
    collecting = gc.isenabled()
    try:
        if collecting:
            gc.disable()
        for absolute, component, _, _ in planned:
            if _bound_elsewhere(store, component):
                raise _already_bound(component, absolute, another_run=another_run)
        replaced = [_stored_binding(store, component) for _, component, _, _ in planned]
        for absolute, component, generator, bound_problem in planned:
            store.bind(
                component,
                position=absolute,
                rng=generator,
                problem=bound_problem,
                on_external_write=on_external_write,
                notify_previous=notify_previous,
                on_set_params=on_set_params,
                on_set_params_check=on_set_params_check,
                pending=on_pending,
            )
    finally:
        if collecting:
            gc.enable()
    del replaced


@contextmanager
def _standalone(
    component: Component,
    problem: object,
    *,
    seed: _SeedInput | None = None,
) -> Generator[_RandomStreams]:
    """Bind one component and the tree below it to fresh streams for one block.

    Parameters
    ----------
    component : Component
        Component at the root of the tree to bind.
    problem : object
        Problem the block evaluates.
    seed : int, sequence of int, or None, optional
        Seed accepted by the shared seed rule.  ``None`` draws fresh entropy,
        which the yielded table records.

    Yields
    ------
    _RandomStreams
        The streams the block draws from.

    Raises
    ------
    ConfigurationError
        If a component of the tree is already bound to a run
        (``component_already_bound``); such a component stays bound to it.

    Notes
    -----
    The tree is bound once per block, so every call inside the block draws from
    the same streams.  The bindings are closed when the block ends, also when
    its body raises.  Two blocks with the same seed draw the same values.
    """
    tree = build_tree(component)
    streams = _RandomStreams(seed)
    store = _BindingStore(hooks=_RoleHooks())
    try:
        _bind_tree(store, tree, streams, {position: problem for position in tree})
        yield streams
    finally:
        store.close()
