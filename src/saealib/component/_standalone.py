"""Bind a component and its children for use outside a run."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from saealib._component_names import _component_name

__all__ = ["standalone"]


class _SingleGenerator:
    """Supply the generator of a standalone block to its components."""

    __slots__ = ("_generator",)

    def __init__(self, generator: Any) -> None:
        self._generator = generator

    def stream(self, position: Any, *, explicit_seed: Any = None) -> Any:
        """Return the generator of one position, honouring its explicit seed."""
        del position
        if explicit_seed is not None:
            from saealib.execution._random_streams import _explicit_generator

            return _explicit_generator(explicit_seed)
        return self._generator


@contextmanager
def standalone(
    component: Any,
    *,
    problem: Any = None,
    rng: Any = None,
    fe: int = 0,
    gen: int = 0,
    step: int = 0,
    decision_count: int = 0,
    max_fe: int | None = None,
    shared: dict[str, Any] | None = None,
) -> Generator[Any]:
    """Use a component and its children outside a run.

    The block binds ``component`` and every component below it to the given
    problem and generator, yields ``component``, and unbinds all of them when
    the block ends, including when the body raises or binding fails.  A
    component that is already bound, by a run or by another ``standalone``
    block, is refused before anything is bound.  A component with an explicit
    ``seed`` draws from a fresh generator of that seed whatever ``rng`` is;
    every other component draws from ``rng``, or one fresh standalone
    generator when ``rng`` is omitted.

    Parameters
    ----------
    component : Component
        Component at the root of the tree to bind.
    problem : Problem or None, optional
        Problem the components read as ``self.problem``.  Without one, reading
        ``self.problem`` raises ``ConfigurationError`` with code
        ``component_unbound``.
    rng : numpy.random.Generator or None, optional
        Generator the components without an explicit ``seed`` read as
        ``self.rng``.  ``None`` draws one fresh standalone generator.  A
        component with an explicit ``seed`` gets a fresh generator from that
        seed instead, whatever ``rng`` is.
    fe : int, optional
        Evaluation count the components read as ``self.progress.fe``.
    gen : int, optional
        Finished generation count the components read as ``self.progress.gen``.
        The counters of a block stay as given; while a strategy with inner
        generations runs, its finished inner generations are added to
        ``gen``.  ``GenerationBased.propose`` starts again from the
        given ``gen``; an overridden ``propose`` that reads
        ``self.progress.gen`` before it calls ``super().propose()`` still sees
        the finished inner generations of the preceding proposal in the same
        block.  Open a new block for each step; runs are not affected.
    step : int, optional
        Step number the components read as ``self.progress.step``.
    decision_count : int, optional
        Decision count the components read as ``self.progress.decision_count``.
    max_fe : int or None, optional
        Evaluation bound the components read as ``self.progress.max_fe``.
        ``None`` leaves it unknown, so reading ``max_fe`` or ``ratio`` raises
        ``ConfigurationError`` with code ``unknown_max_fe``.
    shared : dict of str to object or None, optional
        Values the components read and write as ``self.shared``.  Arrays are
        copied and handed out read-only, so write a new array as
        ``self.shared["v"] = self.shared["v"] + 1``; writes last until the block
        ends and leave the caller's mapping and arrays unchanged.

    Yields
    ------
    Component
        The bound ``component``.

    Raises
    ------
    ValidationError
        If ``rng`` is neither ``None`` nor a ``numpy.random.Generator``, or
        ``shared`` is not a dict of non-empty names to supported values.
    ConfigurationError
        If a component of the tree is already bound
        (``component_already_bound``), or if an explicit ``seed`` is unusable
        (``invalid_seed``).

    Examples
    --------
    >>> import numpy as np
    >>> import saealib as sl
    >>> ga = sl.algorithm.GA(
    ...     sl.crossover.SBX(prob=0.9, eta=15),
    ...     sl.mutation.Polynomial(eta=20),
    ...     sl.parent_selection.Tournament(2),
    ...     sl.survivor_selection.Truncation(),
    ... )
    >>> bounds = (np.full(2, -1.0), np.full(2, 1.0))
    >>> with sl.standalone(ga, rng=np.random.default_rng(0), fe=8, gen=3):
    ...     children = ga.mutation.mutate_batch(
    ...         np.zeros((4, 2)), bounds, rng=np.random.default_rng(1)
    ...     )
    ...     counters = ga.mutation.progress
    """
    import numpy as np

    from saealib.component._bindings import _BindingStore, _TrialJournal
    from saealib.component._shared import _shared_values, _SharedView
    from saealib.component.boundary import _RoleHooks
    from saealib.component.tree import build_tree
    from saealib.exceptions import ValidationError
    from saealib.execution._component_streams import _bind_tree
    from saealib.execution._random_streams import _standalone_generator
    from saealib.problem.problem import _hard_max_fe_value
    from saealib.strategy._types import Progress

    if rng is not None and not isinstance(rng, np.random.Generator):
        raise ValidationError(
            f"rng must be a numpy.random.Generator or None, not {_component_name(rng)}"
        )
    max_fe = _hard_max_fe_value(max_fe)
    values = _shared_values(shared)

    finished_inner = 0

    def progress_at(position: Any) -> Any:
        del position
        return Progress(
            step=step,
            fe=fe,
            decision_count=decision_count,
            gen=gen + finished_inner,
            _max_fe=max_fe,
        )

    def finished_inner_generations_at(position: Any, count: int) -> None:
        del position
        nonlocal finished_inner
        finished_inner = count

    from saealib.component._archives import AccessVersions

    versions = AccessVersions()
    hooks = _RoleHooks(journal=_TrialJournal(), standalone=True)
    hooks.progress_at = progress_at
    hooks.finished_inner_generations_at = finished_inner_generations_at
    hooks.shared_at = lambda position, part: _SharedView(
        values, part, lambda: hooks.journal, versions
    )
    generator = _standalone_generator() if rng is None else rng
    store = _BindingStore(hooks=hooks)
    saved_directions: list[tuple[Any, bool, Any]] = []
    try:
        tree = build_tree(component)
        saved_directions = _remembered_directions(tree)
        _bind_tree(
            store,
            tree,
            _SingleGenerator(generator),
            {position: problem for position in tree},
            another_run=False,
        )
        yield component
    finally:
        try:
            store.close()
        finally:
            _restore_directions(saved_directions)


def _remembered_directions(tree: Any) -> list[tuple[Any, bool, Any]]:
    """Return the remembered directions of the tree's directed components."""
    from saealib.component._direction import _Directed

    saved: list[tuple[Any, bool, Any]] = []
    for position in tree:
        component = tree[position]
        if isinstance(component, _Directed):
            attributes = vars(component)
            had = "_last_direction" in attributes
            saved.append((component, had, attributes.get("_last_direction")))
    return saved


def _restore_directions(saved: list[tuple[Any, bool, Any]]) -> None:
    """Put every remembered direction back to its value at entry to the block."""
    for component, had, value in saved:
        attributes = vars(component)
        if had:
            attributes["_last_direction"] = value
        else:
            attributes.pop("_last_direction", None)
