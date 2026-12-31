"""Private random helpers shared by operators, DEAP adapters, and acquisitions."""

from __future__ import annotations

import random
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np

__all__: list[str] = []


def _is_python_random(value: Any) -> bool:
    """Return whether ``value`` is Python's standard ``random.Random`` instance."""
    return isinstance(value, random.Random)


def _operator_rng(
    operator: Any, rng: np.random.Generator | None
) -> np.random.Generator:
    """Return the generator an operator call draws from.

    Parameters
    ----------
    operator : object
        Operator whose ``rng`` a run binds.
    rng : numpy.random.Generator or None
        Generator the caller passed, or ``None`` to draw from the generator the
        run bound to the operator.

    Returns
    -------
    numpy.random.Generator
        The generator to draw from.

    Raises
    ------
    ConfigurationError
        If no generator is passed and no run bound the operator; the code is
        ``component_unbound``.
    """
    return operator.rng if rng is None else rng


@contextmanager
def seeded_global_random(rng: np.random.Generator) -> Generator[None]:
    """Temporarily seed Python's global ``random`` module from ``rng``.

    Parameters
    ----------
    rng : np.random.Generator
        saealib's own random number generator. A single integer seed is
        drawn from it (consuming exactly one draw from ``rng``) to seed a
        fresh ``random.Random`` state.

    Notes
    -----
    This swaps ``random``'s state -- which is process-global, not
    thread-local -- for the duration of the ``with`` block, and restores the
    previous state in a ``finally`` clause so restoration happens even if
    the wrapped call raises. **This is a process-global mutation and is not
    safe under concurrent or multi-threaded use**: two threads racing
    through this context manager can observe, or clobber, each other's
    seeded state.
    """
    saved_state = random.getstate()
    seed = int(rng.integers(0, 2**32))
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(saved_state)


@contextmanager
def seeded_global_numpy_random(rng: np.random.Generator) -> Generator[None]:
    """Temporarily seed numpy's legacy global RNG (``numpy.random``) from ``rng``.

    Parameters
    ----------
    rng : np.random.Generator
        saealib's own random number generator. A single integer seed is
        drawn from it (consuming exactly one draw from ``rng``) to seed
        numpy's legacy global RNG singleton via ``numpy.random.seed``.

    Notes
    -----
    ``deap.cma.Strategy.generate()`` calls ``numpy.random.standard_normal``
    directly -- i.e. numpy's legacy global RNG singleton, not an injectable
    ``Generator`` and not Python's ``random`` module (see
    :func:`seeded_global_random` for that case). This swaps
    ``numpy.random``'s global state for the duration of the ``with`` block via
    ``numpy.random.get_state()``/``set_state()``, and restores the previous
    state in a ``finally`` clause so restoration happens even if the wrapped
    call raises. **This is a process-global mutation and is not safe under
    concurrent or multi-threaded use**: two threads racing through this
    context manager can observe, or clobber, each other's seeded state.
    """
    # Deliberate use of numpy's legacy global RNG (not np.random.Generator):
    # this bridges DEAP's own use of that same legacy singleton, which is the
    # whole point of this helper -- see the Notes above.
    saved_state = np.random.get_state()  # noqa: NPY002
    seed = int(rng.integers(0, 2**32))
    np.random.seed(seed)  # noqa: NPY002
    try:
        yield
    finally:
        np.random.set_state(saved_state)  # noqa: NPY002
