"""The generator an operator draws from.

An operator draws from the generator a run bound to it, so a call that is given
no generator of its own reads the reserved ``rng`` attribute of the component.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__: list[str] = []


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
