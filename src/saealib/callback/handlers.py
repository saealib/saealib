"""Built-in callback handlers for common logging use cases."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from saealib.callback.events import GenerationStartEvent, _EventContext
from saealib.exceptions import ValidationError
from saealib.indicators import hypervolume
from saealib.result import (
    _default_front_indices,
    _selection_indices,
)

logger = logging.getLogger(__name__)


def _best_front_rows(archive: Any, problem: Any, direction: Any) -> np.ndarray:
    """Return the objective rows of the default best front."""
    del direction
    f = np.asarray(archive.get_array("f"), dtype=float)
    try:
        indices = _default_front_indices(archive, problem)
    except ValidationError:
        return f[:0]
    return f[indices]


def logging_generation(event: GenerationStartEvent) -> None:
    """
    Log the state at the start of each generation.

    For single-objective problems, logs the best objective value determined
    by the comparator. For multi-objective problems, logs the size of the
    first Pareto front and the per-objective value ranges of that front.  An
    optimization with no comparator logs only the generation and its
    evaluation count.

    Parameters
    ----------
    event : GenerationStartEvent
        The generation-start event.
    """
    if not logger.isEnabledFor(logging.INFO):
        return

    ctx: _EventContext = event.ctx
    if ctx.comparator is None:
        logger.info("Generation %d started. fe: %d", ctx.gen, ctx.fe)
        return

    archive = ctx.archive
    if len(archive) == 0:
        if ctx.n_obj == 1:
            logger.info(
                "Generation %d started. fe: %d. Best f: n/a",
                ctx.gen,
                ctx.fe,
            )
        else:
            logger.info(
                "Generation %d started. fe: %d. Front1 size: 0. n/a",
                ctx.gen,
                ctx.fe,
            )
        return
    if ctx.n_obj == 1:
        f = np.asarray(archive.get_array("f"), dtype=float)
        try:
            pool = _selection_indices(archive, ctx.problem)
        except ValidationError:
            best_f: Any = "n/a"
        else:
            scores = f[pool] @ np.asarray(ctx.problem.direction, dtype=float)
            best_f = f[pool[int(np.argmax(scores))]]
        logger.info(
            "Generation %d started. fe: %d. Best f: %s",
            ctx.gen,
            ctx.fe,
            best_f,
        )
    else:
        f_front1 = _best_front_rows(archive, ctx.problem, ctx.problem.direction)
        front1_size = len(f_front1)
        if front1_size > 0:
            f_min = np.min(f_front1, axis=0)
            f_max = np.max(f_front1, axis=0)
            ranges_str = ", ".join(
                f"f[{i}]=[{f_min[i]:.4g}, {f_max[i]:.4g}]" for i in range(ctx.n_obj)
            )
        else:
            ranges_str = "n/a"
        logger.info(
            "Generation %d started. fe: %d. Front1 size: %d. %s",
            ctx.gen,
            ctx.fe,
            front1_size,
            ranges_str,
        )


def logging_generation_hv(reference_point: np.ndarray):
    """
    Return a handler that logs the hypervolume per generation.

    Computes the hypervolume of the first Pareto front in the archive with
    respect to the given reference point. The front and reference are converted
    with the direction of the problem, so ``reference_point`` is given in raw
    objective space on the worse side of the front under that direction.

    Parameters
    ----------
    reference_point : np.ndarray
        Reference (nadir) point, shape (n_obj,). Each component should be
        strictly greater than the best achievable value per objective.

    Returns
    -------
    Callable[[GenerationStartEvent], None]
        A handler compatible with ``CallbackManager.register``.

    Examples
    --------
    >>> optimizer.cbmanager.register(
    ...     GenerationStartEvent,
    ...     logging_generation_hv(np.array([1.1, 1.1]))
    ... )
    """
    ref = np.asarray(reference_point, dtype=float)

    def _callback(event: GenerationStartEvent) -> None:
        if not logger.isEnabledFor(logging.INFO):
            return

        ctx: _EventContext = event.ctx
        if len(ctx.archive) == 0:
            return
        f_front1 = _best_front_rows(ctx.archive, ctx.problem, ctx.problem.direction)
        if not len(f_front1):
            return
        sign = -np.asarray(ctx.problem.direction, dtype=float)
        hv = hypervolume(f_front1 * sign, ref * sign)
        logger.info("Generation %d. fe: %d. HV: %.6g", ctx.gen, ctx.fe, hv)

    return _callback
