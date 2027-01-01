"""Adapter for registered DEAP mutation callables."""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import Any, Protocol

import numpy as np

from saealib._argument_checks import _probability
from saealib._bounds import _clip_finite
from saealib._external import _external_settings
from saealib._public_module import _publish_public_module
from saealib._rng import _operator_rng, seeded_global_random
from saealib.exceptions import ValidationError
from saealib.mutation._mutation import Mutation


class _DeapMutationLike(Protocol):
    """Structural interface of a registered DEAP mutation callable."""

    def __call__(self, individual: MutableSequence[float]) -> tuple[object]: ...


class Deap(Mutation):
    """
    Wrap a registered DEAP mutation callable.

    Parameters
    ----------
    operator : callable
        DEAP callable with its hyperparameters and bounds already bound.
    prob : float, optional
        Individual-level mutation probability, by default 1.0.

    Notes
    -----
    The adapter supports fixed-length numeric mutable sequences only. GP
    trees, variable-length and permutation genomes, and custom DEAP creator
    classes are outside its scope. The callable owns its hyperparameters and
    bounds. ``mutate_range`` supplies finite bounds for clipping gated inputs
    before the callable; returned children are left as produced for the
    optimizer repair and final projection at the ask exit. Ungated rows keep
    their original values. DEAP mutates its arguments in place, so the adapter
    passes fresh list copies and uses one Python ``random`` bridge for all
    gated rows.
    """

    def __init__(self, operator: _DeapMutationLike, *, prob: float = 1.0) -> None:
        try:
            import deap as _deap

            del _deap
        except ImportError as exc:
            raise ImportError(
                "mutation.Deap requires DEAP; install it with "
                "pip install 'saealib[deap]'"
            ) from exc
        self.operator = operator
        self.prob = _probability("prob", prob)
        self.prob_var = None

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "operator":
            return None
        return _external_settings(value), None

    def mutate_batch(
        self,
        candidates_batch: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply the DEAP callable to each row selected by ``prob``.

        Parameters
        ----------
        candidates_batch : numpy.ndarray
            Candidate individuals with shape ``(n, dim)``.
        mutate_range : tuple
            Tuple of (lower_bound, upper_bound) used to clip gated inputs to
            finite bounds. Returned children are not clipped and ungated rows
            are left unchanged.
        rng : numpy.random.Generator or None, optional
            Source of gate draws and the bridged DEAP seed. ``None`` uses the
            generator the run bound to the operator.

        Returns
        -------
        numpy.ndarray
            Mutated candidates with shape ``(n, dim)``.
        """
        rng = _operator_rng(self, rng)
        try:
            candidates = np.asarray(candidates_batch, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError("mutation.Deap candidates must be numeric.") from exc
        if candidates.ndim != 2:
            raise ValidationError("mutation.Deap expects shape (n, dim).")
        n, dim = candidates.shape
        result = candidates.copy()
        gated = rng.random(n) < self.prob
        if not np.any(gated):
            return result
        selected = _clip_finite(candidates[gated], mutate_range)
        with seeded_global_random(rng):
            for row, i in enumerate(np.flatnonzero(gated)):
                result[i] = self._validate_result(
                    self.operator(selected[row].tolist()), dim
                )
        return result

    @staticmethod
    def _validate_result(result: object, dim: int) -> np.ndarray:
        """Validate and coerce the individual returned by DEAP."""
        if not isinstance(result, tuple) or len(result) != 1:
            raise ValidationError("mutation.Deap operator must return a 1-tuple.")
        try:
            individual = np.asarray(result[0], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "mutation.Deap returned a non-numeric individual."
            ) from exc
        if individual.shape != (dim,):
            raise ValidationError(
                "mutation.Deap returned an individual with the wrong shape."
            )
        return individual


_publish_public_module("saealib.mutation", [Deap])
