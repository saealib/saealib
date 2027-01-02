"""Child-allocation parts and roles for differential-evolution ensembles."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _positive_int
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.population import Population

_SADE_EPSILON = 0.01


def _checked_variant_indices(value: Any, count: int, n_variants: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValidationError(
            "variant_indices must be a one-dimensional integer array with one "
            "entry per child"
        )
    indices = array.astype(np.intp, copy=False)
    if indices.shape != (count,):
        raise ValidationError(
            "variant_indices must hold one value per offspring row; got "
            f"{len(indices)} for {count} offspring"
        )
    if len(indices) and (np.min(indices) < 0 or np.max(indices) >= n_variants):
        raise ValidationError(f"variant_indices must lie in [0, {n_variants})")
    return indices


class Allocation(Component):
    """Base class for how an ensemble shares parents among DE variants.

    An allocation chooses the parent row and variant of every child proposed
    in one generation and learns from the evaluated children.  The parent row
    may repeat when several variants try the same target.
    """

    @abstractmethod
    def pairs(
        self,
        population_size: int,
        n_variants: int,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the parent row and variant of every proposed child.

        Parameters
        ----------
        population_size : int
            Number of target parent rows available.
        n_variants : int
            Number of variants in the ensemble.
        rng : numpy.random.Generator
            Random stream of the differential-evolution run.

        Returns
        -------
        tuple of np.ndarray
            ``parent_indices`` and ``variant_indices``, each of shape
            ``(m,)``.
        """

    @abstractmethod
    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        variant_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Update the allocation from the children of one generation.

        Parameters
        ----------
        population : Population
            Parent population used to propose the children.
        offspring : Population
            Evaluated children received from feedback, in feedback order.
        parent_indices : np.ndarray
            Target parent row index for each child row.
        variant_indices : np.ndarray
            Variant row index for each child row.
        F : np.ndarray
            Scale factor carried by each child.
        CR : np.ndarray
            Crossover rate carried by each child.
        accepted : np.ndarray
            Boolean mask marking children present in the returned population.
        comparator : Comparator
            Comparator of the optimization run.
        """


register_role(
    Allocation,
    Role(
        name="allocation",
        methods=(
            RoleMethod(
                name="pairs",
                parameters=(
                    ParameterSpec("population_size"),
                    ParameterSpec("n_variants"),
                    ParameterSpec("rng", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the parent and variant index arrays of the children",
            ),
            RoleMethod(
                name="learn",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("offspring"),
                    ParameterSpec("parent_indices", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("variant_indices", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("F", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("CR", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("accepted", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="nothing; the allocation updates its own attributes",
            ),
        ),
    ),
)


def _checked_learn_shapes(
    population: Population,
    offspring: Population,
    parent_indices: Any,
    variant_indices: Any,
    F: Any,  # noqa: N803
    CR: Any,  # noqa: N803
    accepted: Any,
    n_variants: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(offspring)
    parents = np.asarray(parent_indices)
    if parents.ndim != 1 or parents.dtype.kind not in "iu":
        raise ValidationError(
            "parent_indices must be a one-dimensional integer array with one "
            "entry per child"
        )
    parent_array = parents.astype(np.intp, copy=False)
    if parent_array.shape != (count,):
        raise ValidationError(
            "parent_indices must hold one target index per offspring row; got "
            f"{len(parent_array)} for {count} offspring"
        )
    if len(parent_array) and (
        np.min(parent_array) < 0 or np.max(parent_array) >= len(population)
    ):
        raise ValidationError(f"parent_indices must lie in [0, {len(population)})")
    if n_variants is None:
        if len(np.asarray(variant_indices)) == 0:
            n_variants = 0
        else:
            raw = np.asarray(variant_indices)
            if raw.ndim != 1 or raw.dtype.kind not in "iu":
                raise ValidationError(
                    "variant_indices must be a one-dimensional integer array with "
                    "one entry per child"
                )
            n_variants = int(np.max(raw)) + 1
    variants = _checked_variant_indices(variant_indices, count, n_variants)
    f_values = np.asarray(F, dtype=float)
    cr_values = np.asarray(CR, dtype=float)
    accepted_values = np.asarray(accepted)
    if accepted_values.dtype.kind != "b":
        raise ValidationError("accepted must be a boolean mask")
    if f_values.shape != (count,):
        raise ValidationError("F must hold one value per offspring row")
    if cr_values.shape != (count,):
        raise ValidationError("CR must hold one value per offspring row")
    if accepted_values.shape != (count,):
        raise ValidationError("accepted must hold one value per offspring row")
    if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
        raise ValidationError("F values must be finite and non-negative")
    if (
        not np.all(np.isfinite(cr_values))
        or np.any(cr_values < 0.0)
        or np.any(cr_values > 1.0)
    ):
        raise ValidationError("CR values must be finite and in [0, 1]")
    return (
        parent_array,
        variants,
        f_values,
        cr_values.astype(float, copy=False),
        accepted_values,
    )


@register("algorithm.de.CoDEAllocation")
class CoDEAllocation(Allocation):
    """Give every parent one child from every variant, as composite DE does.

    For ``n`` parent rows and ``k`` variants the allocation returns ``n * k``
    pairs: variant ``0`` for all parents, then variant ``1`` for all parents,
    and so on.  Learning is a no-op because every variant is tried for every
    parent.  Attach :class:`~saealib.algorithm.de.CoDEControl` to each variant
    to draw the paper's random parameter pairing; user-provided variants keep
    their own bases, crossovers, and controls unchanged.
    """

    def __init__(self) -> None:
        pass

    def pairs(
        self,
        population_size: int,
        n_variants: int,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return every parent row paired with every variant."""
        del rng
        count = _positive_int("population_size", population_size)
        variants = _positive_int("n_variants", n_variants)
        parents = np.tile(np.arange(count, dtype=np.int64), variants)
        indices = np.repeat(np.arange(variants, dtype=np.int64), count)
        return parents, indices

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        variant_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Validate the learning input; no variant weights change."""
        del comparator
        raw_variants = np.asarray(variant_indices)
        n_variants = None
        if (
            raw_variants.ndim == 1
            and raw_variants.dtype.kind in "iu"
            and len(raw_variants)
        ):
            n_variants = int(np.max(raw_variants)) + 1
        _checked_learn_shapes(
            population,
            offspring,
            parent_indices,
            variant_indices,
            F,
            CR,
            accepted,
            n_variants,
        )


@register("algorithm.de.SaDEAllocation")
class SaDEAllocation(Allocation):
    """Share parents among variants by recent success, as SaDE does.

    Each generation assigns one variant to every parent.  During the first
    ``learning_period`` generations the variants are equally likely.  After
    that, each variant's probability follows its success rate over the last
    ``learning_period`` generations, with a small floor of ``0.01`` so no
    variant loses all chance of being selected.

    Parameters
    ----------
    learning_period : int, optional
        Positive number of generations kept in the success and failure
        history. Default is ``50``.

    Notes
    -----
    A success is a child present in the returned population.  The probability
    for the generation after a full learning period is computed from the
    recorded success and failure counts of the history window.
    """

    def __init__(self, learning_period: int = 50) -> None:
        self.learning_period = _positive_int("learning_period", learning_period)
        self._history: list[tuple[np.ndarray, np.ndarray]] = []
        self._probabilities: np.ndarray | None = None

    def _learned_variant_count(self) -> int | None:
        return None if self._probabilities is None else len(self._probabilities)

    def _initial_probabilities(self, n_variants: int) -> np.ndarray:
        if self._probabilities is None:
            self._probabilities = np.full(n_variants, 1.0 / n_variants, dtype=float)
        elif len(self._probabilities) != n_variants:
            raise ValidationError(
                "SaDEAllocation was learned with "
                f"{len(self._probabilities)} variants, not {n_variants}"
            )
        return self._probabilities

    def pairs(
        self,
        population_size: int,
        n_variants: int,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assign one variant to each parent with stochastic universal selection."""
        count = _positive_int("population_size", population_size)
        variants = _positive_int("n_variants", n_variants)
        probabilities = self._initial_probabilities(variants)
        start = np.asarray(rng.random(), dtype=float)
        if (
            start.ndim != 0
            or not np.isfinite(float(start))
            or float(start) < 0.0
            or float(start) >= 1.0
        ):
            raise ValidationError(
                "the random generator returned an invalid selection pointer"
            )
        points = (float(start) + np.arange(count, dtype=float)) / float(count)
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0
        choices = np.searchsorted(cumulative, points, side="right")
        choices = np.minimum(choices, variants - 1).astype(np.intp)
        if choices.shape != (count,):
            raise ValidationError(
                "the random generator returned an unexpected number of variants"
            )
        if len(choices) and (np.min(choices) < 0 or np.max(choices) >= variants):
            raise ValidationError("the random generator returned an invalid variant")
        keys = np.asarray(rng.random(count), dtype=float)
        if (
            keys.shape != (count,)
            or not np.all(np.isfinite(keys))
            or np.any(keys < 0.0)
            or np.any(keys > 1.0)
        ):
            raise ValidationError(
                "the random generator returned invalid variant ordering keys"
            )
        order = np.argsort(keys, kind="stable")
        randomized = choices[order]
        parents = np.arange(count, dtype=np.int64)
        return parents, randomized.astype(np.int64, copy=False)

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        variant_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Record success and failure counts and update probabilities after LP."""
        del comparator
        count = len(offspring)
        if self._probabilities is not None:
            n_variants = len(self._probabilities)
        elif count:
            raw = np.asarray(variant_indices)
            if raw.ndim != 1 or raw.dtype.kind not in "iu":
                raise ValidationError(
                    "variant_indices must be a one-dimensional integer array with "
                    "one entry per child"
                )
            n_variants = int(np.max(raw)) + 1
        else:
            return
        (
            _,
            variants,
            _,
            _,
            accepted_values,
        ) = _checked_learn_shapes(
            population,
            offspring,
            parent_indices,
            variant_indices,
            F,
            CR,
            accepted,
            n_variants,
        )
        if self._probabilities is None:
            self._initial_probabilities(n_variants)
        successes = np.bincount(variants[accepted_values], minlength=n_variants).astype(
            float
        )
        failures = np.bincount(variants[~accepted_values], minlength=n_variants).astype(
            float
        )
        self._history.append((successes, failures))
        if len(self._history) > self.learning_period:
            self._history.pop(0)
        if len(self._history) < self.learning_period:
            return
        total_success = np.sum([entry[0] for entry in self._history], axis=0)
        total_failure = np.sum([entry[1] for entry in self._history], axis=0)
        trials = total_success + total_failure
        rates = np.divide(
            total_success,
            trials,
            out=np.zeros(n_variants, dtype=float),
            where=trials > 0.0,
        )
        adjusted = rates + _SADE_EPSILON
        self._probabilities = adjusted / float(np.sum(adjusted))


__all__ = [
    "Allocation",
    "CoDEAllocation",
    "SaDEAllocation",
]
