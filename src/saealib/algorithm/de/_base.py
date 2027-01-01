"""Differential-evolution donor (base vector) policies."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from saealib._argument_checks import _positive_probability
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


def _checked_population_size(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError("the population must have at least one row")
    if int(value) < 1:
        raise ValidationError("the population must have at least one row")
    return int(value)


def _distinct_indices(
    rng: np.random.Generator,
    population_size: int,
    target_indices: np.ndarray,
    count: int,
) -> np.ndarray:
    """Return ``count`` distinct rows per target, none equal to the target."""
    size = _checked_population_size(population_size)
    available = size - 1
    if count > available:
        raise ValidationError(
            f"differential evolution needs at least {count + 1} population rows "
            f"for {count} distinct donor rows per target, and the population has "
            f"{size}"
        )
    targets = np.asarray(target_indices, dtype=np.intp)
    if targets.ndim != 1:
        raise ValidationError("target_indices must be one-dimensional")
    if len(targets) and (targets.min() < 0 or targets.max() >= size):
        raise ValidationError(f"target_indices must lie in [0, {size})")
    if count == 0:
        return np.empty((len(targets), 0), dtype=np.intp)
    result = np.empty((len(targets), count), dtype=np.intp)
    for row, target in enumerate(targets):
        draws = np.asarray(
            rng.choice(available, size=count, replace=False), dtype=np.intp
        )
        if draws.shape != (count,):
            raise ValidationError(
                "the random generator returned an unexpected number of parent indices"
            )
        result[row] = np.where(draws < target, draws, draws + 1)
    return result


def _checked_scale(scale: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(scale, dtype=float)
    if values.shape != (count,):
        raise ValidationError(
            f"F must hold one scale factor per target; expected ({count},), got "
            f"{values.shape}"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValidationError("F must hold finite non-negative scale factors")
    return values


def _ranking_array(ranking: np.ndarray, population_size: int) -> np.ndarray:
    order = np.asarray(ranking, dtype=np.intp)
    if order.shape != (population_size,) or not np.array_equal(
        np.sort(order), np.arange(population_size)
    ):
        raise ValidationError(
            "ranking must be a permutation of the population row indices"
        )
    return order


def _difference_sum(
    x: np.ndarray,
    indices: np.ndarray,
    n_differences: int,
) -> np.ndarray:
    if indices.ndim != 2 or indices.shape[1] < 2 * n_differences:
        raise ValidationError(
            "the base policy needs two difference rows for each difference pair"
        )
    total = np.zeros((indices.shape[0], x.shape[1]), dtype=float)
    for pair in range(n_differences):
        left = indices[:, 2 * pair]
        right = indices[:, 2 * pair + 1]
        total += x[left] - x[right]
    return total


class Base(Component):
    """Base vector and difference rule of differential evolution.

    A base policy chooses the donor vector for every target row.  The row is
    built from population values, the per-target scale ``F``, and, where the
    policy needs it, the population ranking and the replaced archive.  The
    returned donor has shape ``(len(target_indices), dim)``.
    """

    @abstractmethod
    def donor(
        self,
        x: np.ndarray,
        target_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        *,
        ranking: np.ndarray,
        archive: np.ndarray,
        n_differences: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return one donor vector per target row.

        Parameters
        ----------
        x : np.ndarray
            Working population design values, shape ``(n, dim)``.
        target_indices : np.ndarray
            Row indices of the target vectors, shape ``(m,)``.
        F : np.ndarray
            Per-target scale factors, shape ``(m,)``.
        ranking : np.ndarray
            Population row indices ordered from best to worst, shape ``(n,)``.
        archive : np.ndarray
            Design values of replaced parents, shape ``(k, dim)``.
        n_differences : int
            Number of difference pairs summed into the donor.
        rng : np.random.Generator
            Random stream of the differential-evolution run.

        Returns
        -------
        np.ndarray
            Donor vectors, shape ``(m, dim)``.
        """


register_role(
    Base,
    Role(
        name="base",
        methods=(
            RoleMethod(
                name="donor",
                parameters=(
                    ParameterSpec("x"),
                    ParameterSpec("target_indices"),
                    ParameterSpec("F"),
                    ParameterSpec("ranking", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("archive", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("n_differences", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("rng", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the donor vectors, one per target row",
            ),
        ),
    ),
)


@register("algorithm.de.RandomBase")
class RandomBase(Base):
    """Random base donor ``x_r0 + F * sum(x_r1 - x_r2)``.

    Every target draws all base and difference rows as distinct population rows
    different from the target.
    """

    def __init__(self) -> None:
        pass

    def donor(
        self,
        x: np.ndarray,
        target_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        *,
        ranking: np.ndarray,
        archive: np.ndarray,
        n_differences: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return random-base donors for the target rows."""
        del ranking, archive
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        scale = _checked_scale(F, len(targets))
        count = 2 * int(n_differences) + 1
        drawn = _distinct_indices(rng, len(values), targets, count)
        base = values[drawn[:, 0]]
        differences = _difference_sum(values, drawn[:, 1:], int(n_differences))
        return base + scale[:, np.newaxis] * differences


@register("algorithm.de.BestBase")
class BestBase(Base):
    """Best-so-far base donor ``x_best + F * sum(x_r1 - x_r2)``."""

    def __init__(self) -> None:
        pass

    def donor(
        self,
        x: np.ndarray,
        target_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        *,
        ranking: np.ndarray,
        archive: np.ndarray,
        n_differences: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return best-base donors for the target rows."""
        del archive
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        scale = _checked_scale(F, len(targets))
        order = _ranking_array(ranking, len(values))
        drawn = _distinct_indices(rng, len(values), targets, 2 * int(n_differences))
        differences = _difference_sum(values, drawn, int(n_differences))
        best = values[order[0]]
        return best + scale[:, np.newaxis] * differences


@register("algorithm.de.CurrentToBestBase")
class CurrentToBestBase(Base):
    """Current-to-best base donor ``x_i + F * (x_best - x_i + sum(x_r1 - x_r2))``."""

    def __init__(self) -> None:
        pass

    def donor(
        self,
        x: np.ndarray,
        target_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        *,
        ranking: np.ndarray,
        archive: np.ndarray,
        n_differences: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return current-to-best donors for the target rows."""
        del archive
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        scale = _checked_scale(F, len(targets))
        order = _ranking_array(ranking, len(values))
        drawn = _distinct_indices(rng, len(values), targets, 2 * int(n_differences))
        differences = _difference_sum(values, drawn, int(n_differences))
        current = values[targets]
        best = values[order[0]]
        return current + scale[:, np.newaxis] * (best - current + differences)


@register("algorithm.de.CurrentToPBestBase")
class CurrentToPBestBase(Base):
    """Current-to-p-best base donor using a random top-``p`` row per target.

    Parameters
    ----------
    p : float, optional
        Fraction of the ranked population from which the p-best row is drawn.
        Default is ``0.1``.
    """

    def __init__(self, p: float = 0.1) -> None:
        self.p = _positive_probability("p", p)

    def donor(
        self,
        x: np.ndarray,
        target_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        *,
        ranking: np.ndarray,
        archive: np.ndarray,
        n_differences: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return current-to-p-best donors for the target rows."""
        del archive
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        scale = _checked_scale(F, len(targets))
        order = _ranking_array(ranking, len(values))
        drawn = _distinct_indices(rng, len(values), targets, 2 * int(n_differences))
        differences = _difference_sum(values, drawn, int(n_differences))
        top = max(1, int(self.p * len(values)))
        choices = np.asarray(rng.integers(0, top, size=len(targets)), dtype=np.intp)
        if (
            choices.shape != (len(targets),)
            or np.any(choices < 0)
            or np.any(choices >= top)
        ):
            raise ValidationError(
                "the random generator returned an invalid p-best choice"
            )
        pbest = values[order[choices]]
        current = values[targets]
        return current + scale[:, np.newaxis] * (pbest - current + differences)


__all__ = [
    "Base",
    "BestBase",
    "CurrentToBestBase",
    "CurrentToPBestBase",
    "RandomBase",
]
