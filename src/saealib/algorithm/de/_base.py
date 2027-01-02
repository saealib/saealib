"""Differential-evolution donor (base vector) policies."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from saealib._argument_checks import _positive_int, _positive_probability
from saealib.algorithm.de._helpers import _checked_bool
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError, ValidationError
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
    if len(targets) and (np.min(targets) < 0 or np.max(targets) >= size):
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
    raw = np.asarray(ranking)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValidationError(
            "ranking must be a one-dimensional integer permutation of the "
            "population row indices"
        )
    order = raw.astype(np.intp, copy=False)
    if order.shape != (population_size,) or not np.array_equal(
        np.sort(order), np.arange(population_size)
    ):
        raise ValidationError(
            "ranking must be a permutation of the population row indices"
        )
    return order


def _checked_archive(archive: np.ndarray, dim: int) -> np.ndarray:
    values = np.asarray(archive, dtype=float)
    if values.size == 0:
        return np.empty((0, dim), dtype=float)
    if values.ndim != 2 or values.shape[1] != dim:
        raise ValidationError(f"archive must have shape (k, {dim}); got {values.shape}")
    return values


def _difference_sum_with_archive(
    x: np.ndarray,
    archive: np.ndarray,
    indices: np.ndarray,
    n_differences: int,
) -> np.ndarray:
    population_size = len(x)
    total = np.zeros((indices.shape[0], x.shape[1]), dtype=float)
    for pair in range(n_differences):
        left = x[indices[:, 2 * pair]]
        right_indices = indices[:, 2 * pair + 1]
        right = np.empty_like(left)
        in_population = right_indices < population_size
        if np.any(in_population):
            right[in_population] = x[right_indices[in_population]]
        if np.any(~in_population):
            right[~in_population] = archive[
                right_indices[~in_population] - population_size
            ]
        total += left - right
    return total


def _current_to_pbest_indices(
    rng: np.random.Generator,
    population_size: int,
    archive_size: int,
    targets: np.ndarray,
    n_differences: int,
) -> np.ndarray:
    size = _checked_population_size(population_size)
    universe = size + archive_size
    required_population = n_differences + 1
    required_universe = 2 * n_differences + 1
    if size < required_population or universe < required_universe:
        raise ValidationError(
            "differential evolution needs at least "
            f"{required_population} population rows and {required_universe} "
            "distinct donor rows across the population and archive for "
            f"{n_differences} difference pair(s); the population has {size} rows "
            f"and the archive has {archive_size}"
        )
    result = np.empty((len(targets), 2 * n_differences), dtype=np.intp)
    for row, target in enumerate(targets):
        target_int = int(target)
        population_rows = np.asarray(
            [index for index in range(size) if index != target_int],
            dtype=np.intp,
        )
        r1_draws = np.asarray(
            rng.choice(len(population_rows), size=n_differences, replace=False),
            dtype=np.intp,
        )
        if r1_draws.shape != (n_differences,):
            raise ValidationError(
                "the random generator returned an unexpected number of parent indices"
            )
        if len(r1_draws) and (
            np.min(r1_draws) < 0 or np.max(r1_draws) >= len(population_rows)
        ):
            raise ValidationError(
                "the random generator returned an invalid parent index"
            )
        r1 = population_rows[r1_draws]
        used = {target_int, *(int(value) for value in r1)}
        union_rows = np.asarray(
            [index for index in range(universe) if index not in used],
            dtype=np.intp,
        )
        r2_draws = np.asarray(
            rng.choice(len(union_rows), size=n_differences, replace=False),
            dtype=np.intp,
        )
        if r2_draws.shape != (n_differences,):
            raise ValidationError(
                "the random generator returned an unexpected number of donor indices"
            )
        if len(r2_draws) and (
            np.min(r2_draws) < 0 or np.max(r2_draws) >= len(union_rows)
        ):
            raise ValidationError(
                "the random generator returned an invalid donor index"
            )
        result[row, 0::2] = r1
        result[row, 1::2] = union_rows[r2_draws]
    return result


def _random_p_values(
    population_size: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    lower = min(2.0 / population_size, 0.2)
    draws = np.asarray(rng.random(count), dtype=float)
    if draws.shape != (count,):
        raise ValidationError(
            "the random generator returned an unexpected number of uniforms"
        )
    if not np.all(np.isfinite(draws)) or np.any(draws < 0.0) or np.any(draws > 1.0):
        raise ValidationError("the random generator returned a value outside [0, 1]")
    return lower + (0.2 - lower) * draws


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

    def minimum_population(self, n_differences: int) -> int:
        """Return the minimum number of population rows this policy needs.

        Parameters
        ----------
        n_differences : int
            Number of difference pairs requested by the variant.

        Returns
        -------
        int
            Smallest positive population size the donor policy can sample from.
            The base declaration is ``1``; override it when the policy needs
            more rows so ``DE`` and ``EnsembleDE`` refuse an impossible
            population size before a run.
        """
        del n_differences
        return 1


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

    Parameters
    ----------
    first_scale_random : bool, optional
        When true, scale the first difference pair by an independent uniform
        draw from ``[0, 1]`` for each target and scale remaining pairs by ``F``.
        Default is ``False``.
    """

    def __init__(self, first_scale_random: bool = False) -> None:
        self.first_scale_random = _checked_bool(
            "first_scale_random", first_scale_random
        )

    def minimum_population(self, n_differences: int) -> int:
        return 2 * int(n_differences) + 2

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
        if self.first_scale_random:
            first_scales = np.asarray(rng.random(len(targets)), dtype=float)
            if (
                first_scales.shape != (len(targets),)
                or not np.all(np.isfinite(first_scales))
                or np.any(first_scales < 0.0)
                or np.any(first_scales > 1.0)
            ):
                raise ValidationError(
                    "the random generator returned an invalid first difference scale"
                )
        else:
            first_scales = None
        count = 2 * int(n_differences) + 1
        drawn = _distinct_indices(rng, len(values), targets, count)
        base = values[drawn[:, 0]]
        if first_scales is None:
            differences = _difference_sum(values, drawn[:, 1:], int(n_differences))
            return base + scale[:, np.newaxis] * differences
        if int(n_differences) < 1:
            raise ValidationError(
                "random first difference scaling needs at least one difference pair"
            )
        first_pair = values[drawn[:, 1]] - values[drawn[:, 2]]
        differences = first_scales[:, np.newaxis] * first_pair
        if int(n_differences) > 1:
            differences += scale[:, np.newaxis] * _difference_sum(
                values, drawn[:, 3:], int(n_differences) - 1
            )
        return base + differences


@register("algorithm.de.RandomToBestBase")
class RandomToBestBase(Base):
    """Random-to-best donor ``x_r0 + F * (x_best - x_r0 + sum(x_r1 - x_r2))``.

    Every target draws the base row and every difference row as distinct
    population rows different from the target.  The best row comes from the
    population ranking.
    """

    def __init__(self) -> None:
        pass

    def minimum_population(self, n_differences: int) -> int:
        return 2 * int(n_differences) + 2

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
        """Return random-to-best donors for the target rows."""
        del archive
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        scale = _checked_scale(F, len(targets))
        order = _ranking_array(ranking, len(values))
        count = 2 * int(n_differences) + 1
        drawn = _distinct_indices(rng, len(values), targets, count)
        base = values[drawn[:, 0]]
        differences = _difference_sum(values, drawn[:, 1:], int(n_differences))
        best = values[order[0]]
        return base + scale[:, np.newaxis] * (best - base + differences)


@register("algorithm.de.CurrentToRandomBase")
class CurrentToRandomBase(Base):
    """Current-to-random donor ``x_i + K * (x_r1 - x_i) + F * sum(x_r2 - x_r3)``.

    ``K`` is drawn uniformly from ``[0, 1]`` for each target.  The strategy has
    one difference pair; pair it with :class:`~saealib.crossover.NoCrossover`.
    """

    def __init__(self) -> None:
        pass

    def minimum_population(self, n_differences: int) -> int:
        del n_differences
        return 4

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
        """Return current-to-random trial vectors for the target rows."""
        del ranking, archive
        if int(n_differences) != 1:
            raise ValidationError("current-to-rand needs exactly one difference pair")
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        if targets.ndim != 1:
            raise ValidationError("target_indices must be one-dimensional")
        size = _checked_population_size(len(values))
        if len(targets) and (np.min(targets) < 0 or np.max(targets) >= size):
            raise ValidationError(f"target_indices must lie in [0, {size})")
        scale = _checked_scale(F, len(targets))
        mixing = np.asarray(rng.random(len(targets)), dtype=float)
        if (
            mixing.shape != (len(targets),)
            or not np.all(np.isfinite(mixing))
            or np.any(mixing < 0.0)
            or np.any(mixing > 1.0)
        ):
            raise ValidationError(
                "the random generator returned an invalid mixing coefficient"
            )
        drawn = _distinct_indices(rng, size, targets, 3)
        current = values[targets]
        random_base = values[drawn[:, 0]]
        difference = values[drawn[:, 1]] - values[drawn[:, 2]]
        return (
            current
            + mixing[:, np.newaxis] * (random_base - current)
            + scale[:, np.newaxis] * difference
        )


@register("algorithm.de.BestBase")
class BestBase(Base):
    """Best-so-far base donor ``x_best + F * sum(x_r1 - x_r2)``."""

    def __init__(self) -> None:
        pass

    def minimum_population(self, n_differences: int) -> int:
        return 2 * int(n_differences) + 1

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

    def minimum_population(self, n_differences: int) -> int:
        return 2 * int(n_differences) + 1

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

    The first difference row comes from the population.  The second difference
    row comes from the population and the replaced-parent archive together;
    distinct donor rows stay different from the target and from each other.  An
    empty archive uses only population rows.

    Parameters
    ----------
    p : float, optional
        Fraction of the ranked population from which the p-best row is drawn.
        Default is ``0.1``.
    random_p : bool, optional
        When true, draw a separate ``p`` for every target from
        ``[min(2/N, 0.2), 0.2]``, where ``N`` is the population size, and keep at
        least two top-ranked rows eligible for the p-best choice.  When false,
        use the fixed ``p``.  Default is ``False``.
    """

    def __init__(self, p: float = 0.1, random_p: bool = False) -> None:
        self.p = _positive_probability("p", p)
        self.random_p = _checked_bool("random_p", random_p)

    def minimum_population(self, n_differences: int) -> int:
        return 2 * int(n_differences) + 1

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
        values = np.asarray(x, dtype=float)
        targets = np.asarray(target_indices, dtype=np.intp)
        if targets.ndim != 1:
            raise ValidationError("target_indices must be one-dimensional")
        size = _checked_population_size(len(values))
        if len(targets) and (np.min(targets) < 0 or np.max(targets) >= size):
            raise ValidationError(f"target_indices must lie in [0, {size})")
        scale = _checked_scale(F, len(targets))
        order = _ranking_array(ranking, size)
        archive_values = _checked_archive(archive, values.shape[1])
        if len(archive_values) == 0:
            drawn = _distinct_indices(rng, size, targets, 2 * int(n_differences))
            differences = _difference_sum(values, drawn, int(n_differences))
        else:
            drawn = _current_to_pbest_indices(
                rng,
                size,
                len(archive_values),
                targets,
                int(n_differences),
            )
            differences = _difference_sum_with_archive(
                values,
                archive_values,
                drawn,
                int(n_differences),
            )
        if self.random_p:
            p_values = _random_p_values(size, len(targets), rng)
            tops = np.minimum(
                size,
                np.maximum(2, np.floor(p_values * size).astype(np.intp)),
            )
            if len(tops) and np.all(tops == tops[0]):
                raw_choices = rng.integers(0, int(tops[0]), size=len(targets))
                choices = np.asarray(raw_choices, dtype=np.intp)
                if choices.shape != (len(targets),):
                    raise ValidationError(
                        "the random generator returned an unexpected number of "
                        "p-best choices"
                    )
            else:
                choices = np.empty(len(targets), dtype=np.intp)
                for row, top in enumerate(tops):
                    raw = np.asarray(rng.integers(0, int(top)))
                    if raw.ndim != 0 or raw.dtype.kind not in "iu":
                        raise ValidationError(
                            "the random generator returned an invalid p-best choice"
                        )
                    choices[row] = int(raw)
            if len(choices) and (np.any(choices < 0) or np.any(choices >= tops)):
                raise ValidationError(
                    "the random generator returned an invalid p-best choice"
                )
        else:
            top = max(1, int(self.p * size))
            raw_choices = rng.integers(0, top, size=len(targets))
            choices = np.asarray(raw_choices, dtype=np.intp)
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


def _minimum_population_size(
    base: Base, n_differences: int, replaced_archive: float = 0.0
) -> int:
    """Return the smallest population a donor policy declares it can sample from.

    An empty replaced archive still takes the population-only sampling path,
    so ``CurrentToPBestBase`` declares the population-only minimum before its
    first update.  Custom policies declare their own minimum through
    :meth:`Base.minimum_population`.
    """
    del replaced_archive
    pairs = _positive_int("n_differences", n_differences)
    return _positive_int("minimum_population", base.minimum_population(pairs))


def _checked_donor_requirements(
    base: Base,
    n_differences: int,
    *,
    owner: str,
    replaced_archive: float = 0.0,
) -> int:
    """Validate fixed donor counts and return the minimum viable population."""
    pairs = int(n_differences)
    if isinstance(base, CurrentToRandomBase) and pairs != 1:
        raise ConfigurationError(
            f"{owner} needs n_differences=1 when its base is "
            f"{type(base).__name__}; got {pairs}"
        )
    return _minimum_population_size(base, pairs, replaced_archive)


__all__ = [
    "Base",
    "BestBase",
    "CurrentToBestBase",
    "CurrentToPBestBase",
    "CurrentToRandomBase",
    "RandomBase",
    "RandomToBestBase",
]
