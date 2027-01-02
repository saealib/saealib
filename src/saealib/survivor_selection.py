"""Survivor selection operators for evolutionary algorithms."""

from __future__ import annotations

import numbers
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib._rng import _operator_rng
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Population
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator


class SurvivorSelection(Component):
    """Base class for survivor selection operators."""

    @abstractmethod
    def select(
        self,
        pool: Population,
        n_survivors: int,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Select survivors from the selection pool.

        The pool is a merged Population (e.g., parents + offspring) constructed
        by the Algorithm. The replacement strategy (μ+λ or μ,λ) is determined
        by the Algorithm, not by this class.

        Parameters
        ----------
        pool : Population
            Selection pool to choose survivors from.
        n_survivors : int
            Number of survivors to select.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.
        first_child : int or None, optional
            Row index in ``pool`` where offspring begin, when the pool orders
            parents before offspring. ``None`` when the algorithm does not
            distinguish them.
        comparator : Comparator
            Comparator the selection ranks candidates with.

        Returns
        -------
        np.ndarray
            Indices of selected survivors in the pool.
        """
        pass


register_role(
    SurvivorSelection,
    Role(
        name="survivor_selection",
        methods=(
            RoleMethod(
                name="select",
                parameters=(
                    ParameterSpec("pool"),
                    ParameterSpec("n_survivors"),
                    ParameterSpec("rng", default=None),
                    ParameterSpec(
                        "first_child", kind=ParameterKind.KEYWORD_ONLY, default=None
                    ),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the indices of the selected survivors",
            ),
        ),
    ),
)


@register("survivor_selection.Truncation")
class Truncation(SurvivorSelection):
    """
    Truncation selection operator.

    Attributes
    ----------
    randomize_ties : bool
        When True, individuals tied at the truncation boundary (equal under
        ``comparator.compare_population``) are shuffled before truncating,
        matching pymoo's ``randomized_argsort`` treatment of the splitting
        front. When False (default), ties keep the order returned by
        ``comparator.rank_population`` (deterministic).
    """

    def __init__(self, randomize_ties: bool = False):
        """
        Initialize truncation selection operator.

        Parameters
        ----------
        randomize_ties : bool, optional
            Randomize the order of individuals tied at the truncation
            boundary, by default False.
        """
        self.randomize_ties = randomize_ties

    def select(
        self,
        pool: Population,
        n_survivors: int,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Select survivors by truncating the sorted pool.

        Parameters
        ----------
        pool : Population
            Selection pool to choose survivors from.
        n_survivors : int
            Number of survivors to select.
        rng : np.random.Generator or None, optional
            Random number generator, read only when the order of individuals
            tied at the truncation boundary is randomized.
        first_child : int or None, optional
            Row index where offspring begin. Truncation ranks the whole pool,
            so the value does not change its selection.
        comparator : Comparator
            Comparator the selection ranks candidates with.

        Returns
        -------
        np.ndarray
            Indices of selected survivors in the pool.
        """
        cmp = comparator
        sorted_idx = cmp.rank_population(pool)
        if not self.randomize_ties or n_survivors >= len(sorted_idx):
            return sorted_idx[:n_survivors]

        boundary = sorted_idx[n_survivors - 1]
        lo = n_survivors - 1
        while (
            lo > 0 and cmp.compare_population(pool, sorted_idx[lo - 1], boundary) == 0
        ):
            lo -= 1
        hi = n_survivors
        while (
            hi < len(sorted_idx)
            and cmp.compare_population(pool, sorted_idx[hi], boundary) == 0
        ):
            hi += 1
        if hi - lo <= 1:
            return sorted_idx[:n_survivors]

        tie_block = sorted_idx[lo:hi].copy()
        _operator_rng(self, rng).shuffle(tie_block)
        result = sorted_idx.copy()
        result[lo:hi] = tie_block
        return result[:n_survivors]


def _validate_reference_points(value: Any) -> np.ndarray:
    try:
        reference_points = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            "reference_points must be convertible to a finite 2-D array"
        ) from error
    if reference_points.ndim != 2:
        raise ValidationError("reference_points must be a 2-D array")
    if reference_points.shape[0] < 2:
        raise ValidationError("reference_points must contain at least 2 points")
    if reference_points.shape[1] == 0:
        raise ValidationError("reference_points must have at least one objective")
    if not np.all(np.isfinite(reference_points)):
        raise ValidationError("reference_points must contain only finite values")
    if np.any(reference_points < 0.0):
        raise ValidationError(
            "reference_points must contain only nonnegative coordinates"
        )
    norms = np.linalg.norm(reference_points, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValidationError("reference_points rows must have finite positive norms")
    copy = np.array(reference_points, dtype=float, order="C", copy=True)
    copy.setflags(write=False)
    return copy


def _validate_alpha(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValidationError("alpha must be a finite real number greater than 0")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValidationError("alpha must be a finite real number greater than 0")
    return number


def _reference_geometry(
    reference_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(reference_points, axis=1)
    directions = reference_points / norms[:, None]
    distances = np.linalg.norm(directions[:, None, :] - directions[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances <= 1e-12):
        raise ValidationError("reference_points must not contain duplicate directions")
    angles = 2.0 * np.arcsin(np.clip(distances / 2.0, 0.0, 1.0))
    np.fill_diagonal(angles, np.inf)
    minimum_angles = angles.min(axis=1)
    if np.any(minimum_angles <= 1e-12):
        raise ValidationError("reference_points must not contain duplicate directions")
    directions.setflags(write=False)
    minimum_angles.setflags(write=False)
    return directions, minimum_angles


@register("survivor_selection.RVEA")
class RVEA(SurvivorSelection):
    """Reference-vector-guided environmental selection for RVEA.

    The selection translates each row of the objective matrix by the minimum
    objective vector after converting maximization directions to minimization,
    associates every row with the reference vector of smallest acute angle,
    computes the angle-penalized distance

    ``d = (1 + M * r^alpha * theta / gamma) * ||f'||``,

    where ``M`` is the number of objectives, ``theta`` is the angle to the
    associated reference vector, ``gamma`` is that reference vector's smallest
    angle to another reference vector, and ``r`` is ``self.progress.ratio``
    (``fe / max_fe`` clipped to ``[0, 1]``). One elitist with minimum APD is
    selected for each non-empty niche. When ``n_survivors`` differs from the
    number of non-empty niches, the best niches are kept or the best remaining
    rows by APD fill the requested count, so exactly ``n_survivors`` indices are
    returned and the component works with ``GA(population_size=...)``.

    Reference points are normalized to nonnegative unit direction vectors
    internally. They must have nonnegative coordinates, positive row norms, and
    distinct directions; invalid rows and duplicates are refused. Reference
    vectors stay fixed during a run: the reference-vector adaptation of Cheng et
    al. Section III-D is not included. When objective scales differ, multiply
    the reference points by the objective ranges, for example
    ``reference_points * np.array([1.0, 100.0])``, so the angles measure the
    scaled space.

    Constraint handling follows Cheng et al. Algorithm 5. Within each non-empty
    niche, if at least one candidate is feasible (``cv <= 0``), the feasible
    candidate with the smallest angle-penalized distance is selected;
    otherwise the candidate with the smallest constraint violation is selected.
    When ``n_survivors`` differs from the number of non-empty niches, trimming
    and filling prioritize feasible candidates by smallest APD ahead of
    infeasible candidates by smallest constraint violation. Objective value
    translation respects the comparator's direction (maximization is negated
    before taking minima).

    The progress ratio comes from ``progress.ratio``, the evaluated-FE fraction
    ``fe / max_fe`` clipped to ``[0, 1]``, not the paper's generation ratio
    ``t / t_max``. A bound run using ``RVEA`` therefore requires a known
    ``max_fe``: preparation refuses with ``ConfigurationError`` when the
    optimization's evaluation bound is unknown. The ``1.0`` fallback applies
    only to unbound direct calls or a ``standalone`` block without ``max_fe``,
    so the angle penalty stays active and the result deterministic.
    ``first_child`` is accepted for the common survivor-selection interface and
    ignored because RVEA ranks the whole pool.

    References
    ----------
    :cite:`cheng2016rvea`: Cheng, R., Jin, Y., Olhofer, M., & Sendhoff, B.
    (2016). A reference vector guided evolutionary algorithm for many-objective
    optimization. *IEEE Transactions on Evolutionary Computation*, 20(5),
    773-791.
    """

    reads = ("progress.ratio",)

    def __init__(self, reference_points: np.ndarray, alpha: float = 2.0) -> None:
        self._reference_points = _validate_reference_points(reference_points)
        self.alpha = alpha
        self._directions, self._minimum_angles = _reference_geometry(
            self._reference_points
        )

    @property
    def reference_points(self) -> np.ndarray:
        """Return a read-only copy of the configured reference points."""
        result = self._reference_points.copy()
        result.setflags(write=False)
        return result

    @property
    def alpha(self) -> float:
        """Return the angle-penalty exponent."""
        return self._alpha

    @alpha.setter
    def alpha(self, value: Any) -> None:
        self._alpha = _validate_alpha(value)

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Any, ...]:
        """Refuse a problem whose objective count differs from the reference points."""
        del population_size
        n_obj = int(getattr(problem, "n_obj"))
        width = self._reference_points.shape[1]
        if width != n_obj:
            raise ValidationError(
                "survivor_selection.RVEA reference_points have "
                f"{width} objectives, but the problem has {n_obj}; provide one "
                "reference component per objective"
            )
        return ()

    def __getstate__(self) -> dict[str, Any]:
        """Return the state carried by copy and pickle."""
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore configuration, frozen reference arrays, and cached geometry."""
        restored = dict(state)
        if "alpha" in restored and "_alpha" not in restored:
            restored["_alpha"] = restored.pop("alpha")
        self.__dict__.update(restored)
        self.alpha = self.alpha
        self._reference_points = _validate_reference_points(self._reference_points)
        self._directions, self._minimum_angles = _reference_geometry(
            self._reference_points
        )

    def _progress_ratio(self) -> float:
        try:
            ratio = float(self.progress.ratio)
        except ConfigurationError:
            return 1.0
        if not np.isfinite(ratio):
            return 1.0
        return float(np.clip(ratio, 0.0, 1.0))

    def select(
        self,
        pool: Population,
        n_survivors: int,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: Comparator,
    ) -> np.ndarray:
        """Select survivors by reference-vector-guided APD elitism.

        Parameters
        ----------
        pool : Population
            Selection pool to rank as a whole.
        n_survivors : int
            Number of survivors to select.
        rng : numpy.random.Generator or None, optional
            Random number generator, unused by deterministic RVEA selection.
        first_child : int or None, optional
            Row index where offspring begin; accepted and ignored because RVEA
            ranks the whole pool.
        comparator : Comparator
            Comparator whose objective direction defines maximization and
            minimization.

        Returns
        -------
        np.ndarray
            Indices of selected survivors in the pool.

        Raises
        ------
        ValidationError
            If ``n_survivors`` is invalid or exceeds the pool, the pool has no
            usable objective matrix, the objective dimension does not match the
            reference points, or the objectives have non-finite values.
        """
        del rng, first_child
        requested = _non_negative_int("n_survivors", n_survivors)
        n_rows = len(pool)
        if n_rows == 0:
            if requested == 0:
                return np.empty(0, dtype=np.intp)
            raise ValidationError(
                "survivor_selection.RVEA needs a non-empty pool to select "
                f"{requested} survivor(s)"
            )
        if requested > n_rows:
            raise ValidationError(
                f"n_survivors={requested} exceeds the pool size {n_rows}"
            )
        try:
            objective = np.asarray(pool.get_array("f"), dtype=float)
        except KeyError as error:
            raise ValidationError(
                "survivor_selection.RVEA needs a pool with an 'f' column"
            ) from error
        if objective.ndim != 2 or objective.shape[0] != n_rows:
            raise ValidationError(
                "survivor_selection.RVEA needs an objective matrix with one row "
                "per pool row"
            )
        n_objectives = objective.shape[1]
        if n_objectives != self._directions.shape[1]:
            raise ValidationError(
                "reference_points have "
                f"{self._directions.shape[1]} objectives, but the pool has "
                f"{n_objectives}"
            )
        if not np.all(np.isfinite(objective)):
            raise ValidationError(
                "survivor_selection.RVEA needs finite objective values"
            )
        if "cv" in pool.schema:
            cv_values = np.asarray(pool.get_array("cv"), dtype=float)
            if cv_values.shape != (n_rows,):
                raise ValidationError(
                    "survivor_selection.RVEA needs one constraint violation per "
                    "pool row"
                )
            if not np.all(np.isfinite(cv_values)):
                raise ValidationError(
                    "survivor_selection.RVEA needs finite constraint violations"
                )
        else:
            cv_values = np.zeros(n_rows, dtype=float)
        if requested == 0:
            return np.empty(0, dtype=np.intp)
        direction = getattr(comparator, "direction", None)
        if direction is None:
            direction_array = np.full(n_objectives, -1.0)
        else:
            direction_array = np.asarray(direction, dtype=float).reshape(-1)
            if direction_array.shape != (n_objectives,):
                raise ValidationError(
                    f"direction has {direction_array.size} entries, but the pool "
                    f"has {n_objectives} objectives"
                )
        minimization = objective * (-direction_array)
        translated = minimization - np.min(minimization, axis=0)
        norms = np.linalg.norm(translated, axis=1)
        dots = translated @ self._directions.T
        cosines = np.zeros((n_rows, self._directions.shape[0]), dtype=float)
        nonzero = norms > 0.0
        np.divide(dots, norms[:, None], out=cosines, where=nonzero[:, None])
        np.clip(cosines, -1.0, 1.0, out=cosines)
        associated = np.argmax(cosines, axis=1)
        row_indices = np.arange(n_rows)
        angles = np.arccos(cosines[row_indices, associated])
        gamma = self._minimum_angles[associated]
        ratio = self._progress_ratio()
        penalty_scale = n_objectives * (ratio**self.alpha)
        apd = (1.0 + penalty_scale * (angles / gamma)) * norms
        feasible = cv_values <= 0.0
        niche_best: dict[int, int] = {}
        for row in range(n_rows):
            niche = int(associated[row])
            if niche not in niche_best:
                niche_best[niche] = row
                continue
            current = niche_best[niche]
            if feasible[row] and not feasible[current]:
                niche_best[niche] = row
            elif feasible[row] and feasible[current]:
                if float(apd[row]) < float(apd[current]):
                    niche_best[niche] = row
            elif (
                not feasible[row]
                and not feasible[current]
                and float(cv_values[row]) < float(cv_values[current])
            ):
                niche_best[niche] = row

        def row_priority(row: int) -> tuple[int, float, int]:
            if feasible[row]:
                return (0, float(apd[row]), row)
            return (1, float(cv_values[row]), row)

        def niche_priority(niche: int) -> tuple[int, float, int]:
            row = niche_best[niche]
            if feasible[row]:
                return (0, float(apd[row]), niche)
            return (1, float(cv_values[row]), niche)

        niches = sorted(niche_best)
        if len(niches) > requested:
            kept = sorted(sorted(niches, key=niche_priority)[:requested])
            selected = [niche_best[niche] for niche in kept]
        else:
            selected = [niche_best[niche] for niche in niches]
            if len(selected) < requested:
                chosen = set(selected)
                remaining = [row for row in range(n_rows) if row not in chosen]
                remaining.sort(key=row_priority)
                selected.extend(remaining[: requested - len(selected)])
        return np.asarray(selected, dtype=np.intp)


__all__ = [
    "RVEA",
    "SurvivorSelection",
    "Truncation",
]
