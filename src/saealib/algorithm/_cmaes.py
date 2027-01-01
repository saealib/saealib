"""Covariance matrix adaptation evolution strategy built from ES components."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _positive_int
from saealib.algorithm._es import ES
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    FullCovariance,
    WeightedRecombination,
)
from saealib.component.parameters import updates
from saealib.exceptions import ValidationError
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult
    from saealib.population import Archive, Population


def _default_lam(dim: int) -> int:
    """Return the default population size ``4 + floor(3 ln dim)``."""
    return 4 + math.floor(3.0 * math.log(dim))


@register("algorithm.CMAES")
class CMAES(ES):
    """Covariance matrix adaptation evolution strategy.

    ``CMAES`` is a thin specialization of :class:`~saealib.algorithm.ES` that
    selects weighted recombination over all parents, cumulative step-size
    adaptation, comma selection, and a covariance component. With the default
    :class:`~saealib.algorithm.es.FullCovariance` it is CMA-ES; with
    :class:`~saealib.algorithm.es.DiagonalCovariance` it is sep-CMA-ES.

    Parameters
    ----------
    lam : int or None, optional
        Positive number of offspring per generation, at least ``2``. ``None``
        derives ``4 + floor(3 * ln(dim))`` from the problem dimension when the
        run first asks or tells; the default for every positive dimension is at
        least ``4``.
    covariance : Covariance or None, optional
        Covariance component. ``None`` uses
        :class:`~saealib.algorithm.es.FullCovariance`.

    Other Parameters
    ----------------
    initial_step : float or None, optional
        Positive initial step size. ``None`` uses ``0.3`` times the mean bound
        width, inherited from :class:`~saealib.algorithm.ES`.

    Notes
    -----
    ``mu = floor(lam / 2)``, ``rho = mu``, recombination is
    :class:`~saealib.algorithm.es.WeightedRecombination` using the CMA-ES
    default rank weights ``log((lam + 1) / 2) - log(i)`` normalized over the
    selected parents (Hansen, 2016, Eq. 49), step size is
    :class:`~saealib.algorithm.es.CSAStepSize`, and survivor selection is
    :class:`~saealib.survivor_selection.OffspringTruncation` (comma selection).
    Combinations in which comma selection or cumulative step-size adaptation
    cannot apply are refused at construction, and fewer evaluated offspring
    than ``mu`` raises an explanatory error in ``tell()``. Because ``rho == mu``,
    ``mu`` cannot change during a run; ``lam`` can change when it stays above
    ``mu``. Categorical problems are refused; integer variables are rounded at
    the ask exit.

    When ``lam`` is ``None``, the resolved ``lam``, ``mu``, and ``rho`` are set
    on the running copy at the first generation; the template keeps ``None``
    and serializes as ``lam=None``.

    References
    ----------
    :cite:`beyer2002essurvey`: Beyer, H.-G., & Schwefel, H.-P. (2002).
    Evolution strategies -- A comprehensive introduction. *Natural Computing*,
    1, 3-52.

    Hansen, N., & Ostermeier, A. (2001). Completely derandomized
    self-adaptation in evolution strategies. *Evolutionary Computation*, 9(2),
    159-195.

    Hansen, N. (2016). *The CMA Evolution Strategy: A Tutorial*.

    Examples
    --------
    >>> import saealib as sl
    >>> cma = sl.algorithm.CMAES(lam=8)
    >>> cma.mu, cma.rho, cma.lam
    (4, 4, 8)
    >>> sep = sl.algorithm.CMAES(
    ...     covariance=sl.algorithm.es.DiagonalCovariance()
    ... )
    >>> sep.covariance.__class__.__name__
    'DiagonalCovariance'
    """

    mu: int | None
    lam: int | None
    rho: int | None

    def __init__(
        self,
        lam: int | None = None,
        *,
        covariance: Covariance | None = None,
        initial_step: float | None = None,
    ) -> None:
        """Initialize a CMA-ES algorithm specialization."""
        covariance_part = FullCovariance() if covariance is None else covariance
        if lam is None:
            super().__init__(
                1,
                2,
                rho=1,
                recombination=WeightedRecombination(),
                step_size=CSAStepSize(),
                covariance=covariance_part,
                initial_step=initial_step,
            )
            self.mu = None
            self.lam = None
            self.rho = None
            return
        lam_value = _positive_int("lam", lam)
        if lam_value < 2:
            raise ValidationError(
                "algorithm.CMAES needs lam >= 2 so that mu = floor(lam / 2) "
                f"is at least 1, got lam={lam_value}"
            )
        mu_value = lam_value // 2
        super().__init__(
            mu_value,
            lam_value,
            rho=mu_value,
            recombination=WeightedRecombination(),
            step_size=CSAStepSize(),
            covariance=covariance_part,
            initial_step=initial_step,
        )

    def _resolve_sizes(self, dim: int) -> None:
        """Resolve deferred ``lam``, ``mu``, and ``rho`` from the dimension."""
        if self.lam is not None:
            return
        lam_value = _default_lam(dim)
        mu_value = lam_value // 2
        self.lam = lam_value
        self.mu = mu_value
        self.rho = mu_value

    def _rank_weights(self, count: int) -> np.ndarray:
        """Return normalized Hansen (2016) rank weights for ``count`` rows."""
        parent_count = _positive_int("count", count)
        lam = self.lam
        if lam is None:
            lam = _default_lam(int(self.problem.dim))
        raw = np.log((lam + 1.0) / 2.0) - np.log(
            np.arange(1, parent_count + 1, dtype=float)
        )
        return raw / float(np.sum(raw))

    def _weights_for_count(self, count: int) -> np.ndarray:
        """Return CMA-ES default weights or the configured recombination's."""
        recombination = self.recombination
        if (
            isinstance(recombination, WeightedRecombination)
            and recombination.weights is None
        ):
            return self._rank_weights(count)
        return super()._weights_for_count(count)

    def _combine_row(
        self,
        parents: np.ndarray,
        expected: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Combine a parent family with CMA-ES default rank weights."""
        recombination = self.recombination
        if (
            isinstance(recombination, WeightedRecombination)
            and recombination.weights is None
        ):
            array = np.asarray(parents, dtype=float)
            if (
                array.ndim != 2
                or array.shape[0] == 0
                or array.shape[1] == 0
                or not np.all(np.isfinite(array))
            ):
                raise ValidationError(
                    "algorithm.es.WeightedRecombination.combine() needs a "
                    "non-empty finite two-dimensional parent array, got shape "
                    f"{array.shape}"
                )
            result = self._rank_weights(array.shape[0]) @ array
            if result.shape != (expected,) or not np.all(np.isfinite(result)):
                raise ValidationError(
                    "algorithm.es.WeightedRecombination.combine() returned "
                    f"shape {result.shape}; expected ({expected},)"
                )
            return result
        return super()._combine_row(parents, expected, rng)

    @updates("mu", "lam")
    def _change_sizes(self, mu: Any, lam: Any) -> None:
        """Validate and apply runtime changes to ``mu`` and ``lam``."""
        if self.lam is None:
            dim = int(self.problem.dim)
            base_lam = _default_lam(dim)
            base_mu = base_lam // 2
            new_mu = base_mu if mu is None else mu
            new_lam = base_lam if lam is None else lam
            self.mu = base_mu
            self.lam = base_lam
            self.rho = base_mu
            ES._change_sizes(self, new_mu, new_lam)
            return
        ES._change_sizes(self, mu, lam)

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return ``lam`` offspring sampled with the adapted distribution."""
        self._resolve_sizes(int(self.problem.dim))
        return super().ask(
            population,
            archive,
            n_offspring=n_offspring,
            comparator=comparator,
        )

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        """Select ``mu`` survivors and adapt step size and covariance."""
        self._resolve_sizes(int(self.problem.dim))
        return super().tell(
            population,
            offspring,
            feedback,
            comparator=comparator,
        )
