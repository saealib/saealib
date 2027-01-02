"""Covariance matrix adaptation evolution strategy built from ES components."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._component_names import _component_name
from saealib.algorithm._es import ES
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    FullCovariance,
    Recombination,
    StepSize,
    WeightedRecombination,
    _normalized_weights,
)
from saealib.component.parameters import updates
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.survivor_selection import OffspringTruncation, SurvivorSelection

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
        Positive number of offspring per generation. With ``mu=None`` it must
        be at least ``2`` so that ``mu = floor(lam / 2)`` is at least ``1``.
        ``None`` derives ``4 + floor(3 * ln(dim))`` from the problem dimension
        when the run first asks or tells; the default for every positive
        dimension is at least ``4``.
    mu : int or None, optional
        Positive number of parent positions and survivors. ``None`` uses
        ``floor(lam / 2)``; it may be set only together with ``lam``.
    rho : int or None, optional
        Positive number of parents recombined into each offspring. ``None``
        uses ``mu``; it may be set only together with ``lam``.
    survivor_selection : SurvivorSelection or None, optional
        Survivor selection component. ``None`` uses
        :class:`~saealib.survivor_selection.OffspringTruncation` (comma
        selection).
    recombination : Recombination or None, optional
        Recombination component. ``None`` uses
        :class:`~saealib.algorithm.es.WeightedRecombination` with CMA-ES
        default rank weights.
    step_size : StepSize or None, optional
        Step-size component. ``None`` uses
        :class:`~saealib.algorithm.es.CSAStepSize`.
    covariance : Covariance or None, optional
        Covariance component. ``None`` uses
        :class:`~saealib.algorithm.es.FullCovariance`.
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
    cannot apply are refused at construction, and fewer than ``mu`` offspring
    rows raises an explanatory error in ``tell()``. ``CMAES`` requires a
    covariance component: ``covariance=None`` selects
    :class:`~saealib.algorithm.es.FullCovariance` at construction, and
    replacing or assigning the covariance with ``None`` is refused. While
    ``rho == mu``, ``mu`` cannot change during a run; ``lam`` can change while
    it stays at least ``2 * mu`` so that every passive rank weight remains
    strictly positive. Categorical problems are refused; integer variables are
    rounded at the ask exit.

    When ``lam`` is ``None``, the resolved ``lam``, ``mu``, and ``rho`` are set
    on the running copy at the first generation; the template keeps ``None``
    and serializes as ``lam=None``. Explicit ``mu`` or ``rho`` require ``lam``.
    The constructor arguments and live sizes round-trip through registry specs
    and presets, including sizes and components changed during a run.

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
        mu: int | None = None,
        rho: int | None = None,
        survivor_selection: SurvivorSelection | None = None,
        recombination: Recombination | None = None,
        step_size: StepSize | None = None,
        covariance: Covariance | None = None,
        initial_step: float | None = None,
    ) -> None:
        """Initialize a CMA-ES algorithm specialization."""
        selection_part = (
            OffspringTruncation() if survivor_selection is None else survivor_selection
        )
        recombination_part = (
            WeightedRecombination() if recombination is None else recombination
        )
        step_part = CSAStepSize() if step_size is None else step_size
        covariance_part = FullCovariance() if covariance is None else covariance
        if lam is None:
            if mu is not None or rho is not None:
                raise ValidationError(
                    "algorithm.CMAES with deferred lam derives mu and rho from "
                    "the problem dimension; pass lam together with mu or rho, "
                    "or leave all three unset"
                )
            super().__init__(
                1,
                2,
                rho=1,
                survivor_selection=selection_part,
                recombination=recombination_part,
                step_size=step_part,
                covariance=covariance_part,
                initial_step=initial_step,
            )
            self.mu = None
            self.lam = None
            self.rho = None
            return
        lam_value = _positive_int("lam", lam)
        if mu is None:
            if lam_value < 2:
                raise ValidationError(
                    "algorithm.CMAES needs lam >= 2 so that mu = floor(lam / 2) "
                    f"is at least 1, got lam={lam_value}"
                )
            mu_value = lam_value // 2
        else:
            mu_value = _positive_int("mu", mu)
        rho_value = mu_value if rho is None else _positive_int("rho", rho)
        super().__init__(
            mu_value,
            lam_value,
            rho_value,
            survivor_selection=selection_part,
            recombination=recombination_part,
            step_size=step_part,
            covariance=covariance_part,
            initial_step=initial_step,
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "covariance" and value is None:
            raise ValidationError(
                f"{_component_name(self)} requires a covariance component; use "
                "sl.algorithm.ES for isotropic sampling without covariance"
            )
        super().__setattr__(name, value)

    def _validate_sizes(
        self, mu: int, lam: int, rho: int, error_type: type[Exception]
    ) -> None:
        """Refuse a missing covariance before checking the inherited rules."""
        if self.covariance is None:
            raise error_type(
                f"{_component_name(self)} requires a covariance component; use "
                "sl.algorithm.ES for isotropic sampling without covariance"
            )
        super()._validate_sizes(mu, lam, rho, error_type)

    def _resolve_sizes(self, dim: int) -> None:
        """Resolve deferred ``lam``, ``mu``, and ``rho`` from the dimension."""
        if self.lam is not None:
            return
        lam_value = _default_lam(dim)
        mu_value = lam_value // 2
        self.lam = lam_value
        self.mu = mu_value
        self.rho = mu_value

    def _resolved_validation_sizes(self, dim: int) -> tuple[int, int, int]:
        """Return explicit or dimension-derived sizes without mutating state."""
        if self.lam is not None:
            if self.mu is None or self.rho is None:
                raise ValidationError(
                    "algorithm.CMAES has lam set without matching mu and rho"
                )
            return self.mu, self.lam, self.rho
        lam_value = _default_lam(dim)
        mu_value = lam_value // 2
        return mu_value, lam_value, mu_value

    def _rank_weights_for(self, lam: int, count: int) -> np.ndarray:
        """Return normalized strictly positive Hansen rank weights."""
        lam_value = _positive_int("lam", lam)
        parent_count = _positive_int("count", count)
        raw = np.log((lam_value + 1.0) / 2.0) - np.log(
            np.arange(1, parent_count + 1, dtype=float)
        )
        if not np.all(np.isfinite(raw)) or np.any(raw <= 0.0):
            raise ValidationError(
                "algorithm.CMAES passive rank weights must be strictly "
                f"positive, but lam={lam_value} and mu={parent_count} produce "
                "a non-positive selected weight; keep lam at least 2 * mu"
            )
        return _normalized_weights(raw)

    def _rank_weights(self, count: int) -> np.ndarray:
        """Return normalized Hansen (2016) rank weights for ``count`` rows."""
        lam = self.lam
        if lam is None:
            lam = _default_lam(int(self.problem.dim))
        return self._rank_weights_for(lam, count)

    def _lower_parent_advice(self) -> str:
        """Return how a caller can reduce the required parent count."""
        return "pass smaller lam, mu, or rho before the run"

    def _lower_survivor_advice(self) -> str:
        """Return how a caller can reduce the required survivor count."""
        return (
            "pass smaller lam or mu before the run so that mu is at most the "
            "number of offspring rows, or increase the number of offspring rows"
        )

    def _validate_weight_policy(
        self, mu: int, lam: int, error_type: type[Exception]
    ) -> None:
        """Refuse passive default weights when a selected rank is non-positive."""
        recombination = self.recombination
        if (
            type(recombination) is WeightedRecombination
            and recombination.weights is None
        ):
            try:
                self._rank_weights_for(lam, mu)
            except ValidationError as error:
                raise error_type(str(error)) from error

    def _weights_for_count(self, count: int) -> np.ndarray:
        """Return CMA-ES default weights or the configured recombination's."""
        recombination = self.recombination
        if (
            type(recombination) is WeightedRecombination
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
            type(recombination) is WeightedRecombination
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
            new_mu = _positive_int("mu", base_mu if mu is None else mu)
            new_lam = _positive_int("lam", base_lam if lam is None else lam)
            if new_mu != base_mu:
                raise ValidationError(
                    f"algorithm.CMAES with rho=mu={base_mu} cannot change mu "
                    "during a run while rho == mu; set lam and mu before the run"
                )
            self._validate_sizes(new_mu, new_lam, base_mu, ValidationError)
            self._validate_weight_policy(new_mu, new_lam, ValidationError)
            self.mu = new_mu
            self.lam = new_lam
            self.rho = base_mu
            return
        current_mu = self.mu
        current_rho = self.rho
        current_lam = self.lam
        if current_mu is None or current_rho is None or current_lam is None:
            raise ValidationError("algorithm.CMAES sizes are not resolved")
        new_mu = _positive_int("mu", current_mu if mu is None else mu)
        new_lam = _positive_int("lam", current_lam if lam is None else lam)
        if current_rho == current_mu and new_mu != current_mu:
            raise ValidationError(
                f"algorithm.CMAES with rho=mu={self.mu} cannot change mu during "
                "a run while rho == mu; set lam and mu before the run"
            )
        self._validate_sizes(new_mu, new_lam, current_rho, ValidationError)
        self._validate_weight_policy(new_mu, new_lam, ValidationError)
        self.mu = new_mu
        self.lam = new_lam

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
