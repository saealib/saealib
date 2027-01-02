"""Crossover operators for differential evolution."""

from __future__ import annotations

import numpy as np

from saealib._argument_checks import _probability
from saealib._rng import _operator_rng
from saealib.component.parameters import updates
from saealib.crossover._crossover import Crossover
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.space._representation import RepresentationSpec

_DEFAULT_RATE = 0.9


def _checked_rate(value: float | None) -> float | None:
    return None if value is None else _probability("rate", value)


def _rate_array(name: str, rate: object, count: int) -> np.ndarray:
    try:
        array = np.asarray(rate, dtype=float)
    except (TypeError, ValueError):
        raise ValidationError(
            f"{name} must be a probability in [0, 1] or one probability per child"
        ) from None
    if array.ndim == 0:
        values = np.full(count, float(array), dtype=float)
    elif array.shape == (count,):
        values = np.array(array, dtype=float, copy=True)
    else:
        raise ValidationError(
            f"{name} must be a scalar or hold one probability per child; got shape "
            f"{array.shape} for {count} children"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValidationError(
            f"{name} must be a probability in [0, 1] or one probability per child"
        )
    return values


@register("crossover.Binomial")
class Binomial(Crossover):
    """Binomial crossover for differential evolution.

    Each child coordinate is copied from the donor parent when a uniform draw
    is less than or equal to ``rate`` and otherwise from the target parent.
    One randomly chosen coordinate is always copied from the donor, so every
    trial differs from the target in at least one coordinate.  The first parent
    group row is the target and the second is the donor.

    Parameters
    ----------
    rate : float or None, optional
        Crossover probability in ``[0, 1]``.  ``None`` defers to the default of
        ``0.9`` when no control samples the probability per child.
    """

    n_children = 1
    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, rate: float | None = None) -> None:
        super().__init__()
        self.rate = _checked_rate(rate)

    @updates("rate")
    def _change_rate(self, rate: float | None) -> None:
        self.rate = _checked_rate(rate)

    def _effective_rate(self) -> float:
        return _DEFAULT_RATE if self.rate is None else float(self.rate)

    def crossover_batch_with_rate(
        self,
        parents_batch: np.ndarray,
        rates: object,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return one binomial child for each target and donor pair.

        Parameters
        ----------
        parents_batch : ndarray
            Array of shape ``(n, 2, dim)``.  ``parents_batch[:, 0]`` holds the
            target parents and ``parents_batch[:, 1]`` holds the donor parents.
        rates : float or array_like
            Crossover probability in ``[0, 1]``.  A scalar applies to every
            pair; a one-dimensional array must hold one probability per pair.
        bounds : tuple of ndarray or None, optional
            Ignored; accepted for compatibility with other crossover operators.
        rng : numpy.random.Generator or None, optional
            Random number generator.  ``None`` uses the operator's internal
            generator.

        Returns
        -------
        ndarray
            Array of shape ``(n, 1, dim)`` containing one child per pair.

        Raises
        ------
        ValidationError
            If ``parents_batch`` does not have shape ``(n, 2, dim)`` or
            ``rates`` is not a probability in ``[0, 1]`` or a matching
            per-pair array.
        """
        del bounds
        parents = np.asarray(parents_batch, dtype=float)
        if parents.ndim != 3 or parents.shape[1] != 2:
            raise ValidationError(
                "Binomial crossover expects parents_batch with shape (n, 2, dim)"
            )
        count, _, dim = parents.shape
        rate_values = _rate_array("rates", rates, count)
        generator = _operator_rng(self, rng)
        target = parents[:, 0, :]
        donor = parents[:, 1, :]
        if count == 0 or dim == 0:
            return target[:, np.newaxis, :].copy()
        forced = generator.integers(0, dim, size=count)
        draws = generator.random((count, dim))
        mask = draws <= rate_values[:, np.newaxis]
        mask[np.arange(count), forced] = True
        child = np.where(mask, donor, target)
        return child[:, np.newaxis, :]

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return one binomial child for each target and donor pair."""
        return self.crossover_batch_with_rate(
            parents_batch,
            np.full(len(parents_batch), self._effective_rate(), dtype=float),
            bounds,
            rng,
        )


@register("crossover.Exponential")
class Exponential(Crossover):
    """Exponential crossover for differential evolution.

    The child starts at a random coordinate and copies a contiguous cyclic
    block of coordinates from the donor parent, continuing while a uniform
    draw is below ``rate``.  Every remaining coordinate comes from the target
    parent.  At least one coordinate always comes from the donor.  The first
    parent group row is the target and the second is the donor.

    Parameters
    ----------
    rate : float or None, optional
        Crossover probability in ``[0, 1]``.  ``None`` defers to the default of
        ``0.9`` when no control samples the probability per child.
    """

    n_children = 1
    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, rate: float | None = None) -> None:
        super().__init__()
        self.rate = _checked_rate(rate)

    @updates("rate")
    def _change_rate(self, rate: float | None) -> None:
        self.rate = _checked_rate(rate)

    def _effective_rate(self) -> float:
        return _DEFAULT_RATE if self.rate is None else float(self.rate)

    def crossover_batch_with_rate(
        self,
        parents_batch: np.ndarray,
        rates: object,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return one exponential child for each target and donor pair.

        Parameters
        ----------
        parents_batch : ndarray
            Array of shape ``(n, 2, dim)``.  ``parents_batch[:, 0]`` holds the
            target parents and ``parents_batch[:, 1]`` holds the donor parents.
        rates : float or array_like
            Crossover probability in ``[0, 1]``.  A scalar applies to every
            pair; a one-dimensional array must hold one probability per pair.
        bounds : tuple of ndarray or None, optional
            Ignored; accepted for compatibility with other crossover operators.
        rng : numpy.random.Generator or None, optional
            Random number generator.  ``None`` uses the operator's internal
            generator.

        Returns
        -------
        ndarray
            Array of shape ``(n, 1, dim)`` containing one child per pair.

        Raises
        ------
        ValidationError
            If ``parents_batch`` does not have shape ``(n, 2, dim)`` or
            ``rates`` is not a probability in ``[0, 1]`` or a matching
            per-pair array.
        """
        del bounds
        parents = np.asarray(parents_batch, dtype=float)
        if parents.ndim != 3 or parents.shape[1] != 2:
            raise ValidationError(
                "Exponential crossover expects parents_batch with shape (n, 2, dim)"
            )
        count, _, dim = parents.shape
        rate_values = _rate_array("rates", rates, count)
        generator = _operator_rng(self, rng)
        target = parents[:, 0, :]
        donor = parents[:, 1, :]
        if count == 0 or dim == 0:
            return target[:, np.newaxis, :].copy()
        start = generator.integers(0, dim, size=count)
        mask = np.zeros((count, dim), dtype=bool)
        mask[np.arange(count), start] = True
        if dim > 1:
            draws = generator.random((count, dim - 1))
            active = np.ones(count, dtype=bool)
            columns = np.arange(count)
            for offset in range(1, dim):
                active &= draws[:, offset - 1] < rate_values
                mask[columns, (start + offset) % dim] = active
        child = np.where(mask, donor, target)
        return child[:, np.newaxis, :]

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return one exponential child for each target and donor pair."""
        return self.crossover_batch_with_rate(
            parents_batch,
            np.full(len(parents_batch), self._effective_rate(), dtype=float),
            bounds,
            rng,
        )


@register("crossover.NoCrossover")
class NoCrossover(Crossover):
    """Return the donor unchanged without consuming random material.

    Trial-generation strategies that combine the target and donor inside their
    base policy, such as current-to-rand, use this pass-through crossover.
    It accepts a per-child rate so that parameter controls can be attached, but
    the rate is ignored.
    """

    n_children = 1
    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self) -> None:
        super().__init__()

    def crossover_batch_with_rate(
        self,
        parents_batch: np.ndarray,
        rates: object,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the donor parent as the child for each pair.

        Parameters
        ----------
        parents_batch : ndarray
            Array of shape ``(n, 2, dim)``.  ``parents_batch[:, 0]`` holds the
            target parents and ``parents_batch[:, 1]`` holds the donor parents.
        rates : float or array_like
            Ignored; accepted so that parameter controls can be attached.
        bounds : tuple of ndarray or None, optional
            Ignored; accepted for compatibility with other crossover operators.
        rng : numpy.random.Generator or None, optional
            Ignored; no random material is consumed.

        Returns
        -------
        ndarray
            Array of shape ``(n, 1, dim)`` containing one donor child per pair.

        Raises
        ------
        ValidationError
            If ``parents_batch`` does not have shape ``(n, 2, dim)``.
        """
        del rates, bounds, rng
        parents = np.asarray(parents_batch, dtype=float)
        if parents.ndim != 3 or parents.shape[1] != 2:
            raise ValidationError(
                "NoCrossover expects parents_batch with shape (n, 2, dim)"
            )
        return parents[:, 1:2, :].copy()

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the donor parent as the child."""
        return self.crossover_batch_with_rate(
            parents_batch,
            np.full(len(parents_batch), _DEFAULT_RATE, dtype=float),
            bounds,
            rng,
        )


__all__ = ["Binomial", "Exponential", "NoCrossover"]
