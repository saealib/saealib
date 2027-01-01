"""ParEGO acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.stats import norm

from saealib._public_module import _publish_public_module
from saealib.acquisition.base import (
    PointwiseAcquisition,
    _require_comparable,
    _scores_without_reference,
    direction_to_minimize_sign,
)
from saealib.component._direction import _refuse_direction
from saealib.population._population import _incumbent_objectives
from saealib.surrogate._prediction import SurrogatePrediction
from saealib.transform import RangeScaling

if TYPE_CHECKING:
    from saealib.population import Archive


class ParEGO(PointwiseAcquisition):
    """
    ParEGO acquisition function for multi-objective Bayesian optimisation.

    Scalarises objectives using the Augmented Tchebycheff function with a
    randomly sampled weight vector, then applies Expected Improvement on the
    scalarised prediction (Knowles 2006; a scalarization variant informed by
    Chugh 2020).

    Scalarised objective (minimised)::

        g(f; w, z*) = max_i [w_i |f_i - z_i*|] + alpha * sum_i w_i |f_i - z_i*|

    where z* is the component-wise minimum of the current archive and w is
    drawn uniformly from the (k-1)-simplex at each call to
    ``compute_reference``.

    Because saealib's ABC receives ``(n_samples, n_obj)`` predictions rather
    than per-objective GP posteriors, the scalarised GP is approximated::

        mu_s  = g(mu; w, z*)
        std_s = (w . std).sum(axis=-1)   [linear-combination approximation]

    EI is then computed on (mu_s, std_s) against the best scalarised archive
    value.

    Parameters
    ----------
    alpha : float
        Augmentation coefficient (rho in some references).
        Default: 0.05 (mlr3mbo convention).
    rng : np.random.Generator or None
        Generator for weight sampling in a direct ``compute_reference`` call
        that passes no ``rng``, inside a run as well. ``prepare`` and
        ``evaluate`` never use it: without an ``rng`` argument they use the
        generator the run bound to the component.

    References
    ----------
    :cite:`knowles2006parego`: Knowles, J. (2006). ParEGO: A hybrid
    algorithm with on-line landscape approximation for expensive
    multiobjective optimization problems. *IEEE Transactions on
    Evolutionary Computation*, 10(1), 50-66. (Conceptual origin.)

    :cite:`chugh2020scalarizing`: Chugh, T. (2020). Scalarizing functions in
    Bayesian multiobjective optimization. *2020 IEEE Congress on
    Evolutionary Computation (CEC)*, 1-8. (Scalarization-family reference;
    saealib uses the weighted augmentation variant documented above.)
    """

    accepts = ("objective",)
    requires_uncertainty = True
    _compares_with_objectives: bool = True
    default_transform: ClassVar = {"f": RangeScaling()}

    @_refuse_direction(2)
    def __init__(
        self,
        alpha: float = 0.05,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.alpha = alpha
        if rng is None:
            from saealib.execution._random_streams import _standalone_generator

            rng = _standalone_generator()
        self._rng = rng

    def _scalarize(
        self,
        f: np.ndarray,
        weights: np.ndarray,
        z_star: np.ndarray,
    ) -> np.ndarray:
        """Augmented Tchebycheff scalarization variant used by saealib."""
        diff = np.abs(f - z_star)  # (..., n_obj)
        weighted = weights * diff  # (..., n_obj)
        return weighted.max(axis=-1) + self.alpha * weighted.sum(axis=-1)

    def compute_reference(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
    ) -> Any:
        """
        Sample a new weight vector and compute the ideal point.

        Parameters
        ----------
        archive : Archive
            Archive of evaluated solutions.
        rng : np.random.Generator or None, optional
            Generator that draws the weights. ``None`` uses the constructor's
            ``rng``. ``prepare`` always passes a generator.

        Returns
        -------
        tuple
            ``(z_star, weights, f_best_scalar)`` — component-wise minimum of
            archive objective values, a new weight vector drawn uniformly from
            the (k-1)-simplex, and the minimum scalarised archive value under
            these weights.
        """
        _require_comparable(self)
        n_obj = archive.f.shape[1]
        s = direction_to_minimize_sign(self.direction)
        best = _incumbent_objectives(self, archive)
        if best is None:
            return None
        f_conv = best * s
        z_star = f_conv.min(axis=0)
        weights = (rng if rng is not None else self._rng).dirichlet(np.ones(n_obj))
        f_best = float(self._scalarize(f_conv, weights, z_star).min())
        return z_star, weights, f_best

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute EI on the Augmented Tchebycheff scalarised prediction.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions.  Must have std (has_uncertainty == True).
        reference : tuple
            ``(z_star, weights, f_best_scalar)`` from ``compute_reference``.
        rng : np.random.Generator or None, optional
            Not used; the weights are part of ``reference``.

        Returns
        -------
        np.ndarray
            EI scores.  shape: (n_samples,).  Higher is better.

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        _require_comparable(self, prediction)
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.ParEGO requires uncertainty estimates "
                "(prediction.std must not be None)."
            )
        if reference is None:
            return _scores_without_reference(prediction)
        z_star, weights, f_best = reference

        s = direction_to_minimize_sign(self.direction)
        mu_conv = prediction.value * s
        mu_s = self._scalarize(mu_conv, weights, z_star)  # (n,)
        sigma_s = (weights * prediction.std).sum(axis=-1)  # (n,)
        sigma_s = np.maximum(sigma_s, 1e-9)

        z = (f_best - mu_s) / sigma_s
        ei = (f_best - mu_s) * norm.cdf(z) + sigma_s * norm.pdf(z)
        return np.maximum(ei, 0.0)


_publish_public_module("saealib.acquisition", [ParEGO])
