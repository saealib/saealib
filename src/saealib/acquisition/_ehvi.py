"""EHVI (Expected Hypervolume Improvement) acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from saealib._argument_checks import _positive_int
from saealib._public_module import _publish_public_module
from saealib.acquisition.base import (
    PointwiseAcquisition,
    _require_comparable,
    _scores_without_reference,
    direction_to_minimize_sign,
)
from saealib.component._direction import _refuse_direction
from saealib.indicators import (
    _non_dominated,
    hypervolume,
)
from saealib.population._population import (
    _finite_in_bounds_objectives,
    _incumbent_objectives,
)
from saealib.surrogate._prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


class EHVI(PointwiseAcquisition):
    """
    Expected Hypervolume Improvement (EHVI) acquisition function.

    Estimates EHVI via Monte Carlo sampling. The exact EHVI and HVI concepts
    follow Hupkens (2015) and Daulton et al. (2020); the sample average
    below is the approximation used by this implementation::

        EHVI(x) = (1/S) * sum_s HVI(y_s, P, r)
        y_s ~ N(mu(x), diag(sigma^2(x)))   [independent objectives]

    where HVI(y, P, r) = HV(P u {y}, r) - HV(P, r).

    ``archive.f``, ``reference_point``, and the predicted mean are internally
    converted to minimisation convention via ``direction_to_minimize_sign``
    (see ``direction`` below) before the formula above runs.

    Parameters
    ----------
    n_samples : int
        Number of MC samples per candidate.  Default: 256.
    reference_point : array-like or None
        Hypervolume reference point, given in raw objective space (i.e. in
        the same convention as ``problem.direction``, not necessarily
        minimisation).  If None, auto-computed from the archive nadir with
        a 10 % margin.
    rng : np.random.Generator or None
        Generator for MC sampling in a direct ``score`` call that passes no
        ``rng``, inside a run as well. ``evaluate`` never uses it: without an
        ``rng`` argument it uses the generator the run bound to the component.
    """

    accepts = ("objective",)
    requires_uncertainty = True
    _compares_with_objectives: bool = True

    @_refuse_direction(3)
    def __init__(
        self,
        n_samples: int = 256,
        reference_point: npt.ArrayLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.n_samples = _positive_int("n_samples", n_samples)
        self.reference_point = (
            np.asarray(reference_point, dtype=float)
            if reference_point is not None
            else None
        )
        if rng is None:
            from saealib.execution._random_streams import _standalone_generator

            rng = _standalone_generator()
        self._rng = rng

    def compute_reference(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
    ) -> Any:
        """
        Extract the Pareto front and (if needed) compute the reference point.

        Parameters
        ----------
        archive : Archive
            Archive of evaluated solutions.
        rng : np.random.Generator or None, optional
            Not used; this method draws no random numbers.

        Returns
        -------
        tuple
            ``(pareto_f, ref_point, base_hv)`` — non-dominated objective
            matrix, hypervolume reference point, and current hypervolume.
        """
        _require_comparable(self)
        s = direction_to_minimize_sign(self.direction)
        f = _finite_in_bounds_objectives(archive) * s
        best = _incumbent_objectives(self, archive)
        if best is None:
            return None
        pareto_f = _non_dominated(best * s)

        if self.reference_point is not None:
            ref = self.reference_point * s
        else:
            nadir = f.max(axis=0)
            span = nadir - f.min(axis=0)
            ref = nadir + 0.1 * np.maximum(span, 1e-6)

        base_hv = hypervolume(pareto_f, ref)
        return pareto_f, ref, base_hv

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Estimate EHVI via Monte Carlo sampling.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions.  Must have std (has_uncertainty == True).
        reference : tuple
            ``(pareto_f, ref_point, base_hv)`` from ``compute_reference``.
        rng : np.random.Generator or None, optional
            Generator that draws the MC samples. ``None`` uses the
            constructor's ``rng``. ``evaluate`` always passes a generator.

        Returns
        -------
        np.ndarray
            EHVI scores.  shape: (n_samples,).  Higher is better.

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        _require_comparable(self, prediction)
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.EHVI requires uncertainty estimates "
                "(prediction.std must not be None)."
            )
        if reference is None:
            return _scores_without_reference(prediction)
        pareto_f, ref_point, base_hv = reference
        assert prediction.std is not None
        s = direction_to_minimize_sign(self.direction)
        mu_conv = prediction.value * s  # (n_cand, n_obj)
        sigma = prediction.std  # (n_cand, n_obj)
        n_cand, n_obj = mu_conv.shape

        # Draw all MC samples at once: (n_samples, n_cand, n_obj)
        _rng = rng if rng is not None else self._rng
        eps = _rng.standard_normal((self.n_samples, n_cand, n_obj))
        mc_samples = mu_conv[np.newaxis] + sigma[np.newaxis] * eps

        ehvi = np.zeros(n_cand)
        for i in range(n_cand):
            hvi_sum = 0.0
            for s in range(self.n_samples):
                y = mc_samples[s, i]
                if np.any(y >= ref_point):
                    continue
                combined = (
                    y[np.newaxis]
                    if len(pareto_f) == 0
                    else np.vstack([pareto_f, y[np.newaxis]])
                )
                hvi_sum += max(hypervolume(combined, ref_point) - base_hv, 0.0)
            ehvi[i] = hvi_sum / self.n_samples

        return ehvi


_publish_public_module("saealib.acquisition", [EHVI])
