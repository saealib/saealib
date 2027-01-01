"""MeanPrediction acquisition function module."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import distance

from saealib._public_module import _publish_public_module
from saealib._weights import _validate_weights
from saealib.acquisition._weights import _directed_mean
from saealib.acquisition.base import _UNSET, PointwiseAcquisition
from saealib.component._direction import _refuse_direction
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


@register("acquisition.MeanPrediction")
class MeanPrediction(PointwiseAcquisition):
    """
    Acquisition function based on predicted mean value (exploitation).

    The score is the sum over the objectives of direction x weight x predicted
    mean, so a higher score indicates a more promising candidate.

    Parameters
    ----------
    weights : np.ndarray or None
        Importance of each objective, shape: (n_obj,). The score is the sum of
        direction x weight x predicted mean. Values are finite and not negative;
        an objective with weight 0 is ignored, and at least one weight is
        positive. Not applied to predicted labels or ranks. ``None`` weighs all
        objectives equally.
    """

    accepts = ("objective", "score")
    requires_uncertainty = False
    _weighs_objectives: bool = True

    @_refuse_direction(2)
    def __init__(
        self,
        weights: np.ndarray | None = None,
        reference: Any = None,
    ):
        _validate_weights(self, weights)
        self.weights = weights
        self.reference = reference

    def compute_reference(
        self, archive: Archive, rng: np.random.Generator | None = None
    ) -> Any:
        """Return fixed reference if set, otherwise None."""
        return self.reference

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute scores based on predicted mean.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions. prediction.value shape: (n_samples, n_obj)
        reference : Any
            Not used. Accepted for interface compatibility.

        Returns
        -------
        np.ndarray
            Scores. shape: (n_samples,)
        """
        return _directed_mean(self, prediction)


@dataclass(frozen=True)
class CORSReference:
    """Prepared archive reference and beta for one CORS decision."""

    evaluated_x: np.ndarray
    beta: float


@register("acquisition.CORSDistance")
class CORSDistance(PointwiseAcquisition):
    """
    CORS distance-constrained predicted-mean acquisition function.

    Implements the auxiliary problem (CORS-AP) of the Constrained
    Optimization using Response Surfaces (CORS) method: the predicted-mean
    score used to rank candidates for the next costly evaluation is
    overridden to the worst possible value (``-np.inf``) for any candidate
    that violates the distance constraint::

        ||x - x_j|| >= beta_i * Delta_i,  j = 1, ..., k + i - 1

    i.e. whose minimum distance to every previously evaluated point falls
    below the current iteration's threshold ``beta_i * Delta_i``. ``beta_i``
    cycles through ``search_pattern``: the parameters are set by performing
    cycles of ``N + 1`` iterations, with ``beta_i = beta_{i + N + 1}`` for
    all ``i >= 1`` and ``1 >= beta_1 >= ... >= beta_{N+1} = 0`` in the cited work.
    saealib accepts any non-empty finite sequence of beta values in ``[0, 1]``;
    the paper's ordering and terminal-zero conditions are not required.
    ``prepare()`` resolves the entry of ``search_pattern`` selected by
    ``self.progress.decision_count``; the first decision uses
    ``search_pattern[0]``.
    The decision count is supplied by the runtime so repeated preparation
    caused by archive changes cannot skip a CORS phase. ``compute_reference()``
    remains available for context-free direct use and returns the first phase.

    Regis & Shoemaker (2005) define ``Delta_i`` as the maximin distance
    over the feasible domain D from the previously evaluated points::

        Delta_i = max_{x_tilde in D} min_j ||x_tilde - x_j||

    The exact domain-wide maximum is not available to an acquisition function,
    so when ``delta`` is ``None`` this implementation approximates it with
    the candidate pool in ``prediction.x`` as the cover points:
    ``max_c min_j ||candidate_c - evaluated_j||``. This approximation can
    underestimate ``Delta_i`` when a later candidate pool is concentrated in
    a promising region and therefore covers less of D than the full domain.
    Since ``beta <= 1`` guarantees that a maximin candidate in a non-empty
    pool is executable (equality is allowed), the approximation cannot silently
    leave no executable candidate and force an arbitrary choice.
    Passing a numeric ``delta`` opts into the legacy fixed distance scale.

    Because neither ``prediction.value`` nor the archive-derived
    ``reference`` carries candidate coordinates, this class reads the
    candidate design vectors from ``prediction.x`` when it is present, and
    otherwise from the ``candidates_x`` argument of ``evaluate()``. A direct
    ``score()`` call needs ``prediction.x``.

    Parameters
    ----------
    delta : float or None, optional
        Fixed distance scale for the current threshold ``beta_i * delta``.
        When ``None`` (the default), compute the paper's ``Delta_i`` at each
        score call from the candidate pool as an approximation. A numeric
        value preserves the legacy fixed-scale behavior.
    search_pattern : Sequence[float]
        The beta cycling sequence. Any non-empty sequence of finite values in
        ``[0, 1]`` is accepted. Defaults to the paper's own SP1 =
        ``<0.95, 0.25, 0.05, 0.03, 0>``; reported as the
        stronger of the two search patterns the paper tested on the
        Dixon-Szego benchmark suite.
    weights : np.ndarray or None
        Importance of each objective, shape: (n_obj,). The score is the sum of
        direction x weight x predicted mean. Values are finite and not negative;
        an objective with weight 0 is ignored, and at least one weight is
        positive. Not applied to predicted labels or ranks. ``None`` weighs all
        objectives equally.

    References
    ----------
    :cite:`regis2005cors`: Regis, R. G., & Shoemaker, C. A. (2005).
    Constrained global optimization of expensive black box functions using
    radial basis functions. *Journal of Global Optimization*, 31(1),
    153-171.
    """

    accepts = ("objective", "score")
    requires_uncertainty = False
    reads = ("progress.decision_count",)
    _weighs_objectives: bool = True

    @_refuse_direction(3)
    def __init__(
        self,
        delta: float | None = None,
        search_pattern: Sequence[float] = (0.95, 0.25, 0.05, 0.03, 0.0),
        weights: np.ndarray | None = None,
    ):
        if delta is not None:
            try:
                valid_delta = bool(np.isfinite(delta)) and bool(delta > 0)
            except (TypeError, ValueError):
                valid_delta = False
            if not valid_delta:
                raise ValidationError(
                    "acquisition.CORSDistance.delta must be finite and greater than 0"
                )
        self.delta = delta
        try:
            pattern = tuple(float(beta) for beta in search_pattern)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "acquisition.CORSDistance.search_pattern "
                "must be a sequence of finite beta values"
            ) from exc
        if not pattern:
            raise ValidationError(
                "acquisition.CORSDistance.search_pattern must not be empty"
            )
        if any(not np.isfinite(beta) or not 0.0 <= beta <= 1.0 for beta in pattern):
            raise ValidationError(
                "acquisition.CORSDistance.search_pattern "
                "beta values must be finite and "
                "between 0 and 1"
            )
        self.search_pattern = pattern
        _validate_weights(self, weights)
        self.weights = weights

    def compute_reference(
        self, archive: Archive, rng: np.random.Generator | None = None
    ) -> CORSReference:
        """Return the archive reference using the first beta phase.

        The runtime calls :meth:`prepare` so that the beta phase is derived
        from ``self.progress.decision_count``. Direct calls to this
        context-free hook use the first phase and do not retain mutable cycle
        state.
        """
        return CORSReference(
            evaluated_x=archive.x,
            beta=self.search_pattern[0],
        )

    def prepare(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        direction: np.ndarray | None = None,
    ) -> CORSReference:
        """Resolve the CORS reference for the current runtime decision.

        ``self.progress.decision_count`` counts confirmed evaluation plans, so
        it is unchanged by repeated preparation within a decision and advances
        by one for each new synchronous or asynchronous decision.
        """
        beta = self.search_pattern[
            self.progress.decision_count % len(self.search_pattern)
        ]
        return CORSReference(evaluated_x=archive.x, beta=beta)

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> Any:
        """Score candidates, taking missing coordinates from ``candidates_x``.

        When ``prediction`` carries ``x``, scoring is unchanged. Otherwise a
        shallow copy of the prediction receives a copy of ``candidates_x`` as
        ``x`` for this call; the prediction held by the surrogate manager is
        not changed.
        """
        if prediction is not None and prediction.x is None:
            prediction = copy.copy(prediction)
            prediction.x = np.array(candidates_x, dtype=float, copy=True)
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng=rng,
            prepared=prepared,
            direction=direction,
        )

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: CORSReference,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute predicted-mean scores, excluding distance-constraint violators.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions. prediction.value shape: (n_samples, n_obj).
            prediction.x holds the candidate design vectors when present,
            shape: (n_samples, n_features), aligned row-for-row with
            prediction.value. ``evaluate()`` supplies the candidate vectors
            when prediction.x is missing; a direct ``score()`` call requires
            prediction.x.
        reference : CORSReference
            The reference returned by :meth:`prepare` or
            :meth:`compute_reference`, including the current beta constraint.

        Returns
        -------
        np.ndarray
            Scores. shape: (n_samples,). Candidates whose minimum distance
            to every evaluated point in ``reference`` is below the current
            ``beta_i * Delta_i`` threshold receive ``-np.inf``. With
            ``delta=None``, ``Delta_i`` is the candidate-pool maximin
            distance; with an explicit ``delta``, it is that fixed value.

        Raises
        ------
        ValueError
            If ``prediction.x`` is missing or its row count does not
            match ``prediction.value``.
        ValidationError
            If ``reference`` is not a ``CORSReference``.
        """
        if not isinstance(reference, CORSReference):
            raise ValidationError(
                "acquisition.CORSDistance.score() "
                "requires an acquisition.CORSReference from "
                "prepare() or compute_reference()."
            )
        evaluated_x = reference.evaluated_x
        beta = reference.beta
        base = _directed_mean(self, prediction)
        scores = np.array(base, dtype=float, copy=True)  # never mutate prediction.value

        evaluated_x = (
            np.asarray(evaluated_x, dtype=float)
            if evaluated_x is not None
            else np.empty((0, 0))
        )
        if beta <= 0 or evaluated_x.shape[0] == 0:
            # beta_i == 0 makes the distance constraint trivially satisfied by
            # every point; an empty archive likewise leaves no constraint to check.
            return scores

        candidate_x = self._candidate_x(prediction)
        if candidate_x.shape[0] == 0:
            return scores

        min_dist = distance.cdist(candidate_x, evaluated_x).min(axis=1)
        delta_i = min_dist.max() if self.delta is None else self.delta
        threshold = beta * delta_i
        if threshold <= 0:
            return scores
        scores[min_dist < threshold] = -np.inf
        return scores

    @staticmethod
    def _candidate_x(prediction: SurrogatePrediction) -> np.ndarray:
        x = prediction.x
        if x is None:
            raise ValidationError(
                "acquisition.CORSDistance requires prediction.x (the candidate design "
                "vectors) to evaluate the distance constraint; the "
                "surrogate's predict() must populate it."
            )
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[0] != prediction.value.shape[0]:
            raise ValidationError(
                "prediction.x must have one row per candidate in "
                f"prediction.value (got {x.shape[0]} rows vs "
                f"{prediction.value.shape[0]})."
            )
        return x


_publish_public_module(
    "saealib.acquisition",
    [
        CORSDistance,
        CORSReference,
        MeanPrediction,
    ],
)
