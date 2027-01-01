"""Acquisition functions that evaluate candidate geometry against the archive.

These criteria do not use surrogate predictions; they operate directly on
candidate and archive design points.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.distance import cdist

from saealib._argument_checks import _positive_int
from saealib._public_module import _publish_public_module
from saealib.acquisition.base import _UNSET, AcquisitionFunction, AcquisitionResult

if TYPE_CHECKING:
    from saealib.population import Archive
    from saealib.surrogate._prediction import SurrogatePrediction


class Novelty(AcquisitionFunction):
    """
    Score = mean k-nearest-neighbor distance to archive. Larger = more novel.

    ``prediction`` is ignored -- this is an archive-only criterion.

    Parameters
    ----------
    k : int
        Number of nearest neighbors to average. Clamped to archive size.
    """

    accepts = ()
    requires_uncertainty = False

    # Pure x-space distance; no objective-space semantics to auto-inject.
    direction_sensitive: bool = False

    def __init__(self, k: int = 1):
        self.k = _positive_int("k", k)

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """Compute mean k-NN distance from each candidate to the archive."""
        if len(archive) == 0:
            scores = np.ones(len(candidates_x))
        else:
            dists = cdist(candidates_x, archive.x)
            k = min(self.k, dists.shape[1])
            scores = np.sort(dists, axis=1)[:, :k].mean(axis=1)
        return AcquisitionResult(scores=np.asarray(scores, dtype=np.float64))


class InverseDensity(AcquisitionFunction):
    """
    Score = inverse eps-NN density. Prefer candidates in sparse regions.

    ``prediction`` is ignored -- this is an archive-only criterion.

    Parameters
    ----------
    eps : float
        Radius for counting archive neighbors.
    """

    accepts = ()
    requires_uncertainty = False
    direction_sensitive: bool = False

    def __init__(self, eps: float = 1.0):
        self.eps = eps

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """Compute inverse eps-NN density for each candidate."""
        if len(archive) == 0:
            scores = np.ones(len(candidates_x))
        else:
            dists = cdist(candidates_x, archive.x)
            counts = (dists < self.eps).sum(axis=1)
            density = counts / len(archive)
            scores = 1.0 / (density + 1e-9)
        return AcquisitionResult(scores=np.asarray(scores, dtype=np.float64))


class MaximinDistance(AcquisitionFunction):
    """Score = min distance to other candidates + min distance to archive.

    Promotes diversity among candidates. ``prediction`` is ignored -- this is
    an archive-only criterion.

    Note: scores all candidates jointly. At small population sizes, score
    variance among candidates will be low -- this is expected behavior.
    """

    accepts = ()
    requires_uncertainty = False
    direction_sensitive: bool = False

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """Compute min intra-candidate distance plus min archive distance."""
        n = len(candidates_x)
        if n == 1:
            scores = np.ones(1)
        else:
            intra = cdist(candidates_x, candidates_x)
            np.fill_diagonal(intra, np.inf)
            archive_min = (
                cdist(candidates_x, archive.x).min(axis=1)
                if len(archive) > 0
                else np.ones(n)
            )
            scores = intra.min(axis=1) + archive_min
        return AcquisitionResult(scores=np.asarray(scores, dtype=np.float64))


_publish_public_module(
    "saealib.acquisition",
    [
        InverseDensity,
        MaximinDistance,
        Novelty,
    ],
)
