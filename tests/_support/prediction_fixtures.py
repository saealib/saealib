"""Fixed prediction quantities and recording acquisitions for strategy tests."""

from __future__ import annotations

import numpy as np

from _support.sticky import StickyList
from saealib.acquisition import AcquisitionFunction, AcquisitionResult
from saealib.surrogate import (
    PredictedQuantity,
    SurrogatePrediction,
)
from saealib.surrogate.manager import SurrogateManager


class FixedQuantityManager(SurrogateManager):
    """Return fixed prediction quantities for a fixed candidate batch."""

    predicts = "unknown"
    provides_uncertainty = False

    def __init__(self, quantities: dict[str, tuple[np.ndarray, str]]) -> None:
        self.quantities = quantities

    def fit(self, archive, **options):
        del archive, options

    def predict(self, candidates_x, archive, **options):
        del archive, options
        return SurrogatePrediction(
            quantities={
                name: PredictedQuantity(
                    value=np.array(values, dtype=np.float64, copy=True),
                    kind=kind,
                )
                for name, (values, kind) in self.quantities.items()
            }
        )


class FixedScoreAcquisition(AcquisitionFunction):
    """Return fixed scores and record every prediction value seen."""

    accepts = ("objective",)
    requires_uncertainty = False
    direction_sensitive = False

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float64)
        self.seen: list[np.ndarray | None] = StickyList()

    def evaluate(  # ty: ignore[incompatible-method-override]
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ) -> AcquisitionResult:
        del candidates_x, archive, rng, prepared
        seen = None if prediction is None else np.asarray(prediction.value).copy()
        self.seen.append(seen)
        return AcquisitionResult(scores=self.scores.copy())


class ConstraintScoreAcquisition(FixedScoreAcquisition):
    """Read a constraint-named quantity and return fixed scores."""

    accepts = ("constraint",)
    quantities = ("constraint",)


class ObjectiveValueAcquisition(AcquisitionFunction):
    """Return the negated predicted objective values and record them."""

    accepts = ("objective",)
    requires_uncertainty = False
    direction_sensitive = False

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = StickyList()

    def evaluate(  # ty: ignore[incompatible-method-override]
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ) -> AcquisitionResult:
        del candidates_x, archive, rng, prepared
        values = np.asarray(prediction.value, dtype=np.float64).copy()
        self.seen.append(values)
        return AcquisitionResult(scores=-values[:, 0].copy())
