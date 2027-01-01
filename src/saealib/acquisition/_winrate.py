"""WinRate acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.acquisition.base import (
    _UNSET,
    AcquisitionFunction,
    AcquisitionResult,
)
from saealib.registry import register
from saealib.surrogate._prediction_meaning import _quantity_read

if TYPE_CHECKING:
    from saealib.population import Archive
    from saealib.surrogate._prediction import SurrogatePrediction


@register("acquisition.WinRate")
class WinRate(AcquisitionFunction):
    """
    Read the aggregated pairwise win rate from a ``"win_rate"`` quantity.

    Pairs with
    :class:`~saealib.surrogate.manager.Pairwise`, whose
    :meth:`~saealib.surrogate.manager.Pairwise.predict`
    performs the full reference-sampling + pair-construction +
    ``predict_proba()`` + per-candidate win-rate-aggregation sequence and
    returns it as a ``"win_rate"`` prediction quantity. This acquisition does
    not itself compute anything -- the win rate is a model prediction, not a
    post-hoc acquisition score over an independent prediction: the
    ``(candidate, reference)`` pairs it would need to
    predict on are not known until the manager's own reference-sampling
    logic runs, and ``AcquisitionFunction`` deliberately has no
    ``Surrogate``/``SurrogateManager`` access to construct and predict on
    them itself.
    """

    accepts = ("score",)
    requires_uncertainty = False
    quantities = ("win_rate",)
    # Win rate is not an objective-space quantity; it has no direction.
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
        """
        Read the ``"win_rate"`` quantity's value as the score.

        Parameters
        ----------
        prediction : SurrogatePrediction or None
            Must carry a ``"win_rate"`` quantity, e.g. as returned by
            ``Pairwise.predict()``.

        Returns
        -------
        AcquisitionResult
            ``scores`` is ``prediction.quantities["win_rate"].value[:, 0]``.
            Higher is better.

        Raises
        ------
        TypeError
            If ``prediction is None``.
        """
        if prediction is None:
            raise TypeError(f"{_component_name(self)} requires a prediction, got None")
        return AcquisitionResult(
            scores=np.array(
                prediction.quantities[_quantity_read(self)].value[:, 0],
                dtype=np.float64,
                copy=True,
            )
        )


_publish_public_module("saealib.acquisition", [WinRate])
