"""SurrogatePrediction: unified return type for all surrogate model predictions."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from saealib._migration import (
    _RENAMED_MEMBER_NAMES,
    _check_member,
    _missing_member_attribute,
    _wrap_keyword_member_check,
)
from saealib.exceptions import ValidationError

_OBJECTIVE_TARGET = "objective"
_SCORE_TARGET = "score"
_CONSTRAINT_TARGET = "constraint"
_KINDS = (_OBJECTIVE_TARGET, _SCORE_TARGET, _CONSTRAINT_TARGET)


@dataclass
class PredictedQuantity:
    """
    A single named prediction quantity.

    Attributes
    ----------
    value : np.ndarray
        Predicted values. shape: (n_samples, n_output)
    std : np.ndarray or None
        Predicted standard deviations (uncertainty). shape: (n_samples,
        n_output). None if this quantity provides no uncertainty estimate.
    covariance : np.ndarray or None
        Predicted covariance, when a surrogate provides joint uncertainty
        across samples or outputs. Shape is implementation-specific.
    samples : np.ndarray or None
        Posterior/Monte-Carlo samples backing this quantity, when available.
        Shape is implementation-specific.
    metadata : dict
        Implementation-specific additional information for this quantity.
    kind : str or None
        What the values are: ``"objective"``, ``"score"`` for labels or ranks
        where larger is better, or ``"constraint"``. ``None`` does not say it.
        A surrogate manager that declares ``predicts = "unknown"`` states it here.
    """

    value: np.ndarray
    std: np.ndarray | None = None
    covariance: np.ndarray | None = None
    samples: np.ndarray | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    kind: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in (None, *_KINDS):
            raise ValidationError(
                f"kind is {self.kind!r}; use one of {', '.join(map(repr, _KINDS))}"
            )
        self.value = _owned_matrix(self.value, "value")
        if self.std is not None:
            self.std = _owned_matrix(self.std, "std", self.value.shape)
        for name in ("covariance", "samples"):
            value = getattr(self, name)
            if value is not None:
                arr = np.asarray(value)
                if (
                    arr.dtype == object
                    or arr.ndim == 0
                    or arr.shape[0] != self.value.shape[0]
                ):
                    raise ValidationError(
                        f"{name} must have the same leading dimension as value"
                    )
                setattr(
                    self, name, np.array(arr, dtype=np.float64, order="C", copy=True)
                )


@dataclass
class SurrogatePrediction:
    """
    Unified return type for surrogate model predictions.

    ``quantities`` is the canonical representation: one named
    :class:`PredictedQuantity` per prediction output (e.g. ``"objective"``,
    ``"win_rate"``). ``value``/``std`` delegate to the quantity the prediction
    reads, ``"objective"`` by default, and raise ``KeyError`` when it is absent.

    Attributes
    ----------
    quantities : dict[str, PredictedQuantity]
        Named prediction quantities. Quantity names are unique, non-empty
        strings.
    x : np.ndarray or None
        The query points passed to ``predict()``. shape: (n_samples,
        n_features). None unless the surrogate populates it. Used by
        acquisition functions that have no other quantity to the points
        being scored (e.g. :class:`~saealib.acquisition.CORSDistance`,
        which otherwise takes the candidate vectors passed to ``evaluate()``).
    label : np.ndarray or None
        Predicted class labels. shape: (n_samples,).
        None unless the surrogate is a classification model.
    metadata : dict
        Implementation-specific additional information
        (e.g., SHAP values, gradient estimates).

    """

    quantities: dict[str, PredictedQuantity]
    x: np.ndarray | None = None
    label: np.ndarray | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    _main: str = field(default="objective", init=False, repr=False, compare=False)
    # Values that are conventionally used should be implemented
    # as attributes rather than metadata.

    def __post_init__(self) -> None:
        if not isinstance(self.quantities, dict):
            raise ValidationError(
                "surrogate.SurrogatePrediction.quantities must be a dict"
            )
        for name, quantity in self.quantities.items():
            if not isinstance(name, str) or not name:
                raise ValidationError(
                    "prediction quantity names must be non-empty strings"
                )
            if not isinstance(quantity, PredictedQuantity):
                raise ValidationError(
                    f"quantity {name!r} is not a surrogate.PredictedQuantity"
                )
        n = (
            next(iter(self.quantities.values())).value.shape[0]
            if self.quantities
            else 0
        )
        if any(quantity.value.shape[0] != n for quantity in self.quantities.values()):
            raise ValidationError(
                "all prediction quantities must have the same row count"
            )
        if self.x is not None:
            x = np.asarray(self.x)
            if x.ndim != 2 or x.dtype == object or x.shape[0] != n:
                raise ValidationError("prediction x must have shape (n, dim)")
            self.x = np.array(x, dtype=np.float64, order="C", copy=True)
        if self.label is not None:
            label = np.asarray(self.label)
            if label.shape != (n,) or label.dtype == object:
                raise ValidationError("prediction label must have shape (n,)")
            self.label = np.array(label, copy=True)

    def __getattr__(self, name: str) -> Any:
        return _missing_member_attribute(self, "surrogate_prediction", name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _RENAMED_MEMBER_NAMES:
            _check_member(
                "surrogate_prediction", name, "write", owner=type(self).__name__
            )
        super().__setattr__(name, value)

    @property
    def value(self) -> np.ndarray:
        """Return the value of the quantity this prediction reads."""
        return self.quantities[self._main].value

    @property
    def std(self) -> np.ndarray | None:
        """Return the std of the quantity this prediction reads."""
        return self.quantities[self._main].std

    @property
    def has_uncertainty(self) -> bool:
        """Return True if the quantity this prediction reads provides uncertainty."""
        quantity = self.quantities.get(self._main)
        return quantity is not None and quantity.std is not None

    @property
    def has_label(self) -> bool:
        """Return True if classification labels are available."""
        return self.label is not None

    def select_quantity(
        self, name: str, *, as_objective: bool = True
    ) -> SurrogatePrediction:
        """
        Project a single named quantity into a standalone ``SurrogatePrediction``.

        Parameters
        ----------
        name : str
            Quantity name to select. Raises ``KeyError`` if not present in
            ``self.quantities``.
        as_objective : bool, optional
            If True (default), the result's ``quantities`` is
            ``{"objective": self.quantities[name]}`` so ``.value``/``.std``
            resolve normally. If False, the result's ``quantities`` is
            ``{name: self.quantities[name]}``, preserving the original name
            for callers that want to project without claiming the quantity
            is the objective.

        Returns
        -------
        SurrogatePrediction
            A new prediction carrying forward ``self.x`` and
            ``self.metadata`` unchanged. The selected ``PredictedQuantity``
            (with its own ``covariance``/``samples``) is reused, not copied.
        """
        quantity = self.quantities[name]
        key = "objective" if as_objective else name
        return SurrogatePrediction(
            quantities={key: quantity}, x=self.x, metadata=self.metadata
        )

    @classmethod
    def objective(
        cls,
        value: np.ndarray,
        std: np.ndarray | None = None,
        x: np.ndarray | None = None,
        metadata: dict[str, object] | None = None,
    ) -> SurrogatePrediction:
        """
        Build a single-``"objective"``-quantity ``SurrogatePrediction``.

        Equivalent to constructing
        ``quantities={"objective": PredictedQuantity(value, std)}`` by hand.
        """
        return cls(
            quantities={"objective": PredictedQuantity(value=value, std=std)},
            x=x,
            metadata=metadata if metadata is not None else {},
        )


def _reading_quantity(prediction: Any, name: str) -> Any:
    """Return ``prediction`` reading quantity ``name`` through ``value``/``std``."""
    if not isinstance(prediction, SurrogatePrediction) or name == prediction._main:
        return prediction
    if name not in prediction.quantities:
        return prediction
    view = copy.copy(prediction)
    view._main = name
    return view


def _stored_kind(quantity: PredictedQuantity) -> str | None:
    """Return the kind recorded on ``quantity``."""
    return quantity.kind


def _with_stored_kind(quantity: PredictedQuantity, kind: str) -> PredictedQuantity:
    """Return a copy of ``quantity`` whose stored kind is ``kind``."""
    marked = copy.copy(quantity)
    marked.kind = kind
    return marked


def _quantity_kind(quantity: PredictedQuantity) -> str:
    """Return what ``quantity`` holds; one that does not say it counts as objectives."""
    return _stored_kind(quantity) or _OBJECTIVE_TARGET


def _target_kind_of_prediction(prediction: SurrogatePrediction | None) -> str:
    """Return what the quantity ``prediction`` reads holds."""
    quantity = (
        None
        if prediction is None
        else prediction.quantities.get(getattr(prediction, "_main", "objective"))
    )
    return _OBJECTIVE_TARGET if quantity is None else _quantity_kind(quantity)


def _with_kinds(
    prediction: SurrogatePrediction, kinds: Mapping[str, str]
) -> SurrogatePrediction:
    """Return ``prediction`` with the kind of each named quantity recorded on it."""
    quantities = dict(prediction.quantities)
    for name, kind in kinds.items():
        if name in quantities and _stored_kind(quantities[name]) != kind:
            quantities[name] = _with_stored_kind(quantities[name], kind)
    marked = copy.copy(prediction)
    marked.quantities = quantities
    return marked


def _objective_values_only(
    prediction: SurrogatePrediction | None,
) -> SurrogatePrediction | None:
    """Return ``prediction`` without an ``"objective"`` quantity of other values."""
    if _target_kind_of_prediction(prediction) == _OBJECTIVE_TARGET:
        return prediction
    assert prediction is not None
    remaining = copy.copy(prediction)
    remaining.quantities = {
        name: quantity
        for name, quantity in prediction.quantities.items()
        if name != "objective"
    }
    return remaining


def _owned_matrix(
    value: np.ndarray, name: str, expected: tuple[int, int | None] | None = None
) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 2 or arr.dtype == object:
        raise ValidationError(f"prediction {name} must have shape (n, n_output)")
    if expected is not None and (
        arr.shape[0] != expected[0]
        or (expected[1] is not None and arr.shape != expected)
    ):
        raise ValidationError(
            f"prediction {name} shape {arr.shape} does not match {expected}"
        )
    return np.array(arr, dtype=np.float64, order="C", copy=True)


SurrogatePrediction.__init__ = _wrap_keyword_member_check(
    SurrogatePrediction.__init__,
    scope="surrogate_prediction",
    owner="SurrogatePrediction",
)
