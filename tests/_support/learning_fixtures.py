"""Fixtures for prediction targets, row selectors, and fit scopes."""

from __future__ import annotations

import functools
from typing import Any, ClassVar

import numpy as np

from _support.sticky import StickyList
from saealib import AcquisitionResult
from saealib.acquisition import AcquisitionFunction
from saealib.population import Archive, PopulationAttribute
from saealib.problem import Problem
from saealib.surrogate import (
    PredictedQuantity,
    RegressionSurrogate,
    SklearnGPR,
    SurrogatePrediction,
)
from saealib.surrogate.fit_scope import FitScope
from saealib.surrogate.rows import (
    Nearest,
    RowSelector,
)
from saealib.surrogate.training_set import (
    Data,
    PredictionTarget,
)
from saealib.transform import StandardScaling


class RowCollection:
    """A minimal collection with objective and constraint columns."""

    def __init__(self, f: Any, g: Any | None = None) -> None:
        self.f = np.asarray(f, dtype=float)
        self.g = (
            np.empty((len(self.f), 0), dtype=float)
            if g is None
            else np.asarray(g, dtype=float)
        )

    def get_array(self, name: str) -> np.ndarray:
        return getattr(self, name)


class PenalizedTarget(PredictionTarget):
    """A custom target combining an objective and a constraint column."""

    direction = -1

    def values(self, data: Data) -> np.ndarray:
        return data.rows.get_array("f")[:, 0] + 10.0 * data.rows.get_array("g")[:, 0]


class ReverseRows(RowSelector):
    """A custom row selector that returns whole rows in reverse order."""

    def select(self, data: Data) -> np.ndarray:
        return np.arange(len(data.x), dtype=np.intp)[::-1]


class AuditedNearestRows(Nearest):
    """Nearest that records the difference from scaled distances."""

    def __init__(self, k: int = 50) -> None:
        super().__init__(k)
        self.max_difference: float | None = None

    def select(self, data: Data) -> np.ndarray:
        rows = np.asarray(data.x, dtype=float)
        candidates = np.atleast_2d(np.asarray(data.candidates, dtype=float))
        scales = rows.std(axis=0)
        scales[scales == 0] = 1.0
        expected = np.linalg.norm(
            (candidates[:, None, :] - rows[None, :, :]) / scales[None, None, :],
            axis=2,
        )
        actual = np.asarray(data.distances(data.candidates), dtype=float)
        self.max_difference = float(np.max(np.abs(actual - expected)))
        return super().select(data)


class EmptyRows(RowSelector):
    """A row selector that returns no rows."""

    def select(self, data: Data) -> np.ndarray:
        del data
        return np.empty(0, dtype=np.intp)


class AlternatingGroups(FitScope):
    """A custom fit scope assigning candidates alternately to two groups."""

    def groups(self, data: Data) -> np.ndarray:
        return np.arange(len(data.candidates), dtype=np.intp) % 2


def mixed_direction_problem() -> Problem:
    """Return a two-objective problem with one minimized and one maximized."""

    return Problem(
        func=lambda x: np.asarray([float(x[0]), float(x[1])]),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, 1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def sample_rows() -> RowCollection:
    """Return three rows with two objective and one constraint column."""

    return RowCollection(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
        [[4.0], [5.0], [6.0]],
    )


def selection_data(
    x: Any,
    *,
    candidates: Any | None = None,
    population_x: Any | None = None,
    rows: RowCollection | None = None,
) -> Data:
    """Return row-selection data with Euclidean distances to the given points."""

    matrix = np.asarray(x, dtype=float)
    return Data(
        x=matrix,
        candidates=candidates,
        population_x=population_x,
        rows=rows,
        archive="archive",
        population="population",
        distances=lambda points: np.sqrt(
            np.sum(
                (
                    np.atleast_2d(np.asarray(points, dtype=float))[:, None, :]
                    - matrix[None, :, :]
                )
                ** 2,
                axis=2,
            )
        ),
    )


class InPlaceStateModel(RegressionSurrogate):
    """A model whose fit rewrites its arrays in place."""

    default_transform: ClassVar = {"x": None}

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = float(offset)
        self._state = np.zeros(3)
        self._matrix = np.zeros((2, 2))
        self.calls = 0
        self.fail = False

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)[:, 0]
        self.calls += 1
        self._state[:] = [len(train_x), float(np.mean(values)), self.offset]
        self._matrix[:] = [[float(values[0]), 1.0], [2.0, float(values[-1])]]

    def predict(self, test_x: Any) -> SurrogatePrediction:
        if self.fail:
            raise RuntimeError("prediction failed")
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        value = np.full((rows, 1), self._state[1] + self._state[2])
        return SurrogatePrediction.objective(value=value)


class ToggleFailModel(InPlaceStateModel):
    """Fail prediction while fitted on the mean 2.0 state."""

    def fit(self, train_x: Any, train_y: Any) -> None:
        super().fit(train_x, train_y)
        self.fail = bool(self._state[1] == 2.0)


class UncopyableStateModel(InPlaceStateModel):
    """An in-place model that refuses to be copied."""

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        del memo
        raise RuntimeError("the model was copied")


class RecordingScaledModel(RegressionSurrogate):
    """Record the targets fit receives under the default scaling."""

    default_transform: ClassVar = {"x": None, "f": StandardScaling()}

    def __init__(self) -> None:
        self.seen_x: list[np.ndarray] = StickyList()
        self.seen_y: list[np.ndarray] = StickyList()
        self._values = np.zeros((1, 1))

    def fit(self, train_x: Any, train_y: Any) -> None:
        self.seen_x.append(np.array(train_x, dtype=float, copy=True))
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.seen_y.append(np.array(values, copy=True))
        self._values = np.array(values, copy=True)

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        mean = self._values.mean(axis=0).reshape(1, -1)
        return SurrogatePrediction.objective(value=np.tile(mean, (rows, 1)))


class RecordingGPR(SklearnGPR):
    """Record the targets each fit receives before fitting the GPR."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(optimizer=None, random_state=0, **kwargs)
        self.seen_y: list[np.ndarray] = StickyList()

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.seen_y.append(np.array(values, copy=True))
        return super().fit(train_x, train_y)


class JointScaledModel(RegressionSurrogate):
    """Predict a covariance for two objectives under the default scaling."""

    default_transform: ClassVar = {"x": None, "f": StandardScaling()}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        quantity = PredictedQuantity(
            value=np.zeros((rows, 2)),
            covariance=np.tile(np.eye(2), (rows, 1, 1)),
        )
        return SurrogatePrediction({"objective": quantity})


class CallsOtherModel(RecordingScaledModel):
    """Call another model fit from inside this model fit."""

    def __init__(self, callback: Any) -> None:
        super().__init__()
        self.callback = callback

    def fit(self, train_x: Any, train_y: Any) -> None:
        super().fit(train_x, train_y)
        self.callback(train_x, train_y)


class ArchiveRecorder(AcquisitionFunction):
    """Record the objective column an acquisition call reads."""

    accepts = ("objective",)
    requires_uncertainty = False

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = StickyList()

    def evaluate(
        self,
        candidates_x: Any,
        prediction: Any,
        archive: Any,
        rng: Any = None,
        **options,
    ) -> AcquisitionResult:
        del prediction, rng, options
        self.seen.append(np.array(archive.get_array("f")))
        return AcquisitionResult(scores=np.zeros(len(candidates_x)))


class JointPredictionModel(RegressionSurrogate):
    """Return a prediction with std, covariance, and samples."""

    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        value = np.column_stack([np.ones(rows), np.full(rows, 2.0)])
        std = np.column_stack([np.full(rows, 0.5), np.full(rows, 0.25)])
        covariance = np.tile(np.eye(2), (rows, 1, 1))
        samples = np.arange(rows * 3 * 2, dtype=float).reshape(rows, 3, 2)
        quantity = PredictedQuantity(value, std, covariance=covariance, samples=samples)
        return SurrogatePrediction({"objective": quantity})


class CovarianceJointPredictionModel(JointPredictionModel):
    """Return a prediction with covariance but no samples."""

    def predict(self, test_x: Any) -> SurrogatePrediction:
        base = super().predict(test_x)
        quantity = base.quantities["objective"]
        return SurrogatePrediction(
            {
                "objective": PredictedQuantity(
                    quantity.value, quantity.std, covariance=quantity.covariance
                )
            }
        )


class SamplesJointPredictionModel(JointPredictionModel):
    """Return a prediction with samples but no covariance."""

    def predict(self, test_x: Any) -> SurrogatePrediction:
        base = super().predict(test_x)
        quantity = base.quantities["objective"]
        return SurrogatePrediction(
            {
                "objective": PredictedQuantity(
                    quantity.value, quantity.std, samples=quantity.samples
                )
            }
        )


class SplitJointModel(RegressionSurrogate):
    """An independent-output model that returns joint uncertainty for its fit."""

    independent_outputs = True
    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.columns = 0

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.columns = values.shape[1]

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        value = np.zeros((rows, self.columns))
        std = np.ones((rows, self.columns))
        covariance = np.tile(np.eye(self.columns), (rows, 1, 1))
        samples = np.zeros((rows, 2, self.columns))
        return SurrogatePrediction(
            {
                "objective": PredictedQuantity(
                    value, std, covariance=covariance, samples=samples
                )
            }
        )


class SlotStateModel(RegressionSurrogate):
    """A model that stores fitted state in a slot."""

    __slots__ = ("mu",)
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y
        self.mu = 1.0

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.full((rows, 1), self.mu))


class BaseSlotStateModel(RegressionSurrogate):
    """A base model that stores fitted state in a slot."""

    __slots__ = ("base_mu",)
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y
        self.base_mu = 1.0

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.full((rows, 1), self.base_mu))


class ChildSlotStateModel(BaseSlotStateModel):
    """A child model whose inherited slot holds fitted state."""

    __slots__ = ()


class PrivateSlotStateModel(RegressionSurrogate):
    """A model whose fitted state is a private slot."""

    __slots__ = ("__mu",)
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y
        self.__mu = 1.0

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.full((rows, 1), self.__mu))


class ChildPrivateSlotStateModel(PrivateSlotStateModel):
    """A model that inherits a private slot holding fitted state."""

    __slots__ = ()


class EmptySlotStateModel(RegressionSurrogate):
    """A model whose slot is declared but never set."""

    __slots__ = ("unused",)
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.zeros((rows, 1)))


def state_problem() -> Problem:
    """Return a one-objective problem for binding models in state tests."""

    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


class _UncopyableValue:
    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        del memo
        raise RuntimeError("state data was copied")


class IndependentStateForbiddenModel(RecordingScaledModel):
    """Independent-output model that refuses any state data copy."""

    independent_outputs = True

    def __init__(self) -> None:
        super().__init__()
        self._guard = _UncopyableValue()


class PostFitRecordingModel(RecordingScaledModel):
    """Record target column counts seen by fit and post_fit."""

    def __init__(self) -> None:
        super().__init__()
        self.fit_columns: list[int] = StickyList()
        self.post_fit_columns: list[int] = StickyList()

    @staticmethod
    def _columns(values: Any) -> int:
        array = np.asarray(values, dtype=float)
        return 1 if array.ndim == 1 else int(array.shape[1])

    def fit(self, train_x: Any, train_y: Any) -> None:
        super().fit(train_x, train_y)
        self.fit_columns.append(self._columns(train_y))

    def post_fit(self, train_x: Any, train_y: Any, ctx: Any = None) -> None:
        del train_x, ctx
        self.post_fit_columns.append(self._columns(train_y))


class IndependentRecordingModel(RecordingScaledModel):
    """A recording model that declares outputs independent."""

    independent_outputs = True


class OverridingFitModel(IndependentRecordingModel):
    """An independent model whose own fit override drops that declaration."""

    def fit(self, train_x: Any, train_y: Any) -> None:
        return super().fit(train_x, train_y)


class OverridingFitDeclaredModel(IndependentRecordingModel):
    """An overriding-fit model that declares outputs independent itself."""

    independent_outputs = True

    def fit(self, train_x: Any, train_y: Any) -> None:
        return super().fit(train_x, train_y)


class OverridingPredictModel(IndependentRecordingModel):
    """An independent model that overrides predict, not fit."""

    def predict(self, test_x: Any) -> SurrogatePrediction:
        return super().predict(test_x)


class LinearChild(RegressionSurrogate):
    """Child model fit with a linear basis of the input features."""

    default_transform: ClassVar = {"x": None}
    power = 1

    def __init__(self) -> None:
        self.coef: np.ndarray | None = None

    def fit(self, train_x: Any, train_y: Any) -> None:
        rows = np.asarray(train_x, dtype=float)
        values = np.asarray(train_y, dtype=float).reshape(len(rows), -1)
        self.coef = np.linalg.lstsq(rows**self.power, values, rcond=None)[0]

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        assert self.coef is not None
        return SurrogatePrediction.objective(value=rows**self.power @ self.coef)


class SquareChild(LinearChild):
    """Child model fit with a squared basis of the input features."""

    power = 2


class BestChildModel(RegressionSurrogate):
    """Choose a new child model type for every fit."""

    independent_outputs = True
    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.child: LinearChild | None = None
        self.fit_calls = 0

    def fit(self, train_x: Any, train_y: Any) -> None:
        self.fit_calls += 1
        rows = np.asarray(train_x, dtype=float)
        values = np.asarray(train_y, dtype=float).reshape(len(rows), -1)
        children = [LinearChild(), SquareChild()]
        for child in children:
            child.fit(rows, values)
        self.child = min(
            children,
            key=lambda child: float(np.sum((child.predict(rows).value - values) ** 2)),
        )

    def predict(self, test_x: Any) -> SurrogatePrediction:
        assert self.child is not None
        return self.child.predict(test_x)


class FixedValueChild(RegressionSurrogate):
    """Child model that predicts one stored value."""

    default_transform: ClassVar = {"x": None}

    def __init__(self, value: float = 0.0) -> None:
        self.value = float(value)

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        self.value = float(np.mean(np.asarray(train_y, dtype=float)))

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(value=np.full((len(rows), 1), self.value))


class ShrinkingChildrenModel(RegressionSurrogate):
    """Hold two children after the first fit and one after later fits."""

    independent_outputs = True
    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.fits = 0
        self.children: list[FixedValueChild] = []

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        values = np.asarray(train_y, dtype=float).reshape(-1, 1)
        self.fits += 1
        count = 2 if self.fits == 1 else 1
        self.children = [FixedValueChild(float(np.mean(values))) for _ in range(count)]

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        assert self.children
        return SurrogatePrediction.objective(
            value=np.full((len(rows), 1), self.children[0].value)
        )


class BoundMethodModel(RegressionSurrogate):
    """Keep its predict helper as a bound method attribute."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.rule: Any = None

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        self.mean = np.mean(np.asarray(train_y, dtype=float), axis=0)
        self.rule = self._constant

    def _constant(self, rows: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        return np.tile(self.mean, (len(rows), 1))

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(value=self.rule(rows))


class PartialRuleModel(RegressionSurrogate):
    """Keep its predict helper as a partial of a bound method."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.rule: Any = None

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        self.mean = np.mean(np.asarray(train_y, dtype=float), axis=0)
        self.rule = functools.partial(self._shifted, 0.0)

    def _shifted(self, offset: float, rows: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        return np.tile(self.mean + offset, (len(rows), 1))

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(value=self.rule(rows))


class _ChildHolder:
    """Plain wrapper object holding a child component."""

    def __init__(self, child: FixedValueChild) -> None:
        self.child = child


class NestedChildModel(RegressionSurrogate):
    """Hold a child component inside a plain wrapper object."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.child: FixedValueChild | None = None
        self.holder: _ChildHolder | None = None

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        value = float(np.mean(np.asarray(train_y, dtype=float)))
        self.child = FixedValueChild(value)
        self.holder = _ChildHolder(self.child)

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        assert self.holder is not None
        return SurrogatePrediction.objective(
            value=np.full((len(rows), 1), self.holder.child.value)
        )


class SharedListModel(RegressionSurrogate):
    """Keep the same list in two attributes and depend on their identity."""

    default_transform: ClassVar = {"x": None}

    def __init__(self) -> None:
        self.values: list[float] = []
        self.alias: list[float] = []

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x
        self.values = [float(np.mean(np.asarray(train_y, dtype=float)))]
        self.alias = self.values

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        value = self.values[0] if self.values is self.alias else -1.0
        return SurrogatePrediction.objective(value=np.full((len(rows), 1), value))


def archive_with_columns(x: Any, f: Any) -> Archive:
    """Return an archive with two-dimensional objective columns."""

    matrix = np.asarray(x, dtype=float)
    objectives = np.asarray(f, dtype=float)
    attrs = [
        PopulationAttribute("x", np.float64, (matrix.shape[1],)),
        PopulationAttribute("f", np.float64, (objectives.shape[1],)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    archive = Archive(attrs, init_capacity=len(matrix) + 4)
    for index in range(len(matrix)):
        archive.add(
            x=matrix[index],
            f=objectives[index],
            g=np.empty(0, dtype=float),
            cv=0.0,
        )
    return archive
