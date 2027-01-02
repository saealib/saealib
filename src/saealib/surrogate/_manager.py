"""Surrogate managers for fitting models and producing predictions.

Responsibility split:
  Surrogate           -- fits a model and predicts SurrogatePrediction
  AcquisitionFunction -- converts SurrogatePrediction to scalar scores
  SurrogateManager    -- coordinates training and prediction; exposes predict()

Classes
-------
Global
    Fits once on the full archive; batch predict.
Local
    Fits a local KNN model per candidate.
Composite
    Composes named predictions from multiple sub-managers.
Pairwise
    Fits a pairwise classifier and predicts per-candidate win rates.

Combine functions
-----------------
product_combine
    Element-wise product of score arrays (e.g. EI x PoF).
rank_weighted_combine
    Returns a combine function that rank-normalises then takes a weighted average.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import getattr_static
from typing import TYPE_CHECKING, Any, ClassVar, Final, cast

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._component_names import _component_name
from saealib.algorithm.base import _require_role
from saealib.component._declared import _MISSING_CODE, _UNKNOWN_CODE, Declared
from saealib.component._transformed_calls import _search_transform
from saealib.component.base import Component, _role_context
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import _find_registered_name, register
from saealib.surrogate._prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
    PredictedQuantity,
    SurrogatePrediction,
    _stored_kind,
    _with_kinds,
)
from saealib.surrogate._prediction_meaning import _KIND_NAMES
from saealib.surrogate.accuracy_evaluator import (
    AccuracyEvaluator,
    SurrogateAccuracy,
    _accuracy_copy,
    _pooled_accuracy,
    _readable_values,
)
from saealib.surrogate.base import ComparisonSurrogate, PostFitSurrogate, Surrogate
from saealib.surrogate.training_set import (
    ArchiveObjective,
    KNNConstraintObjective,
    KNNObjective,
    PairwiseComparison,
    TrainingData,
    TrainingSet,
    _collection_features,
    _finite_training_data,
    _learned_constraint_columns,
    _require_archive_rows,
    _require_finite_training_rows,
    _target_kind_of,
    _uses_bundled_objective_kind,
)

if TYPE_CHECKING:
    from saealib.population import Archive


def product_combine(scores: list[np.ndarray]) -> np.ndarray:
    """Combine scores by element-wise product.

    Parameters
    ----------
    scores : list[np.ndarray]
        Score arrays, each shape ``(n_candidates,)``.

    Returns
    -------
    np.ndarray
        Element-wise product. shape: ``(n_candidates,)``.
    """
    return np.prod(np.stack(scores, axis=0), axis=0)


def rank_weighted_combine(
    weights: np.ndarray | None = None,
) -> Callable[[list[np.ndarray]], np.ndarray]:
    """Return a combine function that rank-normalises then takes a weighted average.

    Parameters
    ----------
    weights : np.ndarray or None
        Weights for each manager. If None, uniform weights are used.
        Need not sum to 1; they are normalised internally.

    Returns
    -------
    callable
        A function ``(list[np.ndarray]) -> np.ndarray`` suitable for
        ``Composite``.
    """
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
    else:
        w = None  # resolved lazily to uniform at call time

    def _combine(score_list: list[np.ndarray]) -> np.ndarray:
        normalized = [_rank_normalize(s) for s in score_list]
        _w = w if w is not None else np.full(len(normalized), 1.0 / len(normalized))
        return (np.stack(normalized, axis=0) * _w[:, None]).sum(axis=0)

    return _combine


_MANAGER_OWNER = "a surrogate manager"
_LOCAL_NEIGHBORS_ADVICE = (
    "n_neighbors is stored on the child that uses it: change "
    "strategy.surrogate_manager.training_set (n_neighbors), or with targets "
    "strategy.surrogate_manager.rows (k)."
)


_DEFAULT_MANAGER_MARKER = "_default_surrogate_manager"
_DEFAULT_OWNER_MARKER = "_default_owner_marker"
_DEFAULT_TARGETS_MARKER = "_default_surrogate_targets"
_LIBRARY_TARGETS = ["f", "g"]


class _DefaultManagerToken:
    """Shared validity token of an untouched default surrogate manager."""

    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active = True

    def __deepcopy__(self, memo: dict[int, Any]) -> _DefaultManagerToken:
        copied = type(self)()
        memo[id(self)] = copied
        copied.active = self.active
        return copied


def _mark_default_manager(manager: Any) -> None:
    """Record that ``manager`` was created by a framework default."""
    token = _DefaultManagerToken()
    object.__setattr__(manager, _DEFAULT_OWNER_MARKER, token)
    object.__setattr__(manager, _DEFAULT_MANAGER_MARKER, token)
    for name in ("training_set", "rows", "fit_scope"):
        child = getattr(manager, name, None)
        if child is not None and hasattr(child, "__dict__"):
            object.__setattr__(child, _DEFAULT_OWNER_MARKER, token)


def _is_default_manager(manager: Any) -> bool:
    """Return whether ``manager`` is still an untouched framework default."""
    token = getattr(manager, _DEFAULT_MANAGER_MARKER, None)
    if not (isinstance(token, _DefaultManagerToken) and token.active):
        return False
    for name in ("training_set", "rows", "fit_scope"):
        child = getattr(manager, name, None)
        if (
            child is not None
            and hasattr(child, "__dict__")
            and getattr(child, _DEFAULT_OWNER_MARKER, None) is not token
        ):
            return False
    return True


def _mark_library_targets(manager: Any) -> None:
    """Record that ``manager`` received its target list from the library."""
    object.__setattr__(manager, _DEFAULT_TARGETS_MARKER, True)


def _matches_library_targets(manager: Any) -> bool:
    """Return whether ``manager`` still holds the library's target list."""
    return (
        isinstance(manager, SurrogateManager)
        and getattr(manager, "_target_declarations", None) is not None
        and getattr(manager, "targets", None) == _LIBRARY_TARGETS
    )


def _has_library_targets(manager: Any) -> bool:
    """Return whether ``manager``'s targets were chosen by the library."""
    return getattr(
        manager, _DEFAULT_TARGETS_MARKER, None
    ) is True and _matches_library_targets(manager)


def _matches_default_manager_settings(manager: Any) -> bool:
    """Return whether ``manager``'s own settings match a framework default.

    The surrogate is deliberately ignored: changing its kernel or parameters
    keeps the manager a default manager.  This check is only used for a manager
    whose serialized specification carries the default marker.
    """
    from saealib._defaults._builtin import _default_composition
    from saealib.component._transforms import _own_setting
    from saealib.surrogate.base import ComparisonSurrogate
    from saealib.surrogate.fit_scope import PerCandidate
    from saealib.surrogate.rows import Nearest

    if not isinstance(manager, SurrogateManager):
        return False
    if _own_setting(manager) is not None:
        return False
    if getattr(manager, "accuracy_evaluator", None) is not None:
        return False
    surrogate = getattr(manager, "surrogate", None)
    if surrogate is None or isinstance(surrogate, ComparisonSurrogate):
        return False
    default = _default_composition().get("surrogate_manager")
    if not isinstance(default, Mapping) or not isinstance(default.get("type"), str):
        return False
    if _find_registered_name(type(manager)) != default["type"]:
        return False
    declarations = getattr(manager, "_target_declarations", None)
    if declarations is not None:
        rows = getattr(manager, "rows", None)
        scope = getattr(manager, "fit_scope", None)
        return (
            getattr(manager, "targets", None) == ["f", "g"]
            and isinstance(rows, Nearest)
            and getattr(rows, "k", None) == 50
            and getattr(rows, "around", None) is None
            and _own_setting(rows) is None
            and isinstance(scope, PerCandidate)
            and _own_setting(scope) is None
        )
    params = default.get("params")
    if not isinstance(params, Mapping):
        return False
    default_set = params.get("training_set")
    if not isinstance(default_set, Mapping):
        return False
    training_set = getattr(manager, "training_set", None)
    if _find_registered_name(type(training_set)) != default_set.get("type"):
        return False
    default_params = default_set.get("params")
    if not isinstance(default_params, Mapping):
        return False
    if getattr(training_set, "n_neighbors", None) != default_params.get("n_neighbors"):
        return False
    if _own_setting(training_set) is not None:
        return False
    return (
        getattr(manager, "targets", None) is None
        and getattr(manager, "rows", None) is None
        and getattr(manager, "fit_scope", None) is None
    )


def _has_post_fit(surrogate: Surrogate) -> bool:
    """Return whether ``surrogate`` overrides or carries a post-fit hook."""
    if "post_fit" in vars(surrogate):
        return True
    method = type(surrogate).post_fit
    if method is Surrogate.post_fit:
        return False
    if method is PostFitSurrogate.post_fit and isinstance(surrogate, PostFitSurrogate):
        return _has_post_fit(surrogate.inner)
    return True


def _call_post_fit(
    surrogate: Surrogate, train_x: np.ndarray, train_y: np.ndarray, ctx: Any
) -> None:
    """Call the surrogate's post-fit hook inside the surrogate's role."""
    with _role_context(surrogate):
        surrogate.post_fit(train_x, train_y, ctx)


def _loo_accuracy(
    surrogate: Surrogate,
    rows_x: np.ndarray,
    rows_y: np.ndarray,
    n_neighbors: int,
    accuracy_evaluator: AccuracyEvaluator,
    search_x: np.ndarray,
) -> SurrogateAccuracy:
    """Compute leave-one-out accuracy with self-exclusion.

    ``search_x`` holds the rows in the coordinates neighbours are searched in.
    """
    rows_y = np.atleast_2d(rows_y.T).T
    n = len(rows_x)
    if n < 2:
        return SurrogateAccuracy()
    k = min(n_neighbors, n - 1)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        loo_x = rows_x[mask]
        loo_y = rows_y[mask]
        dists = np.sum((search_x[mask] - search_x[i]) ** 2, axis=1)
        idx = np.argsort(dists)[:k]
        with _accuracy_copy(surrogate, i) as surrogate_copy:
            surrogate_copy.fit(loo_x[idx], loo_y[idx])
            prediction = surrogate_copy.predict(rows_x[i : i + 1])
        predicted = _readable_values(prediction, rows_y[i : i + 1])
        if predicted is not None:
            pairs.append((rows_y[i : i + 1], predicted))
    return _pooled_accuracy(pairs, accuracy_evaluator.metrics)


def _held_out_row(kind: str, train_x: np.ndarray, x: np.ndarray) -> int:
    """Return the training row a local model leaves out for the candidate ``x``.

    Objective values leave out the first row.  Rows of labels are sorted by label,
    so the first one would always hold the same label; they leave out the closest.
    """
    if kind == _OBJECTIVE_TARGET:
        return 0
    if train_x.shape[1:] != np.shape(x):
        return 0
    return int(np.argmin(np.sum((train_x - x) ** 2, axis=1)))


def _local_predict(
    surrogate: Surrogate,
    candidates_x: np.ndarray,
    build_data: Callable[[np.ndarray], TrainingData],
    after_fit: Callable[[np.ndarray, np.ndarray], None],
    held_out_row: Callable[[np.ndarray, np.ndarray], int],
    accuracy_evaluator: AccuracyEvaluator | None,
) -> tuple[SurrogatePrediction, SurrogateAccuracy | None]:
    """Fit one local model per candidate and predict each candidate.

    The accuracy is ``None`` without an evaluator.  With one, each model is
    fitted without one row, which it then predicts.
    """
    predictions: list[SurrogatePrediction] = []
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for x in candidates_x:
        data = build_data(x)
        train_x, train_y = data.train_x, data.train_y
        held: tuple[np.ndarray, np.ndarray] | None = None
        if accuracy_evaluator is not None and len(train_x) >= 2:
            row = held_out_row(train_x, x)
            held = (
                train_x[row : row + 1],
                np.atleast_2d(train_y[row : row + 1].T).T,
            )
            train_x = np.delete(train_x, row, axis=0)
            train_y = np.delete(train_y, row, axis=0)
        surrogate.fit(train_x, train_y)
        after_fit(train_x, train_y)
        predictions.append(surrogate.predict(np.asarray(x)[None, :]))
        if held is not None:
            predicted = _readable_values(surrogate.predict(held[0]), held[1])
            if predicted is not None:
                pairs.append((held[1], predicted))
    accuracy = (
        None
        if accuracy_evaluator is None
        else _pooled_accuracy(pairs, accuracy_evaluator.metrics)
        if pairs
        else SurrogateAccuracy()
    )
    return _stack_predictions(predictions), accuracy


def _pairwise_win_rates(
    surrogate: ComparisonSurrogate,
    candidates_x: np.ndarray,
    archive_x: np.ndarray,
    n_ref: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return per-candidate mean win rate against sampled archive references."""
    n_archive = len(archive_x)
    n_ref = min(n_ref, n_archive)
    if n_ref < n_archive:
        ref_idx = rng.choice(n_archive, size=n_ref, replace=False)
        ref_x = archive_x[ref_idx]
    else:
        ref_x = archive_x
    win_rates = np.empty(len(candidates_x))
    for i, x_c in enumerate(candidates_x):
        pairs = np.stack([np.concatenate([x_c, x_r]) for x_r in ref_x])
        pred = surrogate.predict_proba(pairs)
        win_rates[i] = float(np.mean(pred.value[:, 0]))
    return win_rates


_FROM_TRAINING_SET = "training_set"
_NOT_STATED = "unknown"


@dataclass(frozen=True)
class _StatedKind:
    kind: str | None = None
    needs_mark: bool = False
    named: bool | None = None


def _stated_kind(
    stated: Any, name: str, quantity_kind: str | None = None
) -> _StatedKind:
    """Interpret ``predicts`` for one quantity ``name``."""
    if isinstance(stated, Mapping):
        if name not in stated:
            return _StatedKind(named=False)
        value = stated[name]
        if value == _NOT_STATED:
            return _StatedKind(needs_mark=True, named=True)
        return _StatedKind(kind=value, named=True)
    if name == "objective":
        if stated == _NOT_STATED:
            return _StatedKind(needs_mark=True, named=True)
        return _StatedKind(kind=stated, named=True)
    if quantity_kind is None:
        if stated == _NOT_STATED:
            return _StatedKind(needs_mark=True, named=None)
        return _StatedKind(kind=stated, named=None)
    return _StatedKind(named=None)


_PREDICTS = Declared(
    {
        _FROM_TRAINING_SET: "what the training set holds",
        **_KIND_NAMES,
        _NOT_STATED: "each surrogate.PredictedQuantity states its kind",
    },
    about=("predict",),
    meaning="what its predictions hold",
    by_quantity=True,
    derived=True,
)
_PROVIDES_UNCERTAINTY = Declared(
    {
        True: "returns uncertainty estimates (std)",
        False: "returns none",
        _NOT_STATED: "not known in advance",
    },
    about=("predict",),
    meaning="whether it returns uncertainty estimates",
    by_quantity=True,
    derived=True,
)


class SurrogateManager(Component):
    """Fit surrogates and predict candidates for a run.

    Attributes
    ----------
    reports_surrogate_accuracy : bool
        Declaration that the component reports a surrogate accuracy.  A
        component that sets it to ``True`` exposes its last accuracy as
        ``last_accuracy``, and the run's observation publishes that value at
        the component's position.
    last_accuracy : SurrogateAccuracy or None
        Accuracy metrics computed after the most recent fit or prediction.
    predicts : str or mapping
        What the predictions hold: ``"objective"``, ``"score"``, or
        ``"constraint"``, ``"training_set"`` for the ``target_kind`` of the
        training set, ``"unknown"`` when every returned quantity states its
        ``kind``, or a mapping from the names of the returned quantities to these. A
        class that defines ``predict()`` states it. ``None`` as long as ``predict()``
        is the one of this class: the value follows from the parts.
    provides_uncertainty : bool, str, or mapping
        Whether the predictions have uncertainty estimates: ``True``, ``False``,
        ``"unknown"``, or a mapping from quantity names. Stated like ``predicts``.
    """

    reads = (
        "progress.step",
        "progress.fe",
        "progress.gen",
        "progress.decision_count",
    )
    reports_surrogate_accuracy: ClassVar[bool] = True
    last_accuracy: SurrogateAccuracy | None = None
    surrogate: Any
    training_set: Any
    predicts: str | Mapping[str, str] | None = cast(Any, _PREDICTS)
    provides_uncertainty: bool | str | Mapping[str, bool | str] | None = cast(
        Any, _PROVIDES_UNCERTAINTY
    )

    def fit(
        self,
        archive: Archive,
        *,
        population: Any = None,
        comparator: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        """Fit the manager's surrogate on the archive."""
        self._fit(archive, population, comparator, feature_encoder)

    def _fit(self, archive, population, comparator, feature_encoder):
        raise NotImplementedError

    def _training_data(
        self, archive, population, candidate_x, comparator, feature_encoder
    ):
        data = self.training_set.build(
            archive,
            population,
            candidate_x=candidate_x,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )
        kind = _target_kind_of(self.training_set)
        if kind in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET):
            built = len(data.train_x)
            data = _finite_training_data(data)
        if len(data.train_x) == 0:
            if kind in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET):
                _require_finite_training_rows(
                    archive, _component_name(self.training_set), kind, built > 0
                )
            _require_archive_rows(archive, _component_name(self.training_set))
        return data

    def _fit_batch(self, archive, population, comparator, feature_encoder):
        data = self._training_data(
            archive, population, None, comparator, feature_encoder
        )
        self.surrogate.fit(data.train_x, data.train_y)
        if _has_post_fit(self.surrogate):
            _call_post_fit(self.surrogate, data.train_x, data.train_y, self.progress)
        return data

    def _maybe_fit(self, refit, archive, population, comparator, enc):
        if refit:
            self.fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=enc,
            )

    def predict(
        self,
        candidates_x: np.ndarray,
        archive: Archive,
        *,
        refit: bool = True,
        population: Any = None,
        comparator: Any = None,
        feature_encoder: Any = None,
    ) -> SurrogatePrediction:
        """Predict the candidates from the archive."""
        prediction = self._predict(
            candidates_x,
            archive,
            refit,
            population,
            comparator,
            feature_encoder,
        )
        from saealib.component._bindings import _binding_of

        binding = _binding_of(self)
        problem = None if binding is None else binding.problem
        if problem is not None and not _DEFER_COMPUTED_CONSTRAINTS.get():
            prediction = _with_computed_constraints(
                problem, candidates_x, prediction, feature_encoder=feature_encoder
            )
        return prediction

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        raise NotImplementedError

    def on_generation_end(self, gen: int, archive: Archive) -> None:
        """End-of-generation hook; subclasses may forward or update state."""

    def _finished_call(self, method: str, result: Any) -> Any:
        return _recorded(self, result) if method == "predict" else result

    def _quantity_kind(self, name: str = "objective") -> str | None:
        """Return what the prediction quantity ``name`` will hold.

        ``None`` means that the manager does not tell, and ``""`` that it
        returns no ``"objective"`` quantity.
        """
        stated = _PREDICTS.read(self)
        if stated is None:
            return self._derived_quantity_kind(name)
        statement = _stated_kind(stated, name)
        if statement.named is False:
            return "" if name == "objective" else None
        if statement.named is None or statement.needs_mark:
            return None
        if statement.kind == _FROM_TRAINING_SET:
            return self._prediction_kind()
        return statement.kind

    def _derived_quantity_kind(self, name: str) -> str | None:
        """Return the kind of ``name`` when only the parts tell it."""
        del name
        return None

    def _prediction_kind(self) -> str:
        """Return what a surrogate fitted on the training set predicts."""
        training_set = getattr(self, "training_set", None)
        if training_set is None:
            raise ConfigurationError(
                f"{_component_name(self)}.{_PREDICTS.name} is {_FROM_TRAINING_SET!r}, "
                "but the manager holds no training set. State 'unknown' if it returns "
                "the predictions of another manager",
                code=_UNKNOWN_CODE,
            )
        return _target_kind_of(training_set)


_DEFER_COMPUTED_CONSTRAINTS: Final[ContextVar[bool]] = ContextVar(
    "saealib_defer_computed_constraints", default=False
)


@contextmanager
def _defer_computed_constraints():
    token = _DEFER_COMPUTED_CONSTRAINTS.set(True)
    try:
        yield
    finally:
        _DEFER_COMPUTED_CONSTRAINTS.reset(token)


def _evaluation_payload_rows(
    problem: Any,
    candidates_x: Any,
    *,
    genomes: Any = None,
    feature_encoder: Any = None,
    candidate_ids: Any = None,
) -> list[Any] | None:
    """Return the rows the evaluator gives to constraint functions."""
    from saealib.population.genome import DenseVectorBatch, GenomeBatch
    from saealib.problem._problem import _function_x

    if genomes is None:
        from saealib.surrogate.training_set import (
            _dense_feature_path,
            _effective_feature_encoder,
        )

        space = getattr(problem, "space", None)
        if space is None or not _dense_feature_path(
            space, _effective_feature_encoder(space, feature_encoder)
        ):
            return None
        points = np.atleast_2d(np.asarray(candidates_x, dtype=float))
        genomes = DenseVectorBatch(points)
    if not isinstance(genomes, GenomeBatch):
        return None
    from saealib.evaluator import (
        EvaluationQuery,
        _payload_value,
    )

    if candidate_ids is None:
        ids = np.arange(len(genomes), dtype=np.int64)
    else:
        ids = np.asarray(candidate_ids, dtype=np.int64)
        if ids.shape != (len(genomes),):
            ids = np.arange(len(genomes), dtype=np.int64)
    query = EvaluationQuery(request_id=np.int64(0), candidate_ids=ids)
    adapter = getattr(problem, "evaluation_adapter", None)
    if adapter is not None:
        payload = adapter.transform(genomes, query)
        convert = False
    elif isinstance(genomes, DenseVectorBatch):
        payload = _function_x(problem, genomes.array)
        convert = False
    else:
        payload = genomes
        convert = True
    rows = []
    for index in range(len(genomes)):
        row = _payload_value(payload, index)
        rows.append(_function_x(problem, row) if convert else row)
    return rows


def _with_computed_constraints(
    problem: Any,
    candidates_x: Any,
    prediction: SurrogatePrediction,
    *,
    genomes: Any = None,
    feature_encoder: Any = None,
    candidate_ids: Any = None,
) -> SurrogatePrediction:
    """Fill the constraints marked ``computed=True`` with direct values."""
    if getattr(prediction, "_computed_constraints_filled", False):
        return prediction
    constraints = tuple(getattr(problem, "constraints", None) or ())
    computed = [
        (index, constraint)
        for index, constraint in enumerate(constraints)
        if getattr(constraint, "computed", False)
    ]
    if not computed:
        return prediction
    learned = [
        index
        for index, constraint in enumerate(constraints)
        if not getattr(constraint, "computed", False)
    ]
    all_computed = len(computed) == len(constraints)
    quantities = [
        (name, quantity)
        for name, quantity in prediction.quantities.items()
        if _stored_kind(quantity) == _CONSTRAINT_TARGET
        and quantity.value.ndim == 2
        and quantity.value.shape[1] in (len(constraints), len(learned))
    ]
    if not quantities and not all_computed:
        return prediction
    rows = _evaluation_payload_rows(
        problem,
        candidates_x,
        genomes=genomes,
        feature_encoder=feature_encoder,
        candidate_ids=candidate_ids,
    )
    if rows is None:
        if _DEFER_COMPUTED_CONSTRAINTS.get():
            return prediction
        raise ConfigurationError(
            "computed constraints cannot be evaluated from encoded feature "
            "coordinates; use the optimizer runtime or pass the candidate genomes"
        )
    if not rows:
        return prediction
    values = np.empty((len(rows), len(computed)), dtype=float)
    for row_index, evaluated in enumerate(rows):
        for column, (_index, constraint) in enumerate(computed):
            values[row_index, column] = float(constraint.evaluate(evaluated))
    updated = dict(prediction.quantities)
    if all_computed and not quantities:
        updated["constraint"] = PredictedQuantity(
            value=values.copy(),
            std=np.zeros_like(values),
            kind=_CONSTRAINT_TARGET,
        )
    for name, quantity in quantities:
        if quantity.value.shape[0] != len(rows):
            continue
        if all_computed and quantity.std is None:
            std = np.zeros((len(rows), quantity.value.shape[1]), dtype=float)
        else:
            std = (
                None
                if quantity.std is None
                else np.array(quantity.std, dtype=float, copy=True)
            )
        if quantity.value.shape[1] == len(constraints):
            value = np.array(quantity.value, dtype=float, copy=True)
            for column, (index, _constraint) in enumerate(computed):
                value[:, index] = values[:, column]
                if std is not None:
                    std[:, index] = 0.0
        else:
            value = np.full((len(rows), len(constraints)), np.nan, dtype=float)
            for position, target in enumerate(learned):
                value[:, target] = quantity.value[:, position]
            std = None
            if quantity.std is not None:
                std = np.full((len(rows), len(constraints)), np.nan, dtype=float)
                for position, target in enumerate(learned):
                    std[:, target] = quantity.std[:, position]
            for column, (index, _constraint) in enumerate(computed):
                value[:, index] = values[:, column]
                if std is not None:
                    std[:, index] = 0.0
        covariance = quantity.covariance
        samples = quantity.samples
        if quantity.value.shape[1] != len(constraints):
            covariance = samples = None
        updated[name] = PredictedQuantity(
            value=value,
            std=std,
            covariance=covariance,
            samples=samples,
            metadata=quantity.metadata,
            kind=_stored_kind(quantity),
        )
    changed = copy.copy(prediction)
    changed.quantities = updated
    setattr(changed, "_computed_constraints_filled", True)
    return changed


def _predicted(manager: Any, *arguments: Any, **options: Any) -> SurrogatePrediction:
    """Return what ``manager`` predicts, with the kinds it declares recorded."""
    return _recorded(manager, manager.predict(*arguments, **options))


def _predicted_for_candidates(
    manager: Any,
    problem: Any,
    candidates: Any,
    candidates_x: Any,
    *arguments: Any,
    **options: Any,
) -> SurrogatePrediction:
    """Predict candidates and fill computed constraints from their genomes."""
    with _defer_computed_constraints():
        prediction = _predicted(manager, candidates_x, *arguments, **options)
    candidate_ids = None
    if "id" in getattr(candidates, "schema", {}):
        ids = np.asarray(candidates.get_array("id")[: len(candidates)], dtype=np.int64)
        if (
            ids.shape == (len(candidates),)
            and np.all(ids >= 0)
            and len(np.unique(ids)) == len(ids)
        ):
            candidate_ids = ids
    return _with_computed_constraints(
        problem,
        candidates_x,
        prediction,
        genomes=candidates.genomes,
        feature_encoder=options.get("feature_encoder"),
        candidate_ids=candidate_ids,
    )


def _is_exact_computed_constraint_quantity(
    manager: Any, name: str, quantity: PredictedQuantity
) -> bool:
    if name != "constraint" or _stored_kind(quantity) != _CONSTRAINT_TARGET:
        return False
    from saealib.component._bindings import _binding_of

    binding = _binding_of(manager) if isinstance(manager, SurrogateManager) else None
    problem = None if binding is None else binding.problem
    constraints = tuple(getattr(problem, "constraints", None) or ())
    if not constraints or not all(
        getattr(constraint, "computed", False) for constraint in constraints
    ):
        return False
    return quantity.value.ndim == 2 and quantity.value.shape[1] == len(constraints)


def _recorded(manager: Any, prediction: Any) -> Any:
    """Record the kinds ``manager`` declares on ``prediction``.

    A single declared kind describes ``"objective"`` and every other quantity that
    does not state its own.
    """
    stated = _PREDICTS.read(manager) if isinstance(manager, SurrogateManager) else None
    if stated is None or not isinstance(prediction, SurrogatePrediction):
        return prediction
    kinds: dict[str, str] = {}
    for name, quantity in prediction.quantities.items():
        if _is_exact_computed_constraint_quantity(manager, name, quantity):
            continue
        quantity_kind = _stored_kind(quantity)
        statement = _stated_kind(stated, name, quantity_kind)
        if statement.named is False:
            raise ConfigurationError(
                f"{_component_name(manager)} declares {_PREDICTS.name} = {stated!r}, "
                f"but returns prediction quantity {name!r}, which the mapping does "
                f"not name. Add {name!r} with what it holds: "
                f"{', '.join(map(repr, _KIND_NAMES))}",
                code="prediction_kind_mismatch",
            )
        if statement.needs_mark:
            if quantity_kind is None:
                raise ConfigurationError(
                    f"{_component_name(manager)} declares {_PREDICTS.name} = "
                    f"{stated!r}, but its quantity {name!r} does not state what it "
                    "holds. Return surrogate.PredictedQuantity(value, kind=...) "
                    "with one of "
                    f"{', '.join(map(repr, _KIND_NAMES))}",
                    code=_MISSING_CODE,
                )
            continue
        kind = statement.kind
        if kind is None:
            continue
        if kind == _FROM_TRAINING_SET:
            kind = manager._prediction_kind()
        if quantity_kind not in (None, kind) and (
            kind == _OBJECTIVE_TARGET or quantity_kind != _OBJECTIVE_TARGET
        ):
            raise ConfigurationError(
                f"{_component_name(manager)} declares {_PREDICTS.name} = {stated!r}, "
                f"but its quantity {name!r} holds {_KIND_NAMES[quantity_kind]}. Write "
                f"{_PREDICTS.name} = {_FROM_TRAINING_SET!r} if predict() passes on "
                "a prediction, or return a new surrogate.PredictedQuantity if it "
                "converts one",
                code="prediction_kind_mismatch",
            )
        kinds[name] = kind
    return _with_kinds(prediction, kinds)


_KW = ParameterKind.KEYWORD_ONLY

register_role(
    SurrogateManager,
    Role(
        name="surrogate_manager",
        methods=(
            RoleMethod(
                name="fit",
                parameters=(
                    ParameterSpec("archive"),
                    ParameterSpec("population", kind=_KW, default=None),
                    ParameterSpec("comparator", kind=_KW, default=None),
                    ParameterSpec("feature_encoder", kind=_KW, default=None),
                ),
                returns="nothing; the surrogate is fitted in place",
            ),
            RoleMethod(
                name="predict",
                parameters=(
                    ParameterSpec("candidates_x"),
                    ParameterSpec("archive"),
                    ParameterSpec("refit", kind=_KW, default=True),
                    ParameterSpec("population", kind=_KW, default=None),
                    ParameterSpec("comparator", kind=_KW, default=None),
                    ParameterSpec("feature_encoder", kind=_KW, default=None),
                ),
                returns="one prediction per candidate",
            ),
            RoleMethod(
                name="on_generation_end",
                parameters=(ParameterSpec("gen"), ParameterSpec("archive")),
                returns="nothing",
            ),
        ),
    ),
)


class _SingleSurrogateManagerComponent(SurrogateManager):
    """Hold one surrogate and one training set at their child positions."""

    _child_roles: ClassVar[Mapping[str, str]] = {
        "surrogate": "surrogate",
        "training_set": "training_set",
        "rows": "row_selector",
        "fit_scope": "fit_scope",
    }

    reads = (
        "progress.step",
        "progress.fe",
        "progress.gen",
        "progress.decision_count",
    )

    def __init__(
        self,
        *,
        surrogate: Surrogate,
        training_set: TrainingSet,
        accuracy_evaluator: AccuracyEvaluator | None,
    ) -> None:
        self.surrogate = cast(
            Surrogate, _require_role(surrogate, "surrogate", owner=_MANAGER_OWNER)
        )
        self.training_set = cast(
            TrainingSet,
            _require_role(training_set, "training_set", owner=_MANAGER_OWNER),
        )
        self.accuracy_evaluator = accuracy_evaluator

    def _prediction_kind(self) -> str:
        """Return what the fitted surrogate predicts."""
        kind = _target_kind_of(self.training_set)
        if isinstance(
            self.surrogate, ComparisonSurrogate
        ) and _uses_bundled_objective_kind(self.training_set):
            return _SCORE_TARGET
        return kind

    def _derived_quantity_kind(self, name: str) -> str | None:
        if getattr(self, "_target_declarations", None) is not None:
            from saealib.surrogate.manager import _quantity_kind_of

            return _quantity_kind_of(self, name)
        own = type(self)
        if (
            name != "objective"
            or own.predict is not SurrogateManager.predict
            or own._predict not in (Global._predict, Local._predict)
        ):
            return None
        return self._prediction_kind()


class Global(_SingleSurrogateManagerComponent):
    """Fit once on the full archive and predict all candidates in one batch."""

    def __init__(
        self,
        surrogate: Surrogate,
        training_set: TrainingSet | None = None,
        accuracy_evaluator: AccuracyEvaluator | None = None,
        *,
        targets: Sequence[Any] | None = None,
    ) -> None:
        if targets is not None:
            if training_set is not None:
                raise ValidationError(
                    f"{_component_name(self)} cannot use targets and "
                    "training_set together"
                )
            from saealib.surrogate.fit_scope import Shared
            from saealib.surrogate.manager import _configure_targeted
            from saealib.surrogate.rows import AllRows

            _configure_targeted(
                self,
                surrogate,
                targets,
                rows=AllRows(),
                fit_scope=Shared(),
                accuracy_evaluator=accuracy_evaluator,
            )
            return
        super().__init__(
            surrogate=surrogate,
            training_set=training_set
            if training_set is not None
            else ArchiveObjective(),
            accuracy_evaluator=accuracy_evaluator,
        )

    def _fit(self, archive, population, comparator, feature_encoder):
        if getattr(self, "_target_declarations", None) is not None:
            from saealib.surrogate.manager import _fit_targeted

            return _fit_targeted(self, archive, population, comparator, feature_encoder)
        data = self._fit_batch(archive, population, comparator, feature_encoder)
        if self.accuracy_evaluator is not None:
            self.last_accuracy = self.accuracy_evaluator.evaluate(
                self.surrogate, data.train_x, data.train_y
            )

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        if getattr(self, "_target_declarations", None) is not None:
            from saealib.surrogate.manager import _predict_targeted

            return _predict_targeted(
                self, xs, archive, refit, population, comparator, encoder
            )
        self._maybe_fit(refit, archive, population, comparator, encoder)
        return _with_kinds(
            self.surrogate.predict(xs), {"objective": self._prediction_kind()}
        )


@register("surrogate.manager.Local")
class Local(_SingleSurrogateManagerComponent):
    """Fit one local model per candidate and predict each individually.

    ``n_neighbors`` (default 50) sets the default ``KNNObjective`` or the
    ``Nearest`` with ``targets``; it cannot be given with ``training_set``.
    """

    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "n_neighbors": _LOCAL_NEIGHBORS_ADVICE
    }

    def __init__(
        self,
        surrogate: Surrogate,
        training_set: TrainingSet | None = None,
        accuracy_evaluator: AccuracyEvaluator | None = None,
        *,
        targets: Sequence[Any] | None = None,
        n_neighbors: int | None = None,
    ) -> None:
        neighbors = 50 if n_neighbors is None else n_neighbors
        if targets is not None:
            if training_set is not None:
                raise ValidationError(
                    f"{_component_name(self)} cannot use targets and "
                    "training_set together"
                )
            from saealib.surrogate.fit_scope import PerCandidate
            from saealib.surrogate.manager import _configure_targeted
            from saealib.surrogate.rows import Nearest

            _configure_targeted(
                self,
                surrogate,
                targets,
                rows=Nearest(neighbors),
                fit_scope=PerCandidate(),
                accuracy_evaluator=accuracy_evaluator,
            )
            return
        if training_set is not None and n_neighbors is not None:
            raise ValidationError(
                f"{_component_name(self)} cannot use n_neighbors and training_set "
                "together"
            )
        super().__init__(
            surrogate=surrogate,
            training_set=training_set
            if training_set is not None
            else KNNObjective(n_neighbors=neighbors),
            accuracy_evaluator=accuracy_evaluator,
        )

    def _fit(self, archive, population, comparator, feature_encoder):
        if getattr(self, "_target_declarations", None) is not None:
            from saealib.surrogate.manager import _fit_targeted

            return _fit_targeted(self, archive, population, comparator, feature_encoder)
        if self.accuracy_evaluator is not None:
            rows_x, rows_y, n_neighbors = self._accuracy_rows(
                archive, population, comparator, feature_encoder
            )
            _, search = _search_transform(self.training_set, np.shape(rows_x)[-1])
            self.last_accuracy = _loo_accuracy(
                self.surrogate,
                rows_x,
                rows_y,
                n_neighbors,
                self.accuracy_evaluator,
                rows_x if search is None else search.forward(rows_x),
            )

    def _accuracy_rows(self, archive, population, comparator, feature_encoder):
        """Return the rows left out one by one, and how many others train."""
        kind = _target_kind_of(self.training_set)
        if kind != _OBJECTIVE_TARGET and not (
            kind == _CONSTRAINT_TARGET
            and isinstance(self.training_set, KNNConstraintObjective)
        ):
            data = self._training_data(
                archive, population, None, comparator, feature_encoder
            )
            return data.train_x, data.train_y, len(data.train_x)
        rows_x = _collection_features(archive, self.problem.space, feature_encoder)
        rows_y = archive.f if kind == _OBJECTIVE_TARGET else archive.g
        if kind == _CONSTRAINT_TARGET:
            columns = _learned_constraint_columns(
                self.problem, rows_y.shape[1], _component_name(self.training_set)
            )
            rows_y = rows_y[:, columns]
        data = _finite_training_data(TrainingData(train_x=rows_x, train_y=rows_y))
        return (
            data.train_x,
            data.train_y,
            getattr(self.training_set, "n_neighbors", len(data.train_x)),
        )

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        if getattr(self, "_target_declarations", None) is not None:
            from saealib.surrogate.manager import _predict_targeted

            return _predict_targeted(
                self, xs, archive, refit, population, comparator, encoder
            )

        def build_data(x):
            return self._training_data(archive, population, x, comparator, encoder)

        def held_out_row(train_x, x):
            search = None
            if train_x.shape[1:] == np.shape(x):
                _, search = _search_transform(self.training_set, len(x))
            if search is not None:
                train_x, x = search.forward(train_x), search.forward(x)
            return _held_out_row(self._prediction_kind(), train_x, x)

        prediction, accuracy = _local_predict(
            self.surrogate,
            xs,
            build_data,
            lambda tx, ty: _call_post_fit(self.surrogate, tx, ty, self.progress)
            if _has_post_fit(self.surrogate)
            else None,
            held_out_row,
            self.accuracy_evaluator if refit else None,
        )
        if accuracy is not None:
            self.last_accuracy = accuracy
        return _with_kinds(prediction, {"objective": self._prediction_kind()})


class Composite(SurrogateManager):
    """Compose named prediction quantities from several child managers."""

    _child_roles: ClassVar[Mapping[str, str]] = {"managers": "surrogate_manager"}
    _child_collections: ClassVar[Mapping[str, type]] = {"managers": dict}

    def __init__(self, managers: dict[str, SurrogateManager]) -> None:
        if not managers:
            raise ValidationError(
                "surrogate.manager.Composite requires at least one manager."
            )
        self.managers = {
            name: cast(
                SurrogateManager,
                _require_role(manager, "surrogate_manager", owner=_MANAGER_OWNER),
            )
            for name, manager in managers.items()
        }

    def _fit(self, archive, population, comparator, feature_encoder):
        for manager in self.managers.values():
            manager.fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )
        self.last_accuracy = next(iter(self.managers.values())).last_accuracy

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        quantities: dict[str, PredictedQuantity] = {}
        for name, manager in self.managers.items():
            child_pred = _predicted(
                manager,
                xs,
                archive,
                refit=refit,
                population=population,
                comparator=comparator,
                feature_encoder=encoder,
            )
            quantities[name] = PredictedQuantity(
                value=child_pred.value,
                std=child_pred.std,
                kind=_stored_kind(child_pred.quantities["objective"]),
            )
        return SurrogatePrediction(quantities=quantities)

    def _derived_quantity_kind(self, name: str) -> str | None:
        own = type(self)
        if (
            own.predict is not SurrogateManager.predict
            or own._predict is not Composite._predict
        ):
            return None
        managers = self.managers
        if not isinstance(managers, Mapping):
            return None
        if name not in managers:
            return "" if name == "objective" else None
        manager = managers[name]
        return (
            manager._quantity_kind() if isinstance(manager, SurrogateManager) else None
        )

    def on_generation_end(self, gen: int, archive: Archive) -> None:
        """Notify each child manager after a generation."""
        for manager in self.managers.values():
            manager.on_generation_end(gen, archive)


class Pairwise(SurrogateManager):
    """Fit a pairwise comparison surrogate and predict mean win rates."""

    _child_roles: ClassVar[Mapping[str, str]] = {
        "surrogate": "comparison_surrogate",
        "training_set": "training_set",
    }

    def __init__(
        self,
        surrogate: ComparisonSurrogate,
        training_set: TrainingSet | None = None,
        n_ref: int | float = 10,
    ) -> None:
        if training_set is None:
            training_set = PairwiseComparison()
        checked = _require_role(surrogate, "surrogate", owner=_MANAGER_OWNER)
        self.surrogate = cast(
            ComparisonSurrogate,
            _require_role(checked, "comparison_surrogate", owner=_MANAGER_OWNER),
        )
        self.training_set = cast(
            TrainingSet,
            _require_role(training_set, "training_set", owner=_MANAGER_OWNER),
        )
        self.n_ref = _positive_int("n_ref", n_ref)

    def _fit(self, archive, population, comparator, feature_encoder):
        self._fit_batch(archive, population, comparator, feature_encoder)

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        self._maybe_fit(refit, archive, population, comparator, encoder)
        archive_x = _collection_features(archive, self.problem.space, encoder)
        win_rates = _pairwise_win_rates(
            self.surrogate, xs, archive_x, self.n_ref, self.rng
        )
        quantity = PredictedQuantity(value=win_rates[:, None], kind=_SCORE_TARGET)
        return SurrogatePrediction(quantities={"win_rate": quantity})

    def _derived_quantity_kind(self, name: str) -> str | None:
        own = type(self)
        if (
            own.predict is not SurrogateManager.predict
            or own._predict is not Pairwise._predict
        ):
            return None
        return {"objective": "", "win_rate": _SCORE_TARGET}.get(name)


_MISSING_FIELD = object()


@dataclass(frozen=True)
class _QuantityStep:
    """What one level of a composite manager says about a quantity."""

    quantity: str
    manager: Any
    provider: Any
    present: bool | None
    whole: bool
    kind: str | None
    uncertainty: bool | None
    uncertainty_from: str
    providers: Mapping[str, Any] | None
    lacks_objective: Any


def _field(component: Any, name: str) -> tuple[Any, BaseException | None]:
    """Read ``name`` from ``component`` without running a failing descriptor."""
    try:
        getattr_static(component, name)
    except AttributeError:
        return _MISSING_FIELD, None
    except Exception as error:
        return _MISSING_FIELD, error
    try:
        return getattr(component, name), None
    except Exception as error:
        return _MISSING_FIELD, error


def _predicts_declared(manager: Any) -> Any:
    """Return what ``manager`` declares to predict, ``None`` if not a manager."""
    try:
        return _PREDICTS.read(manager)
    except Exception:
        return None


def _providers_of(manager: Any) -> Mapping[str, Any] | None:
    """Return who provides each quantity of ``manager``, if the names are known."""
    predicts = _predicts_declared(manager)
    if isinstance(predicts, Mapping):
        return {
            name: manager
            for name in predicts
            if _stated_kind(predicts, name).named is True
        }
    if predicts is not None:
        return None
    managers, error = _field(manager, "managers")
    if error is None and isinstance(managers, Mapping):
        return managers
    return None


def _uncertainty_of_provider(
    provider: Any, quantity: str = "objective"
) -> tuple[bool | None, str]:
    """Return whether ``provider`` gives uncertainty and which class says so."""
    declared, error = _field(provider, "provides_uncertainty")
    if isinstance(declared, Mapping):
        if quantity not in declared:
            return None, _component_name(provider)
        declared = declared[quantity]
    if error is not None or (declared is not _MISSING_FIELD and declared is not None):
        known = declared if isinstance(declared, bool) else None
        return known, _component_name(provider)
    surrogate, error = _field(provider, "surrogate")
    if error is None and surrogate is not _MISSING_FIELD:
        declared, _ = _field(surrogate, "provides_uncertainty")
        return (declared if isinstance(declared, bool) else None), _component_name(
            surrogate
        )
    managers, error = _field(provider, "managers")
    if error is None and isinstance(managers, Mapping) and "objective" in managers:
        return _uncertainty_of_provider(managers["objective"])
    return None, _component_name(provider)


def _lacking_objective_in(manager: Any) -> Any:
    """Return a manager inside ``manager`` that has no objective quantity."""
    providers = _providers_of(manager)
    if providers is None:
        return None
    if "objective" not in providers:
        return manager
    inner = providers["objective"]
    return None if inner is manager else _lacking_objective_in(inner)


def _quantity_walk(
    manager: Any, quantity: str = "objective", *, kind_known: bool = True
):
    """Yield quantity, provider, kind and uncertainty from a manager inward."""
    current, name = manager, quantity
    while True:
        predicts = _predicts_declared(current)
        providers = _providers_of(current)
        kind = (
            current._quantity_kind(name)
            if kind_known and isinstance(current, SurrogateManager)
            else None
        )
        chosen = {"objective": current} if providers is None else providers
        if providers is None and kind:
            chosen = {name: current}
        if (
            providers is None
            and isinstance(current, Pairwise)
            and isinstance(predicts, str)
            and name == "objective"
        ):
            chosen = {}
        if name not in chosen:
            yield _QuantityStep(
                name,
                current,
                current,
                None if providers is None else False,
                True,
                None,
                None,
                "",
                providers,
                None,
            )
        else:
            provider = chosen[name]
            whole = provider is current
            uncertainty, source = _uncertainty_of_provider(
                provider, name if whole else "objective"
            )
            yield _QuantityStep(
                name,
                current,
                provider,
                True,
                whole,
                kind,
                uncertainty,
                source,
                providers,
                None if whole else _lacking_objective_in(provider),
            )
        if not (isinstance(current, Composite) and predicts is None):
            return
        if name not in current.managers:
            return
        child = current.managers[name]
        current, name = child, "objective"


def _split_prediction(prediction: SurrogatePrediction) -> list[SurrogatePrediction]:
    """Split a batch SurrogatePrediction into per-sample SurrogatePrediction objects.

    Inverse of :func:`_stack_predictions`. Every named quantity in
    ``prediction.quantities`` is sliced per row; ``covariance``/``samples`` are
    implementation-specific joint quantities and are carried over unsliced
    (reused, not copied) on each per-sample quantity, matching how ``x``/
    ``label``/``metadata`` are handled below.
    """
    if prediction.quantities:
        n = next(iter(prediction.quantities.values())).value.shape[0]
    elif prediction.x is not None:
        n = prediction.x.shape[0]
    else:
        n = 0

    result = []
    for i in range(n):
        quantities_i = {
            name: PredictedQuantity(
                value=quantity.value[i : i + 1],
                std=quantity.std[i : i + 1] if quantity.std is not None else None,
                covariance=quantity.covariance,
                samples=quantity.samples,
                metadata=quantity.metadata,
                kind=_stored_kind(quantity),
            )
            for name, quantity in prediction.quantities.items()
        }
        label_i = prediction.label[i : i + 1] if prediction.label is not None else None
        x_i = prediction.x[i : i + 1] if prediction.x is not None else None
        result.append(
            SurrogatePrediction(
                quantities=quantities_i,
                x=x_i,
                label=label_i,
                metadata=prediction.metadata,
            )
        )
    return result


def _stack_predictions(predictions: list[SurrogatePrediction]) -> SurrogatePrediction:
    """Stack per-sample SurrogatePrediction objects into one batched prediction.

    Inverse of :func:`_split_prediction`. Every prediction in *predictions*
    must share the same quantity names (e.g. ``Local`` always
    predicts through the same ``self.surrogate.predict()``, so this always
    holds in practice). ``covariance``/``samples`` are not stacked (they are
    implementation-specific joint quantities that do not concatenate
    meaningfully row-by-row); only ``value``/``std`` are stacked per quantity.
    ``label`` is stacked the same way ``std`` is (all-or-nothing).

    Parameters
    ----------
    predictions : list[SurrogatePrediction]
        Per-sample predictions, each with ``value``/``std`` shaped
        ``(1, n_output)`` per quantity.

    Returns
    -------
    SurrogatePrediction
        One batched prediction with ``value``/``std`` shaped
        ``(n, n_output)`` per quantity. Returns an empty-quantities prediction
        for an empty input list.

    Raises
    ------
    ValidationError
        If a quantity's ``std`` is present (non-``None``) on some but not all
        predictions -- a partial ``std`` cannot be stacked without silently
        fabricating missing values. The same rule applies to ``label``.
    """
    if not predictions:
        return SurrogatePrediction(quantities={})

    quantity_names = predictions[0].quantities.keys()
    quantities: dict[str, PredictedQuantity] = {}
    for name in quantity_names:
        values = [p.quantities[name].value for p in predictions]
        stds = [p.quantities[name].std for p in predictions]
        if all(s is None for s in stds):
            std = None
        elif all(s is not None for s in stds):
            std = np.concatenate(stds, axis=0)  # narrowed by all() check above
        else:
            raise ValidationError(
                f"Cannot stack quantity {name!r}: std is present on some "
                "predictions but not others."
            )
        quantities[name] = PredictedQuantity(
            value=np.concatenate(values, axis=0),
            std=std,
            kind=_stored_kind(predictions[0].quantities[name]),
        )

    x = None
    if all(p.x is not None for p in predictions):
        x = np.concatenate([p.x for p in predictions], axis=0)

    labels = [p.label for p in predictions]
    if all(label is None for label in labels):
        label = None
    elif all(label is not None for label in labels):
        label = np.concatenate(labels, axis=0)  # narrowed by all() check above
    else:
        raise ValidationError(
            "Cannot stack predictions: label is present on some but not others."
        )

    return SurrogatePrediction(quantities=quantities, x=x, label=label)


def _rank_normalize(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to [0, 1] via rank transform with tied scores equal.

    The lowest score maps to 0.0 and the highest to 1.0; tied scores receive
    the same average rank. NaN scores are treated as the lowest rank so that
    candidates with failed surrogate predictions are never selected.
    """
    n = len(scores)
    if n == 1:
        return np.ones(1)
    safe = np.where(np.isnan(scores), -np.inf, scores)
    order = np.argsort(safe, kind="stable")
    sorted_scores = safe[order]
    ranks_sorted = np.empty(n, dtype=float)
    starts = np.flatnonzero(
        np.concatenate(([True], sorted_scores[1:] != sorted_scores[:-1]))
    )
    ends = np.concatenate((starts[1:], [n]))
    for start, end in zip(starts, ends):
        ranks_sorted[start:end] = (start + end - 1) / 2.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted
    return ranks / (n - 1)
