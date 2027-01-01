"""
Training set strategy objects for surrogate model fitting.

A ``TrainingSet`` abstracts the construction of ``(train_x, train_y)`` pairs
that are passed to ``Surrogate.fit``.  The two orthogonal axes are:

* **Data source** (where samples come from):
  archive, population, k-NN neighbourhood, pairs, per-individual reference points.
* **Labelling rule** (how target values are assigned):
  raw objectives (regression), binary classification, multi-level ranking,
  pairwise comparison.

Literature patterns covered by this module:

+----+----------------------------------------+----------------------------------+
| P1 | CA-LLSO (Wei et al., 2021)             | ``LevelBased``                |
+----+----------------------------------------+----------------------------------+
| P2 | CPS-MOEA (Zhang et al., 2018)          | ``TopKBipartition``           |
+----+----------------------------------------+----------------------------------+
| P3 | Relation-model SAEA (Hao et al., 2024) | ``PairwiseComparison``        |
+----+----------------------------------------+----------------------------------+
| P4 | SAPSO pbest (Tian et al., 2019)        | ``ReferencePointComparison``  |
+----+----------------------------------------+----------------------------------+
| P5 | CSEA / pre-selection (general)         | ``KNNObjective``,             |
|    |                                        | ``ArchiveObjective``          |
+----+----------------------------------------+----------------------------------+
| P6 | Constraint BO (Regis & Shoemaker 2005) | ``ConstraintObjective``,      |
|    | Letham et al. (2019)                   | ``KNNConstraintObjective``    |
+----+----------------------------------------+----------------------------------+
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._argument_checks import (
    _non_negative_int,
    _positive_int,
    _probability,
)
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component._declared import Declared, _stating_class
from saealib.component._transformed_calls import (
    _running_source,
    _search_transform,
    _Source,
)
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.population._archive import Archive
from saealib.population._population import _in_bounds_rows, _rows_with_value
from saealib.population._replaced import _nearest_rows, _ReplacedColumns
from saealib.population.genome import DenseVectorBatch
from saealib.problem.constraint import _feasible_rows
from saealib.registry import register
from saealib.space._space import _encode_features
from saealib.space._vector import VectorSpace, _VectorFeatureEncoder
from saealib.surrogate._learning import _role
from saealib.surrogate._prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
)

if TYPE_CHECKING:
    from saealib.population import Archive, Population


_MISSING_DATA = "data has no {name!r}; available: {available}"


def _readonly(array: Any) -> np.ndarray | None:
    """Return a read-only view that cannot become writable again."""
    if array is None:
        return None
    value = np.asarray(array)
    try:
        return np.asarray(memoryview(cast(Any, value)).toreadonly())
    except (TypeError, ValueError):
        copied = np.array(value, copy=True)
        copied.setflags(write=False)
        return copied


class Data:
    """Read-only attribute container for the prediction roles.

    Missing attributes report the available names; arrays are read-only.
    """

    def __init__(self, **values: Any) -> None:
        for name, value in values.items():
            self.__dict__[name] = (
                _readonly(value) if isinstance(value, np.ndarray) else value
            )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("data is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("data is read-only")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        available = ", ".join(sorted(self.__dict__))
        raise AttributeError(_MISSING_DATA.format(name=name, available=available))


class PredictionTarget(Component):
    """A quantity predicted for every row of the selected collection."""

    direction: float | None = None
    levels: tuple[Any, ...] | None = None
    accuracy_target = False

    def values(self, data: Data) -> np.ndarray:
        """Return one value for every row of ``data.rows``."""
        raise NotImplementedError


_role(PredictionTarget, "prediction_target", ("values", "one value per row"))


@register("surrogate.training_set.F")
class F(PredictionTarget):
    """The ``i``-th objective column of the selected rows."""

    accuracy_target = True

    def __init__(self, i: int = 0) -> None:
        self.i = _non_negative_int("i", i)

    @property
    def direction(self) -> float:  # ty: ignore[incompatible-property-override]
        """Return the direction of objective ``i``."""
        return float(self.problem.direction[self.i])

    def values(self, data: Data) -> np.ndarray:
        """Return objective column ``i``, one value per selected row."""
        return np.asarray(data.rows.get_array("f"), dtype=float)[:, self.i]


@register("surrogate.training_set.G")
class G(PredictionTarget):
    """The ``i``-th constraint column of the selected rows."""

    def __init__(self, i: int = 0) -> None:
        self.i = _non_negative_int("i", i)

    def values(self, data: Data) -> np.ndarray:
        """Return constraint column ``i``, one value per selected row."""
        return np.asarray(data.rows.get_array("g"), dtype=float)[:, self.i]


@dataclass
class TrainingData:
    """Immutable container for the training data passed to ``Surrogate.fit``.

    Attributes
    ----------
    train_x : np.ndarray
        Design variable matrix. shape: ``(n_train, dim)``.
        For ``PairwiseComparison`` the shape is ``(n_train, 2 * dim)``.
    train_y : np.ndarray
        Target values. shape: ``(n_train, n_obj)`` for regression,
        ``(n_train,)`` for classification or ranking.
    """

    train_x: np.ndarray
    train_y: np.ndarray


def _target_kind_of(training_set: Any) -> str:
    """Return what the targets of ``training_set`` mean.

    ``"objective"`` is an objective value, ``"score"`` a label or rank for which
    larger is better, and ``"constraint"`` a constraint value. An object that is no
    training set, which the role checks report, counts as ``"objective"``.
    """
    if not isinstance(training_set, TrainingSet) and not hasattr(
        training_set, "target_kind"
    ):
        return _OBJECTIVE_TARGET
    return _TARGET_KIND.read(training_set)


def _uses_bundled_objective_kind(training_set: Any) -> bool:
    """Return whether the kind is the one a bundled set of objective values states."""
    return "target_kind" not in vars(training_set) and _stating_class(
        type(training_set), "target_kind", ()
    ) in (ArchiveObjective, KNNObjective)


def _canonical_dense_archive_data(archive: Archive) -> dict[str, np.ndarray] | None:
    """Return canonical dense archive storage, or ``None`` for custom paths.

    This is deliberately limited to the exact built-in ``Archive`` and its
    built-in dense genome storage.  Custom archives and subclasses retain the
    public-property path, since their properties or storage may have different
    semantics.
    """
    if type(archive) is not Archive:
        return None
    values = archive.__dict__
    if not isinstance(values.get("_genome_batch"), DenseVectorBatch):
        return None
    data = values.get("_data")
    if not isinstance(data, dict):
        return None
    return data


def _dense_archive_rows(
    archive: Archive, indices: np.ndarray, target: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return dense genome and column rows without going through properties."""
    data = _canonical_dense_archive_data(archive)
    if data is None or "x" not in data or target not in data:
        return None

    size = len(archive)
    x = data["x"][:size][indices]
    y = data[target][:size][indices]
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y


def _effective_feature_encoder(space: Any, feature_encoder: Any) -> Any:
    """Return the explicit or space-registered feature encoder."""
    if feature_encoder is not None:
        return feature_encoder
    return space.services.get("FeatureEncoder")


def _dense_feature_path(space: Any, feature_encoder: Any) -> bool:
    """Return whether the collection stays on the dense archive feature path."""
    return isinstance(space, VectorSpace) and (
        feature_encoder is None or type(feature_encoder) is _VectorFeatureEncoder
    )


def _collection_features(
    collection: Any, space: Any, feature_encoder: Any
) -> np.ndarray:
    """Return surrogate feature rows for a collection."""
    effective = _effective_feature_encoder(space, feature_encoder)
    if _dense_feature_path(space, effective):
        return collection.get_array("x")
    return _encode_features(space, collection.genomes, effective)


def _usable_features(
    collection: Any, space: Any, feature_encoder: Any, mask: Any = None
) -> np.ndarray:
    """Return writable feature rows, reusing encoded rows of the running call."""
    effective = _effective_feature_encoder(space, feature_encoder)
    source = _running_source()
    if (
        source is not None
        and source.archive is collection
        and source.encoder is effective
    ):
        features = source.features
        return features.copy() if mask is None else features[mask]
    if mask is not None:
        collection = collection.extract(np.flatnonzero(mask))
    return _collection_features(collection, space, feature_encoder)


def _archive_like_candidates(archive: Any, space: Any, feature_encoder: Any) -> Any:
    """Return ``archive`` with ``x`` in the coordinates of encoded candidates."""
    if _dense_feature_path(space, _effective_feature_encoder(space, feature_encoder)):
        return archive
    return _ReplacedColumns(
        archive,
        {"x": lambda: _collection_features(archive, space, feature_encoder)},
        encoded=True,
    )


def _rows_for_indices(
    archive: Archive,
    indices: np.ndarray,
    target: str,
    columns: np.ndarray | None = None,
) -> TrainingData:
    """Return the selected archive rows, using dense storage when available."""
    rows = _dense_archive_rows(archive, indices, target)
    if rows is not None:
        train_y = rows[1] if columns is None else rows[1][:, columns]
        return TrainingData(train_x=rows[0], train_y=train_y)
    train_y = getattr(archive, target)[indices]
    if columns is not None:
        train_y = train_y[:, columns]
    return TrainingData(train_x=archive.x[indices], train_y=train_y)


def _finite_target_mask(values: Any) -> np.ndarray:
    """Return the rows whose target values contain no infinity."""
    array = np.asarray(values, dtype=float)
    if array.ndim <= 1:
        return ~np.isinf(array)
    return np.asarray(
        ~np.isinf(array).any(axis=tuple(range(1, array.ndim))), dtype=bool
    )


def _usable_target_mask(values: Any) -> np.ndarray | None:
    """Return the rows with finite targets, warning for dropped infinite ones."""
    mask = _finite_target_mask(values)
    if mask.all():
        return None
    if mask.any():
        _warn_excluded_training_rows(len(mask) - int(np.count_nonzero(mask)))
    return mask


def _warn_excluded_target_rows(count: int) -> None:
    """Warn once per run that constraint target rows were left out per column."""
    from saealib.execution._active_optimization import _current_optimization

    optimization = _current_optimization()
    run = getattr(optimization, "_run", None)
    if run is not None:
        if getattr(run, "_infinite_training_rows_warned", False):
            return
        run._infinite_training_rows_warned = True
    warnings.warn(
        f"{count} rows were left out of fitting the affected target columns "
        "because a constraint target is infinite; other target columns can "
        "still use them. If an evaluation failed, raise an exception, or "
        'return NaN and use on_failure="skip" to skip the row',
        RuntimeWarning,
        stacklevel=3,
    )


def _warn_excluded_training_rows(count: int) -> None:
    """Warn once per run that infinite targets were left out of learning."""
    from saealib.execution._active_optimization import _current_optimization

    optimization = _current_optimization()
    run = getattr(optimization, "_run", None)
    if run is not None:
        if getattr(run, "_infinite_training_rows_warned", False):
            return
        run._infinite_training_rows_warned = True
    warnings.warn(
        f"{count} rows were left out of surrogate learning because their "
        "objective or constraint target is infinite; if an evaluation failed, "
        'raise an exception, or return NaN and use on_failure="skip" to skip '
        "the row",
        RuntimeWarning,
        stacklevel=3,
    )


def _exclude_nonfinite_target(collection: Any, target: str) -> Any:
    """Return collection rows whose target values are all finite."""
    values = collection.get_array(target)
    mask = _finite_target_mask(values)
    if mask.all():
        return collection
    dropped = len(mask) - int(np.count_nonzero(mask))
    if mask.any():
        _warn_excluded_training_rows(dropped)
    return collection.extract(np.flatnonzero(mask))


def _finite_training_data(data: TrainingData) -> TrainingData:
    """Leave out training rows whose objective or constraint target is not finite."""
    values = np.asarray(data.train_y, dtype=float)
    mask = _finite_target_mask(values)
    if mask.all():
        return data
    dropped = len(mask) - int(np.count_nonzero(mask))
    if mask.any():
        _warn_excluded_training_rows(dropped)
    return TrainingData(
        train_x=np.asarray(data.train_x)[mask],
        train_y=np.asarray(data.train_y)[mask],
    )


def _learned_constraint_indices(problem: Any) -> tuple[int, ...]:
    """Return the constraint indices that the surrogate learns."""
    constraints = tuple(getattr(problem, "constraints", None) or ())
    return tuple(
        index
        for index, constraint in enumerate(constraints)
        if not getattr(constraint, "computed", False)
    )


def _learned_constraint_columns(problem: Any, width: int, owner: str) -> np.ndarray:
    """Return the columns of constraints that the surrogate learns."""
    constraints = tuple(getattr(problem, "constraints", None) or ())
    if len(constraints) != width:
        return np.arange(width, dtype=np.intp)
    columns = _learned_constraint_indices(problem)
    if not columns:
        raise ValidationError(
            f"{owner} has no constraint columns to learn: every constraint is "
            "computed=True and evaluated directly"
        )
    return np.asarray(columns, dtype=np.intp)


def _knn_data(
    collection: Archive,
    target: str,
    candidate_x: np.ndarray | None,
    n_neighbors: int,
    *,
    component: Any,
    feature_encoder: Any,
    exclude_nonfinite: bool = True,
) -> TrainingData:
    """Return k nearest-neighbour rows in raw or encoded feature space."""
    owner = _component_name(component)
    space = component.problem.space
    if candidate_x is None:
        raise ValidationError(f"{owner} requires candidate_x.")
    if target == "g":
        raw_values = _constraint_values(collection, owner)
        columns: np.ndarray | None = _learned_constraint_columns(
            component.problem, raw_values.shape[1], owner
        )
        values = raw_values[:, columns]
    else:
        columns = None
        values = collection.get_array(target)
    mask: np.ndarray | None = None
    if exclude_nonfinite:
        mask = _finite_target_mask(values)
        if not mask.all() and mask.any():
            _warn_excluded_training_rows(len(mask) - int(np.count_nonzero(mask)))
        usable = np.flatnonzero(mask)
    else:
        usable = np.arange(len(collection), dtype=np.intp)
    effective = _effective_feature_encoder(space, feature_encoder)
    dense = _dense_feature_path(space, effective)
    if not len(collection):
        features = _collection_features(collection, space, effective)
        return TrainingData(train_x=features, train_y=values)
    rows = _Source(collection, component.problem, effective)
    source, search = _search_transform(component, np.shape(candidate_x)[-1], rows)
    if (
        source is not None
        and source.archive is collection
        and source.encoder is effective
    ):
        rows = source
    if dense and search is None and (mask is None or mask.all()):
        idx, _ = collection.get_knn(candidate_x, n_neighbors)
        return _rows_for_indices(collection, idx, target, columns)
    if not len(usable):
        return TrainingData(train_x=rows.features[usable], train_y=values[usable])
    if search is not None:
        coordinates = rows.searched(search)[usable]
        point = search.forward(candidate_x)
    else:
        coordinates = rows.features[usable]
        point = np.asarray(candidate_x, dtype=float).reshape(-1)
    local, _ = _nearest_rows(coordinates, point, n_neighbors)
    idx = usable[local]
    return TrainingData(train_x=rows.features[idx], train_y=values[idx])


def _require_archive_rows(archive: Any, owner: str) -> None:
    """Refuse an archive without a row to train on."""
    if len(archive) == 0:
        raise ValidationError(
            f"{owner} has nothing to train on: the archive holds no evaluated row. "
            "The rows a nested optimization copy made by branch() or solve() "
            "starts from with population= do not enter its archive; hand rows to "
            "the copy's receive() instead, or let the template's initializer "
            "evaluate them."
        )


def _require_finite_training_rows(
    archive: Any, owner: str, kind: str, dropped: bool
) -> None:
    """Refuse a non-empty archive whose training target has no finite row."""
    _require_archive_rows(archive, owner)
    target = "f" if kind == _OBJECTIVE_TARGET else "g"
    values = np.asarray(archive.get_array(target), dtype=float)
    noun = "objective" if kind == _OBJECTIVE_TARGET else "constraint"
    if dropped or (values.size and not _finite_target_mask(values).any()):
        raise ValidationError(
            f"{owner} has nothing to train on: all {noun} values are infinite "
            "or NaN; a true evaluation keeps an infinite value, but surrogates "
            "learn only from finite targets."
        )


def _valued_rows(population: Any) -> Any | None:
    """Return the rows that hold a value, or ``None`` when rows exist but none does."""
    mask = _rows_with_value(population)
    if mask.all():
        return population
    return population.extract(np.flatnonzero(mask)) if mask.any() else None


def _source_collection(
    archive: Archive, population: Population | None, source: str, *, owner: str
) -> Any:
    """Return the archive or population a training set reads from.

    Rows of the population without a value are left out, and the archive stands
    in when no row has one.
    """
    if source == "population":
        if population is None:
            raise ValidationError(f"{owner}: source='population' requires population.")
        valued = _valued_rows(population)
        if valued is not None:
            return valued
    _require_archive_rows(archive, owner)
    return archive


def _require_comparator(comparator: Any, owner: str) -> Any:
    """Return ``comparator`` or refuse a training set that needs one."""
    if comparator is None:
        raise ValidationError(f"{owner} requires a comparator.")
    return comparator


def _constraint_values(archive: Archive, owner: str) -> np.ndarray:
    """Return the constraint columns or refuse an archive without one."""
    g = archive.g
    if g.shape[1] == 0:
        raise ValidationError(
            f"{owner} requires at least one constraint (archive.g has 0 columns)."
        )
    return g


def _feasibility_data(src: Any, train_x: np.ndarray, constraints: Any) -> TrainingData:
    """Build binary feasibility labels for the source collection."""
    if constraints is not None:
        feasible = _feasible_rows(src, constraints)
    else:
        feasible = np.asarray(src.get_array("cv"), dtype=float) <= 0.0
    return TrainingData(train_x=train_x, train_y=feasible.astype(float))


def _top_k_data(
    src: Any, train_x: np.ndarray, comparator: Any, top_ratio: float
) -> TrainingData:
    """Build a top-k bipartition on rows sorted by the comparator."""
    sorted_idx = comparator.sort_population(src)
    x = train_x[sorted_idx]
    n = len(x)
    k = max(1, int(n * top_ratio))
    labels = np.concatenate([np.ones(k), np.zeros(n - k)])
    return TrainingData(train_x=x, train_y=labels)


def _level_data(
    src: Any, train_x: np.ndarray, comparator: Any, n_levels: int
) -> TrainingData:
    """Build equal-size quality level labels on comparator-sorted rows."""
    sorted_idx = comparator.sort_population(src)
    x = train_x[sorted_idx]
    n = len(x)
    per = n // n_levels
    labels = np.repeat(np.arange(n_levels - 1, -1, -1), per)
    remainder = n - len(labels)
    if remainder > 0:
        labels = np.concatenate([labels, np.full(remainder, 0)])
    return TrainingData(train_x=x, train_y=labels.astype(float))


def _combined_population(first_src: Any, second_src: Any) -> Any:
    """Return one population with the rows of ``first_src`` then ``second_src``."""
    from saealib.population import Population

    attrs = list(first_src.schema.values())
    n_first = len(first_src)
    n_second = len(second_src)
    combined = Population(
        attrs, n_first + n_second, space=getattr(first_src, "space", None)
    )
    if not attrs:
        return combined
    data: dict[str, np.ndarray] = {}
    for attr in attrs:
        name = attr.name
        if name == "id":
            first_ids = np.maximum(
                np.asarray(first_src.get_array(name), dtype=np.int64), 0
            )
            if name in second_src.schema:
                second_ids = np.maximum(
                    np.asarray(second_src.get_array(name), dtype=np.int64), 0
                )
            else:
                second_ids = np.zeros(n_second, dtype=np.int64)
            data[name] = np.concatenate([first_ids, second_ids])
            continue
        if name not in second_src.schema:
            continue
        first_array = np.asarray(first_src.get_array(name))
        second_array = np.asarray(second_src.get_array(name))
        if first_array.shape[1:] != second_array.shape[1:]:
            continue
        data[name] = np.concatenate([first_array, second_array], axis=0)
    combined._extend_internal(data, preserve_ids=True, allow_duplicate_ids=True)
    return combined


def _pairwise_data(
    src: Any,
    train_x: np.ndarray,
    comparator: Any,
    n_pairs: int | None,
    rng: np.random.Generator,
) -> TrainingData:
    """Build pairwise comparison labels over concatenated feature pairs.

    The order inside a pair is random, so the share of each label does not
    depend on the order of the rows.
    """
    x = train_x
    n = len(x)
    n_all = n * (n - 1) // 2
    if n_pairs is None or n_pairs >= n_all:
        rows, columns = np.triu_indices(n, 1)
        pairs = np.column_stack([rows, columns]).astype(np.intp)
        swapped = rng.random(len(pairs)) < 0.5
        pairs[swapped] = pairs[swapped, ::-1]
    else:
        chosen: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        while len(chosen) < n_pairs:
            idx = rng.choice(n, size=2, replace=False)
            key = (int(min(idx[0], idx[1])), int(max(idx[0], idx[1])))
            if key not in seen:
                seen.add(key)
                chosen.append((int(idx[0]), int(idx[1])))
        pairs = np.asarray(chosen, dtype=np.intp).reshape(-1, 2)
    if len(pairs):
        train_x_pairs = np.concatenate([x[pairs[:, 0]], x[pairs[:, 1]]], axis=1)
    else:
        train_x_pairs = np.empty((0, 2 * x.shape[1]), dtype=x.dtype)
    signs = comparator._pairwise_labels(src, pairs)
    train_y = np.where(signs <= 0, 1.0, 0.0).astype(float)
    return TrainingData(train_x=train_x_pairs, train_y=train_y)


def _reference_point_data(
    archive: Archive,
    train_x: np.ndarray,
    population: Population | None,
    ref_source: str,
    comparator: Any,
) -> TrainingData:
    """Build labels comparing every archive row against the reference point."""
    if ref_source == "population_best":
        if population is None:
            raise ValidationError(
                "surrogate.training_set.ReferencePointComparison: "
                "ref_source='population_best' "
                "requires population."
            )
        valued = _valued_rows(population)
        ref_src = archive if valued is None else valued
    else:
        ref_src = archive
    if len(ref_src) == 0:
        raise ValidationError(
            "surrogate.training_set.ReferencePointComparison: "
            "the reference collection has no rows."
        )
    n = len(archive)
    inside = np.flatnonzero(_in_bounds_rows(ref_src))
    if not len(inside):
        raise ValidationError(
            "surrogate.training_set.ReferencePointComparison: "
            "the reference collection has no row "
            "inside the bounds."
        )
    ranked = ref_src if len(inside) == len(ref_src) else ref_src.extract(inside)
    reference_row = int(inside[int(comparator.sort_population(ranked)[0])])
    if ref_src is archive:
        signs = np.zeros(n, dtype=int)
        mask = np.arange(n, dtype=np.intp) != reference_row
        if mask.any():
            indices = np.flatnonzero(mask)
            pairs = np.column_stack(
                [indices, np.full(len(indices), reference_row, dtype=np.intp)]
            )
            signs[mask] = comparator._pairwise_labels(archive, pairs)
    else:
        reference = ref_src.extract(np.asarray([reference_row], dtype=np.intp))
        combined = _combined_population(archive, reference)
        pairs = np.column_stack(
            [np.arange(n, dtype=np.intp), np.full(n, n, dtype=np.intp)]
        )
        signs = comparator._pairwise_labels(combined, pairs)
    labels = np.where(signs <= 0, 1.0, 0.0).astype(float)
    return TrainingData(train_x=train_x, train_y=labels)


_TARGET_KIND = Declared(
    {
        _OBJECTIVE_TARGET: "objective values",
        _SCORE_TARGET: "labels or ranks, larger is better",
        _CONSTRAINT_TARGET: "constraint values",
    },
    about=("build", "_build"),
    meaning="what train_y holds",
)


class TrainingSet(Component):
    """Build training data for a surrogate manager.

    Attributes
    ----------
    target_kind : str
        What ``train_y`` holds, and therefore how predictions are read.
        ``"objective"`` is objective values, read in the direction of the
        problem. ``"score"`` is labels or ranks for which larger is better on
        every problem. ``"constraint"`` is constraint values, for
        ``ProbabilityOfFeasibility`` or ``ProductOfFeasibility``. There is no
        default: a class that defines ``build()`` states it, and a subclass that
        leaves ``build()`` alone inherits it.
    learns_constraints : bool
        Whether the labels or ranks of a ``"score"`` training set use the
        problem's constraints. Bundled score sets set this to ``True``; a custom
        score set sets it to ``True`` when it reads constraint values or applies
        a constraint-aware comparator.
    """

    source: Any
    _label: str
    target_kind: str = cast(Any, _TARGET_KIND)
    learns_constraints: bool = False

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        comparator: Any = None,
        feature_encoder: Any = None,
    ) -> TrainingData:
        """Build and return training data."""
        return self._build(
            archive, population, candidate_x, comparator, feature_encoder
        )

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        raise NotImplementedError

    def _source_features(self, archive, population, feature_encoder):
        src = _source_collection(archive, population, self.source, owner=self._label)
        return src, _usable_features(src, self.problem.space, feature_encoder)


_KW = ParameterKind.KEYWORD_ONLY

register_role(
    TrainingSet,
    Role(
        name="training_set",
        methods=(
            RoleMethod(
                name="build",
                parameters=(
                    ParameterSpec("archive"),
                    ParameterSpec("population"),
                    ParameterSpec("candidate_x", default=None),
                    ParameterSpec("comparator", kind=_KW, default=None),
                    ParameterSpec("feature_encoder", kind=_KW, default=None),
                ),
                returns="the training features and targets",
            ),
        ),
    ),
)


class ArchiveObjective(TrainingSet):
    """Use all archive rows with raw objective values."""

    target_kind = _OBJECTIVE_TARGET

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        values = archive.get_array("f")
        mask = (
            _usable_target_mask(values)
            if _target_kind_of(self) in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET)
            else None
        )
        train_x = _usable_features(archive, self.problem.space, feature_encoder, mask)
        train_y = values if mask is None else values[mask]
        return TrainingData(train_x=train_x, train_y=train_y)


@register("surrogate.training_set.KNNObjective")
class KNNObjective(TrainingSet):
    """Retrieve the nearest archive rows around one candidate in feature space."""

    target_kind = _OBJECTIVE_TARGET

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = _non_negative_int("n_neighbors", n_neighbors)

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        return _knn_data(
            archive,
            "f",
            candidate_x,
            self.n_neighbors,
            component=self,
            feature_encoder=feature_encoder,
            exclude_nonfinite=_target_kind_of(self)
            in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET),
        )


class ConstraintObjective(TrainingSet):
    """Use all archive rows with raw constraint values."""

    target_kind = _CONSTRAINT_TARGET

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        g_full = _constraint_values(
            archive, "surrogate.training_set.ConstraintObjective"
        )
        columns = _learned_constraint_columns(
            self.problem, g_full.shape[1], "surrogate.training_set.ConstraintObjective"
        )
        g = g_full[:, columns]
        mask = (
            _usable_target_mask(g)
            if _target_kind_of(self) in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET)
            else None
        )
        train_x = _usable_features(archive, self.problem.space, feature_encoder, mask)
        train_y = g if mask is None else g[mask]
        return TrainingData(train_x=train_x, train_y=train_y)


class KNNConstraintObjective(TrainingSet):
    """Retrieve nearest archive rows with raw constraint values."""

    target_kind = _CONSTRAINT_TARGET

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = _non_negative_int("n_neighbors", n_neighbors)

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        return _knn_data(
            archive,
            "g",
            candidate_x,
            self.n_neighbors,
            component=self,
            feature_encoder=feature_encoder,
            exclude_nonfinite=_target_kind_of(self)
            in (_OBJECTIVE_TARGET, _CONSTRAINT_TARGET),
        )


class FeasibilityClassification(TrainingSet):
    """Label feasible and infeasible rows of the selected collection."""

    _label = "surrogate.training_set.FeasibilityClassification"
    target_kind = _SCORE_TARGET
    learns_constraints = True

    def __init__(self, source: str = "archive") -> None:
        self.source = source

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _feasibility_data(src, train_x, self.problem.constraints)


class TopKBipartition(TrainingSet):
    """Label the top fraction of comparator-sorted rows."""

    _label = "surrogate.training_set.TopKBipartition"
    target_kind = _SCORE_TARGET
    learns_constraints = True

    def __init__(self, source: str = "archive", top_ratio: float = 0.5) -> None:
        self.source = source
        self.top_ratio = _probability("top_ratio", top_ratio)

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _top_k_data(src, train_x, comparator, self.top_ratio)


class LevelBased(TrainingSet):
    """Label comparator-sorted rows in equal quality levels."""

    _label = "surrogate.training_set.LevelBased"
    target_kind = _SCORE_TARGET
    learns_constraints = True

    def __init__(self, source: str = "population", n_levels: int = 5) -> None:
        self.source = source
        self.n_levels = _positive_int("n_levels", n_levels)

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _level_data(src, train_x, comparator, self.n_levels)


class PairwiseComparison(TrainingSet):
    """Pairwise comparison labels over encoded feature pairs."""

    _label = "surrogate.training_set.PairwiseComparison"
    target_kind = _SCORE_TARGET
    learns_constraints = True

    def __init__(self, source: str = "archive", n_pairs: int | None = None) -> None:
        self.source = source
        self.n_pairs = None if n_pairs is None else _positive_int("n_pairs", n_pairs)

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _pairwise_data(src, train_x, comparator, self.n_pairs, self.rng)


class ReferencePointComparison(TrainingSet):
    """Label archive rows against the best point of the reference collection."""

    target_kind = _SCORE_TARGET
    learns_constraints = True

    def __init__(self, ref_source: str = "population_best") -> None:
        self.ref_source = ref_source

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(
            comparator, "surrogate.training_set.ReferencePointComparison"
        )
        _require_archive_rows(
            archive, "surrogate.training_set.ReferencePointComparison"
        )
        train_x = _usable_features(archive, self.problem.space, feature_encoder)
        return _reference_point_data(
            archive, train_x, population, self.ref_source, comparator
        )


__all__ = [
    "ArchiveObjective",
    "ConstraintObjective",
    "Data",
    "F",
    "FeasibilityClassification",
    "G",
    "KNNConstraintObjective",
    "KNNObjective",
    "LevelBased",
    "PairwiseComparison",
    "PredictionTarget",
    "ReferencePointComparison",
    "TopKBipartition",
    "TrainingData",
    "TrainingSet",
]

_publish_public_module("saealib", [TrainingData])


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
