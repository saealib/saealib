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
| P1 | CA-LLSO (Wei et al., 2021)             | ``LevelBasedSet``                |
+----+----------------------------------------+----------------------------------+
| P2 | CPS-MOEA (Zhang et al., 2018)          | ``TopKBipartitionSet``           |
+----+----------------------------------------+----------------------------------+
| P3 | Relation-model SAEA (Hao et al., 2024) | ``PairwiseComparisonSet``        |
+----+----------------------------------------+----------------------------------+
| P4 | SAPSO pbest (Tian et al., 2019)        | ``ReferencePointComparisonSet``  |
+----+----------------------------------------+----------------------------------+
| P5 | CSEA / pre-selection (general)         | ``KNNObjectiveSet``,             |
|    |                                        | ``ArchiveObjectiveSet``          |
+----+----------------------------------------+----------------------------------+
| P6 | Constraint BO (Regis & Shoemaker 2005) | ``ConstraintObjectiveSet``,      |
|    | Letham et al. (2019)                   | ``KNNConstraintObjectiveSet``    |
+----+----------------------------------------+----------------------------------+
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree  # type: ignore  # cKDTree has no bundled type stubs

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.core.contracts import (
    MANY,
    ComponentContract,
    DataSpec,
    PortContract,
    PortDirection,
    PortSpec,
    ServiceRequirement,
    StateContract,
)
from saealib.core.state import RUNTIME_RNG
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population.archive import Archive
from saealib.population.genome import DenseVectorBatch
from saealib.problem.constraint import _feasible_rows
from saealib.registry import register
from saealib.space.representation import Var
from saealib.space.space import _encode_features, _encode_features_with_default
from saealib.space.vector import VectorSpace, _VectorFeatureEncoder

if TYPE_CHECKING:
    from saealib.context import OptimizationState
    from saealib.population import Archive, Population


@dataclass
class TrainingData:
    """Immutable container for the training data passed to ``Surrogate.fit``.

    Attributes
    ----------
    train_x : np.ndarray
        Design variable matrix. shape: ``(n_train, dim)``.
        For ``PairwiseComparisonSet`` the shape is ``(n_train, 2 * dim)``.
    train_y : np.ndarray
        Target values. shape: ``(n_train, n_obj)`` for regression,
        ``(n_train,)`` for classification or ranking.
    """

    train_x: np.ndarray
    train_y: np.ndarray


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


def _rows_for_indices(
    archive: Archive, indices: np.ndarray, target: str
) -> TrainingData:
    """Return the selected archive rows, using dense storage when available."""
    rows = _dense_archive_rows(archive, indices, target)
    if rows is not None:
        return TrainingData(train_x=rows[0], train_y=rows[1])
    return TrainingData(
        train_x=archive.x[indices], train_y=getattr(archive, target)[indices]
    )


def _knn_data(
    collection: Archive,
    target: str,
    candidate_x: np.ndarray | None,
    n_neighbors: int,
    *,
    space: Any,
    feature_encoder: Any,
    owner: str,
) -> TrainingData:
    """Return k nearest-neighbour rows in raw or encoded feature space."""
    if candidate_x is None:
        raise ValidationError(f"{owner} requires candidate_x.")
    if target == "g":
        _constraint_values(collection, owner)
    effective = _effective_feature_encoder(space, feature_encoder)
    if _dense_feature_path(space, effective):
        idx, _ = collection.get_knn(candidate_x, n_neighbors)
        return _rows_for_indices(collection, idx, target)
    features = _encode_features(space, collection.genomes, effective)
    target_values = collection.get_array(target)
    if len(features) == 0 or n_neighbors < 1:
        return TrainingData(train_x=features[:0], train_y=target_values[:0])
    k = min(n_neighbors, len(features))
    query = np.asarray(candidate_x, dtype=float)
    if query.ndim == 2 and query.shape[0] == 1:
        query = query[0]
    _, idx = cKDTree(features).query(query, k=k)
    idx = np.atleast_1d(idx).astype(np.intp)
    return TrainingData(train_x=features[idx], train_y=target_values[idx])


def _source_collection(
    archive: Archive, population: Population | None, source: str, *, owner: str
) -> Any:
    """Return the archive or population a training set reads from."""
    if source == "population":
        if population is None:
            raise ValidationError(f"{owner}: source='population' requires population.")
        return population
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


def _pairwise_data(
    src: Any,
    train_x: np.ndarray,
    comparator: Any,
    n_pairs: int | None,
    rng: np.random.Generator,
) -> TrainingData:
    """Build pairwise comparison labels over concatenated feature pairs."""
    x = train_x
    f = src.get_array("f")
    cv = src.get_array("cv")
    n = len(x)
    n_all = n * (n - 1) // 2
    pairs: list[tuple[int, int]] = []
    if n_pairs is None or n_pairs >= n_all:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        seen: set[tuple[int, int]] = set()
        while len(pairs) < n_pairs:
            idx = rng.choice(n, size=2, replace=False)
            key = (int(min(idx[0], idx[1])), int(max(idx[0], idx[1])))
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    train_x_pairs = np.stack([np.concatenate([x[i], x[j]]) for i, j in pairs])
    train_y = np.array(
        [
            1.0 if comparator.compare(f[i], cv[i], f[j], cv[j]) <= 0 else 0.0
            for i, j in pairs
        ]
    )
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
                "ReferencePointComparisonSet: ref_source='population_best' "
                "requires population."
            )
        ref_src = population
    else:
        ref_src = archive
    sorted_idx = comparator.sort_population(ref_src)
    ref_idx = sorted_idx[0]
    f_ref = ref_src.get_array("f")[ref_idx]
    cv_ref = ref_src.get_array("cv")[ref_idx]
    f_arc = archive.get_array("f")
    cv_arc = archive.get_array("cv")
    n = len(archive)
    labels = np.array(
        [
            1.0 if comparator.compare(f_arc[i], cv_arc[i], f_ref, cv_ref) <= 0 else 0.0
            for i in range(n)
        ]
    )
    return TrainingData(train_x=train_x, train_y=labels)


def _require_own_for_driver(instance: object) -> None:
    """Refuse a subclass that inherits ``_for_driver`` without defining its own."""
    cls = type(instance)
    if "_for_driver" not in cls.__dict__:
        raise ConfigurationError(
            f"{cls.__name__} does not define its own _for_driver(); a subclass "
            "runs on the driven runtime only through its own conversion"
        )


class _TrainingSetComponent(Component):
    """Build training data for a driven surrogate manager."""

    source: Any
    _label: str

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
        return src, _collection_features(src, self.problem.space, feature_encoder)


_KW = ParameterKind.KEYWORD_ONLY

register_role(
    _TrainingSetComponent,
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


class TrainingSet(ABC):
    """Strategy object that builds ``(train_x, train_y)`` for a surrogate.

    Inject an instance into ``LocalSurrogateManager`` or
    ``GlobalSurrogateManager`` via their ``training_set`` constructor argument.
    """

    def contract(self) -> ComponentContract:
        """Return the training-set contract."""
        feature_schema = Var(name="F")
        objective_schema = Var(name="O")
        return ComponentContract(
            ports={
                "training_set": PortContract(
                    inputs=(
                        PortSpec(
                            name="archive",
                            direction=PortDirection.INPUT,
                            data=DataSpec(kind="Population"),
                            cardinality=MANY,
                        ),
                        PortSpec(
                            name="population",
                            direction=PortDirection.INPUT,
                            data=DataSpec(kind="Population"),
                            cardinality=MANY,
                            optional=True,
                        ),
                    ),
                    outputs=(
                        PortSpec(
                            name="features",
                            direction=PortDirection.OUTPUT,
                            data=DataSpec(
                                kind="FeatureBatch",
                                bindings={"feature_schema": feature_schema},
                            ),
                            cardinality=MANY,
                        ),
                        PortSpec(
                            name="targets",
                            direction=PortDirection.OUTPUT,
                            data=DataSpec(
                                kind="FeatureBatch",
                                bindings={"objective_schema": objective_schema},
                            ),
                            cardinality=MANY,
                        ),
                    ),
                )
            }
        )

    @abstractmethod
    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Build and return the training data.

        Parameters
        ----------
        archive:
            Evaluated solutions archive.
        population:
            Current population. Not used by all implementations.
        ctx:
            Optimization context. Provides ``comparator``,
            ``problem.constraints``, etc. Required by ranking- and
            comparison-based implementations.
        candidate_x:
            Centre point for k-NN queries (shape ``(dim,)``). Passed by
            ``LocalSurrogateManager`` for each candidate; ``None`` when called
            from ``GlobalSurrogateManager``.

        Returns
        -------
        TrainingData
        """
        ...

    def _for_driver(self) -> _TrainingSetComponent:
        _require_own_for_driver(self)
        raise ConfigurationError(
            f"{type(self).__name__} does not provide a driven training-set component"
        )


class _ArchiveObjectiveSetComponent(_TrainingSetComponent):
    """Use all archive rows with raw objective values."""

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        train_x = _collection_features(archive, self.problem.space, feature_encoder)
        return TrainingData(train_x=train_x, train_y=archive.f)


class ArchiveObjectiveSet(TrainingSet):
    """Use the entire archive as training data with raw objective values."""

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return all archive points with raw objective values."""
        genomes = getattr(archive, "genomes", None)
        if ctx is not None and genomes is not None:
            try:
                feature_encoder = ctx.compiled_service("FeatureEncoder")
            except ValidationError:
                feature_encoder = None
            if feature_encoder is None:
                train_x = _encode_features_with_default(ctx.problem.space, genomes)
            else:
                train_x = _encode_features(ctx.problem.space, genomes, feature_encoder)
        else:
            train_x = archive.x
        return TrainingData(train_x=train_x, train_y=archive.f)

    def _for_driver(self) -> _ArchiveObjectiveSetComponent:
        _require_own_for_driver(self)
        return _ArchiveObjectiveSetComponent()


class _KNNObjectiveSetComponent(_TrainingSetComponent):
    """Retrieve the nearest archive rows around one candidate in feature space."""

    def __init__(self, n_neighbors: int) -> None:
        self.n_neighbors = n_neighbors

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        return _knn_data(
            archive,
            "f",
            candidate_x,
            self.n_neighbors,
            space=self.problem.space,
            feature_encoder=feature_encoder,
            owner="KNNObjectiveSet",
        )


@register()
class KNNObjectiveSet(TrainingSet):
    """Retrieve the *k* nearest archive neighbours of ``candidate_x``.

    This is the default training set for ``LocalSurrogateManager``.

    Parameters
    ----------
    n_neighbors:
        Number of nearest neighbours to retrieve.
    """

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = n_neighbors

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return k nearest-neighbour archive points around ``candidate_x``."""
        if candidate_x is None:
            raise ValidationError("KNNObjectiveSet requires candidate_x.")
        idx, _ = archive.get_knn(candidate_x, self.n_neighbors)
        return _rows_for_indices(archive, idx, "f")

    def _for_driver(self) -> _KNNObjectiveSetComponent:
        _require_own_for_driver(self)
        return _KNNObjectiveSetComponent(n_neighbors=self.n_neighbors)


class _ConstraintObjectiveSetComponent(_TrainingSetComponent):
    """Use all archive rows with raw constraint values."""

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        train_x = _collection_features(archive, self.problem.space, feature_encoder)
        return TrainingData(
            train_x=train_x,
            train_y=_constraint_values(archive, "ConstraintObjectiveSet"),
        )


class ConstraintObjectiveSet(TrainingSet):
    """Use the entire archive as training data with raw constraint values.

    Analogue of :class:`ArchiveObjectiveSet` for constraint surrogates.
    Returns ``(archive.x, archive.g)`` so that a surrogate can learn to
    predict the raw constraint values ``g(x)``.

    Raises
    ------
    ValueError
        If the archive has no constraint columns (``archive.g.shape[1] == 0``).
        Use this class only with problems that define at least one constraint.
    """

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return all archive points with raw constraint values."""
        return TrainingData(
            train_x=archive.x,
            train_y=_constraint_values(archive, "ConstraintObjectiveSet"),
        )

    def _for_driver(self) -> _ConstraintObjectiveSetComponent:
        _require_own_for_driver(self)
        return _ConstraintObjectiveSetComponent()


class _KNNConstraintObjectiveSetComponent(_TrainingSetComponent):
    """Retrieve nearest archive rows with raw constraint values."""

    def __init__(self, n_neighbors: int) -> None:
        self.n_neighbors = n_neighbors

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        return _knn_data(
            archive,
            "g",
            candidate_x,
            self.n_neighbors,
            space=self.problem.space,
            feature_encoder=feature_encoder,
            owner="KNNConstraintObjectiveSet",
        )


class KNNConstraintObjectiveSet(TrainingSet):
    """Retrieve the *k* nearest archive neighbours of ``candidate_x``.

    Analogue of :class:`KNNObjectiveSet` for constraint surrogates.
    Returns the k-NN subset of ``(archive.x, archive.g)`` centred on
    ``candidate_x``.

    Parameters
    ----------
    n_neighbors:
        Number of nearest neighbours to retrieve.

    Raises
    ------
    ValueError
        If ``candidate_x`` is None, or if the archive has no constraint columns.
    """

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = n_neighbors

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return k nearest-neighbour archive points with raw constraint values."""
        if candidate_x is None:
            raise ValidationError("KNNConstraintObjectiveSet requires candidate_x.")
        _constraint_values(archive, "KNNConstraintObjectiveSet")
        idx, _ = archive.get_knn(candidate_x, self.n_neighbors)
        return _rows_for_indices(archive, idx, "g")

    def _for_driver(self) -> _KNNConstraintObjectiveSetComponent:
        _require_own_for_driver(self)
        return _KNNConstraintObjectiveSetComponent(n_neighbors=self.n_neighbors)


class _FeasibilityClassificationSetComponent(_TrainingSetComponent):
    """Label feasible and infeasible rows of the selected collection."""

    _label = "FeasibilityClassificationSet"

    def __init__(self, source: str) -> None:
        self.source = source

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _feasibility_data(src, train_x, self.problem.constraints)


class FeasibilityClassificationSet(TrainingSet):
    """Binary labels derived from constraint violation: 1 if feasible, 0 otherwise.

    A sample is feasible when every per-constraint violation in the ``g``
    column is zero after its own tolerance, the same decision ``Result`` and
    the summary history use. Without ``ctx`` the constraints are unknown, so a
    sample is feasible when ``cv <= 0``, which the default aggregation makes
    equivalent.

    This set is algo-agnostic and works with any surrogate that accepts binary
    classification targets (shape ``(n_train,)``).

    Parameters
    ----------
    source:
        ``"archive"`` to use the evaluated archive, or ``"population"`` to
        use the current population.

    Raises
    ------
    ValueError
        If ``source="population"`` but ``population`` is ``None``.
    """

    def __init__(self, source: str = "archive") -> None:
        self.source = source

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return feasibility binary labels (1 = feasible, 0 = infeasible)."""
        src = _source_collection(
            archive, population, self.source, owner="FeasibilityClassificationSet"
        )
        constraints = ctx.problem.constraints if ctx is not None else None
        return _feasibility_data(src, src.get_array("x"), constraints)

    def _for_driver(self) -> _FeasibilityClassificationSetComponent:
        _require_own_for_driver(self)
        return _FeasibilityClassificationSetComponent(source=self.source)


class _TopKBipartitionSetComponent(_TrainingSetComponent):
    """Label the top fraction of comparator-sorted rows."""

    _label = "TopKBipartitionSet"

    def __init__(self, source: str, top_ratio: float) -> None:
        self.source = source
        self.top_ratio = top_ratio

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _top_k_data(src, train_x, comparator, self.top_ratio)


class TopKBipartitionSet(TrainingSet):
    """Binary labels from a sorted bipartition: 1 for top-*k*, 0 for the rest.

    Individuals are sorted by ``ctx.comparator.sort_population`` (best-first),
    then the top ``floor(n * top_ratio)`` receive label 1 (promising) and the
    remainder receive label 0 (unpromising).

    Literature patterns: CPS-MOEA (P2), CSEA / pre-selection (P5).

    Parameters
    ----------
    source:
        ``"archive"`` or ``"population"``.
    top_ratio:
        Fraction of individuals labelled as promising. Clamped to ``[0, 1]``.
        At least one individual always receives label 1.

    Raises
    ------
    ValueError
        If ``ctx`` is ``None`` or ``source="population"`` with ``population=None``.
    """

    def __init__(self, source: str = "archive", top_ratio: float = 0.5) -> None:
        self.source = source
        self.top_ratio = top_ratio

    def contract(self) -> ComponentContract:
        """Return the bipartition contract requiring population comparison."""
        return replace(
            super().contract(),
            required_services=(ServiceRequirement(name="ComparisonService"),),
        )

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return bipartition labels based on sorted rank."""
        if ctx is None:
            raise ValidationError("TopKBipartitionSet requires ctx.")
        src = _source_collection(
            archive, population, self.source, owner="TopKBipartitionSet"
        )
        return _top_k_data(src, src.get_array("x"), ctx.comparator, self.top_ratio)

    def _for_driver(self) -> _TopKBipartitionSetComponent:
        _require_own_for_driver(self)
        return _TopKBipartitionSetComponent(
            source=self.source, top_ratio=self.top_ratio
        )


class _LevelBasedSetComponent(_TrainingSetComponent):
    """Label comparator-sorted rows in equal quality levels."""

    _label = "LevelBasedSet"

    def __init__(self, source: str, n_levels: int) -> None:
        self.source = source
        self.n_levels = n_levels

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _level_data(src, train_x, comparator, self.n_levels)


class LevelBasedSet(TrainingSet):
    """Multi-class labels from equal-division of a sorted population (CA-LLSO, P1).

    Individuals are sorted by ``ctx.comparator.sort_population`` (best-first),
    then divided into ``n_levels`` equally-sized groups.  The best group receives
    label ``n_levels - 1`` and the worst group receives label 0.  Remainder
    individuals are appended to the worst (label 0) group.

    Parameters
    ----------
    source:
        ``"archive"`` or ``"population"``.
    n_levels:
        Number of classification levels (≥ 2).

    Raises
    ------
    ValueError
        If ``ctx`` is ``None`` or ``source="population"`` with ``population=None``.
    """

    def __init__(self, source: str = "population", n_levels: int = 5) -> None:
        self.source = source
        self.n_levels = n_levels

    def contract(self) -> ComponentContract:
        """Return the level contract requiring population comparison."""
        return replace(
            super().contract(),
            required_services=(ServiceRequirement(name="ComparisonService"),),
        )

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return level labels from equal-size sorted groups."""
        if ctx is None:
            raise ValidationError("LevelBasedSet requires ctx.")
        src = _source_collection(
            archive, population, self.source, owner="LevelBasedSet"
        )
        return _level_data(src, src.get_array("x"), ctx.comparator, self.n_levels)

    def _for_driver(self) -> _LevelBasedSetComponent:
        _require_own_for_driver(self)
        return _LevelBasedSetComponent(source=self.source, n_levels=self.n_levels)


class _PairwiseComparisonSetComponent(_TrainingSetComponent):
    """Pairwise comparison labels over encoded feature pairs."""

    _label = "PairwiseComparisonSet"

    def __init__(self, source: str, n_pairs: int | None) -> None:
        self.source = source
        self.n_pairs = n_pairs

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, self._label)
        src, train_x = self._source_features(archive, population, feature_encoder)
        return _pairwise_data(src, train_x, comparator, self.n_pairs, self.rng)


class PairwiseComparisonSet(TrainingSet):
    """Pairwise labels: ``train_x`` is ``[x_a, x_b]``, label is 1 if *a* beats *b*.

    For each pair ``(a, b)``, the feature vector is the concatenation
    ``[x_a, x_b]`` (shape ``(n_pairs, 2 * dim)``), and the label is 1 if
    ``comparator.compare(f_a, cv_a, f_b, cv_b) <= 0`` (a dominates or equals b),
    0 otherwise.

    .. warning::
        ``train_x`` has shape ``(n_pairs, 2 * dim)``, which is incompatible with
        standard regression surrogates (e.g. ``RBFSurrogate``).  Use a
        pairwise-specific surrogate that expects concatenated feature pairs.

    Parameters
    ----------
    source:
        ``"archive"`` or ``"population"``.
    n_pairs:
        Number of pairs to sample.  ``None`` (default) uses all
        ``n * (n-1) / 2`` pairs.  If the requested count exceeds the total
        available pairs, all pairs are used.
    rng:
        Random number generator for pair sampling.  Falls back to
        ``ctx.rng`` when ``ctx`` is provided, otherwise creates a new one.

    Raises
    ------
    ValueError
        If ``ctx`` is ``None`` (comparator required) or
        ``source="population"`` with ``population=None``.
    """

    def __init__(
        self,
        source: str = "archive",
        n_pairs: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.source = source
        self.n_pairs = n_pairs
        self.rng = rng

    def contract(self) -> ComponentContract:
        """Return the pairwise-training contract requiring comparison and RNG."""
        state = (
            StateContract(reads=(RUNTIME_RNG,), writes=(RUNTIME_RNG,))
            if self.n_pairs is not None and self.rng is None
            else StateContract()
        )
        return replace(
            super().contract(),
            required_services=(ServiceRequirement(name="ComparisonService"),),
            state=state,
        )

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return pairwise comparison training data."""
        if ctx is None:
            raise ValidationError("PairwiseComparisonSet requires ctx.")
        src = _source_collection(
            archive, population, self.source, owner="PairwiseComparisonSet"
        )
        rng = self.rng if self.rng is not None else ctx.rng
        return _pairwise_data(
            src, src.get_array("x"), ctx.comparator, self.n_pairs, rng
        )

    def _for_driver(self) -> _PairwiseComparisonSetComponent:
        _require_own_for_driver(self)
        if self.rng is not None:
            raise ConfigurationError(
                "PairwiseComparisonSet with an explicit rng cannot run on the "
                "driven runtime; use its position stream or seed instead"
            )
        return _PairwiseComparisonSetComponent(source=self.source, n_pairs=self.n_pairs)


class _ReferencePointComparisonSetComponent(_TrainingSetComponent):
    """Label archive rows against the best point of the reference collection."""

    def __init__(self, ref_source: str) -> None:
        self.ref_source = ref_source

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        comparator = _require_comparator(comparator, "ReferencePointComparisonSet")
        train_x = _collection_features(archive, self.problem.space, feature_encoder)
        return _reference_point_data(
            archive, train_x, population, self.ref_source, comparator
        )


class ReferencePointComparisonSet(TrainingSet):
    """Binary labels: 1 if archive point dominates the reference point, 0 otherwise.

    Unlike PairwiseComparisonSet, train_x has shape (n_archive, dim),
    making it compatible with GlobalSurrogateManager and LocalSurrogateManager.

    Parameters
    ----------
    ref_source : str
        How to select the reference point:
        - ``"population_best"`` (default): best individual in the current population
        - ``"archive_best"``: best individual in the archive

    Raises
    ------
    ValueError
        If ctx is None (comparator required).
    ValueError
        If ref_source="population_best" and population is None.
    """

    def __init__(self, ref_source: str = "population_best") -> None:
        self.ref_source = ref_source

    def contract(self) -> ComponentContract:
        """Return the reference-point contract requiring population comparison."""
        return replace(
            super().contract(),
            required_services=(ServiceRequirement(name="ComparisonService"),),
        )

    def build(
        self,
        archive: Archive,
        population: Population | None,
        candidate_x: np.ndarray | None = None,
        *,
        ctx: OptimizationState | None,
    ) -> TrainingData:
        """Return binary labels: 1 if archive point dominates reference, 0 otherwise."""
        if ctx is None:
            raise ValidationError("ReferencePointComparisonSet requires ctx.")
        return _reference_point_data(
            archive, archive.x, population, self.ref_source, ctx.comparator
        )

    def _for_driver(self) -> _ReferencePointComparisonSetComponent:
        _require_own_for_driver(self)
        return _ReferencePointComparisonSetComponent(ref_source=self.ref_source)
