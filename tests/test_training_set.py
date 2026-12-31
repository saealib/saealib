"""Tests for surrogate training set strategy objects."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.surrogate_fixtures import acquisition_call_arguments, score_in_direction

from saealib import standalone
from saealib.comparators import SingleObjectiveComparator
from saealib.exceptions import ValidationError
from saealib.execution._component_streams import _standalone
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population.genome import PermutationBatch, VariableLengthBatch
from saealib.problem import EqualityConstraint, InequalityConstraint, Problem
from saealib.space import PermutationSpace, SequenceSpace
from saealib.space.permutation import _PermutationFeatureEncoder
from saealib.space.sequence import _SequenceFeatureEncoder
from saealib.space.space import ServiceRegistry
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    KNNConstraintObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
    PairwiseComparisonSet,
    ReferencePointComparisonSet,
    TopKBipartitionSet,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

DIM = 2
N_OBJ = 1
N_CONSTRAINTS = 2

_ATTRS = [
    PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
    PopulationAttribute(name="f", dtype=np.float64, shape=(N_OBJ,)),
    PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
    PopulationAttribute(name="cv", dtype=np.float64, shape=()),
]

_ATTRS_G = [
    PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
    PopulationAttribute(name="f", dtype=np.float64, shape=(N_OBJ,)),
    PopulationAttribute(name="g", dtype=np.float64, shape=(N_CONSTRAINTS,)),
    PopulationAttribute(name="cv", dtype=np.float64, shape=()),
]


def _make_problem(constraints=None) -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(x**2)]),
        dim=DIM,
        n_obj=N_OBJ,
        direction=np.array([-1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
        constraints=constraints,
    )


def _make_archive(n: int = 10) -> Archive:
    arc = Archive(_ATTRS, init_capacity=n + 5)
    rng = np.random.default_rng(42)
    for _ in range(n):
        x = rng.uniform(-2.0, 2.0, size=DIM)
        f = np.array([np.sum(x**2)])
        arc.add(x=x, f=f, cv=0.0)
    return arc


def _make_archive_with_g(n: int = 10) -> Archive:
    """Archive with 2 constraint columns filled with known values."""
    arc = Archive(_ATTRS_G, init_capacity=n + 5)
    rng = np.random.default_rng(7)
    for i in range(n):
        x = rng.uniform(-2.0, 2.0, size=DIM)
        f = np.array([np.sum(x**2)])
        g = np.array([float(i), float(-i)])  # known values for assertion
        arc.add(x=x, f=f, g=g, cv=0.0)
    return arc


def _make_archive_with_cv(cvs: list[float]) -> Archive:
    """Archive where each point has a prescribed cv value."""
    arc = Archive(_ATTRS, init_capacity=len(cvs) + 5)
    rng = np.random.default_rng(0)
    for cv in cvs:
        x = rng.uniform(-2.0, 2.0, size=DIM)
        f = np.array([np.sum(x**2)])
        arc.add(x=x, f=f, cv=float(cv))
    return arc


def _make_population_with_cv(cvs: list[float]) -> Population:
    """Population where each individual has a prescribed cv value."""
    pop = Population(_ATTRS, init_capacity=len(cvs) + 5)
    rng = np.random.default_rng(1)
    xs = rng.uniform(-2.0, 2.0, size=(len(cvs), DIM))
    fs = np.array([[np.sum(x**2)] for x in xs])
    cv_arr = np.array(cvs, dtype=float)
    pop.extend({"x": xs, "f": fs, "cv": cv_arr})
    return pop


def _build(
    training_set,
    archive,
    population,
    candidate_x=None,
    *,
    problem=None,
    feature_encoder=None,
    seed=0,
):
    with _standalone(
        training_set,
        problem
        or SimpleNamespace(
            space=_make_problem().space, constraints=None, direction=(-1.0,), n_obj=1
        ),
        seed=seed,
    ):
        return training_set.build(
            archive,
            population,
            candidate_x,
            comparator=SingleObjectiveComparator() if problem is not None else None,
            feature_encoder=feature_encoder,
        )


class TestArchiveObjectiveSet:
    def test_returns_all_archive_points(self) -> None:
        arc = _make_archive(10)
        ts = ArchiveObjectiveSet()
        data = _build(ts, arc, None)
        assert data.train_x.shape == (10, DIM)
        assert data.train_y.shape == (10, N_OBJ)

    def test_values_match_archive(self) -> None:
        arc = _make_archive(8)
        ts = ArchiveObjectiveSet()
        data = _build(ts, arc, None)
        np.testing.assert_array_equal(data.train_x, arc.x)
        np.testing.assert_array_equal(data.train_y, arc.f)

    def test_candidate_x_ignored(self) -> None:
        arc = _make_archive(5)
        ts = ArchiveObjectiveSet()
        cand = np.zeros(DIM)
        data = _build(ts, arc, None, candidate_x=cand)
        assert data.train_x.shape == (5, DIM)


def _make_attrs(dim: int) -> list[PopulationAttribute]:
    return [
        PopulationAttribute(name="x", dtype=np.float64, shape=(dim,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(N_OBJ,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]


def _make_space_problem(space: Any) -> Problem:
    return Problem(
        func=lambda x: np.array([0.0]),
        dim=None,
        n_obj=N_OBJ,
        direction=np.array([-1.0]),
        space=space,
    )


def _make_genome_archive(space: Any, genomes: Any, dim: int) -> Archive:
    """Archive backed by a real genome batch for a non-vector space."""
    arc = Archive(_make_attrs(dim), init_capacity=4, genomes=genomes, space=space)
    n = len(genomes)
    arc.update_rows(
        np.arange(n),
        {"f": np.arange(1, n + 1, dtype=float).reshape(-1, 1), "cv": np.zeros(n)},
    )
    return arc


class _DoublingEncoder:
    def encode(self, genomes: Any) -> np.ndarray:
        return 2.0 * np.asarray(genomes.array, dtype=np.float64)


class _FailingEncoder:
    def encode(self, genomes: Any) -> np.ndarray:
        raise ValueError("encoder exploded")


class _UnsupportedSpace:
    """Search space without a supported default encoder."""

    def __init__(self) -> None:
        self.services = ServiceRegistry()
        self.dim = DIM


class TestArchiveObjectiveSetFeatureEncoding:
    def test_standalone_state_encodes_features(self) -> None:
        arc = _make_archive(4)
        problem = _make_problem()
        space = problem.space
        assert space.services.get("FeatureEncoder") is None

        data = _build(
            ArchiveObjectiveSet(), arc, None, problem=problem, feature_encoder=None
        )
        np.testing.assert_array_equal(data.train_x, arc.x)
        np.testing.assert_array_equal(data.train_y, arc.f)
        assert space.services.get("FeatureEncoder") is None

    def test_permutation_archive_encodes_features(self) -> None:
        space = PermutationSpace(length=3)
        genomes = PermutationBatch([[0, 2, 1], [2, 1, 0]], length=3)
        arc = _make_genome_archive(space, genomes, 3)
        problem = _make_space_problem(space)
        assert space.services.get("FeatureEncoder") is None

        data = _build(
            ArchiveObjectiveSet(),
            arc,
            None,
            problem=problem,
            feature_encoder=_PermutationFeatureEncoder(),
        )
        np.testing.assert_array_equal(data.train_x, genomes.array)
        np.testing.assert_array_equal(data.train_y, arc.f)
        assert space.services.get("FeatureEncoder") is None

    def test_sequence_archive_encodes_features(self) -> None:
        space = SequenceSpace(["a", "b"], max_length=3)
        genomes = VariableLengthBatch([["a", "b"], ["b"]])
        arc = _make_genome_archive(space, genomes, 4)
        problem = _make_space_problem(space)
        assert space.services.get("FeatureEncoder") is None

        data = _build(
            ArchiveObjectiveSet(),
            arc,
            None,
            problem=problem,
            feature_encoder=_SequenceFeatureEncoder(space.alphabet, space.max_length),
        )
        np.testing.assert_array_equal(data.train_x, [[2, 1, 2, 0], [1, 2, 0, 0]])
        np.testing.assert_array_equal(data.train_y, arc.f)
        assert space.services.get("FeatureEncoder") is None

    def test_registered_encoder_is_used_without_default_warning(self) -> None:
        arc = _make_archive(4)
        problem = _make_problem()
        encoder = _DoublingEncoder()
        problem.space.services.register("FeatureEncoder", encoder)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            data = _build(ArchiveObjectiveSet(), arc, None, problem=problem)

        assert emitted == []
        np.testing.assert_array_equal(data.train_x, 2.0 * arc.x)
        assert problem.space.services.get("FeatureEncoder") is encoder

    def test_prepared_encoder_takes_priority_without_warning(self) -> None:
        arc = _make_archive(4)
        problem = _make_problem()
        registered = _FailingEncoder()
        prepared = _DoublingEncoder()
        problem.space.services.register("FeatureEncoder", registered)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            data = _build(
                ArchiveObjectiveSet(),
                arc,
                None,
                problem=problem,
                feature_encoder=prepared,
            )

        assert emitted == []
        np.testing.assert_array_equal(data.train_x, 2.0 * arc.x)

        assert problem.space.services.get("FeatureEncoder") is registered

    def test_dense_space_keeps_archive_columns_without_warning(self) -> None:
        arc = _make_archive(5)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            data = _build(ArchiveObjectiveSet(), arc, None)

        assert emitted == []
        np.testing.assert_array_equal(data.train_x, arc.x)

    def test_unsupported_space_keeps_encoder_error_without_warning(self) -> None:
        space = _UnsupportedSpace()
        arc = _make_archive(3)
        problem = _make_space_problem(space)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            with pytest.raises(
                ValidationError, match="require the FeatureEncoder service"
            ):
                _build(ArchiveObjectiveSet(), arc, None, problem=problem)

        assert emitted == []
        assert space.services.get("FeatureEncoder") is None

    def test_incompatible_registered_encoder_is_not_replaced_by_default(self) -> None:
        arc = _make_archive(3)
        problem = _make_problem()
        encoder = object()
        problem.space.services.register("FeatureEncoder", encoder)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            with pytest.raises(
                ValidationError, match="require the FeatureEncoder service"
            ):
                _build(ArchiveObjectiveSet(), arc, None, problem=problem)

        assert emitted == []
        assert problem.space.services.get("FeatureEncoder") is encoder

    def test_registered_encoder_failure_propagates(self) -> None:
        arc = _make_archive(3)
        problem = _make_problem()
        problem.space.services.register("FeatureEncoder", _FailingEncoder())

        with pytest.raises(ValueError, match="encoder exploded"):
            _build(ArchiveObjectiveSet(), arc, None, problem=problem)

    def test_prepared_encoder_failure_propagates(self) -> None:
        arc = _make_archive(3)
        problem = _make_problem()

        with pytest.raises(ValueError, match="encoder exploded"):
            _build(
                ArchiveObjectiveSet(),
                arc,
                None,
                problem=problem,
                feature_encoder=_FailingEncoder(),
            )


# ===========================================================================
# KNNObjectiveSet
# ===========================================================================
class TestKNNObjectiveSet:
    def test_returns_k_neighbours(self) -> None:
        arc = _make_archive(20)
        ts = KNNObjectiveSet(n_neighbors=5)
        cand = np.zeros(DIM)
        data = _build(ts, arc, None, candidate_x=cand)
        assert data.train_x.shape == (5, DIM)
        assert data.train_y.shape == (5, N_OBJ)

    def test_requires_candidate_x(self) -> None:
        arc = _make_archive(10)
        ts = KNNObjectiveSet(n_neighbors=5)
        with pytest.raises(ValueError, match="requires candidate_x"):
            _build(ts, arc, None, candidate_x=None)

    def test_default_n_neighbors(self) -> None:
        ts = KNNObjectiveSet()
        assert ts.n_neighbors == 50

    def test_clamped_to_archive_size(self) -> None:
        arc = _make_archive(8)
        ts = KNNObjectiveSet(n_neighbors=50)
        cand = np.zeros(DIM)
        data = _build(ts, arc, None, candidate_x=cand)
        assert data.train_x.shape[0] <= 8

    def test_dense_rows_are_read_only_and_match_archive(self) -> None:
        arc = _make_archive(8)
        data = _build(
            KNNObjectiveSet(n_neighbors=4), arc, None, candidate_x=np.zeros(DIM)
        )
        assert not data.train_x.flags.writeable
        assert not data.train_y.flags.writeable
        np.testing.assert_array_equal(
            data.train_x, arc.x[arc.get_knn(np.zeros(DIM), 4)[0]]
        )
        np.testing.assert_array_equal(
            data.train_y, arc.f[arc.get_knn(np.zeros(DIM), 4)[0]]
        )

    def test_custom_archive_subclass_uses_property_fallback(self) -> None:
        class CustomArchive(Archive):
            @property
            def x(self):
                return super().x

            @x.setter
            def x(self, value: Any) -> None:
                raise AttributeError("x is read-only")

            @property
            def f(self):
                return super().f

            @f.setter
            def f(self, value: Any) -> None:
                raise AttributeError("f is read-only")

        arc = CustomArchive(_ATTRS, init_capacity=8)
        for i in range(4):
            arc.add(
                x=np.full(DIM, i, dtype=float), f=np.array([i], dtype=float), cv=0.0
            )
        data = _build(
            KNNObjectiveSet(n_neighbors=2), arc, None, candidate_x=np.zeros(DIM)
        )
        assert data.train_x.flags.writeable
        np.testing.assert_array_equal(
            data.train_x, arc.x[arc.get_knn(np.zeros(DIM), 2)[0]]
        )


@pytest.mark.parametrize(
    ("factory", "name", "bad", "minimum"),
    [
        pytest.param(
            lambda value: KNNObjectiveSet(value),
            "n_neighbors",
            bad,
            ">= 0",
            id=f"knn-{bad!r}",
        )
        for bad in (-1, 1.5, True, "4", np.nan, np.inf)
    ]
    + [
        pytest.param(
            lambda value: KNNConstraintObjectiveSet(value),
            "n_neighbors",
            bad,
            ">= 0",
            id=f"knn-c-{bad!r}",
        )
        for bad in (-1, 1.5, True, "4", np.nan, np.inf)
    ]
    + [
        pytest.param(
            lambda value: LevelBasedSet(n_levels=value),
            "n_levels",
            bad,
            ">= 1",
            id=f"levels-{bad!r}",
        )
        for bad in (-1, 0, 1.5, True, "4", np.nan, np.inf)
    ]
    + [
        pytest.param(
            lambda value: PairwiseComparisonSet(n_pairs=value),
            "n_pairs",
            bad,
            ">= 1",
            id=f"pairs-{bad!r}",
        )
        for bad in (-1, 0, 1.5, True, "4", np.nan, np.inf)
    ],
)
def test_training_set_sizes_refuse_invalid_values(factory, name, bad, minimum) -> None:
    with pytest.raises(ValidationError) as raised:
        factory(bad)
    message = str(raised.value)
    assert name in message and repr(bad) in message and minimum in message


@pytest.mark.parametrize("factory", [KNNObjectiveSet, KNNConstraintObjectiveSet])
def test_knn_zero_neighbors_is_allowed(factory) -> None:
    assert factory(0).n_neighbors == 0


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
def test_top_k_ratio_refuses_invalid_probabilities(bad) -> None:
    with pytest.raises(ValidationError) as raised:
        TopKBipartitionSet(top_ratio=bad)
    message = str(raised.value)
    assert "top_ratio" in message and repr(bad) in message and "[0, 1]" in message
    assert TopKBipartitionSet(top_ratio=0.0).top_ratio == 0.0
    assert TopKBipartitionSet(top_ratio=1.0).top_ratio == 1.0


# ===========================================================================
# ConstraintObjectiveSet
# ===========================================================================
class TestConstraintObjectiveSet:
    def test_returns_all_archive_points(self) -> None:
        arc = _make_archive_with_g(8)
        ts = ConstraintObjectiveSet()
        data = _build(ts, arc, None)
        assert data.train_x.shape == (8, DIM)
        assert data.train_y.shape == (8, N_CONSTRAINTS)
        np.testing.assert_array_equal(data.train_y, arc.g)

    def test_train_y_is_g_not_f(self) -> None:
        arc = _make_archive_with_g(5)
        ts = ConstraintObjectiveSet()
        data = _build(ts, arc, None)
        # train_y must differ from f (different columns)
        assert data.train_y.shape[1] == N_CONSTRAINTS
        assert data.train_y.shape[1] != arc.f.shape[1] or not np.allclose(
            data.train_y, arc.f
        )

    def test_raises_on_zero_constraints(self) -> None:
        arc = _make_archive(5)  # uses _ATTRS with shape=(0,) for g
        ts = ConstraintObjectiveSet()
        with pytest.raises(ValueError, match="0 columns"):
            _build(ts, arc, None)

    def test_candidate_x_is_ignored(self) -> None:
        arc = _make_archive_with_g(6)
        ts = ConstraintObjectiveSet()
        candidate = np.zeros(DIM)
        data = _build(ts, arc, None, candidate_x=candidate)
        assert data.train_x.shape[0] == 6


# ===========================================================================
# KNNConstraintObjectiveSet
# ===========================================================================
class TestKNNConstraintObjectiveSet:
    def test_returns_k_neighbours(self) -> None:
        arc = _make_archive_with_g(10)
        ts = KNNConstraintObjectiveSet(n_neighbors=5)
        candidate = np.zeros(DIM)
        data = _build(ts, arc, None, candidate_x=candidate)
        assert data.train_x.shape == (5, DIM)
        assert data.train_y.shape == (5, N_CONSTRAINTS)

    def test_requires_candidate_x(self) -> None:
        arc = _make_archive_with_g(5)
        ts = KNNConstraintObjectiveSet(n_neighbors=3)
        with pytest.raises(ValueError, match="candidate_x"):
            _build(ts, arc, None, candidate_x=None)

    def test_raises_on_zero_constraints(self) -> None:
        arc = _make_archive(5)
        ts = KNNConstraintObjectiveSet(n_neighbors=3)
        with pytest.raises(ValueError, match="0 columns"):
            _build(ts, arc, None, candidate_x=np.zeros(DIM))

    def test_clamped_to_archive_size(self) -> None:
        arc = _make_archive_with_g(4)
        ts = KNNConstraintObjectiveSet(n_neighbors=50)
        data = _build(ts, arc, None, candidate_x=np.zeros(DIM))
        assert data.train_x.shape[0] == 4


# ===========================================================================
# FeasibilityClassificationSet
# ===========================================================================
class TestFeasibilityClassificationSet:
    def test_all_feasible(self) -> None:
        arc = _make_archive_with_cv([0.0, 0.0, 0.0, 0.0])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        np.testing.assert_array_equal(data.train_y, np.ones(4))

    def test_all_infeasible(self) -> None:
        arc = _make_archive_with_cv([1.0, 2.0, 0.5])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        np.testing.assert_array_equal(data.train_y, np.zeros(3))

    def test_mixed_labels(self) -> None:
        arc = _make_archive_with_cv([0.0, 1.0, 0.0, 2.0])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        np.testing.assert_array_equal(data.train_y, [1.0, 0.0, 1.0, 0.0])

    def test_constraint_tolerances_decide_labels(self) -> None:
        from saealib import EqualityConstraint, InequalityConstraint

        arc = Archive(_ATTRS_G, init_capacity=10)
        rows = np.array(
            [
                [0.0, 0.0],
                [0.0, 1e-4],
                [0.0, 2e-4],
                [1e-5, 0.0],
            ]
        )
        for index, row in enumerate(rows):
            arc.add(x=np.full(DIM, float(index)), f=np.zeros(N_OBJ), g=row, cv=0.5)
        constraints = [
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1])),
        ]
        problem = _make_problem(constraints=constraints)
        ts = FeasibilityClassificationSet(source="archive")

        data = _build(ts, arc, None, problem=problem)

        np.testing.assert_array_equal(data.train_y, [1.0, 1.0, 0.0, 0.0])

    def test_cv_zero_decides_labels_without_constraints(self) -> None:
        arc = _make_archive_with_cv([0.0, 1e-7, 1e-5])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        # Only cv == 0 is feasible without the constraint definitions.
        np.testing.assert_array_equal(data.train_y, [1.0, 0.0, 0.0])

    def test_source_population(self) -> None:
        pop = _make_population_with_cv([0.0, 0.5, 0.0])
        arc = _make_archive()
        ts = FeasibilityClassificationSet(source="population")
        data = _build(ts, arc, pop)
        np.testing.assert_array_equal(data.train_y, [1.0, 0.0, 1.0])

    def test_source_population_none_raises(self) -> None:
        arc = _make_archive()
        ts = FeasibilityClassificationSet(source="population")
        with pytest.raises(ValueError, match="population"):
            _build(ts, arc, None)

    def test_train_x_shape(self) -> None:
        arc = _make_archive_with_cv([0.0, 1.0, 0.0])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        assert data.train_x.shape == (3, DIM)
        assert data.train_y.shape == (3,)

    def test_labels_are_float(self) -> None:
        arc = _make_archive_with_cv([0.0, 1.0])
        ts = FeasibilityClassificationSet(source="archive")
        data = _build(ts, arc, None)
        assert data.train_y.dtype == float


# ===========================================================================
# TopKBipartitionSet
# ===========================================================================


def _make_archive_with_f(
    f_values: list[float], cvs: list[float] | None = None
) -> Archive:
    """Archive where each point has a prescribed scalar objective."""
    if cvs is None:
        cvs = [0.0] * len(f_values)
    arc = Archive(_ATTRS, init_capacity=len(f_values) + 5)
    rng = np.random.default_rng(2)
    for fv, cv in zip(f_values, cvs):
        x = rng.uniform(-2.0, 2.0, size=DIM)
        arc.add(x=x, f=np.array([fv]), cv=float(cv))
    return arc


class TestTopKBipartitionSet:
    def test_label_count(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="archive", top_ratio=0.5)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_y.shape == (4,)
        assert int(data.train_y.sum()) == 2  # top 2 = label 1

    def test_best_get_label_one(self) -> None:
        # f=1.0 is best (minimization), f=4.0 is worst
        arc = _make_archive_with_f([4.0, 1.0, 3.0, 2.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="archive", top_ratio=0.5)
        data = _build(ts, arc, None, problem=problem)
        # sorted order: f=1.0, f=2.0 → label 1; f=3.0, f=4.0 → label 0
        np.testing.assert_array_equal(data.train_y[:2], [1.0, 1.0])
        np.testing.assert_array_equal(data.train_y[2:], [0.0, 0.0])

    def test_at_least_one_label_one(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="archive", top_ratio=0.0)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_y.sum() >= 1.0

    def test_dense_space_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        ts = TopKBipartitionSet(source="archive")
        with pytest.raises(ValueError, match="comparator"):
            _build(ts, arc, None)

    def test_source_population_none_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="population")
        with pytest.raises(ValueError, match="population"):
            _build(ts, arc, None, problem=problem)

    def test_source_population(self) -> None:
        pop = _make_population_with_cv([0.0, 0.0, 0.0, 0.0])
        arc = _make_archive()
        problem = _make_problem()
        ts = TopKBipartitionSet(source="population", top_ratio=0.5)
        data = _build(ts, arc, pop, problem=problem)
        assert data.train_x.shape == (4, DIM)
        assert data.train_y.shape == (4,)

    def test_train_x_shape(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape == (3, DIM)

    def test_labels_are_float(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        problem = _make_problem()
        ts = TopKBipartitionSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        assert data.train_y.dtype == float


# ===========================================================================
# LevelBasedSet
# ===========================================================================


class TestLevelBasedSet:
    def test_three_levels_equal_split(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=3)
        data = _build(ts, arc, None, problem=problem)
        np.testing.assert_array_equal(data.train_y, [2.0, 2.0, 1.0, 1.0, 0.0, 0.0])

    def test_remainder_goes_to_last_level(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=3)
        data = _build(ts, arc, None, problem=problem)
        np.testing.assert_array_equal(data.train_y, [2.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def test_best_individuals_get_highest_label(self) -> None:
        arc = _make_archive_with_f([5.0, 1.0, 3.0, 2.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=2)
        data = _build(ts, arc, None, problem=problem)
        # sorted order: f=1.0, f=2.0 → label 1; f=3.0, f=5.0 → label 0
        np.testing.assert_array_equal(data.train_y[:2], [1.0, 1.0])
        np.testing.assert_array_equal(data.train_y[2:], [0.0, 0.0])

    def test_default_n_levels(self) -> None:
        ts = LevelBasedSet()
        assert ts.n_levels == 5

    def test_dense_space_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        ts = LevelBasedSet(source="archive")
        with pytest.raises(ValueError, match="comparator"):
            _build(ts, arc, None)

    def test_source_population_none_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="population")
        with pytest.raises(ValueError, match="population"):
            _build(ts, arc, None, problem=problem)

    def test_train_x_shape(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=5)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape == (5, DIM)
        assert data.train_y.shape == (5,)

    def test_labels_are_float(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=3)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_y.dtype == float

    def test_score_increases_with_quality(self) -> None:
        from saealib.acquisition.mean import MeanPrediction
        from saealib.surrogate.prediction import SurrogatePrediction

        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = LevelBasedSet(source="archive", n_levels=2)
        data = _build(ts, arc, None, problem=problem)
        pred = SurrogatePrediction.objective(value=data.train_y.reshape(-1, 1))
        scores = score_in_direction(MeanPrediction(), pred, [1.0])
        assert scores[:2].min() > scores[2:].max()


# ===========================================================================
# PairwiseComparisonSet
# ===========================================================================


class TestPairwiseComparisonSet:
    def test_all_pairs_by_default(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        n = 4
        assert data.train_x.shape == (n * (n - 1) // 2, DIM * 2)
        assert data.train_y.shape == (n * (n - 1) // 2,)

    def test_n_pairs_limits_count(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive", n_pairs=3)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape == (3, DIM * 2)
        assert data.train_y.shape == (3,)

    def test_n_pairs_exceeds_total_uses_all(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive", n_pairs=999)
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape == (3, DIM * 2)  # 3*(3-1)/2 = 3

    def test_train_x_shape_is_2_dim(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape[1] == DIM * 2

    def test_label_ordering_best_vs_worst(self) -> None:
        arc = _make_archive_with_f([1.0, 10.0])  # idx 0 = best, idx 1 = worst
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        # Only one pair (0, 1): f=1.0 beats f=10.0 → label 1
        assert data.train_y[0] == pytest.approx(1.0)

    def test_labels_are_binary(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        assert set(data.train_y.tolist()).issubset({0.0, 1.0})

    def test_equal_objective_pair_gets_positive_label(self) -> None:
        arc = _make_archive_with_f([1.0, 1.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive")
        data = _build(ts, arc, None, problem=problem)
        assert data.train_y.tolist() == [1.0]

    def test_dense_space_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        ts = PairwiseComparisonSet(source="archive")
        with pytest.raises(ValueError, match="comparator"):
            _build(ts, arc, None)

    def test_source_population_none_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="population")
        with pytest.raises(ValueError, match="population"):
            _build(ts, arc, None, problem=problem)

    def test_seeded_sampling(self) -> None:
        """A fixed seed produces reproducible sampling."""
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0])
        problem = _make_problem()
        ts1 = PairwiseComparisonSet(source="archive", n_pairs=4)
        ts2 = PairwiseComparisonSet(source="archive", n_pairs=4)
        d1 = _build(ts1, arc, None, problem=problem)
        d2 = _build(ts2, arc, None, problem=problem)
        np.testing.assert_array_equal(d1.train_x, d2.train_x)
        np.testing.assert_array_equal(d1.train_y, d2.train_y)

    def test_no_duplicate_pairs(self) -> None:
        """Each (i, j) pair appears at most once."""
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0])
        problem = _make_problem()
        ts = PairwiseComparisonSet(source="archive", n_pairs=8)
        data = _build(ts, arc, None, problem=problem)
        # Each row in train_x is unique (half-vector x_a or full [x_a, x_b])
        assert len(data.train_x) == len(np.unique(data.train_x, axis=0))


# ===========================================================================
# ReferencePointComparisonSet
# ===========================================================================


class TestReferencePointComparisonSet:
    def test_shape_archive_best(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="archive_best")
        data = _build(ts, arc, None, problem=problem)
        assert data.train_x.shape == (4, DIM)
        assert data.train_y.shape == (4,)

    def test_shape_population_best(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0])
        pop = _make_population_with_cv([0.0, 0.0, 0.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="population_best")
        data = _build(ts, arc, pop, problem=problem)
        assert data.train_x.shape == (3, DIM)
        assert data.train_y.shape == (3,)

    @pytest.mark.parametrize("population_has_ids", [True, False])
    def test_population_reference_with_columns_the_archive_lacks_or_shares(
        self, population_has_ids: bool
    ) -> None:
        identifier = PopulationAttribute("id", np.int64, (), default=-1)
        archive_only = PopulationAttribute("marker", np.float64, (), default=0.0)
        resized = PopulationAttribute("extra", np.float64, (2,), default=0.0)
        archive = Archive([*_ATTRS, identifier, archive_only, resized], 3)
        for index, value in enumerate([1.0, 2.0, 3.0]):
            archive.add(
                x=np.full(DIM, value),
                f=np.array([value]),
                g=np.zeros(0),
                cv=0.0,
                id=index,
            )
        attrs = [*_ATTRS, PopulationAttribute("extra", np.float64, (3,), default=0.0)]
        if population_has_ids:
            attrs.append(identifier)
        population = Population(attrs, 2)
        population.extend(
            {
                "x": np.full((2, DIM), 2.0),
                "f": np.array([[5.0], [2.0]]),
                "g": np.zeros((2, 0)),
                "cv": np.zeros(2),
            }
        )
        data = _build(
            ReferencePointComparisonSet(ref_source="population_best"),
            archive,
            population,
            problem=_make_problem(),
        )
        assert data.train_y.tolist() == [1.0, 1.0, 0.0]

    def test_the_reference_is_a_row_inside_the_bounds(self) -> None:
        inside = PopulationAttribute("in_bounds", np.bool_, (), default=True)
        arc = Archive([*_ATTRS, inside], 4)
        for value in (1.0, 2.0, 3.0, 4.0):
            arc.add(x=np.full(DIM, value), f=np.array([value]), g=np.zeros(0), cv=0.0)
        arc.update_array("in_bounds", np.array([False, False, True, True]))
        ts = ReferencePointComparisonSet(ref_source="archive_best")
        data = _build(ts, arc, None, problem=_make_problem())
        assert data.train_x[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.train_y.tolist() == [1.0, 1.0, 1.0, 0.0]

    def test_labels_are_binary(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="archive_best")
        data = _build(ts, arc, None, problem=problem)
        assert set(data.train_y.tolist()).issubset({0.0, 1.0})

    def test_dense_space_raises(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        ts = ReferencePointComparisonSet(ref_source="archive_best")
        with pytest.raises(ValueError, match="comparator"):
            _build(ts, arc, None)

    def test_population_none_raises_for_population_best(self) -> None:
        arc = _make_archive_with_f([1.0, 2.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="population_best")
        with pytest.raises(ValueError, match="population"):
            _build(ts, arc, None, problem=problem)

    def test_archive_best_reference_gets_label_one(self) -> None:
        """The best archive point dominates itself, so its label must be 1."""
        arc = _make_archive_with_f([1.0, 5.0, 10.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="archive_best")
        data = _build(ts, arc, None, problem=problem)
        # The point with f=1.0 is best (minimization); it equals the reference
        # so compare(...) == 0 → label 1
        assert 1.0 in data.train_y

    def test_default_ref_source(self) -> None:
        ts = ReferencePointComparisonSet()
        assert ts.ref_source == "population_best"

    def test_e2e_global_surrogate_manager(self) -> None:
        """ReferencePointComparisonSet works end-to-end with GlobalSurrogateManager."""
        from saealib.acquisition.mean import MeanPrediction
        from saealib.surrogate.manager import GlobalSurrogateManager
        from saealib.surrogate.sklearn_surrogate import SklearnRFRSurrogate

        arc = _make_archive_with_f([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        pop = _make_population_with_cv([0.0, 0.0, 0.0])
        problem = _make_problem()
        ts = ReferencePointComparisonSet(ref_source="population_best")
        mgr = GlobalSurrogateManager(
            surrogate=SklearnRFRSurrogate(),
            training_set=ts,
        )
        acquisition = MeanPrediction()
        candidates_x = np.random.default_rng(0).uniform(-2.0, 2.0, size=(5, DIM))
        with _standalone(mgr, problem, seed=0):
            prediction = mgr.predict(
                candidates_x,
                arc,
                population=pop,
                comparator=SingleObjectiveComparator(),
            )
        scores = acquisition.evaluate(
            candidates_x,
            prediction,
            arc,
            direction=[1.0],
            **acquisition_call_arguments(),
        ).scores
        assert scores is not None
        assert scores.shape == (5,)
        assert prediction.value.shape == (5, 1)


@pytest.mark.parametrize("n_pairs", (None, 60), ids=("all_pairs", "sampled"))
@pytest.mark.parametrize("best_first", (True, False))
def test_pairwise_labels_do_not_follow_the_row_order(best_first, n_pairs) -> None:
    archive = Archive(_ATTRS, init_capacity=30)
    values = np.arange(30.0) if best_first else np.arange(30.0)[::-1]
    for value in values:
        archive.add(x=np.full(DIM, value), f=np.array([value]), g=np.zeros(0), cv=0.0)
    training_set = PairwiseComparisonSet(source="archive", n_pairs=n_pairs)
    with _standalone(training_set, _make_problem(), seed=0):
        data = training_set.build(archive, None, comparator=SingleObjectiveComparator())
    np.testing.assert_array_equal(
        data.train_y, data.train_x[:, 0] < data.train_x[:, DIM]
    )
    assert 0.3 < data.train_y.mean() < 0.7
    pairs = {tuple(sorted(row)) for row in data.train_x[:, [0, DIM]].tolist()}
    assert len(pairs) == len(data.train_y) == (n_pairs or 435)


def _archive_with_infinite_targets(rows: list[list[float]]) -> Archive:
    arc = Archive(_ATTRS, init_capacity=len(rows) + 2)
    for index, target in enumerate(rows):
        arc.add(
            x=np.array([float(index) * 0.1, 0.0]),
            f=np.array([target[0]], dtype=float),
            cv=0.0,
        )
    return arc


def test_knn_objective_leaves_out_infinite_targets_before_selecting_neighbours() -> (
    None
):
    arc = Archive(_ATTRS, init_capacity=8)
    for x, target in (
        ([0.0, 0.0], 10.0),
        ([0.05, 0.0], np.inf),
        ([0.1, 0.0], 3.0),
        ([5.0, 0.0], 4.0),
    ):
        arc.add(
            x=np.array(x, dtype=float),
            f=np.array([target]),
            cv=0.0,
        )
    training_set = KNNObjectiveSet(2)
    with (
        pytest.warns(
            RuntimeWarning, match="1 rows were left out of surrogate learning"
        ),
        _standalone(training_set, _make_problem(), seed=0),
    ):
        data = training_set.build(arc, None, candidate_x=np.array([0.0, 0.0]))
    assert data.train_x[:, 0].tolist() == [0.0, 0.1]
    assert data.train_y[:, 0].tolist() == [10.0, 3.0]


def test_raw_objective_and_constraint_sets_leave_out_infinite_targets() -> None:
    arc = _archive_with_infinite_targets([[1.0], [np.inf], [2.0], [-np.inf]])
    objective_set = ArchiveObjectiveSet()
    with (
        pytest.warns(
            RuntimeWarning, match="2 rows were left out of surrogate learning"
        ),
        _standalone(objective_set, _make_problem(), seed=0),
    ):
        objective = objective_set.build(arc, None)
    assert objective.train_y[:, 0].tolist() == [1.0, 2.0]

    constrained = Archive(_ATTRS_G, init_capacity=5)
    for index, g in enumerate(([1.0, 0.0], [np.inf, 0.0], [0.0, -np.inf], [2.0, 3.0])):
        constrained.add(
            x=np.array([float(index), 0.0]),
            f=np.array([1.0]),
            g=np.array(g),
            cv=0.0,
        )
    constraint_set = ConstraintObjectiveSet()
    with (
        pytest.warns(
            RuntimeWarning, match="2 rows were left out of surrogate learning"
        ),
        _standalone(constraint_set, _make_problem(), seed=0),
    ):
        constraint = constraint_set.build(constrained, None)
    assert constraint.train_y.tolist() == [[1.0, 0.0], [2.0, 3.0]]


def test_knn_constraint_set_leaves_out_infinite_targets_before_selecting() -> None:
    constrained = Archive(_ATTRS_G, init_capacity=6)
    for index, g in enumerate(
        ([0.0, 0.0], [0.05, 0.0], [0.1, 0.0]),
    ):
        constrained.add(
            x=np.array([index * 0.1, 0.0]),
            f=np.array([1.0]),
            g=np.array([np.inf, 0.0]) if index == 1 else np.array(g),
            cv=0.0,
        )
    training_set = KNNConstraintObjectiveSet(2)
    with (
        pytest.warns(
            RuntimeWarning, match="1 rows were left out of surrogate learning"
        ),
        _standalone(training_set, _make_problem(), seed=0),
    ):
        data = training_set.build(constrained, None, candidate_x=np.array([0.0, 0.0]))
    assert data.train_y[:, 0].tolist() == [0.0, 0.1]
    assert data.train_x[:, 0].tolist() == [0.0, 0.2]


def test_top_k_labels_retain_rows_with_infinite_objectives() -> None:
    arc = Archive(_ATTRS, init_capacity=6)
    for index, target in enumerate([np.inf, 2.0, -np.inf, 4.0]):
        arc.add(
            x=np.array([float(index), 0.5]),
            f=np.array([target]),
            cv=0.0,
        )
    training_set = TopKBipartitionSet(source="archive", top_ratio=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with _standalone(training_set, _make_problem(), seed=0):
            data = training_set.build(arc, None, comparator=SingleObjectiveComparator())
    assert data.train_x.shape[0] == 4
    assert data.train_y.shape == (4,)
    best_row = int(np.flatnonzero(data.train_x[:, 0] == 2.0)[0])
    assert data.train_y[best_row] == 1.0


def test_raw_sets_keep_nan_targets_and_exclude_only_infinite_targets() -> None:
    arc = Archive(_ATTRS, init_capacity=6)
    for index, target in enumerate([1.0, np.nan, np.inf, 4.0]):
        arc.add(
            x=np.array([float(index), 0.5]),
            f=np.array([target]),
            cv=0.0,
        )
    objective_set = ArchiveObjectiveSet()
    with (
        pytest.warns(
            RuntimeWarning, match="1 rows were left out of surrogate learning"
        ),
        _standalone(objective_set, _make_problem(), seed=0),
    ):
        objective = objective_set.build(arc, None)
    assert objective.train_x.shape[0] == 3
    assert objective.train_y[0, 0] == 1.0
    assert np.isnan(objective.train_y[1, 0])
    assert objective.train_y[2, 0] == 4.0

    constrained = Archive(_ATTRS_G, init_capacity=6)
    for index, g in enumerate(([1.0, 0.0], [np.nan, 0.0], [np.inf, 0.0], [4.0, 0.0])):
        constrained.add(
            x=np.array([float(index), 0.5]),
            f=np.array([1.0]),
            g=np.array(g),
            cv=0.0,
        )
    constraint_set = ConstraintObjectiveSet()
    with (
        pytest.warns(
            RuntimeWarning, match="1 rows were left out of surrogate learning"
        ),
        _standalone(constraint_set, _make_problem(), seed=0),
    ):
        constraint = constraint_set.build(constrained, None)
    assert constraint.train_x.shape[0] == 3
    assert np.isnan(constraint.train_y[1, 0])
    assert constraint.train_y[:, 0][[0, 2]].tolist() == [1.0, 4.0]


def test_knn_constraint_set_keeps_nan_targets_and_excludes_only_infinite() -> None:
    constrained = Archive(_ATTRS_G, init_capacity=6)
    for index, g0 in enumerate([0.0, np.nan, np.inf, 0.2]):
        constrained.add(
            x=np.array([index * 0.1, 0.0]),
            f=np.array([1.0]),
            g=np.array([g0, 0.0]),
            cv=0.0,
        )
    training_set = KNNConstraintObjectiveSet(3)
    with (
        pytest.warns(
            RuntimeWarning, match="1 rows were left out of surrogate learning"
        ),
        _standalone(training_set, _make_problem(), seed=0),
    ):
        data = training_set.build(constrained, None, candidate_x=np.array([0.0, 0.0]))
    np.testing.assert_allclose(data.train_x[:, 0], [0.0, 0.1, 0.3])
    assert np.isnan(data.train_y[1, 0])


def test_constraint_training_sets_exclude_computed_columns() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.sum(x**2, axis=1, keepdims=True)
    g = np.column_stack([100.0 + np.arange(4.0), -1000.0 - np.arange(4.0)])
    archive = _archive(x, f=f, g=g)

    all_rows = ConstraintObjectiveSet()
    with standalone(all_rows, problem=problem, rng=np.random.default_rng(10)) as bound:
        data = bound.build(archive, None)
    assert data.train_y.shape == (4, 1)
    np.testing.assert_array_equal(data.train_y[:, 0], g[:, 0])

    nearest = KNNConstraintObjectiveSet(2)
    with standalone(nearest, problem=problem, rng=np.random.default_rng(11)) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros((1, 2)))
    assert data.train_y.shape == (2, 1)
    assert np.all(np.isin(data.train_y[:, 0], g[:, 0]))

    computed_only = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            EqualityConstraint(lambda x: float(x[0]), computed=True),
        ],
    )
    computed_archive = _archive(x, f=f, g=g[:, :1])
    for training_set in (ConstraintObjectiveSet(), KNNConstraintObjectiveSet(2)):
        with (
            standalone(
                training_set, problem=computed_only, rng=np.random.default_rng(12)
            ) as bound,
            pytest.raises(ValidationError, match="computed"),
        ):
            bound.build(computed_archive, None, candidate_x=np.zeros((1, 2)))

    classified_problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), tolerance=0.0, computed=True),
        ],
    )
    classified_archive = _archive(
        x[:2],
        f=f[:2],
        g=np.array([[-1.0, 0.0], [-1.0, 1.0]]),
    )
    classification = FeasibilityClassificationSet()
    with standalone(
        classification, problem=classified_problem, rng=np.random.default_rng(13)
    ) as bound:
        data = bound.build(classified_archive, None)
    np.testing.assert_array_equal(data.train_y, [1.0, 0.0])


def test_knn_constraint_training_set_keeps_learned_columns_for_subclass_archive() -> (
    None
):
    class SubclassArchive(Archive):
        pass

    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (2,)),
        PopulationAttribute("cv", np.float64, ()),
    ]
    archive = SubclassArchive(attrs, init_capacity=8)
    for index in range(4):
        archive.add(
            x=np.array([0.5 * index, 0.0]),
            f=np.array([float(index)]),
            g=np.array([float(index), 100.0 + index]),
            cv=0.0,
        )
    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0])),
            EqualityConstraint(lambda x: float(x[1]), computed=True),
        ],
    )
    training_set = KNNConstraintObjectiveSet(2).with_transform(x=None)
    with standalone(
        training_set, problem=problem, rng=np.random.default_rng(38)
    ) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros(2))
    assert data.train_y.shape == (2, 1)
    assert set(data.train_y[:, 0].tolist()).issubset({0.0, 1.0, 2.0, 3.0})
    assert not np.any(data.train_y >= 100.0)


def test_training_sets_keep_all_columns_when_constraint_count_differs() -> None:
    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    g = np.column_stack([np.arange(4.0), 10.0 + np.arange(4.0)])
    archive = _archive(x, f=np.zeros((4, 1)), g=g)
    training_set = KNNConstraintObjectiveSet(2)
    with standalone(
        training_set, problem=problem, rng=np.random.default_rng(39)
    ) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros(2))
    assert data.train_y.shape == (2, 2)
    assert set(data.train_y[:, 0].tolist()).issubset(set(g[:, 0].tolist()))
    assert set(data.train_y[:, 1].tolist()).issubset(set(g[:, 1].tolist()))


def test_knn_training_set_returns_empty_data_for_empty_archive() -> None:
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
    ]
    archive = Archive(attrs, init_capacity=4)
    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    training_set = KNNObjectiveSet(2)
    with standalone(
        training_set, problem=problem, rng=np.random.default_rng(40)
    ) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros(2))
    assert data.train_x.shape == (0, 2)
    assert data.train_y.shape == (0, 1)


def test_knn_training_set_drops_all_infinite_objective_rows() -> None:
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    archive = archive_from_rows(x, f=np.full((4, 1), np.inf))
    problem = Problem(
        lambda x: 0.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    training_set = KNNObjectiveSet(2)
    with standalone(
        training_set, problem=problem, rng=np.random.default_rng(41)
    ) as bound:
        data = bound.build(archive, None, candidate_x=np.zeros(2))
    assert data.train_x.shape == (0, 2)
    assert data.train_y.shape == (0, 1)


def _archive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> Any:
    return archive_from_rows(x, f=f, g=g)
