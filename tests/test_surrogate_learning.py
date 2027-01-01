"""Prediction targets, row selectors, fit scopes, and array calculations."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    AlternatingGroups,
    IndependentRecordingModel,
    OverridingFitModel,
    PenalizedTarget,
    RecordingScaledModel,
    ReverseRows,
    archive_with_columns,
    mixed_direction_problem,
    sample_rows,
    selection_data,
)
from _support.problems import (
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.surrogate_integration import MixedEncoder

from saealib import (
    ConfigurationError,
    EqualityConstraint,
    IndividualBasedStrategy,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    RegressionSurrogate,
    SurrogatePrediction,
    ValidationError,
    max_fe,
    standalone,
)
from saealib.component import roles_of
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate.fit_scope import (
    FitScope,
    PerCandidate,
    Shared,
)
from saealib.surrogate.manager import SingleSurrogateManager
from saealib.surrogate.rows import (
    AllRows,
    NearestRows,
    PopulationRows,
    RowSelector,
)
from saealib.surrogate.training_set import (
    Data,
    PredictionTarget,
)
from saealib.transform import (
    BoundsScaling,
    StandardScaling,
)
from saealib.variables import CategoricalVariable, ContinuousVariable, IntegerVariable

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 2.0]])


def test_data_refuses_writes_and_reports_available_names() -> None:
    original = np.arange(4.0)
    data = Data(x=original, label="rows")

    assert data.label == "rows"
    assert data.x.flags.writeable is False
    with pytest.raises(ValueError):
        data.x.setflags(write=True)
    with pytest.raises(AttributeError, match="data is read-only"):
        data.x = np.zeros(4)
    with pytest.raises(AttributeError, match="data is read-only"):
        del data.x
    with pytest.raises(AttributeError) as missing:
        data.rows
    assert "available: label, x" in str(missing.value)
    with pytest.raises(AttributeError):
        data.__missing_dunder__


def test_data_read_only_handles_none_and_non_buffer_values() -> None:
    labels = np.array(["a", "b"], dtype=object)
    data = Data(labels=labels, missing=None)
    assert data.missing is None
    assert data.labels.flags.writeable is False
    with pytest.raises(ValueError):
        data.labels.setflags(write=True)


def test_distances_computes_euclidean_rows_and_refuses_shape_mismatch() -> None:
    seen: list[np.ndarray] = []
    errors: list[str] = []

    class CaptureRows(RowSelector):
        def select(self, data: Data) -> np.ndarray:
            seen.append(np.array(data.distances(np.array([[0.0, 0.0], [1.0, 2.0]]))))
            try:
                data.distances(np.zeros((1, 3)))
            except ValidationError as error:
                errors.append(str(error))
            return np.arange(len(data.x), dtype=np.intp)

    archive = archive_from_rows(X, f=np.zeros((4, 1)))
    rows = CaptureRows().with_transform(x=None)
    manager = SingleSurrogateManager(
        RecordingScaledModel(), targets=["f"], rows=rows, fit_scope="shared"
    )
    with standalone(
        manager,
        problem=multi_objective_sphere_problem(1),
        rng=np.random.default_rng(0),
    ):
        manager.fit(archive)
    result = seen[0]
    np.testing.assert_allclose(result[0], [0.0, 1.0, 2.0, np.sqrt(8.0)])
    np.testing.assert_allclose(result[1], [np.sqrt(5.0), 2.0, 1.0, 1.0])
    assert errors and "width differs" in errors[0]


def test_nearest_preserves_tie_order_for_one_point_and_unions_multiple_points() -> None:
    def data_with(matrix: np.ndarray) -> Data:
        return Data(
            x=X,
            distances=lambda points: matrix,
            candidates=np.array([[0.0, 0.5]]),
            population_x=None,
        )

    one = np.array([[0.5, 0.5, 0.1, 0.1]])
    np.testing.assert_array_equal(NearestRows(2).select(data_with(one)), [2, 3])
    many = np.array([[0.1, 0.4, 0.2], [0.9, 0.1, 0.8]])
    np.testing.assert_array_equal(NearestRows(2).select(data_with(many)), [0, 1, 2])
    assert NearestRows(0).select(data_with(many)).size == 0
    assert (
        NearestRows(2)
        .select(
            Data(
                x=np.zeros((3, 2)),
                distances=lambda points: np.empty((0, 3)),
                candidates=np.array([[0.0, 0.0]]),
                population_x=None,
            )
        )
        .size
        == 0
    )
    with pytest.raises(ValidationError):
        NearestRows(1).select(data_with(np.array([0.1, 0.2])))
    with pytest.raises(ValidationError):
        NearestRows(-1)
    with pytest.raises(ValidationError):
        NearestRows(1).select(
            Data(x=X, distances=lambda points: np.empty((1, 4)), candidates=None)
        )


def test_split_groups_columns_by_usable_mask_or_intersects_rows() -> None:
    problem = multi_objective_sphere_problem(2)

    def seen_targets(values: np.ndarray, model: Any, seed: int) -> list[np.ndarray]:
        archive = archive_with_columns(X, values)
        manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
        with standalone(manager, problem=problem, rng=np.random.default_rng(seed)):
            manager.fit(archive)
        return model.seen_y

    same_mask = np.array([[1.0, 10.0], [np.nan, np.nan], [3.0, 30.0], [np.nan, np.nan]])
    independent = IndependentRecordingModel()
    seen = seen_targets(same_mask, independent, 1)
    assert len(seen) == 1 and seen[0].shape == (2, 2)

    different_mask = np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, 30.0], [4.0, np.inf]])
    independent = IndependentRecordingModel()
    seen = seen_targets(different_mask, independent, 2)
    assert [item.shape for item in seen] == [(3, 1), (3, 1)]

    grouped = OverridingFitModel()
    seen = seen_targets(different_mask, grouped, 3)
    assert len(seen) == 1 and seen[0].shape == (2, 2)


def test_checked_groups_uses_equal_labels_in_first_seen_order() -> None:
    class FixedGroups(FitScope):
        def __init__(self, labels: Any) -> None:
            self.labels = labels

        def groups(self, data: Data) -> np.ndarray:
            del data
            return self.labels

    class CandidateRecorder(RowSelector):
        def __init__(self) -> None:
            self.seen: list[np.ndarray] = []

        def select(self, data: Data) -> np.ndarray:
            self.seen.append(np.array(data.candidates, copy=True))
            return np.arange(len(data.x), dtype=np.intp)

    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X, np.zeros((4, 1)))
    rows = CandidateRecorder()
    manager = SingleSurrogateManager(
        RecordingScaledModel(),
        targets=["f"],
        rows=rows,
        fit_scope=FixedGroups(np.array([5, 5, -1, 5, 2])),
    )
    q = np.column_stack([np.arange(5.0), np.arange(5.0)])
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        manager.predict(q, archive, refit=True)
    groups = [seen[:, 0].tolist() for seen in rows.seen]
    assert groups == [[0.0, 1.0, 3.0], [2.0], [4.0]]

    for labels in (
        np.array([0, 1]),
        np.array([[0, 1, 2]], dtype=int),
        np.array([0.0, np.nan, np.nan]),
        np.array([0.0, np.nan, 1.0], dtype=object),
        np.array([0.0, complex(np.nan, 0.0), 1.0]),
        ["nan", np.nan, 0.0],
    ):
        bad = SingleSurrogateManager(
            RecordingScaledModel(),
            targets=["f"],
            rows=AllRows(),
            fit_scope=FixedGroups(labels),
        )
        with (
            standalone(bad, problem=problem, rng=np.random.default_rng(5)),
            pytest.raises(ValidationError, match=r"groups\(\) must return"),
        ):
            bad.predict(np.zeros((3, 2)), archive, refit=True)

    empty = SingleSurrogateManager(
        RecordingScaledModel(),
        targets=["f"],
        rows=AllRows(),
        fit_scope=FixedGroups(np.array([], dtype=float)),
    )
    with standalone(empty, problem=problem, rng=np.random.default_rng(6)):
        result = empty.predict(np.empty((0, 2)), archive, refit=True)
    assert result.value.shape == (0, 1)


def test_checked_rows_accepts_unique_in_range_rows_and_refuses_the_rest() -> None:
    class FixedRows(RowSelector):
        def __init__(self, rows: Any) -> None:
            self.rows = rows

        def select(self, data: Data) -> Any:
            del data
            return self.rows

    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X[:3], np.zeros((3, 1)))
    model = RecordingScaledModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=FixedRows([2, 0]), fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(7)):
        manager.fit(archive)
    np.testing.assert_array_equal(model.seen_x[0], X[:3][[2, 0]])

    for bad in ([0, 0], [3], [-1], [0.5], [True], [[0]]):
        rejected = SingleSurrogateManager(
            RecordingScaledModel(),
            targets=["f"],
            rows=FixedRows(bad),
            fit_scope=Shared(),
        )
        with (
            standalone(rejected, problem=problem, rng=np.random.default_rng(8)),
            pytest.raises(ValidationError, match=r"select\(\) must return"),
        ):
            rejected.fit(archive)


def test_bundled_targets_read_the_selected_rows_and_report_means() -> None:
    rows = sample_rows()
    data = Data(rows=rows)
    np.testing.assert_array_equal(PenalizedTarget().values(data), [41.0, 52.0, 63.0])

    mixed = mixed_direction_problem()
    objective_archive = archive_with_columns(X[:3], rows.f)
    objective_manager = SingleSurrogateManager(
        RecordingScaledModel(), targets=["f"], rows=AllRows(), fit_scope=Shared()
    )
    with standalone(objective_manager, problem=mixed, rng=np.random.default_rng(9)):
        prediction = objective_manager.predict(
            np.zeros((1, 2)), objective_archive, refit=True
        )
    np.testing.assert_allclose(prediction.channels["objective"].value[0], [2.0, 20.0])

    constrained = optional_constraint_sphere_problem(constrained=True)
    constraint_archive = archive_from_rows(X[:3], f=rows.f[:, :1], g=rows.g)
    constraint_manager = SingleSurrogateManager(
        RecordingScaledModel(), targets=["f", "g"], rows=AllRows(), fit_scope=Shared()
    )
    with standalone(
        constraint_manager, problem=constrained, rng=np.random.default_rng(10)
    ):
        constraint_prediction = constraint_manager.predict(
            np.zeros((1, 2)), constraint_archive, refit=True
        )
    np.testing.assert_allclose(
        constraint_prediction.channels["constraint"].value[0], [5.0]
    )


def test_row_selectors_choose_sources_and_rows_without_hard_coded_names() -> None:
    rows = sample_rows()
    data = selection_data(X, rows=rows)
    assert RowSelector().source(data) == "archive"
    np.testing.assert_array_equal(AllRows().select(data), [0, 1, 2, 3])
    np.testing.assert_array_equal(ReverseRows().select(data), [3, 2, 1, 0])
    assert PopulationRows().source(data) == "population"
    with pytest.raises(ValidationError):
        PopulationRows().source(Data(population=None))


def test_nearest_rows_centres_on_candidates_or_population() -> None:
    around_candidates = NearestRows(2)
    assert around_candidates.needs_candidates is True
    explicit_candidates = NearestRows(2, around="candidate")
    assert explicit_candidates.needs_candidates is True
    data = selection_data(
        X,
        candidates=np.array([[0.0, 0.0], [2.0, 2.0]]),
        population_x=np.array([[0.0, 0.0]]),
    )
    np.testing.assert_array_equal(around_candidates.select(data), [0, 1, 2, 3])
    np.testing.assert_array_equal(explicit_candidates.select(data), [0, 1, 2, 3])
    around_population = NearestRows(1, around="population")
    assert around_population.needs_candidates is False
    np.testing.assert_array_equal(around_population.select(data), [0])
    with pytest.raises(ValidationError):
        NearestRows(2).select(selection_data(X, candidates=None))
    with pytest.raises(ValidationError):
        around_population.select(selection_data(X, population_x=None))
    with pytest.raises(ValidationError):
        NearestRows(2, around="archive")
    with pytest.raises(ValidationError):
        NearestRows(-1)


def test_fit_scopes_split_candidates_and_refuse_missing_candidates() -> None:
    candidates = np.arange(6.0).reshape(3, 2)
    data = Data(candidates=candidates)
    np.testing.assert_array_equal(Shared().groups(data), [0, 0, 0])
    np.testing.assert_array_equal(PerCandidate().groups(data), [0, 1, 2])
    np.testing.assert_array_equal(AlternatingGroups().groups(data), [0, 1, 0])
    for scope in (Shared(), PerCandidate()):
        with pytest.raises(ValidationError):
            scope.groups(Data(candidates=None))


def test_roles_cover_the_three_component_kinds_and_refuse_changed_signatures() -> None:
    target_roles = [
        (r.name, [m.name for m in r.methods]) for r in roles_of(PredictionTarget)
    ]
    assert target_roles == [("prediction_target", ["values"])]
    assert [(r.name, [m.name for m in r.methods]) for r in roles_of(NearestRows)] == [
        ("row_selector", ["source", "select"])
    ]
    assert [(r.name, [m.name for m in r.methods]) for r in roles_of(Shared)] == [
        ("fit_scope", ["groups"])
    ]
    namespace: dict[str, Any] = {
        "PredictionTarget": PredictionTarget,
        "Data": Data,
        "np": np,
    }
    with pytest.raises(ConfigurationError) as refused:
        exec(
            "class BadTarget(PredictionTarget):\n"
            "    def values(self, wrong: Data) -> np.ndarray:\n"
            "        return np.zeros(0)\n",
            namespace,
        )
    assert refused.value.code == "role_signature_mismatch"


def test_learning_helpers_are_private_and_state_names_are_not_reimported() -> None:
    import saealib.surrogate.fit_scope as fit_scope_module
    import saealib.surrogate.rows as rows_module
    import saealib.surrogate.training_set as training_set_module

    for module in (rows_module, fit_scope_module, training_set_module):
        for name in (
            "readonly",
            "distances",
            "nearest",
            "split",
            "checked_groups",
            "checked_rows",
            "_Learned",
            "_take_state",
            "_with_state",
        ):
            assert not hasattr(module, name), (module.__name__, name)


class _LowestObjectiveRows(RowSelector):
    def __init__(self, k: int) -> None:
        self.k = k
        self.seen_f: list[np.ndarray] = []
        self.distances: Any = None

    def select(self, data: Data) -> np.ndarray:
        self.seen_f.append(np.array(data.f, copy=True))
        self.distances = data.distances
        order = np.argsort(data.f[:, 0], kind="stable")
        return order[: min(self.k, len(order))].astype(np.intp)


def test_row_selector_receives_objective_values() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])
    archive = _archive(x, f=f, g=g)
    rows = _LowestObjectiveRows(2)
    model = RecordingModel()
    manager = SingleSurrogateManager(
        model, targets=["f"], rows=rows, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
        manager.fit(archive)
    assert rows.seen_f
    np.testing.assert_array_equal(rows.seen_f[-1], f)
    assert manager.rows is rows
    assert rows.distances is not None
    assert rows.distances(np.array([[0.0, 0.0]])).shape == (1, 4)


def test_row_selector_f_aligns_with_selected_rows() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])
    archive = _archive(x, f=f, g=g)
    seen_x: list[np.ndarray] = []
    seen_y: list[np.ndarray] = []

    class RecordingX(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            seen_x.append(np.array(train_x, copy=True))
            seen_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, 1)))

    manager = SingleSurrogateManager(
        RecordingX(),
        targets=["f"],
        rows=_LowestObjectiveRows(2),
        fit_scope=Shared(),
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        manager.fit(archive)
    np.testing.assert_array_equal(seen_x[-1], x[[1, 3]])
    np.testing.assert_array_equal(seen_y[-1], f[[1, 3]])


class _DistanceRecorder(RowSelector):
    def __init__(self) -> None:
        self.seen: list[float] = []
        self.seen_f: list[np.ndarray] = []

    def select(self, data: Data) -> np.ndarray:
        points = np.asarray(data.candidates, dtype=float)
        self.seen.append(float(np.max(data.distances(points))))
        self.seen_f.append(np.array(data.f, copy=True))
        return np.arange(len(data.x), dtype=np.intp)


class _InnerRows(_DistanceRecorder):
    pass


class _OuterRows(_DistanceRecorder):
    def __init__(self, inner: _InnerRows) -> None:
        super().__init__()
        self.inner = inner

    def select(self, data: Data) -> np.ndarray:
        super().select(data)
        return self.inner.select(data)


def _expected_distance(
    rows: np.ndarray,
    points: np.ndarray,
    step: Any,
    bounds: tuple[np.ndarray, np.ndarray],
) -> float:
    shift, width = step.fit(rows, bounds if isinstance(step, BoundsScaling) else None)
    shifted_rows = (rows - shift) / width
    shifted_points = (points - shift) / width
    distances = np.linalg.norm(
        shifted_points[:, None, :] - shifted_rows[None, :, :], axis=2
    )
    return float(np.max(distances))


def test_nested_row_selectors_keep_their_own_x_and_f_transforms() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1000.0],
    )
    x = np.array([[0.0, 0.0], [0.3, 200.0], [0.7, 800.0], [1.0, 1000.0]])
    f = np.sum(x**2, axis=1, keepdims=True)
    archive = archive_from_rows(x, f=f)
    query = np.array([[0.2, 250.0], [0.8, 700.0]])
    inner = _InnerRows().with_transform(x=BoundsScaling(), f=None)
    outer = _OuterRows(inner).with_transform(x=StandardScaling(), f=StandardScaling())
    manager = SingleSurrogateManager(
        RecordingModel(),
        targets=["f"],
        rows=outer,
        fit_scope="candidate",
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        manager.predict(query, archive, refit=True)
    raw = _expected_distance(
        x,
        query,
        type(
            "Raw", (), {"fit": lambda self, values, bounds: (np.zeros(2), np.ones(2))}
        )(),
        (problem.lb, problem.ub),
    )
    expected_outer = _expected_distance(
        x, query, StandardScaling(), (problem.lb, problem.ub)
    )
    expected_inner = _expected_distance(
        x, query, BoundsScaling(), (problem.lb, problem.ub)
    )
    assert outer.seen and inner.seen
    assert outer.seen[0] == pytest.approx(expected_outer)
    assert inner.seen[0] == pytest.approx(expected_inner)
    assert outer.seen[0] > expected_inner
    assert outer.seen[0] < raw
    expected_f = (f - f.mean(axis=0)) / f.std(axis=0)
    np.testing.assert_allclose(outer.seen_f[-1], expected_f)
    np.testing.assert_array_equal(inner.seen_f[-1], f)

    optimizer = _manager_optimizer(problem, manager)
    _, diagnostics = preparation_diagnostics(optimizer, problem)
    selected = [
        item.message for item in diagnostics if item.code == "transform_selected"
    ]
    assert selected
    assert "rows.inner" in selected[0]
    assert "rows: x = StandardScaling()" in selected[0]
    assert "rows: f = StandardScaling()" in selected[0]


def test_row_selector_receives_multiobjective_and_filtered_objectives() -> None:
    problem = Problem(
        lambda x: np.asarray(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.column_stack([np.sum(x**2, axis=1), np.sum((x - 1.0) ** 2, axis=1)])
    archive = archive_with_columns(x, f)

    class SecondObjectiveRows(RowSelector):
        def __init__(self) -> None:
            self.seen_f: list[np.ndarray] = []
            self.seen_x: list[np.ndarray] = []

        def select(self, data: Data) -> np.ndarray:
            self.seen_f.append(np.array(data.f, copy=True))
            self.seen_x.append(np.array(data.x, copy=True))
            return np.argsort(data.f[:, 1], kind="stable")[:2].astype(np.intp)

    seen_x: list[np.ndarray] = []
    seen_y: list[np.ndarray] = []

    class RecordingX(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            seen_x.append(np.array(train_x, copy=True))
            seen_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, self.columns)))

        @property
        def columns(self) -> int:
            return len(seen_y[-1]) if seen_y else 1

    rows = SecondObjectiveRows()
    manager = SingleSurrogateManager(
        RecordingX(), targets=["f"], rows=rows, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(18)):
        manager.fit(archive)
    expected_order = np.argsort(f[:, 1], kind="stable")[:2]
    np.testing.assert_array_equal(rows.seen_f[-1], f)
    np.testing.assert_array_equal(rows.seen_x[-1], x)
    np.testing.assert_array_equal(seen_x[-1], x[expected_order])
    np.testing.assert_array_equal(seen_y[-1], f[expected_order])

    filtered_problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    filtered_f = np.array([[1.0], [np.nan], [3.0], [4.0]])
    filtered_archive = archive_from_rows(x, f=filtered_f)

    class FixedRowsWithRecords(RowSelector):
        def __init__(self) -> None:
            self.seen_x: list[np.ndarray] = []
            self.seen_f: list[np.ndarray] = []

        def select(self, data: Data) -> np.ndarray:
            self.seen_x.append(np.array(data.x, copy=True))
            self.seen_f.append(np.array(data.f, copy=True))
            return np.array([2, 0], dtype=np.intp)

    filtered_rows = FixedRowsWithRecords()
    filtered_x: list[np.ndarray] = []
    filtered_y: list[np.ndarray] = []

    class FilteredRecording(RegressionSurrogate):
        default_transform: ClassVar = {"x": None, "f": None}

        def fit(self, train_x: Any, train_y: Any) -> None:
            filtered_x.append(np.array(train_x, copy=True))
            filtered_y.append(np.array(train_y, copy=True))

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(np.zeros((rows, 1)))

    filtered_manager = SingleSurrogateManager(
        FilteredRecording(),
        targets=["f"],
        rows=filtered_rows,
        fit_scope=Shared(),
    )
    with standalone(
        filtered_manager, problem=filtered_problem, rng=np.random.default_rng(19)
    ):
        filtered_manager.fit(filtered_archive)
    np.testing.assert_array_equal(filtered_rows.seen_x[-1], x[[0, 2, 3]])
    np.testing.assert_array_equal(
        filtered_rows.seen_f[-1], np.array([[1.0], [3.0], [4.0]])
    )
    np.testing.assert_array_equal(filtered_x[-1], x[[3, 0]])
    np.testing.assert_array_equal(filtered_y[-1], np.array([[4.0], [1.0]]))


def test_row_selector_source_without_objective_column_sees_empty_objectives() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([[4.0], [1.0], [3.0], [2.0]])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])

    class Collection:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.schema = {"x": None, "g": None}
            if mode == "raise":
                self.schema["f"] = None

        def __len__(self) -> int:
            return len(x)

        def get_array(self, name: str) -> np.ndarray:
            if name == "x":
                return x
            if name == "g":
                return g
            if name == "f":
                raise KeyError("f")
            raise AssertionError(name)

    class SourceSelector(RowSelector):
        def __init__(self, source: Collection) -> None:
            self._source = source
            self.seen_f: list[np.ndarray] = []

        def source(self, data: Data) -> Any:
            del data
            return self._source

        def select(self, data: Data) -> np.ndarray:
            self.seen_f.append(np.array(data.f, copy=True))
            return np.arange(len(data.x), dtype=np.intp)

    for mode in ("missing", "raise"):
        selector = SourceSelector(Collection(mode))
        model = RecordingModel()
        manager = SingleSurrogateManager(
            model, targets=["g"], rows=selector, fit_scope=Shared()
        )
        with standalone(manager, problem=problem, rng=np.random.default_rng(33)):
            manager.fit(_archive(x, f=f, g=g))
        assert selector.seen_f[-1].shape == (4, 0)
        assert model.columns == 1


def test_row_selector_source_reads_one_dimensional_objectives() -> None:
    problem = _constrained_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    f = np.array([4.0, 1.0, 3.0, 2.0])
    g = np.array([[1.0], [0.0], [0.0], [-1.0]])

    class Collection:
        schema: ClassVar[dict[str, Any]] = {"x": None, "f": None, "g": None}

        def __len__(self) -> int:
            return len(x)

        def get_array(self, name: str) -> np.ndarray:
            if name == "x":
                return x
            if name == "f":
                return f
            if name == "g":
                return g
            raise AssertionError(name)

    class SourceSelector(RowSelector):
        def __init__(self, source: Collection) -> None:
            self._source = source
            self.seen_f: list[np.ndarray] = []

        def source(self, data: Data) -> Any:
            del data
            return self._source

        def select(self, data: Data) -> np.ndarray:
            self.seen_f.append(np.array(data.f, copy=True))
            return np.arange(len(data.x), dtype=np.intp)

    selector = SourceSelector(Collection())
    manager = SingleSurrogateManager(
        RecordingModel(), targets=["g"], rows=selector, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(34)):
        manager.fit(_archive(x, f=f[:, None], g=g))
    np.testing.assert_array_equal(selector.seen_f[-1], f[:, None])


def test_row_selector_source_without_getter_learns_no_computed_columns() -> None:
    problem = Problem(
        lambda x: float(x[0] + x[1]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(0, 2),
            CategoricalVariable(["a", "b"]),
        ],
        constraints=[
            EqualityConstraint(lambda x: float(x[0] - x[1]), computed=True),
        ],
    )
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    archive = _archive(
        x,
        f=(x[:, 0] + x[:, 1])[:, None],
        g=(x[:, 0] - x[:, 1])[:, None],
    )

    class GenomeRows:
        def __init__(self, genomes: Any) -> None:
            self.genomes = genomes

        def __len__(self) -> int:
            return len(self.genomes)

    class GenomeOnlySelector(RowSelector):
        def __init__(self, genomes: Any) -> None:
            self.genomes = genomes
            self.source_calls = 0

        def source(self, data: Data) -> Any:
            del data
            self.source_calls += 1
            return GenomeRows(self.genomes)

        def select(self, data: Data) -> np.ndarray:
            return np.arange(len(data.x), dtype=np.intp)

    selector = GenomeOnlySelector(archive.genomes)
    model = RecordingModel()
    manager = SingleSurrogateManager(
        model, targets=["g"], rows=selector, fit_scope=Shared()
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(35)):
        manager.fit(archive, feature_encoder=MixedEncoder())
    assert selector.source_calls == 1
    assert model.columns == 0


def test_row_selector_f_transform_ignores_missing_objective_values() -> None:
    problem = _constrained_problem()

    class RecordingSelector(RowSelector):
        def __init__(self) -> None:
            self.has_f: bool | None = None
            self.distance_shape: tuple[int, ...] | None = None

        def select(self, data: Data) -> np.ndarray:
            self.has_f = hasattr(data, "f")
            self.distance_shape = tuple(np.shape(data.distances(np.zeros((1, 2)))))
            return np.arange(len(data.x), dtype=np.intp)

    selector = RecordingSelector().with_transform(f=StandardScaling())
    rows = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(selector, problem=problem, rng=np.random.default_rng(42)) as bound:
        chosen = bound.select(Data(x=rows, candidates=None))
    np.testing.assert_array_equal(chosen, [0, 1])
    assert selector.has_f is False
    assert selector.distance_shape == (1, 2)


def test_row_selector_f_transform_keeps_nonfinite_objectives() -> None:
    problem = _constrained_problem()

    class RecordingSelector(RowSelector):
        def __init__(self) -> None:
            self.seen_f: np.ndarray | None = None

        def select(self, data: Data) -> np.ndarray:
            self.seen_f = np.array(data.f, copy=True)
            return np.arange(len(data.x), dtype=np.intp)

    selector = RecordingSelector().with_transform(f=StandardScaling())
    rows = np.array([[0.0, 0.0], [1.0, 1.0]])
    values = np.full((2, 1), np.nan)
    with standalone(selector, problem=problem, rng=np.random.default_rng(43)) as bound:
        bound.select(Data(x=rows, f=values, candidates=None))
    assert selector.seen_f is not None
    assert np.isnan(selector.seen_f).all()


def _constrained_problem() -> Problem:
    return Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )


def _archive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> Any:
    return archive_from_rows(x, f=f, g=g)


def _manager_optimizer(problem: Problem, manager: Any) -> Optimizer:
    return Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5, surrogate_manager=manager),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(14),
    )


class RecordingModel(RegressionSurrogate):
    default_transform: ClassVar = {"x": None, "f": None}

    def __init__(self) -> None:
        self.columns = 0
        self.mean = np.zeros((1, 1))

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        self.columns = values.shape[1]
        self.mean = values.mean(axis=0, keepdims=True)

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.tile(self.mean, (rows, 1)))
