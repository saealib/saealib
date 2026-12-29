"""Prediction targets, row selectors, fit scopes, and array calculations."""

from __future__ import annotations

from typing import Any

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

from saealib import ConfigurationError, ValidationError, standalone
from saealib.component import roles_of
from saealib.surrogate import (
    AllRows,
    Data,
    FitScope,
    NearestRows,
    PerCandidate,
    PopulationRows,
    PredictionTarget,
    RowSelector,
    Shared,
    SingleSurrogateManager,
)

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
    import saealib.surrogate.learning as learning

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
        assert not hasattr(learning, name), name
