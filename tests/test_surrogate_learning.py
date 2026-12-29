"""Prediction targets, row selectors, fit scopes, and array calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.learning_fixtures import (
    AlternatingGroups,
    PenalizedTarget,
    ReverseRows,
    mixed_direction_problem,
    sample_rows,
    selection_data,
)

from saealib import ConfigurationError, ValidationError, standalone
from saealib.component import roles_of
from saealib.surrogate import (
    AllRows,
    Data,
    F,
    G,
    NearestRows,
    PerCandidate,
    PopulationRows,
    PredictionTarget,
    RowSelector,
    Shared,
)
from saealib.surrogate.learning import (
    checked_groups,
    checked_rows,
    distances,
    nearest,
    readonly,
    split,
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


def test_readonly_handles_none_and_non_buffer_values() -> None:
    assert readonly(None) is None
    labels = np.array(["a", "b"], dtype=object)
    frozen = readonly(labels)
    assert frozen is not None
    assert frozen.flags.writeable is False
    with pytest.raises(ValueError):
        frozen.setflags(write=True)


def test_distances_computes_euclidean_rows_and_refuses_shape_mismatch() -> None:
    result = distances(X, np.array([[0.0, 0.0], [1.0, 2.0]]))
    np.testing.assert_allclose(result[0], [0.0, 1.0, 2.0, np.sqrt(8.0)])
    np.testing.assert_allclose(result[1], [np.sqrt(5.0), 2.0, np.sqrt(1.0), 1.0])
    assert distances(X, np.empty((0, 2))).shape == (0, 4)
    with pytest.raises(ValidationError):
        distances(X, np.zeros((2, 3)))
    with pytest.raises(ValidationError):
        distances(np.zeros(2), np.zeros((1, 2)))


def test_nearest_preserves_tie_order_for_one_point_and_unions_multiple_points() -> None:
    one = np.array([[0.5, 0.5, 0.1, 0.1]])
    np.testing.assert_array_equal(nearest(one, 2), [2, 3])
    many = np.array([[0.1, 0.4, 0.2], [0.9, 0.1, 0.8]])
    np.testing.assert_array_equal(nearest(many, 2), [0, 1, 2])
    assert nearest(many, 0).size == 0
    assert nearest(np.empty((0, 3)), 2).size == 0
    with pytest.raises(ValidationError):
        nearest(np.array([0.1, 0.2]), 1)
    with pytest.raises(ValidationError):
        nearest(many, -1)


def test_split_groups_columns_by_usable_mask_or_intersects_rows() -> None:
    usable = np.array([[True, False, True], [False, False, True], [True, True, False]])
    independent = split(usable, False)
    assert [cols for cols, _ in independent] == [[0], [1], [2]]
    shared = split(usable, True)
    assert [cols for cols, _ in shared] == [[0, 1, 2]]
    np.testing.assert_array_equal(shared[0][1], [False, False, False])

    same = np.array([[True, True, False], [False, False, False]])
    grouped = split(same, False)
    assert [cols for cols, _ in grouped] == [[0, 1], [2]]
    np.testing.assert_array_equal(grouped[0][1], [True, False])
    np.testing.assert_array_equal(grouped[1][1], [False, False])
    with pytest.raises(ValidationError):
        split(np.array([True, False]), False)


def test_checked_groups_uses_equal_labels_in_first_seen_order() -> None:
    groups = checked_groups(np.array([5, 5, -1, 5, 2]), 5)
    assert [group.tolist() for group in groups] == [[0, 1, 3], [2], [4]]
    assert checked_groups(np.array([], dtype=float), 0) == []
    with pytest.raises(ValidationError):
        checked_groups(np.array([0, 1]), 3)
    with pytest.raises(ValidationError):
        checked_groups(np.array([[0, 1]], dtype=int), 1)
    with pytest.raises(ValidationError):
        checked_groups(np.array([0.0, np.nan]), 2)


def test_checked_rows_accepts_unique_in_range_rows_and_refuses_the_rest() -> None:
    picked = checked_rows([2, 0], 3)
    assert picked.dtype == np.dtype(np.intp)
    np.testing.assert_array_equal(picked, [2, 0])
    assert checked_rows([], 0).size == 0
    for bad in (
        [0, 0],
        [3],
        [-1],
        [0.5],
        [True],
        [[0]],
    ):
        with pytest.raises(ValidationError):
            checked_rows(bad, 3)


def test_bundled_targets_read_the_selected_rows_and_answer_direction() -> None:
    rows = sample_rows()
    data = Data(rows=rows)
    np.testing.assert_array_equal(F(1).values(data), [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(G(0).values(data), [4.0, 5.0, 6.0])
    assert F(0).levels is None
    np.testing.assert_array_equal(PenalizedTarget().values(data), [41.0, 52.0, 63.0])

    problem = mixed_direction_problem()
    second = F(1)
    with standalone(second, problem=problem):
        assert second.direction == 1.0
    with pytest.raises(ConfigurationError):
        _ = second.direction
    with pytest.raises(ValidationError):
        F(-1)
    with pytest.raises(ValidationError):
        G(True)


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
    assert [(r.name, [m.name for m in r.methods]) for r in roles_of(F)] == [
        ("prediction_target", ["values"])
    ]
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
