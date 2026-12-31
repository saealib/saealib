"""Operation sequences on populations, archives and the id allocator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.hypothesis_profiles import profile_settings
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    precondition,
    rule,
    run_state_machine_as_test,
)

from saealib import PopulationAttribute, ValidationError
from saealib.identity import IDAllocator
from saealib.population import Archive, ParetoArchive, Population
from saealib.problem import InequalityConstraint

_X = (-1.0, -0.5, 0.0, 0.05, 0.1, 0.5, 1.0)
_F = (float("nan"), -1.0, 0.0, 0.5, 1.0, 2.0)
_G = (-1.0, 0.0, 0.5, 1.0)
_CV = (0.0, 0.5, 1.0)
_ATOL = 0.1
_COLUMNS = ((np.float64, ()), (np.int64, ()), (np.float32, ()))
_ATTRS = [
    PopulationAttribute("x", np.float64, (2,)),
    PopulationAttribute("f", np.float64, (1,)),
    PopulationAttribute("g", np.float64, (1,)),
    PopulationAttribute("cv", np.float64, ()),
    PopulationAttribute("id", np.int64, (), -1),
]
_ROW = st.tuples(*(st.integers(0, n) for n in (6, 6, 5, 3, 2)))
_ID_MODE = st.sampled_from(("fresh", "duplicate", "sentinel", "default"))


def _values(row):
    x0, x1, f, g, cv = row
    return {
        "x": np.array([_X[x0], _X[x1]]),
        "f": np.array([_F[f]]),
        "g": np.array([_G[g]]),
        "cv": np.array(_CV[cv]),
    }


def _read_only(array):
    assert not array.flags.writeable
    with pytest.raises(ValueError):
        array[...] = array


class _CollectionMachine(RuleBasedStateMachine):
    _kind: str = ""

    def __init__(self):
        super().__init__()
        self.collection = self._make_collection()
        self.rows: list[dict[str, Any]] = []
        self.specs = {spec.name: spec for spec in self.collection.schema.values()}
        self.last_structure = self.collection.structure_version
        self.last_value = self.collection.value_version
        self.allocator = IDAllocator(0)
        self.next_id = 0
        self.cache = None
        self.counter = 0

    def _values(self, row):
        return _values(row)

    def _make_collection(self):
        if self._kind == "population":
            return Population(_ATTRS, 4)
        if self._kind == "archive":
            return Archive(_ATTRS, 4, key_attr="x", atol=_ATOL)
        return ParetoArchive(
            _ATTRS,
            4,
            direction=np.array([-1.0]),
            constraints=[InequalityConstraint(lambda x: float(x[0]))],
            key_attr="x",
            atol=_ATOL,
        )

    def _warm(self):
        self.counter += 1
        token = f"probe-{self.counter}"
        self.collection.set_cache("probe", token)
        self.cache = token
        return token

    def _finish(self, structure, value):
        ns, nv = self.collection.structure_version, self.collection.value_version
        assert ns >= self.last_structure and nv >= self.last_value
        if structure:
            assert ns > self.last_structure and nv > self.last_value
        else:
            assert ns == self.last_structure
            assert nv > self.last_value if value else nv == self.last_value
        changed = structure or value
        assert self.collection.get_cache("probe") is (None if changed else self.cache)
        self.last_structure, self.last_value = ns, nv
        self.cache = None if changed else self.cache
        self._check()
        assert self.allocator.next_value == self.next_id

    def _check(self):
        c, rows = self.collection, self.rows
        assert len(c) == len(rows) and set(c.schema) == set(self.specs)
        for name, spec in self.specs.items():
            expected = (
                np.asarray([r.get(name, spec.default) for r in rows], dtype=spec.dtype)
                if rows
                else np.empty((0, *spec.shape), dtype=spec.dtype)
            ).reshape((len(rows), *spec.shape))
            actual = c.get_array(name)
            assert actual.shape == expected.shape
            assert np.array_equal(actual, expected, equal_nan=True), name
        ids = c.get_array("id")
        real = ids[ids != -1]
        assert len(real) == len(np.unique(real))
        expected_ids = np.asarray([r["id"] for r in rows], dtype=np.int64)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(c.candidate_ids, expected_ids)
        for array in [c.get_array(n) for n in c.schema] + [
            c.candidate_ids,
            *c.columns.values(),
        ]:
            _read_only(array)
        self._extra_checks()

    def _extra_checks(self):
        pass

    def _refused(self, action, error):
        with pytest.raises(error):
            action()
        self._finish(False, False)

    def _append(self, row):
        self.rows.append(dict(row))

    @rule(row=_ROW, id_mode=_ID_MODE)
    def add_row(self, row, id_mode):
        self._warm()
        values = self._values(row)
        if self._kind == "population":
            if id_mode in {"fresh", "duplicate"}:
                explicit = self.next_id if id_mode == "fresh" else 0
                self._refused(
                    lambda: self.collection.append(id=explicit, **values),
                    ValidationError,
                )
                return
            kwargs = {} if id_mode == "default" else {"id": -1}
            self.collection.append(**kwargs, **values)
            self._append({**values, "id": -1})
            self._finish(True, True)
            return
        new_id = -1
        if id_mode == "fresh":
            expected = self.next_id
            allocated = self.allocator.allocate(1)
            self.next_id += 1
            assert int(allocated[0]) == expected
            new_id = expected
        elif id_mode == "duplicate":
            live = [r["id"] for r in self.rows if r["id"] != -1]
            new_id = live[0] if live else -1
        if id_mode == "default":
            self._refused(lambda: self.collection.add(**values), ValidationError)
            return
        if id_mode == "sentinel" or new_id == -1:
            self._refused(
                lambda: self.collection.add(id=new_id, **values), ValidationError
            )
            return
        if self._kind == "archive":
            duplicate = next(
                (
                    i
                    for i, r in enumerate(self.rows)
                    if np.all(np.abs(r["x"] - values["x"]) <= _ATOL)
                ),
                None,
            )
            if duplicate is not None:
                reused = any(
                    index != duplicate and row["id"] == new_id
                    for index, row in enumerate(self.rows)
                )
                if reused:
                    self._refused(
                        lambda: self.collection.add(id=new_id, **values),
                        ValidationError,
                    )
                else:
                    assert self.collection.add(id=new_id, **values) == duplicate
                    self._finish(False, False)
            elif id_mode == "duplicate":
                self._refused(
                    lambda: self.collection.add(id=new_id, **values), ValidationError
                )
            else:
                assert self.collection.add(id=new_id, **values) == len(self.rows)
                self._append({**values, "id": new_id})
                self._finish(True, True)
            return
        if any(r["id"] == new_id for r in self.rows):
            self._refused(
                lambda: self.collection.add(id=new_id, **values), ValidationError
            )
            return
        if np.isnan(values["f"]).any():
            assert self.collection.add(id=new_id, **values) == -1
            self._finish(False, False)
            return
        candidate = {**values, "id": new_id}
        if any(self._dominates(r, candidate, True) for r in self.rows):
            assert self.collection.add(**candidate) == -1
            self._finish(False, False)
            return
        kept = [r for r in self.rows if not self._dominates(candidate, r, False)]
        self.rows = [*kept, candidate]
        assert self.collection.add(**candidate) == len(kept)
        self._finish(True, True)

    @classmethod
    def _dominates(cls, left, right, right_is_new):
        left_ok, right_ok = left["g"][0] <= 0.0, right["g"][0] <= 0.0
        if left_ok != right_ok:
            return bool(left_ok)
        if left_ok:
            lf, rf = float(left["f"][0]), float(right["f"][0])
            if right_is_new and np.isnan(rf):
                return True
            if not right_is_new and np.isnan(lf):
                return False
            if np.isnan(lf):
                return False
            if np.isnan(rf):
                return True
            return lf < rf
        return float(left["cv"]) < float(right["cv"])

    @rule(row=_ROW, count=st.integers(0, 3), explicit=st.booleans())
    def extend_rows(self, row, count, explicit):
        self._warm()
        values = self._values(row)
        source = {
            n: np.broadcast_to(v, (count, *np.asarray(v).shape)).copy()
            for n, v in values.items()
        }
        if explicit and count:
            source["id"] = np.full(count, 0, dtype=np.int64)
            self._refused(lambda: self.collection.extend(source), ValidationError)
            return
        self.collection.extend(source)
        if self._kind == "pareto" and np.isnan(values["f"]).any():
            count = 0
        for _ in range(count):
            self._append(
                {n: np.array(v, copy=True) for n, v in values.items()} | {"id": -1}
            )
        self._finish(count > 0, count > 0)

    @rule(row=_ROW, indices=st.lists(st.integers(0, 7), max_size=2))
    def update_rows_rule(self, row, indices):
        self._warm()
        if not indices:
            self.collection.update_rows(np.array([], dtype=np.intp), {})
            self._finish(False, False)
            return
        size = len(self.rows)
        if any(i >= size for i in indices) or len(set(indices)) != len(indices):
            self._refused(
                lambda: self.collection.update_rows(
                    np.array(indices, dtype=np.intp),
                    {"f": np.zeros((len(indices), 1), dtype=np.float64)},
                ),
                ValidationError,
            )
            return
        values = self._values(row)
        arrays = {
            n: np.broadcast_to(v, (len(indices), *np.asarray(v).shape)).copy()
            for n, v in values.items()
        }
        self.collection.update_rows(np.array(indices, dtype=np.intp), arrays)
        for i in indices:
            self.rows[i] = {
                **self.rows[i],
                **{n: np.array(v, copy=True) for n, v in values.items()},
            }
        self._finish(False, True)

    @precondition(lambda s: s.rows)
    @rule(kind=st.sampled_from(("id", "unknown", "dtype", "bool")))
    def update_rows_refused(self, kind):
        self._warm()
        index: Any = np.array([0], dtype=np.intp)
        values = {
            "id": {"id": np.array([9], dtype=np.int64)},
            "unknown": {"missing": np.array([1.0])},
            "dtype": {"f": np.array([[1.0]], dtype=np.float32)},
            "bool": {"f": np.array([[1.0]], dtype=np.float64)},
        }[kind]
        if kind == "bool":
            index = np.array([True])
        self._refused(
            lambda: self.collection.update_rows(index, values), ValidationError
        )

    @precondition(lambda s: s.rows)
    @rule(row=_ROW, column=st.sampled_from(("x", "f", "g", "cv", "id", "missing")))
    def update_array_rule(self, row, column):
        self._warm()
        if column in {"id", "missing"}:
            self._refused(
                lambda: self.collection.update_array(column, np.array([0])),
                ValidationError if column == "id" else KeyError,
            )
            return
        values = self._values(row)
        value = np.broadcast_to(
            values[column], (len(self.rows), *np.asarray(values[column]).shape)
        ).copy()
        self.collection.update_array(column, value)
        for r in self.rows:
            r[column] = np.array(values[column], copy=True)
        self._finish(False, True)

    @precondition(lambda s: s.rows)
    @rule(
        mode=st.sampled_from(("list", "slice")),
        a=st.integers(0, 7),
        b=st.integers(0, 7),
        step=st.integers(1, 2),
    )
    def extract_rule(self, mode, a, b, step):
        self._warm()
        size = len(self.rows)
        if mode == "list":
            indices: Any = sorted({a % size, b % size})
            selected = [self.rows[i] for i in indices]
        else:
            indices = slice(a % (size + 1), b % (size + 1), step)
            selected = list(self.rows[indices])
        extracted = self.collection.extract(indices)
        assert type(extracted) is type(self.collection)
        assert set(extracted.schema) == set(self.collection.schema)
        assert extracted.structure_version > 0 and extracted.value_version > 0
        for name, spec in self.specs.items():
            expected = np.asarray(
                [r.get(name, spec.default) for r in selected], dtype=spec.dtype
            )
            assert np.array_equal(
                extracted.get_array(name),
                expected.reshape((len(selected), *spec.shape)),
                equal_nan=True,
            )
        self._finish(False, False)
        if selected:
            extracted.update_array(
                "f", np.full((len(selected), 1), 99.0, dtype=np.float64)
            )
            self._check()
        for array in extracted.columns.values():
            _read_only(array)

    @precondition(lambda s: s.rows)
    @rule(indices=st.lists(st.integers(0, 7), min_size=1, max_size=2))
    def delete_rule(self, indices):
        self._warm()
        if any(i >= len(self.rows) for i in indices):
            self._refused(lambda: self.collection.delete(np.array(indices)), IndexError)
            return
        unique = sorted(set(indices))
        self.collection.delete(np.array(unique, dtype=np.intp))
        self.rows = [r for i, r in enumerate(self.rows) if i not in unique]
        self._finish(True, True)

    @precondition(lambda s: s.rows)
    @rule(mode=st.sampled_from(("rotate", "reverse", "wrong")), shift=st.integers(0, 3))
    def reorder_rule(self, mode, shift):
        self._warm()
        size = len(self.rows)
        if mode == "wrong":
            self._refused(
                lambda: self.collection.reorder(np.arange(size + 1)), ValidationError
            )
            return
        order = np.arange(size, dtype=np.intp)
        order = np.roll(order, shift % size) if mode == "rotate" else order[::-1]
        self.collection.reorder(order)
        self.rows = [self.rows[int(i)] for i in order]
        self._finish(True, True)

    @rule(new_size=st.integers(-2, 10))
    def truncate_rule(self, new_size):
        self._warm()
        size = len(self.rows)
        if new_size < 0:
            self._refused(lambda: self.collection.truncate(new_size), ValidationError)
            return
        self.collection.truncate(new_size)
        if new_size < size:
            self.rows = self.rows[:new_size]
            self._finish(True, True)
        else:
            self._finish(False, False)

    @precondition(lambda s: s.rows)
    @rule()
    def clear_rule(self):
        self._warm()
        self.collection.clear()
        self.rows = []
        self._finish(True, True)

    @rule()
    def empty_like_rule(self):
        self._warm()
        empty = self.collection.empty_like()
        assert type(empty) is type(self.collection)
        assert set(empty.schema) == set(self.collection.schema)
        assert len(empty) == 0
        assert empty.structure_version == 0 and empty.value_version == 0
        row = {
            n: np.full((1, *sp.shape), sp.default, dtype=sp.dtype)
            for n, sp in self.specs.items()
            if n != "id"
        }
        empty.extend(row)
        stored = 0 if self._kind == "pareto" and np.isnan(row["f"]).any() else 1
        assert len(empty) == stored
        self._finish(False, False)

    @rule(action=st.sampled_from(("set", "read")), value=st.integers(0, 99))
    def cache_rule(self, action, value):
        if action == "set":
            self.collection.set_cache("probe", value)
            self.cache = value
        assert self.collection.get_cache("probe") == self.cache
        assert self.collection.get_cache("absent") is None
        self._check()

    @rule(count=st.integers(-1, 4))
    def allocate_rule(self, count):
        self._warm()
        if count < 0:
            self._refused(lambda: self.allocator.allocate(count), ValidationError)
            return
        expected = np.arange(self.next_id, self.next_id + count, dtype=np.int64)
        np.testing.assert_array_equal(self.allocator.allocate(count), expected)
        self.next_id += count
        self._finish(False, False)

    @rule(value=st.integers(-2, 12), bad_type=st.booleans())
    def reserve_rule(self, value, bad_type):
        self._warm()
        if bad_type:
            self._refused(
                lambda: self.allocator.reserve(1.5),  # ty: ignore[invalid-argument-type]
                ValidationError,
            )
            return
        self.allocator.reserve(value)
        if value >= self.next_id:
            self.next_id = value + 1
        self._finish(False, False)

    @rule(kind=st.integers(0, 2))
    def add_column_rule(self, kind):
        self._warm()
        name = "extra"
        dtype, shape = _COLUMNS[kind]
        spec = PopulationAttribute(name, dtype, shape, default=1)
        existing = self.specs.get(name)
        if existing is not None:
            same = (
                np.dtype(existing.dtype) == np.dtype(dtype)
                and tuple(existing.shape) == shape
                and existing.default == spec.default
            )
            if not same:
                self._refused(
                    lambda: self.collection.add_columns([spec]), ValidationError
                )
            else:
                assert self.collection.add_columns([spec]) == []
                self._finish(False, False)
            return
        assert self.collection.add_columns([spec]) == [name]
        self.specs[name] = spec
        self._finish(True, True)

    @rule(name=st.sampled_from(("extra", "aux", "x", "id", "missing")))
    def drop_column_rule(self, name):
        token = self._warm()
        key = f"column:{name}"
        self.collection.set_cache(key, token)
        if name in {"x", "id"} or name not in self.specs:
            self._refused(lambda: self.collection.drop_columns([name]), ValidationError)
            assert self.collection.get_cache(key) == token
            return
        self.collection.drop_columns([name])
        del self.specs[name]
        assert self.collection.get_cache(key) is None
        self._finish(True, True)


class PopulationMachine(_CollectionMachine):
    _kind = "population"


class ArchiveMachine(_CollectionMachine):
    _kind = "archive"

    def _check_knn(self, query, k):
        indices, distances = self.collection.get_knn(query, k)
        if not self.rows:
            assert np.asarray(indices).size == 0
            assert np.asarray(distances).size == 0
            return
        x = np.asarray([r["x"] for r in self.rows], dtype=float)
        expected = np.sort(
            np.sqrt(np.sum((x - np.asarray(query, dtype=float)) ** 2, axis=1))
        )[: min(k, len(self.rows))]
        np.testing.assert_allclose(np.sort(distances), expected)
        assert len(indices) == len(expected)
        assert len(np.unique(indices)) == len(indices)
        for index, distance in zip(indices, distances):
            assert 0 <= int(index) < len(self.rows)
            row = self.rows[int(index)]
            assert np.isclose(
                distance,
                np.sqrt(np.sum((row["x"] - np.asarray(query, dtype=float)) ** 2)),
            )

    def _extra_checks(self):
        self._check_knn(np.array([0.0, 0.0]), 2)

    @rule(x0=st.integers(0, 6), x1=st.integers(0, 6), k=st.integers(1, 4))
    def knn_rule(self, x0, x1, k):
        self._check_knn(np.array([_X[x0], _X[x1]]), k)


class ParetoArchiveMachine(_CollectionMachine):
    _kind = "pareto"

    def _values(self, row):
        values = _values(row)
        if row[2] == 0:
            values["f"] = np.array([-2.0])
        return values


@pytest.mark.stateful
@pytest.mark.parametrize(
    "machine", [PopulationMachine, ArchiveMachine, ParetoArchiveMachine]
)
def test_collection_operation_sequences(machine):
    run_state_machine_as_test(machine, settings=profile_settings())


def test_archive_duplicate_lookup_uses_its_tolerance():
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    archive = Archive(attrs, 4, key_attr="x", atol=_ATOL)
    for i, x in enumerate(([0.0, 0.0], [1.0, 1.0], [2.0, 2.0])):
        assert archive.add(x=np.array(x), f=np.array([float(i)]), id=i) == i
    assert archive.add(x=np.array([0.05, 0.0]), f=np.array([9.0]), id=3) == 0
    assert len(archive) == 3 and archive.get_array("id").tolist() == [0, 1, 2]


def test_archive_rejects_duplicate_id_for_duplicate_point_after_alias_recording() -> (
    None
):
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    archive = Archive(attrs, 4, key_attr="x", atol=_ATOL)
    assert archive.add(x=np.array([-1.0, -1.0]), f=np.array([1.0]), id=0) == 0
    assert archive.add(x=np.array([-1.0, -1.0]), f=np.array([2.0]), id=1) == 0
    assert archive.add(x=np.array([-1.0, -1.0]), f=np.array([3.0]), id=2) == 0
    assert archive.add(x=np.array([-0.5, -0.5]), f=np.array([4.0]), id=3) == 1
    assert archive.resolve([1, 2, 0, 3]).tolist() == [0, 0, 0, 3]
    ids_before = archive.get_array("id")[: len(archive)].copy()
    f_before = archive.get_array("f")[: len(archive)].copy()
    x_before = archive.get_array("x")[: len(archive)].copy()
    structure_before = archive.structure_version
    value_before = archive.value_version

    with pytest.raises(ValidationError, match="Duplicate candidate id 0"):
        archive.add(x=np.array([-0.5, -0.5]), f=np.array([5.0]), id=0)

    assert len(archive) == 2
    np.testing.assert_array_equal(archive.get_array("id")[: len(archive)], ids_before)
    np.testing.assert_array_equal(archive.get_array("f")[: len(archive)], f_before)
    np.testing.assert_array_equal(archive.get_array("x")[: len(archive)], x_before)
    assert archive.structure_version == structure_before
    assert archive.value_version == value_before
    assert archive.resolve([1, 2, 0, 3]).tolist() == [0, 0, 0, 3]


@given(
    a=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    b=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    c=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    d=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    e=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    f=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
)
def test_archive_knn_rebuilds_after_large_value_mutations(a, b, c, d, e, f):
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    archive = Archive(attrs, 60, key_attr="x")
    for i in range(48):
        archive.add(
            x=np.array([float(i % 8) * 3.0, float(i // 8) * 3.0]),
            f=np.array([float(i)]),
            id=i,
        )
    archive.get_knn(np.array([0.25, 0.75]), 4)

    def check(query):
        xs = np.asarray(archive.get_array("x"))[: len(archive)]
        brute = np.sqrt(np.sum((xs - query) ** 2, axis=1))
        indices, distances = archive.get_knn(query, 4)
        np.testing.assert_allclose(
            np.sort(distances), np.sort(brute)[:4], rtol=1e-12, atol=1e-12
        )
        for index, distance in zip(indices, distances):
            assert np.isclose(distance, brute[int(index)])

    xs = np.asarray(archive.get_array("x")).copy()
    xs[3] = [a, b]
    archive.update_rows(np.array([3]), {"x": xs[3].reshape(1, 2).copy()})
    check(np.asarray([a, b]))

    xs = np.asarray(archive.get_array("x")).copy()
    xs[19] = [c, d]
    archive.update_array("x", xs)
    check(np.asarray([c, d]))

    xs = np.asarray(archive.get_array("x")).copy()
    xs[37] = [e, f]
    archive.x = xs
    check(np.asarray([e, f]))


def test_pareto_archive_keeps_the_non_dominated_rows():
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (1,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    archive = ParetoArchive(
        attrs,
        4,
        direction=np.array([-1.0]),
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
        key_attr="x",
    )
    assert (
        archive.add(x=np.zeros(2), f=np.array([2.0]), g=np.zeros(1), cv=0.0, id=0) == 0
    )
    assert (
        archive.add(x=np.ones(2), f=np.array([1.0]), g=np.zeros(1), cv=0.0, id=1) == 0
    )
    assert archive.get_array("id").tolist() == [1]
    assert (
        archive.add(x=np.ones(2), f=np.array([3.0]), g=np.zeros(1), cv=0.0, id=2) == -1
    )
    assert archive.get_array("id").tolist() == [1]


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("f", [(np.nan, 0.0), (np.nan, np.nan), None])
def test_pareto_archive_stores_no_row_with_a_missing_objective(stored, f):
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (2,), default=np.nan),
    ]
    archive = ParetoArchive(attrs, direction=np.array([-1.0, -1.0]))
    if stored:
        assert archive.add(x=np.zeros(2), f=np.array([1.0, 1.0])) == 0
    row: dict[str, Any] = {"x": np.ones(2)} | ({} if f is None else {"f": np.array(f)})
    assert archive.add(**row) == -1
    archive.append(row)
    archive.extend({name: np.stack([value, value]) for name, value in row.items()})
    source = Population(attrs, 2)
    source.append(row)
    source.append(x=np.full(2, 2.0), f=np.array([0.0, 3.0]))
    archive.extend(source)
    assert len(archive) == int(stored) + 1
    assert not np.isnan(archive.get_array("f")).any()
    np.testing.assert_array_equal(archive.get_array("x")[-1], [2.0, 2.0])


@pytest.mark.parametrize("id_column", (False, True))
def test_pareto_archive_judges_the_objective_it_would_store(id_column: bool) -> None:
    attrs = [PopulationAttribute(name, np.float64, (2,)) for name in ("x", "f")]
    if id_column:
        attrs.append(PopulationAttribute("id", np.int64, (), default=-1))
    archive = ParetoArchive(attrs)
    rows = {"x": np.arange(6.0).reshape(3, 2), "f": np.ones((3, 2))}
    archive.append({"x": np.zeros(2), "f": np.ones(2)}, f=None)
    archive.extend({**rows, "f": None})
    archive.extend({**rows, "f": np.array([1.0, np.nan])})
    missing = {**rows, "f": np.array([[1.0, np.nan]] * 3), "id": [5, 6, 7]}
    if id_column:
        with pytest.raises(ValidationError, match="explicit 'id'"):
            archive.extend(missing)
        archive._extend_internal(missing, preserve_ids=True)
    else:
        archive.extend(missing)
    assert len(archive) == 0

    archive.extend({**rows, "f": np.array([1.0, 2.0])})
    np.testing.assert_array_equal(archive.get_array("f"), [[1.0, 2.0]] * 3)
    partly = np.array([[1.0, 2.0], [np.nan, 2.0], [3.0, 4.0]])
    archive.extend({"f": partly, "x": np.array([7.0, 8.0])})
    np.testing.assert_array_equal(archive.get_array("f")[3:], partly[[0, 2]])
    np.testing.assert_array_equal(archive.get_array("x")[3:], [[7.0, 8.0]] * 2)
    archive.append({"x": np.zeros(2), "f": np.full(2, np.nan)}, f=np.ones(2))
    assert len(archive) == 6
