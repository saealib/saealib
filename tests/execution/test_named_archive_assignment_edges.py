"""Named archive assignment validation, copy isolation, and write timing."""

from __future__ import annotations

import threading
import warnings
from typing import Any

import numpy as np
import pytest
from _support.problems import callable_sphere_problem

from saealib import (
    Optimizer,
    Problem,
    max_gen,
)
from saealib.algorithm.base import Algorithm
from saealib.component import Component
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.step_status import StepStatus
from saealib.initializer import Initializer
from saealib.population import Archive, Population, PopulationAttribute
from saealib.strategy import Direct


class _Unorderable:
    def __eq__(self, other: object) -> bool:
        del other
        raise ValueError("cells cannot be compared")


class _ArrayFailing:
    def __array__(self, dtype: Any = None) -> Any:
        del dtype
        raise TypeError("cell has no array view")


class _NeverEqual:
    def __eq__(self, other: object) -> bool:
        del other
        return False

    def __ne__(self, other: object) -> bool:
        del other
        return False


class _RaisingEqual:
    def __ne__(self, other: object) -> bool:
        del other
        return False

    def __eq__(self, other: object) -> bool:
        del other
        raise ValueError("equality is unavailable")


def _problem() -> Problem:
    return callable_sphere_problem(2)


def _candidate(population: Population, rows: list[list[float]]) -> Population:
    candidates = population.empty_like(capacity=len(rows))
    candidates.extend({"x": np.asarray(rows, dtype=float)})
    return candidates


class _RowsInitializer(Initializer):
    def __init__(self, rows: list[list[float]], **columns: Any) -> None:
        self.rows = rows
        self.columns = columns
        self.n_init_archive = len(rows)
        self.n_init_population = len(rows)

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        candidates = _candidate(population, self.rows)
        for name, value in self.columns.items():
            candidates.update_array(name, np.asarray(value))
        return candidates


class _Steady(Algorithm):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return _candidate(population, [[0.4, 0.5]])

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


def test_archive_write_outside_a_step_is_refused(checked_runtime: Any) -> None:
    class Writer(Component):
        reads = ("archives.main",)
        writes = ("archives.elite",)

        def main_view(self) -> Any:
            return self.archives["main"]

        def write_elite(self, rows: Any) -> None:
            self.archives["elite"] = rows

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=_Steady()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    optimizer.writer = Writer()
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        writer = runtime.optimizer.writer
        view = writer.main_view()
        with pytest.raises(ConfigurationError) as refused:
            writer.write_elite(view)
        assert refused.value.code == "archive_write_outside_step"
        assert "archive 'elite'" in str(refused.value)


def test_archive_assignment_accepts_a_published_observation_view(
    checked_runtime: Any,
) -> None:
    state: dict[str, Any] = {}

    class AssignFromView(Algorithm):
        reads = ("archives.main", "progress.step")
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if "view" in state:
                self.archives["elite"] = state["view"]
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=AssignFromView()),
        initializer=_RowsInitializer([[0.2, 0.3], [0.7, 0.8]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        state["view"] = runtime.optimizer.observation.archives["main"]
        assert runtime.step() is StepStatus.ADVANCED
        elite = runtime.optimizer.observation.archives["elite"]
        assert len(elite) == 2
        np.testing.assert_array_equal(
            elite.get_array("x"),
            state["view"].get_array("x"),
        )


@pytest.mark.parametrize(
    "case",
    ["list", "missing_id", "non_integer_id", "negative_id"],
)
def test_archive_assignment_rejects_invalid_rows(
    checked_runtime: Any, case: str
) -> None:
    source: Any
    if case == "list":
        source = [1, 2]
    elif case == "missing_id":
        source = Population(
            [
                PopulationAttribute("x", np.float64, (2,)),
                PopulationAttribute("f", np.float64, (1,)),
            ],
            2,
        )
        source.extend(
            {
                "x": np.array([[0.2, 0.3]]),
                "f": np.array([[1.0]]),
            }
        )
    elif case == "non_integer_id":
        source = Population(
            [
                PopulationAttribute("x", np.float64, (2,)),
                PopulationAttribute("f", np.float64, (1,)),
                PopulationAttribute("id", np.float64, (), default=3.0),
            ],
            2,
        )
        source.extend(
            {
                "x": np.array([[0.2, 0.3]]),
                "f": np.array([[1.0]]),
            }
        )
    else:
        source = Population(
            [
                PopulationAttribute("x", np.float64, (2,)),
                PopulationAttribute("f", np.float64, (1,)),
                PopulationAttribute("id", np.int64, (), default=-2),
            ],
            2,
        )
        source.extend(
            {
                "x": np.array([[0.2, 0.3]]),
                "f": np.array([[1.0]]),
            }
        )

    class Assign(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = source
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=Assign()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    match = {
        "list": "only by a Population or a named archive view",
        "missing_id": "need a candidate ID column",
        "non_integer_id": "need an integer candidate ID column",
        "negative_id": "non-negative candidate IDs",
    }[case]
    with (
        pytest.raises(ValidationError, match=match),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        runtime.step()


def _mismatched_column_source(
    source_attr: PopulationAttribute, value: np.ndarray
) -> Population:
    source = Population(
        [
            PopulationAttribute("id", np.int64, (), default=-1),
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("f", np.float64, (1,)),
            source_attr,
        ],
        2,
    )
    source._extend_internal(
        {
            "id": np.array([5], dtype=np.int64),
            "x": np.array([[0.2, 0.3]], dtype=float),
            "f": np.array([[1.0]]),
            source_attr.name: value,
        },
        preserve_ids=True,
    )
    return source


@pytest.mark.parametrize(
    ("target_attr", "source_attr", "value", "message"),
    [
        pytest.param(
            PopulationAttribute("tag", np.float64, (), default=0.0),
            PopulationAttribute("tag", np.float32, (), default=0.0),
            np.array([1.0], dtype=np.float32),
            "invalid dtype for archive column 'tag'",
            id="numeric-widening",
        ),
        pytest.param(
            PopulationAttribute("tag", np.float64, (), default=0.0),
            PopulationAttribute("tag", np.int64, (), default=0),
            np.array([1], dtype=np.int64),
            "invalid dtype for archive column 'tag'",
            id="numeric-kind",
        ),
        pytest.param(
            PopulationAttribute("tag", np.float64, (), default=0.0),
            PopulationAttribute("tag", object, (), default=None),
            np.array([{"value": 1}], dtype=object),
            "invalid dtype for archive column 'tag'",
            id="object-to-numeric",
        ),
        pytest.param(
            PopulationAttribute("tag", object, (2,), default=None),
            PopulationAttribute("tag", object, (3,), default=None),
            np.array([[1, 2, 3]], dtype=object),
            "invalid shape for archive column 'tag'",
            id="object-shape",
        ),
        pytest.param(
            PopulationAttribute("tag", np.dtype("U8"), (), default=""),
            PopulationAttribute("tag", np.dtype("U10"), (), default=""),
            np.array(["abcdefghij"], dtype="U10"),
            "invalid dtype for archive column 'tag'",
            id="string-widening",
        ),
        pytest.param(
            PopulationAttribute("tag", np.dtype("S8"), (), default=b""),
            PopulationAttribute("tag", np.dtype("S10"), (), default=b""),
            np.array([b"abcdefghij"], dtype="S10"),
            "invalid dtype for archive column 'tag'",
            id="bytes-widening",
        ),
        pytest.param(
            PopulationAttribute("tag", np.dtype("U8"), (), default=""),
            PopulationAttribute("tag", np.dtype("S8"), (), default=b""),
            np.array([b"ab"], dtype="S8"),
            "invalid dtype for archive column 'tag'",
            id="bytes-to-unicode",
        ),
        pytest.param(
            PopulationAttribute("tag", np.bool_, (), default=False),
            PopulationAttribute("tag", np.int64, (), default=0),
            np.array([1], dtype=np.int64),
            "invalid dtype for archive column 'tag'",
            id="bool-dtype",
        ),
        pytest.param(
            PopulationAttribute("tag", str, (), default=""),
            PopulationAttribute("tag", np.dtype("U9"), (), default=""),
            np.array(["crossover"], dtype="U9"),
            "invalid dtype for archive column 'tag'",
            id="bare-str-width",
        ),
        pytest.param(
            PopulationAttribute("tag", bytes, (), default=b""),
            PopulationAttribute("tag", np.dtype("S9"), (), default=b""),
            np.array([b"crossover"], dtype="S9"),
            "invalid dtype for archive column 'tag'",
            id="bare-bytes-width",
        ),
        pytest.param(
            PopulationAttribute(
                "tag",
                np.dtype("datetime64[s]"),
                (),
                default=np.datetime64("2000-01-01T00:00:00", "s"),
            ),
            PopulationAttribute(
                "tag",
                np.dtype("datetime64[D]"),
                (),
                default=np.datetime64("2000-01-01", "D"),
            ),
            np.array(["2020-01-01"], dtype="datetime64[D]"),
            "invalid dtype for archive column 'tag'",
            id="datetime-unit",
        ),
        pytest.param(
            PopulationAttribute("tag", np.float64, (2,), default=0.0),
            PopulationAttribute("tag", np.float64, (3,), default=0.0),
            np.array([[1.0, 2.0, 3.0]]),
            "invalid shape for archive column 'tag'",
            id="per-row-shape",
        ),
        pytest.param(
            PopulationAttribute("tag", np.float64, (2,), default=0.0),
            PopulationAttribute("tag", np.float64, (1,), default=0.0),
            np.array([[1.0]]),
            "invalid shape for archive column 'tag'",
            id="broadcastable-shape",
        ),
    ],
)
def test_archive_assignment_refuses_mismatched_columns_like_row_insertion(
    checked_runtime: Any,
    target_attr: PopulationAttribute,
    source_attr: PopulationAttribute,
    value: np.ndarray,
    message: str,
) -> None:
    class Assigns(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [target_attr]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = _mismatched_column_source(source_attr, value)
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=Assigns()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match=message) as bulk_error:
            runtime.step()
        assert str(bulk_error.value) == message
        assert len(runtime.optimizer.observation.archives["elite"]) == 0

    row_attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        target_attr,
    ]
    row_archive = Archive(row_attrs, 4, key_attr="x", duplicate_policy="replace")
    row_source = _mismatched_column_source(source_attr, value)
    entry: dict[str, Any] = {
        "genome": row_source.genomes.take(np.array([0], dtype=np.intp))
    }
    for name in ("id", "x", "f", target_attr.name):
        column = row_source.get_array(name)
        cell = column[0]
        entry[name] = (
            cell if np.dtype(column.dtype).hasobject else np.array(cell, copy=True)
        )
    with pytest.raises(ValidationError, match=message) as row_error:
        row_archive.add(entry)
    assert str(row_error.value) == message


@pytest.mark.parametrize(
    ("dtype", "value", "default"),
    [
        (str, "crossover", ""),
        (bytes, b"crossover", b""),
    ],
)
def test_archive_add_refuses_longer_values_in_unbounded_string_columns(
    dtype: Any,
    value: Any,
    default: Any,
) -> None:
    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("operator", dtype, (), default=default),
        ],
        4,
    )
    with pytest.raises(
        ValidationError, match="invalid dtype for archive column 'operator'"
    ):
        archive.add(x=np.array([0.1, 0.2]), operator=value)
    assert len(archive) == 0


def test_archive_assignment_refuses_object_per_row_shape_for_scalar_declaration(
    checked_runtime: Any,
) -> None:
    class Keeps(Algorithm):
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": self.rng.random((2, 2))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            rows = Population(
                [
                    PopulationAttribute("id", np.int64, (), default=-1),
                    PopulationAttribute("x", np.float64, (2,)),
                    PopulationAttribute("f", np.float64, (1,)),
                    PopulationAttribute("tag", object, (3,), default=None),
                ],
                2,
            )
            rows.extend(
                {
                    "x": np.array(offspring.get_array("x")),
                    "f": np.array(offspring.get_array("f")),
                    "tag": np.array([[1, 2, 3], [4, 5, 6]], dtype=object),
                }
            )
            self.archives["elite"] = rows
            return offspring

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(2, algorithm=Keeps()),
        initializer=_RowsInitializer([[0.1, 0.2], [0.3, 0.4]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match="invalid shape for archive column 'tag'"
        ):
            runtime.step()
        assert len(runtime.optimizer.observation.archives["elite"]) == 0


def test_archive_assignment_refuses_broadcastable_objective_shape(
    checked_runtime: Any,
) -> None:
    class Keeps(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": self.rng.random((2, 2))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            rows = Population(
                [
                    PopulationAttribute("id", np.int64, (), default=-1),
                    PopulationAttribute("x", float, (2,)),
                    PopulationAttribute("f", float, (1,)),
                ],
                2,
            )
            rows.extend(
                {
                    "x": np.array(offspring.get_array("x")),
                    "f": np.array(offspring.get_array("f"))[:, :1],
                }
            )
            self.archives["elite"] = rows
            return offspring

    problem = Problem(
        lambda x: np.array([x[0], 10.0 + x[1]]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(2, algorithm=Keeps()),
        initializer=_RowsInitializer([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match="invalid shape for archive column 'f'"
        ):
            runtime.step()
        assert len(runtime.optimizer.observation.archives["elite"]) == 0


@pytest.mark.parametrize(
    ("case", "expect_warning"),
    [
        ("near_float", False),
        ("datetime", True),
        ("object", True),
        ("unorderable", True),
        ("bad_array", True),
        ("object_equal", False),
        ("object_array_equal", False),
        ("never_equal_array", True),
        ("raising_equal_array", True),
    ],
)
def test_duplicate_assignment_compares_columns_before_warning(
    checked_runtime: Any, case: str, expect_warning: bool
) -> None:
    if case == "near_float":
        attribute = PopulationAttribute("tag", np.float64, (), default=0.0)
        first: Any = 1.0
        second: Any = 1.0 + 5e-13
    elif case == "datetime":
        attribute = PopulationAttribute(
            "tag",
            np.dtype("datetime64[s]"),
            (),
            default=np.datetime64("2000-01-01T00:00:00", "s"),
        )
        first = np.datetime64("2020-01-01T00:00:00", "s")
        second = np.datetime64("2020-01-02T00:00:00", "s")
    elif case == "object":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = {"value": 1}
        second = {"value": 2}
    elif case == "unorderable":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = _Unorderable()
        second = _Unorderable()
    elif case == "bad_array":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = _ArrayFailing()
        second = _ArrayFailing()
    elif case == "object_equal":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = {"value": 1}
        second = {"value": 1}
    elif case == "object_array_equal":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = np.array(1, dtype=object)
        second = np.array(1, dtype=object)
    elif case == "never_equal_array":
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = np.array(_NeverEqual(), dtype=object)
        second = np.array(_NeverEqual(), dtype=object)
    else:
        attribute = PopulationAttribute("tag", object, (), default=None)
        first = np.array(_RaisingEqual(), dtype=object)
        second = np.array(_RaisingEqual(), dtype=object)
    object_case = case not in {"near_float", "datetime"}

    class AssignDuplicates(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [attribute]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                source = _candidate(population, [[0.2, 0.2], [0.2, 0.2]])
                values = (
                    np.empty(2, dtype=object)
                    if object_case
                    else np.array([first, second], dtype=attribute.dtype)
                )
                if object_case:
                    values[0] = first
                    values[1] = second
                source.update_array("tag", values)
                self.archives["elite"] = source
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    if object_case:
        initial_tags = np.empty(1, dtype=object)
        initial_tags[0] = first
    else:
        initial_tags = np.array([first], dtype=attribute.dtype)
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=AssignDuplicates()),
        initializer=_RowsInitializer([[0.3, 0.4]], tag=initial_tags),
        termination=max_gen(2),
    )
    with (
        warnings.catch_warnings(record=True) as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        warnings.simplefilter("always")
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        elite = runtime.optimizer.observation.archives["elite"]
        assert len(elite) == 1
        stored = elite.get_array("tag")[0]
        if case == "object" or case == "object_equal":
            assert stored == first
        elif case == "object_array_equal":
            np.testing.assert_array_equal(stored, first)
        elif case in {"never_equal_array", "raising_equal_array"}:
            assert isinstance(stored, np.ndarray)
        elif case in {"unorderable", "bad_array"}:
            assert type(stored) is type(first)
        elif case == "datetime":
            assert stored == first
        else:
            assert float(stored) == pytest.approx(1.0)
    warnings_found = [
        str(item.message) for item in caught if "different values" in str(item.message)
    ]
    assert len(warnings_found) == int(expect_warning)


def test_archive_assignment_refuses_uncopyable_object_cells(
    checked_runtime: Any,
) -> None:
    class AssignLock(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("label", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                source = _candidate(population, [[0.4, 0.5]])
                labels = np.empty(1, dtype=object)
                labels[0] = threading.Lock()
                source.update_array("label", labels)
                self.archives["elite"] = source
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=AssignLock()),
        initializer=_RowsInitializer(
            [[0.2, 0.3]], label=np.array([{"ok": True}], dtype=object)
        ),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ValidationError, match="holds a value that cannot be copied"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        runtime.step()
