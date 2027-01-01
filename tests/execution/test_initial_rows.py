"""How initial candidates and stored rows enter a run."""

from __future__ import annotations

import csv
import logging
import math
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.branch_templates import Caller
from _support.collection_helpers import collection_ids
from _support.driven_runtimes import strategy_runtime_context
from _support.scripted_evaluators import HeldEvaluator
from _support.strategy_nodes import ScriptedStrategy
from _support.values import recorded_problem

from saealib import (
    GA,
    ArchiveObjectiveSet,
    AsyncEvaluator,
    BatchExpectedImprovement,
    BoundReinit,
    CrossoverBLXAlpha,
    DirectStrategy,
    EHVIAcquisition,
    ExpectedImprovement,
    GenomeInitializer,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    InequalityConstraint,
    Initializer,
    Islands,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MutationUniform,
    NSGA2Comparator,
    Optimizer,
    ParEGOAcquisition,
    PopulationAttribute,
    Problem,
    PymooAlgorithm,
    RandomInitializer,
    RBFSurrogate,
    Repair,
    RepeatedEvaluation,
    SequentialSelection,
    SerialEvaluator,
    SetParameter,
    SingleObjectiveComparator,
    SklearnGPRSurrogate,
    SMSEGOAcquisition,
    SobolInitializer,
    TruncationSelection,
    ViolationAggregator,
    WeightedSumComparator,
    f_target,
    max_fe,
    max_gen,
    runtime_parameters,
)
from saealib.callback import (
    GenerationStartEvent,
    InitialEvaluationStartEvent,
    logging_generation,
    logging_generation_hv,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import StepStatus
from saealib.experiment import read_hdf5_trial, run_trial
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)

OUTSIDE = "initial rows lie outside the bounds"


class Rows(Initializer):
    """Return given rows; a row whose ``f`` is NaN is left to be evaluated."""

    limits: ClassVar[list[int | None]] = []

    def __init__(self, x: Any, f: Any = None, g: Any = None, size: Any = None) -> None:
        self.x = np.atleast_2d(np.asarray(x, dtype=float))
        self.f = None if f is None else np.asarray(f, dtype=float)
        self.g = None if g is None else np.asarray(g, dtype=float)
        if size is not None:
            self.n_init_archive, self.n_init_population = len(self.x), size

    def initial_candidates(self, population, archive, *, limit):
        del archive
        self.limits.append(limit)
        columns = {"x": self.x}
        if self.f is not None:
            columns["f"] = self.f.reshape(len(self.x), -1)
        if self.g is not None:
            columns["g"] = self.g.reshape(len(self.x), -1)
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend(columns)
        return candidates


def _sphere(x: Any) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def _distance(x: Any) -> float:
    """Return a value whose minimum lies outside the bounds used here."""
    return float(np.sum((np.asarray(x, dtype=float) - 3.0) ** 2))


def _two_distances(x: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    return np.array([_distance(values), float(np.sum((values - 4.0) ** 2))])


def _problem(func: Any = _distance, *, direction: Any = (-1.0,), **options) -> Problem:
    return Problem(
        func,
        dim=2,
        n_obj=len(direction),
        direction=np.asarray(direction),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        **options,
    )


def _ga() -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )


def _direct(**options: Any) -> DirectStrategy:
    return DirectStrategy(4, algorithm=_ga(), **options)


INSIDE_X = np.array([[0.5, 0.5], [-0.5, 0.2], [0.9, -0.3], [0.1, 0.0]])
OUTSIDE_X = np.array([[2.0, 2.0], [1.5, 2.5], [1.0, 1.0 + 1e-9]])
STORED_X = np.concatenate([OUTSIDE_X[:2], INSIDE_X, OUTSIDE_X[2:]])
STORED_INSIDE = [False, False, True, True, True, True, False]


def _values(func: Any, x: Any) -> np.ndarray:
    return np.array([np.atleast_1d(func(row)) for row in x], dtype=float)


def _stored(func: Any = _distance, x: Any = STORED_X) -> Rows:
    return Rows(x, _values(func, x))


# ------------------------------------------------------- repair before evaluation


class Halving(Repair):
    """Halve every design vector, so a second repair changes the row again."""

    def __init__(self, record: Any) -> None:
        self.record = record

    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        self.record(np.asarray(x, dtype=float).tolist())
        return np.asarray(x, dtype=float) * 0.5


def test_initial_candidates_are_repaired_once_and_then_fit_the_problem() -> None:
    evaluated: list[list[float]] = []
    events: list[list[list[float]]] = []

    def objective(x: Any) -> float:
        evaluated.append(np.asarray(x, dtype=float).tolist())
        return _sphere(x)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-1.0, 1.0), IntegerVariable(0, 5)],
    )
    x = [[1.6, 3.2], [-4.0, 9.0], [0.4, 20.0]]
    seen: list[list[float]] = []
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(x),
        termination=max_gen(0),
        repair=Halving(lambda row: seen.append(row)),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.callbacks.register(
            InitialEvaluationStartEvent,
            lambda event: events.append(np.asarray(event.candidates_x).tolist()),
        )
        runtime.run()
        archive = runtime.optimizer.observation.archive
        assert sorted(archive.get_array("x").tolist()) == sorted(evaluated)
    assert seen == x
    assert evaluated == [[0.8, 2.0], [-1.0, 4.0], [0.2, 5.0]]
    assert events == [evaluated]


@pytest.mark.parametrize(
    "initializer",
    [RandomInitializer, LHSInitializer, SobolInitializer, GenomeInitializer],
)
def test_bundled_initial_designs_fit_the_variable_types(
    checked_runtime, initializer
) -> None:
    problem, recorder = recorded_problem(
        Problem(
            _sphere,
            dim=3,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[
                ContinuousVariable(-1.0, 1.0),
                IntegerVariable(-20, 20),
                CategoricalVariable(["a", "b", "c", "d"]),
            ],
        )
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=initializer(8, 8),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=2, recorder=recorder) as runtime:
        runtime.run()
        x = np.asarray(runtime.optimizer.observation.archive.get_array("x"))
        np.testing.assert_array_equal(x[:, 1:], np.round(x[:, 1:]))
        assert np.any(x[:, 0] != np.round(x[:, 0]))


def test_a_drawing_repair_is_reproducible_for_initial_candidates() -> None:
    def archive_x(seed: int) -> np.ndarray:
        optimizer = Optimizer(
            _problem(),
            strategy=_direct(),
            initializer=Rows([[3.0, 0.5], [0.2, -4.0], [0.1, 0.1]]),
            termination=max_gen(0),
            repair=BoundReinit(),
        )
        with optimizer.create_runtime(seed=seed) as runtime:
            runtime.run()
            archive = runtime.optimizer.observation.archive
            order = np.argsort(archive.get_array("id"))
            return np.asarray(archive.get_array("x"))[order]

    first = archive_x(4)
    assert np.all(np.abs(first) < 1.0)
    assert (first[0, 1], first[1, 0]) == (0.5, 0.2)
    np.testing.assert_array_equal(first, archive_x(4))
    assert not np.array_equal(first, archive_x(5))


# ------------------------------------------------- stored rows outside the bounds


@pytest.mark.parametrize("direction", [-1.0, 1.0], ids=["min", "max"])
def test_a_stored_row_outside_the_bounds_is_learned_from_but_never_the_answer(
    checked_runtime, direction
) -> None:
    def objective(x: Any) -> float:
        return -direction * _distance(x)

    problem, recorder = recorded_problem(_problem(objective, direction=(direction,)))
    values = _values(objective, STORED_X)
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(STORED_X, values),
        termination=max_gen(3),
    )
    with checked_runtime(
        optimizer, seed=1, recorder=recorder, history_channels=("summary", "front")
    ) as runtime:
        with pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}") as caught:
            runtime.step()
            start = runtime.optimizer.observation
            runtime.run()
        assert len(caught) == 1
        result = runtime.result()
        final = runtime.optimizer.observation
        assert start.fe == 0
        assert start.archive.get_array("in_bounds").dtype == np.bool_
        stored = dict(
            zip(
                map(tuple, start.archive.get_array("x").tolist()),
                start.archive.get_array("in_bounds").tolist(),
                strict=True,
            )
        )
        assert [stored[tuple(row)] for row in STORED_X.tolist()] == STORED_INSIDE
        assert sorted(start.population.get_array("x").tolist()) == sorted(
            INSIDE_X.tolist()
        )
        assert set(map(tuple, STORED_X)) <= set(map(tuple, final.archive.x.tolist()))
        assert np.all(np.abs(final.population.get_array("x")) <= 1.0)
        assert np.all(np.abs(final.pareto_archive.get_array("x")) <= 1.0)
        inside = np.asarray(final.archive.get_array("in_bounds"))
        f = np.asarray(final.archive.get_array("f"))[:, 0]
        best = float((f[inside] * direction).max() * direction)
        assert float((f * direction).max() * direction) != best
        assert np.all(np.abs(result.x) <= 1.0)
        assert float(result.f[0]) == best
        history = runtime.histories[0].history.channel("summary")
        assert history["best_f"][-1] == best
        assert history["best_f"][0] == _best_of(values, STORED_INSIDE, direction)


def _best_of(values: np.ndarray, inside: list[bool], direction: float) -> float:
    return float((values[inside, 0] * direction).max() * direction)


def test_a_target_is_not_reached_by_a_stored_row_outside_the_bounds() -> None:
    target = float(_values(_distance, OUTSIDE_X[:2]).max()) + 0.5
    assert target < _distance([1.0, 1.0])
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=_stored(),
        termination=max_gen(2) | f_target(target),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=OUTSIDE),
    ):
        runtime.run()
        assert runtime.optimizer.observation.gen == 2


def test_the_front_of_two_objectives_holds_no_row_outside_the_bounds(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(
        _problem(_two_distances, direction=(-1.0, -1.0))
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=_stored(_two_distances),
        termination=max_gen(2),
    )
    with checked_runtime(
        optimizer, seed=1, recorder=recorder, history_channels=("summary", "front")
    ) as runtime:
        with pytest.warns(RuntimeWarning, match=OUTSIDE):
            runtime.run()
        result = runtime.result()
        everything = runtime.optimizer.observation
        assert np.all(np.abs(result.x) <= 1.0)
        assert np.all(np.abs(everything.pareto_archive.get_array("x")) <= 1.0)
        x, _ = result.front(criterion=NSGA2Comparator())
        assert np.all(np.abs(x) <= 1.0)
        x, _ = result.best(criterion=WeightedSumComparator())
        assert np.all(np.abs(x) <= 1.0)


def test_a_feasible_row_outside_the_bounds_does_not_make_the_result_feasible(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(
        _problem(
            constraints=[InequalityConstraint(lambda x: 3.0 - float(np.sum(x)))],
        )
    )
    x = np.concatenate([OUTSIDE_X[:2], INSIDE_X])
    g = np.array([problem.evaluate_constraints(row) for row in x])
    assert np.all(g[:2] <= 0) and np.all(g[2:] > 0)
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(x, _values(_distance, x), g),
        termination=max_gen(1),
    )
    with checked_runtime(
        optimizer, seed=1, recorder=recorder, history_channels=("summary", "front")
    ) as runtime:
        with pytest.warns(RuntimeWarning, match=OUTSIDE):
            runtime.step()
        first = runtime.result()
        assert first.feasible is False
        assert first.x.tolist() == [0.5, 0.5]
        summary = runtime.histories[0].history.channel("summary")
        assert summary["best_f"][0] == _distance([0.5, 0.5])
        assert collection_ids(runtime.optimizer.observation.pareto_archive) == [2]
        runtime.run()


@runtime_parameters("weight")
class _Weighted(ViolationAggregator):
    def __init__(self, weight: float) -> None:
        self.weight = weight

    def aggregate(self, violations, x, g):
        return self.weight * np.sum(violations, axis=1)


def test_a_rebuilt_pareto_archive_stays_inside_the_bounds() -> None:
    problem = _problem(constraints=[InequalityConstraint(lambda x: float(x[0]) - 5.0)])
    x = np.concatenate([OUTSIDE_X[:2], INSIDE_X])
    g = np.array([problem.evaluate_constraints(row) for row in x])
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(x, _values(_distance, x), g),
        termination=max_gen(2),
        violation_aggregator=_Weighted(1.0),
    )
    with optimizer.create_runtime(seed=1) as runtime:
        with pytest.warns(RuntimeWarning, match=OUTSIDE):
            runtime.step()
        runtime.request(SetParameter("violation_aggregator", "weight", 2.0))
        runtime.step()
        pareto = runtime.optimizer.observation.pareto_archive
        assert len(pareto)
        assert np.all(np.abs(pareto.get_array("x")) <= 1.0)


def _archive_with_outside_rows(func: Any, direction: Any) -> Any:
    optimizer = Optimizer(
        _problem(func, direction=direction),
        strategy=_direct(),
        initializer=_stored(func),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=OUTSIDE),
    ):
        runtime.run()
        return runtime.optimizer.observation.archive


def _split(archive: Any) -> tuple[Any, Any]:
    inside = np.flatnonzero(archive.get_array("in_bounds"))
    return archive.extract(inside), archive.extract(np.arange(len(archive)))


@pytest.mark.parametrize(
    ("acquisition", "func", "direction"),
    [
        (ExpectedImprovement(), _distance, (-1.0,)),
        (ExpectedImprovement(), lambda x: -_distance(x), (1.0,)),
        (EHVIAcquisition(), _two_distances, (-1.0, -1.0)),
        (SMSEGOAcquisition(), _two_distances, (-1.0, -1.0)),
        (ParEGOAcquisition(), _two_distances, (-1.0, -1.0)),
        (BatchExpectedImprovement(n_draws=64), _distance, (-1.0,)),
    ],
    ids=["ei", "ei-max", "ehvi", "smsego", "parego", "qei"],
)
def test_an_incumbent_comes_from_the_rows_inside_the_bounds(
    acquisition, func, direction
) -> None:
    inside, everything = _split(_archive_with_outside_rows(func, direction))
    assert len(inside) < len(everything)
    x = np.array([[0.2, 0.1], [0.8, 0.7], [0.4, -0.4]])
    prediction = SurrogatePrediction.objective(
        value=_values(func, x), std=np.full((3, len(direction)), 2.0), x=x
    )

    def scores(archive: Any) -> Any:
        rng = np.random.default_rng(3)
        score = acquisition.evaluate(
            x, prediction, archive, rng=rng, direction=direction
        )
        return score.scores

    expected, found = scores(inside), scores(everything)
    np.testing.assert_array_equal(found, expected)
    without_column = everything.extract(np.arange(len(everything)))
    del without_column._schema["in_bounds"]
    assert not np.array_equal(scores(without_column), expected)


def test_logged_values_come_from_the_rows_inside_the_bounds(caplog) -> None:
    from saealib.indicators import hypervolume

    single = _archive_with_outside_rows(_distance, (-1.0,))
    double = _archive_with_outside_rows(_two_distances, (-1.0, -1.0))
    common: dict[str, Any] = {"gen": 1, "fe": 0, "population": single}
    reference = np.array([60.0, 90.0])
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        ctx: Any = SimpleNamespace(
            archive=single.extract(np.arange(len(single))),
            n_obj=1,
            comparator=SingleObjectiveComparator(),
            problem=_problem(_distance, direction=(-1.0,)),
            **common,
        )
        logging_generation(GenerationStartEvent(ctx=ctx))
        ctx = SimpleNamespace(
            archive=double,
            n_obj=2,
            comparator=object(),
            problem=_problem(_two_distances, direction=(-1.0, -1.0)),
            **common,
        )
        logging_generation(GenerationStartEvent(ctx=ctx))
        logging_generation_hv(reference)(GenerationStartEvent(ctx=ctx))
    single_text, double_text, volume_text = (r.getMessage() for r in caplog.records)
    assert f"{_distance([0.5, 0.5])}" in single_text
    assert "Front1 size: 1." in double_text
    volume = hypervolume(_values(_two_distances, [[0.5, 0.5]]), reference)
    assert volume_text.endswith(f"HV: {volume:.6g}")


@pytest.mark.parametrize("result_format", ["csv", "hdf5"])
def test_the_archive_table_of_an_experiment_names_the_outside_rows(
    tmp_path, result_format
) -> None:
    if result_format == "hdf5":
        pytest.importorskip("h5py")
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=_stored(),
        termination=max_gen(0),
    )
    out = tmp_path / "run"
    with pytest.warns(RuntimeWarning, match=OUTSIDE):
        run_trial(optimizer, seed=0, output_dir=out, result_format=result_format)
    if result_format == "hdf5":
        archive = read_hdf5_trial(out / "trial.h5")["archive"]
        x, flags = np.asarray(archive["x"]), np.asarray(archive["in_bounds"])
    else:
        header, *rows = csv.reader((out / "archive.csv").read_text().splitlines())
        table = [dict(zip(header, row, strict=True)) for row in rows]
        x = np.array([[float(row["x0"]), float(row["x1"])] for row in table])
        flags = np.array([row["in_bounds"] == "True" for row in table])
    assert flags.dtype == np.bool_ and np.count_nonzero(~flags) == 3
    np.testing.assert_array_equal(flags, np.all(np.abs(x) <= 1.0, axis=1))


def test_a_row_entering_outside_during_the_run_warns_once() -> None:
    class Leaving(DirectStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            candidates = proposal.candidates
            if len(candidates):
                x = np.array(candidates.get_array("x"))
                x[0] = [2.0, 2.0 - 0.01 * len(calls)]
                calls.append(1)
                candidates.update_array("x", x)
            return proposal

    calls: list[int] = []
    algorithm = GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )
    optimizer = Optimizer(
        _problem(),
        strategy=Leaving(4, algorithm=algorithm),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(3),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.step()
        with pytest.warns(
            RuntimeWarning, match="outside the bounds entered.*never the answer"
        ) as caught:
            runtime.run()
        assert len(caught) == 1
        archive = runtime.optimizer.observation.archive
        assert np.count_nonzero(~archive.get_array("in_bounds")) == 3
        assert np.all(np.abs(runtime.result().x) <= 1.0)


class _Writing(Rows):
    """Write rows into the archive with ``write`` and return the given rows."""

    def __init__(self, write: Any, x: Any) -> None:
        super().__init__(x)
        self.write = write

    def initial_candidates(self, population, archive, *, limit):
        self.write(archive)
        return super().initial_candidates(population, archive, limit=limit)


def _add_one(archive: Any, x: Any, **columns: Any) -> None:
    archive.extend({"x": np.array([x]), "f": np.zeros((1, 1)), **columns})


def _set_row(archive: Any, name: str, value: Any) -> None:
    values = np.array(archive.get_array(name))
    values[-1] = value
    archive.update_array(name, values)


def _append_outside(archive: Any) -> None:
    archive.append(x=np.array([2.0, 2.0]), f=np.zeros(1))


def _move_outside(archive: Any) -> None:
    _add_one(archive, [0.5, 0.0])
    _set_row(archive, "x", 2.0)


def _update_rows_outside(archive: Any) -> None:
    _add_one(archive, [0.5, 0.0])
    archive.update_rows([len(archive) - 1], {"x": np.array([[2.0, 2.0]])})


def _hide_outside(archive: Any) -> None:
    _add_one(archive, [2.0, 2.0])
    _set_row(archive, "in_bounds", True)


ARCHIVE_WRITES = [_append_outside, _move_outside, _update_rows_outside, _hide_outside]


@pytest.mark.parametrize("write", ARCHIVE_WRITES)
def test_every_way_an_initializer_writes_the_archive_gives_the_column(write) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=_Writing(write, INSIDE_X),
        termination=max_gen(1),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^1 {OUTSIDE}"),
    ):
        runtime.step()
        archive = runtime.optimizer.observation.archive
        assert archive.get_array("in_bounds").tolist() == [True] * len(INSIDE_X) + [
            False
        ]
        runtime.run()
        assert np.all(np.abs(runtime.result().x) <= 1.0)


@pytest.mark.parametrize("write", ARCHIVE_WRITES)
@pytest.mark.parametrize("method", ["propose", "apply_results"])
def test_a_strategy_writing_the_archive_cannot_make_an_outside_row_the_answer(
    write, method
) -> None:
    class Strategy(DirectStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            if method == "propose":
                write(archive)
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            population = super().apply_results(
                results, population, archive, comparator=comparator
            )
            if method == "apply_results":
                write(archive)
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=Strategy(4, algorithm=_ga()),
        initializer=Rows(INSIDE_X),
        termination=max_gen(1),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match="entered the archive during the run"),
    ):
        runtime.run()
        archive = runtime.optimizer.observation.archive
        x = archive.get_array("x")
        assert np.count_nonzero(~archive.get_array("in_bounds")) == 1
        np.testing.assert_array_equal(
            archive.get_array("in_bounds"), np.all(np.abs(x) <= 1.0, axis=1)
        )
        assert np.all(np.abs(runtime.result().x) <= 1.0)


@pytest.mark.parametrize("name", ["add", "extend"])
def test_rows_an_initializer_writes_into_the_archive_get_the_column(name) -> None:
    class Writing(Rows):
        def initial_candidates(self, population, archive, *, limit):
            x, f = np.array([[2.0, 0.0], [0.5, 0.0]]), np.zeros((2, 1))
            if name == "extend":
                archive.extend({"x": x, "f": f})
            else:
                for row in range(2):
                    archive.add(x=x[row], f=f[row], id=900 + row)
            return super().initial_candidates(population, archive, limit=limit)

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=Writing(INSIDE_X),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^1 {OUTSIDE}"),
    ):
        runtime.run()
        observation = runtime.optimizer.observation
        flags = dict(
            zip(
                map(tuple, observation.archive.get_array("x").tolist()),
                observation.archive.get_array("in_bounds").tolist(),
                strict=True,
            )
        )
        assert (flags[2.0, 0.0], flags[0.5, 0.0]) == (False, True)
        assert np.all(np.abs(observation.population.get_array("x")) <= 1.0)


def test_a_component_reads_the_column_right_after_it_adds_rows() -> None:
    seen: list[list[bool]] = []

    def write(archive: Any) -> None:
        archive.extend({"x": np.array([[2.0, 0.0], [0.7, 0.0]]), "f": np.zeros((2, 1))})
        archive.add(x=np.array([0.0, 2.0]), f=np.zeros(1), id=900)
        seen.append(archive.get_array("in_bounds").tolist())

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=_Writing(write, INSIDE_X),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^2 {OUTSIDE}"),
    ):
        runtime.run()
    assert seen == [[False, True, False]]


def test_the_joined_result_of_islands_keeps_the_column() -> None:
    problem = _problem()
    islands = [
        Optimizer(
            problem.derive(),
            strategy=_direct(),
            initializer=initializer,
            termination=max_gen(1),
        )
        for initializer in (_stored(), LHSInitializer(6, 6))
    ]
    root = Islands(islands, problem=problem, migration_interval=1, migration_size=1)
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}"),
    ):
        runtime.run()
        result = runtime.result()
    assert np.count_nonzero(~result.archive.get_array("in_bounds")) == 3
    assert np.all(np.abs(result.x) <= 1.0)


def test_the_outside_rows_of_a_failed_attempt_are_counted_once() -> None:
    attempts: list[int] = []

    class Failing(Islands):
        def initialize(self, population, archive, pareto_archive, *, limit) -> Any:
            proposal = super().initialize(
                population, archive, pareto_archive, limit=limit
            )
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("after the islands advanced")
            return proposal

    problem = _problem()
    island = Optimizer(
        problem.derive(),
        strategy=_direct(),
        initializer=_stored(),
        termination=max_gen(1),
    )
    root = Failing([island], problem=problem, migration_interval=0)
    with root.create_runtime(seed=0) as runtime:
        with pytest.raises(RuntimeError, match="after the islands"):
            runtime.step()
        with pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}"):
            runtime.step()
    assert len(attempts) == 2


@pytest.mark.parametrize("name", ["branch", "solve"])
def test_a_copy_treats_stored_rows_outside_the_bounds_the_same_way(name) -> None:
    seen: list[Any] = []

    def action(caller: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        if name == "solve":
            seen.append(caller.solve(caller.inner, key="copy"))
            return
        copy = caller.branch(caller.inner, key="copy")
        for _ in range(3):
            copy.step_once()
        seen.append(copy.observation)

    caller = Caller(action)
    problem = _problem()
    caller.inner = Optimizer(
        problem.derive(),
        strategy=_direct(),
        initializer=_stored(),
        termination=max_gen(2),
    )
    root = Optimizer(
        problem,
        strategy=caller,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}") as caught,
    ):
        runtime.run()
    assert len(caught) == 1
    (observation,) = seen
    assert observation.gen == 2
    assert np.count_nonzero(~observation.archive.get_array("in_bounds")) == 3
    assert np.all(np.abs(observation.population.get_array("x")) <= 1.0)
    assert np.all(np.abs(observation.pareto_archive.get_array("x")) <= 1.0)


@pytest.mark.parametrize(
    "manager",
    [
        lambda: GlobalSurrogateManager(
            RBFSurrogate(kernel=GaussianKernel()), ArchiveObjectiveSet()
        ),
        lambda: GlobalSurrogateManager(SklearnGPRSurrogate(), ArchiveObjectiveSet()),
        lambda: LocalSurrogateManager(
            RBFSurrogate(kernel=GaussianKernel()), KNNObjectiveSet(15)
        ),
    ],
    ids=["rbf", "gp", "local"],
)
def test_surrogates_learn_from_an_archive_half_outside_the_bounds(
    checked_runtime, manager
) -> None:
    fitted: list[np.ndarray] = []
    predicted: list[np.ndarray] = []

    def watch(built: Any) -> Any:
        fit, predict = built.surrogate.fit, built.surrogate.predict

        def recording_fit(train_x: Any, train_y: Any) -> None:
            fitted.append(np.array(train_x))
            fit(train_x, train_y)

        def recording_predict(test_x: Any) -> Any:
            prediction = predict(test_x)
            predicted.append(np.asarray(prediction.value))
            return prediction

        object.__setattr__(built.surrogate, "fit", recording_fit)
        object.__setattr__(built.surrogate, "predict", recording_predict)
        return built

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-1, 1, (10, 2)), rng.uniform(5, 50, (10, 2))])
    problem, recorder = recorded_problem(_problem())
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            algorithm=_ga(),
            surrogate_manager=watch(manager()),
            acquisition=MeanPrediction(),
            evaluation_ratio=0.5,
        ),
        initializer=Rows(x, _values(_distance, x), size=8),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=1, recorder=recorder) as runtime:
        with pytest.warns(RuntimeWarning, match=f"^10 {OUTSIDE}"):
            runtime.run()
        assert np.all(np.abs(runtime.result().x) <= 1.0)
    assert predicted and all(np.isfinite(values).all() for values in predicted)
    assert max(float(np.max(rows)) for rows in fitted) > 5.0


# ------------------------------------------------- too few rows inside the bounds


def test_only_stored_rows_outside_the_bounds_finish_without_evaluating() -> None:
    calls: list[Any] = []
    optimizer = Optimizer(
        _problem(lambda x: calls.append(x) or _distance(x)),
        strategy=_direct(),
        initializer=_stored(x=OUTSIDE_X),
        termination=max_gen(1),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}"),
    ):
        runtime.run()
        with pytest.warns(RuntimeWarning, match="no true answer"):
            result = runtime.result()
        assert result.x is None
        assert result.f is None
        assert result.feasible is False
        assert result.best() is None
        assert result.front() == (None, None)
        assert len(result.pareto_archive) == 0
    assert calls == []


class _NeverEmpty(SingleObjectiveComparator):
    """Refuse to rank nothing."""

    def rank_population(self, population):  # ty: ignore[incompatible-method-override]
        assert len(population), "asked to rank no row"
        return super().rank_population(population)


def test_a_run_without_an_initial_population_accepts_only_outside_rows() -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=Rows(OUTSIDE_X, _values(_distance, OUTSIDE_X), size=0),
        termination=max_gen(0),
        comparator=_NeverEmpty(),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}"),
    ):
        runtime.run()
        observation = runtime.optimizer.observation
        assert (len(observation.archive), len(observation.population)) == (3, 0)
        assert len(observation.pareto_archive) == 0
        with pytest.warns(RuntimeWarning, match="no true answer"):
            result = runtime.result()
        assert result.x is None
        assert result.f is None
        assert result.feasible is False
        assert result.best() is None
        assert result.front() == (None, None)
        assert len(result.pareto_archive) == 0
        assert result.ctx.finish_reason == "termination"


def test_a_candidate_left_to_evaluate_supplies_the_initial_population(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_problem())
    x = np.concatenate([OUTSIDE_X, [[5.0, 0.25], [0.0, 0.5]]])
    f = _values(_distance, x)
    f[3:] = np.nan
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(x, f),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0, recorder=recorder) as runtime:
        with pytest.warns(RuntimeWarning, match=f"^3 {OUTSIDE}"):
            runtime.step()
        observation = runtime.optimizer.observation
        assert observation.fe == 2
        assert sorted(observation.population.get_array("x").tolist()) == [
            [0.0, 0.5],
            [1.0, 0.25],
        ]
        runtime.run()


# --------------------------------------------- stored rows without g or a valid type


def _constrained(func: Any = _distance) -> Problem:
    return _problem(func, constraints=[InequalityConstraint(lambda x: float(x[0]))])


@pytest.mark.parametrize("g", [None, [[0.0], [math.nan], [0.0], [0.0]]])
def test_stored_rows_without_constraint_values_are_refused(g) -> None:
    calls: list[Any] = []
    problem = _constrained(lambda x: calls.append(x) or _distance(x))
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(INSIDE_X, _values(_distance, INSIDE_X), g),
        termination=max_gen(1),
    )
    count = 4 if g is None else 1
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.raises(
            ValidationError, match=rf"^{count} stored.*problem\.evaluate_constraints"
        ),
    ):
        runtime.step()
    assert calls == []


def test_a_mix_of_stored_and_new_rows_needs_g_only_for_the_stored(
    checked_runtime,
) -> None:
    problem, recorder = recorded_problem(_constrained())
    f = _values(_distance, INSIDE_X)
    g = np.array([problem.evaluate_constraints(row) for row in INSIDE_X])
    f[2:], g[2:] = np.nan, np.nan
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows(INSIDE_X, f, g),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0, recorder=recorder) as runtime:
        runtime.step()
        assert runtime.optimizer.observation.fe == 2
        runtime.run()


def test_a_rebuilt_pareto_archive_matches_the_running_archive(checked_runtime) -> None:
    problem, recorder = recorded_problem(
        _problem(constraints=[InequalityConstraint(lambda x: float(x[0]) - 5.0)])
    )
    x = np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]])
    f = _values(_distance, x)
    g = np.array([[float(row[0] - 5.0)] for row in x])
    optimizer = Optimizer(
        problem,
        strategy=ScriptedStrategy(n=0),
        initializer=Rows(x, f, g),
        termination=max_gen(2),
        violation_aggregator=_Weighted(1.0),
    )
    with checked_runtime(
        optimizer,
        seed=1,
        recorder=recorder,
        history_channels=("summary", "front"),
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        before = runtime.optimizer.observation
        assert collection_ids(before.archive) == [0, 2]
        assert collection_ids(before.pareto_archive) == [0]
        runtime.request(SetParameter("violation_aggregator", "weight", 2.0))
        assert runtime.step() is StepStatus.ADVANCED
        after = runtime.optimizer.observation
        assert collection_ids(after.archive) == [0, 2]
        assert collection_ids(after.pareto_archive) == [0]
        for name in ("id", "x", "f", "g", "cv"):
            np.testing.assert_array_equal(
                np.asarray(after.pareto_archive.get_array(name))[
                    : len(after.pareto_archive)
                ],
                np.asarray(before.pareto_archive.get_array(name))[
                    : len(before.pareto_archive)
                ],
            )


@pytest.mark.parametrize("returned", [4, 0])
@pytest.mark.parametrize("how", ["add", "extend", "append"])
def test_rows_written_into_the_archive_need_g_like_returned_ones(how, returned) -> None:
    def write(archive: Any) -> None:
        identity = {"id": 900} if how == "add" else {}
        if how == "extend":
            _add_one(archive, [0.9, 0.9])
        else:
            getattr(archive, how)(x=np.array([0.9, 0.9]), f=np.zeros(1), **identity)

    calls: list[Any] = []
    optimizer = Optimizer(
        _constrained(lambda x: calls.append(x) or 0.0),
        strategy=_direct(),
        initializer=_Writing(write, INSIDE_X[:returned]),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.raises(ValidationError, match="1 stored rows carry 'f' but no 'g'"),
    ):
        runtime.run()
    assert not calls


def test_a_written_row_gets_its_violation_and_enters_the_pareto_archive() -> None:
    def write(archive: Any) -> None:
        archive.extend(
            {
                "x": np.array([[0.9, 0.9], [0.1, 0.1]]),
                "f": np.array([[-9.0], [-1.0]]),
                "g": np.array([[0.5], [-0.5]]),
            }
        )

    optimizer = Optimizer(
        _constrained(),
        strategy=_direct(),
        initializer=_Writing(write, INSIDE_X),
        termination=max_gen(0),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        archive = observation.archive
        written = dict(
            zip(archive.get_array("f")[:, 0], archive.get_array("cv"), strict=True)
        )
        assert (written[-9.0], written[-1.0]) == (0.5, 0.0)
        assert observation.pareto_archive.get_array("f").tolist() == [[-1.0]]
        assert runtime.result().f.tolist() == [-1.0]


@pytest.mark.parametrize("returned", [OUTSIDE_X, np.empty((0, 2))])
def test_a_run_with_only_outside_rows_finishes_with_an_empty_result(
    returned,
) -> None:
    initializer = _Writing(_hide_outside, returned)
    if len(returned):
        initializer.f = _values(_distance, returned)
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=initializer,
        termination=max_gen(1),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        with pytest.warns(RuntimeWarning, match=OUTSIDE):
            runtime.run()
        with pytest.warns(RuntimeWarning, match="no true answer"):
            result = runtime.result()
        assert result.x is None
        assert result.f is None
        assert result.feasible is False
        assert len(result.pareto_archive) == 0


def test_a_written_row_counts_as_truly_evaluated() -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=_Writing(
            lambda archive: archive.extend(
                {"x": INSIDE_X, "f": _values(_distance, INSIDE_X).reshape(-1, 1)}
            ),
            [[0.3, 0.3]],
        ),
        termination=max_gen(0),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.fe == 1
        for rows in (observation.archive, observation.population):
            assert len(rows) == len(INSIDE_X) + 1
            assert set(rows.get_array("objective_source").tolist()) == {0}


def test_a_written_row_must_fit_the_variable_types() -> None:
    problem = _problem(variables=[ContinuousVariable(-1, 1), IntegerVariable(-1, 1)])
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=_Writing(
            lambda archive: _add_one(archive, [0.5, 0.5]), [[0.1, 0.0]]
        ),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.raises(ValidationError, match="IntegerVariable cannot take"),
    ):
        runtime.run()


@pytest.mark.parametrize("fails", [False, True])
def test_the_default_of_g_is_only_changed_while_the_initializer_runs(fails) -> None:
    defaults: list[Any] = []
    held: list[Any] = []

    class Watching(Rows):
        def initial_candidates(self, population, archive, *, limit):
            held[:] = [population, archive]
            defaults.append(population.schema["g"].default)
            if fails and len(defaults) == 1:
                raise RuntimeError("no rows yet")
            return super().initial_candidates(population, archive, limit=limit)

    optimizer = Optimizer(
        _constrained(),
        strategy=_direct(),
        initializer=Watching(INSIDE_X),
        termination=max_gen(1),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        if fails:
            with pytest.raises(RuntimeError, match="no rows yet"):
                runtime.step()
            assert [c.schema["g"].default for c in held] == [0.0, 0.0]
        runtime.run()
        observation = runtime.optimizer.observation
        assert all(math.isnan(value) for value in defaults)
        for collection in (observation.population, observation.archive, *held):
            assert collection.schema["g"].default == 0.0


class _Even(Variable):
    """Accept even numbers only."""

    lb = 0.0
    ub = 10.0

    def repair(self, x):
        return np.round(np.asarray(x, dtype=float) / 2.0) * 2.0


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        (IntegerVariable(0, 5), 1.5, "IntegerVariable cannot take"),
        (IntegerVariable(0, 5), 7.5, "IntegerVariable cannot take"),
        (CategoricalVariable(["a", "b"]), 0.5, "CategoricalVariable cannot take"),
        (CategoricalVariable(["a", "b"]), 2.0, "CategoricalVariable cannot take"),
        (_Even(), 3.0, "_Even cannot take"),
        (ContinuousVariable(0.0, 1.0), math.nan, "finite values"),
        (ContinuousVariable(0.0, 1.0), math.inf, "finite values"),
    ],
)
def test_a_stored_value_its_variable_cannot_take_is_refused(
    variable, value, message
) -> None:
    calls: list[Any] = []
    problem = Problem(
        lambda x: calls.append(x) or 1.0,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(0.0, 1.0), variable],
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows([[0.5, 0.0], [0.5, value]], [1.0, 1.0]),
        termination=max_gen(1),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.raises(ValidationError, match=message),
    ):
        runtime.step()
    assert calls == []


def test_a_stored_integer_beyond_its_range_is_a_row_outside_the_bounds() -> None:
    problem = Problem(
        _sphere,
        dim=1,
        n_obj=1,
        direction=np.array([1.0]),
        variables=[IntegerVariable(0, 5)],
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=Rows([[3.0], [9.0]], [9.0, 81.0]),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^1 {OUTSIDE}"),
    ):
        runtime.run()
        assert runtime.result().x.tolist() == [3.0]


# ----------------------------------------------------- duplicates and the column


@pytest.mark.parametrize("constrained", [False, True])
def test_rounded_duplicates_keep_the_initial_population_size(
    checked_runtime, constrained
) -> None:
    problem, recorder = recorded_problem(
        Problem(
            _sphere,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[IntegerVariable(0, 1), IntegerVariable(0, 3)],
            constraints=[InequalityConstraint(lambda x: 1.5 - float(x[1]))]
            if constrained
            else None,
        )
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(),
        initializer=RandomInitializer(20, 20),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0, recorder=recorder) as runtime:
        runtime.step()
        observation = runtime.optimizer.observation
        population = observation.population
        ids = collection_ids(population)
        assert (len(ids), len(set(ids)), observation.fe) == (20, 20, 20)
        x = np.asarray(population.get_array("x"))
        f = np.sum(x**2, axis=1)
        cv = np.maximum(1.5 - x[:, 1], 0.0) if constrained else np.zeros(20)
        assert np.any(cv > 0) == constrained
        np.testing.assert_array_equal(population.get_array("f")[:, 0], f)
        np.testing.assert_array_equal(population.get_array("cv"), cv)
        ranks = list(zip(cv > 0, cv, np.where(cv > 0, 0.0, f), strict=True))
        assert ranks == sorted(ranks)
        assert len(observation.archive) == len(np.unique(x, axis=0)) < 20
        runtime.run()
    assert len(recorder.objective_calls) == 24


def test_a_population_short_for_another_reason_is_not_filled() -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=Rows(STORED_X, _values(_distance, STORED_X), size=6),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=OUTSIDE),
    ):
        runtime.run()
        assert len(runtime.optimizer.observation.population) == 4


def test_an_initializer_may_leave_its_population_size_undeclared_as_none() -> None:
    initializer = _stored(x=np.concatenate([INSIDE_X, [[2.0, 2.0]]]))
    initializer.n_init_population = None
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=initializer,
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^1 {OUTSIDE}"),
    ):
        runtime.run()
        assert len(runtime.optimizer.observation.population) == len(INSIDE_X)


def test_outside_rows_are_last_and_their_duplicates_do_not_fill_the_population() -> (
    None
):
    x = np.array([[2.0, 2.0], [2.0, 2.0], [0.5, 0.0], [0.5, 0.0], [0.1, 0.0]])
    f = _values(_distance, x)
    f[4] = np.nan
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=Rows(x, f, size=4),
        termination=max_gen(0),
    )
    with (
        optimizer.create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=f"^1 {OUTSIDE}"),
    ):
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.archive.get_array("x").tolist() == [
            [0.5, 0.0],
            [0.1, 0.0],
            [2.0, 2.0],
        ]
        population = observation.population
        assert population.get_array("x").tolist() == [
            [0.5, 0.0],
            [0.5, 0.0],
            [0.1, 0.0],
        ]
        assert population.get_array("objective_source").tolist() == [0, 0, 0]


def test_a_failed_initial_candidate_does_not_fill_the_population() -> None:
    def failing(x: Any) -> float:
        if x[0] == 0.9:
            raise ValueError("no value")
        return _distance(x)

    with (
        strategy_runtime_context(
            _problem(failing),
            _direct(),
            initializer=Rows([[0.9, 0.0], [0.5, 0.0], [0.1, 0.0]], size=3),
            termination=max_gen(0),
            max_pending=3,
            on_failure="skip",
        ) as runtime,
        pytest.warns(RuntimeWarning, match="skipped"),
    ):
        runtime.step()
        population = runtime.optimization.observation.population
        assert population.get_array("x").tolist() == [[0.5, 0.0], [0.1, 0.0]]


def test_the_pymoo_size_error_names_the_rows_left_out_and_its_remedy_works() -> None:
    ga = pytest.importorskip("pymoo.algorithms.soo.nonconvex.ga").GA
    x = np.concatenate([[[2.0, 2.0], [2.0, 0.0]], INSIDE_X[:4]])

    def build(size: int) -> Optimizer:
        return Optimizer(
            _problem(),
            strategy=DirectStrategy(algorithm=PymooAlgorithm(ga(pop_size=size))),
            initializer=Rows(x, _values(_distance, x), size=size),
            termination=max_gen(1),
        )

    with (
        build(6).create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=OUTSIDE),
        pytest.raises(ConfigurationError) as raised,
    ):
        runtime.run()
    message = str(raised.value)
    assert "2 rows outside the bounds were left out" in message
    assert "at least 6 initial rows inside" in message
    assert "set both pop_size and n_init_population to 4" in message
    with (
        build(4).create_runtime(seed=0) as runtime,
        pytest.warns(RuntimeWarning, match=OUTSIDE),
    ):
        runtime.run()
        assert runtime.optimizer.observation.gen == 1


def test_the_runtime_alone_sets_the_column() -> None:
    class Declaring(DirectStrategy):
        def get_required_attrs(self, problem):
            return [PopulationAttribute("in_bounds", np.bool_, (), default=True)]

    optimizer = Optimizer(
        _problem(),
        strategy=Declaring(4, algorithm=_ga()),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match="'in_bounds'"):
        optimizer.create_runtime(seed=0)
    archive = _archive_with_outside_rows(_distance, (-1.0,))
    with pytest.raises(ValidationError, match="in_bounds"):
        archive.extract(np.arange(len(archive))).drop_columns(["in_bounds"])


# ------------------------------------------------------------ repeated evaluation


def _repeated(rows: int, replicates: int, func: Any = _distance, **options: Any):
    initializer = Rows(np.linspace(-0.9, 0.9, 2 * rows).reshape(rows, 2), size=rows)
    hard = options.pop("hard_max_fe", None)
    problem = _problem(func)
    if hard is not None:
        problem = problem.derive(hard_max_fe=hard)
    optimizer = Optimizer(
        problem,
        strategy=_direct(evaluation_planner=RepeatedEvaluation(replicates)),
        initializer=initializer,
        **options,
    )
    return optimizer


def test_repeated_initial_rows_average_and_charge_every_replicate() -> None:
    calls: list[float] = []

    def noisy(x: Any) -> float:
        calls.append(_distance(x) + len(calls))
        return calls[-1]

    optimizer = _repeated(4, 3, noisy, termination=max_gen(0))
    with optimizer.create_runtime(seed=0, evaluator=SerialEvaluator()) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        assert runtime.optimizer.observation.fe == len(calls) == 12
        order = np.argsort(archive.get_array("id"))
        found = np.asarray(archive.get_array("f"))[order, 0]
    np.testing.assert_allclose(found, np.reshape(calls, (3, 4)).mean(axis=0))


@pytest.mark.parametrize("budget", [12, 11])
def test_a_hard_budget_covers_every_initial_replicate(budget) -> None:
    Rows.limits.clear()
    optimizer = _repeated(4, 3, hard_max_fe=budget, termination=max_gen(5))
    if budget == 11:
        with pytest.raises(ConfigurationError, match=r"12 initial evaluations.*is 11"):
            optimizer.create_runtime(seed=0)
        return
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        assert runtime.optimizer.observation.fe == 12
    assert Rows.limits == [4]


def test_a_soft_limit_below_the_initial_replicates_still_evaluates_them_all() -> None:
    optimizer = _repeated(4, 3, termination=max_fe(5))
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        assert runtime.optimizer.observation.fe == 12
        assert len(runtime.optimizer.observation.population) == 4


@pytest.mark.parametrize("limits", [{"max_reserved_fe": 5}, {"max_pending": 4}])
def test_replicated_initial_rows_are_split_over_rows_and_averaged(limits) -> None:
    calls: dict[tuple[float, ...], list[float]] = {}

    def noisy(x: Any) -> float:
        seen = calls.setdefault(tuple(x), [])
        value = _distance(x) + 10.0 ** len(seen)
        seen.append(value)
        return value

    optimizer = _repeated(8, 3, noisy, termination=max_gen(0))
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=1, **limits)
    with optimizer.create_runtime(seed=0, evaluator=evaluator) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.fe == 24
        x, f = (observation.archive.get_array(name) for name in ("x", "f"))
        assert len(x) == len(calls) == 8
        for row, value in zip(x, f, strict=True):
            assert len(calls[tuple(row)]) == 3
            assert value[0] == pytest.approx(np.mean(calls[tuple(row)]))


def test_replicated_initial_rows_use_every_free_evaluation_slot() -> None:
    evaluator = HeldEvaluator()
    evaluator.hold_new = True
    with strategy_runtime_context(
        _problem(),
        _direct(evaluation_planner=RepeatedEvaluation(2)),
        evaluator,
        initializer=RandomInitializer(8, 8),
        max_pending=4,
    ) as run:
        run.step()
        assert [len(item.candidate_ids) for item in evaluator.submitted] == [2] * 4


def test_a_hard_budget_below_the_replicates_is_refused_without_a_declared_size() -> (
    None
):
    problem = _problem().derive(hard_max_fe=2)
    for replicates in (3, 2):
        optimizer = Optimizer(
            problem,
            strategy=_direct(evaluation_planner=RepeatedEvaluation(replicates)),
            initializer=Rows([[0.5, 0.0]]),
            termination=max_gen(5),
        )
        if replicates == 3:
            with pytest.raises(ConfigurationError, match=r"budget is 2.*3 replicates"):
                optimizer.create_runtime(seed=0)
            continue
        with optimizer.create_runtime(seed=0) as runtime:
            runtime.run()
            assert runtime.optimizer.observation.fe == 2
