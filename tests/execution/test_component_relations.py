"""Relations between pairs of runs over smaller component sets."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _support.component_catalog import (
    CaseConfig,
    GuardedInitializer,
    build_algorithm,
    build_comparator,
    build_evaluator,
    build_initializer,
    build_strategy,
    make_problem,
)
from _support.invariants import assert_same_publication
from _support.known_defects import DISCRETE_PROFILES, failure_defect, matching_defects
from _support.values import recorded_problem

from saealib import (
    Algorithm,
    ArchiveObjectiveSet,
    AsyncEvaluator,
    DirectStrategy,
    EvaluationLimits,
    FeasibilityClassificationSet,
    GlobalSurrogateManager,
    InequalityConstraint,
    Initializer,
    JoblibEvaluator,
    LevelBasedSet,
    MeanPrediction,
    Optimizer,
    Population,
    PopulationAttribute,
    PreSelectionStrategy,
    Problem,
    ReferencePointComparisonSet,
    SerialEvaluator,
    Surrogate,
    TopKBipartitionSet,
    TopKEvaluation,
    TrueOnlyFeedback,
    f_target,
    max_steps,
    stalled,
)
from saealib.surrogate import SurrogatePrediction


def _case(**kw: Any) -> CaseConfig:
    base = CaseConfig(
        problem="single_min_2d",
        algorithm="ga_blx_uniform",
        strategy="direct",
        surrogate="none",
        acquisition="mean",
        training_set="default",
        planner="all",
        feedback="true",
        comparator="single",
        initializer="lhs",
        evaluation_path="row",
        context="root",
        change="none",
        seed=1,
    )
    return replace(base, **kw)


def _termination(case: CaseConfig) -> Any:
    return max_steps(2 + (case.seed - 1) // 2)


def _initializer(case: CaseConfig) -> Any:
    inner = build_initializer(case.initializer)
    return GuardedInitializer(inner) if case.problem in DISCRETE_PROFILES else inner


def _optimizer(
    case: CaseConfig, problem: Problem, initializer: Any = None
) -> Optimizer:
    algorithm = build_algorithm(case.algorithm, problem)
    strategy, _, _, _ = build_strategy(case, problem, algorithm)
    return Optimizer(
        problem,
        strategy=strategy,
        initializer=_initializer(case) if initializer is None else initializer,
        termination=_termination(case),
        comparator=build_comparator(case.comparator, problem),
    )


class _Run:
    def __init__(self, recorder: Any, observations: list[Any], result: Any) -> None:
        self.recorder, self.observations, self.result = recorder, observations, result


def _run(
    checked_runtime: Any,
    case: CaseConfig,
    *,
    raw: Problem | None = None,
    evaluator: Any = None,
    policy: Any = None,
    initializer: Any = None,
    collect: bool = False,
) -> _Run:
    raw = make_problem(case.problem, case.evaluation_path)[0] if raw is None else raw
    wrapped, recorder = recorded_problem(raw)
    optimizer = _optimizer(case, wrapped, initializer)
    evaluator = build_evaluator(case) if evaluator is None else evaluator
    options: dict[str, Any] = {
        "seed": case.seed,
        "history_channels": ("summary", "front"),
        "recorder": recorder,
    }
    if evaluator is not None:
        options["evaluator"] = evaluator
    if policy is not None:
        options["policy"] = policy
    observations: list[Any] = []
    with checked_runtime(optimizer, **options) as runtime:
        if collect:
            observations = list(runtime.iterate())
        else:
            runtime.run()
        result = runtime.result()
        observations = observations or [runtime.optimizer.observation]
        view = type(
            "ResultView",
            (),
            {
                "x": np.array(result.x, copy=True),
                "f": np.array(result.f, copy=True),
                "fe": int(result.fe),
            },
        )()
    return _Run(recorder, observations, view)


def _assert_same_observation(left: Any, right: Any) -> None:
    assert_same_publication(left, right)
    assert set(left.pareto_archive.schema) == set(right.pareto_archive.schema)
    for name in left.pareto_archive.schema:
        np.testing.assert_array_equal(
            left.pareto_archive.get_array(name), right.pareto_archive.get_array(name)
        )


def _state(value: Any, seen: set[int] | None = None) -> Any:
    seen = set() if seen is None else seen
    if isinstance(value, np.ndarray):
        return ("array", value.shape, str(value.dtype), value.tobytes())
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return ("scalar", value)
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_state(item, seen) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((_state(k, seen), _state(v, seen)) for k, v in value.items())),
        )
    if callable(value) or isinstance(value, type):
        return (
            "callable",
            getattr(value, "__module__", None),
            type(value).__qualname__,
        )
    if id(value) in seen:
        return ("cycle", type(value).__name__)
    seen.add(id(value))
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        public = {
            n: v
            for n, v in attributes.items()
            if not n.startswith("_") or n == "__saealib_construction__"
        }
        return (
            "object",
            type(value).__module__,
            type(value).__qualname__,
            tuple(sorted((n, _state(v, seen)) for n, v in public.items())),
        )
    slots = getattr(type(value), "__slots__", ())
    if slots:
        return (
            "slots",
            type(value).__qualname__,
            tuple((n, _state(getattr(value, n, None), seen)) for n in slots),
        )
    return ("other", type(value).__qualname__, repr(value))


SAME_SEED_CASES = (
    _case(),
    _case(algorithm="deap_strategy", seed=3),
    _case(
        algorithm="ga_uniform_gaussian",
        strategy="ib",
        surrogate="gpr",
        acquisition="ei",
        planner="ratio",
        feedback="mixed",
        initializer="random",
        seed=2,
    ),
    _case(
        problem="single_min_integer",
        algorithm="ga_discrete",
        strategy="ib",
        surrogate="global_rbf",
        planner="ratio",
        initializer="sobol",
        seed=3,
    ),
    _case(
        problem="multi_min_2d",
        algorithm="ga_sbx_poly",
        strategy="ib",
        surrogate="global_rbf",
        planner="ratio",
        feedback="predicted",
        comparator="pareto",
        evaluation_path="batch",
        initializer="sobol",
        seed=2,
    ),
)


@pytest.mark.parametrize(
    "case", SAME_SEED_CASES, ids=lambda c: f"{c.problem}-{c.algorithm}"
)
def test_same_seed_gives_same_publication_and_components_unchanged(
    checked_runtime: Any, case: CaseConfig
) -> None:
    raw = make_problem(case.problem, case.evaluation_path)[0]
    algorithm = build_algorithm(case.algorithm, raw)
    strategy, _, _, _ = build_strategy(case, raw, algorithm)
    initializer = _initializer(case)
    comparator = build_comparator(case.comparator, raw)
    passed = (algorithm, strategy, initializer, comparator)
    before = _state(passed)
    runs = []
    for _ in range(2):
        wrapped, recorder = recorded_problem(
            make_problem(case.problem, case.evaluation_path)[0]
        )
        optimizer = Optimizer(
            wrapped,
            strategy=strategy,
            initializer=initializer,
            termination=_termination(case),
            comparator=comparator,
        )
        with checked_runtime(
            optimizer,
            seed=case.seed,
            history_channels=("summary", "front"),
            recorder=recorder,
        ) as runtime:
            observations = list(runtime.iterate())
            result = runtime.result()
            runs.append(
                (
                    observations,
                    np.array(result.x, copy=True),
                    np.array(result.f, copy=True),
                    int(result.fe),
                )
            )
    assert before == _state(passed)
    first, second = runs
    assert len(first[0]) == len(second[0])
    for left, right in zip(first[0], second[0]):
        _assert_same_observation(left, right)
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    assert first[3] == second[3]


MIRROR_CASES = (
    _case(),
    _case(algorithm="pso", initializer="random"),
    _case(
        algorithm="ga_uniform_gaussian",
        strategy="ib",
        surrogate="gpr",
        acquisition="ei",
        planner="ratio",
        feedback="mixed",
        initializer="sobol",
        seed=2,
    ),
    _case(
        problem="single_min_constrained", algorithm="ga_sbx_poly", comparator="weighted"
    ),
    _case(
        problem="single_min_integer",
        algorithm="ga_discrete",
        strategy="ib",
        surrogate="global_rbf",
        planner="ratio",
        initializer="random",
        seed=2,
    ),
)


def _mirror(raw: Problem) -> Problem:
    mirrored, original = copy.copy(raw), raw.func

    def negated(x: Any) -> Any:
        value = original(x)
        return -value if isinstance(value, np.ndarray) else -float(value)

    mirrored.func = negated
    mirrored.direction = -np.asarray(raw.direction, dtype=float)
    return mirrored


@pytest.mark.parametrize(
    "case", MIRROR_CASES, ids=lambda c: f"{c.problem}-{c.algorithm}"
)
def test_minimize_f_and_maximize_negated_f_request_same_x_and_negate_values(
    checked_runtime: Any, case: CaseConfig
) -> None:
    raw = make_problem(case.problem, case.evaluation_path)[0]
    minimized = _run(checked_runtime, case, raw=raw)
    mirrored = _run(checked_runtime, case, raw=_mirror(raw))
    left = [c for c in minimized.recorder.objective_calls if not c.failed]
    right = [c for c in mirrored.recorder.objective_calls if not c.failed]
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        np.testing.assert_array_equal(first.x, second.x)
        np.testing.assert_array_equal(
            np.atleast_1d(second.value), -np.atleast_1d(first.value)
        )
    np.testing.assert_array_equal(minimized.result.x, mirrored.result.x)
    np.testing.assert_array_equal(
        np.atleast_1d(mirrored.result.f), -np.atleast_1d(minimized.result.f)
    )


PATH_BASE_CASES = (
    _case(),
    _case(
        problem="single_min_integer",
        algorithm="ga_discrete",
        initializer="sobol",
        seed=2,
    ),
)
PATH = ("row", "batch", "joblib", "async")


class _ReservingEvaluator(SerialEvaluator):
    """Reserve at most two rows at a time."""

    def __init__(self) -> None:
        super().__init__()
        self.evaluation_limits = EvaluationLimits(max_reserved_fe=2)


def _evaluator(path: str, *, on_failure: str = "raise") -> Any:
    if path == "reserving":
        return _ReservingEvaluator()
    if path in {"row", "batch"}:
        return SerialEvaluator(on_failure=on_failure)
    if path == "joblib":
        return JoblibEvaluator(n_jobs=2, backend="threading", on_failure=on_failure)
    return AsyncEvaluator(SerialEvaluator(), max_workers=1, on_failure=on_failure)


def _rows(observation: Any) -> list[tuple[bytes, bytes, bytes, bytes]]:
    a = observation.archive
    xs, fs, cvs = (np.asarray(a.get_array(name)) for name in ("x", "f", "cv"))
    gs = np.asarray(a.get_array("g")) if "g" in a.schema else np.zeros((len(a), 0))
    return sorted(
        (xs[i].tobytes(), fs[i].tobytes(), gs[i].tobytes(), cvs[i].tobytes())
        for i in range(len(a))
    )


@pytest.mark.parametrize("base", PATH_BASE_CASES, ids=lambda c: c.problem)
def test_evaluation_paths_leave_same_rows_for_deterministic_objective(
    checked_runtime: Any, base: CaseConfig
) -> None:
    reference = None
    for path in (*PATH, "reserving"):
        case = replace(base, evaluation_path=path)
        raw = make_problem(case.problem, path)[0]
        run = _run(checked_runtime, case, raw=raw, evaluator=_evaluator(path))
        keys = _rows(run.observations[-1])
        reference = keys if reference is None else reference
        assert keys == reference
        assert (max(run.recorder.batch_sizes, default=0) > 1) == (path == "batch")


class _RowsInitializer(Initializer):
    def __init__(self, x: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float)
        self.n_init_archive = self.n_init_population = len(self.x)

    def initial_candidates(
        self, population: Any, archive: Any, *, progress: Any, limit: Any
    ) -> Any:
        candidates = population.empty_like(capacity=len(self.x))
        candidates.extend({"x": self.x})
        return candidates


class _BatchFailing(Problem):
    def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=float))
        return np.asarray(self.func(arr), dtype=float).reshape(
            len(arr), self.n_obj
        ), np.zeros((len(arr), 0))


def _failing_nan(x: Any) -> Any:
    arr = np.asarray(x, dtype=float)
    scalar = arr.ndim == 1
    rows = arr[None, :] if scalar else arr
    values = np.sum(rows**2, axis=1).astype(float)
    values[rows[:, 0] > 0.5] = np.nan
    return float(values[0]) if scalar else values.reshape(-1, 1)


def _with_failing_constraint(raw: Problem, path: str) -> Problem:
    raw.func = _oracle_func
    raw.constraints = [InequalityConstraint(_failing_nan, threshold=9.0)]
    if path == "batch":
        raw.evaluate_batch = lambda x: (raw.func(x), _failing_nan(x))
    return raw


@pytest.mark.parametrize("failing", ("objective", "constraint"))
@pytest.mark.parametrize("strategy", ("direct", "ib"))
def test_failing_rows_leave_same_surviving_rows_across_paths(
    checked_runtime: Any, strategy: str, failing: str
) -> None:
    x = np.array(
        [[-1.0, 0.2], [0.8, -0.3], [0.2, 0.4], [0.9, 0.5], [-0.5, -0.4], [-0.2, 0.1]]
    )
    reference = None
    for path in PATH:
        case = _case(
            algorithm="ga_blx_uniform" if strategy == "direct" else "ga_sbx_poly",
            strategy=strategy,
            surrogate="none" if strategy == "direct" else "global_rbf",
            planner="all" if strategy == "direct" else "ratio",
            initializer="row-fixed",
            evaluation_path=path,
        )
        cls = _BatchFailing if path == "batch" else Problem
        raw = cls(
            _failing_nan,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
        )
        if failing == "constraint":
            raw = _with_failing_constraint(raw, path)
        with pytest.warns(RuntimeWarning, match="evaluation failed and was skipped"):
            run = _run(
                checked_runtime,
                case,
                raw=raw,
                evaluator=_evaluator(path, on_failure="skip"),
                initializer=_RowsInitializer(x),
            )
        keys = _rows(run.observations[-1])
        reference = keys if reference is None else reference
        assert keys == reference


class _FixedAlgorithm(Algorithm):
    def __init__(self, candidates: np.ndarray) -> None:
        self.candidates = np.asarray(candidates, dtype=float)

    def ask(
        self, population: Any, archive: Any, *, n_offspring: int | None, comparator: Any
    ) -> Any:
        candidates = population.empty_like(capacity=len(self.candidates))
        candidates.extend({"x": self.candidates})
        return candidates

    def tell(
        self, population: Any, offspring: Any, feedback: Any, *, comparator: Any
    ) -> None:
        population.clear()


class _Oracle(Surrogate):
    provides_uncertainty: bool = False

    def __init__(self) -> None:
        self.calls, self.coef = 0, None

    @staticmethod
    def _features(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.column_stack([np.ones(len(x)), x[:, 0], x[:, 1], x[:, 1] ** 2])

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.coef = np.linalg.lstsq(
            self._features(train_x), np.ravel(train_y), rcond=None
        )[0]

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.calls += 1
        assert self.coef is not None
        value = (self._features(test_x) @ self.coef).reshape(-1, 1)
        return SurrogatePrediction.objective(value=value)


def _oracle_func(x: Any) -> Any:
    arr = np.asarray(x, dtype=float)
    scalar = arr.ndim == 1
    rows = arr[None, :] if scalar else arr
    values = rows[:, 0] + 0.2 * rows[:, 1] ** 2
    return float(values[0]) if scalar else values.reshape(-1, 1)


_KINDS = {
    "objective": lambda: ArchiveObjectiveSet(),
    "top_k": lambda: TopKBipartitionSet(source="archive", top_ratio=0.5),
    "level": lambda: LevelBasedSet(source="archive", n_levels=3),
    "reference": lambda: ReferencePointComparisonSet(ref_source="population_best"),
    "feasibility": lambda: FeasibilityClassificationSet(source="archive"),
}


@pytest.mark.parametrize("direction", (-1.0, 1.0), ids=("min", "max"))
@pytest.mark.parametrize("kind", tuple(_KINDS))
def test_oracle_selects_truly_best_for_direction_and_training_label(
    checked_runtime: Any, kind: str, direction: float
) -> None:
    candidates = np.array([[-1.5, 0.1], [0.0, 0.2], [1.5, -0.1]])
    initial = np.array([[-1.4, -0.8], [-0.5, 0.6], [0.0, -1.2], [0.8, 0.9], [1.6, 0.4]])
    problem = Problem(
        _oracle_func,
        dim=2,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    if kind == "feasibility":
        problem = Problem(
            _oracle_func,
            dim=2,
            n_obj=1,
            direction=np.array([direction]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[InequalityConstraint(lambda x: float(x[0]) + 0.7)],
        )
    label_mode = kind != "objective"
    oracle = _Oracle()
    strategy = PreSelectionStrategy(
        3,
        1,
        algorithm=_FixedAlgorithm(candidates),
        surrogate_manager=GlobalSurrogateManager(oracle, _KINDS[kind]()),
        acquisition=MeanPrediction(),
        evaluation_planner=TopKEvaluation(1),
        feedback_builder=TrueOnlyFeedback(),
    )
    config = {
        "problem": "single_min_2d" if direction < 0 else "single_max_2d",
        "classification_labels": label_mode,
    }
    defects = matching_defects(config)
    try:
        wrapped, recorder = recorded_problem(problem)
        rebuilt = Optimizer(
            wrapped,
            strategy=strategy,
            initializer=_RowsInitializer(initial),
            termination=max_steps(2),
        )
        with checked_runtime(
            rebuilt, seed=1, history_channels=("summary", "front"), recorder=recorder
        ) as runtime:
            runtime.run()
            observation = runtime.optimizer.observation
            chosen_rows = np.asarray(
                observation.archive.get_array("x"), dtype=float
            ).copy()
            calls = sum(
                int(component.calls)
                for position in observation.tree
                for component in (observation.tree[position],)
                if isinstance(component, _Oracle)
            )
        assert calls > 0
        chosen = [
            c for c in candidates if any(np.array_equal(c, row) for row in chosen_rows)
        ]
        assert chosen, "oracle selected no fixed candidate"
        values = np.asarray(_oracle_func(candidates), dtype=float).ravel()
        if kind == "feasibility":
            expected = candidates[0]
        else:
            expected = candidates[int(np.argmax(values * direction))]
        if not any(np.array_equal(expected, row) for row in chosen):
            raise AssertionError(
                f"oracle selected {chosen[0].tolist()} instead of truly best "
                f"{expected.tolist()} for label {kind} and direction {direction}"
            )
    except Exception as error:
        matched = failure_defect(config, error)
        if matched is not None:
            pytest.xfail(f"{matched.name}: {matched.sentence}")
        raise
    if defects:
        pytest.fail(
            f"known defect no longer manifests: {[item.name for item in defects]}"
        )


@pytest.mark.parametrize("algorithm", ("ga_blx_uniform", "pso", "pymoo_engine"))
def test_moving_a_constraint_and_its_threshold_together_keeps_the_run(
    checked_runtime: Any, algorithm: str
) -> None:
    requested = []
    for moved in (0.0, 2.0, -2.0):
        raw = make_problem("single_min_constrained", "row")[0]
        raw.constraints = [
            # Coarse values keep ``g - threshold`` exact.
            InequalityConstraint(
                lambda x, moved=moved: round(float(x[0]) * 64) / 64 + moved,
                threshold=moved,
            )
        ]
        case = _case(algorithm=algorithm, seed=9)
        initializer = build_initializer("lhs", 2)
        run = _run(checked_runtime, case, raw=raw, initializer=initializer)
        requested.append([call.x.tolist() for call in run.recorder.objective_calls])
    assert requested[0] == requested[1] == requested[2]


def _rows_to_rank(cv: Any) -> Population:
    rng, attributes = np.random.default_rng(4), (("f", (2,)), ("cv", ()))
    rows = Population(
        [PopulationAttribute(name, np.float64, shape) for name, shape in attributes], 8
    )
    rows.extend({"f": rng.random((8, 2)), "cv": np.broadcast_to(cv, 8).astype(float)})
    return rows


@pytest.mark.parametrize("name", ("weighted", "pareto", "nsga2", "decomposition"))
def test_a_comparator_ranks_by_its_current_rule_and_ties_violations_by_objective(
    name: str,
) -> None:
    # NSGA3Comparator is left out: it breaks ties with random numbers.
    problem = make_problem("multi_min_2d", "row")[0]
    comparator: Any = build_comparator(name, problem)
    feasible = comparator.sort_population(_rows_to_rank(0.0))
    equal, mixed = _rows_to_rank(0.3), _rows_to_rank(np.arange(8) / 8)
    np.testing.assert_array_equal(comparator.sort_population(equal), feasible)
    np.testing.assert_array_equal(comparator.sort_population(mixed), np.arange(8))
    pairs = [(a, b) for a in range(8) for b in range(8)]
    expected = [comparator.compare_population(_rows_to_rank(0.0), *p) for p in pairs]
    assert [comparator.compare_population(equal, *p) for p in pairs] == expected
    comparator.constraint_rule.eps_cv = 1.0
    np.testing.assert_array_equal(comparator.sort_population(mixed), feasible)


def _threshold_problem() -> Problem:
    return Problem(
        lambda x: -float(np.asarray(x, dtype=float)[0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(
                lambda x: float(np.asarray(x, dtype=float)[0]), threshold=0.5
            )
        ],
    )


class _StepAlgorithm(Algorithm):
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows, self.index = rows, 0

    def ask(
        self,
        population: Any,
        archive: Any,
        *,
        n_offspring: int | None,
        comparator: Any,
    ) -> Any:
        row = self.rows[min(self.index, len(self.rows) - 1)]
        self.index += 1
        candidates = population.empty_like(capacity=2)
        candidates.extend({"x": np.asarray([row, row], dtype=float)})
        return candidates

    def tell(
        self, population: Any, offspring: Any, feedback: Any, *, comparator: Any
    ) -> None:
        return None


def test_constrained_termination_uses_threshold_definitions(
    checked_runtime: Any,
) -> None:
    rows = np.array([[1.5, 0.0], [0.1, 0.0]])
    wrapped, recorder = recorded_problem(_threshold_problem())
    strategy, _, _, _ = build_strategy(
        _case(problem="single_min_constrained"),
        wrapped,
        build_algorithm("ga_blx_uniform", wrapped),
    )
    optimizer = Optimizer(
        wrapped,
        strategy=strategy,
        initializer=_RowsInitializer(rows),
        termination=max_steps(2) | f_target(-0.4),
    )
    with checked_runtime(
        optimizer, seed=1, history_channels=("summary", "front"), recorder=recorder
    ) as runtime:
        runtime.run()
        step = runtime.optimizer.observation.step
    assert step == 2, f"infeasible row triggered f_target; stopped at step {step}"
    wrapped, recorder = recorded_problem(_threshold_problem())
    optimizer = Optimizer(
        wrapped,
        strategy=DirectStrategy(algorithm=_StepAlgorithm([[0.3, 0.0], [0.5, 0.0]])),
        initializer=_RowsInitializer(rows),
        termination=max_steps(3) | stalled(1),
    )
    with checked_runtime(
        optimizer, seed=1, history_channels=("summary", "front"), recorder=recorder
    ) as runtime:
        runtime.run()
        step = runtime.optimizer.observation.step
    assert step == 3, f"infeasible row triggered stalled; stopped at step {step}"
