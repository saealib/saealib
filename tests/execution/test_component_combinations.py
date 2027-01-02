"""Pairwise component combinations through public optimizer entry points.

Short factor ids in case ids:
- strategy: direct=Direct, steady=SteadyState,
  ib=IndividualBased, gb=GenerationBased,
  ps=PreSelection.
- algorithm: ga_*=GA with the named operators, pso=PSO,
  pymoo_engine=Pymoo, deap_strategy=DeapGenerateUpdate.
- surrogate: global_rbf/local_rbf are Global/Local with RBF,
  rfr is SklearnRFR, pairwise is Pairwise.
- planner: all=EvaluateAll, ratio=Ratio, topk=TopK;
  feedback: true/predicted/mixed/fallback.
- comparator: single/weighted/pareto/nsga2/nsga3/decomposition.
"""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import pytest
from _support.component_catalog import (
    CATALOG_BY_ROLE,
    EXCLUDED_COMPONENTS,
    FACTOR_FIELDS,
    FACTOR_VALUES,
    CaseConfig,
    build_algorithm,
    build_change_command,
    build_comparator,
    build_evaluator,
    build_initializer,
    build_repair,
    build_strategy,
    configure_optimizer,
    make_problem,
    public_uncovered_components,
)
from _support.component_fakes import TunableComparison, TunableRegression
from _support.component_fixtures import FixedInitializer, HalvingRepair
from _support.known_defects import (
    matching_defects,
)
from _support.run_copies import run_copy
from _support.values import (
    Verification,
    check_publication,
    recorded_problem,
    verify_run,
)
from _support.values_recording import Published

from saealib import (
    Islands,
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    max_fe,
    max_steps,
)
from saealib.acquisition import (
    MeanPrediction,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
    WinRate,
)
from saealib.algorithm import GA, DeapGenerateUpdate, DuplicateElimination
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    GenerationStartEvent,
)
from saealib.crossover import BLXAlpha
from saealib.execution.step_status import StepStatus
from saealib.initializer import LHS
from saealib.mutation import Mutation, Polynomial
from saealib.parent_selection import Tournament
from saealib.population import Population
from saealib.repair import BoundReflect
from saealib.strategy import (
    Direct,
    IndividualBased,
    OptimizationStrategy,
    Proposal,
)
from saealib.surrogate import SklearnGPR, Surrogate
from saealib.surrogate.base import ComparisonSurrogate
from saealib.surrogate.manager import Composite, Global, Local, Pairwise, Single
from saealib.surrogate.rows import Nearest
from saealib.surrogate.training_set import (
    KNNConstraintObjective,
)
from saealib.survivor_selection import Truncation
from saealib.transform import BoundsScaling, Log, StandardScaling

DISCRETE = {"single_min_integer", "single_max_categorical"}
UNCERTAINTY_ACQUISITIONS = {"ei", "lcb", "maxunc", "ehvi", "smsego", "parego"}
MULTI_OBJECTIVE_ACQUISITIONS = {"ehvi", "smsego", "parego"}


def _n_obj(name: str) -> int:
    return 2 if name.startswith("multi_") else 1


def _constrained(name: str) -> bool:
    return "constrained" in name


_RULES: tuple[tuple[Callable[[dict[str, Any]], bool], str], ...] = (
    (
        lambda c: c.get("algorithm") == "pso"
        and c.get("problem") is not None
        and (_n_obj(c["problem"]) != 1 or c["problem"] in DISCRETE),
        (
            "algorithm.md: PSO targets single-objective continuous problems; "
            "mixed_variable.md: cannot handle integer/categorical variables; "
            "ConfigurationError component_protocol_mismatch"
        ),
    ),
    (
        lambda c: c.get("algorithm") == "deap_strategy"
        and c.get("problem") is not None
        and (
            _n_obj(c["problem"]) != 1
            or _constrained(c["problem"])
            or c["problem"] in DISCRETE
        ),
        (
            "external_libraries.md/algorithm.md: DeapGenerateUpdate "
            "supports unconstrained single-objective continuous problems only; "
            "ConfigurationError from deap_algorithm._check_problem"
        ),
    ),
    (
        lambda c: c.get("strategy") in {"direct", "steady"}
        and (
            c.get("surrogate") not in {None, "none"}
            or c.get("training_set") not in {None, "default"}
            or c.get("acquisition") not in {None, "mean"}
        ),
        (
            "strategies.md: Direct/SteadyState use no surrogate and "
            "expose no surrogate_manager/acquisition/training_set position; "
            "ConfigurationError/TypeError placing children"
        ),
    ),
    (
        lambda c: c.get("strategy") in {"ib", "gb", "ps"}
        and c.get("surrogate") == "none",
        (
            "strategies.md requires_surrogate and preparation diagnostic "
            "missing_surrogate_manager"
        ),
    ),
    (
        lambda c: c.get("strategy") == "steady"
        and c.get("algorithm") in {"pso", "pymoo_engine", "deap_strategy"},
        (
            "algorithm.md: one pending ask/row-updating algorithms cannot refill; "
            "ConfigurationError from SteadyState"
        ),
    ),
    (
        lambda c: c.get("acquisition") in UNCERTAINTY_ACQUISITIONS
        and c.get("surrogate") not in {None, "gpr"},
        (
            "acquisition_functions.md: only SklearnGPR provides "
            "uncertainty; preparation diagnostic surrogate_uncertainty_mismatch"
        ),
    ),
    (
        lambda c: c.get("acquisition") in MULTI_OBJECTIVE_ACQUISITIONS
        and c.get("problem") is not None
        and _n_obj(c["problem"]) < 2,
        "acquisition_functions.md: EHVI/SMSEGO/ParEGO are multi-objective acquisitions",
    ),
    (
        lambda c: c.get("surrogate") == "pairwise" and c.get("strategy") == "gb",
        (
            "strategies.md: GenerationBased with gen_ctrl > 0 needs "
            "objective predictions; ConfigurationError prediction_kind_mismatch"
        ),
    ),
    (
        lambda c: c.get("surrogate") == "pairwise" and c.get("feedback") == "predicted",
        "feedback.md: Predicted requires an objective prediction quantity",
    ),
    (
        lambda c: c.get("training_set") in {"constraint", "knn_constraint"}
        and (
            c.get("strategy") == "gb"
            or c.get("feedback") == "predicted"
            or c.get("acquisition")
            in {"mean", "lcb", "ei", *MULTI_OBJECTIVE_ACQUISITIONS}
        ),
        (
            "training_set.md: constraint values are not read as objective values; "
            "ConfigurationError prediction_kind_mismatch"
        ),
    ),
    (
        lambda c: c.get("surrogate") == "pairwise"
        and c.get("acquisition") not in {None, "win_rate"},
        ("winrate.md: WinRate reads Pairwise's win_rate quantity"),
    ),
    (
        lambda c: c.get("surrogate") == "pairwise"
        and c.get("training_set") not in {None, "default"},
        (
            "training_set.md warning: PairwiseComparison's paired features need "
            "paired training data; Archive/KNN/Constraint sets have single-row features"
        ),
    ),
    (
        lambda c: c.get("training_set") == "knn"
        and c.get("surrogate") not in {None, "local_rbf"},
        (
            "training_set.md: KNNObjective needs Local's "
            "candidate_x; ValidationError requires candidate_x"
        ),
    ),
    (
        lambda c: c.get("training_set") in {"constraint", "knn_constraint"}
        and c.get("problem") is not None
        and not _constrained(c["problem"]),
        (
            "training_set.md: ConstraintObjective/KNNConstraintObjective "
            "raise ValidationError without constraints"
        ),
    ),
    (
        lambda c: c.get("comparator") == "single"
        and c.get("problem") is not None
        and _n_obj(c["problem"]) > 1,
        "comparators.md: SingleObjective is for single-objective problems",
    ),
    (
        lambda c: c.get("planner") in {"ratio", "topk"}
        and c.get("strategy") in {"direct", "steady"},
        (
            "evaluation.md and preparation: Ratio/TopK require "
            "acquisition scores, Direct/Steady produce none"
        ),
    ),
    (
        lambda c: c.get("feedback") == "predicted"
        and c.get("strategy") in {"direct", "steady"},
        "feedback.md: Predicted requires an objective prediction quantity",
    ),
    (
        lambda c: c.get("change") not in {None, "none"}
        and c.get("context") not in {None, "root"},
        "generation rule: this suite commits runtime changes only at the root",
    ),
    (
        lambda c: c.get("transform") == "explicit"
        and c.get("surrogate") not in {None, "global_rbf", "local_rbf", "gpr"},
        "transforms.md: only value-reading components use explicit transforms",
    ),
    (
        lambda c: c.get("change") == "set_population_size"
        and c.get("algorithm") is not None
        and not str(c["algorithm"]).startswith("ga_"),
        "algorithm.md: population_size is a runtime parameter of GA only",
    ),
    (
        lambda c: c.get("acquisition") in {"pof", "product_pof"}
        and (
            c.get("surrogate") != "gpr"
            or c.get("training_set") != "constraint"
            or (c.get("problem") is not None and not _constrained(c["problem"]))
        ),
        "constraints.md: feasibility probability needs GPR uncertainty and "
        "constraint predictions",
    ),
    (
        lambda c: c.get("change") == "replace_deap"
        and c.get("problem") is not None
        and (
            _n_obj(c["problem"]) != 1
            or _constrained(c["problem"])
            or c["problem"] in DISCRETE
        ),
        (
            "external_libraries.md: DeapGenerateUpdate needs "
            "single-objective unconstrained continuous problems; ConfigurationError"
        ),
    ),
)


def _allowed(partial: dict[str, Any]) -> bool:
    return not any(rule(partial) for rule, _ in _RULES)


def valid_config(config: dict[str, Any]) -> bool:
    return all(key in config for key in FACTOR_FIELDS) and _allowed(config)


_ORDER = tuple(FACTOR_FIELDS)


def _complete(fixed: dict[str, Any], *, variant: int = 0) -> dict[str, Any] | None:
    current = dict(fixed)
    if not _allowed(current):
        return None
    remaining = [key for key in _ORDER if key not in current]
    rng = random.Random(variant * 1_000_003 + 99_991)
    ordered: dict[str, list[str]] = {}
    for key in remaining:
        values = list(FACTOR_VALUES[key])
        if variant:
            rng.shuffle(values)
        ordered[key] = values

    def search(index: int) -> dict[str, Any] | None:
        if index == len(remaining):
            return dict(current) if valid_config(current) else None
        key = remaining[index]
        for value in ordered[key]:
            current[key] = value
            if _allowed(current):
                found = search(index + 1)
                if found is not None:
                    return found
            current.pop(key, None)
        return None

    return search(0)


def _tuple_set(config: dict[str, Any], size: int) -> set[tuple[str, ...]]:
    result = set()
    for fields in itertools.combinations(_ORDER, size):
        flat: list[str] = []
        for field in fields:
            flat.extend((field, config[field]))
        result.add(tuple(flat))
    return result


@cache
def _tuple_universe(size: int) -> frozenset[tuple[str, ...]]:
    universe = set()
    for fields in itertools.combinations(_ORDER, size):
        for values in itertools.product(*(FACTOR_VALUES[field] for field in fields)):
            fixed = dict(zip(fields, values, strict=True))
            if _complete(fixed) is not None:
                flat: list[str] = []
                for field, value in zip(fields, values, strict=True):
                    flat.extend((field, value))
                universe.add(tuple(flat))
    return frozenset(universe)


def _pair_universe() -> set[tuple[str, ...]]:
    return set(_tuple_universe(2))


def _case_cost(config: dict[str, Any]) -> int:
    cost = {"gpr": 5, "rfr": 2, "global_rbf": 1, "local_rbf": 1}.get(
        config["surrogate"], 0
    )
    if config["acquisition"] in {
        "ei",
        "lcb",
        "maxunc",
        "ehvi",
        "smsego",
        "parego",
    }:
        cost += 2
    cost += {"islands": 4, "solve": 1, "branch": 1}.get(config["context"], 0)
    if config["evaluation_path"] in {"async", "joblib"}:
        cost += 1
    if config["change"] != "none":
        cost += 1
    if config["strategy"] in {"ib", "ps", "gb"}:
        cost += 1
    if config.get("repair", "none") != "none":
        cost += 1
    if config.get("transform", "default") != "default":
        cost += 1
    return cost


def _cover(size: int = 2) -> list[dict[str, Any]]:
    universe = set(_tuple_universe(size))
    covered: set[tuple[str, ...]] = set()
    configs: list[dict[str, Any]] = []
    ordered = sorted(universe)
    while covered != universe:
        key = next(item for item in ordered if item not in covered)
        fixed = {key[index]: key[index + 1] for index in range(0, len(key), 2)}
        best = None
        best_key: tuple[int, int] | None = None
        for variant in range(32):
            candidate = _complete(fixed, variant=variant)
            if candidate is None:
                continue
            new = len((_tuple_set(candidate, size) & universe) - covered)
            rank = (-new, _case_cost(candidate))
            if best_key is None or rank < best_key:
                best, best_key = candidate, rank
        assert best is not None
        configs.append(best)
        covered |= _tuple_set(best, size) & universe
    return configs


def completion_cases(*, size: int = 2) -> list[CaseConfig]:
    cases = [
        CaseConfig(**config, seed=1 + index % 3)
        for index, config in enumerate(_cover(size))
    ]
    assert not any(matching_defects(case.as_dict()) for case in cases)
    return cases


PAIRWISE_CASES = completion_cases(size=2)
_DEEP_PARTS = 4


def _case_id(case: CaseConfig) -> str:
    return (
        "|".join(f"{key}={getattr(case, key)}" for key in FACTOR_FIELDS)
        + f"|seed={case.seed}"
    )


def _case_text(case: CaseConfig) -> str:
    return (
        "CaseConfig("
        + ", ".join(
            f"{key}={getattr(case, key)!r}" for key in case.__dataclass_fields__
        )
        + ")"
    )


def _termination(case: CaseConfig) -> Any:
    return max_steps(2 if case.change == "set_population_size" else 1)


def _make_initializer(case: CaseConfig) -> Any:
    return build_initializer(case.initializer, 2)


class _CountingSurrogate(Surrogate):
    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, 0

    @property
    def provides_uncertainty(self) -> bool:  # ty: ignore[incompatible-property-override]
        return bool(self.inner.provides_uncertainty)

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.inner.fit(train_x, train_y)

    def predict(self, test_x: np.ndarray) -> Any:
        self.calls += 1
        return self.inner.predict(test_x)


class _CountingComparison(ComparisonSurrogate):
    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, 0

    @property
    def provides_uncertainty(self) -> bool:  # ty: ignore[incompatible-property-override]
        return bool(getattr(self.inner, "provides_uncertainty", False))

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.inner.fit(train_x, train_y)

    def predict_proba(self, test_x: np.ndarray) -> Any:
        self.calls += 1
        return self.inner.predict_proba(test_x)


def _strategy_for(case: CaseConfig, problem: Problem) -> Any:
    strategy, _, _, _ = build_strategy(
        case, problem, build_algorithm(case.algorithm, problem)
    )
    manager = getattr(strategy, "surrogate_manager", None)
    if manager is not None:
        surrogate = manager.surrogate
        manager.surrogate = (
            _CountingComparison(surrogate)
            if isinstance(surrogate, ComparisonSurrogate)
            else _CountingSurrogate(surrogate)
        )
    return strategy


def _optimizer(case: CaseConfig, problem: Problem, initializer: Any = None) -> Any:
    optimizer = Optimizer(
        problem,
        strategy=_strategy_for(case, problem),
        initializer=_make_initializer(case) if initializer is None else initializer,
        termination=_termination(case),
        comparator=build_comparator(case.comparator, problem),
        repair=build_repair(case.repair),
    )
    return configure_optimizer(optimizer, case)


def _prediction_count(observation: Any) -> int:
    return sum(
        int(component.calls)
        for position in observation.tree
        for component in (observation.tree[position],)
        if isinstance(component, (_CountingSurrogate, _CountingComparison))
    )


def _verify_change(
    runtime: Any,
    case: CaseConfig,
    command: Any,
    events: list[Any],
    before_events: int,
    version_before: int,
) -> None:
    new_events = events[before_events:]
    if case.change == "set_parameter":
        if getattr(runtime.optimizer.termination, "value", None) != 2:
            raise AssertionError(
                f"set_parameter was not committed for {_case_text(case)}"
            )
        if int(runtime.optimizer.observation.step) != 2:
            raise AssertionError(
                f"set_parameter did not extend the run to step 2 for "
                f"{_case_text(case)}: step={runtime.optimizer.observation.step}"
            )
        return
    if case.change == "set_population_size":
        algorithm = runtime.optimizer.strategy.algorithm
        if getattr(algorithm, "population_size", None) != 3:
            raise AssertionError(
                f"set_population_size was not committed for {_case_text(case)}"
            )
        if int(runtime.optimizer.observation.step) < 2:
            raise AssertionError(
                f"set_population_size did not leave another step for "
                f"{_case_text(case)}: step={runtime.optimizer.observation.step}"
            )
        observation = runtime.optimizer.observation
        if len(observation.population) != 3:
            raise AssertionError(
                f"set_population_size published {len(observation.population)} rows, "
                f"expected 3 for {_case_text(case)}"
            )
        return
    if not new_events:
        raise AssertionError(
            f"{case.change} raised no configuration version for {_case_text(case)}"
        )
    if new_events[-1].version <= version_before:
        raise AssertionError(
            f"{case.change} did not raise the configuration version for "
            f"{_case_text(case)}"
        )
    if not any(
        str(change.slot) in {"strategy", "strategy.algorithm"}
        for event in new_events
        for change in event.changes
    ):
        raise AssertionError(
            f"{case.change} recorded no strategy replacement for {_case_text(case)}"
        )
    replacement = run_copy(runtime, command.component)
    algorithm = runtime.optimizer.strategy.algorithm
    if hasattr(replacement, "algorithm"):
        if runtime.optimizer.strategy is not replacement:
            raise AssertionError(
                f"{case.change} did not publish its strategy replacement for "
                f"{_case_text(case)}"
            )
    elif algorithm is not replacement:
        raise AssertionError(
            f"{case.change} did not publish its replacement for {_case_text(case)}"
        )
    if case.change == "replace_deap" and not isinstance(algorithm, DeapGenerateUpdate):
        raise AssertionError(
            f"replace_deap did not install DeapGenerateUpdate for {_case_text(case)}"
        )


def _run_root(case: CaseConfig, checked_runtime: Any) -> None:
    raw, _ = make_problem(case.problem, case.evaluation_path)
    wrapped, recorder = recorded_problem(raw)
    optimizer = _optimizer(case, wrapped)
    evaluator = build_evaluator(case)
    options: dict[str, Any] = {
        "seed": case.seed,
        "record": ("summary", "front"),
        "recorder": recorder,
    }
    if evaluator is not None:
        options["evaluator"] = evaluator
    with checked_runtime(optimizer, **options) as runtime:
        events: list[Any] = []
        runtime.callbacks.register(ConfigurationCommittedEvent, events.append)
        if case.change == "none":
            runtime.run()
        else:
            status = runtime.step()
            if status is StepStatus.FINISHED:
                raise AssertionError(
                    f"run finished before change for {_case_text(case)}"
                )
            command = build_change_command(case, wrapped)
            before_events = len(events)
            version_before = events[-1].version if events else 0
            runtime.request(command)
            while status is not StepStatus.FINISHED:
                status = runtime.step()
            _verify_change(
                runtime,
                case,
                command,
                events,
                before_events,
                version_before,
            )
        _assert_ga_survivor_count(runtime.optimizer.observation, case)
        predictions = _prediction_count(runtime.optimizer.observation)
    if case.surrogate != "none" and predictions <= 0:
        raise AssertionError(f"surrogate predict was not called for {_case_text(case)}")


def _assert_ga_survivor_count(observation: Any, case: CaseConfig) -> None:
    for position in observation.tree:
        component = observation.tree[position]
        if isinstance(component, GA) and component.population_size is not None:
            count = len(observation.population)
            expected = int(component.population_size)
            if count != expected:
                raise AssertionError(
                    f"GA published {count} survivors, expected {expected} for "
                    f"{_case_text(case)}"
                )


def _empty_initializer() -> Any:
    from saealib.initializer import Initializer

    class Empty(Initializer):
        def initial_candidates(
            self, population: Any, archive: Any, *, limit: Any
        ) -> Any:
            return population.empty_like(capacity=0)

    return Empty()


class _InvokeStrategy(OptimizationStrategy):
    def __init__(self, inner: Optimizer, mode: str) -> None:
        super().__init__()
        self.inner, self.mode, self.observations = inner, mode, []

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: Any,
        comparator: Any = None,
    ) -> Any:
        if self.progress.step == 1:
            if self.mode == "solve":
                self.observations.append(self.solve(self.inner, key="case"))
            else:
                copied = self.branch(self.inner, key="case")
                status = StepStatus.ADVANCED
                while status is not StepStatus.FINISHED:
                    if copied.observation.finish_reason is not None:
                        break
                    status = copied.step_once()
                self.observations.append(copied.observation)
        return Proposal(candidates=population.empty_like(capacity=0), generations=1)

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator: Any = None,
    ) -> Population:
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _Snapshots:
    def __init__(self, recorders: dict[str, Any], default: Any = None) -> None:
        self.recorders, self.default = recorders, default
        self.by_position: dict[str, list[Published]] = {}
        self.seen: set[tuple[str, int, int, int, int]] = set()

    def capture(self, observation: Any) -> None:
        position = str(observation.position)
        recorder = self.recorders.get(position, self.default)
        if recorder is None:
            return
        check_publication(observation, recorder, verification=Verification())
        key = (
            position,
            observation.step,
            observation.gen,
            observation.fe,
            observation.decision_count,
        )
        if key not in self.seen:
            self.seen.add(key)
            self.by_position.setdefault(position, []).append(
                Published(observation, int(observation.fe))
            )


class _RuntimeView:
    def __init__(self, observation: Any, result: Any, histories: Any) -> None:
        self.optimizer = type("OptimizerView", (), {"observation": observation})()
        self._result, self.histories = result, tuple(histories)

    def result(self) -> Any:
        return self._result


def _histories(runtime: Any, position: str) -> tuple[Any, ...]:
    return tuple(
        entry for entry in runtime.histories if str(entry.position) == position
    )


def _check_observation(
    runtime: Any, observation: Any, recorder: Any, snapshots: Any
) -> None:
    position = str(observation.position)
    from saealib.result import _result_from_observation

    history = next((entry.history for entry in _histories(runtime, position)), None)
    result = _result_from_observation(observation, history=history)
    verify_run(
        _RuntimeView(observation, result, _histories(runtime, position)),
        recorder,
        snapshots=snapshots.by_position.get(position, ()),
    )


def _run_multi(case: CaseConfig) -> None:
    if case.change != "none":
        raise AssertionError(
            f"runtime changes are covered at the root only: {_case_text(case)}"
        )
    if case.context == "islands":
        islands, recorders, problems = [], [], []
        for _ in range(2):
            raw, _ = make_problem(case.problem, case.evaluation_path)
            wrapped, recorder = recorded_problem(raw)
            islands.append(_optimizer(case, wrapped))
            recorders.append(recorder)
            problems.append(wrapped)
        root = Islands(islands, problem=problems[0], migration_interval=0)
        evaluator = build_evaluator(case)
        options: dict[str, Any] = {
            "seed": case.seed,
            "record": {re.compile(".*"): ("summary", "front")},
        }
        if evaluator is not None:
            options["evaluator"] = evaluator
        runtime = root.create_runtime(**options)
        snapshots = _Snapshots({})
        try:
            for index, island in enumerate(runtime.optimizer.islands):
                snapshots.recorders[str(island.observation.position)] = recorders[index]
            runtime.callbacks.register(
                GenerationStartEvent, lambda event: snapshots.capture(event.ctx)
            )
            runtime.callbacks.register(
                GenerationEndEvent, lambda event: snapshots.capture(event.ctx)
            )
            runtime.run()
            for island in runtime.optimizer.islands:
                snapshots.capture(island.observation)
                _assert_ga_survivor_count(island.observation, case)
                _check_observation(
                    runtime,
                    island.observation,
                    recorders[runtime.optimizer.islands.index(island)],
                    snapshots,
                )
                if (
                    case.surrogate != "none"
                    and _prediction_count(island.observation) <= 0
                ):
                    raise AssertionError(
                        f"surrogate predict was not called for {_case_text(case)}"
                    )
        finally:
            runtime.close()
        return
    raw, _ = make_problem(case.problem, case.evaluation_path)
    wrapped, recorder = recorded_problem(raw)
    inner = _optimizer(case, wrapped.derive())
    outer = Optimizer(
        wrapped,
        strategy=_InvokeStrategy(inner, case.context),
        initializer=_empty_initializer(),
        termination=max_steps(1),
    )
    evaluator = build_evaluator(case)
    options = {
        "seed": case.seed,
        "record": {re.compile(".*"): ("summary", "front")},
    }
    if evaluator is not None:
        options["evaluator"] = evaluator
    runtime = outer.create_runtime(**options)
    snapshots = _Snapshots({}, default=recorder)
    try:
        runtime.callbacks.register(
            GenerationStartEvent, lambda event: snapshots.capture(event.ctx)
        )
        runtime.callbacks.register(
            GenerationEndEvent, lambda event: snapshots.capture(event.ctx)
        )
        runtime.run()
        observations = list(runtime.optimizer.strategy.observations)
        if not observations:
            raise AssertionError(f"child optimization did not run: {_case_text(case)}")
        for observation in observations:
            snapshots.capture(observation)
            _assert_ga_survivor_count(observation, case)
            _check_observation(runtime, observation, recorder, snapshots)
            if case.surrogate != "none" and _prediction_count(observation) <= 0:
                raise AssertionError(
                    f"surrogate predict was not called for {_case_text(case)}"
                )
    finally:
        runtime.close()


def test_catalog_lists_every_public_component_of_covered_roles() -> None:
    assert public_uncovered_components() == []
    catalogued = {name for names in CATALOG_BY_ROLE.values() for name in names}
    assert catalogued.isdisjoint(EXCLUDED_COMPONENTS)
    assert all(CATALOG_BY_ROLE.values())
    assert all(
        isinstance(reason, str) and reason for reason in EXCLUDED_COMPONENTS.values()
    )
    for role in ("crossover", "mutation"):
        for name in ("Uniform", "Categorical", "Deap", "Pymoo"):
            without = {
                **CATALOG_BY_ROLE,
                role: tuple(item for item in CATALOG_BY_ROLE[role] if item != name),
            }
            missing = {
                (cls.__name__, missing_role)
                for cls, missing_role in public_uncovered_components(without)
            }
            assert (name, role) in missing


def _checked_case(case: CaseConfig, checked_runtime: Any) -> None:
    try:
        _run_root(case, checked_runtime) if case.context == "root" else _run_multi(case)
    except Exception as error:
        text = _case_text(case)
        raise AssertionError(
            f"case {text} seed={case.seed} failed; reproduce with "
            f"run_combination_case({text}): {type(error).__name__}: {error}"
        ) from error


def test_pairwise_surrogate_manager_runs_with_its_default_training_set(
    checked_runtime: Any,
) -> None:
    case = CaseConfig(
        problem="single_min_2d",
        algorithm="ga_blx_uniform",
        strategy="ib",
        surrogate="pairwise",
        acquisition="win_rate",
        training_set="default",
        planner="ratio",
        feedback="true",
        comparator="single",
        initializer="random",
        evaluation_path="row",
        context="root",
        change="none",
        seed=1,
    )
    _run_root(case, checked_runtime)


@pytest.mark.parametrize("case", PAIRWISE_CASES, ids=_case_id)
def test_pairwise_component_configuration(
    case: CaseConfig, checked_runtime: Any
) -> None:
    _checked_case(case, checked_runtime)


def run_combination_case(case: CaseConfig) -> None:
    """Run one case through the same public checks as the parameterized test."""
    from _support.invariants import observe_run

    _run_root(case, observe_run) if case.context == "root" else _run_multi(case)


@cache
def _three_way_cases() -> list[CaseConfig]:
    return completion_cases(size=3)


@pytest.mark.deep
@pytest.mark.parametrize("part", range(_DEEP_PARTS))
def test_three_way_component_combinations(checked_runtime: Any, part: int) -> None:
    for case in _three_way_cases()[part::_DEEP_PARTS]:
        _checked_case(case, checked_runtime)


def _feature_case(**changes: Any) -> CaseConfig:
    values: dict[str, Any] = {
        "problem": "single_min_2d",
        "algorithm": "ga_blx_uniform",
        "strategy": "ib",
        "surrogate": "global_rbf",
        "acquisition": "mean",
        "training_set": "default",
        "planner": "all",
        "feedback": "true",
        "comparator": "single",
        "initializer": "lhs",
        "evaluation_path": "row",
        "context": "root",
        "change": "none",
        "seed": 1,
    }
    values.update(changes)
    return CaseConfig(**values)


FEATURE_CASES = (
    _feature_case(repair="reflect"),
    _feature_case(repair="ordered"),
    _feature_case(repair="ordered", problem="single_min_constrained", strategy="ps"),
    _feature_case(
        transform="explicit",
        surrogate="gpr",
        acquisition="ei",
        problem="multi_mixed_constrained",
        strategy="ib",
    ),
    _feature_case(
        transform="explicit",
        surrogate="global_rbf",
        planner="ratio",
        strategy="ps",
    ),
    _feature_case(
        change="set_population_size",
        algorithm="ga_blx_uniform",
        strategy="direct",
        surrogate="none",
    ),
    _feature_case(
        change="set_population_size",
        algorithm="ga_sbx_poly",
        strategy="gb",
        surrogate="gpr",
        acquisition="ei",
        problem="single_min_constrained",
    ),
    _feature_case(
        acquisition="pof",
        surrogate="gpr",
        training_set="constraint",
        problem="single_min_constrained",
        strategy="ps",
    ),
    _feature_case(
        acquisition="product_pof",
        surrogate="gpr",
        training_set="constraint",
        problem="multi_mixed_constrained",
        strategy="ib",
    ),
)


@pytest.mark.parametrize("case", FEATURE_CASES, ids=lambda case: _case_text(case))
def test_feature_component_configuration(
    case: CaseConfig, checked_runtime: Any
) -> None:
    _checked_case(case, checked_runtime)


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([BoundReflect(), HalvingRepair()], [0.5, -0.5]),
        ([HalvingRepair(), BoundReflect()], [1.5, -1.5]),
    ],
    ids=("reflect_then_halve", "halve_then_reflect"),
)
def test_repair_parts_apply_in_order_before_evaluation(
    checked_runtime: Any, parts: list[Any], expected: list[float]
) -> None:
    case = _feature_case(strategy="direct", surrogate="none")
    raw, _ = make_problem(case.problem, "row")
    wrapped, recorder = recorded_problem(raw)
    strategy, _, _, _ = build_strategy(
        case, wrapped, build_algorithm(case.algorithm, wrapped)
    )
    optimizer = Optimizer(
        wrapped,
        strategy=strategy,
        initializer=FixedInitializer([[3.0, -3.0]]),
        termination=max_steps(1),
        comparator=build_comparator(case.comparator, wrapped),
        repair=parts,
    )
    with checked_runtime(
        optimizer, seed=1, recorder=recorder, record=("summary", "front")
    ) as runtime:
        runtime.run()
    assert recorder.objective_calls
    np.testing.assert_allclose(recorder.objective_calls[0].x, expected)


def test_runtime_population_size_sets_published_population_and_offspring(
    checked_runtime: Any,
) -> None:
    offspring_counts: list[int] = []

    class RecordingGA(GA):
        def ask(self, population, archive, *, n_offspring, comparator):
            offspring = super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )
            offspring_counts.append(len(offspring))
            return offspring

    algorithm = RecordingGA(
        BLXAlpha(prob=0.9, alpha=0.4),
        Polynomial(eta=20),
        Tournament(2),
        Truncation(),
        population_size=6,
    )
    optimizer = Optimizer(
        Problem(
            lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        ),
        strategy=Direct(algorithm=algorithm),
        initializer=FixedInitializer(
            [
                [-4.0, -3.0],
                [-3.0, -2.0],
                [-2.0, -1.0],
                [1.0, 2.0],
                [2.0, 3.0],
                [3.0, 4.0],
            ]
        ),
        termination=max_steps(3),
    )
    with checked_runtime(optimizer, seed=24) as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "population_size", 3))
        runtime.step()
        assert offspring_counts[-1] == 3
        assert len(runtime.optimizer.observation.population) == 3


def test_duplicate_elimination_compares_repaired_candidates_with_the_population(
    checked_runtime: Any,
) -> None:
    evaluated: list[np.ndarray] = []
    mutation_calls: list[int] = []

    def collapsing_mutation(calls: list[int]) -> Mutation:
        class CollapsingMutation(Mutation):
            def __init__(self) -> None:
                self.prob = 1.0
                self.prob_var = 1.0

            def mutate_batch(self, candidates_batch, mutate_range, rng=None):
                del mutate_range, rng
                calls.append(1)
                if len(calls) == 1:
                    rows = np.tile(
                        [[1.5, 0.7], [-0.5, 0.7]],
                        ((len(candidates_batch) + 1) // 2, 1),
                    )
                else:
                    rows = np.column_stack(
                        [
                            np.linspace(0.1, 0.4, len(candidates_batch)),
                            np.linspace(0.2, 0.5, len(candidates_batch)),
                        ]
                    )
                return rows[: len(candidates_batch)]

        return CollapsingMutation()

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                collapsing_mutation(mutation_calls),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitializer([[0.5, 0.7], [0.2, 0.1], [0.3, 0.2], [0.4, 0.3]]),
        termination=max_steps(2),
        repair=BoundReflect(),
    )
    with checked_runtime(optimizer, seed=71) as runtime:
        runtime.step()
        parents = runtime.optimizer.observation.population.get_array("x").copy()
        evaluated.clear()
        runtime.step()
    assert len(mutation_calls) >= 2
    for row in evaluated:
        assert not np.isclose(parents, row, atol=1e-16, rtol=0.0).all(axis=1).any()


def test_explicit_log_and_objective_scaling_keep_problem_units(
    checked_runtime: Any,
) -> None:
    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        return float(np.log10(values[0]) ** 2 + values[1] ** 2)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[1e-3, 0.0],
        ub=[10.0, 2.0],
    )
    wrapped, recorder = recorded_problem(problem)
    case = _feature_case(strategy="ib", surrogate="global_rbf", planner="ratio")
    strategy, _, _, _ = build_strategy(
        case, wrapped, build_algorithm(case.algorithm, wrapped)
    )
    optimizer = Optimizer(
        wrapped,
        strategy=strategy,
        initializer=build_initializer("lhs", 4),
        termination=max_steps(2),
        comparator=build_comparator(case.comparator, wrapped),
    )
    optimizer.with_transform(
        x=[Log(columns=[0]), BoundsScaling()],
        f=[StandardScaling()],
    )
    with checked_runtime(
        optimizer, seed=2, recorder=recorder, record=("summary", "front")
    ) as runtime:
        runtime.run()
        result = runtime.result()
    assert len(result.archive)
    assert all(call.x[0] >= 1e-3 for call in recorder.objective_calls)
    archive_f = result.archive.get_array("f")[: len(result.archive)]
    assert np.all(np.isfinite(archive_f))


def test_default_manager_learns_constraints_through_shared_run(
    checked_runtime: Any,
) -> None:
    raw, _ = make_problem("single_min_constrained", "row")
    wrapped, recorder = recorded_problem(raw)
    optimizer = Optimizer(
        wrapped,
        strategy=IndividualBased(0.5),
        initializer=build_initializer("lhs", 4),
        termination=max_steps(2),
    )
    with checked_runtime(
        optimizer, seed=2, recorder=recorder, record=("summary", "front")
    ) as runtime:
        runtime.run()
        manager = runtime.optimizer.strategy.surrogate_manager
    assert isinstance(manager, Local)
    assert manager.targets == ["f", "g"]


@pytest.mark.parametrize(
    "acquisition",
    (ProbabilityOfFeasibility(), ProductOfFeasibility()),
    ids=("probability", "product"),
)
def test_local_constraint_surrogate_runs_with_feasibility_acquisition(
    checked_runtime: Any, acquisition: Any
) -> None:
    raw, _ = make_problem("single_min_constrained", "row")
    wrapped, recorder = recorded_problem(raw)
    manager = Local(
        SklearnGPR(normalize_y=True, optimizer=None),
        KNNConstraintObjective(2),
    )
    optimizer = Optimizer(
        wrapped,
        strategy=IndividualBased(
            0.4, surrogate_manager=manager, acquisition=acquisition
        ),
        initializer=build_initializer("lhs", 4),
        termination=max_steps(2),
    )
    with checked_runtime(
        optimizer, seed=3, recorder=recorder, record=("summary", "front")
    ) as runtime:
        runtime.run()


def test_migrating_islands_keep_published_invariants(checked_runtime: Any) -> None:
    base, _ = make_problem("single_min_2d", "row")
    case = _feature_case(strategy="direct", surrogate="none", planner="all")
    islands = []
    for _ in range(2):
        problem = base.derive()
        strategy, _, _, _ = build_strategy(
            case, problem, build_algorithm(case.algorithm, problem)
        )
        islands.append(
            Optimizer(
                problem,
                strategy=strategy,
                initializer=build_initializer("random", 3),
                termination=max_steps(2),
                comparator=build_comparator(case.comparator, problem),
            )
        )
    root = Islands(islands, problem=base, migration_interval=1, migration_size=1)
    with checked_runtime(root, seed=5) as runtime:
        runtime.run()
        assert runtime.optimizer.migration_events


_MANAGER_CHANGE_CASES = [
    (
        "global",
        TunableRegression,
        MeanPrediction,
        lambda model: Global(model),
        "strategy.surrogate_manager.surrogate",
    ),
    (
        "local",
        TunableRegression,
        MeanPrediction,
        lambda model: Local(model),
        "strategy.surrogate_manager.surrogate",
    ),
    (
        "local_targets",
        TunableRegression,
        MeanPrediction,
        lambda model: Local(model, targets=["f"], n_neighbors=4),
        "strategy.surrogate_manager.surrogate",
    ),
    (
        "single_candidate",
        TunableRegression,
        MeanPrediction,
        lambda model: Single(
            model, targets=["f"], rows=Nearest(3), fit_scope="candidate"
        ),
        "strategy.surrogate_manager.surrogate",
    ),
    (
        "pairwise",
        TunableComparison,
        WinRate,
        lambda model: Pairwise(model),
        "strategy.surrogate_manager.surrogate",
    ),
    (
        "composite",
        TunableRegression,
        MeanPrediction,
        lambda model: Composite({"objective": Global(model)}),
        'strategy.surrogate_manager.managers["objective"].surrogate',
    ),
]


def _manager_change_surrogate(runtime: Any, kind: str) -> Any:
    manager = runtime.optimizer.strategy.surrogate_manager
    if kind == "composite":
        return manager.managers["objective"].surrogate
    return manager.surrogate


def _manager_change_optimizer(manager: Any, acquisition: Any) -> Any:
    problem, _ = make_problem("single_min_2d", "row")
    return Optimizer(
        problem,
        strategy=IndividualBased(
            0.2, surrogate_manager=manager, acquisition=acquisition()
        ),
        initializer=LHS(6, 6),
        termination=max_fe(120),
    )


@pytest.mark.parametrize("change", ("set_parameter", "replace"))
@pytest.mark.parametrize(
    ("kind", "model_type", "acquisition", "build_manager", "path"),
    _MANAGER_CHANGE_CASES,
    ids=[case[0] for case in _MANAGER_CHANGE_CASES],
)
def test_surrogate_changes_after_steps_apply_to_the_next_fit(
    checked_runtime: Any,
    kind: str,
    model_type: type,
    acquisition: type,
    build_manager: Any,
    path: str,
    change: str,
) -> None:
    model = model_type(1.0)
    optimizer = _manager_change_optimizer(build_manager(model), acquisition)
    with checked_runtime(optimizer, seed=0) as runtime:
        for _ in range(12):
            assert runtime.step() is StepStatus.ADVANCED
            live = _manager_change_surrogate(runtime, kind)
            if live.fitted_scale is not None:
                break
        else:
            raise AssertionError("the surrogate was not fitted")
        assert live.fitted_scale == 1.0
        if change == "set_parameter":
            runtime.request(SetParameter(path, "scale", 2.5))
        else:
            runtime.request(ReplaceComponent(path, model_type(2.5)))
        assert runtime.step() is StepStatus.ADVANCED
        live = _manager_change_surrogate(runtime, kind)
        assert live.scale == 2.5
        assert live.fitted_scale == 2.5
