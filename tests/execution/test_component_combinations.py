"""Pairwise component combinations through public optimizer entry points.

Short factor ids in case ids:
- strategy: direct=Direct, steady=SteadyState,
  ib=IndividualBased, gb=GenerationBased,
  ps=PreSelection.
- algorithm: ga_*=GA with the named operators, pso=PSO,
  pymoo_engine=Pymoo, deap_strategy=DeapGenerateUpdate.
- algorithm: ga_sbx_poly, ga_roulette_poly, ga_random_poly, ga_rvea_poly,
  ga_blx_uniform, ga_uniform_gaussian, ga_onepoint_uniform,
  ga_twopoint_poly, ga_discrete, ga_deap_ops, ga_pymoo_ops.
- surrogate: global_rbf/local_rbf are Global/Local with RBF,
  gpr is SklearnGPR, kriging is fixed-length-scale Kriging,
  kriging_learned is learned Kriging, quadratic is Quadratic,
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
    build_strategy,
    make_problem,
    public_uncovered_components,
)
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

from saealib import Islands, Optimizer, Problem, max_steps
from saealib.algorithm import DeapGenerateUpdate
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    GenerationStartEvent,
)
from saealib.execution.step_status import StepStatus
from saealib.population import Population
from saealib.strategy import OptimizationStrategy, Proposal
from saealib.surrogate import Surrogate
from saealib.surrogate.base import ComparisonSurrogate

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
        lambda c: c.get("algorithm") == "ga_roulette_poly"
        and c.get("problem") is not None
        and (_n_obj(c["problem"]) != 1 or _constrained(c["problem"])),
        (
            "parent_selection.md: Roulette supports single-objective feasible "
            "populations only; ValidationError on multi-objective or infeasible rows"
        ),
    ),
    (
        lambda c: c.get("algorithm") == "ga_rvea_poly"
        and c.get("problem") is not None
        and _n_obj(c["problem"]) < 2,
        (
            "survivor_selection.md: RVEA reference directions need at least "
            "two objectives; ValidationError on dimension mismatch or "
            "duplicate directions"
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
        and c.get("surrogate") not in {None, "gpr", "kriging", "kriging_learned"},
        (
            "acquisition_functions.md: SklearnGPR and Kriging provide "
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
    cost = {
        "gpr": 5,
        "kriging_learned": 5,
        "rfr": 2,
        "global_rbf": 1,
        "local_rbf": 1,
    }.get(config["surrogate"], 0)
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
    return max_steps(1)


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
    return Optimizer(
        problem,
        strategy=_strategy_for(case, problem),
        initializer=_make_initializer(case) if initializer is None else initializer,
        termination=_termination(case),
        comparator=build_comparator(case.comparator, problem),
    )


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
    raw, _ = make_problem(case.problem, case.evaluation_path, algorithm=case.algorithm)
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
                runtime, case, command, events, before_events, version_before
            )
        predictions = _prediction_count(runtime.optimizer.observation)
    if case.surrogate != "none" and predictions <= 0:
        raise AssertionError(f"surrogate predict was not called for {_case_text(case)}")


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
            raw, _ = make_problem(
                case.problem, case.evaluation_path, algorithm=case.algorithm
            )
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
    raw, _ = make_problem(case.problem, case.evaluation_path, algorithm=case.algorithm)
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
