"""Pairwise component combinations through public optimizer entry points."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from _support.component_catalog import (
    BUILTIN_CATALOG,
    COVERED_ROLES,
    EXCLUDED_COMPONENTS,
    FACTOR_FIELDS,
    FACTOR_VALUES,
    CaseConfig,
    GuardedInitializer,
    Needs,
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
    excluded_pair,
    matching_defects,
    matching_exclusions,
    matching_failure,
)
from _support.values import (
    Verification,
    check_publication,
    recorded_problem,
    verify_run,
)
from _support.values_recording import Published

from saealib import Islands, Optimizer, Problem, max_steps
from saealib.callback import (
    GenerationEndEvent,
    GenerationStartEvent,
)
from saealib.execution.driving import Proposal, StepStatus
from saealib.strategies import OptimizationStrategy
from saealib.surrogate import Surrogate
from saealib.surrogate.base import ComparisonSurrogate

DISCRETE = {"single_min_integer", "single_max_categorical"}
UNC = {"ei", "lcb", "maxunc", "ehvi", "smsego", "parego"}
MULTI_UNC = {"ehvi", "smsego", "parego"}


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
            "external_libraries.md/algorithm.md: DeapGenerateUpdateAlgorithm "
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
            "strategies.md: DirectStrategy/SteadyStateStrategy use no surrogate and "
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
            "ConfigurationError from SteadyStateStrategy"
        ),
    ),
    (
        lambda c: c.get("strategy") == "steady" and c.get("planner") == "promotion",
        "ConfigurationError: a refilling root cannot build fidelity_promotion plans",
    ),
    (
        lambda c: c.get("acquisition") in UNC
        and c.get("surrogate") not in {None, "gpr"},
        (
            "acquisition_functions.md: only SklearnGPRSurrogate provides "
            "uncertainty; preparation diagnostic surrogate_uncertainty_mismatch"
        ),
    ),
    (
        lambda c: c.get("acquisition") in MULTI_UNC
        and c.get("problem") is not None
        and _n_obj(c["problem"]) < 2,
        (
            "acquisition_functions.md: EHVI/SMSEGO/ParEGO are multi-objective "
            "acquisitions; ValidationError from compute_reference"
        ),
    ),
    (
        lambda c: c.get("surrogate") == "pairwise"
        and c.get("training_set") not in {None, "default"},
        (
            "surrogate_manager.md: PairwiseSurrogateManager defaults to "
            "PairwiseComparisonSet labels"
        ),
    ),
    (
        lambda c: c.get("training_set") == "knn"
        and c.get("surrogate") not in {None, "local_rbf"},
        (
            "training_set.md: KNNObjectiveSet needs LocalSurrogateManager's "
            "candidate_x; ValidationError requires candidate_x"
        ),
    ),
    (
        lambda c: c.get("training_set") in {"constraint", "knn_constraint"}
        and c.get("problem") is not None
        and not _constrained(c["problem"]),
        (
            "training_set.md: ConstraintObjectiveSet/KNNConstraintObjectiveSet "
            "raise ValidationError without constraints"
        ),
    ),
    (
        lambda c: c.get("comparator") == "single"
        and c.get("problem") is not None
        and _n_obj(c["problem"]) > 1,
        "comparators.md: SingleObjectiveComparator is for single-objective problems",
    ),
    (
        lambda c: c.get("comparator") not in {None, "single", "weighted"}
        and c.get("problem") is not None
        and _n_obj(c["problem"]) == 1,
        "comparators.md table: multi-objective comparators need multiple objectives",
    ),
    (
        lambda c: c.get("planner") in {"ratio", "topk"}
        and c.get("strategy") in {"direct", "steady"},
        (
            "evaluation.md and preparation: RatioEvaluation/TopKEvaluation require "
            "acquisition scores, Direct/Steady produce none"
        ),
    ),
    (
        lambda c: c.get("feedback") == "predicted"
        and c.get("strategy") in {"direct", "steady"},
        "feedback.md: PredictedFeedback requires an objective prediction channel",
    ),
    (
        lambda c: c.get("change") == "replace_deap"
        and c.get("problem") is not None
        and (
            _n_obj(c["problem"]) != 1
            or _constrained(c["problem"])
            or c["problem"] in DISCRETE
            or c.get("strategy") in {"direct", "steady"}
        ),
        (
            "external_libraries.md: DeapGenerateUpdateAlgorithm needs "
            "single-objective unconstrained continuous problems; ConfigurationError"
        ),
    ),
)


def _allowed(partial: dict[str, Any]) -> bool:
    return not excluded_pair(partial) and not any(rule(partial) for rule, _ in _RULES)


def valid_config(config: dict[str, Any]) -> bool:
    return all(key in config for key in FACTOR_FIELDS) and _allowed(config)


_ORDER = tuple(FACTOR_FIELDS)


def _complete(fixed: dict[str, Any], *, variant: int = 0) -> dict[str, Any] | None:
    current = dict(fixed)
    if not _allowed(current):
        return None
    remaining = [key for key in _ORDER if key not in current]

    def search(index: int) -> dict[str, Any] | None:
        if index == len(remaining):
            return dict(current) if valid_config(current) else None
        key = remaining[index]
        values = FACTOR_VALUES[key]
        shift = (
            (((variant * 1103515245 + (index + 1) * 12345) & 0x7FFFFFFF) % len(values))
            if variant
            else 0
        )
        for offset in range(len(values)):
            current[key] = values[(offset + shift) % len(values)]
            if _allowed(current):
                found = search(index + 1)
                if found is not None:
                    return found
            current.pop(key, None)
        return None

    return search(0)


def _pair_set(config: dict[str, Any]) -> set[tuple[str, str, str, str]]:
    return {
        (left, config[left], right, config[right])
        for left, right in itertools.combinations(_ORDER, 2)
    }


def _pair_universe() -> set[tuple[str, str, str, str]]:
    universe = set()
    for left, right in itertools.combinations(_ORDER, 2):
        for lv in FACTOR_VALUES[left]:
            for rv in FACTOR_VALUES[right]:
                if _complete({left: lv, right: rv}) is not None:
                    universe.add((left, lv, right, rv))
    return universe


def _allpair_rows() -> list[dict[str, Any]]:
    from allpairspy import AllPairs

    rows = []
    try:
        for row in AllPairs(
            [list(FACTOR_VALUES[name]) for name in FACTOR_FIELDS],
            filter_func=lambda values: _allowed(
                {name: value for name, value in zip(FACTOR_FIELDS, values)}
            ),
        ):
            config = dict(zip(FACTOR_FIELDS, row, strict=True))
            if valid_config(config):
                rows.append(config)
    except Exception:
        pass
    return rows


def _cover(seed_with_allpairs: bool) -> list[dict[str, Any]]:
    universe = _pair_universe()
    covered: set[tuple[str, str, str, str]] = set()
    configs = list(_allpair_rows()) if seed_with_allpairs else []
    for config in configs:
        covered |= _pair_set(config) & universe
    ordered = sorted(universe)
    while covered != universe:
        left, lv, right, rv = next(pair for pair in ordered if pair not in covered)
        best, best_new = None, -1
        for variant in range(32):
            candidate = _complete({left: lv, right: rv}, variant=variant)
            if candidate is not None:
                new = len((_pair_set(candidate) & universe) - covered)
                if new > best_new:
                    best, best_new = candidate, new
        assert best is not None
        configs.append(best)
        covered |= _pair_set(best) & universe
    return configs


def completion_cases(*, seed_with_allpairs: bool) -> list[CaseConfig]:
    return [
        CaseConfig(**config, seed=1 + index % 3)
        for index, config in enumerate(_cover(seed_with_allpairs))
    ]


PAIRWISE_CASES = completion_cases(seed_with_allpairs=True)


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
    from saealib import max_steps

    return max_steps(2 + (case.seed - 1) // 2)


def _make_initializer(case: CaseConfig) -> Any:
    initializer = build_initializer(case.initializer)
    return (
        GuardedInitializer(initializer)
        if case.guard_initial_design and case.problem in DISCRETE
        else initializer
    )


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


def _run_root(case: CaseConfig, checked_runtime: Any) -> None:
    raw, _ = make_problem(case.problem, case.evaluation_path)
    wrapped, recorder = recorded_problem(raw)
    optimizer = _optimizer(case, wrapped)
    evaluator = build_evaluator(case)
    options: dict[str, Any] = {
        "seed": case.seed,
        "history_channels": ("summary", "front"),
        "recorder": recorder,
    }
    if evaluator is not None:
        options["evaluator"] = evaluator
    with checked_runtime(optimizer, **options) as runtime:
        if case.change == "none":
            runtime.run()
        else:
            status = runtime.step()
            if status is not StepStatus.FINISHED:
                runtime.request(build_change_command(case, wrapped))
                while status is not StepStatus.FINISHED:
                    status = runtime.step()
        predictions = _prediction_count(runtime.optimizer.observation)
    if case.surrogate != "none" and predictions <= 0:
        raise AssertionError(f"surrogate predict was not called for {_case_text(case)}")


def _empty_initializer() -> Any:
    from saealib.initializers import Initializer

    class Empty(Initializer):
        def initial_candidates(
            self, population: Any, archive: Any, *, progress: Any, limit: Any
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
        progress: Any,
        limit: Any,
        comparator: Any = None,
    ) -> Any:
        if progress.step == 1:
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
        progress: Any,
        comparator: Any = None,
    ) -> None:
        return None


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
            self.by_position.setdefault(position, []).append(Published(observation, 0))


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
            "history_channels": {re.compile(".*"): ("summary", "front")},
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
    raw, _ = make_problem(case.problem, case.evaluation_path)
    wrapped, recorder = recorded_problem(raw)
    inner = _optimizer(case, wrapped.derive())
    outer = Optimizer(
        wrapped,
        strategy=_InvokeStrategy(inner, case.context),
        initializer=_empty_initializer(),
        termination=max_steps(2),
    )
    evaluator = build_evaluator(case)
    options = {
        "seed": case.seed,
        "history_channels": {re.compile(".*"): ("summary", "front")},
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


def test_catalog_covers_every_public_component_of_covered_roles() -> None:
    assert public_uncovered_components() == []
    for cls, entry in BUILTIN_CATALOG.items():
        assert isinstance(entry.needs, Needs) and entry.role in COVERED_ROLES, cls
        assert entry.needs.constraints in {"any", "none", "required"}, cls
        assert entry.needs.variable_kinds, cls
        assert entry.needs.provides_uncertainty is not None and callable(entry.build), (
            cls
        )
    assert all(
        isinstance(reason, str) and reason for reason in EXCLUDED_COMPONENTS.values()
    )


def _checked_case(case: CaseConfig, checked_runtime: Any) -> None:
    expected = (*matching_defects(case.as_dict()), *matching_exclusions(case.as_dict()))
    try:
        _run_root(case, checked_runtime) if case.context == "root" else _run_multi(case)
    except Exception as error:
        if expected:
            matched = matching_failure(case.as_dict(), error)
            if matched is not None:
                pytest.xfail(matched.name)
        text = _case_text(case)
        raise AssertionError(
            f"case {text} seed={case.seed} failed; reproduce with "
            f"run_combination_case({text}): {type(error).__name__}: {error}"
        ) from error
    if expected:
        pytest.fail(
            f"known defect no longer manifests for {_case_text(case)} seed={case.seed}"
        )


@pytest.mark.parametrize("case", PAIRWISE_CASES, ids=_case_id)
def test_pairwise_component_configuration(
    case: CaseConfig, checked_runtime: Any
) -> None:
    _checked_case(case, checked_runtime)


def run_combination_case(case: CaseConfig) -> None:
    """Run one case through the same public checks as the parameterized test."""
    from _support.invariants import observe_run

    _run_root(case, observe_run) if case.context == "root" else _run_multi(case)


@pytest.mark.deep
def test_three_way_component_combinations(checked_runtime: Any) -> None:
    from allpairspy import AllPairs

    for index, row in enumerate(
        AllPairs(
            [list(FACTOR_VALUES[name]) for name in FACTOR_FIELDS],
            filter_func=lambda values: _allowed(
                {name: value for name, value in zip(FACTOR_FIELDS, values)}
            ),
            n=3,
        )
    ):
        config = dict(zip(FACTOR_FIELDS, row, strict=True))
        if valid_config(config):
            _checked_case(CaseConfig(**config, seed=1 + index % 3), checked_runtime)
