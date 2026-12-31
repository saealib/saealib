"""Common contracts of algorithm operators, selection, and runtime sizes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    GA,
    PSO,
    Algorithm,
    ArchiveObjectiveSet,
    ConfigurationError,
    ContinuousVariable,
    Crossover,
    CrossoverBLXAlpha,
    CrossoverIntegerSBX,
    CrossoverSBX,
    DirectStrategy,
    DuplicateElimination,
    EvaluateAll,
    GaussianKernel,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    Initializer,
    IntegerVariable,
    LHSInitializer,
    MeanPrediction,
    Mutation,
    MutationPolynomial,
    MutationUniform,
    Optimizer,
    ParameterSchedule,
    Population,
    PopulationAttribute,
    PreSelectionStrategy,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    Repair,
    ReplaceComponent,
    ReplacementRejectedError,
    SequentialSelection,
    SetParameter,
    SingleObjectiveComparator,
    TruncationSelection,
    ValidationError,
    max_gen,
    standalone,
)
from saealib.execution.driving import Proposal


def _continuous_problem() -> Problem:
    return sphere_problem_bounded_by_five()


def _ga(
    *,
    crossover: Any = None,
    mutation: Any = None,
    parent_selection: Any = None,
    survivor_selection: Any = None,
    duplicate_elimination: Any = None,
    population_size: int | None = None,
) -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4) if crossover is None else crossover,
        MutationUniform(prob_var=0.3) if mutation is None else mutation,
        SequentialSelection() if parent_selection is None else parent_selection,
        TruncationSelection() if survivor_selection is None else survivor_selection,
        duplicate_elimination=duplicate_elimination,
        population_size=population_size,
    )


def test_repairs_run_once_per_candidate_after_variation_and_before_projection(
    checked_runtime,
) -> None:
    events: list[Any] = []
    evaluated: list[np.ndarray] = []

    class RecordingCrossover(Crossover):
        def __init__(self) -> None:
            self.prob = 1.0

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del bounds, rng
            events.append(("crossover", len(parents_batch)))
            return np.full_like(parents_batch, 5.0)

    class RecordingMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            events.append(("mutation", len(candidates_batch)))
            return np.asarray(candidates_batch, dtype=float) + 0.25

    class RecordingRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            events.append(("repair", tuple(float(v) for v in np.round(x, 2))))
            return np.array([9.0, -9.0])

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        evaluated.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    algorithm = _ga(
        crossover=RecordingCrossover(),
        mutation=RecordingMutation(),
        population_size=2,
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
        repair=RecordingRepair(),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        runtime.step()
        events.clear()
        evaluated.clear()
        runtime.step()
    assert events == [
        ("crossover", 1),
        ("mutation", 2),
        ("repair", (5.25, 5.25)),
        ("repair", (5.25, 5.25)),
    ]
    np.testing.assert_array_equal(evaluated, [[1.0, -1.0], [1.0, -1.0]])


def test_custom_algorithm_candidates_are_clipped_at_the_ask_exit(
    checked_runtime,
) -> None:
    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.0, -3.0], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    calls: list[np.ndarray] = []

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        calls.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=RawProposal()),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        runtime.step()
        calls.clear()
        runtime.step()
    np.testing.assert_array_equal(calls, [[1.0, -1.0], [1.0, -1.0]])


def test_exit_projection_rounds_integer_variables_after_repair(checked_runtime) -> None:
    evaluated: list[np.ndarray] = []

    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.4, -3.4], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        evaluated.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 2), ContinuousVariable(-1.0, 1.0)],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=RawProposal()),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=6) as runtime:
        runtime.step()
        evaluated.clear()
        runtime.step()
    np.testing.assert_array_equal(evaluated, [[2.0, -1.0], [2.0, -1.0]])


def test_optimizer_repair_part_sees_out_of_bounds_custom_proposal_once(
    checked_runtime,
) -> None:
    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.0, -3.0], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    seen: list[tuple[float, float]] = []

    class CountingRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            seen.append((float(x[0]), float(x[1])))
            return np.asarray(x, dtype=float)

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=RawProposal()),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
        repair=CountingRepair(),
    )
    with checked_runtime(optimizer, seed=7) as runtime:
        runtime.step()
        seen.clear()
        runtime.step()
    assert seen == [(3.0, -3.0), (3.0, -3.0)]


@pytest.mark.parametrize(
    "operator",
    [
        CrossoverSBX(prob=1.0, eta=2.5),
        CrossoverSBX(prob=1.0, eta=0.5),
        CrossoverIntegerSBX(prob=1.0, eta=2.5),
        CrossoverIntegerSBX(prob=1.0, eta=0.5),
    ],
    ids=lambda op: f"{type(op).__name__}-eta{op.eta}",
)
def test_builtin_crossovers_are_finite_and_bounded_for_out_of_bounds_input(
    operator: Any,
) -> None:
    rng = np.random.default_rng(4)
    parents = rng.uniform(-8.0, 8.0, size=(64, 2, 4))
    lower = np.full(4, -5.0)
    upper = np.full(4, 5.0)
    with np.errstate(all="ignore"):
        children = operator.crossover_batch(
            parents, (lower, upper), rng=np.random.default_rng(9)
        )
    assert np.isfinite(children).all()
    assert np.all(children >= lower) and np.all(children <= upper)


@pytest.mark.parametrize("eta", [0.5, 15.5])
def test_polynomial_mutation_is_finite_for_fractional_eta_and_out_of_bounds(
    eta: float,
) -> None:
    rng = np.random.default_rng(11)
    values = rng.uniform(-8.0, 8.0, size=(64, 5))
    lower = np.full(5, -5.0)
    upper = np.full(5, 5.0)
    with np.errstate(all="ignore"):
        changed = MutationPolynomial(prob=1.0, eta=eta, prob_var=1.0).mutate_batch(
            values, (lower, upper), rng=np.random.default_rng(2)
        )
        unchanged = MutationPolynomial(prob=0.0, eta=eta, prob_var=1.0).mutate_batch(
            values, (lower, upper), rng=np.random.default_rng(2)
        )
    assert np.isfinite(changed).all()
    assert np.all(changed >= lower) and np.all(changed <= upper)
    assert np.isfinite(unchanged).all()
    np.testing.assert_array_equal(unchanged, values)


def test_pymoo_polynomial_mutation_is_finite_for_fractional_eta_out_of_bounds() -> None:
    pytest.importorskip("pymoo")
    from pymoo.operators.mutation.pm import PM

    from saealib import PymooMutation

    values = np.random.default_rng(12).uniform(-8.0, 8.0, size=(32, 4))
    lower = np.full(4, -5.0)
    upper = np.full(4, 5.0)
    operator = PymooMutation(PM(eta=15.5, prob_var=1.0), prob=1.0)
    with np.errstate(all="ignore"):
        result = operator.mutate_batch(
            values, (lower, upper), rng=np.random.default_rng(3)
        )
    assert np.isfinite(result).all()
    assert np.all(result >= lower) and np.all(result <= upper)


def test_ga_supplies_first_child_and_uses_runtime_population_size(
    checked_runtime,
) -> None:
    seen: list[tuple[int, int, int | None]] = []

    class RecordingSurvivors(TruncationSelection):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            seen.append((len(pool), n_survivors, first_child))
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    algorithm = _ga(survivor_selection=RecordingSurvivors(), population_size=3)
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(6, 4),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=13) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        runtime.request(SetParameter("strategy.algorithm", "population_size", 5))
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 5
    assert seen == [(7, 3, 4), (8, 5, 3)]


def test_legacy_survivor_selection_without_first_child_still_runs(
    checked_runtime,
) -> None:
    class LegacySelection(TruncationSelection):
        def select(  # ty: ignore[incompatible-method-override]
            self, pool, n_survivors, rng=None, *, comparator
        ):
            return super().select(pool, n_survivors, rng=rng, comparator=comparator)

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(survivor_selection=LegacySelection())),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=14) as runtime:
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4


def test_initialization_count_and_runtime_population_size_are_separate(
    checked_runtime,
) -> None:
    algorithm = _ga(population_size=3)
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(6, 4),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=17) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        assert len(runtime.optimizer.observation.archive) == 6
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_ga_constructor_rejects_invalid_population_size(bad: Any) -> None:
    with pytest.raises(ValidationError, match="population_size"):
        _ga(population_size=bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_runtime_rejects_invalid_population_size_change_without_advancing(
    checked_runtime, bad: Any
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=3)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(10),
    )
    with checked_runtime(optimizer, seed=19, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        before = runtime.optimizer.observation.population.get_array("x").copy()
        runtime.request(SetParameter("strategy.algorithm", "population_size", bad))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed.population_size == 3
        np.testing.assert_array_equal(
            runtime.optimizer.observation.population.get_array("x"), before
        )


def test_parameter_schedule_writes_ratio_and_state_values() -> None:
    ratios: list[float] = []

    def by_ratio(ratio: float) -> int:
        ratios.append(ratio)
        return max(1, round(4 * (1.0 - ratio)))

    controller = ParameterSchedule(
        "strategy.algorithm", "population_size", by_ratio, max_fe=10
    )
    first = controller.decide(cast(Any, SimpleNamespace(fe=2)))
    second = controller.decide(cast(Any, SimpleNamespace(fe=20)))
    assert [cast(SetParameter, command).value for command in first] == [3]
    assert [cast(SetParameter, command).value for command in second] == [1]
    assert ratios == [0.2, 1.0]

    by_state = ParameterSchedule(
        "strategy.algorithm", "population_size", lambda state: state.fe + 1
    )
    command = cast(Any, by_state.decide(cast(Any, SimpleNamespace(fe=7))))[0]
    assert isinstance(command, SetParameter)
    assert (command.position, command.name, command.value) == (
        "strategy.algorithm",
        "population_size",
        8,
    )

    alias = ParameterSchedule(
        "strategy.algorithm", "population_size", value=lambda ratio: ratio, max_fe=4
    )
    assert cast(Any, alias.decide(cast(Any, SimpleNamespace(fe=1))))[
        0
    ].value == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {"schedule": None},
        {"schedule": 3},
        {"schedule": lambda value: value, "max_fe": 0},
        {"schedule": lambda value: value, "max_fe": -2},
        {"schedule": lambda value: value, "max_fe": float("nan")},
        {"schedule": lambda value: value, "max_fe": True},
    ],
)
def test_parameter_schedule_rejects_invalid_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="ParameterSchedule"):
        ParameterSchedule("strategy.algorithm", "population_size", **kwargs)


def test_parameter_schedule_resizes_the_population_during_a_run(
    checked_runtime,
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(5, 4),
        termination=max_gen(5),
    )
    sizes: list[int] = []
    with checked_runtime(optimizer, seed=23) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm",
                "population_size",
                lambda ratio: 4 if ratio < 0.5 else 2,
                max_fe=16,
            )
        )
        for _ in range(4):
            runtime.step()
            sizes.append(len(runtime.optimizer.observation.population))
    assert sizes[-1] == 2
    assert 2 in sizes


def test_replacement_with_orphaned_schedule_write_warns_and_keeps_replacement(
    checked_runtime,
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=29) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        with pytest.warns(RuntimeWarning, match="skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        with pytest.warns(RuntimeWarning, match="skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_orphaned_direct_write_after_replacement_is_skipped(checked_runtime) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=37) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        with pytest.warns(RuntimeWarning, match="skipped write.*population_size"):
            runtime.step()
        with pytest.raises(ConfigurationError):
            runtime.request(SetParameter("strategy.algorithm", "no_such_parameter", 2))
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_other_invalid_controller_writes_are_still_refused(checked_runtime) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(4),
    )

    class InvalidWrite:
        def decide(self, state: Any) -> list[Any]:
            if state.step < 1:
                return []
            return [SetParameter("strategy.algorithm", "no_such_parameter", 1)]

    with checked_runtime(optimizer, seed=31, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.add_controller(InvalidWrite())
        with pytest.raises(ReplacementRejectedError):
            runtime.step()


@pytest.mark.parametrize(
    "field",
    [
        "crossover",
        "mutation",
        "parent_selection",
        "survivor_selection",
        "integer_crossover",
        "integer_mutation",
        "categorical_crossover",
        "categorical_mutation",
        "duplicate_elimination",
    ],
)
def test_ga_rejects_wrong_operator_roles_at_assembly(field: str) -> None:
    settings: dict[str, Any] = {
        "crossover": CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        "mutation": MutationUniform(prob_var=0.3),
        "parent_selection": SequentialSelection(),
        "survivor_selection": TruncationSelection(),
        "integer_crossover": CrossoverIntegerSBX(prob=0.9, eta=20.0),
        "integer_mutation": MutationUniform(prob_var=0.3),
        "categorical_crossover": CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        "categorical_mutation": MutationUniform(prob_var=0.3),
        "duplicate_elimination": None,
    }
    settings[field] = PSO()
    expected = field if field == "duplicate_elimination" else "does not carry"
    with pytest.raises(ConfigurationError, match=expected):
        GA(**settings)


def test_post_wrappers_reject_wrong_inner_roles_at_assembly() -> None:
    from saealib import PostCrossover, PostMutation

    with pytest.raises(ConfigurationError, match="crossover"):
        PostCrossover(TruncationSelection())
    with pytest.raises(ConfigurationError, match="mutation"):
        PostMutation(TruncationSelection())


def test_deap_mutation_clips_only_gated_rows() -> None:
    pytest.importorskip("deap")
    from saealib.mutation import DeapMutation

    def identity(individual):
        return (individual,)

    values = np.array([[5.0, -5.0], [8.0, -8.0]])
    bounds = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    gate = np.random.default_rng(11).random(2) < 0.3
    assert gate.any() and not gate.all()
    result = DeapMutation(identity, prob=0.3).mutate_batch(
        values, bounds, rng=np.random.default_rng(11)
    )
    np.testing.assert_array_equal(result[~gate], values[~gate])
    assert np.all(result[gate] >= -1.0) and np.all(result[gate] <= 1.0)


def test_deap_adapters_handle_out_of_bounds_and_fractional_eta() -> None:
    pytest.importorskip("deap")
    from deap import base, tools

    from saealib.crossover import DeapCrossover
    from saealib.mutation import DeapMutation

    lower = [-5.0] * 4
    upper = [5.0] * 4
    toolbox = base.Toolbox()
    toolbox.register(
        "mate", tools.cxSimulatedBinaryBounded, eta=2.5, low=lower, up=upper
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        eta=15.5,
        low=lower,
        up=upper,
        indpb=1.0,
    )
    crossover = DeapCrossover(getattr(toolbox, "mate"))
    mutation = DeapMutation(getattr(toolbox, "mutate"))
    bounds = (np.full(4, -5.0), np.full(4, 5.0))
    parents = np.random.default_rng(0).uniform(-8.0, 8.0, size=(32, 2, 4))
    with np.errstate(all="ignore"):
        children = crossover.crossover_batch(
            parents, bounds, rng=np.random.default_rng(2)
        )
        mutants = mutation.mutate_batch(
            parents[:, 0], bounds, rng=np.random.default_rng(3)
        )
    assert np.isfinite(children).all()
    assert np.all(children >= -5.0) and np.all(children <= 5.0)
    assert np.isfinite(mutants).all()
    assert np.all(mutants >= -5.0) and np.all(mutants <= 5.0)


def test_sbx_mixed_finite_and_unbounded_bounds_stay_inside_finite_axes() -> None:
    parents = np.array([[[10.0, 0.0], [-10.0, 1.0]]])
    bounds = (np.array([-5.0, -np.inf]), np.array([5.0, np.inf]))
    for operator in (
        CrossoverSBX(prob=1.0, eta=2.5, prob_var=1.0),
        CrossoverIntegerSBX(prob=1.0, eta=2.5, prob_var=1.0),
    ):
        with np.errstate(all="ignore"):
            children = operator.crossover_batch(
                parents, bounds, rng=np.random.default_rng(0)
            )
        assert np.isfinite(children).all()
        assert np.all(children[..., 0] >= -5.0)
        assert np.all(children[..., 0] <= 5.0)


def test_polynomial_mutation_leaves_unbounded_axes_finite_and_unchanged() -> None:
    values = np.array([[2.0, 0.0], [-3.0, 4.0]])
    bounds = (np.array([-5.0, -np.inf]), np.array([5.0, np.inf]))
    operator = MutationPolynomial(prob=1.0, eta=2.5, prob_var=1.0)
    with np.errstate(all="ignore"):
        result = operator.mutate_batch(values, bounds, rng=np.random.default_rng(1))
    assert np.isfinite(result).all()
    assert np.all(result[:, 0] >= -5.0) and np.all(result[:, 0] <= 5.0)
    np.testing.assert_array_equal(result[:, 1], values[:, 1])


def test_restored_parameter_is_not_treated_as_orphaned(checked_runtime) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(8),
    )
    with checked_runtime(optimizer, seed=41, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _ga(population_size=4)))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, GA)
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        runtime.step()
        assert runtime.optimizer.strategy.algorithm.population_size == 2
        with pytest.raises(ConfigurationError):
            runtime.request(
                SetParameter(
                    "strategy.algorithm", "population_size", LHSInitializer(2, 2)
                )
            )


def test_pymoo_full_and_partial_tell_receive_repaired_variables(
    checked_runtime,
) -> None:
    pytest.importorskip("pymoo")
    from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

    from saealib import PymooAlgorithm

    class RecordingEngine(PymooGA):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.told_x = []

        def tell(self, infills=None, **kwargs):
            if infills is not None:
                self.told_x.append(np.asarray(infills.get("X"), dtype=float).copy())
            return super().tell(infills=infills, **kwargs)

    inputs: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            inputs.append(values.copy())
            return 0.5 * values

    full = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(
            n_offspring=4,
            algorithm=PymooAlgorithm(RecordingEngine(pop_size=4)),
        ),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(full, seed=43) as runtime:
        runtime.step()
        inputs.clear()
        runtime.step()
        component = cast(Any, runtime.optimizer.strategy.algorithm)
        engine = component._working_engine
        assert engine.told_x
        assert engine.told_x[-1].shape == (4, 2)
        for row in engine.told_x[-1]:
            assert any(np.array_equal(2.0 * row, source) for source in inputs)

    partial = Optimizer(
        _continuous_problem(),
        strategy=PreSelectionStrategy(
            4,
            2,
            algorithm=PymooAlgorithm(
                RecordingEngine(pop_size=4), allow_partial_tell=True
            ),
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(partial, seed=45) as runtime:
        runtime.step()
        inputs.clear()
        runtime.step()
        component = cast(Any, runtime.optimizer.strategy.algorithm)
        engine = component._working_engine
        assert engine.told_x
        assert engine.told_x[-1].shape == (2, 2)
        for row in engine.told_x[-1]:
            assert any(np.array_equal(2.0 * row, source) for source in inputs)


def test_deap_tell_updates_strategy_with_repaired_variables(checked_runtime) -> None:
    pytest.importorskip("deap")
    from saealib.algorithms import DeapGenerateUpdateAlgorithm

    class ZeroRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return np.zeros_like(np.asarray(x, dtype=float))

    class Strategy:
        def __init__(self) -> None:
            self.updated = []

        def generate(self, ind_init):
            return [ind_init([5.0, -5.0]), ind_init([6.0, -6.0])]

        def update(self, population):
            self.updated.append(
                [
                    np.asarray(individual, dtype=float).copy()
                    for individual in population
                ]
            )

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(
            n_offspring=2,
            algorithm=DeapGenerateUpdateAlgorithm(Strategy()),
        ),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        repair=ZeroRepair(),
    )
    with checked_runtime(optimizer, seed=47) as runtime:
        runtime.step()
        runtime.step()
        component = cast(Any, runtime.optimizer.strategy.algorithm)
        working = component._working_strategy
        np.testing.assert_array_equal(working.updated[-1], np.zeros((2, 2)))


def test_generation_strategy_repairs_candidates_before_inner_prediction(
    checked_runtime,
) -> None:
    seen: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return 0.5 * np.asarray(x, dtype=float)

    class ShiftAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            current = np.asarray(population.get_array("x"), dtype=float)
            seen.append(current.copy())
            candidates = population.empty_like(capacity=len(current))
            candidates.extend({"x": current + 10.0})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            return offspring

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=GenerationBasedStrategy(
            gen_ctrl=1,
            algorithm=ShiftAlgorithm(),
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=49) as runtime:
        runtime.step()
        seen.clear()
        runtime.step()
        assert len(seen) >= 2
        assert np.all(seen[-1] <= 5.01)
        assert np.max(np.abs(seen[-1])) > 3.0


def test_generation_strategy_uses_runtime_population_size(checked_runtime) -> None:
    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return 0.5 * np.asarray(x, dtype=float)

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=GenerationBasedStrategy(
            gen_ctrl=1,
            algorithm=_ga(population_size=2),
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=50) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 2
        assert len(runtime.optimizer.observation.archive) == 5


def test_individual_strategy_uses_runtime_population_size_and_repair(
    checked_runtime,
) -> None:
    evaluated: list[np.ndarray] = []
    repaired: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            result = 0.5 * np.asarray(x, dtype=float)
            repaired.append(result.copy())
            return result

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            1.0,
            algorithm=_ga(population_size=2),
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=51) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        evaluated.clear()
        repaired.clear()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 2
        assert len(evaluated) == 2
        assert len(repaired) == 2
        assert all(
            any(np.array_equal(row, source) for source in repaired) for row in evaluated
        )


def test_custom_strategy_calls_see_repaired_candidates_before_planning(
    checked_runtime,
) -> None:
    repaired_inputs: list[np.ndarray] = []
    planner_inputs: list[np.ndarray] = []
    evaluated: list[np.ndarray] = []

    class ClampRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repaired_inputs.append(values.copy())
            return np.full_like(values, 3.0)

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition, *, limit=None, ratio=None, k=None):
            planner_inputs.append(
                np.asarray(candidates.get_array("x"), dtype=float).copy()
            )
            return super().plan(candidates, acquisition, limit=limit, ratio=ratio, k=k)

    class RawAskStrategy(DirectStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            del limit
            candidates = self.algorithm.ask(
                population,
                archive,
                n_offspring=2,
                comparator=comparator,
            )
            plan = self.evaluation_planner.plan(candidates, None)
            return Proposal(candidates=candidates, plan=plan, generations=1)

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=RawAskStrategy(
            n_offspring=2,
            algorithm=_ga(population_size=2),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(3),
        repair=ClampRepair(),
    )
    with checked_runtime(optimizer, seed=53) as runtime:
        runtime.step()
        repaired_inputs.clear()
        planner_inputs.clear()
        evaluated.clear()
        runtime.step()
    assert len(repaired_inputs) == 2
    assert len(planner_inputs) == 1
    np.testing.assert_array_equal(planner_inputs[0], [[1.0, 1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(evaluated, [[1.0, 1.0], [1.0, 1.0]])


def test_duplicate_elimination_checks_projected_rows_and_repairs_each_once(
    checked_runtime,
) -> None:
    class FixedInitial(Initializer):
        n_init_population = 4

        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=4)
            candidates.extend({"x": np.tile([0.5, 0.5], (4, 1))})
            return candidates

    repair_calls: list[np.ndarray] = []

    class InteriorRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float).copy()
            repair_calls.append(values.copy())
            interior = (values != 0.0).all(axis=-1) & (np.abs(values) < 1.0).all(
                axis=-1
            )
            values[interior] = 1.0
            return values

    mutation_calls: list[int] = []

    class BatchMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del candidates_batch, mutate_range, rng
            mutation_calls.append(1)
            value = 3.0 if len(mutation_calls) == 1 else 0.0
            return np.full((4, 2), value)

    def objective(x: Any) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=4,
            algorithm=_ga(
                mutation=BatchMutation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(),
        termination=max_gen(2),
        repair=InteriorRepair(),
    )
    with checked_runtime(optimizer, seed=59) as runtime:
        runtime.step()
        np.testing.assert_array_equal(
            runtime.optimizer.observation.population.get_array("x"),
            np.ones((4, 2)),
        )
        repair_calls.clear()
        mutation_calls.clear()
        runtime.step()
        evaluated = runtime.optimizer.observation.population.get_array("x")
    assert len(mutation_calls) == 2
    np.testing.assert_array_equal(evaluated, np.zeros((4, 2)))
    assert len(repair_calls) == 8


def test_restoring_replacement_applies_the_pending_scheduled_write(
    checked_runtime,
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(8),
    )
    with checked_runtime(optimizer, seed=61) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        with pytest.warns(RuntimeWarning, match="skipped write.*population_size"):
            runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _ga(population_size=5)))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, GA)
        assert runtime.optimizer.strategy.algorithm.population_size == 2
        assert len(runtime.optimizer.observation.population) == 2


def test_restoration_transaction_with_invalid_write_rolls_back(
    checked_runtime,
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(8),
    )

    class RestoreAndWrite:
        def __init__(self, schedule: ParameterSchedule) -> None:
            self.schedule = schedule
            self.calls = 0

        def decide(self, state: Any) -> list[Any]:
            self.calls += 1
            if state.step < 1:
                return list(self.schedule.decide(state))
            if self.calls == 2:
                return list(self.schedule.decide(state))
            return [
                ReplaceComponent("strategy.algorithm", _ga(population_size=5)),
                SetParameter("strategy.algorithm", "population_size", 2),
                SetParameter("strategy.algorithm", "no_such_parameter", 2),
            ]

    with checked_runtime(optimizer, seed=63, on_rejection="stop") as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        with pytest.warns(RuntimeWarning, match="skipped write.*population_size"):
            runtime.step()
        controller = RestoreAndWrite(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.add_controller(controller)
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_survivor_selection_first_child_on_partial_and_empty_offspring(
    checked_runtime,
) -> None:
    seen: list[tuple[int, int, int | None]] = []

    class RecordingSelection(TruncationSelection):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            seen.append((len(pool), n_survivors, first_child))
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    algorithm = _ga(survivor_selection=RecordingSelection(), population_size=3)
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=67) as runtime:
        runtime.step()
        runtime.step()
    assert seen == [(6, 3, 4)]

    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    population = Population(attrs, 4)
    population.extend(
        {
            "x": np.zeros((4, 2)),
            "f": np.zeros((4, 1)),
            "g": np.zeros((4, 0)),
            "cv": np.zeros(4),
        }
    )
    empty = population.empty_like(capacity=0)
    standalone_ga = _ga(survivor_selection=RecordingSelection())
    with standalone(
        standalone_ga, problem=_continuous_problem(), rng=np.random.default_rng(69)
    ):
        result = standalone_ga.tell(
            population,
            empty,
            None,
            comparator=SingleObjectiveComparator(),
        )
    assert len(result) == 4
    assert seen[-1] == (4, 4, 4)


def test_orphan_with_invalid_controller_write_rolls_back(
    checked_runtime,
) -> None:
    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(algorithm=_ga(population_size=4)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=71, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()

        class RestoreAndFail:
            def decide(self, state: Any) -> list[Any]:
                if state.step < 1:
                    return []
                return [
                    ReplaceComponent("strategy.algorithm", _ga(population_size=5)),
                    SetParameter("strategy.algorithm", "population_size", 2),
                    SetParameter("strategy.algorithm", "no_such_parameter", 2),
                ]

        runtime.add_controller(RestoreAndFail())
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
