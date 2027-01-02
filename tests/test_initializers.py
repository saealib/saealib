"""Tests for Random and Sobol."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import saealib.initializer._initializer as initializer_module
from saealib import (
    Optimizer,
    max_fe,
    max_gen,
    registry,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.exceptions import ValidationError
from saealib.initializer import (
    LHS,
    Genome,
    Initializer,
    Random,
    Sobol,
)
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.population import Population
from saealib.problem import Problem
from saealib.strategy import Direct, Proposal
from saealib.survivor_selection import Truncation

DIM = 3
N_ARCHIVE = 8
N_POP = 4

LB = [-2.0] * DIM
UB = [3.0] * DIM


def _make_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(x**2)]),
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=LB,
        ub=UB,
    )


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, Random, Sobol, LHS],
    ids=["genome", "random", "sobol", "lhs"],
)
class TestInitializerSizeValidation:
    def test_population_larger_than_archive_raises(self, initializer_class):
        with pytest.raises(ValidationError, match="n_init_population"):
            initializer_class(3, 5)

    @pytest.mark.parametrize("bad", [-1, 1.5, "4", None, True, np.nan, np.inf])
    def test_invalid_sizes_raise(self, initializer_class, bad):
        for name in ("n_init_archive", "n_init_population"):
            with pytest.raises(ValidationError) as raised:
                if name == "n_init_archive":
                    initializer_class(bad, 0)
                else:
                    initializer_class(4, bad)
            message = str(raised.value)
            assert name in message and repr(bad) in message and ">= 0" in message

    def test_negative_sizes_raise(self, initializer_class):
        with pytest.raises(ValidationError, match="non-negative"):
            initializer_class(-1, 0)

    def test_equal_sizes_are_allowed(self, initializer_class):
        initializer_class(5, 5)


def test_lhs_samples_use_managed_qmc_entry(monkeypatch) -> None:
    from saealib.execution import _random_streams

    calls: list[tuple[int, int, int]] = []

    def samples(dim: int, seed: int, count: int) -> np.ndarray:
        calls.append((dim, seed, count))
        return np.zeros((count, dim))

    monkeypatch.setattr(_random_streams, "_qmc_latin_hypercube", samples)
    problem = _make_problem()
    result = initializer_module._lhs_samples(problem, 123, 4)
    assert calls == [(DIM, 123, 4)]
    assert result.shape == (4, DIM)
    assert np.all(result >= np.asarray(LB))
    assert np.all(result <= np.asarray(UB))


def test_sobol_samples_use_managed_qmc_entry(monkeypatch) -> None:
    from saealib.execution import _random_streams

    calls: list[tuple[int, int, int]] = []

    def samples(dim: int, seed: int, count: int) -> np.ndarray:
        calls.append((dim, seed, count))
        return np.zeros((count, dim))

    monkeypatch.setattr(_random_streams, "_qmc_sobol_samples", samples)
    problem = _make_problem()
    result = initializer_module._sobol_samples(problem, 123, 4)
    assert calls == [(DIM, 123, 4)]
    assert result.shape == (4, DIM)
    assert np.all(result >= np.asarray(LB))
    assert np.all(result <= np.asarray(UB))


# ---------------------------------------------------------------------------
# Importability
# ---------------------------------------------------------------------------


def test_random_initializer_not_exported_from_top_level():
    import saealib

    assert not hasattr(saealib, "Random")
    assert "Random" not in saealib.__all__


def test_sobol_initializer_not_exported_from_top_level():
    import saealib

    assert not hasattr(saealib, "Sobol")
    assert "Sobol" not in saealib.__all__


def test_random_initializer_importable_from_initializers():
    import saealib.initializer as m

    assert m.Random is Random


def test_sobol_initializer_importable_from_initializers():
    import saealib.initializer as m

    assert m.Sobol is Sobol


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "initializer",
    [
        Random(N_ARCHIVE, N_POP, seed=0),
        Sobol(N_ARCHIVE, N_POP, seed=0),
        LHS(N_ARCHIVE, N_POP, seed=0),
        Genome(N_ARCHIVE, N_POP, seed=0),
    ],
    ids=["random", "sobol", "lhs", "genome"],
)
def test_a_builtin_initializer_round_trips_through_a_spec_and_a_pickle(initializer):
    spec = registry.to_spec(initializer)
    rebuilt = registry.build(spec)

    assert type(rebuilt) is type(initializer)
    assert (rebuilt.n_init_archive, rebuilt.n_init_population, rebuilt.seed) == (
        N_ARCHIVE,
        N_POP,
        0,
    )
    payload = pickle.dumps(initializer)
    restored = pickle.loads(payload)
    assert b"saealib.initializer" in payload
    assert type(initializer).__name__.encode() in payload
    assert type(restored) is type(initializer)
    assert (restored.n_init_archive, restored.n_init_population, restored.seed) == (
        N_ARCHIVE,
        N_POP,
        0,
    )


@pytest.mark.parametrize("initializer_type", [Random, Sobol, LHS])
def test_driven_initializer_sizes_and_bounds(checked_runtime, initializer_type):
    from saealib.execution.optimizer import Optimizer
    from saealib.strategy import IndividualBased

    algorithm = GA(
        BLXAlpha(0.9, 0.4),
        Uniform(prob=0.1),
        Sequential(),
        Truncation(),
    )
    optimizer = Optimizer(
        _make_problem(),
        strategy=IndividualBased(0.1, algorithm=algorithm),
        initializer=initializer_type(N_ARCHIVE, N_POP, seed=0),
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert len(state.archive) == N_ARCHIVE
    assert len(state.population) == N_POP
    assert state.fe == N_ARCHIVE
    values = state.archive.get_array("x")
    assert np.all(values >= np.asarray(LB) - 1e-9)
    assert np.all(values <= np.asarray(UB) + 1e-9)


def test_driven_initializer_seed_reproducibility(checked_runtime):
    from saealib.execution.optimizer import Optimizer
    from saealib.strategy import IndividualBased

    def run_once():
        algorithm = GA(
            BLXAlpha(0.9, 0.4),
            Uniform(prob=0.1),
            Sequential(),
            Truncation(),
        )
        optimizer = Optimizer(
            _make_problem(),
            strategy=IndividualBased(0.1, algorithm=algorithm),
            initializer=Random(N_ARCHIVE, N_POP, seed=0),
            termination=max_gen(0),
        )
        with checked_runtime(optimizer, seed=0) as runtime:
            return runtime.run().archive.get_array("x")

    np.testing.assert_array_equal(run_once(), run_once())


def test_lhs_samples_keep_one_point_per_bin_in_every_dimension() -> None:
    problem = _make_problem()
    count = N_ARCHIVE
    samples = initializer_module._lhs_samples(problem, 123, count)
    scaled = (samples - np.asarray(LB)) / (np.asarray(UB) - np.asarray(LB))
    bins = np.floor(scaled * count).astype(int)
    for dimension in range(DIM):
        assert sorted(bins[:, dimension].tolist()) == list(range(count))


def test_sobol_samples_are_scrambled_by_their_seed() -> None:
    from scipy.stats import qmc

    problem = _make_problem()
    count = 4
    raw = qmc.scale(
        qmc.Sobol(d=DIM, scramble=False).random(count),
        np.asarray(LB),
        np.asarray(UB),
    )
    scrambled = initializer_module._sobol_samples(problem, 0, count)
    other_seed = initializer_module._sobol_samples(problem, 1, count)
    assert not np.allclose(scrambled, raw)
    assert not np.array_equal(scrambled, other_seed)


def _unbounded_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-np.inf, -np.inf],
        ub=[np.inf, np.inf],
    )


def _ga() -> GA:
    return GA(
        BLXAlpha(prob=0.9, alpha=0.4),
        Uniform(prob_var=0.1),
        Sequential(),
        Truncation(),
    )


@pytest.mark.parametrize(
    "initializer",
    [
        Random(2, 2, seed=0),
        LHS(2, 2, seed=0),
        Sobol(2, 2, seed=0),
        Genome(2, 2, seed=0),
    ],
    ids=["random", "lhs", "sobol", "genome"],
)
def test_bundled_initializers_refuse_infinite_bounds_before_evaluation(
    checked_runtime, initializer
) -> None:
    calls = [0]

    def objective(x):
        calls[0] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-np.inf, -np.inf],
        ub=[np.inf, np.inf],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(2, algorithm=_ga()),
        initializer=initializer,
        termination=max_fe(4),
    )
    with (
        pytest.raises(
            ValidationError,
            match=r"variables 0, 1 have no finite bounds.*finite bounds.*initializer",
        ),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert calls == [0]


@pytest.mark.parametrize(
    "initializer",
    [
        Random(2, 2, seed=0),
        LHS(2, 2, seed=0),
        Sobol(2, 2, seed=0),
        Genome(2, 2, seed=0),
    ],
    ids=["random", "lhs", "sobol", "genome"],
)
def test_bundled_initializers_name_the_one_sided_infinite_variable(
    checked_runtime, initializer
) -> None:
    calls = [0]

    def objective(x):
        calls[0] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, np.inf],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(2, algorithm=_ga()),
        initializer=initializer,
        termination=max_fe(4),
    )
    with (
        pytest.raises(ValidationError, match=r"variables 1 have no finite bounds"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert calls == [0]


def test_genome_initializer_accepts_a_space_with_its_own_sampling(checked_runtime):
    from saealib.population.genome import DenseVectorBatch
    from saealib.space import VectorSpace

    class NormalSpace(VectorSpace):
        def sample(self, n, rng=None):
            generator = (
                rng
                if isinstance(rng, np.random.Generator)
                else np.random.default_rng(rng)
            )
            return DenseVectorBatch(generator.normal(size=(n, self.dim)))

    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=NormalSpace(2, [-np.inf, -np.inf], [np.inf, np.inf]),
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(2, algorithm=_ga()),
        initializer=Genome(4, 4, seed=0),
        termination=max_fe(6),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 6
    assert state.finish_reason == "termination"
    assert len(state.archive) == 6


def test_an_unused_unbounded_template_in_the_tree_keeps_working(checked_runtime):
    def objective(x):
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    def other(x):
        return np.array([float(np.sum(np.abs(np.asarray(x, dtype=float))))])

    direction = np.array([-1.0])
    bounded = Problem(objective, 2, 1, direction, lb=[0.0, 0.0], ub=[1.0, 1.0])
    unbounded = Problem(
        other, 2, 1, direction, lb=[-np.inf, -np.inf], ub=[np.inf, np.inf]
    )
    template = Optimizer(
        unbounded,
        strategy=Direct(2, algorithm=_ga()),
        initializer=Random(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Holder(Direct):
        def __init__(self, algorithm, held):
            super().__init__(2, algorithm=algorithm)
            self.template = held

    optimizer = Optimizer(
        bounded,
        strategy=Holder(_ga(), template),
        initializer=Random(4, 4, seed=0),
        termination=max_fe(6),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 6
    assert state.finish_reason == "termination"
    assert len(state.archive) == 6


def test_solving_an_unbounded_template_with_a_finite_problem_keeps_working(
    checked_runtime,
):
    def objective(x):
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    def other(x):
        return np.array([float(np.sum(np.abs(np.asarray(x, dtype=float))))])

    direction = np.array([-1.0])
    bounded = Problem(objective, 2, 1, direction, lb=[0.0, 0.0], ub=[1.0, 1.0])
    inner_problem = Problem(other, 2, 1, direction, lb=[0.0, 0.0], ub=[1.0, 1.0])
    template = Optimizer(
        Problem(other, 2, 1, direction, lb=[-np.inf, -np.inf], ub=[np.inf, np.inf]),
        strategy=Direct(2, algorithm=_ga()),
        initializer=Random(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Solver(Direct):
        def __init__(self, algorithm, held, inner):
            super().__init__(2, algorithm=algorithm)
            self.template = held
            self.inner_problem = inner
            self.inner_results: list[tuple[int, str | None]] = []

        def propose(self, population, archive, *, limit, comparator=None):
            result = self.solve(self.template, key=0, problem=self.inner_problem)
            self.inner_results.append((result.fe, result.finish_reason))
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

    optimizer = Optimizer(
        bounded,
        strategy=Solver(_ga(), template, inner_problem),
        initializer=Random(4, 4, seed=0),
        termination=max_fe(6),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
        inner_results = list(runtime.optimizer.strategy.inner_results)
    assert state.fe == 6
    assert state.finish_reason == "termination"
    assert inner_results
    assert inner_results[0][0] > 0
    assert inner_results[0][1] is not None


def test_solving_an_unbounded_template_from_a_population_keeps_working(
    checked_runtime,
):
    class Fixed(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=4)
            candidates.extend(
                {
                    "x": self.rng.normal(size=(4, 2)),
                }
            )
            return candidates

    def objective(x):
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    direction = np.array([-1.0])
    problem = Problem(
        objective, 2, 1, direction, lb=[-np.inf, -np.inf], ub=[np.inf, np.inf]
    )
    template = Optimizer(
        strategy=Direct(2, algorithm=_ga()),
        initializer=Random(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Solver(Direct):
        def __init__(self, algorithm, held):
            super().__init__(2, algorithm=algorithm)
            self.template = held
            self.inner_results: list[tuple[int, str | None]] = []

        def propose(self, population, archive, *, limit, comparator=None):
            result = self.solve(self.template, key=0, population=population)
            self.inner_results.append((result.fe, result.finish_reason))
            return Proposal(
                candidates=population.empty_like(capacity=0),
                generations=1,
            )

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

    optimizer = Optimizer(
        problem,
        strategy=Solver(_ga(), template),
        initializer=Fixed(),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
        inner_results = list(runtime.optimizer.strategy.inner_results)
    assert state.finish_reason == "termination"
    assert inner_results
    assert inner_results[0][1] is not None


def test_an_initializer_defining_only_the_removed_initialize_hook_is_guided(
    checked_runtime,
) -> None:
    class InitializeOnly(Initializer):
        def initialize(self, provider, problem):
            return provider, problem

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=InitializeOnly(),
        termination=max_fe(2),
    )

    with (
        pytest.raises(NotImplementedError) as raised,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert "InitializeOnly" in message
    assert "initialize()" in message
    assert "initial_candidates(population, archive, *, limit)" in message


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, LHS, Random, Sobol],
    ids=["genome", "lhs", "random", "sobol"],
)
def test_a_bundled_initializer_subclass_defining_only_the_removed_hook_is_guided(
    checked_runtime, initializer_class
) -> None:
    class RemovedHookOnly(initializer_class):
        def initialize(self, provider, problem):
            raise AssertionError("the removed hook was called")

    optimizer = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=RemovedHookOnly(2, 2, seed=0),
        termination=max_fe(4),
    )

    with (
        pytest.raises(NotImplementedError) as raised,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert "RemovedHookOnly" in message
    assert "initialize()" in message
    assert "initial_candidates(population, archive, *, limit)" in message


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, LHS, Random, Sobol],
    ids=["genome", "lhs", "random", "sobol"],
)
def test_a_bundled_initializer_subclass_with_both_hooks_runs_initial_candidates(
    checked_runtime, initializer_class
) -> None:
    called: list[bool] = []

    class BothHooks(initializer_class):
        def initialize(self, provider, problem):
            raise AssertionError("the removed hook was called")

        def initial_candidates(self, population, archive, *, limit):
            called.append(True)
            return super().initial_candidates(population, archive, limit=limit)

    optimizer = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=BothHooks(2, 2, seed=0),
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert called == [True]
    assert state.fe == 2

    class Derived(BothHooks):
        pass

    derived = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=Derived(2, 2, seed=0),
        termination=max_fe(2),
    )
    with checked_runtime(derived, seed=0) as runtime:
        derived_state = runtime.run()
    assert called == [True, True]
    assert derived_state.fe == 2


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, LHS, Random, Sobol],
    ids=["genome", "lhs", "random", "sobol"],
)
def test_a_bundled_initializer_subclass_keeping_the_inherited_hook_runs(
    checked_runtime, initializer_class
) -> None:
    class InheritedHook(initializer_class):
        pass

    optimizer = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=InheritedHook(2, 2, seed=0),
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 2


def test_an_initializer_inheriting_the_removed_hook_from_a_later_base_is_guided(
    checked_runtime,
) -> None:
    class WithInitialize:
        def initialize(self, provider, problem):
            return provider, problem

    class MixedBase(Initializer, WithInitialize):
        pass

    optimizer = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=MixedBase(),
        termination=max_fe(2),
    )
    with (
        pytest.raises(NotImplementedError) as raised,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert "MixedBase" in message
    assert "initialize()" in message
    assert "initial_candidates(population, archive, *, limit)" in message


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, LHS, Random, Sobol],
    ids=["genome", "lhs", "random", "sobol"],
)
def test_a_bundled_initializer_subclass_with_an_unrelated_initialize_helper_runs(
    checked_runtime, initializer_class
) -> None:
    class WithHelper(initializer_class):
        def initialize(self):
            self.ready = True

    optimizer = Optimizer(
        _make_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=WithHelper(2, 2, seed=0),
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 2


@pytest.mark.parametrize("with_helper", [False, True], ids=["plain", "helper"])
def test_an_initializer_without_initial_candidates_names_the_missing_method(
    checked_runtime, with_helper: bool
) -> None:
    if with_helper:

        class Missing(Initializer):
            def initialize(self):
                self.ready = True

    else:

        class Missing(Initializer):
            pass

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=Missing(),
        termination=max_fe(2),
    )
    with (
        pytest.raises(NotImplementedError) as raised,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert (
        "Missing must implement initial_candidates(population, archive, *, limit) "
        "-> Population" in message
    )
    assert "removed 0.1.0" not in message


def test_a_custom_initializer_that_does_not_sample_bounds_keeps_working(
    checked_runtime,
) -> None:
    class FixedRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": np.array([[0.5, -0.5], [0.25, 0.75]])})
            return candidates

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=FixedRows(),
        termination=max_fe(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        state = runtime.run()
    assert state.fe == 2
    assert len(state.archive) == 2


def test_a_space_sampling_initializer_refuses_infinite_bounds_before_evaluation(
    checked_runtime,
) -> None:
    class SpaceSampling(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            batch = self.problem.space.sample(2, self.rng)
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": batch.array})
            return candidates

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=Direct(2, algorithm=_ga()),
        initializer=SpaceSampling(),
        termination=max_fe(2),
    )
    with (
        pytest.raises(ValidationError, match=r"variables 0, 1 have no finite bounds"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()


@pytest.mark.parametrize(
    "initializer_class",
    [Genome, Random, Sobol, LHS],
    ids=["genome", "random", "sobol", "lhs"],
)
def test_initializer_sizes_accept_integral_floats_and_store_ints(
    initializer_class,
) -> None:
    initializer = initializer_class(20.0, 10.0)
    assert initializer.n_init_archive == 20
    assert initializer.n_init_population == 10
    assert type(initializer.n_init_archive) is int
    assert type(initializer.n_init_population) is int
