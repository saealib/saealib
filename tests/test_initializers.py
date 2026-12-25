"""Tests for RandomInitializer and SobolInitializer."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import saealib.initializers.initializer as initializer_module
from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    LHSInitializer,
    MutationUniform,
    Optimizer,
    SequentialSelection,
    TruncationSelection,
    max_fe,
    max_gen,
    registry,
)
from saealib.exceptions import ValidationError
from saealib.execution.driving import Proposal
from saealib.initializers import (
    GenomeInitializer,
    Initializer,
    RandomInitializer,
    SobolInitializer,
)
from saealib.problem import Problem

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
    [GenomeInitializer, RandomInitializer, SobolInitializer, LHSInitializer],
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


def test_random_initializer_importable_from_top_level():
    import saealib

    assert hasattr(saealib, "RandomInitializer")
    assert saealib.RandomInitializer is RandomInitializer  # type: ignore[attr-defined]


def test_sobol_initializer_importable_from_top_level():
    import saealib

    assert hasattr(saealib, "SobolInitializer")
    assert saealib.SobolInitializer is SobolInitializer  # type: ignore[attr-defined]


def test_random_initializer_importable_from_initializers():
    import saealib.initializers as m

    assert m.RandomInitializer is RandomInitializer


def test_sobol_initializer_importable_from_initializers():
    import saealib.initializers as m

    assert m.SobolInitializer is SobolInitializer


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "initializer",
    [
        RandomInitializer(N_ARCHIVE, N_POP, seed=0),
        SobolInitializer(N_ARCHIVE, N_POP, seed=0),
        LHSInitializer(N_ARCHIVE, N_POP, seed=0),
        GenomeInitializer(N_ARCHIVE, N_POP, seed=0),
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
    assert b"saealib.initializers" in payload
    assert type(initializer).__name__.encode() in payload
    assert type(restored) is type(initializer)
    assert (restored.n_init_archive, restored.n_init_population, restored.seed) == (
        N_ARCHIVE,
        N_POP,
        0,
    )


@pytest.mark.parametrize(
    "initializer_type", [RandomInitializer, SobolInitializer, LHSInitializer]
)
def test_driven_initializer_sizes_and_bounds(checked_runtime, initializer_type):
    from saealib.execution.driving import Optimizer
    from saealib.strategies import IndividualBasedStrategy

    algorithm = GA(
        CrossoverBLXAlpha(0.9, 0.4),
        MutationUniform(prob=0.1),
        SequentialSelection(),
        TruncationSelection(),
    )
    optimizer = Optimizer(
        _make_problem(),
        strategy=IndividualBasedStrategy(0.1, algorithm=algorithm),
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
    from saealib.execution.driving import Optimizer
    from saealib.strategies import IndividualBasedStrategy

    def run_once():
        algorithm = GA(
            CrossoverBLXAlpha(0.9, 0.4),
            MutationUniform(prob=0.1),
            SequentialSelection(),
            TruncationSelection(),
        )
        optimizer = Optimizer(
            _make_problem(),
            strategy=IndividualBasedStrategy(0.1, algorithm=algorithm),
            initializer=RandomInitializer(N_ARCHIVE, N_POP, seed=0),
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
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationUniform(prob_var=0.1),
        SequentialSelection(),
        TruncationSelection(),
    )


@pytest.mark.parametrize(
    "initializer",
    [
        RandomInitializer(2, 2, seed=0),
        LHSInitializer(2, 2, seed=0),
        SobolInitializer(2, 2, seed=0),
        GenomeInitializer(2, 2, seed=0),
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
        strategy=DirectStrategy(2, algorithm=_ga()),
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
        RandomInitializer(2, 2, seed=0),
        LHSInitializer(2, 2, seed=0),
        SobolInitializer(2, 2, seed=0),
        GenomeInitializer(2, 2, seed=0),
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
        strategy=DirectStrategy(2, algorithm=_ga()),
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
    from saealib.space.vector import VectorSpace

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
        strategy=DirectStrategy(2, algorithm=_ga()),
        initializer=GenomeInitializer(4, 4, seed=0),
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
        strategy=DirectStrategy(2, algorithm=_ga()),
        initializer=RandomInitializer(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Holder(DirectStrategy):
        def __init__(self, algorithm, held):
            super().__init__(2, algorithm=algorithm)
            self.template = held

    optimizer = Optimizer(
        bounded,
        strategy=Holder(_ga(), template),
        initializer=RandomInitializer(4, 4, seed=0),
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
        strategy=DirectStrategy(2, algorithm=_ga()),
        initializer=RandomInitializer(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Solver(DirectStrategy):
        def __init__(self, algorithm, held, inner):
            super().__init__(2, algorithm=algorithm)
            self.template = held
            self.inner_problem = inner
            self.inner_results: list[tuple[int, str | None]] = []

        def propose(self, population, archive, *, progress, limit, comparator=None):
            result = self.solve(self.template, key=0, problem=self.inner_problem)
            self.inner_results.append((result.fe, result.finish_reason))
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    optimizer = Optimizer(
        bounded,
        strategy=Solver(_ga(), template, inner_problem),
        initializer=RandomInitializer(4, 4, seed=0),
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
        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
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
        strategy=DirectStrategy(2, algorithm=_ga()),
        initializer=RandomInitializer(4, 4, seed=0),
        termination=max_gen(2),
    )

    class Solver(DirectStrategy):
        def __init__(self, algorithm, held):
            super().__init__(2, algorithm=algorithm)
            self.template = held
            self.inner_results: list[tuple[int, str | None]] = []

        def propose(self, population, archive, *, progress, limit, comparator=None):
            result = self.solve(self.template, key=0, population=population)
            self.inner_results.append((result.fe, result.finish_reason))
            return Proposal(
                candidates=population.empty_like(capacity=0),
                generations=1,
            )

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ) -> None:
            pass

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


def test_a_custom_initializer_that_does_not_sample_bounds_keeps_working(
    checked_runtime,
) -> None:
    class FixedRows(Initializer):
        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": np.array([[0.5, -0.5], [0.25, 0.75]])})
            return candidates

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=DirectStrategy(2, algorithm=_ga()),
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
        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
            batch = self.problem.space.sample(2, self.rng)
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": batch.array})
            return candidates

    optimizer = Optimizer(
        _unbounded_problem(),
        strategy=DirectStrategy(2, algorithm=_ga()),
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
    [GenomeInitializer, RandomInitializer, SobolInitializer, LHSInitializer],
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
