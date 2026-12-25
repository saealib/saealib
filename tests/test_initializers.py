"""Tests for RandomInitializer and SobolInitializer."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import saealib.initializers.initializer as initializer_module
from saealib import (
    GA,
    CrossoverBLXAlpha,
    LHSInitializer,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
    max_gen,
    registry,
)
from saealib.exceptions import ValidationError
from saealib.initializers import (
    GenomeInitializer,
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
