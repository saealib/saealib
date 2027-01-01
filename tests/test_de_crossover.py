"""Differential-evolution binomial and exponential crossover operators."""

from __future__ import annotations

import numpy as np
import pytest

import saealib as sl
from saealib.crossover import Binomial, Exponential
from saealib.exceptions import ValidationError
from saealib.registry import build, to_spec


def _parents(count: int = 2, dim: int = 6) -> np.ndarray:
    target = np.zeros((count, 2, dim), dtype=float)
    target[:, 1, :] = 1.0
    return target


def test_de_crossovers_have_one_child_and_two_parents() -> None:
    for operator in (Binomial(), Exponential()):
        assert operator.n_parents == 2
        assert operator.n_children == 1
        assert operator.rate is None


def test_binomial_batch_shape_and_single_match() -> None:
    operator = Binomial(rate=0.7)
    parents = np.random.default_rng(0).normal(size=(5, 2, 6))
    batch = operator.crossover_batch(parents, rng=np.random.default_rng(4))
    assert batch.shape == (5, 1, 6)
    single = operator.crossover(parents[2], rng=np.random.default_rng(4))
    assert single.shape == (1, 6)
    np.testing.assert_array_equal(
        operator.crossover_batch(parents[2:3], rng=np.random.default_rng(7))[0],
        operator.crossover(parents[2], rng=np.random.default_rng(7)),
    )


def test_exponential_batch_shape_and_single_match() -> None:
    operator = Exponential(rate=0.6)
    parents = np.random.default_rng(1).normal(size=(5, 2, 6))
    batch = operator.crossover_batch(parents, rng=np.random.default_rng(5))
    assert batch.shape == (5, 1, 6)
    single = operator.crossover(parents[3], rng=np.random.default_rng(6))
    assert single.shape == (1, 6)
    np.testing.assert_array_equal(
        operator.crossover_batch(parents[3:4], rng=np.random.default_rng(9))[0],
        operator.crossover(parents[3], rng=np.random.default_rng(9)),
    )


def test_binomial_forces_one_donor_coordinate_at_zero_rate() -> None:
    operator = Binomial(rate=0.0)
    parents = _parents(4, 5)
    child = operator.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(child.sum(axis=1), 1.0)
    assert set(np.unique(child)) <= {0.0, 1.0}


class _BoundaryRNG:
    def __init__(self, forced: int = 0, value: float = 0.5) -> None:
        self.forced = forced
        self.value = value

    def integers(self, low, high=None, size=None):
        del low, high
        if size is None:
            return np.int64(self.forced)
        return np.full(size, self.forced, dtype=np.int64)

    def random(self, size=None):
        shape = (
            () if size is None else ((size,) if isinstance(size, int) else tuple(size))
        )
        return np.full(shape, self.value, dtype=float)


def test_binomial_copies_donor_coordinate_when_draw_equals_rate() -> None:
    operator = Binomial(rate=0.5)
    parents = _parents(2, 4)
    child = operator.crossover_batch(parents, rng=_BoundaryRNG(forced=0, value=0.5))
    np.testing.assert_array_equal(child[:, 0], np.ones((2, 4)))


def test_binomial_copies_all_coordinates_at_full_rate() -> None:
    operator = Binomial(rate=1.0)
    parents = _parents(3, 5)
    child = operator.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(child, 1.0)


def test_exponential_rate_zero_copies_only_the_start_coordinate() -> None:
    operator = Exponential(rate=0.0)
    parents = _parents(4, 5)
    child = operator.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(child.sum(axis=1), 1.0)


def test_exponential_rate_one_copies_the_donor() -> None:
    operator = Exponential(rate=1.0)
    parents = _parents(3, 5)
    child = operator.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(child, 1.0)


def test_exponential_copies_a_contiguous_cyclic_block_from_random_start() -> None:
    operator = Exponential(rate=1.0)
    parents = np.zeros((1, 2, 4), dtype=float)
    parents[0, 1] = np.array([1.0, 10.0, 100.0, 1000.0])
    child = operator.crossover(parents[0], rng=np.random.default_rng(2))
    assert np.array_equal(child, np.array([[1.0, 10.0, 100.0, 1000.0]]))


def test_binomial_default_rate_is_nine_tenths() -> None:
    parents = _parents(40, 200)
    child = Binomial().crossover_batch(parents, rng=np.random.default_rng(11))[:, 0]
    fraction = child.mean()
    assert 0.8 < fraction < 0.96


def test_crossover_rates_validate_probability() -> None:
    for bad in (-0.1, 1.1, float("nan"), True, "0.5"):
        with pytest.raises(ValidationError):
            Binomial(rate=bad)
        with pytest.raises(ValidationError):
            Exponential(rate=bad)


def test_crossovers_validate_batch_shape() -> None:
    with pytest.raises(ValidationError):
        Binomial().crossover_batch(np.zeros((2, 3, 4)))
    with pytest.raises(ValidationError):
        Exponential().crossover_batch(np.zeros((2, 4)))


def test_crossovers_serialize_and_rebuild() -> None:
    for operator in (Binomial(rate=0.7), Exponential(rate=0.3)):
        spec = to_spec(operator)
        assert spec["type"] == f"crossover.{type(operator).__name__}"
        rebuilt = build(spec)
        assert type(rebuilt) is type(operator)
        assert rebuilt.rate == pytest.approx(operator.rate)
        assert rebuilt.n_children == 1


def test_binomial_works_with_ga_for_one_child_per_pair() -> None:
    problem = sl.Problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    ga = sl.algorithm.GA(
        Binomial(rate=0.9),
        sl.mutation.Uniform(prob_var=0.5),
        sl.parent_selection.Sequential(),
        sl.survivor_selection.Truncation(),
    )
    optimizer = sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=ga),
        initializer=sl.initializer.LHS(4, 4),
        termination=sl.max_gen(2),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
