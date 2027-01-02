"""Differential-evolution binomial and exponential crossover operators."""

from __future__ import annotations

import numpy as np
import pytest

import saealib as sl
from saealib.crossover import Binomial, Exponential, NoCrossover
from saealib.exceptions import ConfigurationError, ValidationError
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


def test_binomial_subclass_public_rate_override_is_called_with_control() -> None:
    called: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class CustomBinomial(Binomial):
        def __init__(self) -> None:
            super().__init__()

        def crossover_batch_with_rate(
            self, parents_batch, rates, bounds=None, rng=None
        ):
            called.append((np.asarray(parents_batch).shape, np.asarray(rates).shape))
            return super().crossover_batch_with_rate(
                parents_batch, rates, bounds, rng=rng
            )

    algorithm = sl.algorithm.DE(
        sl.algorithm.de.RandomBase(),
        1,
        CustomBinomial(),
        control=sl.algorithm.de.JDEControl(),
    )
    optimizer = sl.Optimizer(
        sl.benchmarks.sphere(n_var=4),
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(6, 6),
        termination=sl.max_gen(2),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.step()
        runtime.step()
    assert called == [((6, 2, 4), (6,))]


@pytest.mark.parametrize("base", [Binomial, Exponential, NoCrossover])
def test_builtin_crossover_subclass_overriding_batch_only_is_refused_with_control(
    base,
) -> None:
    class BatchOnly(base):
        def __init__(self) -> None:
            super().__init__()

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            return super().crossover_batch(parents_batch, bounds, rng=rng)

    with pytest.raises(ConfigurationError, match="crossover_batch_with_rate"):
        sl.algorithm.DE(
            sl.algorithm.de.RandomBase(),
            1,
            BatchOnly(),
            control=sl.algorithm.de.JDEControl(),
        )
    with pytest.raises(ConfigurationError, match="crossover_batch_with_rate"):
        sl.algorithm.de.Variant(
            sl.algorithm.de.RandomBase(),
            1,
            BatchOnly(),
            control=sl.algorithm.de.JDEControl(),
        )
    accepted = sl.algorithm.DE(sl.algorithm.de.RandomBase(), 1, BatchOnly(), F=0.5)
    assert isinstance(accepted.crossover, BatchOnly)


def test_exponential_rate_update_takes_effect() -> None:
    crossover = Exponential(rate=0.0)
    parents = _parents(4, 5)
    before = crossover.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(before.sum(axis=1), 1.0)
    crossover.set_params(rate=1.0)
    after = crossover.crossover_batch(parents, rng=np.random.default_rng(3))[:, 0]
    np.testing.assert_array_equal(after, 1.0)

    runtime_crossover = Exponential(rate=0.0)
    algorithm = sl.algorithm.DE(
        sl.algorithm.de.RandomBase(), 1, runtime_crossover, F=0.5
    )
    optimizer = sl.Optimizer(
        sl.benchmarks.sphere(n_var=4),
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(4, 4),
        termination=sl.max_gen(2),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.step()
        runtime.request(sl.SetParameter("strategy.algorithm.crossover", "rate", 0.25))
        runtime.step()
        assert runtime.optimizer.strategy.algorithm.crossover.rate == pytest.approx(
            0.25
        )


def test_binomial_override_uses_per_pair_rates_with_and_without_control() -> None:
    shapes: list[tuple[int, ...]] = []

    class PerPairBinomial(Binomial):
        def crossover_batch_with_rate(
            self, parents_batch, rates, bounds=None, rng=None
        ):
            shapes.append(np.asarray(rates).shape)
            assert rng is not None
            mask = (
                rng.random((len(parents_batch), parents_batch.shape[2]))
                < rates[:, None]
            )
            return np.where(mask, parents_batch[:, 1], parents_batch[:, 0])[:, None, :]

    for control in (sl.algorithm.de.JDEControl(), None):
        shapes.clear()
        algorithm = sl.algorithm.DE(
            sl.algorithm.de.RandomBase(), 1, PerPairBinomial(), control=control
        )
        sl.minimize(
            sl.benchmarks.sphere(n_var=4),
            strategy=sl.strategy.Direct(algorithm=algorithm),
            max_fe=60,
            pop_size=12,
            seed=0,
        )
        assert shapes == [(12,)] * len(shapes)


@pytest.mark.parametrize("base", [Binomial, Exponential, NoCrossover])
def test_builtin_crossovers_accept_rates_keyword(base) -> None:
    operator = base()
    parents = _parents(2, 4)
    child = operator.crossover_batch_with_rate(
        parents, rates=np.array([0.2, 0.8]), rng=np.random.default_rng(0)
    )
    assert child.shape == (2, 1, 4)


@pytest.mark.parametrize("operator", [Binomial(), Exponential()])
def test_de_crossover_scalar_rate_and_zero_dim(operator) -> None:
    parents = _parents(3, 4)
    scalar = operator.crossover_batch_with_rate(
        parents, rates=0.25, rng=np.random.default_rng(20)
    )
    vector = operator.crossover_batch_with_rate(
        parents, rates=np.full(3, 0.25), rng=np.random.default_rng(20)
    )
    np.testing.assert_array_equal(scalar, vector)
    empty_dim = operator.crossover_batch_with_rate(
        np.empty((3, 2, 0)), rates=0.25, rng=np.random.default_rng(20)
    )
    assert empty_dim.shape == (3, 1, 0)


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [
        (lambda: Binomial(rate=1.1), ValidationError, "rate"),
        (lambda: Exponential(rate=-0.1), ValidationError, "rate"),
    ],
)
def test_de_crossover_refusals_report_rate(factory, error, field) -> None:
    with pytest.raises(error, match=field):
        factory()
