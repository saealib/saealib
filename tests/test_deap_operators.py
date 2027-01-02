"""Tests for the optional DEAP operator adapters."""

from __future__ import annotations

import builtins
import random
from importlib import import_module
from typing import Any

import numpy as np
import pytest

import saealib.crossover as _sl_crossover
import saealib.mutation as _sl_mutation

deap = pytest.importorskip("deap")
base = import_module("deap.base")
tools = import_module("deap.tools")

from saealib import minimize  # noqa: E402
from saealib._rng import seeded_global_random  # noqa: E402
from saealib.algorithm import GA  # noqa: E402
from saealib.parent_selection import Tournament  # noqa: E402
from saealib.survivor_selection import Truncation  # noqa: E402


def _operators(dim: int, calls: dict[str, int] | None = None):
    lower = [-1.0] * dim
    upper = [1.0] * dim
    toolbox = base.Toolbox()
    toolbox.register(
        "mate",
        tools.cxSimulatedBinaryBounded,
        eta=10.0,
        low=lower,
        up=upper,
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        eta=15.0,
        low=lower,
        up=upper,
        indpb=1.0 / dim,
    )
    if calls is None:
        return _sl_crossover.Deap(getattr(toolbox, "mate")), _sl_mutation.Deap(
            getattr(toolbox, "mutate")
        )

    def mate(ind1, ind2):
        calls["mate"] += 1
        return getattr(toolbox, "mate")(ind1, ind2)

    def mutate(individual):
        calls["mutate"] += 1
        return getattr(toolbox, "mutate")(individual)

    return _sl_crossover.Deap(mate), _sl_mutation.Deap(mutate)


def test_adapters_run_and_preserve_bounds():
    crossover, mutation = _operators(5)
    parents = np.random.default_rng(1).uniform(-1, 1, size=(4, 2, 5))
    bounds = (np.full(5, -1.0), np.full(5, 1.0))
    children = crossover.crossover_batch(parents, bounds, np.random.default_rng(2))
    mutants = mutation.mutate_batch(parents[:, 0], bounds, np.random.default_rng(3))
    assert children.shape == parents.shape
    assert mutants.shape == parents[:, 0].shape
    assert np.all((children >= -1) & (children <= 1))
    assert np.all((mutants >= -1) & (mutants <= 1))


def test_same_seed_reproduces_and_different_seed_changes_result():
    crossover, mutation = _operators(6)
    parents = np.random.default_rng(4).uniform(-1, 1, size=(3, 2, 6))
    candidates = parents[:, 0]
    bounds = (np.full(6, -1.0), np.full(6, 1.0))

    first = crossover.crossover_batch(parents, bounds, np.random.default_rng(8))
    second = crossover.crossover_batch(parents, bounds, np.random.default_rng(8))
    third = crossover.crossover_batch(parents, bounds, np.random.default_rng(9))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)

    first = mutation.mutate_batch(candidates, bounds, np.random.default_rng(8))
    second = mutation.mutate_batch(candidates, bounds, np.random.default_rng(8))
    third = mutation.mutate_batch(candidates, bounds, np.random.default_rng(9))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)


def test_global_random_state_restored_on_success_and_exception():
    random.seed(123)
    before = random.getstate()
    with seeded_global_random(np.random.default_rng(1)):
        assert random.getstate() != before
    assert random.getstate() == before

    with pytest.raises(RuntimeError), seeded_global_random(np.random.default_rng(2)):
        raise RuntimeError("boom")
    assert random.getstate() == before


def test_adapters_restore_global_random_state_when_operator_raises():
    def fail_crossover(ind1, ind2):
        raise RuntimeError("crossover failure")

    def fail_mutation(individual):
        raise RuntimeError("mutation failure")

    parents = np.zeros((1, 2, 3))
    random.seed(456)
    before = random.getstate()
    with pytest.raises(RuntimeError, match="crossover failure"):
        _sl_crossover.Deap(fail_crossover).crossover_batch(
            parents, rng=np.random.default_rng(1)
        )
    assert random.getstate() == before

    random.seed(789)
    before = random.getstate()
    with pytest.raises(RuntimeError, match="mutation failure"):
        _sl_mutation.Deap(fail_mutation).mutate_batch(
            parents[:, 0],
            (np.full(3, -1.0), np.full(3, 1.0)),
            rng=np.random.default_rng(2),
        )
    assert random.getstate() == before


def test_missing_deap_has_install_command(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "deap" or name.startswith("deap."):
            raise ImportError("blocked")
        del args, kwargs
        return real_import(name)

    monkeypatch.setattr(builtins, "__import__", blocked)
    for factory in (
        lambda: _sl_crossover.Deap(lambda ind1, ind2: (ind1, ind2)),
        lambda: _sl_mutation.Deap(lambda individual: (individual,)),
    ):
        with pytest.raises(ImportError, match=r"pip install.*saealib\[deap\]"):
            factory()


def test_ga_uses_deap_adapters():
    calls = {"mate": 0, "mutate": 0}
    crossover, mutation = _operators(4, calls)
    result = minimize(
        lambda x: np.sum(x**2),
        dim=4,
        lb=[-1.0] * 4,
        ub=[1.0] * 4,
        algorithm=GA(
            crossover=crossover,
            mutation=mutation,
            parent_selection=Tournament(2),
            survivor_selection=Truncation(),
        ),
        surrogate="rbf",
        max_fe=80,
        pop_size=8,
        seed=11,
        verbose=False,
    )
    assert result.fe > 0
    assert result.f is not None and np.isfinite(result.f).all()
    assert calls["mate"] > 0
    assert calls["mutate"] > 0


def test_deap_crossover_clips_parents_and_returns_operator_children() -> None:
    seen: list[tuple[list[float], list[float]]] = []

    def shift(ind1, ind2):
        seen.append((list(ind1), list(ind2)))
        return (
            [value + 10.0 for value in ind1],
            [value + 10.0 for value in ind2],
        )

    parents = np.array([[[2.0, -2.0], [-3.0, 4.0]]])
    bounds = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    children = _sl_crossover.Deap(shift).crossover_batch(
        parents, bounds, rng=np.random.default_rng(0)
    )
    assert seen == [([1.0, -1.0], [-1.0, 1.0])]
    np.testing.assert_array_equal(children, [[[11.0, 9.0], [9.0, 11.0]]])


def test_deap_mutation_clips_gated_inputs_and_returns_operator_children() -> None:
    seen: list[list[float]] = []

    def shift(individual):
        seen.append(list(individual))
        return ([value + 5.0 for value in individual],)

    values = np.array([[5.0, -5.0], [8.0, -8.0]])
    bounds = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    gate = np.random.default_rng(11).random(2) < 0.3
    assert gate.any() and not gate.all()
    result = _sl_mutation.Deap(shift, prob=0.3).mutate_batch(
        values, bounds, rng=np.random.default_rng(11)
    )
    np.testing.assert_array_equal(result[~gate], values[~gate])
    assert len(seen) == int(gate.sum())
    assert all(-1.0 <= value <= 1.0 for individual in seen for value in individual)
    expected = np.clip(values[gate], -1.0, 1.0) + 5.0
    np.testing.assert_array_equal(result[gate], expected)


def test_deap_adapters_handle_out_of_bounds_and_fractional_eta() -> None:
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
    crossover = _sl_crossover.Deap(getattr(toolbox, "mate"))
    mutation = _sl_mutation.Deap(getattr(toolbox, "mutate"))
    bounds = (np.full(4, -5.0), np.full(4, 5.0))
    parents = np.random.default_rng(0).uniform(-8.0, 8.0, size=(32, 2, 4))
    try:
        with np.errstate(all="ignore"):
            children = crossover.crossover_batch(
                parents, bounds, rng=np.random.default_rng(2)
            )
            mutants = mutation.mutate_batch(
                parents[:, 0], bounds, rng=np.random.default_rng(3)
            )
    except (TypeError, ValueError, ArithmeticError) as error:
        raise AssertionError(
            f"adapter failed for out-of-bounds fractional eta: {error}"
        ) from error
    assert np.isfinite(children).all()
    assert np.all(children >= -5.0) and np.all(children <= 5.0)
    assert np.isfinite(mutants).all()
    assert np.all(mutants >= -5.0) and np.all(mutants <= 5.0)
