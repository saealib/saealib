"""Dotted access declarations validate, combine with library bases, and refresh."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    Population,
    standalone,
)
from saealib.component import Component
from saealib.exceptions import ConfigurationError
from saealib.mutation import Polynomial
from saealib.strategy import OptimizationStrategy


def test_dotted_access_declarations_reject_bad_names_at_class_definition() -> None:
    invalid_values = [
        "shared.x",
        ("plain",),
        ("shared.a.b",),
        ("elsewhere.x",),
        ("shared.hyphen-name",),
        ("shared.class",),
        ("progress.unknown",),
        ("archives.",),
        (1,),
        ("shared.x", "shared.x"),
    ]
    for attribute in ("reads", "writes"):
        for value in invalid_values:
            with pytest.raises(ConfigurationError) as raised:
                type(
                    "InvalidAccess",
                    (Component,),
                    {attribute: cast(Any, value)},
                )
            assert raised.value.code == "unknown_declared_value"
            assert attribute in str(raised.value)


def test_writes_make_their_shared_names_readable_and_restore_after_failure() -> None:
    class Writer(OptimizationStrategy):
        reads = ("progress.max_fe",)
        writes = ("shared.count",)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            ratio = self.progress.ratio
            self.shared["count"] = self.shared["count"] + 1
            self.seen = (self.shared["count"], ratio)
            raise RuntimeError("declared write failed")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = Writer()
    caller = {"count": 1}
    with (
        pytest.raises(RuntimeError, match="declared write failed"),
        standalone(
            strategy,
            problem=sphere_problem_bounded_by_five(),
            shared=caller,
            fe=5,
            max_fe=10,
        ),
    ):
        strategy.propose(None, None, limit=None)
    assert "seen" not in vars(strategy)
    assert caller["count"] == 1


def test_dynamic_access_declarations_are_recomputed_after_class_changes() -> None:
    class Dynamic(OptimizationStrategy):
        calls = 0

        def __init__(self) -> None:
            self.seen = -1

        @property
        def reads(self) -> tuple[str, ...]:
            type(self).calls += 1
            return ("progress.fe",)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.seen = self.progress.fe
            return cast(Any, object())

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    problem = sphere_problem_bounded_by_five()
    first = Dynamic()
    with standalone(first, problem=problem, fe=3):
        first.propose(Population, None, limit=None)
    assert first.seen == 3
    assert Dynamic.calls == 1

    second = Dynamic()
    with standalone(second, problem=problem, fe=4):
        second.propose(Population, None, limit=None)
    assert second.seen == 4
    del second

    setattr(Dynamic, "reads", property(lambda self: ("progress.gen",)))
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(first, problem=problem, fe=5),
    ):
        first.propose(Population, None, limit=None)
    assert raised.value.code == "undeclared_access"
    assert "progress.fe" in str(raised.value)

    setattr(Dynamic, "reads", ("progress.fe", "progress.gen"))
    with standalone(first, problem=problem, fe=6):
        first.propose(Population, None, limit=None)
    assert first.seen == 6

    delattr(Dynamic, "reads")
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(first, problem=problem, fe=7),
    ):
        first.propose(Population, None, limit=None)
    assert raised.value.code == "undeclared_access"


def test_builtin_bases_keep_their_declarations_when_a_subclass_repeats_theirs() -> None:
    class Derived(Polynomial):
        reads = ("progress.fe", "progress.step")
        writes = ("progress.step", "progress.gen")

    strategy = Derived(eta=20)
    seen: list[tuple[int, int]] = []

    class Recorder(Derived):
        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            seen.append((self.progress.step, self.progress.gen))
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    recorder = Recorder(eta=20)
    bounds = (np.full(2, -1.0), np.full(2, 1.0))
    with standalone(
        recorder,
        rng=np.random.default_rng(0),
        step=2,
        gen=4,
    ):
        recorder.mutate_batch(np.zeros((2, 2)), bounds)
    assert seen == [(2, 4)]
    assert strategy.reads == ("progress.fe", "progress.step")
