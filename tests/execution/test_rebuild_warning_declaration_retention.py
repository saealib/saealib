"""Warnings for rebuilt components retain shared state and declared archives."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    Optimizer,
    SetParameter,
    max_gen,
)
from saealib.algorithm import GA
from saealib.component import Component
from saealib.crossover import SBX
from saealib.initializer import LHS
from saealib.mutation import Polynomial
from saealib.parent_selection import Tournament
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


class DeclaredArchiveWriter(Component):
    writes = ("archives.declared_read",)


def _optimizer(mutation: Polynomial) -> Optimizer:
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                mutation,
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=LHS(4, 4),
        termination=max_gen(2),
        shared={"kept": 3},
    )
    optimizer.declared_archive_writer = DeclaredArchiveWriter()
    return optimizer


def test_rebuild_warning_retains_configured_shared_state_and_declared_archives(
    checked_runtime: Any,
) -> None:
    class DeclaredMutation(Polynomial):
        reads = ("shared.kept", "archives.declared_read")
        writes = ("shared.kept", "archives.elite", "archives.declared_write")

        def __init__(self, eta: float = 20, *, scale: float = 1.0) -> None:
            super().__init__(eta=eta)
            self.scale = scale
            self.weights = np.array([1.0, 2.0])

    optimizer = _optimizer(DeclaredMutation(scale=1.0))
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset") as caught:
            runtime.request(SetParameter("strategy.algorithm.mutation", "scale", 2.0))
        runtime.step()
    message = str(caught[0].message)
    assert "shared.kept" in message
    assert "archives.main" in message
    assert "archives.pareto" in message
    assert "archives.elite" in message
    assert "archives.declared_read" in message
    assert "archives.declared_write" in message
    assert "archives.undeclared" not in message
    assert "scale" in message
    assert "weights" not in message


def test_rebuild_warning_survives_a_read_declaration_property_error(
    checked_runtime: Any,
) -> None:
    class ChangingMutation(Polynomial):
        writes = ("shared.kept", "archives.declared_write")
        broken = False

        def __init__(self, eta: float = 20, *, scale: float = 1.0) -> None:
            super().__init__(eta=eta)
            self.scale = scale

        @property
        def reads(self) -> tuple[str, ...]:
            if type(self).broken:
                raise RuntimeError("declaration failed")
            return ("shared.kept",)

        def mutate_batch(
            self,
            candidates_batch: np.ndarray,
            mutate_range: Any,
            rng: Any = None,
        ) -> np.ndarray:
            if not type(self).broken:
                type(self).broken = True

                def broken_reads(self: Any) -> tuple[str, ...]:
                    del self
                    raise RuntimeError("declaration failed")

                type(self).reads = property(broken_reads)  # ty: ignore[invalid-assignment]
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    optimizer = _optimizer(ChangingMutation(scale=1.0))
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        assert ChangingMutation.broken is True
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset") as caught:
            runtime.request(SetParameter("strategy.algorithm.mutation", "scale", 2.0))
        setattr(ChangingMutation, "reads", ("shared.kept",))
        runtime.step()
    message = str(caught[0].message)
    assert "shared.kept" in message
    assert "archives.declared_write" in message
    assert "scale" in message
