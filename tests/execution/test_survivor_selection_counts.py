"""A bundled algorithm refuses a survivor selection with the wrong row count."""

from __future__ import annotations

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_builders import baseline_ga

from saealib import (
    DirectStrategy,
    LHSInitializer,
    Optimizer,
    TruncationSelection,
    max_gen,
)
from saealib.exceptions import ValidationError


class _WrongCount(TruncationSelection):
    def __init__(self, drop: int) -> None:
        super().__init__()
        self.drop = drop

    def select(  # ty: ignore[incompatible-method-override]
        self, pool, n_survivors, rng=None, *, comparator
    ):
        indices = super().select(pool, n_survivors, rng=rng, comparator=comparator)
        if self.drop > 0:
            return indices[: max(0, len(indices) - self.drop)]
        return np.append(indices, indices[-1])


@pytest.mark.parametrize("drop", [-1, 1], ids=["more", "fewer"])
def test_a_survivor_selection_must_return_the_asked_count(drop: int) -> None:
    problem = sphere_problem_bounded_by_five()
    algorithm = baseline_ga(problem)
    algorithm.survivor_selection = _WrongCount(drop)
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ValidationError) as raised,
        optimizer.create_runtime(seed=1) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert "_WrongCount" in message
    assert "4" in message
    assert ("3" if drop == 1 else "5") in message
