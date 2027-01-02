"""Random-stream draws stay with their position and retried steps."""

from __future__ import annotations

import numpy as np
from _support.sticky import StickyDict, StickyList
from hypothesis import given
from hypothesis import strategies as st

from saealib import (
    Optimizer,
    Problem,
    max_steps,
)
from saealib.component import Component
from saealib.evaluator import EvaluationResult, Evaluator
from saealib.execution.step_status import StepStatus
from saealib.initializer import LHS
from saealib.strategy import OptimizationStrategy, Proposal

_PROBLEM = Problem(
    func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)


class _FastEvaluator(Evaluator):
    def evaluate_batch(self, x, problem):
        del problem
        values = np.asarray(x.array if hasattr(x, "array") else x, dtype=float)
        n = len(values)
        f = np.sum(values, axis=1).reshape(n, 1) if n else np.empty((0, 1))
        return EvaluationResult(f=f, g=np.empty((n, 0), dtype=np.float64))


class _Draw(Component):
    def __init__(self, count=2, seed=None):
        self.count, self.seed = count, seed
        self.draws = StickyList()

    def draw(self):
        values = tuple(float(v) for v in self.rng.random(self.count))
        self.draws.extend(values)
        return values


class _StreamStrategy(OptimizationStrategy):
    def __init__(
        self,
        count,
        *,
        extra=False,
        replace_left=False,
        replacement_seed=None,
        fail_step=-1,
        fail_phase="propose",
    ):
        self.left = (
            _Draw(count, seed=replacement_seed) if replace_left else _Draw(count)
        )
        self.right = _Draw(count)
        self.extra = _Draw(count) if extra else None
        self.fail_step, self.fail_phase = fail_step, fail_phase
        self.fail_state = StickyDict({"done": False})
        self.trace = StickyList()

    def propose(self, population, archive, *, limit, comparator=None):
        left, right = self.left.draw(), self.right.draw()
        if self.extra is not None:
            self.extra.draw()
        self.trace.append((self.progress.step, left, right))
        if (
            self.fail_phase == "propose"
            and self.progress.step == self.fail_step
            and not self.fail_state["done"]
        ):
            self.fail_state["done"] = True
            raise RuntimeError("propose failed once")
        return Proposal(candidates=population.extract([0]), generations=1)

    def apply_results(self, results, population, archive, *, comparator=None):
        del results, archive, comparator
        if (
            self.fail_phase == "apply_results"
            and self.progress.step == self.fail_step
            and not self.fail_state["done"]
        ):
            self.fail_state["done"] = True
            raise RuntimeError("apply_results failed once")
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def _run(seed, steps, count, **options):
    optimizer = Optimizer(
        _PROBLEM,
        strategy=_StreamStrategy(count, **options),
        initializer=LHS(2, 1),
        termination=max_steps(steps),
    )
    runtime = optimizer.create_runtime(seed=seed, evaluator=_FastEvaluator())
    errors = 0
    try:
        for _ in range(steps * 8 + 10):
            try:
                status = runtime.step()
            except RuntimeError:
                errors += 1
                continue
            if status is StepStatus.FINISHED:
                break
        else:
            raise AssertionError("the run did not finish")
        used = runtime.optimizer.strategy
        return {
            "errors": errors,
            "trace": list(used.trace),
            "left": list(used.left.draws),
            "right": list(used.right.draws),
            "extra": None if used.extra is None else list(used.extra.draws),
        }
    finally:
        runtime.close()


@given(
    seed=st.integers(0, 10_000),
    steps=st.integers(2, 4),
    count=st.integers(1, 3),
    replacement_seed=st.one_of(st.none(), st.integers(0, 100)),
)
def test_other_position_draws_survive_adding_a_component_and_a_seeded_replacement(
    seed, steps, count, replacement_seed
):
    baseline = _run(seed, steps, count)
    assert baseline["errors"] == 0
    added = _run(seed, steps, count, extra=True)
    assert added["errors"] == 0
    assert added["left"] == baseline["left"]
    assert added["right"] == baseline["right"]
    assert added["trace"] == baseline["trace"]
    assert added["extra"] is not None
    assert len(added["extra"]) == steps * count
    replaced = _run(
        seed, steps, count, replace_left=True, replacement_seed=replacement_seed
    )
    assert replaced["errors"] == 0
    assert replaced["right"] == baseline["right"]
    assert [entry[2] for entry in replaced["trace"]] == [
        entry[2] for entry in baseline["trace"]
    ]
    assert replaced["extra"] is None
    if replacement_seed is None:
        assert replaced["left"] == baseline["left"]


@given(
    seed=st.integers(0, 10_000),
    steps=st.integers(2, 4),
    count=st.integers(1, 2),
    fail_code=st.integers(0, 3),
    fail_phase=st.sampled_from(("propose", "apply_results")),
)
def test_a_retried_step_draws_the_same_numbers(
    seed, steps, count, fail_code, fail_phase
):
    fail_step = 1 + fail_code % steps
    reference = _run(seed, steps, count)
    assert reference["errors"] == 0
    retried = _run(seed, steps, count, fail_step=fail_step, fail_phase=fail_phase)
    assert retried["errors"] == 1
    assert len(retried["trace"]) == len(reference["trace"]) + 1
    traces = retried["trace"]
    failed = next(i for i, entry in enumerate(traces) if entry[0] == fail_step)
    assert traces[failed] == traces[failed + 1]
    assert traces[:failed] + traces[failed + 1 :] == reference["trace"]
    start, stop = failed * count, (failed + 1) * count
    for name in ("left", "right"):
        assert retried[name][:start] + retried[name][stop:] == reference[name]
