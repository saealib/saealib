"""Value checks over an independent recording of the true objective."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from _support.values_flows import (
    check_front,
    check_history,
    check_lost_rows,
    check_result,
)
from _support.values_recording import NON_TRUE_CODES, TRUE_CODE
from _support.values_recording import recorded_problem as recorded_problem
from saealib.population._population import UNKNOWN_SOURCE_CODE as UNKNOWN_CODE
from saealib.problem import EqualityConstraint, InequalityConstraint


@dataclass(frozen=True)
class ValuePolicy:
    """Declared restrictions: noise and nondeterminism."""

    noise: bool = False
    nondeterministic: bool = False


@dataclass
class Verification:
    """Restrictions and inapplicable checks reported by a verification pass."""

    restricted: list[str] = field(default_factory=list)
    not_applicable: list[str] = field(default_factory=list)

    def restrict(self, reason):
        if reason not in self.restricted:
            self.restricted.append(reason)

    def skip(self, reason):
        if reason not in self.not_applicable:
            self.not_applicable.append(reason)


class _Checker:
    def __init__(self, recorder, policy, aggregate, verification):
        self.recorder, self.policy = recorder, policy
        self.aggregate = aggregate
        self.v = Verification() if verification is None else verification
        self.problem = recorder.problem

    def fail(self, label, row_id, column, stored, true):
        text = f"{label} row id={int(row_id)} column {column}"
        raise AssertionError(f"{text}: stored {stored!r}, true {true!r}")

    def violations(self, g):
        cs = self.problem.constraints
        values = np.atleast_2d(np.asarray(g, float))
        out = np.zeros((len(values), len(cs)))
        for col, c in enumerate(cs):
            if type(c) is InequalityConstraint:
                out[:, col] = np.maximum(0, values[:, col] - float(c.threshold))
            elif type(c) is EqualityConstraint:
                out[:, col] = np.maximum(0, abs(values[:, col]) - float(c.tolerance))
            else:
                name = type(c).__name__
                self.v.restrict(f"user-defined {name} uses violation_from_value")
                out[:, col] = [
                    float(c.violation_from_value(float(v))) for v in values[:, col]
                ]
        return out

    def cv(self, g, x):
        vs = self.violations(g)
        if self.aggregate is None:
            return vs.sum(axis=1)
        return np.asarray(self.aggregate(vs, np.atleast_2d(x), np.atleast_2d(g)), float)

    def feasible(self, g):
        if not self.problem.constraints:
            return np.ones(len(np.atleast_2d(g)), bool)
        return np.all(self.violations(g) == 0, axis=1)

    def inside(self, xs):
        lb, ub = (getattr(self.problem, name, None) for name in ("lb", "ub"))
        if lb is None or ub is None:
            return np.ones(len(xs), bool)
        return np.array([all(lb <= x) and all(x <= ub) for x in xs], bool)

    def check_bounds_column(self, label, collection):
        ids, xs, *_ = self.arrays(collection)
        stored = np.asarray(collection.get_array("in_bounds")).tolist()
        for row, true in enumerate(self.inside(xs).tolist()):
            if stored[row] is not true:
                self.fail(label, ids[row], "in_bounds", stored[row], true)

    def check_initial_population(self, observation):
        if observation.step or not len(observation.population):
            return
        ids, xs, *_ = self.arrays(observation.population)
        for row in np.flatnonzero(~self.inside(xs)):
            self.fail("initial population", ids[row], "x", xs[row], "inside the bounds")

    def arrays(self, collection):
        size, get = len(collection), collection.get_array
        ids, xs = np.asarray(get("id")), np.asarray(get("x"), float)
        fs, cvs = np.asarray(get("f"), float), np.asarray(get("cv"), float)
        gs = (
            np.asarray(get("g"), float)
            if "g" in collection.schema
            else np.zeros((size, len(self.problem.constraints)))
        )
        src = (
            np.asarray(get("objective_source"))
            if "objective_source" in collection.schema
            else np.full(size, TRUE_CODE)
        )
        return ids, xs, fs, gs, cvs, src

    def check_row(self, label, row_id, x, f, g, cv):
        fail, cs = self.fail, self.problem.constraints
        f, g, rec, policy = (
            np.asarray(f, float),
            np.asarray(g, float),
            self.recorder,
            self.policy,
        )
        if policy.nondeterministic or policy.noise:
            if policy.nondeterministic:
                self.v.restrict("nondeterministic: true rows matched recorded outcomes")
                outs = rec.outcomes_at(x)
                if not any(
                    np.array_equal(of, f) and np.array_equal(og, g) for of, og in outs
                ):
                    true = [(of.tolist(), og.tolist()) for of, og in outs]
                    fail(label, row_id, "f and g", (f.tolist(), g.tolist()), true)
            else:
                self.v.restrict("noise: stored f and g not compared with fresh values")
                if not rec.outcomes_at(x):
                    fail(label, row_id, "x", x.tolist(), "recorded call")
            expected = float(self.cv(g, x)[0])
            if expected != float(cv):
                fail(label, row_id, "cv", float(cv), expected)
            return
        fresh_f = rec.fresh_f(x)
        if not np.array_equal(f, fresh_f):
            fail(label, row_id, "f", f.tolist(), fresh_f.tolist())
        fresh_g = rec.fresh_g(x) if cs else np.empty(0)
        expected = float(self.cv(fresh_g, x)[0])
        if expected != float(cv):
            fail(label, row_id, "cv", float(cv), expected)
        if cs and not np.array_equal(g, fresh_g):
            fail(label, row_id, "g", g.tolist(), fresh_g.tolist())

    def check_collection(self, label, collection, *, require_true=False):
        if not len(collection):
            return
        ids, xs, fs, gs, cvs, src = self.arrays(collection)
        for row in range(len(collection)):
            code = int(src[row])
            if code != TRUE_CODE:
                if (
                    code == UNKNOWN_CODE
                    and not require_true
                    and np.isnan(fs[row]).all()
                ):
                    if cvs[row] != np.inf or not np.isnan(gs[row]).all():
                        self.fail(label, ids[row], "cv", cvs[row], "inf without value")
                    continue
                if require_true or code not in NON_TRUE_CODES:
                    true = TRUE_CODE if require_true else sorted(NON_TRUE_CODES)
                    self.fail(label, ids[row], "objective_source", code, true)
                continue
            self.check_row(label, ids[row], xs[row], fs[row], gs[row], cvs[row])

    def best_row(self, observation):
        archive, none = observation.archive, (float("nan"), None, (float("inf"),) * 2)
        if not len(archive):
            return none
        ids, xs, fs, gs, cvs, src = self.arrays(archive)
        rows = np.flatnonzero((src == TRUE_CODE) & self.inside(xs))
        if not len(rows):
            return none
        feasible = self.feasible(gs[rows])
        direction = float(np.asarray(self.problem.direction, float)[0])
        scores = fs[rows, 0] * direction
        if feasible.any():
            candidates, tier = np.flatnonzero(feasible), 0.0
            local = int(candidates[int(np.argmax(scores[candidates]))])
            key = (tier, -float(scores[local]))
        else:
            tier = float(np.min(cvs[rows]))
            first = np.flatnonzero(cvs[rows] == tier)
            local = int(first[0])
            key = (tier, 0.0)
        return (
            float(fs[rows[local], 0]),
            int(ids[rows[local]]),
            key,
        )

    def archive_id_for(self, observation, x, f):
        if observation is None:
            return None
        for coll in (observation.population, observation.archive):
            if not len(coll):
                continue
            ids, xs, fs, _, _, _ = self.arrays(coll)
            for i in range(len(coll)):
                if np.array_equal(xs[i], x) and np.array_equal(fs[i], f):
                    return int(ids[i])
        return None

    def check_received(self, observation):
        with self.recorder._lock:
            calls = list(self.recorder.objective_calls)
        for index, call in enumerate(calls):
            x = np.asarray(call.x, float)
            repaired = np.asarray(self.problem.repair(np.array(x, copy=True)), float)
            if np.array_equal(x, repaired):
                continue
            row_id = self.archive_id_for(observation, x, call.value)
            if row_id is not None:
                self.fail("objective call", row_id, "x", x.tolist(), repaired.tolist())
            raise AssertionError(
                f"objective call row id=call-{index} column x: "
                f"stored {x.tolist()!r}, true {repaired.tolist()!r}"
            )


def check_publication(
    observation, recorder, *, policy=ValuePolicy(), aggregate=None, verification=None
):
    """Check inputs, archive rows and true population rows at each publication."""
    checker = _Checker(recorder, policy, aggregate, verification)
    checker.check_received(observation)
    checker.check_collection("archive", observation.archive, require_true=True)
    checker.check_bounds_column("archive", observation.archive)
    checker.check_collection("population", observation.population)
    checker.check_initial_population(observation)
    return checker.v


def verify_run(
    runtime,
    recorder,
    *,
    policy=ValuePolicy(),
    aggregate=None,
    snapshots=(),
    pending_requests=0,
    verification=None,
):
    """Check lost rows, result(), history and Pareto archives at the end of a run."""
    checker = _Checker(recorder, policy, aggregate, verification)
    obs = runtime.optimizer.observation
    if not snapshots:
        check_publication(
            obs, recorder, policy=policy, aggregate=aggregate, verification=checker.v
        )
    check_lost_rows(checker, obs, pending_requests)
    result = runtime.result()
    check_result(checker, result, obs)
    check_history(checker, result, runtime.histories, snapshots)
    for observation in [item.observation for item in snapshots] or [obs]:
        check_front(checker, observation)
    return checker.v
