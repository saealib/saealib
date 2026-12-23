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
from _support.values_recording import NON_TRUE_CODES, TRUE_CODE, Published
from _support.values_recording import recorded_problem as recorded_problem
from saealib.problem import EqualityConstraint, InequalityConstraint


@dataclass(frozen=True)
class ValuePolicy:
    """Declared restrictions: noise, fidelities, nondeterminism, repeated."""

    noise: bool = False
    fidelities: bool = False
    nondeterministic: bool = False
    repeated: bool = False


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
                outs = rec.values_at(x)
                if not any(np.array_equal(o, f) for o in outs):
                    fail(label, row_id, "f", f.tolist(), [o.tolist() for o in outs])
                for col in range(len(cs)):
                    vals = rec.values_at(x, column=col)
                    if not any(float(v) == float(g[col]) for v in vals):
                        fail(label, row_id, f"g[{col}]", float(g[col]), vals)
            else:
                self.v.restrict("noise: stored f and g not compared with fresh values")
                if not rec.values_at(x):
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
                if require_true or code not in NON_TRUE_CODES:
                    true = TRUE_CODE if require_true else sorted(NON_TRUE_CODES)
                    self.fail(label, ids[row], "objective_source", code, true)
                continue
            self.check_row(label, ids[row], xs[row], fs[row], gs[row], cvs[row])

    def best_row(self, observation):
        archive, none = observation.archive, (float("nan"), None, (float("inf"),) * 2)
        if not len(archive):
            return none
        ids, _, fs, gs, cvs, src = self.arrays(archive)
        rows = np.flatnonzero(src == TRUE_CODE)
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
    checker.check_collection("population", observation.population)
    return checker.v


def _published_call_count(checker, observation, limit):
    """Return the prefix of calls whose successful rows the publication holds."""
    if checker.policy.noise or checker.policy.fidelities:
        return limit
    archive = observation.archive
    if not len(archive):
        return 0
    _, xs, fs, _, _, src = checker.arrays(archive)
    true_rows = np.flatnonzero(src == TRUE_CODE)
    if not len(true_rows):
        return 0
    space = getattr(checker.problem, "space", None)
    atol, rtol = float(getattr(space, "atol", 0.0)), float(getattr(space, "rtol", 0.0))
    with checker.recorder._lock:
        calls = list(checker.recorder.objective_calls[:limit])
    for index in range(len(calls), 0, -1):
        pending = calls[index - 1]
        if pending.failed or pending.value is None:
            continue
        x = np.asarray(pending.x, float)
        f = np.asarray(pending.value, float)
        matches = any(
            np.array_equal(fs[row], f) and np.allclose(xs[row], x, rtol=rtol, atol=atol)
            for row in true_rows
        )
        if matches:
            return index
    return 0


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
    check_result(checker, result)
    check_history(checker, result, runtime.histories, snapshots)
    items = list(snapshots) or [Published(obs, len(recorder.objective_calls))]
    for item in items:
        calls_before = _published_call_count(
            checker, item.observation, item.calls_before
        )
        check_front(checker, item.observation, calls_before)
    return checker.v
