"""End-of-run value checks for lost rows, results, history and Pareto fronts."""

from __future__ import annotations

import numpy as np

from _support.values_recording import TRUE_CODE


def _space_tolerance(problem, name):
    space = getattr(problem, "space", None)
    return float(getattr(space, name, 0.0))


def _same_candidate(checker, left, right):
    rtol = _space_tolerance(checker.problem, "rtol")
    atol = _space_tolerance(checker.problem, "atol")
    return np.allclose(left, right, rtol=rtol, atol=atol)


def check_lost_rows(checker, observation, pending_requests=0):
    """Require every successful objective call to appear in the archive by x and f."""
    policy, v, rec = checker.policy, checker.v, checker.recorder
    for name in ("fidelities", "repeated"):
        if getattr(policy, name):
            v.restrict(f"{name}: recorded calls not matched to archive rows")
    if pending_requests:
        v.restrict("asynchronous: requests still pending when the run ended")
    if policy.fidelities or policy.repeated or pending_requests:
        return
    if policy.noise:
        v.restrict("noise: lost rows matched by x without stored f")
    with rec._lock:
        calls = list(rec.objective_calls)
    if len(observation.archive):
        _, xs, fs, _, _, _ = checker.arrays(observation.archive)
    else:
        xs = fs = np.empty((0, 0), float)
    for index, call in enumerate(calls):
        if call.failed or call.value is None:
            continue
        x, f = np.asarray(call.x, float), np.asarray(call.value, float)
        found = any(
            _same_candidate(checker, xs[r], x)
            and (policy.noise or np.array_equal(fs[r], f))
            for r in range(len(xs))
        )
        if not found:
            found = any(
                _same_candidate(checker, xs[r], x)
                and any(
                    _same_candidate(checker, xs[r], np.asarray(other.x, float))
                    and not other.failed
                    and other.value is not None
                    and np.array_equal(fs[r], np.asarray(other.value, float))
                    for other in calls
                )
                for r in range(len(xs))
            )
        if found:
            continue
        row_id = checker.archive_id_for(observation, x, f)
        missing = "stored missing"
        raise AssertionError(
            f"archive missing evaluated row id={index if row_id is None else row_id} "
            f"column f: {missing}, true {f.tolist()!r} at x {x.tolist()!r}"
        )


def check_history(checker, result, histories, snapshots):
    """Check best-so-far; before a feasible row, minimum cv then direction wins."""
    fail = checker.fail
    history = result.history or (histories[0].history if histories else None)
    if history is None:
        raise AssertionError("history summary is required to verify best-so-far")
    if result.problem.n_obj != 1:
        checker.v.skip("history best: multiple objectives")
        return
    if not (history.is_enabled("summary") and "best_f" in history.channel("summary")):
        checker.v.skip("history best: summary best_f column not recorded")
        return
    cols = history.channel("summary")
    gens, fes = np.asarray(cols["gen"]), np.asarray(cols["fe"])
    bests, prior = np.asarray(cols["best_f"], float), None
    for row in range(len(bests)):
        gen, fe = int(gens[row]), int(fes[row])
        obs = next(
            (
                i.observation
                for i in snapshots
                if int(i.observation.gen) == gen and int(i.observation.fe) == fe
            ),
            None,
        )
        if obs is None:
            raise AssertionError(
                f"history gen={gen} row id=-1 column best_f: no publication"
            )
        expected, row_id, key = checker.best_row(obs)
        stored, label = float(bests[row]), -1 if row_id is None else row_id
        if not ((np.isnan(stored) and np.isnan(expected)) or stored == expected):
            fail(f"history gen={gen}", label, "best_f", stored, expected)
        if prior is not None and key > prior:
            fail(f"history gen={gen} worsened", label, "best_f", stored, expected)
        prior = key


def _expected_front(checker, calls_before, observation):
    problem, dirn = checker.problem, np.asarray(checker.problem.direction, float)
    entries = []

    def add(x, f, g):
        if problem.constraints:
            cv = float(checker.cv(g, x)[0])
            ok = bool(np.all(checker.violations(g) == 0.0))
        else:
            cv, ok = 0.0, True
        if any(
            np.array_equal(existing_f, f) and _same_candidate(checker, existing_x, x)
            for existing_x, existing_f, _, _ in entries
        ):
            return
        entries.append((x, f, cv, ok))

    with checker.recorder._lock:
        calls = list(checker.recorder.objective_calls[:calls_before])
    for call in calls:
        if not call.failed and call.value is not None:
            g = checker.recorder.fresh_g(call.x) if problem.constraints else np.empty(0)
            add(call.x, np.asarray(call.value, float), g)
    if len(observation.archive):
        _, xs, fs, gs, _, src = checker.arrays(observation.archive)
        for row in np.flatnonzero(src == TRUE_CODE):
            add(xs[row], fs[row], gs[row])
    if not entries:
        return {}
    if any(e[3] for e in entries):
        pool = [e for e in entries if e[3]]
        expected = {}
        for i, (x, f, _, _) in enumerate(pool):
            s = f * dirn
            if not any(
                j != i and np.all(of * dirn >= s) and np.any(of * dirn > s)
                for j, (_, of, _, _) in enumerate(pool)
            ):
                expected.setdefault((x.tobytes(), f.tobytes()), (x, f))
        return expected
    low = min(e[2] for e in entries)
    return {(x.tobytes(), f.tobytes()): (x, f) for x, f, cv, _ in entries if cv == low}


def _dominates(feasible, fs, cvs, dirn, i, j):
    if feasible[i] and not feasible[j]:
        return True
    if feasible[i] and feasible[j]:
        si, sj = fs[i] * dirn, fs[j] * dirn
        return bool(np.all(si >= sj) and np.any(si > sj))
    if not feasible[i] and not feasible[j]:
        return float(cvs[i]) < float(cvs[j])
    return False


def _fail_missing(checker, observation, x, f):
    row_id = checker.archive_id_for(observation, x, f)
    raise AssertionError(
        f"pareto_archive missing row id={row_id} column f: "
        f"stored missing, true {f.tolist()!r}"
    )


def check_front(checker, observation, calls_before):
    fail, archive = checker.fail, observation.pareto_archive
    if checker.policy.noise:
        checker.v.restrict("noise: Pareto completeness not compared with calls")
    if len(archive):
        checker.check_collection("pareto_archive", archive, require_true=True)
        ids, xs, fs, gs, cvs, _ = checker.arrays(archive)
        dirn = np.asarray(checker.problem.direction, float)
        feasible = checker.feasible(gs)
        for i in range(len(archive)):
            for j in range(i + 1, len(archive)):
                if _dominates(feasible, fs, cvs, dirn, i, j):
                    fail(
                        "pareto_archive",
                        ids[j],
                        "f",
                        fs[j].tolist(),
                        f"dominated by id={int(ids[i])}",
                    )
                if _dominates(feasible, fs, cvs, dirn, j, i):
                    fail(
                        "pareto_archive",
                        ids[i],
                        "f",
                        fs[i].tolist(),
                        f"dominated by id={int(ids[j])}",
                    )
    if checker.policy.noise:
        return
    expected = _expected_front(checker, calls_before, observation)
    if not len(archive):
        if expected:
            _fail_missing(checker, observation, *next(iter(expected.values())))
        return
    ids, xs, fs, _, _, _ = checker.arrays(archive)
    stored = {}
    for row in range(len(archive)):
        stored.setdefault(int(ids[row]), (xs[row], fs[row]))
    expected_rows = list(expected.values())

    def _matches(x, f, candidates):
        return any(
            np.array_equal(other_f, f) and _same_candidate(checker, other_x, x)
            for other_x, other_f in candidates
        )

    for x, f in expected_rows:
        if not _matches(x, f, stored.values()):
            _fail_missing(checker, observation, x, f)
    for row_id, (x, f) in stored.items():
        if not _matches(x, f, expected_rows):
            fail(
                "pareto_archive",
                row_id,
                "f",
                f.tolist(),
                [value[1].tolist() for value in expected_rows],
            )


def check_result(checker, result):
    fail = checker.fail
    archive, problem = result.ctx.archive, checker.problem
    if not len(archive):
        raise AssertionError("result row id=-1 column x: archive is empty")
    ids, axs, afs, ags, acvs, _ = checker.arrays(archive)
    n_obj = int(problem.n_obj)
    if result.x is None:
        raise AssertionError("result row id=-1 column x: stored None, true dense x")
    rxs = np.atleast_2d(np.asarray(result.x, float))
    rfs = np.atleast_2d(np.asarray(result.f, float))
    last_id = -1
    for row in range(len(rfs)):
        x, f = rxs[row], rfs[row]
        matches = [i for i in range(len(archive)) if np.array_equal(axs[i], x)]
        if not matches:
            raise AssertionError(f"result row id=-1 column x: missing {x.tolist()!r}")
        exact = [i for i in matches if np.array_equal(afs[i], f)]
        if not exact:
            fail("result", ids[matches[0]], "f", f.tolist(), afs[matches[0]].tolist())
        index, last_id = exact[0], int(ids[exact[0]])
        checker.check_row(
            "archive", ids[index], axs[index], afs[index], ags[index], acvs[index]
        )
        if checker.policy.nondeterministic:
            checker.v.restrict("nondeterministic: result f matched recorded outcome")
        elif checker.policy.noise:
            checker.v.restrict("noise: result f compared with stored row")
    if checker.policy.fidelities:
        checker.v.restrict("fidelities: fe not compared with recorded calls")
    if checker.policy.repeated:
        checker.v.restrict("repeated: fe not compared with recorded calls")
    with checker.recorder._lock:
        calls = list(checker.recorder.objective_calls)
        failures = list(checker.recorder.failures)
    attempted = len(calls)
    successful = sum(1 for c in calls if not c.failed and c.value is not None)
    restricted = checker.policy.fidelities or checker.policy.repeated
    if failures and not restricted:
        checker.v.restrict("failure: fe bounded below by recorded calls")
        if int(result.fe) < max(attempted, successful):
            low = max(attempted, successful)
            raise AssertionError(
                f"result row id=-1 column fe: stored {int(result.fe)!r}, true {low!r}"
            )
    elif not restricted and int(result.fe) != attempted:
        raise AssertionError(
            f"result row id=-1 column fe: stored {int(result.fe)!r}, true {attempted!r}"
        )
    dirn = np.asarray(problem.direction, float)
    entries = []
    if checker.policy.noise:
        checker.v.restrict("noise: result optimality compared with stored rows")
        src = (
            np.asarray(archive.get_array("objective_source"))
            if "objective_source" in archive.schema
            else np.full(len(archive), TRUE_CODE)
        )
        feasible = checker.feasible(ags)
        entries = [
            (afs[i], bool(feasible[i])) for i in np.flatnonzero(src == TRUE_CODE)
        ]
    else:
        seen_xs: list[np.ndarray] = []
        for call in calls:
            if call.failed or call.value is None or np.any(np.isnan(call.value)):
                continue
            x = np.asarray(call.x, float)
            if any(_same_candidate(checker, prior, x) for prior in seen_xs):
                continue
            seen_xs.append(x)
            ok = True
            if problem.constraints:
                g = checker.recorder.fresh_g(call.x)
                ok = bool(np.all(checker.violations(g) == 0.0))
            entries.append((np.asarray(call.value, float), ok))
    eligible = [f for f, ok in entries if ok]
    if n_obj == 1 and eligible:
        d = float(dirn[0])
        best = max(float(f[0]) * d for f in eligible)
        if not bool(getattr(result, "feasible", False)):
            raise AssertionError(
                f"result row id={last_id} column feasible: False vs True"
            )
        if float(rfs[0, 0]) * d < best:
            fail("result", last_id, "f", rfs[0].tolist(), f"score {best * d!r}")
    elif n_obj > 1 and eligible:
        scores = rfs * dirn
        for f in eligible:
            if not any(np.all(rs >= f * dirn) for rs in scores):
                fail("result", last_id, "f", rfs.tolist(), f"cover {f.tolist()!r}")
