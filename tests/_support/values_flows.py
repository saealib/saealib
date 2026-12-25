"""End-of-run value checks for lost rows, results, history and Pareto fronts."""

from __future__ import annotations

import numpy as np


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
    if pending_requests:
        v.restrict("asynchronous: requests still pending when the run ended")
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
            and (
                policy.noise
                or any(
                    _same_candidate(checker, xs[r], np.asarray(other.x, float))
                    and not other.failed
                    and other.value is not None
                    and np.array_equal(fs[r], np.asarray(other.value, float))
                    for other in calls
                )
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


def _check_read_only(checker, history):
    """Require that no array read from the history can be made writable."""
    for channel in sorted(history.enabled):
        for record in history.records(channel):
            arrays = [v for v in record.values() if isinstance(v, np.ndarray)]
            for array in [*arrays, *history.channel(channel).values()]:
                try:
                    array.setflags(write=True)
                except ValueError:
                    continue
                checker.fail(f"history {channel}", -1, "array", "writable", "read-only")


def check_history(checker, result, histories, snapshots):
    """Check best-so-far; before a feasible row, minimum cv then direction wins."""
    fail = checker.fail
    history = result.history or (histories[0].history if histories else None)
    if history is None:
        raise AssertionError("history summary is required to verify best-so-far")
    _check_read_only(checker, history)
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


def _nondominated(scores):
    return ~np.array(
        [np.any(np.all(scores >= s, 1) & np.any(scores > s, 1)) for s in scores], bool
    )


def _best_rows(checker, gs, cvs):
    """Return the feasible rows, or the rows with the minimum violation without any."""
    feasible = checker.feasible(gs)
    return np.flatnonzero(feasible if feasible.any() else cvs == cvs.min())


def check_front(checker, observation):
    """Compare the Pareto archive, by id, with the front of every row known so far."""
    archive, pareto = observation.archive, observation.pareto_archive
    checker.check_collection("pareto_archive", pareto, require_true=True)
    rows = {
        row_id: (x, f, g)
        for row_id, (step, x, f, g) in checker.recorder.delivered.items()
        if step <= observation.step
    }
    archived, stored = (
        dict(zip(ids.tolist(), zip(xs, fs, gs, strict=True), strict=True))
        for ids, xs, fs, gs, _, _ in map(checker.arrays, (archive, pareto))
    )
    for row_id, row in archived.items():
        known = rows.setdefault(row_id, row)
        if not all(map(np.array_equal, row, known)):
            checker.fail("archive", row_id, "x, f, g", row, known)
    for row_id, row in stored.items():
        known = rows.get(row_id)
        if known is None and not checker.recorder.delivered:
            # The main archive drops a repeated candidate; the front keeps its id.
            same_x = (_same_candidate(checker, r[0], row[0]) for r in rows.values())
            known = row if any(same_x) else None
        if known is None or not all(map(np.array_equal, row, known)):
            checker.fail("pareto_archive", row_id, "x, f, g", row, known)
        rows[row_id] = row
    if not rows:
        return
    ids = np.array(list(rows))
    xs, fs, gs = (np.array(column) for column in zip(*rows.values(), strict=True))
    inside = checker.inside(xs)
    if not inside.any():
        if len(pareto):
            checker.fail("pareto_archive", next(iter(stored)), "f", True, "no row")
        return
    ids, xs, fs, gs = ids[inside], xs[inside], fs[inside], gs[inside]
    best = _best_rows(checker, gs, checker.cv(gs, xs))
    if checker.feasible(gs).any():
        best = best[_nondominated(fs[best] * checker.problem.direction)]
    expected: set[int] = set()
    seen: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    for row_id in ids[best].tolist():
        row = rows[row_id]
        key = (
            tuple(np.asarray(row[0]).ravel().tolist()),
            tuple(np.asarray(row[1]).ravel().tolist()),
        )
        if key in seen:
            continue
        seen.append(key)
        expected.add(row_id)
    for row_id in sorted(expected ^ set(stored)):
        true = "in the front" if row_id in expected else "dominated"
        checker.fail("pareto_archive", row_id, "f", row_id in stored, true)


def check_result(checker, result, observation):
    """Compare the result with the default solutions of the published archive."""
    fail, archive, v = checker.fail, observation.archive, checker.v
    recorder = checker.recorder
    if not len(archive) or result.x is None:
        raise AssertionError("result row id=-1 column x: no evaluated dense row")
    rows = () if checker.problem.n_obj == 1 else (len(result.f),)
    shapes = (*rows, checker.problem.dim), (*rows, checker.problem.n_obj)
    if (np.shape(result.x), np.shape(result.f)) != shapes:
        found = np.shape(result.x), np.shape(result.f)
        fail("result", -1, "x and f shape", found, shapes)
    if int(result.fe) != int(observation.fe):
        fail("result", -1, "fe", int(result.fe), int(observation.fe))
    attempted, fe = len(recorder.objective_calls), int(result.fe)
    if recorder.failures:
        v.restrict("failure: fe bounded below by recorded calls")
    if fe < attempted or (fe > attempted and not recorder.failures):
        fail("result", -1, "fe", fe, attempted)
    ids, xs, fs, gs, cvs, _ = checker.arrays(archive)
    inside = checker.inside(xs)
    ids, xs, fs, gs, cvs = (a[inside] for a in (ids, xs, fs, gs, cvs))
    feasible = bool(checker.feasible(gs).any())
    if bool(result.feasible) != feasible:
        fail("result", -1, "feasible", result.feasible, feasible)
    best = _best_rows(checker, gs, cvs)
    scores = fs[best] * checker.problem.direction
    if checker.problem.n_obj > 1:
        best = best[_nondominated(scores)]
    elif feasible:
        best = best[scores[:, 0] == scores.max()]
    else:
        best = best[:1]
    true = sorted((xs[row].tolist(), fs[row].tolist()) for row in best)
    rxs, rfs = np.atleast_2d(result.x), np.atleast_2d(result.f)
    found = sorted(zip(rxs.tolist(), rfs.tolist(), strict=True))
    if found != true and not (checker.problem.n_obj == 1 and found[0] in true):
        fail("result", ids[best[0]], "x, f", found, true)
    checker.check_collection("result archive", result.ctx.archive, require_true=True)
    _, xs, fs, _, _, _ = checker.arrays(result.ctx.archive)
    held = list(zip(xs.tolist(), fs.tolist(), strict=True))
    if any(row not in held for row in found):
        fail("result archive", -1, "x, f", held, found)
