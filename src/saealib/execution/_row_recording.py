"""Recording of already evaluated rows in an optimization's collections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from saealib._deprecation import _warn_outside_package
from saealib.execution._active_optimization import _current_optimization
from saealib.execution._archive_rows import append_archive_rows
from saealib.population import Population
from saealib.population.genome import genome_value


def _single_archive_genome(archive: Any, index: int) -> Any:
    """Return one archive genome without materializing the whole collection."""
    batch = getattr(archive, "_genome_batch", None)
    if batch is not None and 0 <= index < len(batch):
        return batch.take([index])
    return archive.genomes.take([index])


def _same_genome_values(left: Any, right: Any) -> bool:
    """Return whether two one-row genomes carry the same exact values."""
    left_value = genome_value(left, 0)
    right_value = genome_value(right, 0)
    if not (
        isinstance(left_value, np.ndarray)
        and isinstance(right_value, np.ndarray)
        and left_value.dtype.kind in "biufc"
        and right_value.dtype.kind in "biufc"
    ):
        return True
    if left_value.dtype.kind in "fc" or right_value.dtype.kind in "fc":
        return bool(np.array_equal(left_value, right_value, equal_nan=True))
    return bool(np.array_equal(left_value, right_value))


def _same_exact_point(archive: Any, index: int, entry: Mapping[str, Any]) -> bool:
    """Return whether the archive row and entry name the same exact point."""
    genome = entry.get("genome")
    mode = getattr(archive, "_identity_mode", None)
    if mode == "fingerprint":
        return genome is not None
    service = getattr(archive, "_fingerprint_service", None)
    if service is not None and genome is not None:
        stored = _single_archive_genome(archive, index)
        stored_fingerprints = service.fingerprint(stored)
        entry_fingerprints = service.fingerprint(genome)
        if len(stored_fingerprints) != 1 or len(entry_fingerprints) != 1:
            return False
        return bool(stored_fingerprints[0] == entry_fingerprints[0])
    if mode == "legacy":
        key = getattr(archive, "key_attr", "x")
        incoming = entry.get(key)
        if incoming is None:
            return False
        stored_value = archive.get_array(key)[index]
        return bool(np.array_equal(np.asarray(stored_value), np.asarray(incoming)))
    if genome is not None:
        stored = _single_archive_genome(archive, index)
        return _same_genome_values(stored, genome)
    return False


def _warn_reevaluated_point(
    run: Any, archive: Any, index: int, entry: Mapping[str, Any]
) -> None:
    """Warn once per run when the archive keeps an earlier value for a point."""
    if run is None or getattr(run, "_reevaluated_point_warned", False):
        return
    if not _same_exact_point(archive, index, entry):
        return

    def same(left: Any, right: Any) -> bool:
        left_arr = np.asarray(left, dtype=float)
        right_arr = np.asarray(right, dtype=float)
        return left_arr.shape == right_arr.shape and bool(
            np.allclose(left_arr, right_arr, rtol=1e-12, atol=0.0, equal_nan=True)
        )

    differs = not same(archive.get_array("f")[index], entry["f"])
    if not differs and "g" in archive.schema and "g" in entry:
        differs = not same(archive.get_array("g")[index], entry["g"])
    if not differs:
        return
    run._reevaluated_point_warned = True
    _warn_outside_package(
        "a true evaluation of a point the archive already holds was dropped "
        "because its objective or constraint values differ from the stored "
        "values; the archive and result() keep the first value, and a later "
        "value may remain in the population",
        RuntimeWarning,
    )


def _warn_infinite_best_side(
    run: Any, owner: Any, rows: np.ndarray, problem: Any
) -> None:
    """Warn once per run that a true objective is infinite on its best side."""
    if (
        run is None
        or problem is None
        or getattr(run, "_infinite_best_side_warned", False)
    ):
        return
    if "f" not in getattr(owner, "schema", {}) or not len(rows):
        return
    values = np.asarray(owner.get_array("f"), dtype=float)[rows]
    signs = np.asarray(problem.direction, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(signs):
        return
    with np.errstate(invalid="ignore"):
        best_side = np.isposinf(values * signs)
    if not best_side.any():
        return
    from saealib.execution.commit import same_evaluated_problem

    if not same_evaluated_problem(problem, run.optimization.problem):
        return
    run._infinite_best_side_warned = True
    _warn_outside_package(
        "an objective value is infinite on its best side (-inf for a minimized "
        "objective, +inf for a maximized one); it ranks best and becomes the "
        "answer when it satisfies the constraints, and probably comes from an "
        "error in the objective function",
        RuntimeWarning,
    )


def _intake(
    owner: Population,
    rows: Any,
    archive: Any,
    pareto_archive: Any,
    *,
    population: Population | None = None,
    columns: Iterable[str] | None = (),
    run: Any = None,
    problem: Any = None,
) -> None:
    """Record evaluated rows of ``owner`` in an optimization node's collections.

    Parameters
    ----------
    owner : Population
        Population the rows belong to.
    rows : iterable of int or numpy.ndarray
        Row indices of ``owner`` to record, in the given order.
    archive : Archive
        Archive that receives every row.
    pareto_archive : Archive or ParetoArchive
        Pareto archive that receives every row whose candidate ID it does not
        carry yet, except that under ``"keep_first"`` it receives only a row the
        archive added as a new one.  A point the archive already holds adds no
        row to either archive under ``"keep_first"``.
    population : Population or None, optional
        Population that also receives the rows, each with its candidate ID;
        ``None`` records the rows in the archives only.
    columns : iterable of str or None, optional
        Further columns of ``owner`` to copy into an archive entry, read as
        `append_archive_rows` reads them.  The empty iterable copies the
        standard fields only, ``None`` every column the target declares.
    run : run or None, optional
        Run whose archive state is being recorded.  When given, a true
        evaluation of the exact same point that the archive drops because it
        already holds that point with different objective or constraint values
        emits one ``RuntimeWarning`` per run.  A distinct point that matches an
        archived row only within the archive tolerance does not warn.
    problem : Problem or None, optional
        Problem whose objective directions apply.  When given, a true objective
        value infinite on its best side emits one ``RuntimeWarning`` per run
        for the run's own problem.

    Notes
    -----
    The intake records rows that are already evaluated: it appends the values
    the rows carry, and it neither evaluates nor charges the run.  Every caller
    passes the rows it means, and the rows enter in the order given.  Two rows
    with the same genome are not merged here: the archive's duplicate policy
    decides between them, so under ``keep_first`` the row taken in earlier wins
    the archive's entry and a point the archive already holds adds no row to
    either archive.
    """
    chosen = np.asarray(tuple(rows), dtype=np.intp)

    def kept_existing(target: Any, index: int, entry: Mapping[str, Any]) -> None:
        _warn_reevaluated_point(run, target, index, entry)

    append_archive_rows(
        archive,
        pareto_archive,
        owner,
        chosen,
        columns=columns,
        on_kept_existing=kept_existing if run is not None else None,
    )
    warning_run = run
    if warning_run is None:
        warning_run = getattr(_current_optimization(), "_run", None)
    _warn_infinite_best_side(warning_run, owner, chosen, problem)
    if population is not None:
        population._extend_internal(owner.extract(chosen), preserve_ids=True)
