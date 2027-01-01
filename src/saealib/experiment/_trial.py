"""Single-trial execution and the files it leaves on disk."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._migration import _wrap_keyword_member_check
from saealib.checkpoint import _checkpoint_unsupported
from saealib.exceptions import ValidationError
from saealib.execution.history import SUPPORTED_HISTORY_TABLES

if TYPE_CHECKING:
    from saealib.execution.optimizer import Optimizer
    from saealib.result import Result

ARCHIVE_FILE = "archive.csv"
HISTORY_FILE = "history.csv"
META_FILE = "meta.json"


@dataclass(frozen=True)
class RunResult:
    """Outcome of one trial.

    The dataclass deliberately holds no reference to the optimization state:
    a sweep keeps one of these per trial, so a live archive or population in
    here would make peak memory scale with the number of trials.

    Attributes
    ----------
    seed : int
        Seed the trial ran under.
    fe : int
        True function evaluations consumed.
    gen : int
        Generations completed.
    best_f : np.ndarray or None
        Best objective values, shaped as :attr:`Result.f`, or ``None`` when the
        run produced no true answer inside the bounds.
    best_x : np.ndarray or None
        Best design variables, or ``None`` for a non-dense space.
    wall_time : float
        Seconds spent inside the optimization run.
    output_dir : Path or None
        Directory the trial's files were written to, or ``None`` when the
        trial was run without persistence.
    labels : Mapping of str to str
        Caller-supplied identifiers for the trial, such as the problem and
        algorithm it belongs to. Empty for a trial run on its own.
    direction : np.ndarray
        Per-objective optimization direction of the problem that ran, kept so
        an aggregate can tell a better score from a worse one without
        reloading the problem.
    """

    seed: int
    fe: int
    gen: int
    best_f: np.ndarray | None
    best_x: np.ndarray | None
    wall_time: float
    output_dir: Path | None
    labels: Mapping[str, str] = field(default_factory=dict)
    direction: np.ndarray = field(default_factory=lambda: np.array([-1.0]))


def run_trial(
    optimizer: Optimizer,
    *,
    seed: int | None = None,
    output_dir: str | Path | None = None,
    labels: Mapping[str, str] | None = None,
    record: Sequence[str] | None = None,
    checkpoint_interval: int | None = None,
    result_format: str = "csv",
) -> RunResult:
    """Run one optimization and record it.

    Parameters
    ----------
    optimizer : Optimizer
        Configured optimizer. The run uses a copy made by
        :meth:`Optimizer.create_runtime`, so the optimizer is left unchanged.
    seed : int or None, optional
        Seed to run under. Required: passing ``None`` or omitting it raises
        :class:`~saealib.exceptions.ValidationError`.
    output_dir : str, Path, or None, optional
        Directory to write ``archive.csv``, ``history.csv`` and ``meta.json``
        into, created if missing. ``None`` runs the trial without writing.
    labels : Mapping of str to str, optional
        Identifiers to carry on the result and into ``meta.json``.
    record : sequence of str or None, optional
        History tables to record for the run, passed to
        :meth:`Optimizer.create_runtime`. ``None`` records the runtime's
        default ``"summary"`` table; an empty sequence records nothing.
    checkpoint_interval : int or None, optional
        Refused when not ``None``: saving and resuming a run is not supported
        by the runtime in this version.
    result_format : str, optional
        Result file format, either ``"csv"`` or ``"hdf5"``.

    Returns
    -------
    RunResult
        Summary of the trial.

    Notes
    -----
    ``history.csv`` holds the ``summary`` table alone. The ``front`` and
    ``population`` tables record a variable-length block per generation,
    which a flat CSV cannot represent; they are not written to CSV. The HDF5
    writer records every enabled table, including those blocks.
    """
    if checkpoint_interval is not None:
        raise _checkpoint_unsupported("run_trial checkpoint_interval")
    if seed is None:
        raise ValidationError(
            "run_trial requires a seed; pass seed=<int> so the trial is reproducible."
        )
    if result_format not in {"csv", "hdf5"}:
        raise ValidationError("result_format must be 'csv' or 'hdf5'.")
    labels = dict(labels or {})

    started = time.perf_counter()
    directory = None if output_dir is None else Path(output_dir)
    with optimizer.create_runtime(
        seed=seed,
        record=record,
    ) as runtime:
        runtime.run()
        result = runtime.result()
    wall_time = time.perf_counter() - started

    if directory is not None:
        _write_result(
            directory,
            result,
            seed=seed,
            wall_time=wall_time,
            labels=labels,
            result_format=result_format,
        )

    return RunResult(
        seed=seed,
        fe=result.fe,
        gen=result.gen,
        best_f=result.f,
        best_x=result.x,
        wall_time=wall_time,
        output_dir=directory,
        labels=labels,
        direction=np.asarray(result.problem.direction, dtype=float).copy(),
    )


def _write_result(
    directory: Path,
    result: Result,
    *,
    seed: int | None,
    wall_time: float,
    labels: Mapping[str, str],
    result_format: str = "csv",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if result_format == "csv":
        _write_archive(directory / ARCHIVE_FILE, result)
        _write_history(directory / HISTORY_FILE, result)
    elif result_format == "hdf5":
        from saealib.experiment._hdf5 import write_trial

        write_trial(
            directory / "trial.h5",
            result,
            seed=seed,
            wall_time=wall_time,
            labels=labels,
        )
    else:
        raise ValidationError("result_format must be 'csv' or 'hdf5'.")
    _write_meta(
        directory / META_FILE,
        result,
        seed=seed,
        wall_time=wall_time,
        labels=labels,
    )


def _archive_columns(result: Result) -> dict[str, np.ndarray]:
    """Return the archive's writable columns, skipping ones it does not hold."""
    archive = result.archive
    columns: dict[str, np.ndarray] = {}
    for name in ("id", "x", "f", "g", "cv", "in_bounds"):
        try:
            array = archive.get_array(name)
        except (AttributeError, KeyError, ValueError):
            continue
        if array is None:
            continue
        columns[name] = np.asarray(array)
    return columns


def _expand(name: str, array: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Return one (header, column) pair per component of *array*."""
    if array.ndim == 1:
        return [(name, array)]
    return [(f"{name}{i}", array[:, i]) for i in range(array.shape[1])]


def _write_archive(path: Path, result: Result) -> None:
    columns: list[tuple[str, np.ndarray]] = []
    for name, array in _archive_columns(result).items():
        columns.extend(_expand(name, array))
    if not columns:
        return
    height = len(columns[0][1])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([header for header, _ in columns])
        for row in range(height):
            writer.writerow([column[row] for _, column in columns])


def _write_history(path: Path, result: Result) -> None:
    history = result.history
    if history is None or not history.is_enabled("summary"):
        return
    table = history.table("summary")
    columns = sorted(table)
    if not columns:
        return
    height = len(table[columns[0]])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in range(height):
            writer.writerow([table[name][row] for name in columns])


def _write_meta(
    path: Path,
    result: Result,
    *,
    seed: int | None,
    wall_time: float,
    labels: Mapping[str, str],
) -> None:
    meta = trial_metadata(result, seed=seed, wall_time=wall_time, labels=labels)
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def trial_metadata(
    result: Result,
    *,
    seed: int | None,
    wall_time: float,
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Return the metadata every result format records for one trial.

    Both the CSV and the HDF5 writer call this, so the two formats cannot
    drift apart on what a trial's index holds.

    Parameters
    ----------
    result : Result
        Result the trial finished on.
    seed : int or None
        Seed the trial ran under.
    wall_time : float
        Seconds spent in the run.
    labels : Mapping of str to str
        Sweep coordinates of the trial.

    Returns
    -------
    dict
        JSON-serializable metadata.
    """
    from saealib import __version__

    history = result.history
    return {
        "labels": dict(labels),
        "seed": seed,
        "fe": int(result.fe),
        "gen": int(result.gen),
        "decision_count": int(result.ctx.decision_count),
        "wall_time": wall_time,
        "n_obj": int(result.problem.n_obj),
        "direction": [float(value) for value in np.asarray(result.problem.direction)],
        "archive_size": len(result.archive),
        "pareto_size": len(result.pareto_archive),
        "record": _enabled_tables(history),
        "saealib_version": __version__,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _enabled_tables(history: Any) -> list[str]:
    """Return enabled table names without reaching into History internals."""
    if history is None:
        return []
    return sorted(name for name in SUPPORTED_HISTORY_TABLES if history.is_enabled(name))


run_trial = _wrap_keyword_member_check(
    run_trial, scope="record_option", owner="run_trial"
)
