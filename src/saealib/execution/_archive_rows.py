"""Appending evaluated candidate rows to an archive and a Pareto archive."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import numpy as np

from saealib._observations import TRUE
from saealib.exceptions import EvaluationProtocolError, ValidationError
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    _set_constraints_true,
    _set_objectives_true,
)
from saealib.population.population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
    IN_BOUNDS_COLUMN,
    OBJECTIVE_SOURCE_COLUMN,
    _in_bounds_rows,
)

__all__ = ["append_archive_rows", "apply_true_rows", "rows_for"]

_STANDARD_COLUMNS = frozenset(
    {
        "f",
        "g",
        "cv",
        "x",
        "id",
        OBJECTIVE_SOURCE_COLUMN,
        CONSTRAINT_SOURCE_COLUMN,
        IN_BOUNDS_COLUMN,
        "genome",
    }
)


def rows_for(owner: Any, candidate_ids: Any) -> np.ndarray:
    """Return owner row indices for candidate IDs in the given order."""
    try:
        source = owner.get_array("id")
    except (AttributeError, KeyError, ValueError):
        source = getattr(owner, "ids", None)
        if source is None:
            source = getattr(owner, "candidate_ids", None)
    if source is None:
        raise EvaluationProtocolError("evaluation owner requires candidate IDs")
    index: dict[int, int] = {}
    duplicate: set[int] = set()
    for row, value in enumerate(np.asarray(source, dtype=np.int64).tolist()):
        if value in index:
            duplicate.add(value)
        else:
            index[value] = row
    rows = [index.get(int(value), -1) for value in candidate_ids]
    bad = any(
        row < 0 or int(value) in duplicate
        for row, value in zip(rows, candidate_ids, strict=True)
    )
    if bad:
        raise EvaluationProtocolError("evaluated candidate is not in the owner")
    return np.asarray(rows, dtype=np.intp)


def _validate_true_provenance(owner: Any, rows: Any) -> None:
    """Refuse rows whose stored objectives are not true evaluations."""
    selected = np.asarray(tuple(rows), dtype=np.intp)
    if not len(selected):
        return
    schema = getattr(owner, "schema", {})
    if OBJECTIVE_SOURCE_COLUMN in schema:
        source = np.asarray(owner.get_array(OBJECTIVE_SOURCE_COLUMN))[: len(owner)]
        true_code = OBJECTIVE_SOURCE_CODES[TRUE]
        unknown_code = OBJECTIVE_SOURCE_CODES["unknown"]
        bad = [
            int(row)
            for row in selected
            if int(source[int(row)]) not in {true_code, unknown_code}
        ]
        if bad:
            raise ValidationError(
                "stored objective values must come from true evaluations; row "
                f"{bad[0]} carries objective_source {int(source[bad[0]])}"
            )
    if CONSTRAINT_SOURCE_COLUMN in schema:
        source = np.asarray(owner.get_array(CONSTRAINT_SOURCE_COLUMN))[: len(owner)]
        true_code = _CONSTRAINT_SOURCE_CODES["true"]
        unrecorded = _CONSTRAINT_SOURCE_CODES["unrecorded"]
        bad = [
            int(row)
            for row in selected
            if int(source[int(row)]) not in {true_code, unrecorded}
        ]
        if bad:
            raise ValidationError(
                "stored constraint values must come from true evaluations; row "
                f"{bad[0]} carries constraint source {int(source[bad[0]])}"
            )


def apply_true_rows(
    owner: Any,
    candidate_ids: Any,
    f: Any,
    g: Any,
    cv: Any,
) -> None:
    """Write evaluated objective, constraint, and violation values to rows."""
    rows = rows_for(owner, candidate_ids)
    values = {
        name: value
        for name, value in {"f": f, "g": g, "cv": cv}.items()
        if name in owner.schema
    }
    _set_objectives_true(owner, values, len(rows))
    _set_constraints_true(owner, values, len(rows))
    owner.update_rows(rows, values)


def add_owner_rows(target: Any, owner: Any, rows: Iterable[int]) -> None:
    """Add the given rows of ``owner`` inside the bounds to one Pareto archive."""
    has_id = "id" in owner.schema
    extras = _extra_columns(target, owner, None)
    copies_constraints = _copies_constraints(target, owner)
    has_source = OBJECTIVE_SOURCE_COLUMN in target.schema
    has_constraint_source = CONSTRAINT_SOURCE_COLUMN in target.schema
    inside = _in_bounds_rows(owner)
    for row in rows:
        row = int(row)
        if not inside[row]:
            continue
        individual = owner[row]
        target.add(
            _row_entry(
                extras,
                has_source,
                owner,
                row,
                individual,
                has_id,
                copies_constraints,
                has_constraint_source,
            )
        )


def append_archive_rows(
    archive: Any,
    pareto_archive: Any,
    owner: Any,
    rows: Any,
    *,
    columns: Iterable[str] | None = (),
    on_kept_existing: Any = None,
) -> None:
    """Append the rows of ``owner`` to the archive and to the Pareto archive.

    Every row is one dictionary built from the row's genome, objectives,
    constraint values, violation, ``x`` column when the owner has one, and
    candidate ID when the owner has one.  A row of an unconstrained problem
    carries no constraint columns, and its entry then holds zero-width ``g`` and
    zero ``cv``; a target that declares constraints needs the values the row
    holds.  The row is added to the archive through the archive's duplicate
    policy.  Under ``"keep_first"`` the Pareto archive receives it only when the
    archive added it as a new row and the Pareto archive does not carry that
    candidate ID yet, so a point the archive already holds keeps its recorded
    objective values.  Under the other policies every row whose candidate ID
    the Pareto archive does not carry yet is offered.  A row outside the bounds
    of an archive with an ``in_bounds`` column never enters the Pareto archive.

    Parameters
    ----------
    archive : Archive
        Archive the rows are added to.
    pareto_archive : Archive or ParetoArchive
        Pareto archive the rows are added to.
    owner : Population
        Population the rows belong to.
    rows : iterable of int or range
        Row indices of ``owner`` to append, in order.
    columns : iterable of str or None, optional
        Further columns of ``owner`` to copy into the entry.  ``None`` copies
        every column the target archive declares and the owner carries, which
        keeps a declared column of a retained candidate row; an empty iterable
        copies none, which is the row selection the archive update uses.
    """
    has_id = "id" in owner.schema
    names = tuple(columns) if columns is not None else None
    main = _extra_columns(archive, owner, names)
    pareto = _extra_columns(pareto_archive, owner, names)
    main_constraints = _copies_constraints(archive, owner)
    pareto_constraints = _copies_constraints(pareto_archive, owner)
    main_source = OBJECTIVE_SOURCE_COLUMN in archive.schema
    pareto_source = OBJECTIVE_SOURCE_COLUMN in pareto_archive.schema
    main_constraint_source = CONSTRAINT_SOURCE_COLUMN in archive.schema
    pareto_constraint_source = CONSTRAINT_SOURCE_COLUMN in pareto_archive.schema
    labelled = IN_BOUNDS_COLUMN in archive.schema
    rows = tuple(rows)
    _validate_true_provenance(owner, rows)
    for row in rows:
        individual = owner[int(row)]
        entry = _row_entry(
            main,
            main_source,
            owner,
            int(row),
            individual,
            has_id,
            main_constraints,
            main_constraint_source,
        )
        before = len(archive)
        kept_index = archive.add(entry)
        kept_existing = (
            getattr(archive, "duplicate_policy", None) == "keep_first"
            and kept_index is not None
            and 0 <= int(kept_index) < before
        )
        if kept_existing:
            if has_id and "id" in entry and "id" in pareto_archive.schema:
                incoming_id = int(entry["id"])
                retained_id = int(archive.get_array("id")[int(kept_index)])
                if incoming_id != retained_id and len(pareto_archive):
                    retained_ids = set(
                        map(
                            int,
                            pareto_archive.get_array("id")[
                                : len(pareto_archive)
                            ].tolist(),
                        )
                    )
                    if retained_id in retained_ids:
                        pareto_archive._record_alias(incoming_id, retained_id)
            if on_kept_existing is not None:
                on_kept_existing(archive, int(kept_index), entry)
            continue
        if labelled and not archive._genomes_in_bounds(individual.genome)[0]:
            continue
        if not has_id or int(individual.id) not in set(
            map(int, pareto_archive.get_array("id"))
        ):
            pareto_archive.add(
                _row_entry(
                    pareto,
                    pareto_source,
                    owner,
                    int(row),
                    individual,
                    has_id,
                    pareto_constraints,
                    pareto_constraint_source,
                )
            )


def _copies_constraints(target: Any, owner: Any) -> bool:
    """Return whether the entries of ``owner`` rows carry their constraint values.

    An unconstrained problem leaves ``g`` and ``cv`` out of its rows, and its
    archive declares a zero-width ``g``; the entry then holds zero-width ``g``
    and zero ``cv``.  A target that declares constraints needs the values, so a
    row without them is refused.
    """
    if "g" in owner.schema and "cv" in owner.schema:
        return True
    declared = target.schema.get("g")
    if declared is not None and int(np.prod(declared.shape)):
        raise ValidationError(
            "the rows of a constrained archive need their 'g' and 'cv' values"
        )
    return False


def _extra_columns(
    target: Any, owner: Any, names: tuple[str, ...] | None
) -> list[tuple[str, Any]]:
    """Return the owner columns one entry copies beyond the standard fields."""
    selected = target.schema if names is None else names
    return [
        (name, owner.get_array(name))
        for name in selected
        if name in owner.schema and name not in _STANDARD_COLUMNS
    ]


def _row_entry(
    extras: list[tuple[str, Any]],
    has_source: bool,
    owner: Any,
    row: int,
    individual: Any,
    has_id: bool,
    has_constraints: bool,
    has_constraint_source: bool = False,
) -> dict[str, Any]:
    """Return one archive row for ``owner``'s candidate row.

    The entry carries the objective channels, the violation, the genome, the
    ``x`` column, and the candidate ID of the row, plus every column
    ``extras`` names, so a retained row keeps the value it holds.  The
    constraint values come from the row when ``has_constraints`` says so and are
    zero otherwise.
    """
    entry: dict[str, Any] = {}
    for name, values in extras:
        if np.dtype(values.dtype) == np.dtype(object):
            try:
                entry[name] = copy.deepcopy(values[row])
            except Exception as error:
                raise ValidationError(
                    f"object column {name!r} holds a value that cannot be copied "
                    f"({type(error).__name__}: {error})"
                ) from error
        else:
            entry[name] = np.asarray(values[row, ...])
    entry["genome"] = individual.genome
    entry["f"] = individual.f
    if has_constraints:
        entry["g"] = individual.g
        entry["cv"] = float(individual.cv)
    else:
        entry["g"] = np.zeros((0,))
        entry["cv"] = 0.0
    if "x" in owner.schema:
        entry["x"] = individual.x
    if has_id:
        entry["id"] = int(individual.id)
    if has_source:
        entry[OBJECTIVE_SOURCE_COLUMN] = np.uint8(OBJECTIVE_SOURCE_CODES[TRUE])
    if has_constraint_source:
        entry[CONSTRAINT_SOURCE_COLUMN] = np.uint8(_CONSTRAINT_SOURCE_CODES["true"])
    return entry
