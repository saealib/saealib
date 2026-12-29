"""Preparation checks for surrogate managers that declare targets."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.surrogate.learning import Data


class _TargetInfo(NamedTuple):
    name: str
    levels: Any = None


def _feature_width(part: _OptimizationPart, problem: Any) -> int:
    from saealib.execution.preparation._common import _strategy_component

    space = getattr(problem, "space", None)
    found = _strategy_component(part)
    strategy = None if found is None else found[1]
    encoder = None if strategy is None else getattr(strategy, "feature_encoder", None)
    if encoder is None and space is not None:
        services = getattr(space, "services", None)
        getter = getattr(services, "get", None)
        if callable(getter):
            encoder = getter("FeatureEncoder")
    if encoder is not None:
        sample = getattr(space, "sample", None)
        encode = getattr(encoder, "encode", None)
        if callable(sample) and callable(encode):
            try:
                shaped = np.asarray(encode(sample(0)))
            except Exception:
                shaped = None
            if shaped is not None and shaped.ndim == 2:
                return int(shaped.shape[1])
    width = None if space is None else getattr(space, "dim", None)
    if not isinstance(width, int):
        width = getattr(problem, "dim", None)
    return width if isinstance(width, int) else 0


def _declarations_of(component: Any) -> tuple[Any, ...] | None:
    value = getattr(component, "_target_declarations", None)
    return value if isinstance(value, tuple) else None


def _missing_channel_diagnostics(
    part: _OptimizationPart,
    position: Any,
    component: Any,
    missing: set[str],
) -> list[Diagnostic]:
    from saealib.execution.preparation._flow import _facts_of

    if not missing:
        return []
    found: list[Diagnostic] = []
    seen: set[tuple[Any, str]] = set()
    for flow in _facts_of(part).flows:
        if flow.manager_position != position:
            continue
        for path, readings in flow.readings:
            for reading in readings:
                key = (path, reading.channel)
                if reading.channel not in missing or key in seen:
                    continue
                seen.add(key)
                found.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="missing_acquisition_channel",
                        message=(
                            f"{type(part.tree[path]).__name__} requires prediction "
                            f"channel {reading.channel!r}, but "
                            f"{type(component).__name__} does not provide it."
                        ),
                        path=path,
                        related=(position,),
                        resolutions=(
                            f"Provide prediction channel {reading.channel!r}, or "
                            "choose targets that include it.",
                        ),
                    )
                )
    return found


def _selection_diagnostics(component: Any, position: Any) -> list[Diagnostic]:
    rows = getattr(component, "rows", None)
    scope = getattr(component, "fit_scope", None)
    if rows is None or scope is None:
        return []
    found: list[Diagnostic] = []
    if getattr(rows, "needs_candidates", False) and getattr(scope, "one_fit", False):
        found.append(
            Diagnostic(
                severity=Severity.ERROR,
                code="rows_need_candidates",
                message=(
                    f"{type(rows).__name__} needs candidates; give "
                    'fit_scope="candidate" or use rows centered on the population.'
                ),
                path=position,
                resolutions=(
                    'Set fit_scope="candidate", or use NearestRows with '
                    'around="population".',
                ),
            )
        )
    if getattr(rows, "selects_all", False) and not getattr(scope, "one_fit", False):
        found.append(
            Diagnostic(
                severity=Severity.WARNING,
                code="all_rows_with_candidate",
                message=(
                    f"{type(rows).__name__} selects every row for each candidate; "
                    'use fit_scope="shared" or a local row selector.'
                ),
                path=position,
                resolutions=(
                    'Set fit_scope="shared", or choose a row selector that limits '
                    "the rows.",
                ),
            )
        )
    return found


def _targeted_checks(part: _OptimizationPart, problem: Any) -> tuple[Diagnostic, ...]:
    found: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        if not _carries_role(component, "surrogate_manager"):
            continue
        if _declarations_of(component) is None:
            continue
        parent = part.tree.parent_of(position)
        if parent is not None and _carries_role(part.tree[parent], "surrogate_manager"):
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="unsupported_surrogate_targets",
                    message=(
                        f"{type(component).__name__} with targets is not supported "
                        f"inside {type(part.tree[parent]).__name__} yet."
                    ),
                    path=position,
                    resolutions=(
                        "Use the manager with targets directly, or keep training_set "
                        "for a composite child.",
                    ),
                )
            )
            continue
        from saealib.surrogate.single import (
            _target_channel_counts,
            _target_columns,
        )

        columns = _target_columns(component, problem)
        if not columns:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="empty_targets",
                    message=(
                        f"{type(component).__name__} targets "
                        f"{list(getattr(component, 'targets', ()))!r} select no "
                        "columns for this problem."
                    ),
                    path=position,
                    resolutions=(
                        "Choose targets that the problem provides, or use "
                        "training_set instead.",
                    ),
                )
            )
            continue
        counts = _target_channel_counts(component, problem)
        missing_channels = {name for name, count in counts.items() if count == 0}
        found.extend(
            _missing_channel_diagnostics(part, position, component, missing_channels)
        )
        found.extend(_selection_diagnostics(component, position))
        items = [_TargetInfo(name) for name, _, _ in columns]
        names = [item.name for item in items]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="duplicate_targets",
                    message=(
                        f"{type(component).__name__} targets repeat "
                        f"{', '.join(duplicates)}."
                    ),
                    path=position,
                    resolutions=("Keep one target for each predicted column.",),
                )
            )
            continue
        surrogate = getattr(component, "surrogate", None)
        if surrogate is None:
            continue
        text = ", ".join(names)
        data = Data(n_features=_feature_width(part, problem), targets=tuple(items))
        try:
            answer = surrogate.check_fit(data)
        except Exception as error:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="check_fit_error",
                    message=(
                        f"{type(surrogate).__name__}.check_fit failed for {text}: "
                        f"{type(error).__name__}: {error}"
                    ),
                    path=position,
                    resolutions=(
                        "Fix check_fit() so it returns True, a reason string, or None.",
                    ),
                )
            )
            continue
        if answer is True or answer is None:
            continue
        if isinstance(answer, str) and answer:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="check_fit_refused",
                    message=(f"{type(surrogate).__name__} cannot fit {text}: {answer}"),
                    path=position,
                    resolutions=(
                        "Choose a surrogate that supports these target columns, or "
                        "change targets.",
                    ),
                )
            )
            continue
        found.append(
            Diagnostic(
                severity=Severity.ERROR,
                code="invalid_check_fit_answer",
                message=(
                    "Surrogate.check_fit: expected True, a non-empty reason string, "
                    f"or None, got {answer!r}."
                ),
                path=position,
                resolutions=(
                    "Return True, a non-empty reason string, or None from check_fit().",
                ),
            )
        )
    return tuple(found)
