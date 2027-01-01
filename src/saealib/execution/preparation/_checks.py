"""Registered preparation checks.

Checks are grouped by the region they inspect and the inputs they read:

- ``_CHECKS`` run once for every optimization part;
- ``_PROBLEM_CHECKS`` run for one optimization part with the problem it solves.

Every check of ``_CHECKS`` is a callable ``(part) -> Iterable[Diagnostic]``,
and every check of ``_PROBLEM_CHECKS`` is a callable
``(part, problem) -> Iterable[Diagnostic]``.  The evaluator lifecycle check
takes ``(evaluator)`` and the preparation entry calls it directly.  A check is
registered by adding its module and one entry in the tuple of its group; the
preparation entry reads the tuples on every call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from saealib.diagnostics import Diagnostic
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation._components import (
    _component_checks,
    _evaluation_column_diagnostics,
    _max_fe_diagnostics,
    _problem_component_checks,
)
from saealib.execution.preparation._delivery import _delivery_checks
from saealib.execution.preparation._provenance import (
    _check_default_component_provenance,
)
from saealib.execution.preparation._report import _check_predictions
from saealib.execution.preparation._representation import _check_representation
from saealib.execution.preparation._requirements import _requirement_checks
from saealib.execution.preparation._targeted import _targeted_checks
from saealib.execution.preparation._transforms import (
    _check_transforms,
    _unused_settings,
)

_Check = Callable[[_OptimizationPart], Iterable[Diagnostic]]
_ProblemCheck = Callable[[_OptimizationPart, Any], Iterable[Diagnostic]]

_CHECKS: tuple[_Check, ...] = (
    _component_checks,
    _check_default_component_provenance,
    _requirement_checks,
    _delivery_checks,
)

_PROBLEM_CHECKS: tuple[_ProblemCheck, ...] = (
    _check_predictions,
    _problem_component_checks,
    _evaluation_column_diagnostics,
    _max_fe_diagnostics,
    _check_representation,
    _check_transforms,
    _unused_settings,
    _targeted_checks,
)
