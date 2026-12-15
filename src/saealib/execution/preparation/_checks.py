"""Registered preparation checks.

Each check is a callable ``(tree, problem, evaluator) -> Iterable[Diagnostic]``.
Adding a check means adding its module and one entry in `_CHECKS`; the
preparation entry reads this tuple on every call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from saealib.component.tree import ComponentTree
from saealib.diagnostics import Diagnostic
from saealib.execution.preparation.components import _component_checks
from saealib.execution.preparation.delivery import _delivery_checks
from saealib.execution.preparation.feature_encoder import (
    _collect_component_diagnostics,
)
from saealib.execution.preparation.provenance import (
    _check_default_component_provenance,
)
from saealib.execution.preparation.replacement import _replacement_checks
from saealib.execution.preparation.representation import _check_representation
from saealib.execution.preparation.requirements import _requirement_checks
from saealib.execution.preparation.uncertainty import (
    _check_acquisition_uncertainty,
)

_Check = Callable[[ComponentTree, Any, Any], Iterable[Diagnostic]]

_CHECKS: tuple[_Check, ...] = (
    _collect_component_diagnostics,
    _component_checks,
    _check_acquisition_uncertainty,
    _check_default_component_provenance,
    _requirement_checks,
    _check_representation,
    _delivery_checks,
    _replacement_checks,
)
