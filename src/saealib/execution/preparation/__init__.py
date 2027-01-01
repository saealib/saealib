"""Preparation diagnostics of a driven run's component tree.

The entry builds the tree from a driven root without binding any component,
without placing a default comparator, and without filling defaults.  It
combines the tree inference diagnostics with the diagnostics of the registered
preparation checks.

Path convention: a diagnostic about a component placed in the tree carries
that component's `Position`; a diagnostic about a target outside the tree, or
about a non-component attribute, carries a `ContractPath` naming that target.

Diagnostics of every severity are ordered by path (tree positions in canonical
position order, then contract paths), severity (error, warning, info), code,
message, related paths, and resolutions.  Diagnostics equal in every field are
reported once.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from saealib.component._access import declaration_problem
from saealib.component.position import Position
from saealib.component.tree import ComponentTree, build_tree
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError
from saealib.execution._optimization_parts import (
    _optimization_parts,
    _OptimizationPart,
    _problem_decided,
    position_problems,
)
from saealib.execution.preparation import _checks, _components
from saealib.execution.preparation._problem_hooks import _problem_hook_checks
from saealib.problem._view import ProblemView

if TYPE_CHECKING:
    from saealib.component.base import Component
    from saealib.problem import Problem

__all__ = ["preparation_diagnostics", "validate_preparation"]

_SEVERITY_ORDER = {
    Severity.ERROR: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}


def _path_key(path: Position | ContractPath) -> tuple[Any, ...]:
    """Return the canonical sort key of one diagnostic path."""
    if isinstance(path, Position):
        return (0, path)
    return (1, path.components, path.role or "", path.port or "")


def _diagnostic_key(diagnostic: Diagnostic) -> tuple[Any, ...]:
    """Return the canonical sort key of one diagnostic."""
    return (
        _path_key(diagnostic.path),
        _SEVERITY_ORDER[diagnostic.severity],
        diagnostic.code,
        diagnostic.message,
        tuple(_path_key(path) for path in diagnostic.related),
        diagnostic.resolutions,
    )


def _ordered_unique(diagnostics: Iterable[Diagnostic]) -> tuple[Diagnostic, ...]:
    """Return diagnostics in canonical order without exact duplicates."""
    ordered = sorted(diagnostics, key=_diagnostic_key)
    unique: list[Diagnostic] = []
    seen: set[Diagnostic] = set()
    for diagnostic in ordered:
        if diagnostic in seen:
            continue
        seen.add(diagnostic)
        unique.append(diagnostic)
    return tuple(unique)


def _problem_checks(
    part: _OptimizationPart,
    problem: Problem,
    *,
    problem_view: ProblemView | None = None,
    hooks: bool = True,
) -> tuple[Diagnostic, ...]:
    """Return the diagnostics of one optimization part for its problem."""
    found = tuple(
        diagnostic
        for check in _checks._PROBLEM_CHECKS
        for diagnostic in check(part, problem)
    )
    if not hooks:
        return found
    if problem_view is None:
        problem_view = ProblemView(problem)
    return (*found, *_problem_hook_checks(part, problem_view))


def _preparation_view(problem: Any, views: dict[int, ProblemView]) -> ProblemView:
    """Return the one preparation view of ``problem`` for one call."""
    if isinstance(problem, ProblemView):
        return problem
    key = id(problem)
    view = views.get(key)
    if view is None:
        view = ProblemView(problem)
        views[key] = view
    return view


def preparation_diagnostics(
    root: Component,
    problem: Problem,
    *,
    evaluator: object | None = None,
) -> tuple[ComponentTree, tuple[Diagnostic, ...]]:
    """Return the component tree and its preparation diagnostics.

    Parameters
    ----------
    root : Component
        Root component of the driven run.
    problem : Problem
        Problem the run evaluates.
    evaluator : object or None, optional
        Evaluator backend passed to checks that inspect it.

    Returns
    -------
    tree : ComponentTree
        Component tree inferred from ``root``.
    diagnostics : tuple of Diagnostic
        Tree inference diagnostics and check diagnostics of every severity,
        ordered canonically and without exact duplicates.

    Raises
    ------
    ConfigurationError
        If the component tree cannot be inferred; the error carries the tree
        inference diagnostics.
    """
    return _preparation_diagnostics(root, problem, evaluator=evaluator)


def _preparation_diagnostics(
    root: Component,
    problem: Problem,
    *,
    evaluator: object | None = None,
    hooks: bool = True,
    warnable: list[Diagnostic] | None = None,
) -> tuple[ComponentTree, tuple[Diagnostic, ...]]:
    """Return the tree and its diagnostics, without the hooks when asked."""
    tree = build_tree(root)
    diagnostics: list[Diagnostic] = list(tree.diagnostics)
    diagnostics.extend(_components._evaluator_diagnostics(evaluator))
    parts = _optimization_parts(tree)
    problems_by_position = position_problems(tree, problem)
    views: dict[int, ProblemView] = {}
    for root_position, part in parts.items():
        part_problem = problems_by_position[root_position]
        view = _preparation_view(part_problem, views)
        with declaration_problem(view):
            for check in _checks._CHECKS:
                diagnostics.extend(check(part))
            if _problem_decided(part):
                found = _problem_checks(
                    part,
                    part_problem,
                    problem_view=view,
                    hooks=hooks,
                )
                diagnostics.extend(found)
                if warnable is not None:
                    warnable.extend(
                        item for item in found if item.severity is Severity.WARNING
                    )
    return tree, _ordered_unique(diagnostics)


def _configuration_error(
    diagnostics: Iterable[Diagnostic],
) -> ConfigurationError | None:
    """Return one error carrying every ERROR of ``diagnostics``, or ``None``."""
    errors = _ordered_unique(
        diagnostic
        for diagnostic in diagnostics
        if diagnostic.severity is Severity.ERROR
    )
    if not errors:
        return None
    message = (
        errors[0].message
        if len(errors) == 1
        else "\n".join(f"{error.path}: {error.message}" for error in errors)
    )
    return ConfigurationError(message, code=errors[0].code, diagnostics=errors)


def validate_preparation(
    root: Component,
    problem: Problem,
    *,
    evaluator: object | None = None,
) -> list[str]:
    """Return the error diagnostics of preparation as strings.

    Parameters
    ----------
    root : Component
        Root component of the driven run.
    problem : Problem
        Problem the run evaluates.
    evaluator : object or None, optional
        Evaluator backend passed to checks that inspect it.

    Returns
    -------
    list of str
        Formatted error diagnostics only, in canonical order.
    """
    _, diagnostics = preparation_diagnostics(root, problem, evaluator=evaluator)
    return [
        str(diagnostic)
        for diagnostic in diagnostics
        if diagnostic.severity is Severity.ERROR
    ]
