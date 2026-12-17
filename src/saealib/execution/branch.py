"""Short-lived inner optimizations created by a component method."""

from __future__ import annotations

import copy
from typing import Any, Final, cast

import numpy as np

from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import Severity
from saealib.exceptions import (
    ConfigurationError,
    EvaluationProtocolError,
    ValidationError,
)
from saealib.execution import driver as _driver
from saealib.execution._optimization_parts import _carries_role
from saealib.execution.commit import _check_child_problem, _refuses_injected_rows
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import (
    EvaluationHandle,
    EvaluationRequest,
    EvaluationStatus,
    Evaluator,
)
from saealib.execution.ledger import _EvaluationLedger
from saealib.execution.preparation import _problem_checks
from saealib.execution.random_streams import _branch_seed, _RandomStreams
from saealib.population import Population
from saealib.problem import Problem

_INVALID_BRANCH_ID: Final = "invalid_branch_id"


class _ImmediateEvaluator:
    """Adapter that computes a request immediately and lets errors propagate."""

    def __init__(self, evaluator: Evaluator) -> None:
        self._evaluator = evaluator

    def supports_batch_rollback(self) -> bool:
        return False

    def submit(self, request: EvaluationRequest, problem: Any) -> EvaluationHandle:
        result = self._evaluator.evaluate_request(request, problem)
        if result.candidate_ids is None:
            result.candidate_ids = request.candidate_ids
            result.__post_init__()
        elif not np.array_equal(result.candidate_ids, request.candidate_ids):
            raise EvaluationProtocolError("result candidate_ids do not match request")
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.COMPLETED,
            _sync_result=result,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._evaluator, name)


def _refuse(position: Position, message: str, code: str) -> None:
    raise ConfigurationError(f"{position}: {message}", code=code)


def _check_name(value: object, name: str, position: Position) -> None:
    if type(value) is int:
        return
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ConfigurationError(
                f"{position}: a string branch {name} must be encodable as UTF-8",
                code=_INVALID_BRANCH_ID,
            ) from error
        return
    raise ValidationError(f"{position}: a branch {name} must be a string or an integer")


def _check_template(tables: Any, template: Any, position: Position) -> Position:
    try:
        template_position = tables.tree.position_of(template)
    except KeyError:
        _refuse(position, "template is not in the caller's tree", "component_unbound")
    if not _carries_role(template, "optimization"):
        _refuse(
            template_position, "a template needs the optimization role", "template_role"
        )
    existing = tables.optimizations.get(template_position)
    if existing is not None and (
        existing.step_index > 0
        or existing._finished
        or existing.finish_reason is not None
    ):
        _refuse(
            template_position,
            "a template cannot have advanced or finished",
            "template_advanced",
        )
    return template_position


def _resolved_problem(template: Any, owner: Any, problem: Any) -> Any:
    if problem is not None:
        return problem
    explicit = _driver._explicit_problem(template)
    if explicit is not None:
        return explicit
    return owner.problem


def _start_rows(population: Any, problem: Any, position: Position) -> Population:
    """Return a copy of the rows a copied optimization starts from."""
    if not hasattr(population, "extract"):
        raise ValidationError(
            f"{position}: population must be a Population or the population of an "
            f"observation, not {type(population).__name__}"
        )
    rows = population.extract(np.arange(len(population), dtype=np.intp))
    for name in ("f", "g", "cv"):
        if name not in rows.schema or np.isnan(rows.get_array(name)).any():
            raise ValidationError(
                f"{position}: every starting row needs a value in {name!r}; hand "
                "rows that are to be evaluated to receive() instead"
            )
    try:
        _driver._check_row_genomes(problem.space, rows.genomes)
    except (ValidationError, TypeError, ValueError) as error:
        raise ValidationError(
            f"{position}: a starting row is outside the space of the problem: {error}"
        ) from error
    return rows


def _check_start_rows(rows: Population, schema: Any, position: Position) -> None:
    """Refuse starting rows whose shared columns differ from the copy's schema."""
    for name in rows.schema.keys() & schema.keys():
        given, expected = rows.schema[name], schema[name]
        if given.shape != expected.shape or np.dtype(given.dtype) != np.dtype(
            expected.dtype
        ):
            raise ValidationError(
                f"{position}: column {name!r} of the starting rows holds "
                f"{given.dtype} values of shape {given.shape}, expected "
                f"{expected.dtype} values of shape {expected.shape}"
            )


def _copy_template(
    template: Any,
    tables: Any,
    problem: Any,
    template_position: Position,
    *,
    without_initializer: bool = False,
    caller_enclosing: tuple[Any, ...] = (),
) -> tuple[Any, Any, dict[Position, Any]]:
    memo: dict[int, Any] = {}

    def pin(value: Any) -> None:
        node = value
        seen: set[int] = set()
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            memo[id(node)] = node
            node = getattr(node, "source", None)

    for value in _driver._position_problems(
        tables.tree, tables.optimization.problem
    ).values():
        pin(value)
    try:
        copied = copy.deepcopy(template, memo)
    except Exception as error:
        raise ConfigurationError(
            f"{template_position}: the branch template cannot be copied: {error}",
            code="branch_template_copy_failed",
        ) from error
    if without_initializer and hasattr(copied, "initializer"):
        copied.initializer = None
    if "_requested_problem" in getattr(copied, "__dict__", {}):
        copied._requested_problem = problem
    prepare = getattr(copied, "_prepare_comparator", None)
    if callable(prepare):
        prepare(problem)
    tree = build_tree(copied, at=template_position)
    if _driver._prepare_child_comparators(tree, problem):
        tree = build_tree(copied, at=template_position)
    problems = _driver._position_problems(tree, problem)
    for part in _driver._optimization_parts(tree).values():
        part_problem = problems[part.root]
        enclosing = (
            *_driver._enclosing_problems(tree, part.root, problems),
            *caller_enclosing,
        )
        _check_child_problem(part, part_problem, enclosing)
        for diagnostic in _problem_checks(part, part_problem):
            if diagnostic.severity is Severity.ERROR:
                raise ConfigurationError(
                    diagnostic.message,
                    code=diagnostic.code,
                    diagnostics=(diagnostic,),
                )
    return copied, tree, problems


def _create_branch(
    component: Component,
    template: Any,
    *,
    key: Any,
    problem: Any,
    evaluator: Any,
    common: Any,
    population: Any,
    method: str,
) -> tuple[Any, Any, Any]:
    owner, component_position = _driver._require_caller_component(component, method)
    tables, run = owner.tables, owner._run
    _check_name(key, "key", component_position)
    if common is not None:
        _check_name(common, "common value", component_position)
    if evaluator is not None and (
        not isinstance(evaluator, Evaluator)
        or type(evaluator).submit is not Evaluator.submit
    ):
        _refuse(
            component_position,
            f"{method} needs an immediate evaluator; one overriding submit is refused",
            "branch_evaluator_not_immediate",
        )
    template_position = _check_template(tables, template, component_position)
    _driver._require_below(template_position, owner, method)
    if (template_position, key) in owner._used_keys:
        _refuse(
            template_position,
            f"{method} already used key {key!r} for this template in this step",
            "branch_key_reused",
        )
    resolved = _resolved_problem(template, owner, problem)
    if not isinstance(resolved, Problem):
        raise ValidationError(
            f"{template_position}: problem must be a Problem, not "
            f"{type(resolved).__name__}"
        )
    rows = None
    if population is not None:
        refusing = _refuses_injected_rows(
            _driver._optimization_parts(tables.tree)[template_position]
        )
        if refusing is not None:
            _refuse(
                template_position,
                f"the component at {refusing} declares "
                "population.accepts_injected_rows=False, so a copy cannot start "
                "from the rows of its caller",
                "optimization_takes_no_rows",
            )
        rows = _start_rows(population, resolved, template_position)
    outer_problems = _driver._position_problems(
        tables.tree, tables.optimization.problem
    )
    enclosing = (
        *_driver._enclosing_problems(tables.tree, template_position, outer_problems),
        *tables.enclosing,
    )
    copied, tree, problems = _copy_template(
        template,
        tables,
        resolved,
        template_position,
        without_initializer=rows is not None,
        caller_enclosing=enclosing,
    )
    seed = _branch_seed(
        tables.streams.entropy,
        caller_position=owner.position,
        step=owner.step_index,
        template_position=template_position,
        key=key,
        common=common,
    )
    streams = _RandomStreams(seed)
    hooks = _driver._RoleHooks(
        allocator=run.allocator,
        trace=run.hooks.trace,
        journal=run.open_attempt.journal,
    )
    store = _driver._BindingStore(hooks=hooks)
    ledger = run.ledger
    if evaluator is not None:
        ledger = _EvaluationLedger(
            cast(Evaluator, _ImmediateEvaluator(evaluator)),
            resolved,
            namespace=(
                f"{run.ledger.namespace}-branch-{owner.position}-"
                f"{owner.step_index}-{template_position}-{key!r}"
            ),
            counts=run._problem_counts,
            raise_submit_errors=True,
        )
    scope = f"{owner.position}/{template_position}/{key!r}"
    if tables.problem_scope is not None:
        scope = f"{tables.problem_scope}/{scope}"
    branch_tables = _driver._OptimizationTables(
        run=run,
        tree=tree,
        store=store,
        hooks=hooks,
        streams=streams,
        ledger=ledger,
        problem_scope=scope,
        enclosing=enclosing,
    )
    branch_tables.problems_checked = True
    parts = _driver._optimization_parts(tree)
    for part in parts.values():
        branch_tables._check_problem(part.root, problems[part.root])
    if rows is not None:
        attributes, _, _ = _driver._columns(
            problems[template_position], parts[template_position]
        )
        _check_start_rows(
            rows,
            {attribute.name: attribute for attribute in attributes},
            template_position,
        )
    completion, refill, failure = _driver._mode_facts(
        copied, None, run.failed_trial_results
    )
    if failure is not None:
        raise failure
    try:
        branch_tables._start(
            copied,
            template_position,
            resolved,
            completion=completion,
            refill=refill,
            history_channels=None,
        )
        if rows is not None:
            branch_tables.optimization.published.population._extend_internal(
                rows, preserve_ids=True
            )
        for part in parts.values():
            if part.root == template_position:
                continue
            branch_tables._register_problem(part.root, problems[part.root])
    except BaseException:
        branch_tables._close()
        raise
    owner._branches.append(branch_tables)
    owner._used_keys.add((template_position, key))
    return copied, branch_tables, owner


def _branch_from_component(
    component: Component,
    template: Any,
    key: Any,
    problem: Any,
    evaluator: Any,
    common: Any,
    *,
    solve: bool = False,
    population: Any = None,
) -> Any:
    copied, tables, owner = _create_branch(
        component,
        template,
        key=key,
        problem=problem,
        evaluator=evaluator,
        common=common,
        population=population,
        method="solve()" if solve else "branch()",
    )
    if not solve:
        return copied
    del copied
    optimization = tables.optimization
    try:
        while optimization.step_once() is not StepStatus.FINISHED:
            pass
        return optimization.observation
    finally:
        if tables in owner._branches:
            owner._branches.remove(tables)
        tables._close()
