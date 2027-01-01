"""Short-lived inner optimizations created by a component method."""

from __future__ import annotations

from typing import Any, Final, cast

import numpy as np

from saealib._component_names import _component_name
from saealib.component._shared import _shared_values
from saealib.component._transforms import _setting_above_copy
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import Severity
from saealib.evaluator import (
    Evaluator,
    _read_evaluation_limits,
)
from saealib.exceptions import (
    ConfigurationError,
    ValidationError,
)
from saealib.execution import _step_execution as _driver
from saealib.execution._optimization_parts import (
    _carries_optimization_role,
    _carries_role,
)
from saealib.execution._random_streams import (
    _branch_seed,
    _RandomStreams,
)
from saealib.execution._true_evaluations import _EvaluationLedger
from saealib.execution._violation_values import (
    _rows_to_hand_over,
    hand_over_personal_bests,
    handover_columns,
)
from saealib.execution.commit import _check_child_problem, _refuses_injected_rows
from saealib.execution.optimizer import Optimizer
from saealib.execution.preparation import (
    _checks,
    _configuration_error,
    _problem_checks,
)
from saealib.execution.runtime import (
    _deepcopy_preserving_readonly,
    _pin_problem,
    _pin_reachable_problems,
)
from saealib.execution.step_status import StepStatus
from saealib.population import Population
from saealib.problem import Problem
from saealib.problem._view import _unwrap_problem

_INVALID_BRANCH_ID: Final = "invalid_branch_id"


def _refuse(position: Position, message: str, code: str) -> None:
    raise ConfigurationError(f"{position}: {message}", code=code)


def _solve_can_finish(component: Any) -> bool:
    """Return whether a solve copy has a stop path without a termination value."""
    if getattr(component, "termination", None) is not None:
        return True
    should_stop = getattr(component, "should_stop", None)
    if getattr(should_stop, "__func__", None) is not Optimizer.should_stop:
        return True
    strategy = getattr(component, "strategy", None)
    return strategy is None or not _carries_role(strategy, "strategy")


def _check_name(value: object, name: str, position: Position) -> None:
    if type(value) is int:
        return
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ConfigurationError(
                f"{position}: the {name} must be encodable as UTF-8",
                code=_INVALID_BRANCH_ID,
            ) from error
        return
    raise ValidationError(
        f"{position}: the {name} of a nested optimization must be a string "
        "or an integer"
    )


def _check_template(tables: Any, template: Any, position: Position) -> Position:
    try:
        template_position = tables.tree.position_of(template)
    except KeyError:
        _refuse(position, "template is not in the caller's tree", "component_unbound")
    if not _carries_optimization_role(template):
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
        return _unwrap_problem(problem)
    explicit = _driver._explicit_problem(template)
    if explicit is not None:
        return explicit
    return owner.problem


def _start_rows(
    population: Any, problem: Any, position: Position, part: Any
) -> Population:
    """Return a copy of the rows a copied optimization starts from.

    A row without a value whose personal best has one starts from the personal
    best, or as it is when the copy keeps personal bests itself.
    """
    if not hasattr(population, "extract"):
        raise ValidationError(
            f"{position}: population must be a Population or the population of an "
            f"observation, not {_component_name(population)}"
        )
    rows = population.extract(np.arange(len(population), dtype=np.intp))
    columns = handover_columns(rows.schema)
    if any(
        getattr(part.tree[place], "_keeps_personal_bests", False)
        for place in part.positions
    ):
        pending = _rows_to_hand_over(rows, columns)
    else:
        hand_over_personal_bests(rows, columns)
        pending = np.empty(0, dtype=np.intp)
    checked = np.setdiff1d(np.arange(len(rows)), pending)
    for name in ("f", "g", "cv"):
        if name not in rows.schema or np.isnan(rows.get_array(name)[checked]).any():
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
    outer_problems: dict[Position, Any],
    problem: Any,
    template_position: Position,
    *,
    store: Any,
    without_initializer: bool = False,
    caller_enclosing: tuple[Any, ...] = (),
) -> tuple[Any, Any, dict[Position, Any]]:
    memo: dict[int, Any] = {}
    _pin_reachable_problems(memo, template)
    for value in outer_problems.values():
        _pin_problem(memo, value)
    try:
        copied = _deepcopy_preserving_readonly(template, memo)
    except Exception as error:
        raise ConfigurationError(
            f"{template_position}: the nested optimization template cannot "
            f"be copied: {error}",
            code="branch_template_copy_failed",
        ) from error
    if without_initializer and hasattr(copied, "initializer"):
        copied.initializer = None
    if "_requested_problem" in getattr(copied, "__dict__", {}):
        copied._requested_problem = problem
    from saealib.execution._composition_defaults import _ensure_comparator

    _ensure_comparator(copied, problem)
    tree = build_tree(copied, at=template_position)
    if _driver._prepare_child_comparators(tree, problem):
        tree = build_tree(copied, at=template_position)
    problems = _driver.position_problems(tree, problem)
    for part in _driver._optimization_parts(tree).values():
        part_problem = problems[part.root]
        enclosing = (
            *_driver._enclosing_problems(tree, part.root, problems),
            *caller_enclosing,
        )
        _check_child_problem(part, part_problem, enclosing)
        diagnostics = [found for check in _checks._CHECKS for found in check(part)]
        if not any(found.severity is Severity.ERROR for found in diagnostics):
            diagnostics.extend(
                _problem_checks(
                    part,
                    part_problem,
                    problem_view=store.problem_view(part_problem),
                )
            )
        refusal = _configuration_error(diagnostics)
        if refusal is not None:
            raise refusal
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
    solve: bool,
    shared: Any = None,
) -> tuple[Any, Any, Any]:
    method = "solve()" if solve else "branch()"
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
            f"{_component_name(resolved)}"
        )
    rows = None
    if population is not None:
        part = _driver._optimization_parts(tables.tree)[template_position]
        refusing = _refuses_injected_rows(part)
        if refusing is not None:
            _refuse(
                template_position,
                f"the component at {refusing} declares "
                "population.accepts_injected_rows=False or "
                "accepts_population_change=False, so a copy cannot start "
                "from the rows of its caller",
                "optimization_takes_no_rows",
            )
        rows = _start_rows(population, resolved, template_position, part)
    outer_problems = _driver.position_problems(tables.tree, tables.optimization.problem)
    enclosing = (
        *_driver._enclosing_problems(tables.tree, template_position, outer_problems),
        *tables.enclosing,
    )
    # A refused copy is undone alone, because its caller may catch the error.
    created = _driver._TrialJournal()
    hooks = _driver._RoleHooks(
        allocator=run.allocator,
        trace=run.hooks.trace,
        journal=created,
    )
    store = _driver._BindingStore(
        hooks=hooks,
        settings=_setting_above_copy(tables.store.settings, template_position),
    )
    copied, tree, problems = _copy_template(
        template,
        outer_problems,
        resolved,
        template_position,
        store=store,
        without_initializer=rows is not None,
        caller_enclosing=enclosing,
    )
    given = _shared_values(shared)
    if given:
        held = _shared_values(getattr(copied, "_shared_values", None))
        for name in given:
            if name not in held:
                _refuse(
                    template_position,
                    f"{method} gives the shared value {name!r}, and the template "
                    f"has no start value for it; the template has {sorted(held)}",
                    "unknown_shared_value",
                )
        copied._shared_values = {**held, **given}
        object.__setattr__(copied, "_branch_shared_override", True)
    if solve and not _solve_can_finish(copied):
        raise ConfigurationError(
            f"{template_position}: a solve() copy needs a termination condition; "
            "give the template a termination or step the copy with branch()"
        )
    _driver._check_initial_budgets(tree, problems, decided_only=False)
    seed = _branch_seed(
        tables.streams.entropy,
        caller_position=owner.position,
        step=owner.step_index,
        template_position=template_position,
        key=key,
        common=common,
    )
    streams = _RandomStreams(seed)
    ledger = run.ledger
    if evaluator is not None:
        limits = _read_evaluation_limits(evaluator)
        ledger = _EvaluationLedger(
            cast(Evaluator, evaluator),
            resolved,
            namespace=(
                f"{run.ledger.namespace}-branch-{owner.position}-"
                f"{owner.step_index}-{template_position}-{key!r}"
            ),
            max_pending=limits.max_pending,
            max_reserved_fe=limits.max_reserved_fe,
            max_reserved_cost=limits.max_reserved_cost,
            timeout=limits.timeout,
            retry_limit=limits.retry_limit,
            on_failure=limits.on_failure,
            counts=run._problem_counts,
            total_count=run._total_count,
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
        call_key=key,
        call_step=run.optimization.step_index,
        copy_path=(
            tables.copy_path,
            owner.position,
            owner.step_index,
            template_position,
            key,
        ),
    )
    branch_tables.problems_checked = True
    completion, _refill, failure = _driver._mode_facts(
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
            refill=False,
            record=run._record.get(template_position, ()),
        )
        if rows is not None:
            target = branch_tables.optimization.published.population
            _check_start_rows(rows, target.schema, template_position)
            if getattr(rows, "_run_token", None) is not run._run_token:
                if "id" in rows.schema:
                    incoming = np.asarray(rows.get_array("id"), dtype=np.int64)
                    real = incoming[incoming != -1]
                    if len(real) != len(np.unique(real)):
                        raise ValidationError(
                            "a starting population cannot carry duplicate candidate ids"
                        )
                rows = rows.extract(np.arange(len(rows), dtype=np.intp))
                if "id" in rows.schema:
                    rows._data["id"][:] = run.allocator.allocate(len(rows))
                    rows._load_present_ids()
            if "g" in rows.schema and "cv" in rows.schema:
                from saealib.execution._violation_values import (
                    derived_cv_columns,
                    rederive_collection_cv,
                )

                rederive_collection_cv(
                    rows,
                    constraints=resolved.constraints,
                    aggregator=getattr(copied, "violation_aggregator", None),
                    derived_columns=derived_cv_columns(tree.values()),
                )
            target._extend_internal(rows, preserve_ids=True)
            published = branch_tables.optimization.published
            for collection in (
                target,
                published.archive,
                published.pareto_archive,
                published.evaluations,
                *published.method_archives.values(),
            ):
                if collection is not None:
                    collection._refresh_in_bounds()
        for part in _driver._optimization_parts(tree).values():
            branch_tables._register_problem(part.root, problems[part.root])
    except BaseException:
        branch_tables._close()
        created.restore()
        raise
    run.open_attempt.journal.record_restore(created.restore)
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
    shared: Any = None,
) -> Any:
    copied, tables, owner = _create_branch(
        component,
        template,
        key=key,
        problem=problem,
        evaluator=evaluator,
        common=common,
        population=population,
        solve=solve,
        shared=shared,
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
