"""High-level API: minimize / maximize functions."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._migration import _wrap_keyword_member_check
from saealib.acquisition.base import AcquisitionFunction
from saealib.callback import GenerationStartEvent, logging_generation
from saealib.component.base import Component
from saealib.component.tree import _instance_dictionary, _slot_values
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._composition_defaults import (
    _build_components_from_spec_static,
    _default_acquisition_spec,
    _strategy_accepts_slot,
)
from saealib.execution.optimizer import Optimizer
from saealib.initializer import LHS
from saealib.problem import Problem
from saealib.result import Result
from saealib.strategy._gb import GenerationBased
from saealib.strategy._ib import IndividualBased
from saealib.strategy._ps import PreSelection
from saealib.surrogate.manager import SurrogateManager
from saealib.termination import max_fe as max_fe_cond

if TYPE_CHECKING:
    from pathlib import Path

    from saealib.algorithm.base import Algorithm
    from saealib.strategy.base import OptimizationStrategy
    from saealib.surrogate.base import Surrogate
    from saealib.termination import Termination, TerminationCondition


# Sentinel distinguishing "argument omitted" (defer to Optimizer's own
# default resolution) from an explicit ``None`` passed by the caller.
class _UnsetType:
    def __repr__(self) -> str:
        return "UNSET"


_UNSET = _UnsetType()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_STRATEGY_REGISTRY_NAMES = {
    "ib": "strategy.IndividualBased",
    "gb": "strategy.GenerationBased",
    "ps": "strategy.PreSelection",
}


def _resolve_direction(
    direction: np.ndarray | list[str] | None,
    n_obj: int,
    default: float,
) -> np.ndarray:
    """Convert direction argument to a ±1 float array."""
    if direction is None:
        return np.full(n_obj, default)
    if isinstance(direction, np.ndarray):
        return direction
    _map = {"minimize": -1.0, "maximize": 1.0}
    try:
        return np.array([_map[d] for d in direction])
    except KeyError as e:
        raise ValidationError(
            f"Unknown direction {e}. Use 'minimize' or 'maximize'."
        ) from e


def _ensure_problem(
    func: Callable | Problem,
    dim: int | None,
    lb,
    ub,
    n_obj: int,
    direction: np.ndarray | list[str] | None,
    default_direction: float,
) -> Problem:
    """Return a Problem, building one from a callable if needed."""
    if isinstance(func, Problem):
        if direction is not None:
            raise ValidationError(
                "direction cannot be passed when func is a Problem; configure the "
                "Problem's own direction."
            )
        return func
    if dim is None or lb is None or ub is None:
        raise ValidationError("dim, lb, and ub are required when func is a callable.")
    direction_arr = _resolve_direction(direction, n_obj, default=default_direction)
    return Problem(
        func=func, dim=dim, n_obj=n_obj, direction=direction_arr, lb=lb, ub=ub
    )


def _resolve_algorithm(
    algorithm: str | Algorithm, preset: dict, problem: Problem
) -> Algorithm:
    if isinstance(algorithm, str):
        from saealib.registry import _inject_params, build, get

        name = algorithm.upper()
        if name not in ("GA", "PSO"):
            raise ValidationError(
                f"Unknown algorithm: {algorithm!r}. "
                "Use 'GA', 'PSO', or an algorithm.Algorithm instance."
            )
        type_name = f"algorithm.{name}"
        spec = preset.get("algorithm")
        if isinstance(spec, dict) and spec.get("type") == type_name:
            return build(_inject_params(spec, dim=problem.dim))
        return get(type_name)()
    return algorithm


def _resolve_surrogate(
    surrogate: str | Surrogate | SurrogateManager | None,
    problem: Problem,
    preset: dict,
) -> tuple[SurrogateManager, AcquisitionFunction | None]:
    if surrogate is None:
        raise ValidationError(
            "surrogate=None is not supported. "
            "Use 'rbf' or a surrogate.Surrogate/"
            "surrogate.manager.SurrogateManager instance."
        )
    if isinstance(surrogate, SurrogateManager):
        from saealib.registry import build

        acquisition = build(_default_acquisition_spec(type(surrogate)))
        return surrogate, acquisition
    if isinstance(surrogate, str):
        if surrogate.lower() == "rbf":
            return _build_components_from_spec_static(
                preset["surrogate_manager"],
                problem.dim,
                problem=problem,
                default=True,
            )
        raise ValidationError(
            f"Unknown surrogate: {surrogate!r}. "
            "Use 'rbf' or a surrogate.Surrogate/"
            "surrogate.manager.SurrogateManager instance."
        )
    return _build_components_from_spec_static(
        preset["surrogate_manager"],
        problem.dim,
        surrogate=surrogate,
        problem=problem,
        default=True,
    )


def _resolve_strategy(
    strategy: str | OptimizationStrategy | None,
    pop_size: int,
    preset: dict,
    problem: Problem,
) -> OptimizationStrategy | None:
    if not isinstance(strategy, str):
        return strategy
    name = strategy.lower()
    type_name = _STRATEGY_REGISTRY_NAMES.get(name)
    if type_name is None:
        raise ValidationError(
            f"Unknown strategy: {strategy!r}. "
            "Use 'ib', 'gb', 'ps', or a strategy.OptimizationStrategy instance."
        )
    spec = preset.get("strategy")
    if isinstance(spec, dict) and spec.get("type") == type_name:
        from saealib.registry import _inject_params, build

        return build(_inject_params(spec, dim=problem.dim))
    if name == "ib":
        return IndividualBased()
    if name == "gb":
        return GenerationBased(gen_ctrl=5)
    if name == "ps":
        n_select = max(1, pop_size // 10)
        return PreSelection(n_candidates=pop_size, n_select=n_select)


def _driven_strategy_children(strategy: Component) -> Mapping[str, Any]:
    attributes, _ = _instance_dictionary(strategy)
    values: dict[str, Any] = dict(attributes or {})
    for name, value in _slot_values(strategy).items():
        values.setdefault(name, value)
    children: dict[str, Any] = {}
    for name, value in values.items():
        if type(name) is not str or not name.isidentifier():
            continue
        if isinstance(value, Component):
            children[name] = value
    return children


def _strategy_children(strategy: Any) -> Mapping[str, Any]:
    if isinstance(strategy, Component):
        return _driven_strategy_children(strategy)
    children = getattr(strategy, "children", None)
    return children if isinstance(children, Mapping) else {}


def _default_strategy(bundled_preset: dict, problem: Problem) -> Any:
    from saealib.registry import _inject_params, build

    spec = bundled_preset.get("strategy")
    if isinstance(spec, dict):
        return build(_inject_params(spec, dim=problem.dim))
    return IndividualBased()


def _run(
    problem: Problem,
    algorithm: str | Algorithm | None,
    surrogate: str | Surrogate | SurrogateManager | None,
    strategy: str | OptimizationStrategy | None,
    max_fe: int | None,
    pop_size: int | None,
    seed: int | None,
    verbose: bool,
    preset: str | Path | dict | None,
    record: Sequence[str] | Mapping[str | re.Pattern[str], Sequence[str]] | None,
    evaluator: Any,
    termination: Termination | TerminationCondition | Callable | None,
    comparator: Any = None,
    repair: Any = None,
    violation_aggregator: Any = None,
    transform: Mapping[str, Any] | None = None,
) -> Result:
    dim = problem.dim
    if pop_size is not None:
        pop_size = _positive_int("pop_size", pop_size)

    from saealib._defaults._builtin import _default_composition
    from saealib._defaults._presets import (
        _PRESET_TOP_LEVEL_KEYS,
        _bind_preset_optimizer,
        _load_preset_kwargs,
        _read_nested,
    )

    termination_given = termination is not _UNSET and termination is not None
    if max_fe is not None and termination_given:
        raise ValidationError(
            "max_fe and termination cannot both be given; pass one of them."
        )

    algorithm_given = algorithm is not _UNSET and algorithm is not None
    surrogate_given = surrogate is not _UNSET
    strategy_given = strategy is not _UNSET and strategy is not None

    nested = _read_nested(preset) if preset is not None else {}
    if "optimizer" in nested:
        given = tuple(
            name
            for name, is_given in (
                ("algorithm", algorithm_given),
                ("surrogate", surrogate_given),
                ("strategy", strategy_given),
                ("pop_size", pop_size is not None),
                ("max_fe", max_fe is not None),
                ("termination", termination_given),
            )
            if is_given
        )
        opt = _bind_preset_optimizer(problem, nested["optimizer"], given)
    else:
        loaded: dict[str, Any] = (
            _load_preset_kwargs(nested) if preset is not None else {}
        )

        if "termination" in loaded and (max_fe is not None or termination_given):
            which = "max_fe" if max_fe is not None else "termination"
            raise ValidationError(
                f"preset provides 'termination' and {which} was also given; "
                "pass one of them."
            )
        if "initializer" in loaded and pop_size is not None:
            raise ValidationError(
                "preset provides 'initializer' and pop_size was also given; "
                "pass one of them."
            )
        if "strategy" in loaded and strategy_given:
            raise ValidationError(
                "preset provides 'strategy' and strategy was also given; "
                "pass one of them."
            )
        for key, value in (
            ("comparator", comparator),
            ("repair", repair),
            ("violation_aggregator", violation_aggregator),
        ):
            if key in loaded and value is not None:
                raise ValidationError(
                    f"preset provides '{key}' and {key} was also given; "
                    "pass one of them."
                )

        bundled_preset = _default_composition()

        strategy_in_preset = "strategy" in loaded
        strategy_value: Any = loaded.get("strategy") if strategy_in_preset else None
        if strategy_given:
            strategy_value = _resolve_strategy(
                strategy,
                pop_size if pop_size is not None else 4 * dim,
                bundled_preset,
                problem,
            )
        elif not strategy_in_preset and (algorithm_given or surrogate_given):
            strategy_value = _default_strategy(bundled_preset, problem)

        if (algorithm_given or surrogate_given) and strategy_value is None:
            which = "algorithm" if algorithm_given else "surrogate"
            source = (
                "preset 'strategy' is None"
                if strategy_in_preset
                else "strategy is None"
            )
            raise ValidationError(
                f"{which} was given but {source}; pass a strategy or drop {which}."
            )

        children = _strategy_children(strategy_value)
        placement: dict[str, Any] = {}
        if algorithm_given:
            placement["algorithm"] = _resolve_algorithm(
                algorithm, bundled_preset, problem
            )
        if surrogate_given:
            manager, acquisition = _resolve_surrogate(
                surrogate, problem, bundled_preset
            )
            placement["surrogate"] = manager
            if (
                acquisition is not None
                and "acquisition" not in children
                and _strategy_accepts_slot(strategy_value, "acquisition")
            ):
                placement["acquisition"] = acquisition

        optimizer_kwargs: dict[str, Any] = {}
        for key in _PRESET_TOP_LEVEL_KEYS:
            if key in loaded:
                optimizer_kwargs[key] = loaded[key]
        if comparator is not None:
            optimizer_kwargs["comparator"] = comparator
        if repair is not None:
            optimizer_kwargs["repair"] = repair
        if violation_aggregator is not None:
            optimizer_kwargs["violation_aggregator"] = violation_aggregator
        if strategy_given or placement:
            optimizer_kwargs["strategy"] = strategy_value
        optimizer_kwargs.update(placement)
        if pop_size is not None:
            optimizer_kwargs["initializer"] = LHS(max(5 * dim, pop_size), pop_size)
        if max_fe is not None:
            optimizer_kwargs["termination"] = max_fe_cond(max_fe)
        elif termination_given:
            optimizer_kwargs["termination"] = termination

        try:
            opt = Optimizer(problem, **optimizer_kwargs)
        except ConfigurationError as error:
            raise ValidationError(str(error)) from error
    if transform is not None:
        if not isinstance(transform, Mapping) or not set(transform) <= {"x", "f"}:
            raise ValidationError(
                "transform must be a dict with the keys 'x' and 'f', such as "
                f"{{'x': None}}, got {transform!r}"
            )
        opt.with_transform(**transform)
    with opt.create_runtime(
        seed=seed,
        evaluator=evaluator,
        record=record,
    ) as runtime:
        if not verbose:
            runtime.callbacks.unregister(GenerationStartEvent, logging_generation)
        runtime.run()
        return runtime.result()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def minimize(
    func: Callable | Problem,
    algorithm: str | Algorithm | None = _UNSET,  # type: ignore  # sentinel default
    *,
    dim: int | None = None,
    lb=None,
    ub=None,
    n_obj: int = 1,
    direction: np.ndarray | list[str] | None = None,
    surrogate: str | Surrogate | SurrogateManager | None = _UNSET,  # type: ignore
    strategy: str | OptimizationStrategy | None = _UNSET,  # type: ignore
    preset: str | Path | dict | None = None,
    max_fe: int | None = None,
    pop_size: int | None = None,
    seed: int | None = None,
    record: Sequence[str] | Mapping[str | re.Pattern[str], Sequence[str]] | None = None,
    evaluator: Any = None,
    termination: Termination | TerminationCondition | Callable | None = _UNSET,  # type: ignore
    comparator: Any = None,
    repair: Any = None,
    violation_aggregator: Any = None,
    transform: Mapping[str, Any] | None = None,
    fidelity: Any = _UNSET,
    verbose: bool = True,
) -> Result:
    """Run surrogate-assisted minimization.

    Parameters
    ----------
    func : callable or Problem
        Objective function ``f(x) -> float | array``, or a fully configured
        :class:`Problem` instance (in which case ``dim``, ``lb``, ``ub``, and
        ``n_obj`` are ignored; its own ``direction`` is respected, and passing
        ``direction`` is invalid).
    algorithm : str, Algorithm, or None
        ``'GA'``, ``'PSO'``, or an :class:`Algorithm` instance. If omitted,
        the library's bundled default preset resolves it (currently GA with
        BLX-alpha crossover and uniform mutation).
    dim : int, optional
        Number of design variables. Required when *func* is a callable.
    lb : array-like, optional
        Lower bounds of length *dim*. Required when *func* is a callable.
    ub : array-like, optional
        Upper bounds of length *dim*. Required when *func* is a callable.
    n_obj : int
        Number of objectives. Ignored when *func* is a :class:`Problem`. Default: 1.
    direction : np.ndarray, list[str], or None
        Optimization direction per objective. Each element is ``-1``/``"minimize"``
        (minimize) or ``+1``/``"maximize"`` (maximize). Default: all minimize for
        callable objectives. A :class:`Problem` uses its own direction.
    surrogate : str, Surrogate, SurrogateManager, or None
        ``'rbf'``, a :class:`Surrogate`, or a :class:`SurrogateManager`. If
        omitted, the library's bundled default preset resolves it (currently
        an RBF surrogate with mean-prediction acquisition). Passing ``None``
        explicitly is not supported and raises :class:`ValidationError`.
    strategy : str, OptimizationStrategy, or None
        ``'ib'``, ``'gb'``, ``'ps'``, or an :class:`OptimizationStrategy`. If
        omitted, the library's bundled default preset resolves it (currently
        individual-based).
    preset : str, Path, dict, or None, optional
        A preset (YAML file path or dict) providing component configuration.
        See :func:`saealib.load_preset`. Passing a preset key
        together with an explicit argument for the same part is an error.
    max_fe : int or None
        Soft limit on true function evaluations, as the termination
        ``max_fe(max_fe)`` checked between steps. A step that has begun is
        finished and can exceed the limit, and all initial candidates are
        evaluated even when there are more than ``max_fe``. This is not a hard
        budget: set ``Problem.hard_max_fe`` for a strict limit that is never
        exceeded. Cannot be combined with ``termination`` or a preset
        ``termination``.
    pop_size : int or None
        Population size. Uses an :class:`LHS` sized for the
        population and authoritative archive when given.
    seed : int or None
        Random seed of the run's stream table.
    record : sequence of str, mapping, or None
        Execution history tables to record. ``None`` keeps the default
        summary history for the outermost optimization; ``()`` records nothing.
        A sequence records the outermost optimization only. A mapping maps
        optimization position strings (as shown by ``Optimizer.describe()``) or
        ``re.compile(...)`` patterns matched against the whole position to
        table sequences; the first matching key wins, and a key no
        optimization uses is an error listing the optimization positions.
        Include ``"evaluation"`` to record every true evaluation result.
    evaluator : Evaluator or None
        Evaluator the run submits to. ``None`` uses a serial evaluator.
    termination : Termination, TerminationCondition, callable, or None
        Stopping condition. ``None`` means omitted, so the default stop
        condition applies. Cannot be combined with ``max_fe`` or a preset
        ``termination``.
    comparator : Comparator or None
        Comparator the run ranks solutions with. ``None`` chooses one from the
        problem's objective count and direction.
    repair : Repair, sequence of Repair, or None
        Repair parts applied in order to each candidate before clipping and
        rounding; ``None`` applies the projection alone.
    violation_aggregator : ViolationAggregator, callable, or None
        Aggregation of per-constraint violations into one value per row.  The
        callable receives ``(violations, x, g)``; ``None`` uses the default sum.
    transform : dict or None
        What :meth:`Optimizer.with_transform` is given: ``{"x": steps}`` for the
        variables, ``{"f": steps}`` for the objectives, or both. ``{"x": None}``
        keeps the variables in the units of the problem.
    verbose : bool
        If ``True``, keep the per-generation log handler registered; output
        appears only when the program configures ``logging`` for INFO level.
        If ``False``, unregister the handler. Default: ``True``.

    Returns
    -------
    Result

    Examples
    --------
    >>> from saealib import minimize
    >>> import numpy as np
    >>> result = minimize(lambda x: np.sum(x**2), dim=5, lb=[-5]*5, ub=[5]*5,
    ...                   max_fe=500, seed=0, verbose=False)
    >>> result.x, result.f
    """
    if fidelity is not _UNSET:
        raise ValidationError(
            "fidelity= is not accepted; pass one objective function and use "
            "evaluation_planner.EvaluationPlan for evaluation requests"
        )
    problem = _ensure_problem(
        func, dim, lb, ub, n_obj, direction, default_direction=-1.0
    )
    return _run(
        problem,
        algorithm,
        surrogate,
        strategy,
        max_fe,
        pop_size,
        seed,
        verbose,
        preset,
        record,
        evaluator,
        termination,
        comparator,
        repair,
        violation_aggregator,
        transform,
    )


def maximize(
    func: Callable | Problem,
    algorithm: str | Algorithm | None = _UNSET,  # type: ignore  # sentinel default
    *,
    dim: int | None = None,
    lb=None,
    ub=None,
    n_obj: int = 1,
    direction: np.ndarray | list[str] | None = None,
    surrogate: str | Surrogate | SurrogateManager | None = _UNSET,  # type: ignore
    strategy: str | OptimizationStrategy | None = _UNSET,  # type: ignore
    preset: str | Path | dict | None = None,
    max_fe: int | None = None,
    pop_size: int | None = None,
    seed: int | None = None,
    record: Sequence[str] | Mapping[str | re.Pattern[str], Sequence[str]] | None = None,
    evaluator: Any = None,
    termination: Termination | TerminationCondition | Callable | None = _UNSET,  # type: ignore
    comparator: Any = None,
    repair: Any = None,
    violation_aggregator: Any = None,
    transform: Mapping[str, Any] | None = None,
    fidelity: Any = _UNSET,
    verbose: bool = True,
) -> Result:
    """Run surrogate-assisted maximization.

    Identical to :func:`minimize` except that all objectives are maximized
    (``direction = +1``) for callable objectives. When a :class:`Problem` is
    passed, its own direction is respected.

    Parameters
    ----------
    func : callable or Problem
        Objective function ``f(x) -> float | array``, or a fully configured
        :class:`Problem` instance (in which case ``dim``, ``lb``, ``ub``, and
        ``n_obj`` are ignored; its own ``direction`` is respected, and passing
        ``direction`` is invalid).
    algorithm : str, Algorithm, or None
        ``'GA'``, ``'PSO'``, or an :class:`Algorithm` instance. If omitted,
        the library's bundled default preset resolves it (currently GA with
        BLX-alpha crossover and uniform mutation).
    dim : int, optional
        Number of design variables. Required when *func* is a callable.
    lb : array-like, optional
        Lower bounds of length *dim*. Required when *func* is a callable.
    ub : array-like, optional
        Upper bounds of length *dim*. Required when *func* is a callable.
    n_obj : int
        Number of objectives. Ignored when *func* is a :class:`Problem`. Default: 1.
    direction : np.ndarray, list[str], or None
        Optimization direction per objective. Each element is ``-1``/``"minimize"``
        (minimize) or ``+1``/``"maximize"`` (maximize). Default: all maximize for
        callable objectives. A :class:`Problem` uses its own direction.
    surrogate : str, Surrogate, SurrogateManager, or None
        ``'rbf'``, a :class:`Surrogate`, or a :class:`SurrogateManager`. If
        omitted, the library's bundled default preset resolves it (currently
        an RBF surrogate with mean-prediction acquisition). Passing ``None``
        explicitly is not supported and raises :class:`ValidationError`.
    strategy : str, OptimizationStrategy, or None
        ``'ib'``, ``'gb'``, ``'ps'``, or an :class:`OptimizationStrategy`. If
        omitted, the library's bundled default preset resolves it (currently
        individual-based).
    preset : str, Path, dict, or None, optional
        A preset (YAML file path or dict) providing component configuration.
        See :func:`saealib.load_preset`. Passing a preset key
        together with an explicit argument for the same part is an error.
    max_fe : int or None
        Soft limit on true function evaluations, as the termination
        ``max_fe(max_fe)`` checked between steps. A step that has begun is
        finished and can exceed the limit, and all initial candidates are
        evaluated even when there are more than ``max_fe``. This is not a hard
        budget: set ``Problem.hard_max_fe`` for a strict limit that is never
        exceeded. Cannot be combined with ``termination`` or a preset
        ``termination``.
    pop_size : int or None
        Population size. Uses an :class:`LHS` sized for the
        population and authoritative archive when given.
    seed : int or None
        Random seed of the run's stream table.
    record : sequence of str, mapping, or None
        Execution history tables to record. ``None`` keeps the default
        summary history for the outermost optimization; ``()`` records nothing.
        A sequence records the outermost optimization only. A mapping maps
        optimization position strings (as shown by ``Optimizer.describe()``) or
        ``re.compile(...)`` patterns matched against the whole position to
        table sequences; the first matching key wins, and a key no
        optimization uses is an error listing the optimization positions.
        Include ``"evaluation"`` to record every true evaluation result.
    evaluator : Evaluator or None
        Evaluator the run submits to. ``None`` uses a serial evaluator.
    termination : Termination, TerminationCondition, callable, or None
        Stopping condition. ``None`` means omitted, so the default stop
        condition applies. Cannot be combined with ``max_fe`` or a preset
        ``termination``.
    comparator : Comparator or None
        Comparator the run ranks solutions with. ``None`` chooses one from the
        problem's objective count and direction.
    repair : Repair, sequence of Repair, or None
        Repair parts applied in order to each candidate before clipping and
        rounding; ``None`` applies the projection alone.
    violation_aggregator : ViolationAggregator, callable, or None
        Aggregation of per-constraint violations into one value per row.  The
        callable receives ``(violations, x, g)``; ``None`` uses the default sum.
    transform : dict or None
        What :meth:`Optimizer.with_transform` is given: ``{"x": steps}`` for the
        variables, ``{"f": steps}`` for the objectives, or both. ``{"x": None}``
        keeps the variables in the units of the problem.
    verbose : bool
        If ``True``, keep the per-generation log handler registered; output
        appears only when the program configures ``logging`` for INFO level.
        If ``False``, unregister the handler. Default: ``True``.

    Returns
    -------
    Result

    Examples
    --------
    >>> from saealib import maximize
    >>> import numpy as np
    >>> result = maximize(lambda x: -np.sum(x**2) + 10, dim=5, lb=[-5]*5, ub=[5]*5,
    ...                   max_fe=500, seed=0, verbose=False)
    >>> result.x, result.f
    """
    if fidelity is not _UNSET:
        raise ValidationError(
            "fidelity= is not accepted; pass one objective function and use "
            "evaluation_planner.EvaluationPlan for evaluation requests"
        )
    problem = _ensure_problem(
        func, dim, lb, ub, n_obj, direction, default_direction=+1.0
    )
    return _run(
        problem,
        algorithm,
        surrogate,
        strategy,
        max_fe,
        pop_size,
        seed,
        verbose,
        preset,
        record,
        evaluator,
        termination,
        comparator,
        repair,
        violation_aggregator,
        transform,
    )


minimize = _wrap_keyword_member_check(minimize, scope="record_option", owner="minimize")
maximize = _wrap_keyword_member_check(maximize, scope="record_option", owner="maximize")
