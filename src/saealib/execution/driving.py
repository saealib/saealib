"""The contracts between the runtime, an optimizer, and a strategy.

A driven run has one root component that carries the *optimization* role: the
runtime calls it once per step with the working population, archive and Pareto
archive, and reads the two values it derives from its strategy (``completion``
and ``refill``).  The collections the run publishes belong to that node: the
runtime holds them for it, copies them for a trial, and swaps the trial's copies
in when the step publishes, so a role receives the trial's working copies as
arguments and publication runs no component code.  The root manages one
optimization.  An *optimizer* holds an *initializer*,
which produces the candidates of step 0, and a *strategy*, which describes one
generation's flow: ``propose`` and ``apply_results``.  The optimizer and the
strategy are ordinary components: they are placed in the component tree, get a
random stream and a position of their own, and a change to one is applied at the
commit point like a change to any other component.

The values here are plain frozen data: the runtime reads them and the components
build them.  They are internal to the runtime and are not exported from the
package.
"""

from __future__ import annotations

import enum
import numbers
import re
import warnings
import weakref
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from saealib.comparator import Comparator
from saealib.component.base import Component, _suspended_role_context
from saealib.component.position import Position
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.tree import _instance_dictionary, _slot_values
from saealib.diagnostics import Diagnostic, Severity
from saealib.evaluation_planner import (
    FidelityPromotion,
    RepeatedEvaluation,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._active import _current_optimization
from saealib.execution._archive_rows import (
    _STANDARD_COLUMNS,
    _validate_true_provenance,
    add_owner_rows,
    append_archive_rows,
)
from saealib.execution._ledger import EvaluationPlan
from saealib.execution.observation import OptimizationState, _StopPredicate
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    OBJECTIVE_SOURCE_COLUMN,
    TRUE,
    UNKNOWN_SOURCE_CODE,
    _set_constraints_true,
    _set_objectives_true,
)
from saealib.population import DenseVectorBatch, Population
from saealib.population.genome import genome_value
from saealib.population.population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
    _in_bounds_rows,
)
from saealib.registry import register
from saealib.termination import Termination
from saealib.variables import CategoricalVariable, IntegerVariable

if TYPE_CHECKING:
    from saealib.execution.runtime import Runtime
    from saealib.problem import Problem
    from saealib.problem.view import ProblemView

_OMITTED: Any = object()

_OPTIMIZER_RUNTIMES: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[Any]] = (
    weakref.WeakKeyDictionary()
)


def _bind_optimizer_runtime(component: Any, runtime: Any) -> None:
    """Remember the set of tables an optimizer component lives in."""
    _OPTIMIZER_RUNTIMES[component] = weakref.ref(runtime)


def _optimizer_runtime(component: Any) -> Any:
    """Return the tables an optimizer component lives in, or refuse it."""
    reference = _OPTIMIZER_RUNTIMES.get(component)
    runtime = None if reference is None else reference()
    if runtime is None or getattr(runtime, "closed", False):
        raise ConfigurationError(
            f"{type(component).__name__} is not bound to a run, or the step "
            "that created its branch is over",
            code="component_unbound",
        )
    return runtime


__all__ = [
    "Optimizer",
    "Progress",
    "Proposal",
    "ProposalResults",
    "StepStatus",
]


@dataclass(frozen=True, kw_only=True)
class Proposal:
    """The work one step asks the runtime to do.

    Attributes
    ----------
    candidates : Population
        Candidates the step produced; the plan refers to their candidate IDs.
    plan : EvaluationPlan
        Evaluation requests of the step, empty when nothing is evaluated.
    predictions : object
        Value the component returns unchanged with the results.
    plan_state : object
        Portable plan state the component returns unchanged with the results.
    generations : int
        Generations the step advances the run by.  A component that runs
        several generations inside one step reports all of them: a strategy
        that runs ``gen_ctrl`` surrogate generations and one true generation
        per step returns ``gen_ctrl + 1``.  Step 0 counts nothing.
    scores : object
        Acquisition scores the proposal's candidates were ranked by, or
        ``None`` when no acquisition scored them.
    """

    candidates: Population
    plan: EvaluationPlan = field(default_factory=EvaluationPlan)
    predictions: Any = None
    plan_state: Any = None
    generations: int = 1
    scores: Any = None

    def __post_init__(self) -> None:
        value = self.generations
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValidationError(
                f"the proposal's generations must be a non-negative integer, not "
                f"{value!r}"
            )
        if value < 0:
            raise ValidationError(
                f"the proposal's generations must be non-negative, not {value!r}"
            )
        object.__setattr__(self, "generations", int(value))


@dataclass(frozen=True, kw_only=True)
class Progress:
    """Counters of an optimization.

    ``Component.progress`` builds a fresh value on every read, with the
    counters as they stand at that moment.

    Attributes
    ----------
    step : int
        Step number; step 0 runs the optimizer's ``initialize``.
    fe : int
        Rows charged for submitted evaluations, including rows still in flight
        with asynchronous evaluation and rows that arrived earlier in the same
        step when the run refills.
    decision_count : int
        Evaluated plans the run published.
    gen : int
        Finished generations.
    max_fe : int
        Smallest evaluation bound known from the termination and the problem
        chain.  Reading it raises ``ConfigurationError`` with code
        ``unknown_max_fe`` when the bound is unknown.
    ratio : float
        ``min(1, fe / max_fe)``, or ``1`` when ``max_fe`` is 0.  Reading it
        raises ``unknown_max_fe`` when the bound is unknown.
    """

    step: int
    fe: int
    decision_count: int
    gen: int
    _max_fe: int | None = None
    _access_component: Any = field(default=None, compare=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_access_component"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattribute__(self, name: str) -> Any:
        if name in (
            "step",
            "fe",
            "gen",
            "decision_count",
            "max_fe",
            "ratio",
        ):
            component = object.__getattribute__(self, "_access_component")
            if component is not None:
                from saealib.component.base import _ACTIVE_ROLE

                frame = _ACTIVE_ROLE.get()
                if frame is not None and frame.owns(component):
                    from saealib.component._access import require_read

                    require_read(component, f"progress.{name}")
        return object.__getattribute__(self, name)

    @property
    def max_fe(self) -> int:
        """Return the known evaluation bound, or refuse an unknown one."""
        value = object.__getattribute__(self, "_max_fe")
        if value is None:
            raise ConfigurationError(
                "max_fe is unknown: add max_fe(...) to the termination, set "
                "hard_max_fe on the problem, or pass max_fe= to standalone(...); "
                "declare reads = ('progress.max_fe',) on the component to have "
                "this checked before the run",
                code="unknown_max_fe",
            )
        return value

    @property
    def ratio(self) -> float:
        """Return the share of the evaluation bound already charged."""
        total = object.__getattribute__(self, "_max_fe")
        if total is None:
            raise ConfigurationError(
                "max_fe is unknown: add max_fe(...) to the termination, set "
                "hard_max_fe on the problem, or pass max_fe= to standalone(...); "
                "declare reads = ('progress.max_fe',) on the component to have "
                "this checked before the run",
                code="unknown_max_fe",
            )
        if total == 0:
            return 1.0
        return min(1.0, object.__getattribute__(self, "fe") / total)


@dataclass(frozen=True, kw_only=True)
class ProposalResults:
    """What the runtime delivers to ``apply_results``.

    Attributes
    ----------
    candidates : Population
        The proposal's population with the true values that arrived written
        into its rows.
    predictions : object
        Predictions the proposal carried.
    plan_state : object
        Plan state the proposal carried.
    evaluated : numpy.ndarray
        One bool per candidate row, true when the row holds a valid true value.
    arrived : numpy.ndarray
        One bool per candidate row, true when the row's value came in this
        delivery.
    final : bool
        Whether this delivery is the last one of the plan.
    """

    candidates: Population
    predictions: Any
    plan_state: Any
    evaluated: Any
    arrived: Any
    final: bool


class StepStatus(enum.Enum):
    """Outcome of one :meth:`_Runtime.step` call.

    Attributes
    ----------
    ADVANCED : str
        A step was published and the next step can run.
    WAITING : str
        The trial stays open; the next call continues collecting its results.
    FINISHED : str
        The run published its last step or has nothing left to do.
    """

    ADVANCED = "advanced"
    WAITING = "waiting"
    FINISHED = "finished"


def _declare_required_comparator(optimizer: Any) -> None:
    """Declare the comparator slot required on an optimizer that placed one."""
    records = getattr(optimizer, "_required_children", ())
    if not isinstance(records, (tuple, list)) or not all(
        isinstance(item, str) for item in records
    ):
        return
    if "comparator" not in records:
        optimizer._required_children = (*records, "comparator")


def _written_comparator_parameters(component: Any) -> dict[str, Any]:
    """Return the published values of settable parameters written to a comparator."""
    names = getattr(component, "_written_parameters", ())
    return {name: getattr(component, name) for name in names}


def _termination_slot_value(value: Any) -> Any:
    """Return the component a termination slot holds, wrapping a plain callable."""
    if value is not None and not isinstance(value, Component) and callable(value):
        value = Termination(value)
    _StopPredicate(value)
    return value


def _set_comparator_default_provenance(
    optimizer: Any, problem: Problem, selected: Any
) -> None:
    """Record the framework-default provenance report of a chosen comparator."""
    existing = tuple(
        record
        for record in getattr(optimizer, "_default_component_provenance", ())
        if not (
            isinstance(record, tuple) and len(record) == 4 and record[0] == "comparator"
        )
    )
    object.__setattr__(
        optimizer,
        "_default_component_provenance",
        (
            *existing,
            (
                "comparator",
                "framework default",
                "Selected from the number of objectives: n_obj = "
                f"{problem.n_obj} uses {type(selected).__name__}.",
                id(optimizer.comparator),
            ),
        ),
    )


@register()
class Optimizer(Component):
    """One optimization, managed: the root of a driven run.

    The optimizer holds the initializer that produces the candidates of step 0,
    the strategy that describes one generation's flow, and the condition the run
    stops on.  A subclass may replace any of them, or override the four role
    methods.  One that has no strategy passes ``None`` for it and declares
    ``_required_children = ()``; without that declaration a missing strategy is
    refused when the run starts.

    Parameters
    ----------
    problem : Problem or None, optional
        Problem this optimization solves.  ``None`` solves the problem of the
        enclosing optimization, or the problem of the run for the root.
    strategy : OptimizationStrategy or None, optional
        Component that describes one generation's flow.  ``None`` is for a
        component that implements the role methods itself and has no strategy.
    initializer : Initializer or None, optional
        Component that produces the candidates of step 0.  ``None`` starts the
        run from the population it is given, with nothing to evaluate.
    termination : TerminationCondition, Termination, callable, or None, optional
        Condition the run stops on, evaluated once per published observation
        while the run may still propose.  ``None`` never stops the run;
        :meth:`Component.solve` refuses a copy whose only stop condition is an
        explicit ``None``.  A plain callable is wrapped in
        ``Termination(callable)`` so the slot holds a component.  Replace the
        component at ``"termination"`` with ``ReplaceComponent`` or a pending
        write; a plain callable given at run time is refused and points to
        ``Termination(fn)``.  The change takes effect from the next
        observation the run consults, and an unusable component is refused at
        the commit point.
    comparator : Comparator or None, optional
        Comparator the run ranks the initial archive with.  The runtime places
        it at this node's ``comparator`` position before the first step; it
        ranks in the direction of the problem.  ``None`` chooses one from the
        problem's objective count, and a run of another problem chooses again.
    repair : Repair, sequence of Repair, or None, optional
        Repair parts applied in order to each candidate, followed by clipping
        to the bounds and rounding integer and categorical variables.  ``None``
        applies the projection alone.
    violation_aggregator : ViolationAggregator, callable, or None, optional
        Aggregation of per-constraint violations into one value per row.  The
        callable receives ``(violations, x, g)``: the non-negative per-constraint
        violation matrix, the solutions of those rows as the population stores
        them (the ``x`` column for vector genomes, the genome batch otherwise),
        and the raw constraint values.  ``None`` uses the default sum.
    shared : dict of str to object or None, optional
        Start values the components of this optimization read and write as
        ``self.shared``.  A value is a number, a string, ``None``, a numeric
        array, or a tuple of these; NumPy scalars become Python numbers, and
        arrays are copied on entry and handed out read-only.  Write a new array
        as ``self.shared["v"] = self.shared["v"] + 1``.  Every run, island, and
        copy starts from its own running values; these start values do not
        change, and with asynchronous evaluation the order of arrival decides
        the order of writes.

    Attributes
    ----------
    completion : str
        How the run delivers results, read from the strategy.
    refill : bool
        Whether the strategy lets a plan outlive its step, read from the
        strategy; the runtime combines it with its own pending limit.
    promotion_planner : bool
        Whether the configuration the optimizer's proposals are built from holds
        a promotion planner, read from the strategy subtree; the runtime refuses
        it only for a run that refills.
    comparator : Component or None
        Comparison component the runtime placed for this run, or ``None`` until
        a run prepared one.

    Notes
    -----
    Step 0 asks the initializer for candidates and evaluates the ones that do
    not carry an objective value yet in one request.  A candidate that already
    carries one stays in the proposal uncharged and outside the plan, and it is
    recorded in the archives the step is given through `_intake`.  The final
    delivery of the step ranks the working archive through the comparator and
    replaces the working population with the head of that order; a strategy
    receives results from the first generation on.

    The runtime holds the collections this node publishes and passes the trial's
    working copies to the role methods; the optimizer itself keeps no
    collection.
    """

    _required_children: ClassVar[tuple[str, ...]] = ("strategy",)
    reads = ("progress.step",)
    #: The slots that take one component and no container of components.
    _single_children: ClassVar[tuple[str, ...]] = (
        "strategy",
        "initializer",
        "comparator",
    )
    _optional_children: ClassVar[tuple[str, ...]] = (
        "strategy",
        "initializer",
        "termination",
        "comparator",
        "repair",
        "violation_aggregator",
    )
    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "termination": (
            "wrap a plain condition in Termination(fn) and replace the "
            "termination component with it (ReplaceComponent)"
        )
    }

    def __init__(
        self,
        problem: Problem | None = None,
        *,
        strategy: Any = _OMITTED,
        algorithm: Any = _OMITTED,
        surrogate: Any = _OMITTED,
        acquisition: Any = _OMITTED,
        initializer: Any = _OMITTED,
        termination: Any = _OMITTED,
        comparator: Comparator | None = None,
        repair: Any = None,
        violation_aggregator: Any = None,
        shared: Any = None,
    ) -> None:
        from saealib.component._shared import _shared_values
        from saealib.execution._bindings import _place_strategy_children
        from saealib.problem.constraint import (
            ViolationAggregator,
            _FunctionViolationAggregator,
        )
        from saealib.repair import Repair
        from saealib.repair.repair import _repair_parts

        if repair is None:
            repair_value = None
        elif isinstance(repair, Repair):
            repair_value = repair
        elif isinstance(repair, (list, tuple)):
            repair_value = _repair_parts(repair)
        else:
            raise ValidationError(
                "repair must be a Repair component or a sequence of them, not "
                f"{type(repair).__name__}"
            )

        omitted: set[str] = set()
        if strategy is _OMITTED:
            strategy = None
            omitted.add("strategy")
        if initializer is _OMITTED:
            initializer = None
            omitted.add("initializer")
        if termination is _OMITTED:
            termination = None
            omitted.add("termination")
        explicit_children: dict[str, Any] = {}
        if algorithm is not _OMITTED and algorithm is not None:
            explicit_children["algorithm"] = algorithm
        if surrogate is not _OMITTED and surrogate is not None:
            explicit_children["surrogate"] = surrogate
        if acquisition is not _OMITTED and acquisition is not None:
            explicit_children["acquisition"] = acquisition
        pending_children: dict[str, Any] = {}
        if explicit_children:
            if strategy is None:
                pending_children = dict(explicit_children)
            else:
                strategy, pending_children = _place_strategy_children(
                    strategy, explicit_children, problem=problem
                )
        self.strategy = strategy
        self.initializer = initializer
        self.termination = _termination_slot_value(termination)
        self._omitted_components = omitted
        self._pending_strategy_children = pending_children
        if violation_aggregator is None:
            aggregator_value = None
        elif isinstance(violation_aggregator, ViolationAggregator):
            aggregator_value = violation_aggregator
        elif callable(violation_aggregator):
            aggregator_value = _FunctionViolationAggregator(violation_aggregator)
        else:
            raise ValidationError(
                "violation_aggregator must be a ViolationAggregator or callable, "
                f"not {type(violation_aggregator).__name__}"
            )
        self.comparator: Any = comparator
        self.repair: Any = repair_value
        self.violation_aggregator: Any = aggregator_value
        self._requested_problem = problem
        self._shared_values = _shared_values(shared)

    @property
    def completion(self) -> Any:
        """Return how the run delivers results, as the strategy declares it."""
        if self.strategy is None:
            return "complete_batch"
        return self.strategy.completion

    @property
    def refill(self) -> bool:
        """Return whether the strategy lets a plan outlive its step."""
        if self.strategy is None:
            return False
        return bool(self.strategy.supports_async_refill)

    @property
    def promotion_planner(self) -> bool:
        """Return whether the proposals are built from a promotion planner."""
        if self.strategy is None:
            return False
        return _promotion_planner(self.strategy)

    @property
    def observation(self) -> OptimizationState:
        """Return this optimization's last published observation."""
        return _optimizer_runtime(self)._optimization_for_component(self).observation

    def create_runtime(
        self,
        *,
        seed: Any = None,
        evaluator: Any = None,
        history_channels: (
            Sequence[str] | Mapping[str | re.Pattern[str], Sequence[str]] | None
        ) = None,
        on_rejection: str = "continue",
    ) -> Runtime:
        """Return a runtime over a copy of this optimizer.

        Parameters
        ----------
        seed : int, sequence of int, or None, optional
            Seed of the run's stream table.
        evaluator : Evaluator or None, optional
            Evaluator the run submits to.  ``None`` uses a
            :class:`~saealib.evaluator.SerialEvaluator`.
        history_channels : sequence of str, mapping, or None, optional
            History channels to record.  ``None`` records ``"summary"`` for the
            outermost optimization; an empty sequence records nothing.  A
            sequence records the outermost optimization only.  A mapping maps
            optimization position strings (from :meth:`describe`) or
            ``re.compile(...)`` patterns matched with ``fullmatch`` to channel
            sequences; the first key in mapping order wins, and an unmatched key
            is an error listing the optimization positions.  A ``branch`` or
            ``solve`` copy takes the channels of the key matching its position.
        on_rejection : {"continue", "stop"}, optional
            Whether a refused run-time configuration change warns or raises
            :class:`~saealib.exceptions.ReplacementRejectedError`.  The
            published configuration stays in effect either way, and the next
            ``step()`` goes on with it.

        Returns
        -------
        Runtime
            The prepared run; it evaluates nothing until the first step.

        Raises
        ------
        ConfigurationError
            If the outermost optimizer has no problem, a component cannot be
            copied, the copied configuration cannot be filled or prepared, or
            :meth:`validate` reports an error for it.
        """
        from saealib.execution.runtime import _create_runtime

        return _create_runtime(
            self,
            seed=seed,
            evaluator=evaluator,
            history_channels=history_channels,
            on_rejection=on_rejection,
        )

    @classmethod
    def from_problem_file(
        cls,
        problem_path: str | Path,
        preset: str | Path | dict | None = None,
    ) -> Optimizer:
        """Build an optimizer from a Python file defining a problem.

        The file is executed as a standalone module and must define a top-level
        ``problem`` variable holding a :class:`~saealib.problem.Problem`.
        Top-level flat component variables (``algorithm``, ``strategy``,
        ``surrogate_manager``, ``evaluation_planner``, ``feedback_builder``,
        ``termination``) are mapped into the nested preset form and override
        the components of *preset*. With an optimizer-form preset, component
        variables in the problem file are refused.

        Parameters
        ----------
        problem_path : str or Path
            Path to the problem definition file.
        preset : str, Path, dict, or None, optional
            Preset applied before the file's own components.

        Returns
        -------
        Optimizer
            The configured optimizer.

        Raises
        ------
        ValidationError
            If the file has no valid ``problem``, defines a ``seed`` variable,
            or defines a component variable that is not a component instance.
        """
        return cls._from_problem_file(problem_path, preset=preset)

    @classmethod
    def _from_problem_file(
        cls,
        problem_path: str | Path,
        preset: str | Path | Mapping[str, Any] | None = None,
        *,
        termination_given: bool = False,
    ) -> Optimizer:
        import importlib.util

        from saealib._defaults.presets import (
            _bind_preset_optimizer,
            _load_preset_kwargs,
            _read_nested,
        )
        from saealib.algorithm.base import Algorithm
        from saealib.evaluation_planner import EvaluationPlanner
        from saealib.feedback import FeedbackBuilder
        from saealib.problem import Problem
        from saealib.strategy.base import OptimizationStrategy
        from saealib.surrogate.manager import SurrogateManager
        from saealib.termination import Termination

        path = Path(problem_path)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ValidationError(f"Cannot load module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        problem = getattr(module, "problem", None)
        if not isinstance(problem, Problem):
            raise ValidationError(
                f"{path} must define a top-level `problem` variable holding a "
                "Problem instance"
            )
        if hasattr(module, "seed"):
            raise ValidationError(
                f"{path}: top-level 'seed' is not read from a problem file; "
                "pass seed to create_runtime(seed=...)."
            )
        components: dict[str, Any] = {}
        for name, expected in (
            ("algorithm", Algorithm),
            ("strategy", OptimizationStrategy),
            ("surrogate_manager", SurrogateManager),
            ("evaluation_planner", EvaluationPlanner),
            ("feedback_builder", FeedbackBuilder),
            ("termination", Termination),
        ):
            component = getattr(module, name, None)
            if component is None:
                continue
            if not isinstance(component, expected):
                expected_name = (
                    expected[0].__name__
                    if isinstance(expected, tuple)
                    else expected.__name__
                )
                raise ValidationError(
                    f"{path}: top-level '{name}' must be a {expected_name} "
                    f"instance, got {type(component).__name__}"
                )
            components[name] = component
        nested = _read_nested(preset) if preset is not None else {}
        if "optimizer" in nested:
            if termination_given:
                raise ValidationError(
                    "Cannot combine experiment 'termination' with an optimizer-form "
                    "preset; set the termination inside the preset's "
                    "'optimizer.params'."
                )
            return _bind_preset_optimizer(
                problem,
                nested["optimizer"],
                tuple(components),
            )
        kwargs = _load_preset_kwargs(nested, components=components)
        return cls(problem, **kwargs)

    def validate(self, *, evaluator: Any = None) -> list[str]:
        """Return the error diagnostics of a prepared copy of this optimizer.

        Parameters
        ----------
        evaluator : Evaluator or None, optional
            Evaluator checked with the configuration.  ``None`` uses a
            :class:`~saealib.evaluator.SerialEvaluator`.

        Returns
        -------
        list of str
            Formatted error diagnostics, empty when the configuration is valid.
            Configuration failures become error diagnostics with their
            position instead of exceptions.
        """
        from saealib.execution.runtime import _inspect_diagnostics

        return [
            str(diagnostic)
            for diagnostic in _inspect_diagnostics(self, evaluator)
            if diagnostic.severity is Severity.ERROR
        ]

    def diagnose(self, *, evaluator: Any = None) -> tuple[Diagnostic, ...]:
        """Return every preparation diagnostic of a prepared copy.

        Parameters
        ----------
        evaluator : Evaluator or None, optional
            Evaluator checked with the configuration.  ``None`` uses a
            :class:`~saealib.evaluator.SerialEvaluator`.

        Returns
        -------
        tuple of Diagnostic
            Diagnostics of every severity.  Configuration failures become
            error diagnostics with their position instead of exceptions.
        """
        from saealib.execution.runtime import _inspect_diagnostics

        return _inspect_diagnostics(self, evaluator)

    def describe(self) -> list[dict[str, str | None]]:
        """Return the component tree rows of a prepared copy.

        Returns
        -------
        list of dict
            Rows with ``position``, ``class``, and ``parent`` for every
            component, including the filled defaults.

        Raises
        ------
        ConfigurationError
            If the optimizer has no problem or its copy cannot be prepared or
            placed in a component tree.
        """
        from saealib.execution.runtime import _describe_optimizer

        return _describe_optimizer(self)

    def step_once(self) -> StepStatus:
        """Advance this optimization by one step inside its parent's method."""
        return _optimizer_runtime(self)._optimization_for_component(self).step_once()

    def receive(self, x: Any, target: str = "archive") -> None:
        """Hand candidate rows to this optimization for its next step.

        Call this where ``step_once()`` may be called: inside the enclosing
        optimization's ``initialize``, ``propose``, or ``apply_results``.

        Parameters
        ----------
        x : array-like, GenomeBatch, or object
            One candidate or a batch in this optimization's problem space.  In a
            space of numbers a two-dimensional array is a batch, one row for each
            candidate; in any other space a batch is a ``GenomeBatch`` and
            anything else is one candidate.  What the space does not accept, such
            as a wrong dimension or a value out of bounds, is refused here.
        target : {"archive", "population"}, optional
            ``"archive"`` records the evaluated rows in the archives only and
            needs no special declaration; ``"population"`` also appends them to
            the population and requires that this optimization takes rows.

        Notes
        -----
        The rows are evaluated with this optimization's problem and counted
        there at the start of its next ``step_once()``, after its stop test,
        and taken into its collections before the step proposes.  A step that
        fails drops the rows it received and reuses the rows it already
        evaluated on retry.  Rows still waiting for their evaluation when the
        optimization finishes are dropped without evaluation or charge.  Rows that need
        more than the remaining evaluation budget are dropped with a warning before they
        allocate IDs or evaluate; rows that use the last of the budget are evaluated and
        charged, and the step takes them into the collections and finishes.
        """
        runtime = _optimizer_runtime(self)
        runtime._optimization_for_component(self).receive(x, target)

    def request(self, command: Any) -> None:
        """Apply a population edit command to this optimization at once.

        Call this where ``step_once()`` may be called: inside the enclosing
        optimization's ``initialize``, ``propose``, or ``apply_results``.
        Unlike :meth:`saealib.execution.runtime.Runtime.request`, which
        queues a change for the next commit point, this method applies
        :class:`~saealib.execution.commit.ReplaceInPopulation` at once inside
        the issuing optimization's step and undoes it if that step fails.

        Parameters
        ----------
        command : ReplaceInPopulation
            The population edit command to apply to this optimization.
        """
        runtime = _optimizer_runtime(self)
        runtime._optimization_for_component(self).request(command)

    def initialize(
        self,
        population: Population,
        archive: Any,
        pareto_archive: Any,
        *,
        limit: int | None,
    ) -> Proposal:
        """Return the step-0 proposal of the initializer's candidates.

        A candidate that already carries an objective value is recorded in the
        archives through `_intake` here and stays outside the plan.  Every other
        candidate is repaired once and evaluated as often as a
        `RepeatedEvaluation` of the strategy evaluates later candidates.
        Without an initializer the rows of the population are the proposal,
        with nothing to evaluate or record.
        """
        if self.initializer is None:
            return Proposal(
                candidates=population.extract(np.arange(len(population), dtype=np.intp))
            )
        replicates = _initial_replicates(self)
        with _missing_constraint_values(population, archive):
            candidates = self.initializer.initial_candidates(
                population,
                archive,
                limit=None if limit is None else limit // replicates,
            )
        self._complete_written_rows(archive)
        if not len(candidates):
            return Proposal(candidates=candidates)
        ids = np.asarray(candidates.get_array("id")[: len(candidates)], dtype=np.int64)
        values = np.asarray(candidates.get_array("f")[: len(candidates)])
        unstored = np.isnan(values).any(axis=tuple(range(1, values.ndim)))
        plan = (
            EvaluationPlan.of(ids[unstored], replicates=replicates)
            if unstored.any()
            else EvaluationPlan()
        )
        stored_rows = np.flatnonzero(~unstored)
        _check_stored_rows(self.problem, candidates, stored_rows)
        candidates = self._repaired_candidates(candidates, np.flatnonzero(unstored))
        self._derive_stored_cv(candidates, stored_rows)
        if CONSTRAINT_SOURCE_COLUMN in candidates.schema and len(stored_rows):
            source = candidates.get_array(CONSTRAINT_SOURCE_COLUMN).copy()
            source[stored_rows] = _CONSTRAINT_SOURCE_CODES["true"]
            candidates.update_array(CONSTRAINT_SOURCE_COLUMN, source)
        _intake(
            candidates,
            stored_rows,
            archive,
            pareto_archive,
            columns=None,
            problem=self.problem,
        )
        return Proposal(candidates=candidates, plan=plan)

    def _complete_written_rows(self, archive: Any) -> None:
        """Check and complete the rows an initializer wrote into the archive."""
        values = np.asarray(archive.get_array("f"))
        rows = np.flatnonzero(~np.isnan(values).any(axis=1))
        _check_stored_rows(self.problem, archive, rows)
        _validate_true_provenance(archive, rows)
        self._derive_stored_cv(archive, rows)
        _warn_infinite_best_side(
            getattr(_current_optimization(), "_run", None),
            archive,
            rows,
            self.problem,
        )
        if OBJECTIVE_SOURCE_COLUMN in archive.schema:
            source = archive.get_array(OBJECTIVE_SOURCE_COLUMN).copy()
            unknown = rows[source[rows] == UNKNOWN_SOURCE_CODE]
            if len(unknown):
                source[unknown] = OBJECTIVE_SOURCE_CODES[TRUE]
                archive.update_array(OBJECTIVE_SOURCE_COLUMN, source)
        if CONSTRAINT_SOURCE_COLUMN in archive.schema:
            source = archive.get_array(CONSTRAINT_SOURCE_COLUMN).copy()
            unknown = rows[source[rows] == _CONSTRAINT_SOURCE_CODES["unrecorded"]]
            if len(unknown):
                source[unknown] = _CONSTRAINT_SOURCE_CODES["true"]
                archive.update_array(CONSTRAINT_SOURCE_COLUMN, source)
        archive._refresh_in_bounds()

    def _derive_stored_cv(self, collection: Population, rows: Any) -> None:
        """Derive ``cv`` of the given stored rows from their ``g``."""
        if (
            not len(rows)
            or not {"g", "cv"} <= set(collection.schema)
            or not collection.get_array("g").shape[1]
        ):
            return
        from saealib.execution._derivation import aggregate_violations, collection_x

        cv = collection.get_array("cv").copy()
        cv[rows] = aggregate_violations(
            self.violation_aggregator,
            self.problem.constraints,
            collection.get_array("g")[rows],
            collection_x(collection, rows),
        )
        collection.update_array("cv", cv)

    def _repaired_candidates(self, candidates: Population, rows: Any) -> Population:
        """Return the candidates with the given rows repaired and projected."""
        genomes = candidates.genomes
        if not len(rows) or not isinstance(genomes, DenseVectorBatch):
            return candidates
        from saealib.repair import repair_candidates

        x = np.array(genomes.array[rows], dtype=float)
        repaired = repair_candidates(x, problem=self.problem, repair=self.repair)
        if np.array_equal(x, repaired, equal_nan=True):
            return candidates
        candidates = candidates.extract(np.arange(len(candidates), dtype=np.intp))
        if "x" in candidates.schema:
            candidates.update_rows(rows, {"x": repaired})
        else:
            candidates.update_rows(rows, {}, genome=DenseVectorBatch(repaired))
        return candidates

    def propose(
        self,
        population: Population,
        archive: Any,
        pareto_archive: Any,
        *,
        limit: int | None,
    ) -> Proposal:
        """Return the strategy's proposal of one step.

        The strategy builds its proposal from the population and the archive;
        the Pareto archive belongs to this node and is not passed on.
        """
        if self.strategy is None:
            raise ConfigurationError(
                "the optimizer has no strategy to propose candidates with"
            )
        return self.strategy.propose(
            population,
            archive,
            limit=limit,
            comparator=self.comparator,
        )

    def apply_results(
        self,
        results: ProposalResults,
        population: Population,
        archive: Any,
        pareto_archive: Any,
    ) -> Population:
        """Consume the delivery of one step and return the next population.

        A delivery of step 0 belongs to this node: its final delivery ranks the
        working archive and adopts the head of that order, while a partial one
        only accumulates.  Rows outside the bounds are ranked last and never
        adopted, and duplicate candidates the archive dropped fill the places the
        population would otherwise lack.  Without an initializer the rows the
        population already holds stay.  Every later step hands the results to the
        strategy; the Pareto archive belongs to this node and is not passed on.
        The population given is not changed.
        """
        if self.progress.step >= 1:
            if self.strategy is None:
                raise ConfigurationError(
                    "the optimizer has no strategy to apply results with"
                )
            from saealib.strategy.direct import _require_next_population

            result = self.strategy.apply_results(
                results,
                population,
                archive,
                comparator=self.comparator,
            )
            return _require_next_population(self.strategy, result, population)
        if not results.final or not len(archive):
            return population
        if self.initializer is None and len(population):
            return population
        _refuse_unrankable(archive)
        _copy_declared_columns(results.candidates, archive)
        inside = np.flatnonzero(_in_bounds_rows(archive))
        if not len(inside):
            return population
        known = np.concatenate(
            [results.candidates.get_array("id"), pareto_archive.get_array("id")]
        )
        written = np.flatnonzero(~np.isin(archive.get_array("id"), known))
        add_owner_rows(pareto_archive, archive, written)
        count = getattr(self.initializer, "n_init_population", None)
        count = len(inside) if count is None else count
        duplicates = _dropped_duplicates(results.candidates, archive, population)
        short = len(duplicates) > 0 and len(inside) < count
        if len(inside) == len(archive) and not short:
            order = self.comparator.rank_population(archive)
            _refuse_incomplete_order(order, len(archive))
            archive.reorder(order)
            next_population = population.empty_like(capacity=count)
            next_population._extend_internal(archive[:count], preserve_ids=True)
            return next_population
        pool = population.empty_like(capacity=len(inside) + len(duplicates))
        pool._extend_internal(archive.extract(inside), preserve_ids=True)
        if short:
            pool._extend_internal(duplicates, preserve_ids=True)
        order = self.comparator.rank_population(pool)
        _refuse_incomplete_order(order, len(pool))
        archived = order < len(inside)
        outside = np.setdiff1d(np.arange(len(archive)), inside)
        archive.reorder(np.concatenate([inside[order[archived]], outside]))
        filling = ~archived & (np.cumsum(~archived) <= count - len(inside))
        next_population = population.empty_like(capacity=count)
        next_population._extend_internal(
            pool.extract(order[archived | filling][:count]), preserve_ids=True
        )
        return next_population

    def should_stop(self, observation: OptimizationState) -> bool:
        """Return whether the termination condition holds on the observation.

        The condition runs with the role context suspended, so a write it makes
        reaches the commit point like any other external write.
        """
        with _suspended_role_context():
            return _StopPredicate(self.termination).holds(observation)

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a termination value the run cannot evaluate."""
        del problem, population_size
        if self.termination is None:
            return ()
        try:
            _StopPredicate(self.termination)
        except ValidationError as error:
            return (
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=str(error),
                    path=Position.root().child_attribute("termination"),
                ),
            )
        return ()


OPTIMIZATION_ROLE = Role(
    name="optimization",
    methods=(
        RoleMethod(
            name="initialize",
            parameters=(
                ParameterSpec("population"),
                ParameterSpec("archive"),
                ParameterSpec("pareto_archive"),
                ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
            ),
            returns="the first Proposal of the run",
        ),
        RoleMethod(
            name="propose",
            parameters=(
                ParameterSpec("population"),
                ParameterSpec("archive"),
                ParameterSpec("pareto_archive"),
                ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
            ),
            returns="the Proposal of one step",
        ),
        RoleMethod(
            name="apply_results",
            parameters=(
                ParameterSpec("results"),
                ParameterSpec("population"),
                ParameterSpec("archive"),
                ParameterSpec("pareto_archive"),
            ),
            returns="the next population, leaving the given one unchanged",
        ),
        RoleMethod(
            name="should_stop",
            parameters=(ParameterSpec("observation"),),
            returns="whether the run finishes before its next step",
        ),
    ),
)


register_role(Optimizer, OPTIMIZATION_ROLE)


def _initial_replicates(root: Any) -> int:
    """Return how often each initial candidate of ``root`` is evaluated."""
    planner = getattr(getattr(root, "strategy", None), "evaluation_planner", None)
    return int(planner.replicates) if isinstance(planner, RepeatedEvaluation) else 1


@contextmanager
def _missing_constraint_values(*collections: Any) -> Generator[None]:
    """Default ``g`` to NaN, so candidates built meanwhile show what they lack."""
    attributes = [collection._schema["g"] for collection in collections]
    try:
        for collection, attribute in zip(collections, attributes, strict=True):
            collection._schema["g"] = replace(attribute, default=np.nan)
        yield
    finally:
        for collection, attribute in zip(collections, attributes, strict=True):
            collection._schema["g"] = attribute


def _check_stored_rows(problem: Any, candidates: Population, rows: Any) -> None:
    """Refuse rows with ``f`` that lack ``g`` or do not fit the variable types.

    Raises
    ------
    ValidationError
        If a row carries no constraint value for a constrained problem, holds a
        design value that is not finite, or holds a value its variable cannot take.
    """
    if not len(rows):
        return
    if problem.n_constraints and "g" in candidates.schema:
        g = candidates.get_array("g")
        missing = np.any(np.isnan(g).reshape(len(g), -1), axis=1)
        absent = int(np.count_nonzero(missing[rows]))
    else:
        absent = len(rows) if problem.n_constraints else 0
    if absent:
        raise ValidationError(
            f"{absent} stored rows carry 'f' but no 'g' (missing or NaN), and the "
            f"problem has {problem.n_constraints} constraints. Compute the values "
            "with g = np.array([problem.evaluate_constraints(row) for row in x]) "
            "and pass them: candidates.extend({'x': x, 'f': f, 'g': g})"
        )
    genomes = candidates.genomes
    if not isinstance(genomes, DenseVectorBatch):
        return
    x = np.asarray(genomes.array[rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValidationError("stored rows with 'f' need finite values in 'x'")
    for index, variable in enumerate(problem.variables or ()):
        values = x[:, index]
        inside = (values >= variable.lb) & (values <= variable.ub)
        misfit = inside & (np.asarray(variable.repair(values)) != values)
        if isinstance(variable, CategoricalVariable):
            misfit |= ~inside
        elif isinstance(variable, IntegerVariable):
            misfit |= values != np.round(values)
        if misfit.any():
            raise ValidationError(
                f"a stored row with 'f' holds {values[misfit][0]!r} for variable "
                f"{index}, which {type(variable).__name__} cannot take; correct the "
                "row, or drop its 'f' to have it repaired and evaluated"
            )


def _dropped_duplicates(
    candidates: Population, archive: Any, population: Population
) -> Population:
    """Return the evaluated candidates in bounds that the archive did not keep."""
    archived = np.asarray(archive.get_array("id"), dtype=np.int64)
    missing = ~np.isin(candidates.get_array("id"), archived)
    missing &= ~np.isnan(candidates.get_array("f")).any(axis=1)
    missing &= archive._genomes_in_bounds(candidates.genomes)
    rows = candidates.extract(np.flatnonzero(missing))
    duplicates = population.empty_like(capacity=len(rows))
    duplicates._extend_internal(rows, preserve_ids=True)
    values: dict[str, Any] = {}
    _set_objectives_true(duplicates, values, len(duplicates))
    _set_constraints_true(duplicates, values, len(duplicates))
    if values and len(duplicates):
        duplicates.update_rows(np.arange(len(duplicates), dtype=np.intp), values)
    return duplicates


def _refuse_unrankable(archive: Any) -> None:
    """Refuse rows the comparison cannot order: a missing value in ``f`` or ``cv``.

    Raises
    ------
    ValidationError
        If any row of the working archive carries a NaN objective value or a
        NaN constraint violation.
    """
    if (
        np.isnan(archive.get_array("f")).any()
        or np.isnan(archive.get_array("cv")).any()
    ):
        raise ValidationError(
            "the working archive at step 0 holds a row whose objective value or "
            "constraint violation is not a number, so the comparison cannot "
            "order it"
        )


def _refuse_incomplete_order(order: Any, rows: int) -> None:
    """Refuse an order that is not a full permutation of the ``rows`` row indices.

    Raises
    ------
    ValidationError
        If the value is not a one-dimensional integer array holding every row
        index once, in its own dtype.
    """
    if (
        not isinstance(order, np.ndarray)
        or order.dtype.kind not in "iu"
        or order.ndim != 1
        or not np.array_equal(np.sort(order), np.arange(rows))
    ):
        raise ValidationError(
            "the comparator must return a full permutation of the "
            f"{rows} archive rows as a one-dimensional integer array, and its "
            "value is not one"
        )


def _copy_declared_columns(candidates: Population, archive: Any) -> None:
    """Give archive rows the columns their candidates carry beyond the results."""
    row_of = {int(value): row for row, value in enumerate(candidates.get_array("id"))}
    ids = archive.get_array("id").tolist()
    rows = [row for row, value in enumerate(ids) if value in row_of]
    source = [row_of[ids[row]] for row in rows]
    for name in archive.schema.keys() & candidates.schema.keys():
        if name not in _STANDARD_COLUMNS:
            values = archive.get_array(name).copy()
            values[rows] = candidates.get_array(name)[source]
            archive.update_array(name, values)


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
    warnings.warn(
        "a true evaluation of a point the archive already holds was dropped "
        "because its objective or constraint values differ from the stored "
        "values; the archive and result() keep the first value, and a later "
        "value may remain in the population",
        RuntimeWarning,
        stacklevel=3,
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
    warnings.warn(
        "an objective value is infinite on its best side (-inf for a minimized "
        "objective, +inf for a maximized one); it ranks best and becomes the "
        "answer when it satisfies the constraints, and probably comes from an "
        "error in the objective function",
        RuntimeWarning,
        stacklevel=3,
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


def _promotion_planner(root: Any) -> bool:
    """Return whether the configuration below ``root`` holds a promotion planner.

    The walk covers the object fields of the components the proposals are built
    from, so a planner a stop condition happens to hold is not a refusal.
    """
    seen: set[int] = set()
    queue: list[Any] = [root]
    while queue and len(seen) <= 10_000:
        value = queue.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, FidelityPromotion):
            if getattr(value, "next_fidelity", None) is not None:
                return True
            continue
        if isinstance(
            value,
            (np.ndarray, str, bytes, int, float, complex, bool, type(None)),
        ):
            continue
        if isinstance(value, Mapping):
            queue.extend(value.values())
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            queue.extend(value)
            continue
        dictionary, _ = _instance_dictionary(value)
        if dictionary:
            queue.extend(dictionary.values())
        queue.extend(_slot_values(value).values())
        if not isinstance(value, type):
            for klass in type(value).__mro__:
                if klass is object:
                    continue
                for attribute in getattr(klass, "__dict__", {}).values():
                    if isinstance(attribute, FidelityPromotion) and (
                        getattr(attribute, "next_fidelity", None) is not None
                    ):
                        return True
    return False
