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
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib.comparators import Comparator
from saealib.comparators._component import (
    _comparator_component,
    _is_framework_default_comparator,
    _mark_framework_default_comparator,
)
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
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.archive_rows import _STANDARD_COLUMNS, append_archive_rows
from saealib.execution.bindings import _default_comparator
from saealib.execution.ledger import EvaluationPlan
from saealib.execution.observation import OptimizationState, _StopPredicate
from saealib.policies.evaluation import FidelityPromotion
from saealib.population import Population
from saealib.registry import register
from saealib.termination import Termination

if TYPE_CHECKING:
    from saealib.execution.runtime_public import Runtime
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
    "Initializer",
    "OptimizationStrategy",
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
    """Counters of a step, fixed when the first attempt of the step begins.

    Attributes
    ----------
    step : int
        Step number; step 0 runs the optimizer's ``initialize``.
    fe : int
        Rows the ledger charged when the step's first attempt began.
    decision_count : int
        Evaluated plans the run published before this step.
    gen : int
        Generations the run counted when the step's first attempt began.
    """

    step: int
    fe: int
    decision_count: int
    gen: int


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


class OptimizationStrategy(Component):
    """One generation's flow of a driven run.

    A subclass writes ``propose`` and ``apply_results`` and declares how it
    consumes results through :attr:`completion` and whether it can let a plan
    outlive its step through :attr:`supports_async_refill`.

    Attributes
    ----------
    completion : str
        ``"complete_batch"`` when the strategy wants one ``apply_results`` call
        per plan, ``"partial_allowed"`` when a single-request plan may be
        delivered as its rows arrive.
    supports_async_refill : bool
        Whether the strategy lets an issued plan outlive the step that proposed
        it and receives its results in a later step.  A run refills only when
        this is true and it limits the submitted requests; a strategy that
        leaves it ``False`` waits for its own plan inside the step.
    """

    completion: Any = "complete_batch"
    supports_async_refill: Any = False

    def propose(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Return the proposal of one step.

        Parameters
        ----------
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        progress : Progress
            Step counters of the run.
        limit : int or None
            Rows the step may add to the evaluation budget, or ``None`` when
            the run has no hard budget.
        comparator : Component or None
            Comparator held by the root and lent to the strategy.
        """
        raise NotImplementedError

    def apply_results(
        self,
        results: ProposalResults,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        comparator: Any = None,
    ) -> None:
        """Consume the evaluated proposal of one step.

        Parameters
        ----------
        results : ProposalResults
            The proposal with the true values that arrived.
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        progress : Progress
            Step counters of the run.
        comparator : Component or None
            Comparator held by the root and lent to the strategy.
        """
        raise NotImplementedError


register_role(
    OptimizationStrategy,
    Role(
        name="strategy",
        methods=(
            RoleMethod(
                name="propose",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec(
                        "comparator",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the Proposal of one step",
            ),
            RoleMethod(
                name="apply_results",
                parameters=(
                    ParameterSpec("results"),
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec(
                        "comparator",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="nothing",
            ),
        ),
    ),
)


class Initializer(Component):
    """The candidates of step 0 of a driven run.

    An initializer produces candidate rows only: it evaluates nothing and
    charges nothing, and the optimizer decides what the run evaluates.
    """

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        limit: int | None,
    ) -> Population:
        """Return the candidate rows the run starts from.

        Parameters
        ----------
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        progress : Progress
            Step counters of the run.
        limit : int or None
            Rows the step may add to the evaluation budget, or ``None`` when
            the run has no hard budget.
        """
        raise NotImplementedError


register_role(
    Initializer,
    Role(
        name="initialization",
        methods=(
            RoleMethod(
                name="initial_candidates",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the candidate rows of step 0",
            ),
        ),
    ),
)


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
        while the run may still propose.  ``None`` never stops the run.  A
        plain callable is wrapped in ``Termination(callable)`` so the slot
        holds a component.  Replace the component at ``"termination"`` with
        ``ReplaceComponent`` or a pending write; a plain callable given at run
        time is refused and points to ``Termination(fn)``.  The change takes
        effect from the next observation the run consults, and an unusable
        component is refused at the commit point.
    comparator : Comparator or None, optional
        Comparator the run ranks the initial archive with.  The runtime places
        it at this node's ``comparator`` position before the first step; a
        comparator that names no direction takes the problem's direction in
        the run's copy.  ``None`` chooses one from the problem's objective
        count, direction, and tolerances, and a run of another problem chooses
        again.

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
    _optional_children: ClassVar[tuple[str, ...]] = (
        "strategy",
        "initializer",
        "termination",
        "comparator",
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
        initializer: Any = _OMITTED,
        termination: Any = _OMITTED,
        comparator: Comparator | None = None,
    ) -> None:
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
        self.strategy = strategy
        self.initializer = initializer
        self.termination = _termination_slot_value(termination)
        self._omitted_components = omitted
        self.comparator: Any = None
        self._requested_comparator: Comparator | None = comparator
        self._requested_problem = problem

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
            :class:`~saealib.execution.evaluator.SerialEvaluator`.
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
            Whether a refused run-time configuration change warns and keeps
            the published configuration or stops the run.

        Returns
        -------
        Runtime
            The prepared run; it evaluates nothing until the first step.

        Raises
        ------
        ConfigurationError
            If the outermost optimizer has no problem, a component cannot be
            copied, or the copied configuration cannot be filled or converted.
        """
        from saealib.execution.runtime_public import _create_runtime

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

        from saealib.algorithms.base import Algorithm
        from saealib.defaults.presets import (
            _bind_preset_optimizer,
            _load_preset_kwargs,
            _read_nested,
        )
        from saealib.policies.evaluation import EvaluationPlanner
        from saealib.policies.feedback import FeedbackBuilder
        from saealib.problem import Problem
        from saealib.strategies.base import OptimizationStrategy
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
                raise ValidationError(
                    f"{path}: top-level '{name}' must be a {expected.__name__} "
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
            :class:`~saealib.execution.evaluator.SerialEvaluator`.

        Returns
        -------
        list of str
            Formatted error diagnostics, empty when the configuration is valid.
            Configuration failures become error diagnostics with their
            position instead of exceptions.
        """
        from saealib.execution.runtime_public import _inspect_diagnostics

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
            :class:`~saealib.execution.evaluator.SerialEvaluator`.

        Returns
        -------
        tuple of Diagnostic
            Diagnostics of every severity.  Configuration failures become
            error diagnostics with their position instead of exceptions.
        """
        from saealib.execution.runtime_public import _inspect_diagnostics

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
        from saealib.execution.runtime_public import _describe_optimizer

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
        Unlike :meth:`saealib.execution.runtime_public.Runtime.request`, which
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

    def _prepare_comparator(self, problem: Problem) -> None:
        """Place the comparison component this run ranks its archive with.

        The runtime calls this before it builds the component tree, so the
        component joins the run's columns and streams.  An explicit comparator
        given at construction or by a run-time replacement keeps its published
        component and current parameters; it enters the run as a copy when the
        construction request is first prepared.  A comparator chosen by the
        framework from the problem is chosen again for another problem, keeps
        its provenance report, and carries over the settable parameters written
        to it by a run.  The slot becomes a required child wherever a comparator
        is placed.
        """
        published = self.comparator
        if published is not None:
            if _is_framework_default_comparator(published):
                written = _written_comparator_parameters(published)
                selected = cast(Comparator, _default_comparator(problem))
                component = _comparator_component(selected, problem)
                if written:
                    component.set_params(**written)
                _mark_framework_default_comparator(component)
                self.comparator = component
                _set_comparator_default_provenance(self, problem, selected)
        else:
            requested = self._requested_comparator
            if requested is not None:
                self.comparator = _comparator_component(requested, problem)
            elif self.strategy is None:
                self.comparator = None
                return
            else:
                selected = cast(Comparator, _default_comparator(problem))
                component = _comparator_component(selected, problem)
                _mark_framework_default_comparator(component)
                self.comparator = component
                _set_comparator_default_provenance(self, problem, selected)
        if getattr(self, "comparator", None) is not None:
            _declare_required_comparator(self)

    def initialize(
        self,
        population: Population,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Progress,
        limit: int | None,
    ) -> Proposal:
        """Return the step-0 proposal of the initializer's candidates.

        A candidate that already carries an objective value is recorded in the
        archives through `_intake` here and stays outside the plan.  Without an
        initializer the rows of the population are the proposal, with nothing
        to evaluate or record.
        """
        if self.initializer is None:
            return Proposal(
                candidates=population.extract(np.arange(len(population), dtype=np.intp))
            )
        candidates = self.initializer.initial_candidates(
            population, archive, progress=progress, limit=limit
        )
        if not len(candidates):
            return Proposal(candidates=candidates)
        ids = np.asarray(candidates.get_array("id")[: len(candidates)], dtype=np.int64)
        values = np.asarray(candidates.get_array("f")[: len(candidates)])
        unstored = np.isnan(values).any(axis=tuple(range(1, values.ndim)))
        plan = EvaluationPlan.of(ids[unstored]) if unstored.any() else EvaluationPlan()
        _intake(
            candidates,
            np.flatnonzero(~unstored),
            archive,
            pareto_archive,
            columns=(),
        )
        return Proposal(candidates=candidates, plan=plan)

    def propose(
        self,
        population: Population,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Progress,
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
            progress=progress,
            limit=limit,
            comparator=self.comparator,
        )

    def apply_results(
        self,
        results: ProposalResults,
        population: Population,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Progress,
    ) -> None:
        """Consume the delivery of one step of the run.

        A delivery of step 0 belongs to this node: its final delivery ranks the
        working archive and adopts the head of that order, while a partial one
        only accumulates.  Without an initializer the rows the population
        already holds stay.  Every later step hands the results to the strategy;
        the Pareto archive belongs to this node and is not passed on.
        """
        if progress.step >= 1:
            if self.strategy is None:
                raise ConfigurationError(
                    "the optimizer has no strategy to apply results with"
                )
            self.strategy.apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=self.comparator,
            )
            return
        if not results.final or not len(archive):
            return
        if self.initializer is None and len(population):
            return
        _refuse_unrankable(archive)
        _copy_declared_columns(results.candidates, archive)
        order = self.comparator.rank_population(archive)
        _refuse_incomplete_order(order, len(archive))
        archive.reorder(order)
        count = getattr(self.initializer, "n_init_population", len(archive))
        population.clear()
        population._extend_internal(archive[:count], preserve_ids=True)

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
                ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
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
                ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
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
                ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
            ),
            returns="nothing",
        ),
        RoleMethod(
            name="should_stop",
            parameters=(ParameterSpec("observation"),),
            returns="whether the run finishes before its next step",
        ),
    ),
)


register_role(Optimizer, OPTIMIZATION_ROLE)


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


def _intake(
    owner: Population,
    rows: Any,
    archive: Any,
    pareto_archive: Any,
    *,
    population: Population | None = None,
    columns: Iterable[str] | None = (),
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
        Pareto archive that receives every row it does not carry yet.
    population : Population or None, optional
        Population that also receives the rows, each with its candidate ID;
        ``None`` records the rows in the archives only.
    columns : iterable of str or None, optional
        Further columns of ``owner`` to copy into an archive entry, read as
        `append_archive_rows` reads them.  The empty iterable copies the
        standard fields only, ``None`` every column the target declares.

    Notes
    -----
    The intake records rows that are already evaluated: it appends the values
    the rows carry, and it neither evaluates nor charges the run.  Every caller
    passes the rows it means, and the rows enter in the order given.  Two rows
    with the same genome are not merged here: the archive's duplicate policy
    decides between them, so under ``keep_first`` the row taken in earlier wins
    the archive's entry.
    """
    chosen = np.asarray(tuple(rows), dtype=np.intp)
    append_archive_rows(archive, pareto_archive, owner, chosen, columns=columns)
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
