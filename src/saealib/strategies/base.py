"""Base class for optimization strategies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from saealib._pipeline_regions import _structural_stages
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.core.contracts import ComponentContract, PortContract, StateContract
from saealib.core.state import PENDING_EVALUATIONS
from saealib.optimizer import ComponentProvider
from saealib.pipeline import Pipeline
from saealib.policies.evaluation import EvaluateAll, EvaluationPlanner
from saealib.policies.feedback import FeedbackBuilder, MixedFeedback
from saealib.strategies._declaration import resolve_declaration

if TYPE_CHECKING:
    from saealib.execution.driving import Progress, Proposal, ProposalResults
    from saealib.pipeline import PipelineEntry
    from saealib.population.population import Population


_PROVIDER_BINDING_SLOTS = (
    "algorithm",
    "strategy",
    "surrogate_manager",
    "acquisition",
    "evaluation_planner",
    "feedback_builder",
    "evaluator",
    "cbmanager",
    "comparator",
)


def _driver_children(
    owner: str, allowed: tuple[str, ...], children: dict[str, Any]
) -> dict[str, Any]:
    """Return the provided strategy child arguments, refusing unknown names."""
    unknown = sorted(set(children) - set(allowed))
    if unknown:
        raise TypeError(f"{owner}() got an unexpected keyword argument {unknown[0]!r}")
    return children


def _driver_kwargs(
    children: Mapping[str, Any],
    arguments: Mapping[str, Any],
    omitted: Any,
) -> dict[str, Any]:
    """Return keyword arguments from explicit overrides, then stored children."""
    values: dict[str, Any] = {}
    for name, value in arguments.items():
        if value is not omitted:
            values[name] = value
        elif name in children:
            values[name] = children[name]
    return values


class _PipelineRevision:
    """Mutable revision shared by a strategy and its declaration."""

    def __init__(self, value: int = 0) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"_PipelineRevision({self.value})"


def _entry_uses_surrogate_slot(entry: object) -> bool:
    """Return whether a declaration entry reaches the surrogate manager slot."""
    from saealib.pipeline import Stage
    from saealib.surrogate.manager import SurrogateManager

    children = _structural_stages(entry)
    if children is not None:
        return any(_entry_uses_surrogate_slot(child) for child in children)
    if isinstance(entry, SurrogateManager):
        return True
    if not isinstance(entry, Stage):
        return False
    for _, reference in getattr(entry, "_refs", ()):
        if reference is not None and reference.slot == "surrogate_manager":
            return True
    for value in vars(entry).values():
        if isinstance(value, SurrogateManager):
            return True
        if (
            value is not entry
            and (isinstance(value, Stage) or _structural_stages(value) is not None)
            and _entry_uses_surrogate_slot(value)
        ):
            return True
    nested = getattr(entry, "stages", None)
    if isinstance(nested, (list, tuple)):
        return any(_entry_uses_surrogate_slot(child) for child in nested)
    return False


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


class _DeclarationStrategy:
    """Base class for compatibility strategy declarations."""

    _DRIVER_CHILD_NAMES = (
        "algorithm",
        "surrogate_manager",
        "acquisition",
        "evaluation_planner",
        "feedback_builder",
        "feature_encoder",
    )

    # Optimizer.validate() checks this to ensure surrogate_manager is
    # configured.  It is a plain attribute: a strategy may declare it as a
    # class attribute, inherit it from a mixin, set it on an instance, or
    # restore it from a pickle or a spec.
    requires_surrogate: bool = False

    # Async runtimes may refill a strategy while an earlier proposal is still
    # waiting for complete feedback.  Most strategies need a generation
    # boundary first; steady-state strategies explicitly opt into overlap.
    supports_async_refill: bool = False

    evaluation_planner: EvaluationPlanner = EvaluateAll()

    feedback_builder: FeedbackBuilder = MixedFeedback()

    def contract(self) -> ComponentContract:
        """Return the strategy contract."""
        return ComponentContract(
            ports={"strategy": PortContract()},
            state=StateContract(
                reads=(PENDING_EVALUATIONS,),
            ),
        )


class TemplateStrategy(_DeclarationStrategy):
    """
    Run a declared Pipeline whose Stages reference components by ``(slot, role)``.

    The declaration is a shareable value: it holds no components, only
    :class:`~saealib.pipeline.ComponentRef` references (or explicit
    Stage-local components).  Each preparation resolves the references from
    one binding snapshot and rebuilds every Stage, so the same strategy —
    even the same instance — can be prepared again for another Optimizer or
    a new binding version without the earlier plan's components changing.

    Parameters
    ----------
    pipeline : Pipeline
        Declaration to resolve and run.
    requires_surrogate : bool or None, optional
        Surrogate requirement declared on the instance.  ``None`` (the
        default) leaves the class-level value in place.  For a subclass that
        keeps the standard ``build_graph``, the configuration diagnostics
        derive the requirement from the declared flow instead, and a declared
        value that contradicts the flow is reported and does not change the
        outcome.

    Attributes
    ----------
    declaration : Pipeline
        The declaration passed as *pipeline*.
    pipeline : Pipeline or None
        The declaration resolved for the most recent plan; ``None`` until a
        plan is prepared.
    requires_surrogate : bool or None
        Plain attribute holding the declared requirement; ``None`` when the
        strategy declares none.  The configuration diagnostics derive the
        effective requirement of a standard-lowering subclass from its
        declaration.
    """

    requires_surrogate: bool | None = None  # ty: ignore[incompatible-attribute-override]

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        requires_surrogate: bool | None = None,
    ) -> None:
        self.declaration = pipeline
        if requires_surrogate is not None:
            self.requires_surrogate = requires_surrogate
        self.pipeline: Pipeline | None = None
        self._pipeline_revision = _PipelineRevision()
        setattr(pipeline, "_pipeline_revision", self._pipeline_revision)

    def __setstate__(self, state: Mapping[str, object]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_pipeline_revision", 0)
        declaration = self.__dict__.get("declaration")
        if not isinstance(declaration, Pipeline):
            declaration = self._restore_missing_declaration()
            if isinstance(declaration, Pipeline):
                self.declaration = declaration
        declaration = self.__dict__.get("declaration")
        if isinstance(declaration, Pipeline):
            shared_revision = getattr(declaration, "_pipeline_revision", None)
            if not isinstance(shared_revision, _PipelineRevision):
                stored_revision = self.__dict__.get("_pipeline_revision", 0)
                if isinstance(stored_revision, _PipelineRevision):
                    shared_revision = stored_revision
                else:
                    shared_revision = _PipelineRevision(int(stored_revision))
                declaration._pipeline_revision = shared_revision
            self._pipeline_revision = shared_revision
        pipeline = self.__dict__.get("pipeline")
        if isinstance(declaration, Pipeline) and isinstance(pipeline, Pipeline):
            self._link_pipeline_edits(declaration, pipeline)
        if isinstance(declaration, Pipeline):
            self._restore_generated_node_references(declaration)

    def _restore_missing_declaration(self) -> Pipeline | None:
        """Rebuild the declaration when a state does not contain one."""
        return None

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        """Restore caches pointing into *declaration* when they are absent."""

    def _derive_surrogate_requirement(self) -> bool | None:
        """Return the requirement derived from the declared flow.

        The walk covers every Stage of the declaration, including nested
        Repeat, Loop, and Branch regions, and is ``True`` when a Stage refers
        to the surrogate manager slot through a ``ComponentRef`` or holds a
        surrogate manager directly.
        """
        return _entry_uses_surrogate_slot(getattr(self, "declaration", None))

    def build_template(self) -> Pipeline:
        """Return the declaration pipeline prepared for this run.

        Parameterized strategies update their declaration here so in-place
        parameter changes take effect at the next commit point.
        """
        return self.declaration

    def build_pipeline(self, provider: ComponentProvider) -> Pipeline:
        """Return the declaration resolved against the active snapshot."""
        template = self.build_template()
        resolved = self._resolve(provider, template)
        declared = resolved if isinstance(resolved, Pipeline) else Pipeline([resolved])
        self.pipeline = declared
        self._link_pipeline_edits(template, declared)
        return declared

    def _link_pipeline_edits(self, template: object, facade: object) -> None:
        if isinstance(template, Pipeline) and isinstance(facade, Pipeline):
            setattr(template, "_pipeline_revision", self._pipeline_revision)

            def on_replace(name: str, stage: PipelineEntry) -> None:
                if template is not facade:
                    template.replace(name, stage)
                self._pipeline_revision.value += 1
                if self.pipeline is not None:
                    self._link_pipeline_edits(self.declaration, self.pipeline)

            facade._on_replace = on_replace

        template_children = _structural_stages(template)
        facade_children = _structural_stages(facade)
        if template_children is None or facade_children is None:
            return
        for template_child, facade_child in zip(template_children, facade_children):
            self._link_pipeline_edits(template_child, facade_child)

    def _resolve(
        self, provider: ComponentProvider, declaration: PipelineEntry
    ) -> PipelineEntry:
        selections = getattr(provider, "_stage_selections", None)
        return resolve_declaration(
            declaration, self.snapshot_bindings(provider), selections
        )

    def _default_components(self) -> Mapping[str, object]:
        """Components the strategy instance provides for empty slots.

        An explicitly bound Optimizer slot always wins; these values cover
        the slots the Optimizer deliberately leaves to the strategy's own
        bundled defaults.  Stage-level fallbacks only apply when neither is
        configured.
        """
        return {}

    def snapshot_bindings(self, provider: ComponentProvider) -> dict[str, object]:
        """Read the slots selected during execution preparation."""
        values = getattr(provider, "binding_values", None)
        if callable(values):
            values = cast(dict[str, object], values())
        else:
            values = {
                name: getattr(provider, name, None) for name in _PROVIDER_BINDING_SLOTS
            }
            if not callable(getattr(provider, "resolve_defaults", None)):
                defaults = self._default_components()
                values = {
                    slot: value if value is not None else defaults.get(slot, value)
                    for slot, value in values.items()
                }
        return values
