"""Concrete Stage implementations for the optimization pipeline.

Each stage receives an OptimizationState, performs one well-defined operation,
and returns an updated state via ``state.replace()``.

Standard pipeline fields on OptimizationState
----------------------------------------------
``offspring``
    Current candidate population (Population), set by AskStage.
``scores``
    1-D acquisition score array (np.ndarray), set by AcquisitionStage.
``predictions``
    Batched SurrogatePrediction for ``offspring``.
``evaluated_offspring``
    Sub-population with true objective values, set by TrueEvaluationStage.

Custom stages may store additional values in ``state.data`` (user-extensible
dict) via ``state.replace(data={**state.data, "key": value})``.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from saealib._observations import TRUE
from saealib.acquisition.base import AcquisitionResult
from saealib.algorithms.base import ProposalRequest
from saealib.callback import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    PostEvaluationEvent,
)
from saealib.context import (
    OptimizationState,
    _count_evaluated,
    _EvaluationReport,
)
from saealib.core.contracts import (
    CallInput,
    CallOutput,
    ComponentCall,
    ComponentContract,
    FeedbackBatch,
    FlowEdge,
    PartSpec,
    StageFlowSummary,
    StateContract,
    StateValue,
    Transform,
)
from saealib.core.contracts.execution import ExecutionContract
from saealib.core.contracts.feedback import FeedbackChannel
from saealib.core.contracts.proposals import ProposalBatch
from saealib.core.state import (
    ACQUISITION_RESULT,
    ARCHIVES_MAIN,
    ARCHIVES_PARETO,
    EVALUATED_OFFSPRING,
    EVALUATION_HANDLES,
    EVALUATION_NEW_IDS,
    EVALUATION_REQUEST,
    EVALUATION_UPDATE_NEW_IDS,
    EVALUATION_UPDATES,
    EVALUATIONS_COUNT,
    EVALUATIONS_OWNERS,
    EVALUATIONS_PENDING,
    EVALUATIONS_PLAN,
    EVALUATIONS_PLAN_STATE,
    FEEDBACK_ACCUMULATOR,
    FEEDBACK_RESULT,
    POPULATIONS_MAIN,
    PROPOSALS_CURRENT,
    PROPOSALS_ID_ALLOCATOR,
    PROPOSALS_OFFSPRING,
    RUNTIME_ASYNC_FATAL,
    RUNTIME_CANDIDATE_ID_ALLOCATOR,
    RUNTIME_DECISION_COUNT,
    RUNTIME_GENERATION,
    RUNTIME_REQUEST_ID_ALLOCATOR,
    RUNTIME_RNG,
    RUNTIME_STEP,
    SCORES,
    SURROGATES_PREDICTIONS,
    USER_DATA,
    StateKey,
    StatePatch,
    StateStore,
    StateView,
)
from saealib.core.state.context import RuntimeContext
from saealib.exceptions import ValidationError
from saealib.execution.archive_rows import append_archive_rows
from saealib.execution.driving import Progress
from saealib.execution.evaluator import (
    ORIGIN_KIND_FLOW,
    EvaluationResult,
    EvaluationStatus,
    Evaluator,
)
from saealib.execution.history import observe_true_evaluation
from saealib.pipeline import _EXECUTION_BOUNDARIES, ComponentRef, Stage
from saealib.policies.feedback import (
    FeedbackBuilder,
    TrueOnlyFeedback,
    _feedback_batch_from_result,
    _set_objective_source,
    _set_objectives_true,
)
from saealib.space.space import _encode_features

if TYPE_CHECKING:
    from saealib.acquisition.base import AcquisitionFunction
    from saealib.algorithms.base import Algorithm, FeedbackConsumer, Proposer
    from saealib.callback import CallbackManager, Event
    from saealib.context import OptimizationState
    from saealib.execution.evaluator import Evaluator


@runtime_checkable
class _AskCandidatePopulation(Protocol):
    """Population operations needed only by the built-in ask stage."""

    schema: Mapping[str, Any]

    def get_array(self, key: str) -> np.ndarray: ...

    def _assign_ids(self, indices: np.ndarray, ids: np.ndarray) -> None: ...


class _TransactionalExecutionContext(Protocol):
    """Legacy transaction surface consumed by the Stage compatibility adapter."""

    _store: Any

    def get_state(self, key: Any) -> object: ...

    def set_state(self, key: Any, value: object) -> None: ...

    def replace(self, **kwargs: Any) -> _TransactionalExecutionContext: ...


def _state_ctx(event: Event) -> Event:
    """Rewrite a callback event ctx to the run's own state view.

    Stage transactions limit the ctx a component reads to its declared
    reads; handlers observe the run itself and read the optimization state
    ctx (gen, fe, populations, archives) from the event.  Values the Stage
    has already written in its transaction stay visible: the ctx reflects
    the transaction's writes on top of the run state.
    """
    ctx = getattr(event, "ctx", None)
    if isinstance(ctx, OptimizationState):
        return event
    if isinstance(ctx, _StageStateProxy):
        return replace(event, ctx=ctx._materialize())
    state = getattr(ctx, "_state", None)
    if not isinstance(state, OptimizationState):
        state = getattr(getattr(ctx, "_context", None), "_state", None)
    if not isinstance(state, OptimizationState):
        return event
    return replace(event, ctx=state)


def _dispatch_callback(cbmanager: CallbackManager | None, event: Event) -> None:
    """Dispatch through ``cbmanager`` with the run's own state ctx."""
    if cbmanager is not None:
        cbmanager.dispatch(_state_ctx(event))


def _prepared_feature_encoder(state: OptimizationState) -> object | None:
    try:
        return state.compiled_service("FeatureEncoder")
    except ValidationError:
        return None


class _DispatchProxy:
    """Minimal component provider used to pass callbacks to ``Algorithm``."""

    def __init__(self, cbmanager: CallbackManager | None = None) -> None:
        self._cbmanager = cbmanager

    def dispatch(self, event: Event) -> None:
        _dispatch_callback(self._cbmanager, event)

    @property
    def algorithm(self) -> None:
        return None

    @property
    def strategy(self) -> None:
        return None

    @property
    def surrogate_manager(self) -> None:
        return None

    @property
    def evaluator(self) -> None:
        return None

    @property
    def termination(self) -> None:
        return None

    @property
    def cbmanager(self) -> CallbackManager | None:
        return self._cbmanager

    @property
    def seed(self) -> None:
        return None


def _apply_component_patch(state: OptimizationState, patch: StatePatch) -> None:
    if not isinstance(patch, StatePatch):
        raise ValidationError("feedback consumer must return a StatePatch")
    if patch.writes or patch.deletes:
        state._store = state._store.apply_patch(patch)


def deliver_feedback(
    consumer: Any,
    feedback: FeedbackBatch,
    state: OptimizationState,
    *,
    reads: Any = None,
    dispatch: Callable[[object], None] | None = None,
    offspring: Any = None,
) -> None:
    """Deliver one final feedback batch through the canonical tell boundary."""
    if reads is None:
        contract = getattr(consumer, "contract", None)
        reads = (
            contract().state if callable(contract) else (POPULATIONS_MAIN, RUNTIME_RNG)
        )
    # ``evaluated_offspring`` is normally the feedback boundary's selected
    # view of the proposal.  Algorithms that maintain row-wise state (such as
    # PSO's particle population) can explicitly retain the full proposal.
    if offspring is not None:
        tell_state = state.replace(
            offspring=offspring,
            evaluated_offspring=offspring,
        )
    elif state.evaluated_offspring is not None and not getattr(
        consumer, "tell_requires_full_proposal", False
    ):
        tell_state = state.replace(offspring=state.evaluated_offspring)
    else:
        tell_state = state
    state_view = tell_state._store.view(reads, context=tell_state, dispatch=dispatch)
    patch = consumer.tell(feedback, state_view)
    _apply_component_patch(state, patch)


def _sync_feedback_metadata(
    state: OptimizationState,
    channel: FeedbackChannel,
) -> tuple[int, bool]:
    """Derive sync delivery metadata from the existing evaluation lifecycle."""
    if channel == TRUE and state.evaluation_updates:
        update = state.evaluation_updates[-1]
        final = update.status in {
            EvaluationStatus.COMPLETED,
            EvaluationStatus.FAILED,
            EvaluationStatus.CANCELLED,
        }
        return int(update.sequence), final
    # A surrogate-only synchronous stage has exactly one delivery and no
    # evaluator-assigned sequence; zero is the first runtime sequence.
    return 0, True


def _component_or_reference(
    value: object,
) -> tuple[Any, ComponentRef | None]:
    """Split a constructor component argument into component or reference.

    A component explicitly passed to a Stage is a Stage-local binding and
    never enters the plan's shared slot table; a reference is resolved from
    the plan's binding snapshot.
    """
    if isinstance(value, ComponentRef):
        return None, value
    return value, None


def _unresolved_reference_roles(stage: object) -> tuple[str, ...]:
    """Return the reference roles the stage has not resolved into components."""
    return tuple(
        ref.role
        for name, ref in getattr(stage, "_refs", ())
        if getattr(stage, name, "sentinel") is None
    )


def _snapshot_cbmanager(bindings: Mapping[str, object]) -> Any:
    """Return the plan snapshot's callback manager for a reference stage."""
    return bindings.get("cbmanager")


def _resolve_reference(
    stage: Stage,
    name: str,
    bindings: Mapping[str, object],
    defaults: dict[tuple[str, str], object],
    *,
    fallback: Callable[[], object] | None = None,
) -> Any:
    """Resolve one declared ``(slot, role)`` reference of *stage*.

    Snapshot values take precedence; an empty slot falls back to a default
    component created once per plan so every reference to the same
    ``(slot, role)`` of one plan shares one instance.
    """
    ref = next((r for attr, r in getattr(stage, "_refs", ()) if attr == name), None)
    if ref is None:
        component = getattr(stage, name, None)
        if component is not None:
            return component
        raise ValidationError(
            f"{type(stage).__name__} holds neither a component nor a "
            f"(slot, role) reference for {name!r}; pass the component or a "
            "ComponentRef."
        )
    component = bindings.get(ref.slot)
    if component is not None:
        return component
    key = (ref.slot, ref.role)
    if key in defaults:
        return defaults[key]
    factory = getattr(type(stage), "_reference_default", None) or fallback
    if factory is None:
        raise ValidationError(
            f"{type(stage).__name__} needs a component for role "
            f"{ref.role!r} from slot {ref.slot!r}: bind the slot on the "
            "optimizer or pass the component explicitly to the stage."
        )
    defaults[key] = component = factory()
    record_fallback = getattr(defaults, "record_fallback", None)
    if callable(record_fallback):
        record_fallback(
            ref.slot,
            ref.role,
            component,
            f"{type(stage).__name__} supplies {type(component).__name__} "
            f"for role {ref.role!r}.",
        )
    return component


def _component_state_reads(component: object) -> Any:
    """Recompute the state reads a Stage opens on behalf of a component."""
    state_reads = getattr(component, "_state_reads", None)
    if state_reads is None:
        contract = getattr(component, "contract", None)
        state_reads = (
            contract().state if callable(contract) else (POPULATIONS_MAIN, RUNTIME_RNG)
        )
    return state_reads


def _stage_contract(
    *,
    reads: tuple[Any, ...] = (),
    writes: tuple[Any, ...] = (),
    exports: tuple[Any, ...] = (),
    components: tuple[tuple[str, Any], ...] = (),
    required_runtime_capabilities: tuple[str, ...] = (),
    offered_runtime_capabilities: tuple[str, ...] = (),
    reads_enumerable: bool = True,
    writes_enumerable: bool = True,
    unresolved: tuple[str, ...] = (),
) -> ComponentContract:
    """Build a Stage contract while keeping held contracts as named parts."""
    if unresolved:
        raise ValidationError(
            "stage holds unresolved (slot, role) reference(s) for "
            + ", ".join(sorted(set(unresolved)))
            + "; resolve it against a binding snapshot before lowering."
        )
    parts: list[PartSpec] = []
    for name, component in components:
        contract = getattr(component, "contract", None)
        if callable(contract):
            parts.append(PartSpec(name=name, contract=contract()))
    return ComponentContract(
        parts=tuple(parts),
        state=StateContract(
            reads=reads,
            writes=writes,
            exports=exports,
            reads_enumerable=reads_enumerable,
            writes_enumerable=writes_enumerable,
        ),
        execution=ExecutionContract(
            required_runtime_capabilities=required_runtime_capabilities,
            offered_runtime_capabilities=offered_runtime_capabilities,
        ),
    )


def _flow_call(name: str, role: str, attribute: str) -> ComponentCall:
    return ComponentCall(name=name, role=role, attribute=attribute)


def _state_input(
    call: ComponentCall,
    port: str,
    key: StateKey[object],
    transforms: tuple[Transform, ...] = (),
) -> FlowEdge:
    return FlowEdge(
        source=StateValue(key=key),
        target=CallInput(call=call, port=port),
        transforms=transforms,
    )


def _state_output(call: ComponentCall, port: str, key: StateKey[object]) -> FlowEdge:
    return FlowEdge(
        source=CallOutput(call=call, port=port),
        target=StateValue(key=key),
    )


_STATE_FIELD_KEYS: dict[str, Any] = {
    "population": POPULATIONS_MAIN,
    "archive": ARCHIVES_MAIN,
    "pareto_archive": ARCHIVES_PARETO,
    "offspring": PROPOSALS_OFFSPRING,
    "evaluated_offspring": EVALUATED_OFFSPRING,
    "scores": SCORES,
    "acquisition_result": ACQUISITION_RESULT,
    "predictions": SURROGATES_PREDICTIONS,
    "evaluation_request": EVALUATION_REQUEST,
    "evaluation_updates": EVALUATION_UPDATES,
    "evaluation_update_new_ids": EVALUATION_UPDATE_NEW_IDS,
    "evaluation_new_ids": EVALUATION_NEW_IDS,
    "evaluation_handles": EVALUATION_HANDLES,
    "evaluation_owners": EVALUATIONS_OWNERS,
    "pending_evaluations": EVALUATIONS_PENDING,
    "feedback_result": FEEDBACK_RESULT,
    "feedback_accumulator": FEEDBACK_ACCUMULATOR,
    "rng": RUNTIME_RNG,
    "candidate_id_allocator": RUNTIME_CANDIDATE_ID_ALLOCATOR,
    "proposal_id_allocator": PROPOSALS_ID_ALLOCATOR,
    "request_id_allocator": RUNTIME_REQUEST_ID_ALLOCATOR,
    "fe": EVALUATIONS_COUNT,
    "gen": RUNTIME_GENERATION,
    "decision_count": RUNTIME_DECISION_COUNT,
    "async_fatal": RUNTIME_ASYNC_FATAL,
    "data": USER_DATA,
    "proposal_id": PROPOSALS_CURRENT,
}


class _StageTransactionStore:
    """Store facade for the Stage transaction proxy."""

    def __init__(self, owner: _StageStateProxy) -> None:
        self._owner = owner

    def view(self, reads: Any, *, context: object | None = None, dispatch=None):
        declared = tuple(reads.reads if hasattr(reads, "reads") else reads)
        values = {key: self._owner._value(key) for key in declared}
        store = StateStore(values)
        return store.view(
            declared,
            context=self._owner._context._for_stage_compatibility(),
            dispatch=dispatch,
        )

    def apply_patch(self, patch: StatePatch) -> _StageTransactionStore:
        if not isinstance(patch, StatePatch):
            raise ValidationError("apply_patch() expects a StatePatch")
        self._owner._apply(patch)
        return self


class _StageStateProxy:
    """OptimizationState-shaped transaction backed by a declared StateView."""

    def __init__(
        self,
        view: StateView,
        context: RuntimeContext,
        *,
        writes: Mapping[Any, object] | None = None,
        deletes: frozenset[Any] = frozenset(),
    ) -> None:
        self._view = view
        self._context = context
        self._writes = dict(writes or {})
        self._deletes = set(deletes)
        self._store = _StageTransactionStore(self)

    def _value(self, key: Any) -> object:
        if key in self._writes:
            return self._writes[key]
        if key in self._deletes:
            raise KeyError(key)
        state = object.__getattribute__(self._context, "_state")
        get_state = getattr(state, "get_state", None)
        if callable(get_state):
            try:
                return get_state(key)
            except KeyError:
                pass
        name = next(
            (name for name, candidate in _STATE_FIELD_KEYS.items() if candidate == key),
            None,
        )
        if name is not None:
            try:
                return object.__getattribute__(state, name)
            except AttributeError:
                pass
        try:
            present = self._view.contains(key)
        except KeyError:
            raise
        if present:
            return self._view.get(key)
        if name is None:
            raise KeyError(key)
        try:
            return getattr(self._context, name)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def _apply(self, patch: StatePatch) -> None:
        self._writes.update(patch.writes)
        self._deletes.update(patch.deletes)
        for key in patch.writes:
            self._deletes.discard(key)

    def _patch(self) -> StatePatch:
        return StatePatch(writes=self._writes, deletes=frozenset(self._deletes))

    def _materialize(self) -> OptimizationState:
        """Return the run state with this transaction's writes applied.

        Callback handlers observe the run itself; the ctx they see reflects
        everything the Stage has written so far in its transaction.
        """
        state = object.__getattribute__(self._context, "_state")
        fields = {
            name: self._writes[key]
            for name, key in _STATE_FIELD_KEYS.items()
            if key in self._writes
        }
        return state.replace(**fields) if fields else state

    def get_state(self, key: Any) -> object:
        return self._value(key)

    def set_state(self, key: Any, value: object) -> None:
        self._apply(StatePatch(writes={key: value}))

    def replace(self, **kwargs: Any) -> _StageStateProxy:
        writes = dict(self._writes)
        deletes = frozenset(self._deletes)
        for name, value in kwargs.items():
            key = _STATE_FIELD_KEYS.get(name)
            if key is None:
                if name == "problem":
                    raise ValidationError("graph-native Stage cannot replace problem")
                raise TypeError(f"unknown state field {name!r}")
            writes[key] = value
            deletes = deletes - {key}
        return _StageStateProxy(
            self._view, self._context, writes=writes, deletes=deletes
        )

    def __getattr__(self, name: str) -> object:
        key = _STATE_FIELD_KEYS.get(name)
        if key is not None:
            try:
                return self._value(key)
            except KeyError:
                raise AttributeError(name)
        # Problem, dimensions, archives, and services are runtime capabilities,
        # not arbitrary state leakage.
        try:
            return getattr(self._context, name)
        except AttributeError as exc:
            raise AttributeError(name) from exc


async def _await_or_value(result: object) -> object:
    if inspect.isawaitable(result):
        return await result
    return result


class _TransactionalStageExecutor(Protocol):
    def execute(
        self, state: _TransactionalExecutionContext
    ) -> _TransactionalExecutionContext | StatePatch | None: ...


def _held_component_state(stage: Stage) -> StateContract:
    """Combine state effects declared by components held inside a Stage."""
    contracts: list[ComponentContract] = []
    seen: set[int] = set()

    def visit(value: object) -> None:
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, ComponentRef):
            raise ValidationError(
                f"unresolved component reference {value.role!r} in Stage contract"
            )
        if isinstance(value, Stage):
            attributes = getattr(value, "__dict__", {})
            for name, child in attributes.items():
                if name != "stages":
                    visit(child)
            nested = getattr(value, "stages", None)
            if isinstance(nested, (tuple, list)):
                for child in nested:
                    visit(child)
            return
        if isinstance(value, Mapping):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for child in value:
                visit(child)
            return
        method = getattr(value, "analysis_contract", None)
        if not callable(method):
            method = getattr(value, "contract", None)
        if callable(method):
            contract = method()
            if isinstance(contract, ComponentContract):
                contracts.append(contract)
        attributes = getattr(value, "__dict__", None)
        if isinstance(attributes, Mapping):
            for child in attributes.values():
                visit(child)

    visit(stage)
    reads: list[StateKey[object]] = []
    writes: list[StateKey[object]] = []
    exports: list[StateKey[object]] = []
    reads_enumerable = True
    writes_enumerable = True
    for contract in contracts:
        for target, values in (
            (reads, contract.state.reads),
            (writes, contract.state.writes),
            (exports, contract.state.exports),
        ):
            for value in values:
                if value not in target:
                    target.append(value)
        reads_enumerable &= contract.state.reads_enumerable
        writes_enumerable &= contract.state.writes_enumerable
    return StateContract(
        reads=tuple(reads),
        writes=tuple(writes),
        exports=tuple(exports),
        reads_enumerable=reads_enumerable,
        writes_enumerable=writes_enumerable,
    )


class StageStateViewAdapter:
    """Expose a Stage through the graph-native StateView contract."""

    _execution_mode = "graph-native"

    def __init__(
        self,
        stage: Stage,
        *,
        node_path: str | None = None,
        execution_boundary: str = "transaction",
    ) -> None:
        if not isinstance(stage, Stage):
            raise ValidationError("StageStateViewAdapter stage must be a Stage")
        if execution_boundary not in _EXECUTION_BOUNDARIES:
            raise ValidationError(
                f"{type(stage).__name__} execution_boundary must be one of "
                f"{_EXECUTION_BOUNDARIES}, got {execution_boundary!r}"
            )
        self.stage = stage
        self.execution_boundary = execution_boundary
        self.node_path = node_path or stage.name or type(stage).__name__
        self.name = stage.name
        self.label = stage.label
        self.notation = stage.notation
        direct = stage.contract()
        if not isinstance(direct, ComponentContract):
            raise ValidationError("Stage.contract() must return ComponentContract")

    def contract(self) -> ComponentContract:
        return self.runtime_contract()

    def analysis_contract(self) -> ComponentContract:
        """Return the Stage declaration used to verify graph flow."""
        direct = self.stage.contract()
        if not isinstance(direct, ComponentContract):
            raise ValidationError("Stage.contract() must return ComponentContract")
        return direct

    def runtime_contract(self) -> ComponentContract:
        """Return the execution contract after resolving held components."""
        direct = self.stage.contract()
        if not isinstance(direct, ComponentContract):
            raise ValidationError("Stage.contract() must return ComponentContract")
        held = _held_component_state(self.stage)
        state = replace(
            direct.state,
            reads=tuple(dict.fromkeys((*direct.state.reads, *held.reads))),
            writes=tuple(dict.fromkeys((*direct.state.writes, *held.writes))),
            exports=tuple(dict.fromkeys((*direct.state.exports, *held.exports))),
            reads_enumerable=direct.state.reads_enumerable and held.reads_enumerable,
            writes_enumerable=direct.state.writes_enumerable and held.writes_enumerable,
        )
        return replace(direct, state=state)

    @staticmethod
    def _to_patch(proxy: _StageStateProxy, result: object, stage: object) -> StatePatch:
        if isinstance(result, _StageStateProxy):
            return result._patch()
        if isinstance(result, StatePatch):
            patch = proxy._patch()
            return StatePatch(
                writes={**patch.writes, **result.writes},
                deletes=frozenset((*patch.deletes, *result.deletes)),
            )
        if result is proxy or result is None or result is stage:
            return proxy._patch()
        raise ValidationError(
            "graph-native Stage adapter requires the Stage to return its transaction"
        )

    def execute_state(self, state: Any) -> Any:
        """Run the Stage at the optimization-state boundary.

        The Stage sees the run's own state, and callback events carry that
        state ctx instead of the declared-reads transaction ctx.
        """
        return self.stage.execute(state)

    async def execute_async_state(self, state: Any, **kwargs: Any) -> Any:
        """Run the Stage's async seam at the optimization-state boundary."""
        method = getattr(self.stage, "execute_async", None)
        if not callable(method):
            return await _await_or_value(self.stage.execute(state))
        parameters = inspect.signature(method).parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if accepts_kwargs:
            return await _await_or_value(method(state, **kwargs))
        selected = {key: value for key, value in kwargs.items() if key in parameters}
        return await _await_or_value(method(state, **selected))

    def execute(self, state: StateView) -> StatePatch:
        context = state.context
        if not isinstance(context, RuntimeContext):
            raise ValidationError("StageStateViewAdapter requires RuntimeContext")
        proxy = _StageStateProxy(state, context)
        result = cast(_TransactionalStageExecutor, self.stage).execute(proxy)
        return self._to_patch(proxy, result, self.stage)

    async def execute_async(self, state: StateView, **kwargs: Any) -> StatePatch:
        context = state.context
        if not isinstance(context, RuntimeContext):
            raise ValidationError("StageStateViewAdapter requires RuntimeContext")
        proxy = _StageStateProxy(state, context)
        method = getattr(self.stage, "execute_async", None)
        if not callable(method):
            raise ValidationError(
                "StageStateViewAdapter stage does not provide execute_async"
            )
        parameters = inspect.signature(method).parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        selected = (
            kwargs
            if accepts_kwargs
            else {key: value for key, value in kwargs.items() if key in parameters}
        )
        result = method(proxy, **selected)
        if inspect.isawaitable(result):
            result = await result
        return self._to_patch(proxy, result, self.stage)


def stage_component(
    stage: Stage, *, node_path: str | None = None
) -> StageStateViewAdapter:
    """Create a graph-native component from an existing Stage."""
    return StageStateViewAdapter(
        stage,
        node_path=node_path,
        execution_boundary=getattr(stage, "execution_boundary", "transaction"),
    )


wrap_stage = stage_component


class CountGenerationStage(Stage):
    """Increment the generation counter by one."""

    name = "count_generation"
    label = "Count generation"
    notation = r"$gen \leftarrow gen + 1$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(RUNTIME_GENERATION, EVALUATIONS_PENDING),
            writes=(RUNTIME_GENERATION,),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare this stage's state-only flow."""
        return StageFlowSummary()

    def execute(self, state: OptimizationState) -> OptimizationState:
        # Async steady-state refill calls strategy.step() while an earlier
        # generation is still open.  Those calls are insertions, not new
        # generations; Runner owns the generation boundary and its events.
        if state.pending_evaluations:
            return state
        return state.replace(gen=state.gen + 1)


class AskStage(Stage):
    """Generate offspring candidates via the algorithm's ask() method.

    Writes the offspring population to ``state.offspring``.

    Parameters
    ----------
    algorithm : Algorithm
        The evolutionary algorithm that generates candidates.
    n_offspring : int or None
        Number of offspring to request.  Passed directly to
        ``algorithm.ask()``.  ``None`` lets the algorithm decide.
    cbmanager : CallbackManager or None
        If provided, PostCrossoverEvent / PostMutationEvent / PostAskEvent
        are dispatched through this manager.
    """

    name = "ask"
    label = "Generate offspring"
    notation = r"$\mathcal{Q} \leftarrow \text{ask}(P, n)$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            # Proposer ctx reads beyond the algorithm's declared contract: the
            # proposal ctx exposes offspring and the proposal ID allocator to
            # components built on the ask boundary.
            reads=(
                PROPOSALS_OFFSPRING,
                PROPOSALS_ID_ALLOCATOR,
                EVALUATIONS_PLAN,
                EVALUATIONS_PLAN_STATE,
                RUNTIME_CANDIDATE_ID_ALLOCATOR,
            ),
            writes=(
                PROPOSALS_OFFSPRING,
                PROPOSALS_CURRENT,
                RUNTIME_CANDIDATE_ID_ALLOCATOR,
                EVALUATED_OFFSPRING,
            ),
            components=(("_algorithm", self._algorithm),),
            unresolved=_unresolved_reference_roles(self),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare the proposer invocation and its produced population."""
        proposer = _flow_call("proposer", "proposer", "_algorithm")
        return StageFlowSummary(
            calls=(proposer,),
            edges=(_state_output(proposer, "genomes", PROPOSALS_OFFSPRING),),
        )

    def __init__(
        self,
        algorithm: Algorithm | Proposer | ComponentRef,
        n_offspring: int | None = None,
        cbmanager: CallbackManager | None = None,
    ) -> None:
        super().__init__()

        component, reference = _component_or_reference(algorithm)
        if component is None and reference is None:
            raise ValidationError(
                "AskStage requires an algorithm or a (slot, role) reference"
            )
        if reference is not None and cbmanager is not None:
            raise ValidationError(
                "AskStage takes no cbmanager next to a reference; callbacks "
                "come from the plan's binding snapshot"
            )
        self._n_offspring = n_offspring
        self._proxy = _DispatchProxy(None if reference is not None else cbmanager)
        self._algorithm: Any = component
        self._refs = (("_algorithm", reference),) if reference is not None else ()
        if reference is not None:
            self._state_reads = (POPULATIONS_MAIN, RUNTIME_RNG)
        else:
            self._state_reads = _component_state_reads(component)

    def _set_n_offspring(self, n_offspring: int | None) -> None:
        """Update the strategy-owned proposal count."""
        self._n_offspring = n_offspring

    def _resolve_stage(
        self,
        bindings: Mapping[str, object],
        defaults: dict[tuple[str, str], object],
    ) -> Stage:
        return AskStage(
            _resolve_reference(self, "_algorithm", bindings, defaults),
            n_offspring=self._n_offspring,
            cbmanager=_snapshot_cbmanager(bindings),
        )

    def to_pseudocode(self, *, expand: bool = False, indent: int = 0) -> str:
        r"""Expand into per-operator lines via ``Algorithm.ask_notation``."""
        prefix = "  " * indent
        ask_notation: list[str] | None = getattr(self._algorithm, "ask_notation", None)
        if expand and ask_notation:
            label = self.label or self.name
            lines = "\n".join(f"{prefix}  \\State {n}" for n in ask_notation)
            return f"{prefix}\\Comment{{{label}}}\n{lines}"
        return f"{prefix}\\State {self.notation}"

    def execute(self, state: OptimizationState) -> OptimizationState:
        state_view = state._store.view(
            self._state_reads,
            context=state,
            dispatch=cast(Callable[[object], None], self._proxy.dispatch),
        )
        proposal = self._algorithm.ask(
            ProposalRequest(n_offspring=self._n_offspring), state_view
        )
        if not isinstance(proposal, ProposalBatch):
            raise ValidationError("proposer ask() must return a ProposalBatch")
        candidates = proposal.candidates
        if (
            isinstance(candidates, _AskCandidatePopulation)
            and "id" in candidates.schema
        ):
            id_arr = candidates.get_array("id")
            unassigned = np.where(id_arr == -1)[0]
            if len(unassigned) > 0:
                new_ids = state.candidate_id_allocator.allocate(len(unassigned))
                candidates._assign_ids(unassigned, new_ids)
            assigned = candidates.get_array("id")
            real = assigned[assigned != -1]
            if len(real) != len(np.unique(real)):
                raise ValidationError(
                    "AskStage received offspring with duplicate candidate ids"
                )
        # A new proposal invalidates the previous evaluated view.  Keeping it
        # would make the canonical tell boundary bind stale rows to a later
        # surrogate-only or true-evaluation delivery.
        state = state.replace(offspring=candidates, evaluated_offspring=None)
        state.set_state(PROPOSALS_CURRENT, proposal.proposal_id)
        return state


class PendingEvaluationContextStage(Stage):
    """Expose asynchronous reservations to downstream components."""

    name = "pending_evaluation_context"
    label = "Pending evaluation context"
    notation = r"$C \leftarrow \text{pending}(C)$"

    def contract(self) -> ComponentContract:
        return _stage_contract(components=(("_scheduler", self._scheduler),))

    def flow_summary(self) -> StageFlowSummary:
        """Declare this stage's state-only flow."""
        return StageFlowSummary()

    def __init__(self, scheduler: Any) -> None:
        super().__init__()
        self._scheduler = scheduler

    def execute(self, state: OptimizationState) -> OptimizationState:
        return state


class AcquisitionStage(Stage):
    """Score offspring via an independent AcquisitionFunction.

    Reads ``state.offspring``/``state.predictions``, writes the resulting
    score array to ``state.scores``.

    Caches ``acquisition.prepare()``'s result per ``(acquisition instance
    identity, generation, decision_count, archive.value_version,
    archive.structure_version)``. A stage instance running the same
    acquisition against an unchanged archive within one generation does not
    recompute the reference, while a mid-generation archive append
    (structure_version bump), value-only mutation (value_version bump), or a
    newly confirmed evaluation plan (``decision_count`` bump -- relevant to
    async steady-state refill, where ``gen`` can stay fixed across several
    confirmed plans) correctly invalidates it.

    Empty candidate input (``len(state.offspring) == 0``) skips straight to
    an empty ``AcquisitionResult`` without touching the cache or calling
    ``prepare()``/``evaluate()``, so it never advances RNG state.

    Parameters
    ----------
    acquisition : AcquisitionFunction
        Acquisition function that scores ``state.offspring`` against
        ``state.predictions``.
    cbmanager : CallbackManager or None
        If provided, AcquisitionStartEvent and AcquisitionEndEvent are
        dispatched.  AcquisitionEndEvent is not dispatched if
        ``acquisition.evaluate()`` raises.
    """

    name = "acquisition"
    label = "Acquisition scoring"
    notation = (
        r"$\mathbf{s} \leftarrow \text{acquire}(\mathcal{Q}, \hat{y}, \mathcal{A})$"
    )

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(
                PROPOSALS_OFFSPRING,
                SURROGATES_PREDICTIONS,
                ARCHIVES_MAIN,
                RUNTIME_GENERATION,
                RUNTIME_DECISION_COUNT,
                RUNTIME_RNG,
                RUNTIME_STEP,
                EVALUATIONS_COUNT,
            ),
            writes=(SCORES, ACQUISITION_RESULT),
            components=(("_acquisition", self._acquisition),),
            unresolved=_unresolved_reference_roles(self),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare acquisition prediction input and score output."""
        acquisition = _flow_call("acquisition", "acquisition", "_acquisition")
        return StageFlowSummary(
            calls=(acquisition,),
            edges=(
                _state_input(acquisition, "prediction", SURROGATES_PREDICTIONS),
                _state_output(acquisition, "scores", SCORES),
            ),
        )

    def __init__(
        self,
        acquisition: AcquisitionFunction | ComponentRef,
        cbmanager: CallbackManager | None = None,
    ) -> None:
        super().__init__()
        component, reference = _component_or_reference(acquisition)
        if component is None and reference is None:
            raise ValidationError(
                "AcquisitionStage requires an acquisition function or a "
                "(slot, role) reference"
            )
        if reference is not None and cbmanager is not None:
            raise ValidationError(
                "AcquisitionStage takes no cbmanager next to a reference; "
                "callbacks come from the plan's binding snapshot"
            )
        self._acquisition: Any = component
        self._refs = (("_acquisition", reference),) if reference is not None else ()
        self._cbmanager = None if reference is not None else cbmanager
        # Single-entry cache: id(self._acquisition) is constant for the life
        # of this stage instance, so only (gen, decision_count,
        # value_version, structure_version) actually varies -- a growing
        # dict would retain every past generation's prepared reference for
        # as long as this stage instance is reused.
        self._prepared_cache_key: tuple[int, int, int, int, int] | None = None
        self._prepared_cache_value: object = None

    def _resolve_stage(
        self,
        bindings: Mapping[str, object],
        defaults: dict[tuple[str, str], object],
    ) -> Stage:
        return AcquisitionStage(
            _resolve_reference(self, "_acquisition", bindings, defaults),
            cbmanager=_snapshot_cbmanager(bindings),
        )

    def execute(self, state: OptimizationState) -> OptimizationState:
        candidates = state.offspring
        assert candidates is not None

        if self._cbmanager is not None:
            _dispatch_callback(
                self._cbmanager,
                AcquisitionStartEvent(ctx=state, offspring=candidates),
            )

        if len(candidates) == 0:
            result = AcquisitionResult(scores=np.empty(0, dtype=np.float64))
        else:
            archive = state.archive
            key = (
                id(self._acquisition),
                state.gen,
                state.decision_count,
                archive.value_version,
                archive.structure_version,
            )
            progress = Progress(
                step=state.get_state(RUNTIME_STEP),
                fe=state.get_state(EVALUATIONS_COUNT),
                decision_count=state.decision_count,
                gen=state.gen,
            )
            if key != self._prepared_cache_key:
                self._prepared_cache_value = self._acquisition.prepare(
                    archive, rng=state.rng, progress=progress
                )
                self._prepared_cache_key = key
            prepared = self._prepared_cache_value

            raw = self._acquisition.evaluate(
                _encode_features(
                    state.problem.space,
                    candidates.genomes,
                    _prepared_feature_encoder(state),
                ),
                state.predictions,
                archive,
                rng=state.rng,
                prepared=prepared,
                progress=progress,
            )
            scores = (
                None
                if raw.scores is None
                else np.array(raw.scores, dtype=np.float64, copy=True)
            )
            if scores is not None and scores.shape != (len(candidates),):
                raise ValidationError(
                    f"{type(self._acquisition).__name__}.evaluate() returned "
                    f"scores with shape {scores.shape}, expected "
                    f"({len(candidates)},)."
                )
            result = AcquisitionResult(scores=scores, artifacts=deepcopy(raw.artifacts))

        if self._cbmanager is not None:
            _dispatch_callback(
                self._cbmanager,
                AcquisitionEndEvent(ctx=state, offspring=candidates, result=result),
            )

        # Keep the complete result alive until planning.  In particular,
        # joint acquisitions may put candidate ordering or covariance data in
        # artifacts; reconstructing AcquisitionResult from scores loses it.
        return state.replace(
            scores=result.scores,
            acquisition_result=AcquisitionResult(
                scores=result.scores,
                artifacts=deepcopy(result.artifacts),
            ),
        )


class TopKSelectionStage(Stage):
    """Select the top-k offspring by surrogate score.

    Reads ``state.scores`` and ``state.offspring``, replaces
    ``state.offspring`` with the top-k candidates sorted highest-score first.

    Parameters
    ----------
    k : int
        Number of candidates to keep.
    """

    name = "top_k_selection"
    label = "Top-k pre-selection"
    notation = r"$\mathcal{Q} \leftarrow \text{top-}k(\mathcal{Q}, \mathbf{s})$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(PROPOSALS_OFFSPRING, SCORES), writes=(PROPOSALS_OFFSPRING,)
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare this stage's state-only flow."""
        return StageFlowSummary()

    def __init__(self, k: int) -> None:
        super().__init__()
        self._k = k

    def execute(self, state: OptimizationState) -> OptimizationState:
        assert state.offspring is not None
        assert state.scores is not None
        idx = np.argsort(-state.scores)
        selected = state.offspring.extract(idx[: self._k])
        return state.replace(offspring=selected)


class SortByScoreStage(Stage):
    """Sort all offspring by surrogate score descending, keeping every candidate.

    Unlike :class:`TopKSelectionStage`, no candidates are discarded.  Used in
    IB-style strategies where :class:`TellStage` receives *all* offspring sorted
    by score while only a top fraction receives true evaluation.

    Reads ``state.scores`` and ``state.offspring``, returns state with both
    arrays reordered by descending score.
    """

    name = "sort_by_score"
    label = "Sort offspring by score"
    notation = r"$\mathcal{Q} \leftarrow \text{sort\_desc}(\mathcal{Q},\,\mathbf{s})$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(PROPOSALS_OFFSPRING, SCORES),
            writes=(PROPOSALS_OFFSPRING, SCORES),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare this stage's state-only flow."""
        return StageFlowSummary()

    def execute(self, state: OptimizationState) -> OptimizationState:
        assert state.offspring is not None
        assert state.scores is not None
        idx = np.argsort(-state.scores)
        return state.replace(
            offspring=state.offspring.extract(idx),
            scores=state.scores[idx],
        )


class TrueEvaluationStage(Stage):
    """Evaluate offspring with the true objective function.

    Reads ``state.offspring``, evaluates all candidates, updates their
    ``f / g / cv`` attributes in-place, increments ``state.fe``, and writes
    the evaluated sub-population to ``state.evaluated_offspring``.

    Parameters
    ----------
    evaluator : Evaluator
        Evaluator that calls the true objective function.
    cbmanager : CallbackManager or None
        If provided, PostEvaluationEvent is dispatched after evaluation.
    n_eval : int, callable, or None
        Number of candidates to evaluate from the head of the offspring
        population.  If callable, it receives the current
        :class:`~saealib.context.OptimizationState` and must return an int
        (e.g. ``lambda s: max(1, int(ratio * len(s.offspring)))``).
        ``None`` means evaluate all.
    """

    name = "true_evaluation"
    label = "True objective evaluation"
    notation = r"$\mathcal{Q}_{eval} \leftarrow \text{eval}(\mathcal{Q})$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(PROPOSALS_OFFSPRING,),
            writes=(PROPOSALS_OFFSPRING, EVALUATED_OFFSPRING, EVALUATIONS_COUNT),
            components=(("_evaluator", self._evaluator),),
            unresolved=_unresolved_reference_roles(self),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare the genome input and observation output."""
        evaluator = _flow_call("evaluator", "evaluator", "_evaluator")
        return StageFlowSummary(
            calls=(evaluator,),
            edges=(
                _state_input(
                    evaluator,
                    "genomes",
                    PROPOSALS_OFFSPRING,
                    (Transform(name="extract_population_genomes"),),
                ),
                FlowEdge(
                    source=CallOutput(call=evaluator, port="observations"),
                    target=StateValue(key=EVALUATED_OFFSPRING),
                    transforms=(Transform(name="apply_observations"),),
                ),
            ),
        )

    def __init__(
        self,
        evaluator: Evaluator | ComponentRef,
        cbmanager: CallbackManager | None = None,
        n_eval: int | Callable[[OptimizationState], int] | None = None,
    ) -> None:
        super().__init__()
        component, reference = _component_or_reference(evaluator)
        if component is None and reference is None:
            raise ValidationError(
                "TrueEvaluationStage requires an evaluator or a (slot, role) reference"
            )
        if reference is not None and cbmanager is not None:
            raise ValidationError(
                "TrueEvaluationStage takes no cbmanager next to a reference; "
                "callbacks come from the plan's binding snapshot"
            )
        self._evaluator: Any = component
        self._refs = (("_evaluator", reference),) if reference is not None else ()
        self._cbmanager = None if reference is not None else cbmanager
        self._n_eval = n_eval

    def _resolve_stage(
        self,
        bindings: Mapping[str, object],
        defaults: dict[tuple[str, str], object],
    ) -> Stage:
        return TrueEvaluationStage(
            _resolve_reference(self, "_evaluator", bindings, defaults),
            cbmanager=_snapshot_cbmanager(bindings),
            n_eval=self._n_eval,
        )

    def execute(self, state: OptimizationState) -> OptimizationState:
        candidates = state.offspring
        assert candidates is not None
        if self._n_eval is None:
            n = len(candidates)
        elif isinstance(self._n_eval, int):
            n = self._n_eval
        else:
            n = self._n_eval(state)
        n = min(n, len(candidates))

        result = self._evaluator.evaluate_batch(
            candidates.genomes.take(np.arange(n)), state.problem
        )
        values = {"f": result.f, "g": result.g, "cv": result.cv}
        _set_objectives_true(candidates, values, n)
        candidates.update_rows(np.arange(n), values)

        evaluated = candidates.extract(list(range(n)))
        if "id" in candidates.schema:
            evaluated_ids = np.asarray(candidates.get_array("id")[:n], dtype=np.int64)
        else:
            evaluated_ids = np.arange(n, dtype=np.int64)
        request_id = int(state.request_id_allocator.allocate(1)[0])
        observe_true_evaluation(state, evaluated_ids, result, request_id=request_id)
        counted = _count_evaluated(
            state,
            evaluated_ids,
            report=_EvaluationReport(
                request_id=request_id,
                candidate_ids=evaluated_ids,
                status=EvaluationStatus.COMPLETED,
                origin_kind=ORIGIN_KIND_FLOW,
                dispatch=(
                    None
                    if self._cbmanager is None
                    else lambda event: _dispatch_callback(self._cbmanager, event)
                ),
            ),
        )

        if self._cbmanager is not None:
            _dispatch_callback(
                self._cbmanager, PostEvaluationEvent(ctx=state, offspring=evaluated)
            )

        return counted.replace(
            offspring=candidates,
            evaluated_offspring=evaluated,
        )


class ArchiveUpdateStage(Stage):
    """Append evaluated offspring to archive and Pareto archive.

    Reads ``state.evaluated_offspring`` and appends each individual to
    ``state.archive`` and ``state.pareto_archive`` (both are controlled
    mutable exceptions — append-only in-place updates).
    """

    name = "archive_update"
    label = "Archive update"
    notation = r"$\mathcal{A} \leftarrow \mathcal{A} \cup \mathcal{Q}_{eval}$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(
                EVALUATED_OFFSPRING,
                ARCHIVES_MAIN,
                ARCHIVES_PARETO,
                EVALUATIONS_PLAN,
                EVALUATIONS_PLAN_STATE,
            ),
            writes=(ARCHIVES_MAIN, ARCHIVES_PARETO, EVALUATED_OFFSPRING),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare this stage's state-only flow."""
        return StageFlowSummary()

    def execute(self, state: OptimizationState) -> OptimizationState:
        evaluated = state.evaluated_offspring
        assert evaluated is not None
        has_id = "id" in evaluated.schema
        append_archive_rows(
            state.archive, state.pareto_archive, evaluated, range(len(evaluated))
        )
        if has_id and len(evaluated):
            _, first = np.unique(evaluated.get_array("id"), return_index=True)
            evaluated_for_feedback = evaluated.extract(np.sort(first))
            return state.replace(evaluated_offspring=evaluated_for_feedback)
        return state


class FeedbackStage(Stage):
    """Copy evaluated objective channels into the offspring batch."""

    name = "feedback"
    label = "Apply feedback"
    notation = r"$\mathcal{Q} \leftarrow \mathrm{feedback}(\mathcal{Q})$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(
                PROPOSALS_OFFSPRING,
                EVALUATED_OFFSPRING,
                EVALUATION_NEW_IDS,
                SURROGATES_PREDICTIONS,
                EVALUATIONS_PLAN,
                EVALUATIONS_PLAN_STATE,
                POPULATIONS_MAIN,
            ),
            writes=(PROPOSALS_OFFSPRING, FEEDBACK_RESULT),
            components=(("_builder", self._builder),),
            unresolved=_unresolved_reference_roles(self),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare feedback inputs and output."""
        builder = _flow_call("builder", "feedback_builder", "_builder")
        return StageFlowSummary(
            calls=(builder,),
            edges=(
                _state_input(builder, "candidates", PROPOSALS_OFFSPRING),
                _state_input(builder, "prediction", SURROGATES_PREDICTIONS),
                _state_input(
                    builder,
                    "evaluation",
                    EVALUATED_OFFSPRING,
                    (Transform(name="extract_evaluation_observations"),),
                ),
                _state_input(builder, "evaluated_indices", EVALUATION_NEW_IDS),
                _state_output(builder, "feedback", FEEDBACK_RESULT),
            ),
        )

    def __init__(
        self,
        builder: FeedbackBuilder | None | ComponentRef = None,
    ) -> None:
        super().__init__()
        _, reference = _component_or_reference(builder)
        self._builder: Any = (
            (builder or TrueOnlyFeedback()) if reference is None else None
        )
        self._refs = (("_builder", reference),) if reference is not None else ()

    #: Created once per plan when the feedback_builder slot is empty.
    _reference_default = staticmethod(TrueOnlyFeedback)

    def _resolve_stage(
        self,
        bindings: Mapping[str, object],
        defaults: dict[tuple[str, str], object],
    ) -> Stage:
        return FeedbackStage(_resolve_reference(self, "_builder", bindings, defaults))

    def execute(self, state: OptimizationState) -> OptimizationState:
        offspring = state.offspring
        evaluated = state.evaluated_offspring
        if offspring is None:
            return state
        evaluation = None
        if evaluated is not None and len(evaluated):
            if "id" in evaluated.schema:
                ids = np.array(evaluated.get_array("id"), dtype=np.int64, copy=True)
            else:
                ids = np.array(state.evaluation_new_ids, dtype=np.int64, copy=True)
            evaluation = EvaluationResult(
                np.array(evaluated.f, dtype=np.float64, copy=True),
                np.array(evaluated.g, dtype=np.float64, copy=True),
                np.array(evaluated.cv, dtype=np.float64, copy=True),
                candidate_ids=ids,
            )
        result = self._builder.build(
            offspring,
            state.predictions,
            evaluation,
            state.evaluation_new_ids,
            state.problem,
            population=state.population,
            comparator=state.comparator,
        )
        if len(result.candidate_ids) == 0:
            return state.replace(feedback_result=result)
        if "id" not in offspring.schema:
            rows = [int(candidate_id) for candidate_id in result.candidate_ids]
        else:
            ids = offspring.get_array("id")
            rows = []
            for candidate_id in result.candidate_ids:
                matches = np.flatnonzero(ids == candidate_id)
                if len(matches) != 1:
                    raise ValidationError(
                        f"feedback candidate ID {candidate_id} is not in offspring"
                    )
                rows.append(int(matches[0]))
        values = {"f": result.f}
        if result.g is not None and "g" in offspring.schema:
            values["g"] = result.g
        if result.cv is not None and "cv" in offspring.schema:
            values["cv"] = result.cv
        _set_objective_source(offspring, values, result.source, len(rows))
        offspring.update_rows(np.asarray(rows, dtype=np.intp), values)
        return state.replace(offspring=offspring, feedback_result=result)


class TellStage(Stage):
    """Update the population via the algorithm's tell() method.

    Reads ``state.offspring`` (the full candidate population, including
    both surrogate-scored and true-evaluated individuals, as the algorithm
    expects) and calls ``algorithm.tell()``.

    Parameters
    ----------
    algorithm : Algorithm
        The evolutionary algorithm that updates the population.
    """

    name = "tell"
    label = "Update population"
    notation = r"$P \leftarrow \text{tell}(P, \mathcal{Q})$"

    def contract(self) -> ComponentContract:
        return _stage_contract(
            reads=(
                PROPOSALS_OFFSPRING,
                PROPOSALS_CURRENT,
                FEEDBACK_RESULT,
                EVALUATED_OFFSPRING,
                EVALUATIONS_PLAN,
                EVALUATIONS_PLAN_STATE,
                EVALUATION_UPDATES,
            ),
            writes=(),
            components=(("_algorithm", self._algorithm),),
            unresolved=_unresolved_reference_roles(self),
        )

    def flow_summary(self) -> StageFlowSummary:
        """Declare the feedback input to the algorithm."""
        consumer = _flow_call("algorithm", "feedback_consumer", "_algorithm")
        return StageFlowSummary(
            calls=(consumer,),
            edges=(_state_input(consumer, "feedback", FEEDBACK_RESULT),),
        )

    def __init__(
        self,
        algorithm: Algorithm | Proposer | FeedbackConsumer | ComponentRef,
        *,
        channel: FeedbackChannel = TRUE,
    ) -> None:
        super().__init__()

        component, reference = _component_or_reference(algorithm)
        if component is None and reference is None:
            raise ValidationError(
                "TellStage requires an algorithm or a (slot, role) reference"
            )
        self._proxy = _DispatchProxy()
        self._channel = channel
        self._algorithm: Any = component
        self._refs = (("_algorithm", reference),) if reference is not None else ()
        if reference is not None:
            self._state_reads = (POPULATIONS_MAIN, RUNTIME_RNG)
        else:
            self._state_reads = _component_state_reads(component)

    def _resolve_stage(
        self,
        bindings: Mapping[str, object],
        defaults: dict[tuple[str, str], object],
    ) -> Stage:
        return TellStage(
            _resolve_reference(self, "_algorithm", bindings, defaults),
            channel=self._channel,
        )

    def to_pseudocode(self, *, expand: bool = False, indent: int = 0) -> str:
        r"""Expand into per-step lines via ``Algorithm.tell_notation``."""
        prefix = "  " * indent
        tell_notation: list[str] | None = getattr(
            self._algorithm, "tell_notation", None
        )
        if expand and tell_notation:
            label = self.label or self.name
            lines = "\n".join(f"{prefix}  \\State {n}" for n in tell_notation)
            return f"{prefix}\\Comment{{{label}}}\n{lines}"
        return f"{prefix}\\State {self.notation}"

    def execute(self, state: OptimizationState) -> OptimizationState:
        result = state.feedback_result
        if state.offspring is None or result is None or len(result.candidate_ids) == 0:
            return state
        try:
            proposal_id = int(state.get_state(PROPOSALS_CURRENT))
        except KeyError:
            raise ValidationError("feedback proposal ID is missing")
        sequence, final = _sync_feedback_metadata(state, self._channel)
        feedback = _feedback_batch_from_result(
            result,
            proposal_id=proposal_id,
            channel=self._channel,
            final=final,
            sequence=sequence,
        )
        deliver_feedback(
            self._algorithm,
            feedback,
            state,
            reads=self._state_reads,
            dispatch=cast(Callable[[object], None], self._proxy.dispatch),
        )
        return state


def discover_builtin_stages() -> tuple[type[Stage], ...]:
    """Return the operational Stage classes shipped with SAEALib.

    This is the single production inventory used by tooling that needs to
    inspect all built-in stages.  It intentionally excludes ``Stage`` and
    ``Pipeline`` themselves, as well as user-defined subclasses.
    """
    return tuple(
        cls
        for cls in vars(sys.modules[__name__]).values()
        if isinstance(cls, type)
        and cls is not Stage
        and issubclass(cls, Stage)
        and cls.__module__ == __name__
        and "contract" in cls.__dict__
    )


class _ContractProbe:
    """Side-effect-free held component used for contract introspection."""

    def contract(self) -> ComponentContract:
        return ComponentContract()

    def ask(self, request: object, state: object) -> object:
        del request, state
        return None

    def tell(self, feedback: object, state: object) -> object:
        del feedback, state
        return None


def _builtin_stage_instances_for_contracts() -> tuple[Stage, ...]:
    """Build minimal instances for tooling that calls each ``contract()``."""
    instances: list[Stage] = []
    for stage_type in discover_builtin_stages():
        positional: list[object] = []
        keyword: dict[str, object] = {}
        for parameter in inspect.signature(stage_type).parameters.values():
            if parameter.default is not inspect.Parameter.empty:
                continue
            value: object = _ContractProbe()
            if parameter.name == "k":
                value = 1
            elif parameter.name == "gen_ctrl":
                value = 0
            if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                positional.append(value)
            else:
                keyword[parameter.name] = value
        constructor = cast(Callable[..., Stage], stage_type)
        instances.append(constructor(*positional, **keyword))
    return tuple(instances)
