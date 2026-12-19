"""Direct strategy expressed as a flow template.

The strategy's flow is a declaration whose Stages reference components by
``(slot, role)``; preparation resolves the references from the binding
snapshot of each plan, so Direct lowers to the same structured plan shape
as the other built-in strategies (a structured plan without regions).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from saealib.algorithms.base import _require_role
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import _OMITTED, OptimizationStrategy, Proposal
from saealib.execution.evaluator import EvaluationResult
from saealib.pipeline import ComponentRef, Pipeline
from saealib.policies.evaluation import EvaluateAll
from saealib.policies.feedback import TrueOnlyFeedback, _set_objective_source
from saealib.registry import register
from saealib.stages import (
    ArchiveUpdateStage,
    AskStage,
    CountGenerationStage,
    EvaluationAcknowledgeStage,
    EvaluationApplyStage,
    EvaluationCollectStage,
    EvaluationPlanStage,
    EvaluationSubmitStage,
    FeedbackStage,
    TellStage,
)
from saealib.strategies.base import (
    TemplateStrategy,
    _driver_children,
    _driver_kwargs,
)

_OWNER = "a driven Direct strategy"
_REFILL_ALGORITHM_REFUSAL = (
    "a refilling Direct strategy lets a plan outlive the step that proposed "
    "it and cannot run an algorithm that has a single pending ask or updates "
    "every row of the working population; DirectStrategy() waits for its "
    "proposal and can run such an algorithm"
)


def build_direct_template(n_offspring: int | None = None) -> Pipeline:
    """Build the direct flow declaration for ``n_offspring`` per step.

    The declaration holds :class:`~saealib.pipeline.ComponentRef` references
    only; components are resolved per plan at preparation time.  Its Stages
    declare the optimization-state execution boundary: every Stage runs with
    the run's own state as ctx, so component code and callback handlers see
    the run state (callback events carry the state ctx, not the
    declared-reads transaction ctx).
    """
    steps = [
        CountGenerationStage(),
        AskStage(ComponentRef("proposer"), n_offspring=n_offspring),
        EvaluationPlanStage(ComponentRef("evaluation_planner")),
        EvaluationSubmitStage(ComponentRef("evaluator")),
        EvaluationCollectStage(ComponentRef("evaluator")),
        EvaluationApplyStage(),
        ArchiveUpdateStage(),
        FeedbackStage(ComponentRef("feedback_builder")),
        TellStage(ComponentRef("feedback_consumer")),
        EvaluationAcknowledgeStage(ComponentRef("evaluator")),
    ]
    for stage in steps:
        stage.execution_boundary = "state"
    return Pipeline(name="direct", steps=steps)


@register()
class DirectStrategy(TemplateStrategy):
    """Plain EA strategy without surrogate scoring.

    Every candidate produced by :meth:`~saealib.algorithms.Algorithm.ask` is
    evaluated with the true objective function.  No surrogate manager is
    required.
    """

    requires_surrogate: bool = False  # ty: ignore[incompatible-mutable-override]

    evaluation_planner = EvaluateAll()
    feedback_builder = TrueOnlyFeedback()

    _node_namespace = ""
    _DRIVER_CHILD_NAMES = ("algorithm", "evaluation_planner", "feedback_builder")

    def _default_components(self) -> Mapping[str, object]:
        return {
            "evaluation_planner": self.evaluation_planner,
            "feedback_builder": self.feedback_builder,
        }

    def __init__(self, n_offspring: int | None = None, **children: Any) -> None:
        if n_offspring is not None and n_offspring < 1:
            raise ValidationError("n_offspring must be positive")
        self.n_offspring = n_offspring
        self.children = _driver_children(
            type(self).__name__, self._DRIVER_CHILD_NAMES, children
        )
        super().__init__(build_direct_template(n_offspring))
        self._generated_ask = self.declaration.find("ask")

    def _restore_missing_declaration(self) -> Pipeline:
        return build_direct_template(getattr(self, "n_offspring", None))

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        self.__dict__.setdefault("_generated_ask", declaration.find("ask"))

    def build_template(self) -> Pipeline:
        """Return the declaration with the current offspring count."""
        if isinstance(self._generated_ask, AskStage):
            self._generated_ask._set_n_offspring(self.n_offspring)
        return self.declaration

    def _for_driver(
        self,
        *,
        algorithm: Any = _OMITTED,
        evaluation_planner: Any = _OMITTED,
        feedback_builder: Any = _OMITTED,
    ) -> _DirectStrategyComponent:
        """Return this strategy's settings as a driven-run strategy component."""
        values = _driver_kwargs(
            self.children,
            {
                "algorithm": algorithm,
                "evaluation_planner": evaluation_planner,
                "feedback_builder": feedback_builder,
            },
            _OMITTED,
        )
        return _direct_component(
            n_offspring=self.n_offspring,
            supports_async_refill=bool(self.supports_async_refill),
            **values,
        )


@register()
class SteadyStateStrategy(DirectStrategy):
    """Evaluate one candidate per step and refill asynchronous worker slots."""

    supports_async_refill: bool = True

    def __init__(self, **children: Any) -> None:
        super().__init__(n_offspring=1, **children)

    def _restore_missing_declaration(self) -> Pipeline:
        return build_direct_template(1)

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        self.__dict__.setdefault("_generated_ask", declaration.find("ask"))

    def build_template(self) -> Pipeline:
        """Keep the flow at one candidate per step."""
        if isinstance(self._generated_ask, AskStage):
            self._generated_ask._set_n_offspring(1)
        return self.declaration

    def _for_driver(
        self,
        *,
        algorithm: Any = _OMITTED,
        evaluation_planner: Any = _OMITTED,
        feedback_builder: Any = _OMITTED,
    ) -> _DirectStrategyComponent:
        """Return one candidate per step with refilling worker slots."""
        values = _driver_kwargs(
            self.children,
            {
                "algorithm": algorithm,
                "evaluation_planner": evaluation_planner,
                "feedback_builder": feedback_builder,
            },
            _OMITTED,
        )
        return _direct_component(
            n_offspring=1,
            supports_async_refill=True,
            **values,
        )


class _DirectStrategyComponent(OptimizationStrategy):
    """Direct strategy of a driven run: vary once, evaluate all, tell once.

    Proposes ``n_offspring`` candidates through the algorithm child, asks the
    planner child for one plan, and applies the delivery once the run reports
    that plan complete.  It builds neither a score nor a prediction.  A
    component that declares ``supports_async_refill`` lets a plan outlive the
    step that proposed it and refuses an algorithm that has a single pending
    ask or updates every row of the working population, because its next ask
    or update would overwrite or assume state an earlier plan has not applied
    yet.
    """

    requires_surrogate: bool = False
    _required_children: tuple[str, ...] = (
        "algorithm",
        "evaluation_planner",
        "feedback_builder",
    )

    def __init__(
        self,
        *,
        n_offspring: int | None,
        algorithm: Any,
        evaluation_planner: Any,
        feedback_builder: Any,
        supports_async_refill: bool = False,
    ) -> None:
        if supports_async_refill and not _allows_refill(algorithm):
            raise ConfigurationError(_REFILL_ALGORITHM_REFUSAL)
        self.n_offspring = n_offspring
        self.algorithm = algorithm
        self.evaluation_planner = evaluation_planner
        self.feedback_builder = feedback_builder
        self.supports_async_refill = bool(supports_async_refill)

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Any, ...]:
        """Refuse a refill capability the bound algorithm cannot honour."""
        del problem, population_size
        if self.supports_async_refill and not _allows_refill(self.algorithm):
            raise ConfigurationError(_REFILL_ALGORITHM_REFUSAL)
        return ()

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Return the proposal of one step."""
        del progress
        if comparator is None:
            raise ConfigurationError(
                "a driven Direct strategy ranks its survivors with the root's "
                "comparator, and the run holds none"
            )
        full = _requires_full_population(self.algorithm)
        if not len(population):
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        if full:
            if limit is not None and limit < len(population):
                return Proposal(
                    candidates=population.empty_like(capacity=0), generations=0
                )
            target = len(population)
        else:
            target = (
                self.n_offspring if self.n_offspring is not None else len(population)
            )
            if limit is not None:
                target = min(target, limit)
        candidates = self.algorithm.ask(
            population, archive, n_offspring=target, comparator=comparator
        )
        if not len(candidates):
            return Proposal(candidates=candidates, generations=0)
        if full and len(candidates) != len(population):
            raise ValidationError(
                "an algorithm that updates every row of the working population "
                "needs one candidate per row, and its proposal carries "
                f"{len(candidates)} for {len(population)} rows"
            )
        plan = self.evaluation_planner.plan(candidates, None)
        _require_plan(
            plan,
            limit,
            ids=(
                np.asarray(candidates.get_array("id"), dtype=np.int64) if full else None
            ),
        )
        return Proposal(candidates=candidates, plan=plan, generations=1)

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator: Any = None,
    ) -> None:
        """Feed the evaluated proposal back and select the survivors."""
        del archive, progress
        if comparator is None:
            raise ConfigurationError(
                "a driven Direct strategy selects its survivors with the root's "
                "comparator, and the run holds none"
            )
        candidates = results.candidates
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        arrived = np.asarray(results.arrived, dtype=bool) & np.asarray(
            results.evaluated, dtype=bool
        )
        rows = np.flatnonzero(arrived)
        evaluation = None
        if len(rows):
            evaluation = EvaluationResult(
                candidates.get_array("f")[rows],
                candidates.get_array("g")[rows],
                candidates.get_array("cv")[rows],
                candidate_ids=ids[rows],
            )
        feedback = self.feedback_builder.build(
            candidates,
            None,
            evaluation,
            ids[rows],
            population=population,
            comparator=comparator,
        )
        if not len(feedback.candidate_ids):
            return
        offspring = _offspring_for_feedback(candidates, ids, rows, feedback)
        if _requires_full_population(self.algorithm) and len(
            feedback.candidate_ids
        ) != len(candidates):
            return
        self.algorithm.tell(population, offspring, feedback, comparator=comparator)


def _direct_component(
    *,
    n_offspring: int | None,
    algorithm: Any,
    evaluation_planner: Any = None,
    feedback_builder: Any = None,
    supports_async_refill: bool = False,
) -> _DirectStrategyComponent:
    """Return the driven Direct strategy component for ``n_offspring``.

    ``algorithm`` carries the ``algorithm`` role.  An omitted planner or
    feedback component is built fresh from the driven defaults; an explicit one
    is checked for its role and placed as the instance given.  A component that
    declares ``supports_async_refill`` is refused an algorithm that has a
    single pending ask or updates every row of the working population, before
    anything is evaluated.
    """
    provenance: list[tuple[str, str, str, int]] = []
    algorithm = _require_role(algorithm, "algorithm", owner=_OWNER)
    if evaluation_planner is None:
        evaluation_planner = EvaluateAll()._for_driver()
        provenance.append(
            (
                "evaluation_planner",
                "framework default",
                "EvaluateAll is the default evaluation planner for DirectStrategy.",
                id(evaluation_planner),
            )
        )
    else:
        evaluation_planner = _require_role(
            evaluation_planner, "evaluation_planner", owner=_OWNER
        )
    if feedback_builder is None:
        feedback_builder = TrueOnlyFeedback()
        provenance.append(
            (
                "feedback_builder",
                "framework default",
                "TrueOnlyFeedback is the default feedback builder for DirectStrategy.",
                id(feedback_builder),
            )
        )
    else:
        feedback_builder = _require_role(feedback_builder, "feedback", owner=_OWNER)
    component = _DirectStrategyComponent(
        n_offspring=n_offspring,
        algorithm=algorithm,
        evaluation_planner=evaluation_planner,
        feedback_builder=feedback_builder,
        supports_async_refill=bool(supports_async_refill),
    )
    if provenance:
        component._default_component_provenance = tuple(provenance)
    return component


def _require_plan(plan: Any, limit: int | None, ids: np.ndarray | None = None) -> None:
    """Refuse a plan a Direct step cannot run to completion.

    ``ids`` are the candidates of a proposal whose every row the algorithm
    updates; the plan must then evaluate exactly that set.

    Raises
    ------
    ValidationError
        If the plan names an unknown completion rule, carries a malformed
        promotion plan, carries an empty request, evaluates more rows than the
        trial's remaining budget, or misses or replaces a candidate of ``ids``.
    """
    if plan.completion_rule not in {"all_requests_completed", "fidelity_promotion"}:
        raise ValidationError(
            "a driven Direct strategy waits for every request of its plan or "
            "continues a fidelity promotion, so its completion rule cannot be "
            f"{plan.completion_rule!r}"
        )
    if plan.completion_rule == "fidelity_promotion":
        if len(plan.requests) != 1:
            raise ValidationError(
                "a fidelity_promotion plan carries one low-fidelity request, "
                f"and this plan carries {len(plan.requests)}"
            )
        if plan.requests[0].replicates != 1:
            raise ValidationError(
                "a fidelity_promotion plan evaluates its low-fidelity rows once"
            )
        if plan.requests[0].metadata.get("next_fidelity") is None:
            raise ValidationError(
                "a fidelity_promotion plan must name the next_fidelity of its "
                "continuation"
            )
    rows = 0
    for request in plan.requests:
        if not len(request.candidate_ids):
            raise ValidationError(
                "a driven Direct step returns EvaluationPlan() when its "
                "proposal has nothing to evaluate, so a request cannot carry "
                "an empty candidate ID list"
            )
        rows += len(request.candidate_ids) * request.replicates
    if limit is not None and rows > limit:
        raise ValidationError(
            f"the plan evaluates {rows} rows and the trial may evaluate {limit}"
        )
    if ids is None:
        return
    covered = [
        np.asarray(request.candidate_ids, dtype=np.int64) for request in plan.requests
    ]
    planned = np.concatenate(covered) if covered else np.empty(0, dtype=np.int64)
    if len(planned) != len(ids) or set(planned.tolist()) != set(ids.tolist()):
        raise ValidationError(
            "an algorithm that updates every row of the working population needs "
            f"one evaluated row per candidate, and the plan evaluates "
            f"{len(planned)} rows for {len(ids)} candidates"
        )


def _requires_full_population(algorithm: Any) -> bool:
    """Return whether ``algorithm`` updates from a proposal whose rows all arrived."""
    return bool(getattr(algorithm, "_requires_full_population", False))


def _allows_refill(algorithm: Any) -> bool:
    """Return whether ``algorithm`` can run while an earlier ask is in flight."""
    return not _requires_full_population(algorithm) and bool(
        getattr(algorithm, "_allows_concurrent_asks", True)
    )


def _offspring_for_feedback(
    candidates: Any, ids: np.ndarray, rows: np.ndarray, feedback: Any
) -> Any:
    """Return the offspring rows a feedback return names, in its order.

    A candidate that is not a successful row of the delivery is refused with
    `ValidationError` before the selection runs.
    """
    positions = {int(ids[row]): int(row) for row in rows}
    order: list[int] = []
    for value in feedback.candidate_ids:
        candidate_id = int(value)
        if candidate_id not in positions:
            raise ValidationError(
                f"the feedback builder returned candidate {candidate_id}, which "
                "the delivery did not evaluate"
            )
        order.append(positions[candidate_id])
    offspring = candidates.extract(np.asarray(order, dtype=np.intp))
    values = {"f": feedback.f}
    if feedback.g is not None:
        values["g"] = feedback.g
    if feedback.cv is not None:
        values["cv"] = feedback.cv
    _set_objective_source(offspring, values, feedback.source, len(offspring))
    offspring.update_rows(np.arange(len(offspring)), values)
    return offspring
