"""Direct evaluation of proposed candidates."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.algorithm.base import (
    _population_size_of,
    _require_role,
)
from saealib.evaluation_planner import EvaluateAll
from saealib.evaluator import EvaluationResult
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._active_optimization import _current_optimization
from saealib.feedback import (
    FeedbackResult,
    TrueOnly,
    _set_objective_source,
)
from saealib.population._population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)
from saealib.registry import register
from saealib.strategy import Proposal
from saealib.strategy.base import OptimizationStrategy
from saealib.surrogate._prediction_meaning import _declares


def _refill_algorithm_refusal(strategy: Any) -> str:
    """Return why a refilling strategy refuses an algorithm."""
    return (
        f"a refilling {_component_name(strategy)} lets a plan outlive the step "
        "that proposed it and cannot run an algorithm that has a single "
        "pending ask or updates every row of the working population; "
        "strategy.Direct() waits for its proposal and can run such an algorithm"
    )


@register("strategy.Direct")
class Direct(OptimizationStrategy):
    """Plain EA strategy without surrogate scoring.

    Every candidate produced by :meth:`~saealib.algorithm.Algorithm.ask` is
    evaluated with the true objective function.  No surrogate manager is
    required.
    """

    requires_surrogate: bool = False
    supports_async_refill: bool = False
    _node_namespace = ""
    _required_children: tuple[str, ...] = (
        "algorithm",
        "evaluation_planner",
        "feedback",
    )
    _single_children: tuple[str, ...] = _required_children
    algorithm: Any
    evaluation_planner: Any
    feedback: Any

    def __init__(
        self,
        n_offspring: int | None = None,
        *,
        algorithm: Any = None,
        evaluation_planner: Any = None,
        feedback: Any = None,
    ) -> None:
        if n_offspring is not None:
            n_offspring = _positive_int("n_offspring", n_offspring)
        owner = f"a driven {_component_name(self)}"
        strategy_name = _component_name(self)
        provenance: list[tuple[str, str, str, int]] = []
        if algorithm is not None:
            algorithm = _require_role(algorithm, "algorithm", owner=owner)
            if self.supports_async_refill and not _allows_refill(algorithm):
                raise ConfigurationError(_refill_algorithm_refusal(self))
        if evaluation_planner is None:
            evaluation_planner = EvaluateAll()
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    f"evaluation_planner.EvaluateAll "
                    f"is the default evaluation planner for "
                    f"{strategy_name}.",
                    id(evaluation_planner),
                )
            )
        else:
            evaluation_planner = _require_role(
                evaluation_planner, "evaluation_planner", owner=owner
            )
        if feedback is None:
            feedback = TrueOnly()
            provenance.append(
                (
                    "feedback",
                    "framework default",
                    f"feedback.TrueOnly "
                    f"is the default feedback builder for {strategy_name}.",
                    id(feedback),
                )
            )
        else:
            feedback = _require_role(feedback, "feedback", owner=owner)
        self.n_offspring = n_offspring
        self.algorithm = algorithm
        self.evaluation_planner = evaluation_planner
        self.feedback = feedback
        if provenance:
            self._default_component_provenance = tuple(provenance)

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Any, ...]:
        """Refuse a refill capability the bound algorithm cannot honour."""
        del problem, population_size
        if (
            self.supports_async_refill
            and self.algorithm is not None
            and not _allows_refill(self.algorithm)
        ):
            raise ConfigurationError(_refill_algorithm_refusal(self))
        return ()

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Return the proposal of one step."""
        if comparator is None:
            raise ConfigurationError(
                f"a driven {_component_name(self)} ranks its survivors with the "
                "root's comparator, and the run holds none"
            )
        full = _requires_full_population(self.algorithm)
        if not len(population):
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        if full:
            target = len(population)
        else:
            target = (
                self.n_offspring
                if self.n_offspring is not None
                else (_population_size_of(self.algorithm) or len(population))
            )
        candidates = self.algorithm.ask(
            population,
            archive,
            n_offspring=target,
            comparator=comparator,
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
            ids=(
                np.asarray(candidates.get_array("id"), dtype=np.int64)
                if _needs_every_value(self.algorithm)
                else None
            ),
            owner=f"a driven {_component_name(self)}",
        )
        return Proposal(candidates=candidates, plan=plan, generations=1)

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator: Any = None,
    ) -> Any:
        """Feed the evaluated proposal back and return the next population."""
        del archive
        if comparator is None:
            raise ConfigurationError(
                f"a driven {_component_name(self)} selects its survivors with the "
                "root's comparator, and the run holds none"
            )
        candidates = results.candidates
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        arrived = np.asarray(results.evaluated, dtype=bool)
        if _requires_full_population(self.algorithm):
            if not results.final:
                return population
        else:
            arrived = arrived & np.asarray(results.arrived, dtype=bool)
        rows = np.flatnonzero(arrived)
        evaluation = None
        if len(rows):
            evaluation = EvaluationResult(
                candidates.get_array("f")[rows],
                candidates.get_array("g")[rows],
                candidate_ids=ids[rows],
            )
        feedback = self.feedback.build(
            candidates,
            None,
            evaluation,
            ids[rows],
            population=population,
            comparator=comparator,
        )
        return _tell_algorithm(
            self.algorithm,
            population,
            candidates,
            rows,
            _with_candidate_cv(feedback, candidates),
            comparator=comparator,
            final=results.final,
        )


@register("strategy.SteadyState")
class SteadyState(Direct):
    """Evaluate one candidate per step and refill asynchronous worker slots."""

    supports_async_refill: bool = True

    def __init__(
        self,
        *,
        algorithm: Any = None,
        evaluation_planner: Any = None,
        feedback: Any = None,
    ) -> None:
        super().__init__(
            n_offspring=1,
            algorithm=algorithm,
            evaluation_planner=evaluation_planner,
            feedback=feedback,
        )


def _require_plan(
    plan: Any,
    ids: np.ndarray | None = None,
    *,
    owner: str = "a driven strategy",
) -> None:
    """Refuse a plan the strategy's step cannot run to completion.

    ``ids`` are the candidates of a proposal whose every row the algorithm
    updates; the plan must then evaluate exactly that set.

    Raises
    ------
    ValidationError
        If the plan names an unknown completion rule, carries a malformed
        promotion plan, carries an empty request, or misses or replaces a
        candidate of ``ids``.
    """
    if plan.completion_rule not in {"all_requests_completed", "fidelity_promotion"}:
        raise ValidationError(
            f"{owner} waits for every request of its plan or continues a "
            "fidelity promotion, so its completion rule cannot be "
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
    for request in plan.requests:
        if not len(request.candidate_ids):
            raise ValidationError(
                f"{owner} "
                f"returns evaluation_planner.EvaluationPlan() when its proposal has "
                "nothing to evaluate, so a request cannot carry an empty "
                "candidate ID list"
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


def _takes_rows_without_value(algorithm: Any) -> bool:
    """Return whether ``algorithm`` updates from candidates that hold no value.

    A subclass that overrides ``tell`` without repeating the declaration needs
    every value.
    """
    return _declares(algorithm, "_takes_rows_without_value", ("tell",))


def _needs_every_value(algorithm: Any) -> bool:
    """Return whether ``algorithm`` cannot update when one candidate has no value."""
    return _requires_full_population(algorithm) and not _takes_rows_without_value(
        algorithm
    )


def _require_next_population(owner: Any, result: Any, population: Any) -> Any:
    """Return the next population a role method returned, refusing ``None``."""
    from saealib.population import Population

    if result is None:
        raise ConfigurationError(
            f"{_component_name(owner)} returned None instead of the next "
            "population; return the population unchanged when nothing changes",
            code="population_not_returned",
        )
    if not isinstance(result, Population):
        raise ConfigurationError(
            f"{_component_name(owner)} returned {_component_name(result)} instead of "
            "the next Population",
            code="population_not_returned",
        )
    if "id" in result.schema and len(result):
        import numpy as np

        ids = np.asarray(result.get_array("id")[: len(result)], dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
            raise ConfigurationError(
                f"{_component_name(owner)} returned a population whose candidate IDs "
                "are missing or repeated; repeated seats belong in the method's "
                "state, not as duplicate population rows",
                code="duplicate_population_ids",
            )
    del population
    return result


def _tell_algorithm(
    algorithm: Any,
    population: Any,
    candidates: Any,
    rows: np.ndarray,
    feedback: Any,
    *,
    comparator: Any,
    final: bool = True,
) -> Any:
    """Hand the rows of ``feedback`` to ``algorithm`` and return the next population.

    ``rows`` are the candidates the feedback may name.  An algorithm that takes
    rows without a value receives every candidate; one that needs every value
    keeps its population when a value is missing.
    """
    ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
    if _takes_rows_without_value(algorithm):
        feedback = _covering_every_candidate(feedback, candidates, ids, rows)
        rows = np.arange(len(ids))
    offspring = _offspring_for_feedback(candidates, ids, rows, feedback)
    missing = len(candidates) - len(feedback.candidate_ids)
    if missing and _requires_full_population(algorithm):
        if final:
            _warn_dropped_generation(algorithm, missing, len(candidates))
        return population
    if not len(feedback.candidate_ids):
        return population
    result = algorithm.tell(population, offspring, feedback, comparator=comparator)
    return _require_next_population(algorithm, result, population)


def _warn_dropped_generation(algorithm: Any, missing: int, total: int) -> None:
    """Warn once per run that a generation left the population unchanged."""
    run = getattr(_current_optimization(), "_run", None)
    if run is not None:
        if run._dropped_generation_warned:
            return
        run._dropped_generation_warned = True
    warnings.warn(
        f"{_component_name(algorithm)} needs a value for every candidate, and "
        f"{missing} of {total} candidates got none, so the population stays as it "
        "was; later generations of this run are not reported. Evaluate every "
        "candidate and retry failed evaluations, or use "
        "feedback=feedback.ComparatorWorstFallback() with a surrogate strategy.",
        RuntimeWarning,
        stacklevel=2,
    )


def _covering_every_candidate(
    feedback: Any, candidates: Any, ids: np.ndarray, evaluated_rows: np.ndarray
) -> Any:
    """Return ``feedback`` with a row for every candidate.

    A candidate the feedback gives no value holds NaN in ``f`` and ``g`` and an
    infinite ``cv``, which ranks it after every row that has a value.  A value for
    a candidate outside ``evaluated_rows`` is refused.
    """
    valued = ~np.isnan(feedback.f).any(axis=1)
    named = feedback.candidate_ids
    allowed = np.where(valued, np.isin(named, ids[evaluated_rows]), np.isin(named, ids))
    if not allowed.all():
        raise ValidationError(
            f"the feedback builder returned candidate {named[~allowed][0]}, which "
            "the delivery did not evaluate"
        )
    if valued.all() and len(named) == len(ids):
        return feedback
    row_of = {int(value): row for row, value in enumerate(ids)}
    rows = np.asarray([row_of[int(value)] for value in named[valued]], dtype=np.intp)
    f = np.full((len(ids), feedback.f.shape[1]), np.nan)
    f[rows] = feedback.f[valued]
    g = cv = None
    if "g" in candidates.schema:
        g = np.full((len(ids), *candidates.schema["g"].shape), np.nan)
        source = candidates.get_array("g")[rows]
        g[rows] = source if feedback.g is None else feedback.g[valued]
    if "cv" in candidates.schema:
        cv = np.full(len(ids), np.inf)
        source = candidates.get_array("cv")[rows]
        cv[rows] = source if feedback.cv is None else feedback.cv[valued]
    evaluated = np.zeros(len(ids), dtype=bool)
    evaluated[rows] = feedback.evaluated_mask[valued]
    codes = np.full(len(ids), UNKNOWN_SOURCE_CODE, dtype=np.uint8)
    codes[rows] = feedback.source[valued]
    artifacts: dict[str, np.ndarray] = {}
    if (
        CONSTRAINT_SOURCE_COLUMN in candidates.schema
        or CONSTRAINT_SOURCE_COLUMN in feedback.artifacts
    ):
        constraint_sources = np.full(
            len(ids),
            _CONSTRAINT_SOURCE_CODES["unrecorded"],
            dtype=np.uint8,
        )
        if CONSTRAINT_SOURCE_COLUMN in feedback.artifacts:
            provided = np.asarray(
                feedback.artifacts[CONSTRAINT_SOURCE_COLUMN], dtype=np.uint8
            )
            for index, candidate_id in enumerate(named):
                constraint_sources[row_of[int(candidate_id)]] = provided[index]
        else:
            for index, candidate_id in enumerate(named):
                if feedback.evaluated_mask[index]:
                    constraint_sources[row_of[int(candidate_id)]] = (
                        _CONSTRAINT_SOURCE_CODES["true"]
                    )
        artifacts[CONSTRAINT_SOURCE_COLUMN] = constraint_sources
    return FeedbackResult(ids, f, g, cv, evaluated, codes, artifacts)


def _allows_refill(algorithm: Any) -> bool:
    """Return whether ``algorithm`` can run while an earlier ask is in flight."""
    return not _requires_full_population(algorithm) and bool(
        getattr(algorithm, "_allows_concurrent_asks", True)
    )


def _with_candidate_cv(feedback: Any, candidates: Any) -> Any:
    """Fill missing feedback cv from the delivered candidates' derived cv.

    A row without a value gets an infinite ``cv``.
    """
    if feedback.cv is not None or "cv" not in candidates.schema:
        return feedback
    ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
    values = np.asarray(candidates.get_array("cv"), dtype=np.float64)
    lookup = {int(value): float(values[row]) for row, value in enumerate(ids)}
    cv = np.asarray(
        [lookup.get(int(value), 0.0) for value in feedback.candidate_ids],
        dtype=np.float64,
    )
    cv[np.isnan(feedback.f).any(axis=1)] = np.inf
    return FeedbackResult(
        feedback.candidate_ids,
        feedback.f,
        feedback.g,
        cv,
        feedback.evaluated_mask,
        feedback.source,
        feedback.artifacts,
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
    if (
        CONSTRAINT_SOURCE_COLUMN in feedback.artifacts
        and CONSTRAINT_SOURCE_COLUMN in offspring.schema
    ):
        values[CONSTRAINT_SOURCE_COLUMN] = np.asarray(
            feedback.artifacts[CONSTRAINT_SOURCE_COLUMN], dtype=np.uint8
        )
    offspring.update_rows(np.arange(len(offspring)), values)
    return offspring


_publish_public_module("saealib.strategy", [Direct, SteadyState])
