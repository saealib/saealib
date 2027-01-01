"""Report where a component needs something else than what reaches it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple, TypeGuard

from saealib._component_names import _component_name
from saealib._rules import _kind_is_read, _uncertainty_arrives, _weights_fit
from saealib._weights import _validate_weights
from saealib.acquisition._pof import (
    _LABEL_ADVICE,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
)
from saealib.component.position import Position
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation._declaration_helpers import (
    _cannot_verify_requirement,
    _read_declaration,
    _uncertainty_requirement,
)
from saealib.execution.preparation._flow import (
    _Facts,
    _facts_of,
    _Flow,
    _has_known_columns,
    _has_one_column_per_constraint,
    _has_one_column_per_objective,
    _Reading,
    _role_positions,
)
from saealib.surrogate._prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
)
from saealib.surrogate._prediction_meaning import (
    _QUANTITY_ATTRIBUTE,
    _advice,
    _declares,
    _mismatch_message,
    _misreading,
    _quantity_hint,
)
from saealib.surrogate.manager import Pairwise

_PAIRWISE_PAIR = (
    "For example, use strategy.PreSelection or strategy.IndividualBased with its "
    "default feedback builder and acquisition.WinRate."
)
_OWN_WIN_RATE = (
    f"Declare {_QUANTITY_ATTRIBUTE} = ('win_rate',) in an acquisition function of your "
    "own that reads the win rate."
)


class _Text(NamedTuple):
    severity: Severity
    code: str
    message: str
    resolution: str


_QUANTITY_MISSING = _Text(
    Severity.ERROR,
    "missing_acquisition_quantity",
    "{owner} requires prediction quantity {quantity!r}, but {manager} does not "
    "provide it.",
    "Provide a surrogate-manager quantity named {quantity!r}, or configure an "
    "acquisition quantity that exists.",
)
_QUANTITY_UNKNOWN = _Text(
    Severity.WARNING,
    "cannot_verify_acquisition_quantity",
    "Prediction quantity {quantity!r} required by {owner} cannot be checked because "
    "{manager} does not declare its quantity names.",
    "If {manager} defines predict(), name every quantity it returns, as in "
    "predicts = {{'objective': 'objective', {quantity!r}: 'score'}}. Otherwise check "
    "that its surrogate returns this quantity.",
)
_NESTED_QUANTITY_MISSING = _Text(
    Severity.ERROR,
    "missing_acquisition_quantity",
    "{owner} requires prediction quantity {quantity!r}, but nested {nested} does not "
    "provide the required 'objective' quantity.",
    "Provide an 'objective' quantity from each nested composite manager, or remove "
    "the nested manager.",
)
_QUANTITY_UNREACHABLE = _Text(
    Severity.ERROR,
    "missing_acquisition_quantity",
    "An acquisition inside {owner} requires prediction quantity {name!r}, but it "
    "gets only quantity {quantity!r}, under the name 'objective'.",
    "Inside {owner}, name the part of a nested acquisition.Composite "
    "'objective' and use acquisition functions that read the quantity 'objective'.",
)
_UNCERTAINTY_MISSING = _Text(
    Severity.ERROR,
    "surrogate_uncertainty_mismatch",
    "{reader} needs the standard deviation of prediction quantity {quantity!r}, but "
    "{source} does not provide it.",
    "Use a surrogate that provides the standard deviation, or choose an acquisition "
    "function that does not need it.",
)
_UNCERTAINTY_UNKNOWN = _Text(
    Severity.WARNING,
    "cannot_verify_surrogate_uncertainty",
    "Uncertainty support for prediction quantity {quantity!r} cannot be determined "
    "from {source}.",
    "Declare whether the surrogate or manager provides uncertainty estimates.",
)
_WEIGHTS_INVALID = _Text(
    Severity.ERROR,
    "invalid_acquisition_weights",
    "{error}",
    "Pass one finite, non-negative weight per objective.",
)
_WEIGHT_COUNT = _Text(
    Severity.ERROR,
    "{unit}_count_mismatch",
    "{reader} weights ({count}) does not match problem.{name} ({expected}).",
    "Pass one finite, non-negative weight per {unit}.",
)


def _diagnostic(
    text: _Text, path: Position, *related: Position, **values: Any
) -> Diagnostic:
    return Diagnostic(
        severity=text.severity,
        code=text.code.format(**values),
        message=text.message.format(**values),
        path=path,
        related=related,
        resolutions=(text.resolution.format(**values),),
    )


def _kind_mismatch(
    path: Position,
    text: str,
    provider: Any,
    kind: str,
    manager: Position,
    reads: tuple[str, ...] = (_OBJECTIVE_TARGET,),
    hint: str = "",
    advice_override: str | None = None,
) -> Diagnostic:
    if advice_override is not None:
        advice = advice_override + hint
    elif not isinstance(provider, Pairwise):
        advice = _advice(kind, reads) + hint
    else:
        advice = _PAIRWISE_PAIR if _OBJECTIVE_TARGET in reads else _OWN_WIN_RATE
    return Diagnostic(
        severity=Severity.ERROR,
        code="prediction_kind_mismatch",
        message=_mismatch_message(text, _component_name(provider), kind, advice, reads),
        path=path,
        related=(manager,),
        resolutions=(advice,),
    )


def _check_predictions(
    part: _OptimizationPart, problem: Any = None
) -> tuple[Diagnostic, ...]:
    """Return what is wrong with the predictions of one optimization."""
    facts = _facts_of(part, problem)
    return (
        *(
            found
            for flow in facts.flows
            for path, readings in flow.readings
            for reading in readings
            for found in _missing_diagnostics(
                _component_name(part.tree[path]), path, flow, reading
            )
        ),
        *_declaration_diagnostics(facts),
        *(found for flow in facts.flows for found in _kind_diagnostics(part, flow)),
    )


def _declaration_diagnostics(facts: _Facts) -> Iterator[Diagnostic]:
    for position, name, error in facts.broken_declarations:
        yield Diagnostic(
            severity=Severity.ERROR,
            code=error.code or "unknown_declared_value",
            message=str(error),
            path=position,
            resolutions=(f"State {name} in the class with a value it can have.",),
        )


def _missing_diagnostics(
    owner: str, path: Position, flow: _Flow, reading: _Reading
) -> Iterator[Diagnostic]:
    """Report a quantity, or an uncertainty estimate on it, that does not arrive."""

    def found(text: _Text, **values: Any) -> Diagnostic:
        return _diagnostic(
            text,
            path,
            flow.manager_position,
            owner=owner,
            quantity=reading.quantity,
            **values,
        )

    for name in reading.unreachable:
        yield found(_QUANTITY_UNREACHABLE, name=name)
    if not reading.present:
        text = _QUANTITY_UNKNOWN if reading.present is None else _QUANTITY_MISSING
        yield found(text, manager=_component_name(flow.manager))
        return
    if reading.lacks_objective is not None:
        nested = _component_name(reading.lacks_objective)
        yield found(_NESTED_QUANTITY_MISSING, nested=nested)
        return
    required, unreadable = _uncertainty_requirement(
        reading.acquisition, reading.quantity, reading.kind
    )
    if unreadable is not None:
        yield _cannot_verify_requirement(
            reading.acquisition,
            path,
            requirement="uncertainty requirement",
            declaration="requires_uncertainty",
            unreadable=unreadable,
        )
        return
    arrives = _uncertainty_arrives(required is True, reading.uncertainty)
    if not arrives:
        yield found(
            _UNCERTAINTY_UNKNOWN if arrives is None else _UNCERTAINTY_MISSING,
            reader=_component_name(reading.acquisition),
            source=reading.uncertainty_from,
        )


def _kind_diagnostics(part: _OptimizationPart, flow: _Flow) -> Iterator[Diagnostic]:
    """Report everyone who gets predictions of a kind they do not read."""
    used = getattr(flow.strategy, "surrogate_manager", flow.manager)
    if used is flow.manager and _kind_is_read((_OBJECTIVE_TARGET,), flow.kind) is False:
        yield from _objective_reader_diagnostics(part, flow, str(flow.kind))
    for path, readings in flow.readings:
        for reading in readings:
            misreading = _misreading(
                reading.acquisition, reading.kind, reading.quantity
            )
            if misreading is not None:
                text, reads = misreading
                override = _label_advice_for(reading.acquisition, reading.kind)
                yield _kind_mismatch(
                    path,
                    text,
                    reading.provider,
                    str(reading.kind),
                    flow.manager_position,
                    reads,
                    _quantity_hint(reading.acquisition, reads),
                    override,
                )


def _label_advice_for(acquisition: Any, kind: str | None) -> str | None:
    if kind != _SCORE_TARGET:
        return None
    if isinstance(acquisition, (ProbabilityOfFeasibility, ProductOfFeasibility)):
        return _LABEL_ADVICE
    return None


def _objective_reader_diagnostics(
    part: _OptimizationPart, flow: _Flow, kind: str
) -> Iterator[Diagnostic]:
    """Check the strategy and the feedback, which read objective values only."""
    from saealib.strategy._gb import GenerationBased
    from saealib.strategy._ib import (
        IndividualBased,
        _needs_every_candidate,
        _unevaluated_rows_message,
    )

    strategy, at = flow.strategy, flow.manager_position
    if isinstance(strategy, GenerationBased) and strategy.gen_ctrl > 0:
        reads = (
            f"{_component_name(strategy)} with gen_ctrl > 0 selects survivors by "
            "predicted objective values"
        )
        yield _kind_mismatch(flow.position, reads, flow.manager, kind, at)
    if (
        isinstance(strategy, IndividualBased)
        and _needs_every_candidate(strategy)
        and strategy._leaves_candidates_unevaluated()
    ):
        message = _unevaluated_rows_message(strategy.algorithm)
        yield Diagnostic(
            severity=Severity.ERROR,
            code="prediction_kind_mismatch",
            message=message,
            path=flow.position,
            related=(at,),
            resolutions=(message[message.index("Evaluate every") :],),
        )
    for path in flow.feedback:
        builder = part.tree[path]
        if _declares(builder, "_requires_predictions", ("build",)):
            reads = f"{_component_name(builder)} feeds predicted objective values back"
            yield _kind_mismatch(path, reads, flow.manager, kind, at)


def _check_weights(part: _OptimizationPart, problem: Any) -> tuple[Diagnostic, ...]:
    """Return an ERROR for weights that are no importance of what they weigh.

    There is one weight per objective, or per constraint on a quantity trained by
    a bundled set of constraint values. The number of columns of any other
    quantity is not known in advance.
    """
    facts = _facts_of(part, problem)
    if facts.broken_declarations:
        return ()
    invalid: list[Diagnostic] = []
    for path in _role_positions(part, "acquisition"):
        acquisition = part.tree[path]
        if _weighs_objectives(acquisition):
            try:
                _validate_weights(acquisition, acquisition.weights)
            except ValidationError as error:
                invalid.append(_diagnostic(_WEIGHTS_INVALID, path, error=error))
    if invalid:
        return tuple(invalid)
    return tuple(
        found
        for flow in facts.flows
        for path, readings in flow.readings
        for reading in readings
        for found in _weight_count_diagnostics(path, flow, reading, problem)
    )


def _weighs_objectives(acquisition: Any) -> TypeGuard[Any]:
    return hasattr(acquisition, "weights") and _declares(
        acquisition, "_weighs_objectives", ("evaluate", "score")
    )


def _weight_count_diagnostics(
    path: Position, flow: _Flow, reading: _Reading, problem: Any
) -> Iterator[Diagnostic]:
    reader = reading.acquisition
    if not _weighs_objectives(reader) or reader.weights is None:
        return
    if _misreading(reader, reading.kind) is not None:
        return
    if reading.kind is None or not _has_known_columns(flow.manager, reading.quantity):
        return
    if reading.kind in (_OBJECTIVE_TARGET, _SCORE_TARGET):
        unit, name = "objective", "n_obj"
    elif reading.kind == _CONSTRAINT_TARGET and _has_one_column_per_constraint(
        flow.manager, reading.quantity
    ):
        unit, name = "constraint", "n_constraints"
    else:
        return
    expected, _ = _read_declaration(problem, name)
    count = len(reader.weights)
    if _weights_fit(count, expected if isinstance(expected, int) else None) is False:
        yield _diagnostic(
            _WEIGHT_COUNT,
            path,
            unit=unit,
            reader=_component_name(reader),
            count=count,
            name=name,
            expected=expected,
        )


def _known_column_count(
    flow: _Flow, reading: _Reading, problem: Any, constraints: tuple[Any, ...]
) -> int | None:
    if not _has_known_columns(flow.manager, reading.quantity):
        return None
    if reading.kind == _CONSTRAINT_TARGET and _has_one_column_per_constraint(
        flow.manager, reading.quantity
    ):
        return len(constraints)
    if reading.kind == _OBJECTIVE_TARGET and _has_one_column_per_objective(
        flow.manager, reading.quantity
    ):
        expected, _ = _read_declaration(problem, "n_obj")
        return expected if isinstance(expected, int) else None
    return None


def _check_constraint_columns(
    part: _OptimizationPart, problem: Any
) -> tuple[Diagnostic, ...]:
    """Refuse feasibility probabilities of columns that hold no named constraint."""
    facts = _facts_of(part, problem)
    constraints = tuple(getattr(problem, "constraints", None) or ())
    if facts.broken_declarations or not constraints:
        return ()
    found: list[Diagnostic] = []
    for flow in facts.flows:
        for path, readings in flow.readings:
            for reading in readings:
                reader = reading.acquisition
                if (
                    not isinstance(
                        reader, (ProbabilityOfFeasibility, ProductOfFeasibility)
                    )
                    or reading.kind is None
                    or _misreading(reader, reading.kind) is not None
                ):
                    continue
                n_columns = _known_column_count(flow, reading, problem, constraints)
                try:
                    reader._check_columns(constraints, None, None)
                except ValidationError:
                    continue
                try:
                    reader._check_columns(constraints, reading.kind, n_columns)
                except ValidationError as error:
                    found.append(
                        Diagnostic(
                            severity=Severity.ERROR,
                            code="prediction_kind_mismatch",
                            message=str(error),
                            path=path,
                            related=(flow.manager_position,),
                        )
                    )
    return tuple(found)
