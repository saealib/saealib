"""Public exception hierarchy for saealib."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from saealib._public_module import _publish_public_module

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic

__all__ = [
    "BudgetExhaustedError",
    "CheckpointError",
    "ConfigurationError",
    "EvaluationError",
    "EvaluationFatalError",
    "EvaluationProtocolError",
    "EvaluationSubmissionError",
    "RejectedChange",
    "ReplacementRejectedError",
    "SaealibError",
    "TrialRollbackError",
    "ValidationError",
]


class SaealibError(Exception):
    """Base class for all saealib exceptions."""


class ValidationError(SaealibError, ValueError):
    """Raised when user-supplied arguments fail validation at a public boundary."""


class StalePlanError(ValidationError):
    """Raised when a compiled plan no longer matches its node contracts."""

    code = "stale_plan"


class ConfigurationError(SaealibError, ValueError):
    """Raised when an optimizer configuration is invalid.

    :class:`~saealib.execution.optimizer.Optimizer` raises this error at run
    time.

    Attributes
    ----------
    code : str or None
        Registered diagnostic code that names the failure, when one applies.
    diagnostics : tuple of Diagnostic
        Structured findings that name the failure in more detail, empty when
        the failure has no finding besides its message.
    """

    code: str | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    def __init__(
        self,
        *args: object,
        code: str | None = None,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code
        self.diagnostics = tuple(diagnostics)


@dataclass(frozen=True, kw_only=True)
class RejectedChange:
    """One slot a commit point put back to its published component.

    Attributes
    ----------
    slot : str
        Binding slot that held the rejected component.
    previous : object or None
        Component the slot held in the last published configuration.
    candidate : object or None
        Component the slot held when the commit point rejected the change.
    source : str or None
        Source of the rejected write, when the optimizer recorded one.
    """

    slot: str
    previous: object | None
    candidate: object | None
    source: str | None = None


class ReplacementRejectedError(ConfigurationError):
    """A commit point refused a replacement.

    When ``recoverable`` is true the commit point restored the published
    configuration, and the binding version and configuration counter keep the
    values they had when that configuration was published, so a resumed run
    publishes nothing for the rejected change.  A false value means the change
    was already part of the configuration when it was refused; the run keeps the
    written values and stops.

    Attributes
    ----------
    changes : tuple
        Every slot whose component differed from the published one when the
        rejection happened, or every
        :class:`~saealib.execution.commit.RejectedParameterChange` a commit
        point dropped.  The annotation stays ``tuple[Any, ...]`` so the
        exception module does not import the execution package, whose commit
        point imports this module.
    diagnostics : tuple[Diagnostic, ...]
        Structured findings that caused the rejection, for example a missing
        population column or a component that cannot be checkpointed.
    version : int
        Binding version of the configuration the optimizer kept.
    source : str or None
        The controller that produced the rejected command, as its registration
        index and class name, or ``None`` when the change came from a setter or
        a direct assignment.
    recoverable : bool
        Whether the run is still usable.  ``True`` (the default) means the
        refusal came before the change and the published configuration is in
        effect; ``False`` means it came after the change and the run has
        stopped.
    commands : tuple
        The :class:`~saealib.execution.commit.SetParameter` and
        :class:`~saealib.execution.commit.ReplaceComponent` commands of every
        refused change, in the order the commit point takes them.  They hold
        the objects the caller handed in; a write through ``pending`` is given
        as the command that asks for the same change.  None of them is queued
        any more, so a corrected list can be passed to ``request()`` again.
    """

    def __init__(
        self,
        changes: tuple[Any, ...],
        diagnostics: Any,
        *,
        commands: tuple[Any, ...] = (),
        version: int,
        source: str | None = None,
        recoverable: bool = True,
    ) -> None:
        collected = tuple(diagnostics)
        self.changes = tuple(changes)
        self.commands = tuple(commands)
        self.version = version
        self.source = source
        self.recoverable = recoverable
        message = "Component replacement rejected at the commit point"
        if source is not None:
            message += f" (requested by {source})"
        if collected:
            message += ":\n" + "\n".join(
                f"  - {diagnostic}" for diagnostic in collected
            )
        super().__init__(message, diagnostics=collected)


class CheckpointError(ValidationError):
    """Raised when a checkpoint is invalid or cannot be migrated."""


class EvaluationError(SaealibError):
    """Raised when a failed evaluation has no original exception object.

    Attributes
    ----------
    error_type : str
        Recorded type name of the failure.
    message : str
        Recorded error text.
    """

    def __init__(self, error_type: str, message: str) -> None:
        self.error_type = error_type
        self.message = message
        super().__init__(f"{error_type}: {message}")


class EvaluationProtocolError(SaealibError, ValueError):
    """Raised when an evaluation lifecycle message violates its contract."""


class BudgetExhaustedError(EvaluationProtocolError):
    """Raised when a plan does not fit the hard evaluation budget."""


class EvaluationFatalError(EvaluationProtocolError, RuntimeError):
    """Raised when a post-effect lifecycle failure cannot be retried."""

    def __init__(self, message: str, state: Any) -> None:
        super().__init__(message)
        self.state = state


class TrialRollbackError(SaealibError, RuntimeError):
    """Raised when a failed trial could not be rolled back exactly.

    The restore failure is chained as ``__cause__``.

    Attributes
    ----------
    trial_error : BaseException or None
        Failure that triggered the rollback, or ``None`` when closing the run
        triggered it.
    """

    def __init__(self, message: str, *, trial_error: BaseException | None) -> None:
        super().__init__(message)
        self.trial_error = trial_error


class EvaluationSubmissionError(EvaluationProtocolError):
    """Raised when submission leaves externally running work."""

    def __init__(self, message: str, state: Any) -> None:
        super().__init__(message)
        self.state = state


_publish_public_module(
    "saealib",
    [
        CheckpointError,
        ConfigurationError,
        EvaluationError,
        EvaluationFatalError,
        EvaluationProtocolError,
        EvaluationSubmissionError,
        RejectedChange,
        ReplacementRejectedError,
        SaealibError,
        ValidationError,
    ],
)
