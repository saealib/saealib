"""The ``pending`` view of one component.

``component.pending`` returns a view that forwards every read, write, and
deletion to the component's current binding, so a change made through it is
held for the run's next commit point instead of being written at once.  The view
holds one private reference to its component and nothing else: each operation
looks the binding up at that moment, so a view taken before binding or after
close behaves as the component's state then.

On a component no running tree binds, reads are ordinary attribute reads and
writes and deletes are refused with ``component_unbound``.  The advice points to
direct assignment before a run and, during a run, to ``runtime.optimizer.pending``
for the root or to a positioned ``runtime.request`` for a descendant.  The view
is internal to the runtime.
"""

from __future__ import annotations

from typing import Any, NoReturn

from saealib._component_names import _component_name
from saealib.component._bindings import _binding_of
from saealib.exceptions import ConfigurationError

__all__: list[str] = []


class _PendingView:
    """The pending view of one component."""

    __slots__ = ("_component",)

    def __init__(self, component: Any) -> None:
        object.__setattr__(self, "_component", component)

    def __getattribute__(self, name: str) -> Any:
        return _pending_read(object.__getattribute__(self, "_component"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        _pending_write(object.__getattribute__(self, "_component"), name, value)

    def __delattr__(self, name: str) -> None:
        _pending_cancel(object.__getattribute__(self, "_component"), name)


def _pending_access(component: Any) -> Any:
    """Return the holder of the component's binding, or ``None``."""
    binding = _binding_of(component)
    if binding is None or binding.on_external_write is None:
        return None
    return binding.pending


def _pending_read(component: Any, name: str) -> Any:
    """Return the held value of one name, or the component's current value."""
    access = _pending_access(component)
    if access is None:
        return getattr(component, name)
    return access.read_pending(component, name)


def _refuse_outside_run(component: Any, name: str) -> NoReturn:
    inside = _component_name(component)
    raise ConfigurationError(
        f"{inside} belongs to no running tree, so it has no pending change for "
        f"{name!r}; before a run, assign {inside}.{name} directly, and during a "
        "run use runtime.optimizer.pending for the root or "
        "runtime.request(SetParameter(<position>, ...)/ReplaceComponent("
        "<position>, ...)) with the position string",
        code="component_unbound",
    )


def _pending_write(component: Any, name: str, value: Any) -> None:
    """Hold one value or place change for the run's next commit point."""
    access = _pending_access(component)
    if access is None:
        _refuse_outside_run(component, name)
    access.write_pending(component, name, value)


def _pending_cancel(component: Any, name: str) -> None:
    """Cancel the held change of one name, or refuse it outside a running tree."""
    access = _pending_access(component)
    if access is None:
        _refuse_outside_run(component, name)
    access.cancel_pending(component, name)
