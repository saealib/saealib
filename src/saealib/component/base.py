"""The plain component base class.

A component is an ordinary Python object: a subclass writes an ordinary
``__init__``, keeps configuration and state in plain attributes, and does not
need to call ``super().__init__()``.  The base reserves the names below, and the
name of the construction record described further down.

``rng``, ``problem``
    Read-only facts that a run binds to the component through the store the run
    owns.  Reading them on a component that no run has bound raises
    :class:`~saealib.exceptions.ConfigurationError`.  Assigning or deleting them
    is rejected, and so is declaring them in a component class.  While the run
    reads a component's column declaration, reading either name raises the same
    error: a declaration reads the configuration and receives the problem as its
    argument.
``progress``
    Read-only counters of the optimization the component belongs to: its
    ``step``, ``fe``, ``gen``, and ``decision_count``.  A read builds a fresh
    value, so ``fe`` includes rows submitted so far, including rows that arrived
    earlier in the same step when the run refills, and ``gen`` the generations
    finished so far.  Reading it on a component no run or standalone call has
    bound, or while the component declares its columns, raises
    :class:`~saealib.exceptions.ConfigurationError`.  Assigning, deleting, or
    declaring ``progress`` is rejected like the other reserved names.
``shared``
    The shared values of the optimization the component belongs to.  A
    component reads and writes only the names it declares as dotted entries in
    ``reads`` and ``writes``; arrays are handed out read-only.  Writes are kept
    for the trial and restored when it fails, and they are refused outside the
    component's own methods or outside a step.  Assigning, deleting, or
    declaring ``shared`` is rejected like the other reserved names.
``archives``
    The named archives of the optimization the component belongs to.  A
    component reads the archives it declares in ``reads`` and replaces the
    method archives it declares in ``writes`` as ``self.archives[name] = rows``;
    the library archives ``main``, ``pareto``, and ``evaluations`` are read-only
    for components.  Reading or writing an undeclared archive, or writing a
    library archive, raises :class:`~saealib.exceptions.ConfigurationError`.
    Assigning, deleting, or declaring ``archives`` is rejected like the other
    reserved names.
``pending``
    The view that holds a change for the run's next commit point.  On a
    component a running tree binds, ``component.pending.name = value`` and
    ``del component.pending.name`` change or cancel that name; reading it
    returns the held change or the current value.  On a component no running
    tree binds, reads are ordinary attribute reads and writes and deletes are
    refused with ``component_unbound``: the message points to direct assignment
    before a run and, during a run, to ``runtime.optimizer.pending`` for the
    root or to a positioned ``runtime.request`` for a descendant.
``seed``
    The explicit seed an author may set; the class default is ``None``.

A write that reaches a bound component from outside the component's own role
execution is refused.  For the root the message names the pending view; for a
descendant it names a positioned ``SetParameter`` or ``ReplaceComponent``
request.  The run applies the change at the next commit point.  These hooks are
bypassed by ``object.__setattr__`` and direct writes into ``__dict__``, and by
work an overridden ``set_params`` does before ``super()``.

The metaclass also records the arguments of a construction.  It snapshots the
call against the signature of ``__init__`` before ``__init__`` runs, and keeps the
snapshot in the instance dictionary as a record under the name
``__saealib_construction__`` when the call returns an instance of the called
class, so ``copy.copy``, ``copy.deepcopy``, and pickle carry the record with the
component.  The entry is written without passing through ``__setattr__``, so a
run never observes it as an external write.  The name is reserved like ``rng``
and ``problem``: a class cannot declare or assign it, and an instance accepts an
assignment of a record only, which a component's ``__setstate__`` may make.  Tree
inference ignores the name.  A ``vars()`` call shows the entry.

The binding store, the external write, and the role context are internal to the
runtime.  The role context is one frame that also records which role method of
which component is running, so the runtime can recognize that the nearest
running role method of the same component is the call it is about to make.  A
frame closes when its block ends, so a context copied while the block ran keeps
no live frame.

A run that keeps a trial open also records the attributes its components write
inside that trial, so it can put them back when the trial is rolled back.  The
hooks of the run hold the journal, which is ``None`` while no trial is open, so
a write pays the lookups and nothing else outside a trial.
"""

from __future__ import annotations

import contextlib
import contextvars
from abc import ABCMeta
from collections.abc import Callable, Mapping
from functools import cached_property
from inspect import Parameter, Signature, getattr_static
from types import MethodType
from typing import TYPE_CHECKING, Any, ClassVar, Final, NoReturn, Self, cast

from saealib._annotations import namespace_annotations, signature
from saealib._component_names import _component_name
from saealib._migration import (
    _RENAMED_MEMBER_NAMES,
    _check_declared_members,
    _check_inherited_declarations,
    _check_member,
    _creation_member_scopes,
    _retired_member_descriptors,
    _visible_class_dir,
    _visible_instance_dir,
)
from saealib.component._access import (
    clear_access_cache,
    declaration_problem_value,
    validate_access_names,
)
from saealib.component._bindings import (
    _APPLYING,
    MISSING,
    _binding_of,
    _deliver,
    _ExternalWrite,
)
from saealib.component._declared import _check_class_declarations
from saealib.component._direction import _drop_unset_direction
from saealib.component._pending import _PendingView
from saealib.component._transforms import (
    _UNSET,
    _check_default,
    _invalidate_default_owner,
    _set_transform,
)
from saealib.component.config import (
    _CONSTRUCTION_KEY,
    _ConstructionRecord,
    _init_signature,
    _instance_dictionary,
    _record_construction,
    _snapshot_arguments,
)
from saealib.component.roles import (
    _bind_component_base,
    _check_class_roles,
    _class_name,
    _mark_class_created,
)
from saealib.exceptions import ConfigurationError

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic
    from saealib.problem._view import ProblemView

__all__ = ["Component"]


_MISSING: Final = object()
_RESERVED_ATTRIBUTE: Final = "reserved_attribute"


def _refuse_reserved(action: str, component: Component, name: str) -> NoReturn:
    raise ConfigurationError(
        f"{_component_name(component)} cannot {action} {name!r}: a run binds the "
        "reserved attribute and it is read-only",
        code=_RESERVED_ATTRIBUTE,
    )


def _refuse_construction(action: str, component: Component) -> NoReturn:
    raise ConfigurationError(
        f"{_component_name(component)} cannot {action} {_CONSTRUCTION_KEY!r}: the "
        "name holds the arguments recorded for its construction",
        code=_RESERVED_ATTRIBUTE,
    )


def _refuse_construction_declaration(message: str) -> NoReturn:
    raise ConfigurationError(
        message + "; the base records the arguments of a construction there",
        code=_RESERVED_ATTRIBUTE,
    )


def _check_retired_declarations(cls: type) -> None:
    """Refuse retired declarations with their current spelling."""
    _check_inherited_declarations(cls)


def _constructor_accepts_keyword(cls: type, name: str) -> bool:
    constructor_signature = _init_signature(cls)
    if constructor_signature is None:
        return True
    for parameter in constructor_signature.parameters.values():
        if parameter.kind is Parameter.VAR_KEYWORD:
            return True
        if parameter.name == name and parameter.kind in (
            Parameter.POSITIONAL_OR_KEYWORD,
            Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _check_access_declaration(cls: type, name: str, value: Any = _MISSING) -> None:
    """Refuse a ``reads`` or ``writes`` value that is not dotted names."""
    if value is _MISSING:
        for base in cls.__mro__:
            if name in vars(base):
                value = vars(base)[name]
                break
        else:
            return
    if isinstance(value, property):
        return
    validate_access_names(value, f"{_class_name(cls)}.{name}")


def _check_access_declarations(cls: type) -> None:
    """Check both dotted access declarations of a completed class."""
    _check_access_declaration(cls, "reads")
    _check_access_declaration(cls, "writes")


_DECLARING: Final[contextvars.ContextVar[Any]] = contextvars.ContextVar(
    "saealib_component_declaration", default=None
)


@contextlib.contextmanager
def _declaration_at(position: Any) -> Any:
    """Declare the position whose column declaration is running."""
    token = _DECLARING.set(position)
    try:
        yield
    finally:
        _DECLARING.reset(token)


def _declared_read(component: Component, name: str) -> None:
    """Refuse reading a reserved name while its columns are declared."""
    position = _DECLARING.get()
    if position is not None:
        raise ConfigurationError(
            f"{_component_name(component)} reads {name!r} while it declares its "
            f"columns at {position}; a declaration reads the configuration and "
            "receives the problem as its argument, so use that argument",
            code="declaration_reads_bound_name",
        )


def _bound_component(component: Component, name: str) -> Any:
    """Return the binding of ``component``, or refuse an unbound read."""
    binding = _binding_of(component)
    if binding is None:
        raise ConfigurationError(
            f"{_component_name(component)} is not bound to a run, so {name} is "
            "unavailable; a standalone call binds rng and problem for the "
            "duration of the call",
            code="component_unbound",
        )
    return binding


def _reserved_value(component: Component, name: str) -> Any:
    _declared_read(component, name)
    binding = _binding_of(component)
    if binding is None and name == "problem":
        problem = declaration_problem_value()
        if problem is not None:
            return problem
    if binding is None:
        _bound_component(component, name)
    value = getattr(binding, name)
    if name == "problem" and value is None:
        raise ConfigurationError(
            f"{_component_name(component)} is bound without a problem; pass "
            "problem= to standalone(...)",
            code="component_unbound",
        )
    return value


def _reserved_property(name: str, doc: str) -> property:
    """Build the read-only property of one reserved name."""

    def get(component: Component) -> Any:
        return _reserved_value(component, name)

    def set_(component: Component, value: Any) -> NoReturn:
        _refuse_reserved("assign", component, name)

    def delete(component: Component) -> NoReturn:
        _refuse_reserved("delete", component, name)

    return property(get, set_, delete, doc=doc)


def _progress_property() -> property:
    """Build the read-only property of the optimization counters."""

    def get(component: Component) -> Any:
        _declared_read(component, "progress")
        binding = _binding_of(component)
        if binding is None:
            raise ConfigurationError(
                f"{_component_name(component)} is not bound to a run, so progress is "
                "unavailable; read self.progress inside a run or standalone(component, "
                "...)",
                code="component_unbound",
            )
        read = None if binding.hooks is None else binding.hooks.progress_at
        if read is None:
            raise ConfigurationError(
                f"{_component_name(component)} is bound without progress; use "
                "standalone(component, ...)",
                code="component_unbound",
            )
        progress = read(binding.position)
        try:
            from dataclasses import replace

            return replace(progress, _access_component=component)
        except Exception:
            return progress

    def set_(component: Component, value: Any) -> NoReturn:
        _refuse_reserved("assign", component, "progress")

    def delete(component: Component) -> NoReturn:
        _refuse_reserved("delete", component, "progress")

    return property(get, set_, delete, doc="Counters of the optimization.")


def _shared_property() -> property:
    """Build the read-only property of the optimization's shared values."""

    def get(component: Component) -> Any:
        _declared_read(component, "shared")
        binding = _bound_component(component, "shared")
        read = None if binding.hooks is None else binding.hooks.shared_at
        if read is None:
            raise ConfigurationError(
                f"{_component_name(component)} is bound without shared values; use "
                "standalone(component, ...)",
                code="component_unbound",
            )
        return read(binding.position, component)

    def set_(component: Component, value: Any) -> NoReturn:
        _refuse_reserved("assign", component, "shared")

    def delete(component: Component) -> NoReturn:
        _refuse_reserved("delete", component, "shared")

    return property(
        get, set_, delete, doc="Values the optimization shares among its components."
    )


def _archives_property() -> property:
    """Build the read-only property of the optimization's named archives."""

    def get(component: Component) -> Any:
        _declared_read(component, "archives")
        binding = _bound_component(component, "archives")
        read = None if binding.hooks is None else binding.hooks.archives_at
        if read is None:
            raise ConfigurationError(
                f"{_component_name(component)} is bound without named archives; "
                "use named archives inside a run",
                code="component_unbound",
            )
        return read(binding.position, component)

    def set_(component: Component, value: Any) -> NoReturn:
        _refuse_reserved("assign", component, "archives")

    def delete(component: Component) -> NoReturn:
        _refuse_reserved("delete", component, "archives")

    return property(get, set_, delete, doc="Named archives of the optimization.")


def _pending_property() -> property:
    """Build the read-only property of the pending view."""

    def get(component: Component) -> Any:
        return _PendingView(component)

    def set_(component: Component, value: Any) -> NoReturn:
        _refuse_reserved("assign", component, "pending")

    def delete(component: Component) -> NoReturn:
        _refuse_reserved("delete", component, "pending")

    return property(
        get, set_, delete, doc="View of the changes held for the next commit point."
    )


_RESERVED_DESCRIPTORS: Final = {
    "problem": _reserved_property(
        "problem", "Read-only view of the problem the run evaluates."
    ),
    "rng": _reserved_property("rng", "Random stream the run bound to this component."),
    "pending": _pending_property(),
    "progress": _progress_property(),
    "shared": _shared_property(),
    "archives": _archives_property(),
}
_RESERVED_NAMES: Final = frozenset(_RESERVED_DESCRIPTORS)


def _refuse_declaration(name: str, namespace: dict[str, Any], *, base: bool) -> None:
    """Reject a reserved name in a class body, as a value or an annotation.

    Only the base class that declares the reserved properties may name them.
    """
    annotations = namespace_annotations(namespace)
    for reserved, descriptor in _RESERVED_DESCRIPTORS.items():
        declared = namespace.get(reserved, _MISSING)
        if base and declared is descriptor:
            continue
        if reserved in annotations or declared is not _MISSING:
            raise ConfigurationError(
                f"{name} declares the reserved attribute {reserved!r}; a run "
                "binds it, so a component cannot define it",
                code=_RESERVED_ATTRIBUTE,
            )
    if _CONSTRUCTION_KEY in annotations or _CONSTRUCTION_KEY in namespace:
        _refuse_construction_declaration(
            f"{name} declares the reserved name {_CONSTRUCTION_KEY!r}"
        )


def _refuse_reserved_in_mro(cls: type, *, base: bool) -> None:
    """Reject a reserved name that any class of the completed MRO declares.

    A mixin, an ``__init_subclass__`` hook that runs after ``super()``, a
    generated slot, or a class that names the base's own descriptor can put the
    attribute into a class, where it shadows the property the base binds.
    """
    for declared_in in cls.__mro__:
        for reserved, descriptor in _RESERVED_DESCRIPTORS.items():
            declared = declared_in.__dict__.get(reserved, _MISSING)
            if declared is _MISSING:
                continue
            if declared is descriptor and (declared_in is not cls or base):
                continue
            if declared_in is cls:
                message = (
                    f"{_component_name(cls)} "
                    f"declares the reserved attribute {reserved!r}"
                )
            else:
                message = (
                    f"{_component_name(cls)} takes the reserved attribute {reserved!r} "
                    f"from {_component_name(declared_in)}"
                )
            raise ConfigurationError(
                message + "; a run binds it, so a component cannot define it",
                code=_RESERVED_ATTRIBUTE,
            )
        if _CONSTRUCTION_KEY in declared_in.__dict__:
            if declared_in is cls:
                message = (
                    f"{_component_name(cls)} "
                    f"declares the reserved name {_CONSTRUCTION_KEY!r}"
                )
            else:
                message = (
                    f"{_component_name(cls)} "
                    f"takes the reserved name {_CONSTRUCTION_KEY!r} "
                    f"from {_component_name(declared_in)}"
                )
            _refuse_construction_declaration(message)


class _HandlerDeclaration:
    """A method decorated with ``updates`` before its class exists.

    The method decorator runs while the class body executes, so it cannot
    record a declaration yet.  `ComponentMeta` replaces this object with the
    plain function before the class is created and records the declaration for
    the new class, so the class holds an ordinary method only.  A class that no
    component metaclass creates keeps this object, and its ``__set_name__`` hook
    rejects the placement, so ``@updates`` is accepted only in a class body the
    component metaclass processes.
    """

    __slots__ = ("function", "names")

    def __init__(self, function: Callable[..., Any], names: tuple[str, ...]) -> None:
        self.function = function
        self.names = names

    def __set_name__(self, owner: type, name: str) -> None:
        raise ConfigurationError(
            f"{_component_name(owner)}.{name} declares runtime parameter updates, but "
            f"{_component_name(owner)} was not created by ComponentMeta; declare the "
            "handler in a component.Component subclass body"
        )


def _handler_marker(value: Any) -> _HandlerDeclaration | None:
    """Return the declaration a class body value carries, directly or wrapped."""
    if type(value) is _HandlerDeclaration:
        return value
    if type(value) is staticmethod or type(value) is classmethod:
        function = value.__func__
        if type(function) is _HandlerDeclaration:
            return function
    elif type(value) is property:
        for accessor in (value.fget, value.fset, value.fdel):
            if type(accessor) is _HandlerDeclaration:
                return accessor
    elif type(value) is cached_property:
        if type(value.func) is _HandlerDeclaration:
            return value.func
    return None


_VALIDATE_COMPONENT_DECLARATIONS: Callable[[Any], None] | None = None


class _ConstructorSignature:
    """Signature of the call that constructs a component class.

    A non-data descriptor, so a class that carries its own ``__signature__``
    shadows it, and one may be assigned after the class is created.  It reports
    nothing on an unbound access.  A class whose metaclass declares
    ``__call__`` reports that call bound to the class, so the signature is the
    same on every supported Python version.  A static or class constructor is
    read as the class supplies it; an ordinary one is bound to the class, so the
    receiver drops out whatever its name.  A class that keeps ``object``'s
    constructor declares its arguments on ``__new__``, a class that keeps both
    reports an empty signature, and a constructor that cannot be read reports
    nothing either.
    """

    def __get__(self, cls: type | None, owner: type | None = None) -> Signature | None:
        if cls is None:
            return None
        metaclass = type(cls)
        declared_call = getattr_static(metaclass, "__call__")
        if declared_call is not ComponentMeta.__call__:
            if not issubclass(metaclass, ComponentMeta):
                return None
            if not isinstance(declared_call, type):
                descriptor_get = getattr(type(declared_call), "__get__", None)
                if descriptor_get is not None:
                    declared_call = descriptor_get(declared_call, cls, metaclass)
            try:
                return signature(declared_call)
            except (TypeError, ValueError):
                return None
        try:
            constructor = cls.__init__
            if isinstance(getattr_static(cls, "__init__"), (staticmethod, classmethod)):
                return signature(constructor)
            if constructor is object.__init__:
                constructor = cls.__new__
                if constructor is object.__new__:
                    return Signature()
            return signature(MethodType(constructor, cls))
        except (TypeError, ValueError):
            return None


class ComponentMeta(ABCMeta):
    """Metaclass of a component: no class may declare a reserved name."""

    __signature__ = _ConstructorSignature()

    def __call__(*args: Any, **kwargs: Any) -> Any:
        """Construct a component and record the arguments of its construction."""
        cls = args[0]
        for name in kwargs:
            if name in _RENAMED_MEMBER_NAMES and not _constructor_accepts_keyword(
                cls, name
            ):
                _check_member(cls, name, "keyword")
        given, kwargs = _drop_unset_direction(cls.__init__, args[1:], kwargs)
        arguments = _snapshot_arguments(cls, given, kwargs, Component)
        instance = ABCMeta.__call__(cls, *given, **kwargs)
        _record_construction(instance, cls, arguments)
        return instance

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> ComponentMeta:
        base = not any(isinstance(parent, ComponentMeta) for parent in bases)
        annotations = namespace_annotations(namespace)
        _check_declared_members(
            _creation_member_scopes(bases, namespace),
            (*namespace, *annotations),
            owner=name,
        )
        _refuse_declaration(name, namespace, base=base)
        declarations: list[tuple[str, _HandlerDeclaration]] = []
        for declared_name, declared in namespace.items():
            marker = _handler_marker(declared)
            if marker is None:
                continue
            if type(declared) is not _HandlerDeclaration:
                raise ConfigurationError(
                    f"{name}.{declared_name} wraps a runtime parameter handler in "
                    f"{_component_name(declared)}; declare @updates on the method "
                    "itself"
                )
            declarations.append((declared_name, marker))
        for declared_name, declared in declarations:
            namespace[declared_name] = declared.function
        scope = namespace.get("_saealib_member_scope")
        if isinstance(scope, str):
            for old, descriptor in _retired_member_descriptors(scope).items():
                namespace.setdefault(old, descriptor)
        cls = super().__new__(mcls, name, bases, namespace, **kwargs)
        _refuse_reserved_in_mro(cls, base=base)
        _check_retired_declarations(cls)
        _check_access_declarations(cls)
        _check_class_roles(cls)
        _check_class_declarations(cls)
        _check_default(cls)
        component_class = cast(Any, cls)
        if declarations:
            from saealib.component.parameters import _adopt_handler_declarations

            _adopt_handler_declarations(component_class, declarations)
        validate = _VALIDATE_COMPONENT_DECLARATIONS
        if validate is not None:
            validate(component_class)
        _mark_class_created(component_class)
        return cls

    def __dir__(cls) -> list[str]:
        return _visible_class_dir(cls)

    def __setattr__(cls, name: str, value: Any) -> None:
        if name in _RESERVED_NAMES:
            raise ConfigurationError(
                f"{_component_name(cls)} "
                f"cannot assign the reserved attribute {name!r}; "
                "a run binds it, so it is not a class attribute",
                code=_RESERVED_ATTRIBUTE,
            )
        if name in _RENAMED_MEMBER_NAMES:
            _check_member(cls, name, "write")
        if name in ("reads", "writes"):
            _check_access_declaration(cls, name, value)
            clear_access_cache(cls)
        if name in (
            "quantities",
            "accepts",
            "requires_uncertainty",
        ):
            from saealib.acquisition.base import (
                AcquisitionFunction,
                _validate_declaration_assignment,
            )

            if isinstance(cls, type) and issubclass(cls, AcquisitionFunction):
                _validate_declaration_assignment(cls, name, value)
        if name == _CONSTRUCTION_KEY:
            _refuse_construction_declaration(
                f"{_component_name(cls)} cannot assign the reserved name {name!r}"
            )
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if name in _RESERVED_NAMES:
            raise ConfigurationError(
                f"{_component_name(cls)} "
                f"cannot delete the reserved attribute {name!r}; "
                "a run binds it, so it is not a class attribute",
                code=_RESERVED_ATTRIBUTE,
            )
        if name == _CONSTRUCTION_KEY:
            _refuse_construction_declaration(
                f"{_component_name(cls)} cannot delete the reserved name {name!r}"
            )
        if name in ("reads", "writes"):
            clear_access_cache(cls)
        super().__delattr__(name)


class Component(metaclass=ComponentMeta):
    """Base class of a component.

    A subclass holds its children in plain attributes and may define any
    attribute except ``rng``, ``problem``, ``pending``, ``progress``,
    ``shared``, and ``archives``, which a run binds, and
    ``__saealib_construction__``, which holds the record of its construction.

    Attributes
    ----------
    seed : int or None
        Explicit seed of the component, ``None`` until the author sets one.
    reads : tuple of str
        Dotted names of outside values the component reads, such as
        ``"progress.max_fe"``, ``"shared.stall"``, or ``"archives.main"``;
        empty by default.  A property may compute it, and it may read
        ``self.problem``; its names are fixed once before the run.
    writes : tuple of str
        Dotted names the component writes, which also lets it read them;
        empty by default.  A property may compute it.
    default_transform : dict
        What :meth:`with_transform` is taken to say when neither the component nor
        anything above it says something, such as ``{"f": StandardScaling()}``.
    """

    rng: Any = _RESERVED_DESCRIPTORS["rng"]
    problem: Any = _RESERVED_DESCRIPTORS["problem"]

    seed: Any = None
    pending: Any = _RESERVED_DESCRIPTORS["pending"]
    progress: Any = _RESERVED_DESCRIPTORS["progress"]
    shared: Any = _RESERVED_DESCRIPTORS["shared"]
    archives: Any = _RESERVED_DESCRIPTORS["archives"]
    reads: tuple[str, ...] | property = ()
    writes: tuple[str, ...] | property = ()

    default_transform: ClassVar[Mapping[str, Any]] = {}
    _saealib_member_scope = "component"

    def __dir__(self) -> list[str]:
        return _visible_instance_dir(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _RESERVED_NAMES:
            _refuse_reserved("assign", self, name)
        _invalidate_default_owner(self, name)
        if name == "quantities":
            from saealib.acquisition.base import (
                AcquisitionFunction,
                _validate_declaration_assignment,
            )

            if isinstance(self, AcquisitionFunction):
                _validate_declaration_assignment(type(self), name, value)
        if name == _CONSTRUCTION_KEY:
            if type(value) is not _ConstructionRecord:
                _refuse_construction("assign", self)
            instance_dictionary = _instance_dictionary(self)
            if instance_dictionary is None:
                _refuse_construction("assign", self)
            instance_dictionary[name] = value
            return
        binding = _binding_of(self)
        if binding is None or _write_is_internal(self):
            observed = _journal_begin(binding, self, name)
            object.__setattr__(self, name, value)
            _journal_commit(binding, self, name, observed)
            return
        _deliver(binding, _ExternalWrite(self, name, value, binding.generation))

    def _finished_call(self, method: str, result: Any) -> Any:
        """Return ``result`` of a finished role-method call to its caller."""
        del method
        return result

    def __delattr__(self, name: str) -> None:
        if name in _RESERVED_NAMES:
            _refuse_reserved("delete", self, name)
        _invalidate_default_owner(self, name)
        if name == _CONSTRUCTION_KEY:
            _refuse_construction("delete", self)
        binding = _binding_of(self)
        if binding is None or _write_is_internal(self):
            observed = _journal_begin(binding, self, name)
            object.__delattr__(self, name)
            _journal_commit(binding, self, name, observed)
            return
        _deliver(binding, _ExternalWrite(self, name, MISSING, binding.generation))

    def branch(
        self,
        template: Any,
        *,
        key: Any,
        problem: Any = None,
        evaluator: Any = None,
        common: Any = None,
        population: Any = None,
        shared: Any = None,
    ) -> Any:
        """Return a copy of an inner optimization to advance in this step.

        The copy is advanced with its ``step_once()`` and read through its
        ``observation``.  It lives until the step of the optimization that calls
        this method is over; an observation taken from it stays readable.  Call
        this inside ``initialize``, ``propose``, or ``apply_results``.  An
        exception inside the copy fails the whole step, also when it is caught.
        The rows a copy evaluates stay in its own archive until :meth:`take`.
        A copy without a termination condition can still be stepped this way;
        :meth:`solve` refuses it.
        A nested optimization copy made by ``branch`` or ``solve`` takes no pending
        change; a
        component keeps what it adapts in its own attributes.  Every
        ``Problem`` reachable from the template, the caller's tree, or the
        given problem, together with its ``source`` chain, is shared with the
        copy rather than copied, so evaluations count against the same problem
        and its budgets.  Functions and what a closure refers to are shared
        with the template; other objects held by it are copied.  ``problem=``
        gives the copy the problem it solves.  What a function or closure
        shares is not put back when a step fails; attributes of components are.

        Parameters
        ----------
        template : Optimizer
            Optimizer held in an attribute of a component of the calling
            optimization.  It is copied as the last published configuration
            left it, and it must never have advanced itself.
        key : str or int
            Name of the copy among those of the same template in one step.
        problem : Problem or None, optional
            Problem to solve.  ``None`` takes the template's own problem, else
            the one of the calling optimization.  Evaluations are counted per
            ``Problem`` object for as long as the run uses it, so a problem kept
            over several steps keeps its count: give ``max_fe`` a new problem,
            or one from ``derive()``, each time.  A template that carries
            ``max_fe`` cannot solve the calling optimization's problem; give
            the copy a problem from ``derive()`` instead.
        evaluator : Evaluator or None, optional
            ``None`` evaluates with the run's evaluator through the run's evaluation
            record
            and counts in the evaluation count of the problem.  An evaluator
            passed here computes at once, in this call; one that overrides
            ``submit`` is refused, and its evaluations are not counted in the
            run's evaluation record.  A Problem and its sources are counted by the
            run or
            by given evaluators, never both.
        common : str, int, or None, optional
            Copies made by one optimization in one step with the same value draw
            the same random numbers, whatever their template and key.
        population : Population or None, optional
            Rows the copy starts from, such as the caller's own population; the
            template's initializer is not asked.  All rows are copied in their
            order with their identifiers, values, and every column both
            populations declare; a row without an identifier gets a new one.
            They are not evaluated or counted, also when
            the copy solves another problem, and they do not enter the copy's
            archives, which start empty.  A surrogate that trains on the archive
            needs rows given with the copy's ``receive()``.  A particle
            without a value starts from its personal best, or as it is when the
            copy runs a swarm too.  Any other row without a
            value is refused: hand rows that are to be evaluated to
            ``receive()`` too.  A
            template that keeps its population elsewhere is refused.
        shared : dict or None, optional
            Start values of the copy, replacing the template's start value for
            each name given.  A name not given keeps the template's start
            value, and a name the template has no start value for is refused
            with ``unknown_shared_value``.  The values follow the rules of
            ``Optimizer(shared=)``: checked, arrays copied and read-only.  The
            calling optimization's shared values are not inherited, and the
            template's own start values never change, also when the call
            fails.  A key repeated in a later step makes a new copy from the
            template; every argument comes from that call, including
            ``shared``, and running values of an earlier copy are not carried
            over.

        Returns
        -------
        Optimizer
            The copy.
        """
        from saealib.execution._nested_optimization import _branch_from_component

        return _branch_from_component(
            self,
            template,
            key,
            problem,
            evaluator,
            common,
            population=population,
            shared=shared,
        )

    def solve(
        self,
        template: Any,
        *,
        key: Any,
        problem: Any = None,
        evaluator: Any = None,
        common: Any = None,
        population: Any = None,
        shared: Any = None,
    ) -> Any:
        """Run a copy of an inner optimization to its end.

        See :meth:`branch` for the rules, for what the copy shares with the
        template, and for the meaning of the parameters.

        Parameters
        ----------
        template : Optimizer
            Optimizer to copy.
        key : str or int
            Name of the copy among those of the same template in one step.
        problem : Problem or None, optional
            Problem to solve.
        evaluator : Evaluator or None, optional
            ``None`` uses the run's evaluator; otherwise an evaluator that
            computes at once.
        common : str, int, or None, optional
            Value that makes copies draw the same random numbers.
        population : Population or None, optional
            Starting rows of the copy; see :meth:`branch`.
        shared : dict or None, optional
            Start values of the copy; see :meth:`branch`.

        Returns
        -------
        OptimizationState
            Last observation of the copy.

        Raises
        ------
        ConfigurationError
            If the copy has no termination condition to stop it, such as an
            explicit ``termination=None`` on the template; give the template a
            termination or step the copy with :meth:`branch`.
        """
        from saealib.execution._nested_optimization import _branch_from_component

        return _branch_from_component(
            self,
            template,
            key,
            problem,
            evaluator,
            common,
            solve=True,
            population=population,
            shared=shared,
        )

    def with_transform(self, *, x: Any = _UNSET, f: Any = _UNSET) -> Self:
        """Set how values are transformed right before a component reads them.

        The setting counts for this component and everything below it that has no
        setting of its own; on an ``Optimizer`` it counts for the whole run.
        Components keep handing each other values in the units of the problem.

        Parameters
        ----------
        x : None, a step such as ``transform.BoundsScaling()``, or list of steps, optional
            Steps for the variables, applied in order, such as
            ``[Log(columns=[0]), BoundsScaling()]``. ``None`` keeps the
            units of the problem.
        f : None, a step such as ``transform.StandardScaling()``, or list of steps, optional
            Steps for the objectives. Only steps that subtract and divide are
            possible.

        Returns
        -------
        Component
            This component, changed in place. A part that is not given keeps its
            setting.

        Raises
        ------
        ConfigurationError
            If a run holds the component.
        """
        binding = _binding_of(self)
        if binding is not None and binding.problem is not None:
            raise ConfigurationError(
                f"{_component_name(self)}.with_transform() "
                f"cannot be called while a run "
                "holds the component. Build a new component, call with_transform() on "
                "it, and hand it over with ReplaceComponent.",
                code="transform_during_run",
            )
        _set_transform(self, {"x": x, "f": f})
        return self

    def set_params(self, /, **changes: Any) -> None:
        """Change the values the component declares as settable during a run.

        A value declared with ``runtime_parameters`` is assigned, and a value
        declared by an ``updates`` handler is passed to that handler.  A handler
        receives every name it declared; a name the call did not change is read
        from the current attribute immediately before that handler runs, so the
        handlers run in declaration order and each sees the writes of the ones
        before it.  The writes count as the component's own, so a bound run does
        not report them as external writes.

        Parameters
        ----------
        **changes : object
            New values, by declared name.

        Raises
        ------
        ConfigurationError
            If a name is not declared as settable during a run.  No value is
            written in that case.
        """
        from saealib.component.parameters import _set_parameters

        _set_parameters(self, changes)

    def take(self, result: Any) -> None:
        """Take the evaluated rows of an inner optimization into this one.

        Each row of ``result.archive`` is offered to the archive and the Pareto
        archive of the optimization this component belongs to, in order and with
        its identifier.  A row whose identifier the archive already holds is
        skipped; a genome the archive already holds follows the archive's
        duplicate policy.  Under ``keep_first`` a point the archive already
        holds adds no row to either archive.  The population does not change:
        whether a row belongs there is for the strategy to decide.  ``fe`` does
        not change either, because the rows were counted when they were
        evaluated.  Call this where :meth:`branch` may be called.

        Parameters
        ----------
        result : OptimizationState
            What :meth:`solve` returned, or the ``observation`` of an inner or a
            child optimization of the same run.  Its problem must evaluate the
            same function under the same constraints with the same dimension,
            number of objectives, and direction as the problem of this
            optimization; its bounds may differ.

        Raises
        ------
        ValidationError
            If *result* is not an observation of this run.
        ConfigurationError
            If the problems differ, or if a row was not truly evaluated.  Nothing
            is taken then.

        Examples
        --------
        Inside ``propose``::

            result = self.solve(self.local_search, key="local")
            self.take(result)
            self.surrogate_manager.fit(archive, population=population)
        """
        from saealib.execution._step_execution import _take_from_component

        _take_from_component(self, result)

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check the problem this component is used with before it enters.

        The runtime and the preparation check call this method during
        preparation, before step 0, and when the component enters a running
        run.  The base returns no diagnostics and accepts every problem.

        Parameters
        ----------
        problem : ProblemView
            Read-only view of the problem the optimization evaluates.  It is
            the same view the component reads as ``self.problem`` while bound.
            Outside a run (``validate()`` and ``diagnose()``) the component is
            not bound, so ``self.problem`` is unavailable; the check receives
            the preparation view of its problem for that call.
        population_size : int or None
            Number of rows of the running population, or ``None`` when the
            running population size is not known yet.

        Returns
        -------
        tuple of Diagnostic
            Diagnostics to report at the component's position.  An ERROR
            diagnostic refuses the configuration; WARNING and INFO are
            reported without refusing.

        Raises
        ------
        ConfigurationError
            To refuse the problem when no diagnostic is needed; the refusal is
            reported as an ERROR diagnostic at the component's position.
        ValidationError
            To refuse the problem in the same way.
        """
        del problem, population_size
        return ()


_bind_component_base(Component)


class _RoleFrame:
    """One role execution of one component.

    A frame is the role context of the component it belongs to.  When it also
    names a role and method it lets the boundary recognize a call of the same
    role method of the same component that is still running and mark calls of
    the same role method of another component as nested.  The frame closes on
    exit, so a context copied while the role ran keeps no live invocation.
    """

    __slots__ = (
        "_open",
        "arguments",
        "component",
        "method",
        "optimization",
        "parent",
        "role",
        "source",
        "token",
    )

    def __init__(
        self,
        component: Component,
        method: str | None = None,
        role: str | None = None,
        arguments: Any = None,
    ) -> None:
        self.arguments = arguments
        self.source: Any = None
        self.component: Component | None = component
        self.method = method
        self.optimization: Any = None
        self.role = role
        self.parent: _RoleFrame | None = None
        self.token: contextvars.Token[Any] | None = None
        self._open = False

    def __enter__(self) -> _RoleFrame:
        outer = _ACTIVE_ROLE.get()
        self.parent = outer if outer is not None and outer._open else None
        self.token = _ACTIVE_ROLE.set(self)
        self._open = True
        return self

    def __exit__(self, *exception: object) -> None:
        token, self.token = self.token, None
        self.end()
        if token is not None:
            _ACTIVE_ROLE.reset(token)

    def owns(self, component: Component) -> bool:
        """Return whether ``component`` owns this still running role."""
        return self._open and self.component is component

    def end(self) -> None:
        """End the role, so the writes that follow count as external."""
        self._open = False
        self.arguments = None
        self.source = None
        self.component = None
        self.optimization = None
        self.parent = None


_ACTIVE_ROLE: Final[contextvars.ContextVar[_RoleFrame | None]] = contextvars.ContextVar(
    "saealib_component_role", default=None
)


def _role_context(component: Component) -> _RoleFrame:
    """Run a role method of ``component``: its own writes are internal."""
    return _RoleFrame(component)


class _SuspendedRoleContext:
    """A block whose writes count as external, outside every role."""

    __slots__ = ("token",)

    def __init__(self) -> None:
        self.token: contextvars.Token[Any] | None = None

    def __enter__(self) -> None:
        self.token = _ACTIVE_ROLE.set(None)

    def __exit__(self, *exception: object) -> None:
        token, self.token = self.token, None
        if token is not None:
            _ACTIVE_ROLE.reset(token)


def _suspended_role_context() -> _SuspendedRoleContext:
    """Suspend the role context, so the writes inside it count as external."""
    return _SuspendedRoleContext()


def _write_is_internal(component: Component) -> bool:
    """Return whether the write must not reach the notifier.

    A write is internal when it comes from the component's own running role, or
    when it happens while an operation on the same component executes.  The
    writes a component makes to another component are reported.
    """
    frame = _ACTIVE_ROLE.get()
    if frame is not None and frame.owns(component):
        return True
    applied = _APPLYING.get()
    return applied is not None and applied.suppresses(component)


def _journal_begin(binding: Any, component: Component, name: str) -> Any:
    """Read the value a write to ``name`` replaces, when a trial is open."""
    if binding is None:
        return None
    hooks = binding.hooks
    if hooks is None:
        return None
    journal = hooks.journal
    return None if journal is None else journal.begin(component, name)


def _journal_commit(
    binding: Any, component: Component, name: str, observed: Any
) -> None:
    """Record the replaced value once the write to ``name`` succeeded."""
    if observed is None:
        return
    hooks = binding.hooks
    if hooks is None:
        return
    journal = hooks.journal
    if journal is not None:
        journal.commit(component, name, observed)
