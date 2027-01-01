"""Representation specs and schema unification for search spaces."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeAlias, cast

from saealib._vocabulary import (
    Vocabulary,
    VocabularyDescriptor,
    validate_identifier,
    validate_name,
)
from saealib.exceptions import ConfigurationError, ValidationError

__all__ = [
    "REPRESENTATION_KINDS",
    "SCHEMA_CONFLICT_REASONS",
    "SCHEMA_VARIABLES",
    "Contained",
    "Fixed",
    "ParameterSpec",
    "Product",
    "RepresentationKind",
    "RepresentationSpec",
    "SchemaBinding",
    "SchemaConstraint",
    "Substitution",
    "UnificationResult",
    "Var",
    "is_set_like",
    "unify_bindings",
    "unify_representation_specs",
]


@dataclass(frozen=True, kw_only=True)
class Var:
    """An unbound schema-variable reference."""

    name: str

    def __post_init__(self) -> None:
        validate_name(self.name)


@dataclass(frozen=True, kw_only=True)
class Fixed:
    """A fixed, hashable schema binding value."""

    value: Hashable

    def __post_init__(self) -> None:
        try:
            hash(self.value)
        except TypeError as error:
            raise ValidationError("Fixed schema values must be hashable") from error


def is_set_like(value: object) -> bool:
    """Return whether a value supports collection-style containment."""
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes))


@dataclass(frozen=True, kw_only=True)
class Contained:
    """A consumer-side requirement for a set of schema values."""

    values: frozenset[Hashable]

    def __post_init__(self) -> None:
        if isinstance(self.values, (str, bytes)) or not isinstance(
            self.values, Iterable
        ):
            raise ValidationError("Contained values must be a non-string iterable")
        try:
            values = frozenset(self.values)
        except TypeError as error:
            raise ValidationError("Contained values must be hashable") from error
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, kw_only=True)
class Product:
    """A positional product of schema bindings."""

    elements: tuple[SchemaBinding, ...]

    def __post_init__(self) -> None:
        try:
            elements = tuple(self.elements)
        except TypeError as error:
            raise ValidationError("Product elements must be iterable") from error
        if not elements:
            raise ValidationError("Product elements must not be empty")
        if any(not _is_schema_binding(element) for element in elements):
            raise ValidationError("Product elements must contain schema bindings")
        object.__setattr__(self, "elements", elements)


def _is_schema_binding(value: object) -> bool:
    return isinstance(value, (Var, Fixed, Contained, Product))


SchemaBinding: TypeAlias = Var | Fixed | Contained | Product

SCHEMA_VARIABLES: Vocabulary[VocabularyDescriptor] = Vocabulary()
for _name, _description in (
    ("representation", "Bound by a RepresentationSpec."),
    ("candidate_count", "Bound by port cardinality and proposal size."),
    ("parent_count", "Bound by crossover arity."),
    ("objective_schema", "Bound by an ObservationSchema."),
    ("constraint_schema", "Bound by an ObservationSchema."),
    ("feature_schema", "Bound by a FeatureEncoder output."),
    ("fidelity", "Bound by a FidelityRef on an observation record."),
    (
        "species",
        "Reserved for cooperative coevolution; bound by nothing yet.",
    ),
    (
        "proposal_group",
        "Reserved for quality-diversity emitters; bound by nothing yet.",
    ),
):
    SCHEMA_VARIABLES.register(
        _name,
        VocabularyDescriptor(name=_name, description=_description),
    )


SCHEMA_CONFLICT_REASONS: Vocabulary[VocabularyDescriptor] = Vocabulary()
for _name, _description in (
    (
        "fixed_mismatch",
        "Two fixed bindings for one variable are not equal.",
    ),
    (
        "carrier_mismatch",
        "The two sides declare incompatible binding operations.",
    ),
    (
        "producer_binding_missing",
        "The consumer constrains a variable the producer does not declare.",
    ),
    (
        "containment_on_producer",
        "A containment requirement was declared on the producing side.",
    ),
    (
        "containment_requires_collection",
        "Containment was checked against a producer value without set semantics.",
    ),
    (
        "containment_unsatisfied",
        "The consumer requires values the producer does not provide.",
    ),
    (
        "containment_undecided",
        "Containment cannot be decided while the producer side is an unbound variable.",
    ),
    (
        "product_arity_mismatch",
        "Two product bindings compose a different arity.",
    ),
    (
        "representation_kind_mismatch",
        (
            "The two representation specs declare different kind names "
            "with no subtype relation."
        ),
    ),
):
    SCHEMA_CONFLICT_REASONS.register(
        _name,
        VocabularyDescriptor(name=_name, description=_description),
    )


def _validate_binding(binding: object) -> SchemaBinding:
    if not isinstance(binding, (Var, Fixed, Contained, Product)):
        raise ValidationError(
            "Schema bindings must be Var, Fixed, Contained, or Product"
        )
    return binding


def _copy_bindings(bindings: Mapping[str, SchemaBinding]) -> dict[str, SchemaBinding]:
    if not isinstance(bindings, Mapping):
        raise ValidationError("Schema bindings must be a mapping")
    copied = dict(bindings)
    for name, binding in copied.items():
        validate_name(name)
        _validate_binding(binding)
    return copied


@dataclass(frozen=True, kw_only=True)
class SchemaConstraint:
    """A finding emitted while unifying one schema variable."""

    variable: str
    reason: str
    detail: str = ""

    def __post_init__(self) -> None:
        validate_name(self.variable)
        if SCHEMA_CONFLICT_REASONS.get(self.reason) is None:
            raise ValidationError(f"Unknown schema conflict reason: {self.reason!r}")
        if not isinstance(self.detail, str):
            raise ValidationError("Schema constraint detail must be a string")

    @property
    def deferred(self) -> bool:
        """Return whether this finding may be resolved by a later edge."""
        return self.reason == "containment_undecided"

    def __str__(self) -> str:
        message = f"{self.variable}: {self.reason}"
        return f"{message} ({self.detail})" if self.detail else message


@dataclass(frozen=True, kw_only=True)
class Substitution:
    """An immutable accumulation of schema-variable assignments."""

    assignments: Mapping[str, SchemaBinding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assignments = _copy_bindings(self.assignments)
        object.__setattr__(self, "assignments", MappingProxyType(assignments))

    def resolve(self, binding: SchemaBinding) -> SchemaBinding:
        """Resolve variable references through this substitution."""
        _validate_binding(binding)

        def visit(current: SchemaBinding, seen: set[str]) -> SchemaBinding:
            if isinstance(current, Var):
                if current.name not in self.assignments:
                    return current
                if current.name in seen:
                    raise ValidationError("Cyclic schema substitution")
                return visit(
                    self.assignments[current.name],
                    seen | {current.name},
                )
            if isinstance(current, Product):
                return Product(
                    elements=tuple(visit(element, seen) for element in current.elements)
                )
            return current

        return visit(binding, set())

    def bind(self, name: str, binding: SchemaBinding) -> Substitution:
        """Return a new substitution with one resolved assignment added."""
        validate_name(name)
        _validate_binding(binding)
        resolved = self.resolve(binding)
        if isinstance(resolved, Var) and resolved.name == name:
            return self
        assignments = dict(self.assignments)
        assignments[name] = resolved
        return Substitution(assignments=assignments)


@dataclass(frozen=True, kw_only=True)
class UnificationResult:
    """The substitution and findings produced by schema unification."""

    substitution: Substitution
    findings: tuple[SchemaConstraint, ...] = ()
    unknown_variables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.substitution, Substitution):
            raise ValidationError("Unification substitution must be a Substitution")
        findings = tuple(self.findings)
        if any(not isinstance(finding, SchemaConstraint) for finding in findings):
            raise ValidationError(
                "Unification findings must contain SchemaConstraint values"
            )
        unknown_variables = tuple(dict.fromkeys(self.unknown_variables))
        for variable in unknown_variables:
            validate_name(variable)
        object.__setattr__(self, "findings", findings)
        object.__setattr__(self, "unknown_variables", unknown_variables)

    @property
    def conflicts(self) -> tuple[SchemaConstraint, ...]:
        """Return findings that are not deferred."""
        return tuple(finding for finding in self.findings if not finding.deferred)

    @property
    def deferred(self) -> tuple[SchemaConstraint, ...]:
        """Return findings that may be resolved by a later edge."""
        return tuple(finding for finding in self.findings if finding.deferred)

    @property
    def unified(self) -> bool:
        """Return whether unification found no conflict or unknown variable."""
        return not self.findings and not self.unknown_variables


def _constraint(
    findings: list[SchemaConstraint],
    variable: str,
    reason: str,
    detail: str = "",
) -> None:
    findings.append(SchemaConstraint(variable=variable, reason=reason, detail=detail))


def _unify_pair(
    provided: SchemaBinding,
    required: SchemaBinding,
    variable: str,
    substitution: Substitution,
    findings: list[SchemaConstraint],
) -> Substitution:
    left = substitution.resolve(provided)
    right = substitution.resolve(required)

    if isinstance(left, Var):
        if isinstance(right, Var):
            if left.name == right.name:
                return substitution
            return substitution.bind(left.name, right)
        if isinstance(right, Contained):
            _constraint(
                findings,
                variable,
                "containment_undecided",
                "the producer variable is unbound",
            )
            return substitution
        return substitution.bind(left.name, right)

    if isinstance(right, Var):
        return substitution.bind(right.name, left)

    if isinstance(left, Contained):
        _constraint(
            findings,
            variable,
            "containment_on_producer",
            "the producer declares Contained",
        )
        return substitution

    if isinstance(right, Contained):
        if not isinstance(left, Fixed) or not is_set_like(left.value):
            _constraint(
                findings,
                variable,
                "containment_requires_collection",
                "the producer value has no set semantics",
            )
            return substitution
        try:
            provided_values = frozenset(cast(Iterable[object], left.value))
        except TypeError:
            _constraint(
                findings,
                variable,
                "containment_requires_collection",
                "the producer value cannot be normalized as a collection",
            )
            return substitution
        missing = right.values - provided_values
        if missing:
            _constraint(
                findings,
                variable,
                "containment_unsatisfied",
                f"missing={missing!r}",
            )
        return substitution

    if isinstance(left, Product) and isinstance(right, Product):
        if len(left.elements) != len(right.elements):
            _constraint(
                findings,
                variable,
                "product_arity_mismatch",
                f"provided={len(left.elements)}, required={len(right.elements)}",
            )
            return substitution
        for provided_element, required_element in zip(
            left.elements,
            right.elements,
        ):
            substitution = _unify_pair(
                provided_element,
                required_element,
                variable,
                substitution,
                findings,
            )
        return substitution

    if isinstance(left, Fixed) and isinstance(right, Fixed):
        if left.value != right.value:
            _constraint(
                findings,
                variable,
                "fixed_mismatch",
                f"provided={left.value!r}, required={right.value!r}",
            )
        return substitution

    if isinstance(left, (Fixed, Product)) and isinstance(right, (Fixed, Product)):
        _constraint(
            findings,
            variable,
            "carrier_mismatch",
            f"provided={type(left).__name__}, required={type(right).__name__}",
        )
        return substitution

    raise ValidationError("Unsupported schema binding pair")


def unify_bindings(
    provided: Mapping[str, SchemaBinding],
    required: Mapping[str, SchemaBinding],
    *,
    substitution: Substitution | None = None,
    registry: Vocabulary[VocabularyDescriptor] | None = None,
) -> UnificationResult:
    """Unify producer bindings with consumer-side requirements."""
    provided_bindings = _copy_bindings(provided)
    required_bindings = _copy_bindings(required)
    current = Substitution() if substitution is None else substitution
    if not isinstance(current, Substitution):
        raise ValidationError("Unification substitution must be a Substitution")
    variable_registry = SCHEMA_VARIABLES if registry is None else registry

    unknown_variables: list[str] = []
    for name in (*provided_bindings, *required_bindings):
        if variable_registry.get(name) is None and name not in unknown_variables:
            unknown_variables.append(name)

    findings: list[SchemaConstraint] = []
    for name, required_binding in required_bindings.items():
        if name not in provided_bindings:
            resolved_required = current.resolve(required_binding)
            if not isinstance(resolved_required, Var):
                _constraint(
                    findings,
                    name,
                    "producer_binding_missing",
                    "the producer does not declare this binding",
                )
            continue
        current = _unify_pair(
            provided_bindings[name],
            required_binding,
            name,
            current,
            findings,
        )

    return UnificationResult(
        substitution=current,
        findings=tuple(findings),
        unknown_variables=tuple(unknown_variables),
    )


_SCHEMA_BINDING_TYPES = (Var, Fixed, Contained, Product)


@dataclass(frozen=True, kw_only=True)
class ParameterSpec:
    """One named parameter of a representation, expressed as a schema binding.

    The ``value`` field uses the same carrier types as ``DataSpec.bindings``
    (``Var`` / ``Fixed`` / ``Contained`` / ``Product``).  This is deliberate:
    per-parameter unification is delegated to the existing ``unify_bindings``
    machinery in ``schema.py``, so no second vocabulary of binding carriers is
    needed.

    **Relationship to ``DataSpec.bindings`` carriers**: ``ParameterSpec.value``
    is the same ``SchemaBinding`` union — not a separate type.  The difference
    is semantic: ``DataSpec.bindings`` binds names registered in
    ``SCHEMA_VARIABLES``, while ``ParameterSpec.value`` binds parameter names
    that are local to one representation kind.  When we call ``unify_bindings``
    for parameter unification we supply a per-kind registry so these local names
    are treated as known (see ``_kind_param_registry``).

    For the core kinds the value in a concrete ``RepresentationSpec`` is always
    a ``Fixed`` wrapping a plain Python scalar — ``Fixed(value=10)`` for a
    dimension, ``Fixed(value=5)`` for a permutation length.  In a
    ``RepresentationKind`` descriptor the value is ``Var(name=...)`` to express
    that the parameter must be bound by the spec.  ``Contained`` and ``Product``
    are available for custom kinds with richer semantics (e.g. alphabet subsets).
    """

    name: str
    value: SchemaBinding

    def __post_init__(self) -> None:
        validate_identifier(self.name)
        if not isinstance(self.value, _SCHEMA_BINDING_TYPES):
            raise ValidationError(
                "ParameterSpec value must be a schema binding "
                "(Var, Fixed, Contained, Product)"
            )


def _make_params_mapping(
    params: tuple[ParameterSpec, ...],
) -> MappingProxyType[str, SchemaBinding]:
    result: dict[str, SchemaBinding] = {}
    for p in params:
        if p.name in result:
            raise ValidationError(
                f"Duplicate parameter name in RepresentationKind: {p.name!r}"
            )
        result[p.name] = p.value
    return MappingProxyType(result)


def _kind_param_registry(
    kind_descriptor: RepresentationKind,
) -> Vocabulary[VocabularyDescriptor]:
    """Build a vocabulary of this kind's parameter names.

    ``unify_bindings`` classifies any name absent from its registry as an
    ``unknown_variable`` and returns ``unified=False``.  Representation
    parameters are local to their kind — not ``SCHEMA_VARIABLES`` — so we
    build a per-kind registry containing exactly the parameter names the kind
    declares.  This prevents ``dim``, ``length``, etc. from being treated as
    unknown variables during parameter unification.
    """
    reg: Vocabulary[VocabularyDescriptor] = Vocabulary(
        name_validator=validate_identifier
    )
    for p in kind_descriptor.parameters:
        reg.register(p.name, VocabularyDescriptor(name=p.name, description=""))
    return reg


@dataclass(frozen=True, kw_only=True)
class RepresentationKind(VocabularyDescriptor):
    """Registry descriptor for one representation kind.

    Attributes
    ----------
    name : str
        The stable kind name (e.g. ``"vector"``).  Registered permanently.
    description : str
        Human-readable description.
    parameters : tuple[ParameterSpec, ...]
        Declared parameters for this kind, in definition order.
    unify : callable or None
        Custom unification logic.  Signature::

            unify(provided: Mapping, required: Mapping,
                  registry: Vocabulary) -> UnificationResult

        where both mappings are ``{param_name: SchemaBinding}`` and
        ``registry`` is the per-kind parameter name vocabulary.  When ``None``
        (the default), per-parameter equality via
        :func:`~saealib.space._representation.unify_bindings` is used.
        Override only when a parameter must unify by containment instead of
        equality (e.g. the ``sequence`` kind's ``alphabet`` parameter).
    """

    parameters: tuple[ParameterSpec, ...] = ()
    unify: Callable[[Mapping, Mapping, Vocabulary], UnificationResult] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        try:
            params = tuple(self.parameters)
        except TypeError as exc:
            raise ValidationError(
                "RepresentationKind.parameters must be iterable"
            ) from exc
        for p in params:
            if not isinstance(p, ParameterSpec):
                raise ValidationError(
                    "RepresentationKind.parameters must contain ParameterSpec values"
                )
        object.__setattr__(self, "parameters", params)
        _make_params_mapping(params)
        if self.unify is not None and not callable(self.unify):
            raise ValidationError("RepresentationKind.unify must be callable or None")


REPRESENTATION_KINDS: Vocabulary[RepresentationKind] = Vocabulary(
    name_validator=validate_identifier,
)
"""Registry of representation kind descriptors.

Registered names are persistent schema vocabulary.  Do not remove or rename
existing entries.  The initial registrations are ``vector``,
``permutation``, and ``sequence``.
"""


def _sequence_unify(
    provided: Mapping[str, SchemaBinding],
    required: Mapping[str, SchemaBinding],
    registry: Vocabulary[VocabularyDescriptor],
) -> UnificationResult:
    """Containment-based unification for the sequence kind.

    The ``alphabet`` parameter supports containment (``Contained``) so that a
    space offering a large alphabet accepts an operator that only requires a
    subset.  The ``min_length`` and ``max_length`` parameters use equality.
    The same ``unify_bindings`` call handles all three because the caller is
    responsible for putting ``Contained`` in the *required* binding when it
    wants containment semantics; the core engine in ``schema.py`` then applies
    the containment check.
    """
    return unify_bindings(provided, required, registry=registry)


REPRESENTATION_KINDS.register(
    "vector",
    RepresentationKind(
        name="vector",
        description="A fixed-length dense real-valued (or integer) vector.",
        parameters=(ParameterSpec(name="dim", value=Var(name="dim")),),
        unify=None,  # equality on dim — the default path
    ),
)

REPRESENTATION_KINDS.register(
    "permutation",
    RepresentationKind(
        name="permutation",
        description=(
            "A permutation of the integers [0, length).  "
            "Compatible operators must request exactly this kind — "
            "there is no subtype relation with integer vectors."
        ),
        parameters=(ParameterSpec(name="length", value=Var(name="length")),),
        unify=None,  # equality on length
    ),
)

REPRESENTATION_KINDS.register(
    "sequence",
    RepresentationKind(
        name="sequence",
        description=(
            "A variable-length sequence over a finite alphabet.  "
            "The alphabet parameter supports containment: a space with a larger "
            "alphabet satisfies an operator that requires a subset.  "
            "Use Contained(values=frozenset({...})) in the required spec's "
            "alphabet parameter to express a subset requirement."
        ),
        parameters=(
            ParameterSpec(name="alphabet", value=Var(name="alphabet")),
            ParameterSpec(name="min_length", value=Var(name="min_length")),
            ParameterSpec(name="max_length", value=Var(name="max_length")),
        ),
        unify=_sequence_unify,
    ),
)


@dataclass(frozen=True, kw_only=True)
class RepresentationSpec:
    """A concrete representation: a registered kind name plus its parameters.

    This is the value that binds the ``representation`` schema variable
    declared in :data:`~saealib.space._representation.SCHEMA_VARIABLES`.

    Parameters
    ----------
    kind : str
        A name registered in :data:`REPRESENTATION_KINDS`.
    parameters : tuple[ParameterSpec, ...]
        Concrete parameter values for the kind.  In a concrete spec the
        parameter values are typically ``Fixed`` bindings wrapping plain
        Python scalars.
    """

    kind: str
    parameters: tuple[ParameterSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        validate_identifier(self.kind)
        if REPRESENTATION_KINDS.get(self.kind) is None:
            raise ConfigurationError(
                f"Unknown representation kind: {self.kind!r}. "
                f"Register it in REPRESENTATION_KINDS before use."
            )
        try:
            params = tuple(self.parameters)
        except TypeError as exc:
            raise ValidationError(
                "RepresentationSpec.parameters must be iterable"
            ) from exc
        for p in params:
            if not isinstance(p, ParameterSpec):
                raise ValidationError(
                    "RepresentationSpec.parameters must contain ParameterSpec values"
                )
        object.__setattr__(self, "parameters", params)
        _make_params_mapping(params)  # validates uniqueness

    def _as_bindings(self) -> dict[str, SchemaBinding]:
        return dict(_make_params_mapping(self.parameters))


def unify_representation_specs(
    provided: RepresentationSpec,
    required: RepresentationSpec,
) -> UnificationResult:
    """Check whether *provided* satisfies *required*.

    Returns a :class:`~saealib.space._representation.UnificationResult`.
    The result is unified (``result.unified is True``) iff:

    1. Both specs share the same kind name.
    2. The kind's per-parameter unification (or custom ``unify``) finds no
       conflict.

    When the kind names differ the result carries a
    ``representation_kind_mismatch`` finding (which compiler rules
    map to an ``incompatible_representation`` diagnostic) and unification
    fails immediately — there is no subtype lattice between kinds.
    """
    if not isinstance(provided, RepresentationSpec) or not isinstance(
        required, RepresentationSpec
    ):
        raise ValidationError(
            "unify_representation_specs requires RepresentationSpec values"
        )

    if provided.kind != required.kind:
        finding = SchemaConstraint(
            variable="representation",
            reason="representation_kind_mismatch",
            detail=(
                f"provided kind={provided.kind!r}, required kind={required.kind!r}"
            ),
        )
        return UnificationResult(
            substitution=Substitution(),
            findings=(finding,),
        )

    kind_descriptor = REPRESENTATION_KINDS.get(provided.kind)
    # kind_descriptor is guaranteed non-None by RepresentationSpec.__post_init__
    assert kind_descriptor is not None

    provided_bindings = provided._as_bindings()
    required_bindings = required._as_bindings()
    param_registry = _kind_param_registry(kind_descriptor)

    if kind_descriptor.unify is not None:
        return kind_descriptor.unify(
            provided_bindings, required_bindings, param_registry
        )

    return unify_bindings(provided_bindings, required_bindings, registry=param_registry)
