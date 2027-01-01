"""Structured diagnostics, their severities, and the registered code vocabulary."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum

from saealib._public_module import _publish_public_module
from saealib._vocabulary import Vocabulary, VocabularyDescriptor
from saealib.component.position import Position
from saealib.exceptions import ValidationError

__all__ = [
    "DIAGNOSTIC_CODES",
    "ContractPath",
    "Diagnostic",
    "DiagnosticBag",
    "DiagnosticCodeDescriptor",
    "DiagnosticCodeVocabulary",
    "Severity",
    "near_miss_suggestions",
]


class Severity(str, Enum):
    """Severity levels a diagnostic can carry."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


def near_miss_suggestions(
    name: str, vocabulary: Vocabulary, *, count: int = 3
) -> tuple[str, ...]:
    """Return registered names closest to an unregistered ``name``."""
    folded = name.casefold()
    scored = [
        (
            difflib.SequenceMatcher(None, folded, str(candidate).casefold()).ratio(),
            str(candidate),
        )
        for candidate in vocabulary.names()
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    matches = [candidate for ratio, candidate in scored if ratio >= 0.6]
    return tuple(matches[:count])


@dataclass(frozen=True, kw_only=True)
class ContractPath:
    """An ordered component path with an optional role and port."""

    components: tuple[str, ...]
    role: str | None = None
    port: str | None = None

    def __post_init__(self) -> None:
        components = tuple(self.components)
        if not components or any(
            not isinstance(component, str) or not component for component in components
        ):
            raise ValidationError("A contract path must contain a component id")
        if self.role is not None and (not isinstance(self.role, str) or not self.role):
            raise ValidationError("A contract path role must be a non-empty string")
        if self.port is not None and (not isinstance(self.port, str) or not self.port):
            raise ValidationError("A contract path port must be a non-empty string")
        object.__setattr__(self, "components", components)

    def __str__(self) -> str:
        rendered = ".".join(self.components)
        if self.role is not None:
            rendered += f"[{self.role}]"
        if self.port is not None:
            rendered += f".{self.port}"
        return rendered


DiagnosticCodeVocabulary = Vocabulary[VocabularyDescriptor]


@dataclass(frozen=True, kw_only=True)
class DiagnosticCodeDescriptor(VocabularyDescriptor):
    """Registration metadata for a diagnostic code.

    Attributes
    ----------
    severity : Severity
        Severity the code is reported with.
    resolution : str or None
        Example resolution a finding can offer.
    """

    severity: Severity
    resolution: str | None = None


DIAGNOSTIC_CODES = DiagnosticCodeVocabulary()
DIAGNOSTIC_CODES.register(
    "unknown_data_spec",
    VocabularyDescriptor(
        name="unknown_data_spec",
        description="A data specification kind has not been registered.",
    ),
)
for _name, _description in (
    (
        "component_binding_selected",
        "A component or semantic value was selected during execution preparation.",
    ),
    (
        "feature_encoder_default_selected",
        "A default FeatureEncoder was selected during execution preparation.",
    ),
    (
        "transform_not_applicable",
        "A step of with_transform() cannot be applied to what the component reads.",
    ),
    (
        "transform_selected",
        "Values are transformed right before components read them.",
    ),
    (
        "transform_default_switched_off",
        "A setting above a component switches off the transform it uses by default.",
    ),
    (
        "transform_without_effect",
        "No component uses a setting of with_transform().",
    ),
    ("transform_during_run", "with_transform() was called on a component of a run."),
    ("uninitialized_state_write", "A state write has no initialized predecessor."),
    ("concurrent_state_write", "Two state writes are not ordered."),
    ("unreachable_state_read", "A state read has no reachable initialized writer."),
    ("concurrent_state_read_write", "A state read and write are not ordered."),
    ("unknown_role", "A component contract role has not been registered."),
    ("unknown_schema_variable", "A data binding key has not been registered."),
    ("unknown_cardinality", "A port cardinality has not been registered."),
    ("unknown_service", "A port service requirement has not been registered."),
    (
        "unresolved_service",
        "A declared port service is registered but is not provided by "
        "the bound context.",
    ),
    ("unknown_state_namespace", "A state-key namespace has not been registered."),
    (
        "unknown_runtime_capability",
        "A required runtime capability has not been registered.",
    ),
    ("unknown_assumption_key", "An assumption key has not been registered."),
    (
        "contract_unavailable",
        "A component contract exists but cannot be called or has the wrong type.",
    ),
    (
        "part_contract_mismatch",
        "A declared part is missing, has no callable contract, or disagrees "
        "with its held component.",
    ),
    (
        "undeclared_part",
        "A component attribute holds a child component that is not declared "
        "in the contract's parts.",
    ),
    (
        "duplicate_component_id",
        "A component id occurs more than once in a component graph.",
    ),
    (
        "invalid_graph_edge",
        "A graph edge refers to a node that is not present in the graph.",
    ),
    (
        "invalid_entry_point",
        "A graph entry point is empty or refers to a missing node.",
    ),
    (
        "invalid_state_binding",
        "A state binding refers to a node that is not present in the graph.",
    ),
    (
        "unreachable_node",
        "A graph node cannot be reached from any declared entry point.",
    ),
    ("conflicting_rewrite", "Two resolution rules claimed the same graph location."),
    (
        "unstable_compilation",
        "Resolution did not reach a fixed point within the compilation limit.",
    ),
    (
        "unclaimed_rewrite",
        "A resolution rule changed a graph location without claiming it.",
    ),
    (
        "structured_execution_mutation",
        "A resolution rule changed the lowered structured execution tree.",
    ),
    (
        "incompatible_port",
        "A data connection does not satisfy its producer and consumer port contracts.",
    ),
    (
        "unknown_port",
        "A data connection names a port that is not declared at its graph endpoint.",
    ),
    (
        "ambiguous_port",
        "A data connection names a port shared by multiple roles without "
        "selecting one.",
    ),
    ("unresolved_input", "A required input has no compatible upstream producer."),
    (
        "missing_required_component",
        "A required optimizer component is not available after resolution.",
    ),
    (
        "component_protocol_mismatch",
        "A configured component does not provide a required callable operation.",
    ),
    (
        "cannot_verify_component_requirement",
        "A component requirement cannot be determined from the available declarations.",
    ),
    (
        "missing_surrogate_manager",
        "The selected strategy requires a surrogate manager that is not available.",
    ),
    (
        "contradicting_surrogate_requirement",
        "A template strategy's explicit surrogate requirement contradicts its "
        "declared flow, so the flow-derived value is used.",
    ),
    (
        "missing_acquisition",
        "The selected strategy requires an acquisition component that is not "
        "available.",
    ),
    (
        "objective_count_mismatch",
        "A per-objective vector of a comparator or an acquisition function does "
        "not match the problem objective count.",
    ),
    (
        "constraint_count_mismatch",
        "The weights of an acquisition function on a constraint quantity do not "
        "match the number of constraints.",
    ),
    (
        "invalid_acquisition_weights",
        "The weights of an acquisition function are not finite, non-negative "
        "importances of the objectives.",
    ),
    (
        "prediction_kind_mismatch",
        "A component needs objective values, but the surrogate predicts labels, "
        "ranks, or constraint values.",
    ),
    (
        "reference_points_dimension_mismatch",
        "A comparator's reference points do not match the problem objective count.",
    ),
    (
        "inconsistent_evaluator_lifecycle",
        "evaluator.Evaluator "
        "submit, collect, and acknowledge methods are not consistently "
        "implemented.",
    ),
    (
        "strategy_graph_unavailable",
        "The selected strategy could not provide a graph for preparation.",
    ),
    ("ambiguous_input", "An input has multiple compatible upstream producers."),
    (
        "invalid_flow_transform",
        "A declared edge transform is unknown or does not accept the preceding "
        "data kind.",
    ),
    (
        "cannot_verify_stage_flow",
        "A Stage has no flow summary, so its component connections cannot be verified.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _name,
        VocabularyDescriptor(name=_name, description=_description),
    )
DIAGNOSTIC_CODES.register(
    "schema_variable_unbound",
    VocabularyDescriptor(
        name="schema_variable_unbound",
        description="A schema variable could not be bound during compilation.",
    ),
)
DIAGNOSTIC_CODES.register(
    "incompatible_representation",
    VocabularyDescriptor(
        name="incompatible_representation",
        description=(
            "A component requires a representation kind the provided "
            "space does not offer. The diagnostic names both the "
            "provided and the required kind."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pymoo_partial_feedback_unsupported",
    VocabularyDescriptor(
        name="pymoo_partial_feedback_unsupported",
        description=(
            "An algorithm.Pymoo feedback consumer requires complete batches but the "
            "runtime may deliver partial feedback."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "unregistered_diagnostic_code",
    VocabularyDescriptor(
        name="unregistered_diagnostic_code",
        description="A diagnostic was emitted with an unregistered code.",
    ),
)
DIAGNOSTIC_CODES.register(
    "ambiguous_adapter",
    VocabularyDescriptor(
        name="ambiguous_adapter",
        description=(
            "More than one lossless adapter can be inserted for one connection."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "cannot_verify_data_kind",
    VocabularyDescriptor(
        name="cannot_verify_data_kind",
        description=(
            "A connection names an unregistered data kind or cardinality, so "
            "its compatibility cannot be verified."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "surrogate_uncertainty_mismatch",
    VocabularyDescriptor(
        name="surrogate_uncertainty_mismatch",
        description=(
            "An acquisition requires uncertainty estimates that its prediction "
            "source does not provide."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "missing_acquisition_quantity",
    VocabularyDescriptor(
        name="missing_acquisition_quantity",
        description="An acquisition quantity has no matching prediction quantity.",
    ),
)
DIAGNOSTIC_CODES.register(
    "cannot_verify_acquisition_quantity",
    VocabularyDescriptor(
        name="cannot_verify_acquisition_quantity",
        description="The manager's prediction quantity names cannot be determined.",
    ),
)
DIAGNOSTIC_CODES.register(
    "cannot_verify_surrogate_uncertainty",
    VocabularyDescriptor(
        name="cannot_verify_surrogate_uncertainty",
        description=(
            "Uncertainty support for a prediction quantity cannot be determined."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "cannot_verify_port",
    VocabularyDescriptor(
        name="cannot_verify_port",
        description=(
            "A connection names a port that is not declared at its graph "
            "endpoint, so the connection cannot be verified."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "missing_population_column",
    VocabularyDescriptor(
        name="missing_population_column",
        description=(
            "A component requires population columns that the running state "
            "does not carry."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pristine_copy_unavailable",
    VocabularyDescriptor(
        name="pristine_copy_unavailable",
        description=(
            "A component that keeps construction-time state was re-inserted "
            "after its construction-time copy could not be made."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "external_engine_ranking_fixed",
    VocabularyDescriptor(
        name="external_engine_ranking_fixed",
        description=(
            "A run using an external engine keeps its own ranking values and "
            "cannot change the violation aggregation or its parameters."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "violation_aggregation_failed",
    VocabularyDescriptor(
        name="violation_aggregation_failed",
        description=(
            "The configured violation aggregation raised or returned an invalid "
            "per-row value while recomputing stored rows."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "aggregator_change_with_evaluation",
    VocabularyDescriptor(
        name="aggregator_change_with_evaluation",
        description=(
            "A commit point cannot change the violation aggregator and run a "
            "transition that requests evaluations together."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "repair_requires_vector_space",
    VocabularyDescriptor(
        name="repair_requires_vector_space",
        description=(
            "Candidate repair needs a vector space; a permutation or sequence "
            "space has no candidate repair."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pymoo_constraint_rule_locked",
    VocabularyDescriptor(
        name="pymoo_constraint_rule_locked",
        description=(
            "A change to the constraint rule or its parameters was refused "
            "while an algorithm.Pymoo takes part in the run."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pymoo_unsupported_constraint_rule",
    VocabularyDescriptor(
        name="pymoo_unsupported_constraint_rule",
        description=(
            "An algorithm.Pymoo run requires a "
            "comparator.constraint_rule.FeasibilityFirst or "
            "comparator.constraint_rule.Penalty constraint rule."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pymoo_pop_size_mismatch",
    VocabularyDescriptor(
        name="pymoo_pop_size_mismatch",
        description=(
            "A wrapped pymoo algorithm's initial population size does not "
            "match the running population size."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "pymoo_pop_size_unverified",
    VocabularyDescriptor(
        name="pymoo_pop_size_unverified",
        description=(
            "A wrapped pymoo algorithm's initial population size cannot be "
            "determined before it runs."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "state_not_checkpointable",
    VocabularyDescriptor(
        name="state_not_checkpointable",
        description=(
            "A component declares that its state cannot be exported to a "
            "portable checkpoint."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "opaque_state_effects",
    VocabularyDescriptor(
        name="opaque_state_effects",
        description=(
            "A node declares its state effects non-enumerable, so its state "
            "reads and writes cannot be verified."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "constraints_not_learned",
    DiagnosticCodeDescriptor(
        name="constraints_not_learned",
        description=(
            "An explicit surrogate manager does not learn the problem's constraints."
        ),
        severity=Severity.WARNING,
        resolution=(
            "Add 'g' to targets, use a constraint training set, or omit surrogate "
            "to use the default manager."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "gradient_repair_integer_only",
    DiagnosticCodeDescriptor(
        name="gradient_repair_integer_only",
        description=(
            "repair.Gradient finite-difference gradients cannot be used on an "
            "integer-only problem."
        ),
        severity=Severity.ERROR,
        resolution=(
            "Drop repair.Gradient, or use continuous variables for the problem."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "constraint_learning_fallback",
    DiagnosticCodeDescriptor(
        name="constraint_learning_fallback",
        description=(
            "The surrogate cannot fit constraint columns, so only objective "
            "values are learned."
        ),
        severity=Severity.WARNING,
        resolution=(
            "Use a surrogate that can fit the objective and constraint columns "
            "to learn constraints."
        ),
    ),
)


@dataclass(frozen=True, kw_only=True)
class Diagnostic:
    """A structured finding attached to a contract path or a tree position."""

    severity: Severity
    code: str
    message: str
    path: ContractPath | Position
    related: tuple[ContractPath | Position, ...] = ()
    resolutions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.path, (ContractPath, Position)):
            raise ValidationError(
                "Diagnostic paths must be ContractPath or Position values"
            )
        related = tuple(self.related)
        if any(not isinstance(path, (ContractPath, Position)) for path in related):
            raise ValidationError(
                "Related diagnostic paths must be ContractPath or Position values"
            )
        object.__setattr__(self, "related", related)
        object.__setattr__(self, "resolutions", tuple(self.resolutions))

    def __str__(self) -> str:
        path = self.path
        where = "<root>" if isinstance(path, Position) and not len(path) else str(path)
        return f"{self.severity.value} [{self.code}] at {where}: {self.message}"


class DiagnosticBag:
    """An append-only collection of diagnostics."""

    def __init__(self, diagnostics: Iterable[Diagnostic] = ()) -> None:
        self._diagnostics: list[Diagnostic] = list(diagnostics)

    def append(self, diagnostic: Diagnostic) -> None:
        """Append one diagnostic."""
        self._diagnostics.append(diagnostic)

    def extend(self, diagnostics: Iterable[Diagnostic]) -> None:
        """Append diagnostics from an iterable."""
        self._diagnostics.extend(diagnostics)

    @property
    def has_errors(self) -> bool:
        """Return whether an error diagnostic is present."""
        return any(
            diagnostic.severity is Severity.ERROR for diagnostic in self._diagnostics
        )

    def __iter__(self) -> Iterator[Diagnostic]:
        return iter(self._diagnostics)

    def __len__(self) -> int:
        return len(self._diagnostics)


DIAGNOSTIC_CODES.register(
    "parameter_group_incomplete",
    VocabularyDescriptor(
        name="parameter_group_incomplete",
        description=(
            "A parameter change named some but not all of the names one "
            "runtime parameter handler declares, so the handler saw a "
            "combination the caller did not intend."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "missing_genome_codec",
    VocabularyDescriptor(
        name="missing_genome_codec",
        description=(
            "Portable population state requires a GenomeCodec offered by the "
            "configured search space."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "missing_runtime_capability",
    VocabularyDescriptor(
        name="missing_runtime_capability",
        description=(
            "A graph node requires a runtime capability absent from the "
            "configured runtime offer."
        ),
    ),
)
DIAGNOSTIC_CODES.register(
    "incompatible_feedback_lifecycle",
    VocabularyDescriptor(
        name="incompatible_feedback_lifecycle",
        description=(
            "A feedback producer's delivery lifecycle does not satisfy the "
            "consumer's declared FeedbackContract."
        ),
    ),
)

for _name, _severity, _description, _resolution in (
    (
        "duplicate_component_placement",
        Severity.ERROR,
        "The same component instance is placed at two positions in the tree.",
        "Hold each component instance at exactly one position; borrow a shared "
        "instance through a call argument instead.",
    ),
    (
        "component_cycle",
        Severity.ERROR,
        "A component contains itself through its children.",
        "Break the cycle so that the children below each position form a tree.",
    ),
    (
        "unsupported_container",
        Severity.ERROR,
        "A component is held in a container the tree cannot place, or in a "
        "container that contains itself.",
        "Hold child components in a built-in list, tuple, or dict; those "
        "containers may also hold plain values.",
    ),
    (
        "unaddressable_attribute",
        Severity.ERROR,
        "A component is held in an instance attribute whose name is not a Python "
        "identifier, so no position can name it.",
        "Hold the child in an attribute whose name is a Python identifier.",
    ),
    (
        "component_unbound",
        Severity.ERROR,
        "A reserved attribute was read on a component that no run has bound, or "
        "the optimization of the component has not started.",
        "Read rng, problem, progress, and shared only while a run uses the "
        "component, or through a standalone call that binds the component for "
        "the block. Start a child optimization with step_once(), and run a "
        "separate optimization copy with solve() or branch().",
    ),
    (
        "component_already_bound",
        Severity.ERROR,
        "A component was bound to a run while another run still held it.",
        "Bind each component in one run; build a fresh component for another run.",
    ),
    (
        "stale_component_write",
        Severity.ERROR,
        "A held write was applied after the binding it was recorded for ended.",
        "Apply or discard a held write before its component is unbound or bound again.",
    ),
    (
        "reserved_attribute",
        Severity.ERROR,
        "A component assigns or overrides a name the runtime reserves (rng, "
        "problem, pending, progress, shared), or declares it as a runtime "
        "parameter.",
        "Treat rng, problem, pending, progress, and shared as reserved names, "
        "and pass constructor settings such as seed through __init__.",
    ),
    (
        "configuration_not_captured",
        Severity.WARNING,
        "A component was not constructed through its class call, so the "
        "arguments of its construction are not recorded.",
        "Construct every component by calling its class, so that the runtime "
        "records the configuration of its position.",
    ),
    (
        "uninferable_attribute",
        Severity.WARNING,
        "A component pattern hides its children from the tree inference: "
        "__slots__, a custom __dict__ descriptor or __getattribute__, a custom "
        "__setattr__ or __delattr__, a class attribute holding a component, a "
        "property, or a wrapper object holding a component directly.",
        "Hold child components in plain instance attributes when the tree must "
        "see them.",
    ),
    (
        "column_drop_deferred",
        Severity.WARNING,
        "Column alignment cannot drop columns because the initializer's "
        "columns are unknown.",
        "Declare the initializer's columns so alignment can drop the columns no "
        "remaining component requires.",
    ),
    (
        "replacement_evaluation_unavailable",
        Severity.ERROR,
        "A replacement evaluation lacks a running state, a population, or an "
        "evaluator.",
        "Request a replacement evaluation only from a run that holds a state, a "
        "population, and an evaluator.",
    ),
    (
        "parameter_not_settable",
        Severity.ERROR,
        "A runtime parameter write names a value the component cannot change "
        "during a run.",
        "Declare a settable value with @runtime_parameters(...) to assign it, or "
        "with @updates(...) on a handler to keep derived state consistent; "
        "declaring one name with both is not allowed.  A reserved, invalid, or "
        "variadic name cannot be declared, so replace the component with one "
        "built for the new value (ReplaceComponent).",
    ),
):
    DIAGNOSTIC_CODES.register(
        _name,
        DiagnosticCodeDescriptor(
            name=_name,
            description=_description,
            severity=_severity,
            resolution=_resolution,
        ),
    )

for _role_name, _role_description, _role_resolution in (
    (
        "role_signature_mismatch",
        "A role method override does not accept every call the role table allows.",
        "Keep the parameter names, kinds, and defaults of the role method; add "
        "only parameters that have a default.",
    ),
    (
        "role_conflict",
        "Two roles in one class lineage define the same role name or the same "
        "method name.",
        "Give the roles distinct names and method names, or keep only one of "
        "them in the class lineage.",
    ),
    (
        "role_base_not_component",
        "A role was registered for a class that is not a component.Component subclass.",
        "Register the role for the component.Component subclass that declares "
        "the role methods; the component base and a mixin cannot carry a role.",
    ),
    (
        "role_has_descendants",
        "A role was registered for a class that already has a subclass.",
        "Register the role before any subclass of the class is created.",
    ),
    (
        "role_definition_location",
        "A role method is declared by a class of the MRO that does not carry the role.",
        "Declare the role method in the component class and call super() to "
        "reach an implementation of a base.",
    ),
    (
        "role_method_kind",
        "A role method is not a plain instance method.",
        "Declare the role method as a plain instance method; a static method, a "
        "class method, and another descriptor are not supported.",
    ),
    (
        "role_default_population",
        "A role method defaults a parameter to a Population.",
        "Pass the population as an argument instead of using it as a default value.",
    ),
    (
        "role_install_failed",
        "The role boundary could not be installed on the class.",
        "Let ComponentMeta replace the role method attribute, or register the "
        "role on a class whose metaclass permits it.",
    ),
    (
        "missing_declaration",
        "A class defines a method without declaring what it does.",
        "Add one of the lines in the message to the class.",
    ),
    (
        "unknown_declared_value",
        "A class or an instance declares a value that does not exist or cannot be "
        "read.",
        "Use one of the values in the message.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _role_name,
        DiagnosticCodeDescriptor(
            name=_role_name,
            description=_role_description,
            severity=Severity.ERROR,
            resolution=_role_resolution,
        ),
    )

for _stream_name, _stream_description, _stream_resolution in (
    (
        "invalid_branch_id",
        "A nested optimization id cannot be encoded as a canonical key.",
        "Use a nested optimization id that can be encoded as a canonical key.",
    ),
    (
        "invalid_stream_position",
        "A stream position is not a Position value.",
        "Pass the Position of the component, not a subclass or another value.",
    ),
    (
        "invalid_seed",
        "A seed is not a non-negative integer or a sequence of them.",
        "Pass a non-negative integer, or a non-empty list, tuple, or "
        "one-dimensional integer array of non-negative integers.",
    ),
    (
        "explicit_seed_changed",
        "A position requests an explicit seed that differs from the seed "
        "already recorded for it, or mixes an explicit and a derived stream.",
        "Change an explicit seed only through a replacement that re-keys the "
        "position, and keep requesting the same seed otherwise.",
    ),
    (
        "random_streams_state_mismatch",
        "An exported stream entry cannot be read as stream state.",
        "Resume from a stream state written by this library version.",
    ),
    (
        "random_stream_spawned",
        "A held generator spawned child streams, whose lineage is not part of "
        "a stream state.",
        "Do not call spawn on the generators of a stream table.",
    ),
    (
        "unsupported_derivation_version",
        "An exported stream table has no derivation version this library "
        "derives stream keys with.",
        "Resume from a stream state written by this library version, or start "
        "a new run.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _stream_name,
        DiagnosticCodeDescriptor(
            name=_stream_name,
            description=_stream_description,
            severity=Severity.ERROR,
            resolution=_stream_resolution,
        ),
    )

for _runtime_name, _runtime_description in (
    (
        "component_placement_changed",
        "A place change does not fit the component tree, or the placement "
        "changed while the commit point applied its records.",
    ),
    (
        "column_declaration_failed",
        "A staged column change is refused, or a column declaration conflicts "
        "with the published column.",
    ),
    (
        "root_facts_changed",
        "The completion or refill facts of the root are invalid, or change "
        "while work is in flight.",
    ),
    (
        "parameter_change_refused",
        "A parameter change failed without a positioned diagnostic of its own.",
    ),
    (
        "parameter_target_unplaced",
        "A parameter change names a component that the run's tree does not place.",
    ),
    (
        "parameter_target_unbound",
        "A parameter change names a component that no run binds.",
    ),
    (
        "parameter_change_structural",
        "A parameter change would replace a component held at the name instead "
        "of setting a value.",
    ),
    (
        "commit_point_no_write",
        "A change was attempted while a commit point applied its own records.",
    ),
    (
        "component_write_needs_pending",
        "A bound component was written outside its pending view.",
    ),
    ("runtime_closed", "A call was made on a run that is closed."),
    ("runtime_finished", "A change was asked for after the run finished."),
    (
        "initializer_already_used",
        "An initializer was changed after it gave the initial candidates.",
    ),
    ("branch_problem", "A Problem would be counted on both sides."),
    ("branch_template_copy_failed", "A nested optimization template cannot be copied."),
    (
        "branch_evaluator_not_immediate",
        "An evaluator for a nested optimization is not immediate.",
    ),
    ("branch_key_reused", "A nested optimization key is used twice for one template."),
    ("take_problem", "A taken observation solves a different problem."),
    ("take_unevaluated", "A taken observation has a row that was not truly evaluated."),
    ("template_role", "A nested optimization template lacks the optimization role."),
    ("template_advanced", "A nested optimization template has advanced or finished."),
    (
        "runtime_reentered",
        "A call-out of a guarded run region tried to start another guarded region.",
    ),
    (
        "root_problem_mismatch",
        "The root optimization is configured with a problem other than the "
        "problem of the run.",
    ),
    (
        "shared_problem_with_max_fe",
        "A child optimization solves its enclosing optimization's problem and "
        "carries max_fe, which would share the enclosing evaluation count.",
    ),
    (
        "unrelated_problem_shares_function",
        "A child optimization evaluates the enclosing optimization's function "
        "in an unrelated problem without a source.",
    ),
    (
        "island_without_comparator",
        "An island has no comparator to rank rows for migration.",
    ),
    (
        "optimization_takes_no_rows",
        "A component of the optimization declares that it cannot take rows added from "
        "outside its own proposals.",
    ),
    (
        "island_problem_mismatch",
        "Migration joins islands whose problems differ in their objective "
        "function, evaluation adapter, constraints, direction, dimension, or "
        "objective count.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _runtime_name,
        DiagnosticCodeDescriptor(
            name=_runtime_name,
            description=_runtime_description,
            severity=Severity.ERROR,
        ),
    )

DIAGNOSTIC_CODES.register(
    "unknown_max_fe",
    DiagnosticCodeDescriptor(
        name="unknown_max_fe",
        description=(
            "A component reads max_fe or ratio, but the evaluation bound of its "
            "optimization is unknown."
        ),
        severity=Severity.ERROR,
        resolution=(
            "Add max_fe(...) to the termination or set hard_max_fe on the problem."
        ),
    ),
)


for _shared_name, _shared_description, _shared_resolution in (
    (
        "unknown_shared_value",
        "A component declares a shared value the optimization has no start "
        "value for, or reads a name the optimization does not hold.",
        "Pass shared={'name': value} to its Optimizer or standalone(...); an "
        "Islands root takes no shared=, so declare the name on a component "
        "inside an island.",
    ),
    (
        "undeclared_shared_value",
        "A component reads or writes a shared value it does not declare.",
        "Add the dotted name to reads or writes on the component class.",
    ),
    (
        "shared_write_outside_step",
        "A shared value is written outside the methods the run calls during a "
        "step or a standalone block.",
        "Write self.shared only in the methods the run calls, such as "
        "mutate_batch, during a step or a standalone block.",
    ),
    (
        "shared_values_not_serializable",
        "A shared start value cannot be written to a spec or preset, such as a "
        "wide floating-point array.",
        "Convert the array with astype(...) to a supported dtype.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _shared_name,
        DiagnosticCodeDescriptor(
            name=_shared_name,
            description=_shared_description,
            severity=Severity.ERROR,
            resolution=_shared_resolution,
        ),
    )

DIAGNOSTIC_CODES.register(
    "shared_access",
    DiagnosticCodeDescriptor(
        name="shared_access",
        description="A component declares reads or writes of shared values.",
        severity=Severity.INFO,
        resolution=(
            "Use diagnose() to review which component accesses each shared value."
        ),
    ),
)

DIAGNOSTIC_CODES.register(
    "reserved_column_name",
    DiagnosticCodeDescriptor(
        name="reserved_column_name",
        description=(
            "A component declares a column name the library reserves for its "
            "evaluations archive."
        ),
        severity=Severity.ERROR,
        resolution=(
            "Rename the declared column to a name the library does not use for "
            "its evaluations archive."
        ),
    ),
)

for _archive_name, _archive_severity, _archive_description, _archive_resolution in (
    (
        "reserved_archive_name",
        Severity.ERROR,
        "A component writes one of the library archives main, pareto, or evaluations.",
        "Remove the library archive from writes; components may read it.",
    ),
    (
        "missing_archive_writer",
        Severity.ERROR,
        "A component reads a method archive no component of its optimization writes.",
        "Declare the archive in writes on the component that replaces it.",
    ),
    (
        "archive_access",
        Severity.INFO,
        "A component declares reads or writes of named archives.",
        "Use diagnose() to review which component accesses each archive.",
    ),
    (
        "stale_access_write",
        Severity.ERROR,
        "A component replaced a shared value or method archive after another "
        "component changed it since the component last read it.",
        "Read the value again after the other component's write and build the "
        "replacement from the current value.",
    ),
    (
        "archive_write_outside_step",
        Severity.ERROR,
        "A method archive is written outside the component's role method while "
        "a step runs.",
        "Write self.archives only in the methods the run calls during a step.",
    ),
    (
        "unknown_archive_name",
        Severity.ERROR,
        "A component reads a method archive the optimization does not hold.",
        "Declare the archive in writes on a component of the optimization.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _archive_name,
        DiagnosticCodeDescriptor(
            name=_archive_name,
            description=_archive_description,
            severity=_archive_severity,
            resolution=_archive_resolution,
        ),
    )

for _authoring_name, _authoring_description, _authoring_resolution in (
    (
        "invalid_assumption_value",
        "A component's _assumptions mapping holds a value that is not a boolean.",
        "Declare each assumption value as True or False.",
    ),
    (
        "invalid_population_change_declaration",
        "accepts_population_change is not a boolean or on_population_change "
        "cannot be read, called, or bound to (population, removed, added).",
        "Declare accepts_population_change = False, or define "
        "on_population_change(self, population, removed, added).",
    ),
):
    DIAGNOSTIC_CODES.register(
        _authoring_name,
        DiagnosticCodeDescriptor(
            name=_authoring_name,
            description=_authoring_description,
            severity=Severity.ERROR,
            resolution=_authoring_resolution,
        ),
    )


DIAGNOSTIC_CODES.register(
    "duplicate_population_ids",
    DiagnosticCodeDescriptor(
        name="duplicate_population_ids",
        description=(
            "A role method returned a population with missing or repeated "
            "candidate IDs."
        ),
        severity=Severity.ERROR,
        resolution=(
            "Return rows with distinct assigned candidate IDs and keep repeated "
            "seats in method state."
        ),
    ),
)

for _access_name, _access_description, _access_resolution in (
    (
        "missing_access_declaration",
        "A component source uses a tracked read or write its declarations omit.",
        "Add the reported names to reads or writes on the component class.",
    ),
    (
        "undeclared_access",
        "A component read or wrote a tracked value without declaring it.",
        "Add the dotted name to reads or writes on the component class.",
    ),
    (
        "population_not_returned",
        "A tell or apply_results call did not return the next Population.",
        "Return the next Population and keep repeated seats in method state.",
    ),
    (
        "uncopyable_attribute",
        "A component attribute cannot be copied to restore its state.",
        "Keep the state in a copyable value or exclude it from the component.",
    ),
):
    DIAGNOSTIC_CODES.register(
        _access_name,
        DiagnosticCodeDescriptor(
            name=_access_name,
            description=_access_description,
            severity=(
                Severity.WARNING
                if _access_name == "missing_access_declaration"
                else Severity.ERROR
            ),
            resolution=_access_resolution,
        ),
    )

_publish_public_module("saealib", [Diagnostic, Severity])
