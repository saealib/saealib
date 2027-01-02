"""Types and helpers shared by framework extensions and runtime internals.

Most application code does not import these names directly. They are kept in
one public module so that component kind modules and the root surface stay
focused on the names users assemble and write.
"""

from __future__ import annotations

from saealib._identity import CandidateIds, IDAllocator
from saealib.component.boundary import RoleCallEvent
from saealib.component.config import (
    ComponentReference,
    Configuration,
    ConfigurationEntry,
    UnrecordedValue,
    UnverifiedValue,
    build_from_spec,
    capture_configuration,
)
from saealib.component.parameters import diagnostic_for, settable_parameters
from saealib.component.position import (
    Attribute,
    Index,
    Key,
    Position,
    PositionSegment,
)
from saealib.component.tree import ComponentTree, build_tree
from saealib.execution.commit import (
    position_problems,
    refuses_injected_rows,
    same_evaluated_problem,
)
from saealib.execution.observation import OptimizationState
from saealib.population._archive import ArchiveMixin, ParetoMixin
from saealib.problem._view import ProblemView
from saealib.space._services import (
    BoundsService,
    CloneService,
    ComparisonService,
    DenseNumericView,
    DistanceService,
    EquivalenceService,
    FingerprintService,
    GenomeCodec,
    SamplingService,
    ValidationService,
)
from saealib.space._space import (
    DerivedSamplingService,
    DerivedValidationService,
    ServiceRegistry,
    ValidationResult,
)

__all__ = [
    "ArchiveMixin",
    "Attribute",
    "BoundsService",
    "CandidateIds",
    "CloneService",
    "ComparisonService",
    "ComponentReference",
    "ComponentTree",
    "Configuration",
    "ConfigurationEntry",
    "DenseNumericView",
    "DerivedSamplingService",
    "DerivedValidationService",
    "DistanceService",
    "EquivalenceService",
    "FingerprintService",
    "GenomeCodec",
    "IDAllocator",
    "Index",
    "Key",
    "OptimizationState",
    "ParetoMixin",
    "Position",
    "PositionSegment",
    "ProblemView",
    "RoleCallEvent",
    "SamplingService",
    "ServiceRegistry",
    "UnrecordedValue",
    "UnverifiedValue",
    "ValidationResult",
    "ValidationService",
    "build_from_spec",
    "build_tree",
    "capture_configuration",
    "diagnostic_for",
    "position_problems",
    "refuses_injected_rows",
    "same_evaluated_problem",
    "settable_parameters",
]
