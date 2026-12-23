"""Bundled components: role, smallest builder, and requirements."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from saealib import (
    GA,
    PSO,
    ArchiveObjectiveSet,
    BoundReflect,
    BoundReinit,
    CategoricalVariable,
    ComparatorWorstFallback,
    ConstraintObjectiveSet,
    ContinuousVariable,
    CrossoverBLXAlpha,
    CrossoverCategorical,
    CrossoverIntegerSBX,
    CrossoverOnePoint,
    CrossoverSBX,
    CrossoverTwoPoint,
    CrossoverUniform,
    DecompositionComparator,
    DirectStrategy,
    DuplicateElimination,
    EHVIAcquisition,
    EqualityConstraint,
    EvaluateAll,
    ExpectedImprovement,
    FeasibilityClassificationSet,
    FidelityPromotion,
    GenerationBasedStrategy,
    GenomeInitializer,
    GlobalSurrogateManager,
    GradientRepair,
    IndividualBasedStrategy,
    InequalityConstraint,
    IntegerVariable,
    KNNObjectiveSet,
    LevelBasedSet,
    LHSInitializer,
    LinearRankSelection,
    LocalSurrogateManager,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    MixedFeedback,
    MutationCategorical,
    MutationGaussian,
    MutationIntegerUniform,
    MutationPolynomial,
    MutationUniform,
    NSGA2Comparator,
    NSGA3Comparator,
    PairwiseComparisonSet,
    PairwiseSurrogateManager,
    ParEGOAcquisition,
    ParetoComparator,
    PredictedFeedback,
    PreSelectionStrategy,
    PymooAlgorithm,
    PymooCrossover,
    PymooMutation,
    RandomInitializer,
    RatioEvaluation,
    RBFSurrogate,
    ReferencePointComparisonSet,
    SequentialSelection,
    SingleObjectiveComparator,
    SklearnGPRSurrogate,
    SklearnRFCClassificationSurrogate,
    SklearnRFRSurrogate,
    SMSEGOAcquisition,
    SobolInitializer,
    SteadyStateStrategy,
    TchebycheffDecomposition,
    TopKBipartitionSet,
    TopKEvaluation,
    TournamentSelection,
    TrueOnlyFeedback,
    TruncationSelection,
    WeightedSumComparator,
)
from saealib.algorithms.deap_algorithm import DeapGenerateUpdateAlgorithm
from saealib.component.roles import roles_of
from saealib.crossover.deap_crossover import DeapCrossover
from saealib.mutation.deap_mutation import DeapMutation
from saealib.problem import Problem
from saealib.surrogate.rbf_kernels import GaussianKernel

COVERED_ROLES = frozenset(
    {
        "algorithm",
        "strategy",
        "crossover",
        "mutation",
        "parent_selection",
        "survivor_selection",
        "duplicate_elimination",
        "surrogate",
        "comparison_surrogate",
        "surrogate_manager",
        "training_set",
        "acquisition",
        "evaluation_planner",
        "feedback",
        "comparator",
        "initialization",
        "repair",
    }
)


@dataclass(frozen=True)
class Needs:
    """Requirements a bundled component places on its problem."""

    n_obj: tuple[int, ...] | None = None
    constraints: str = "any"
    variable_kinds: frozenset[str] | None = frozenset(
        {"continuous", "integer", "categorical"}
    )
    provides_uncertainty: bool | None = False
    requires_uncertainty: bool = False
    optional_package: str | None = None
    representation: str = "vector"


@dataclass(frozen=True)
class CatalogEntry:
    """Role, minimal builder for a problem, and requirements of one component."""

    role: str
    build: Callable[[Problem], Any]
    needs: Needs


def _single(**kw: Any) -> Needs:
    return Needs(n_obj=(1,), **kw)


def _multi(**kw: Any) -> Needs:
    return Needs(n_obj=(2,), **kw)


def _any(**kw: Any) -> Needs:
    return Needs(**kw)


def _refs(problem: Problem, rows: int = 3) -> np.ndarray:
    if problem.n_obj == 1:
        return np.linspace(0.0, 1.0, rows).reshape(rows, 1)
    return np.tile(
        np.arange(1, problem.n_obj + 1, dtype=float) / problem.n_obj, (rows, 1)
    )


def _weights(problem: Problem) -> np.ndarray:
    return np.ones(problem.n_obj, dtype=float) / problem.n_obj


def _deap_strategy(dim: int) -> Any:
    from deap import cma

    return cma.Strategy(np.zeros(dim, dtype=float), 0.5)


def _pymoo_engine(problem: Problem) -> Any:
    try:
        import pymoo  # noqa: F401
    except ImportError as exc:
        raise ImportError("pymoo is required; install 'saealib[pymoo]'") from exc
    if problem.n_obj == 1:
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

        return PymooGA(pop_size=3)
    from pymoo.algorithms.moo.nsga2 import NSGA2

    return NSGA2(pop_size=3)


def _deap_cx() -> Any:
    from deap import tools

    return tools.cxOnePoint


def _deap_mut() -> Any:
    from deap import tools

    return functools.partial(tools.mutGaussian, mu=0.0, sigma=0.1, indpb=0.5)


def _pymoo_cx() -> Any:
    from pymoo.operators.crossover.sbx import SBX

    return SBX()


def _pymoo_mut() -> Any:
    from pymoo.operators.mutation.pm import PM

    return PM()


def _ga() -> GA:
    return GA(
        CrossoverBLXAlpha(0.7, 0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )


def _ga_discrete() -> GA:
    return GA(
        CrossoverBLXAlpha(0.7, 0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
        integer_crossover=CrossoverIntegerSBX(0.7, 15.0),
        integer_mutation=MutationIntegerUniform(0.3),
        categorical_crossover=CrossoverCategorical(0.7),
        categorical_mutation=MutationCategorical(0.3),
    )


def _sk(cls: Any, **kw: Any) -> Callable[[Problem], Any]:
    return lambda p: cls(**kw)


def _pairwise(_problem: Problem) -> PairwiseSurrogateManager:
    return PairwiseSurrogateManager(
        SklearnRFCClassificationSurrogate(n_estimators=4), n_ref=2
    )


def _entry(role: str, needs: Needs, builder: Callable[[Problem], Any]) -> CatalogEntry:
    return CatalogEntry(role, builder, needs)


def _plain(cls: type, *args: Any, **kwargs: Any) -> Callable[[Problem], Any]:
    return lambda p, c=cls, a=args, k=kwargs: c(*a, **k)


_S = _single()
_S0 = _single(constraints="none")
_SU = _single(provides_uncertainty=False)
_S_UNC = _single(requires_uncertainty=True)
_S_CON = _single(constraints="required", requires_uncertainty=True)
_M = _multi()
_M_UNC = _multi(requires_uncertainty=True)
_A = _any()
_A_U = _any(provides_uncertainty=True)
_A_NU = _any(provides_uncertainty=False)
_A_UNC = _any(requires_uncertainty=True)
_VEC1 = _single(provides_uncertainty=False)


def _build_entries() -> dict[type, CatalogEntry]:
    _ints = frozenset({"integer"})
    _cats = frozenset({"categorical"})
    rows = [
        (GA, "algorithm", _A, lambda p: _ga()),
        (PSO, "algorithm", _any(variable_kinds=frozenset({"continuous"})), _plain(PSO)),
        (
            PymooAlgorithm,
            "algorithm",
            _A,
            lambda p: PymooAlgorithm(_pymoo_engine(p), allow_partial_tell=True),
        ),
        (
            DeapGenerateUpdateAlgorithm,
            "algorithm",
            _single(constraints="none", optional_package="deap"),
            lambda p: DeapGenerateUpdateAlgorithm(_deap_strategy(p.dim)),
        ),
        (DirectStrategy, "strategy", _A_NU, _plain(DirectStrategy)),
        (SteadyStateStrategy, "strategy", _A_NU, _plain(SteadyStateStrategy)),
        (GenerationBasedStrategy, "strategy", _SU, _plain(GenerationBasedStrategy, 2)),
        (
            IndividualBasedStrategy,
            "strategy",
            _A_U,
            _plain(IndividualBasedStrategy, 0.5),
        ),
        (PreSelectionStrategy, "strategy", _A_U, _plain(PreSelectionStrategy, 6, 2)),
        (CrossoverBLXAlpha, "crossover", _A, _plain(CrossoverBLXAlpha, 0.7, 0.4)),
        (CrossoverSBX, "crossover", _A, _plain(CrossoverSBX, 0.7, 15.0)),
        (CrossoverUniform, "crossover", _A, _plain(CrossoverUniform, 0.7)),
        (CrossoverOnePoint, "crossover", _A, _plain(CrossoverOnePoint, 0.7)),
        (CrossoverTwoPoint, "crossover", _A, _plain(CrossoverTwoPoint, 0.7)),
        (
            CrossoverIntegerSBX,
            "crossover",
            _any(variable_kinds=_ints),
            _plain(CrossoverIntegerSBX, 0.7, 15.0),
        ),
        (
            CrossoverCategorical,
            "crossover",
            _any(variable_kinds=_cats),
            _plain(CrossoverCategorical, 0.7),
        ),
        (
            DeapCrossover,
            "crossover",
            _any(optional_package="deap"),
            lambda p: DeapCrossover(_deap_cx()),
        ),
        (
            PymooCrossover,
            "crossover",
            _any(optional_package="pymoo"),
            lambda p: PymooCrossover(_pymoo_cx()),
        ),
        (MutationUniform, "mutation", _A, _plain(MutationUniform, prob_var=0.3)),
        (MutationPolynomial, "mutation", _A, _plain(MutationPolynomial, eta=20.0)),
        (MutationGaussian, "mutation", _A, _plain(MutationGaussian, sigma=0.2)),
        (
            MutationIntegerUniform,
            "mutation",
            _any(variable_kinds=_ints),
            _plain(MutationIntegerUniform, 0.3),
        ),
        (
            MutationCategorical,
            "mutation",
            _any(variable_kinds=_cats),
            _plain(MutationCategorical, 0.3),
        ),
        (
            DeapMutation,
            "mutation",
            _any(optional_package="deap"),
            lambda p: DeapMutation(_deap_mut()),
        ),
        (
            PymooMutation,
            "mutation",
            _any(optional_package="pymoo"),
            lambda p: PymooMutation(_pymoo_mut()),
        ),
        (SequentialSelection, "parent_selection", _A, _plain(SequentialSelection)),
        (TournamentSelection, "parent_selection", _A, _plain(TournamentSelection, 2)),
        (LinearRankSelection, "parent_selection", _A, _plain(LinearRankSelection)),
        (TruncationSelection, "survivor_selection", _A, _plain(TruncationSelection)),
        (
            DuplicateElimination,
            "duplicate_elimination",
            _any(variable_kinds=frozenset({"continuous"})),
            _plain(DuplicateElimination),
        ),
        (
            RBFSurrogate,
            "surrogate",
            _SU,
            lambda p: RBFSurrogate(kernel=GaussianKernel()),
        ),
        (
            SklearnGPRSurrogate,
            "surrogate",
            _A_U,
            _sk(SklearnGPRSurrogate, normalize_y=True),
        ),
        (
            SklearnRFRSurrogate,
            "surrogate",
            _any(optional_package="sklearn"),
            _sk(SklearnRFRSurrogate, n_estimators=4),
        ),
        (
            SklearnRFCClassificationSurrogate,
            "comparison_surrogate",
            _any(optional_package="sklearn"),
            _sk(SklearnRFCClassificationSurrogate, n_estimators=4),
        ),
        (
            GlobalSurrogateManager,
            "surrogate_manager",
            _A,
            lambda p: GlobalSurrogateManager(RBFSurrogate(kernel=GaussianKernel())),
        ),
        (
            LocalSurrogateManager,
            "surrogate_manager",
            _A,
            lambda p: LocalSurrogateManager(
                RBFSurrogate(kernel=GaussianKernel()), KNNObjectiveSet(12)
            ),
        ),
        (
            PairwiseSurrogateManager,
            "surrogate_manager",
            _single(optional_package="sklearn"),
            _pairwise,
        ),
        (ArchiveObjectiveSet, "training_set", _A, _plain(ArchiveObjectiveSet)),
        (KNNObjectiveSet, "training_set", _A, _plain(KNNObjectiveSet, 12)),
        (
            ConstraintObjectiveSet,
            "training_set",
            _single(constraints="required"),
            _plain(ConstraintObjectiveSet),
        ),
        (
            FeasibilityClassificationSet,
            "training_set",
            _S,
            _plain(FeasibilityClassificationSet),
        ),
        (
            TopKBipartitionSet,
            "training_set",
            _S,
            _plain(TopKBipartitionSet, top_ratio=0.5),
        ),
        (
            LevelBasedSet,
            "training_set",
            _S,
            _plain(LevelBasedSet, source="archive", n_levels=3),
        ),
        (
            PairwiseComparisonSet,
            "training_set",
            _A,
            _plain(PairwiseComparisonSet, n_pairs=3),
        ),
        (
            ReferencePointComparisonSet,
            "training_set",
            _S,
            _plain(ReferencePointComparisonSet),
        ),
        (MeanPrediction, "acquisition", _A, _plain(MeanPrediction)),
        (ExpectedImprovement, "acquisition", _S_UNC, _plain(ExpectedImprovement)),
        (LowerConfidenceBound, "acquisition", _A_UNC, _plain(LowerConfidenceBound)),
        (MaxUncertainty, "acquisition", _A_UNC, _plain(MaxUncertainty)),
        (EHVIAcquisition, "acquisition", _M_UNC, _plain(EHVIAcquisition)),
        (SMSEGOAcquisition, "acquisition", _M_UNC, _plain(SMSEGOAcquisition)),
        (ParEGOAcquisition, "acquisition", _M_UNC, _plain(ParEGOAcquisition)),
        (EvaluateAll, "evaluation_planner", _A, _plain(EvaluateAll)),
        (
            FidelityPromotion,
            "evaluation_planner",
            _A,
            _plain(FidelityPromotion, 0, 1, promotion_count=1),
        ),
        (RatioEvaluation, "evaluation_planner", _A, _plain(RatioEvaluation, 0.5)),
        (TopKEvaluation, "evaluation_planner", _A, _plain(TopKEvaluation, 2)),
        (TrueOnlyFeedback, "feedback", _A, _plain(TrueOnlyFeedback)),
        (PredictedFeedback, "feedback", _A, _plain(PredictedFeedback)),
        (MixedFeedback, "feedback", _A, _plain(MixedFeedback)),
        (ComparatorWorstFallback, "feedback", _A, _plain(ComparatorWorstFallback)),
        (
            SingleObjectiveComparator,
            "comparator",
            _S,
            _plain(SingleObjectiveComparator),
        ),
        (
            WeightedSumComparator,
            "comparator",
            _A,
            lambda p: WeightedSumComparator(direction=p.direction),
        ),
        (
            ParetoComparator,
            "comparator",
            _M,
            lambda p: ParetoComparator(direction=p.direction),
        ),
        (
            NSGA2Comparator,
            "comparator",
            _M,
            lambda p: NSGA2Comparator(direction=p.direction),
        ),
        (
            NSGA3Comparator,
            "comparator",
            _M,
            lambda p: NSGA3Comparator(_refs(p), direction=p.direction),
        ),
        (
            DecompositionComparator,
            "comparator",
            _M,
            lambda p: DecompositionComparator(
                TchebycheffDecomposition(), _weights(p), direction=p.direction
            ),
        ),
        (RandomInitializer, "initialization", _A, _plain(RandomInitializer, 3, 3)),
        (LHSInitializer, "initialization", _A, _plain(LHSInitializer, 3, 3)),
        (SobolInitializer, "initialization", _A, _plain(SobolInitializer, 3, 3)),
        (
            GenomeInitializer,
            "initialization",
            Needs(representation="any"),
            _plain(GenomeInitializer, 3, 3),
        ),
        (BoundReflect, "repair", _A, _plain(BoundReflect)),
        (BoundReinit, "repair", _A, _plain(BoundReinit)),
        (GradientRepair, "repair", _A, _plain(GradientRepair)),
    ]
    return {cls: _entry(role, needs, builder) for cls, role, needs, builder in rows}


BUILTIN_CATALOG: dict[type, CatalogEntry] = _build_entries()
_BASE_NAMES = frozenset(
    {
        "Algorithm",
        "OptimizationStrategy",
        "Crossover",
        "Mutation",
        "ParentSelection",
        "SurvivorSelection",
        "Surrogate",
        "SurrogateManager",
        "TrainingSet",
        "AcquisitionFunction",
        "ComparisonSurrogate",
        "EvaluationPlanner",
        "FeedbackBuilder",
        "Comparator",
        "Initializer",
    }
)


def _excluded_components() -> dict[type, str]:
    result: dict[type, str] = {}
    for cls in _iter_public_classes():
        if cls in BUILTIN_CATALOG or inspect.isabstract(cls):
            continue
        if not {role.name for role in roles_of(cls)} & COVERED_ROLES:
            continue
        result[cls] = (
            "abstract role base; subclasses are catalogued"
            if cls.__name__ in _BASE_NAMES
            else "no combination or relation case selects this component"
        )
    return result


def _iter_public_classes() -> Iterable[type]:
    import importlib

    import saealib

    names: set[type] = set()
    for name in (
        "algorithms",
        "crossover",
        "mutation",
        "selection",
        "strategies",
        "surrogate",
        "acquisition",
        "planning",
        "feedback",
        "comparators",
        "initializers",
        "repair",
    ):
        module = importlib.import_module(f"saealib.{name}")
        for item in getattr(module, "__all__", ()):
            value = getattr(module, item, None)
            if isinstance(value, type):
                names.add(value)
    for name in getattr(saealib, "__all__", ()):
        value = getattr(saealib, name, None)
        if isinstance(value, type) and value.__module__.startswith("saealib"):
            names.add(value)
    return names


EXCLUDED_COMPONENTS: dict[type, str] = _excluded_components()


def public_uncovered_components() -> list[type]:
    """Return public cases of covered roles absent from catalog and exclusions."""
    return sorted(
        (
            cls
            for cls in _iter_public_classes()
            if not inspect.isabstract(cls)
            and {role.name for role in roles_of(cls)} & COVERED_ROLES
            and cls not in BUILTIN_CATALOG
            and cls not in EXCLUDED_COMPONENTS
        ),
        key=lambda item: f"{item.__module__}.{item.__qualname__}",
    )


def build_bundled(cls: type, problem: Problem) -> Any:
    """Build the catalogue's minimal instance of ``cls`` for ``problem``."""
    return BUILTIN_CATALOG[cls].build(problem)


# ---------------------------------------------------------------------------
# Problems, factors, and case builders
# ---------------------------------------------------------------------------


from saealib.evaluators import (  # noqa: E402
    AsyncEvaluator,
    JoblibEvaluator,
    SerialEvaluator,
)
from saealib.initializers import Initializer as _Initializer  # noqa: E402


@dataclass(frozen=True)
class ProblemProfile:
    n_obj: int
    direction: tuple[float, ...]
    dim: int
    variables: tuple[Any, ...] | None = None
    constraints: str = "none"
    offset: float = 0.0


_PROBLEM_PROFILES: dict[str, ProblemProfile] = {
    "single_min_2d": ProblemProfile(1, (-1.0,), 2, offset=0.1),
    "single_max_2d": ProblemProfile(1, (1.0,), 2, offset=-0.2),
    "single_min_constrained": ProblemProfile(
        1, (-1.0,), 2, constraints="inequality", offset=0.2
    ),
    "single_min_integer": ProblemProfile(
        1,
        (-1.0,),
        3,
        variables=(
            ContinuousVariable(-2.0, 2.0),
            ContinuousVariable(-2.0, 2.0),
            IntegerVariable(-2, 2),
        ),
        offset=0.15,
    ),
    "single_max_categorical": ProblemProfile(
        1,
        (1.0,),
        3,
        variables=(
            ContinuousVariable(-2.0, 2.0),
            ContinuousVariable(-2.0, 2.0),
            CategoricalVariable(["a", "b", "c"]),
        ),
        offset=-0.15,
    ),
    "multi_min_2d": ProblemProfile(2, (-1.0, -1.0), 2, offset=0.2),
    "multi_max_2d": ProblemProfile(2, (1.0, 1.0), 2, offset=-0.3),
    "multi_mixed_3d": ProblemProfile(2, (-1.0, 1.0), 3, offset=0.1),
    "multi_mixed_constrained": ProblemProfile(
        2, (-1.0, 1.0), 3, constraints="inequality_equality", offset=-0.1
    ),
}
PROBLEM_PROFILES = tuple(_PROBLEM_PROFILES)
ALGORITHM_NAMES = (
    "ga_blx_uniform",
    "ga_sbx_poly",
    "ga_uniform_gaussian",
    "ga_onepoint_uniform",
    "ga_twopoint_poly",
    "ga_discrete",
    "ga_deap_ops",
    "ga_pymoo_ops",
    "pso",
    "pymoo_engine",
    "deap_strategy",
)
STRATEGY_NAMES = ("direct", "steady", "ib", "gb", "ps")
SURROGATE_NAMES = ("none", "global_rbf", "local_rbf", "gpr", "rfr", "pairwise")
ACQUISITION_NAMES = ("mean", "ei", "lcb", "maxunc", "ehvi", "smsego", "parego")
TRAINING_SET_NAMES = ("default", "archive", "knn", "constraint")
PLANNER_NAMES = ("all", "ratio", "topk", "promotion")
FEEDBACK_NAMES = ("true", "predicted", "mixed", "fallback")
COMPARATOR_NAMES = ("single", "weighted", "pareto", "nsga2", "nsga3", "decomposition")
INITIALIZER_NAMES = ("random", "lhs", "sobol", "genome")
EVALUATION_PATH_NAMES = ("row", "batch", "joblib", "async")
CONTEXT_NAMES = ("root", "islands", "solve", "branch")
CHANGE_NAMES = ("none", "set_parameter", "replace_algorithm", "replace_deap")


@dataclass(frozen=True)
class CaseConfig:
    problem: str
    algorithm: str
    strategy: str
    surrogate: str
    acquisition: str
    training_set: str
    planner: str
    feedback: str
    comparator: str
    initializer: str
    evaluation_path: str
    context: str
    change: str
    seed: int = 3
    guard_initial_design: bool = True
    initializer_mode: str = "auto"
    oracle: str | None = None
    fidelity_evaluator: bool = False
    stored_rows: str | None = None
    failing_rows: str | None = None
    process_joblib: bool = False
    pairwise_equal_labels: bool = False
    classification_labels: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


FACTOR_FIELDS = (
    "problem",
    "algorithm",
    "strategy",
    "surrogate",
    "acquisition",
    "training_set",
    "planner",
    "feedback",
    "comparator",
    "initializer",
    "evaluation_path",
    "context",
    "change",
)
FACTOR_VALUES: dict[str, tuple[str, ...]] = {
    "problem": PROBLEM_PROFILES,
    "algorithm": ALGORITHM_NAMES,
    "strategy": STRATEGY_NAMES,
    "surrogate": SURROGATE_NAMES,
    "acquisition": ACQUISITION_NAMES,
    "training_set": TRAINING_SET_NAMES,
    "planner": PLANNER_NAMES,
    "feedback": FEEDBACK_NAMES,
    "comparator": COMPARATOR_NAMES,
    "initializer": INITIALIZER_NAMES,
    "evaluation_path": EVALUATION_PATH_NAMES,
    "context": CONTEXT_NAMES,
    "change": CHANGE_NAMES,
}


def _objective(profile: ProblemProfile) -> Callable[[Any], Any]:
    targets = np.asarray(
        ((0.35 + profile.offset, -0.45, 0.25), (-0.35 - profile.offset, 0.45, -0.25)),
        dtype=float,
    )
    targets = targets[:, : profile.dim]

    def func(x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        scalar = arr.ndim == 1
        rows = arr[None, :] if scalar else arr
        if profile.n_obj == 1:
            values = np.sum((rows - targets[0]) ** 2, axis=1) + 0.1 * rows[:, 0]
            return float(values[0]) if scalar else values.reshape(-1, 1)
        f1 = np.sum((rows - targets[0]) ** 2, axis=1) + 0.1 * rows[:, 0]
        f2 = np.sum((rows - targets[1]) ** 2, axis=1) - 0.1 * rows[:, 0]
        values = np.column_stack([f1, f2])
        return values[0] if scalar else values

    return func


def _linear(axis: int, offset: float) -> Callable[[Any], Any]:
    def func(x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        scalar = arr.ndim == 1
        rows = arr[None, :] if scalar else arr
        values = rows[:, axis] + offset
        return float(values[0]) if scalar else values

    return func


def build_problem(name: str) -> tuple[Problem, ProblemProfile]:
    profile = _PROBLEM_PROFILES[name]
    constraints: list[Any] = []
    if profile.constraints in {"inequality", "inequality_equality"}:
        constraints.append(InequalityConstraint(_linear(0, -0.45), threshold=0.0))
    if profile.constraints == "inequality_equality":
        constraints.append(EqualityConstraint(_linear(1, -0.05), tolerance=0.45))
    kwargs: dict[str, Any] = {}
    if profile.variables is not None:
        kwargs["variables"] = list(profile.variables)
    else:
        kwargs.update(lb=[-2.0] * profile.dim, ub=[2.0] * profile.dim)
    return Problem(
        _objective(profile),
        dim=profile.dim,
        n_obj=profile.n_obj,
        direction=np.asarray(profile.direction, dtype=float),
        constraints=constraints or None,
        **kwargs,
    ), profile


class BatchProblem(Problem):
    def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.atleast_2d(np.asarray(x, dtype=float))
        raw_f = np.asarray(self.func(arr), dtype=float)
        if raw_f.ndim == 1:
            raw_f = raw_f.reshape(len(arr), self.n_obj)
        raw_g = np.zeros((len(arr), len(self.constraints)), dtype=float)
        for col, constraint in enumerate(self.constraints):
            raw_g[:, col] = np.asarray(constraint.func(arr), dtype=float).reshape(
                len(arr)
            )
        return raw_f, raw_g


def make_problem(name: str, path: str) -> tuple[Problem, ProblemProfile]:
    problem, profile = build_problem(name)
    if path == "batch":
        problem = BatchProblem(
            problem.func,
            dim=problem.dim,
            n_obj=problem.n_obj,
            direction=problem.direction,
            constraints=problem.constraints,
            variables=problem.variables or None,
            lb=None if problem.variables else problem.lb,
            ub=None if problem.variables else problem.ub,
        )
    return problem, profile


def build_algorithm(name: str, problem: Problem) -> Any:
    if name == "deap_strategy":
        return DeapGenerateUpdateAlgorithm(
            _deap_strategy(problem.dim), allow_partial_tell=True
        )
    if name == "pymoo_engine":
        return PymooAlgorithm(_pymoo_engine(problem), allow_partial_tell=True)
    if name == "pso":
        return PSO()
    if name == "ga_discrete":
        return _ga_discrete()
    if name in {"ga_deap_ops", "ga_pymoo_ops"}:
        return GA(
            DeapCrossover(_deap_cx())
            if name == "ga_deap_ops"
            else PymooCrossover(_pymoo_cx()),
            DeapMutation(_deap_mut())
            if name == "ga_deap_ops"
            else PymooMutation(_pymoo_mut()),
            SequentialSelection(),
            TruncationSelection(),
        )
    cross, mut, parent, survivor = {
        "ga_blx_uniform": (
            CrossoverBLXAlpha(0.7, 0.4),
            MutationUniform(prob_var=0.3),
            SequentialSelection(),
            TruncationSelection(),
        ),
        "ga_sbx_poly": (
            CrossoverSBX(0.7, 15.0),
            MutationPolynomial(eta=20.0, prob_var=0.3),
            TournamentSelection(2),
            TruncationSelection(),
        ),
        "ga_uniform_gaussian": (
            CrossoverUniform(0.7),
            MutationGaussian(sigma=0.2, prob_var=0.3),
            LinearRankSelection(),
            TruncationSelection(),
        ),
        "ga_onepoint_uniform": (
            CrossoverOnePoint(0.7),
            MutationUniform(prob_var=0.3),
            SequentialSelection(),
            TruncationSelection(),
        ),
        "ga_twopoint_poly": (
            CrossoverTwoPoint(0.7),
            MutationPolynomial(eta=20.0, prob_var=0.3),
            TournamentSelection(2),
            TruncationSelection(),
        ),
    }[name]
    dedup = DuplicateElimination() if name == "ga_uniform_gaussian" else None
    return GA(cross, mut, parent, survivor, duplicate_elimination=dedup)


def build_surrogate_manager(name: str, training_set: str) -> Any:
    ts = {
        "default": None,
        "archive": lambda: ArchiveObjectiveSet(),
        "knn": lambda: KNNObjectiveSet(3),
        "constraint": lambda: ConstraintObjectiveSet(),
    }[training_set]
    selected = ts() if ts is not None else None
    if name == "global_rbf":
        return GlobalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()), selected)
    if name == "local_rbf":
        return LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()), selected)
    if name == "gpr":
        return GlobalSurrogateManager(SklearnGPRSurrogate(normalize_y=True), selected)
    if name == "rfr":
        return GlobalSurrogateManager(SklearnRFRSurrogate(n_estimators=4), selected)
    if name == "pairwise":
        return PairwiseSurrogateManager(
            SklearnRFCClassificationSurrogate(n_estimators=4), selected
        )
    raise KeyError(name)


def build_acquisition(name: str) -> Any:
    return {
        "mean": MeanPrediction,
        "ei": ExpectedImprovement,
        "lcb": LowerConfidenceBound,
        "maxunc": MaxUncertainty,
        "ehvi": EHVIAcquisition,
        "smsego": SMSEGOAcquisition,
        "parego": ParEGOAcquisition,
    }[name]()


def build_planner(name: str) -> Any:
    return {
        "all": EvaluateAll,
        "ratio": lambda: RatioEvaluation(0.5),
        "topk": lambda: TopKEvaluation(2),
        "promotion": lambda: FidelityPromotion(0, 1, promotion_count=1),
    }[name]()


def build_feedback(name: str) -> Any:
    return {
        "true": TrueOnlyFeedback,
        "predicted": PredictedFeedback,
        "mixed": MixedFeedback,
        "fallback": ComparatorWorstFallback,
    }[name]()


def build_comparator(name: str, problem: Problem) -> Any:
    if name == "single":
        return SingleObjectiveComparator(direction=float(problem.direction[0]))
    if name == "weighted":
        return WeightedSumComparator(direction=problem.direction)
    if name == "pareto":
        return ParetoComparator(direction=problem.direction)
    if name == "nsga2":
        return NSGA2Comparator(direction=problem.direction)
    if name == "nsga3":
        return NSGA3Comparator(_refs(problem), direction=problem.direction)
    return DecompositionComparator(
        TchebycheffDecomposition(), _weights(problem), direction=problem.direction
    )


def build_initializer(name: str) -> Any:
    cls = {
        "random": RandomInitializer,
        "lhs": LHSInitializer,
        "sobol": SobolInitializer,
        "genome": GenomeInitializer,
    }[name]
    return cls(3, 3)


class GuardedInitializer(_Initializer):
    """Repair the rows of a bundled initializer before evaluation."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.n_init_archive = inner.n_init_archive
        self.n_init_population = inner.n_init_population

    def initial_candidates(
        self, population: Any, archive: Any, *, progress: Any, limit: int | None
    ) -> Any:
        candidates = self.inner.initial_candidates(
            population, archive, progress=progress, limit=limit
        )
        if len(candidates):
            x = np.asarray(candidates.get_array("x"), dtype=float)
            candidates.update_rows(
                np.arange(len(candidates), dtype=np.intp),
                {"x": np.asarray(self.problem.repair(x), dtype=float)},
            )
        return candidates


def build_strategy(
    config: CaseConfig, _problem: Problem, algorithm: Any
) -> tuple[Any, Any, Any, Any]:
    planner, feedback = build_planner(config.planner), build_feedback(config.feedback)
    manager = acquisition = None
    if config.surrogate != "none":
        manager = build_surrogate_manager(config.surrogate, config.training_set)
        acquisition = build_acquisition(config.acquisition)
    kwargs = {
        "algorithm": algorithm,
        "evaluation_planner": planner,
        "feedback_builder": feedback,
    }
    if config.strategy in {"ib", "gb", "ps"}:
        kwargs.update(surrogate_manager=manager, acquisition=acquisition)
    if config.strategy == "direct":
        strategy = DirectStrategy(**kwargs)
    elif config.strategy == "steady":
        strategy = SteadyStateStrategy(**kwargs)
    elif config.strategy == "ib":
        strategy = IndividualBasedStrategy(0.4, **kwargs)
    elif config.strategy == "gb":
        strategy = GenerationBasedStrategy(1, **kwargs)
    else:
        strategy = PreSelectionStrategy(6, 2, **kwargs)
    return strategy, planner, feedback, acquisition


def build_evaluator(config: CaseConfig) -> Any:
    path = config.evaluation_path
    if path == "row":
        return None
    if path == "batch":
        return SerialEvaluator()
    if path == "joblib":
        return JoblibEvaluator(n_jobs=1, backend="threading")
    return AsyncEvaluator(SerialEvaluator(), max_workers=1)


def build_change_command(config: CaseConfig, problem: Problem) -> Any:
    from saealib.execution.commit import ReplaceComponent, SetParameter

    if config.change == "set_parameter":
        targets = {
            "ib": ("strategy", "evaluation_ratio", 0.6),
            "gb": ("strategy", "gen_ctrl", 2),
            "ps": ("strategy", "n_select", 3),
        }
        position, name, value = targets.get(
            config.strategy, ("termination", "value", 4)
        )
        return SetParameter(position, name, value)
    if config.change == "replace_algorithm":
        replacement = build_algorithm(
            "ga_sbx_poly" if config.algorithm != "ga_sbx_poly" else "ga_blx_uniform",
            problem,
        )
        return ReplaceComponent("strategy.algorithm", replacement)
    return ReplaceComponent(
        "strategy.algorithm", DeapGenerateUpdateAlgorithm(_deap_strategy(problem.dim))
    )
