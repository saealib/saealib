"""Bundled components: role, smallest builder, and requirements."""

from __future__ import annotations

import functools
import inspect
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from saealib import (
    GA,
    PSO,
    ArchiveObjectiveSet,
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
    FidelityPromotion,
    GenerationBasedStrategy,
    GenomeInitializer,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    InequalityConstraint,
    IntegerVariable,
    KNNObjectiveSet,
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
    SequentialSelection,
    SingleObjectiveComparator,
    SklearnGPRSurrogate,
    SklearnRFCClassificationSurrogate,
    SklearnRFRSurrogate,
    SMSEGOAcquisition,
    SobolInitializer,
    SteadyStateStrategy,
    TchebycheffDecomposition,
    TopKEvaluation,
    TournamentSelection,
    TrueOnlyFeedback,
    TruncationSelection,
    WeightedSumComparator,
    WinRateAcquisition,
)
from saealib.algorithms.deap_algorithm import DeapGenerateUpdateAlgorithm
from saealib.component.roles import roles_of
from saealib.crossover.deap_crossover import DeapCrossover
from saealib.mutation.deap_mutation import DeapMutation
from saealib.problem import Problem
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.surrogate.training_set import TrainingSet

CATALOG_BY_ROLE: dict[str, tuple[str, ...]] = {
    "acquisition": (
        "EHVIAcquisition",
        "ExpectedImprovement",
        "LowerConfidenceBound",
        "MaxUncertainty",
        "MeanPrediction",
        "ParEGOAcquisition",
        "SMSEGOAcquisition",
        "WinRateAcquisition",
    ),
    "algorithm": ("DeapGenerateUpdateAlgorithm", "GA", "PSO", "PymooAlgorithm"),
    "comparator": (
        "DecompositionComparator",
        "NSGA2Comparator",
        "NSGA3Comparator",
        "ParetoComparator",
        "SingleObjectiveComparator",
        "WeightedSumComparator",
    ),
    "comparison_surrogate": ("SklearnRFCClassificationSurrogate",),
    "crossover": (
        "CrossoverBLXAlpha",
        "CrossoverCategorical",
        "CrossoverIntegerSBX",
        "CrossoverOnePoint",
        "CrossoverSBX",
        "CrossoverTwoPoint",
        "CrossoverUniform",
        "DeapCrossover",
        "PymooCrossover",
    ),
    "duplicate_elimination": ("DuplicateElimination",),
    "evaluation_planner": (
        "EvaluateAll",
        "FidelityPromotion",
        "RatioEvaluation",
        "TopKEvaluation",
    ),
    "feedback": (
        "ComparatorWorstFallback",
        "MixedFeedback",
        "PredictedFeedback",
        "TrueOnlyFeedback",
    ),
    "initialization": (
        "GenomeInitializer",
        "LHSInitializer",
        "RandomInitializer",
        "SobolInitializer",
    ),
    "mutation": (
        "DeapMutation",
        "MutationCategorical",
        "MutationGaussian",
        "MutationIntegerUniform",
        "MutationPolynomial",
        "MutationUniform",
        "PymooMutation",
    ),
    "parent_selection": (
        "LinearRankSelection",
        "SequentialSelection",
        "TournamentSelection",
    ),
    "repair": ("BoundReflect", "BoundReinit", "GradientRepair"),
    "strategy": (
        "DirectStrategy",
        "GenerationBasedStrategy",
        "IndividualBasedStrategy",
        "PreSelectionStrategy",
        "SteadyStateStrategy",
    ),
    "surrogate": ("RBFSurrogate", "SklearnGPRSurrogate", "SklearnRFRSurrogate"),
    "surrogate_manager": (
        "GlobalSurrogateManager",
        "LocalSurrogateManager",
        "PairwiseSurrogateManager",
    ),
    "survivor_selection": ("TruncationSelection",),
    "training_set": (
        "ArchiveObjectiveSet",
        "ConstraintObjectiveSet",
        "FeasibilityClassificationSet",
        "KNNObjectiveSet",
        "LevelBasedSet",
        "PairwiseComparisonSet",
        "ReferencePointComparisonSet",
        "TopKBipartitionSet",
    ),
}

EXCLUDED_COMPONENTS: dict[str, str] = {
    "Algorithm": "abstract role base",
    "BatchExpectedImprovement": "batch-only EI is not a factor value",
    "CORSDistance": "CORS acquisition is not a factor value",
    "CompositeAcquisition": "composite acquisitions need named channels",
    "CompositeSurrogateManager": "composite managers need named channels",
    "EpsilonDominanceComparator": "not among the six factor comparators",
    "EvaluationPlanner": "abstract role base",
    "FidelityEvaluation": "fidelity evaluation is not a factor planner",
    "GenomeGA": "genome algorithm is outside dense factor problems",
    "HypervolumeComparator": "not among the six factor comparators",
    "Initializer": "abstract role base",
    "InverseDensityAcquisition": "archive-density acquisition not in factors",
    "KNNConstraintObjectiveSet": "constraint factor uses ConstraintObjectiveSet",
    "MaximinDistanceAcquisition": "maximin acquisition is not a factor value",
    "NoFeedback": "no-prediction feedback is not a factor value",
    "NoveltyAcquisition": "novelty acquisition is not a factor value",
    "OptimizationStrategy": "abstract role base",
    "OrderCrossover": "sequence-order crossover is not a vector operator",
    "PerObjectiveSurrogate": "per-objective wrapper is not a factor value",
    "PostCrossover": "post-crossover wrapper is not a factor value",
    "PostFitComparisonSurrogate": "post-fit wrapper is not a factor value",
    "PostFitSurrogate": "post-fit wrapper is not a factor value",
    "PostMutation": "post-mutation wrapper is not a factor value",
    "ProbabilityOfFeasibility": "feasibility acquisition is not a factor value",
    "ProductOfFeasibility": "feasibility acquisition is not a factor value",
    "RNSGA2Comparator": "not among the six factor comparators",
    "RepeatedEvaluation": "repeated plan is not a factor planner",
    "SPEA2Comparator": "not among the six factor comparators",
    "SequenceMutation": "sequence mutation is not a vector operator",
    "SklearnClassificationSurrogate": "factor uses SklearnRFCClassificationSurrogate",
    "SklearnLGBMSurrogate": "LightGBM surrogate is not a factor value",
    "SklearnNNSurrogate": "neural-network surrogate is not a factor value",
    "SklearnSVCClassificationSurrogate": "factor uses RFC classifier",
    "SklearnSVMSurrogate": "SVM surrogate is not a factor value",
    "SklearnSurrogate": "generic sklearn base wrapper",
    "SklearnXGBSurrogate": "XGBoost surrogate is not a factor value",
    "SurrogateManager": "abstract role base",
    "SwapMutation": "sequence swap mutation is not a vector operator",
    "TorchSurrogate": "PyTorch surrogate is not a factor value",
    "TrainingSet": "abstract role base",
}


def _iter_public_classes() -> set[type]:
    import importlib

    import saealib

    names: set[type] = set()
    for module_name in (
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
        module = importlib.import_module(f"saealib.{module_name}")
        for item in getattr(module, "__all__", ()):
            value = getattr(module, item, None)
            if isinstance(value, type):
                names.add(value)
    for item in getattr(saealib, "__all__", ()):
        value = getattr(saealib, item, None)
        if isinstance(value, type) and value.__module__.startswith("saealib"):
            names.add(value)
    return names


def public_uncovered_components() -> list[type]:
    """Return concrete covered-role classes absent from the table and exclusions."""
    catalogued = {name for names in CATALOG_BY_ROLE.values() for name in names} | set(
        EXCLUDED_COMPONENTS
    )
    covered = set(CATALOG_BY_ROLE)
    missing = []
    for cls in _iter_public_classes():
        if inspect.isabstract(cls):
            continue
        if not {role.name for role in roles_of(cls)} & covered:
            continue
        if cls.__name__ not in catalogued:
            missing.append(cls)
    return sorted(missing, key=lambda item: f"{item.__module__}.{item.__qualname__}")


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

    class DrawingStrategy(cma.Strategy):
        """Draw from both global generators while generating and updating."""

        def generate(self, ind_init: Any) -> Any:
            self.sigma *= random.uniform(0.9, 1.1)
            return super().generate(ind_init)

        def update(self, population: Any) -> None:
            super().update(population)
            self.sigma *= random.uniform(0.9, 1.1)
            self.sigma *= np.random.uniform(0.9, 1.1)  # noqa: NPY002

    return DrawingStrategy(np.zeros(dim, dtype=float), 0.5, mu=1, lambda_=2)


def _pymoo_engine(problem: Problem) -> Any:
    try:
        import pymoo  # noqa: F401
    except ImportError as exc:
        raise ImportError("pymoo is required; install 'saealib[pymoo]'") from exc
    if problem.n_obj == 1:
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

        return PymooGA(pop_size=2)
    from pymoo.algorithms.moo.nsga2 import NSGA2

    return NSGA2(pop_size=2)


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
    fidelity_evaluator: bool = False
    stored_rows: str | None = None
    failing_rows: str | None = None
    process_joblib: bool = False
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


class PairwiseBothLabelsSet(TrainingSet):
    """Pair archive rows in both directions so both labels are present."""

    source = "archive"
    _label = "PairwiseBothLabelsSet"

    def __init__(self) -> None:
        self.source = "archive"

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        from saealib.surrogate.training_set import TrainingData

        x = np.asarray(archive.get_array("x"), dtype=float)
        pairs: list[np.ndarray] = []
        labels: list[float] = []
        order = np.asarray(comparator.sort_population(archive), dtype=np.intp)
        rank = np.empty(len(x), dtype=np.intp)
        rank[order] = np.arange(len(order), dtype=np.intp)
        for left in range(len(x)):
            for right in range(len(x)):
                if left == right:
                    continue
                pairs.append(np.concatenate([x[left], x[right]]))
                labels.append(1.0 if rank[left] < rank[right] else 0.0)
        width = 2 * x.shape[1]
        train_x = (
            np.asarray(pairs, dtype=float)
            if pairs
            else np.empty((0, width), dtype=float)
        )
        return TrainingData(train_x=train_x, train_y=np.asarray(labels, dtype=float))


def build_surrogate_manager(name: str, training_set: str) -> Any:
    ts = {
        "default": None,
        "archive": lambda: ArchiveObjectiveSet(),
        "knn": lambda: KNNObjectiveSet(3),
        "constraint": lambda: ConstraintObjectiveSet(),
        "pairwise_both": lambda: PairwiseBothLabelsSet(),
    }[training_set]
    selected = ts() if ts is not None else None
    if name == "global_rbf":
        return GlobalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()), selected)
    if name == "local_rbf":
        return LocalSurrogateManager(RBFSurrogate(kernel=GaussianKernel()), selected)
    if name == "gpr":
        return GlobalSurrogateManager(
            SklearnGPRSurrogate(normalize_y=True, optimizer=None), selected
        )
    if name == "rfr":
        return GlobalSurrogateManager(SklearnRFRSurrogate(n_estimators=1), selected)
    if name == "pairwise":
        return PairwiseSurrogateManager(
            SklearnRFCClassificationSurrogate(n_estimators=1), selected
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
        "win_rate": WinRateAcquisition,
    }[name]()


def build_planner(name: str) -> Any:
    return {
        "all": EvaluateAll,
        "ratio": lambda: RatioEvaluation(0.5),
        "topk": lambda: TopKEvaluation(1),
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


def build_initializer(name: str, size: int = 3) -> Any:
    cls = {
        "random": RandomInitializer,
        "lhs": LHSInitializer,
        "sobol": SobolInitializer,
        "genome": GenomeInitializer,
    }[name]
    return cls(size, size)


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
        strategy = PreSelectionStrategy(1, 1, **kwargs)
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
        return SetParameter("termination", "value", 2)
    if config.change == "replace_algorithm":
        replacement = build_algorithm(
            "ga_sbx_poly" if config.algorithm != "ga_sbx_poly" else "ga_blx_uniform",
            problem,
        )
        return ReplaceComponent("strategy.algorithm", replacement)
    replacement = DeapGenerateUpdateAlgorithm(
        _deap_strategy(problem.dim), allow_partial_tell=True
    )
    if config.strategy == "steady":
        strategy = DirectStrategy(
            algorithm=replacement,
            evaluation_planner=build_planner(config.planner),
            feedback_builder=build_feedback(config.feedback),
        )
        return ReplaceComponent("strategy", strategy)
    return ReplaceComponent("strategy.algorithm", replacement)
