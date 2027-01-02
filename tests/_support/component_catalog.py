"""Bundled components: role, smallest builder, and requirements."""

from __future__ import annotations

import functools
import inspect
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

import saealib.algorithm as _sl_algorithm
import saealib.crossover as _sl_crossover
import saealib.mutation as _sl_mutation
import saealib.surrogate.rbf_kernel as _sl_surrogate_rbf_kernel
from saealib import (
    CategoricalVariable,
    ContinuousVariable,
    EqualityConstraint,
    InequalityConstraint,
    IntegerVariable,
)
from saealib.acquisition import (
    EHVI,
    SMSEGO,
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    ParEGO,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
    WinRate,
)
from saealib.algorithm import (
    DE,
    GA,
    GDE3,
    PSO,
    DeapGenerateUpdate,
    DuplicateElimination,
    EnsembleDE,
)
from saealib.comparator import (
    NSGA2,
    NSGA3,
    Decomposition,
    Pareto,
    SingleObjective,
    WeightedSum,
)
from saealib.component.roles import roles_of
from saealib.crossover import (
    SBX,
    BLXAlpha,
    IntegerSBX,
    OnePoint,
    TwoPoint,
)
from saealib.decomposition import Tchebycheff
from saealib.evaluation_planner import (
    EvaluateAll,
    Ratio,
    TopK,
)
from saealib.evaluator import (
    Async,
    Joblib,
    Serial,
)
from saealib.feedback import (
    ComparatorWorstFallback,
    Mixed,
    Predicted,
    TrueOnly,
)
from saealib.initializer import (
    LHS,
    Genome,
    Random,
    Sobol,
)
from saealib.mutation import (
    IntegerUniform,
    Polynomial,
)
from saealib.parent_selection import (
    LinearRank,
    Sequential,
    Tournament,
)
from saealib.problem import Problem
from saealib.repair import BoundReflect, BoundReinit
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    PreSelection,
    SteadyState,
)
from saealib.surrogate import (
    RBF,
    SklearnGPR,
    SklearnRFCClassification,
    SklearnRFR,
)
from saealib.surrogate.manager import (
    Global,
    Local,
    Pairwise,
)
from saealib.surrogate.training_set import (
    ArchiveObjective,
    ConstraintObjective,
    KNNObjective,
)
from saealib.survivor_selection import Truncation
from saealib.transform import BoundsScaling, RangeScaling

CATALOG_BY_ROLE: dict[str, tuple[str, ...]] = {
    "acquisition": (
        "EHVI",
        "ExpectedImprovement",
        "LowerConfidenceBound",
        "MaxUncertainty",
        "MeanPrediction",
        "ParEGO",
        "ProbabilityOfFeasibility",
        "ProductOfFeasibility",
        "SMSEGO",
        "WinRate",
    ),
    "algorithm": (
        "DE",
        "DeapGenerateUpdate",
        "EnsembleDE",
        "GDE3",
        "GA",
        "PSO",
        "Pymoo",
    ),
    "comparator": (
        "Decomposition",
        "NSGA2",
        "NSGA3",
        "Pareto",
        "SingleObjective",
        "WeightedSum",
    ),
    "comparison_surrogate": ("SklearnRFCClassification",),
    "crossover": (
        "BLXAlpha",
        "Binomial",
        "Categorical",
        "Exponential",
        "IntegerSBX",
        "NoCrossover",
        "OnePoint",
        "SBX",
        "TwoPoint",
        "Uniform",
        "Deap",
        "Pymoo",
    ),
    "duplicate_elimination": ("DuplicateElimination",),
    "evaluation_planner": (
        "EvaluateAll",
        "Ratio",
        "TopK",
    ),
    "feedback": (
        "ComparatorWorstFallback",
        "Mixed",
        "Predicted",
        "TrueOnly",
    ),
    "fit_scope": ("PerCandidate", "Shared"),
    "initialization": (
        "Genome",
        "LHS",
        "Random",
        "Sobol",
    ),
    "mutation": (
        "Deap",
        "Categorical",
        "Gaussian",
        "IntegerUniform",
        "Polynomial",
        "Uniform",
        "Pymoo",
    ),
    "parent_selection": (
        "LinearRank",
        "Sequential",
        "Tournament",
    ),
    "prediction_target": ("F", "G"),
    "repair": ("BoundReflect", "BoundReinit", "Gradient"),
    "row_selector": ("AllRows", "Nearest", "PopulationRows"),
    "strategy": (
        "Direct",
        "GenerationBased",
        "IndividualBased",
        "PreSelection",
        "SteadyState",
    ),
    "surrogate": ("RBF", "SklearnGPR", "SklearnRFR", "SklearnRFCClassification"),
    "surrogate_manager": (
        "Global",
        "Local",
        "Pairwise",
        "Single",
    ),
    "survivor_selection": ("Truncation",),
    "training_set": (
        "ArchiveObjective",
        "ConstraintObjective",
        "FeasibilityClassification",
        "KNNConstraintObjective",
        "KNNObjective",
        "LevelBased",
        "PairwiseComparison",
        "ReferencePointComparison",
        "TopKBipartition",
    ),
}

EXCLUDED_COMPONENTS: dict[str, str] = {
    "Algorithm": "abstract role base",
    "BatchExpectedImprovement": "batch-only EI is not a factor value",
    "CORSDistance": "CORS acquisition is not a factor value",
    "Composite": "composite acquisitions and managers need named quantities",
    "EpsilonDominance": "not among the six factor comparators",
    "EvaluationPlanner": "abstract role base",
    "FitScope": "abstract role base",
    "Fidelity": "fidelity evaluation is not a factor planner",
    "FidelityPromotion": "fidelity planners are refused in this beta",
    "GenomeGA": "genome algorithm is outside dense factor problems",
    "Hypervolume": "not among the six factor comparators",
    "Initializer": "abstract role base",
    "PredictionTarget": "abstract role base",
    "RowSelector": "abstract role base",
    "InverseDensity": "archive-density acquisition not in factors",
    "MaximinDistance": "maximin acquisition is not a factor value",
    "NoFeedback": "no-prediction feedback is not a factor value",
    "Novelty": "novelty acquisition is not a factor value",
    "OptimizationStrategy": "abstract role base",
    "Order": "sequence-order crossover is not a vector operator",
    "PerObjective": "per-objective wrapper is not a factor value",
    "Post": "post-crossover or post-mutation wrapper is not a factor value",
    "PostFitComparison": "post-fit wrapper is not a factor value",
    "PostFitSurrogate": "post-fit wrapper is not a factor value",
    "RNSGA2": "not among the six factor comparators",
    "Repeated": "repeated plan is not a factor planner",
    "SPEA2": "not among the six factor comparators",
    "Sequence": "sequence mutation is not a vector operator",
    "SklearnClassificationSurrogate": "factor uses SklearnRFCClassification",
    "SklearnLGBM": "LightGBM surrogate is not a factor value",
    "SklearnNN": "neural-network surrogate is not a factor value",
    "SklearnSVCClassification": "factor uses RFC classifier",
    "SklearnSVM": "SVM surrogate is not a factor value",
    "SklearnSurrogate": "generic sklearn base wrapper",
    "SklearnXGB": "XGBoost surrogate is not a factor value",
    "SurrogateManager": "abstract role base",
    "Swap": "sequence swap mutation is not a vector operator",
    "Torch": "PyTorch surrogate is not a factor value",
    "TrainingSet": "abstract role base",
}


def _iter_public_classes() -> set[type]:
    import importlib

    import saealib

    names: set[type] = set()
    for module_name in (
        "algorithm",
        "acquisition",
        "comparator",
        "comparator.constraint_rule",
        "comparator.dominator",
        "controller",
        "crossover",
        "evaluation_planner",
        "evaluator",
        "feedback",
        "initializer",
        "mutation",
        "parent_selection",
        "repair",
        "strategy",
        "surrogate",
        "surrogate.accuracy_evaluator",
        "surrogate.fit_scope",
        "surrogate.manager",
        "surrogate.metric",
        "surrogate.rbf_kernel",
        "surrogate.rows",
        "surrogate.switcher",
        "surrogate.training_set",
        "survivor_selection",
        "transform",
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


def public_uncovered_components(
    catalog: dict[str, tuple[str, ...]] | None = None,
) -> list[tuple[type, str]]:
    """Return concrete public classes missing from a covered role's catalog."""
    catalog = CATALOG_BY_ROLE if catalog is None else catalog
    covered = set(catalog)
    missing: list[tuple[type, str]] = []
    for cls in _iter_public_classes():
        if inspect.isabstract(cls):
            continue
        for role in roles_of(cls):
            if (
                role.name in covered
                and cls.__name__ not in catalog[role.name]
                and cls.__name__ not in EXCLUDED_COMPONENTS
            ):
                missing.append((cls, role.name))
    return sorted(
        missing,
        key=lambda item: (f"{item[0].__module__}.{item[0].__qualname__}", item[1]),
    )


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
        BLXAlpha(0.7, 0.4),
        _sl_mutation.Uniform(prob_var=0.3),
        Sequential(),
        Truncation(),
    )


def _ga_discrete() -> GA:
    return GA(
        BLXAlpha(0.7, 0.4),
        _sl_mutation.Uniform(prob_var=0.3),
        Sequential(),
        Truncation(),
        integer_crossover=IntegerSBX(0.7, 15.0),
        integer_mutation=IntegerUniform(prob=0.3),
        categorical_crossover=_sl_crossover.Categorical(0.7),
        categorical_mutation=_sl_mutation.Categorical(prob=0.3),
    )


# ---------------------------------------------------------------------------
# Problems, factors, and case builders
# ---------------------------------------------------------------------------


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
    "de_random",
    "de_adaptive",
    "de_ensemble",
    "gde3",
    "pso",
    "pymoo_engine",
    "deap_strategy",
)
STRATEGY_NAMES = ("direct", "steady", "ib", "gb", "ps")
SURROGATE_NAMES = ("none", "global_rbf", "local_rbf", "gpr", "rfr", "pairwise")
ACQUISITION_NAMES = (
    "mean",
    "ei",
    "lcb",
    "maxunc",
    "ehvi",
    "smsego",
    "parego",
    "pof",
    "product_pof",
)
TRAINING_SET_NAMES = ("default", "archive", "knn", "constraint")
PLANNER_NAMES = ("all", "ratio", "topk")
FEEDBACK_NAMES = ("true", "predicted", "mixed", "fallback")
COMPARATOR_NAMES = ("single", "weighted", "pareto", "nsga2", "nsga3", "decomposition")
INITIALIZER_NAMES = ("random", "lhs", "sobol", "genome")
EVALUATION_PATH_NAMES = ("row", "batch", "joblib", "async")
CONTEXT_NAMES = ("root", "islands", "solve", "branch")
CHANGE_NAMES = (
    "none",
    "set_parameter",
    "replace_algorithm",
    "replace_deap",
    "set_population_size",
)
REPAIR_NAMES = ("none", "reflect", "ordered")
TRANSFORM_NAMES = ("default", "explicit")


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
    failing_rows: str | None = None
    classification_labels: bool = False
    repair: str = "none"
    transform: str = "default"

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
    "repair",
    "transform",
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
    "repair": REPAIR_NAMES,
    "transform": TRANSFORM_NAMES,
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
    de = _sl_algorithm.de
    replacement = de.DominanceReplacement() if problem.n_obj > 1 else None
    if name == "de_random":
        return DE(
            de.RandomBase(),
            1,
            _sl_crossover.Binomial(rate=0.9),
            F=0.5,
            replacement=replacement,
        )
    if name == "de_adaptive":
        return DE(
            de.CurrentToPBestBase(p=0.2),
            1,
            _sl_crossover.Binomial(),
            control=de.SHADEControl(memory_size=4),
            mutant_repair=de.MidpointToParentMutantRepair(),
            replaced_archive=1.0,
            replacement=replacement,
        )
    if name == "de_ensemble":
        return EnsembleDE(
            [de.Variant(de.RandomBase(), 1, _sl_crossover.Binomial(rate=0.9), F=0.5)],
            de.CoDEAllocation(),
            replacement=replacement,
        )
    if name == "gde3":
        return GDE3(F=0.5, crossover=_sl_crossover.Binomial(rate=0.9))
    if name == "deap_strategy":
        return DeapGenerateUpdate(_deap_strategy(problem.dim), allow_partial_tell=True)
    if name == "pymoo_engine":
        return _sl_algorithm.Pymoo(_pymoo_engine(problem), allow_partial_tell=True)
    if name == "pso":
        return PSO()
    if name == "ga_discrete":
        return _ga_discrete()
    if name in {"ga_deap_ops", "ga_pymoo_ops"}:
        return GA(
            _sl_crossover.Deap(_deap_cx())
            if name == "ga_deap_ops"
            else _sl_crossover.Pymoo(_pymoo_cx()),
            _sl_mutation.Deap(_deap_mut())
            if name == "ga_deap_ops"
            else _sl_mutation.Pymoo(_pymoo_mut()),
            Sequential(),
            Truncation(),
        )
    cross, mut, parent, survivor = {
        "ga_blx_uniform": (
            BLXAlpha(0.7, 0.4),
            _sl_mutation.Uniform(prob_var=0.3),
            Sequential(),
            Truncation(),
        ),
        "ga_sbx_poly": (
            SBX(0.7, 15.0),
            Polynomial(eta=20.0, prob_var=0.3),
            Tournament(2),
            Truncation(),
        ),
        "ga_uniform_gaussian": (
            _sl_crossover.Uniform(0.7),
            _sl_mutation.Gaussian(sigma=0.2, prob_var=0.3),
            LinearRank(),
            Truncation(),
        ),
        "ga_onepoint_uniform": (
            OnePoint(0.7),
            _sl_mutation.Uniform(prob_var=0.3),
            Sequential(),
            Truncation(),
        ),
        "ga_twopoint_poly": (
            TwoPoint(0.7),
            Polynomial(eta=20.0, prob_var=0.3),
            Tournament(2),
            Truncation(),
        ),
    }[name]
    dedup = DuplicateElimination() if name == "ga_uniform_gaussian" else None
    return GA(cross, mut, parent, survivor, duplicate_elimination=dedup)


def build_surrogate_manager(name: str, training_set: str) -> Any:
    ts = {
        "default": None,
        "archive": lambda: ArchiveObjective(),
        "knn": lambda: KNNObjective(3),
        "constraint": lambda: ConstraintObjective(),
    }[training_set]
    selected = ts() if ts is not None else None
    if name == "global_rbf":
        return Global(RBF(kernel=_sl_surrogate_rbf_kernel.Gaussian()), selected)
    if name == "local_rbf":
        return Local(RBF(kernel=_sl_surrogate_rbf_kernel.Gaussian()), selected)
    if name == "gpr":
        return Global(SklearnGPR(normalize_y=True, optimizer=None), selected)
    if name == "rfr":
        return Global(SklearnRFR(n_estimators=1), selected)
    if name == "pairwise":
        return Pairwise(SklearnRFCClassification(n_estimators=1), selected)
    raise KeyError(name)


def build_acquisition(name: str) -> Any:
    return {
        "mean": MeanPrediction,
        "ei": ExpectedImprovement,
        "lcb": LowerConfidenceBound,
        "maxunc": MaxUncertainty,
        "ehvi": EHVI,
        "smsego": SMSEGO,
        "parego": ParEGO,
        "win_rate": WinRate,
        "pof": ProbabilityOfFeasibility,
        "product_pof": ProductOfFeasibility,
    }[name]()


def build_planner(name: str) -> Any:
    return {
        "all": EvaluateAll,
        "ratio": lambda: Ratio(0.5),
        "topk": lambda: TopK(1),
    }[name]()


def build_feedback(name: str) -> Any:
    return {
        "true": TrueOnly,
        "predicted": Predicted,
        "mixed": Mixed,
        "fallback": ComparatorWorstFallback,
    }[name]()


def build_comparator(name: str, problem: Problem) -> Any:
    if name == "single":
        return SingleObjective()
    if name == "weighted":
        return WeightedSum()
    if name == "pareto":
        return Pareto()
    if name == "nsga2":
        return NSGA2()
    if name == "nsga3":
        return NSGA3(_refs(problem))
    return Decomposition(Tchebycheff(), _weights(problem))


def build_initializer(name: str, size: int = 3) -> Any:
    cls = {
        "random": Random,
        "lhs": LHS,
        "sobol": Sobol,
        "genome": Genome,
    }[name]
    return cls(size, size)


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
        "feedback": feedback,
    }
    if config.strategy in {"ib", "gb", "ps"}:
        kwargs.update(surrogate_manager=manager, acquisition=acquisition)
    if config.strategy == "direct":
        strategy = Direct(**kwargs)
    elif config.strategy == "steady":
        strategy = SteadyState(**kwargs)
    elif config.strategy == "ib":
        strategy = IndividualBased(0.4, **kwargs)
    elif config.strategy == "gb":
        strategy = GenerationBased(1, **kwargs)
    else:
        strategy = PreSelection(1, 1, **kwargs)
    return strategy, planner, feedback, acquisition


def build_evaluator(config: CaseConfig) -> Any:
    path = config.evaluation_path
    if path == "row":
        return None
    if path == "batch":
        return Serial()
    if path == "joblib":
        return Joblib(n_jobs=1, backend="threading")
    return Async(Serial(), max_workers=1)


def build_repair(name: str) -> Any:
    if name == "none":
        return None
    if name == "reflect":
        return BoundReflect()
    return [BoundReflect(), BoundReinit()]


def configure_optimizer(optimizer: Any, config: CaseConfig) -> Any:
    if config.transform == "explicit":
        optimizer.with_transform(x=[BoundsScaling()], f=[RangeScaling()])
    return optimizer


def build_change_command(config: CaseConfig, problem: Problem) -> Any:
    from saealib.execution.commit import ReplaceComponent, SetParameter

    if config.change == "set_parameter":
        return SetParameter("termination", "value", 2)
    if config.change == "set_population_size":
        return SetParameter("strategy.algorithm", "population_size", 3)
    if config.change == "replace_algorithm":
        replacement = build_algorithm(
            "ga_sbx_poly" if config.algorithm != "ga_sbx_poly" else "ga_blx_uniform",
            problem,
        )
        return ReplaceComponent("strategy.algorithm", replacement)
    replacement = DeapGenerateUpdate(
        _deap_strategy(problem.dim), allow_partial_tell=True
    )
    if config.strategy == "steady":
        strategy = Direct(
            algorithm=replacement,
            evaluation_planner=build_planner(config.planner),
            feedback=build_feedback(config.feedback),
        )
        return ReplaceComponent("strategy", strategy)
    return ReplaceComponent("strategy.algorithm", replacement)
