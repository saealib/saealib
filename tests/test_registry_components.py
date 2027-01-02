"""Integration tests: built-in components self-register and Registry.build
reproduces objects equivalent to the hardcoded resolvers in saealib.api."""

from typing import Any

import numpy as np
import pytest

from saealib.algorithm import GA, PSO
from saealib.crossover import BLXAlpha
from saealib.exceptions import ValidationError
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.registry import build, get
from saealib.strategy import GenerationBased, IndividualBased, PreSelection
from saealib.surrogate import RBF
from saealib.surrogate.manager import Local
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import KNNObjective
from saealib.survivor_selection import Truncation


class TestBuiltinComponentsRegistered:
    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("algorithm.GA", GA),
            ("algorithm.PSO", PSO),
            ("surrogate.RBF", RBF),
            ("surrogate.manager.Local", Local),
            ("surrogate.training_set.KNNObjective", KNNObjective),
            ("strategy.IndividualBased", IndividualBased),
            ("strategy.GenerationBased", GenerationBased),
            ("strategy.PreSelection", PreSelection),
            ("crossover.BLXAlpha", BLXAlpha),
            ("mutation.Uniform", Uniform),
            ("parent_selection.Sequential", Sequential),
            ("survivor_selection.Truncation", Truncation),
        ],
    )
    def test_registered_under_public_module_name(self, name, cls):
        assert get(name) is cls


class TestBuildMatchesApiResolvers:
    """Each spec below mirrors a hardcoded resolver in saealib/api.py."""

    def test_ga_default_spec_matches_resolve_algorithm(self):
        spec = {
            "type": "algorithm.GA",
            "params": {
                "crossover": {
                    "type": "crossover.BLXAlpha",
                    "params": {"prob": 0.7, "alpha": 0.4},
                },
                "mutation": {
                    "type": "mutation.Uniform",
                    "params": {"prob_var": 0.3},
                },
                "parent_selection": {"type": "parent_selection.Sequential"},
                "survivor_selection": {"type": "survivor_selection.Truncation"},
            },
        }
        ga = build(spec)

        assert isinstance(ga, GA)
        assert isinstance(ga.crossover, BLXAlpha)
        assert ga.crossover.prob == 0.7
        assert ga.crossover.alpha == 0.4
        assert isinstance(ga.mutation, Uniform)
        assert ga.mutation.prob_var == 0.3
        assert isinstance(ga.parent_selection, Sequential)
        assert isinstance(ga.survivor_selection, Truncation)

    def test_rbf_surrogate_manager_spec_matches_resolve_surrogate(self):
        spec = {
            "type": "surrogate.manager.Local",
            "params": {
                "surrogate": {
                    "type": "surrogate.RBF",
                    "params": {"kernel": Gaussian()},
                },
                "acquisition": {
                    "type": "acquisition.MeanPrediction",
                    "params": {},
                },
                "training_set": {
                    "type": "surrogate.training_set.KNNObjective",
                    "params": {"n_neighbors": 50},
                },
            },
        }
        manager_spec = {
            **spec,
            "params": {
                key: value
                for key, value in spec["params"].items()
                if key != "acquisition"
            },
        }
        manager = build(manager_spec)

        assert isinstance(manager, Local)
        assert isinstance(manager.surrogate, RBF)
        assert isinstance(manager.training_set, KNNObjective)
        assert manager.training_set.n_neighbors == 50

    @pytest.mark.parametrize(
        ("spec", "cls", "attrs"),
        [
            (
                {
                    "type": "strategy.IndividualBased",
                    "params": {"evaluation_ratio": 0.1},
                },
                IndividualBased,
                {"evaluation_ratio": 0.1},
            ),
            (
                {"type": "strategy.GenerationBased", "params": {"gen_ctrl": 5}},
                GenerationBased,
                {"gen_ctrl": 5},
            ),
            (
                {
                    "type": "strategy.PreSelection",
                    "params": {"n_candidates": 40, "n_select": 4},
                },
                PreSelection,
                {"n_candidates": 40, "n_select": 4},
            ),
        ],
    )
    def test_strategy_spec_matches_resolve_strategy(self, spec, cls, attrs):
        strategy = build(spec)
        assert isinstance(strategy, cls)
        for attr, expected in attrs.items():
            assert getattr(strategy, attr) == expected


def _normalize(value: Any) -> Any:
    """Normalize tuples/arrays to lists and sklearn objects to param dicts."""
    if isinstance(value, tuple | list | np.ndarray):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if hasattr(value, "get_params"):
        return {k: _normalize(v) for k, v in value.get_params().items()}
    return value


class TestSklearnSurrogateRoundTrip:
    def test_gpr_round_trip_preserves_estimator_params(self):
        pytest.importorskip("sklearn")
        from sklearn.gaussian_process.kernels import Matern

        from saealib.registry import to_spec
        from saealib.surrogate import SklearnGPR

        original = SklearnGPR(kernel=Matern(nu=2.5), normalize_y=True)
        rebuilt = build(to_spec(original))

        assert isinstance(rebuilt, SklearnGPR)
        original_estimator = original.estimator
        rebuilt_estimator = rebuilt.estimator
        original_params = original_estimator.get_params()
        rebuilt_params = rebuilt_estimator.get_params()
        assert set(rebuilt_params) == set(original_params)
        assert all(
            _normalize(rebuilt_params[key]) == _normalize(original_params[key])
            for key in original_params
        )
        assert isinstance(rebuilt_estimator.kernel, Matern)
        assert rebuilt_estimator.kernel.nu == 2.5
        assert rebuilt_estimator.normalize_y is True


class TestNSGA3ComparatorRoundTrip:
    def test_nsga3_round_trip_keeps_seed_and_dominator(self):
        from saealib.comparator import NSGA3
        from saealib.comparator.dominator import Pareto
        from saealib.registry import to_spec

        reference_points = np.eye(3)
        original = NSGA3(reference_points, seed=3)
        rebuilt = build(to_spec(original))

        assert isinstance(rebuilt, NSGA3)
        np.testing.assert_array_equal(rebuilt.reference_points, reference_points)
        assert rebuilt.seed == 3
        assert isinstance(rebuilt.dominator, Pareto)
        assert rebuilt.constraint_rule.eps_cv == original.constraint_rule.eps_cv
        assert rebuilt.eps_obj == original.eps_obj


BUILTIN_REGISTRY_NAMES = (
    "acquisition.BatchExpectedImprovement",
    "acquisition.CORSDistance",
    "acquisition.MeanPrediction",
    "acquisition.WinRate",
    "algorithm.DE",
    "algorithm.EnsembleDE",
    "algorithm.GA",
    "algorithm.GDE3",
    "algorithm.PSO",
    "algorithm.de.BestBase",
    "algorithm.de.CoDEAllocation",
    "algorithm.de.CoDEControl",
    "algorithm.de.CurrentToBestBase",
    "algorithm.de.CurrentToPBestBase",
    "algorithm.de.CurrentToRandomBase",
    "algorithm.de.DominanceReplacement",
    "algorithm.de.JADEControl",
    "algorithm.de.JDEControl",
    "algorithm.de.MidpointToParentMutantRepair",
    "algorithm.de.OneToOneReplacement",
    "algorithm.de.RandomBase",
    "algorithm.de.RandomToBestBase",
    "algorithm.de.SHADEControl",
    "algorithm.de.SaDEControl",
    "algorithm.de.SaDEAllocation",
    "algorithm.de.Variant",
    "crossover.BLXAlpha",
    "crossover.Binomial",
    "crossover.Exponential",
    "crossover.NoCrossover",
    "crossover.Order",
    "evaluation_planner.EvaluateAll",
    "evaluation_planner.Fidelity",
    "evaluation_planner.FidelityPromotion",
    "evaluation_planner.Ratio",
    "evaluation_planner.Repeated",
    "evaluation_planner.TopK",
    "execution.Islands",
    "execution.optimizer.Optimizer",
    "feedback.ComparatorWorstFallback",
    "feedback.Mixed",
    "feedback.NoFeedback",
    "feedback.Predicted",
    "feedback.TrueOnly",
    "mutation.Sequence",
    "mutation.Swap",
    "mutation.Uniform",
    "parent_selection.Sequential",
    "problem.ViolationAggregator",
    "repair.BoundReflect",
    "repair.BoundReinit",
    "repair.Gradient",
    "strategy.Direct",
    "strategy.GenerationBased",
    "strategy.IndividualBased",
    "strategy.PreSelection",
    "strategy.SteadyState",
    "surrogate.RBF",
    "surrogate.fit_scope.PerCandidate",
    "surrogate.fit_scope.Shared",
    "surrogate.manager.Local",
    "surrogate.manager.Single",
    "surrogate.rbf_kernel.Cubic",
    "surrogate.rbf_kernel.Gaussian",
    "surrogate.rbf_kernel.Linear",
    "surrogate.rbf_kernel.Matern",
    "surrogate.rbf_kernel.Multiquadric",
    "surrogate.rbf_kernel.ThinPlateSpline",
    "surrogate.rows.AllRows",
    "surrogate.rows.Nearest",
    "surrogate.rows.PopulationRows",
    "surrogate.training_set.F",
    "surrogate.training_set.G",
    "surrogate.training_set.KNNObjective",
    "survivor_selection.Truncation",
    "termination.Termination",
    "termination.f_target",
    "termination.max_fe",
    "termination.max_gen",
    "termination.max_steps",
    "termination.stalled",
    "transform.BoundsScaling",
    "transform.Log",
    "transform.RangeScaling",
    "transform.StandardScaling",
)


def test_builtin_registry_names_are_unique_and_have_no_short_aliases() -> None:
    assert len(BUILTIN_REGISTRY_NAMES) == len(set(BUILTIN_REGISTRY_NAMES))
    targets = [get(name) for name in BUILTIN_REGISTRY_NAMES]
    assert len(set(targets)) == len(targets)
    for name, target in zip(BUILTIN_REGISTRY_NAMES, targets, strict=True):
        assert target.__name__ == name.rpartition(".")[2]
    for short in ("GA", "RBF", "Uniform", "Sequential", "max_fe", "Termination"):
        with pytest.raises(ValidationError, match="Unknown name"):
            get(short)


def test_every_builtin_registry_name_resolves_in_a_fresh_process_without_extras() -> (
    None
):
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from saealib.registry import get\n"
        f"names = {BUILTIN_REGISTRY_NAMES!r}\n"
        "for name in names:\n"
        "    target = get(name)\n"
        "    assert target.__name__ == name.rpartition('.')[2], name\n"
        "from saealib.exceptions import ValidationError\n"
        "short_names = ('GA', 'RBF', 'Uniform', 'Sequential',\n"
        "               'max_fe', 'Termination')\n"
        "for short in short_names:\n"
        "    try:\n"
        "        get(short)\n"
        "    except ValidationError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError(short)\n"
        "optional = ('sklearn', 'pymoo', 'deap', 'torch', 'h5py', "
        "'matplotlib', 'joblib', 'rich', 'tqdm')\n"
        "loaded = [name for name in optional if any(\n"
        "    module == name or module.startswith(name + '.')\n"
        "    for module in sys.modules)]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
