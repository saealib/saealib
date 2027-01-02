"""Evolution-strategy components, updates, and runtime integration."""

from __future__ import annotations

import copy
import math
import pickle
import warnings
from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    CategoricalVariable,
    ConfigurationError,
    ContinuousVariable,
    InequalityConstraint,
    IntegerVariable,
    Islands,
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    ValidationError,
    max_fe,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import CMAES, ES
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    DominantRecombination,
    FullCovariance,
    IntermediateRecombination,
    OneFifthStepSize,
    Recombination,
    SelfAdaptationStepSize,
    StepSize,
    WeightedRecombination,
)
from saealib.comparator import NSGA2, SingleObjective
from saealib.component import standalone
from saealib.core import build_from_spec, build_tree, capture_configuration
from saealib.exceptions import ReplacementRejectedError
from saealib.feedback import ComparatorWorstFallback
from saealib.initializer import LHS
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct, GenerationBased, IndividualBased, PreSelection
from saealib.surrogate import RegressionSurrogate, SurrogatePrediction
from saealib.surrogate.manager import Global
from saealib.survivor_selection import (
    OffspringTruncation,
    SurvivorSelection,
    Truncation,
)
from saealib.transition import Transition


def _sphere_problem(dim: int = 2, *, maximize: bool = False) -> Problem:
    direction = np.array([1.0 if maximize else -1.0])
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=dim,
        n_obj=1,
        direction=direction,
        lb=[-2.0] * dim,
        ub=[2.0] * dim,
    )


def _two_objective_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray(
            [
                float(np.asarray(x, dtype=float)[0] ** 2),
                float(np.asarray(x, dtype=float)[1] ** 2),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


class _ConstantRegression(RegressionSurrogate):
    def __init__(self, value: float) -> None:
        self.value = np.atleast_1d(np.asarray(value, dtype=float))

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(
            value=np.tile(self.value, (len(rows), 1)), x=rows
        )


def _population(
    problem: Problem,
    algorithm: ES,
    xs: Any,
    fs: Any,
    ids: Any,
    *,
    steps: Any = None,
) -> Population:
    x = np.asarray(xs, dtype=float)
    n = len(x)
    f = np.asarray(fs, dtype=float).reshape(n, problem.n_obj)
    g = np.zeros((n, problem.n_constraints))
    cv = np.zeros(n)
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
        *algorithm.get_required_attrs(problem),
    ]
    population = Population(attrs, init_capacity=n)
    data: dict[str, Any] = {
        "x": x,
        "f": f,
        "g": g,
        "cv": cv,
        "id": np.asarray(ids, dtype=np.int64),
    }
    if steps is not None:
        data["step_size"] = np.asarray(steps, dtype=float)
    population._extend_internal(data, preserve_ids=True)
    return population


def _offspring_from_candidates(
    candidates: Population,
    problem: Problem,
    *,
    f: Any,
    ids: Any,
) -> Population:
    n = len(candidates)
    xs = np.asarray(candidates.get_array("x"), dtype=float)
    steps = np.asarray(candidates.get_array("step_size"), dtype=float)
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
        PopulationAttribute("step_size", np.float64, (problem.dim,), np.nan),
    ]
    offspring = Population(attrs, init_capacity=n)
    offspring._extend_internal(
        {
            "x": xs,
            "f": np.asarray(f, dtype=float).reshape(n, problem.n_obj),
            "g": np.zeros((n, problem.n_constraints)),
            "cv": np.zeros(n),
            "id": np.asarray(ids, dtype=np.int64),
            "step_size": steps,
        },
        preserve_ids=True,
    )
    return offspring


class _RecordingRecombination(Recombination):
    def __init__(self) -> None:
        self.families: list[np.ndarray] = []

    def combine(self, parents: np.ndarray, rng: np.random.Generator | None = None):
        del rng
        array = np.asarray(parents, dtype=float)
        self.families.append(array.copy())
        return np.mean(array, axis=0)


class _TrackingCovariance(Covariance):
    def __init__(self) -> None:
        self.starts: list[tuple[int, float]] = []
        self.roots = 0
        self.inverses = 0
        self.learned: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def start(self, dim: int, mu_eff: float) -> None:
        self.starts.append((dim, mu_eff))

    def root(self) -> np.ndarray:
        self.roots += 1
        return 2.0 * np.eye(2)

    def inverse(self) -> np.ndarray:
        self.inverses += 1
        return 0.5 * np.eye(2)

    def learn(
        self,
        steps: np.ndarray,
        weights: np.ndarray,
        shift: np.ndarray,
        *,
        mu_eff: float | None = None,
        h_sigma: float = 1.0,
    ) -> None:
        del mu_eff, h_sigma
        self.learned.append(
            (
                np.asarray(steps).copy(),
                np.asarray(weights).copy(),
                np.asarray(shift).copy(),
            )
        )


class TestESConstruction:
    def test_default_components_and_required_attrs(self):
        algorithm = ES(mu=3, lam=9)
        assert algorithm.mu == 3
        assert algorithm.lam == 9
        assert algorithm.rho == 1
        assert isinstance(algorithm.survivor_selection, OffspringTruncation)
        assert isinstance(algorithm.recombination, IntermediateRecombination)
        assert isinstance(algorithm.step_size, SelfAdaptationStepSize)
        assert algorithm.covariance is None
        assert algorithm.initial_step is None
        (attribute,) = algorithm.get_required_attrs(_sphere_problem(2))
        assert attribute.name == "step_size"
        assert attribute.shape == (2,)
        assert np.isnan(attribute.default)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mu": 0, "lam": 4},
            {"mu": 2, "lam": 0},
            {"mu": 2, "lam": 4, "rho": 0},
            {"mu": 2, "lam": 4, "rho": 3},
            {"mu": 3, "lam": 3},
            {"mu": 3, "lam": 2},
            {"mu": 1, "lam": 1},
            {"mu": 2, "lam": 4, "step_size": CSAStepSize()},
            {
                "mu": 2,
                "lam": 4,
                "step_size": OneFifthStepSize(),
            },
        ],
    )
    def test_invalid_combinations_are_refused(self, kwargs):
        with pytest.raises((ConfigurationError, ValidationError)):
            ES(**kwargs)

    @pytest.mark.parametrize("initial_step", [0, -0.5, math.nan, math.inf, True, "x"])
    def test_invalid_initial_step_is_refused(self, initial_step):
        with pytest.raises(ValidationError, match="initial_step"):
            ES(2, 4, initial_step=initial_step)

    def test_wrong_component_kinds_are_refused_at_assembly(self):
        with pytest.raises(ConfigurationError, match="recombination"):
            ES(2, 4, recombination=Truncation())
        with pytest.raises(ConfigurationError, match="step_size"):
            ES(2, 4, step_size=IntermediateRecombination())
        with pytest.raises(ConfigurationError, match="covariance"):
            ES(2, 4, covariance=IntermediateRecombination())
        with pytest.raises(ConfigurationError, match="survivor_selection"):
            ES(2, 4, survivor_selection=IntermediateRecombination())

    def test_weighted_recombination_length_must_match_rho(self):
        with pytest.raises(ConfigurationError, match="weight"):
            ES(4, 8, rho=1, recombination=WeightedRecombination(weights=[1, 2]))

    def test_categorical_problem_is_refused_before_running(self):
        problem = Problem(
            lambda x: float(np.sum(np.asarray(x, dtype=float))),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[
                ContinuousVariable(-1.0, 1.0),
                CategoricalVariable(["a", "b"]),
            ],
        )
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=ES(2, 4)),
            initializer=LHS(4, 4),
            termination=max_gen(2),
        )
        with pytest.raises(ConfigurationError, match="categorical"):
            optimizer.create_runtime(seed=1)

    def test_covariance_with_rho_below_mu_is_refused(self):
        with pytest.raises(ConfigurationError, match="rho == mu"):
            ES(2, 4, rho=1, covariance=FullCovariance())


class TestRecombinationComponents:
    def test_intermediate_recombination_is_centroid(self):
        parents = np.array([[0.0, 2.0], [4.0, 6.0]])
        result = IntermediateRecombination().combine(parents)
        np.testing.assert_allclose(result, [2.0, 4.0])

    def test_weighted_recombination_normalizes_weights_and_preserves_order(self):
        parents = np.array([[0.0, 2.0], [4.0, 6.0]])
        recombination = WeightedRecombination(weights=[1.0, 3.0])
        np.testing.assert_allclose(recombination.weights_for(2), [0.25, 0.75])
        np.testing.assert_allclose(recombination.combine(parents), [3.0, 5.0])

    def test_default_weighted_recombination_normalizes_and_decreases_with_rank(self):
        recombination = WeightedRecombination()
        weights = recombination.weights_for(3)
        assert weights.sum() == pytest.approx(1.0)
        assert weights[0] > weights[1] > weights[2] > 0.0
        parents = np.array([[0.0], [10.0], [20.0]])
        np.testing.assert_allclose(
            recombination.combine(parents), np.asarray(weights @ parents).ravel()
        )

    def test_dominant_recombination_uses_one_random_parent_per_coordinate(self):
        parents = np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0]])
        recombination = DominantRecombination()
        rng = np.random.default_rng(4)
        choices = np.random.default_rng(4).integers(0, 2, size=3)
        np.testing.assert_array_equal(
            recombination.combine(parents, rng=rng),
            parents[choices, np.arange(3)],
        )

    def test_parent_family_is_ordered_by_parent_rank(self):
        problem = _sphere_problem(2)
        recombination = _RecordingRecombination()
        algorithm = ES(3, 12, rho=2, recombination=recombination)
        population = _population(
            problem,
            algorithm,
            [[3.0, 3.0], [0.0, 0.0], [2.0, 2.0], [1.0, 1.0]],
            [[3.0], [0.0], [2.0], [1.0]],
            [1, 2, 3, 4],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(5)):
            algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )
        x_families = [
            family for family in recombination.families if family.shape[1] == 2
        ]
        assert len(x_families) == 12
        reversed_families = 0
        for family in x_families:
            values = family[:, 0]
            assert len(np.unique(values)) == 2
            assert list(values) == sorted(values)
            if values[0] > values[1]:
                reversed_families += 1
        assert reversed_families == 0

    def test_invalid_parent_shape_and_weights_are_refused(self):
        with pytest.raises(ValidationError):
            IntermediateRecombination().combine(np.array([1.0, 2.0]))
        with pytest.raises(ValidationError):
            WeightedRecombination(weights=[-1.0, 2.0])
        with pytest.raises(ValidationError):
            WeightedRecombination(weights=[0.0, 0.0])
        with pytest.raises(ValidationError):
            WeightedRecombination(weights=[1.0, 2.0]).combine(np.array([[1.0]]))

    def test_weighted_recombination_rejects_booleans_and_normalizes_extreme_weights(
        self,
    ):
        with pytest.raises(ValidationError, match="bool"):
            WeightedRecombination(weights=[True, 2])
        recombination = WeightedRecombination(weights=[1e308, 1e308])
        np.testing.assert_allclose(recombination.weights_for(2), [0.5, 0.5])
        parents = np.array([[0.0, 0.0], [2.0, 4.0]])
        np.testing.assert_allclose(recombination.combine(parents), [1.0, 2.0])


class TestStepSizeComponents:
    def test_self_adaptation_scalar_uses_log_normal_rule(self):
        step = SelfAdaptationStepSize()
        step.start(4, 2.0, 0.5)
        step.propose(np.array([[0.5]]), 1, 4, rng=np.random.default_rng(7))
        expected = 0.5 * math.exp(
            float(np.random.default_rng(7).standard_normal((1, 1))[0, 0]) / 2.0
        )
        result = step.propose(np.array([[0.5]]), 1, 4, rng=np.random.default_rng(7))
        np.testing.assert_allclose(result, np.full((1, 4), expected))

    def test_self_adaptation_per_variable_uses_two_factor_rule(self):
        step = SelfAdaptationStepSize(per_variable=True)
        step.start(4, 2.0, 0.5)
        base = np.array([[0.5, 0.75, 1.0, 1.5]])
        rng = np.random.default_rng(11)
        result = step.propose(base, 1, 4, rng=rng)
        reference_rng = np.random.default_rng(11)
        common = reference_rng.standard_normal((1, 1))
        coordinate = reference_rng.standard_normal((1, 4))
        expected = base * np.exp(
            common / math.sqrt(8.0) + coordinate / math.sqrt(2.0 * math.sqrt(4.0))
        )
        np.testing.assert_allclose(result, expected)

    def test_self_adaptation_parent_steps_are_single_column_for_scalar(self):
        step = SelfAdaptationStepSize()
        steps = np.array([[0.5, 9.0], [1.0, 8.0]])
        np.testing.assert_array_equal(step.parent_steps(steps), steps[:, :1])
        variable = SelfAdaptationStepSize(per_variable=True)
        np.testing.assert_array_equal(variable.parent_steps(steps), steps)

    def test_one_fifth_rule_threshold_and_window(self):
        step = OneFifthStepSize()
        step.start(1, 1.0, 1.0)
        step.learn(success=1.0)
        assert step.current_step_size() == pytest.approx(1.0 / 0.85)
        step.start(1, 1.0, 1.0)
        step.learn(success=0.0)
        assert step.current_step_size() == pytest.approx(0.85)
        step.start(1, 1.0, 1.0)
        step.learn(success=0.2)
        assert step.current_step_size() == pytest.approx(1.0)
        step.start(2, 1.0, 1.0)
        step.learn(success=1.0)
        assert step.current_step_size() == pytest.approx(1.0)
        step.learn(success=1.0)
        assert step.current_step_size() == pytest.approx(1.0 / 0.85)
        with pytest.raises(ValidationError):
            step.learn(success=1.5)

    def test_csa_update_matches_equations(self):
        step = CSAStepSize()
        step.start(3, 2.0, 0.5)
        vector = np.array([0.2, -0.1, 0.3])
        c = (2.0 + 2.0) / (3.0 + 2.0 + 5.0)
        damping = 1.0 + 2.0 * max(0.0, math.sqrt((2.0 - 1.0) / (3.0 + 1.0)) - 1.0) + c
        chi = math.sqrt(3.0) * (1.0 - 1.0 / 12.0 + 1.0 / (21.0 * 9.0))
        expected_path = math.sqrt(c * (2.0 - c) * 2.0) * vector
        expected_sigma = 0.5 * math.exp(
            (c / damping) * (np.linalg.norm(expected_path) / chi - 1.0)
        )
        step.learn(step=vector)
        np.testing.assert_allclose(step.path, expected_path)
        assert step.current_step_size() == pytest.approx(expected_sigma)

    def test_csa_stall_gate_uses_completed_generation_count(self):
        step = CSAStepSize()
        step.start(2, 1.0, 1.0)
        c, _ = step._constants_for(1.0)
        factor = math.sqrt(c * (2.0 - c) * 1.0)
        threshold = (1.4 + 2.0 / 3.0) * step._chi
        length_g1 = threshold * math.sqrt(1.0 - (1.0 - c) ** 2)
        length_g2 = threshold * math.sqrt(1.0 - (1.0 - c) ** 4)
        target = 0.5 * (length_g1 + length_g2)
        step.learn(step=np.array([target / factor, 0.0]))
        assert step._generation == 1
        assert float(np.linalg.norm(step.path)) == pytest.approx(target)
        assert step.h_sigma() == 0.0

    def test_global_step_components_require_start(self):
        with pytest.raises(ConfigurationError):
            OneFifthStepSize().propose(np.empty((1, 0)), 1, 2)
        with pytest.raises(ConfigurationError):
            CSAStepSize().propose(np.empty((1, 0)), 1, 2)

    def test_csa_refreshes_constants_and_stall_coefficient(self):
        step = CSAStepSize()
        step.start(2, 1.0, 0.5)
        step.learn(step=np.array([0.2, -0.1]))
        old_path = step.path.copy()
        old_sigma = step.sigma
        old_generation = step._generation
        new_mu_eff = 3.0
        vector = np.array([0.3, 0.1])
        step.learn(step=vector, mu_eff=new_mu_eff)
        c = (new_mu_eff + 2.0) / (2.0 + new_mu_eff + 5.0)
        damping = 1.0 + 2.0 * max(0.0, math.sqrt((new_mu_eff - 1.0) / 3.0) - 1.0) + c
        expected_path = (1.0 - c) * old_path + math.sqrt(
            c * (2.0 - c) * new_mu_eff
        ) * vector
        expected_sigma = old_sigma * math.exp(
            (c / damping) * (float(np.linalg.norm(expected_path)) / step._chi - 1.0)
        )
        assert step._mu_eff == pytest.approx(new_mu_eff)
        assert step._c == pytest.approx(c)
        assert step._damping == pytest.approx(damping)
        np.testing.assert_allclose(step.path, expected_path)
        assert step.sigma == pytest.approx(expected_sigma)
        assert step._generation == old_generation + 1
        assert step.h_sigma() in (0.0, 1.0)
        step.start(2, 1.0, 1.0)
        step.learn(step=np.array([0.05, 0.0]))
        assert step.h_sigma() == 1.0
        step.start(2, 1.0, 1.0)
        step.learn(step=np.array([5.0, 0.0]))
        assert step.h_sigma() == 0.0

    def test_start_marks_custom_step_size_and_self_adaptation_subclass(self):
        class RecordingStepSize(StepSize):
            uses_parent_steps = False

            def __init__(self) -> None:
                self.starts = 0
                self.s = 0.0

            def start(self, dim, mu_eff, initial_step):
                del dim, mu_eff
                self.starts += 1
                self.s = float(initial_step)

            def propose(self, parent_steps, n_offspring, dim, rng=None):
                del parent_steps, rng
                return np.full((n_offspring, dim), self.s)

            def learn(self, step=None, success=None, mu_eff=None):
                del step, success, mu_eff

            def current_step_size(self):
                return self.s

        class RecordingAdaptation(SelfAdaptationStepSize):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def start(self, dim, mu_eff, initial_step):
                self.calls += 1
                super().start(dim, mu_eff, initial_step)

        problem = _sphere_problem(2)
        step = RecordingStepSize()
        algorithm = ES(2, 4, rho=1, step_size=step, initial_step=0.7)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[0.3, 0.3], [0.5, 0.5]],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        assert step.is_started
        assert step.starts == 1
        assert step.s == pytest.approx(0.7)

        adaptation = RecordingAdaptation()
        algorithm = ES(2, 4, rho=1, step_size=adaptation, initial_step=1.0)
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        assert adaptation.is_started
        assert adaptation.calls == 1


class TestESAskTell:
    def test_comma_tell_keeps_child_ids_and_step_sizes(self):
        problem = _sphere_problem(2)
        algorithm = ES(3, 6)
        population = _population(
            problem,
            algorithm,
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            [[0.1], [0.2], [0.3]],
            [1, 2, 3],
            steps=[[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            assert len(candidates) == 6
            assert candidates.get_array("step_size").shape == (6, 2)
            offspring = _offspring_from_candidates(
                candidates,
                problem,
                f=[[5.0], [1.0], [4.0], [2.0], [3.0], [0.0]],
                ids=[105, 101, 104, 102, 103, 100],
            )
            next_population = algorithm.tell(
                population, offspring, None, comparator=comparator
            )
        assert sorted(next_population.get_array("id").tolist()) == [100, 101, 102]
        assert next_population.get_array("x").shape == (3, 2)
        np.testing.assert_allclose(
            next_population.get_array("step_size"),
            offspring.get_array("step_size")[[5, 1, 3]],
        )

    def test_plus_tell_preserves_a_better_parent_identity(self):
        problem = _sphere_problem(2)
        algorithm = ES(2, 3, survivor_selection=Truncation())
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [10.0]],
            [1, 2],
            steps=[[0.2, 0.2], [0.3, 0.3]],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(1)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            offspring = _offspring_from_candidates(
                candidates, problem, f=[[1.0], [2.0], [20.0]], ids=[10, 11, 12]
            )
            next_population = algorithm.tell(
                population, offspring, None, comparator=comparator
            )
        assert sorted(next_population.get_array("id").tolist()) == [1, 10]

    def test_partial_tell_requires_minimum_offspring_rows(self):
        problem = _sphere_problem(2)
        algorithm = ES(3, 6)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]],
            [[0.0], [0.1], [0.2]],
            [1, 2, 3],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(2)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            two = _offspring_from_candidates(
                candidates.extract([0, 1]), problem, f=[[0.5], [0.6]], ids=[10, 11]
            )
            with pytest.raises(ValidationError, match="offspring rows"):
                algorithm.tell(population, two, None, comparator=comparator)
            five = _offspring_from_candidates(
                candidates.extract([0, 1, 2, 3, 4]),
                problem,
                f=[[0.5], [0.6], [0.7], [0.8], [0.9]],
                ids=[10, 11, 12, 13, 14],
            )
            next_population = algorithm.tell(
                population, five, None, comparator=comparator
            )
        assert len(next_population) == 3
        assert set(next_population.get_array("id").tolist()) == {10, 11, 12}

    def test_recombination_uses_exact_rho_distinct_parents(self):
        problem = _sphere_problem(2)
        recombination = _RecordingRecombination()
        algorithm = ES(4, 6, rho=2, recombination=recombination)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [1, 2, 3, 4],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(5)):
            algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )
        x_families = [
            family for family in recombination.families if family.shape[1] == 2
        ]
        assert len(x_families) == 6
        assert len(recombination.families) == 12
        for family in x_families:
            assert family.shape == (2, 2)
            assert len(np.unique(family, axis=0)) == 2

    def test_recombination_with_rho_equal_mu_uses_all_sorted_parents(self):
        problem = _sphere_problem(2)
        recombination = _RecordingRecombination()
        algorithm = ES(3, 5, rho=3, recombination=recombination)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            [[0.0], [1.0], [2.0]],
            [1, 2, 3],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(5)):
            algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )
        expected = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        x_families = [
            family for family in recombination.families if family.shape[1] == 2
        ]
        assert len(x_families) == 5
        assert len(recombination.families) == 10
        for family in x_families:
            np.testing.assert_allclose(family, expected)

    def test_plus_selection_allows_lambda_below_mu(self):
        problem = _sphere_problem(2)
        algorithm = ES(4, 2, survivor_selection=Truncation())
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [1, 2, 3, 4],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(6)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            offspring = _offspring_from_candidates(
                candidates, problem, f=[[0.5], [0.4]], ids=[10, 11]
            )
            next_population = algorithm.tell(
                population, offspring, None, comparator=comparator
            )
        assert len(next_population) == 4
        assert set(next_population.get_array("id").tolist()) == {1, 2, 10, 11}

    def test_covariance_extension_transforms_samples_and_learns(self):
        problem = _sphere_problem(2)
        covariance = _TrackingCovariance()
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            covariance=covariance,
            initial_step=1.0,
        )
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0]],
            [[10.0]],
            [1],
            steps=[[1.0, 1.0]],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(9)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            expected_normal = np.random.default_rng(9).standard_normal((1, 2))
            np.testing.assert_allclose(candidates.get_array("x"), 2.0 * expected_normal)
            offspring = _offspring_from_candidates(
                candidates, problem, f=[[1.0]], ids=[20]
            )
            algorithm.tell(population, offspring, None, comparator=comparator)
        assert covariance.starts == [(2, 1.0)]
        assert covariance.roots == 1
        assert covariance.inverses == 1
        assert len(covariance.learned) == 1
        steps, weights, shift = covariance.learned[0]
        assert steps.shape == (1, 2)
        assert weights.shape == (1,)
        assert weights.sum() == pytest.approx(1.0)
        assert shift.shape == (2,)

    def test_custom_recombination_weights_are_validated_before_use(self):
        class BooleanWeights(Recombination):
            def combine(self, parents, rng=None):
                del rng
                return np.mean(np.asarray(parents, dtype=float), axis=0)

            def weights_for(self, count):
                del count
                return [True, 2]

        class ExtremeWeights(Recombination):
            def combine(self, parents, rng=None):
                del rng
                return np.mean(np.asarray(parents, dtype=float), axis=0)

            def weights_for(self, count):
                del count
                return [1e308, 1e308]

        problem = _sphere_problem(2)
        population = _population(
            problem,
            ES(2, 4, rho=2),
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
        )
        bad = ES(2, 4, rho=2, recombination=BooleanWeights())
        with (
            standalone(bad, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="bool"),
        ):
            bad.ask(population, None, n_offspring=None, comparator=SingleObjective())
        good = ES(2, 4, rho=2, recombination=ExtremeWeights())
        np.testing.assert_allclose(good._weights_for_count(2), [0.5, 0.5])
        with standalone(good, problem=problem, rng=np.random.default_rng(0)):
            candidates = good.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        assert np.all(np.isfinite(candidates.get_array("x")))

    def test_comma_adaptation_uses_offspring_rank_order(self):
        problem = _two_objective_problem()
        covariance = _TrackingCovariance()
        algorithm = ES(
            2,
            3,
            rho=2,
            recombination=WeightedRecombination(),
            step_size=CSAStepSize(),
            covariance=covariance,
            initial_step=1.0,
        )
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 2.0], [1.0, 3.0]],
            [1, 2],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        offspring = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [5.0, 0.0], [9.0, 9.0]],
            [[2.0, 2.0], [3.0, 1.0], [3.0, 3.0]],
            [10, 11, 12],
            steps=[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        )
        comparator = NSGA2()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            next_population = algorithm.tell(
                population, offspring, None, comparator=comparator
            )
        assert next_population.get_array("id").tolist() == [10, 11]
        assert len(covariance.learned) == 1
        steps, _, _ = covariance.learned[0]
        assert steps[0, 0] < steps[1, 0]

    def test_one_fifth_equal_offspring_is_not_a_success(self):
        problem = _sphere_problem(1)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            initial_step=1.0,
        )
        population = _population(
            problem,
            algorithm,
            [[0.0]],
            [[0.0]],
            [1],
            steps=[[1.0]],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            offspring = _offspring_from_candidates(
                candidates, problem, f=[[0.0]], ids=[10]
            )
            algorithm.tell(population, offspring, None, comparator=comparator)
        assert algorithm.step_size.sigma == pytest.approx(0.85)

    def test_default_initial_step_is_three_tenths_of_mean_width(self):
        problem = _sphere_problem(1)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
        )
        population = _population(
            problem,
            algorithm,
            [[0.0]],
            [[0.0]],
            [1],
            steps=[[np.nan]],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )
        np.testing.assert_allclose(
            candidates.get_array("step_size"), np.full((1, 1), 0.3 * 4.0)
        )

    def test_tell_writes_updated_global_step_size_to_survivor_rows(self):
        problem = _sphere_problem(1)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            initial_step=1.0,
        )
        population = _population(
            problem,
            algorithm,
            [[0.0]],
            [[10.0]],
            [1],
            steps=[[1.0]],
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            offspring = _offspring_from_candidates(
                candidates, problem, f=[[1.0]], ids=[10]
            )
            next_population = algorithm.tell(
                population, offspring, None, comparator=comparator
            )
        expected = 1.0 / algorithm.step_size.factor
        assert algorithm.step_size.sigma == pytest.approx(expected)
        np.testing.assert_allclose(
            next_population.get_array("step_size"), np.full((1, 1), expected)
        )

    def test_invalid_component_return_shapes_are_refused(self):
        class BadRecombination(Recombination):
            def combine(self, parents, rng=None):
                del parents, rng
                return np.zeros((3, 3))

        problem = _sphere_problem(2)
        algorithm = ES(2, 4, recombination=BadRecombination())
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
        )
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="shape"),
        ):
            algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )

    def test_start_step_uses_mean_of_parent_row_step_sizes(self):
        problem = _sphere_problem(2)
        algorithm = ES(2, 4, rho=2, step_size=CSAStepSize())
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[0.2, 0.2], [0.8, 0.8]],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        assert algorithm.step_size.sigma == pytest.approx(0.5)

    def test_ask_refuses_too_few_parent_rows_for_rho(self):
        problem = _sphere_problem(2)
        algorithm = ES(3, 9, rho=3)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
        )
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="lower rho or mu"),
        ):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )

    def test_ask_uses_initial_step_without_step_size_column_and_refuses_bad_shape(
        self,
    ):
        problem = _sphere_problem(2)
        attributes = [
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, ()),
            PopulationAttribute("id", np.int64, (), -1),
        ]
        population = Population(attributes, init_capacity=2)
        population._extend_internal(
            {
                "x": np.zeros((2, 2)),
                "f": np.zeros((2, 1)),
                "g": np.zeros((2, 0)),
                "cv": np.zeros(2),
                "id": np.array([1, 2], dtype=np.int64),
            },
            preserve_ids=True,
        )
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            initial_step=0.75,
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        np.testing.assert_allclose(
            candidates.get_array("step_size"), np.full((1, 2), 0.75)
        )

        wrong = Population(
            [
                *attributes,
                PopulationAttribute("step_size", np.float64, (3,), np.nan),
            ],
            init_capacity=2,
        )
        wrong._extend_internal(
            {
                "x": np.zeros((2, 2)),
                "f": np.zeros((2, 1)),
                "g": np.zeros((2, 0)),
                "cv": np.zeros(2),
                "id": np.array([1, 2], dtype=np.int64),
                "step_size": np.ones((2, 3)),
            },
            preserve_ids=True,
        )
        algorithm = ES(2, 4, initial_step=1.0)
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="population column 'step_size'"),
        ):
            algorithm.ask(wrong, None, n_offspring=None, comparator=SingleObjective())

    def test_ask_refuses_nan_recombination_and_wrong_covariance_transform(self):
        class NanRecombination(Recombination):
            def combine(self, parents, rng=None):
                del rng
                return np.full(np.asarray(parents).shape[1], np.nan)

        class WrongCovariance(Covariance):
            def start(self, dim, mu_eff):
                del dim, mu_eff

            def root(self):
                return np.eye(3)

            def inverse(self):
                return np.eye(2)

            def learn(self, steps, weights, shift, *, mu_eff=None, h_sigma=1.0):
                del steps, weights, shift, mu_eff, h_sigma

        problem = _sphere_problem(2)
        population = _population(
            problem,
            ES(2, 4, rho=2),
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        bad_recombination = ES(
            2, 4, rho=2, recombination=NanRecombination(), initial_step=1.0
        )
        with (
            standalone(
                bad_recombination, problem=problem, rng=np.random.default_rng(0)
            ),
            pytest.raises(ValidationError, match="non-finite"),
        ):
            bad_recombination.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        bad_covariance = ES(
            2,
            4,
            rho=2,
            covariance=WrongCovariance(),
            initial_step=1.0,
        )
        with (
            standalone(bad_covariance, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="expected a finite"),
        ):
            bad_covariance.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )

    def test_ask_refuses_invalid_step_size_component_outputs(self):
        class BadStepSize(StepSize):
            uses_parent_steps = True

            def __init__(self, mode: str) -> None:
                self.mode = mode

            def start(self, dim, mu_eff, initial_step):
                del dim, mu_eff, initial_step

            def parent_steps(self, parent_steps):
                array = np.asarray(parent_steps, dtype=float)
                if self.mode == "parent_shape":
                    return array[:, 0]
                if self.mode == "no_columns":
                    return array[:, :0]
                return array

            def propose(self, parent_steps, n_offspring, dim, rng=None):
                del parent_steps, rng
                if self.mode == "propose_shape":
                    return np.ones((n_offspring, dim + 1))
                if self.mode == "propose_zero":
                    return np.zeros((n_offspring, dim))
                return np.ones((n_offspring, dim))

            def learn(self, step=None, success=None, mu_eff=None):
                del step, success, mu_eff

        problem = _sphere_problem(2)
        for mode, message in (
            ("parent_shape", r"parent_steps\(\) returned shape"),
            ("no_columns", "no step-size columns"),
            ("propose_shape", r"propose\(\) returned shape"),
            ("propose_zero", "non-finite or non-positive"),
        ):
            algorithm = ES(2, 4, rho=2, step_size=BadStepSize(mode), initial_step=1.0)
            population = _population(
                problem,
                algorithm,
                [[0.0, 0.0], [1.0, 1.0]],
                [[0.0], [1.0]],
                [1, 2],
                steps=[[1.0, 1.0], [1.0, 1.0]],
            )
            with (
                standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
                pytest.raises(ValidationError, match=message),
            ):
                algorithm.ask(
                    population, None, n_offspring=None, comparator=SingleObjective()
                )

    def test_ask_returns_empty_candidates_for_empty_population(self):
        problem = _sphere_problem(2)
        algorithm = ES(2, 4)
        population = _population(
            problem,
            algorithm,
            np.empty((0, 2)),
            np.empty((0, 1)),
            [],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        assert len(candidates) == 0
        assert candidates.get_array("step_size").shape == (0, 2)

    def test_tell_from_empty_parent_population_and_short_plus_pool(self):
        problem = _sphere_problem(2)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            initial_step=1.0,
        )
        empty = _population(problem, algorithm, np.empty((0, 2)), np.empty((0, 1)), [])
        offspring = _population(
            problem,
            algorithm,
            [[0.0, 0.0]],
            [[0.0]],
            [10],
            steps=[[1.0, 1.0]],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            next_population = algorithm.tell(
                empty, offspring, None, comparator=SingleObjective()
            )
        assert next_population.get_array("id").tolist() == [10]

        short = ES(4, 2, survivor_selection=Truncation(), initial_step=1.0)
        short_empty = _population(
            problem, short, np.empty((0, 2)), np.empty((0, 1)), []
        )
        short_offspring = _population(
            problem,
            short,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [10, 11],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        with (
            standalone(short, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="selection pool"),
        ):
            short.tell(short_empty, short_offspring, None, comparator=SingleObjective())

    def test_tell_refuses_invalid_survivor_indices(self):
        class BadSelection(SurvivorSelection):
            def __init__(self, result) -> None:
                self.result = result

            def select(
                self,
                pool,
                n_survivors,
                rng=None,
                *,
                first_child=None,
                comparator,
            ):
                del pool, n_survivors, rng, first_child, comparator
                return np.asarray(self.result, dtype=np.int64)

        problem = _sphere_problem(2)
        for result, message in (
            ([0], "row indices"),
            ([0, 99], "out-of-range"),
        ):
            algorithm = ES(
                2,
                4,
                survivor_selection=BadSelection(result),
                initial_step=1.0,
            )
            population = _population(
                problem,
                algorithm,
                [[0.0, 0.0], [1.0, 1.0]],
                [[0.0], [1.0]],
                [1, 2],
                steps=[[1.0, 1.0], [1.0, 1.0]],
            )
            offspring = _population(
                problem,
                algorithm,
                [[2.0, 2.0], [3.0, 3.0]],
                [[2.0], [3.0]],
                [10, 11],
                steps=[[1.0, 1.0], [1.0, 1.0]],
            )
            with (
                standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
                pytest.raises(ValidationError, match=message),
            ):
                algorithm.tell(
                    population, offspring, None, comparator=SingleObjective()
                )

    def test_covariance_stall_coefficient_validates_h_sigma(self):
        class BadStep(SelfAdaptationStepSize):
            def __init__(self, value) -> None:
                super().__init__()
                self.value = value

            def h_sigma(self):
                return self.value

        problem = _sphere_problem(2)
        for value in ("bad", 2.0):
            algorithm = ES(2, 4, step_size=BadStep(value), initial_step=1.0)
            with (
                standalone(algorithm, problem=problem),
                pytest.raises(ValidationError, match="h_sigma"),
            ):
                algorithm._covariance_stall_coefficient()

    def test_weight_shape_and_missing_covariance_matrix_are_refused(self):
        class WrongWeightShape(Recombination):
            def combine(self, parents, rng=None):
                del rng
                return np.mean(np.asarray(parents), axis=0)

            def weights_for(self, count):
                del count
                return [1.0, 2.0, 3.0]

        problem = _sphere_problem(2)
        algorithm = ES(2, 4, rho=2, recombination=WrongWeightShape(), initial_step=1.0)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match=r"weights_for\(\) must return 2"),
        ):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        plain = ES(2, 4)
        with pytest.raises(ConfigurationError, match="no covariance"):
            plain._covariance_matrix(np.eye(2), 2, "root")


class TestOffspringTruncation:
    def test_comma_selection_ranks_offspring_without_parents(self):
        problem = _two_objective_problem()
        algorithm = ES(2, 3)
        pool = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            [[0.0, 2.0], [1.0, 3.0], [2.0, 2.0], [3.0, 1.0]],
            [1, 2, 3, 4],
        )
        selection = OffspringTruncation()
        assert selection.select(
            pool, 1, first_child=1, comparator=NSGA2()
        ).tolist() == [1]
        assert selection.select(
            pool, 2, first_child=1, comparator=NSGA2()
        ).tolist() == [1, 3]

    def test_selects_only_offspring_rows_in_rank_order(self):
        problem = _sphere_problem(2)
        algorithm = ES(2, 3)
        pool = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
            [[0.0], [1.0], [3.0], [1.0], [2.0]],
            [1, 2, 3, 4, 5],
        )
        selected = OffspringTruncation().select(
            pool, 2, first_child=2, comparator=SingleObjective()
        )
        assert selected.tolist() == [3, 4]

    def test_refuses_missing_boundary_and_short_offspring_pool(self):
        problem = _sphere_problem(2)
        algorithm = ES(2, 3)
        pool = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            [[0.0], [1.0], [2.0]],
            [1, 2, 3],
        )
        selection = OffspringTruncation()
        with pytest.raises(ValidationError, match="first_child"):
            selection.select(pool, 1, comparator=SingleObjective())
        with pytest.raises(ValidationError, match="first_child"):
            selection.select(pool, 1, first_child=4, comparator=SingleObjective())
        with pytest.raises(ValidationError, match="offspring"):
            selection.select(pool, 2, first_child=2, comparator=SingleObjective())


class TestESRuntime:
    def test_csa_runs_and_adapts_on_sphere(self, checked_runtime):
        problem = _sphere_problem(3)
        algorithm = ES(
            4,
            10,
            rho=4,
            recombination=WeightedRecombination(),
            step_size=CSAStepSize(),
        )
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(10, 6),
            termination=max_fe(120),
        )
        with checked_runtime(optimizer, seed=7) as runtime:
            runtime.run()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert result.fe > 0
        assert np.all(np.isfinite(result.x))
        assert placed.step_size.path is not None
        assert np.any(placed.step_size.path != 0.0)
        assert placed.step_size.sigma is not None
        assert placed.step_size.sigma > 0.0

    def test_one_fifth_runs_with_plus_selection(self, checked_runtime):
        problem = _sphere_problem(2)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
        )
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(4, 4),
            termination=max_fe(80),
        )
        with checked_runtime(optimizer, seed=5) as runtime:
            runtime.run()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert result.fe > 0
        assert placed.step_size.sigma is not None
        assert placed.step_size.sigma > 0.0

    def test_runtime_supports_maximize_and_constraints(self, checked_runtime):
        maximize = Problem(
            lambda x: 1.0 - float(np.asarray(x, dtype=float)[0] ** 2),
            dim=1,
            n_obj=1,
            direction=np.array([1.0]),
            lb=[-2.0],
            ub=[2.0],
        )
        with checked_runtime(
            Optimizer(
                maximize,
                strategy=Direct(algorithm=ES(3, 9)),
                initializer=LHS(8, 6),
                termination=max_fe(80),
            ),
            seed=2,
        ) as runtime:
            runtime.run()
            result = runtime.result()
        assert result.feasible
        assert float(np.ravel(result.f)[0]) > 0.9

        constrained = Problem(
            lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[
                InequalityConstraint(
                    lambda x: float(np.asarray(x, dtype=float)[0])
                    + float(np.asarray(x, dtype=float)[1])
                    - 0.5
                )
            ],
        )
        with checked_runtime(
            Optimizer(
                constrained,
                strategy=Direct(algorithm=ES(3, 9)),
                initializer=LHS(8, 6),
                termination=max_fe(80),
            ),
            seed=3,
        ) as runtime:
            runtime.run()
            constrained_result = runtime.result()
        assert constrained_result.feasible
        assert float(np.ravel(constrained_result.f)[0]) < 0.5

    def test_integer_output_uses_existing_rounding(self, checked_runtime):
        evaluated: list[np.ndarray] = []

        def objective(x):
            row = np.asarray(x, dtype=float)
            evaluated.append(row.copy())
            return float(np.sum(row**2))

        problem = Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[
                ContinuousVariable(-2.0, 2.0),
                IntegerVariable(-2, 2),
            ],
        )
        with checked_runtime(
            Optimizer(
                problem,
                strategy=Direct(algorithm=ES(3, 9)),
                initializer=LHS(8, 6),
                termination=max_fe(40),
            ),
            seed=4,
        ) as runtime:
            runtime.run()
            result = runtime.result()
        assert evaluated
        assert all(row[1] == round(row[1]) for row in evaluated)
        assert result.x[1] == round(result.x[1])

    def test_runtime_size_parameters_update_and_reject_invalid_combinations(
        self, checked_runtime
    ):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=ES(3, 6)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=11, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            runtime.request(SetParameter("strategy.algorithm", "lam", 9))
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            assert algorithm.lam == 9
            runtime.request(SetParameter("strategy.algorithm", "lam", 3))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert algorithm.lam == 9
            runtime.request(SetParameter("strategy.algorithm", "mu", 4))
            runtime.step()
            assert algorithm.mu == 4

    def test_rho_equal_mu_rejects_mu_change_at_runtime(self, checked_runtime):
        problem = sphere_problem_bounded_by_five()
        algorithm = ES(4, 8, rho=4)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=12, on_rejection="stop") as runtime:
            runtime.step()
            runtime.request(SetParameter("strategy.algorithm", "mu", 5))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.strategy.algorithm.mu == 4

    def test_runtime_rejects_incompatible_component_replacements_atomically(
        self, checked_runtime
    ):
        problem = sphere_problem_bounded_by_five()
        algorithm = ES(
            3,
            6,
            rho=3,
            recombination=WeightedRecombination(),
            step_size=CSAStepSize(),
        )
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=13, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            placed = runtime.optimizer.strategy.algorithm
            old_step_size = placed.step_size
            old_sigma = placed.step_size.sigma
            old_path = placed.step_size.path.copy()
            runtime.request(
                ReplaceComponent("strategy.algorithm.step_size", OneFifthStepSize())
            )
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.strategy.algorithm.step_size is old_step_size
            assert placed.step_size.sigma == old_sigma
            np.testing.assert_allclose(placed.step_size.path, old_path)
            old_recombination = placed.recombination
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.recombination",
                    WeightedRecombination(weights=[1.0, 2.0]),
                )
            )
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert (
                runtime.optimizer.strategy.algorithm.recombination is old_recombination
            )
            status = runtime.step()
            assert status.name == "ADVANCED"

    def test_replacing_step_size_without_transition_starts_from_current_step(
        self, checked_runtime
    ):
        problem = _sphere_problem(4)
        algorithm = ES(
            1,
            1,
            survivor_selection=Truncation(),
            step_size=OneFifthStepSize(),
            initial_step=0.5,
        )
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(4, 4),
            termination=max_gen(20),
        )
        with checked_runtime(optimizer, seed=3, on_rejection="stop") as runtime:
            runtime.step()
            old_step = runtime.optimizer.strategy.algorithm.step_size
            for _ in range(10):
                runtime.step()
                old_step = runtime.optimizer.strategy.algorithm.step_size
                if abs(float(old_step.sigma) - 0.5) > 1e-12:
                    break
            assert abs(float(old_step.sigma) - 0.5) > 1e-12
            runtime.request(
                ReplaceComponent("strategy.algorithm.step_size", OneFifthStepSize())
            )
            runtime.step()
            expected = float(old_step.sigma)
            runtime.step()
            new_step = runtime.optimizer.strategy.algorithm.step_size
            assert new_step is not old_step
            assert new_step.sigma == pytest.approx(expected)
            assert abs(float(new_step.sigma) - 0.5) > 1e-12

    def test_csa_and_dominant_recombination_are_refused(self):
        with pytest.raises(ConfigurationError, match="DominantRecombination"):
            ES(
                4,
                8,
                rho=4,
                recombination=DominantRecombination(),
                step_size=CSAStepSize(),
            )
        algorithm = ES(4, 8, rho=4, recombination=DominantRecombination())
        algorithm.step_size = CSAStepSize()
        with pytest.raises(ValidationError, match="DominantRecombination"):
            algorithm._validate_for_dimension(2)

    def test_covariance_and_dominant_recombination_are_refused(self):
        with pytest.raises(ConfigurationError, match="DominantRecombination"):
            ES(
                4,
                8,
                rho=4,
                recombination=DominantRecombination(),
                covariance=FullCovariance(),
            )
        with pytest.raises(ConfigurationError, match="DominantRecombination"):
            CMAES(lam=8, recombination=DominantRecombination())
        algorithm = ES(4, 8, rho=4, recombination=DominantRecombination())
        algorithm.covariance = FullCovariance()
        with pytest.raises(ValidationError, match="DominantRecombination"):
            algorithm._validate_for_dimension(2)

    def test_live_covariance_and_dominant_recombination_are_rejected_atomically(
        self, checked_runtime
    ):
        problem = sphere_problem_bounded_by_five()
        cases = (
            (
                ES(4, 8, rho=4, recombination=DominantRecombination()),
                "strategy.algorithm.covariance",
                FullCovariance(),
            ),
            (
                ES(4, 8, rho=4, covariance=FullCovariance()),
                "strategy.algorithm.recombination",
                DominantRecombination(),
            ),
            (
                CMAES(lam=8),
                "strategy.algorithm.recombination",
                DominantRecombination(),
            ),
        )
        for algorithm, position, replacement in cases:
            optimizer = Optimizer(
                problem.derive(),
                strategy=Direct(algorithm=algorithm),
                initializer=LHS(8, 6),
                termination=max_gen(8),
            )
            with checked_runtime(optimizer, seed=4, on_rejection="stop") as runtime:
                runtime.step()
                runtime.step()
                old_components = (
                    runtime.optimizer.strategy.algorithm.covariance,
                    runtime.optimizer.strategy.algorithm.recombination,
                )
                runtime.request(ReplaceComponent(position, replacement))
                with pytest.raises(ReplacementRejectedError):
                    runtime.step()
                placed = runtime.optimizer.strategy.algorithm
                assert placed.covariance is old_components[0]
                assert placed.recombination is old_components[1]
                status = runtime.step()
                assert status.name == "ADVANCED"

    def test_es_and_cmaes_run_in_islands_without_warnings(self, checked_runtime):
        problem = _sphere_problem(4)
        for make_algorithm in (lambda: ES(3, 9), lambda: CMAES(lam=8)):
            islands = [
                Optimizer(
                    problem.derive(),
                    strategy=Direct(algorithm=make_algorithm()),
                    initializer=LHS(10, 10),
                    termination=max_gen(8),
                )
                for _ in range(3)
            ]
            root = Islands(islands, problem=problem)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with checked_runtime(root, seed=3) as runtime:
                    runtime.run()
            assert [str(item.message) for item in caught] == []

    def test_multi_objective_problem_is_refused_before_running(self):
        problem = _two_objective_problem()
        for algorithm in (ES(2, 4), CMAES(lam=4)):
            optimizer = Optimizer(
                problem,
                strategy=Direct(algorithm=algorithm),
                initializer=LHS(4, 4),
                termination=max_gen(2),
            )
            with pytest.raises(ConfigurationError, match="one objective"):
                optimizer.create_runtime(seed=0)

    @pytest.mark.parametrize("policy", ("continue", "stop"))
    def test_live_replacement_requiring_more_parents_is_rejected_atomically(
        self, checked_runtime, policy
    ):
        problem = sphere_problem_bounded_by_five()
        algorithm = ES(3, 9)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=1, on_rejection=policy) as runtime:
            runtime.step()
            runtime.step()
            runtime.request(ReplaceComponent("strategy.algorithm", CMAES(lam=8)))
            if policy == "stop":
                with pytest.raises(ReplacementRejectedError):
                    runtime.step()
            else:
                with pytest.warns(RuntimeWarning, match="refused a change"):
                    runtime.step()
            placed = runtime.optimizer.strategy.algorithm
            assert type(placed) is ES
            assert (placed.mu, placed.lam, placed.rho) == (3, 9, 1)
            status = runtime.step()
            assert status.name == "ADVANCED"

    def test_pre_selection_requires_enough_offspring_rows_or_fallback(
        self, checked_runtime
    ):
        problem = _sphere_problem(2)

        def optimizer(feedback=None):
            return Optimizer(
                problem,
                strategy=PreSelection(
                    6,
                    2,
                    algorithm=CMAES(6),
                    surrogate_manager=Global(_ConstantRegression(-1.0)),
                    acquisition=MeanPrediction(),
                    feedback=feedback,
                ),
                initializer=LHS(6, 4),
                termination=max_gen(4),
            )

        with checked_runtime(optimizer(), seed=14, on_rejection="stop") as runtime:
            runtime.step()
            with pytest.raises(ValidationError, match="offspring rows"):
                runtime.step()

        with checked_runtime(
            optimizer(ComparatorWorstFallback()), seed=14, on_rejection="stop"
        ) as runtime:
            runtime.step()
            status = runtime.step()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert status.name == "ADVANCED"
        assert result.fe > 6
        assert np.any(result.population.get_array("objective_source") != 0)
        assert placed.step_size.path is not None
        assert placed.step_size._generation >= 1

    def test_individual_and_generation_based_strategies_feed_es_rows(
        self, checked_runtime
    ):
        problem = _sphere_problem(2)
        individual = Optimizer(
            problem,
            strategy=IndividualBased(
                0.33,
                algorithm=CMAES(6),
                surrogate_manager=Global(_ConstantRegression(-1.0)),
                acquisition=MeanPrediction(),
            ),
            initializer=LHS(6, 4),
            termination=max_gen(4),
        )
        with checked_runtime(individual, seed=15, on_rejection="stop") as runtime:
            runtime.step()
            status = runtime.step()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert status.name == "ADVANCED"
        assert result.fe > 6
        assert np.any(result.population.get_array("objective_source") != 0)
        assert placed.step_size.path is not None
        assert np.any(placed.step_size.path != 0.0)

        generation = Optimizer(
            problem,
            strategy=GenerationBased(
                2,
                algorithm=CMAES(6),
                surrogate_manager=Global(_ConstantRegression(-1.0)),
                acquisition=MeanPrediction(),
            ),
            initializer=LHS(6, 4),
            termination=max_gen(3),
        )
        with checked_runtime(generation, seed=15, on_rejection="stop") as runtime:
            runtime.step()
            status = runtime.step()
            placed = runtime.optimizer.strategy.algorithm
        assert status.name == "ADVANCED"
        assert placed.step_size.path is not None
        assert placed.step_size._generation >= 2

    def test_plus_strategy_allows_lambda_below_mu(self, checked_runtime):
        problem = _sphere_problem(2)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=ES(4, 2, survivor_selection=Truncation())),
            initializer=LHS(4, 4),
            termination=max_gen(4),
        )
        with checked_runtime(optimizer, seed=16, on_rejection="stop") as runtime:
            runtime.run()
            result = runtime.result()
        assert result.fe > 0
        assert len(result.population) == 4

    def test_transition_started_custom_parts_are_not_restarted(self, checked_runtime):
        class CustomStepSize(StepSize):
            uses_parent_steps = False

            def __init__(self) -> None:
                self.starts: list[float] = []
                self.s = 0.0

            def start(self, dim, mu_eff, initial_step):
                del dim, mu_eff
                self.starts.append(float(initial_step))
                self.s = float(initial_step)

            def propose(self, parent_steps, n_offspring, dim, rng=None):
                del parent_steps, rng
                return np.full((n_offspring, dim), self.s)

            def learn(self, step=None, success=None, mu_eff=None):
                del step, success, mu_eff

            def current_step_size(self):
                return self.s

        class CustomCovariance(Covariance):
            def __init__(self) -> None:
                self.starts: list[int] = []
                self.C = np.eye(2)

            def start(self, dim, mu_eff):
                del mu_eff
                self.starts.append(int(dim))
                self.C = np.eye(dim)

            def root(self):
                return self.C.copy()

            def inverse(self):
                return np.linalg.inv(self.C)

            def learn(self, steps, weights, shift, *, mu_eff=None, h_sigma=1.0):
                del steps, weights, shift, mu_eff, h_sigma

        problem = _sphere_problem(4)

        def carry_step(transition):
            transition.incoming.start(4, 4.0, 0.25)
            transition.incoming.s = 0.125

        def carry_covariance(transition):
            transition.incoming.start(4, 4.0)
            transition.incoming.C = 7.0 * np.eye(4)

        optimizer = Optimizer(
            problem,
            strategy=Direct(
                algorithm=ES(
                    4, 10, rho=4, step_size=CSAStepSize(), covariance=FullCovariance()
                )
            ),
            initializer=LHS(8, 8),
            termination=max_gen(6),
        )
        with checked_runtime(optimizer, seed=2, on_rejection="stop") as runtime:
            for _ in range(2):
                runtime.step()
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.step_size",
                    CustomStepSize(),
                    transition=Transition.from_function(carry_step),
                )
            )
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.covariance",
                    CustomCovariance(),
                    transition=Transition.from_function(carry_covariance),
                )
            )
            for _ in range(2):
                runtime.step()
            placed = runtime.optimizer.strategy.algorithm
        assert placed.step_size.starts == [0.25]
        assert placed.step_size.s == pytest.approx(0.125)
        assert placed.covariance.starts == [4]
        np.testing.assert_allclose(placed.covariance.C, 7.0 * np.eye(4))

    def test_replacing_algorithm_uses_explicit_initial_step_or_current_rows(
        self, checked_runtime
    ):
        class RecordingStepSize(StepSize):
            uses_parent_steps = False

            def __init__(self) -> None:
                self.started_from: float | None = None
                self.s = 0.0

            def start(self, dim, mu_eff, initial_step):
                del dim, mu_eff
                self.started_from = float(initial_step)
                self.s = float(initial_step)

            def propose(self, parent_steps, n_offspring, dim, rng=None):
                del parent_steps, rng
                return np.full((n_offspring, dim), self.s)

            def learn(self, step=None, success=None, mu_eff=None):
                del step, success, mu_eff

            def current_step_size(self):
                return self.s

        problem = _sphere_problem(4)

        def run(replacement_initial_step):
            optimizer = Optimizer(
                problem,
                strategy=Direct(algorithm=ES(2, 4, rho=2, step_size=CSAStepSize())),
                initializer=LHS(8, 8),
                termination=max_gen(8),
            )
            with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
                for _ in range(3):
                    runtime.step()
                old_sigma = float(runtime.optimizer.strategy.algorithm.step_size.sigma)
                runtime.request(
                    ReplaceComponent(
                        "strategy.algorithm",
                        ES(
                            2,
                            4,
                            rho=2,
                            step_size=RecordingStepSize(),
                            initial_step=replacement_initial_step,
                        ),
                    )
                )
                runtime.step()
                placed = runtime.optimizer.strategy.algorithm
                return old_sigma, placed.step_size.started_from

        old_sigma, explicit_start = run(2.0)
        assert explicit_start == pytest.approx(2.0)
        assert abs(old_sigma - 2.0) > 1e-6
        old_sigma, current_start = run(None)
        assert current_start == pytest.approx(old_sigma)

    def test_live_covariance_with_rho_below_mu_is_rejected_atomically(
        self, checked_runtime
    ):
        problem = _sphere_problem(4)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=ES(2, 4, rho=1)),
            initializer=LHS(4, 4),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=3, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            placed = runtime.optimizer.strategy.algorithm
            assert placed.covariance is None
            runtime.request(
                ReplaceComponent("strategy.algorithm.covariance", FullCovariance())
            )
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.strategy.algorithm.covariance is None
            status = runtime.step()
            assert status.name == "ADVANCED"

    def test_multi_objective_refusal_advises_ga_with_nsga2(self):
        problem = _two_objective_problem()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=ES(2, 4)),
            initializer=LHS(4, 4),
            termination=max_gen(2),
        )
        resolutions = [
            resolution
            for diagnostic in optimizer.diagnose()
            for resolution in diagnostic.resolutions
        ]
        assert any(
            "algorithm.GA" in text and "comparator.NSGA2()" in text
            for text in resolutions
        )
        assert not any("algorithm.NSGA2" in text for text in resolutions)


class TestESConfigurationAndExports:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("algorithm.ES", ES),
            ("algorithm.es.IntermediateRecombination", IntermediateRecombination),
            ("algorithm.es.WeightedRecombination", WeightedRecombination),
            ("algorithm.es.DominantRecombination", DominantRecombination),
            ("algorithm.es.SelfAdaptationStepSize", SelfAdaptationStepSize),
            ("algorithm.es.OneFifthStepSize", OneFifthStepSize),
            ("algorithm.es.CSAStepSize", CSAStepSize),
            ("survivor_selection.OffspringTruncation", OffspringTruncation),
        ],
    )
    def test_registry_names_resolve(self, name, expected):
        from saealib import registry as registry_module

        assert name in registry_module._BUILTIN_REGISTRY
        assert get(name) is expected

    @pytest.mark.parametrize(
        "algorithm",
        [
            ES(3, 9),
            ES(
                2,
                5,
                rho=2,
                survivor_selection=Truncation(),
                recombination=WeightedRecombination(weights=[1.0, 2.0]),
                step_size=SelfAdaptationStepSize(per_variable=True),
                initial_step=0.25,
            ),
            ES(
                4,
                8,
                rho=4,
                recombination=WeightedRecombination(),
                step_size=CSAStepSize(),
            ),
            ES(
                1,
                1,
                survivor_selection=Truncation(),
                recombination=DominantRecombination(),
                step_size=OneFifthStepSize(),
            ),
        ],
    )
    def test_registry_spec_roundtrip_preserves_settings(self, algorithm):
        rebuilt = build(to_spec(algorithm))
        assert type(rebuilt) is ES
        assert (rebuilt.mu, rebuilt.lam, rebuilt.rho) == (
            algorithm.mu,
            algorithm.lam,
            algorithm.rho,
        )
        assert type(rebuilt.survivor_selection) is type(algorithm.survivor_selection)
        assert type(rebuilt.recombination) is type(algorithm.recombination)
        assert type(rebuilt.step_size) is type(algorithm.step_size)
        assert type(rebuilt.covariance) is type(algorithm.covariance)
        assert rebuilt.initial_step == algorithm.initial_step
        if isinstance(rebuilt.step_size, SelfAdaptationStepSize):
            assert rebuilt.step_size.per_variable == algorithm.step_size.per_variable
        if isinstance(rebuilt.recombination, WeightedRecombination):
            if algorithm.recombination.weights is None:
                assert rebuilt.recombination.weights is None
            else:
                np.testing.assert_allclose(
                    rebuilt.recombination.weights, algorithm.recombination.weights
                )

    def test_capture_configuration_roundtrip_for_explicit_components(self):
        algorithm = ES(
            2,
            5,
            rho=2,
            survivor_selection=Truncation(),
            recombination=WeightedRecombination(weights=[1.0, 2.0]),
            step_size=SelfAdaptationStepSize(per_variable=True),
            initial_step=0.25,
        )
        configuration = capture_configuration(build_tree(algorithm))
        rebuilt = build_from_spec(configuration.to_spec())
        assert type(rebuilt) is ES
        assert (rebuilt.mu, rebuilt.lam, rebuilt.rho) == (2, 5, 2)
        assert type(rebuilt.survivor_selection) is Truncation
        assert isinstance(rebuilt.recombination, WeightedRecombination)
        assert isinstance(rebuilt.step_size, SelfAdaptationStepSize)
        assert rebuilt.step_size.per_variable is True
        assert rebuilt.initial_step == pytest.approx(0.25)

    def test_components_copy_and_pickle(self):
        algorithm = ES(2, 5, rho=2, recombination=WeightedRecombination([1.0, 2.0]))
        for duplicate in (
            copy.copy(algorithm),
            copy.deepcopy(algorithm),
            pickle.loads(pickle.dumps(algorithm)),
        ):
            assert type(duplicate) is ES
            assert (duplicate.mu, duplicate.lam, duplicate.rho) == (2, 5, 2)
