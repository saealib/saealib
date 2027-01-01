"""Covariance adaptation, CMA-ES defaults, formulas, and runtime integration."""

from __future__ import annotations

import copy
import math
import pickle
from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

import saealib as sl
from saealib import (
    CategoricalVariable,
    ConfigurationError,
    ContinuousVariable,
    IntegerVariable,
    Optimizer,
    Problem,
    SetParameter,
    ValidationError,
    max_fe,
    max_gen,
)
from saealib.algorithm import CMAES
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    DiagonalCovariance,
    FullCovariance,
    WeightedRecombination,
)
from saealib.comparator import SingleObjective
from saealib.component import standalone
from saealib.exceptions import ReplacementRejectedError
from saealib.initializer import LHS
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct
from saealib.survivor_selection import OffspringTruncation


def _sphere_problem(dim: int = 2) -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * dim,
        ub=[2.0] * dim,
    )


def _population(
    problem: Problem,
    algorithm: CMAES,
    xs: Any,
    fs: Any,
    ids: Any,
    *,
    steps: Any,
) -> Population:
    x = np.asarray(xs, dtype=float)
    n = len(x)
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
        *algorithm.get_required_attrs(problem),
    ]
    population = Population(attrs, init_capacity=n)
    population._extend_internal(
        {
            "x": x,
            "f": np.asarray(fs, dtype=float).reshape(n, problem.n_obj),
            "g": np.zeros((n, problem.n_constraints)),
            "cv": np.zeros(n),
            "id": np.asarray(ids, dtype=np.int64),
            "step_size": np.asarray(steps, dtype=float),
        },
        preserve_ids=True,
    )
    return population


def _offspring_from_candidates(
    candidates: Population,
    problem: Problem,
    *,
    f: Any,
    ids: Any,
) -> Population:
    n = len(candidates)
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
            "x": np.asarray(candidates.get_array("x"), dtype=float),
            "f": np.asarray(f, dtype=float).reshape(n, problem.n_obj),
            "g": np.zeros((n, problem.n_constraints)),
            "cv": np.zeros(n),
            "id": np.asarray(ids, dtype=np.int64),
            "step_size": np.asarray(candidates.get_array("step_size"), dtype=float),
        },
        preserve_ids=True,
    )
    return offspring


def _constants(dim: int, mu_eff: float) -> tuple[float, float, float]:
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(
        1.0 - c1,
        2.0 * (0.25 + mu_eff + 1.0 / mu_eff - 2.0) / ((dim + 2.0) ** 2 + mu_eff),
    )
    return cc, c1, cmu


class _RecordingCovariance(Covariance):
    def __init__(self) -> None:
        self.dim = 0
        self.learned: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def start(self, dim: int, mu_eff: float) -> None:
        del mu_eff
        self.dim = int(dim)

    def root(self) -> np.ndarray:
        return np.eye(self.dim)

    def inverse(self) -> np.ndarray:
        return np.eye(self.dim)

    def learn(
        self,
        steps: np.ndarray,
        weights: np.ndarray,
        shift: np.ndarray,
    ) -> None:
        self.learned.append(
            (
                np.asarray(steps, dtype=float).copy(),
                np.asarray(weights, dtype=float).copy(),
                np.asarray(shift, dtype=float).copy(),
            )
        )


class TestCovarianceComponents:
    def test_diagonal_update_matches_equations(self):
        dim = 2
        mu_eff = 2.0
        covariance = DiagonalCovariance()
        covariance.start(dim, mu_eff)
        np.testing.assert_allclose(covariance.root(), np.eye(dim))
        np.testing.assert_allclose(covariance.inverse(), np.eye(dim))
        steps = np.array([[0.4, -0.2], [0.8, 0.5], [-0.2, 0.3]])
        weights = np.array([0.5, 0.3, 0.2])
        shift = weights @ steps
        cc, c1, cmu = _constants(dim, mu_eff)
        path = math.sqrt(cc * (2.0 - cc) * mu_eff) * shift
        variances = (
            (1.0 - c1 - cmu) * np.ones(dim)
            + c1 * path * path
            + cmu * (weights @ (steps * steps))
        )
        covariance.learn(steps, weights, shift)
        np.testing.assert_allclose(covariance.root(), np.diag(np.sqrt(variances)))
        np.testing.assert_allclose(
            covariance.inverse(), np.diag(1.0 / np.sqrt(variances))
        )
        np.testing.assert_allclose(
            covariance.root() @ covariance.inverse(), np.eye(dim)
        )

    def test_diagonal_update_ignores_off_diagonal_products(self):
        dim = 2
        covariance = DiagonalCovariance()
        covariance.start(dim, 2.0)
        steps = np.array([[1.0, -1.0], [1.0, 1.0]])
        weights = np.array([0.5, 0.5])
        shift = weights @ steps
        cc, c1, cmu = _constants(dim, 2.0)
        path = math.sqrt(cc * (2.0 - cc) * 2.0) * shift
        expected = (
            (1.0 - c1 - cmu) * np.ones(dim)
            + c1 * path * path
            + cmu * (weights @ (steps * steps))
        )
        covariance.learn(steps, weights, shift)
        root = covariance.root()
        assert root[0, 1] == 0.0
        assert root[1, 0] == 0.0
        np.testing.assert_allclose(np.diag(root), np.sqrt(expected))

    def test_full_update_matches_equations_and_eigendecomposition(self):
        dim = 2
        mu_eff = 2.0
        covariance = FullCovariance()
        covariance.start(dim, mu_eff)
        np.testing.assert_allclose(covariance.root(), np.eye(dim))
        np.testing.assert_allclose(covariance.inverse(), np.eye(dim))
        steps = np.array([[0.4, -0.2], [0.8, 0.5], [-0.2, 0.3]])
        weights = np.array([0.5, 0.3, 0.2])
        shift = weights @ steps
        cc, c1, cmu = _constants(dim, mu_eff)
        path = math.sqrt(cc * (2.0 - cc) * mu_eff) * shift
        expected = (
            (1.0 - c1 - cmu) * np.eye(dim)
            + c1 * np.outer(path, path)
            + cmu * (weights[:, None] * steps).T @ steps
        )
        eigenvalues, eigenvectors = np.linalg.eigh(expected)
        scales = np.sqrt(np.maximum(eigenvalues, 1e-20))
        expected_root = (eigenvectors * scales) @ eigenvectors.T
        expected_inverse = (eigenvectors / scales) @ eigenvectors.T
        covariance.learn(steps, weights, shift)
        root = covariance.root()
        inverse = covariance.inverse()
        np.testing.assert_allclose(root, root.T)
        np.testing.assert_allclose(root, expected_root, atol=1e-12)
        np.testing.assert_allclose(inverse, expected_inverse, atol=1e-12)
        np.testing.assert_allclose(root @ root.T, expected, atol=1e-12)
        np.testing.assert_allclose(root @ inverse, np.eye(dim), atol=1e-12)
        assert abs(expected[0, 1]) > 1e-4

    def test_covariance_path_accumulates_over_updates(self):
        dim = 2
        mu_eff = 2.0
        cc, c1, cmu = _constants(dim, mu_eff)
        weights = np.array([0.6, 0.4])
        first = np.array([[0.5, 0.0], [-0.5, 0.2]])
        first_shift = weights @ first
        first_path = math.sqrt(cc * (2.0 - cc) * mu_eff) * first_shift
        second = np.array([[0.1, 0.7], [0.3, -0.4]])
        second_shift = weights @ second
        second_path = (1.0 - cc) * first_path + math.sqrt(
            cc * (2.0 - cc) * mu_eff
        ) * second_shift
        diagonal_first = (
            (1.0 - c1 - cmu) * np.ones(dim)
            + c1 * first_path * first_path
            + cmu * (weights @ (first * first))
        )
        diagonal_expected = (
            (1.0 - c1 - cmu) * diagonal_first
            + c1 * second_path * second_path
            + cmu * (weights @ (second * second))
        )
        full_first = (
            (1.0 - c1 - cmu) * np.eye(dim)
            + c1 * np.outer(first_path, first_path)
            + cmu * (weights[:, None] * first).T @ first
        )
        full_expected = (
            (1.0 - c1 - cmu) * full_first
            + c1 * np.outer(second_path, second_path)
            + cmu * (weights[:, None] * second).T @ second
        )

        diagonal = DiagonalCovariance()
        diagonal.start(dim, mu_eff)
        diagonal.learn(first, weights, first_shift)
        diagonal.learn(second, weights, second_shift)
        np.testing.assert_allclose(
            diagonal.root(), np.diag(np.sqrt(diagonal_expected)), atol=1e-12
        )

        full = FullCovariance()
        full.start(dim, mu_eff)
        full.learn(first, weights, first_shift)
        full.learn(second, weights, second_shift)
        np.testing.assert_allclose(
            full.root() @ full.root().T, full_expected, atol=1e-12
        )
        np.testing.assert_allclose(
            full.inverse() @ full.root(), np.eye(dim), atol=1e-12
        )

    def test_start_resets_state(self):
        for cls in (DiagonalCovariance, FullCovariance):
            covariance = cls()
            covariance.start(2, 2.0)
            steps = np.array([[0.4, -0.2], [0.8, 0.5]])
            weights = np.array([0.5, 0.5])
            covariance.learn(steps, weights, weights @ steps)
            covariance.start(2, 2.0)
            np.testing.assert_allclose(covariance.root(), np.eye(2))
            np.testing.assert_allclose(covariance.inverse(), np.eye(2))

    @pytest.mark.parametrize("cls", [DiagonalCovariance, FullCovariance])
    def test_start_guard_and_invalid_learn_inputs_are_refused(self, cls):
        covariance = cls()
        assert issubclass(cls, Covariance)
        with pytest.raises(ConfigurationError, match="start"):
            covariance.root()
        with pytest.raises(ConfigurationError, match="start"):
            covariance.inverse()
        with pytest.raises(ConfigurationError, match="start"):
            covariance.learn(np.zeros((1, 2)), [1.0], np.zeros(2))
        for dim in (0, -1, True, 1.5, "x"):
            with pytest.raises(ValidationError, match="dim"):
                covariance.start(dim, 1.0)
        for mu_eff in (0.0, -1.0, math.nan, math.inf, True, "x"):
            with pytest.raises(ValidationError, match="mu_eff"):
                covariance.start(2, mu_eff)
        covariance.start(2, 2.0)
        valid_steps = np.array([[0.2, 0.3]])
        for steps in (
            np.array([0.2, 0.3]),
            np.zeros((0, 2)),
            np.zeros((1, 3)),
            np.array([[math.nan, 0.3]]),
        ):
            with pytest.raises(ValidationError, match="step"):
                covariance.learn(steps, [1.0], np.zeros(2))
        with pytest.raises(ValidationError, match="weight"):
            covariance.learn(valid_steps, [1.0, 2.0], np.zeros(2))
        with pytest.raises(ValidationError, match="weight"):
            covariance.learn(valid_steps, [-1.0], np.zeros(2))
        with pytest.raises(ValidationError, match="shift"):
            covariance.learn(valid_steps, [1.0], np.zeros(3))
        with pytest.raises(ValidationError, match="shift"):
            covariance.learn(valid_steps, [1.0], np.array([math.nan, 0.0]))


class TestCMAESFidelityRegressions:
    def test_covariance_constants_match_hansen_eq58_with_quarter_term(self):
        dim = 2
        mu_eff = 2.0
        cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
        c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
        cmu = 2.0 * (0.25 + mu_eff + 1.0 / mu_eff - 2.0) / ((dim + 2.0) ** 2 + mu_eff)
        assert cmu == pytest.approx(0.08333333333333333, abs=1e-15)
        steps = np.array([[0.4, -0.2], [0.8, 0.5], [-0.2, 0.3]])
        weights = np.array([0.5, 0.3, 0.2])
        shift = weights @ steps
        path = math.sqrt(cc * (2.0 - cc) * mu_eff) * shift
        expected_diagonal = (
            (1.0 - c1 - cmu) * np.ones(dim)
            + c1 * path * path
            + cmu * (weights @ (steps * steps))
        )
        diagonal = DiagonalCovariance()
        diagonal.start(dim, mu_eff)
        diagonal.learn(steps, weights, shift)
        np.testing.assert_allclose(
            diagonal.root(), np.diag(np.sqrt(expected_diagonal)), atol=1e-12
        )
        expected_full = (
            (1.0 - c1 - cmu) * np.eye(dim)
            + c1 * np.outer(path, path)
            + cmu * (weights[:, None] * steps).T @ steps
        )
        full = FullCovariance()
        full.start(dim, mu_eff)
        full.learn(steps, weights, shift)
        np.testing.assert_allclose(
            full.root() @ full.root().T, expected_full, atol=1e-12
        )

    @pytest.mark.parametrize("deferred", [False, True])
    def test_cma_default_rank_weights_follow_lambda_for_odd_lambda(self, deferred):
        dim = 3
        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=dim,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0] * dim,
            ub=[5.0] * dim,
        )
        covariance = _RecordingCovariance()
        algorithm = (
            CMAES(covariance=covariance, initial_step=0.5)
            if deferred
            else CMAES(lam=7, covariance=covariance, initial_step=0.5)
        )
        parent_x = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-0.5, 1.0, -1.0]])
        population = _population(
            problem,
            algorithm,
            parent_x,
            [[1.0], [2.0], [3.0]],
            [1, 2, 3],
            steps=[[0.5, 0.5, 0.5]] * 3,
        )
        raw = np.log((7.0 + 1.0) / 2.0) - np.log(np.arange(1, 4, dtype=float))
        expected_weights = raw / float(np.sum(raw))
        generic_weights = WeightedRecombination().weights_for(3)
        assert np.max(np.abs(expected_weights - generic_weights)) > 1e-2
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(13)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            child_x = np.asarray(candidates.get_array("x"), dtype=float).copy()
            normals = np.random.default_rng(13).standard_normal((7, dim))
            np.testing.assert_allclose(
                child_x, expected_weights @ parent_x + 0.5 * normals, atol=1e-12
            )
            offspring = _offspring_from_candidates(
                candidates,
                problem,
                f=[[0.1], [0.2], [0.3], [4.0], [5.0], [6.0], [7.0]],
                ids=list(range(100, 107)),
            )
            algorithm.tell(population, offspring, None, comparator=comparator)
        assert (algorithm.lam, algorithm.mu, algorithm.rho) == (7, 3, 3)
        assert len(covariance.learned) == 1
        steps, weights, shift = covariance.learned[0]
        assert steps.shape == (3, dim)
        np.testing.assert_allclose(weights, expected_weights, atol=1e-12)
        np.testing.assert_allclose(
            steps, (child_x[:3] - expected_weights @ parent_x) / 0.5, atol=1e-12
        )
        np.testing.assert_allclose(shift, expected_weights @ steps, atol=1e-12)

    def test_generic_weighted_recombination_default_stays_count_based(self):
        raw = np.log(3.0 + 0.5) - np.log(np.arange(1, 4, dtype=float))
        np.testing.assert_allclose(
            WeightedRecombination().weights_for(3), raw / float(np.sum(raw))
        )


class TestCMAESConstruction:
    def test_default_components_and_deferred_sizes(self):
        algorithm = CMAES()
        assert algorithm.lam is None
        assert algorithm.mu is None
        assert algorithm.rho is None
        assert isinstance(algorithm.survivor_selection, OffspringTruncation)
        assert isinstance(algorithm.recombination, WeightedRecombination)
        assert isinstance(algorithm.step_size, CSAStepSize)
        assert isinstance(algorithm.covariance, FullCovariance)
        assert algorithm.initial_step is None
        (attribute,) = algorithm.get_required_attrs(_sphere_problem(3))
        assert attribute.name == "step_size"
        assert attribute.shape == (3,)

    def test_explicit_lam_sets_mu_and_rho(self):
        algorithm = CMAES(lam=7)
        assert (algorithm.lam, algorithm.mu, algorithm.rho) == (7, 3, 3)
        assert isinstance(algorithm.covariance, FullCovariance)
        assert isinstance(algorithm.recombination, WeightedRecombination)
        assert isinstance(algorithm.step_size, CSAStepSize)

    def test_default_components_are_not_shared_between_instances(self):
        first = CMAES()
        second = CMAES()
        assert first.covariance is not second.covariance
        assert first.recombination is not second.recombination
        assert first.step_size is not second.step_size

    @pytest.mark.parametrize("lam", [0, -1, 1, True, 1.5, "x"])
    def test_invalid_lam_is_refused(self, lam):
        with pytest.raises(ValidationError, match="lam"):
            CMAES(lam=lam)

    @pytest.mark.parametrize("initial_step", [0, -0.5, math.nan, math.inf, True, "x"])
    def test_invalid_initial_step_is_refused(self, initial_step):
        with pytest.raises(ValidationError, match="initial_step"):
            CMAES(lam=4, initial_step=initial_step)

    def test_wrong_covariance_role_is_refused_at_assembly(self):
        with pytest.raises(ConfigurationError, match="covariance"):
            CMAES(lam=4, covariance=WeightedRecombination())  # type: ignore[arg-type]

    def test_sep_cma_constructs_with_diagonal_covariance(self):
        algorithm = CMAES(lam=6, covariance=DiagonalCovariance())
        assert isinstance(algorithm.covariance, DiagonalCovariance)
        assert algorithm.mu == 3
        assert algorithm.rho == 3


class TestCMAESRuntime:
    @pytest.mark.parametrize(
        ("dim", "expected_lam", "expected_mu"),
        [(1, 4, 2), (2, 6, 3), (4, 8, 4), (10, 10, 5)],
    )
    def test_default_sizes_resolve_from_dimension(
        self, checked_runtime, dim, expected_lam, expected_mu
    ):
        problem = _sphere_problem(dim)
        algorithm = CMAES()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(12, max(4, min(8, expected_lam))),
            termination=max_fe(expected_lam * 3 + 8),
        )
        with checked_runtime(optimizer, seed=3) as runtime:
            runtime.run()
            placed = runtime.optimizer.strategy.algorithm
            assert runtime.result().fe > 0
        assert algorithm.lam is None
        assert placed.lam == expected_lam
        assert placed.mu == expected_mu
        assert placed.rho == expected_mu

    def test_full_cma_runs_and_adapts(self, checked_runtime):
        problem = _sphere_problem(3)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=8)),
            initializer=LHS(12, 6),
            termination=max_fe(80),
        )
        with checked_runtime(optimizer, seed=5) as runtime:
            runtime.run()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert result.fe > 0
        assert np.all(np.isfinite(result.x))
        assert isinstance(placed.covariance, FullCovariance)
        assert placed.step_size.path is not None
        assert np.any(placed.step_size.path != 0.0)
        assert placed.step_size.sigma is not None
        assert placed.step_size.sigma > 0.0
        root = placed.covariance.root()
        assert root.shape == (3, 3)
        assert not np.allclose(root, np.eye(3))

    def test_sep_cma_runs_with_diagonal_covariance(self, checked_runtime):
        problem = _sphere_problem(3)
        algorithm = CMAES(lam=8, covariance=DiagonalCovariance())
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=LHS(12, 6),
            termination=max_fe(80),
        )
        with checked_runtime(optimizer, seed=6) as runtime:
            runtime.run()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        assert result.fe > 0
        assert np.all(np.isfinite(result.x))
        root = placed.covariance.root()
        assert np.allclose(root, np.diag(np.diag(root)))
        assert not np.allclose(root, np.eye(3))

    def test_partial_tell_fewer_than_mu_offspring_is_refused(self):
        problem = _sphere_problem(2)
        algorithm = CMAES(lam=6)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]],
            [[0.0], [0.1], [0.2]],
            [1, 2, 3],
            steps=[[0.3, 0.3]] * 3,
        )
        comparator = SingleObjective()
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(2)):
            candidates = algorithm.ask(
                population, None, n_offspring=None, comparator=comparator
            )
            two = _offspring_from_candidates(
                candidates.extract([0, 1]), problem, f=[[0.5], [0.6]], ids=[10, 11]
            )
            with pytest.raises(ValidationError, match="evaluated offspring"):
                algorithm.tell(population, two, None, comparator=comparator)
            three = _offspring_from_candidates(
                candidates.extract([0, 1, 2]),
                problem,
                f=[[0.5], [0.6], [0.7]],
                ids=[10, 11, 12],
            )
            next_population = algorithm.tell(
                population, three, None, comparator=comparator
            )
        assert len(next_population) == 3
        assert set(next_population.get_array("id").tolist()) == {10, 11, 12}

    def test_runtime_lam_change_and_mu_rejection(self, checked_runtime):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=6)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=7, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            runtime.request(SetParameter("strategy.algorithm", "mu", 4))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert algorithm.mu == 3
            runtime.request(SetParameter("strategy.algorithm", "lam", 8))
            runtime.step()
            assert algorithm.lam == 8
            assert algorithm.mu == 3

    def test_deferred_sizes_accept_lam_before_first_step(self, checked_runtime):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES()),
            initializer=LHS(8, 6),
            termination=max_gen(3),
        )
        with checked_runtime(optimizer, seed=8) as runtime:
            runtime.request(SetParameter("strategy.algorithm", "lam", 8))
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            assert algorithm.lam == 8
            assert algorithm.mu == 3
            assert algorithm.rho == 3

    def test_cmaes_refuses_categorical_problem(self):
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
            strategy=Direct(algorithm=CMAES(lam=4)),
            initializer=LHS(4, 4),
            termination=max_gen(2),
        )
        with pytest.raises(ConfigurationError, match="categorical"):
            optimizer.create_runtime(seed=1)

    def test_cmaes_supports_maximize_constraints_and_integers(self, checked_runtime):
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
                strategy=Direct(algorithm=CMAES(lam=4)),
                initializer=LHS(8, 6),
                termination=max_fe(60),
            ),
            seed=2,
        ) as runtime:
            runtime.run()
            result = runtime.result()
        assert result.feasible
        assert float(np.ravel(result.f)[0]) > 0.9

        evaluated: list[np.ndarray] = []

        def objective(x):
            row = np.asarray(x, dtype=float)
            evaluated.append(row.copy())
            return float(np.sum(row**2))

        constrained = Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[
                ContinuousVariable(-2.0, 2.0),
                IntegerVariable(-2, 2),
            ],
            constraints=[
                sl.InequalityConstraint(
                    lambda x: float(np.asarray(x, dtype=float)[0])
                    + float(np.asarray(x, dtype=float)[1])
                    - 0.5
                )
            ],
        )
        with checked_runtime(
            Optimizer(
                constrained,
                strategy=Direct(algorithm=CMAES(lam=4)),
                initializer=LHS(8, 6),
                termination=max_fe(60),
            ),
            seed=4,
        ) as runtime:
            runtime.run()
            result = runtime.result()
        assert evaluated
        assert all(row[1] == round(row[1]) for row in evaluated)
        assert result.x[1] == round(result.x[1])


class TestCMAESConfigurationAndExports:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("algorithm.CMAES", CMAES),
            ("algorithm.es.DiagonalCovariance", DiagonalCovariance),
            ("algorithm.es.FullCovariance", FullCovariance),
        ],
    )
    def test_registry_names_resolve(self, name, expected):
        from saealib import registry as registry_module

        assert name in registry_module._BUILTIN_REGISTRY
        assert get(name) is expected

    @pytest.mark.parametrize(
        "algorithm",
        [
            CMAES(),
            CMAES(lam=8),
            CMAES(lam=6, covariance=DiagonalCovariance(), initial_step=0.25),
            CMAES(lam=4),
        ],
    )
    def test_registry_spec_roundtrip_preserves_settings(self, algorithm):
        spec = to_spec(algorithm)
        assert spec["type"] == "algorithm.CMAES"
        rebuilt = build(spec)
        assert type(rebuilt) is CMAES
        assert rebuilt.lam == algorithm.lam
        assert rebuilt.mu == algorithm.mu
        assert rebuilt.rho == algorithm.rho
        assert isinstance(rebuilt.recombination, WeightedRecombination)
        assert isinstance(rebuilt.step_size, CSAStepSize)
        assert type(rebuilt.covariance) is type(algorithm.covariance)
        assert isinstance(rebuilt.survivor_selection, OffspringTruncation)
        assert rebuilt.initial_step == algorithm.initial_step

    def test_default_cmaes_spec_keeps_deferred_lam(self):
        spec = to_spec(CMAES())
        assert spec["params"]["lam"] is None
        assert spec["params"]["covariance"]["type"] == "algorithm.es.FullCovariance"

    def test_public_exports_and_no_root_export(self):
        assert sl.algorithm.CMAES is CMAES
        assert sl.algorithm.es.DiagonalCovariance is DiagonalCovariance
        assert sl.algorithm.es.FullCovariance is FullCovariance
        assert "CMAES" in sl.algorithm.__all__
        assert "DiagonalCovariance" in sl.algorithm.es.__all__
        assert "FullCovariance" in sl.algorithm.es.__all__
        assert not hasattr(sl, "CMAES")
        assert not hasattr(sl, "FullCovariance")
        assert not hasattr(sl, "DiagonalCovariance")

    def test_components_copy_and_pickle(self):
        algorithm = CMAES(lam=6, covariance=DiagonalCovariance())
        for duplicate in (
            copy.copy(algorithm),
            copy.deepcopy(algorithm),
            pickle.loads(pickle.dumps(algorithm)),
        ):
            assert type(duplicate) is CMAES
            assert (duplicate.lam, duplicate.mu, duplicate.rho) == (6, 3, 3)
            assert isinstance(duplicate.covariance, DiagonalCovariance)
            assert isinstance(duplicate.recombination, WeightedRecombination)
            assert isinstance(duplicate.step_size, CSAStepSize)
        deferred = copy.deepcopy(CMAES())
        assert deferred.lam is None
        assert isinstance(deferred.covariance, FullCovariance)
        for covariance in (DiagonalCovariance(), FullCovariance()):
            duplicate = pickle.loads(pickle.dumps(covariance))
            assert type(duplicate) is type(covariance)
            duplicate.start(2, 2.0)
            np.testing.assert_allclose(duplicate.root(), np.eye(2))
