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
    ReplaceComponent,
    SetParameter,
    ValidationError,
    load_preset,
    max_fe,
    max_gen,
    save_preset,
)
from saealib.algorithm import CMAES
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    DiagonalCovariance,
    FullCovariance,
    IntermediateRecombination,
    SelfAdaptationStepSize,
    WeightedRecombination,
)
from saealib.comparator import SingleObjective
from saealib.component import standalone
from saealib.exceptions import ReplacementRejectedError
from saealib.initializer import LHS
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct
from saealib.survivor_selection import OffspringTruncation, Truncation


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
        *,
        mu_eff: float | None = None,
        h_sigma: float = 1.0,
    ) -> None:
        del mu_eff, h_sigma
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

    def test_covariance_learn_refreshes_constants_and_retains_state(self):
        dim = 2
        first_steps = np.array([[0.4, -0.2], [0.8, 0.5]])
        first_weights = np.array([0.5, 0.5])
        second_steps = np.array([[0.1, 0.2], [0.3, -0.1]])
        second_weights = np.array([0.6, 0.4])
        new_mu_eff = 3.0
        cc, c1, cmu = _constants(dim, new_mu_eff)
        for cls in (DiagonalCovariance, FullCovariance):
            covariance = cls()
            covariance.start(dim, 1.0)
            covariance.learn(first_steps, first_weights, first_weights @ first_steps)
            old_path = covariance._path.copy()
            if cls is DiagonalCovariance:
                old_variances = covariance._variances.copy()
            else:
                old_covariance = covariance._covariance.copy()
            covariance.learn(
                second_steps,
                second_weights,
                second_weights @ second_steps,
                mu_eff=new_mu_eff,
                h_sigma=0.0,
            )
            delta = cc * (2.0 - cc)
            expected_path = (1.0 - cc) * old_path
            np.testing.assert_allclose(covariance._path, expected_path)
            assert covariance._mu_eff == pytest.approx(new_mu_eff)
            assert covariance._cc == pytest.approx(cc)
            assert covariance._c1 == pytest.approx(c1)
            assert covariance._cmu == pytest.approx(cmu)
            if cls is DiagonalCovariance:
                rank = second_weights @ (second_steps * second_steps)
                expected = (
                    (1.0 - c1 - cmu + c1 * delta) * old_variances
                    + c1 * expected_path * expected_path
                    + cmu * rank
                )
                np.testing.assert_allclose(
                    covariance.root(), np.diag(np.sqrt(expected)), atol=1e-12
                )
            else:
                rank = (second_weights[:, None] * second_steps).T @ second_steps
                expected = (
                    (1.0 - c1 - cmu + c1 * delta) * old_covariance
                    + c1 * np.outer(expected_path, expected_path)
                    + cmu * rank
                )
                expected = 0.5 * (expected + expected.T)
                np.testing.assert_allclose(
                    covariance.root() @ covariance.root().T,
                    expected,
                    atol=1e-12,
                )

    def test_covariance_h_sigma_stall_and_delta_compensation(self):
        dim = 2
        mu_eff = 1.0
        steps = np.array([[5.0, 0.0]])
        weights = np.array([1.0])
        shift = np.array([5.0, 0.0])
        cc, c1, cmu = _constants(dim, mu_eff)
        delta = cc * (2.0 - cc)
        path = math.sqrt(cc * (2.0 - cc) * mu_eff) * shift
        for cls in (DiagonalCovariance, FullCovariance):
            open_covariance = cls()
            open_covariance.start(dim, mu_eff)
            open_covariance.learn(steps, weights, shift, h_sigma=1.0)
            stalled = cls()
            stalled.start(dim, mu_eff)
            stalled.learn(steps, weights, shift, h_sigma=0.0)
            if cls is DiagonalCovariance:
                rank = weights @ (steps * steps)
                expected_open = (
                    (1.0 - c1 - cmu) * np.ones(dim) + c1 * path * path + cmu * rank
                )
                expected_stalled = (1.0 - c1 - cmu + c1 * delta) * np.ones(
                    dim
                ) + cmu * rank
                np.testing.assert_allclose(
                    open_covariance.root(),
                    np.diag(np.sqrt(expected_open)),
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    stalled.root(),
                    np.diag(np.sqrt(expected_stalled)),
                    atol=1e-12,
                )
            else:
                rank = (weights[:, None] * steps).T @ steps
                expected_open = (
                    (1.0 - c1 - cmu) * np.eye(dim)
                    + c1 * np.outer(path, path)
                    + cmu * rank
                )
                expected_stalled = (1.0 - c1 - cmu + c1 * delta) * np.eye(
                    dim
                ) + cmu * rank
                np.testing.assert_allclose(
                    open_covariance.root() @ open_covariance.root().T,
                    expected_open,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    stalled.root() @ stalled.root().T,
                    expected_stalled,
                    atol=1e-12,
                )
            np.testing.assert_allclose(stalled._path, np.zeros(dim))
            np.testing.assert_allclose(open_covariance._path, path)

    @pytest.mark.parametrize("cls", [DiagonalCovariance, FullCovariance])
    def test_invalid_h_sigma_and_mu_eff_leave_covariance_state_unchanged(self, cls):
        covariance = cls()
        covariance.start(2, 2.0)
        steps = np.array([[0.2, 0.3]])
        weights = np.array([1.0])
        shift = np.array([0.2, 0.3])
        covariance.learn(steps, weights, shift)
        old_root = covariance.root().copy()
        old_inverse = covariance.inverse().copy()
        old_path = covariance._path.copy()
        for bad in (1.5, -0.1, math.nan, True, "x"):
            with pytest.raises(ValidationError, match="h_sigma"):
                covariance.learn(steps, weights, shift, h_sigma=bad)
        for bad in (0.0, -1.0, math.nan, True, "x"):
            with pytest.raises(ValidationError, match="mu_eff"):
                covariance.learn(steps, weights, shift, mu_eff=bad)
        np.testing.assert_allclose(covariance.root(), old_root)
        np.testing.assert_allclose(covariance.inverse(), old_inverse)
        np.testing.assert_allclose(covariance._path, old_path)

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

    def test_diagonal_covariance_started_state_survives_ask(self):
        problem = _sphere_problem(2)
        covariance = DiagonalCovariance()
        covariance.start(2, 2.0)
        assert covariance.is_started
        covariance._variances = np.array([4.0, 9.0])
        algorithm = CMAES(lam=4, covariance=covariance, initial_step=1.0)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        np.testing.assert_allclose(covariance.root(), np.diag([2.0, 3.0]))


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


class TestCMAESStallAndRefresh:
    @pytest.mark.parametrize("cls", [FullCovariance, DiagonalCovariance])
    def test_cmaes_stalls_covariance_path_and_compensates_decay(self, cls):
        dim = 2
        problem = _sphere_problem(dim)
        algorithm = CMAES(lam=2, covariance=cls(), initial_step=1.0)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 0.0]],
            [[10.0], [20.0]],
            [1, 2],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        offspring = _population(
            problem,
            algorithm,
            [[10.0, 0.0], [0.0, 0.0]],
            [[0.0], [100.0]],
            [10, 11],
            steps=[[1.0, 1.0], [1.0, 1.0]],
        )
        comparator = SingleObjective()
        cc, c1, cmu = _constants(dim, 1.0)
        delta = cc * (2.0 - cc)
        step = np.array([10.0, 0.0])
        expected = (1.0 - c1 - cmu + c1 * delta) * np.eye(dim) + cmu * np.outer(
            step, step
        )
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.tell(population, offspring, None, comparator=comparator)
        assert algorithm.step_size.h_sigma() == 0.0
        np.testing.assert_allclose(algorithm.covariance._path, np.zeros(dim))
        root = algorithm.covariance.root()
        if cls is DiagonalCovariance:
            np.testing.assert_allclose(
                np.diag(root) ** 2, np.diag(expected), atol=1e-12
            )
            np.testing.assert_allclose(root - np.diag(np.diag(root)), 0.0)
        else:
            np.testing.assert_allclose(root @ root.T, expected, atol=1e-12)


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

    def test_explicit_sizes_and_components_are_accepted_and_roundtrip(self):
        algorithm = CMAES(
            lam=6,
            mu=2,
            rho=2,
            survivor_selection=Truncation(),
            recombination=IntermediateRecombination(),
            covariance=DiagonalCovariance(),
            initial_step=0.5,
        )
        assert (algorithm.lam, algorithm.mu, algorithm.rho) == (6, 2, 2)
        assert isinstance(algorithm.survivor_selection, Truncation)
        assert isinstance(algorithm.recombination, IntermediateRecombination)
        assert isinstance(algorithm.covariance, DiagonalCovariance)
        assert isinstance(algorithm.step_size, CSAStepSize)
        rebuilt = build(to_spec(algorithm))
        assert (rebuilt.lam, rebuilt.mu, rebuilt.rho) == (6, 2, 2)
        assert isinstance(rebuilt.survivor_selection, Truncation)
        assert isinstance(rebuilt.recombination, IntermediateRecombination)
        assert isinstance(rebuilt.covariance, DiagonalCovariance)
        assert isinstance(rebuilt.step_size, CSAStepSize)
        assert rebuilt.initial_step == pytest.approx(0.5)

    @pytest.mark.parametrize("kwargs", [{"mu": 3}, {"rho": 2}])
    def test_deferred_lam_refuses_explicit_sizes(self, kwargs):
        with pytest.raises(ValidationError, match="deferred lam"):
            CMAES(**kwargs)

    def test_sep_cma_constructs_with_diagonal_covariance(self):
        algorithm = CMAES(lam=6, covariance=DiagonalCovariance())
        assert isinstance(algorithm.covariance, DiagonalCovariance)
        assert algorithm.mu == 3
        assert algorithm.rho == 3

    def test_cmaes_requires_covariance_after_assignment_or_validation(self):
        algorithm = CMAES(lam=8, covariance=None)
        assert isinstance(algorithm.covariance, FullCovariance)
        with pytest.raises(ValidationError, match=r"sl\.algorithm\.ES"):
            algorithm.covariance = None
        object.__setattr__(algorithm, "covariance", None)
        with pytest.raises(ValidationError, match="covariance"):
            algorithm._validate_for_dimension(2)

    def test_explicit_lam_preserves_step_size_component(self):
        algorithm = CMAES(lam=8, step_size=SelfAdaptationStepSize(per_variable=True))
        assert type(algorithm.step_size) is SelfAdaptationStepSize
        assert algorithm.step_size.per_variable is True
        rebuilt = build(to_spec(algorithm))
        assert type(rebuilt.step_size) is SelfAdaptationStepSize
        assert rebuilt.step_size.per_variable is True

    def test_explicit_rho_below_mu_is_refused_with_covariance(self):
        with pytest.raises(ConfigurationError, match="rho == mu"):
            CMAES(
                lam=9,
                mu=4,
                rho=3,
                step_size=SelfAdaptationStepSize(),
            )

    def test_deferred_lam_preserves_component_arguments(self):
        algorithm = CMAES(
            survivor_selection=Truncation(),
            recombination=IntermediateRecombination(),
            step_size=SelfAdaptationStepSize(per_variable=True),
            covariance=DiagonalCovariance(),
        )
        assert type(algorithm.survivor_selection) is Truncation
        assert type(algorithm.recombination) is IntermediateRecombination
        assert type(algorithm.step_size) is SelfAdaptationStepSize
        assert algorithm.step_size.per_variable is True
        assert type(algorithm.covariance) is DiagonalCovariance
        rebuilt = build(to_spec(algorithm))
        assert type(rebuilt.survivor_selection) is Truncation
        assert type(rebuilt.recombination) is IntermediateRecombination
        assert type(rebuilt.step_size) is SelfAdaptationStepSize
        assert rebuilt.step_size.per_variable is True
        assert type(rebuilt.covariance) is DiagonalCovariance

    def test_cmaes_unresolved_and_invalid_combination_guards(self):
        algorithm = CMAES(lam=8)
        object.__setattr__(algorithm, "mu", None)
        with pytest.raises(ValidationError, match="lam set without matching"):
            algorithm._resolved_validation_sizes(2)
        object.__setattr__(algorithm, "mu", 4)
        object.__setattr__(algorithm, "lam", None)
        with standalone(algorithm, problem=_sphere_problem(2)):
            weights = algorithm._rank_weights(2)
        assert float(weights.sum()) == pytest.approx(1.0)
        broken = CMAES(lam=8)
        object.__setattr__(broken, "mu", None)
        with pytest.raises(ValidationError, match="sizes are not resolved"):
            broken._change_sizes(4, 8)
        combiner = CMAES(lam=4)
        rng = np.random.default_rng(0)
        with pytest.raises(ValidationError, match="non-empty finite"):
            combiner._combine_row(np.empty((0, 2)), 2, rng)
        with pytest.raises(ValidationError, match="returned shape"):
            combiner._combine_row(np.ones((2, 2)), 3, rng)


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

    def test_partial_tell_fewer_than_mu_offspring_rows_is_refused(self):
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
            with pytest.raises(ValidationError, match="offspring rows"):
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

    @pytest.mark.parametrize("covariance", [FullCovariance(), DiagonalCovariance()])
    def test_runtime_lam_change_validates_passive_weights_and_refreshes_constants(
        self, checked_runtime, covariance
    ):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(6, covariance=covariance)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=17, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            old_sigma = algorithm.step_size.sigma
            old_path = algorithm.step_size.path.copy()
            old_covariance_path = algorithm.covariance._path.copy()
            old_generation = algorithm.step_size._generation
            runtime.request(SetParameter("strategy.algorithm", "lam", 5))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert algorithm.lam == 6
            assert algorithm.step_size.sigma == old_sigma
            np.testing.assert_allclose(algorithm.step_size.path, old_path)
            np.testing.assert_allclose(algorithm.covariance._path, old_covariance_path)
            runtime.request(SetParameter("strategy.algorithm", "lam", 12))
            runtime.step()
            assert algorithm.lam == 12
            expected_mu_eff = algorithm._mu_eff()
            assert expected_mu_eff > 0.0
            assert algorithm.step_size._mu_eff == pytest.approx(expected_mu_eff)
            assert algorithm.covariance._mu_eff == pytest.approx(expected_mu_eff)
            dim = 2
            cs = (expected_mu_eff + 2.0) / (dim + expected_mu_eff + 5.0)
            damping = (
                1.0
                + 2.0 * max(0.0, math.sqrt((expected_mu_eff - 1.0) / (dim + 1.0)) - 1.0)
                + cs
            )
            assert algorithm.step_size._c == pytest.approx(cs)
            assert algorithm.step_size._damping == pytest.approx(damping)
            cc, c1, cmu = _constants(dim, expected_mu_eff)
            assert algorithm.covariance._cc == pytest.approx(cc)
            assert algorithm.covariance._c1 == pytest.approx(c1)
            assert algorithm.covariance._cmu == pytest.approx(cmu)
            assert algorithm.step_size._generation == old_generation + 1
            assert algorithm.step_size._generation > 1

    @pytest.mark.parametrize("covariance", [FullCovariance(), DiagonalCovariance()])
    def test_deferred_lam_change_validates_passive_weights(
        self, checked_runtime, covariance
    ):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(covariance=covariance)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=18, on_rejection="stop") as runtime:
            runtime.request(SetParameter("strategy.algorithm", "lam", 5))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.strategy.algorithm.lam is None
            runtime.request(SetParameter("strategy.algorithm", "lam", 6))
            runtime.step()
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            assert (algorithm.lam, algorithm.mu, algorithm.rho) == (6, 3, 3)
            assert algorithm.step_size._mu_eff == pytest.approx(algorithm._mu_eff())
            assert algorithm.covariance._mu_eff == pytest.approx(algorithm._mu_eff())

    def test_runtime_rejects_incompatible_replacements_atomically(
        self, checked_runtime
    ):
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(6)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=19, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            old_step_size = algorithm.step_size
            old_recombination = algorithm.recombination
            old_sigma = algorithm.step_size.sigma
            old_path = algorithm.step_size.path.copy()
            old_covariance_path = algorithm.covariance._path.copy()
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.step_size",
                    sl.algorithm.es.OneFifthStepSize(),
                )
            )
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.strategy.algorithm.step_size is old_step_size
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
            assert algorithm.step_size.sigma == old_sigma
            np.testing.assert_allclose(algorithm.step_size.path, old_path)
            np.testing.assert_allclose(algorithm.covariance._path, old_covariance_path)
            status = runtime.step()
            assert status.name == "ADVANCED"

    def test_weighted_recombination_subclass_overrides_are_honored(
        self, checked_runtime
    ):
        class RecordingRecombination(WeightedRecombination):
            def __init__(self) -> None:
                super().__init__()
                self.calls: list[tuple[str, Any]] = []

            def weights_for(self, count):
                self.calls.append(("weights", count))
                return super().weights_for(count)

            def combine(self, parents, rng=None):
                self.calls.append(("combine", tuple(np.shape(parents))))
                return super().combine(parents, rng)

        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(6)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=20, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.recombination",
                    RecordingRecombination(),
                )
            )
            runtime.step()
            recording = runtime.optimizer.strategy.algorithm.recombination
            assert isinstance(recording, RecordingRecombination)
            kinds = {kind for kind, _ in recording.calls}
            assert kinds == {"weights", "combine"}

    def test_weighted_recombination_subclass_errors_are_not_bypassed(
        self, checked_runtime
    ):
        class RaisingRecombination(WeightedRecombination):
            def weights_for(self, count):
                del count
                raise ValueError("weights override called")

            def combine(self, parents, rng=None):
                del parents, rng
                raise ValueError("combine override called")

        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(6)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=21, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.recombination",
                    RaisingRecombination(),
                )
            )
            with pytest.raises(ValueError, match="weights override called"):
                runtime.step()

    def test_failed_covariance_update_rolls_back_adaptation(self, checked_runtime):
        class FlakyCovariance(FullCovariance):
            fail = False

            def learn(self, steps, weights, shift, *, mu_eff=None, h_sigma=1.0):
                super().learn(
                    steps,
                    weights,
                    shift,
                    mu_eff=mu_eff,
                    h_sigma=h_sigma,
                )
                if type(self).fail:
                    assert self._path is not None
                    self._path[:] = 999.0
                    raise RuntimeError("injected covariance failure")

        FlakyCovariance.fail = False
        problem = sphere_problem_bounded_by_five()
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(6, covariance=FlakyCovariance())),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        try:
            with checked_runtime(optimizer, seed=22, on_rejection="stop") as runtime:
                runtime.step()
                runtime.step()
                algorithm = runtime.optimizer.strategy.algorithm
                covariance = algorithm.covariance
                snapshot = (
                    algorithm.step_size.sigma,
                    algorithm.step_size.path.copy(),
                    covariance._path.copy(),
                    covariance._root.copy(),
                    covariance._inverse.copy(),
                    runtime.result().population.get_array("id").copy(),
                )
                FlakyCovariance.fail = True
                with pytest.raises(RuntimeError, match="injected covariance failure"):
                    runtime.step()
                algorithm = runtime.optimizer.strategy.algorithm
                covariance = algorithm.covariance
                assert algorithm.step_size.sigma == pytest.approx(snapshot[0])
                np.testing.assert_allclose(algorithm.step_size.path, snapshot[1])
                np.testing.assert_allclose(covariance._path, snapshot[2])
                np.testing.assert_allclose(covariance._root, snapshot[3])
                np.testing.assert_allclose(covariance._inverse, snapshot[4])
                np.testing.assert_array_equal(
                    runtime.result().population.get_array("id"), snapshot[5]
                )
                FlakyCovariance.fail = False
                status = runtime.step()
                assert status.name == "ADVANCED"
        finally:
            FlakyCovariance.fail = False

    def test_copy_pickle_and_transition_preserve_learned_state(self, checked_runtime):
        problem = _sphere_problem(4)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=8)),
            initializer=LHS(8, 8),
            termination=max_fe(120),
        )
        with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
            for _ in range(3):
                runtime.step()
            run = runtime.optimizer.strategy.algorithm
            sigma = run.step_size.sigma
            path = run.step_size.path.copy()
            root = run.covariance.root().copy()
            population = runtime.optimizer.observation.population.extract(np.arange(4))
            for duplicate in (
                copy.deepcopy(run),
                pickle.loads(pickle.dumps(run)),
            ):
                with standalone(
                    duplicate, problem=problem, rng=np.random.default_rng(0)
                ):
                    duplicate.ask(
                        population,
                        None,
                        n_offspring=None,
                        comparator=SingleObjective(),
                    )
                assert duplicate.step_size.sigma == pytest.approx(sigma)
                np.testing.assert_allclose(duplicate.step_size.path, path)
                np.testing.assert_allclose(duplicate.covariance.root(), root)
            old_step = run.step_size
            transferred_sigma = 1.0
            transferred_path = np.array([10.0, 20.0, 30.0, 40.0])

            def carry(transition):
                transition.incoming.start(4, 2.6, transferred_sigma)
                transition.incoming.path = transferred_path.copy()

            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.step_size",
                    CSAStepSize(),
                    transition=sl.transition.Transition.from_function(carry),
                )
            )
            runtime.step()
            new_step = runtime.optimizer.strategy.algorithm.step_size
            assert new_step is not old_step
            assert new_step.sigma > 20.0
            assert float(np.linalg.norm(new_step.path)) > 20.0
            runtime.step()
            assert new_step.sigma > 20.0

    def test_runtime_changes_roundtrip_through_specs_and_presets(
        self, checked_runtime, tmp_path
    ):
        problem = sphere_problem_bounded_by_five()

        def check(algorithm):
            assert type(algorithm) is CMAES
            assert (algorithm.lam, algorithm.mu, algorithm.rho) == (12, 3, 3)
            assert isinstance(algorithm.survivor_selection, OffspringTruncation)
            assert isinstance(algorithm.recombination, IntermediateRecombination)
            assert isinstance(algorithm.step_size, CSAStepSize)
            assert isinstance(algorithm.covariance, FullCovariance)
            assert algorithm.initial_step == pytest.approx(0.25)

        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=6, initial_step=0.25)),
            initializer=LHS(8, 6),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
            runtime.step()
            runtime.request(SetParameter("strategy.algorithm", "lam", 12))
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.recombination",
                    IntermediateRecombination(),
                )
            )
            runtime.step()
            run = runtime.optimizer.strategy.algorithm
            check(build(to_spec(run)))
            path = save_preset(runtime.optimizer, tmp_path / "cmaes.yaml")
        loaded = Optimizer(problem, **load_preset(path))
        check(loaded.strategy.algorithm)

    def test_multi_objective_problem_is_refused_before_running(self):
        problem = Problem(
            lambda x: np.asarray(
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
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=4)),
            initializer=LHS(4, 4),
            termination=max_gen(2),
        )
        with pytest.raises(ConfigurationError, match="one objective") as raised:
            optimizer.create_runtime(seed=0)
        assert "algorithm.CMAES" in str(raised.value)

    def test_cmaes_error_messages_name_cmaes_and_lam(self):
        problem = _sphere_problem(2)
        algorithm = CMAES(lam=8)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [0.1, 0.1]],
            [[0.0], [0.1]],
            [1, 2],
            steps=[[0.3, 0.3], [0.3, 0.3]],
        )
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match=r"algorithm\.CMAES") as raised,
        ):
            algorithm.ask(
                population,
                None,
                n_offspring=None,
                comparator=SingleObjective(),
            )
        message = str(raised.value)
        assert "algorithm.ES" not in message
        assert "lam" in message
        assert "initial population" in message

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

    def test_cmaes_parent_and_survivor_advice_do_not_promise_lam_changes_mu(self):
        problem = _sphere_problem(2)
        algorithm = CMAES(lam=40, mu=8)
        population = _population(
            problem,
            algorithm,
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0], [1.0]],
            [1, 2],
            steps=[[0.3, 0.3], [0.3, 0.3]],
        )
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError) as raised,
        ):
            algorithm.ask(
                population, None, n_offspring=None, comparator=SingleObjective()
            )
        message = str(raised.value)
        assert "increase the initial population to at least 8" in message
        assert "pass smaller lam, mu, or rho before the run" in message
        assert "lower lam so that mu and rho" not in message
        with (
            standalone(algorithm, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError) as raised,
        ):
            algorithm.tell(population, population, None, comparator=SingleObjective())
        message = str(raised.value)
        assert "pass smaller lam or mu before the run" in message
        assert "lower lam so that mu = floor(lam / 2)" not in message

    def test_cmaes_mu_change_refusal_explains_rho_equal_mu(self, checked_runtime):
        problem = _sphere_problem(4)
        for algorithm, steps in ((CMAES(lam=8), 1), (CMAES(), 0)):
            optimizer = Optimizer(
                problem,
                strategy=Direct(algorithm=algorithm),
                initializer=LHS(8, 8),
                termination=max_gen(8),
            )
            with checked_runtime(optimizer, seed=9, on_rejection="stop") as runtime:
                for _ in range(steps):
                    runtime.step()
                runtime.request(SetParameter("strategy.algorithm", "mu", 3))
                with pytest.raises(ReplacementRejectedError) as raised:
                    runtime.step()
                message = str(raised.value)
            assert "while rho == mu" in message
            assert "set lam and mu before the run" in message
            assert "change lam instead" not in message
            assert "lower lam before the run" not in message

    def test_live_covariance_none_replacement_is_rejected_atomically(
        self, checked_runtime
    ):
        problem = _sphere_problem(4)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=CMAES(lam=6)),
            initializer=LHS(8, 8),
            termination=max_gen(8),
        )
        with checked_runtime(optimizer, seed=10, on_rejection="stop") as runtime:
            runtime.step()
            runtime.step()
            old_covariance = runtime.optimizer.strategy.algorithm.covariance
            runtime.request(ReplaceComponent("strategy.algorithm.covariance", None))
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            placed = runtime.optimizer.strategy.algorithm
            assert placed.covariance is old_covariance
            status = runtime.step()
            assert status.name == "ADVANCED"

    def test_replacing_algorithm_starts_step_size_from_initial_step_or_rows(
        self, checked_runtime
    ):
        class RecordingCSAStepSize(CSAStepSize):
            def __init__(self) -> None:
                super().__init__()
                self.started_from: float | None = None

            def start(self, dim, mu_eff, initial_step):
                self.started_from = float(initial_step)
                super().start(dim, mu_eff, initial_step)

        problem = _sphere_problem(4)

        def run(initial_step):
            optimizer = Optimizer(
                problem,
                strategy=Direct(algorithm=CMAES(lam=6)),
                initializer=LHS(8, 8),
                termination=max_gen(8),
            )
            with checked_runtime(optimizer, seed=4, on_rejection="stop") as runtime:
                for _ in range(3):
                    runtime.step()
                old_sigma = float(runtime.optimizer.strategy.algorithm.step_size.sigma)
                runtime.request(
                    ReplaceComponent(
                        "strategy.algorithm",
                        CMAES(
                            lam=6,
                            step_size=RecordingCSAStepSize(),
                            initial_step=initial_step,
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
