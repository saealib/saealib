"""
Tests for the acquisition module.

Tests cover:
- MeanPrediction: no weights (first objective), with weights (scalarization), shape
- MaxUncertainty: no weights (mean std), with weights, requires uncertainty
- ExpectedImprovement: basic EI formula, xi parameter, requires uncertainty
- LowerConfidenceBound: negated LCB, kappa parameter, requires uncertainty
- LowerConfidenceBound beta_schedule: round-index-based kappa, gp_ucb_beta_schedule
- ProbabilityOfFeasibility: P(g<=0), requires uncertainty
- CORSDistance: distance-constrained mean prediction, decision-count beta cycling
- AcquisitionFunction: abstract base class cannot be instantiated
- direction-aware minimize-space conversion for EI/LCB
"""

import math
import pickle
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from _support.surrogate_fixtures import (
    acquisition_call_arguments,
    objective_prediction,
    score_in_direction,
)
from scipy.stats import norm

from saealib import EqualityConstraint, InequalityConstraint, Problem
from saealib.acquisition import (
    AcquisitionFunction,
    BatchExpectedImprovement,
    CORSReference,
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    PointwiseAcquisition,
    ProbabilityOfFeasibility,
    ProductOfFeasibility,
    gp_ucb_beta_schedule,
)
from saealib.acquisition.mean import CORSDistance
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._component_streams import _standalone
from saealib.execution.driving import Progress
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _problem_with_constraints(constraints):
    return Problem(
        func=lambda x: 0.0,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
        constraints=constraints,
    )


def _archive(rows):
    """Build a single-objective Archive from objective-value rows."""
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(1,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(1,)),
    ]
    arc = Archive(attrs, init_capacity=len(rows) + 5)
    for i, f_row in enumerate(rows):
        arc.add(x=np.array([float(i)]), f=np.asarray(f_row, dtype=float))
    return arc


def _pred_x(value, x):
    """Build a SurrogatePrediction with candidate coordinates in the x field."""
    m = np.asarray(value, dtype=float)
    return SurrogatePrediction.objective(value=m, x=np.asarray(x, dtype=float))


def _archive_x(xs):
    """Build a 1-feature Archive containing exactly the given x coordinates."""
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(1,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(1,)),
    ]
    arc = Archive(attrs, init_capacity=len(xs) + 5)
    for x_val in xs:
        arc.add(x=np.array([float(x_val)]), f=np.array([0.0]))
    return arc


RNG = np.random.default_rng(0)


def _progress(decision_count: int):
    """Return the counters of one decision, with a fixed decision count."""
    return Progress(step=0, fe=0, decision_count=decision_count, gen=0)


# ===========================================================================
# AcquisitionFunction (abstract base class) Tests
# ===========================================================================
class TestAcquisitionFunctionABC:
    """Tests for the AcquisitionFunction abstract base class."""

    def test_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            AcquisitionFunction()  # ty: ignore[abstract-class-instantiation]  # intentional: testing abstract instantiation raises TypeError

    def test_concrete_subclass_must_implement_score(self) -> None:
        class IncompleteAF(AcquisitionFunction):
            pass

        with pytest.raises(TypeError):
            IncompleteAF()  # ty: ignore[abstract-class-instantiation]  # intentional: testing abstract instantiation raises TypeError


# ===========================================================================
# MeanPrediction Tests
# ===========================================================================
class TestMeanPrediction:
    """Tests for MeanPrediction acquisition function."""

    def test_no_weights_minimizes_every_objective(self) -> None:
        pred = objective_prediction(value=[[1.0, 5.0], [2.0, 6.0], [3.0, 7.0]])
        scores = MeanPrediction().score(pred, reference=None)
        np.testing.assert_array_equal(scores, [-6.0, -8.0, -10.0])

    def test_weights_without_a_direction_prefer_smaller_predictions(self) -> None:
        pred = objective_prediction(value=[[1.0, 2.0], [3.0, 4.0]])
        scores = MeanPrediction(weights=np.array([2.0, 1.0])).score(pred)
        np.testing.assert_array_equal(scores, [-4.0, -10.0])

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(0)
        pred = objective_prediction(value=rng.random((5, 2)))
        scores = MeanPrediction().score(pred, reference=None)
        assert scores.shape == (5,)

    def test_output_shape_with_weights(self) -> None:
        rng = np.random.default_rng(0)
        pred = objective_prediction(value=rng.random((7, 3)))
        scores = MeanPrediction(weights=np.array([1.0, 2.0, 3.0])).score(
            pred, reference=None
        )
        assert scores.shape == (7,)

    def test_reference_not_used(self) -> None:
        """reference parameter is accepted but ignored."""
        pred = objective_prediction(value=[[2.0]])
        s1 = MeanPrediction().score(pred, reference=None)
        s2 = MeanPrediction().score(pred, reference=np.array([99.0]))
        np.testing.assert_array_equal(s1, s2)

    def test_single_sample(self) -> None:
        pred = objective_prediction(value=[[4.0]])
        scores = MeanPrediction().score(pred, reference=None)
        assert scores.shape == (1,)
        assert scores[0] == pytest.approx(-4.0)

    def test_single_objective_with_weight(self) -> None:
        pred = objective_prediction(value=[[3.0]])
        scores = MeanPrediction(weights=np.array([2.0])).score(pred)
        assert scores[0] == pytest.approx(-6.0)


def _cors_scores(prediction, direction=None, **options) -> np.ndarray:
    reference = CORSReference(evaluated_x=np.empty((0, 1)), beta=0.0)
    scores = CORSDistance(**options).evaluate(
        np.zeros((len(prediction.value), 1)),
        prediction,
        None,
        prepared=reference,
        direction=direction,
        **acquisition_call_arguments(),
    )
    return scores.scores


def _mean_scores(prediction, direction=None, **options) -> np.ndarray:
    return score_in_direction(MeanPrediction(**options), prediction, direction)


# Unweighted sums are 5 and 4; with weights (2, 1) they are 6 and 7.
_TWO_ROWS = [[1.0, 4.0], [3.0, 1.0]]


@pytest.mark.parametrize("score", (_mean_scores, _cors_scores))
@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_weights_multiply_the_direction(score, sign) -> None:
    prediction = objective_prediction(value=_TWO_ROWS)
    direction = np.array([sign, sign])
    plain = score(prediction, direction=direction)
    weighted = score(prediction, direction=direction, weights=[2.0, 1.0])
    np.testing.assert_array_equal(plain, [sign * 5.0, sign * 4.0])
    np.testing.assert_array_equal(weighted, [sign * 6.0, sign * 7.0])


@pytest.mark.parametrize("score", (_mean_scores, _cors_scores))
def test_weights_multiply_a_mixed_direction(score) -> None:
    scores = score(
        objective_prediction(value=_TWO_ROWS), direction=[-1.0, 1.0], weights=[2.0, 1.0]
    )
    np.testing.assert_array_equal(scores, [2.0, -5.0])


WEIGHTED = pytest.mark.parametrize(
    "weighted", (MeanPrediction, CORSDistance, MaxUncertainty)
)


@WEIGHTED
@pytest.mark.parametrize(
    "weights",
    (
        [-1.0],
        [2.0, -1.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
        [0.0, 0.0],
        [],
        [[1.0, 1.0]],
        1.0,
        ["a", "b"],
    ),
)
def test_weights_that_are_no_importance_are_refused(weighted, weights) -> None:
    with pytest.raises(ValidationError, match=f"{weighted.__name__}.weights must hold"):
        weighted(weights=weights)


@WEIGHTED
def test_weights_set_after_construction_are_checked(weighted) -> None:
    acquisition = weighted(weights=[1.0, 1.0])
    acquisition.weights = [-1.0, 1.0]
    prediction = objective_prediction(value=_TWO_ROWS, std=[[1.0, 1.0]] * 2)
    reference = CORSReference(evaluated_x=np.empty((0, 1)), beta=0.0)
    with pytest.raises(ValidationError, match="must hold"):
        acquisition.score(prediction, reference)


@WEIGHTED
@pytest.mark.parametrize("weights", ([1.0], [1.0, 1.0, 1.0]))
def test_weights_need_one_entry_per_column(weighted, weights) -> None:
    prediction = objective_prediction(value=_TWO_ROWS, std=[[1.0, 1.0]] * 2)
    reference = CORSReference(evaluated_x=np.empty((0, 1)), beta=0.0)
    with pytest.raises(ValidationError, match=f"has {len(weights)} entries"):
        weighted(weights=weights).score(prediction, reference)


@pytest.mark.parametrize("missing", (np.nan, np.inf, -np.inf))
@pytest.mark.parametrize("direction", ([-1.0, 1.0], [1.0, -1.0], None))
@pytest.mark.parametrize("score", (_mean_scores, _cors_scores))
def test_a_missing_value_in_an_objective_of_weight_zero_is_ignored(
    score, direction, missing
) -> None:
    prediction = objective_prediction(value=[[1.0, missing], [3.0, 2.0]])
    scores = score(prediction, direction=direction, weights=[2.0, 0.0])
    sign = -1.0 if direction is None else direction[0]
    np.testing.assert_array_equal(scores, [sign * 2.0, sign * 6.0])


@pytest.mark.parametrize("missing", (np.nan, np.inf))
def test_a_missing_deviation_in_an_objective_of_weight_zero_is_ignored(missing) -> None:
    prediction = objective_prediction(value=_TWO_ROWS, std=[[3.0, missing], [1.0, 1.0]])
    scores = MaxUncertainty(weights=[1.0, 0.0]).score(prediction)
    np.testing.assert_array_equal(scores, [3.0, 1.0])


def test_a_missing_value_with_a_positive_weight_is_kept() -> None:
    prediction = objective_prediction(value=[[1.0, np.nan], [3.0, 2.0]])
    scores = _mean_scores(prediction, weights=[1.0, 0.5])
    np.testing.assert_array_equal(scores, [np.nan, -4.0])


def test_a_zero_weight_leaves_the_objective_out() -> None:
    scores = _mean_scores(
        objective_prediction(value=_TWO_ROWS), direction=[-1.0, -1.0], weights=[0, 1]
    )
    np.testing.assert_array_equal(scores, [-4.0, -1.0])


# ===========================================================================
# MaxUncertainty Tests
# ===========================================================================
class TestMaxUncertainty:
    """Tests for MaxUncertainty acquisition function."""

    def test_no_weights_returns_mean_std(self) -> None:
        """Without weights, returns std.mean(axis=1)."""
        pred = objective_prediction(
            value=[[0.0, 0.0], [0.0, 0.0]],
            std=[[1.0, 3.0], [2.0, 4.0]],
        )
        scores = MaxUncertainty().score(pred, reference=None)
        np.testing.assert_array_almost_equal(scores, [2.0, 3.0])

    def test_with_weights(self) -> None:
        pred = objective_prediction(
            value=[[0.0, 0.0]],
            std=[[1.0, 2.0]],
        )
        scores = MaxUncertainty(weights=np.array([1.0, 0.0])).score(
            pred, reference=None
        )
        assert scores[0] == pytest.approx(1.0)

    def test_requires_uncertainty(self) -> None:
        pred = objective_prediction(value=[[1.0, 2.0]])
        with pytest.raises(TypeError, match="uncertainty"):
            MaxUncertainty().score(pred, reference=None)

    def test_output_shape(self) -> None:
        pred = objective_prediction(
            value=np.zeros((6, 2)),
            std=np.ones((6, 2)),
        )
        scores = MaxUncertainty().score(pred, reference=None)
        assert scores.shape == (6,)

    def test_single_objective(self) -> None:
        pred = objective_prediction(value=[[0.0]], std=[[0.5]])
        scores = MaxUncertainty().score(pred, reference=None)
        assert scores[0] == pytest.approx(0.5)


# ===========================================================================
# ExpectedImprovement Tests
# ===========================================================================
class TestExpectedImprovement:
    """Tests for ExpectedImprovement acquisition function."""

    def test_requires_uncertainty(self) -> None:
        pred = objective_prediction(value=[[1.0]])
        with pytest.raises(TypeError, match="uncertainty"):
            ExpectedImprovement().score(pred, reference=1.0)

    def test_output_shape(self) -> None:
        pred = objective_prediction(value=np.zeros((5, 1)), std=np.ones((5, 1)))
        scores = ExpectedImprovement().score(pred, reference=0.0)
        assert scores.shape == (5,)

    def test_ei_nonnegative(self) -> None:
        """EI scores are always >= 0."""
        rng = np.random.default_rng(0)
        mean = rng.standard_normal((20, 1))
        std = np.abs(rng.standard_normal((20, 1))) + 0.1
        pred = objective_prediction(value=mean, std=std)
        scores = ExpectedImprovement().score(pred, reference=0.0)
        assert np.all(scores >= 0.0)

    def test_ei_higher_for_better_candidate(self) -> None:
        """Candidate with lower mean scores higher EI."""
        # reference best = 2.0; mean=1.5 should score higher than mean=3.0
        pred = objective_prediction(
            value=[[3.0], [1.5]],
            std=[[0.5], [0.5]],
        )
        scores = ExpectedImprovement(xi=0.0).score(pred, reference=2.0)
        assert scores[1] > scores[0]

    def test_ei_zero_for_worse_candidate(self) -> None:
        """EI is clipped to 0 when mu >> f_best."""
        pred = objective_prediction(value=[[100.0]], std=[[0.001]])
        scores = ExpectedImprovement(xi=0.0).score(pred, reference=1.0)
        assert scores[0] == pytest.approx(0.0, abs=1e-6)

    def test_ei_formula_manual(self) -> None:
        """Verify EI matches the analytical formula."""
        mu, sigma, f_best, xi = 1.0, 0.5, 2.0, 0.01
        z = (f_best - mu - xi) / sigma
        expected = (f_best - mu - xi) * norm.cdf(z) + sigma * norm.pdf(z)
        pred = objective_prediction(value=[[mu]], std=[[sigma]])
        scores = ExpectedImprovement(xi=xi).score(pred, reference=f_best)
        assert scores[0] == pytest.approx(max(expected, 0.0), rel=1e-5)

    def test_ei_obj_idx(self) -> None:
        """obj_idx selects which objective to compute EI for."""
        pred = objective_prediction(
            value=[[10.0, 1.0]],
            std=[[0.5, 0.5]],
        )
        score_obj0 = ExpectedImprovement(obj_idx=0).score(
            pred, reference=np.array([2.0, 2.0])
        )
        score_obj1 = ExpectedImprovement(obj_idx=1).score(
            pred, reference=np.array([2.0, 2.0])
        )
        # obj1: mu=1.0 < f_best=2.0, positive EI; obj0: mu=10.0 >> f_best=2.0, ~0
        assert score_obj1[0] > score_obj0[0]

    def test_ei_xi_increases_exploration(self) -> None:
        """Higher xi shifts Z down, generally reducing score near f_best."""
        pred = objective_prediction(value=[[1.9]], std=[[0.1]])
        score_low_xi = ExpectedImprovement(xi=0.0).score(pred, reference=2.0)
        score_high_xi = ExpectedImprovement(xi=1.0).score(pred, reference=2.0)
        # xi=1.0 makes z=(2.0-1.9-1.0)/0.1 negative → lower EI
        assert score_low_xi[0] >= score_high_xi[0]


# ===========================================================================
# LowerConfidenceBound Tests
# ===========================================================================
class TestLowerConfidenceBound:
    """Tests for LowerConfidenceBound acquisition function."""

    def test_requires_uncertainty(self) -> None:
        pred = objective_prediction(value=[[1.0]])
        with pytest.raises(TypeError, match="uncertainty"):
            LowerConfidenceBound().score(pred, reference=None)

    def test_output_shape(self) -> None:
        pred = objective_prediction(value=np.zeros((4, 1)), std=np.ones((4, 1)))
        scores = LowerConfidenceBound().score(pred, reference=None)
        assert scores.shape == (4,)

    def test_negated_lcb_formula(self) -> None:
        """score = -(mu - kappa * sigma) = -mu + kappa * sigma."""
        mu, sigma, kappa = 2.0, 0.5, 3.0
        pred = objective_prediction(value=[[mu]], std=[[sigma]])
        scores = LowerConfidenceBound(kappa=kappa).score(pred, reference=None)
        expected = -(mu - kappa * sigma)
        assert scores[0] == pytest.approx(expected)

    def test_higher_score_for_lower_mean(self) -> None:
        """Candidate with lower predicted mean gets a higher score."""
        pred = objective_prediction(value=[[1.0], [3.0]], std=[[0.1], [0.1]])
        scores = LowerConfidenceBound(kappa=0.0).score(pred, reference=None)
        # kappa=0 → score = -mu; lower mu → higher score
        assert scores[0] > scores[1]

    def test_higher_score_for_higher_uncertainty(self) -> None:
        """Candidate with higher std gets a higher score (exploration)."""
        pred = objective_prediction(value=[[1.0], [1.0]], std=[[0.1], [1.0]])
        scores = LowerConfidenceBound(kappa=2.0).score(pred, reference=None)
        assert scores[1] > scores[0]

    def test_kappa_zero_equals_negative_mean(self) -> None:
        pred = objective_prediction(value=[[2.5], [3.5]], std=[[0.5], [0.5]])
        scores = LowerConfidenceBound(kappa=0.0).score(pred, reference=None)
        np.testing.assert_array_almost_equal(scores, [-2.5, -3.5])

    def test_obj_idx(self) -> None:
        """obj_idx selects which objective to compute LCB for."""
        pred = objective_prediction(
            value=[[1.0, 5.0]],
            std=[[0.1, 0.1]],
        )
        s0 = LowerConfidenceBound(kappa=0.0, obj_idx=0).score(pred, reference=None)
        s1 = LowerConfidenceBound(kappa=0.0, obj_idx=1).score(pred, reference=None)
        assert s0[0] == pytest.approx(-1.0)
        assert s1[0] == pytest.approx(-5.0)

    def test_compute_reference_returns_none(self) -> None:
        archive = _archive_x([0.0])
        assert LowerConfidenceBound().compute_reference(archive) is None

    def test_fixed_kappa_unaffected_by_repeated_calls(self) -> None:
        af = LowerConfidenceBound(kappa=2.0)
        pred = objective_prediction(value=[[1.0]], std=[[0.1]])
        first = af.score(pred, reference=None)
        af.score(pred, reference=None)
        third = af.score(pred, reference=None)
        np.testing.assert_array_almost_equal(first, third)

    def test_prepare_resolves_kappa_from_decision_count(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: 4.0)
        archive = _archive_x([0.0])
        assert af.prepare(archive, rng=RNG, progress=_progress(0)) == pytest.approx(
            2.0
        )  # sqrt(4.0)

    def test_prepare_raises_when_beta_schedule_returns_negative(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: -1.0)
        archive = _archive_x([0.0])
        with pytest.raises(ValidationError, match="beta_schedule"):
            af.prepare(archive, rng=RNG, progress=_progress(0))

    def test_prepare_raises_when_beta_schedule_returns_nan(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: float("nan"))
        archive = _archive_x([0.0])
        with pytest.raises(ValidationError, match="beta_schedule"):
            af.prepare(archive, rng=RNG, progress=_progress(0))

    def test_prepare_raises_when_beta_schedule_returns_inf(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: float("inf"))
        archive = _archive_x([0.0])
        with pytest.raises(ValidationError, match="beta_schedule"):
            af.prepare(archive, rng=RNG, progress=_progress(0))

    def test_prepare_passes_decision_count_plus_one_as_t(self) -> None:
        seen: list[int] = []

        def schedule(t: int) -> float:
            seen.append(t)
            return 4.0

        af = LowerConfidenceBound(beta_schedule=schedule)
        archive = _archive_x([0.0])
        af.prepare(archive, rng=RNG, progress=_progress(0))
        af.prepare(archive, rng=RNG, progress=_progress(5))
        af.prepare(archive, rng=RNG, progress=_progress(5))
        assert seen == [1, 6, 6]

    def test_prepare_requires_progress(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: 4.0)
        archive = _archive_x([0.0])
        with pytest.raises(TypeError):
            af.prepare(archive, rng=RNG)

    def test_prepare_delegates_to_compute_reference_without_beta_schedule(
        self,
    ) -> None:
        af = LowerConfidenceBound()
        archive = _archive_x([0.0])
        assert af.prepare(archive, rng=RNG, progress=_progress(0)) is None
        assert af.prepare(archive, rng=RNG, progress=_progress(3)) is None

    def test_score_raises_when_beta_schedule_set_and_reference_is_none(self) -> None:
        af = LowerConfidenceBound(beta_schedule=lambda t: 4.0)
        pred = objective_prediction(value=[[1.0]], std=[[0.1]])
        with pytest.raises(ValidationError, match="beta_schedule"):
            af.score(pred, reference=None)

    def test_score_uses_reference_as_kappa_when_beta_schedule_set(self) -> None:
        pred = objective_prediction(value=[[2.0]], std=[[0.5]])
        scores_fixed = LowerConfidenceBound(kappa=2.0).score(pred, reference=None)
        scores_schedule = LowerConfidenceBound(
            kappa=999.0, beta_schedule=lambda t: 4.0
        ).score(pred, reference=2.0)
        assert scores_schedule[0] == pytest.approx(scores_fixed[0])

    def test_repeated_evaluate_with_unchanged_decision_count_does_not_advance_t(
        self,
    ) -> None:
        seen: list[int] = []

        def schedule(t: int) -> float:
            seen.append(t)
            return 4.0

        af = LowerConfidenceBound(beta_schedule=schedule)
        pred = objective_prediction(value=[[1.0]], std=[[0.1]])
        candidates_x = np.zeros((1, 1))
        archive = _archive_x([0.0])
        progress = _progress(2)

        first = af.evaluate(candidates_x, pred, archive, rng=RNG, progress=progress)
        second = af.evaluate(candidates_x, pred, archive, rng=RNG, progress=progress)

        assert seen == [3, 3]
        assert first.scores is not None
        assert second.scores is not None
        np.testing.assert_array_almost_equal(first.scores, second.scores)


class TestGpUcbBetaSchedule:
    def test_matches_theorem1_formula(self) -> None:
        assert gp_ucb_beta_schedule(domain_size=1000, delta=0.1)(5) == pytest.approx(
            2.0 * math.log(1000 * 5**2 * math.pi**2 / (6.0 * 0.1))
        )

    def test_increasing_in_round_index(self) -> None:
        schedule = gp_ucb_beta_schedule(domain_size=100)
        assert schedule(1) < schedule(2) < schedule(10)

    def test_default_delta_is_point_one(self) -> None:
        assert gp_ucb_beta_schedule(domain_size=100)(3) == pytest.approx(
            gp_ucb_beta_schedule(domain_size=100, delta=0.1)(3)
        )

    def test_rejects_non_positive_domain_size(self) -> None:
        with pytest.raises(ValidationError, match="domain_size"):
            gp_ucb_beta_schedule(domain_size=0)
        with pytest.raises(ValidationError, match="domain_size"):
            gp_ucb_beta_schedule(domain_size=-1)

    def test_rejects_non_integer_domain_size(self) -> None:
        with pytest.raises(ValidationError, match="domain_size"):
            gp_ucb_beta_schedule(domain_size=100.0)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    def test_rejects_bool_domain_size(self) -> None:
        with pytest.raises(ValidationError, match="domain_size"):
            gp_ucb_beta_schedule(domain_size=True)

    def test_rejects_non_integer_round_index(self) -> None:
        schedule = gp_ucb_beta_schedule(domain_size=100)
        with pytest.raises(ValidationError, match="t"):
            schedule(1.5)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    def test_rejects_bool_round_index(self) -> None:
        schedule = gp_ucb_beta_schedule(domain_size=100)
        with pytest.raises(ValidationError, match="t"):
            schedule(True)

    def test_rejects_delta_outside_open_unit_interval(self) -> None:
        with pytest.raises(ValidationError, match="delta"):
            gp_ucb_beta_schedule(domain_size=100, delta=0.0)
        with pytest.raises(ValidationError, match="delta"):
            gp_ucb_beta_schedule(domain_size=100, delta=1.0)

    def test_rejects_round_index_below_one(self) -> None:
        schedule = gp_ucb_beta_schedule(domain_size=100)
        with pytest.raises(ValidationError, match="t"):
            schedule(0)

    def test_is_picklable(self) -> None:
        schedule = gp_ucb_beta_schedule(domain_size=100, delta=0.05)
        restored = pickle.loads(pickle.dumps(schedule))
        assert restored(5) == pytest.approx(schedule(5))


# ===========================================================================
# CORSDistance tests
# ===========================================================================
class TestCORSDistance:
    """Tests for the CORS distance-constrained acquisition function."""

    def test_compute_reference_returns_public_cors_reference(self) -> None:
        arc = _archive_x([0.0, 5.0, 10.0])
        af = CORSDistance(delta=10.0)
        first = af.compute_reference(arc)
        second = af.compute_reference(arc)

        assert isinstance(first, CORSReference)
        assert isinstance(second, CORSReference)
        np.testing.assert_array_equal(
            np.sort(first.evaluated_x.ravel()), [0.0, 5.0, 10.0]
        )
        assert first.beta == pytest.approx(0.95)
        assert second.beta == pytest.approx(0.95)
        assert not hasattr(af, "_cycle")

    def test_score_rejects_raw_compute_reference_array(self) -> None:
        arc = _archive_x([0.0])
        pred = _pred_x(value=[[5.0]], x=[[0.05]])
        af = CORSDistance(delta=10.0, search_pattern=(1.0,))

        with pytest.raises(ValidationError, match="CORSReference"):
            af.score(pred, reference=arc.x)

    def test_far_candidate_scores_by_predicted_mean(self) -> None:
        """A candidate far from every evaluated point is unaffected by the constraint."""  # noqa: E501
        arc = _archive_x([0.0, 1.0, 2.0])
        pred = _pred_x(value=[[5.0]], x=[[100.0]])
        af = CORSDistance(delta=1.0)
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        scores = af.score(pred, reference=prepared)
        assert scores[0] == pytest.approx(-5.0)

    def test_close_candidate_gets_worst_score(self) -> None:
        """A candidate violating beta_1 * delta gets -inf, never the predicted mean."""
        arc = _archive_x([0.0, 5.0, 10.0])
        # The first prepare uses beta_1 = 0.95 (default SP1); threshold = 9.5.
        pred = _pred_x(value=[[5.0]], x=[[0.05]])
        af = CORSDistance(delta=10.0)
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        scores = af.score(pred, reference=prepared)
        assert scores[0] == -np.inf

    def test_beta_cycles_across_prepare_calls(self) -> None:
        """beta_i cycles through search_pattern, advancing once per prepare() call."""
        arc = _archive_x([0.0])
        pred = _pred_x(value=[[5.0]], x=[[0.05]])
        af = CORSDistance(delta=10.0, search_pattern=(1.0, 0.0))

        # First prepare: beta_1 = 1.0 -> threshold = 10.0 -> violates.
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        assert af.score(pred, reference=prepared)[0] == -np.inf
        # Second prepare: beta_2 = 0.0 -> Eq. (1) is trivially satisfied.
        prepared = af.prepare(arc, rng=RNG, progress=_progress(1))
        assert af.score(pred, reference=prepared)[0] == pytest.approx(-5.0)
        # Third prepare wraps back to beta_1 = 1.0 -> violates again.
        prepared = af.prepare(arc, rng=RNG, progress=_progress(2))
        assert af.score(pred, reference=prepared)[0] == -np.inf

    def test_prepare_resolves_beta_from_decision_count(self) -> None:
        """prepare() derives beta from the runtime decision count."""
        arc = _archive_x([0.0])
        pattern = (0.95, 0.25, 0.05, 0.03, 0.0)
        af = CORSDistance(delta=10.0, search_pattern=pattern)

        betas = [
            af.prepare(arc, rng=RNG, progress=_progress(decision_count)).beta
            for decision_count in range(7)
        ]

        assert betas == [0.95, 0.25, 0.05, 0.03, 0.0, 0.95, 0.25]

    @pytest.mark.parametrize("archive_size", [23, 25])
    def test_first_beta_does_not_depend_on_archive_size(
        self, archive_size: int
    ) -> None:
        """A-4 starts at SP1's first beta regardless of initial archive size."""
        arc = _archive_x(np.arange(archive_size, dtype=float))
        af = CORSDistance()

        assert af.prepare(arc, rng=RNG, progress=_progress(0)).beta == pytest.approx(
            0.95
        )

    def test_score_is_read_only_for_prepared_beta(self) -> None:
        """Repeated score() calls do not advance the prepared beta."""
        arc = _archive_x([0.0])
        pred = _pred_x(value=[[5.0]], x=[[0.05]])
        af = CORSDistance(delta=10.0, search_pattern=(1.0, 0.0))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        first = af.score(pred, reference=prepared)
        second = af.score(pred, reference=prepared)

        assert first[0] == -np.inf
        np.testing.assert_array_equal(second, first)
        assert prepared.beta == 1.0

    def test_prepare_requires_progress(self) -> None:
        """Runtime preparation requires the counters of the decision."""
        arc = _archive_x([0.0])
        af = CORSDistance(delta=10.0)

        with pytest.raises(TypeError):
            af.prepare(arc, rng=RNG)

    def test_context_decision_count_determines_beta_phase(self) -> None:
        """The runtime decision count determines the CORS phase."""
        arc = _archive_x([0.0])
        pattern = (0.95, 0.25, 0.05, 0.03, 0.0)
        af = CORSDistance(delta=10.0, search_pattern=pattern)

        betas = [
            af.prepare(arc, rng=RNG, progress=_progress(decision_count)).beta
            for decision_count in (4, 0, 4, 1, 4)
        ]

        assert betas == [0.0, 0.95, 0.0, 0.25, 0.0]

    def test_default_search_pattern_is_cors_sp1(self) -> None:
        """The default search pattern remains Regis & Shoemaker's SP1."""
        assert CORSDistance(delta=1.0).search_pattern == (
            0.95,
            0.25,
            0.05,
            0.03,
            0.0,
        )

    def test_beta_zero_never_excludes(self) -> None:
        """A search_pattern of all zeros never enforces the distance constraint."""
        arc = _archive_x([0.0])
        pred = _pred_x(value=[[5.0]], x=[[0.0]])
        af = CORSDistance(delta=10.0, search_pattern=(0.0,))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        for _ in range(3):
            assert af.score(pred, reference=prepared)[0] == pytest.approx(-5.0)

    def test_empty_archive_no_constraint(self) -> None:
        arc = _archive_x([])
        pred = _pred_x(value=[[5.0]], x=[[0.0]])
        af = CORSDistance(delta=10.0)
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        scores = af.score(pred, reference=prepared)
        assert scores[0] == pytest.approx(-5.0)

    def test_missing_x_raises(self) -> None:
        arc = _archive_x([0.0])
        pred = objective_prediction(value=[[5.0]])
        af = CORSDistance(delta=10.0)
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))
        with pytest.raises(ValueError, match="requires prediction"):
            af.score(pred, reference=prepared)

    def test_x_row_mismatch_raises(self) -> None:
        with pytest.raises(ValidationError, match="shape"):
            _pred_x(value=[[5.0], [6.0]], x=[[0.0], [1.0], [2.0]])

    def test_direction_scalarizes_base_score(self) -> None:
        """The unconstrained base score respects direction, like MeanPrediction."""
        arc = _archive_x([0.0, 1.0])
        pred = _pred_x(value=[[3.0]], x=[[100.0]])
        af = CORSDistance(delta=1.0)
        assert score_in_direction(af, pred, [1.0], arc)[0] == pytest.approx(3.0)
        assert score_in_direction(af, pred, [-1.0], arc)[0] == pytest.approx(-3.0)

    def test_beta_one_keeps_unique_maximin_candidate_at_boundary(self) -> None:
        """At beta=1, the unique maximin candidate passes the strict inequality."""
        arc = _archive_x([0.0, 10.0])
        pred = _pred_x(value=[[1.0], [2.0], [3.0]], x=[[1.0], [5.0], [20.0]])
        af = CORSDistance(search_pattern=(1.0,))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        scores = af.score(pred, reference=prepared)

        # Candidate distances are [1, 5, 10], so Delta_i=10 and the
        # beta=1 threshold is 10. Equality is feasible; only the maximin
        # candidate remains finite.
        np.testing.assert_array_equal(scores, [-np.inf, -np.inf, -3.0])
        assert np.count_nonzero(np.isfinite(scores)) == 1

    def test_delta_none_keeps_at_least_one_candidate_feasible_at_beta_095(self) -> None:
        """The pool-derived maximin scale prevents an impossible beta=.95 constraint."""
        arc = _archive_x([0.0, 10.0])
        pred = _pred_x(value=[[1.0], [2.0], [3.0]], x=[[1.0], [5.0], [20.0]])
        af = CORSDistance(search_pattern=(0.95, 0.0))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        scores = af.score(pred, reference=prepared)

        assert np.count_nonzero(np.isfinite(scores)) >= 1
        assert scores[2] == pytest.approx(-3.0)

    def test_delta_none_uses_candidate_pool_maximin_distance(self) -> None:
        """The threshold uses max_c min_j ||candidate_c - evaluated_j||."""
        arc = _archive_x([0.0, 10.0])
        pred = _pred_x(value=[[1.0], [2.0], [3.0]], x=[[1.0], [5.0], [20.0]])
        af = CORSDistance(search_pattern=(0.5, 0.0))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        scores = af.score(pred, reference=prepared)

        # Candidate distances are [1, 5, 10], so Delta_i=10 and the
        # beta=.5 threshold is 5. Equality is feasible by Eq. (1).
        np.testing.assert_array_equal(scores, [-np.inf, -2.0, -3.0])

    def test_explicit_delta_preserves_fixed_distance_scale(self) -> None:
        """An explicit delta keeps the legacy fixed-threshold behavior."""
        arc = _archive_x([0.0, 10.0])
        pred = _pred_x(value=[[1.0], [2.0]], x=[[5.0], [20.0]])
        af = CORSDistance(delta=5.0, search_pattern=(0.95, 0.0))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        scores = af.score(pred, reference=prepared)

        # Fixed delta gives threshold=.95*5=4.75; both candidates pass.
        np.testing.assert_array_equal(scores, [-1.0, -2.0])

    def test_delta_none_reflects_pool_bias_in_the_approximation(self) -> None:
        """A pool concentrated near the archive yields a smaller Delta_i."""
        arc = _archive_x([0.0, 10.0])
        pred = _pred_x(
            value=[[1.0], [2.0], [3.0], [4.0]],
            x=[[0.1], [0.2], [9.8], [9.9]],
        )
        af = CORSDistance(search_pattern=(0.95, 0.0))
        prepared = af.prepare(arc, rng=RNG, progress=_progress(0))

        scores = af.score(pred, reference=prepared)

        # Pool maximin distance is .2, so beta=.95 permits the two .2-away
        # points while excluding the two .1-away points.
        np.testing.assert_array_equal(scores, [-np.inf, -2.0, -3.0, -np.inf])

    @pytest.mark.parametrize("delta", [0.0, -1.0, float("nan"), float("inf")])
    def test_rejects_non_positive_or_non_finite_delta(self, delta: float) -> None:
        with pytest.raises(ValidationError, match="delta"):
            CORSDistance(delta=delta)

    @pytest.mark.parametrize(
        "search_pattern",
        [(1.1,), (-0.1,), (float("nan"),), (float("inf"),)],
    )
    def test_search_pattern_rejects_nonfinite_or_out_of_range_values(
        self, search_pattern: tuple[float, ...]
    ) -> None:
        with pytest.raises(ValidationError, match="search_pattern"):
            CORSDistance(search_pattern=search_pattern)

    def test_search_pattern_rejects_empty_tuple(self) -> None:
        with pytest.raises(ValidationError, match="search_pattern"):
            CORSDistance(search_pattern=())

    def test_search_pattern_accepts_all_zero_pattern(self) -> None:
        af = CORSDistance(search_pattern=(0.0,))

        assert af.search_pattern == (0.0,)


# ===========================================================================
# ProbabilityOfFeasibility Tests
# ===========================================================================
@pytest.mark.parametrize(
    "acquisition",
    (ProbabilityOfFeasibility(), ProductOfFeasibility()),
    ids=("one", "all"),
)
def test_feasibility_probability_is_the_share_of_feasible_samples(acquisition) -> None:
    constraints = [
        InequalityConstraint(lambda x: float(x[0]), threshold=0.75),
        EqualityConstraint(lambda x: float(x[1]), tolerance=0.5),
    ]
    mean, std = np.array([[0.5, 0.25], [1.0, -0.5]]), np.array([[0.5, 1.0], [2.0, 0.3]])
    with _standalone(acquisition, _problem_with_constraints(constraints), seed=0):
        found = acquisition.score(objective_prediction(value=mean, std=std), None)
    samples = np.random.default_rng(0).normal(mean, std, (100_000, 2, 2))
    used = 1 if isinstance(acquisition, ProbabilityOfFeasibility) else 2
    held = [abs(samples[..., 1]) <= 0.5, samples[..., 0] <= 0.75][::-1][:used]
    np.testing.assert_allclose(found, np.all(held, axis=0).mean(axis=0), atol=0.01)


class TestProbabilityOfFeasibility:
    """Tests for ProbabilityOfFeasibility acquisition function."""

    def test_requires_uncertainty(self) -> None:
        pred = objective_prediction(value=[[0.5]])
        with pytest.raises(TypeError, match="uncertainty"):
            ProbabilityOfFeasibility().score(pred, reference=None)

    def test_output_shape(self) -> None:
        pred = objective_prediction(value=np.zeros((5, 1)), std=np.ones((5, 1)))
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert scores.shape == (5,)

    def test_scores_in_0_1(self) -> None:
        """PoF scores are always in [0, 1]."""
        rng = np.random.default_rng(1)
        pred = objective_prediction(
            value=rng.standard_normal((20, 1)),
            std=np.abs(rng.standard_normal((20, 1))) + 0.01,
        )
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_pof_formula(self) -> None:
        """PoF = Phi(-mu / sigma)."""
        mu, sigma = -1.0, 0.5
        expected = norm.cdf((0.0 - mu) / sigma)
        pred = objective_prediction(value=[[mu]], std=[[sigma]])
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert scores[0] == pytest.approx(expected, rel=1e-5)

    def test_feasible_candidate_scores_near_one(self) -> None:
        """If mu << 0 (clearly feasible), PoF is near 1."""
        pred = objective_prediction(value=[[-10.0]], std=[[0.1]])
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert scores[0] > 0.99

    def test_infeasible_candidate_scores_near_zero(self) -> None:
        """If mu >> 0 (clearly infeasible), PoF is near 0."""
        pred = objective_prediction(value=[[10.0]], std=[[0.1]])
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert scores[0] < 0.01

    def test_bound_problem_inequality_threshold(self) -> None:
        problem = _problem_with_constraints(
            [InequalityConstraint(lambda x: float(x[0]), threshold=1.0)]
        )
        pred = objective_prediction(value=[[0.5]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred, reference=None)
        assert scores[0] == pytest.approx(norm.cdf((1.0 - 0.5) / 1.0), rel=1e-6)
        assert scores[0] > 0.5

    def test_bound_problem_equality_tolerance(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
                EqualityConstraint(lambda x: float(x[0]) - 2.0, tolerance=0.2),
            ]
        )
        pred = objective_prediction(value=[[0.1, 0.1]], std=[[1.0, 0.2]])
        acquisition = ProbabilityOfFeasibility(obj_idx=1)
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred, reference=None)
        expected = norm.cdf((0.2 - 0.1) / 0.2) - norm.cdf((-0.2 - 0.1) / 0.2)
        assert scores[0] == pytest.approx(expected, rel=1e-6)

    def test_bound_problem_without_constraints_keeps_zero_boundary(self) -> None:
        problem = _problem_with_constraints([])
        pred = objective_prediction(value=[[0.5]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred, reference=None)
        assert scores[0] == pytest.approx(norm.cdf(-0.5), rel=1e-6)

    def test_obj_idx(self) -> None:
        """obj_idx selects which objective (constraint) to evaluate."""
        pred = objective_prediction(
            value=[[-5.0, 5.0]],
            std=[[0.1, 0.1]],
        )
        s0 = ProbabilityOfFeasibility(obj_idx=0).score(pred, reference=None)
        s1 = ProbabilityOfFeasibility(obj_idx=1).score(pred, reference=None)
        assert s0[0] > 0.99  # mu=-5: clearly feasible
        assert s1[0] < 0.01  # mu=+5: clearly infeasible

    def test_bound_problem_maps_column_to_same_index_constraint(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=-1.0),
            ]
        )
        pred = objective_prediction(value=[[0.5, 0.5]], std=[[1.0, 1.0]])
        acquisition = ProbabilityOfFeasibility(obj_idx=0)
        with _standalone(acquisition, problem, seed=0):
            score = acquisition.score(pred)[0]
        assert score == pytest.approx(norm.cdf(0.5), rel=1e-6)

    def test_constraint_idx_selects_bound_constraint_independently_of_column(
        self,
    ) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=10.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility(obj_idx=0, constraint_idx=1)
        with _standalone(acquisition, problem, seed=0):
            score = acquisition.score(pred)[0]
        assert score == pytest.approx(norm.cdf(-5.0), rel=1e-6)
        other = ProbabilityOfFeasibility(obj_idx=0, constraint_idx=0)
        with _standalone(other, problem, seed=0):
            other_score = other.score(pred)[0]
        assert other_score == pytest.approx(norm.cdf(5.0), rel=1e-6)

    def test_constraint_idx_with_joint_feature_and_constraint_columns(self) -> None:
        problem = _problem_with_constraints(
            [InequalityConstraint(lambda x: float(x[0]), threshold=0.0)]
        )
        pred = objective_prediction(value=[[7.0, -1.0]], std=[[0.5, 0.5]])
        acquisition = ProbabilityOfFeasibility(obj_idx=1, constraint_idx=0)
        with _standalone(acquisition, problem, seed=0):
            score = acquisition.score(pred)[0]
        assert score == pytest.approx(norm.cdf(2.0), rel=1e-6)

    def test_mismatched_columns_with_nonzero_constraint_asks_for_constraint_idx(
        self,
    ) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=10.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility()
        with (
            _standalone(acquisition, problem, seed=0),
            pytest.raises(ValidationError, match="constraint_idx"),
        ):
            acquisition.score(pred)

    def test_mismatched_columns_with_zero_inequalities_compares_with_zero(
        self,
    ) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            score = acquisition.score(pred)[0]
        assert score == pytest.approx(norm.cdf(-5.0), rel=1e-6)

    def test_negative_obj_idx_is_rejected(self) -> None:
        pred = objective_prediction(value=[[-1.0]], std=[[1.0]])
        with pytest.raises(ValidationError, match="obj_idx"):
            ProbabilityOfFeasibility(obj_idx=-1).score(pred)

    def test_equality_probability_is_symmetric_in_mean(self) -> None:
        problem = _problem_with_constraints(
            [EqualityConstraint(lambda x: float(x[0]), tolerance=0.1)]
        )
        acquisition = ProbabilityOfFeasibility()
        pred = objective_prediction(
            value=[[9.0], [-9.0], [12.0], [-12.0]],
            std=[[1.0], [1.0], [1.0], [1.0]],
        )
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred)
        expected_9 = norm.cdf(0.1 - 9.0) - norm.cdf(-0.1 - 9.0)
        assert scores[0] == pytest.approx(expected_9, rel=1e-6, abs=0.0)
        assert scores[1] == scores[0]
        assert scores[0] > 0.0
        assert scores[3] == scores[2]
        assert scores[2] > 0.0

    def test_equality_zero_tolerance_is_refused(self) -> None:
        problem = _problem_with_constraints(
            [EqualityConstraint(lambda x: float(x[0]), tolerance=0.0)]
        )
        pred = objective_prediction(value=[[0.1]], std=[[1.0]])
        acquisition = ProbabilityOfFeasibility()
        with (
            _standalone(acquisition, problem, seed=0),
            pytest.raises(ValidationError, match="set a tolerance"),
        ):
            acquisition.score(pred)

    def test_zero_tolerance_of_another_constraint_is_accepted(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
                EqualityConstraint(lambda x: float(x[0]), tolerance=0.0),
            ]
        )
        pred = objective_prediction(value=[[0.5, 0.1]], std=[[1.0, 1.0]])
        acquisition = ProbabilityOfFeasibility(obj_idx=0)
        acquisition.check_problem(problem, None)
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred)
        assert scores[0] == pytest.approx(norm.cdf(0.5))


# ===========================================================================
# ProductOfFeasibility Tests
# ===========================================================================
class TestProductOfFeasibility:
    """Tests for ProductOfFeasibility acquisition function."""

    def test_requires_uncertainty(self) -> None:
        pred = objective_prediction(value=[[0.5, 0.5]])
        with pytest.raises(TypeError, match="uncertainty"):
            ProductOfFeasibility().score(pred, reference=None)

    def test_output_shape(self) -> None:
        pred = objective_prediction(value=np.zeros((5, 2)), std=np.ones((5, 2)))
        scores = ProductOfFeasibility().score(pred, reference=None)
        assert scores.shape == (5,)

    def test_scores_in_0_1(self) -> None:
        rng = np.random.default_rng(2)
        pred = objective_prediction(
            value=rng.standard_normal((20, 3)),
            std=np.abs(rng.standard_normal((20, 3))) + 0.01,
        )
        scores = ProductOfFeasibility().score(pred, reference=None)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_single_constraint_matches_pof(self) -> None:
        """With one constraint column, equals ProbabilityOfFeasibility(obj_idx=0)."""
        rng = np.random.default_rng(3)
        mu = rng.standard_normal((10, 1))
        sigma = np.abs(rng.standard_normal((10, 1))) + 0.01
        pred = objective_prediction(value=mu, std=sigma)
        pof_scores = ProbabilityOfFeasibility(obj_idx=0).score(pred)
        product_scores = ProductOfFeasibility().score(pred)
        np.testing.assert_allclose(product_scores, pof_scores, rtol=1e-6)

    def test_all_feasible_scores_near_one(self) -> None:
        """If all mu << 0, joint PoF is near 1."""
        pred = objective_prediction(value=[[-10.0, -10.0]], std=[[0.1, 0.1]])
        scores = ProductOfFeasibility().score(pred)
        assert scores[0] > 0.99

    def test_one_infeasible_constraint_pulls_score_to_zero(self) -> None:
        """Even if one constraint has mu >> 0, joint PoF is near 0."""
        pred = objective_prediction(value=[[-10.0, 10.0]], std=[[0.1, 0.1]])
        scores = ProductOfFeasibility().score(pred)
        assert scores[0] < 0.01

    def test_bound_problem_constraint_thresholds(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
                EqualityConstraint(lambda x: float(x[0]) - 2.0, tolerance=0.2),
            ]
        )
        pred = objective_prediction(value=[[0.5, 0.1]], std=[[1.0, 0.2]])
        acquisition = ProductOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred)
        expected = norm.cdf(0.5) * (
            norm.cdf((0.2 - 0.1) / 0.2) - norm.cdf((-0.2 - 0.1) / 0.2)
        )
        assert scores[0] == pytest.approx(expected, rel=1e-6)

    def test_bound_problem_without_constraints_keeps_zero_boundary(self) -> None:
        problem = _problem_with_constraints([])
        pred = objective_prediction(value=[[0.5, -0.25]], std=[[1.0, 0.5]])
        acquisition = ProductOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.score(pred)
        assert scores[0] == pytest.approx(
            norm.cdf(-0.5) * norm.cdf(0.25 / 0.5), rel=1e-6
        )

    def test_product_formula(self) -> None:
        """PoF_joint = Phi(-mu1/s1) * Phi(-mu2/s2)."""
        mu1, s1, mu2, s2 = -1.0, 0.5, 0.5, 1.0
        expected = norm.cdf(-mu1 / s1) * norm.cdf(-mu2 / s2)
        pred = objective_prediction(value=[[mu1, mu2]], std=[[s1, s2]])
        scores = ProductOfFeasibility().score(pred)
        assert scores[0] == pytest.approx(expected, rel=1e-5)

    def test_constraint_indices_select_bound_constraints_for_columns(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=10.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        selected = ProductOfFeasibility(constraint_indices=[1])
        with _standalone(selected, problem, seed=0):
            score = selected.score(pred)[0]
        assert score == pytest.approx(norm.cdf(-5.0), rel=1e-6)
        other = ProductOfFeasibility(constraint_indices=[0])
        with _standalone(other, problem, seed=0):
            other_score = other.score(pred)[0]
        assert other_score == pytest.approx(norm.cdf(5.0), rel=1e-6)

    def test_mismatched_columns_with_nonzero_constraint_asks_for_indices(
        self,
    ) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=10.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProductOfFeasibility()
        with (
            _standalone(acquisition, problem, seed=0),
            pytest.raises(ValidationError, match="constraint_indices"),
        ):
            acquisition.score(pred)

    def test_mismatched_columns_with_zero_inequalities_compares_with_zero(
        self,
    ) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProductOfFeasibility()
        with _standalone(acquisition, problem, seed=0):
            score = acquisition.score(pred)[0]
        assert score == pytest.approx(norm.cdf(-5.0), rel=1e-6)

    def test_constraint_indices_length_must_match_columns(self) -> None:
        problem = _problem_with_constraints(
            [
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
                InequalityConstraint(lambda x: float(x[0]), threshold=0.0),
            ]
        )
        pred = objective_prediction(value=[[5.0]], std=[[1.0]])
        acquisition = ProductOfFeasibility(constraint_indices=[0, 1])
        with (
            _standalone(acquisition, problem, seed=0),
            pytest.raises(ValidationError, match="constraint_indices"),
        ):
            acquisition.score(pred)

    def test_equality_zero_tolerance_is_refused(self) -> None:
        problem = _problem_with_constraints(
            [EqualityConstraint(lambda x: float(x[0]), tolerance=0.0)]
        )
        pred = objective_prediction(value=[[0.0]], std=[[1.0]])
        acquisition = ProductOfFeasibility()
        with (
            _standalone(acquisition, problem, seed=0),
            pytest.raises(ValidationError, match="set a tolerance"),
        ):
            acquisition.score(pred)


# ===========================================================================
# Direction-aware minimize-space conversion
# ===========================================================================
class TestDirectionSensitivity:
    """
    EI/LCB internally convert to minimize-space via ``direction`` before
    running their (minimize-only) formulas. Scoring (mu, sigma) under
    ``direction=+1`` (maximize) must mirror scoring (-mu, sigma) under
    ``direction=-1`` (minimize) exactly, since ``direction=-1`` is a no-op
    conversion (sign=+1.0), anchoring the maximize side to already-verified
    minimize behavior.
    """

    def test_ei_maximize_mirrors_minimize_negated(self) -> None:
        archive_rows = [[2.0], [0.0], [-1.0]]
        mu = np.array([[1.0], [3.0], [-2.0], [0.5]])
        sigma = np.full((4, 1), 0.5)

        af = ExpectedImprovement(xi=0.0)
        scores_max = score_in_direction(
            af, objective_prediction(mu, sigma), [1.0], _archive(archive_rows)
        )
        scores_min = score_in_direction(
            af,
            objective_prediction(-mu, sigma),
            None,
            _archive([[-v[0]] for v in archive_rows]),
        )

        np.testing.assert_allclose(scores_max, scores_min)
        assert np.argsort(scores_max).tolist() == np.argsort(scores_min).tolist()

    def test_lcb_maximize_mirrors_minimize_negated(self) -> None:
        mu = np.array([[1.0], [3.0], [-2.0], [0.5]])
        sigma = np.full((4, 1), 0.3)

        af = LowerConfidenceBound(kappa=1.5)
        scores_max = score_in_direction(af, objective_prediction(mu, sigma), [1.0])
        scores_min = score_in_direction(af, objective_prediction(-mu, sigma), None)

        np.testing.assert_allclose(scores_max, scores_min)
        assert np.argsort(scores_max).tolist() == np.argsort(scores_min).tolist()

    def test_ei_direction_none_matches_direction_minus_one(self) -> None:
        """Default (direction=None) is a no-op, same as an explicit -1."""
        pred = objective_prediction(value=[[1.5]], std=[[0.5]])
        archive = _archive([[2.0]])
        s_default = score_in_direction(ExpectedImprovement(), pred, None, archive)
        s_explicit = score_in_direction(ExpectedImprovement(), pred, [-1.0], archive)
        np.testing.assert_allclose(s_default, s_explicit)


class TestDirectionSensitiveOptOut:
    """PoF/ProductOfFeasibility/MaxUncertainty opt out via direction_sensitive=False."""

    def test_probability_of_feasibility_opts_out(self) -> None:
        assert ProbabilityOfFeasibility.direction_sensitive is False

    def test_product_of_feasibility_opts_out(self) -> None:
        assert ProductOfFeasibility.direction_sensitive is False

    def test_max_uncertainty_opts_out(self) -> None:
        assert MaxUncertainty.direction_sensitive is False

    def test_ei_lcb_parego_smsego_ehvi_are_direction_sensitive(self) -> None:
        assert ExpectedImprovement.direction_sensitive is True
        assert LowerConfidenceBound.direction_sensitive is True


def test_ei_reference_uses_only_finite_archive_rows() -> None:
    archive = _archive([[2.0], [-np.inf], [np.inf], [3.0]])
    acquisition = ExpectedImprovement()
    with _standalone(acquisition, _problem_with_constraints([]), seed=0):
        reference = acquisition.compute_reference(archive)
    np.testing.assert_array_equal(reference, [2.0])


def test_batch_ei_scores_ignore_infinite_archive_rows() -> None:
    with_infinities = _archive([[-np.inf], [2.0], [np.inf]])
    finite_only = _archive([[2.0]])
    prediction = objective_prediction(value=[[1.0], [3.0]], std=[[0.5], [0.5]])
    candidates = np.zeros((2, 1))
    acquisition = BatchExpectedImprovement(n_draws=8)
    with _standalone(acquisition, _problem_with_constraints([]), seed=0):
        with_infinite_result = acquisition.evaluate(
            candidates,
            prediction,
            with_infinities,
            np.random.default_rng(4),
            prepared=None,
            progress=_progress(0),
        )
        finite_result = acquisition.evaluate(
            candidates,
            prediction,
            finite_only,
            np.random.default_rng(4),
            prepared=None,
            progress=_progress(0),
        )
    np.testing.assert_allclose(with_infinite_result.scores, finite_result.scores)
    np.testing.assert_array_equal(
        with_infinite_result.artifacts["order"], finite_result.artifacts["order"]
    )
    np.testing.assert_allclose(
        with_infinite_result.artifacts["qei"], finite_result.artifacts["qei"]
    )


def test_ei_and_batch_ei_refuse_an_archive_with_only_infinite_objectives() -> None:
    archive = _archive([[np.inf], [-np.inf]])
    ei = ExpectedImprovement()
    with (
        _standalone(ei, _problem_with_constraints([]), seed=0),
        pytest.raises(
            ValidationError,
            match="no row inside the bounds with finite objective values",
        ),
    ):
        ei.compute_reference(archive)
    batch = BatchExpectedImprovement(n_draws=4)
    prediction = objective_prediction(value=[[1.0]], std=[[0.5]])
    with (
        _standalone(batch, _problem_with_constraints([]), seed=0),
        pytest.raises(
            ValidationError,
            match="no row inside the bounds with finite objective values",
        ),
    ):
        batch.evaluate(
            np.zeros((1, 1)),
            prediction,
            archive,
            np.random.default_rng(0),
            prepared=None,
            progress=_progress(0),
        )


def test_an_acquisition_channel_resolves_prediction_value_properties() -> None:
    from saealib.surrogate.prediction import PredictionChannel

    value = np.array([[10.0], [20.0]])
    std = np.array([[1.5], [2.5]])
    covariance = np.eye(2)
    samples = np.ones((2, 3, 1))
    objective = PredictionChannel(value=np.array([[1.0], [2.0]]), std=np.ones((2, 1)))
    stored = PredictionChannel(
        value=value,
        std=std,
        covariance=covariance,
        samples=samples,
    )

    class ValueChannel(PointwiseAcquisition):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = True

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            assert prediction.value is stored.value
            assert prediction.std is stored.std
            assert prediction.covariance is stored.covariance
            assert prediction.samples is stored.samples
            assert prediction.channels["objective"].value is objective.value
            assert prediction.channels["value"].value is stored.value
            return prediction.value[:, 0]

    prediction = SurrogatePrediction(
        channels={
            "objective": objective,
            "value": stored,
        }
    )
    result = ValueChannel().evaluate(
        np.zeros((2, 1)),
        prediction,
        None,
        rng=np.random.default_rng(0),
        progress=_progress(0),
    )
    np.testing.assert_array_equal(result.scores, [10.0, 20.0])
    np.testing.assert_array_equal(prediction.value, [[1.0], [2.0]])
    assert prediction.value is objective.value
    assert prediction.channels["objective"].value is objective.value


def test_a_custom_acquisition_evaluate_reads_its_declared_channel() -> None:
    from saealib.acquisition import AcquisitionResult
    from saealib.surrogate.prediction import PredictionChannel

    class DirectValue(AcquisitionFunction):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
            **options,
        ):
            del candidates_x, archive, rng, prepared, progress, options
            return AcquisitionResult(scores=prediction.value[:, 0].copy())

    prediction = SurrogatePrediction(
        channels={
            "objective": PredictionChannel(np.array([[1.0], [2.0]])),
            "value": PredictionChannel(np.array([[10.0], [20.0]])),
        }
    )
    result = DirectValue().evaluate(
        np.zeros((2, 1)),
        prediction,
        None,
        rng=np.random.default_rng(0),
        progress=_progress(0),
    )
    np.testing.assert_array_equal(result.scores, [10.0, 20.0])


def test_a_pointwise_acquisition_score_reads_its_declared_channel_directly() -> None:
    from saealib.surrogate.prediction import PredictionChannel

    class ValueScore(PointwiseAcquisition):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    prediction = SurrogatePrediction(
        channels={
            "objective": PredictionChannel(np.array([[1.0], [2.0]])),
            "value": PredictionChannel(np.array([[10.0], [20.0]])),
        }
    )
    np.testing.assert_array_equal(ValueScore().score(prediction), [10.0, 20.0])


def test_mean_and_lcb_use_the_kind_and_direction_of_their_channel() -> None:
    class ValueMean(MeanPrediction):
        channel = "value"

    class ValueLCB(LowerConfidenceBound):
        channel = "value"

    objective = PredictionChannel(np.array([[4.0], [3.0], [2.0], [1.0]]), kind="score")
    value = PredictionChannel(
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        std=np.zeros((4, 1)),
        kind="objective",
    )
    prediction = SurrogatePrediction({"objective": objective, "value": value})
    problem = _problem_with_constraints([])
    for acquisition, expected in (
        (ValueMean(), [-1.0, -2.0, -3.0, -4.0]),
        (ValueLCB(kappa=0.0), [-1.0, -2.0, -3.0, -4.0]),
        (ValueMean(weights=[2.0]), [-2.0, -4.0, -6.0, -8.0]),
    ):
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.evaluate(
                np.zeros((4, 1)),
                prediction,
                None,
                rng=np.random.default_rng(0),
                progress=_progress(0),
            ).scores
        np.testing.assert_array_equal(scores, expected)

    score_only = PredictionChannel(
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        std=np.zeros((4, 1)),
        kind="score",
    )
    only_score = SurrogatePrediction({"value": score_only})
    for acquisition in (ValueMean(), ValueLCB(kappa=0.0)):
        with _standalone(acquisition, problem, seed=0):
            scores = acquisition.evaluate(
                np.zeros((4, 1)),
                only_score,
                None,
                rng=np.random.default_rng(0),
                progress=_progress(0),
            ).scores
        np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0, 4.0])
    weighted = ValueMean(weights=[2.0])
    with _standalone(weighted, problem, seed=0):
        scores = weighted.evaluate(
            np.zeros((4, 1)),
            only_score,
            None,
            rng=np.random.default_rng(0),
            progress=_progress(0),
        ).scores
    np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0, 4.0])


def test_the_declared_channel_applies_only_to_the_prediction_handed_over() -> None:
    from saealib.acquisition import AcquisitionResult

    class Direct(PointwiseAcquisition):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            other = SurrogatePrediction(
                {
                    "objective": PredictionChannel(np.array([[100.0], [200.0]])),
                    "value": PredictionChannel(np.array([[999.0], [999.0]])),
                }
            )
            return prediction.value[:, 0] + other.value[:, 0]

    class DirectEvaluate(AcquisitionFunction):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
            **options,
        ):
            del candidates_x, archive, rng, prepared, progress, options
            other = SurrogatePrediction(
                {
                    "objective": PredictionChannel(np.array([[100.0], [200.0]])),
                    "value": PredictionChannel(np.array([[999.0], [999.0]])),
                }
            )
            return AcquisitionResult(scores=prediction.value[:, 0] + other.value[:, 0])

    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(np.array([[1.0], [2.0]])),
            "value": PredictionChannel(np.array([[10.0], [20.0]])),
        }
    )
    for acquisition in (Direct(), DirectEvaluate()):
        result = acquisition.evaluate(
            np.zeros((2, 1)),
            prediction,
            None,
            rng=np.random.default_rng(0),
            progress=_progress(0),
        )
        np.testing.assert_array_equal(result.scores, [110.0, 220.0])


def test_the_declared_channel_reaches_threads_without_a_context_variable() -> None:
    class Threaded(PointwiseAcquisition):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: prediction.value[:, 0].copy()).result()

    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(np.array([[1.0], [2.0]])),
            "value": PredictionChannel(np.array([[10.0], [20.0]])),
        }
    )
    scores = Threaded().score(prediction)
    np.testing.assert_array_equal(scores, [10.0, 20.0])


def test_a_missing_declared_channel_raises_from_score_and_evaluate() -> None:
    class ValueScore(PointwiseAcquisition):
        channel = "value"
        reads = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    prediction = SurrogatePrediction(
        {"objective": PredictionChannel(np.array([[1.0], [2.0]]))}
    )
    acquisition = ValueScore()
    with pytest.raises(ConfigurationError) as direct:
        acquisition.score(prediction)
    with pytest.raises(ConfigurationError) as evaluated:
        acquisition.evaluate(
            np.zeros((2, 1)),
            prediction,
            None,
            rng=np.random.default_rng(0),
            progress=_progress(0),
        )
    assert direct.value.code == evaluated.value.code == "missing_acquisition_channel"


@pytest.mark.parametrize(
    ("base", "kwargs"),
    ((MeanPrediction, {}), (LowerConfidenceBound, {"kappa": 0.0})),
    ids=("mean", "lcb"),
)
@pytest.mark.parametrize("call", ("evaluate", "score"))
def test_a_nested_score_of_the_same_acquisition_keeps_its_decision(
    base: Any, kwargs: dict[str, Any], call: str
) -> None:
    class Clipping(base):  # type: ignore[valid-type, misc]
        reads = ("objective", "score")
        requires_uncertainty = True

        def score(self, prediction, reference=None, rng=None):
            clipped = SurrogatePrediction.objective(
                np.clip(prediction.value, 0.0, 3.0),
                std=None if prediction.std is None else np.zeros_like(prediction.std),
            )
            return super().score(clipped, reference, rng)

    acquisition = Clipping(**kwargs)
    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(
                np.array([[1.0], [2.0], [3.0], [4.0]]),
                std=np.zeros((4, 1)),
                kind="score",
            )
        }
    )
    problem = _problem_with_constraints([])
    with _standalone(acquisition, problem, seed=0):
        if call == "evaluate":
            scores = acquisition.evaluate(
                np.zeros((4, 1)),
                prediction,
                None,
                rng=np.random.default_rng(0),
                prepared=None,
                progress=_progress(0),
            ).scores
        else:
            scores = acquisition.score(prediction, None)
    np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0, 3.0])


@pytest.mark.parametrize("call", ("evaluate", "score"))
def test_a_nested_score_keeps_the_outer_channel(call: str) -> None:
    class SelectedValue(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            return super().score(prediction.select_channel("value"), reference, rng)

    acquisition = SelectedValue()
    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(
                np.array([[10.0], [20.0], [30.0], [40.0]]), kind="score"
            ),
            "value": PredictionChannel(
                np.array([[1.0], [2.0], [3.0], [4.0]]), kind="score"
            ),
        }
    )
    problem = _problem_with_constraints([])
    with _standalone(acquisition, problem, seed=0):
        if call == "evaluate":
            scores = acquisition.evaluate(
                np.zeros((4, 1)),
                prediction,
                None,
                rng=np.random.default_rng(0),
                prepared=None,
                progress=_progress(0),
            ).scores
        else:
            scores = acquisition.score(prediction, None)
    np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0, 4.0])


def test_a_nested_score_keeps_the_outer_direction_for_objective_kind() -> None:
    class Relabel(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            relabeled = SurrogatePrediction(
                {"objective": PredictionChannel(prediction.value, kind="score")}
            )
            return super().score(relabeled, reference, rng)

    acquisition = Relabel()
    prediction = SurrogatePrediction.objective(np.array([[1.0], [2.0], [3.0], [4.0]]))
    problem = _problem_with_constraints([])
    with _standalone(acquisition, problem, seed=0):
        scores = acquisition.evaluate(
            np.zeros((4, 1)),
            prediction,
            None,
            rng=np.random.default_rng(0),
            prepared=None,
            progress=_progress(0),
        ).scores
    np.testing.assert_array_equal(scores, [-1.0, -2.0, -3.0, -4.0])


def test_another_acquisition_inside_a_score_decides_for_itself() -> None:
    class ValueMean(MeanPrediction):
        channel = "value"

    inner = ValueMean()
    seen: list[np.ndarray] = []

    class Outer(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            seen.append(inner.score(prediction, reference, rng))
            return super().score(prediction, reference, rng)

    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(
                np.array([[1.0], [2.0], [3.0], [4.0]]), kind="score"
            ),
            "value": PredictionChannel(
                np.array([[10.0], [20.0], [30.0], [40.0]]), kind="objective"
            ),
        }
    )
    acquisition = Outer()
    problem = _problem_with_constraints([])
    with _standalone(acquisition, problem, seed=0):
        scores = acquisition.evaluate(
            np.zeros((4, 1)),
            prediction,
            None,
            rng=np.random.default_rng(0),
            prepared=None,
            progress=_progress(0),
        ).scores
    np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0, 4.0])
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], [-10.0, -20.0, -30.0, -40.0])


def test_a_prediction_that_is_not_a_surrogate_prediction_is_accepted() -> None:
    class DuckPrediction:
        def __init__(self, value: np.ndarray) -> None:
            self.channels = {"objective": PredictionChannel(value)}
            self.value = value
            self.std = None

    prediction = DuckPrediction(np.array([[1.0], [2.0]]))
    acquisition = MeanPrediction()
    problem = _problem_with_constraints([])
    with _standalone(acquisition, problem, seed=0):
        scores = acquisition.evaluate(
            np.zeros((2, 1)),
            prediction,  # type: ignore[arg-type]
            None,
            rng=np.random.default_rng(0),
            prepared=None,
            progress=_progress(0),
        ).scores
    np.testing.assert_array_equal(scores, [-1.0, -2.0])
    np.testing.assert_array_equal(acquisition.score(prediction, None), [-1.0, -2.0])


def test_a_composite_part_declaring_another_channel_is_refused() -> None:
    from saealib.acquisition import CompositeAcquisition

    class WinRatePart(PointwiseAcquisition):
        channel = "win_rate"
        reads = ("score",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    prediction = SurrogatePrediction(
        {"c": PredictionChannel(np.array([[0.2], [0.8]]), kind="score")}
    )
    composite = CompositeAcquisition({"c": WinRatePart()}, lambda parts: parts[0])
    for options in ({}, {"prepared": None}):
        with pytest.raises(ConfigurationError) as raised:
            composite.evaluate(
                np.zeros((2, 1)),
                prediction,
                None,
                rng=np.random.default_rng(0),
                progress=_progress(0),
                **options,
            )
        assert raised.value.code == "missing_acquisition_channel"
