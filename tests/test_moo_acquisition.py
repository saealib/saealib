"""
Tests for MOO acquisition functions: ParEGOAcquisition, SMSEGOAcquisition,
EHVIAcquisition.
"""

import warnings

import numpy as np
import pytest
from _support.surrogate_fixtures import (
    acquisition_call_arguments,
    objective_prediction,
    score_in_direction,
)

from saealib import InequalityConstraint, Problem, standalone
from saealib.acquisition import (
    EHVIAcquisition,
    ParEGOAcquisition,
    SMSEGOAcquisition,
)
from saealib.exceptions import ValidationError
from saealib.population import Archive, PopulationAttribute

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _archive(*rows):
    """Build an Archive from objective-value rows (2-objective assumed)."""
    n_obj = len(rows[0])
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(1,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(n_obj,)),
    ]
    arc = Archive(attrs, init_capacity=len(rows) + 5)
    for i, f_row in enumerate(rows):
        arc.add(x=np.array([float(i)]), f=np.asarray(f_row, dtype=float))
    return arc


# ===========================================================================
# ParEGOAcquisition
# ===========================================================================
class TestParEGOAcquisition:
    def test_requires_uncertainty(self) -> None:
        arc = _archive([1.0, 2.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=[[0.5, 1.5]])
        with pytest.raises(TypeError, match="uncertainty"):
            af.score(pred, ref)

    def test_output_shape(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=np.zeros((5, 2)), std=np.ones((5, 2)))
        scores = af.score(pred, ref)
        assert scores.shape == (5,)

    def test_nonnegative(self) -> None:
        rng = np.random.default_rng(1)
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        af = ParEGOAcquisition(rng=rng)
        ref = af.compute_reference(arc)
        pred = objective_prediction(
            value=rng.standard_normal((20, 2)),
            std=np.abs(rng.standard_normal((20, 2))) + 0.1,
        )
        scores = af.score(pred, ref)
        assert np.all(scores >= 0.0)

    def test_better_candidate_scores_higher(self) -> None:
        """Candidate near ideal point scores higher than one far away."""
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        rng = np.random.default_rng(42)
        af = ParEGOAcquisition(alpha=0.05, rng=rng)
        ref = af.compute_reference(arc)
        # Candidate A: near ideal = (1,1)
        # Candidate B: far from ideal
        pred = objective_prediction(
            value=[[1.1, 1.1], [5.0, 5.0]],
            std=[[0.1, 0.1], [0.1, 0.1]],
        )
        scores = af.score(pred, ref)
        assert scores[0] >= scores[1]

    def test_compute_reference_returns_tuple(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        ref = af.compute_reference(arc)
        z_star, weights, f_best = ref
        assert z_star.shape == (2,)
        assert weights.shape == (2,)
        assert weights.sum() == pytest.approx(1.0, rel=1e-6)
        assert np.all(weights >= 0)
        assert isinstance(f_best, float)

    def test_ideal_point_is_component_min(self) -> None:
        arc = _archive([1.0, 5.0], [3.0, 2.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        z_star, _, _ = af.compute_reference(arc)
        np.testing.assert_array_equal(z_star, [1.0, 2.0])

    def test_alpha_zero_is_pure_tchebycheff(self) -> None:
        """alpha=0 reduces to pure Tchebycheff; aug term is zero."""
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        rng = np.random.default_rng(7)
        af = ParEGOAcquisition(alpha=0.0, rng=rng)
        ref = af.compute_reference(arc)
        # Should still produce valid EI scores
        pred = objective_prediction(value=[[0.5, 0.5]], std=[[0.1, 0.1]])
        scores = af.score(pred, ref)
        assert scores.shape == (1,)
        assert scores[0] >= 0.0


def test_ehvi_standalone_generator_uses_shared_entry(monkeypatch) -> None:
    from saealib.execution import _random_streams

    calls: list[int | None] = []
    sentinel = np.random.default_rng(7)

    def generator(seed: int | None = None) -> np.random.Generator:
        calls.append(seed)
        return sentinel

    monkeypatch.setattr(_random_streams, "_standalone_generator", generator)
    acquisition = EHVIAcquisition(n_samples=4, reference_point=[3.0, 3.0])
    assert acquisition._rng is sentinel
    assert calls == [None]

    explicit = np.random.default_rng(5)
    other = EHVIAcquisition(rng=explicit)
    assert other._rng is explicit
    assert calls == [None]


def test_parego_standalone_generator_uses_shared_entry(monkeypatch) -> None:
    from saealib.execution import _random_streams

    calls: list[int | None] = []
    sentinel = np.random.default_rng(7)

    def generator(seed: int | None = None) -> np.random.Generator:
        calls.append(seed)
        return sentinel

    monkeypatch.setattr(_random_streams, "_standalone_generator", generator)
    acquisition = ParEGOAcquisition(alpha=0.1)
    assert acquisition._rng is sentinel
    assert calls == [None]

    explicit = np.random.default_rng(5)
    other = ParEGOAcquisition(rng=explicit)
    assert other._rng is explicit
    assert calls == [None]


# ===========================================================================
# SMSEGOAcquisition
# ===========================================================================
class TestSMSEGOAcquisition:
    def test_requires_uncertainty(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = SMSEGOAcquisition()
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=[[0.5, 0.5]])
        with pytest.raises(TypeError, match="uncertainty"):
            af.score(pred, ref)

    def test_output_shape(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = SMSEGOAcquisition(reference_point=[3.0, 3.0])
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=np.zeros((6, 2)), std=np.ones((6, 2)) * 0.1)
        scores = af.score(pred, ref)
        assert scores.shape == (6,)

    def test_nonnegative(self) -> None:
        arc = _archive([1.0, 3.0], [2.0, 1.5], [3.0, 1.0])
        af = SMSEGOAcquisition(reference_point=[5.0, 5.0])
        ref = af.compute_reference(arc)
        pred = objective_prediction(
            value=np.random.default_rng(0).standard_normal((10, 2)) + 2,
            std=np.ones((10, 2)) * 0.5,
        )
        scores = af.score(pred, ref)
        assert np.all(scores >= 0.0)

    def test_dominated_candidate_scores_zero(self) -> None:
        """A candidate dominated by the Pareto front has HVI=0."""
        arc = _archive([1.0, 1.0])
        af = SMSEGOAcquisition(reference_point=[3.0, 3.0])
        ref = af.compute_reference(arc)
        # LCB well above the Pareto point → dominated
        pred = objective_prediction(value=[[2.0, 2.0]], std=[[0.01, 0.01]])
        scores = af.score(pred, ref)
        assert scores[0] == pytest.approx(0.0, abs=1e-9)

    def test_improving_candidate_positive_hvi(self) -> None:
        """A non-dominated candidate with low LCB has positive HVI."""
        arc = _archive([2.0, 2.0])
        af = SMSEGOAcquisition(reference_point=[4.0, 4.0])
        ref = af.compute_reference(arc)
        # LCB(x) = [0.5, 0.5] — non-dominated, within ref box
        pred = objective_prediction(value=[[0.6, 0.6]], std=[[0.1, 0.1]])
        # lam=1 → lcb = [0.5, 0.5]
        scores = af.score(pred, ref)
        assert scores[0] > 0.0

    def test_outside_ref_box_scores_zero(self) -> None:
        """A candidate with LCB outside the reference box scores zero."""
        arc = _archive([1.0, 1.0])
        af = SMSEGOAcquisition(reference_point=[2.0, 2.0])
        ref = af.compute_reference(arc)
        # LCB = mu - sigma = [3.0-0.1, 1.0-0.1] = [2.9, 0.9] — f1 > ref[0]
        pred = objective_prediction(value=[[3.0, 1.0]], std=[[0.1, 0.1]])
        scores = af.score(pred, ref)
        assert scores[0] == pytest.approx(0.0, abs=1e-9)

    def test_auto_reference_point(self) -> None:
        """Auto-computed reference point should be strictly > nadir."""
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        af = SMSEGOAcquisition()
        _, ref, _ = af.compute_reference(arc)
        assert np.all(ref > arc.f.max(axis=0))

    def test_lam_parameter(self) -> None:
        """Higher lam → more pessimistic LCB → generally lower or equal HVI."""
        arc = _archive([2.0, 2.0])
        ref_pt = np.array([5.0, 5.0])
        # mu=[1.5, 1.5], std=[0.5, 0.5]: lam=1→lcb=[1.0,1.0], lam=2→lcb=[0.5,0.5]
        pred = objective_prediction(value=[[1.5, 1.5]], std=[[0.5, 0.5]])
        af1 = SMSEGOAcquisition(lam=1.0, reference_point=ref_pt)
        af2 = SMSEGOAcquisition(lam=2.0, reference_point=ref_pt)
        ref1 = af1.compute_reference(arc)
        ref2 = af2.compute_reference(arc)
        s1 = af1.score(pred, ref1)
        s2 = af2.score(pred, ref2)
        # lam=2 gives smaller lcb → larger improvement region
        assert s2[0] >= s1[0]


# ===========================================================================
# EHVIAcquisition
# ===========================================================================
class TestEHVIAcquisition:
    def test_requires_uncertainty(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = EHVIAcquisition(rng=np.random.default_rng(0))
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=[[0.5, 0.5]])
        with pytest.raises(TypeError, match="uncertainty"):
            af.score(pred, ref)

    def test_output_shape(self) -> None:
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        af = EHVIAcquisition(
            n_samples=32,
            reference_point=[3.0, 3.0],
            rng=np.random.default_rng(0),
        )
        ref = af.compute_reference(arc)
        pred = objective_prediction(value=np.zeros((5, 2)), std=np.ones((5, 2)) * 0.1)
        scores = af.score(pred, ref)
        assert scores.shape == (5,)

    def test_nonnegative(self) -> None:
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        af = EHVIAcquisition(
            n_samples=32,
            reference_point=[5.0, 5.0],
            rng=np.random.default_rng(0),
        )
        ref = af.compute_reference(arc)
        rng = np.random.default_rng(1)
        pred = objective_prediction(
            value=rng.standard_normal((8, 2)) + 2.0,
            std=np.abs(rng.standard_normal((8, 2))) + 0.1,
        )
        scores = af.score(pred, ref)
        assert np.all(scores >= 0.0)

    def test_dominated_region_scores_near_zero(self) -> None:
        """Candidate well dominated by Pareto front has near-zero EHVI."""
        arc = _archive([1.0, 1.0])
        af = EHVIAcquisition(
            n_samples=64,
            reference_point=[3.0, 3.0],
            rng=np.random.default_rng(0),
        )
        ref = af.compute_reference(arc)
        # mu=[2.5, 2.5], tiny std → nearly all samples are dominated
        pred = objective_prediction(value=[[2.5, 2.5]], std=[[0.001, 0.001]])
        scores = af.score(pred, ref)
        assert scores[0] < 0.01

    def test_improving_candidate_positive_ehvi(self) -> None:
        """Candidate that is likely to improve HV has positive EHVI."""
        arc = _archive([2.0, 2.0])
        af = EHVIAcquisition(
            n_samples=128,
            reference_point=[4.0, 4.0],
            rng=np.random.default_rng(0),
        )
        ref = af.compute_reference(arc)
        # mu=[0.5, 0.5], small std → most samples non-dominated
        pred = objective_prediction(value=[[0.5, 0.5]], std=[[0.1, 0.1]])
        scores = af.score(pred, ref)
        assert scores[0] > 0.0

    def test_better_candidate_scores_higher(self) -> None:
        """Candidate closer to ideal point has higher EHVI."""
        arc = _archive([2.0, 2.0])
        af = EHVIAcquisition(
            n_samples=256,
            reference_point=[4.0, 4.0],
            rng=np.random.default_rng(0),
        )
        ref = af.compute_reference(arc)
        pred = objective_prediction(
            value=[[0.5, 0.5], [1.5, 1.5]],
            std=[[0.05, 0.05], [0.05, 0.05]],
        )
        scores = af.score(pred, ref)
        assert scores[0] > scores[1]

    def test_auto_reference_point(self) -> None:
        arc = _archive([1.0, 3.0], [3.0, 1.0])
        af = EHVIAcquisition(n_samples=16, rng=np.random.default_rng(0))
        _, ref, _ = af.compute_reference(arc)
        assert np.all(ref > arc.f.max(axis=0))

    def test_n_samples_parameter(self) -> None:
        """n_samples affects variance but both runs give valid shapes."""
        arc = _archive([1.0, 2.0], [2.0, 1.0])
        pred = objective_prediction(value=[[0.5, 0.5]], std=[[0.1, 0.1]])
        ref_pt = [3.0, 3.0]
        for n in [16, 128]:
            af = EHVIAcquisition(
                n_samples=n,
                reference_point=ref_pt,
                rng=np.random.default_rng(0),
            )
            ref = af.compute_reference(arc)
            scores = af.score(pred, ref)
            assert scores.shape == (1,)
            assert scores[0] >= 0.0


# ===========================================================================
# Direction-aware minimize-space conversion
# ===========================================================================
class TestParEGODirectionSensitivity:
    """ParEGO's z_star must reflect the raw-space *maximum* under direction=+1."""

    def test_z_star_is_negated_max_under_maximize_direction(self) -> None:
        arc = _archive([1.0, 5.0], [3.0, 2.0], [0.5, 4.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        z_star, _, _ = af.prepare(
            arc, direction=[1.0, 1.0], **acquisition_call_arguments()
        )
        raw_max = arc.f.max(axis=0)
        np.testing.assert_array_almost_equal(z_star, -raw_max)

    def test_z_star_is_raw_min_under_minimize_direction(self) -> None:
        """direction=-1 is a no-op; z_star equals the raw archive minimum."""
        arc = _archive([1.0, 5.0], [3.0, 2.0], [0.5, 4.0])
        af = ParEGOAcquisition(rng=np.random.default_rng(0))
        z_star, _, _ = af.compute_reference(arc)
        np.testing.assert_array_almost_equal(z_star, arc.f.min(axis=0))


class TestSMSEGODirectionSensitivity:
    """Under direction=+1, larger predicted values must score higher."""

    def test_maximize_prefers_larger_predicted_values(self) -> None:
        arc = _archive([1.0, 1.0])
        af = SMSEGOAcquisition(reference_point=[0.0, 0.0])
        pred_better = objective_prediction(value=[[3.0, 3.0]], std=[[0.01, 0.01]])
        pred_worse = objective_prediction(value=[[1.5, 1.5]], std=[[0.01, 0.01]])
        s_better = score_in_direction(af, pred_better, [1.0, 1.0], arc)
        s_worse = score_in_direction(af, pred_worse, [1.0, 1.0], arc)
        assert s_better[0] > s_worse[0]


class TestEHVIDirectionSensitivity:
    """Under direction=+1, candidates closer to the maximizing ideal score higher."""

    def test_maximize_prefers_larger_predicted_values(self) -> None:
        arc = _archive([1.0, 1.0])
        af = EHVIAcquisition(
            n_samples=128,
            reference_point=[0.0, 0.0],
            rng=np.random.default_rng(0),
        )
        pred_better = objective_prediction(value=[[3.0, 3.0]], std=[[0.1, 0.1]])
        pred_worse = objective_prediction(value=[[1.2, 1.2]], std=[[0.1, 0.1]])
        s_better = score_in_direction(af, pred_better, [1.0, 1.0], arc)
        s_worse = score_in_direction(af, pred_worse, [1.0, 1.0], arc)
        assert s_better[0] > s_worse[0]


def test_moo_acquisition_references_ignore_infinite_archive_rows() -> None:
    with_infinities = _archive(
        [1.0, 2.0], [np.inf, 0.0], [0.0, np.inf], [3.0, 4.0], [2.0, 1.0]
    )
    finite_only = _archive([1.0, 2.0], [3.0, 4.0], [2.0, 1.0])
    for factory in (
        lambda: ParEGOAcquisition(rng=np.random.default_rng(0)),
        lambda: EHVIAcquisition(n_samples=4, rng=np.random.default_rng(0)),
        lambda: SMSEGOAcquisition(),
    ):
        reference_infinite = factory().compute_reference(with_infinities)
        reference_finite = factory().compute_reference(finite_only)
        for left, right in zip(reference_infinite, reference_finite, strict=True):
            np.testing.assert_allclose(left, right)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: ParEGOAcquisition(rng=np.random.default_rng(0)),
        lambda: EHVIAcquisition(n_samples=4, rng=np.random.default_rng(0)),
        lambda: SMSEGOAcquisition(),
    ),
)
def test_moo_acquisition_refuses_archive_with_only_infinite_objectives(factory) -> None:
    archive = _archive([np.inf, np.inf], [-np.inf, np.inf])
    with pytest.raises(
        ValidationError, match="no row inside the bounds with finite objective values"
    ):
        factory().compute_reference(archive)


def _constrained_problem(constraint):
    return Problem(
        func=lambda x: 0.0,
        dim=1,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0],
        ub=[1.0],
        constraints=[constraint],
    )


def _constrained_archive(rows):
    n_obj = len(rows[0][0])
    n_constraints = len(rows[0][1])
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(1,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(n_obj,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(n_constraints,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    arc = Archive(attrs, init_capacity=len(rows) + 4)
    for index, (f_row, g_row, cv) in enumerate(rows):
        arc.add(
            x=np.array([float(index)]),
            f=np.asarray(f_row, dtype=float),
            g=np.asarray(g_row, dtype=float),
            cv=float(cv),
        )
    return arc


def test_parego_ignores_infeasible_archive_objectives() -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    feasible_rows = [
        ([1.0, 2.0], [-1.0], 0.0),
        ([2.0, 1.0], [-1.0], 0.0),
    ]
    base = _constrained_archive([*feasible_rows, ([0.0, 0.0], [1.0], 1.0)])
    changed = _constrained_archive([*feasible_rows, ([100.0, 100.0], [1.0], 1.0)])
    prediction = objective_prediction(
        value=np.array([[1.5, 1.5], [3.0, 3.0]]),
        std=np.array([[0.2, 0.2], [0.2, 0.2]]),
    )

    def evaluate(archive):
        acquisition = ParEGOAcquisition(rng=np.random.default_rng(0))
        with standalone(acquisition, problem=problem, rng=np.random.default_rng(0)):
            reference = acquisition.compute_reference(archive)
            scores = acquisition.score(prediction, reference)
        return reference, scores

    base_reference, base_scores = evaluate(base)
    changed_reference, changed_scores = evaluate(changed)
    assert base_reference is not None and changed_reference is not None
    np.testing.assert_allclose(base_reference[0], [1.0, 1.0])
    np.testing.assert_allclose(changed_reference[0], [1.0, 1.0])
    np.testing.assert_allclose(base_reference[1], changed_reference[1])
    assert base_reference[2] == pytest.approx(changed_reference[2])
    np.testing.assert_allclose(base_scores, changed_scores)


def test_parego_returns_none_and_ones_when_no_row_is_feasible() -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    archive = _constrained_archive([([1.0, 2.0], [1.0], 1.0), ([2.0, 1.0], [2.0], 2.0)])
    prediction = objective_prediction(
        value=np.array([[1.5, 1.5], [3.0, 3.0]]),
        std=np.array([[0.2, 0.2], [0.2, 0.2]]),
    )
    acquisition = ParEGOAcquisition(rng=np.random.default_rng(0))
    with standalone(acquisition, problem=problem, rng=np.random.default_rng(0)):
        reference = acquisition.compute_reference(archive)
        scores = acquisition.score(prediction, reference)
    assert reference is None
    np.testing.assert_array_equal(scores, np.ones(2))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(
            n_samples=32, reference_point=[4.0, 4.0], rng=np.random.default_rng(0)
        ),
        lambda: SMSEGOAcquisition(reference_point=[4.0, 4.0]),
    ],
)
def test_fixed_reference_hypervolume_acquisitions_ignore_infeasible_rows(
    factory,
) -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    feasible_rows = [
        ([1.0, 2.0], [-1.0], 0.0),
        ([2.0, 1.0], [-1.0], 0.0),
    ]
    base = _constrained_archive([*feasible_rows, ([0.0, 0.0], [1.0], 1.0)])
    changed = _constrained_archive([*feasible_rows, ([10.0, 10.0], [1.0], 1.0)])
    prediction = objective_prediction(
        value=np.array([[1.5, 1.5], [3.0, 3.0]]),
        std=np.array([[0.2, 0.2], [0.2, 0.2]]),
    )

    def evaluate(archive):
        acquisition = factory()
        with standalone(
            acquisition, problem=problem, rng=np.random.default_rng(0)
        ) as bound:
            reference = bound.compute_reference(archive)
            assert reference is not None
            scores = bound.score(prediction, reference, np.random.default_rng(1))
            return reference, scores

    base_reference, base_scores = evaluate(base)
    changed_reference, changed_scores = evaluate(changed)
    np.testing.assert_allclose(base_reference[0], [[1.0, 2.0], [2.0, 1.0]])
    np.testing.assert_allclose(changed_reference[0], [[1.0, 2.0], [2.0, 1.0]])
    np.testing.assert_allclose(base_reference[1], [4.0, 4.0])
    np.testing.assert_allclose(changed_reference[1], [4.0, 4.0])
    np.testing.assert_allclose(base_scores, changed_scores)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(n_samples=32, rng=np.random.default_rng(0)),
        lambda: SMSEGOAcquisition(),
    ],
)
def test_auto_reference_point_uses_all_rows_and_pareto_uses_feasible_rows(
    factory,
) -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    archive = _constrained_archive(
        [([1.0, 1.0], [-1.0], 0.0), ([0.0, 5.0], [1.0], 1.0)]
    )
    acquisition = factory()
    with standalone(acquisition, problem=problem, rng=np.random.default_rng(0)):
        reference = acquisition.compute_reference(archive)
    assert reference is not None
    pareto_f, ref, base_hv = reference
    np.testing.assert_allclose(pareto_f, [[1.0, 1.0]])
    np.testing.assert_allclose(ref, [1.1, 5.4])
    assert base_hv > 0.0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(
            n_samples=32, reference_point=[4.0, 4.0], rng=np.random.default_rng(0)
        ),
        lambda: SMSEGOAcquisition(reference_point=[3.0, 3.0]),
    ],
)
def test_supplied_reference_point_is_preserved(factory) -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    archive = _constrained_archive(
        [([1.0, 2.0], [-1.0], 0.0), ([2.0, 1.0], [-1.0], 0.0)]
    )
    acquisition = factory()
    with standalone(acquisition, problem=problem, rng=np.random.default_rng(0)):
        reference = acquisition.compute_reference(archive)
    assert reference is not None
    expected = [4.0, 4.0] if isinstance(acquisition, EHVIAcquisition) else [3.0, 3.0]
    np.testing.assert_allclose(reference[1], expected)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(
            n_samples=16, reference_point=[5.0, 5.0], rng=np.random.default_rng(0)
        ),
        lambda: SMSEGOAcquisition(reference_point=[5.0, 5.0]),
    ],
)
def test_hypervolume_acquisitions_return_ones_without_feasible_rows(factory) -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    archive = _constrained_archive([([1.0, 1.0], [1.0], 1.0), ([2.0, 2.0], [2.0], 2.0)])
    prediction = objective_prediction(
        value=np.array([[1.5, 1.5], [3.0, 3.0]]),
        std=np.array([[0.2, 0.2], [0.2, 0.2]]),
    )
    acquisition = factory()
    with standalone(acquisition, problem=problem, rng=np.random.default_rng(0)):
        reference = acquisition.compute_reference(archive)
        scores = acquisition.score(prediction, reference)
    assert reference is None
    np.testing.assert_array_equal(scores, np.ones(2))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(
            n_samples=16, reference_point=[4.0, 4.0], rng=np.random.default_rng(0)
        ),
        lambda: SMSEGOAcquisition(reference_point=[4.0, 4.0]),
        lambda: ParEGOAcquisition(rng=np.random.default_rng(0)),
    ],
)
def test_reported_moo_reference_example_warns_unbound_and_binds_in_standalone(
    factory,
) -> None:
    from saealib import EqualityConstraint

    problem = _constrained_problem(EqualityConstraint(lambda x: 0.0, tolerance=0.1))
    archive = _constrained_archive(
        [([1.0, 1.0], [0.05], 0.05), ([3.0, 3.0], [0.0], 0.0)]
    )
    acquisition = factory()
    with pytest.warns(RuntimeWarning, match="infeasible rows") as caught:
        unbound = acquisition.compute_reference(archive, rng=np.random.default_rng(0))
    assert len(caught) == 1
    assert unbound is not None
    expected = (
        [1.0, 1.0] if isinstance(acquisition, ParEGOAcquisition) else [[1.0, 1.0]]
    )
    np.testing.assert_allclose(unbound[0], expected)

    with (
        standalone(acquisition, problem=problem, rng=np.random.default_rng(0)) as bound,
        warnings.catch_warnings(record=True) as caught_bound,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        bound_reference = bound.compute_reference(archive, rng=np.random.default_rng(0))
    assert [item for item in caught_bound if item.category is RuntimeWarning] == []
    assert bound_reference is not None
    np.testing.assert_allclose(bound_reference[0], expected)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EHVIAcquisition(n_samples=16, rng=np.random.default_rng(0)),
        lambda: SMSEGOAcquisition(),
        lambda: ParEGOAcquisition(rng=np.random.default_rng(0)),
    ],
)
def test_moo_acquisitions_zero_nonfinite_prediction_without_feasible_rows(
    factory,
) -> None:
    problem = _constrained_problem(InequalityConstraint(lambda x: 0.0))
    archive = _constrained_archive([([1.0, 2.0], [1.0], 1.0), ([2.0, 1.0], [2.0], 2.0)])
    prediction = objective_prediction(
        value=np.array([[np.inf, 1.0], [2.0, 2.0]]),
        std=np.array([[0.2, 0.2], [0.2, 0.2]]),
    )
    acquisition = factory()
    with standalone(
        acquisition, problem=problem, rng=np.random.default_rng(0)
    ) as bound:
        reference = bound.compute_reference(archive, rng=np.random.default_rng(0))
        scores = bound.score(prediction, reference)
    assert reference is None
    np.testing.assert_array_equal(scores, [0.0, 1.0])
