"""
Tests for SklearnGPR.

Covers:
- SklearnGPR: fit/predict, single/multi-objective, std population
- provides_uncertainty flag
- Custom kernel
- Integration with EI, LCB, MaxUncertainty, PoF acquisition functions
- Integration with Global
"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.surrogate_fixtures import acquisition_call_arguments

from saealib.acquisition import (
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    ProbabilityOfFeasibility,
)
from saealib.execution._component_streams import _standalone
from saealib.population import Archive, PopulationAttribute
from saealib.space import VectorSpace
from saealib.surrogate import SklearnGPR, SurrogatePrediction
from saealib.surrogate.manager import Global

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
DIM = 2
N_SAMPLES = 20


@pytest.fixture
def test_x():
    rng = np.random.default_rng(7)
    return rng.uniform(-1.0, 1.0, size=(5, DIM))


@pytest.fixture
def fitted_gp(single_objective_training_data):
    X, y = single_objective_training_data
    gp = SklearnGPR()
    gp.fit(X, y)
    return gp


@pytest.fixture
def archive_1obj():
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(1,)),
    ]
    arc = Archive(attrs, init_capacity=30)
    rng = np.random.default_rng(42)
    for _ in range(N_SAMPLES):
        x = rng.uniform(-2.0, 2.0, size=DIM)
        f = np.array([np.sum(x**2)])
        arc.add(x=x, f=f)
    return arc


@pytest.fixture
def candidates():
    rng = np.random.default_rng(7)
    return rng.uniform(-1.0, 1.0, size=(5, DIM))


# ===========================================================================
# SklearnGPR Tests
# ===========================================================================
class TestSklearnGPRSurrogate:
    def test_fit_predict_1obj(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        gp = SklearnGPR()
        gp.fit(X, y)
        pred = gp.predict(test_x)
        assert isinstance(pred, SurrogatePrediction)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, two_objective_training_data, test_x) -> None:
        X, y = two_objective_training_data
        gp = SklearnGPR()
        gp.fit(X, y)
        pred = gp.predict(test_x)
        assert pred.value.shape == (5, 2)

    def test_predict_1d_input(self, fitted_gp, single_objective_training_data) -> None:
        X, _ = single_objective_training_data
        pred = fitted_gp.predict(X[0])
        assert pred.value.shape == (1, 1)

    def test_std_populated(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        assert pred.std is not None

    def test_std_shape_matches_value(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        assert pred.std.shape == pred.value.shape

    def test_std_shape_2obj(self, two_objective_training_data, test_x) -> None:
        X, y = two_objective_training_data
        gp = SklearnGPR()
        gp.fit(X, y)
        pred = gp.predict(test_x)
        assert pred.std is not None
        assert pred.std.shape == (5, 2)

    def test_std_nonnegative(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        assert pred.std is not None
        assert np.all(pred.std >= 0.0)

    def test_provides_uncertainty_class_attribute(self) -> None:
        assert SklearnGPR.provides_uncertainty is True

    def test_has_uncertainty_true(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        assert pred.has_uncertainty is True

    def test_custom_kernel(self, single_objective_training_data, test_x) -> None:
        from sklearn.gaussian_process.kernels import Matern

        X, y = single_objective_training_data
        gp = SklearnGPR(kernel=Matern(nu=2.5))
        gp.fit(X, y)
        pred = gp.predict(test_x)
        assert pred.value.shape == (5, 1)
        assert pred.std is not None

    def test_refit_different_nobj(
        self, single_objective_training_data, two_objective_training_data, test_x
    ) -> None:
        X1, y1 = single_objective_training_data
        X2, y2 = two_objective_training_data
        gp = SklearnGPR()
        gp.fit(X1, y1)
        gp.fit(X2, y2)
        pred = gp.predict(test_x)
        assert pred.value.shape == (5, 2)
        assert pred.std is not None
        assert pred.std.shape == (5, 2)

    def test_models_are_cloned_per_objective(self, two_objective_training_data) -> None:
        X, y = two_objective_training_data
        gp = SklearnGPR()
        gp.fit(X, y)
        assert gp._models is not None
        assert gp._models[0] is not gp._models[1]

    @pytest.mark.parametrize("case", ["default", "explicit", "none"])
    def test_fitted_kernel_for_default_explicit_and_none(self, case: str) -> None:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern

        from saealib.registry import to_spec

        train_x = np.linspace(-1.0, 1.0, 12).reshape(-1, 1)
        train_y = np.sin(train_x[:, 0])
        if case == "default":
            gp = SklearnGPR()
            kernel: Any = gp.estimator.kernel
            assert isinstance(kernel.k1, ConstantKernel)
            assert kernel.k1.constant_value == 1.0
            assert kernel.k1.constant_value_bounds == "fixed"
            assert isinstance(kernel.k2, RBF)
            assert kernel.k2.length_scale == 1.0
            assert kernel.k2.length_scale_bounds == "fixed"
            assert to_spec(gp)["params"] == {}
            gp.fit(train_x, train_y)
            assert gp._models is not None
            fitted: Any = gp._models[0].kernel_
            assert fitted.k1.constant_value == 1.0
            assert fitted.k1.constant_value_bounds == "fixed"
            assert fitted.k2.length_scale == 1.0
            assert fitted.k2.length_scale_bounds == "fixed"
        elif case == "explicit":
            explicit = Matern(nu=2.5, length_scale=0.7, length_scale_bounds="fixed")
            gp = SklearnGPR(kernel=explicit)
            assert gp.estimator.kernel == explicit
            assert gp.kwargs == {"kernel": explicit}
            gp.fit(train_x, train_y)
            assert gp._models is not None
            fitted = gp._models[0].kernel_
            assert isinstance(fitted, Matern)
            assert fitted.nu == 2.5
            assert fitted.length_scale == 0.7
        else:
            gp = SklearnGPR(kernel=None)
            assert gp.estimator.kernel is None
            assert gp.kwargs == {"kernel": None}
            assert to_spec(gp)["params"] == {"kernel": None}
            gp.fit(train_x, train_y)
            assert gp._models is not None
            assert gp._models[0].kernel is None
            reference = GaussianProcessRegressor(kernel=None).fit(train_x, train_y)
            assert repr(gp._models[0].kernel_) == repr(reference.kernel_)

    def test_default_kernel_keeps_predictions_distinct_on_few_rows(self) -> None:
        rng = np.random.default_rng(2)
        train_x = rng.uniform(-1.0, 1.0, size=(12, 3))
        train_y = rng.normal(size=12)
        query = rng.uniform(-1.0, 1.0, size=(4, 3))
        gp = SklearnGPR()
        gp.fit(train_x, train_y)
        pred = gp.predict(query)
        assert np.ptp(pred.value[:, 0]) > 1e-6


# ===========================================================================
# SklearnGPR + Acquisition Function Integration Tests
# ===========================================================================
class TestSklearnGPRSurrogateWithAcquisition:
    def test_ei_integration(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        scores = ExpectedImprovement().score(pred, reference=1.0)
        assert scores.shape == (5,)
        assert np.all(scores >= 0.0)

    def test_lcb_integration(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        scores = LowerConfidenceBound().score(pred, reference=None)
        assert scores.shape == (5,)

    def test_max_uncertainty_integration(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        scores = MaxUncertainty().score(pred, reference=None)
        assert scores.shape == (5,)
        assert np.all(scores >= 0.0)

    def test_pof_integration(self, fitted_gp, test_x) -> None:
        pred = fitted_gp.predict(test_x)
        scores = ProbabilityOfFeasibility().score(pred, reference=None)
        assert scores.shape == (5,)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)


# ===========================================================================
# Integration: Global
# ===========================================================================
class TestSklearnGPRSurrogateManager:
    def test_global_manager_ei(self, archive_1obj, candidates) -> None:
        acquisition = ExpectedImprovement()
        manager = Global(SklearnGPR())
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **acquisition_call_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)
        assert np.all(scores >= 0.0)
        assert prediction.value.shape == (len(candidates), 1)
        assert prediction.std is not None

    def test_global_manager_lcb(self, archive_1obj, candidates) -> None:
        acquisition = LowerConfidenceBound()
        manager = Global(SklearnGPR())
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **acquisition_call_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)

    def test_global_manager_max_uncertainty(self, archive_1obj, candidates) -> None:
        acquisition = MaxUncertainty()
        manager = Global(SklearnGPR())
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **acquisition_call_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)


# ===========================================================================
# GPSurrogate removed alias
# ===========================================================================
class TestGPSurrogateRemoved:
    def test_deprecated_module_no_longer_exists(self) -> None:
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("saealib.surrogate._deprecated")

    def test_not_accessible_from_surrogate_package(self) -> None:
        import saealib.surrogate

        assert not hasattr(saealib.surrogate, "GPSurrogate")

    def test_not_accessible_from_top_level(self) -> None:
        import saealib

        assert not hasattr(saealib, "GPSurrogate")
