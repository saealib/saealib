"""

Tests for sklearn-based surrogate adapters.

Covers:
- SklearnSurrogate: fit/predict, single/multi-objective, missing sklearn
- SklearnSVMSurrogate, SklearnNNSurrogate, SklearnRFRSurrogate: smoke tests
- SklearnXGBSurrogate, SklearnLGBMSurrogate: smoke tests
- Integration with GlobalSurrogateManager
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from _support.narrowing import random_state_tuple

from saealib.acquisition import MeanPrediction
from saealib.component import Position
from saealib.execution._component_streams import _standalone
from saealib.execution._random_streams import (
    _external_seed,
    _RandomStreams,
)
from saealib.execution.driving import Progress
from saealib.population import Archive, PopulationAttribute
from saealib.space import VectorSpace
from saealib.surrogate.accuracy import RMSE, KFoldAccuracyEvaluator
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.sklearn_surrogate import (
    SklearnClassificationSurrogate,
    SklearnLGBMSurrogate,
    SklearnNNSurrogate,
    SklearnRFCClassificationSurrogate,
    SklearnRFRSurrogate,
    SklearnSurrogate,
    SklearnSVCClassificationSurrogate,
    SklearnSVMSurrogate,
    SklearnXGBSurrogate,
)


class _ProblemDouble:
    direction = (-1.0,)
    n_obj = 1


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
DIM = 2
N_SAMPLES = 20


def _acquisition_arguments():
    """Return the generator and counters an unbound acquisition call takes."""
    return {
        "rng": np.random.default_rng(0),
        "progress": Progress(step=0, fe=0, decision_count=0, gen=0),
    }


class _FailingEstimator:
    def __init__(self, fail_value: float | None = None) -> None:
        self.fail_value = fail_value

    def get_params(self, deep: bool = False) -> dict[str, float | None]:
        return {"fail_value": self.fail_value}

    def set_params(self, **params: object):
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def fit(self, x: np.ndarray, y: np.ndarray):
        values = np.asarray(y, dtype=float).ravel()
        if self.fail_value is not None and values[0] == self.fail_value:
            self.value_ = -1.0
            raise RuntimeError("fit failed")
        self.value_ = float(np.mean(values))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value_)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probability = np.full(len(x), self.value_)
        return np.column_stack([1.0 - probability, probability])


@pytest.fixture
def train_data_1obj():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, size=(N_SAMPLES, DIM))
    y = np.sum(X**2, axis=1)
    return X, y


@pytest.fixture
def train_data_2obj():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.0, 2.0, size=(N_SAMPLES, DIM))
    y = np.column_stack([np.sum(X**2, axis=1), np.sum((X - 2.0) ** 2, axis=1)])
    return X, y


@pytest.fixture
def test_x():
    rng = np.random.default_rng(7)
    return rng.uniform(-1.0, 1.0, size=(5, DIM))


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
# SklearnSurrogate Tests
# ===========================================================================
class TestSklearnSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        from sklearn.linear_model import Ridge

        X, y = train_data_1obj
        s = SklearnSurrogate(Ridge())
        s.fit(X, y)
        pred = s.predict(test_x)
        assert isinstance(pred, SurrogatePrediction)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        from sklearn.linear_model import Ridge

        X, y = train_data_2obj
        s = SklearnSurrogate(Ridge())
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 2)

    def test_predict_1d_input(self, train_data_1obj) -> None:
        from sklearn.linear_model import Ridge

        X, y = train_data_1obj
        s = SklearnSurrogate(Ridge())
        s.fit(X, y)
        pred = s.predict(X[0])  # 1D input
        assert pred.value.shape == (1, 1)

    def test_std_is_none(self, train_data_1obj, test_x) -> None:
        from sklearn.linear_model import Ridge

        X, y = train_data_1obj
        s = SklearnSurrogate(Ridge())
        s.fit(X, y)
        assert s.predict(test_x).std is None

    def test_refit_different_nobj(
        self, train_data_1obj, train_data_2obj, test_x
    ) -> None:
        from sklearn.linear_model import Ridge

        X1, y1 = train_data_1obj
        X2, y2 = train_data_2obj
        s = SklearnSurrogate(Ridge())
        s.fit(X1, y1)
        s.fit(X2, y2)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 2)

    def test_missing_sklearn_raises(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "sklearn", None)
        monkeypatch.setitem(sys.modules, "sklearn.base", None)
        with pytest.raises(ImportError, match="scikit-learn"):
            from sklearn.linear_model import Ridge

            SklearnSurrogate(Ridge())

    def test_estimator_is_cloned_per_objective(self, train_data_2obj) -> None:
        from sklearn.linear_model import Ridge

        X, y = train_data_2obj
        estimator = Ridge()
        s = SklearnSurrogate(estimator)
        s.fit(X, y)
        assert s._models is not None
        assert s._models[0] is not s._models[1]
        assert s._models[0] is not estimator

    def test_fit_never_fits_the_template_estimator(
        self, train_data_2obj, test_x
    ) -> None:
        from sklearn.exceptions import NotFittedError
        from sklearn.linear_model import Ridge
        from sklearn.utils.validation import check_is_fitted

        X, y = train_data_2obj
        estimator = Ridge()
        s = SklearnSurrogate(estimator)
        s.fit(X, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)
        assert all(hasattr(model, "coef_") for model in s._models or [])
        assert s.predict(test_x).value.shape == (5, 2)

    def test_refit_copies_last_working_model_and_warm_start_accumulates(
        self, train_data_1obj
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj
        estimator = RandomForestRegressor(
            n_estimators=10, warm_start=True, random_state=0
        )
        s = SklearnSurrogate(estimator)
        s.fit(X, y)
        first = s._models[0]
        assert len(first.estimators_) == 10
        first.set_params(n_estimators=20)

        s.fit(X, y)

        second = s._models[0]
        assert second is not first
        assert len(second.estimators_) == 20

    def test_failed_fit_keeps_last_working_models_and_n_obj(
        self, train_data_2obj, test_x
    ) -> None:
        X, y = train_data_2obj
        s = SklearnSurrogate(_FailingEstimator(fail_value=-999.0))
        s.fit(X, y)
        models = s._models
        n_obj = s.n_obj
        prediction = s.predict(test_x).value.copy()
        failing = np.full((len(X), 1), -999.0)

        with pytest.raises(RuntimeError, match="fit failed"):
            s.fit(X + 1.0, failing)

        assert s._models is models
        assert s.n_obj == n_obj
        np.testing.assert_array_equal(s.predict(test_x).value, prediction)

    def test_second_bound_fit_decides_seeding_from_the_template(
        self, train_data_1obj, train_data_2obj, binary_labels
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        X2, y2 = train_data_2obj
        regression = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
        reference = _RandomStreams(seed=23).stream(Position.root())
        first_expected = [_external_seed(reference) for _ in range(2)]
        second_expected = [_external_seed(reference) for _ in range(2)]
        with _standalone(regression, _ProblemDouble(), seed=23):
            regression.fit(X2, y2)
            assert [
                model.random_state for model in regression._models
            ] == first_expected
            regression.fit(X2, y2)
            assert [
                model.random_state for model in regression._models
            ] == second_expected
            assert regression.rng.bit_generator.state == reference.bit_generator.state
            assert regression.estimator.random_state is None

        X1, _ = train_data_1obj
        classification = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5)
        )
        reference = _RandomStreams(seed=29).stream(Position.root())
        first_seed = _external_seed(reference)
        second_seed = _external_seed(reference)
        with _standalone(classification, _ProblemDouble(), seed=29):
            classification.fit(X1, binary_labels)
            assert classification._model.random_state == first_seed
            classification.fit(X1, binary_labels)
            assert classification._model.random_state == second_seed
            assert (
                classification.rng.bit_generator.state == reference.bit_generator.state
            )
            assert classification.estimator.random_state is None

    def test_bound_fit_with_unset_random_state_uses_position_stream(
        self, train_data_1obj, test_x
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj

        def run(seed: int) -> np.ndarray:
            s = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
            with _standalone(s, _ProblemDouble(), seed=seed):
                s.fit(X, y)
                assert s.estimator.random_state is None
                assert isinstance(s._models[0].random_state, int)
                return s.predict(test_x).value.copy()

        first = run(11)
        np.testing.assert_array_equal(run(11), first)
        assert not np.array_equal(run(12), first)

    def test_multi_objective_draws_one_seed_per_objective_model(
        self, train_data_2obj
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_2obj
        s = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
        reference = _RandomStreams(seed=19).stream(Position.root())
        expected = [_external_seed(reference) for _ in range(2)]
        with _standalone(s, _ProblemDouble(), seed=19):
            s.fit(X, y)
            assert [model.random_state for model in s._models] == expected
            assert s.rng.bit_generator.state == reference.bit_generator.state

    def test_explicit_random_state_depends_only_on_its_value(
        self, train_data_1obj, test_x
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj

        def run(component_seed: int, random_state: int) -> np.ndarray:
            s = SklearnSurrogate(
                RandomForestRegressor(n_estimators=5, random_state=random_state)
            )
            with _standalone(s, _ProblemDouble(), seed=component_seed):
                before = s.rng.bit_generator.state
                s.fit(X, y)
                assert s.rng.bit_generator.state == before
                assert s._models[0].random_state == random_state
                return s.predict(test_x).value.copy()

        zero = run(17, 0)
        np.testing.assert_array_equal(run(23, 0), zero)
        assert not np.array_equal(run(17, 1), zero)

    def test_pipeline_seeds_nested_random_state_from_position_stream(
        self, train_data_1obj, test_x
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X, y = train_data_1obj

        def run(seed: int) -> tuple[np.ndarray, int]:
            surrogate = SklearnSurrogate(
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("forest", RandomForestRegressor(n_estimators=5)),
                    ]
                )
            )
            reference = _RandomStreams(seed=seed).stream(Position.root())
            expected = _external_seed(reference)
            with _standalone(surrogate, _ProblemDouble(), seed=seed):
                surrogate.fit(X, y)
                models = surrogate._models
                assert models is not None
                forest = models[0].named_steps["forest"]
                assert forest.random_state == expected
                assert surrogate.estimator.named_steps["forest"].random_state is None
                assert (
                    surrogate.rng.bit_generator.state == reference.bit_generator.state
                )
                return surrogate.predict(test_x).value.copy(), expected

        first, first_seed = run(11)
        repeated, repeated_seed = run(11)
        np.testing.assert_array_equal(repeated, first)
        assert repeated_seed == first_seed
        other, other_seed = run(12)
        assert other_seed != first_seed
        assert not np.array_equal(other, first)

    def test_pipeline_seeds_every_unset_nested_random_state(
        self, train_data_1obj
    ) -> None:
        from sklearn.decomposition import PCA
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline

        X, y = train_data_1obj
        surrogate = SklearnSurrogate(
            Pipeline(
                [
                    ("pca", PCA(n_components=1)),
                    ("forest", RandomForestRegressor(n_estimators=5)),
                ]
            )
        )
        reference = _RandomStreams(seed=13).stream(Position.root())
        expected = [_external_seed(reference) for _ in range(2)]
        with _standalone(surrogate, _ProblemDouble(), seed=13):
            surrogate.fit(X, y)
            models = surrogate._models
            assert models is not None
            steps = models[0].named_steps
            assert steps["forest"].random_state == expected[0]
            assert steps["pca"].random_state == expected[1]
            assert surrogate.rng.bit_generator.state == reference.bit_generator.state

    def test_pipeline_keeps_explicit_nested_random_state(self, train_data_1obj) -> None:
        from sklearn.decomposition import PCA
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline

        X, y = train_data_1obj
        surrogate = SklearnSurrogate(
            Pipeline(
                [
                    ("pca", PCA(n_components=1, random_state=3)),
                    ("forest", RandomForestRegressor(n_estimators=5)),
                ]
            )
        )
        reference = _RandomStreams(seed=17).stream(Position.root())
        expected = _external_seed(reference)
        with _standalone(surrogate, _ProblemDouble(), seed=17):
            surrogate.fit(X, y)
            models = surrogate._models
            assert models is not None
            steps = models[0].named_steps
            assert steps["pca"].random_state == 3
            assert steps["forest"].random_state == expected
            assert surrogate.rng.bit_generator.state == reference.bit_generator.state

    def test_pipeline_ignores_disabled_step_named_like_random_state(
        self, train_data_1obj
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline

        X, y = train_data_1obj
        surrogate = SklearnSurrogate(
            Pipeline(
                [
                    ("optional_random_state", None),
                    ("random_state", None),
                    (
                        "forest",
                        RandomForestRegressor(n_estimators=5, random_state=11),
                    ),
                ]
            )
        )
        with _standalone(surrogate, _ProblemDouble(), seed=19):
            before = surrogate.rng.bit_generator.state
            surrogate.fit(X, y)
            models = surrogate._models
            assert models is not None
            assert models[0].named_steps["optional_random_state"] is None
            assert models[0].named_steps["random_state"] is None
            assert models[0].named_steps["forest"].random_state == 11
            assert surrogate.rng.bit_generator.state == before

    def test_parameter_merely_suffixed_with_random_state_is_not_seeded(
        self, train_data_1obj
    ) -> None:
        from sklearn.base import BaseEstimator, RegressorMixin

        class SuffixEstimator(BaseEstimator, RegressorMixin):
            def __init__(self, random_state=None, custom_random_state=None):
                self.random_state = random_state
                self.custom_random_state = custom_random_state

            def fit(self, x, y):
                self.fitted_ = True
                return self

            def predict(self, x):
                return np.zeros(len(x))

        X, y = train_data_1obj
        reference = _RandomStreams(seed=23).stream(Position.root())
        expected = _external_seed(reference)
        surrogate = SklearnSurrogate(SuffixEstimator())
        with _standalone(surrogate, _ProblemDouble(), seed=23):
            surrogate.fit(X, y)
            models = surrogate._models
            assert models is not None
            assert models[0].random_state == expected
            assert models[0].custom_random_state is None
            assert surrogate.rng.bit_generator.state == reference.bit_generator.state

    def test_estimator_without_random_state_draws_nothing(
        self, train_data_1obj
    ) -> None:
        from sklearn.linear_model import LinearRegression

        X, y = train_data_1obj
        s = SklearnSurrogate(LinearRegression())
        with _standalone(s, _ProblemDouble(), seed=7):
            before = s.rng.bit_generator.state
            s.fit(X, y)
            assert s.rng.bit_generator.state == before

    def test_unbound_fit_does_not_seed_and_uses_global_randomness(
        self, train_data_1obj, test_x
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj
        global_state = np.random.get_state()  # noqa: NPY002
        try:
            np.random.seed(3)  # noqa: NPY002
            first = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
            first.fit(X, y)
            assert first.estimator.random_state is None
            assert first._models[0].random_state is None
            expected = first.predict(test_x).value.copy()
            np.random.seed(3)  # noqa: NPY002
            second = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
            second.fit(X, y)
            np.testing.assert_array_equal(second.predict(test_x).value, expected)
            np.random.seed(4)  # noqa: NPY002
            third = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
            third.fit(X, y)
            assert not np.array_equal(third.predict(test_x).value, expected)
        finally:
            np.random.set_state(global_state)  # noqa: NPY002

    def test_accuracy_evaluation_uses_run_stream_not_global_rng(
        self, train_data_1obj
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj

        def run(global_seed: int) -> float:
            saved = np.random.get_state()  # noqa: NPY002
            try:
                np.random.seed(global_seed)  # noqa: NPY002
                before = random_state_tuple(
                    np.random.get_state()  # noqa: NPY002
                )[1].copy()
                surrogate = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
                with _standalone(surrogate, _ProblemDouble(), seed=23):
                    stream_before = surrogate.rng.bit_generator.state
                    accuracy = KFoldAccuracyEvaluator(
                        metrics=[RMSE()], n_splits=2
                    ).evaluate(surrogate, X, y)
                    assert surrogate.rng.bit_generator.state == stream_before
                assert np.array_equal(
                    before,
                    random_state_tuple(np.random.get_state())[1],  # noqa: NPY002
                )
            finally:
                np.random.set_state(saved)  # noqa: NPY002
            return accuracy.metrics["rmse"]

        first = run(0)
        assert first > 0.0
        assert run(999) == first

    def test_accuracy_evaluation_keeps_explicit_random_state(
        self, train_data_1obj
    ) -> None:
        from sklearn.ensemble import RandomForestRegressor

        X, y = train_data_1obj

        def run(seed: int) -> float:
            surrogate = SklearnSurrogate(
                RandomForestRegressor(n_estimators=5, random_state=3)
            )
            with _standalone(surrogate, _ProblemDouble(), seed=seed):
                before = surrogate.rng.bit_generator.state
                accuracy = KFoldAccuracyEvaluator(
                    metrics=[RMSE()], n_splits=2
                ).evaluate(surrogate, X, y)
                assert surrogate.rng.bit_generator.state == before
            return accuracy.metrics["rmse"]

        first = run(7)
        assert first > 0.0
        assert run(23) == first


# ===========================================================================
# SklearnSVMSurrogate Tests
# ===========================================================================
class TestSklearnSVMSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        s = SklearnSVMSurrogate()
        X, y = train_data_1obj
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        s = SklearnSVMSurrogate()
        X, y = train_data_2obj
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 2)

    def test_kwargs_forwarded(self) -> None:
        from sklearn.svm import SVR

        s = SklearnSVMSurrogate(kernel="linear", C=10.0)
        assert isinstance(s.estimator, SVR)
        assert s.estimator.kernel == "linear"
        assert s.estimator.C == 10.0


# ===========================================================================
# SklearnNNSurrogate Tests
# ===========================================================================
class TestSklearnNNSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        s = SklearnNNSurrogate(max_iter=200, random_state=0)
        X, y = train_data_1obj
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        s = SklearnNNSurrogate(max_iter=200, random_state=0)
        X, y = train_data_2obj
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 2)


# ===========================================================================
# SklearnRFRSurrogate Tests
# ===========================================================================
class TestSklearnRFRSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        s = SklearnRFRSurrogate(n_estimators=10, random_state=0)
        X, y = train_data_1obj
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        s = SklearnRFRSurrogate(n_estimators=10, random_state=0)
        X, y = train_data_2obj
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 2)


# ===========================================================================
# SklearnXGBSurrogate Tests
# ===========================================================================
class TestSklearnXGBSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        s = SklearnXGBSurrogate(n_estimators=10, random_state=0, verbosity=0)
        X, y = train_data_1obj
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        s = SklearnXGBSurrogate(n_estimators=10, random_state=0, verbosity=0)
        X, y = train_data_2obj
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 2)

    def test_missing_xgboost_raises(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "xgboost", None)
        with pytest.raises(ImportError, match="xgboost"):
            SklearnXGBSurrogate()


# ===========================================================================
# SklearnLGBMSurrogate Tests
# ===========================================================================
class TestSklearnLGBMSurrogate:
    def test_fit_predict_1obj(self, train_data_1obj, test_x) -> None:
        s = SklearnLGBMSurrogate(n_estimators=10, random_state=0, verbose=-1)
        X, y = train_data_1obj
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, train_data_2obj, test_x) -> None:
        s = SklearnLGBMSurrogate(n_estimators=10, random_state=0, verbose=-1)
        X, y = train_data_2obj
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 2)

    def test_missing_lightgbm_raises(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "lightgbm", None)
        with pytest.raises(ImportError, match="lightgbm"):
            SklearnLGBMSurrogate()


# ===========================================================================
# Integration: GlobalSurrogateManager
# ===========================================================================
class TestSklearnSurrogateIntegration:
    def test_global_manager_svm(self, archive_1obj, candidates) -> None:
        acquisition = MeanPrediction()
        manager = GlobalSurrogateManager(SklearnSVMSurrogate())
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **_acquisition_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)
        assert prediction.value.shape == (len(candidates), 1)

    def test_global_manager_rfr(self, archive_1obj, candidates) -> None:
        acquisition = MeanPrediction()
        manager = GlobalSurrogateManager(
            SklearnRFRSurrogate(n_estimators=10, random_state=0)
        )
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **_acquisition_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)

    def test_global_manager_xgb(self, archive_1obj, candidates) -> None:
        acquisition = MeanPrediction()
        manager = GlobalSurrogateManager(
            SklearnXGBSurrogate(n_estimators=10, verbosity=0)
        )
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **_acquisition_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)

    def test_global_manager_lgbm(self, archive_1obj, candidates) -> None:
        acquisition = MeanPrediction()
        manager = GlobalSurrogateManager(
            SklearnLGBMSurrogate(n_estimators=10, verbose=-1)
        )
        problem = SimpleNamespace(
            space=VectorSpace(DIM, [-1.0] * DIM, [1.0] * DIM),
            direction=(-1.0,),
            n_obj=1,
        )
        with _standalone(manager, problem, seed=0):
            prediction = manager.predict(candidates, archive_1obj)
        scores = acquisition.evaluate(
            candidates, prediction, archive_1obj, **_acquisition_arguments()
        ).scores
        assert scores is not None
        assert scores.shape == (len(candidates),)


# ===========================================================================
# SklearnClassificationSurrogate Tests
# ===========================================================================


@pytest.fixture
def binary_labels(train_data_1obj: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    _, y = train_data_1obj
    return (y > np.median(y)).astype(float)


class TestSklearnClassificationSurrogate:
    def test_fit_predict_proba_shape(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5, random_state=0)
        )
        sur.fit(X, binary_labels)
        pred = sur.predict_proba(X[:3])
        assert pred.value.shape == (3, 1)
        assert np.all(pred.value >= 0.0)
        assert np.all(pred.value <= 1.0)

    def test_predict_delegates_to_predict_proba(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5, random_state=0)
        )
        sur.fit(X, binary_labels)
        np.testing.assert_array_equal(
            sur.predict(X[:3]).value, sur.predict_proba(X[:3]).value
        )

    def test_fit_twice_refits_model(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5, random_state=0)
        )
        sur.fit(X, binary_labels)
        sur.fit(X, binary_labels)
        assert sur.predict_proba(X[:3]).value.shape == (3, 1)

    def test_predict_proba_1d_input(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5, random_state=0)
        )
        sur.fit(X, binary_labels)
        pred = sur.predict_proba(X[0])
        assert pred.value.shape == (1, 1)

    def test_fit_never_fits_the_template_and_replaces_working_model(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted

        X, _ = train_data_1obj
        estimator = RandomForestClassifier(n_estimators=5, random_state=0)
        sur = SklearnClassificationSurrogate(estimator)
        sur.fit(X, binary_labels)
        first = sur._model
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)

        sur.fit(X, binary_labels)

        assert sur._model is not first
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)

    def test_failed_fit_keeps_last_working_model(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(_FailingEstimator())
        sur.fit(X, binary_labels)
        last_working = sur._model
        prediction = sur.predict_proba(X[:3]).value.copy()
        last_working.fail_value = float(binary_labels[0])

        with pytest.raises(RuntimeError, match="fit failed"):
            sur.fit(X, binary_labels)

        assert sur._model is last_working
        np.testing.assert_array_equal(sur.predict_proba(X[:3]).value, prediction)

    def test_bound_fit_seeds_unset_random_state_from_position_stream(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj

        def run(seed: int) -> np.ndarray:
            sur = SklearnClassificationSurrogate(RandomForestClassifier(n_estimators=5))
            reference = _RandomStreams(seed=seed).stream(Position.root())
            expected = _external_seed(reference)
            with _standalone(sur, _ProblemDouble(), seed=seed):
                sur.fit(X, binary_labels)
                assert sur.estimator.random_state is None
                assert sur._model.random_state == expected
                assert sur.rng.bit_generator.state == reference.bit_generator.state
                return sur.predict_proba(X[:5]).value.copy()

        first = run(11)
        np.testing.assert_array_equal(run(11), first)
        assert not np.array_equal(run(12), first)

    def test_explicit_random_state_does_not_draw_in_classification(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            RandomForestClassifier(n_estimators=5, random_state=0)
        )
        with _standalone(sur, _ProblemDouble(), seed=17):
            before = sur.rng.bit_generator.state
            sur.fit(X, binary_labels)
            assert sur._model.random_state == 0
            assert sur.rng.bit_generator.state == before

    def test_pipeline_seeds_nested_random_state_in_classification(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X, _ = train_data_1obj

        def run(seed: int) -> np.ndarray:
            sur = SklearnClassificationSurrogate(
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("forest", RandomForestClassifier(n_estimators=5)),
                    ]
                )
            )
            reference = _RandomStreams(seed=seed).stream(Position.root())
            expected = _external_seed(reference)
            with _standalone(sur, _ProblemDouble(), seed=seed):
                sur.fit(X, binary_labels)
                model = sur._model
                assert model is not None
                forest = model.named_steps["forest"]
                assert forest.random_state == expected
                assert sur.estimator.named_steps["forest"].random_state is None
                assert sur.rng.bit_generator.state == reference.bit_generator.state
                return sur.predict_proba(X[:5]).value.copy()

        first = run(11)
        np.testing.assert_array_equal(run(11), first)
        assert not np.array_equal(run(12), first)

    def test_pipeline_explicit_nested_random_state_does_not_draw_in_classification(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X, _ = train_data_1obj
        sur = SklearnClassificationSurrogate(
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "forest",
                        RandomForestClassifier(n_estimators=5, random_state=3),
                    ),
                ]
            )
        )
        with _standalone(sur, _ProblemDouble(), seed=17):
            before = sur.rng.bit_generator.state
            sur.fit(X, binary_labels)
            model = sur._model
            assert model is not None
            assert model.named_steps["forest"].random_state == 3
            assert sur.rng.bit_generator.state == before

    def test_pipeline_ignores_disabled_step_named_like_random_state_in_classification(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline

        X, _ = train_data_1obj
        surrogate = SklearnClassificationSurrogate(
            Pipeline(
                [
                    ("optional_random_state", None),
                    ("random_state", None),
                    (
                        "forest",
                        RandomForestClassifier(n_estimators=5, random_state=11),
                    ),
                ]
            )
        )
        with _standalone(surrogate, _ProblemDouble(), seed=19):
            before = surrogate.rng.bit_generator.state
            surrogate.fit(X, binary_labels)
            model = surrogate._model
            assert model is not None
            assert model.named_steps["optional_random_state"] is None
            assert model.named_steps["random_state"] is None
            assert model.named_steps["forest"].random_state == 11
            assert surrogate.rng.bit_generator.state == before

    def test_unbound_fit_does_not_seed_and_uses_global_randomness(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        from sklearn.ensemble import RandomForestClassifier

        X, _ = train_data_1obj
        global_state = np.random.get_state()  # noqa: NPY002
        try:
            np.random.seed(3)  # noqa: NPY002
            first = SklearnClassificationSurrogate(
                RandomForestClassifier(n_estimators=5)
            )
            first.fit(X, binary_labels)
            assert first.estimator.random_state is None
            assert first._model.random_state is None
            expected = first.predict_proba(X[:5]).value.copy()
            np.random.seed(3)  # noqa: NPY002
            second = SklearnClassificationSurrogate(
                RandomForestClassifier(n_estimators=5)
            )
            second.fit(X, binary_labels)
            np.testing.assert_array_equal(second.predict_proba(X[:5]).value, expected)
            np.random.seed(4)  # noqa: NPY002
            third = SklearnClassificationSurrogate(
                RandomForestClassifier(n_estimators=5)
            )
            third.fit(X, binary_labels)
            assert not np.array_equal(third.predict_proba(X[:5]).value, expected)
        finally:
            np.random.set_state(global_state)  # noqa: NPY002


class TestSklearnRFCClassificationSurrogate:
    def test_fit_predict_proba(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        X, _ = train_data_1obj
        sur = SklearnRFCClassificationSurrogate(n_estimators=5, random_state=0)
        sur.fit(X, binary_labels)
        pred = sur.predict_proba(X[:3])
        assert pred.value.shape == (3, 1)
        assert np.all(pred.value >= 0.0)
        assert np.all(pred.value <= 1.0)


class TestSklearnSVCClassificationSurrogate:
    def test_fit_predict_proba(
        self,
        train_data_1obj: tuple[np.ndarray, np.ndarray],
        binary_labels: np.ndarray,
    ) -> None:
        X, _ = train_data_1obj
        sur = SklearnSVCClassificationSurrogate(random_state=0)
        sur.fit(X, binary_labels)
        pred = sur.predict_proba(X[:3])
        assert pred.value.shape == (3, 1)
        assert np.all(pred.value >= 0.0)
        assert np.all(pred.value <= 1.0)
