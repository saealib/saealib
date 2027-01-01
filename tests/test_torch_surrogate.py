"""

Tests for TorchSurrogate.

Covers:
- fit/predict: single/multi-objective, 1D input
- std is None
- the template model is never trained and refitting starts from it
- seeded training randomness on bound components and restored CPU generator state
- missing torch raises ImportError and non-copyable models are refused
- Integration with GlobalSurrogateManager
"""

import copy
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from _support.component_doubles import SingleObjectiveProblemStub
from _support.surrogate_fixtures import acquisition_call_arguments

from saealib.acquisition import MeanPrediction
from saealib.component import Position, standalone
from saealib.exceptions import ValidationError
from saealib.execution._component_streams import _standalone
from saealib.execution._random_streams import (
    _external_seed,
    _RandomStreams,
)
from saealib.population import Archive, PopulationAttribute
from saealib.space import VectorSpace
from saealib.surrogate.accuracy_evaluator import KFoldAccuracyEvaluator
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.metric import RMSE
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.torch_surrogate import TorchSurrogate

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
DIM = 2
N_SAMPLES = 20


def _make_model_1obj() -> nn.Module:
    return nn.Sequential(nn.Linear(DIM, 16), nn.ReLU(), nn.Linear(16, 1))


def _make_model_2obj() -> nn.Module:
    return nn.Sequential(nn.Linear(DIM, 16), nn.ReLU(), nn.Linear(16, 2))


def _make_dropout_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(DIM, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1)
    )


def _model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }


class _UncopyableModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def __deepcopy__(self, memo):
        raise RuntimeError("cannot copy")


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
# TorchSurrogate Tests
# ===========================================================================
class TestTorchSurrogate:
    def test_fit_predict_1obj(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=10)
        s.fit(X, y)
        pred = s.predict(test_x)
        assert isinstance(pred, SurrogatePrediction)
        assert pred.value.shape == (5, 1)

    def test_fit_predict_2obj(self, two_objective_training_data, test_x) -> None:
        X, y = two_objective_training_data
        s = TorchSurrogate(_make_model_2obj(), epochs=10)
        s.fit(X, y)
        pred = s.predict(test_x)
        assert pred.value.shape == (5, 2)

    def test_predict_1d_input(self, single_objective_training_data) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=10)
        s.fit(X, y)
        pred = s.predict(X[0])  # 1D input
        assert pred.value.shape == (1, 1)

    def test_std_is_none(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=10)
        s.fit(X, y)
        assert s.predict(test_x).std is None

    def test_1d_train_y_accepted(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        assert y.ndim == 1
        s = TorchSurrogate(_make_model_1obj(), epochs=10)
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 1)

    def test_fit_leaves_the_template_weights_unchanged(
        self, single_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        model = _make_model_1obj()
        before = _model_state(model)
        s = TorchSurrogate(model, epochs=20)

        s.fit(X, y)

        after = _model_state(model)
        assert after.keys() == before.keys()
        for name, expected in before.items():
            torch.testing.assert_close(after[name], expected)
        assert s._model is not None and s._model is not model
        assert s.predict(test_x).value.shape == (5, 1)

    def test_refit_without_random_layers_gives_the_same_predictions(
        self, single_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=30)

        s.fit(X, y)
        first = s.predict(test_x).value.copy()
        first_working = s._model
        s.fit(X, y)

        np.testing.assert_array_equal(s.predict(test_x).value, first)
        assert s._model is not None and s._model is not first_working

    def test_same_seed_gives_same_dropout_predictions_and_different_seeds_differ(
        self, single_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()

        def run(seed: int) -> np.ndarray:
            s = TorchSurrogate(copy.deepcopy(template), epochs=20)
            with _standalone(s, SingleObjectiveProblemStub(), seed=seed):
                s.fit(X, y)
                return s.predict(test_x).value

        first = run(11)
        np.testing.assert_array_equal(run(11), first)
        assert not np.array_equal(run(12), first)

    def test_standalone_rng_sets_dropout_predictions_without_a_problem(
        self, single_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()

        def run(seed: int, problem: Any = None) -> np.ndarray:
            surrogate = TorchSurrogate(copy.deepcopy(template), epochs=10)
            options = {} if problem is None else {"problem": problem}
            with standalone(surrogate, rng=np.random.default_rng(seed), **options):
                surrogate.fit(X, y)
                return surrogate.predict(test_x).value.copy()

        first = run(11)
        np.testing.assert_array_equal(run(11), first)
        assert not np.array_equal(run(12), first)

    def test_a_seeded_torch_surrogate_ignores_the_standalone_rng_and_problem(
        self, single_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()

        def run(seed: int, problem: Any = None) -> np.ndarray:
            surrogate = TorchSurrogate(copy.deepcopy(template), epochs=10)
            surrogate.seed = 7
            options = {} if problem is None else {"problem": problem}
            with standalone(surrogate, rng=np.random.default_rng(seed), **options):
                surrogate.fit(X, y)
                return surrogate.predict(test_x).value.copy()

        first = run(11)
        np.testing.assert_array_equal(run(99), first)
        np.testing.assert_array_equal(run(11, SingleObjectiveProblemStub()), first)

    def test_bound_fit_draws_one_seed_from_the_position_stream(
        self, single_objective_training_data
    ) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=2)
        with _standalone(s, SingleObjectiveProblemStub(), seed=5):
            reference = _RandomStreams(seed=5).stream(Position.root())
            _external_seed(reference)
            s.fit(X, y)
            assert s.rng.bit_generator.state == reference.bit_generator.state

    def test_accuracy_evaluation_uses_run_stream_and_restores_global_rng(
        self, single_objective_training_data
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()
        saved = torch.get_rng_state().clone()

        def run(global_seed: int) -> float:
            try:
                torch.manual_seed(global_seed)
                before = torch.get_rng_state().clone()
                surrogate = TorchSurrogate(copy.deepcopy(template), epochs=5)
                with _standalone(surrogate, SingleObjectiveProblemStub(), seed=23):
                    stream_before = surrogate.rng.bit_generator.state
                    accuracy = KFoldAccuracyEvaluator(
                        metrics=[RMSE()], n_splits=2
                    ).evaluate(surrogate, X, y)
                    assert surrogate.rng.bit_generator.state == stream_before
                assert torch.equal(torch.get_rng_state(), before)
            finally:
                torch.set_rng_state(saved)
            return accuracy.metrics["rmse"]

        first = run(0)
        assert first > 0.0
        assert run(999) == first

    def test_bound_fit_restores_global_cpu_generator_state(
        self, single_objective_training_data
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()
        initial = torch.get_rng_state().clone()
        s = TorchSurrogate(copy.deepcopy(template), epochs=10)
        with _standalone(s, SingleObjectiveProblemStub(), seed=7):
            s.fit(X, y)
            assert torch.equal(torch.get_rng_state(), initial)

        def failing_loss(pred, target):
            raise RuntimeError("loss failed")

        failing = TorchSurrogate(
            copy.deepcopy(template), loss_fn=failing_loss, epochs=5
        )
        with _standalone(failing, SingleObjectiveProblemStub(), seed=7):
            with pytest.raises(RuntimeError, match="loss failed"):
                failing.fit(X, y)
            assert torch.equal(torch.get_rng_state(), initial)

    def test_bound_fit_does_not_seed_or_touch_cuda_generators(
        self, monkeypatch, single_objective_training_data
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()
        s = TorchSurrogate(copy.deepcopy(template), epochs=5)

        def forbidden(*args, **kwargs):
            raise AssertionError("a CUDA generator was touched")

        monkeypatch.setattr(torch.cuda, "manual_seed", forbidden)
        monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
        monkeypatch.setattr(torch.cuda, "get_rng_state", forbidden)
        monkeypatch.setattr(torch.cuda, "set_rng_state", forbidden)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        with _standalone(s, SingleObjectiveProblemStub(), seed=3):
            s.fit(X, y)

    def test_unbound_fit_leaves_torch_global_randomness_unrestored(
        self, single_objective_training_data
    ) -> None:
        X, y = single_objective_training_data
        template = _make_dropout_model()
        saved = torch.get_rng_state().clone()
        try:
            before = torch.get_rng_state().clone()
            TorchSurrogate(copy.deepcopy(template), epochs=5).fit(X, y)
            assert not torch.equal(torch.get_rng_state(), before)
        finally:
            torch.set_rng_state(saved)

    def test_failed_fit_keeps_the_last_successful_working_model(
        self, single_objective_training_data, two_objective_training_data, test_x
    ) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(_make_model_1obj(), epochs=20)
        s.fit(X, y)
        prediction = s.predict(test_x).value.copy()
        working = s._model
        n_obj = s.n_obj
        assert n_obj == 1

        def failing_loss(pred, target):
            raise RuntimeError("training failed")

        s.loss_fn = failing_loss
        other_x, other_y = two_objective_training_data
        with pytest.raises(RuntimeError, match="training failed"):
            s.fit(other_x, other_y)

        assert s._model is working
        assert s.n_obj == n_obj
        np.testing.assert_array_equal(s.predict(test_x).value, prediction)

    def test_predict_before_any_fit_uses_the_template_model(self, test_x) -> None:
        model = _make_model_1obj()
        before = _model_state(model)
        s = TorchSurrogate(model, epochs=10)
        assert s._model is None and s.n_obj is None

        with torch.no_grad():
            expected = model(torch.tensor(test_x, dtype=torch.float32)).numpy()
        prediction = s.predict(test_x).value

        np.testing.assert_array_equal(prediction, expected)
        assert s._model is None and s.n_obj is None
        for name, expected_weight in before.items():
            torch.testing.assert_close(_model_state(model)[name], expected_weight)

    def test_non_copyable_model_is_refused_at_construction(self) -> None:
        with pytest.raises(ValidationError, match="model"):
            TorchSurrogate(_UncopyableModule())

    def test_torch_surrogate_is_not_checkpointable(self) -> None:
        assert TorchSurrogate._assumptions["state.checkpointable"] is False

    def test_custom_optimizer(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(
            _make_model_1obj(),
            optimizer_cls=torch.optim.SGD,
            optimizer_kwargs={"lr": 1e-3},
            epochs=10,
        )
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 1)

    def test_custom_loss_fn(self, single_objective_training_data, test_x) -> None:
        X, y = single_objective_training_data
        s = TorchSurrogate(
            _make_model_1obj(),
            loss_fn=nn.L1Loss(),
            epochs=10,
        )
        s.fit(X, y)
        assert s.predict(test_x).value.shape == (5, 1)

    def test_missing_torch_raises(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError, match="PyTorch"):
            TorchSurrogate(_make_model_1obj())


# ===========================================================================
# Integration: GlobalSurrogateManager
# ===========================================================================
class TestTorchSurrogateIntegration:
    def test_global_manager_1obj(self, archive_1obj, candidates) -> None:
        model = _make_model_1obj()
        before = _model_state(model)
        s = TorchSurrogate(model, epochs=10)
        acquisition = MeanPrediction()
        manager = GlobalSurrogateManager(s)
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
        assert prediction.value.shape == (len(candidates), 1)
        for name, expected in before.items():
            torch.testing.assert_close(_model_state(model)[name], expected)
