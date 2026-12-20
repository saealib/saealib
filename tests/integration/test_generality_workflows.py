import time
from types import SimpleNamespace

import numpy as np

from saealib import (
    BatchExpectedImprovement,
    EHVIAcquisition,
    EvaluationRequest,
    EvaluationResult,
    Evaluator,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    ParetoComparator,
    PredictionChannel,
    PreSelectionStrategy,
    Problem,
    ReplicateSummary,
    SteadyStateStrategy,
    SurrogatePrediction,
    aggregate_replicates,
    max_fe,
)
from saealib.callback import PostEvaluationRequestEvent
from saealib.execution.driving import Progress
from saealib.execution.evaluator import AsyncEvaluator, SerialEvaluator
from saealib.surrogate import ArchiveObjectiveSet, Surrogate


def _acquisition_arguments():
    """Return the generator and counters an unbound acquisition call takes."""
    return {
        "rng": np.random.default_rng(0),
        "progress": Progress(step=0, fe=0, decision_count=0, gen=0),
    }


def reference_problem(dim=2, shift=0.0):
    def evaluate(x):
        return np.array([np.sum((x - shift) ** 2)], dtype=np.float64)

    return Problem(
        func=evaluate,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * dim,
        ub=[1.0] * dim,
    )


class CorrelatedQuadraticSurrogate(Surrogate):
    """Deterministic joint posterior used by public runtime tests."""

    provides_uncertainty = True

    def __init__(self, correlation: float = 0.8, *, n_obj: int = 1):
        self.correlation = correlation
        self.n_obj = n_obj

    def fit(self, train_x, train_y) -> None:
        del train_x, train_y

    def predict(self, test_x):
        x = np.atleast_2d(np.asarray(test_x, dtype=np.float64))
        objective = np.sum(x**2, axis=1, keepdims=True)
        mean = (
            objective
            if self.n_obj == 1
            else np.hstack((objective, np.sum((x - 1.0) ** 2, axis=1, keepdims=True)))
        )
        std = np.full_like(mean, 0.25)
        covariance = None
        if mean.shape[1] == 1:
            covariance = np.full((len(x), len(x)), self.correlation * 0.25**2)
            np.fill_diagonal(covariance, 0.25**2)
        return SurrogatePrediction(
            channels={
                "objective": PredictionChannel(
                    value=mean, std=std, covariance=covariance
                )
            },
            x=x,
        )


def test_qei_is_joint_and_uses_candidate_covariance():
    x = np.array([[0.0], [1.0]], dtype=np.float64)
    prediction = SurrogatePrediction(
        channels={
            "objective": PredictionChannel(
                value=np.array([[0.2], [0.2]]),
                std=np.array([[1.0], [1.0]]),
                covariance=np.array([[1.0, 0.95], [0.95, 1.0]]),
            )
        }
    )
    archive = SimpleNamespace(f=np.array([[0.0]], dtype=np.float64))
    result = BatchExpectedImprovement(n_draws=2048).evaluate(
        x, prediction, archive, **_acquisition_arguments()
    )
    assert result.artifacts["joint"] is True
    assert result.artifacts["order"].shape == (2,)
    assert np.array_equal(result.artifacts["order"], np.array([1, 0]))


def test_qei_direction_none_and_minimize_direction_are_equivalent():
    prediction = SurrogatePrediction(
        channels={
            "objective": PredictionChannel(
                value=np.array([[0.2], [0.4]]),
                std=np.ones((2, 1)),
                covariance=np.eye(2),
            )
        }
    )
    archive = SimpleNamespace(f=np.array([[0.0]], dtype=np.float64))
    none = BatchExpectedImprovement(n_draws=32).evaluate(
        np.zeros((2, 1)), prediction, archive, **_acquisition_arguments()
    )
    minimum = BatchExpectedImprovement(n_draws=32, direction=np.array([-1.0])).evaluate(
        np.zeros((2, 1)), prediction, archive, **_acquisition_arguments()
    )
    assert np.array_equal(none.scores, minimum.scores)


def test_qei_example_surrogate_exposes_correlated_posterior():
    surrogate = CorrelatedQuadraticSurrogate(0.8)
    prediction = surrogate.predict(np.array([[0.0], [1.0]], dtype=np.float64))
    assert prediction.channels["objective"].covariance[0, 1] > 0


def test_qei_correlation_changes_known_selection_order():
    archive = SimpleNamespace(f=np.array([[0.0]], dtype=np.float64))
    values = np.zeros((2, 1), dtype=np.float64)
    std = np.ones((2, 1), dtype=np.float64)

    def evaluate(covariance):
        prediction = SurrogatePrediction(
            channels={
                "objective": PredictionChannel(
                    value=values, std=std, covariance=covariance
                )
            }
        )
        return BatchExpectedImprovement(n_draws=8192).evaluate(
            np.zeros((2, 1)),
            prediction,
            archive,
            **_acquisition_arguments(),
        )

    diagonal = evaluate(np.eye(2))
    correlated = evaluate(np.full((2, 2), 0.99) + np.diag([0.01, 0.01]))
    assert correlated.artifacts["qei"][1] < diagonal.artifacts["qei"][1]
    assert not np.allclose(diagonal.artifacts["qei"], correlated.artifacts["qei"])


def test_qei_optimizer_path_preserves_joint_covariance():
    class RecordingQEI(BatchExpectedImprovement):
        def __init__(self):
            super().__init__(n_draws=64)
            self.covariances = []

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            self.covariances.append(
                np.array(prediction.channels["objective"].covariance, copy=True)
            )
            return super().evaluate(
                candidates_x,
                prediction,
                archive,
                rng=rng,
                progress=progress,
            )

    acquisition = RecordingQEI()
    optimizer = Optimizer(
        reference_problem(),
        strategy=PreSelectionStrategy(
            4,
            2,
            surrogate_manager=GlobalSurrogateManager(
                CorrelatedQuadraticSurrogate(0.8), ArchiveObjectiveSet()
            ),
            acquisition=acquisition,
        ),
        initializer=LHSInitializer(2, 2, seed=41),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=41) as runtime:
        runtime.run()
        active_acquisition = runtime.optimizer.strategy.acquisition
    assert any(
        covariance.shape[0] > 1
        and np.any(np.abs(covariance - np.diag(np.diag(covariance))) > 0)
        for covariance in active_acquisition.covariances
    )


def test_repeated_observations_preserve_ids_and_aggregate_noise():
    ids = np.array([10, 11], dtype=np.int64)
    observations = np.array(
        [[[1.0], [2.0]], [[1.2], [1.8]], [[0.8], [2.2]]], dtype=np.float64
    )
    summary = aggregate_replicates(ids, observations)
    assert isinstance(summary, ReplicateSummary)
    assert np.array_equal(summary.candidate_ids, ids)
    assert np.array_equal(summary.count, np.array([3, 3]))
    assert np.allclose(summary.mean[:, 0], [1.0, 2.0])
    assert np.all(summary.std > 0)


def test_repeated_policy_creates_distinct_requests_for_same_candidates():
    from saealib import RepeatedEvaluation

    class Allocator:
        def __init__(self):
            self.next = 10

        def allocate(self, count):
            values = np.arange(self.next, self.next + count, dtype=np.int64)
            self.next += count
            return values

    class Candidates(SimpleNamespace):
        def __len__(self):
            return len(self.x)

    candidates = Candidates(x=np.array([[0.1], [0.2]], dtype=np.float64), schema={})
    requests = RepeatedEvaluation(3).plan_replicates(
        candidates, SimpleNamespace(request_id_allocator=Allocator())
    )
    assert [request.metadata["replicate"] for request in requests] == [0, 1, 2]
    assert len({int(request.request_id) for request in requests}) == 3
    assert all(np.array_equal(request.candidate_ids, [0, 1]) for request in requests)


def test_async_example_contract_has_independent_candidate_futures():
    from saealib import AsyncEvaluator, Problem

    class Delayed(Evaluator):
        def evaluate_batch(self, x, problem):
            time.sleep(0.02 if x[0, 0] < 0.5 else 0.001)
            return EvaluationResult(
                f=np.array([[x[0, 0]]], dtype=np.float64),
                g=np.empty((1, 0), dtype=np.float64),
                cv=np.zeros(1, dtype=np.float64),
            )

    problem = Problem(
        lambda row: np.array([row[0]]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    evaluator = AsyncEvaluator(Delayed(), max_workers=2)
    slow = EvaluationRequest(np.int64(1), np.array([10]), np.array([[0.1]]))
    fast = EvaluationRequest(np.int64(2), np.array([11]), np.array([[0.9]]))
    slow_handle = evaluator.submit(slow, problem)
    fast_handle = evaluator.submit(fast, problem)
    fast_update = evaluator.collect(fast_handle, wait=True)[0]
    slow_update = evaluator.collect(slow_handle, wait=True)[0]
    assert fast_update.candidate_ids.tolist() == [11]
    assert slow_update.candidate_ids.tolist() == [10]


def test_async_optimizer_uses_single_candidate_refill_and_drains():
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=2, max_pending=2)
    optimizer = Optimizer(
        reference_problem(),
        strategy=SteadyStateStrategy(),
        initializer=LHSInitializer(2, 2, seed=53),
        termination=max_fe(6),
    )
    request_sizes = []
    with optimizer.create_runtime(seed=53, evaluator=evaluator) as runtime:
        runtime.callbacks.register(
            PostEvaluationRequestEvent, lambda event: request_sizes.append(event.size)
        )
        state = runtime.run()
        result = runtime.result()
    assert result.fe == state.fe == 6
    assert request_sizes == [1] * 6
    assert len(result.ctx.archive) == len(np.unique(result.ctx.archive.get_array("id")))


def test_public_runtime_runs_direct_and_scored_strategies(
    checked_runtime,
):
    strategies = (SteadyStateStrategy(), IndividualBasedStrategy(0.5))
    for strategy in strategies:
        optimizer = Optimizer(
            reference_problem(),
            strategy=strategy,
            initializer=LHSInitializer(6, 4, seed=13),
            termination=max_fe(8),
        )
        with checked_runtime(optimizer, seed=13) as runtime:
            runtime.run()
            result = runtime.result()
        assert result.fe == 8
        assert len(result.ctx.archive) > 0


def test_public_runtime_invokes_ehvi_acquisition(
    checked_runtime,
):
    class RecordingEHVI(EHVIAcquisition):
        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            if not hasattr(self, "calls"):
                self.calls = []
            result = super().evaluate(
                candidates_x,
                prediction,
                archive,
                rng=rng,
                progress=progress,
            )
            self.calls.append((prediction.value.shape, result.scores.copy()))
            return result

    problem = Problem(
        lambda x: np.array([np.sum(x**2), np.sum((x - 1.0) ** 2)]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.5,
            surrogate_manager=GlobalSurrogateManager(
                CorrelatedQuadraticSurrogate(0.8, n_obj=2), ArchiveObjectiveSet()
            ),
            acquisition=RecordingEHVI(n_samples=16),
        ),
        initializer=LHSInitializer(6, 4, seed=5),
        termination=max_fe(8),
        comparator=ParetoComparator(direction=problem.direction),
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        runtime.run()
        result = runtime.result()
        active_acquisition = runtime.optimizer.strategy.acquisition

    assert result.ctx.problem.n_obj == 2
    assert active_acquisition.calls
    assert all(shape[1] == 2 for shape, _scores in active_acquisition.calls)
    assert all(
        np.all(np.isfinite(scores)) for _shape, scores in active_acquisition.calls
    )
    pareto_f = result.ctx.pareto_archive.get_array("f")
    assert len(pareto_f) >= 4
    assert len(np.unique(pareto_f, axis=0)) >= 2
