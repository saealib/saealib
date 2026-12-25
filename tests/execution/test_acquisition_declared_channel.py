"""An acquisition reads the channel it declares during a driven run."""

from __future__ import annotations

import numpy as np
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    LHSInitializer,
    Optimizer,
    PointwiseAcquisition,
    PreSelectionStrategy,
    SerialEvaluator,
    max_gen,
)
from saealib.surrogate import SurrogateManager
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction


class _TwoChannels(SurrogateManager):
    predicts = {  # noqa: RUF012
        "objective": "objective",
        "value": "objective",
    }
    provides_uncertainty = False

    def fit(self, archive, **options):
        del archive, options

    def predict(self, candidates_x, archive, **options):
        del archive, options
        values = np.arange(1.0, len(candidates_x) + 1.0)[:, None]
        objective = PredictionChannel(value=-values)
        value = PredictionChannel(value=values)
        return SurrogatePrediction({"objective": objective, "value": value})


class _ValueMean(PointwiseAcquisition):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        del archive, rng
        return None

    def score(self, prediction, reference=None, rng=None):
        del reference, rng
        return prediction.value[:, 0]


def test_a_driven_run_scores_the_declared_channel() -> None:
    problem = sphere_problem_bounded_by_five()
    seen: list[list[float]] = []

    class Recording(_ValueMean):
        reads = ("objective",)
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            seen.append(prediction.value[:2, 0].tolist())
            return super().score(prediction, reference, rng)

    from _support.strategy_builders import baseline_ga

    strategy = PreSelectionStrategy(
        6,
        2,
        algorithm=baseline_ga(problem),
        surrogate_manager=_TwoChannels(),
        acquisition=Recording(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=LHSInitializer(6, 6),
        termination=max_gen(1),
    )
    with optimizer.create_runtime(seed=3, evaluator=SerialEvaluator()) as runtime:
        runtime.run()
    assert seen
    assert all(values == [1.0, 2.0] for values in seen)
