"""Every channel of objectives is rescaled, on the way out and on the way in."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import ValidationError
from saealib.surrogate import PredictionChannel, SurrogatePrediction
from saealib.transforms import RangeScaling


class _Predicts(ProbeSurrogate):
    """Predict what ``channels`` returns for the number of rows."""

    def __init__(self, channels: Any) -> None:
        super().__init__()
        self.channels = channels

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction(self.channels(len(test_x)))


class _Keeps(ProbeAcquisition):
    """Keep the prediction and the objectives of the archive it is given."""

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, *, progress, **options
    ):
        self.seen.append({"prediction": prediction.channels, "f": np.array(archive.f)})
        return super().evaluate(
            candidates_x,
            SurrogatePrediction.objective(prediction.value, prediction.value),
            archive,
            progress=progress,
        )

    reads = ("objective",)
    requires_uncertainty = False


def _first(checked_runtime: Any, surrogate: Any, acquisition: Any, n_obj: int = 1):
    optimizer = probe_optimizer(
        surrogate, acquisition=acquisition, problem=probe_problem(n_obj)
    )
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        return run.optimizer.strategy.acquisition.seen[0]


def _halves(rows: int) -> dict[str, PredictionChannel]:
    half = np.full((rows, 1), 0.5)
    return {
        "objective": PredictionChannel(half),
        "also": PredictionChannel(half, kind="objective"),
        "label": PredictionChannel(half, kind="score"),
        "limit": PredictionChannel(half, kind="constraint"),
        "wide": PredictionChannel(np.full((rows, 3), 0.5)),
    }


def test_every_channel_of_objectives_returns_in_problem_units(
    checked_runtime: Any,
) -> None:
    surrogate = _Predicts(_halves).with_transform(f=RangeScaling())
    seen = _first(checked_runtime, surrogate, _Keeps())
    means = {name: c.value[0, 0] for name, c in seen["prediction"].items()}
    middle = (seen["f"].min() + seen["f"].max()) / 2.0
    assert means["objective"] == pytest.approx(middle)
    assert means["also"] == means["objective"]
    assert {means["label"], means["limit"], means["wide"]} == {0.5}


def test_a_predicted_value_equal_to_an_evaluated_one_stays_equal(
    checked_runtime: Any,
) -> None:
    acquisition = ProbeAcquisition().with_transform(f=RangeScaling())
    offset = 1e16

    def last(rows: int) -> dict[str, PredictionChannel]:
        return {"objective": PredictionChannel(np.full((rows, 1), offset + 1000.0))}

    problem = probe_problem()
    inner = problem.func
    problem.func = lambda x: offset + 2.0 * np.round(inner(x) / 2.0)
    optimizer = probe_optimizer(
        _Predicts(last), acquisition=acquisition, problem=problem
    )
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        seen = run.optimizer.strategy.acquisition.seen[0]
        f = np.array(run.optimizer.observation.archive.f)[: len(seen["f"])]
    width = float(f.max() - f.min())
    np.testing.assert_array_equal(seen["f"], (f - f.min()) / width)
    np.testing.assert_array_equal(
        seen["value"], (offset + 1000.0 - f.min()) / width * np.ones_like(seen["value"])
    )


@pytest.mark.parametrize("shape", [(1, 2), (2,), (2, 5)])
def test_samples_are_rescaled_along_the_axis_of_the_objectives(
    shape: tuple[int, ...], checked_runtime: Any
) -> None:
    def sampled(rows: int) -> dict[str, PredictionChannel]:
        value = np.full((rows, 2), 0.5)
        samples = np.full((rows, *shape), 0.5)
        return {"objective": PredictionChannel(value, samples=samples)}

    surrogate = _Predicts(sampled).with_transform(f=RangeScaling())
    channel = _first(checked_runtime, surrogate, _Keeps(), 2)["prediction"]["objective"]
    axis = 1 if shape[0] == 2 else 2
    samples = np.moveaxis(channel.samples, axis, -1)
    np.testing.assert_allclose(
        samples, np.broadcast_to(channel.value[0], samples.shape)
    )


@pytest.mark.parametrize("field, shape", [("covariance", (2, 2)), ("samples", (2, 2))])
@pytest.mark.parametrize("reader", ["surrogate", "acquisition function"])
def test_an_unknown_layout_names_the_component_to_switch_off(
    field: str, shape: tuple[int, ...], reader: str, checked_runtime: Any
) -> None:
    def joint(rows: int) -> dict[str, PredictionChannel]:
        channel = PredictionChannel(np.full((rows, 2), 0.5))
        setattr(channel, field, np.ones((rows, *shape)))
        return {"objective": channel}

    surrogate, acquisition = _Predicts(joint), _Keeps()
    held = surrogate if reader == "surrogate" else acquisition
    held.with_transform(f=RangeScaling())
    with pytest.raises(
        ValidationError, match=rf"with_transform\(f=None\) on the {reader}\."
    ):
        _first(checked_runtime, surrogate, acquisition, 2)
    held.with_transform(f=None)
    assert _first(checked_runtime, surrogate, acquisition, 2)
