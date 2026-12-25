"""Every channel of objectives is rescaled, on the way out and on the way in."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import (
    RecordingComparison,
    ScalingEncoder,
    archive_from_rows,
)
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import KNNObjectiveSet, LocalSurrogateManager, ValidationError
from saealib.acquisition import MeanPrediction
from saealib.surrogate import (
    ArchiveObjectiveSet,
    GlobalSurrogateManager,
    PredictionChannel,
    SurrogatePrediction,
    TrainingData,
    TrainingSet,
)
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


class _ObjectiveRows(TrainingSet):
    target_kind = "objective"

    def _build(self, archive, population, candidate_x, comparator, feature_encoder):
        return TrainingData(archive.x.copy(), archive.f.copy())


@pytest.mark.parametrize(
    "training_set, kind",
    [(ArchiveObjectiveSet, "score"), (_ObjectiveRows, "objective")],
    ids=["bundled", "declared"],
)
def test_a_comparison_surrogate_reads_no_objective_steps(
    training_set: Any, kind: str, checked_runtime: Any
) -> None:
    manager = GlobalSurrogateManager(
        RecordingComparison([]), training_set()
    ).with_transform(f=RangeScaling())
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [11.0, 100.0], [14.0, 0.0]]),
        f=np.array([[0.0], [10.0], [20.0]]),
    )
    optimizer = probe_optimizer(manager=manager, acquisition=MeanPrediction())
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.fit(archive)
        prediction = held.predict(np.array([[10.0, 90.0]]), archive, refit=False)
        events = list(held.surrogate.events)
    fit = next(event for event in events if event[0] == "fit")
    np.testing.assert_array_equal(fit[2][:, 0], [0.0, 10.0, 20.0])
    assert prediction.channels["objective"].kind == kind
    assert prediction.channels["objective"].value[0, 0] == 0.75

    own = RecordingComparison().with_transform(f=RangeScaling())
    optimizer = probe_optimizer(manager=GlobalSurrogateManager(own, training_set()))
    errors = [d for d in optimizer.diagnose() if d.code == "transform_not_applicable"]
    assert errors and "does not learn objective values" in errors[0].message


class _TwoUnmarkedChannels(ProbeSurrogate):
    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        half = np.full((len(test_x), 1), 0.5)
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(half),
                "prob": PredictionChannel(half),
            }
        )


class _DeclaresProbScore(GlobalSurrogateManager):
    predicts = {"objective": "objective", "prob": "score"}  # noqa: RUF012
    provides_uncertainty = False


def test_an_unmarked_auxiliary_channel_follows_the_manager_declaration(
    checked_runtime: Any,
) -> None:
    manager = _DeclaresProbScore(
        _TwoUnmarkedChannels().with_transform(f=RangeScaling()),
        ArchiveObjectiveSet(),
    )
    optimizer = probe_optimizer(manager=manager, acquisition=_Keeps())
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        seen = run.optimizer.strategy.acquisition.seen[0]
    channels = seen["prediction"]
    middle = (seen["f"].min() + seen["f"].max()) / 2.0
    assert channels["objective"].value[0, 0] == pytest.approx(middle)
    assert channels["prob"].value[0, 0] == 0.5


class _NarrowedLocal(LocalSurrogateManager):
    predicts = "objective"
    provides_uncertainty = True

    def predict(self, candidates_x, archive, *, refit=True, **options):
        return super().predict(
            candidates_x,
            archive.extract(np.array([0, 1])),
            refit=refit,
            **options,
        )


def test_a_nested_manager_call_with_another_archive_uses_its_own_source(
    checked_runtime: Any,
) -> None:
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [11.0, 100.0], [14.0, 0.0]]),
        f=np.array([[0.0], [10.0], [20.0]]),
    )
    surrogate = ProbeSurrogate().with_transform(x=None, f=None)
    manager = _NarrowedLocal(
        surrogate, KNNObjectiveSet(1).with_transform(x=RangeScaling())
    )
    optimizer = probe_optimizer(manager=manager)
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.predict(np.array([[10.0, 90.0]]), archive)
        fitted = held.surrogate.fitted
    np.testing.assert_array_equal(fitted[0][0], [[10.0, 0.0]])


class _ForwardingKwarg(LocalSurrogateManager):
    predicts = "objective"
    provides_uncertainty = True

    def predict(self, candidates_x, archive, **options):
        return self._predict(
            candidates_x,
            archive,
            options.get("refit", True),
            options.get("population"),
            options.get("comparator"),
            options.get("feature_encoder"),
            options.get("progress"),
        )


class _KwargLocal(_ForwardingKwarg):
    predicts = "objective"
    provides_uncertainty = True

    def predict(self, candidates_x, archive, **options):
        return super().predict(
            candidates_x,
            archive,
            feature_encoder=ScalingEncoder([3.0, 1.0]),
            **options,
        )


def test_a_kwargs_override_passing_an_encoder_uses_a_new_frame(
    checked_runtime: Any,
) -> None:
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [14.0, 0.0]]),
        f=np.array([[0.0], [1.0]]),
    )
    manager = _KwargLocal(ProbeSurrogate(), ArchiveObjectiveSet())
    optimizer = probe_optimizer(manager=manager)
    candidates = np.array([[30.0, 0.0]])
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.predict(candidates, archive)
        asked = list(held.surrogate.asked)
        fitted = list(held.surrogate.fitted)
    np.testing.assert_array_equal(asked[0], candidates)
    np.testing.assert_array_equal(fitted[0][0], [[30.0, 0.0], [42.0, 0.0]])


class _KeepsScores(_Keeps):
    reads = ("score",)


class _ScoreOutput(GlobalSurrogateManager):
    predicts = "score"
    provides_uncertainty = False

    def predict(self, candidates_x, archive, **options):
        prediction = super().predict(candidates_x, archive, **options)
        return SurrogatePrediction(
            {
                name: PredictionChannel(channel.value, channel.std, kind="score")
                for name, channel in prediction.channels.items()
            }
        )


def test_a_single_predicts_value_does_not_describe_unmarked_channels(
    checked_runtime: Any,
) -> None:
    manager = _ScoreOutput(
        _TwoUnmarkedChannels().with_transform(f=RangeScaling()),
        ArchiveObjectiveSet(),
    )
    optimizer = probe_optimizer(manager=manager, acquisition=_KeepsScores())
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        seen = run.optimizer.strategy.acquisition.seen[0]
    channels = seen["prediction"]
    middle = (seen["f"].min() + seen["f"].max()) / 2.0
    assert channels["objective"].value[0, 0] == pytest.approx(middle)
    assert channels["prob"].value[0, 0] == pytest.approx(middle)
