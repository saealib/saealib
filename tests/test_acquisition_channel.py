"""An acquisition function reads the prediction channel it declares."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.acquisition_channels import (
    EI,
    HOLDER,
    LCB,
    PC,
    SP,
    STD,
    Acq,
    BatchEI,
    Comp,
    MaxU,
    Mean,
    V,
    W,
    WinRate,
    _archive,
    _arguments,
    _clip_score,
    _close,
    _continuous,
    _declared,
    _different_manager,
    _eq,
    _HelperOuter,
    _manager,
    _Nested,
    _own_evaluate,
    _prediction,
    _RecordingFeedback,
    _RecordingScore,
    _ReentryOuter,
    _run,
    _scores,
    _select,
    _threaded_score,
    _Wrap,
    _Wrap0,
    _x,
)

from saealib.acquisition import MeanPrediction as BaseMean
from saealib.exceptions import ConfigurationError, ValidationError


def test_scoring_uses_the_declared_channel_kind_direction_and_weights() -> None:
    acquisition = _declared(Mean)()
    for prediction, expected in (
        (_prediction(W * 9, V, objective_kind="score"), [-1.0, -2.0, -3.0, -4.0]),
        (_prediction(W * 9, V, value_kind="score"), [1.0, 2.0, 3.0, 4.0]),
    ):
        _eq(_scores(acquisition, prediction), expected)
    weighted = _declared(Mean)(weights=np.array([2.0]))
    _eq(
        _scores(weighted, _prediction(W * 9, V, value_kind="score")),
        [1.0, 2.0, 3.0, 4.0],
    )
    _eq(
        _scores(weighted, _prediction(W * 9, V, value_kind="objective")),
        [-2.0, -4.0, -6.0, -8.0],
    )
    score_prediction = _prediction(W * 9, V, value_kind="score")
    _eq(
        _scores(_declared(Mean, score=_select("value"))(), score_prediction),
        [1.0, 2.0, 3.0, 4.0],
    )
    clip = _declared(Mean, score=_clip_score)
    _eq(_scores(clip(), score_prediction), [1.0, 2.0, 3.0, 3.0])
    _eq(_scores(clip(weights=np.array([2.0])), score_prediction), [1.0, 2.0, 3.0, 3.0])

    clip_default = type(
        "ClipDefault",
        (BaseMean,),
        {
            "reads": ("objective", "score"),
            "requires_uncertainty": False,
            "score": _clip_score,
        },
    )
    _eq(
        _scores(clip_default(), _prediction(V, W, objective_kind="score")),
        [1.0, 2.0, 3.0, 3.0],
    )


def test_a_given_prediction_decides_the_direction_and_weights() -> None:
    prediction = _prediction(V, W, objective_kind="objective", value_kind="score")
    select = _declared(Mean, score=_select("objective"))
    _eq(_scores(select(), prediction), [-1.0, -2.0, -3.0, -4.0])
    _eq(_scores(select(weights=np.array([2.0])), prediction), [-2.0, -4.0, -6.0, -8.0])
    select_value = _declared(Mean, score=_select("value"))
    _eq(_scores(select_value(), prediction), [4.0, 3.0, 2.0, 1.0])

    class WithPart(Mean):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self):
            super().__init__()
            self.part = Mean()

        def score(self, prediction, reference=None, rng=None):
            objective = SP(
                {
                    "objective": PC(
                        prediction.channels["objective"].value, kind="objective"
                    )
                }
            )
            return self.part.score(objective, reference, rng)

    _eq(_scores(WithPart(), prediction), [-1.0, -2.0, -3.0, -4.0])


def test_a_kindless_built_prediction_uses_the_evaluated_kind() -> None:
    prediction = _prediction(V, W, objective_kind="score")
    for base in (Mean,):

        class Outer(base):
            reads = ("objective", "score")
            requires_uncertainty = False

            def __init__(self):
                super().__init__()
                self.part = Mean()

            def score(self, prediction, reference=None, rng=None):
                built = SP.objective(np.minimum(prediction.value, 3.0))
                return self.part.score(built, reference, rng)

        class Own(base):
            reads = ("objective", "score")
            requires_uncertainty = False

            def score(self, prediction, reference=None, rng=None):
                built = SP.objective(np.minimum(prediction.value, 3.0))
                return super().score(built, reference, rng)

        _eq(_scores(Outer(), prediction), [1.0, 2.0, 3.0, 3.0])
        _eq(_scores(Own(), prediction), [1.0, 2.0, 3.0, 3.0])


def test_a_direct_score_call_follows_the_prediction_kind() -> None:
    prediction = _prediction(V, V, objective_kind="score")
    _eq(Mean().score(prediction), [1.0, 2.0, 3.0, 4.0])
    _eq(Mean(weights=np.array([2.0])).score(prediction), [1.0, 2.0, 3.0, 4.0])


def test_channel_names_and_other_predictions_stay_unchanged() -> None:
    seen = []

    def look(self, p, ref=None, rng=None):
        seen.append(sorted(p.channels))
        return p.value[:, 0] * 1000.0 + p.channels["objective"].value[:, 0]

    prediction = _prediction(W * 9, V)
    _eq(
        _scores(_declared(Mean, score=look)(), prediction),
        [1036.0, 2027.0, 3018.0, 4009.0],
    )
    assert seen == [["objective", "value"]]
    _eq(prediction.value.ravel(), [36.0, 27.0, 18.0, 9.0])
    other = _prediction(W * 100, V)

    def read_other(self, p, ref=None, rng=None):
        return other.value[:, 0] + 0.0 * p.value[:, 0]

    _eq(
        _scores(_declared(Mean, score=read_other)(), _prediction(W * 9, V)),
        [400.0, 300.0, 200.0, 100.0],
    )
    direct = _declared(Mean)()
    alt = _prediction([100.0] * 4, W, value_kind="score")
    _eq(direct.score(alt), [-100.0] * 4)
    with pytest.raises(KeyError, match="objective"):
        direct.score(SP({"value": PC(W, kind="score")}))


def test_inner_evaluate_and_reentry_use_their_given_predictions() -> None:
    outer = _ReentryOuter()
    HOLDER["outer"] = outer
    prediction = _prediction([[7.0], [6.0]], [[5.0], [4.0]], value_kind="score")
    _eq(_scores(outer, prediction), [-3.0, -4.0])
    _eq(
        _scores(_Nested(_prediction(W * 9, W)), _prediction(W * 9, V)),
        [-4.0, -3.0, -2.0, -1.0],
    )
    nested = _Nested(_prediction([8.0, 2.0], [3.0, 5.0]))
    score_outer = _prediction(
        [7.0, 6.0], [5.0, 4.0], objective_kind="score", value_kind="score"
    )
    _eq(_scores(nested, score_outer), [-3.0, -5.0])
    _eq(
        _scores(_HelperOuter(), _prediction(W * 9, V, value_kind="score")),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_direction_length_threads_and_missing_channel() -> None:
    prediction = _prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="2 columns"):
        _scores(_declared(Mean)(), prediction, direction=[1.0])
    _eq(
        _scores(_declared(Mean)(), prediction, direction=[1.0, -1.0]),
        [-1.0, -1.0],
    )
    own = _declared(Acq, reads=("objective",), evaluate=_own_evaluate)
    with pytest.raises(ValidationError, match="1 columns"):
        _scores(own(), prediction, direction=[1.0, -1.0])
    _eq(_scores(own(), prediction, direction=[1.0]), [10.0, 20.0])
    _eq(
        _scores(_declared(Mean, score=_threaded_score)(), _prediction(W * 9, V)),
        [-1.0, -2.0, -3.0, -4.0],
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(_declared(Mean)(), SP.objective(V))
    assert refusal.value.code == "missing_acquisition_channel"


def test_uncertainty_and_comparison_subclasses_follow_the_declared_channel() -> None:
    prediction = _prediction(
        [100.0, 200.0, 300.0, 400.0], V, objective_std=[1.0] * 4, value_std=STD
    )
    _close(
        _scores(_declared(LCB)(kappa=1.0), prediction),
        -np.asarray(V - STD).ravel(),
    )
    scored = _prediction(
        V,
        W,
        objective_std=STD,
        value_std=STD,
        objective_kind="objective",
        value_kind="score",
    )
    for select, expected in (
        (_select("objective"), -(V - STD).ravel()),
        (_select("value"), (W + STD).ravel()),
    ):
        lcb = _declared(LCB, score=select)(kappa=1.0)
        _close(_scores(lcb, scored), expected)
    ei_prediction = _prediction(
        [10.0, 20.0, 30.0],
        [-1.0, 0.0, 1.0],
        objective_std=[1.0] * 3,
        value_std=[0.5, 1.0, 2.0],
    )
    base = SP.objective(
        np.array([[-1.0], [0.0], [1.0]]), np.array([[0.5], [1.0], [2.0]])
    )
    expected = EI(reference=0.0).evaluate(_x(3), base, None, **_arguments()).scores
    _close(_scores(_declared(EI)(reference=0.0), ei_prediction), expected)
    scored_both = _prediction(
        V,
        W,
        objective_kind="score",
        value_kind="score",
        objective_std=STD,
        value_std=STD,
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(_declared(EI)(reference=0.0), scored_both)
    assert refusal.value.code == "prediction_kind_mismatch"
    max_acq = _declared(MaxU, score=_select("value"))(weights=np.array([2.0]))
    _eq(_scores(max_acq, scored_both), STD.ravel())
    direct = _declared(MaxU)(weights=np.array([10.0]))
    _eq(
        _scores(
            direct, _prediction(W, V, objective_std=W, value_std=V, value_kind="score")
        ),
        V.ravel(),
    )


def test_batch_expected_improvement_and_compatibility() -> None:
    prediction = _prediction(
        5.0 - V,
        1.0 + V,
        objective_std=np.full((4, 1), 0.01),
        value_std=np.full((4, 1), 0.01),
        objective_covariance=np.eye(4) * 0.0001,
        value_covariance=np.eye(4) * 0.0001,
        value_kind="objective",
    )
    declared = _declared(BatchEI, reads=("objective",))(n_draws=64)
    result = declared.evaluate(_x(4), prediction, _archive([9.0]), **_arguments())
    expected = BatchEI(n_draws=64).evaluate(
        _x(4),
        SP({"objective": prediction.channels["value"]}),
        _archive([9.0]),
        **_arguments(),
    )
    _eq(result.scores, expected.scores)
    _eq(result.artifacts["order"], expected.artifacts["order"])
    _close(result.artifacts["qei"], expected.artifacts["qei"])

    class Compatible:
        x = None
        value = np.array([[1.0], [2.0]])
        std = np.ones((2, 1))
        channels = {  # noqa: RUF012
            "objective": PC(np.array([[1.0], [2.0]]), np.ones((2, 1)))
        }

    result = BatchEI(n_draws=8).evaluate(
        _x(2), Compatible(), _archive([3.0]), **_arguments()
    )
    _eq(result.scores, [2.0, 1.0])


def test_composite_and_win_rate_rules() -> None:
    prediction = _prediction(V, W)
    result = Comp({"value": Mean()}, sum).evaluate(
        _x(4),
        prediction,
        _archive(),
        prepared={"value": None},
        **_arguments(),
    )
    _eq(result.scores, [-4.0, -3.0, -2.0, -1.0])
    own = _declared(Acq, reads=("objective",), evaluate=_own_evaluate)
    with pytest.raises(ConfigurationError) as refusal:
        Comp({"value": own()}, sum).evaluate(
            _x(4),
            prediction,
            _archive(),
            prepared={"value": None},
            **_arguments(),
        )
    assert refusal.value.code == "missing_acquisition_channel"
    prediction.channels["win_rate"] = PC(W)
    result = WinRate().evaluate(_x(4), prediction, _archive(), **_arguments())
    _eq(result.scores, W.ravel())


def test_wrappers_keep_the_channel_of_the_bundled_evaluate(
    checked_runtime: Any,
) -> None:
    initial = [[-4.0], [-3.8], [-3.5], [-3.0]]
    manager = _manager(_continuous())
    objective = BatchEI(n_draws=64)
    value = _declared(BatchEI, reads=("objective",))(n_draws=64)
    chosen = [
        _run(checked_runtime, "ib", _Wrap(part), manager, initial=initial)[0]
        for part in (objective, value, Mean())
    ]
    assert chosen == [[3.0], [0.0], [3.0]]
    assert _run(checked_runtime, "ib", _Wrap0(value), manager, initial=initial)[0] == [
        0.0
    ]


def test_generation_inner_scoring_reads_the_declared_score_channel(
    checked_runtime: Any,
) -> None:
    _, info = _run(checked_runtime, "gb", _RecordingScore(), _different_manager())
    assert len(info["acquisition"]) >= 2
    for direction, values in info["acquisition"]:
        assert direction == [1.0] and values == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_proposals_feedback_and_history_keep_the_original_prediction(
    checked_runtime: Any, strategy: str
) -> None:
    _, info = _run(
        checked_runtime,
        strategy,
        _RecordingScore(),
        _different_manager(),
        history=["decision_candidates"],
        feedback=_RecordingFeedback(),
    )
    assert info["acquisition"]
    assert all(values == [1.0, 2.0, 3.0, 4.0] for _, values in info["acquisition"])
    assert info["feedback"] and all(
        values == [999.0] * 4 for values in info["feedback"]
    )
    assert info["blocks"] and all(np.all(block == 999.0) for block in info["blocks"])


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_the_declared_channel_decides_which_candidate_is_evaluated(
    checked_runtime: Any, strategy: str
) -> None:
    manager = _manager(_continuous())
    assert _run(checked_runtime, strategy, Mean(), manager)[0] == [3.0]
    assert _run(checked_runtime, strategy, _declared(Mean)(), manager)[0] == [0.0]


def test_a_select_channel_inside_score_evaluates_the_objective_candidate(
    checked_runtime: Any,
) -> None:
    assert _run(
        checked_runtime,
        "ib",
        _declared(Mean, score=_select("objective"))(),
        _manager(_continuous()),
    )[0] == [3.0]
