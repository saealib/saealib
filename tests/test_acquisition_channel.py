"""An acquisition function reads the prediction channel it declares."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from _support.component_fixtures import FixedInitializer
from _support.surrogate_fixtures import acquisition_call_arguments as _args

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    algorithms,
    exceptions,
    max_fe,
    planning,
    population,
    surrogate,
)
from saealib import acquisition as acq
from saealib.acquisition import base as base_module

GB = sl.GenerationBasedStrategy
IB = sl.IndividualBasedStrategy
PS = sl.PreSelectionStrategy
CE = exceptions.ConfigurationError
VE = exceptions.ValidationError
Mean = acq.MeanPrediction
LCB = acq.LowerConfidenceBound
EI = acq.ExpectedImprovement
Batch = acq.BatchExpectedImprovement
MaxU = acq.MaxUncertainty
Acq = acq.AcquisitionFunction
Res = acq.AcquisitionResult
Comp = acq.CompositeAcquisition
Win = acq.WinRateAcquisition
EHVI = acq.EHVIAcquisition
SMSEGO = acq.SMSEGOAcquisition
ParEGO = acq.ParEGOAcquisition
PC = surrogate.PredictionChannel
SP = surrogate.SurrogatePrediction
Sur = surrogate.Surrogate
GSM = surrogate.GlobalSurrogateManager
AOS = surrogate.ArchiveObjectiveSet
Archive = population.Archive
Attr = population.PopulationAttribute
TopK = planning.TopKEvaluation
Algo = algorithms.base.Algorithm
V = np.array([[1.0], [2.0], [3.0], [4.0]])
W = np.array([[4.0], [3.0], [2.0], [1.0]])
STD = np.array([[0.5], [1.0], [1.5], [2.0]])
W2 = np.array([2.0])


# fmt: off
def _x(n=4): return np.zeros((n, 1))


def _eq(a, b): np.testing.assert_array_equal(a, b)


def _close(a, b): np.testing.assert_allclose(a, b)


def _a(*rows):
    rows = list(rows) if rows else [[0.0]]
    attrs = [Attr("x", float, (1,)), Attr("f", float, (len(rows[0]),))]
    arc = Archive(attrs, init_capacity=len(rows) + 2)
    for i, row in enumerate(rows):
        arc.add(x=np.array([float(i)]), f=np.asarray(row, float))
    return arc


def _pc(v, std=None, kind=None, cov=None):
    arr = np.asarray(v, float)
    if arr.ndim != 2:
        arr = arr.reshape(-1, 1)
    err = None if std is None else np.asarray(std, float)
    if err is not None and err.ndim != 2:
        err = err.reshape(-1, 1)
    return PC(arr, err, covariance=cov, kind=kind)


def _p(o, v, *, ok=None, vk=None, os=None, vs=None, oc=None, vc=None):
    return SP({"objective": _pc(o, os, ok, oc), "value": _pc(v, vs, vk, vc)})


def _s(a, pred, archive=None, **opts):
    arch = _a() if archive is None else archive
    return a.evaluate(_x(len(pred.value)), pred, arch, **_args(), **opts).scores


def _d(base, channel="value", reads=("objective", "score"), **attrs):
    body = dict(channel=channel, reads=reads,
                requires_uncertainty=base.requires_uncertainty, **attrs)
    return type("Declared", (base,), body)


def _select(name):
    def score(self, prediction, reference=None, rng=None):
        return super(type(self), self).score(
            prediction.select_channel(name), reference, rng)
    return score


def _clip_score(self, prediction, reference=None, rng=None):
    clipped = SP.objective(np.clip(prediction.value, 0.0, 3.0))
    return super(type(self), self).score(clipped, reference, rng)


def _own_evaluate(self, candidates_x, prediction, archive, rng=None, *,
                  prepared=None, progress, direction=None):
    return Res(scores=prediction.value[:, 0].copy())


def _super_evaluate(self, candidates_x, prediction, archive, rng=None, *,
                    prepared=base_module._UNSET, progress, direction=None):
    return super(type(self), self).evaluate(candidates_x, prediction, archive, rng,
        prepared=prepared, progress=progress, direction=direction)


def _part_init(self):
    Mean.__init__(self)
    self.part = Mean()


def _with_part(self, prediction, reference=None, rng=None):
    ch = PC(prediction.channels["objective"].value, kind="objective")
    return self.part.score(SP({"objective": ch}), reference, rng)


def _kindless_part(self, prediction, reference=None, rng=None):
    return self.part.score(SP.objective(
        np.minimum(prediction.value, 3.0)), reference, rng)


def _kindless_own(self, prediction, reference=None, rng=None):
    built = SP.objective(np.minimum(prediction.value, 3.0))
    return super(type(self), self).score(built, reference, rng)


def _score_ei(self, prediction, reference=None, rng=None):
    return prediction.value[:, 0] * self.direction[0]


class _Ch(Sur):
    default_transform: ClassVar = {"x": None}
    def __init__(self, obj, val, *, name="value", kind="objective", std=0.01):
        self.obj, self.val = obj, val
        self.name, self.kind, self.std = name, kind, std
    def fit(self, train_x, train_y):
        pass
    def predict(self, test_x):
        x = np.asarray(test_x, float)
        rows = len(x)
        std = None if self.std is None else np.full((rows, 1), self.std)
        cov = None if std is None else np.eye(rows) * self.std**2
        return SP({
          "objective": PC(self.obj(x, rows), std, covariance=cov, kind="objective"),
          self.name: PC(self.val(x, rows), std, covariance=cov, kind=self.kind),
        }, x=x)


def _m(sur, name="value", kind="objective"):
    predicts = {"objective": "objective", name: kind}
    unc = {key: True for key in predicts} if sur.std else False
    return type("M", (GSM,), {"predicts": predicts,
                              "provides_uncertainty": unc})(sur, AOS())


def _cont(): return _m(_Ch(lambda x, rows: 5.0 - x, lambda x, rows: 1.0 + x))


class _Fixed(Algo):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        rows = population.empty_like(capacity=4)
        rows.extend({"x": np.array([[0.0], [1.0], [2.0], [3.0]])})
        return rows

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator


def _run(checked_runtime, strategy, acquisition, manager, *, initial=None):
    seen = []
    def func(x):
        return seen.append(v := float(np.asarray(x, float)[0])) or v**2
    kw = dict(algorithm=_Fixed(), surrogate_manager=manager, acquisition=acquisition)
    if strategy == "ib":
        comp = IB(0.25, evaluation_planner=TopK(1), **kw)
    elif strategy == "ps":
        comp = PS(4, 1, **kw)
    else:
        comp = GB(1, evaluation_planner=TopK(1), **kw)
    problem = Problem(func, dim=1, n_obj=1, direction=np.array([-1.0]),
                      lb=[-5.0], ub=[5.0])
    root = Optimizer(problem, strategy=comp, initializer=FixedInitializer(
        initial or [[-4.], [-3.], [-2.], [-1.]]), termination=max_fe(5))
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    return seen[4:]


class _Outer(Acq):
    channel = "value"
    reads = ("score",)
    requires_uncertainty = True
    def __init__(self, part, how="evaluate"):
        self.part, self.how = part, how
    def evaluate(self, candidates_x, prediction, archive, rng=None, *,
                 prepared=None, progress, direction=None):
        if self.how == "evaluate":
            return self.part.evaluate(candidates_x, prediction, archive, rng,
                                      progress=progress)
        ref = self.part.prepare(archive, rng, progress=progress)
        return Res(scores=self.part.score(prediction.select_channel("objective"),
                                          ref, rng))


def test_declared_channel_objective_kind():
    _eq(_s(_d(Mean)(), _p(W * 9, V, ok="score")), [-1.0, -2.0, -3.0, -4.0])


def test_declared_channel_score_kind():
    _eq(_s(_d(Mean)(), _p(W * 9, V, vk="score")), [1.0, 2.0, 3.0, 4.0])


def test_weights_do_not_apply_to_score_channel():
    _eq(_s(_d(Mean)(weights=W2), _p(W * 9, V, vk="score")), [1.0, 2.0, 3.0, 4.0])


def test_weights_apply_to_objective_channel():
    pred = _p(W * 9, V, vk="objective")
    _eq(_s(_d(Mean)(weights=W2), pred), [-2.0, -4.0, -6.0, -8.0])


def test_clipped_labels_in_score_stay_larger_better():
    pred = _p(W * 9, V, vk="score")
    _eq(_s(_d(Mean, score=_clip_score)(weights=W2), pred), [1.0, 2.0, 3.0, 3.0])


def test_kindless_prediction_uses_evaluated_kind():
    pred = _p(V, W, ok="score")
    own = _d(Mean, channel="objective", score=_kindless_own)
    part = _d(Mean, channel="objective", __init__=_part_init, score=_kindless_part)
    _eq(_s(own(), pred), [1.0, 2.0, 3.0, 3.0])
    _eq(_s(part(), pred), [1.0, 2.0, 3.0, 3.0])


def test_direct_score_follows_prediction_kind():
    pred = _p(V, V, ok="score")
    _eq(Mean().score(pred), [1.0, 2.0, 3.0, 4.0])
    _eq(Mean(weights=W2).score(pred), [1.0, 2.0, 3.0, 4.0])


def test_select_objective_in_labels_uses_problem_direction():
    pred = _p(V, W, ok="objective", vk="score")
    a = _d(Mean, score=_select("objective"))
    _eq(_s(a(), pred), [-1.0, -2.0, -3.0, -4.0])
    _eq(_s(a(weights=W2), pred), [-2.0, -4.0, -6.0, -8.0])


def test_select_value_in_score_uses_score_direction():
    pred = _p(V, W, ok="objective", vk="score")
    _eq(_s(_d(Mean, score=_select("value"))(), pred), [4.0, 3.0, 2.0, 1.0])


def test_kept_part_objective_values_states_kind():
    pred = _p(V, W, ok="objective", vk="score")
    a = _d(Mean, __init__=_part_init, score=_with_part)
    _eq(_s(a(), pred), [-1.0, -2.0, -3.0, -4.0])


def test_channel_names_and_original_prediction_unchanged():
    seen = []
    def look(self, prediction, reference=None, rng=None):
        seen.append(sorted(prediction.channels))
        return (prediction.value[:, 0] * 1000.0
                + prediction.channels["objective"].value[:, 0])
    pred = _p(W * 9, V)
    _eq(_s(_d(Mean, score=look)(), pred), [1036.0, 2027.0, 3018.0, 4009.0])
    assert seen == [["objective", "value"]]
    _eq(pred.value.ravel(), [36.0, 27.0, 18.0, 9.0])


def test_reading_another_prediction_uses_its_objective():
    other = _p(W * 100, V)

    def read(self, prediction, reference=None, rng=None):
        return other.value[:, 0] + 0.0 * prediction.value[:, 0]

    _eq(_s(_d(Mean, score=read)(), _p(W * 9, V)), [400.0, 300.0, 200.0, 100.0])


def test_direct_score_reads_given_prediction():
    a = _d(Mean)()
    _eq(a.score(_p([100.0] * 4, W, vk="score")), [-100.0] * 4)
    with pytest.raises(KeyError, match="objective"):
        a.score(SP({"value": PC(W, kind="score")}))


def test_direction_length_checks_declared_channel():
    pred = _p([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(VE, match="2 columns"):
        _s(_d(Mean)(), pred, direction=[1.0])
    _eq(_s(_d(Mean)(), pred, direction=[1.0, -1.0]), [-1.0, -1.0])


@pytest.mark.parametrize("base", [Mean, acq.CORSDistance])
def test_direction_length_for_subclass_calling_super(base):
    pred = _p([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    a = _d(base, reads=("objective",), evaluate=_super_evaluate)
    with pytest.raises(VE, match="2 columns"):
        _s(a(), pred, direction=[1.0])
    _eq(_s(a(), pred, direction=[1.0, -1.0]), [-1.0, -1.0])


def test_user_own_evaluate_not_checked_for_direction_length():
    pred = _p([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    a = _d(Acq, reads=("objective",), evaluate=_own_evaluate)
    _eq(_s(a(), pred, direction=[1.0]), [10.0, 20.0])


def test_missing_declared_channel_refused():
    with pytest.raises(CE) as refusal:
        _s(_d(Mean)(), SP.objective(V))
    assert refusal.value.code == "missing_acquisition_channel"


def test_batch_missing_declared_channel_refused():
    a = _d(Batch, reads=("objective",))(n_draws=8)
    with pytest.raises(CE) as refusal:
        _s(a, SP({"objective": PC(V, STD)}))
    assert refusal.value.code == "missing_acquisition_channel"


def test_declared_lower_confidence_bound_channel():
    pred = _p([100.0, 200.0, 300.0, 400.0], V, os=[1.0] * 4, vs=STD)
    _close(_s(_d(LCB)(kappa=1.0), pred), -np.asarray(V - STD).ravel())


def test_lower_confidence_bound_select_objective_and_value():
    pred = _p(V, W, ok="objective", vk="score", os=STD, vs=STD)
    a = _d(LCB, score=_select("objective"))(kappa=1.0)
    _close(_s(a, pred), -(V - STD).ravel())
    a = _d(LCB, score=_select("value"))(kappa=1.0)
    _close(_s(a, pred), (W + STD).ravel())


def test_declared_expected_improvement_channel():
    pred = _p([10., 20., 30.], [-1., 0., 1.], os=[1.] * 3, vs=[.5, 1., 2.])
    base = SP.objective(np.array([[-1.], [0.], [1.]]), np.array([[.5], [1.], [2.]]))
    expected = EI(reference=0.).evaluate(_x(3), base, None, **_args()).scores
    _close(_s(_d(EI)(reference=0.), pred), expected)


def test_expected_improvement_refuses_score_channel():
    pred = _p(V, W, ok="score", vk="score", os=STD, vs=STD)
    with pytest.raises(CE) as refusal:
        _s(_d(EI)(reference=0.0), pred)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_user_expected_improvement_reading_score_gets_plus_one():
    a = _d(EI, channel="objective", reads=("score",), score=_score_ei)(reference=0.0)
    _eq(_s(a, _p(V, V, ok="score")), [1.0, 2.0, 3.0, 4.0])


def test_max_uncertainty_declared_channel():
    pred = _p(V, W, ok="score", vk="score", os=STD, vs=STD)
    _eq(_s(_d(MaxU, score=_select("value"))(weights=W2), pred), STD.ravel())


def test_uncertainty_weights_not_applied_to_score_channel():
    pred = _p(W, V, os=W, vs=V, vk="score")
    _eq(_s(_d(MaxU)(weights=np.array([10.0])), pred), V.ravel())


def test_batch_expected_improvement_declared_channel():
    pred = _p(5. - V, 1. + V, os=np.full((4, 1), .01), vs=np.full((4, 1), .01),
              oc=np.eye(4) * 1e-4, vc=np.eye(4) * 1e-4, vk="objective")
    a = _d(Batch, reads=("objective",))(n_draws=64)
    res = a.evaluate(_x(), pred, _a([9.]), **_args())
    exp = Batch(n_draws=64).evaluate(
        _x(), SP({"objective": pred.channels["value"]}), _a([9.]), **_args())
    _eq(res.scores, exp.scores)
    _eq(res.artifacts["order"], exp.artifacts["order"])
    _close(res.artifacts["qei"], exp.artifacts["qei"])


def test_batch_expected_improvement_accepts_duck():
    ch = {"objective": PC(np.array([[1.], [2.]]), np.ones((2, 1)))}
    duck = type("Duck", (), {"x": None, "value": np.array([[1.], [2.]]),
                             "std": np.ones((2, 1)), "channels": ch})()
    _eq(Batch(n_draws=8).evaluate(_x(2), duck, _a([3.]), **_args()).scores, [2., 1.])


def test_part_reading_objectives_evaluates_inside_labels():
    pred = _p(V, W, ok="objective", vk="score", os=STD * 0.3, vs=STD * 0.3)
    outer = _Outer(EI(reference=5.))
    view = base_module._reading_channel(pred, "value")
    with base_module._reading(outer, view):
        actual = _s(outer, view)
    _eq(actual, _s(EI(reference=5.0), pred.select_channel("objective")))


def test_batch_part_reading_objectives_evaluates_inside_labels():
    pred = _p(V, W, ok="objective", vk="score", os=STD * 0.3, vs=STD * 0.3)
    outer = _Outer(Batch(n_draws=64))
    view = base_module._reading_channel(pred, "value")
    with base_module._reading(outer, view):
        actual = _s(outer, view, _a([9.0]))
    _eq(actual, _s(Batch(n_draws=64), pred.select_channel("objective"), _a([9.0])))


@pytest.mark.parametrize("make", [
    lambda: EI(), lambda: EHVI(reference_point=np.array([9., 9.])),
    lambda: SMSEGO(reference_point=np.array([9., 9.])), lambda: ParEGO()])
def test_archive_part_inside_labels_prepares_and_scores(make):
    pred = _p(np.hstack([V, V]), W, ok="objective", vk="score",
              os=np.full((4, 2), .3), vs=np.full((4, 1), .3))
    archive = _a([5., 5.], [6., 6.])
    part = make()
    rng, prog = np.random.default_rng(0), _args()["progress"]
    expected = part.score(pred.select_channel("objective"),
                          part.prepare(archive, rng, progress=prog), rng)
    outer = _Outer(part, how="score")
    view = base_module._reading_channel(pred, "value")
    with base_module._reading(outer, view):
        actual = _s(outer, view, archive)
    _close(actual, expected)


def test_part_with_kind_score_prediction_refused():
    with pytest.raises(CE) as refusal:
        EI(reference=5.0).score(_p(V, V, ok="score", os=STD), None)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_composite_parts_receive_channel_under_objective():
    r = Comp({"value": Mean()}, sum).evaluate(_x(), _p(V, W), _a(),
                                             prepared={"value": None}, **_args())
    _eq(r.scores, [-4., -3., -2., -1.])


def test_composite_part_declaring_other_channel_refused():
    own = _d(Acq, reads=("objective",), evaluate=_own_evaluate)
    with pytest.raises(CE) as refusal:
        Comp({"value": own()}, sum).evaluate(_x(), _p(V, W), _a(),
                                             prepared={"value": None}, **_args())
    assert refusal.value.code == "missing_acquisition_channel"


def test_win_rate_acquisition_reads_win_rate_channel():
    pred = _p(V, W)
    pred.channels["win_rate"] = PC(W)
    res = Win().evaluate(_x(), pred, _a(), **_args())
    _eq(res.scores, W.ravel())


@pytest.mark.parametrize("kind, expected", [
    ("bo", [3.]), ("bv", [0.]), ("mean", [3.]), ("w0", [0.])])
def test_wrappers_keep_bundled_evaluate_channel(checked_runtime, kind, expected):
    initial = [[-4.], [-3.8], [-3.5], [-3.]]
    manager = _cont()
    parts = {"bo": Batch(n_draws=64), "mean": Mean(),
             "bv": _d(Batch, reads=("objective",))(n_draws=64),
             "w0": _d(Batch, reads=("objective",))(n_draws=64)}
    channel = "objective" if kind == "w0" else "value"
    outer = _d(_Outer, channel=channel, reads=("objective",))(parts[kind])
    _eq(_run(checked_runtime, "ib", outer, manager, initial=initial)[0], expected)


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_declared_channel_decides_evaluated_candidate(checked_runtime, strategy):
    manager = _cont()
    _eq(_run(checked_runtime, strategy, Mean(), manager)[0], [3.0])
    _eq(_run(checked_runtime, strategy, _d(Mean)(), manager)[0], [0.0])


def test_select_channel_in_score_evaluates_objective_candidate(checked_runtime):
    a = _d(Mean, score=_select("objective"))()
    _eq(_run(checked_runtime, "ib", a, _cont())[0], [3.0])

def test_direction_length_skips_insensitive_acquisitions():
    sd = np.full((4, 1), .3)
    g = PC(np.hstack([V, W]) - 2.5, np.hstack([sd, sd]), kind="constraint")
    pred = SP({"objective": PC(V, sd), "g": g})
    comp = Comp({"objective": EI(reference=5.), "g": acq.ProbabilityOfFeasibility()},
                lambda s: s[0] * s[1])
    expected = np.round(_s(comp, pred, _a(), direction=[-1.]), 3)
    _eq(expected, [3.99, 2.847, 0.095, 0.])
    _eq(_s(MaxU(), _p(V, W, os=sd, vs=sd), direction=[1., -1.]), [.3] * 4)
