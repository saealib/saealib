"""Surrogate managers and training sets on the driven runtime."""

from __future__ import annotations

import copy
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_driver import ScriptedEvaluator, Strategy, _optimizer, _problem

from saealib.comparators import SingleObjectiveComparator
from saealib.component import Component, register_role
from saealib.component.roles import roles_of
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import SetParameter
from saealib.execution.driving import Proposal, StepStatus
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population.genome import PermutationBatch
from saealib.problem import Problem
from saealib.problem.constraint import EqualityConstraint, InequalityConstraint
from saealib.space import PermutationSpace
from saealib.space.vector import _VectorFeatureEncoder
from saealib.surrogate.accuracy import (
    RMSE,
    KFoldAccuracyEvaluator,
    SpearmanCorrelation,
    SurrogateAccuracy,
)
from saealib.surrogate.base import ComparisonSurrogate, Surrogate
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    SurrogateManager,
    _CompositeSurrogateManagerComponent,
    _GlobalSurrogateManagerComponent,
    _PairwiseSurrogateManagerComponent,
    _SurrogateManagerComponent,
)
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    KNNConstraintObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
    PairwiseComparisonSet,
    ReferencePointComparisonSet,
    TopKBipartitionSet,
    TrainingData,
    TrainingSet,
)

_X4 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
_F4 = np.array([[0.0], [3.0], [1.0], [2.0]])
_G4 = np.array([[0.0, 0.0], [0.0, 2e-4], [1.5, 0.0], [0.2, 1e-4]])
_X_POP = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 2.0], [2.0, 2.0]])
_F_POP = np.array([[4.0], [1.0], [2.0], [3.0]])
_G_POP = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 2e-4], [0.2, 0.0]])
_X6 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.5], [0.5, 2.0]])
_F6 = np.array([[0.5], [3.0], [1.0], [4.0], [2.0], [5.0]])
_X10 = np.array([[float(i), float((i * i) % 5)] for i in range(10)])
_F10 = np.array([[float(i)] for i in range(10)])
_PERMUTATION_SCALE = np.array([2.0, 3.0, 0.5, 1.5])
_arr = np.testing.assert_array_equal
_close = np.testing.assert_allclose
_arr_equal = np.array_equal


def _table(x, f, cv, g):
    x = np.asarray(x, dtype=float)
    n = len(x)
    f = np.arange(n, dtype=float).reshape(-1, 1) if f is None else np.asarray(f, float)
    cv = np.zeros(n) if cv is None else np.asarray(cv, float)
    g = np.empty((n, 0)) if g is None else np.asarray(g, float)
    attrs = [
        PopulationAttribute("x", np.float64, (x.shape[1],)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (g.shape[1],)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    return x, f, cv, g, attrs


def _arch(x, *, f=None, cv=None, g=None) -> Archive:
    x, f, cv, g, attrs = _table(x, f, cv, g)
    archive = Archive(attrs, init_capacity=len(x) + 4)
    for i in range(len(x)):
        archive.add(x=x[i], f=f[i], g=g[i], cv=float(cv[i]))
    return archive


def _pop(x, *, f=None, cv=None, g=None) -> Population:
    x, f, cv, g, attrs = _table(x, f, cv, g)
    population = Population(attrs, init_capacity=len(x) + 4)
    population.extend({"x": x, "f": f, "g": g, "cv": cv})
    return population


def _perm_arc(space, sequences, *, f=None, g=None) -> Archive:
    genomes = PermutationBatch(
        np.asarray(sequences, dtype=np.int64), length=space.length
    )
    n = len(genomes)
    f = np.zeros((n, 1)) if f is None else np.asarray(f, float)
    g = np.empty((n, 0)) if g is None else np.asarray(g, float)
    attrs = [
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (g.shape[1],)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    archive = Archive(attrs, init_capacity=max(n, 1), genomes=genomes, space=space)
    if n:
        archive.update_rows(np.arange(n), {"f": f, "g": g, "cv": np.zeros(n)})
    return archive


def _perm(space):
    archive = _perm_arc(
        space,
        [[0, 1, 2, 3], [1, 0, 2, 3], [2, 1, 0, 3], [3, 1, 2, 0], [0, 3, 2, 1]],
        f=[[0.0], [3.0], [1.0], [4.0], [2.0]],
        g=[[0.0], [1.0], [0.0], [2.0], [0.0]],
    )
    genomes = PermutationBatch(
        [[3, 2, 1, 0], [0, 2, 3, 1], [1, 2, 0, 3], [2, 0, 1, 3], [1, 3, 0, 2]],
        length=space.length,
    )
    attrs = [
        PopulationAttribute(n, np.float64, s, **kw)
        for n, s, kw in (
            ("f", (1,), {}),
            ("g", (1,), {}),
            ("cv", (), {"default": 0.0}),
        )
    ]
    population = Population(
        attrs, init_capacity=len(genomes), genomes=genomes, space=space
    )
    population.update_rows(
        np.arange(len(genomes)),
        {
            "f": np.array([[5.0], [2.0], [4.0], [1.0], [3.0]]),
            "g": np.array([[1.0], [0.0], [2.0], [0.0], [0.0]]),
            "cv": np.zeros(len(genomes)),
        },
    )
    return archive, population


def _con_prob() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0]), threshold=0.5),
            EqualityConstraint(lambda x: float(x[1]), tolerance=1e-4),
        ],
    )


def _perm_prob() -> Problem:
    space = PermutationSpace(4)
    return Problem(
        func=lambda g: np.array([float(np.sum(np.asarray(g, dtype=float)))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
        constraints=[
            InequalityConstraint(lambda g: float(g[0]), threshold=0.5),
            InequalityConstraint(lambda g: float(g[1]), threshold=0.5),
        ],
    )


class _Scale:
    def __init__(self, scale) -> None:
        self.scale = np.asarray(scale, dtype=float)

    def encode(self, genomes) -> np.ndarray:
        return np.asarray(genomes.array, dtype=float) * self.scale


class _ScaledVectorEncoder(_VectorFeatureEncoder):
    def encode(self, genomes) -> np.ndarray:
        return 2.0 * np.asarray(genomes.array, dtype=float)


class Probe(Strategy):
    def __init__(self, action, *, empty: bool = False, **children: object) -> None:
        super().__init__()
        self.action = action
        self.empty = empty
        self.outcomes: list[object] = []
        for name, child in children.items():
            setattr(self, name, child)

    def propose(self, population, archive, *, progress, limit, comparator=None):
        outcome = self.action(self, progress, comparator)
        if outcome is not None:
            self.outcomes.append(outcome)
        if self.empty:
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        return super().propose(
            population, archive, progress=progress, limit=limit, comparator=comparator
        )


def _cmp() -> SingleObjectiveComparator:
    return SingleObjectiveComparator()


def _nearest(features, candidate, count=3):
    return np.argsort(np.sum((features - candidate) ** 2, axis=1))[:count]


def _refused(match, call, exc=ConfigurationError):
    with pytest.raises(exc, match=match):
        call()


def _local_manager(neighbors=3, metrics=None):
    evaluator = KFoldAccuracyEvaluator(metrics=metrics or [RMSE()], n_splits=2)
    return LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()), KNNObjectiveSet(neighbors), evaluator
    )


def _runtime(strategy, problem=None, *, seed=11, on_rejection="continue"):
    return _runtime_configured(
        _optimizer(strategy),
        _problem() if problem is None else problem,
        ScriptedEvaluator(),
        seed=seed,
        on_rejection=on_rejection,
    )


@contextmanager
def _ctx(
    action, *, problem=None, empty=False, seed=11, on_rejection="continue", **children
):
    probe = Probe(action, empty=empty, **children)
    runtime = _runtime(probe, problem, seed=seed, on_rejection=on_rejection)
    try:
        yield runtime, probe
    finally:
        runtime.close()


def _step(
    action, *, problem=None, empty=False, expected=StepStatus.ADVANCED, **children
):
    with _ctx(action, problem=problem, empty=empty, **children) as (runtime, probe):
        assert runtime.step() is expected
    return probe


class RecordingRBF(RBFSurrogate):
    def __init__(self, events=None, *, fail_fit: bool = False) -> None:
        super().__init__(GaussianKernel())
        self.events = events
        self.fail_fit = fail_fit
        self.fit_calls = self.post_fit_calls = self.mark = 0

    def fit(self, train_x, train_y) -> None:
        self.fit_calls += 1
        if self.events is not None:
            self.events.append(("fit", np.array(train_x), np.array(train_y)))
        if self.fail_fit:
            raise RuntimeError("fit failed")
        return super().fit(train_x, train_y)

    def post_fit(self, train_x, train_y, progress=None) -> None:
        self.post_fit_calls += 1
        self.mark += 1
        if self.events is not None:
            self.events.append(
                ("post_fit", np.array(train_x), np.array(train_y), progress)
            )

    def predict(self, test_x):
        if self.events is not None:
            self.events.append(("predict",))
        return super().predict(test_x)


class ValuesSurrogate(Surrogate):
    def __init__(self, events, *, base: float, spread: float) -> None:
        self.events = events
        self.base = base
        self.spread = spread
        self.mean = 0.0

    def fit(self, train_x, train_y) -> None:
        self.mean = float(np.mean(train_y))
        self.events.append(("fit", np.array(train_x), np.array(train_y)))

    def post_fit(self, train_x, train_y, progress=None) -> None:
        self.events.append(("post_fit", np.array(train_x), np.array(train_y), progress))

    def predict(self, test_x):
        n = np.atleast_2d(test_x).shape[0]
        return SurrogatePrediction.objective(
            value=np.full((n, 1), self.mean + self.base),
            std=np.full((n, 1), self.spread),
        )


class RecordingComparison(ComparisonSurrogate):
    def __init__(self, events=None) -> None:
        self.events = events
        self.fit_calls = self.post_fit_calls = 0

    def fit(self, train_x, train_y) -> None:
        self.fit_calls += 1
        if self.events is not None:
            self.events.append(("fit", np.array(train_x), np.array(train_y)))

    def post_fit(self, train_x, train_y, progress=None) -> None:
        self.post_fit_calls += 1
        if self.events is not None:
            self.events.append(
                ("post_fit", np.array(train_x), np.array(train_y), progress)
            )

    def predict_proba(self, test_x):
        if self.events is not None:
            self.events.append(("predict_proba", np.array(test_x)))
        return SurrogatePrediction.objective(value=np.full((len(test_x), 1), 0.75))


class _ComparisonOnly(Component):
    def predict_proba(self, test_x):
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


register_role(_ComparisonOnly, roles_of(ComparisonSurrogate)[0])


class ChildManager(_SurrogateManagerComponent):
    def __init__(self, events=None, *, channel="objective", value=1.0) -> None:
        self.events, self.channel, self.value = events, channel, value

    def _log(self, *event):
        if self.events is not None:
            self.events.append(event)

    def _fit(self, ar, pop, cmp, enc, progress):
        self._log("fit", ar, pop, cmp, enc, progress)
        self.last_accuracy = SurrogateAccuracy(
            metrics={"value": self.value}, n_samples=7
        )

    def _predict(self, xs, ar, refit, pop, cmp, enc, progress):
        self._log("predict", np.array(xs), ar, refit, pop, cmp, enc, progress)
        channel = PredictionChannel(
            value=np.full((len(xs), 1), self.value),
            std=np.full((len(xs), 1), self.value + 0.5),
        )
        return SurrogatePrediction(channels={self.channel: channel})

    def on_generation_end(self, gen, archive) -> None:
        self._log("on_generation_end", gen, archive)


def test_global_manager_fit_predict_and_accuracy_on_driver() -> None:
    events: list[tuple] = []
    surrogate = RecordingRBF(events)
    evaluator = KFoldAccuracyEvaluator(metrics=[SpearmanCorrelation()], n_splits=2)
    manager = GlobalSurrogateManager(
        surrogate, accuracy_evaluator=evaluator
    )._for_driver()
    archive = _arch(_X4, f=_F4)
    candidates = np.array([[0.25, 0.25], [1.5, 0.5]])

    def action(probe, progress, comparator):
        del probe, comparator
        manager.fit(archive, progress=progress)
        first = manager.last_accuracy
        manager.predict(candidates, archive, refit=False, progress=progress)
        unchanged = manager.last_accuracy
        manager.predict(candidates, archive, refit=True, progress=progress)
        return progress, first, unchanged, manager.last_accuracy

    progress, first, unchanged, refit_acc = _step(action, manager=manager).outcomes[0]
    assert first is not None and first.n_samples == len(archive) and unchanged is first
    assert refit_acc is not None and refit_acc is not first
    assert (
        refit_acc.metrics == evaluator.evaluate(surrogate, archive.x, archive.f).metrics
    )
    assert [e[0] for e in events] == ["fit", "post_fit", "predict"] * 2
    posts = [e for e in events if e[0] == "post_fit"]
    _arr(posts[0][1], archive.x)
    _arr(posts[0][2], archive.f)
    assert all(post[3] is progress for post in posts)
    events.clear()
    failing = GlobalSurrogateManager(RecordingRBF(events, fail_fit=True))._for_driver()
    with pytest.raises(RuntimeError, match="fit failed"):
        _step(
            lambda probe, progress, comparator: failing.predict(
                candidates, archive, refit=True, progress=progress
            ),
            manager=failing,
        )
    assert [e[0] for e in events] == ["fit"]


def test_local_manager_holdout_loo_refit_false_and_post_fit_order() -> None:
    events: list[tuple] = []
    manager = LocalSurrogateManager(
        RecordingRBF(events),
        KNNObjectiveSet(3),
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2),
    )._for_driver()
    archive = _arch(_X4, f=_F4)
    candidates = np.array([[0.2, 0.2], [0.8, 0.1], [0.1, 0.8]])

    def action(probe, progress, comparator):
        del probe, comparator
        manager.fit(archive, progress=progress)
        fit_acc = manager.last_accuracy
        manager.predict(candidates, archive, refit=True, progress=progress)
        hold_acc = manager.last_accuracy
        held = manager.last_accuracy
        manager.predict(candidates, archive, refit=False, progress=progress)
        return progress, fit_acc, hold_acc, manager.last_accuracy is held

    progress, fit_acc, hold_acc, same = _step(action, manager=manager).outcomes[0]
    baseline = _local_manager()
    baseline.fit(archive, ctx=None)
    assert fit_acc is not None and fit_acc.n_samples == len(archive)
    assert (
        fit_acc.metrics == baseline.last_accuracy.metrics and fit_acc.get("rmse") > 1e-3
    )
    baseline.predict(candidates, archive, ctx=None)
    assert hold_acc is not None and hold_acc.n_samples == len(candidates)
    assert hold_acc.metrics == baseline.last_accuracy.metrics and same is True
    n = len(candidates)
    hold_events, no_events = events[: 4 * n], events[4 * n :]
    assert [e[0] for e in hold_events] == ["fit", "post_fit", "predict", "predict"] * n
    assert [e[0] for e in no_events] == ["fit", "post_fit", "predict"] * n
    assert all(e[1].shape[0] == 2 for e in hold_events[::4])
    assert all(e[3] is progress for e in hold_events[1::4])
    _arr(hold_events[0][1], hold_events[1][1])
    _arr(hold_events[0][2], hold_events[1][2])
    assert all(e[1].shape[0] == 3 for e in no_events[::3])
    assert all(e[3] is progress for e in no_events[1::3])
    wide = _arch(_X10, f=_F10)
    constrained = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        KNNObjectiveSet(4),
        KFoldAccuracyEvaluator(metrics=[SpearmanCorrelation(), RMSE()], n_splits=2),
    )._for_driver()

    def neighbors(probe, progress, comparator):
        del probe, comparator
        constrained.fit(wide, progress=progress)
        return constrained.last_accuracy

    driven = _step(neighbors, manager=constrained).outcomes[0]
    narrow = _local_manager(4, [SpearmanCorrelation(), RMSE()])
    narrow.fit(wide, ctx=None)
    wider = _local_manager(50, [SpearmanCorrelation(), RMSE()])
    wider.fit(wide, ctx=None)
    assert driven is not None and driven.n_samples == len(wide)
    assert (
        driven.metrics == narrow.last_accuracy.metrics
        and driven.metrics != wider.last_accuracy.metrics
    )


def test_composite_builtin_children_forward_arguments_and_positions() -> None:
    events_a, events_b = [], []
    surrogate_a = ValuesSurrogate(events_a, base=1.0, spread=0.25)
    surrogate_b = ValuesSurrogate(events_b, base=10.0, spread=0.5)
    evaluator = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2)
    manager = CompositeSurrogateManager(
        {
            "alpha": GlobalSurrogateManager(
                surrogate_a,
                TopKBipartitionSet(source="archive", top_ratio=0.25),
                accuracy_evaluator=evaluator,
            ),
            "beta": GlobalSurrogateManager(surrogate_b, ArchiveObjectiveSet()),
        }
    )._for_driver()
    archive, encoder, comparator = (
        _arch(_X4, f=_F4),
        _Scale(np.array([0.5, 2.0])),
        _cmp(),
    )
    candidates = np.array([[0.1, 0.2], [0.8, 0.1]])

    def action(probe, progress, outer):
        del probe, outer
        manager.fit(
            archive, comparator=comparator, feature_encoder=encoder, progress=progress
        )
        return manager.predict(
            candidates,
            archive,
            refit=False,
            comparator=comparator,
            feature_encoder=encoder,
            progress=progress,
        ), progress

    with _ctx(action, manager=manager) as (runtime, probe):
        assert runtime.step() is StepStatus.ADVANCED
        pred, progress = probe.outcomes[0]
        encoded = np.asarray(archive.genomes.array, dtype=float) * encoder.scale
        order = comparator.sort_population(archive)
        assert (
            [e[0] for e in events_a] == [e[0] for e in events_b] == ["fit", "post_fit"]
        )
        _arr(events_a[0][1], encoded[order])
        _arr(events_a[0][2], np.array([1.0, 0.0, 0.0, 0.0]))
        assert events_a[1][3] is progress
        _arr(events_b[0][1], encoded)
        _arr(events_b[0][2], archive.f)
        assert events_b[1][3] is progress
        assert manager.last_accuracy is manager.managers["alpha"].last_accuracy
        assert (
            manager.last_accuracy is not None
            and manager.managers["beta"].last_accuracy is None
        )
        expected = evaluator.evaluate(
            surrogate_a, encoded[order], np.array([1.0, 0.0, 0.0, 0.0])
        ).metrics
        assert manager.managers["alpha"].last_accuracy.metrics == expected
        assert (
            manager.managers["alpha"].last_accuracy.metrics
            != evaluator.evaluate(surrogate_a, archive.x, archive.f).metrics
        )
        expected_channels = {
            "alpha": (np.full((2, 1), 1.25), np.full((2, 1), 0.25)),
            "beta": (np.full((2, 1), np.mean(archive.f) + 10.0), np.full((2, 1), 0.5)),
        }
        for name, (value, std) in expected_channels.items():
            _close(pred.channels[name].value, value)
            _close(pred.channels[name].std, std)
        comps = [manager, *manager.managers.values()]
        comps += [
            c for m in manager.managers.values() for c in (m.training_set, m.surrogate)
        ]
        positions = {str(runtime.tree.position_of(c)) for c in comps}
        assert 'strategy.manager.managers["alpha"]' in positions
        assert 'strategy.manager.managers["beta"]' in positions
        assert len(positions) == 7 and len({id(c.rng) for c in comps}) == 7


def test_composite_small_child_receives_all_arguments_and_generation_end() -> None:
    events_a: list[tuple] = []
    events_b: list[tuple] = []
    child_a = ChildManager(events_a, value=1.0)
    child_b = ChildManager(events_b, value=2.0)
    manager = _CompositeSurrogateManagerComponent({"a": child_a, "b": child_b})
    archive = _arch(_X4, f=_F4)
    population = _pop(_X4, f=_F4)
    encoder = _Scale(np.array([1.0, 1.0]))
    candidates = np.array([[0.2, 0.3], [0.7, 0.8]])
    comparator = _cmp()

    def action(probe, progress, outer_comparator):
        del probe, outer_comparator
        manager.fit(
            archive,
            population=population,
            comparator=comparator,
            feature_encoder=encoder,
            progress=progress,
        )
        prediction = manager.predict(
            candidates,
            archive,
            refit=False,
            population=population,
            comparator=comparator,
            feature_encoder=encoder,
            progress=progress,
        )
        manager.on_generation_end(7, archive)
        return prediction, progress

    prediction, progress = _step(action, manager=manager).outcomes[0]
    for events in (events_a, events_b):
        assert [e[0] for e in events] == ["fit", "predict", "on_generation_end"]
        assert events[0] == ("fit", archive, population, comparator, encoder, progress)
        _arr(events[1][1], candidates)
        assert events[1][2:4] == (archive, False)
        assert events[1][4:] == (population, comparator, encoder, progress)
        assert events[2] == ("on_generation_end", 7, archive)
    assert (
        manager.last_accuracy is child_a.last_accuracy
        and child_a.last_accuracy is not None
    )
    assert (
        prediction.channels["a"].value[0, 0] == 1.0
        and prediction.channels["a"].std[0, 0] == 1.5
    )
    assert (
        prediction.channels["b"].value[0, 0] == 2.0
        and prediction.channels["b"].std[0, 0] == 2.5
    )
    profile = CompositeSurrogateManager(
        {
            "pairwise": PairwiseSurrogateManager(RecordingComparison()),
            "global": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        }
    )._for_driver()
    _step(
        lambda probe, progress, outer_comparator: profile.fit(
            archive, comparator=comparator
        ),
        manager=profile,
    )
    assert profile.last_accuracy is None
    broken = _CompositeSurrogateManagerComponent(
        {"a": ChildManager(channel="win_rate"), "b": ChildManager()}
    )
    _refused(
        "objective",
        lambda: _step(
            lambda probe, progress, outer: broken.predict(
                candidates, archive, refit=False
            ),
            manager=broken,
        ),
        KeyError,
    )


def _pairs(rng, n: int, count: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(pairs) < count:
        idx = rng.choice(n, size=2, replace=False)
        key = (int(min(idx[0], idx[1])), int(max(idx[0], idx[1])))
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    return pairs


def _run_pairwise_stream_case(seed: int) -> dict:
    archive, candidates = _arch(_X6, f=_F6), np.array([[0.2, 0.2], [0.7, 0.3]])
    events: list[tuple] = []
    manager = PairwiseSurrogateManager(
        RecordingComparison(events),
        training_set=PairwiseComparisonSet(source="archive", n_pairs=3),
        n_ref=3,
    )._for_driver()
    sibling, attempts, captured, comparator = (
        ArchiveObjectiveSet()._for_driver(),
        [],
        [],
        _cmp(),
    )

    def action(probe, progress, outer):
        del outer
        events.clear()
        attempts.append(1)
        captured.append(
            (
                copy.deepcopy(manager.rng.bit_generator.state),
                copy.deepcopy(manager.training_set.rng.bit_generator.state),
                copy.deepcopy(probe.sibling.rng.bit_generator.state),
                copy.deepcopy(probe.rng.bit_generator.state),
            )
        )
        manager.predict(
            candidates, archive, refit=True, comparator=comparator, progress=progress
        )
        if len(attempts) == 1:
            raise RuntimeError("retry pairwise")

    with _ctx(action, manager=manager, sibling=sibling, seed=seed) as (runtime, probe):
        with pytest.raises(RuntimeError, match="retry pairwise"):
            runtime.step()
        assert copy.deepcopy(manager.rng.bit_generator.state) == captured[0][0]
        assert (
            copy.deepcopy(manager.training_set.rng.bit_generator.state)
            == captured[0][1]
        )
        assert runtime.step() is StepStatus.ADVANCED
        return {
            "events": list(events),
            "pre": captured[1],
            "archive": archive,
            "candidates": candidates,
            "comparator": comparator,
            "sibling": copy.deepcopy(probe.sibling.rng.bit_generator.state),
            "parent": copy.deepcopy(probe.rng.bit_generator.state),
        }


def test_pairwise_streams_draw_own_streams_and_roll_back_on_retry() -> None:
    runs = [_run_pairwise_stream_case(seed) for seed in (11, 12)]
    for state in runs:
        archive, events, comparator = (
            state["archive"],
            state["events"],
            state["comparator"],
        )
        pre_manager, pre_training, pre_sibling, pre_parent = state["pre"]
        assert [e[0] for e in events] == [
            "fit",
            "post_fit",
            "predict_proba",
            "predict_proba",
        ]
        _arr(events[0][1], events[1][1])
        _arr(events[0][2], events[1][2])
        rng = np.random.default_rng()
        rng.bit_generator.state = pre_training
        pairs = _pairs(rng, len(archive), 3)
        exp_x, exp_y = _pair_rows(
            archive.x, archive.f, archive.get_array("cv"), comparator, pairs
        )
        _arr(events[0][1], exp_x)
        _arr(events[0][2], exp_y)
        rng = np.random.default_rng()
        rng.bit_generator.state = pre_manager
        ref = rng.choice(len(archive), size=3, replace=False)
        proba = [e for e in events if e[0] == "predict_proba"]
        assert len(proba) == 2
        for index, candidate in enumerate(state["candidates"]):
            expected = np.stack(
                [np.concatenate([candidate, archive.x[r]]) for r in ref]
            )
            _arr(proba[index][1], expected)
        assert state["sibling"] == pre_sibling and state["parent"] == pre_parent
    first, second = runs
    assert not (
        _arr_equal(first["events"][0][1], second["events"][0][1])
        and _arr_equal(first["events"][2][1], second["events"][2][1])
    )
    _refused(
        "explicit rng",
        lambda: PairwiseComparisonSet(rng=np.random.default_rng(0))._for_driver(),
    )


def test_post_fit_and_last_accuracy_roll_back_with_failed_trials() -> None:
    surrogate = RecordingRBF()
    evaluator = KFoldAccuracyEvaluator(metrics=[SpearmanCorrelation()], n_splits=2)
    manager = GlobalSurrogateManager(
        surrogate, accuracy_evaluator=evaluator
    )._for_driver()
    archive = _arch(_X4, f=_F4)
    calls: list[int] = []

    def action(probe, progress, comparator):
        del probe, comparator
        calls.append(1)
        manager.fit(archive, progress=progress)
        if len(calls) in (1, 3):
            raise RuntimeError("trial failed")

    with _ctx(action, manager=manager) as (runtime, probe):
        del probe
        with pytest.raises(RuntimeError, match="trial failed"):
            runtime.step()
        assert manager.last_accuracy is None
        assert (surrogate.mark, surrogate.fit_calls, surrogate.post_fit_calls) == (
            0,
            0,
            0,
        )
        assert runtime.step() is StepStatus.ADVANCED
        first = manager.last_accuracy
        assert first is not None
        assert (surrogate.mark, surrogate.fit_calls, surrogate.post_fit_calls) == (
            1,
            1,
            1,
        )
        with pytest.raises(RuntimeError, match="trial failed"):
            runtime.step()
        assert manager.last_accuracy is first
        assert (surrogate.mark, surrogate.fit_calls, surrogate.post_fit_calls) == (
            1,
            1,
            1,
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert manager.last_accuracy is not first
        assert (surrogate.mark, surrogate.fit_calls, surrogate.post_fit_calls) == (
            2,
            2,
            2,
        )


def test_rbf_alpha_and_fitted_model_restore_on_driver() -> None:
    surrogate = RBFSurrogate(GaussianKernel())
    manager = GlobalSurrogateManager(surrogate)._for_driver()
    archive = _arch(_X4, f=_F4)
    candidates = np.array([[0.25, 0.25]])
    model_states: list[object] = []
    calls: list[int] = []

    def action(probe, progress, comparator):
        del probe, comparator
        model_states.append(surrogate._models)
        calls.append(1)
        manager.predict(candidates, archive, refit=True, progress=progress)
        if len(calls) == 3:
            raise RuntimeError("model trial failed")

    with _ctx(action, manager=manager, on_rejection="stop") as (runtime, probe):
        del probe
        assert runtime.step() is StepStatus.ADVANCED
        assert model_states[0] is None
        first_models = surrogate._models
        assert first_models is not None
        runtime.request(
            SetParameter(runtime.tree.position_of(surrogate), "alpha", 1e-2)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert model_states[1] is None
        assert surrogate.alpha == 1e-2 and surrogate._models is not first_models
        assert surrogate._models[0].alpha == 1e-2
        fitted = surrogate._models
        n_obj, n_features = surrogate.n_obj, surrogate.n_features_in_
        with pytest.raises(RuntimeError, match="model trial failed"):
            runtime.step()
        assert surrogate._models is fitted
        assert surrogate.n_obj == n_obj and surrogate.n_features_in_ == n_features
        assert runtime.step() is StepStatus.ADVANCED
        newer = surrogate._models
        assert newer is not fitted
        runtime.request(SetParameter(runtime.tree.position_of(surrogate), "alpha", 0.0))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False and runtime.fatal is True
        assert surrogate.alpha == 1e-2 and surrogate._models is newer
        assert surrogate.n_obj == n_obj and surrogate.n_features_in_ == n_features


_TRAINING_SET_CASES = [
    "archive",
    "knn",
    "constraint",
    "knn_constraint",
    "feasibility",
    "top_k",
    "level",
    "pairwise",
    "reference",
]
_TRAINING_SET_FACTORIES = {
    "archive": ArchiveObjectiveSet,
    "knn": lambda: KNNObjectiveSet(3),
    "constraint": ConstraintObjectiveSet,
    "knn_constraint": lambda: KNNConstraintObjectiveSet(3),
    "feasibility": lambda: FeasibilityClassificationSet(source="population"),
    "top_k": lambda: TopKBipartitionSet(source="population", top_ratio=0.5),
    "level": lambda: LevelBasedSet(source="population", n_levels=3),
    "pairwise": lambda: PairwiseComparisonSet(source="population"),
    "reference": lambda: ReferencePointComparisonSet(ref_source="population_best"),
}


def _make_ts(name: str):
    return _TRAINING_SET_FACTORIES[name]()


def _pair_rows(x, f, cv, comparator, pairs):
    cv_values = np.broadcast_to(np.asarray(cv, dtype=float), (len(x),))
    train_x = np.stack([np.concatenate([x[i], x[j]]) for i, j in pairs])
    train_y = np.array(
        [
            1.0
            if comparator.compare(f[i], cv_values[i], f[j], cv_values[j]) <= 0
            else 0.0
            for i, j in pairs
        ]
    )
    return train_x, train_y


def _exp_pair(x, f, comparator, cv=0.0):
    pairs = [(i, j) for i in range(len(x)) for j in range(i + 1, len(x))]
    return _pair_rows(x, f, cv, comparator, pairs)


def _exp_ref(train_x, archive, population, comparator):
    best = int(np.argmin(population.f[:, 0]))
    f_ref, cv_ref = population.f[best], population.get_array("cv")[best]
    cv_arc = archive.get_array("cv")
    labels = np.array(
        [
            1.0
            if comparator.compare(archive.f[i], cv_arc[i], f_ref, cv_ref) <= 0
            else 0.0
            for i in range(len(archive))
        ]
    )
    return train_x, labels


def _check_data(name, data, archive, population, comparator, cx, ax, px, encoded):
    g = archive.get_array("g")
    idx = _nearest(ax, cx)
    if name == "archive":
        exp = (ax, archive.f)
    elif name == "knn":
        exp = (ax[idx], archive.f[idx])
    elif name == "constraint":
        exp = (ax, g)
    elif name == "knn_constraint":
        exp = (ax[idx], g[idx])
    elif name == "feasibility":
        exp = (px, [0.0, 1.0, 0.0, 1.0, 1.0] if encoded else [0.0, 1.0, 0.0, 1.0])
    elif name == "top_k":
        order = comparator.sort_population(population)
        k = max(1, int(len(population) * 0.5))
        exp = (px[order], np.concatenate([np.ones(k), np.zeros(len(population) - k)]))
    elif name == "level":
        order = comparator.sort_population(population)
        n = len(population)
        labels = np.repeat(np.arange(2, -1, -1), n // 3)
        exp = (px[order], np.concatenate([labels, np.zeros(n - len(labels))]))
    elif name == "pairwise":
        exp = _exp_pair(px, population.f, comparator, cv=population.get_array("cv"))
    else:
        exp = _exp_ref(ax, archive, population, comparator)
    _arr(data.train_x, exp[0])
    _arr(data.train_y, exp[1])


@pytest.mark.parametrize("name", _TRAINING_SET_CASES)
@pytest.mark.parametrize("encoded", [False, True], ids=["dense", "encoded"])
def test_each_training_set_builds_on_driver(name: str, encoded: bool) -> None:
    if encoded:
        problem = _perm_prob()
        archive, population = _perm(problem.space)
        encoder = _Scale(_PERMUTATION_SCALE)
        archive_x = np.asarray(archive.genomes.array, dtype=float) * encoder.scale
        population_x = np.asarray(population.genomes.array, dtype=float) * encoder.scale
        candidate_x = archive_x[1] + np.array([0.01, 0.0, 0.01, 0.0])
    else:
        problem, encoder = _con_prob(), None
        archive, population = _arch(_X4, f=_F4, g=_G4), _pop(_X_POP, f=_F_POP, g=_G_POP)
        archive_x, population_x, candidate_x = _X4, _X_POP, np.array([0.2, 0.7])
    component, comparator = _make_ts(name)._for_driver(), _cmp()
    data = _step(
        lambda probe, progress, outer: component.build(
            archive,
            population,
            candidate_x=candidate_x,
            comparator=comparator,
            feature_encoder=encoder,
        ),
        problem=problem,
        empty=True,
        expected=StepStatus.FINISHED,
        training_set=component,
    ).outcomes[0]
    _check_data(
        name,
        data,
        archive,
        population,
        comparator,
        candidate_x,
        archive_x,
        population_x,
        encoded,
    )


@pytest.mark.parametrize("name", ["archive", "knn"])
def test_non_vector_space_without_feature_encoder_is_refused(name: str) -> None:
    problem = _perm_prob()
    archive, _ = _perm(problem.space)
    component = _make_ts(name)._for_driver()
    with _ctx(
        lambda probe, progress, comparator: component.build(
            archive, None, candidate_x=np.ones(4), feature_encoder=None
        ),
        problem=problem,
        empty=True,
        training_set=component,
    ) as (runtime, probe):
        del probe
        with pytest.raises(ValidationError, match="require the FeatureEncoder service"):
            runtime.step()


def test_reference_point_source_selection_on_driver() -> None:
    archive, population, comparator = _arch(_X4, f=_F4), _pop(_X_POP, f=_F_POP), _cmp()
    pb = ReferencePointComparisonSet(ref_source="population_best")._for_driver()
    with _ctx(
        lambda probe, progress, outer: pb.build(archive, None, comparator=comparator),
        empty=True,
        training_set=pb,
    ) as (runtime, probe):
        del probe
        with pytest.raises(ValidationError, match="requires population"):
            runtime.step()
    ab = ReferencePointComparisonSet(ref_source="archive_best")._for_driver()
    data = _step(
        lambda probe, progress, outer: ab.build(
            archive, population, comparator=comparator
        ),
        empty=True,
        expected=StepStatus.FINISHED,
        training_set=ab,
    ).outcomes[0]
    exp_x, exp_y = _exp_ref(archive.x, archive, archive, comparator)
    _arr(data.train_x, exp_x)
    _arr(data.train_y, exp_y)
    con = _arch(
        _X4,
        f=_F4,
        g=np.array([[0.0, 0.0], [0.0, 1e-4], [0.0, 2e-4], [1e-5, 0.0]]),
        cv=np.full(4, 0.5),
    )
    feas = FeasibilityClassificationSet(source="archive")._for_driver()
    tol = _step(
        lambda probe, progress, outer: feas.build(
            con, None, comparator=SingleObjectiveComparator()
        ),
        problem=_con_prob(),
        training_set=feas,
    ).outcomes[0]
    _arr(tol.train_y, [1.0, 1.0, 0.0, 1.0])
    for name in ("top_k", "level", "pairwise", "reference"):
        _refused(
            "requires a comparator",
            lambda name=name: _make_ts(name)
            ._for_driver()
            .build(
                _arch(_X4, f=_F4),
                _pop(_X_POP, f=_F_POP),
                candidate_x=np.array([0.2, 0.7]),
            ),
            ValidationError,
        )


def test_level_based_set_uses_configured_n_levels_on_driver() -> None:
    archive = _arch(_X6, f=_F6)
    population = _pop(_X6[::-1], f=_F6)
    comparator = _cmp()

    def build(n_levels, source="population"):
        component = LevelBasedSet(source=source, n_levels=n_levels)._for_driver()
        return _step(
            lambda probe, progress, outer: component.build(
                archive, population, comparator=comparator
            ),
            empty=True,
            expected=StepStatus.FINISHED,
            training_set=component,
        ).outcomes[0]

    order = comparator.sort_population(population)
    data3, data5 = build(3), build(5)
    _arr(data3.train_x, _X6[::-1][order])
    _arr(data3.train_y, [2.0, 2.0, 1.0, 1.0, 0.0, 0.0])
    _arr(data5.train_x, _X6[::-1][order])
    _arr(data5.train_y, [4.0, 3.0, 2.0, 1.0, 0.0, 0.0])
    assert not np.array_equal(data3.train_y, data5.train_y)
    archive_data = build(3, source="archive")
    _arr(archive_data.train_x, _X6[comparator.sort_population(archive)])
    _arr(archive_data.train_y, [2.0, 2.0, 1.0, 1.0, 0.0, 0.0])


def test_encoded_knn_boundaries_on_driver() -> None:
    problem = _perm_prob()
    space = problem.space
    archive, _ = _perm(space)
    encoder = _Scale(_PERMUTATION_SCALE)
    encoded = np.asarray(archive.genomes.array, dtype=float) * encoder.scale
    candidate = encoded[2]
    empty = _perm_arc(space, np.empty((0, space.length), dtype=np.int64))
    wide, single = KNNObjectiveSet(50)._for_driver(), KNNObjectiveSet(1)._for_driver()
    zero, constraint = (
        KNNObjectiveSet(0)._for_driver(),
        KNNConstraintObjectiveSet(2)._for_driver(),
    )
    cases = (
        (wide, archive, candidate.reshape(1, -1)),
        (single, archive, candidate.reshape(1, -1)),
        (zero, archive, candidate),
        (wide, empty, candidate),
        (constraint, archive, candidate),
    )

    def action(probe, progress, comparator):
        del probe, progress, comparator
        return [
            comp.build(arc, None, candidate_x=cand, feature_encoder=encoder)
            for comp, arc, cand in cases
        ]

    clamped, one, none, empty_data, knn_constraint = _step(
        action,
        problem=problem,
        empty=True,
        expected=StepStatus.FINISHED,
        wide=wide,
        single=single,
        zero=zero,
        constraint=constraint,
    ).outcomes[0]
    assert (clamped.train_x.shape, clamped.train_y.shape) == ((5, 4), (5, 1))
    assert (one.train_x.shape, one.train_y.shape) == ((1, 4), (1, 1))
    _arr(one.train_x, encoded[_nearest(encoded, candidate, 1)])
    assert (none.train_x.shape, none.train_y.shape) == ((0, 4), (0, 1))
    assert (empty_data.train_x.shape, empty_data.train_y.shape) == ((0, 4), (0, 1))
    _arr(knn_constraint.train_y, archive.g[_nearest(encoded, candidate, 2)])
    zero_g = _perm_arc(space, [[0, 1, 2, 3], [1, 0, 2, 3]])
    for name, cx, message in (
        ("knn_constraint", None, "requires candidate_x"),
        ("knn_constraint", np.ones(4), "0 columns"),
        ("knn", None, "requires candidate_x"),
    ):
        component = (
            KNNConstraintObjectiveSet(2)
            if name == "knn_constraint"
            else KNNObjectiveSet(2)
        )._for_driver()
        with _ctx(
            lambda probe, progress, comparator: component.build(
                zero_g, None, candidate_x=cx, feature_encoder=encoder
            ),
            problem=problem,
            empty=True,
            training_set=component,
        ) as (runtime, probe):
            del probe
            with pytest.raises(ValidationError, match=message):
                runtime.step()


def test_registered_vector_encoder_is_used_and_invalid_encoder_refused() -> None:
    encoder = _Scale(np.array([10.0, 1.0]))
    problem = _problem()
    problem.space.services.register("FeatureEncoder", encoder)
    archive = _arch(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 5.0]]), f=_F4[:3])
    component = KNNObjectiveSet(1)._for_driver()
    candidate = np.array([6.0, 4.0])
    explicit = _Scale(np.array([1.0, 1.0]))

    def action(probe, progress, comparator):
        del probe, progress, comparator
        return (
            component.build(archive, None, candidate_x=candidate),
            component.build(
                archive, None, candidate_x=candidate, feature_encoder=explicit
            ),
        )

    probe = _step(action, problem=problem, training_set=component)
    registered, explicit_result = probe.outcomes[0]
    _arr(registered.train_x, np.array([[10.0, 0.0]]))
    _arr(registered.train_y, archive.f[1:2])
    _arr(explicit_result.train_x, archive.x[2:3])
    calls, original = [], archive.get_knn
    archive.get_knn = lambda x, k: (calls.append(1), original(x, k))[1]
    _step(
        lambda probe, progress, comparator: component.build(
            archive,
            None,
            candidate_x=candidate,
            feature_encoder=_VectorFeatureEncoder(),
        ),
        problem=problem,
        training_set=component,
    )
    assert calls == [1]
    subclass = ArchiveObjectiveSet()._for_driver()
    probe = _step(
        lambda probe, progress, comparator: subclass.build(
            archive, None, feature_encoder=_ScaledVectorEncoder()
        ),
        problem=_problem(),
        training_set=subclass,
    )
    _arr(probe.outcomes[0].train_x, archive.x * 2.0)
    bad_problem = _problem()
    bad_problem.space.services.register("FeatureEncoder", object())
    bad_component = ArchiveObjectiveSet()._for_driver()
    with _ctx(
        lambda probe, progress, comparator: bad_component.build(archive, None),
        problem=bad_problem,
        training_set=bad_component,
    ) as (runtime, probe):
        del probe
        with pytest.raises(ValidationError, match="require the FeatureEncoder service"):
            runtime.step()


def test_encoded_local_manager_uses_encoded_features_on_driver() -> None:
    problem = _perm_prob()
    space = problem.space
    archive, _ = _perm(space)
    encoder = _Scale(_PERMUTATION_SCALE)
    events: list[tuple] = []
    evaluator = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2)
    manager = LocalSurrogateManager(
        RecordingRBF(events), KNNObjectiveSet(3), evaluator
    )._for_driver()
    encoded = np.asarray(archive.genomes.array, dtype=float) * encoder.scale
    candidates = encoded[:2]

    def action(probe, progress, comparator):
        del probe, comparator
        manager.fit(archive, feature_encoder=encoder, progress=progress)
        fit_accuracy = manager.last_accuracy
        manager.predict(
            candidates, archive, refit=True, feature_encoder=encoder, progress=progress
        )
        return fit_accuracy, manager.last_accuracy

    fit_accuracy, hold_accuracy = _step(
        action,
        problem=problem,
        empty=True,
        expected=StepStatus.FINISHED,
        manager=manager,
    ).outcomes[0]
    assert fit_accuracy is not None and fit_accuracy.n_samples == len(archive)
    g, cv = archive.get_array("g"), archive.get_array("cv")
    encoded_baseline = _local_manager()
    encoded_archive = _arch(encoded, f=archive.f, g=g, cv=cv)
    encoded_baseline.fit(encoded_archive, ctx=None)
    assert fit_accuracy.metrics == encoded_baseline.last_accuracy.metrics
    encoded_baseline.predict(candidates, encoded_archive, ctx=None)
    assert hold_accuracy is not None and hold_accuracy.n_samples == len(candidates)
    assert hold_accuracy.metrics == encoded_baseline.last_accuracy.metrics
    assert hold_accuracy.get("rmse") > 1e-3
    raw_archive = _arch(
        np.asarray(archive.genomes.array, dtype=float), f=archive.f, g=g, cv=cv
    )
    raw_baseline = _local_manager()
    raw_baseline.fit(raw_archive, ctx=None)
    assert fit_accuracy.metrics != raw_baseline.last_accuracy.metrics
    _arr(events[0][1], encoded[_nearest(encoded, candidates[0], 3)[1:]])


def test_encoded_pairwise_manager_uses_encoded_references_on_driver() -> None:
    problem = _perm_prob()
    space = problem.space
    archive, _ = _perm(space)
    encoder = _Scale(_PERMUTATION_SCALE)
    events: list[tuple] = []
    manager = PairwiseSurrogateManager(
        RecordingComparison(events),
        training_set=PairwiseComparisonSet(n_pairs=3),
        n_ref=2,
    )._for_driver()
    encoded = np.asarray(archive.genomes.array, dtype=float) * encoder.scale
    candidates = encoded[:2]
    comparator = _cmp()
    pre_state: list[dict] = []

    def action(probe, progress, outer_comparator):
        del probe, outer_comparator
        pre_state.append(copy.deepcopy(manager.rng.bit_generator.state))
        manager.predict(
            candidates,
            archive,
            refit=True,
            comparator=comparator,
            feature_encoder=encoder,
            progress=progress,
        )

    _step(
        action,
        problem=problem,
        empty=True,
        expected=StepStatus.FINISHED,
        manager=manager,
    )
    rng = np.random.default_rng()
    rng.bit_generator.state = pre_state[0]
    expected_ref = rng.choice(len(archive), size=2, replace=False)
    proba = [event for event in events if event[0] == "predict_proba"]
    assert len(proba) == 2
    for index, candidate in enumerate(candidates):
        expected_pairs = np.stack(
            [np.concatenate([candidate, encoded[ref]]) for ref in expected_ref]
        )
        _arr(proba[index][1], expected_pairs)


def test_for_driver_returns_role_components_and_transfers_settings() -> None:
    evaluator = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2)
    surrogate = RBFSurrogate(GaussianKernel())

    def gm(**kw):
        return GlobalSurrogateManager(surrogate, **kw)

    def check_manager(public, **attrs):
        assert roles_of(type(public)) == ()
        component = public._for_driver()
        assert [r.name for r in roles_of(type(component))] == ["surrogate_manager"]
        for key, value in attrs.items():
            actual = (
                list(component.managers)
                if key == "managers_order"
                else getattr(component, key)
            )
            assert actual == value

    def check_set(instance, **attrs):
        component = instance._for_driver()
        assert [r.name for r in roles_of(type(component))] == ["training_set"]
        assert all(getattr(component, k) == v for k, v in attrs.items())

    check_manager(gm(accuracy_evaluator=evaluator), accuracy_evaluator=evaluator)
    check_manager(
        LocalSurrogateManager(surrogate, accuracy_evaluator=evaluator),
        accuracy_evaluator=evaluator,
    )
    check_manager(
        CompositeSurrogateManager({"b": gm(), "a": LocalSurrogateManager(surrogate)}),
        managers_order=["b", "a"],
    )
    check_manager(PairwiseSurrogateManager(RecordingComparison(), n_ref=3), n_ref=3)
    check_set(KNNObjectiveSet(3), n_neighbors=3)
    check_set(KNNConstraintObjectiveSet(4), n_neighbors=4)
    check_set(FeasibilityClassificationSet(source="population"), source="population")
    check_set(
        TopKBipartitionSet(source="population", top_ratio=0.25),
        source="population",
        top_ratio=0.25,
    )
    check_set(LevelBasedSet(source="archive", n_levels=3), source="archive", n_levels=3)
    check_set(
        PairwiseComparisonSet(source="population", n_pairs=3),
        source="population",
        n_pairs=3,
    )
    check_set(
        ReferencePointComparisonSet(ref_source="archive_best"),
        ref_source="archive_best",
    )


def test_manager_refusals_construction_and_custom_subclasses() -> None:
    surrogate = RBFSurrogate(GaussianKernel())
    managers = [
        GlobalSurrogateManager(surrogate),
        LocalSurrogateManager(surrogate),
        CompositeSurrogateManager({"a": GlobalSurrogateManager(surrogate)}),
        PairwiseSurrogateManager(RecordingComparison()),
    ]
    for manager in managers:
        hooked = manager.with_on_generation_end(lambda g, a, c: None)
        _refused("on_generation_end", lambda h=hooked: h._for_driver())
    child = GlobalSurrogateManager(surrogate).with_on_generation_end(
        lambda g, a, c: None
    )
    _refused(
        "on_generation_end",
        lambda: CompositeSurrogateManager(
            {"a": child, "b": GlobalSurrogateManager(surrogate)}
        )._for_driver(),
    )
    BareSet = type("BareSet", (ArchiveObjectiveSet,), {})
    BareBaseSet = type(
        "BareBaseSet",
        (TrainingSet,),
        {
            "build": lambda self,
            archive,
            population,
            candidate_x=None,
            *,
            ctx: TrainingData(archive.x, archive.f)
        },
    )
    BareBaseManager = type(
        "BareBaseManager",
        (SurrogateManager,),
        {
            "predict": lambda self,
            candidates_x,
            archive,
            *,
            refit=True,
            ctx: SurrogatePrediction(channels={})
        },
    )

    class ConvertedSet(ArchiveObjectiveSet):
        def _for_driver(self):
            return super()._for_driver()

    BadConverter = type("BadConverter", (), {"_for_driver": lambda self: object()})
    for inst in (BareSet(), BareBaseSet(), BareBaseManager()):
        _refused("_for_driver", lambda inst=inst: inst._for_driver())
    assert [r.name for r in roles_of(type(ConvertedSet()._for_driver()))] == [
        "training_set"
    ]
    ts = ArchiveObjectiveSet()._for_driver()
    r = _refused
    mc = _CompositeSurrogateManagerComponent

    def gd(**kw):
        return GlobalSurrogateManager(surrogate, **kw)._for_driver()

    def pd(**kw):
        return _PairwiseSurrogateManagerComponent(n_ref=2, **kw)

    r("at least one", lambda: mc({}), ValidationError)
    r("training_set", lambda: gd(training_set=object()))
    r("surrogate", lambda: GlobalSurrogateManager(object())._for_driver())
    r("comparison_surrogate", lambda: PairwiseSurrogateManager(surrogate)._for_driver())
    r("surrogate", lambda: pd(surrogate=_ComparisonOnly(), training_set=ts))
    r(
        "training_set",
        lambda: pd(surrogate=RecordingComparison(), training_set=object()),
    )
    r("comparison_surrogate", lambda: pd(surrogate=surrogate, training_set=ts))
    r("training_set", lambda: gd(training_set=BadConverter()))
    r("surrogate_manager", lambda: mc({"bad": object()}))
    component = mc(OrderedDict([("a", ChildManager())]))
    assert type(component.managers) is dict and list(component.managers) == ["a"]
    assert (
        _GlobalSurrogateManagerComponent(
            surrogate=surrogate, training_set=ts, accuracy_evaluator=None
        ).last_accuracy
        is None
    )
