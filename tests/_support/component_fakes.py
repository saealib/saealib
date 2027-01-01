"""Test doubles that replace algorithms, surrogates, and encoders."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from _support.sticky import StickyList
from _support.strategy_nodes import ScriptedStrategy
from saealib import GA
from saealib.acquisition.base import CompositeAcquisition
from saealib.acquisition.mean import MeanPrediction
from saealib.algorithm.base import Algorithm
from saealib.crossover import CrossoverBLXAlpha, PostCrossover
from saealib.mutation import MutationUniform, PostMutation
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import (
    PostFitSurrogate,
    RBFSurrogate,
    RegressionSurrogate,
)
from saealib.surrogate.base import ComparisonSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction
from saealib.surrogate.rbf_kernel import GaussianKernel


class EmptyGA(GA):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return population.empty_like(capacity=0)

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


class FaultyRBF(RBFSurrogate):
    def __init__(
        self,
        *args: Any,
        predict_failures: Any = (),
        post_fit_failures: Any = (),
        log: Any = None,
        outputs: Any = None,
        progress_log: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.predict_failures = StickyList(predict_failures)
        self.post_fit_failures = StickyList(post_fit_failures)
        self.post_fit_count = 0
        self.log = log
        self.outputs = outputs
        self.progress_log = progress_log

    def post_fit(self, train_x, train_y, ctx=None):
        super().post_fit(train_x, train_y, ctx)
        if self.progress_log is not None:
            assert ctx is not None
            self.progress_log.append((ctx.gen, ctx.decision_count))
        if self.post_fit_failures:
            self.post_fit_failures.pop(0)
            raise RuntimeError("post_fit failed")
        self.post_fit_count = self.post_fit_count + 1

    def predict(self, test_x):
        if self.log is not None:
            self.log.append(np.array(test_x, dtype=float, copy=True))
        if self.predict_failures:
            self.predict_failures.pop(0)
            raise RuntimeError("predict failed")
        result = super().predict(test_x)
        if self.outputs is not None:
            self.outputs.append(np.array(result.value, dtype=float, copy=True))
        return result

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class FaultyGlobalManager(GlobalSurrogateManager):
    def __init__(self, *, end_failures: Any = (), **options: Any) -> None:
        super().__init__(**options)
        self.end_failures = StickyList(end_failures)
        self.ends: list[tuple[int, int]] = []

    def on_generation_end(self, gen: int, archive: Any) -> None:
        super().on_generation_end(gen, archive)
        self.ends = [*self.ends, (gen, len(archive))]
        if self.end_failures:
            self.end_failures.pop(0)
            raise RuntimeError("on_generation_end failed")


class ConstantRegression(RegressionSurrogate):
    """Predict the same value matrix for every input row."""

    def __init__(self, value: Any) -> None:
        self.value = np.atleast_1d(np.asarray(value, dtype=float))

    def fit(self, train_x, train_y) -> None:
        del train_x, train_y

    def predict(self, test_x) -> SurrogatePrediction:
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(
            value=np.tile(self.value, (len(rows), 1)), x=rows
        )


class ScalingEncoder:
    def __init__(self, scale: Any) -> None:
        self.scale = np.asarray(scale, dtype=float)
        self.calls = 0
        self.inputs: list[np.ndarray] = StickyList()

    def encode(self, genomes: Any) -> np.ndarray:
        self.calls += 1
        values = np.asarray(getattr(genomes, "array", genomes), dtype=float)
        self.inputs.append(np.array(values, copy=True))
        return values * self.scale


class IndependentEvaluator:
    def submit(self, request, problem):
        raise NotImplementedError

    def collect(self, handle, *, wait: bool = True):
        raise NotImplementedError

    def acknowledge(self, handle, sequence: int) -> None:
        raise NotImplementedError


class TwoCandidatesAlgorithm(Algorithm):
    """Return two prepared candidates per generation and count the tells."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.tells = 0

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": np.asarray(self.rows, dtype=float)})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        self.tells += 1
        return population


class RecordingComparison(ComparisonSurrogate):
    default_transform: ClassVar = {"x": None}

    def __init__(self, events=None) -> None:
        self.events = events
        self.fit_calls = self.post_fit_calls = 0

    def fit(self, train_x, train_y) -> None:
        self.fit_calls += 1
        if self.events is not None:
            self.events.append(("fit", np.array(train_x), np.array(train_y)))

    def post_fit(self, train_x, train_y, ctx=None) -> None:
        self.post_fit_calls += 1
        if self.events is not None:
            self.events.append(("post_fit", np.array(train_x), np.array(train_y), ctx))

    def predict_proba(self, test_x):
        if self.events is not None:
            self.events.append(("predict_proba", np.array(test_x)))
        return SurrogatePrediction.objective(value=np.full((len(test_x), 1), 0.75))


def archive_table(x, f, cv, g):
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


def archive_from_rows(x, *, f=None, cv=None, g=None) -> Archive:
    x, f, cv, g, attrs = archive_table(x, f, cv, g)
    archive = Archive(attrs, init_capacity=len(x) + 4)
    for i in range(len(x)):
        archive.add(x=x[i], f=f[i], g=g[i], cv=float(cv[i]))
    return archive


ACQUISITION_CANDIDATES = np.array([[0.1, 0.2], [0.3, 0.4]])
ACQUISITION_PREDICTION = SurrogatePrediction(
    {
        "objective": PredictionChannel(np.array([[1.0], [2.0]])),
        "constraint": PredictionChannel(np.array([[0.5], [0.25]])),
    }
)


def acquisition_archive() -> Archive:
    attributes = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (2,)),
    ]
    archive = Archive(attributes, init_capacity=6)
    for row in range(3):
        archive.add(
            x=np.array([0.1 * row, -0.1 * row]),
            f=np.array([float(row), 1.0 - 0.5 * row]),
        )
    return archive


def first_score(scores: list[np.ndarray]) -> np.ndarray:
    return scores[0]


WRAPPER_CANDIDATES = np.array([[0.25, 0.5], [0.75, 1.0]])
WRAPPER_PARENTS = np.stack([WRAPPER_CANDIDATES, WRAPPER_CANDIDATES[::-1]], axis=0)
WRAPPER_BOUNDS = (np.full(2, -2.0), np.full(2, 2.0))
WRAPPER_TRAIN_X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
WRAPPER_TRAIN_Y = np.array([[1.0], [2.0], [3.0]])


class CompositeAcquisitionStrategy(ScriptedStrategy):
    """A strategy that holds one composite acquisition over two children."""

    def __init__(self) -> None:
        super().__init__()
        self.acquisition = CompositeAcquisition(
            {"objective": MeanPrediction(), "constraint": MeanPrediction()},
            first_score,
        )

    def _propose(self, population, limit):
        self.acquisition.evaluate(
            ACQUISITION_CANDIDATES,
            ACQUISITION_PREDICTION,
            acquisition_archive(),
        )
        return super()._propose(population, limit)


class PointwiseAcquisitionStrategy(ScriptedStrategy):
    """A strategy that holds one pointwise acquisition prepared by evaluate."""

    def __init__(self) -> None:
        super().__init__()
        self.acquisition = MeanPrediction()

    def _propose(self, population, limit):
        self.acquisition.evaluate(
            ACQUISITION_CANDIDATES,
            ACQUISITION_PREDICTION,
            acquisition_archive(),
        )
        return super()._propose(population, limit)


class WrappedComponentStrategy(ScriptedStrategy):
    """A strategy that calls wrapped operators and a wrapped surrogate."""

    def __init__(
        self,
        crossover_hook: Any,
        mutation_hook: Any,
        fit_hook: Any,
    ) -> None:
        super().__init__()
        self.crossover = PostCrossover(
            CrossoverBLXAlpha(prob=1.0, alpha=0.4), (crossover_hook,)
        )
        self.mutation = PostMutation(
            MutationUniform(prob=1.0, prob_var=1.0), (mutation_hook,)
        )
        self.model = PostFitSurrogate(RBFSurrogate(GaussianKernel()), (fit_hook,))

    def _propose(self, population, limit):
        self.crossover.crossover_batch(WRAPPER_PARENTS, WRAPPER_BOUNDS)
        self.mutation.mutate_batch(WRAPPER_CANDIDATES, WRAPPER_BOUNDS)
        self.model.fit(WRAPPER_TRAIN_X, WRAPPER_TRAIN_Y)
        return super()._propose(population, limit)
