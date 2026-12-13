"""The acquisition stage hands the decision's counters to the role call.

The stage builds one progress value per scoring decision from the run state and
declares the reads it needs to build it, so a stage that runs behind the
graph-native state view still sees the step number.
"""

from __future__ import annotations

import numpy as np

from saealib.acquisition.base import AcquisitionFunction, AcquisitionResult
from saealib.comparators import SingleObjectiveComparator
from saealib.context import OptimizationState
from saealib.core.state import EVALUATIONS_COUNT, RUNTIME_STEP
from saealib.core.state.context import RuntimeContext
from saealib.execution.driving import Progress
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.stages import AcquisitionStage, stage_component
from saealib.surrogate.prediction import SurrogatePrediction

DIM = 2
ATTRS = [
    PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
    PopulationAttribute(name="f", dtype=np.float64, shape=(1,)),
    PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
    PopulationAttribute(name="cv", dtype=np.float64, shape=()),
]


class _IdentityFeatureEncoder:
    def encode(self, genomes):
        return np.asarray(genomes.array)


class _Recording(AcquisitionFunction):
    """Record the progress of the prepare and evaluate calls of one stage run."""

    direction_sensitive = False

    def __init__(self) -> None:
        self.prepares: list[Progress] = []
        self.evaluations: list[Progress] = []

    def prepare(self, archive, rng=None, *, progress):
        self.prepares.append(progress)
        return "prepared"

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
        self.evaluations.append(progress)
        return AcquisitionResult(scores=np.ones(len(candidates_x), dtype=np.float64))


def _state(*, step: int, fe: int, gen: int, decision_count: int) -> OptimizationState:
    problem = Problem(
        func=lambda x: np.array([np.sum(x**2)]),
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
        comparator=SingleObjectiveComparator(),
    )
    problem.space.services.register("FeatureEncoder", _IdentityFeatureEncoder())
    xs = np.linspace(-2.0, 2.0, 4 * DIM, dtype=np.float64).reshape(4, DIM)
    fs = np.sum(xs**2, axis=1)[:, None]
    rows = {
        "x": xs,
        "f": fs,
        "g": np.zeros((4, 0)),
        "cv": np.zeros(4),
    }
    population = Population(ATTRS, init_capacity=8)
    population.extend(rows)
    archive = Archive(ATTRS, init_capacity=8)
    archive.extend(rows)
    return OptimizationState(
        problem=problem,
        population=population,
        archive=archive,
        pareto_archive=ParetoArchive(
            ATTRS, init_capacity=8, direction=np.array([-1.0])
        ),
        rng=np.random.default_rng(1),
        offspring=population.extract(np.array([0, 1])),
        predictions=SurrogatePrediction.objective(
            value=np.ones((2, 1)), std=np.full((2, 1), 0.5)
        ),
        step=step,
        fe=fe,
        gen=gen,
        decision_count=decision_count,
    )


def test_the_acquisition_stage_passes_the_four_counters_behind_the_state_view() -> None:
    acquisition = _Recording()
    stage = AcquisitionStage(acquisition)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    adapter = stage_component(stage)
    state = _state(step=7, fe=23, gen=3, decision_count=4)
    view = state._store.view(
        adapter.contract().state.reads, context=RuntimeContext(state)
    )

    adapter.execute(view)

    expected = Progress(step=7, fe=23, decision_count=4, gen=3)
    assert acquisition.prepares == [expected]
    assert acquisition.evaluations == [expected]


def test_the_acquisition_stage_declares_the_reads_it_builds_the_counters_from() -> None:
    stage = AcquisitionStage(_Recording())  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    reads = stage.contract().state.reads
    assert RUNTIME_STEP in reads
    assert EVALUATIONS_COUNT in reads


def test_an_empty_offspring_still_skips_the_role_calls() -> None:
    acquisition = _Recording()
    stage = AcquisitionStage(acquisition)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    state = _state(step=7, fe=23, gen=3, decision_count=4)
    state = state.replace(
        offspring=state.offspring.extract(np.array([], dtype=np.intp))
    )

    result = stage.execute(state)

    assert acquisition.prepares == []
    assert acquisition.evaluations == []
    assert result.scores is not None
    assert result.scores.shape == (0,)
