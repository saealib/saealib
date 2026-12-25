"""Which direction comparators and acquisition functions follow."""

from __future__ import annotations

import inspect
from contextvars import copy_context
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from _support.surrogate_fixtures import acquisition_call_arguments, score_in_direction

import saealib.acquisition as acquisitions
import saealib.comparators as comparators
from saealib import (
    ArchiveObjectiveSet,
    DirectStrategy,
    GlobalSurrogateManager,
    LevelBasedSet,
    LHSInitializer,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    max_gen,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    BatchExpectedImprovement,
    CompositeAcquisition,
    CORSDistance,
    EHVIAcquisition,
    ExpectedImprovement,
    LowerConfidenceBound,
    MeanPrediction,
    ParEGOAcquisition,
    PointwiseAcquisition,
    SMSEGOAcquisition,
)
from saealib.comparators import (
    Comparator,
    EpsilonDominanceComparator,
    FeasibilityFirst,
    HypervolumeComparator,
    NSGA2Comparator,
    NSGA3Comparator,
    ParetoComparator,
    Penalty,
    RNSGA2Comparator,
    SingleObjectiveComparator,
    SPEA2Comparator,
    WeightedSumComparator,
    default_comparator,
)
from saealib.decomposition import DecompositionComparator, TchebycheffDecomposition
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.surrogate import (
    GaussianKernel,
    PredictionChannel,
    RBFSurrogate,
    SurrogatePrediction,
)

REFS = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
WEIGHTS = np.array([0.4, 0.6])

# name: (objectives, factory).  ``sign`` is -1 for the negated problem, where a
# reference point r of normalized objective values lies at 1 - r.
COMPARATORS: dict[str, tuple[int, Any]] = {
    "SingleObjectiveComparator": (1, lambda sign, **k: SingleObjectiveComparator(**k)),
    "WeightedSumComparator": (2, lambda sign, **k: WeightedSumComparator(WEIGHTS, **k)),
    "ParetoComparator": (2, lambda sign, **k: ParetoComparator(**k)),
    "NSGA2Comparator": (2, lambda sign, **k: NSGA2Comparator(**k)),
    "SPEA2Comparator": (2, lambda sign, **k: SPEA2Comparator(**k)),
    "HypervolumeComparator": (2, lambda sign, **k: HypervolumeComparator(**k)),
    "EpsilonDominanceComparator": (
        2,
        lambda sign, **k: EpsilonDominanceComparator(0.3, **k),
    ),
    "NSGA3Comparator": (2, lambda sign, **k: NSGA3Comparator(REFS, seed=0, **k)),
    "RNSGA2Comparator": (
        2,
        lambda sign, **k: RNSGA2Comparator(
            np.array([[0.2, 0.4]]) if sign > 0 else np.array([[0.8, 0.6]]), **k
        ),
    ),
    "DecompositionComparator": (
        2,
        lambda sign, **k: DecompositionComparator(
            TchebycheffDecomposition(), WEIGHTS, **k
        ),
    ),
}
ACQUISITIONS: dict[str, tuple[int, Any]] = {
    "MeanPrediction": (2, lambda **k: MeanPrediction(WEIGHTS, **k)),
    "CORSDistance": (2, lambda **k: CORSDistance(search_pattern=(0.0,), **k)),
    "ExpectedImprovement": (1, ExpectedImprovement),
    "LowerConfidenceBound": (1, LowerConfidenceBound),
    "BatchExpectedImprovement": (1, lambda **k: BatchExpectedImprovement(64, **k)),
    "ParEGOAcquisition": (2, ParEGOAcquisition),
    "SMSEGOAcquisition": (2, SMSEGOAcquisition),
    "EHVIAcquisition": (2, lambda **k: EHVIAcquisition(16, **k)),
}
each_comparator = pytest.mark.parametrize("name", COMPARATORS)
each_acquisition = pytest.mark.parametrize("name", ACQUISITIONS)


def _bundled(module: Any, base: type) -> set[str]:
    return {
        name
        for name, value in vars(module).items()
        if inspect.isclass(value)
        and issubclass(value, base)
        and not inspect.isabstract(value)
    }


def test_every_bundled_class_is_covered() -> None:
    assert _bundled(comparators, Comparator) <= set(COMPARATORS)
    without_direction = {"CompositeAcquisition"} | {
        name
        for name in _bundled(acquisitions, AcquisitionFunction)
        if not getattr(acquisitions, name).direction_sensitive
    }
    assert (
        _bundled(acquisitions, AcquisitionFunction)
        == set(ACQUISITIONS) | without_direction
    )


def _population(f: Any, cv: Any = None, extra: Any = ()) -> Population:
    f = np.asarray(f, dtype=float)
    population = Population(
        [
            PopulationAttribute("f", float, (f.shape[1],)),
            PopulationAttribute("cv", float, (), default=0.0),
            *extra,
        ],
        len(f),
    )
    population.extend({"f": f, "cv": np.zeros(len(f)) if cv is None else cv})
    return population


def _values(n_obj: int, n: int = 14) -> np.ndarray:
    return np.random.default_rng(4).uniform(0.0, 3.0, size=(n, n_obj))


def _archive(f: np.ndarray) -> Archive:
    archive = Archive(
        [
            PopulationAttribute("x", float, (1,)),
            PopulationAttribute("f", float, (f.shape[1],)),
            PopulationAttribute("g", float, (0,), default=0.0),
            PopulationAttribute("cv", float, (), default=0.0),
        ],
        init_capacity=len(f),
    )
    for index, row in enumerate(f):
        archive.add(x=np.array([float(index)]), f=row, g=np.zeros(0), cv=0.0)
    return archive


def _prediction(n_obj: int, sign: float = 1.0, n: int = 6) -> SurrogatePrediction:
    values = np.random.default_rng(8).uniform(0.0, 3.0, size=(n, n_obj))
    return SurrogatePrediction.objective(
        value=sign * values,
        std=np.full((n, n_obj), 0.4),
        x=np.linspace(20.0, 30.0, n)[:, None],
    )


def _problem(direction: Any) -> Problem:
    direction = np.asarray(direction, dtype=float)

    def func(x: Any) -> Any:
        distances = [float(np.sum((x - 0.5 * i) ** 2)) for i in range(len(direction))]
        return distances[0] if len(direction) == 1 else np.array(distances)

    return Problem(
        func,
        dim=2,
        n_obj=len(direction),
        direction=direction,
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


# ---------------------------------------------------------------------------
# Constructors and the attribute
# ---------------------------------------------------------------------------

ADVICE = r"does not take a direction.*Problem.*direction= to the method"


@each_comparator
def test_a_comparator_refuses_a_direction(name: str) -> None:
    n_obj, make = COMPARATORS[name]
    with pytest.raises(ValidationError, match=f"{name} {ADVICE}"):
        make(1.0, direction=-np.ones(n_obj))
    assert "direction" not in inspect.signature(type(make(1.0))).parameters
    assert make(1.0, direction=None).direction is None


@each_acquisition
def test_an_acquisition_refuses_a_direction(name: str) -> None:
    n_obj, make = ACQUISITIONS[name]
    with pytest.raises(ValidationError, match=f"{name} {ADVICE}"):
        make(direction=-np.ones(n_obj))
    assert "direction" not in inspect.signature(type(make())).parameters
    assert make(direction=None).direction is None


@pytest.mark.parametrize(
    "build",
    (
        lambda: SingleObjectiveComparator(-1.0),
        lambda: ParetoComparator(np.array([-1.0, 1.0])),
        lambda: NSGA3Comparator(REFS, np.array([-1.0, 1.0])),
        lambda: default_comparator(1, np.array([-1.0])),  # ty: ignore[too-many-positional-arguments]
        lambda: MeanPrediction(None, None, np.array([1.0])),
    ),
)
def test_a_positional_direction_is_refused_with_the_same_advice(build: Any) -> None:
    with pytest.raises(ValidationError, match=ADVICE):
        build()


@pytest.mark.parametrize(
    "component", (NSGA2Comparator(), MeanPrediction(), FeasibilityFirst())
)
def test_the_direction_cannot_be_assigned_or_deleted(component: Any) -> None:
    for change in (
        lambda: setattr(component, "direction", np.array([1.0])),
        lambda: delattr(component, "direction"),
    ):
        with pytest.raises(ConfigurationError, match="direction is read-only") as error:
            change()
        assert error.value.code == "reserved_attribute"
    assert component.direction is None


@pytest.mark.parametrize("base", (NSGA2Comparator, MeanPrediction, Penalty))
def test_a_subclass_cannot_define_a_direction(base: type) -> None:
    with pytest.raises(ConfigurationError, match="cannot define 'direction'"):
        type("Own", (base,), {"direction": np.array([1.0])})


# ---------------------------------------------------------------------------
# Calls outside a run
# ---------------------------------------------------------------------------


def _ranked(comparator: Comparator, f: np.ndarray, **direction: Any) -> list[Any]:
    cv = np.zeros(len(f))
    cv[3] = 1.0
    population = _population(f, cv)
    return [
        comparator.sort_population(population, **direction).tolist(),
        comparator.rank_population(population, **direction).tolist(),
        [
            comparator.compare_population(population, i, j, **direction)
            for i in range(len(f))
            for j in range(len(f))
        ],
    ]


@each_comparator
def test_maximizing_equals_minimizing_the_negated_values(name: str) -> None:
    n_obj, make = COMPARATORS[name]
    f = _values(n_obj)
    maximized = _ranked(make(1.0), f, direction=[+1] * n_obj)
    assert maximized == _ranked(make(-1.0), -f)
    assert maximized != _ranked(make(1.0), f)


@each_comparator
def test_a_comparator_minimizes_without_a_direction(name: str) -> None:
    n_obj, make = COMPARATORS[name]
    f = _values(n_obj)
    assert _ranked(make(1.0), f) == _ranked(make(1.0), f, direction=[-1] * n_obj)


@each_acquisition
def test_maximizing_scores_equal_minimizing_the_negated_values(name: str) -> None:
    n_obj, make = ACQUISITIONS[name]
    f = _values(n_obj)
    maximized = score_in_direction(
        make(), _prediction(n_obj), [+1] * n_obj, _archive(f)
    )
    negated = score_in_direction(make(), _prediction(n_obj, -1.0), None, _archive(-f))
    plain = score_in_direction(make(), _prediction(n_obj), None, _archive(f))
    np.testing.assert_array_equal(maximized, negated)
    assert not np.array_equal(maximized, plain)


@each_acquisition
def test_an_acquisition_minimizes_without_a_direction(name: str) -> None:
    n_obj, make = ACQUISITIONS[name]
    archive = _archive(_values(n_obj))
    np.testing.assert_array_equal(
        score_in_direction(make(), _prediction(n_obj), None, archive),
        score_in_direction(make(), _prediction(n_obj), [-1] * n_obj, archive),
    )


@pytest.mark.parametrize("value", ([0.0], [2.0], [np.nan], [[1.0]], "max", [1.0, 1.0]))
def test_a_passed_direction_is_checked(value: Any) -> None:
    population = _population([[1.0], [2.0]])
    comparator = SingleObjectiveComparator()
    acquisition = MeanPrediction()
    archive = _archive(np.array([[1.0], [2.0]]))
    arguments = {**acquisition_call_arguments(), "direction": value}
    for call in (
        lambda: comparator.sort_population(population, direction=value),
        lambda: comparator.rank_population(population, direction=value),
        lambda: comparator.compare_population(population, 0, 1, direction=value),
        lambda: acquisition.prepare(archive, **arguments),
        lambda: acquisition.evaluate(
            np.zeros((6, 1)), _prediction(1), archive, **arguments
        ),
    ):
        with pytest.raises(ValidationError, match="direction"):
            call()


def test_a_passed_direction_counts_for_one_call_even_when_it_fails() -> None:
    class Failing(NSGA2Comparator):
        def order(self, group):
            seen.append(self.direction.tolist())
            raise RuntimeError("no order")

    seen: list[Any] = []
    comparator = Failing()
    with pytest.raises(RuntimeError, match="no order"):
        comparator.sort_population(_population(_values(2)), direction=[1, -1])
    assert seen == [[1.0, -1.0]]
    assert comparator.direction is None


def test_a_repeated_call_in_another_direction_ranks_again() -> None:
    population = _population([[1.0], [2.0], [3.0]])
    comparator = SingleObjectiveComparator()
    orders = [
        comparator.sort_population(population, direction=direction).tolist()
        for direction in ([1], [-1], None, [1])
    ]
    assert orders == [[2, 1, 0], [0, 1, 2], [0, 1, 2], [2, 1, 0]]


def test_authors_do_not_have_to_declare_the_parameter() -> None:
    class Wrapped(SingleObjectiveComparator):
        def sort_population(self, population):  # ty: ignore[incompatible-method-override]
            seen.append(self.direction.tolist())
            return super().sort_population(population)

        def order(self, group):
            seen.append(self.direction.tolist())
            return super().order(group)

    class Own(AcquisitionFunction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            seen.append(self.direction.tolist())
            return AcquisitionResult(scores=prediction.value @ self.direction)

    class OwnPoint(PointwiseAcquisition):
        reads = ("objective", "score")
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            seen.append(self.direction.tolist())

        def score(self, prediction, reference=None, rng=None):
            seen.append(self.direction.tolist())
            return prediction.value @ self.direction

    seen: list[Any] = []
    f = np.array([[1.0], [2.0], [3.0]])
    order = Wrapped().sort_population(_population(f), direction=[1])
    assert order.tolist() == [2, 1, 0]
    for acquisition in (Own(), OwnPoint()):
        prediction = _prediction(1)
        scores = score_in_direction(acquisition, prediction, [1], _archive(f))
        np.testing.assert_array_equal(scores, prediction.value[:, 0])
    assert seen == [[1.0]] * 5


def test_a_composite_hands_the_direction_to_its_parts() -> None:
    class Part(MeanPrediction):
        def compute_reference(self, archive, rng=None):
            seen.append(self.direction.tolist())

    seen: list[Any] = []
    values = _prediction(2)
    prediction = SurrogatePrediction(
        channels={name: PredictionChannel(values.value) for name in ("objective", "b")}
    )
    inner = CompositeAcquisition({"objective": Part()}, sum)
    composite = CompositeAcquisition({"objective": Part(), "b": inner}, sum)
    scores = score_in_direction(composite, prediction, [1, -1], _archive(_values(2)))
    np.testing.assert_allclose(scores, 2.0 * (values.value @ [1.0, -1.0]))
    assert seen == [[1.0, -1.0]] * 2


def test_a_passed_direction_is_obeyed_for_labels() -> None:
    channel = PredictionChannel(np.array([[0.0], [1.0]]))
    channel.kind = "score"
    prediction = SurrogatePrediction(channels={"objective": channel})
    for direction, expected in ((None, [0.0, 1.0]), ([-1], [0.0, -1.0])):
        scores = score_in_direction(MeanPrediction(), prediction, direction)
        np.testing.assert_array_equal(scores, expected)


def _delegating(*names: str) -> type[CompositeAcquisition]:
    """Return a composite whose overrides do not declare ``direction``."""

    class Delegating(CompositeAcquisition):
        if "prepare" in names:

            def prepare(self, archive, rng=None, *, progress):  # ty: ignore[incompatible-method-override]
                return super().prepare(archive, rng, progress=progress)

        if "evaluate" in names:
            reads = ("objective", "score")
            requires_uncertainty = False

            def evaluate(  # ty: ignore[incompatible-method-override]
                self,
                candidates_x,
                prediction,
                archive,
                rng=None,
                *,
                prepared=None,
                progress,
            ):
                return super().evaluate(
                    candidates_x, prediction, archive, rng, progress=progress
                )

    return Delegating


@pytest.mark.parametrize(
    "names", (("prepare",), ("evaluate",), ("prepare", "evaluate")), ids="+".join
)
def test_a_composite_override_without_direction_still_hands_it_on(names: Any) -> None:
    class Part(MeanPrediction):
        def compute_reference(self, archive, rng=None):
            seen.append(self.direction)

    seen: list[Any] = []
    composite = _delegating(*names)
    archive, prediction = _archive(_values(2)), _prediction(2)
    outer = composite({"objective": composite({"objective": Part()}, sum)}, sum)
    scores = score_in_direction(outer, prediction, [1, -1], archive)
    np.testing.assert_allclose(scores, prediction.value @ [1.0, -1.0])
    outer.prepare(archive, direction=[1, -1], **acquisition_call_arguments())
    assert len(seen) >= 2
    np.testing.assert_array_equal(seen, [[1.0, -1.0]] * len(seen))
    channel = PredictionChannel(np.array([[0.0], [1.0]]))
    channel.kind = "score"
    labels = SurrogatePrediction(channels={"objective": channel})
    for direction, expected in ((None, [0.0, 1.0]), ([-1], [0.0, -1.0])):
        scores = score_in_direction(outer, labels, direction, _archive(_values(1)))
        np.testing.assert_array_equal(scores, expected)


def test_a_decomposition_override_without_direction_reaches_its_rule() -> None:
    class Rule(FeasibilityFirst):
        def apply(self, population):
            seen.append(self.direction.tolist())
            return super().apply(population)

    class Delegating(DecompositionComparator):
        def sort_population(self, population):  # ty: ignore[incompatible-method-override]
            return super().sort_population(population)

    seen: list[Any] = []
    comparator = Delegating(TchebycheffDecomposition(), WEIGHTS, constraint_rule=Rule())
    f = _values(2)
    order = comparator.sort_population(_population(f), direction=[1, 1])
    plain = DecompositionComparator(TchebycheffDecomposition(), WEIGHTS)
    assert order.tolist() == plain.sort_population(_population(-f)).tolist()
    assert seen == [[1.0, 1.0]]


def test_a_passed_direction_ends_with_its_call_in_copied_contexts() -> None:
    class Copying(SingleObjectiveComparator):
        def order(self, group):
            contexts.append(copy_context())
            during.append(contexts[-1].run(lambda: self.direction))
            return super().order(group)

    contexts: list[Any] = []
    during: list[Any] = []
    comparator = Copying()
    population = _population([[1.0], [2.0]])
    assert comparator.sort_population(population, direction=[1]).tolist() == [1, 0]
    np.testing.assert_array_equal(during, [[1.0]])
    assert contexts[0].run(lambda: comparator.direction) is None
    late = contexts[0].run(comparator.sort_population, population)
    assert late.tolist() == [0, 1]


def test_prepare_checks_the_length_inside_an_unrelated_call() -> None:
    class Preparing(SingleObjectiveComparator):
        def order(self, group):
            MeanPrediction().prepare(
                _archive(_values(2)),
                direction=given or self.direction,
                **acquisition_call_arguments(),
            )
            return super().order(group)

    for given in ([1], None):
        with pytest.raises(ValidationError, match="1 entries, but there are 2 columns"):
            Preparing().sort_population(_population([[1.0], [2.0]]), direction=[-1])


def test_a_part_may_be_used_twice_in_a_call_that_is_passed_a_direction() -> None:
    class Holder(AcquisitionFunction):
        """Hand the received direction on, as an own acquisition does."""

        reads = ("objective", "score")
        requires_uncertainty = False

        def prepare(self, archive, rng=None, *, progress, direction=None):
            return part.prepare(archive, rng, progress=progress, direction=direction)

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
            direction=None,
        ):
            self.prepare(archive, rng, progress=progress, direction=direction)
            return part.evaluate(
                candidates_x,
                prediction,
                archive,
                rng,
                prepared=prepared,
                progress=progress,
                direction=direction,
            )

    part = MeanPrediction()
    first, second = (CompositeAcquisition({"objective": part}, sum) for _ in "ab")
    shared = [
        CompositeAcquisition({"objective": part, "b": part}, sum),
        CompositeAcquisition({"objective": first, "b": second}, sum),
    ]
    channel = PredictionChannel(np.array([[1.0], [2.0]]))
    labels = PredictionChannel(np.array([[1.0], [2.0]]))
    labels.kind = "score"
    # The archive has more objectives than the prediction has columns.
    archive = _archive(_values(2))
    for held, sign in ((channel, 1.0), (labels, -1.0)):
        prediction = SurrogatePrediction(channels={"objective": held, "b": held})
        for factor, acquisition in [
            (2.0, shared[0]),
            (2.0, shared[1]),
            (1.0, Holder()),
        ]:
            scores = acquisition.evaluate(
                np.zeros((2, 1)),
                prediction,
                archive,
                direction=[sign],
                **acquisition_call_arguments(),
            ).scores
            np.testing.assert_array_equal(scores, sign * factor * np.array([1.0, 2.0]))
    for acquisition in (*shared, Holder()):
        with pytest.raises(ValidationError, match="1 entries, but there are 2 columns"):
            acquisition.prepare(archive, direction=[1], **acquisition_call_arguments())


def _fitness_columns() -> list[PopulationAttribute]:
    problem = _problem([-1.0, -1.0])
    return SPEA2Comparator().get_required_attrs(problem)


def _store(population: Any, fitness: Any, direction: Any) -> None:
    population.update_array("spea2_fitness", fitness)
    recorded = np.broadcast_to(np.asarray(direction, float), (len(population), 2))
    population.update_array("spea2_direction", recorded)


@pytest.mark.parametrize("passed", ([1, 1], [-1, -1], None))
@pytest.mark.parametrize("stored_in", ([1, 1], [-1, -1], [np.nan, np.nan], "mixed"))
def test_spea2_reads_stored_fitness_only_in_the_direction_it_was_computed_in(
    stored_in: Any, passed: Any
) -> None:
    f = _values(2)
    counting = passed or [-1, -1]
    if stored_in == "mixed":
        stored_in = np.where(np.arange(len(f))[:, None] < 3, -1.0, 1.0) * [1, 1]
    stored = _population(f, extra=_fitness_columns())
    # Stored values that contradict the objectives show whether they are read.
    fitness = np.linspace(5.0, 6.0, len(f))
    _store(stored, fitness, stored_in)
    order = SPEA2Comparator().sort_population(stored, direction=passed)
    fresh = SPEA2Comparator().sort_population(_population(f), direction=passed)
    if np.array_equal(stored_in, counting):
        assert order.tolist() == list(range(len(f)))
    else:
        assert order.tolist() == fresh.tolist()


@pytest.mark.parametrize("stored_in", ([1, 1], [-1, -1]))
def test_ranking_in_a_passed_direction_keeps_fitness_of_another(stored_in: Any) -> None:
    f = _values(2)
    for passed in ([1, 1], [-1, -1], None):
        stored = _population(f, extra=_fitness_columns())
        _store(stored, np.linspace(5.0, 6.0, len(f)), stored_in)
        SPEA2Comparator().rank_population(stored, direction=passed)
        kept = passed is not None and passed != stored_in
        expected = stored_in if kept else passed or [-1, -1]
        assert (stored.get_array("spea2_fitness")[0] == 5.0) == kept
        assert np.all(stored.get_array("spea2_direction") == expected)


@pytest.mark.parametrize("method", ("sort_population", "rank_population"))
@pytest.mark.parametrize("other", (-1.0, np.nan), ids=("reversed", "unrecorded"))
def test_spea2_computes_every_tier_when_one_row_has_other_fitness(
    method: str, other: float
) -> None:
    f = _values(2, 6)
    cv = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    stored = _population(f, cv, extra=_fitness_columns())
    fitness = np.linspace(5.0, 6.0, len(f))
    recorded = np.where(cv[:, None] > 0, other, [1.0, 1.0])
    _store(stored, fitness, recorded)
    order = getattr(SPEA2Comparator(), method)(stored, direction=[1, 1])
    fresh = SPEA2Comparator().sort_population(_population(f, cv), direction=[1, 1])
    assert fresh.tolist() != list(range(len(f)))
    assert order.tolist() == fresh.tolist()
    if method == "sort_population" or other == -1.0:
        np.testing.assert_array_equal(stored.get_array("spea2_fitness"), fitness)
        np.testing.assert_array_equal(stored.get_array("spea2_direction"), recorded)


def test_the_population_of_a_run_is_ranked_in_the_direction_that_counts() -> None:
    def run(sign: float) -> tuple[Any, Any]:
        with Optimizer(
            _problem([sign, sign]),
            strategy=DirectStrategy(),
            comparator=SPEA2Comparator(),
            initializer=LHSInitializer(12, 8),
            termination=max_gen(2),
        ).create_runtime(seed=1) as runtime:
            runtime.run()
            optimizer = runtime.optimizer
            return optimizer.comparator, optimizer.observation.population

    runs = {sign: run(sign) for sign in (1.0, -1.0)}
    for sign, (_, population) in runs.items():
        assert np.all(population.get_array("spea2_direction") == sign)
        fresh = _population(population.get_array("f"))
        other = [-sign, -sign]
        expected = SPEA2Comparator().sort_population(fresh, direction=other).tolist()
        # A comparator of the opposite run follows its own problem by itself.
        assert runs[-sign][0].sort_population(population).tolist() == expected
        for comparator in (SPEA2Comparator(), runs[sign][0], runs[-sign][0]):
            order = comparator.sort_population(population, direction=other)
            assert order.tolist() == expected


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def test_the_weighted_sum_multiplies_direction_weight_and_value() -> None:
    f = _values(2)
    population = _population(f)
    for weights in (None, [2.0, 1.0], [0.0, 3.0]):
        for direction in (None, [1, 1], [-1, 1]):
            factors = np.asarray(direction or [-1, -1]) * (weights or [1.0, 1.0])
            order = WeightedSumComparator(weights).sort_population(
                population, direction=direction
            )
            assert order.tolist() == np.argsort(-(f @ factors)).tolist()


@pytest.mark.parametrize("weights", ([-1.0, 1.0], [0.0, 0.0], [np.nan, 1.0], [np.inf]))
def test_comparator_weights_follow_the_rules_of_the_acquisitions(weights: Any) -> None:
    for build in (
        MeanPrediction,
        WeightedSumComparator,
        lambda w: DecompositionComparator(TchebycheffDecomposition(), w),
    ):
        with pytest.raises(ValidationError, match="weights must hold one finite"):
            build(weights)


@pytest.mark.parametrize(
    "build",
    (
        WeightedSumComparator,
        lambda weights: DecompositionComparator(TchebycheffDecomposition(), weights),
    ),
)
def test_comparator_weights_are_copied_and_checked_again(build: Any) -> None:
    given = np.array([1.0, 1.0])
    comparator = build(given)
    given[0] = -1.0
    assert comparator.weights.tolist() == [1.0, 1.0]
    population = _population(_values(2))
    comparator.sort_population(population)
    comparator.weights[0] = -1.0
    with pytest.raises(ValidationError, match="weights must hold one finite"):
        comparator.sort_population(population)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sign", (-1.0, 1.0), ids=("min", "max"))
def test_a_run_follows_its_problem_and_passes_nothing(checked_runtime, sign) -> None:
    class Watching(NSGA2Comparator):
        def sort_population(self, population, *, direction=None):
            passed.append(direction)
            read.append(self.direction.tolist())
            return super().sort_population(population, direction=direction)

    class Acquiring(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
            direction=None,
        ):
            passed.append(direction)
            read.append(self.direction.tolist())
            return super().evaluate(
                candidates_x,
                prediction,
                archive,
                rng,
                prepared=prepared,
                progress=progress,
                direction=direction,
            )

    passed: list[Any] = []
    read: list[Any] = []
    comparator = Watching()
    strategy = PreSelectionStrategy(
        8,
        3,
        surrogate_manager=GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
        ),
        acquisition=Acquiring(),
    )
    direction = [sign, -sign]
    with checked_runtime(
        Optimizer(
            _problem(direction),
            strategy=strategy,
            comparator=comparator,
            initializer=LHSInitializer(8, 6),
            termination=max_gen(2),
        ),
        seed=0,
    ) as runtime:
        runtime.run()
        placed = runtime.optimizer.comparator
        assert placed.constraint_rule.direction.tolist() == direction
    assert passed
    assert all(value is None for value in passed)
    assert all(value == direction for value in read)
    # The copy keeps the direction of its problem; the user's object has none.
    assert placed.direction.tolist() == direction
    assert placed.constraint_rule.direction.tolist() == direction
    assert comparator.direction is None


def test_a_direction_passed_in_a_run_is_obeyed_for_objectives_and_labels() -> None:
    class Asking(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            progress,
        ):
            for given in (None, np.array([1.0]), np.array([-1.0])):
                result = super().evaluate(
                    candidates_x,
                    prediction,
                    archive,
                    rng,
                    prepared=prepared,
                    progress=progress,
                    direction=given,
                )
                found.append(result.scores / prediction.value[:, 0])
            return result

    for training_set, unpassed in (
        (ArchiveObjectiveSet(), -1.0),
        (LevelBasedSet(source="archive", n_levels=3), 1.0),
    ):
        found: list[Any] = []
        optimizer = Optimizer(
            _problem([-1.0]),
            strategy=PreSelectionStrategy(
                6,
                2,
                surrogate_manager=GlobalSurrogateManager(
                    RBFSurrogate(GaussianKernel()), training_set
                ),
                acquisition=Asking(),
            ),
            initializer=LHSInitializer(8, 6),
            termination=max_gen(1),
        )
        with optimizer.create_runtime(seed=0) as runtime:
            runtime.run()
            comparator = runtime.optimizer.comparator
            population = _population([[1.0], [2.0]])
            orders = [
                comparator.sort_population(population, direction=given).tolist()
                for given in (None, [1])
            ]
        assert orders == [[0, 1], [1, 0]]
        for scores, sign in zip(found[:3], (unpassed, 1.0, -1.0), strict=True):
            np.testing.assert_allclose(scores, sign)


@pytest.mark.parametrize("sign", (-1.0, 1.0), ids=("min", "max"))
@each_comparator
def test_a_result_ranks_in_the_direction_of_its_problem(name: str, sign: float) -> None:
    n_obj, make = COMPARATORS[name]
    direction = np.full(n_obj, sign)
    with Optimizer(
        _problem(direction),
        strategy=DirectStrategy(),
        initializer=LHSInitializer(12, 8),
        termination=max_gen(2),
    ).create_runtime(seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    f = result.archive.get_array("f")
    criterion = make(1.0)
    first = make(1.0).sort_population(_population(f), direction=direction)[0]
    np.testing.assert_array_equal(result.best(criterion)[1], f[first])
    front = result.front(ParetoComparator())[1]
    dominated = np.array(
        [(np.all(f * sign >= g * sign, axis=1)).sum() > 1 for g in f], dtype=bool
    )
    assert {tuple(row) for row in front} == {tuple(row) for row in f[~dominated]}
    assert criterion.direction is None


def test_the_direction_of_a_result_overrides_a_criterion_of_another_run() -> None:
    results = {}
    for sign in (-1.0, 1.0):
        with Optimizer(
            _problem([sign]), strategy=DirectStrategy(), termination=max_gen(1)
        ).create_runtime(seed=1) as runtime:
            runtime.run()
            results[sign] = runtime.result(), runtime.optimizer.comparator
    result, _ = results[-1.0]
    _, maximizing = results[1.0]
    assert maximizing.direction.tolist() == [1.0]
    assert result.best(maximizing)[1][0] == result.archive.get_array("f").min()


def test_a_rule_without_a_comparator_reads_the_direction_of_the_problem() -> None:
    population = _population([[2.0]], np.array([1.0]))
    for sign, expected in ((-1.0, 3.0), (1.0, 1.0)):
        with Optimizer(
            _problem([sign]),
            strategy=DirectStrategy(),
            comparator=SingleObjectiveComparator(constraint_rule=Penalty(1.0)),
            termination=max_gen(1),
        ).create_runtime(seed=0) as runtime:
            rule = runtime.optimizer.comparator.constraint_rule
            assert rule.direction.tolist() == [sign]
            assert rule.apply(population)[1].tolist() == [[expected]]


def test_a_rule_reads_the_direction_of_the_call() -> None:
    class Recording(FeasibilityFirst):
        def apply(self, population):
            seen.append(self.direction.tolist())
            return super().apply(population)

    seen: list[Any] = []
    comparator = NSGA2Comparator(constraint_rule=Recording())
    population = _population(_values(2))
    comparator.sort_population(population, direction=[1, -1])
    with Optimizer(
        _problem([-1.0, -1.0]),
        strategy=DirectStrategy(),
        comparator=comparator,
        termination=max_gen(1),
    ).create_runtime(seed=0) as runtime:
        placed = runtime.optimizer.comparator
        placed.sort_population(population, direction=[1, 1])
        placed.sort_population(population)
    assert seen == [[1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]]


def test_a_result_reads_the_fitness_its_run_stored() -> None:
    with Optimizer(
        _problem([1.0, 1.0]),
        strategy=DirectStrategy(),
        comparator=SPEA2Comparator(),
        initializer=LHSInitializer(12, 8),
        termination=max_gen(1),
    ).create_runtime(seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    archive = result.archive.extract(np.arange(len(result.archive)))
    state = SimpleNamespace(archive=archive, problem=result.problem)
    result = replace(result, ctx=cast(Any, state))
    computed = result.best(SPEA2Comparator())[1]
    # Stored values that prefer another row show that they are read.
    fitness = np.ones(len(archive))
    chosen = int(np.flatnonzero((archive.get_array("f") != computed).any(axis=1))[0])
    fitness[chosen] = 0.0
    _store(archive, fitness, [1.0, 1.0])
    best = result.best(SPEA2Comparator())[1]
    np.testing.assert_array_equal(best, archive.get_array("f")[chosen])
