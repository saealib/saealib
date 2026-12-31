"""The role the acquisition base carries, and what a call may read.


An acquisition takes the reference it borrows from the archive, the run's
generator and the counters of the decision as arguments.  A call that is given
no generator draws from the generator a run bound to the component, so an
unbound acquisition called without one raises ``component_unbound`` instead of
drawing from a generator created at definition time.
"""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest
from _support.component_doubles import SingleObjectiveProblemStub
from _support.component_fakes import first_score as _first_score

from saealib import standalone
from saealib.acquisition.archive_based import (
    InverseDensityAcquisition,
    MaximinDistanceAcquisition,
    NoveltyAcquisition,
)
from saealib.acquisition.base import (
    AcquisitionFunction,
    CompositeAcquisition,
    PointwiseAcquisition,
)
from saealib.acquisition.batch import BatchExpectedImprovement
from saealib.acquisition.ehvi import EHVIAcquisition
from saealib.acquisition.ei import ExpectedImprovement
from saealib.acquisition.lcb import LowerConfidenceBound
from saealib.acquisition.mean import CORSDistance, MeanPrediction
from saealib.acquisition.parego import ParEGOAcquisition
from saealib.acquisition.pof import ProbabilityOfFeasibility, ProductOfFeasibility
from saealib.acquisition.smsego import SMSEGOAcquisition
from saealib.acquisition.uncertainty import MaxUncertainty
from saealib.acquisition.winrate import WinRateAcquisition
from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.component.position import Position
from saealib.component.roles import ParameterKind, role_method, roles_of
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, PopulationAttribute
from saealib.registry import build, to_spec
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction

CANDIDATES = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])


def _archive(n_obj: int = 1) -> Archive:
    attributes = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (n_obj,)),
    ]
    archive = Archive(attributes, init_capacity=8)
    for row in range(3):
        archive.add(
            x=np.array([0.05 * row, -0.05 * row]),
            f=np.array([float(row)] * n_obj),
        )
    return archive


def _prediction(n_obj: int = 1, std: bool = False) -> SurrogatePrediction:
    value = np.linspace(0.5, 1.5, len(CANDIDATES) * n_obj).reshape(
        len(CANDIDATES), n_obj
    )
    return SurrogatePrediction.objective(
        value=value,
        std=np.full_like(value, 0.25) if std else None,
        x=CANDIDATES,
    )


def _state(generator: np.random.Generator) -> dict:
    """Return the generator state, so an assertion cannot compare objects."""
    return dict(copy.deepcopy(generator.bit_generator.state))


def _concrete_acquisitions() -> list:
    return [
        NoveltyAcquisition(k=2),
        InverseDensityAcquisition(),
        MaximinDistanceAcquisition(),
        MeanPrediction(),
        MaxUncertainty(),
        ExpectedImprovement(),
        LowerConfidenceBound(kappa=1.5),
        CORSDistance(delta=1.0),
        ProbabilityOfFeasibility(),
        ProductOfFeasibility(),
        SMSEGOAcquisition(),
        WinRateAcquisition(),
        BatchExpectedImprovement(n_draws=8),
        EHVIAcquisition(n_samples=8),
        ParEGOAcquisition(alpha=0.1),
        CompositeAcquisition({"objective": MeanPrediction()}, _first_score),
    ]


def test_the_acquisition_base_carries_its_role() -> None:
    carried = roles_of(AcquisitionFunction)
    assert [role.name for role in carried] == ["acquisition"]
    assert [method.name for method in carried[0].methods] == ["prepare", "evaluate"]
    assert roles_of(PointwiseAcquisition)[0].name == "acquisition"
    assert roles_of(CompositeAcquisition)[0].name == "acquisition"
    assert roles_of(EHVIAcquisition)[0].name == "acquisition"


def test_the_role_parameters_are_the_borrowed_values() -> None:
    prepare = role_method(AcquisitionFunction, "prepare")
    evaluate = role_method(AcquisitionFunction, "evaluate")
    assert prepare is not None and evaluate is not None
    assert prepare.parameter_names == ("archive", "rng", "direction")
    assert evaluate.parameter_names == (
        "candidates_x",
        "prediction",
        "archive",
        "rng",
        "prepared",
        "direction",
    )
    parameters = {parameter.name: parameter for parameter in prepare.parameters}
    assert parameters["rng"].kind is ParameterKind.POSITIONAL_OR_KEYWORD
    assert parameters["rng"].default is None
    parameters = {parameter.name: parameter for parameter in evaluate.parameters}
    assert parameters["prepared"].kind is ParameterKind.KEYWORD_ONLY
    assert parameters["prepared"].has_default


def test_omitting_prepared_prepares_and_an_explicit_none_does_not() -> None:
    class Counting(PointwiseAcquisition):
        accepts = ()
        requires_uncertainty = False

        def __init__(self) -> None:
            self.prepares = 0

        def compute_reference(self, archive, rng=None):
            self.prepares += 1
            return np.zeros(len(CANDIDATES), dtype=np.float64)

        def score(self, prediction, reference, rng=None):
            return np.zeros(len(CANDIDATES), dtype=np.float64)

    acquisition = Counting()
    archive = _archive()
    prediction = _prediction()
    omitted = acquisition.evaluate(
        CANDIDATES,
        prediction,
        archive,
        rng=np.random.default_rng(0),
    )
    assert acquisition.prepares == 1
    explicit = acquisition.evaluate(
        CANDIDATES,
        prediction,
        archive,
        rng=np.random.default_rng(0),
        prepared=None,
    )
    assert acquisition.prepares == 1
    np.testing.assert_array_equal(omitted.scores, explicit.scores)


@pytest.mark.parametrize(
    ("factory", "draw"),
    [
        pytest.param(
            lambda rng: ParEGOAcquisition(alpha=0.1, rng=rng),
            lambda acquisition, archive, prediction, rng: np.asarray(
                acquisition.compute_reference(archive, rng=rng)[1]
            ),
            id="parego",
        ),
        pytest.param(
            lambda rng: EHVIAcquisition(n_samples=16, rng=rng),
            lambda acquisition, archive, prediction, rng: acquisition.score(
                prediction,
                acquisition.compute_reference(archive),
                rng=rng,
            ),
            id="ehvi",
        ),
    ],
)
def test_constructor_rng_is_used_standalone_until_an_explicit_rng_is_passed(
    factory: Any, draw: Any
) -> None:
    archive = _archive(n_obj=2)
    prediction = _prediction(n_obj=2, std=True)
    first = factory(np.random.default_rng(1))
    second = factory(np.random.default_rng(999))
    first_output = draw(first, archive, prediction, None)
    second_output = draw(second, archive, prediction, None)
    assert not np.array_equal(first_output, second_output)

    constructor_rng = np.random.default_rng(1)
    instance = factory(constructor_rng)
    held = _state(constructor_rng)
    explicit = np.random.default_rng(999)
    explicit_output = draw(instance, archive, prediction, explicit)
    np.testing.assert_array_equal(explicit_output, second_output)
    assert _state(constructor_rng) == held
    assert _state(explicit) == _state(second._rng)


def test_an_unbound_pointwise_acquisition_draws_from_the_given_generator() -> None:
    archive = _archive(n_obj=2)
    prediction = _prediction(n_obj=2, std=True)
    unbound = EHVIAcquisition(n_samples=16)
    explicit = np.random.default_rng(5)
    reference = np.random.default_rng(5)
    expected = EHVIAcquisition(n_samples=16).evaluate(
        CANDIDATES, prediction, archive, rng=reference
    )
    scores = unbound.evaluate(
        CANDIDATES,
        prediction,
        archive,
        rng=explicit,
    )
    np.testing.assert_array_equal(scores.scores, expected.scores)
    assert _state(explicit) == _state(reference)

    store = _BindingStore()
    bound = EHVIAcquisition(n_samples=16)
    bound_rng = np.random.default_rng(5)
    store.bind(
        bound,
        position=Position.root(),
        rng=bound_rng,
        problem=SingleObjectiveProblemStub(),
    )
    try:
        without_rng = bound.evaluate(CANDIDATES, prediction, archive)
        np.testing.assert_array_equal(without_rng.scores, expected.scores)
        assert _state(bound_rng) == _state(reference)
    finally:
        store.close()


def test_an_unbound_pointwise_acquisition_without_a_generator_raises() -> None:
    archive = _archive()
    prediction = _prediction()
    acquisition = MeanPrediction()
    with pytest.raises(ConfigurationError) as prepare:
        acquisition.prepare(archive)
    assert prepare.value.code == "component_unbound"
    with pytest.raises(ConfigurationError) as evaluate:
        acquisition.evaluate(CANDIDATES, prediction, archive)
    assert evaluate.value.code == "component_unbound"


def test_an_unbound_archive_acquisition_and_win_rate_work() -> None:
    archive = _archive()
    novelty = NoveltyAcquisition(k=2).evaluate(CANDIDATES, None, archive)
    assert novelty.scores is not None
    assert novelty.scores.shape == (len(CANDIDATES),)
    win_rate = SurrogatePrediction(
        {"win_rate": PredictionChannel(np.linspace(0.0, 1.0, len(CANDIDATES))[:, None])}
    )
    scores = WinRateAcquisition().evaluate(CANDIDATES, win_rate, archive)
    np.testing.assert_array_equal(
        scores.scores, win_rate.channels["win_rate"].value[:, 0]
    )


def test_components_without_counter_reads_work_unbound() -> None:
    archive = _archive()
    prediction = _prediction(std=True)
    mean = MeanPrediction().evaluate(
        CANDIDATES,
        prediction,
        archive,
        rng=np.random.default_rng(0),
    )
    lower = LowerConfidenceBound().evaluate(
        CANDIDATES,
        prediction,
        archive,
        rng=np.random.default_rng(0),
    )
    assert mean.scores is not None and mean.scores.shape == (len(CANDIDATES),)
    assert lower.scores is not None and lower.scores.shape == (len(CANDIDATES),)


def test_a_component_that_reads_counters_needs_a_run_or_standalone() -> None:
    archive = _archive()
    acquisition = CORSDistance()
    with pytest.raises(ConfigurationError) as refused:
        acquisition.prepare(archive, rng=np.random.default_rng(0))
    assert refused.value.code == "component_unbound"
    assert "run" in str(refused.value)
    assert "standalone" in str(refused.value)


def test_lower_confidence_bound_reads_the_progress_decision_count() -> None:
    seen: list[int] = []

    def schedule(t: int) -> float:
        seen.append(t)
        return 4.0

    acquisition = LowerConfidenceBound(beta_schedule=schedule)
    archive = _archive()
    with standalone(acquisition, decision_count=0):
        assert acquisition.prepare(
            archive, rng=np.random.default_rng(0)
        ) == pytest.approx(2.0)
    with standalone(acquisition, decision_count=5):
        assert acquisition.prepare(
            archive, rng=np.random.default_rng(0)
        ) == pytest.approx(2.0)
    assert seen == [1, 6]


def test_cors_distance_reads_the_progress_decision_count() -> None:
    pattern = (0.95, 0.5, 0.1)
    acquisition = CORSDistance(delta=10.0, search_pattern=pattern)
    archive = _archive()
    betas = []
    for decision_count in (0, 1, 2, 3, 4, 5):
        with standalone(acquisition, decision_count=decision_count):
            betas.append(acquisition.prepare(archive).beta)
    assert betas == [
        pattern[0],
        pattern[1],
        pattern[2],
        pattern[0],
        pattern[1],
        pattern[2],
    ]


def test_a_renamed_role_parameter_is_refused() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Renamed(AcquisitionFunction):
            accepts = ()
            requires_uncertainty = False

            def evaluate(  # ty: ignore[incompatible-method-override]
                self,
                candidates,
                prediction,
                archive,
                rng=None,
                *,
                prepared=None,
            ):
                return None

    assert refused.value.code == "role_signature_mismatch"
    assert "Renamed.evaluate" in str(refused.value)


def test_an_override_with_trailing_kwargs_is_accepted() -> None:
    class Trailing(PointwiseAcquisition):
        accepts = ()
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None, **kwargs):
            return None

        def score(self, prediction, reference, rng=None, **kwargs):
            return np.zeros(len(prediction.value), dtype=np.float64)

    assert roles_of(Trailing)[0].name == "acquisition"
    result = Trailing().evaluate(
        CANDIDATES,
        _prediction(),
        _archive(),
        rng=np.random.default_rng(0),
    )
    assert result.scores is not None


class PrepareCounter(PointwiseAcquisition):
    """Acquisition that counts how often it prepares a reference."""

    accepts = ()
    requires_uncertainty = False

    def __init__(self) -> None:
        self.prepared_count = 0

    def compute_reference(self, archive, rng=None):
        self.prepared_count += 1
        return None

    def score(self, prediction, reference, rng=None):
        return np.zeros(len(prediction.value), dtype=np.float64)


def test_an_acquisition_may_absorb_the_optional_prepared_argument() -> None:
    class Forwarding(PrepareCounter):
        accepts = ()
        requires_uncertainty = False

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            **options,
        ):
            return super().evaluate(candidates_x, prediction, archive, rng, **options)

    class Naming(PrepareCounter):
        accepts = ()
        requires_uncertainty = False

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
        ):
            return super().evaluate(
                candidates_x,
                prediction,
                archive,
                rng,
                prepared=prepared,
            )

    generator = np.random.default_rng(0)
    forwarding = Forwarding()

    omitted = forwarding.evaluate(CANDIDATES, _prediction(), _archive(), rng=generator)
    explicit = forwarding.evaluate(
        CANDIDATES,
        _prediction(),
        _archive(),
        rng=generator,
        prepared=None,
    )

    assert omitted.scores is not None and explicit.scores is not None
    assert forwarding.prepared_count == 1

    naming = Naming()
    naming.evaluate(CANDIDATES, _prediction(), _archive(), rng=generator)

    assert naming.prepared_count == 0


class GeneratorHolder:
    """A plain object whose constructor takes a generator-like value."""

    def __init__(self, rng: int = 7):
        self.rng = rng


def test_an_acquisition_copy_pickles_and_serializes() -> None:
    for acquisition in _concrete_acquisitions():
        spec = to_spec(acquisition)
        assert to_spec(build(spec)) == spec
        for clone in (
            copy.copy(acquisition),
            copy.deepcopy(acquisition),
            pickle.loads(pickle.dumps(acquisition)),
        ):
            assert to_spec(clone) == spec
            assert _binding_of(clone) is None


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(
            lambda: EHVIAcquisition(n_samples=8, rng=np.random.default_rng(3)),
            id="ehvi",
        ),
        pytest.param(
            lambda: ParEGOAcquisition(alpha=0.1, rng=np.random.default_rng(3)),
            id="parego",
        ),
    ],
)
def test_an_acquisition_with_an_explicit_generator_copy_pickles(acquisition) -> None:
    instance = acquisition()
    state = _state(instance._rng)
    for clone in (
        copy.copy(instance),
        copy.deepcopy(instance),
        pickle.loads(pickle.dumps(instance)),
    ):
        assert isinstance(clone, type(instance))
        assert _binding_of(clone) is None
        assert _state(clone._rng) == state


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(lambda: EHVIAcquisition(n_samples=8), id="ehvi"),
        pytest.param(lambda: ParEGOAcquisition(alpha=0.1), id="parego"),
    ],
)
def test_a_constructor_generator_keeps_a_serializable_spec(acquisition) -> None:
    instance = acquisition()
    spec = to_spec(instance)
    assert spec["params"]["rng"] is None
    rebuilt = build(spec)
    assert to_spec(rebuilt) == spec
    assert isinstance(instance._rng, np.random.Generator)


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(
            lambda: EHVIAcquisition(n_samples=8, rng=np.random.default_rng(3)),
            id="ehvi",
        ),
        pytest.param(
            lambda: ParEGOAcquisition(alpha=0.1, rng=np.random.default_rng(3)),
            id="parego",
        ),
    ],
)
def test_an_explicit_constructor_generator_is_refused(acquisition) -> None:
    with pytest.raises(ValidationError, match="rng"):
        to_spec(acquisition())


def test_a_bound_runtime_generator_is_not_serialized() -> None:
    acquisition = EHVIAcquisition(n_samples=8)
    store = _BindingStore()
    bound_rng = np.random.default_rng(5)
    store.bind(
        acquisition,
        position=Position.root(),
        rng=bound_rng,
        problem=SingleObjectiveProblemStub(),
    )
    try:
        spec = to_spec(acquisition)
    finally:
        store.close()

    assert spec["params"]["rng"] is None
    rebuilt = build(spec)
    assert to_spec(rebuilt) == spec


def test_an_ordinary_attribute_named_rng_is_still_serialized() -> None:
    spec = to_spec(GeneratorHolder())
    assert spec["params"] == {"rng": 7}
