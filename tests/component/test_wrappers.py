"""Wrapping components, their hooks, configuration export, and nested boundary calls."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from contextlib import closing
from contextvars import copy_context
from typing import Any

import numpy as np
import pytest

from saealib.component import (
    Component,
    Position,
    UnrecordedValue,
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.component.bindings import _BindingStore
from saealib.component.boundary import _RoleHooks
from saealib.component.roles import roles_of
from saealib.core.contracts import ComponentContract
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.component_streams import _bind_tree, _standalone
from saealib.execution.random_streams import _RandomStreams
from saealib.operators import (
    Crossover,
    CrossoverBLXAlpha,
    Mutation,
    MutationUniform,
    PostCrossover,
    PostMutation,
)
from saealib.surrogate import PostFitComparisonSurrogate, PostFitSurrogate
from saealib.surrogate.base import ComparisonSurrogate, Surrogate
from saealib.surrogate.prediction import SurrogatePrediction


class _ProblemDouble:
    direction = (-1.0,)
    n_obj = 1


PARENTS = np.array([[0.2, 0.4], [0.6, 0.8]])
BATCH = np.stack([PARENTS, PARENTS[::-1]], axis=0)
CANDIDATES = np.array([[0.2, 0.4], [0.6, 0.8], [1.0, 1.2]])
BOUNDS = (np.full(2, -2.0), np.full(2, 2.0))
TRAIN_X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
TRAIN_Y = np.array([[1.0], [2.0], [3.0]])
KINDS = ("crossover", "mutation", "surrogate", "comparison")


def identity_crossover(offspring, parents, rng):
    """Return crossover offspring unchanged."""
    return offspring


def identity_mutation(offspring, mutate_range, rng):
    """Return mutated offspring unchanged."""
    return offspring


def identity_fit(train_x, train_y, rng):
    """Return nothing after a fit."""
    return None


class _DistinctCrossover(Crossover):
    """Crossover with non-default counts, probability, and contract."""

    n_parents = 3
    n_children = 1
    prob = 0.4

    def contract(self) -> ComponentContract:
        return ComponentContract()

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        return np.zeros((len(parents_batch), 1, parents_batch.shape[2]))


class _RecordingComparison(ComparisonSurrogate):
    """Comparison surrogate that records its calls and has its own contract."""

    provides_uncertainty = True

    def __init__(self) -> None:
        self.fitted = False
        self.probed: list[np.ndarray] = []

    def contract(self) -> ComponentContract:
        return ComponentContract()

    def fit(self, train_x, train_y):
        self.fitted = True

    def predict_proba(self, test_x):
        self.probed.append(np.asarray(test_x))
        return SurrogatePrediction.objective(np.full((len(test_x), 1), 0.25))


class _Holder(Component):
    """Component that places one child at the ``child`` position."""

    def __init__(self, child: Any) -> None:
        self.child = child


def _hook_for(kind: str) -> Callable[..., Any]:
    return {
        "crossover": identity_crossover,
        "mutation": identity_mutation,
        "surrogate": identity_fit,
        "comparison": identity_fit,
    }[kind]


def _make_wrapper(kind: str, hooks: tuple[Callable[..., Any], ...]) -> Any:
    if kind == "crossover":
        return PostCrossover(_DistinctCrossover(), hooks)
    if kind == "mutation":
        return PostMutation(MutationUniform(prob=0.5, prob_var=0.4), hooks)
    if kind == "surrogate":
        return PostFitSurrogate(_RecordingComparison(), hooks)
    return PostFitComparisonSurrogate(_RecordingComparison(), hooks)


@pytest.mark.parametrize("kind", ["crossover", "mutation"])
def test_hooks_run_per_group_in_order_for_batch_and_single_calls(kind: str) -> None:
    log: list[str] = []

    def first(offspring, second_argument, rng):
        log.append("first")
        return offspring + 1.0

    def second_hook(offspring, second_argument, rng):
        log.append("second")
        return offspring * 2.0

    if kind == "crossover":
        wrapper_type: Any = PostCrossover
        inner: Any = CrossoverBLXAlpha(prob=1.0, alpha=0.4)
        batch_input = BATCH
        single_input = BATCH[0]
        batch_method, single_method = "crossover_batch", "crossover"
    else:
        wrapper_type = PostMutation
        inner = MutationUniform(prob=1.0, prob_var=1.0)
        batch_input = CANDIDATES
        single_input = CANDIDATES[0]
        batch_method, single_method = "mutate_batch", "mutate"
    wrapper = wrapper_type(inner, (first, second_hook))
    with _standalone(wrapper, _ProblemDouble(), seed=5):
        reference = np.random.default_rng()
        reference.bit_generator.state = copy.deepcopy(inner.rng.bit_generator.state)
        raw_batch = getattr(inner, batch_method)(batch_input, BOUNDS, rng=reference)
        result_batch = getattr(wrapper, batch_method)(batch_input, BOUNDS)
        np.testing.assert_array_equal(result_batch, (raw_batch + 1.0) * 2.0)
        assert log == ["first", "second"] * len(batch_input)

        log.clear()
        reference = np.random.default_rng()
        reference.bit_generator.state = copy.deepcopy(inner.rng.bit_generator.state)
        raw_single = getattr(inner, single_method)(single_input, BOUNDS, rng=reference)
        result_single = getattr(wrapper, single_method)(single_input, BOUNDS)
        np.testing.assert_array_equal(result_single, (raw_single + 1.0) * 2.0)
        assert log == ["first", "second"]


def test_wrappers_forward_contract_properties_and_roles() -> None:
    inner_crossover = _DistinctCrossover()
    crossover = PostCrossover(inner_crossover, (identity_crossover,))
    assert isinstance(crossover, Crossover)
    assert roles_of(type(crossover))[0].name == "crossover"
    assert (crossover.n_parents, crossover.n_children, crossover.prob) == (3, 1, 0.4)
    assert crossover.contract() == inner_crossover.contract()
    with pytest.raises(AttributeError):
        crossover.prob = 0.2

    inner_mutation = MutationUniform(prob=0.3, prob_var=0.4)
    mutation = PostMutation(inner_mutation, (identity_mutation,))
    assert isinstance(mutation, Mutation)
    assert roles_of(type(mutation))[0].name == "mutation"
    assert (mutation.prob, mutation.prob_var) == (0.3, 0.4)
    assert mutation.contract() == inner_mutation.contract()
    with pytest.raises(AttributeError):
        mutation.prob = 0.2

    inner_surrogate = _RecordingComparison()
    surrogate = PostFitSurrogate(inner_surrogate, ())
    assert isinstance(surrogate, Surrogate)
    assert [role.name for role in roles_of(type(surrogate))] == ["surrogate"]
    assert surrogate.provides_uncertainty is True
    assert surrogate.contract() == inner_surrogate.contract()
    surrogate.fit(TRAIN_X, TRAIN_Y)
    assert inner_surrogate.fitted is True
    np.testing.assert_array_equal(
        surrogate.predict(CANDIDATES).value, np.full((3, 1), 0.25)
    )

    comparison_inner = _RecordingComparison()
    comparison = PostFitComparisonSurrogate(comparison_inner, ())
    assert isinstance(comparison, ComparisonSurrogate)
    assert [role.name for role in roles_of(type(comparison))] == [
        "comparison_surrogate",
        "surrogate",
    ]
    assert comparison.provides_uncertainty is True
    assert comparison.contract() == comparison_inner.contract()
    comparison.fit(TRAIN_X, np.array([0, 1, 0]))
    assert comparison_inner.fitted is True
    prediction = comparison.predict_proba(CANDIDATES)
    assert comparison_inner.probed == [CANDIDATES]
    np.testing.assert_array_equal(prediction.value, np.full((3, 1), 0.25))


def test_surrogate_fit_hooks_run_after_inner_fit_in_order_with_wrapper_stream() -> None:
    log: list[tuple[str, np.random.Generator]] = []
    inner = _RecordingComparison()

    def first(train_x, train_y, rng):
        assert inner.fitted is True
        log.append(("first", rng))

    def second(train_x, train_y, rng):
        log.append(("second", rng))

    wrapper = PostFitSurrogate(inner, (first, second))
    with _standalone(wrapper, _ProblemDouble(), seed=7):
        wrapper.fit(TRAIN_X, TRAIN_Y)
        assert log == [("first", wrapper.rng), ("second", wrapper.rng)]
    log.clear()
    wrapper = PostFitComparisonSurrogate(
        _RecordingComparison(),
        (lambda train_x, train_y, rng: log.append(("hook", rng)),),
    )
    with _standalone(wrapper, _ProblemDouble(), seed=7):
        wrapper.fit(TRAIN_X, np.array([0, 1, 0]))
        assert log == [("hook", wrapper.rng)]


def test_an_unbound_wrapper_rejects_fit_and_crossover_calls() -> None:
    crossover = PostCrossover(
        CrossoverBLXAlpha(prob=1.0, alpha=0.4), (identity_crossover,)
    )
    with pytest.raises(ConfigurationError) as crossover_error:
        crossover.crossover_batch(BATCH, BOUNDS)
    assert crossover_error.value.code == "component_unbound"
    surrogate = PostFitSurrogate(_RecordingComparison(), (identity_fit,))
    with pytest.raises(ConfigurationError) as fit_error:
        surrogate.fit(TRAIN_X, TRAIN_Y)
    assert fit_error.value.code == "component_unbound"


def test_wrapper_hooks_use_the_wrapper_stream_and_explicit_generator() -> None:
    seen: list[np.random.Generator] = []

    def hook(offspring, parents, rng):
        seen.append(rng)
        return offspring + rng.random(offspring.shape)

    inner = CrossoverBLXAlpha(prob=1.0, alpha=0.4)
    wrapper = PostCrossover(inner, (hook,))
    with _standalone(wrapper, _ProblemDouble(), seed=9):
        assert wrapper.rng is not inner.rng
        inner_before = copy.deepcopy(inner.rng.bit_generator.state)
        wrapper_before = copy.deepcopy(wrapper.rng.bit_generator.state)
        reference_inner = np.random.default_rng()
        reference_inner.bit_generator.state = copy.deepcopy(inner_before)
        reference_wrapper = np.random.default_rng()
        reference_wrapper.bit_generator.state = copy.deepcopy(wrapper_before)
        expected = inner.crossover_batch(BATCH, BOUNDS, rng=reference_inner)
        expected = np.stack(
            [
                expected[i] + reference_wrapper.random(expected[i].shape)
                for i in range(len(expected))
            ]
        )
        result = wrapper.crossover_batch(BATCH, BOUNDS)
        np.testing.assert_array_equal(result, expected)
        assert seen == [wrapper.rng, wrapper.rng]
        assert inner.rng.bit_generator.state == reference_inner.bit_generator.state
        assert wrapper.rng.bit_generator.state == reference_wrapper.bit_generator.state

    explicit = np.random.default_rng(123)
    reference = np.random.default_rng(123)
    seen.clear()

    def explicit_hook(offspring, parents, rng):
        seen.append(rng)
        return offspring + rng.random(offspring.shape)

    wrapper = PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.4), (explicit_hook,))
    result = wrapper.crossover_batch(BATCH, BOUNDS, rng=explicit)
    raw = wrapper.inner.crossover_batch(BATCH, BOUNDS, rng=reference)
    expected = np.stack(
        [raw[i] + reference.random(raw[i].shape) for i in range(len(raw))]
    )
    np.testing.assert_array_equal(result, expected)
    assert seen == [explicit, explicit]
    assert explicit.bit_generator.state == reference.bit_generator.state

    mutation_seen: list[np.random.Generator] = []
    mutation = PostMutation(
        MutationUniform(prob=1.0, prob_var=1.0),
        (lambda offspring, mutate_range, rng: mutation_seen.append(rng) or offspring,),
    )
    with _standalone(mutation, _ProblemDouble(), seed=9):
        mutation.mutate_batch(CANDIDATES, BOUNDS)
        assert mutation_seen == [mutation.rng] * len(CANDIDATES)


def test_ended_frames_in_copied_contexts_do_not_mark_calls_nested() -> None:
    saved_contexts = []

    def hook(offspring, parents, rng):
        saved_contexts.append(copy_context())
        return offspring

    wrapper = PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.4), (hook,))
    hooks = _RoleHooks(trace=[])
    events: list[tuple[str, str, bool]] = []
    hooks.subscribe(
        lambda event: events.append((str(event.position), event.phase, event.nested)),
        role="crossover",
    )
    store = _BindingStore(hooks=hooks)
    with closing(store):
        wrapper_tree = build_tree(wrapper)
        _bind_tree(
            store,
            wrapper_tree,
            _RandomStreams(5),
            {position: _ProblemDouble() for position in wrapper_tree},
        )
        wrapper.crossover_batch(BATCH, BOUNDS)
        events.clear()
        saved_contexts[0].run(wrapper.inner.crossover_batch, BATCH, BOUNDS)
    assert events == [
        ("inner", "before", False),
        ("inner", "after", False),
    ]


@pytest.mark.parametrize("kind", KINDS)
def test_importable_hooks_round_trip_through_configuration_spec(kind: str) -> None:
    hook = _hook_for(kind)
    wrapper = _make_wrapper(kind, (hook,))
    configuration = capture_configuration(build_tree(wrapper))
    assert configuration.unverified == ()
    spec = configuration.to_spec()
    assert spec["params"]["hooks"] == {
        "tuple": [{"symbol": f"{__name__}.{hook.__name__}"}]
    }

    rebuilt = build_from_spec(spec)
    assert type(rebuilt) is type(wrapper)
    assert rebuilt.hooks == (hook,)
    assert capture_configuration(build_tree(rebuilt)).fingerprint() == (
        configuration.fingerprint()
    )


@pytest.mark.parametrize("kind", KINDS)
def test_unimportable_hook_export_names_position_and_parameter(kind: str) -> None:
    def local_hook(offspring, parents, rng):
        return offspring

    wrapper = _make_wrapper(kind, (local_hook,))
    configuration = capture_configuration(build_tree(_Holder(wrapper)))
    position = Position.parse("child")
    assert [
        (item.position, item.parameter, item.type_name)
        for item in configuration.unverified
    ] == [(position, "hooks", "builtins.function")]
    with pytest.raises(ValidationError) as raised:
        configuration.to_spec()
    message = str(raised.value)
    assert "child" in message
    assert "hooks" in message
    assert "builtins.function" in message


@pytest.mark.parametrize("kind", KINDS)
def test_copy_and_pickle_keep_picklable_hooks_and_drop_unpicklable_ones(
    kind: str,
) -> None:
    hook = _hook_for(kind)
    wrapper = _make_wrapper(kind, (hook,))
    assert copy.copy(wrapper).hooks == (hook,)
    assert copy.deepcopy(wrapper).hooks == (hook,)
    restored = pickle.loads(pickle.dumps(wrapper))
    assert restored.hooks == (hook,)
    entry = capture_configuration(build_tree(restored))[Position.root()]
    assert entry.unrecorded == ()
    assert entry.parameters["hooks"] == (hook,)

    def local_hook(offspring, parents, rng):
        return offspring

    unpicklable = _make_wrapper(kind, (local_hook,))
    assert copy.copy(unpicklable).hooks == (local_hook,)
    assert copy.deepcopy(unpicklable).hooks == (local_hook,)
    restored_unpicklable = pickle.loads(pickle.dumps(unpicklable))
    assert restored_unpicklable.hooks == ()
    entry = capture_configuration(build_tree(restored_unpicklable))[Position.root()]
    assert entry.unrecorded == ("hooks",)
    assert isinstance(entry.parameters["hooks"], UnrecordedValue)
    assert entry.parameters["hooks"].type_name == "builtins.tuple"

    mixed = _make_wrapper(kind, (hook, local_hook))
    assert copy.copy(mixed).hooks == (hook, local_hook)
    restored_mixed = pickle.loads(pickle.dumps(mixed))
    assert restored_mixed.hooks == ()
    entry = capture_configuration(build_tree(restored_mixed))[Position.root()]
    assert entry.unrecorded == ("hooks",)
    assert isinstance(entry.parameters["hooks"], UnrecordedValue)


def _shape_wrapper(kind: str, hooks: tuple[Callable[..., Any], ...]) -> Any:
    if kind == "crossover":
        return (
            PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.4), hooks),
            "crossover_batch",
            "crossover",
            BATCH,
            (2, 2),
        )
    return (
        PostMutation(MutationUniform(prob=1.0, prob_var=1.0), hooks),
        "mutate_batch",
        "mutate",
        CANDIDATES,
        (2,),
    )


@pytest.mark.parametrize("kind", ["crossover", "mutation"])
@pytest.mark.parametrize("bad_shape", ["scalar", "row"])
@pytest.mark.parametrize("batch", [True, False])
def test_hook_result_shape_is_validated(kind: str, bad_shape: str, batch: bool) -> None:
    def bad_hook(offspring, second_argument, rng):
        if bad_shape == "scalar":
            return 0.0
        return np.zeros((1, 2))

    wrapper, batch_name, single_name, inputs, expected_shape = _shape_wrapper(
        kind, (bad_hook,)
    )
    actual_shape = () if bad_shape == "scalar" else (1, 2)
    with (
        _standalone(wrapper, _ProblemDouble(), seed=11),
        pytest.raises(ValidationError) as raised,
    ):
        if batch:
            getattr(wrapper, batch_name)(inputs, BOUNDS)
        else:
            getattr(wrapper, single_name)(inputs[0], BOUNDS)
    message = str(raised.value)
    assert "bad_hook" in message
    assert str(expected_shape) in message
    assert str(actual_shape) in message


@pytest.mark.parametrize("kind", ["crossover", "mutation"])
@pytest.mark.parametrize("batch", [True, False])
def test_the_second_hook_result_is_validated(kind: str, batch: bool) -> None:
    calls: list[str] = []

    def first(offspring, second_argument, rng):
        calls.append("first")
        return offspring + 0.5

    def second_hook(offspring, second_argument, rng):
        calls.append("second")
        return 0.0

    wrapper, batch_name, single_name, inputs, expected_shape = _shape_wrapper(
        kind, (first, second_hook)
    )
    with (
        _standalone(wrapper, _ProblemDouble(), seed=13),
        pytest.raises(ValidationError) as raised,
    ):
        if batch:
            getattr(wrapper, batch_name)(inputs, BOUNDS)
        else:
            getattr(wrapper, single_name)(inputs[0], BOUNDS)
    assert calls == ["first", "second"]
    message = str(raised.value)
    assert "second_hook" in message
    assert str(expected_shape) in message
    assert "()" in message
