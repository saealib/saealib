"""The construction signature a component class reports to ``inspect``."""

from __future__ import annotations

import copy
import inspect
import pickle
from inspect import Signature
from typing import Any

import pytest
from test_initializers import _make_problem, _MockProvider

from saealib import CrossoverBLXAlpha, LHSInitializer, Termination, registry
from saealib.component import Component
from saealib.component.base import ComponentMeta
from saealib.population import Population
from saealib.termination import stalled


class _DenseViewPopulation(Population, Component):
    def __init__(self, attrs, init_capacity=100, *, dense_numeric_view=None):
        super().__init__(attrs, init_capacity, dense_numeric_view=dense_numeric_view)


class _KeywordOnlySettings(Component):
    def __init__(self, *, size, scale=0.25):
        self.size = size
        self.scale = scale


class _PresetInitializer(LHSInitializer):
    __signature__ = Signature(
        [inspect.Parameter("size", inspect.Parameter.KEYWORD_ONLY)]
    )

    def __init__(self, **settings: Any) -> None:
        self.size = settings["size"]
        super().__init__(self.size, 3, seed=0)


class _LateSignatureSettings(Component):
    def __init__(self, *, size: int) -> None:
        self.size = size


_LateSignatureSettings.__signature__ = Signature(
    [inspect.Parameter("size", inspect.Parameter.KEYWORD_ONLY)]
)


class _ConfiguredInitializer(LHSInitializer):
    __signature__ = Signature(
        [inspect.Parameter("preset", inspect.Parameter.KEYWORD_ONLY)]
    )

    def __init__(self, capacity):
        self.capacity = capacity
        super().__init__(capacity, 3, seed=0)


class _CustomCallMeta(ComponentMeta):
    def __call__(cls, *, token):  # noqa: N805
        return super().__call__(token)


class _TokenComponent(Component, metaclass=_CustomCallMeta):
    def __init__(self, token) -> None:
        self.token = token


class _ForwardingCall:
    def __get__(self, component_type, owner=None):
        if component_type is None:
            return ComponentMeta.__call__
        return lambda *, token: ComponentMeta.__call__(component_type, size=token)


class _ForwardingMeta(ComponentMeta):
    __call__ = _ForwardingCall()


class _ForwardedTokenComponent(LHSInitializer, metaclass=_ForwardingMeta):
    def __init__(self, *, size):
        self.token = size
        super().__init__(size, 3, seed=0)


class _RenamedReceiver(Component):
    def __init__(receiver, /, *, size):  # noqa: N805
        receiver.size = size


class _PositionalOnlyReceiver(Component):
    def __init__(self, /, size):
        self.size = size


class _StaticInitializer(Component):
    @staticmethod
    def __init__(self, *, extra=1):
        self.extra = extra


class _ClassInitializer(Component):
    @classmethod
    def __init__(owner, cls, *, extra=1):  # noqa: N804
        owner.extra = extra


class _VariadicInitializer(Component):
    def __init__(*args, scale=1):
        args[0].scale = scale


class _NewOnly(Component):
    def __new__(cls, *, size):
        instance = super().__new__(cls)
        instance.size = size
        return instance


class _Empty(Component):
    pass


class _StaticObjectInitializer(Component):
    __init__ = staticmethod(object.__init__)


class _UninspectableInitializer(Component):
    def __init__(self, *, size: int) -> None:
        self.size = size


vars(_UninspectableInitializer.__init__)["__signature__"] = object()


class _RaisingConstructor:
    def __get__(self, instance, owner=None):
        raise ValueError("the constructor cannot be read")


class _UnreadableInit(Component):
    pass


_UnreadableInit.__init__ = _RaisingConstructor()


class _UnreadableNew(Component):
    pass


_UnreadableNew.__new__ = _RaisingConstructor()


def _metaclass_construction_signature() -> Signature:
    declared = inspect.signature(ComponentMeta.__new__)
    return declared.replace(parameters=list(declared.parameters.values())[1:])


def _token_construction_signature() -> Signature:
    return Signature([inspect.Parameter("token", inspect.Parameter.KEYWORD_ONLY)])


def _built_from_reported_names(component_type: type, values: dict[str, Any]) -> Any:
    """Build a component from the names its class signature reports."""
    required = [
        parameter
        for parameter in inspect.signature(component_type).parameters.values()
        if parameter.default is inspect.Parameter.empty
    ]
    positional = [
        value
        for parameter in required
        if parameter.kind is parameter.VAR_POSITIONAL
        for value in values[parameter.name]
    ]
    keyword = {
        parameter.name: values[parameter.name]
        for parameter in required
        if parameter.kind is not parameter.VAR_POSITIONAL
    }
    return component_type(*positional, **keyword)


@pytest.mark.parametrize(
    "component_type, arguments",
    [
        (LHSInitializer, {"n_init_archive": 6, "n_init_population": 2}),
        (CrossoverBLXAlpha, {"prob": 0.5, "alpha": 0.2}),
        (Termination, {"conditions": (stalled(20),)}),
        (_KeywordOnlySettings, {"size": 4}),
    ],
)
def test_a_component_class_reports_its_constructor_without_the_receiver(
    component_type: type, arguments: dict[str, Any]
) -> None:
    declared = inspect.signature(component_type.__init__)
    assert inspect.signature(component_type) == declared.replace(
        parameters=list(declared.parameters.values())[1:]
    )
    instance = _built_from_reported_names(component_type, arguments)
    assert isinstance(instance, component_type)


@pytest.mark.parametrize("component_type", [_PresetInitializer, _LateSignatureSettings])
def test_an_explicit_class_signature_overrides_the_constructor(
    component_type: type,
) -> None:
    expected = Signature([inspect.Parameter("size", inspect.Parameter.KEYWORD_ONLY)])
    assert inspect.signature(component_type) == expected
    assert component_type(size=8).size == 8


@pytest.mark.parametrize(
    "target, expected",
    [
        (ComponentMeta, _metaclass_construction_signature),
        (_TokenComponent, _token_construction_signature),
        (_ForwardedTokenComponent, _token_construction_signature),
    ],
)
def test_a_call_the_metaclass_signature_does_not_describe_keeps_its_own(
    target: type, expected: Any
) -> None:
    assert inspect.signature(target) == expected()


@pytest.mark.parametrize("component_type", [_TokenComponent, _ForwardedTokenComponent])
def test_a_metaclass_call_is_constructed_from_the_names_it_reports(
    component_type: type,
) -> None:
    names = tuple(inspect.signature(component_type).parameters)
    assert names == ("token",)
    assert component_type(**{names[0]: 9}).token == 9


@pytest.mark.parametrize(
    "component_type, expected",
    [
        (_RenamedReceiver, "(*, size)"),
        (_PositionalOnlyReceiver, "(size)"),
        (_StaticInitializer, "(self, *, extra=1)"),
        (_ClassInitializer, "(cls, *, extra=1)"),
        (_VariadicInitializer, "(*args, scale=1)"),
        (_NewOnly, "(*, size)"),
        (_Empty, "()"),
        (_StaticObjectInitializer, "(self, /, *args, **kwargs)"),
    ],
)
def test_the_reported_signature_follows_the_constructor_form(
    component_type: type, expected: str
) -> None:
    assert str(inspect.signature(component_type)) == expected


@pytest.mark.parametrize(
    "component_type", [_UninspectableInitializer, _UnreadableInit, _UnreadableNew]
)
def test_an_unreadable_constructor_reports_the_metaclass_call(
    component_type: type,
) -> None:
    assert inspect.signature(component_type) == inspect.signature(
        ComponentMeta.__call__
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LHSInitializer(8, 3, seed=0),
        lambda: CrossoverBLXAlpha(prob=0.5, alpha=0.2),
        lambda: Termination(stalled(20)),
        lambda: _ConfiguredInitializer(8),
    ],
)
def test_registry_reflection_and_copies_report_the_same_component(
    factory: Any,
) -> None:
    component = factory()
    spec = registry.to_spec(component)
    rebuilt = registry.build(spec)
    assert type(rebuilt) is type(component)
    assert registry.to_spec(rebuilt) == spec
    for clone in (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
    ):
        assert type(clone) is type(component)
        assert registry.to_spec(clone) == spec


def test_registry_records_constructor_parameters_of_an_explicit_signature() -> None:
    initializer = _ConfiguredInitializer(8)
    spec = registry.to_spec(initializer)
    assert spec["params"] == {"capacity": 8}
    restored = registry.build(spec)
    assert restored.capacity == 8
    assert restored.n_init_archive == 8
    assert registry.to_spec(pickle.loads(pickle.dumps(initializer))) == spec


def test_a_population_component_builds_from_its_constructor_signature() -> None:
    provider = _MockProvider()
    algorithm_type = type(provider.algorithm)

    class _WithDenseViewPopulation(algorithm_type):
        @property
        def population_class(self):
            return _DenseViewPopulation

    provider.algorithm.__class__ = _WithDenseViewPopulation
    state = LHSInitializer(8, 4, seed=2).initialize(provider, _make_problem())
    assert type(state.population) is _DenseViewPopulation
    assert state.fe == 8
