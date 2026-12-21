"""External construction values: comparison in the fingerprint and spec rebuild."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.narrowing import require

from saealib.component import (
    Component,
    Position,
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.component.config import _ExternalRebuild
from saealib.exceptions import ValidationError


def _capture(component: Component) -> Any:
    return capture_configuration(build_tree(component))


def _unverified(configuration: Any) -> list[tuple[Position, str, str]]:
    return [
        (item.position, item.parameter, item.type_name)
        for item in configuration.unverified
    ]


def _spec_error(configuration: Any) -> str:
    with pytest.raises(ValidationError) as raised:
        configuration.to_spec()
    return str(raised.value)


class Value(Component):
    def __init__(self, value: Any) -> None:
        self.value = value


class Holder(Component):
    def __init__(self, child: Component) -> None:
        self.child = child


class Compared(Component):
    def __init__(self, payload: int) -> None:
        self.payload = payload

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "payload":
            return None
        return {"payload": value}, None


class OpaqueComparison(Component):
    def __init__(self, payload: int) -> None:
        self.payload = payload

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "payload":
            return None
        return {"payload": value, "hidden": object()}, None


class Setting:
    def __init__(self, value: int) -> None:
        self.value = value


class OtherSetting:
    def __init__(self, value: int) -> None:
        self.value = value


class Configured(Component):
    def __init__(self, setting: Any) -> None:
        self.setting = setting

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "setting" or type(value) not in (Setting, OtherSetting):
            return None
        comparison = {"value": value.value}
        rebuild = _ExternalRebuild(
            f"{__name__}.{type(value).__name__}", {"value": value.value}
        )
        return comparison, rebuild


class SideEffect:
    constructed = 0

    def __init__(self) -> None:
        type(self).constructed += 1


class Optioned:
    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options


class Options(Component):
    def __init__(self, value: Any) -> None:
        self.value = value

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "value" or not isinstance(value, Optioned):
            return None
        return (
            {"options": value.options},
            _ExternalRebuild(f"{__name__}.Optioned", {"options": value.options}),
        )


class BadHook(Component):
    def __init__(self, payload: int) -> None:
        self.payload = payload

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> Any:
        if name != "payload":
            return None
        return "not a pair"


class BadDescriptor(Component):
    def __init__(self, payload: int) -> None:
        self.payload = payload

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "payload":
            return None
        return {"payload": value}, _ExternalRebuild(
            f"{__name__}.Setting",
            {1: value},  # ty: ignore[invalid-argument-type]
        )


class DescriptorComparison(Component):
    def __init__(self, payload: int) -> None:
        self.payload = payload

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "payload":
            return None
        return {"descriptor": _ExternalRebuild("builtins.int", {"a": value})}, None


class ParamEstimator:
    def __init__(self, params: dict[str, Any]) -> None:
        self._params = params

    def get_params(self, deep: bool = False) -> dict[str, Any]:
        del deep
        return self._params


def test_svr_settings_change_the_fingerprint_and_equal_settings_match() -> None:
    from sklearn.svm import SVR

    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    first = _capture(SklearnSurrogate(SVR(C=1.0, kernel="linear")))
    second = _capture(SklearnSurrogate(SVR(C=2.0, kernel="linear")))
    same = _capture(SklearnSurrogate(SVR(C=1.0, kernel="linear")))

    assert first.unverified == ()
    assert first.fingerprint() != second.fingerprint()
    assert first.fingerprint() == same.fingerprint()


def test_an_external_hook_round_trips_its_rebuild_descriptor() -> None:
    first = _capture(Configured(Setting(1)))
    second = _capture(Configured(Setting(2)))

    assert first.fingerprint() != second.fingerprint()
    spec = first.to_spec()
    rebuilt = build_from_spec(spec)

    assert type(rebuilt) is Configured
    assert type(rebuilt.setting) is Setting
    assert rebuilt.setting.value == 1
    assert type(first[Position.root()].parameters["setting"]) is Setting
    assert _capture(rebuilt).fingerprint() == first.fingerprint()


def test_external_types_with_the_same_comparison_have_different_fingerprints() -> None:
    first = _capture(Configured(Setting(1)))
    second = _capture(Configured(OtherSetting(1)))

    assert first.fingerprint() != second.fingerprint()


@pytest.mark.parametrize(
    "options",
    [
        {"external": 1},
        {"external": {"type": f"{__name__}.SideEffect", "params": {}}},
    ],
)
def test_plain_dict_parameters_with_external_keys_round_trip(
    options: dict[str, Any],
) -> None:
    SideEffect.constructed = 0
    configuration = _capture(Options(Optioned(options)))
    rebuilt = build_from_spec(configuration.to_spec())

    assert isinstance(rebuilt, Options)
    assert type(rebuilt.value) is Optioned
    assert type(rebuilt.value.options) is dict
    assert rebuilt.value.options == options
    assert _capture(rebuilt).fingerprint() == configuration.fingerprint()
    assert SideEffect.constructed == 0


def test_a_nested_gpr_kernel_is_compared_and_round_trips_through_the_spec() -> None:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF

    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    two = GaussianProcessRegressor(kernel=RBF(length_scale=2.0), alpha=1e-6)
    three = GaussianProcessRegressor(kernel=RBF(length_scale=3.0), alpha=1e-6)
    first = _capture(SklearnSurrogate(two))
    second = _capture(SklearnSurrogate(three))

    assert first.unverified == ()
    assert first.fingerprint() != second.fingerprint()
    rebuilt = build_from_spec(first.to_spec())

    assert type(rebuilt) is SklearnSurrogate
    assert type(rebuilt.estimator) is GaussianProcessRegressor
    assert isinstance(rebuilt.estimator.kernel, RBF)
    assert rebuilt.estimator.kernel.length_scale == 2.0
    assert rebuilt.estimator.alpha == 1e-6
    assert _capture(rebuilt).fingerprint() == first.fingerprint()


def test_a_svr_round_trips_with_the_same_type_and_parameters() -> None:
    from sklearn.svm import SVR

    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    component = SklearnSurrogate(SVR(C=2.0, kernel="linear", epsilon=0.2))
    configuration = _capture(component)
    rebuilt = build_from_spec(configuration.to_spec())

    assert type(rebuilt) is SklearnSurrogate
    assert type(rebuilt.estimator) is SVR
    assert rebuilt.estimator.get_params(deep=False) == (
        component.estimator.get_params(deep=False)
    )
    assert _capture(rebuilt).fingerprint() == configuration.fingerprint()


def test_a_classification_estimator_is_compared_and_round_trips() -> None:
    from sklearn.svm import SVC

    from saealib.surrogate.sklearn_surrogate import SklearnClassificationSurrogate

    component = SklearnClassificationSurrogate(SVC(C=1.0, probability=True))
    first = _capture(component)
    second = _capture(SklearnClassificationSurrogate(SVC(C=2.0, probability=True)))
    rebuilt = build_from_spec(first.to_spec())

    assert first.fingerprint() != second.fingerprint()
    assert type(rebuilt) is SklearnClassificationSurrogate
    assert type(rebuilt.estimator) is SVC
    assert rebuilt.estimator.get_params(deep=False) == (
        component.estimator.get_params(deep=False)
    )
    assert _capture(rebuilt).fingerprint() == first.fingerprint()


def test_unwritable_parameters_are_unverified_and_refused_by_to_spec() -> None:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR

    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    def local_kernel(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.dot(left, right))

    random_state = RandomForestRegressor(
        n_estimators=3, random_state=np.random.RandomState(0)
    )
    cases = [
        (SklearnSurrogate(random_state), "numpy.random.mtrand.RandomState"),
        (SklearnSurrogate(SVR(kernel=local_kernel)), "builtins.function"),
    ]
    for component, type_name in cases:
        configuration = _capture(component)
        assert _unverified(configuration) == [(Position.root(), "estimator", type_name)]
        assert len(configuration.fingerprint()) == 64
        message = _spec_error(configuration)
        assert "estimator" in message
        assert "<root>" in message
        assert type_name in message


def test_a_comparison_without_a_rebuild_value_fails_export_with_position() -> None:
    first = _capture(Holder(Compared(1)))
    second = _capture(Holder(Compared(2)))

    assert first.fingerprint() != second.fingerprint()
    assert first.unverified == ()
    message = _spec_error(first)
    assert "child" in message
    assert "payload" in message


def test_a_malformed_hook_return_names_class_position_and_argument() -> None:
    with pytest.raises(ValidationError) as raised:
        _capture(Holder(BadHook(1)))
    message = str(raised.value)
    assert "BadHook" in message
    assert "child" in message
    assert "payload" in message


def test_an_external_rebuild_descriptor_outside_a_rebuild_slot_is_opaque() -> None:
    descriptor = _ExternalRebuild("builtins.int", {"a": 1})
    expected = f"{_ExternalRebuild.__module__}.{_ExternalRebuild.__qualname__}"
    plain = _capture(Value(descriptor))
    compared = _capture(DescriptorComparison(1))

    assert _unverified(plain) == [(Position.root(), "value", expected)]
    assert plain.to_spec()["params"]["value"] == {"opaque": expected}
    assert _unverified(compared) == [(Position.root(), "payload", expected)]


def test_a_rebuild_descriptor_with_non_string_keys_is_refused_at_capture() -> None:
    with pytest.raises(ValidationError) as raised:
        _capture(Holder(BadDescriptor(1)))
    message = str(raised.value)
    assert "BadDescriptor" in message
    assert "child" in message
    assert "payload" in message


def test_external_value_frames_use_their_full_tag_names() -> None:
    from saealib.component.config import _canonical_external, _external_value

    external = _canonical_external(_ExternalRebuild("builtins.int", {"a": 1}), set())
    argument = _external_value(
        Configured, Position.root(), "setting", 1, ({"a": 1}, None), {}
    )

    assert external.tag == "external"
    assert argument.tag == "external_argument"
    assert external.encoded != argument.encoded


def test_estimator_parameters_with_cycles_capture_as_unverified() -> None:
    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    values: list[Any] = [1]
    values.append(values)
    mapping: dict[str, Any] = {}
    mapping["self"] = mapping
    for params in ({"values": values}, {"mapping": mapping}):
        configuration = _capture(SklearnSurrogate(ParamEstimator(params)))
        assert configuration.unverified
        assert len(configuration.fingerprint()) == 64


def test_an_estimator_keyed_parameter_mapping_captures_without_crashing() -> None:
    from sklearn.svm import SVR

    from saealib.surrogate.sklearn_surrogate import SklearnSurrogate

    estimator = SVR()
    configuration = _capture(
        SklearnSurrogate(ParamEstimator({"by_estimator": {estimator: 1}}))
    )
    expected = f"{SVR.__module__}.{SVR.__qualname__}"
    assert any(item.type_name == expected for item in configuration.unverified)
    assert len(configuration.fingerprint()) == 64


def test_capture_does_not_call_a_metaclass_getattr_for_the_hook() -> None:
    from saealib.component.base import ComponentMeta

    calls: list[str] = []

    class WatchMeta(ComponentMeta):
        def __getattr__(cls, name: str) -> Any:  # noqa: N805
            calls.append(name)
            raise AttributeError(name)

    class Watched(Component, metaclass=WatchMeta):
        def __init__(self, value: int) -> None:
            self.value = value

    calls.clear()
    configuration = _capture(Watched(1))

    assert calls == []
    assert configuration.fingerprint()


def test_an_opaque_value_in_a_comparison_is_listed_in_unverified() -> None:
    first = _capture(OpaqueComparison(1))
    same = _capture(OpaqueComparison(1))
    other = _capture(OpaqueComparison(2))

    assert first.fingerprint() == same.fingerprint()
    assert first.fingerprint() != other.fingerprint()
    assert _unverified(first) == [(Position.root(), "payload", "builtins.object")]
    message = _spec_error(first)
    assert "payload" in message
    assert "<root>" in message


def test_a_value_without_the_hook_stays_opaque() -> None:
    from sklearn.svm import SVR

    first = _capture(Value(SVR(C=1.0)))
    second = _capture(Value(SVR(C=2.0)))

    assert first.fingerprint() == second.fingerprint()
    assert _unverified(first) == [
        (Position.root(), "value", "sklearn.svm._classes.SVR")
    ]
    spec = first.to_spec()
    assert spec["params"]["value"] == {"opaque": "sklearn.svm._classes.SVR"}
    with pytest.raises(ValidationError, match="opaque"):
        build_from_spec(spec)


def _torch_model(hidden: int = 16, n_obj: int = 1) -> Any:
    import torch.nn as nn

    return nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, n_obj))


def test_torch_model_weights_and_architecture_enter_the_fingerprint() -> None:
    import copy

    import torch

    from saealib.surrogate.torch_surrogate import TorchSurrogate

    model = _torch_model()
    same = copy.deepcopy(model)
    reweighted = copy.deepcopy(model)
    with torch.no_grad():
        reweighted[0].weight.add_(1.0)
    wider = _torch_model(hidden=8)

    first = _capture(TorchSurrogate(model))
    assert first.fingerprint() == _capture(TorchSurrogate(same)).fingerprint()
    assert first.fingerprint() != _capture(TorchSurrogate(reweighted)).fingerprint()
    assert first.fingerprint() != _capture(TorchSurrogate(wider)).fingerprint()

    configuration = require(TorchSurrogate._external_configuration("model", model))
    comparison, rebuild = configuration
    assert set(comparison) == {"modules", "state"}
    assert list(comparison["state"]) == list(model.state_dict())
    assert all(isinstance(value, np.ndarray) for value in comparison["state"].values())
    modules = comparison["modules"]
    assert [entry[0] for entry in modules] == [
        name for name, _ in model.named_modules()
    ]
    activation = next(entry for entry in modules if entry[0] == "1")
    assert activation[1] == (
        f"{type(model[1]).__module__}.{type(model[1]).__qualname__}"
    )
    assert activation[2] == model[1].extra_repr()
    assert rebuild is None
    assert TorchSurrogate._external_configuration("epochs", 3) is None


def test_torch_module_structure_with_identical_weights_changes_the_fingerprint() -> (
    None
):
    import copy

    import torch.nn as nn

    from saealib.surrogate.torch_surrogate import TorchSurrogate

    base = _torch_model()
    relu = copy.deepcopy(base)
    relu[1] = nn.ReLU()
    shallow_dropout = copy.deepcopy(base)
    shallow_dropout[1] = nn.Dropout(0.1)
    deep_dropout = copy.deepcopy(base)
    deep_dropout[1] = nn.Dropout(0.9)

    assert (
        _capture(TorchSurrogate(base)).fingerprint()
        != _capture(TorchSurrogate(relu)).fingerprint()
    )
    assert (
        _capture(TorchSurrogate(shallow_dropout)).fingerprint()
        != _capture(TorchSurrogate(deep_dropout)).fingerprint()
    )


def test_a_torch_module_with_extra_state_captures() -> None:
    import copy

    import torch.nn as nn

    from saealib.surrogate.torch_surrogate import TorchSurrogate

    class WithExtraState(nn.Module):
        def __init__(self, note: int) -> None:
            super().__init__()
            self.layer = nn.Linear(2, 1)
            self.note = note

        def get_extra_state(self) -> dict[str, int]:
            return {"note": self.note}

        def set_extra_state(self, state: dict[str, int]) -> None:
            self.note = state["note"]

        def forward(self, x):
            return self.layer(x)

    model = WithExtraState(1)
    same = copy.deepcopy(model)
    changed = copy.deepcopy(model)
    changed.note = 2

    first = _capture(TorchSurrogate(model))
    second = _capture(TorchSurrogate(same))
    third = _capture(TorchSurrogate(changed))

    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != third.fingerprint()
    assert first.unverified == ()


def test_torch_configuration_hook_returns_none_for_a_non_module() -> None:
    from saealib.surrogate.torch_surrogate import TorchSurrogate

    assert TorchSurrogate._external_configuration("model", object()) is None
    configuration = _capture(TorchSurrogate(object()))
    assert _unverified(configuration) == [(Position.root(), "model", "builtins.object")]


def test_torch_module_types_with_identical_state_have_different_fingerprints() -> None:
    import copy

    import torch.nn as nn

    from saealib.surrogate.torch_surrogate import TorchSurrogate

    class FirstModule(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(x)

    class SecondModule(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(x)

    first = FirstModule(nn.Linear(2, 1))
    second = SecondModule(copy.deepcopy(first.layer))
    assert list(first.state_dict()) == list(second.state_dict())

    first_configuration = _capture(TorchSurrogate(first))
    second_configuration = _capture(TorchSurrogate(second))

    assert first_configuration.fingerprint() != second_configuration.fingerprint()


def test_torch_model_spec_export_is_refused_naming_model() -> None:
    from saealib.surrogate.torch_surrogate import TorchSurrogate

    model = _torch_model()
    configuration = _capture(TorchSurrogate(model))

    message = _spec_error(configuration)
    assert "model" in message
    assert "<root>" in message
    assert f"{type(model).__module__}.{type(model).__qualname__}" in message


def test_capturing_a_torch_model_leaves_the_template_unchanged() -> None:
    import torch

    from saealib.surrogate.torch_surrogate import TorchSurrogate

    model = _torch_model()
    model.train()
    component = TorchSurrogate(model)
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    training = [module.training for module in model.modules()]
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]

    def assert_unchanged() -> None:
        assert component.model is model
        assert [module.training for module in model.modules()] == training
        assert [p.requires_grad for p in model.parameters()] == requires_grad
        for name, expected in before.items():
            torch.testing.assert_close(model.state_dict()[name], expected)

    _capture(component)
    assert_unchanged()
    configuration = require(TorchSurrogate._external_configuration("model", model))
    comparison, _ = configuration
    assert_unchanged()
    for array in comparison["state"].values():
        array[...] = -123.0
    assert_unchanged()
