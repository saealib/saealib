"""External construction values: comparison in the fingerprint and spec rebuild."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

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
