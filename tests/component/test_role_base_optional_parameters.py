"""Only literal optional arguments on a role base are added to the role table."""

from __future__ import annotations

import pytest

from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError


def _fitter_role() -> Role:
    return Role(
        name="fitter",
        methods=(
            RoleMethod(
                name="fit",
                parameters=(ParameterSpec("data"),),
                returns="data",
            ),
        ),
    )


def test_a_non_function_role_base_method_is_refused() -> None:
    class CallableMethod:
        def __call__(self, data: object) -> object:
            return data

    class Base(Component):
        fit = CallableMethod()

    with pytest.raises(ConfigurationError) as raised:
        register_role(Base, _fitter_role())
    assert raised.value.code == "role_method_kind"
    assert "plain Python function" in str(raised.value)


def test_base_variadics_and_non_literal_defaults_are_not_role_parameters() -> None:
    class Base(Component):
        def fit(
            self,
            data: object,
            *extra: object,
            mode: object = object(),
        ) -> object:
            del extra, mode
            return data

    with pytest.raises(ConfigurationError) as raised:
        register_role(Base, _fitter_role())
    assert raised.value.code == "role_signature_mismatch"
    assert "adds parameter 'mode' that the role does not take" in str(raised.value)


def test_literal_optional_base_parameters_are_added_to_the_role() -> None:
    class Base(Component):
        def fit(self, data: object, mode: object = None) -> tuple[object, object]:
            return data, mode

    role = _fitter_role()
    registered = register_role(Base, role)
    assert registered is not role
    assert registered.methods[0].parameter_names == ("data", "mode")
    assert registered.methods[0].parameters[1].default is None

    class Child(Base):
        def fit(self, data: object) -> object:  # ty: ignore[incompatible-method-override]
            return data

    assert Child().fit(3) == 3
    assert Child().fit(3, mode="seen") == 3


def test_an_unreadable_base_signature_is_not_used_for_optional_parameters() -> None:
    class Base(Component):
        def fit(self, data: object) -> object:
            return data

    setattr(Base.fit, "__signature__", object())
    with pytest.raises(ConfigurationError) as raised:
        register_role(Base, _fitter_role())
    assert raised.value.code == "role_signature_mismatch"
    assert "explicit __signature__" in str(raised.value)
