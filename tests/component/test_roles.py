"""Roles carried by base classes, their overrides, and their registration."""

from __future__ import annotations

import abc
import gc
import threading
import weakref

import pytest

from saealib.component import (
    Component,
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
    role_method,
    roles_of,
)
from saealib.component.roles import _REGISTRATIONS, _role_and_method
from saealib.exceptions import ConfigurationError, ValidationError


def _role(name: str, *methods: RoleMethod) -> Role:
    return Role(name=name, methods=methods)


def _method(name: str, *parameters: ParameterSpec) -> RoleMethod:
    return RoleMethod(
        name=name, parameters=parameters, returns="a value for the caller"
    )


def _fitter_role() -> Role:
    return _role("fitter", _method("fit", ParameterSpec("data")))


def test_registering_a_role_binds_it_to_its_base_class() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = _role(
        "fitter",
        _method(
            "fit", ParameterSpec("features"), ParameterSpec("targets", default=None)
        ),
    )

    assert register_role(Fitter, role) is role
    assert roles_of(Fitter) == (role,)
    method = role_method(Fitter, "fit")
    assert method is not None
    assert method.parameter_names == ("features", "targets")
    assert method.parameters[1].has_default


def test_roles_resolve_through_bases_and_mixins() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    class Reader(Component):
        def read(self, data):
            return None

    fit_role = _role("fitter", _method("fit", ParameterSpec("data")))
    read_role = _role("reader", _method("read", ParameterSpec("data")))
    register_role(Fitter, fit_role)
    register_role(Reader, read_role)

    class Mixin:
        def helper(self):
            return None

    class Combined(Fitter, Reader, Mixin):
        pass

    class Mixed(Mixin, Fitter):
        pass

    assert roles_of(Combined) == (fit_role, read_role)
    assert roles_of(Mixed) == (fit_role,)
    assert role_method(Combined, "read") is read_role.methods[0]


def test_an_override_with_the_same_signature_is_accepted() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = _role(
        "fitter",
        _method(
            "fit", ParameterSpec("features"), ParameterSpec("targets", default=None)
        ),
    )
    register_role(Fitter, role)

    class Same(Fitter):
        def fit(self, features, targets=None):
            return None

    assert roles_of(Same) == (role,)


def test_an_override_may_add_a_defaulted_parameter() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = _role(
        "fitter",
        _method(
            "fit", ParameterSpec("features"), ParameterSpec("targets", default=None)
        ),
    )
    register_role(Fitter, role)

    class Extra(Fitter):
        def fit(self, features, targets=None, weights=None):
            return None

    assert roles_of(Extra) == (role,)


def test_an_override_may_add_defaulted_keyword_only_parameters() -> None:
    class Fitter(Component):
        def fit(self, features, *, targets=None):
            return None

    role = _role(
        "fitter",
        _method(
            "fit",
            ParameterSpec("features"),
            ParameterSpec("targets", kind=ParameterKind.KEYWORD_ONLY, default=None),
        ),
    )
    register_role(Fitter, role)

    class Extra(Fitter):
        def fit(self, features, *, targets=None, weights=None):
            return None

    assert roles_of(Extra) == (role,)


@pytest.mark.parametrize(
    "parameters",
    (
        (
            ("x", ParameterKind.POSITIONAL_ONLY),
            ("kw", ParameterKind.VAR_KEYWORD),
        ),
        (
            ("args", ParameterKind.VAR_POSITIONAL),
            ("x", ParameterKind.KEYWORD_ONLY),
        ),
        (
            ("args", ParameterKind.VAR_POSITIONAL),
            ("kw", ParameterKind.VAR_KEYWORD),
        ),
        (("kw", ParameterKind.VAR_KEYWORD),),
        (("values", ParameterKind.VAR_POSITIONAL),),
    ),
    ids=(
        "positional-only-with-var-keyword",
        "var-positional-with-keyword-only",
        "var-positional-and-var-keyword",
        "var-keyword-only",
        "var-positional-only",
    ),
)
def test_a_role_table_rejects_variadic_parameters(
    parameters: tuple[tuple[str, ParameterKind], ...],
) -> None:
    with pytest.raises(ValidationError):
        specs = tuple(ParameterSpec(name, kind=kind) for name, kind in parameters)
        RoleMethod(name="f", parameters=specs, returns="a value")


def test_an_override_without_a_receiver_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class NoReceiver(Fitter):
            def fit():  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_can_receive_the_receiver_with_var_positional() -> None:
    class Fitter(Component):
        def fit(self):
            return None

    role = _role("fitter", _method("fit"))
    register_role(Fitter, role)

    class VarPositional(Fitter):
        def fit(*args, **kwargs):
            return None

    assert roles_of(VarPositional) == (role,)


def test_an_override_that_absorbs_a_positional_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Absorbed(Fitter):
            def fit(*args, **kwargs):
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_absorbs_a_keyword_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, *, data):
            return None

    register_role(
        Fitter,
        _role(
            "fitter",
            _method("fit", ParameterSpec("data", kind=ParameterKind.KEYWORD_ONLY)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Absorbed(Fitter):
            def fit(self, **kwargs):
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_renames_a_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        _role(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Renamed(Fitter):
            def fit(self, data, surrogate=None):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_adds_a_required_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        _role(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Required(Fitter):
            def fit(self, data, model=None, *, weights):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_makes_a_parameter_positional_only_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        _role(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class PositionalOnly(Fitter):
            def fit(self, data, /, model=None):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_removes_a_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        _role(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Removed(Fitter):
            def fit(self, data):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_one_base_class_may_carry_two_roles_with_distinct_methods() -> None:
    class Operator(Component):
        def cross(self, parents):
            return None

        def mutate(self, parents):
            return None

    cross_role = _role("crossover", _method("cross", ParameterSpec("parents")))
    mutate_role = _role("mutation", _method("mutate", ParameterSpec("parents")))
    register_role(Operator, cross_role)
    register_role(Operator, mutate_role)

    class Child(Operator):
        def cross(self, parents):
            return None

        def mutate(self, parents):
            return None

    assert roles_of(Operator) == (cross_role, mutate_role)
    assert roles_of(Child) == (cross_role, mutate_role)


def test_the_same_role_may_be_registered_on_several_bases() -> None:
    class Left(Component):
        def fit(self, data):
            return None

    class Right(Component):
        def fit(self, data):
            return None

    role = _fitter_role()
    register_role(Left, role)
    register_role(Right, role)

    class Both(Left, Right):
        pass

    assert roles_of(Both) == (role,)
    assert _role_and_method(Both, "fit") == (role, role.methods[0])


def test_two_roles_that_define_the_same_method_name_are_rejected() -> None:
    class Left(Component):
        def transform(self, values):
            return None

    class Right(Component):
        def transform(self, values):
            return None

    register_role(Left, _role("left", _method("transform", ParameterSpec("values"))))
    register_role(Right, _role("right", _method("transform", ParameterSpec("values"))))

    with pytest.raises(ConfigurationError) as info:

        class Both(Left, Right):
            pass

    assert info.value.code == "role_conflict"


def test_registering_a_role_that_conflicts_with_an_inherited_role_is_rejected() -> None:
    class Base(Component):
        def fit(self, data):
            return None

    base_role = _fitter_role()
    register_role(Base, base_role)

    class Child(Base):
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Child, _role("child_fitter", _method("fit", ParameterSpec("data")))
        )

    assert info.value.code == "role_conflict"
    assert roles_of(Child) == (base_role,)


def test_registering_a_role_that_conflicts_with_a_subclass_role_is_rejected() -> None:
    class Base(Component):
        def fit(self, data):
            return None

    class Child(Base):
        def fit(self, data):
            return None

    register_role(Child, _role("fitter", _method("fit", ParameterSpec("data"))))

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Base, _role("other_fitter", _method("fit", ParameterSpec("data")))
        )

    assert info.value.code == "role_conflict"
    assert roles_of(Base) == ()


def test_concurrent_registrations_do_not_publish_conflicting_roles() -> None:
    class Left(Component):
        def fit(self, data):
            return None

    class Right(Component):
        def fit(self, data):
            return None

    class Both(Left, Right):
        pass

    left_role = _fitter_role()
    right_role = _role("other_fitter", _method("fit", ParameterSpec("data")))
    barrier = threading.Barrier(2)
    outcomes: list[BaseException | None] = []

    def register(base: type, role: Role) -> None:
        barrier.wait()
        try:
            register_role(base, role)
        except BaseException as error:
            outcomes.append(error)
        else:
            outcomes.append(None)

    threads = [
        threading.Thread(target=register, args=(Left, left_role)),
        threading.Thread(target=register, args=(Right, right_role)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes.count(None) == 1
    conflicts = [error for error in outcomes if isinstance(error, ConfigurationError)]
    assert len(conflicts) == 1
    assert conflicts[0].code == "role_conflict"
    assert len(roles_of(Both)) == 1


def test_a_role_rejected_at_class_creation_does_not_block_later_registrations() -> None:
    class Base(Component):
        def fit(self, data):
            return None

        def score(self, data):
            return None

        def predict(self, data):
            return None

    fit_role = _fitter_role()
    register_role(Base, fit_role)

    with pytest.raises(ConfigurationError) as info:

        class Rejected(Base):
            def fit(self, wrong):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"
    rejected = Base.__subclasses__()[-1]
    assert rejected in Base.__subclasses__()

    score_role = _role("scorer", _method("score", ParameterSpec("data")))
    register_role(Base, score_role)
    assert roles_of(Base) == (fit_role, score_role)

    del rejected
    gc.collect()

    predict_role = _role("predictor", _method("predict", ParameterSpec("data")))
    register_role(Base, predict_role)
    assert roles_of(Base) == (fit_role, score_role, predict_role)


def test_a_signature_diagnostic_reads_the_builtin_class_name() -> None:
    from saealib.component.base import ComponentMeta

    class NameMeta(ComponentMeta):
        @property
        def __name__(self):
            raise RuntimeError("the metaclass name must not run")

    class Base(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    register_role(Base, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Bad(Base):
            def fit(self, wrong):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_a_conflict_diagnostic_reads_the_builtin_class_name() -> None:
    from saealib.component.base import ComponentMeta

    class NameMeta(ComponentMeta):
        @property
        def __name__(self):
            raise RuntimeError("the metaclass name must not run")

    class Left(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    class Right(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    register_role(Left, _fitter_role())
    register_role(Right, _role("other_fitter", _method("fit", ParameterSpec("data"))))

    with pytest.raises(ConfigurationError) as info:

        class Both(Left, Right):
            pass

    assert info.value.code == "role_conflict"


def test_default_containers_that_are_subclasses_are_rejected() -> None:
    class TupleDefaults(tuple):
        calls = 0

        def __len__(self):
            type(self).calls += 1
            return super().__len__()

    class DictDefaults(dict):
        calls = 0

        def __contains__(self, key):
            type(self).calls += 1
            return super().__contains__(key)

    class Positional(Component):
        def fit(self, data=None):
            return None

    register_role(
        Positional,
        _role("fitter", _method("fit", ParameterSpec("data", default=None))),
    )

    def positional(self, data=None):
        return None

    positional.__defaults__ = TupleDefaults((None,))
    TupleDefaults.calls = 0

    with pytest.raises(ConfigurationError) as positional_info:

        class BadPositional(Positional):
            fit = positional

    assert positional_info.value.code == "role_signature_mismatch"
    assert TupleDefaults.calls == 0

    class Keyword(Component):
        def fit(self, *, data=None):
            return None

    register_role(
        Keyword,
        _role(
            "keyword_fitter",
            _method(
                "fit",
                ParameterSpec("data", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    def keyword(self, *, data=None):
        return None

    keyword.__kwdefaults__ = DictDefaults(data=None)
    DictDefaults.calls = 0

    with pytest.raises(ConfigurationError) as keyword_info:

        class BadKeyword(Keyword):
            fit = keyword

    assert keyword_info.value.code == "role_signature_mismatch"
    assert DictDefaults.calls == 0


def test_registering_a_role_rejects_a_conflict_in_an_existing_descendant() -> None:
    class Left(Component):
        def fit(self, data):
            return None

    class Right(Component):
        def fit(self, data):
            return None

    class Both(Left, Right):
        pass

    left_role = _fitter_role()
    register_role(Left, left_role)

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Right, _role("other_fitter", _method("fit", ParameterSpec("data")))
        )

    assert info.value.code == "role_conflict"
    assert roles_of(Left) == (left_role,)
    assert roles_of(Right) == ()
    assert roles_of(Both) == (left_role,)


def test_registering_a_role_rejects_a_base_with_a_wrong_signature() -> None:
    class Base(Component):
        def fit(self, wrong):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Base, _fitter_role())

    assert info.value.code == "role_signature_mismatch"
    assert roles_of(Base) == ()


def test_registering_a_role_rejects_an_existing_descendant_with_a_wrong_signature() -> (
    None
):
    class Base(Component):
        def fit(self, data):
            return None

    class Child(Base):
        def fit(self, wrong):  # ty: ignore[invalid-method-override]
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Base, _fitter_role())

    assert info.value.code == "role_signature_mismatch"
    assert roles_of(Base) == ()
    assert roles_of(Child) == ()


def test_looking_up_a_role_on_an_unregistered_class_reports_unknown_role() -> None:
    class Plain(Component):
        def fit(self, data):
            return None

    assert roles_of(Plain) == ()

    with pytest.raises(ConfigurationError) as info:
        role_method(Plain, "fit")

    assert info.value.code == "unknown_role"


def test_a_role_registered_for_a_mixin_applies_only_to_components() -> None:
    class Mixin:
        def fit(self, data):
            return None

    role = _fitter_role()
    register_role(Mixin, role)

    assert roles_of(Mixin) == ()
    assert role_method(Mixin, "fit") is None

    class NonComponent(Mixin):
        pass

    assert roles_of(NonComponent) == ()
    assert role_method(NonComponent, "fit") is None

    class Child(Mixin, Component):
        def fit(self, data):
            return None

    assert roles_of(Child) == (role,)

    with pytest.raises(ConfigurationError) as info:

        class Wrong(Mixin, Component):
            def fit(self, wrong):  # ty: ignore[invalid-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_methods_outside_the_role_table_are_free() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

        def helper(self, *args, **keywords):
            return None

    role = _fitter_role()
    register_role(Fitter, role)

    class Free(Fitter):
        def fit(self, data):
            return None

        def helper(self, value):
            return value

        def extra(self, *values):
            return values

    assert roles_of(Free) == (role,)


@pytest.mark.parametrize("name", ("__init__", "__repr__"))
def test_a_dunder_method_is_not_a_role_method(name: str) -> None:
    with pytest.raises(ValidationError):
        RoleMethod(name=name, parameters=(), returns="nothing")


def test_role_defaults_are_limited_to_literals_and_tuples() -> None:
    for value in (None, True, 3, 1.5, "value", (1, "value", (None, 1.5))):
        assert ParameterSpec("value", default=value).has_default

    class Marker:
        pass

    for value in (Marker, Marker(), [1], (1, Marker)):
        with pytest.raises(ValidationError):
            ParameterSpec("value", default=value)


def test_checking_an_override_runs_no_user_code() -> None:
    calls: list[str] = []

    class Fitter(Component):
        def fit(self, data):
            calls.append("base")
            return None

    register_role(Fitter, _fitter_role())

    class Override(Fitter):
        def fit(self, data):
            calls.append("override")
            return None

    class Inherited(Fitter):
        pass

    assert calls == []
    assert roles_of(Override) == roles_of(Inherited)


def test_a_subclass_hook_is_not_called_while_checking_a_role() -> None:
    calls: list[type] = []

    class Hook(abc.ABC):
        @classmethod
        def __subclasshook__(cls, candidate: type) -> bool:
            calls.append(candidate)
            return True

        def fit(self, wrong):
            return None

    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Combined(Hook, Fitter):  # ty: ignore[invalid-method-override]
            pass

    assert info.value.code == "role_signature_mismatch"
    assert calls == []


def test_an_override_with_an_explicit_signature_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    def disguised(self, data):
        return None

    vars(disguised)["__signature__"] = object()

    with pytest.raises(ConfigurationError) as info:

        class Bad(Fitter):
            fit = disguised

    assert info.value.code == "role_signature_mismatch"


@pytest.mark.parametrize("descriptor", (staticmethod, classmethod))
def test_a_wrapped_descriptor_must_hold_a_python_function(descriptor) -> None:
    class SignatureCallable:
        calls = 0

        @property
        def __signature__(self):
            type(self).calls += 1
            raise AssertionError("the signature property must not run")

        def __call__(self, *args, **kwargs):
            return None

    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())
    callable_object = SignatureCallable()

    with pytest.raises(ConfigurationError) as info:

        class Bad(Fitter):
            fit = descriptor(callable_object)

    assert info.value.code == "role_signature_mismatch"
    assert callable_object.calls == 0


def test_role_lookup_does_not_read_blocked_metaclass_attributes() -> None:
    from saealib.component.base import ComponentMeta

    class BlockingMeta(ComponentMeta):
        blocking = False

        def __getattribute__(self, name):
            if BlockingMeta.blocking and name in (
                "__mro__",
                "__dict__",
                "__subclasses__",
            ):
                raise AssertionError("the metaclass attribute must not run")
            return super().__getattribute__(name)

    class Base(Component, metaclass=BlockingMeta):
        def fit(self, data):
            return None

    class Child(Base):
        pass

    BlockingMeta.blocking = True
    role = _fitter_role()
    assert roles_of(Child) == ()
    register_role(Base, role)
    assert roles_of(Child) == (role,)


def test_the_internal_lookup_returns_the_role_with_its_method() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

        def helper(self):
            return None

    role = _fitter_role()
    register_role(Fitter, role)

    assert _role_and_method(Fitter, "fit") == (role, role.methods[0])
    assert _role_and_method(Fitter, "helper") is None


def test_the_registry_holds_a_temporary_class_weakly() -> None:
    class Temporary(Component):
        def fit(self, data):
            return None

    role = _role("temporary_fitter", _method("fit", ParameterSpec("data")))
    register_role(Temporary, role)
    identifier = id(Temporary)
    reference = weakref.ref(Temporary)
    assert identifier in _REGISTRATIONS

    del Temporary
    gc.collect()

    assert reference() is None
    assert identifier not in _REGISTRATIONS
