"""Roles carried by component classes, their overrides, and their registration."""

from __future__ import annotations

import abc
import gc
import threading
import weakref
from typing import Any

import numpy as np
import pytest
from _support.component_doubles import role_with_methods

from saealib import Optimizer
from saealib.acquisition import AcquisitionFunction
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
from saealib.initializer import Initializer
from saealib.strategy import OptimizationStrategy
from saealib.surrogate.manager import SurrogateManager


def _method(name: str, *parameters: ParameterSpec) -> RoleMethod:
    return RoleMethod(
        name=name, parameters=parameters, returns="a value for the caller"
    )


def _fitter_role() -> Role:
    return role_with_methods("fitter", _method("fit", ParameterSpec("data")))


_ROLE_BASES = {
    "optimizer": (
        Optimizer,
        "propose",
        "self, population, archive, pareto_archive",
        "limit",
        "",
    ),
    "strategy": (
        OptimizationStrategy,
        "propose",
        "self, population, archive",
        "limit, comparator=None",
        "",
    ),
    "acquisition": (
        AcquisitionFunction,
        "evaluate",
        "self, candidates_x, prediction, archive, rng=None",
        "prepared=None",
        "    reads = ()\n    requires_uncertainty = False\n",
    ),
    "surrogate_manager": (
        SurrogateManager,
        "fit",
        "self, archive",
        "population=None, comparator=None, feature_encoder=None",
        "",
    ),
    "initializer": (
        Initializer,
        "initial_candidates",
        "self, population, archive",
        "limit",
        "",
    ),
}


def _class_with_progress(role: str, *, defaulted: bool, keyword_only: bool) -> type:
    base, method, positional, keyword, declarations = _ROLE_BASES[role]
    progress = "progress=None" if defaulted else "progress"
    if keyword_only:
        parameters = f"{positional}, *, {progress}, {keyword}"
    else:
        parameters = f"{positional}, {progress}, *, {keyword}"
    source = (
        f"class WithProgress({base.__name__}):\n"
        f"{declarations}"
        f"    def {method}({parameters}):\n"
        "        return None\n"
    )
    namespace = {base.__name__: base}
    exec(source, namespace)
    return namespace["WithProgress"]


_PROGRESS_CASES = [
    (role, defaulted, keyword_only)
    for role in (
        "optimizer",
        "strategy",
        "acquisition",
        "surrogate_manager",
        "initializer",
    )
    for defaulted in (False, True)
    for keyword_only in (False, True)
    # Acquisition's last positional role parameter has a default, so it cannot
    # be followed by a required positional parameter.
    if not (role == "acquisition" and not keyword_only and not defaulted)
]


@pytest.mark.parametrize(
    ("role", "defaulted", "keyword_only"),
    _PROGRESS_CASES,
    ids=[
        f"{role}-{'required' if not defaulted else 'defaulted'}-"
        f"{'positional' if not keyword_only else 'keyword'}"
        for role, defaulted, keyword_only in _PROGRESS_CASES
    ],
)
def test_a_progress_parameter_on_a_role_override_is_refused(
    role: str, defaulted: bool, keyword_only: bool
) -> None:
    with pytest.raises(ConfigurationError) as refused:
        _class_with_progress(role, defaulted=defaulted, keyword_only=keyword_only)
    assert refused.value.code == "role_signature_mismatch"
    message = str(refused.value)
    assert "adds parameter 'progress'" in message
    assert "no longer passes it" in message
    assert "self.progress" in message


@pytest.mark.parametrize("role", tuple(_ROLE_BASES))
def test_a_progress_parameter_between_role_parameters_prefers_self_progress(
    role: str,
) -> None:
    base, method, positional, keyword, declarations = _ROLE_BASES[role]
    parts = positional.split(", ")
    parameters = ", ".join((parts[0], parts[1], "progress", *parts[2:]))
    if keyword:
        parameters += f", *, {keyword}"
    source = (
        f"class WithProgress({base.__name__}):\n"
        f"{declarations}"
        f"    def {method}({parameters}):\n"
        "        return None\n"
    )
    namespace = {base.__name__: base}
    with pytest.raises(ConfigurationError) as refused:
        exec(source, namespace)
    assert refused.value.code == "role_signature_mismatch"
    message = str(refused.value)
    assert "adds parameter 'progress'" in message
    assert "no longer passes it" in message
    assert "self.progress" in message
    assert "moves parameter" not in message


def test_a_keyword_variadic_parameter_named_progress_is_not_refused() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    class Extra(Fitter):
        def fit(self, data, **progress):
            return None

    assert [role.name for role in roles_of(Extra)] == ["fitter"]


def test_a_role_that_declares_progress_accepts_an_override_with_progress() -> None:
    class Fitter(Component):
        def fit(self, progress):
            return progress

    role = role_with_methods("fitter", _method("fit", ParameterSpec("progress")))
    register_role(Fitter, role)

    class Same(Fitter):
        def fit(self, progress):
            return progress

    assert roles_of(Same) == (role,)
    assert Same().fit(2) == 2


def test_a_progress_parameter_without_the_role_is_not_refused() -> None:
    class Plain(Component):
        def evaluate(self, value, *, progress=None):
            return value

    assert roles_of(Plain) == ()


def test_registering_a_role_binds_it_to_its_base_class() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = role_with_methods(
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


def test_roles_resolve_through_component_bases() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    class Reader(Component):
        def read(self, data):
            return None

    fit_role = role_with_methods("fitter", _method("fit", ParameterSpec("data")))
    read_role = role_with_methods("reader", _method("read", ParameterSpec("data")))
    register_role(Fitter, fit_role)
    register_role(Reader, read_role)

    class Helper:
        def helper(self):
            return None

    class Combined(Fitter, Reader, Helper):
        pass

    class Mixed(Helper, Fitter):
        pass

    assert roles_of(Combined) == (fit_role, read_role)
    assert roles_of(Mixed) == (fit_role,)
    assert role_method(Combined, "read") is read_role.methods[0]


def test_an_override_with_the_same_signature_is_accepted() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = role_with_methods(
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


def test_an_override_may_not_add_an_unknown_defaulted_parameter() -> None:
    class Fitter(Component):
        def fit(self, features, targets=None):
            return None

    role = role_with_methods(
        "fitter",
        _method(
            "fit", ParameterSpec("features"), ParameterSpec("targets", default=None)
        ),
    )
    register_role(Fitter, role)

    with pytest.raises(ConfigurationError) as refused:

        class Extra(Fitter):
            def fit(self, features, targets=None, weights=None):
                return None

    assert refused.value.code == "role_signature_mismatch"
    assert "weights" in str(refused.value)


def test_an_override_may_not_add_unknown_keyword_only_parameters() -> None:
    class Fitter(Component):
        def fit(self, features, *, targets=None):
            return None

    role = role_with_methods(
        "fitter",
        _method(
            "fit",
            ParameterSpec("features"),
            ParameterSpec("targets", kind=ParameterKind.KEYWORD_ONLY, default=None),
        ),
    )
    register_role(Fitter, role)

    with pytest.raises(ConfigurationError) as refused:

        class Extra(Fitter):
            def fit(self, features, *, targets=None, weights=None):
                return None

    assert refused.value.code == "role_signature_mismatch"
    assert "weights" in str(refused.value)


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
            def fit():  # ty: ignore[incompatible-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_can_receive_the_receiver_with_var_positional() -> None:
    class Fitter(Component):
        def fit(self):
            return None

    role = role_with_methods("fitter", _method("fit"))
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
        role_with_methods(
            "fitter",
            _method("fit", ParameterSpec("data", kind=ParameterKind.KEYWORD_ONLY)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Absorbed(Fitter):
            def fit(self, **kwargs):
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_may_absorb_a_keyword_only_role_parameter_with_a_default() -> None:
    class Fitter(Component):
        def fit(self, data, *, weight=None):
            return data

    role = role_with_methods(
        "fitter",
        _method(
            "fit",
            ParameterSpec("data"),
            ParameterSpec("weight", kind=ParameterKind.KEYWORD_ONLY, default=None),
        ),
    )
    register_role(Fitter, role)

    class Absorbed(Fitter):
        def fit(self, data, **options):
            return data, options

    assert roles_of(Absorbed) == (role,)
    fitter = Absorbed()

    assert fitter.fit(1) == (1, {})
    assert fitter.fit(2, weight=3.0) == (2, {"weight": 3.0})


def test_an_override_with_var_keyword_cannot_absorb_a_required_parameter() -> None:
    class Fitter(Component):
        def fit(self, data, *, weight=None):
            return data

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method(
                "fit",
                ParameterSpec("data"),
                ParameterSpec("weight", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Absorbed(Fitter):
            def fit(self, **options):  # ty: ignore[incompatible-method-override]
                return options

    assert info.value.code == "role_signature_mismatch"
    assert "'data'" in str(info.value)


def test_a_receiver_named_after_an_absorbed_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, *, weight=None):
            return weight

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method(
                "fit",
                ParameterSpec("weight", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Collides(Fitter):
            def fit(weight, **options):  # noqa: N805
                return options

    assert info.value.code == "role_signature_mismatch"
    assert "'weight'" in str(info.value)
    assert "receiver" in str(info.value)


def test_a_variadic_receiver_named_after_a_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, *, weight=None):
            return weight

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method(
                "fit",
                ParameterSpec("weight", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Collides(Fitter):
            def fit(*weight, **options):
                return options

    assert info.value.code == "role_signature_mismatch"
    assert "'weight'" in str(info.value)


def test_an_override_that_renames_a_role_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Renamed(Fitter):
            def fit(self, data, surrogate=None):  # ty: ignore[lost-keyword-for-regular-parameter]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_adds_a_required_parameter_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class Required(Fitter):
            def fit(self, data, model=None, *, weights):  # ty: ignore[incompatible-method-override]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_that_makes_a_parameter_positional_only_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return None

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
        ),
    )

    with pytest.raises(ConfigurationError) as info:

        class PositionalOnly(Fitter):
            def fit(self, data, /, model=None):  # ty: ignore[lost-keyword-for-regular-parameter]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_an_override_may_omit_an_optional_role_parameter() -> None:
    class Fitter(Component):
        def fit(self, data, model=None):
            return data

    role = role_with_methods(
        "fitter",
        _method("fit", ParameterSpec("data"), ParameterSpec("model", default=None)),
    )
    register_role(Fitter, role)

    class Removed(Fitter):
        def fit(self, data):  # ty: ignore[incompatible-method-override]
            return data

    assert roles_of(Removed) == (role,)
    assert Removed().fit(3) == 3


def test_one_base_class_may_carry_two_roles_with_distinct_methods() -> None:
    class Operator(Component):
        def cross(self, parents):
            return None

        def mutate(self, parents):
            return None

    cross_role = role_with_methods(
        "crossover", _method("cross", ParameterSpec("parents"))
    )
    mutate_role = role_with_methods(
        "mutation", _method("mutate", ParameterSpec("parents"))
    )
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

    register_role(
        Left, role_with_methods("left", _method("transform", ParameterSpec("values")))
    )
    register_role(
        Right, role_with_methods("right", _method("transform", ParameterSpec("values")))
    )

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
            Child,
            role_with_methods("child_fitter", _method("fit", ParameterSpec("data"))),
        )

    assert info.value.code == "role_conflict"
    assert roles_of(Child) == (base_role,)


def test_registering_a_role_after_a_subclass_exists_is_rejected() -> None:
    class Base(Component):
        def fit(self, data):
            return None

    class Child(Base):
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Base, _fitter_role())

    assert info.value.code == "role_has_descendants"
    assert roles_of(Base) == ()
    assert roles_of(Child) == ()


def test_concurrent_registrations_publish_one_role_per_class() -> None:
    class Left(Component):
        def fit(self, data):
            return None

    class Right(Component):
        def fit(self, data):
            return None

    left_role = _fitter_role()
    right_role = role_with_methods(
        "other_fitter", _method("fit", ParameterSpec("data"))
    )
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

    assert outcomes.count(None) == 2
    assert roles_of(Left) == (left_role,)
    assert roles_of(Right) == (right_role,)

    with pytest.raises(ConfigurationError) as info:

        class Both(Left, Right):
            pass

    assert info.value.code == "role_conflict"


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
            def fit(self, wrong):  # ty: ignore[lost-keyword-for-regular-parameter]
                return None

    assert info.value.code == "role_signature_mismatch"
    rejected = Base.__subclasses__()[-1]
    assert rejected in Base.__subclasses__()

    score_role = role_with_methods("scorer", _method("score", ParameterSpec("data")))
    register_role(Base, score_role)
    assert roles_of(Base) == (fit_role, score_role)

    del rejected
    gc.collect()

    predict_role = role_with_methods(
        "predictor", _method("predict", ParameterSpec("data"))
    )
    register_role(Base, predict_role)
    assert roles_of(Base) == (fit_role, score_role, predict_role)


def test_a_signature_diagnostic_reads_the_builtin_class_name() -> None:
    from saealib.component.base import ComponentMeta

    class NameMeta(ComponentMeta):
        def __getattribute__(self, name: str) -> Any:
            if name == "__name__":
                raise RuntimeError("the metaclass name must not run")
            return super().__getattribute__(name)

    class Base(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    register_role(Base, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Bad(Base):
            def fit(self, wrong):  # ty: ignore[lost-keyword-for-regular-parameter]
                return None

    assert info.value.code == "role_signature_mismatch"


def test_a_conflict_diagnostic_reads_the_builtin_class_name() -> None:
    from saealib.component.base import ComponentMeta

    class NameMeta(ComponentMeta):
        def __getattribute__(self, name: str) -> Any:
            if name == "__name__":
                raise RuntimeError("the metaclass name must not run")
            return super().__getattribute__(name)

    class Left(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    class Right(Component, metaclass=NameMeta):
        def fit(self, data):
            return None

    register_role(Left, _fitter_role())
    register_role(
        Right, role_with_methods("other_fitter", _method("fit", ParameterSpec("data")))
    )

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
        role_with_methods(
            "fitter", _method("fit", ParameterSpec("data", default=None))
        ),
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
        role_with_methods(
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


def test_registering_a_role_rejects_a_base_with_an_existing_descendant() -> None:
    class Left(Component):
        def fit(self, data):
            return None

    class Right(Component):
        def fit(self, data):
            return None

    left_role = _fitter_role()
    register_role(Left, left_role)

    class Both(Left, Right):
        pass

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Right,
            role_with_methods("other_fitter", _method("fit", ParameterSpec("data"))),
        )

    assert info.value.code == "role_has_descendants"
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


def test_registering_a_role_rejects_a_base_that_already_has_a_descendant() -> None:
    class Base(Component):
        def fit(self, data):
            return None

    class Child(Base):
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Base, _fitter_role())

    assert info.value.code == "role_has_descendants"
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


def test_a_role_cannot_be_registered_for_a_mixin() -> None:
    class Mixin:
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Mixin, _fitter_role())

    assert info.value.code == "role_base_not_component"
    assert roles_of(Mixin) == ()
    assert role_method(Mixin, "fit") is None


def test_a_role_cannot_be_registered_for_the_component_base() -> None:
    with pytest.raises(ConfigurationError) as info:
        register_role(Component, _fitter_role())

    assert info.value.code == "role_base_not_component"


def test_a_role_method_declared_by_a_mixin_is_rejected() -> None:
    class Shared:
        def fit(self, data):
            return None

    class Child(Shared, Component):
        pass

    with pytest.raises(ConfigurationError) as info:
        register_role(Child, _fitter_role())

    assert info.value.code == "role_definition_location"
    assert "call super()" in str(info.value)
    assert roles_of(Child) == ()


def test_a_role_method_declared_by_a_component_without_the_role_is_rejected() -> None:
    class Plain(Component):
        def fit(self, data):
            return None

    class Child(Plain):
        pass

    with pytest.raises(ConfigurationError) as info:
        register_role(Child, _fitter_role())

    assert info.value.code == "role_definition_location"
    assert roles_of(Child) == ()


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

        def fit(self, data):
            return None

    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Combined(Hook, Fitter):
            pass

    assert info.value.code == "role_definition_location"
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
def test_a_role_method_must_be_an_instance_method(descriptor) -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    with pytest.raises(ConfigurationError) as info:

        class Bad(Fitter):
            fit = descriptor(lambda data: None)

    assert info.value.code == "role_method_kind"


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

    role = _fitter_role()
    register_role(Base, role)

    class Child(Base):
        pass

    BlockingMeta.blocking = True

    assert roles_of(Base) == (role,)
    assert roles_of(Child) == (role,)
    assert role_method(Child, "fit") is role.methods[0]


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

    role = role_with_methods("temporary_fitter", _method("fit", ParameterSpec("data")))
    register_role(Temporary, role)
    identifier = id(Temporary)
    reference = weakref.ref(Temporary)
    assert identifier in _REGISTRATIONS

    del Temporary
    gc.collect()

    assert reference() is None
    assert identifier not in _REGISTRATIONS


def test_a_role_method_declared_by_a_mixin_is_rejected_at_class_creation() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    class Shared:
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:

        class Child(Shared, Fitter):
            pass

    assert info.value.code == "role_definition_location"
    assert "call super()" in str(info.value)


def test_a_role_method_declared_by_an_earlier_component_base_is_rejected() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    class Plain(Component):
        def fit(self, data):
            return None

    with pytest.raises(ConfigurationError) as info:

        class Child(Plain, Fitter):
            pass

    assert info.value.code == "role_definition_location"


@pytest.mark.parametrize("descriptor", (staticmethod, classmethod))
def test_a_class_method_or_static_method_role_is_rejected_at_registration(
    descriptor,
) -> None:
    class Fitter(Component):
        fit = descriptor(lambda data: None)

    with pytest.raises(ConfigurationError) as info:
        register_role(Fitter, _fitter_role())

    assert info.value.code == "role_method_kind"
    assert roles_of(Fitter) == ()


def test_a_role_method_cannot_default_a_parameter_to_a_population() -> None:
    from saealib.population import Population, PopulationAttribute

    population = Population([PopulationAttribute("id", np.int64, (), -1)], 1)

    class Fitter(Component):
        def fit(self, data=population):
            return None

    with pytest.raises(ConfigurationError) as info:
        register_role(Fitter, _fitter_role())

    assert info.value.code == "role_default_population"
    assert "data" in str(info.value)
    assert roles_of(Fitter) == ()


def test_an_abstract_role_method_still_blocks_instantiation() -> None:
    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())

    class Abstract(Fitter):
        @abc.abstractmethod
        def fit(self, data):
            return None

    assert "fit" in Abstract.__abstractmethods__
    with pytest.raises(TypeError):
        Abstract()  # ty: ignore[abstract-class-instantiation]


def test_a_failed_wrapper_installation_publishes_no_role() -> None:
    class FrozenMeta(type(Component)):
        def __setattr__(cls, name, value):
            if name == "fit":
                raise AttributeError("class attributes are frozen")
            super().__setattr__(name, value)

    class Fitter(Component, metaclass=FrozenMeta):
        def fit(self, data):
            return None

    original = Fitter.__dict__["fit"]
    role = _fitter_role()

    with pytest.raises(ConfigurationError) as info:
        register_role(Fitter, role)

    assert info.value.code == "role_install_failed"
    assert roles_of(Fitter) == ()
    assert Fitter.__dict__["fit"] is original
    assert id(Fitter) not in _REGISTRATIONS


def test_a_class_capturing_role_method_is_still_collected() -> None:
    def local() -> weakref.ref[type]:
        class Temporary(Component):
            def fit(self, data):
                return __class__

        register_role(Temporary, _fitter_role())
        return weakref.ref(Temporary)

    reference = local()
    gc.collect()

    assert reference() is None


def test_an_override_cannot_default_a_parameter_to_a_population() -> None:
    from saealib.population import Population, PopulationAttribute

    class Fitter(Component):
        def fit(self, data):
            return None

    register_role(Fitter, _fitter_role())
    population = Population([PopulationAttribute("id", np.int64, (), -1)], 1)

    with pytest.raises(ConfigurationError) as info:

        class Defaulted(Fitter):
            def fit(self, data=population):
                return data

    assert info.value.code == "role_default_population"


def test_a_failed_wrapper_installation_restores_earlier_wrappers() -> None:
    class FrozenMeta(type(Component)):
        def __setattr__(cls, name, value):
            if name == "score":
                raise AttributeError("class attributes are frozen")
            super().__setattr__(name, value)

    class Operator(Component, metaclass=FrozenMeta):
        def cross(self, parents):
            return parents

        def score(self, parents):
            return parents

    role = role_with_methods(
        "operator",
        _method("cross", ParameterSpec("parents")),
        _method("score", ParameterSpec("parents")),
    )
    cross_before = Operator.__dict__["cross"]
    score_before = Operator.__dict__["score"]

    with pytest.raises(ConfigurationError) as info:
        register_role(Operator, role)

    assert info.value.code == "role_install_failed"
    assert Operator.__dict__["cross"] is cross_before
    assert Operator.__dict__["score"] is score_before
    assert roles_of(Operator) == ()


def test_a_wrapper_of_another_method_cannot_alias_a_role_method() -> None:
    class Operator(Component):
        def ask(self, data):
            return ("ask", data)

        def tell(self, data):
            return ("tell", data)

    register_role(
        Operator, role_with_methods("asker", _method("ask", ParameterSpec("data")))
    )
    register_role(
        Operator, role_with_methods("teller", _method("tell", ParameterSpec("data")))
    )

    with pytest.raises(ConfigurationError) as info:

        class Aliased(Operator):
            tell = Operator.__dict__["ask"]

    assert info.value.code == "role_definition_location"
    assert "asker" in str(info.value)


def test_a_wrapper_of_another_role_cannot_be_registered_as_a_role_method() -> None:
    class Ask(Component):
        def ask(self, data):
            return data

    register_role(
        Ask, role_with_methods("asker", _method("ask", ParameterSpec("data")))
    )

    class Step(Component):
        step = Ask.__dict__["ask"]

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Step, role_with_methods("stepper", _method("step", ParameterSpec("data")))
        )

    assert info.value.code == "role_definition_location"
    assert roles_of(Step) == ()


def test_a_wrapper_of_another_role_on_a_mixin_is_rejected() -> None:
    class Ask(Component):
        def ask(self, data):
            return data

    register_role(
        Ask, role_with_methods("asker", _method("ask", ParameterSpec("data")))
    )

    class Mixin:
        step = Ask.__dict__["ask"]

    class Stepper(Component):
        def step(self, data):
            return data

    register_role(
        Stepper, role_with_methods("stepper", _method("step", ParameterSpec("data")))
    )

    with pytest.raises(ConfigurationError) as info:

        class Child(Mixin, Stepper):
            pass

    assert info.value.code == "role_definition_location"


def test_a_keyword_only_population_default_is_rejected() -> None:
    from saealib.population import Population, PopulationAttribute

    population = Population([PopulationAttribute("id", np.int64, (), -1)], 1)

    class Fitter(Component):
        def fit(self, *, data=population):
            return data

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Fitter,
            role_with_methods(
                "fitter",
                _method(
                    "fit",
                    ParameterSpec("data", kind=ParameterKind.KEYWORD_ONLY),
                ),
            ),
        )

    assert info.value.code == "role_default_population"
    assert "data" in str(info.value)
