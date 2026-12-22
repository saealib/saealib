"""The values a component declares settable during a run."""

from __future__ import annotations

import gc
import pickle
import types
import weakref
from functools import cached_property, wraps
from typing import Any, cast

import pytest

from saealib.component import (
    Component,
    Position,
    build_from_spec,
    build_tree,
    capture_configuration,
    diagnostic_for,
    runtime_parameters,
    settable_parameters,
    updates,
)
from saealib.component._bindings import _BindingStore
from saealib.component.base import ComponentMeta
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.parameters import _CLASS_DECLARATIONS, _HandlerEntry
from saealib.diagnostics import (
    DIAGNOSTIC_CODES,
    DiagnosticCodeDescriptor,
    Severity,
)
from saealib.exceptions import ConfigurationError, ValidationError


class _ProblemDouble:
    direction = (-1.0,)
    n_obj = 1


@runtime_parameters("sigma")
class Leaf(Component):
    def __init__(self, sigma: float = 0.3) -> None:
        self.sigma = sigma


class PlainLeaf(Component):
    def __init__(self, sigma: float = 0.3) -> None:
        self.sigma = sigma


class Resizable(Component):
    def __init__(self, pop_size: int = 10) -> None:
        self.pop_size = pop_size
        self.weights = [1.0] * pop_size

    @updates("pop_size")
    def _resize(self, pop_size: int) -> None:
        self.pop_size = pop_size
        self.weights = [1.0] * pop_size


class PlainResizable(Component):
    def __init__(self, pop_size: int = 10) -> None:
        self.pop_size = pop_size
        self.weights = [1.0] * pop_size

    def _resize(self, pop_size: int) -> None:
        self.pop_size = pop_size
        self.weights = [1.0] * pop_size


class Pair(Component):
    def __init__(self, first: int = 1, second: int = 2) -> None:
        self.first = first
        self.second = second
        self.received: list[tuple[int, int]] = []

    @updates("first", "second")
    def _set_pair(self, first: int, second: int) -> None:
        self.received.append((first, second))
        self.first = first
        self.second = second


@runtime_parameters("values")
class HoldsList(Component):
    def __init__(self, values: list[int]) -> None:
        self.values = values


@runtime_parameters("total")
class Counted(Component):
    def __init__(self, start: int = 0) -> None:
        self.total = start


@runtime_parameters("sigma", "rate")
class Base(Component):
    def __init__(self, sigma: float = 0.3, rate: float = 1.0) -> None:
        self.sigma = sigma
        self.rate = rate


class HandledRate(Base):
    @updates("rate")
    def _set_rate(self, rate: float) -> None:
        self.rate = rate * 2


@runtime_parameters("rate")
class SimpleRate(Base):
    pass


class HandledSigma(Base):
    @updates("sigma")
    def _set_sigma(self, sigma: float) -> None:
        self.sigma = sigma * 2


@runtime_parameters("sigma")
class SimpleSigma(HandledSigma):
    pass


class ParentPair(Component):
    def __init__(self, x: int = 0, y: int = 0, z: int = 0) -> None:
        self.x = x
        self.y = y
        self.z = z

    @updates("x", "y")
    def _set_xy(self, x: int, y: int) -> None:
        self.x = x * 10
        self.y = y * 10


@runtime_parameters("x", "z")
class ChildSimple(ParentPair):
    pass


class ChildHandler(ParentPair):
    @updates("x")
    def _set_x(self, x: int) -> None:
        self.x = x * 100


class ParentFills(Component):
    def __init__(self) -> None:
        self.x = 0
        self.y = 0
        self.z = 0

    @updates("x", "y")
    def _set_xy(self, x: int, y: int) -> None:
        self.x = x
        self.y = x + 1


class ChildFills(ParentFills):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, int]] = []

    @updates("y", "z")
    def _set_yz(self, y: int, z: int) -> None:
        self.seen.append((y, z))
        self.y = y
        self.z = z


_ORDER: list[str] = []


class OrderedBase(Component):
    def __init__(self, value: int = 0) -> None:
        self.value = value
        self.other = 0

    @updates("value")
    def _set_value(self, value: int) -> None:
        _ORDER.append("base")
        self.value = value


class OrderedDerived(OrderedBase):
    @updates("other")
    def _set_other(self, other: int) -> None:
        _ORDER.append("derived")
        self.other = other


class Ordered(Component):
    def __init__(self) -> None:
        self.alpha = 0
        self.beta = 0

    @updates("beta")
    def _set_beta(self, beta: int) -> None:
        _ORDER.append("beta")
        self.beta = beta

    @updates("alpha")
    def _set_alpha(self, alpha: int) -> None:
        _ORDER.append("alpha")
        self.alpha = alpha


class Rejecting(Component):
    def __init__(self, value: int = 0) -> None:
        self.value = value

    @updates("value")
    def _set_value(self, value: int) -> None:
        raise ValidationError("the value was rejected")


class RejectingRecord(Component):
    def __init__(self, value: int = 0) -> None:
        self.value = value

    @updates("value")
    def _set_value(self, value: int) -> None:
        self.value = value
        raise ValidationError("the value was rejected")


class AppendingValues(Component):
    def __init__(self, values: list[int | str]) -> None:
        values.append("derived")
        self.values = values

    @updates("values")
    def _set_values(self, values: list[int | str]) -> None:
        values.append("derived")
        self.values = values


@runtime_parameters("callback")
class HoldsCallback(Component):
    def __init__(self, callback: Any) -> None:
        self.name = callback.__name__


@runtime_parameters("secondary")
class Nested(Component):
    def __init__(self, primary: int = 0, secondary: int = 0) -> None:
        self.primary = primary
        self.secondary = secondary

    @updates("primary")
    def _set_primary(self, primary: int) -> None:
        self.primary = primary
        self.set_params(secondary=primary * 2)


class Unpicklable:
    def __reduce__(self) -> Any:
        raise TypeError("this value cannot be pickled")


class HoldsValue(Component):
    def __init__(self, value: Any) -> None:
        self.name = type(value).__name__

    @updates("value")
    def _set_value(self, value: Any) -> None:
        self.name = type(value).__name__


@runtime_parameters("options")
class OptionsBase(Component):
    def __init__(self, options: int = 0) -> None:
        self.options = options


@runtime_parameters("rest")
class RestBase(Component):
    def __init__(self, rest: int = 0) -> None:
        self.rest = rest


class VariadicConstructor(Component):
    def __init__(self, **options: Any) -> None:
        self.options = options


@runtime_parameters("self")
class SelfValue(Component):
    def __init__(this, self: int = 0) -> None:  # noqa: N805
        this.self = self


class SelfHandler(Component):
    def __init__(this, self: int = 0) -> None:  # noqa: N805
        this.self = self

    @updates("self")
    def _set(this, self: int) -> None:  # noqa: N805
        this.self = self * 2


class DeclaredBranch(Component):
    def __init__(self, child: Component) -> None:
        self.child = child
        self.total = 0

    @updates("total")
    def _set_total(self, total: int) -> None:
        self.total = total


class PlainBranch(Component):
    def __init__(self, child: Component) -> None:
        self.child = child
        self.total = 0

    def _set_total(self, total: int) -> None:
        self.total = total


class AppliedWrites:
    """Notifier that executes each write at once and keeps its name."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def __call__(self, operation: Any) -> None:
        operation.apply()
        self.names.append(operation.name)


_STORES: list[_BindingStore] = []


@pytest.fixture(autouse=True)
def _close_bindings() -> Any:
    yield
    for store in _STORES:
        store.close()
    _STORES.clear()


def _bind(component: Component, notifier: Any = None) -> None:
    store = _BindingStore()
    store.bind(
        component, rng=object(), problem=_ProblemDouble(), on_external_write=notifier
    )
    _STORES.append(store)


def _capture(component: Component) -> Any:
    return capture_configuration(build_tree(component))


def _declaration_error(error: BaseException) -> ConfigurationError:
    if isinstance(error, ConfigurationError):
        return error
    assert isinstance(error, RuntimeError)
    cause = error.__cause__ or error.__context__
    assert isinstance(cause, ConfigurationError)
    return cause


def _temporary_class_using_super() -> tuple[weakref.ref[type[Component]], int]:
    class Parent(Component):
        def __init__(self) -> None:
            self.value = 0

    class Child(Parent):
        @updates("value")
        def _set(self, value: int) -> None:
            super().__setattr__("value", value)

    return weakref.ref(Child), id(Child)


def test_a_simple_declaration_assigns_the_new_value() -> None:
    component = Leaf(0.3)

    component.set_params(sigma=0.5)

    assert component.sigma == 0.5


def test_a_handler_receives_one_value() -> None:
    component = Resizable()

    component.set_params(pop_size=4)

    assert (component.pop_size, len(component.weights)) == (4, 4)


def test_a_handler_receives_several_values_in_one_call() -> None:
    component = Pair()

    component.set_params(first=3, second=4)

    assert component.received == [(3, 4)]
    assert (component.first, component.second) == (3, 4)


def test_a_handler_fills_a_declared_value_the_call_did_not_change() -> None:
    component = Pair()
    component.set_params(first=3, second=4)

    component.set_params(first=5)

    assert component.received == [(3, 4), (5, 4)]
    assert (component.first, component.second) == (5, 4)


def test_an_undeclared_name_rejects_the_call_before_any_write() -> None:
    component = Resizable()
    notifier = AppliedWrites()
    _bind(component, notifier)

    with pytest.raises(ConfigurationError) as info:
        component.set_params(pop_size=4, missing=1)

    assert info.value.code == "parameter_not_settable"
    assert "Resizable" in str(info.value)
    assert "missing" in str(info.value)
    assert "@runtime_parameters" in str(info.value)
    assert component.pop_size == 10
    assert component.weights == [1.0] * 10
    assert notifier.names == []


def test_a_name_the_call_does_not_declare_rejects_the_whole_call() -> None:
    component = Base()

    with pytest.raises(ConfigurationError):
        component.set_params(seed=3)

    assert component.sigma == 0.3
    assert component.rate == 1.0


@pytest.mark.parametrize("name", ["", "not a name", "class"])
def test_a_declared_name_must_be_a_python_identifier(name: str) -> None:
    with pytest.raises(ConfigurationError):
        runtime_parameters(name)(Leaf)


@pytest.mark.parametrize("name", ["rng", "problem", "seed", _CONSTRUCTION_KEY])
def test_a_reserved_name_cannot_be_declared(name: str) -> None:
    with pytest.raises(ConfigurationError) as info:
        runtime_parameters(name)

    assert info.value.code == "reserved_attribute"


@pytest.mark.parametrize("name", ["rng", "problem", "seed", _CONSTRUCTION_KEY])
def test_a_reserved_name_cannot_be_declared_by_a_handler(name: str) -> None:
    with pytest.raises(ConfigurationError):

        class Reserved(Component):
            @updates(name)
            def _set(self, **options: Any) -> None:
                self.options = options


def test_a_variadic_constructor_parameter_cannot_be_declared() -> None:
    with pytest.raises(ConfigurationError):

        @runtime_parameters("rest")
        class Variadic(Component):
            def __init__(self, *rest: int) -> None:
                self.rest = rest


def test_a_declaration_cannot_name_an_inherited_variadic_constructor_parameter() -> (
    None
):
    with pytest.raises(ConfigurationError):

        @runtime_parameters("options")
        class Child(VariadicConstructor):
            pass


def test_a_child_variadic_constructor_cannot_shadow_an_inherited_declaration() -> None:
    with pytest.raises(ConfigurationError, match="variadic constructor"):

        class Child(OptionsBase):
            def __init__(self, **options: Any) -> None:
                self.options = options


def test_a_child_star_constructor_cannot_shadow_a_parent_declaration() -> None:
    with pytest.raises(ConfigurationError, match="variadic constructor"):

        class Child(RestBase):
            def __init__(self, *rest: int) -> None:
                self.rest = rest


def test_a_handler_cannot_declare_its_variadic_parameter() -> None:
    with pytest.raises(ConfigurationError):

        class VariadicHandler(Component):
            @updates("pairs")
            def _set(self, **pairs: Any) -> None:
                self.pairs = pairs


def test_a_handler_must_accept_each_declared_name_as_a_keyword() -> None:
    with pytest.raises(ConfigurationError):

        class MissingParameter(Component):
            @updates("sigma")
            def _set(self) -> None: ...


def test_a_handler_with_a_required_extra_argument_is_rejected() -> None:
    def _set(self: Any, value: int, extra: int) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="does not fit its signature"):
        updates("value")(_set)


def test_a_handler_with_a_positional_only_name_is_rejected() -> None:
    def _set(self: Any, value: int, /) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="does not fit its signature"):
        updates("value")(_set)


def test_a_handler_name_that_collides_with_the_instance_argument_is_rejected() -> None:
    def _set(self: Any, **options: Any) -> None:
        self.value = options

    with pytest.raises(ConfigurationError, match="does not fit its signature"):
        updates("self")(_set)


def test_an_async_handler_is_rejected() -> None:
    async def _set(self: Any, value: int) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="synchronous"):
        updates("value")(_set)


def test_a_generator_handler_is_rejected() -> None:
    def _set(self: Any, value: int) -> Any:
        self.value = value
        yield value

    with pytest.raises(ConfigurationError, match="synchronous"):
        updates("value")(_set)


def test_an_async_generator_handler_is_rejected() -> None:
    async def _set(self: Any, value: int) -> Any:
        self.value = value
        yield value

    with pytest.raises(ConfigurationError, match="synchronous"):
        updates("value")(_set)


def _require_extra_keyword(function: Any) -> Any:
    @wraps(function)
    def wrapper(self: Any, value: int, *, extra: int) -> None:
        return function(self, value)

    return wrapper


def _sync_wrapper(function: Any) -> Any:
    @wraps(function)
    def wrapper(self: Any, value: int) -> Any:
        return function(self, value)

    return wrapper


def test_a_wrapped_handler_is_checked_with_the_outer_signature() -> None:
    def _set(self: Any, value: int) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="does not fit its signature"):
        updates("value")(_require_extra_keyword(_set))


def test_a_sync_wrapper_around_an_async_handler_is_rejected() -> None:
    async def _set(self: Any, value: int) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="synchronous"):
        updates("value")(_sync_wrapper(_set))


def test_a_sync_wrapper_around_a_generator_handler_is_rejected() -> None:
    def _set(self: Any, value: int) -> Any:
        self.value = value
        yield value

    with pytest.raises(ConfigurationError, match="synchronous"):
        updates("value")(_sync_wrapper(_set))


def test_a_name_declared_twice_by_one_call_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        runtime_parameters("sigma", "sigma")


def test_a_value_and_a_handler_cannot_declare_the_same_name() -> None:
    with pytest.raises(ConfigurationError):

        @runtime_parameters("value")
        class Duplicate(Component):
            def __init__(self) -> None:
                self.value = 0

            @updates("value")
            def _set(self, value: int) -> None:
                self.value = value


def test_two_handlers_cannot_declare_the_same_name() -> None:
    with pytest.raises(ConfigurationError):

        class Duplicate(Component):
            @updates("value")
            def _one(self, value: int) -> None:
                self.value = value

            @updates("value")
            def _two(self, value: int) -> None:
                self.value = value


def test_updates_on_a_class_using_the_component_metaclass_is_rejected() -> None:
    with pytest.raises(ConfigurationError) as info:

        class Plain(metaclass=ComponentMeta):
            @updates("value")
            def _set(self, value: int) -> None:
                self.value = value

    assert type(info.value) is ConfigurationError
    assert info.value.__cause__ is None


def test_updates_on_a_class_without_the_component_metaclass_is_rejected() -> None:
    declared = set(_CLASS_DECLARATIONS)

    with pytest.raises((ConfigurationError, RuntimeError)) as info:

        class Plain:
            @updates("value")
            def _set(self, value: int) -> None:
                self.value = value

    error = _declaration_error(info.value)
    assert "ComponentMeta" in str(error)
    assert set(_CLASS_DECLARATIONS) <= declared


@pytest.mark.parametrize("wrapper", ["staticmethod", "classmethod", "property"])
def test_a_descriptor_wrapped_handler_is_rejected(wrapper: str) -> None:
    def _set(self: Any, value: int) -> None:
        self.value = value

    marker = updates("value")(_set)
    wrapped = {
        "staticmethod": staticmethod(marker),
        "classmethod": classmethod(marker),
        "property": property(cast(Any, marker)),
    }[wrapper]

    with pytest.raises(ConfigurationError, match=wrapper):

        class Wrapped(Component):
            _set = cast(Any, wrapped)


def test_a_cached_property_wrapped_handler_is_rejected() -> None:
    def _set(self: Any, value: int) -> None:
        self.value = value

    wrapped = cached_property(cast(Any, updates("value")(_set)))

    with pytest.raises(ConfigurationError, match="cached_property"):

        class Wrapped(Component):
            _set = cast(Any, wrapped)


def test_a_handler_defined_outside_the_class_body_is_rejected() -> None:
    @updates("value")
    def outside(self: Any, value: int) -> None:
        self.value = value

    with pytest.raises(ConfigurationError, match="outside the class body"):

        class Outside(Component):
            _set = outside


def test_a_handler_from_another_module_with_the_same_qualname_is_rejected() -> None:
    foreign = types.ModuleType("test_foreign_handler_module")
    exec(
        "class SameName:\n    def handle(self, value):\n        self.value = value\n",
        foreign.__dict__,
    )
    namespace: dict[str, Any] = {
        "__name__": __name__,
        "Component": Component,
        "updates": updates,
        "foreign": foreign,
    }

    with pytest.raises(ConfigurationError, match="another module"):
        exec(
            "class SameName(Component):\n"
            "    handle = updates('value')(foreign.SameName.handle)\n",
            namespace,
        )


def test_updates_on_an_object_that_is_not_a_plain_function_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        updates("value")(cast(Any, staticmethod(lambda self, value: None)))


def test_runtime_parameters_on_a_non_component_class_is_rejected() -> None:
    class Plain:
        def __init__(self) -> None:
            self.value = 0

    with pytest.raises(ConfigurationError):
        runtime_parameters("value")(cast(Any, Plain))


def test_settable_parameters_merges_the_method_resolution_order() -> None:
    effective = settable_parameters(SimpleRate)

    assert dict(effective) == {"sigma": None, "rate": None}


def test_a_subclass_turns_a_parent_value_into_a_handler() -> None:
    assert settable_parameters(Base)["rate"] is None
    assert settable_parameters(HandledRate)["rate"] is HandledRate.__dict__["_set_rate"]

    component = HandledRate()
    component.set_params(rate=2.0)

    assert component.rate == 4.0


def test_a_subclass_turns_a_parent_handler_into_a_value() -> None:
    assert settable_parameters(HandledSigma)["sigma"] is not None
    assert settable_parameters(SimpleSigma)["sigma"] is None

    component = SimpleSigma()
    component.set_params(sigma=0.4)

    assert component.sigma == 0.4


def test_an_inherited_handler_receives_a_name_the_child_declares_again() -> None:
    component = ChildSimple()

    component.set_params(y=1, z=2)

    assert (component.x, component.y, component.z) == (0, 10, 2)


def test_a_child_value_and_a_parent_handler_change_in_one_call() -> None:
    component = ChildSimple()

    component.set_params(x=5, y=1, z=2)

    assert (component.x, component.y, component.z) == (50, 10, 2)


def test_a_child_handler_and_a_parent_handler_change_in_one_call() -> None:
    component = ChildHandler()

    component.set_params(x=1, y=2)

    assert (component.x, component.y) == (100, 20)


def test_a_later_handler_reads_a_filled_value_before_it_runs() -> None:
    component = ChildFills()

    component.set_params(x=1, z=2)

    assert component.seen == [(2, 2)]
    assert (component.x, component.y, component.z) == (1, 2, 2)


def test_settable_parameters_refuses_a_class_that_is_not_a_component() -> None:
    with pytest.raises(ValidationError):
        settable_parameters(cast(Any, object))


def test_the_registry_records_a_handler_by_its_method_name() -> None:
    declarations = _CLASS_DECLARATIONS[id(Resizable)][2]

    assert len(declarations) == 1
    assert isinstance(declarations[0], _HandlerEntry)
    assert declarations[0].method_name == "_resize"
    assert declarations[0].names == ("pop_size",)
    assert not hasattr(declarations[0], "function")


def test_a_declaration_leaves_the_class_namespace_unchanged() -> None:
    assert set(vars(Leaf)) == set(vars(PlainLeaf))
    assert set(vars(Resizable)) == set(vars(PlainResizable))
    assert type(vars(Resizable)["_resize"]) is types.FunctionType
    assert vars(Resizable)["_resize"].__name__ == "_resize"


def test_a_declaration_leaves_the_instance_dictionary_unchanged() -> None:
    declared = vars(Resizable())
    plain = vars(PlainResizable())

    assert declared == plain
    assert set(declared) == set(plain)


def test_tree_inference_is_unaffected_by_declarations() -> None:
    declared = build_tree(DeclaredBranch(Leaf()))
    plain = build_tree(PlainBranch(PlainLeaf()))

    assert [str(position) for position in declared] == [
        str(position) for position in plain
    ]
    assert declared.diagnostics == plain.diagnostics


def test_configuration_capture_is_unaffected_by_declarations() -> None:
    configuration = _capture(Leaf(0.4))

    entry = configuration[Position()]

    assert entry.parameters == {"sigma": 0.4}
    assert entry.unrecorded == ()
    assert configuration.diagnostics == ()


def test_a_write_inside_set_params_is_not_reported_as_external() -> None:
    component = Resizable()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.set_params(pop_size=4)

    assert (component.pop_size, len(component.weights)) == (4, 4)
    assert notifier.names == []


def test_set_params_updates_the_recorded_configuration() -> None:
    component = Leaf(0.3)
    before = _capture(component)

    component.set_params(sigma=0.5)

    after = _capture(component)
    assert after[Position()].parameters == {"sigma": 0.5}
    assert list(after[Position()].parameters) == ["sigma"]
    assert after.fingerprint() != before.fingerprint()


def test_a_recorded_value_is_copied_when_set_params_changes_it() -> None:
    component = HoldsList([1, 2])
    replacement = [3, 4]

    component.set_params(values=replacement)
    replacement.append(5)

    parameters = _capture(component)[Position()].parameters
    assert parameters["values"] == [3, 4]


def test_the_record_copies_the_input_before_the_handler_runs() -> None:
    component = AppendingValues([0])

    component.set_params(values=[1])

    assert component.values == [1, "derived"]
    configuration = _capture(component)
    assert configuration[Position()].parameters["values"] == [1]
    rebuilt = build_from_spec(configuration.to_spec())
    assert cast(Any, rebuilt).values == [1, "derived"]
    assert configuration.fingerprint() == _capture(rebuilt).fingerprint()


def test_a_nested_set_params_keeps_both_updated_arguments() -> None:
    component = Nested()

    component.set_params(primary=3)

    entry = _capture(component)[Position()]
    assert (component.primary, component.secondary) == (3, 6)
    assert entry.parameters == {"primary": 3, "secondary": 6}


def test_a_failed_handler_does_not_publish_the_new_record() -> None:
    component = RejectingRecord(1)
    before = _capture(component)

    with pytest.raises(ValidationError, match="the value was rejected"):
        component.set_params(value=2)

    after = _capture(component)
    assert component.value == 2
    assert after[Position()].parameters == {"value": 1}
    assert after.fingerprint() == before.fingerprint()


def test_a_pickled_argument_that_lost_its_value_is_recorded_when_set() -> None:
    def callback() -> None:
        return None

    component = pickle.loads(pickle.dumps(HoldsCallback(callback)))
    assert _capture(component)[Position()].unrecorded == ("callback",)

    component.set_params(callback=1.5)

    entry = _capture(component)[Position()]
    assert entry.unrecorded == ()
    assert entry.parameters["callback"] == 1.5


def test_a_filled_missing_argument_does_not_keep_its_old_type_name() -> None:
    def callback() -> None:
        return None

    component = pickle.loads(pickle.dumps(HoldsValue(callback)))
    entry = _capture(component)[Position()]
    assert entry.unrecorded == ("value",)
    assert entry.parameters["value"].type_name == "builtins.function"

    component.set_params(value=Unpicklable())
    restored = pickle.loads(pickle.dumps(component))

    entry = _capture(restored)[Position()]
    assert entry.unrecorded == ("value",)
    assert entry.parameters["value"].type_name.endswith("Unpicklable")


def test_a_declared_name_that_is_not_a_constructor_argument_is_not_recorded() -> None:
    component = Counted(3)

    component.set_params(total=7)

    entry = _capture(component)[Position()]
    assert component.total == 7
    assert entry.parameters == {"start": 3}


def test_handlers_run_in_class_body_declaration_order() -> None:
    _ORDER.clear()
    component = Ordered()

    component.set_params(alpha=1, beta=2)

    assert _ORDER == ["beta", "alpha"]
    assert (component.alpha, component.beta) == (1, 2)


def test_handlers_run_from_the_base_class_first() -> None:
    _ORDER.clear()
    component = OrderedDerived()

    component.set_params(value=1, other=2)

    assert _ORDER == ["base", "derived"]
    assert (component.value, component.other) == (1, 2)


def test_an_exception_from_a_handler_propagates_unchanged() -> None:
    component = Rejecting(0)

    with pytest.raises(ValidationError, match="the value was rejected"):
        component.set_params(value=1)

    assert component.value == 0


def test_a_name_self_can_be_declared_and_set() -> None:
    component = SelfValue()

    component.set_params(self=2)
    component.set_params(self=3)

    assert component.self == 3


def test_a_handler_can_receive_the_name_self() -> None:
    component = SelfHandler()

    component.set_params(self=2)

    assert component.self == 4


def test_the_diagnostic_offers_both_declaration_forms() -> None:
    position = Position().child_attribute("algorithm")

    diagnostic = diagnostic_for(Leaf, ("rate",), position)

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "parameter_not_settable"
    assert diagnostic.path == position
    assert '@runtime_parameters("rate")' in diagnostic.message
    assert any('@runtime_parameters("rate")' in text for text in diagnostic.resolutions)
    assert any('@updates("rate")' in text for text in diagnostic.resolutions)
    assert any("not allowed" in text for text in diagnostic.resolutions)
    assert any("ReplaceComponent" in text for text in diagnostic.resolutions)


@pytest.mark.parametrize(
    "name",
    ["rng", 'bad"name'],
    ids=["reserved", "invalid"],
)
def test_the_diagnostic_does_not_offer_a_decorator_for_a_blocked_name(
    name: str,
) -> None:
    diagnostic = diagnostic_for(Leaf, (name,), Position())
    texts = (diagnostic.message, *diagnostic.resolutions)

    assert all("@runtime_parameters" not in text for text in texts)
    assert all("@updates(" not in text for text in texts)
    assert any("ReplaceComponent" in text for text in diagnostic.resolutions)


def test_the_diagnostic_offers_only_the_declarable_names() -> None:
    diagnostic = diagnostic_for(Leaf, ("rate", "rng"), Position())

    assert '@runtime_parameters("rate")' in diagnostic.message
    assert '@updates("rate")' in diagnostic.message
    assert '@runtime_parameters("rate", "rng")' not in diagnostic.message
    assert "'rng' cannot be declared" in diagnostic.message


def test_the_diagnostic_reports_a_variadic_constructor_name() -> None:
    diagnostic = diagnostic_for(VariadicConstructor, ("options",), Position())

    assert "variadic constructor parameter" in diagnostic.message
    assert all(
        "@runtime_parameters" not in text
        for text in (diagnostic.message, *diagnostic.resolutions)
    )


def test_the_set_params_message_does_not_offer_a_reserved_decorator() -> None:
    component = Leaf()

    with pytest.raises(ConfigurationError) as info:
        component.set_params(rng=1)

    assert '@runtime_parameters("rng")' not in str(info.value)
    assert "reserves" in str(info.value)


def test_the_diagnostic_refuses_a_class_that_is_not_a_component() -> None:
    with pytest.raises(ValidationError):
        diagnostic_for(cast(Any, object), ("value",), Position())


def test_the_registered_code_is_an_error_that_names_the_declaration() -> None:
    descriptor = DIAGNOSTIC_CODES.get("parameter_not_settable")

    assert isinstance(descriptor, DiagnosticCodeDescriptor)
    assert descriptor.severity is Severity.ERROR
    assert "runtime_parameters" in (descriptor.resolution or "")
    assert "updates" in (descriptor.resolution or "")
    assert "ReplaceComponent" in (descriptor.resolution or "")


def test_a_collected_class_releases_its_declarations() -> None:
    class Temporary(Component):
        def __init__(self) -> None:
            self.value = 0

    temporary_id = id(Temporary)
    runtime_parameters("value")(Temporary)
    assert temporary_id in _CLASS_DECLARATIONS
    reference = weakref.ref(Temporary)

    del Temporary
    gc.collect()

    assert reference() is None
    assert temporary_id not in _CLASS_DECLARATIONS


def test_a_handler_using_super_does_not_keep_its_class_alive() -> None:
    reference, class_id = _temporary_class_using_super()
    gc.collect()

    assert reference() is None
    assert class_id not in _CLASS_DECLARATIONS
