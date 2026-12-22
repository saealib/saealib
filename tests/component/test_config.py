"""The captured construction configuration, its fingerprint, and its spec export."""

from __future__ import annotations

import copy
import enum
import pickle
import struct
import threading
from typing import Any, ClassVar, cast

import numpy as np
import pytest

from saealib.component import (
    Component,
    ComponentReference,
    Configuration,
    Position,
    UnrecordedValue,
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.component._bindings import _BindingStore
from saealib.component.config import _CONSTRUCTION_KEY, _rebuild_construction
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import Optimizer
from saealib.problem import Problem


class _ProblemDouble:
    direction = (-1.0,)
    n_obj = 1


class Leaf(Component):
    def __init__(self, label: str = "leaf") -> None:
        self.label = label


class Other(Component):
    def __init__(self, label: str = "leaf") -> None:
        self.label = label


class Inherited(Leaf):
    pass


class Branch(Component):
    def __init__(self, child: Component, size: int = 1) -> None:
        self.child = child
        self.size = size


class Group(Component):
    def __init__(self, members: dict[str, Component], first: Component) -> None:
        self.members = dict(members)
        self.first = first


class Variadic(Component):
    def __init__(
        self, first: int, *rest: int, scale: float = 1.0, **options: Any
    ) -> None:
        self.first = first
        self.rest = rest
        self.scale = scale
        self.options = options


class PositionalOnly(Component):
    def __init__(self, value: int, /, *, flag: bool = True) -> None:
        self.value = value
        self.flag = flag


class Mutable(Component):
    def __init__(self, values: list[int]) -> None:
        self.values = values


class Value(Component):
    def __init__(self, value: Any) -> None:
        self.value = value


class Choice(enum.Enum):
    SMALL = 1
    LARGE = 2


class Detailed(Component):
    def __init__(
        self,
        child: Component,
        items: tuple[Any, ...] = (1, "two"),
        mask: bool = True,
        weight: float = -0.0,
        blob: bytes = b"raw",
        choice: Choice = Choice.SMALL,
        kind: type = Leaf,
        ratio: np.float64 = np.float64(0.25),
    ) -> None:
        self.child = child
        self.items = items
        self.mask = mask
        self.weight = weight
        self.blob = blob
        self.choice = choice
        self.kind = kind
        self.ratio = ratio


class WithoutInit(Component):
    pass


class KeywordOnlyCls(Component):
    def __init__(self, *, cls: int) -> None:
        self.value = cls


class StarArguments(Component):
    def __init__(*args: Any) -> None:
        args[0].count = len(args) - 1


class Arrayed(Component):
    def __init__(self, values: Any, mask: Any = None) -> None:
        self.values = values
        self.mask = mask


class Summed(Component):
    def __init__(self, values: list[int]) -> None:
        self.total = sum(values)


class Appending(Component):
    def __init__(self, values: list[int]) -> None:
        values.append(1)
        self.values = values


class Uncopyable:
    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        raise TypeError("this value cannot be copied")


class _LockedObjective:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __call__(self, x: Any) -> Any:
        return x


def _objective(x: Any) -> Any:
    return x


class HoldsUncopyable(Component):
    def __init__(self, value: Uncopyable) -> None:
        self.value = value


class Failing(Component):
    attempted: ClassVar[list[Failing]] = []

    def __init__(self, value: int) -> None:
        Failing.attempted.append(self)
        raise RuntimeError("the construction fails")


class HoldsLocalCallable(Component):
    def __init__(self, callback: Any) -> None:
        self.name = callback.__name__


class OwnState(Component):
    def __init__(self, size: int) -> None:
        self.size = size

    def __getstate__(self) -> dict[str, Any]:
        return {"size": self.size}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.size = state["size"]


class RestoringState(Component):
    def __init__(self, size: int) -> None:
        self.size = size

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            setattr(self, name, value)


class Factory:
    pass


class ReturningNew(Component):
    def __new__(cls, make: bool = False) -> Any:
        if make:
            return Factory()
        return super().__new__(cls)

    def __init__(self, make: bool = False) -> None:
        self.make = make


class ReturningOtherComponent(Component):
    def __new__(cls, make: bool = False) -> Any:
        if make:
            return Leaf("made")
        return super().__new__(cls)

    def __init__(self, make: bool = False) -> None:
        self.make = make


class NewOnly(Component):
    def __new__(cls, size: int = 1) -> Any:
        instance = super().__new__(cls)
        instance.size = size
        return instance


class _DefaultMarker:
    pass


_DEFAULT_MARKER = _DefaultMarker()


class DefaultMarker(Component):
    def __init__(self, value: int = 0, marker: Any = _DEFAULT_MARKER) -> None:
        self.value = value
        self.marker = marker
        self.is_default = marker is _DEFAULT_MARKER


class _SharedMarker:
    def __reduce__(self) -> tuple[Any, ...]:
        return (_shared_marker, ())


_SHARED_MARKER = _SharedMarker()


def _shared_marker() -> _SharedMarker:
    return _SHARED_MARKER


class StableMarker(Component):
    def __init__(self, value: int = 0, marker: Any = _SHARED_MARKER) -> None:
        self.value = value
        self.marker = marker
        self.is_default = marker is _SHARED_MARKER


class PositionalMarker(Component):
    def __init__(
        self,
        marker: Any = _DEFAULT_MARKER,
        value: int = 0,
        /,
        extra: int = 1,
    ) -> None:
        self.marker = marker
        self.value = value
        self.extra = extra
        self.is_default = marker is _DEFAULT_MARKER


class PositionalNew(Component):
    def __new__(cls, n: int = 0, /) -> Any:
        instance = super().__new__(cls)
        instance.n = n
        return instance

    def __init__(self, n: int = 0) -> None:
        self.n = n


class PositionalGap(Component):
    def __init__(self, a: int = 1, b: int = 2, /) -> None:
        self.a = a
        self.b = b


class PositionalPair(Component):
    def __new__(cls, marker: Any = _DEFAULT_MARKER, n: int = 1, /) -> Any:
        return super().__new__(cls)

    def __init__(self, marker: Any = _DEFAULT_MARKER, n: int = 1) -> None:
        self.marker = marker
        self.n = n


class RootDefault(Component):
    pass


class HoldsRoot(Component):
    def __init__(self, n: int = 0, child: Component = RootDefault()) -> None:
        self.n = n
        self.child = child


_CYCLIC_DEFAULT: list[Any] = []
_CYCLIC_DEFAULT.append(_CYCLIC_DEFAULT)


class CyclicDefault(Component):
    def __init__(self, n: int = 0, vals: Any = _CYCLIC_DEFAULT) -> None:
        self.n = n


def _capture(component: Component) -> Configuration:
    return capture_configuration(build_tree(component))


def _fingerprint(component: Component) -> str:
    return _capture(component).fingerprint()


def _parameters(component: Component, position: str = "") -> Any:
    return _capture(component)[Position.parse(position)].parameters


def _record(component: Component) -> Any:
    return vars(component)[_CONSTRUCTION_KEY]


def test_new_only_component_fingerprints_and_restores_its_arguments() -> None:
    first = NewOnly(1)
    second = NewOnly(2)

    assert _capture(first).fingerprint() != _capture(second).fingerprint()
    assert _parameters(second) == {"size": 2}
    rebuilt = cast(Any, build_from_spec(_capture(second).to_spec()))
    assert rebuilt.size == 2
    assert _capture(rebuilt).fingerprint() == _capture(second).fingerprint()


def test_explicit_ordinary_defaults_match_omitted_arguments() -> None:
    omitted = Detailed(Leaf("child"))
    explicit = Detailed(
        child=Leaf("child"),
        items=(1, "two"),
        mask=True,
        weight=-0.0,
        blob=b"raw",
        choice=Choice.SMALL,
        kind=Leaf,
        ratio=np.float64(0.25),
    )

    assert _capture(omitted).fingerprint() == _capture(explicit).fingerprint()
    assert _capture(omitted).to_spec() == _capture(explicit).to_spec()
    assert all(
        not argument.omitted for argument in vars(omitted)[_CONSTRUCTION_KEY].arguments
    )


def _marker_argument(component: Component) -> Any:
    return next(
        argument
        for argument in vars(component)[_CONSTRUCTION_KEY].arguments
        if argument.name == "marker"
    )


def test_a_sentinel_default_is_omitted_and_restored_by_construction() -> None:
    component = DefaultMarker()
    explicit = DefaultMarker(marker=_DEFAULT_MARKER)
    omitted_config = _capture(component)
    explicit_config = _capture(explicit)

    assert _marker_argument(component).omitted is True
    assert _marker_argument(component).value is _DEFAULT_MARKER
    assert _marker_argument(explicit).omitted is False
    assert component.marker is _DEFAULT_MARKER
    assert component.is_default is True
    assert omitted_config.unverified == ()
    omitted_spec = omitted_config.to_spec()
    assert "marker" not in omitted_spec["params"]
    excluded_marker = explicit_config.to_spec()["params"]["marker"]
    assert excluded_marker["opaque"].endswith("._DefaultMarker")
    assert omitted_config.fingerprint() != explicit_config.fingerprint()

    rebuilt = _rebuild_construction(component, "value", 4)
    assert rebuilt.marker is _DEFAULT_MARKER
    assert rebuilt.is_default is True
    assert _marker_argument(rebuilt).omitted is True


def test_direct_copies_keep_the_omitted_record_and_rebuild_restores_the_default() -> (
    None
):
    component = DefaultMarker()
    configuration = _capture(component)

    for clone in (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
    ):
        assert _marker_argument(clone).omitted is True
        assert _capture(clone).fingerprint() == configuration.fingerprint()
        assert "marker" not in _capture(clone).to_spec()["params"]
        rebuilt = _rebuild_construction(clone, "value", 4)
        assert rebuilt.marker is _DEFAULT_MARKER
        assert rebuilt.is_default is True


def test_a_sentinel_class_can_keep_its_identity_through_direct_copies() -> None:
    component = StableMarker()
    configuration = _capture(component)

    for clone in (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
    ):
        assert clone.marker is _SHARED_MARKER
        assert clone.is_default is True
        assert _marker_argument(clone).omitted is True
        assert _capture(clone).fingerprint() == configuration.fingerprint()


def test_omitted_sentinel_survives_successive_rebuilds_and_spec_round_trip() -> None:
    component = DefaultMarker()
    first = _rebuild_construction(component, "value", 1)
    second = _rebuild_construction(first, "value", 2)
    spec = _capture(component).to_spec()
    rebuilt = build_from_spec(spec)

    for item, value in ((component, 0), (first, 1), (second, 2), (rebuilt, 0)):
        current = cast(Any, item)
        assert current.value == value
        assert current.marker is _DEFAULT_MARKER
        assert current.is_default is True
        assert _marker_argument(item).omitted is True
        assert _capture(item).unverified == ()
        assert "marker" not in _capture(item).to_spec()["params"]
    assert _capture(second).fingerprint() != _capture(component).fingerprint()
    assert _capture(rebuilt).fingerprint() == _capture(component).fingerprint()


def test_positional_only_new_and_gap_survive_spec_and_rebuild() -> None:
    component = PositionalNew(2)
    restored = cast(Any, build_from_spec(_capture(component).to_spec()))
    assert restored.n == 2
    assert _rebuild_construction(component, "n", 3).n == 3

    spec = {
        "type": f"{__name__}.PositionalGap",
        "params": {"b": {"int": 3}},
    }
    gap = cast(Any, build_from_spec(spec))
    assert (gap.a, gap.b) == (1, 3)
    assert _capture(gap).to_spec() == _capture(PositionalGap(1, 3)).to_spec()


def test_an_omitted_sentinel_before_a_positional_argument_survives_rebuild() -> None:
    component = PositionalPair()
    spec = _capture(component).to_spec()
    assert "marker" not in spec["params"]
    restored = cast(Any, build_from_spec(spec))
    assert (restored.marker, restored.n) == (_DEFAULT_MARKER, 1)
    rebuilt = _rebuild_construction(component, "n", 3)
    assert (rebuilt.marker, rebuilt.n) == (_DEFAULT_MARKER, 3)
    assert _marker_argument(rebuilt).omitted is True


def test_omitted_sentinel_in_positional_only_gap_stays_omitted() -> None:
    component = PositionalMarker()
    changed = _rebuild_construction(component, "value", 5)
    changed_extra = _rebuild_construction(changed, "extra", 2)
    spec = _capture(changed_extra).to_spec()
    rebuilt = build_from_spec(spec)

    for item in (component, changed, changed_extra, rebuilt):
        current = cast(Any, item)
        assert current.marker is _DEFAULT_MARKER
        assert current.is_default is True
        assert _marker_argument(item).omitted is True
        assert "marker" not in _capture(item).to_spec()["params"]
    assert (changed.value, changed.extra) == (5, 1)
    rebuilt_item = cast(Any, rebuilt)
    assert (rebuilt_item.value, rebuilt_item.extra) == (5, 2)
    assert _capture(rebuilt).fingerprint() == _capture(changed_extra).fingerprint()


def test_a_component_default_is_recorded_and_copied_as_a_child() -> None:
    component = HoldsRoot()
    configuration = _capture(component)
    spec = configuration.to_spec()
    child_position = Position.parse("child")

    assert configuration.unverified == ()
    assert configuration[child_position].captured is True
    assert spec["params"]["child"]["component"]["type"].endswith(".RootDefault")
    child_argument = next(
        argument
        for argument in vars(component)[_CONSTRUCTION_KEY].arguments
        if argument.name == "child"
    )
    assert child_argument.omitted is False
    assert _rebuild_construction(component, "n", 2).child is component.child
    duplicate = copy.deepcopy(component)
    assert duplicate.child is not component.child
    assert _capture(duplicate).fingerprint() == configuration.fingerprint()
    assert _capture(duplicate).to_spec() == spec
    assert _rebuild_construction(duplicate, "n", 2).child is duplicate.child
    restored = pickle.loads(pickle.dumps(component))
    assert _capture(restored).fingerprint() == configuration.fingerprint()
    assert _capture(restored).to_spec() == spec
    assert _rebuild_construction(restored, "n", 2).child is restored.child


def test_a_cyclic_default_is_recorded_without_recursion() -> None:
    component = CyclicDefault()
    configuration = _capture(component)
    vals_argument = next(
        argument
        for argument in vars(component)[_CONSTRUCTION_KEY].arguments
        if argument.name == "vals"
    )

    assert vals_argument.omitted is False
    assert vals_argument.value[0] is vals_argument.value
    assert [(item.parameter, item.type_name) for item in configuration.unverified] == [
        ("vals", "builtins.list")
    ]
    spec = configuration.to_spec()
    assert spec["params"]["vals"] == {"list": [{"opaque": "builtins.list"}]}
    with pytest.raises(ValidationError, match="opaque"):
        build_from_spec(spec)


def test_positional_arguments_are_recorded_with_resolved_defaults() -> None:
    parameters = _parameters(Branch(Leaf("child"), 3))

    assert parameters["child"] == ComponentReference(position=Position.parse("child"))
    assert parameters["size"] == 3
    assert list(_parameters(Variadic(1))) == ["first", "rest", "scale", "options"]
    assert _parameters(Variadic(1))["scale"] == 1.0


def test_keyword_arguments_are_recorded_by_parameter_name() -> None:
    parameters = _parameters(Branch(size=5, child=Leaf("named")))

    assert parameters["size"] == 5
    assert parameters["child"] == ComponentReference(position=Position.parse("child"))


def test_variadic_arguments_are_recorded_in_signature_order() -> None:
    parameters = _parameters(Variadic(1, 2, 3, scale=2.0, beta=1, alpha=2))

    assert list(parameters) == ["first", "rest", "scale", "options"]
    assert parameters["rest"] == (2, 3)
    assert parameters["scale"] == 2.0
    assert dict(parameters["options"]) == {"alpha": 2, "beta": 1}


def test_positional_only_arguments_are_recorded() -> None:
    parameters = _parameters(PositionalOnly(7, flag=False))

    assert parameters == {"value": 7, "flag": False}


def test_a_keyword_named_cls_does_not_reach_the_metaclass() -> None:
    component = KeywordOnlyCls(cls=4)

    assert component.value == 4
    assert _parameters(component) == {"cls": 4}


def test_an_init_that_receives_the_instance_in_a_variadic_argument_records_it() -> None:
    component = StarArguments(1, 2, 3)

    assert component.count == 3
    assert _parameters(component) == {"args": (1, 2, 3)}


def test_a_class_without_its_own_init_records_no_arguments() -> None:
    component = WithoutInit()

    entry = _capture(component)[Position.root()]

    assert entry.captured is True
    assert dict(entry.parameters) == {}


def test_a_class_without_its_own_init_records_the_inherited_signature() -> None:
    parameters = _parameters(Inherited("inherited"))

    assert parameters == {"label": "inherited"}


def test_a_new_that_returns_another_type_records_nothing() -> None:
    factory = ReturningNew(True)

    assert type(factory) is Factory
    assert _capture(ReturningNew(False))[Position.root()].captured is True


def test_a_new_that_returns_another_component_records_nothing() -> None:
    made = ReturningOtherComponent(True)

    assert type(made) is Leaf
    assert list(_parameters(made)) == ["label"]
    assert _parameters(made)["label"] == "made"


def test_a_failing_init_records_nothing() -> None:
    with pytest.raises(RuntimeError):
        Failing(1)
    component = Failing.attempted[-1]

    configuration = _capture(component)

    entry = configuration[Position.root()]
    assert entry.captured is False
    assert dict(entry.parameters) == {}
    assert [diagnostic.code for diagnostic in configuration.diagnostics] == [
        "configuration_not_captured"
    ]
    assert configuration.diagnostics[0].severity is Severity.WARNING


def test_an_argument_mutated_during_init_is_recorded_as_passed() -> None:
    values = [0]
    component = Appending(values)

    assert component.values == [0, 1]
    assert _parameters(component)["values"] == [0]
    rebuilt = cast(Any, build_from_spec(_capture(component).to_spec()))
    assert rebuilt.values == [0, 1]
    assert _fingerprint(rebuilt) == _fingerprint(component)


def test_mutating_a_mutable_argument_after_construction_keeps_the_record() -> None:
    values = [1, 2]
    component = Mutable(values)

    values.append(3)
    values[0] = 99

    assert _parameters(component)["values"] == [1, 2]


class UsesUncopyable(Component):
    def __init__(self, value: Uncopyable) -> None:
        self.note = type(value).__name__


def test_an_uncopyable_value_is_recorded_by_reference_and_marked() -> None:
    value = Uncopyable()
    component = HoldsUncopyable(value)

    entry = _capture(component)[Position.root()]

    assert entry.parameters["value"] is value
    assert entry.uncopied == ("value",)


def test_two_component_dictionaries_with_array_arguments_compare_equal() -> None:
    first = Summed([1, 2])
    second = Summed([2, 1])
    Summed(np.arange(3))

    assert vars(first) == vars(second)
    assert _record(first) == _record(second)


def test_pickle_drops_a_value_it_cannot_pickle() -> None:
    def callback() -> None:
        return None

    component = HoldsLocalCallable(callback)

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(component, protocol=protocol))
        entry = _capture(restored)[Position.root()]
        assert restored.name == "callback"
        assert entry.unrecorded == ("callback",)
        assert isinstance(entry.parameters["callback"], UnrecordedValue)
        assert entry.parameters["callback"].type_name == "builtins.function"
        assert [item.parameter for item in _capture(restored).unverified] == [
            "callback"
        ]


def test_deep_copy_keeps_an_uncopyable_value_by_reference() -> None:
    value = Uncopyable()
    component = UsesUncopyable(value)

    duplicate = copy.deepcopy(component)

    entry = _capture(duplicate)[Position.root()]
    assert entry.uncopied == ("value",)
    assert entry.parameters["value"] is value


def test_copy_and_deep_copy_keep_the_record() -> None:
    component = Branch(Leaf("child"), 4)

    for duplicate in (copy.copy(component), copy.deepcopy(component)):
        assert _parameters(duplicate)["size"] == 4
        assert _fingerprint(duplicate) == _fingerprint(component)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_keeps_the_record(protocol: int) -> None:
    component = Branch(Leaf("child"), 4)

    restored = pickle.loads(pickle.dumps(component, protocol=protocol))

    assert _parameters(restored)["size"] == 4
    assert _fingerprint(restored) == _fingerprint(component)


def test_a_getstate_that_drops_the_record_is_reported_as_not_captured() -> None:
    component = OwnState(3)

    restored = pickle.loads(pickle.dumps(component))

    assert restored.size == 3
    assert _CONSTRUCTION_KEY not in vars(restored)
    configuration = _capture(restored)
    assert configuration[Position.root()].captured is False
    assert [diagnostic.code for diagnostic in configuration.diagnostics] == [
        "configuration_not_captured"
    ]


def test_a_setstate_that_assigns_the_record_back_keeps_it() -> None:
    component = RestoringState(3)

    restored = pickle.loads(pickle.dumps(component))

    assert _parameters(restored)["size"] == 3
    assert _fingerprint(restored) == _fingerprint(component)


def test_assigning_the_reserved_name_needs_a_record() -> None:
    component = Leaf("child")

    with pytest.raises(ConfigurationError, match="recorded for its construction"):
        setattr(component, _CONSTRUCTION_KEY, ())
    with pytest.raises(ConfigurationError, match="recorded for its construction"):
        delattr(component, _CONSTRUCTION_KEY)
    setattr(component, _CONSTRUCTION_KEY, _record(component))
    assert _parameters(component)["label"] == "child"


def test_a_class_cannot_declare_or_assign_the_reserved_name() -> None:
    with pytest.raises(ConfigurationError, match="records the arguments"):
        type(
            "Declaring",
            (Component,),
            {_CONSTRUCTION_KEY: 1},
        )
    with pytest.raises(ConfigurationError, match="records the arguments"):
        setattr(Leaf, _CONSTRUCTION_KEY, 1)
    with pytest.raises(ConfigurationError, match="records the arguments"):
        delattr(Leaf, _CONSTRUCTION_KEY)


def test_tree_inference_ignores_the_construction_record() -> None:
    component = Branch(Leaf("child"), 2)

    tree = build_tree(component)

    assert [str(position) for position in tree] == ["", "child"]
    assert tree.diagnostics == ()


def test_a_run_never_records_the_construction_record_as_a_write() -> None:
    component = Leaf("child")
    writes: list[Any] = []
    store = _BindingStore()
    store.bind(
        component, rng=None, problem=_ProblemDouble(), on_external_write=writes.append
    )

    component.label = "changed"

    assert [write.name for write in writes] == ["label"]


def test_vars_shows_the_reserved_record_entry_beside_the_user_attributes() -> None:
    component = Group({"a": Leaf("a")}, Leaf("first"))

    assert set(vars(component)) == {"members", "first", _CONSTRUCTION_KEY}
    assert component.members["a"].label == "a"
    assert not hasattr(component, "record")


def test_a_child_in_an_attribute_is_a_position_reference() -> None:
    parameters = _parameters(Branch(Leaf("child"), 2))

    assert parameters["child"] == ComponentReference(position=Position.parse("child"))


def test_a_child_inside_a_container_is_a_position_reference() -> None:
    parameters = _parameters(Group({"a": Leaf("a")}, Leaf("first")))

    assert parameters["members"] == {
        "a": ComponentReference(position=Position.parse('members["a"]'))
    }
    assert parameters["first"] == ComponentReference(position=Position.parse("first"))


def test_a_child_inside_a_tuple_is_a_position_reference() -> None:
    class Pair(Component):
        def __init__(self, members: tuple[Component, ...]) -> None:
            self.members = members

    parameters = _parameters(Pair((Leaf("a"), Leaf("b"))))

    assert parameters["members"] == (
        ComponentReference(position=Position.parse("members[0]")),
        ComponentReference(position=Position.parse("members[1]")),
    )


def test_independently_constructed_equal_configurations_have_equal_fingerprints() -> (
    None
):
    first = Branch(Leaf("child"), 3)
    second = Branch(Leaf("child"), 3)

    assert first is not second
    assert _fingerprint(first) == _fingerprint(second)


def test_a_changed_value_changes_the_fingerprint() -> None:
    assert _fingerprint(Branch(Leaf(), 1)) != _fingerprint(Branch(Leaf(), 2))


def test_parameter_types_are_kept_distinct() -> None:
    digests = {_fingerprint(Value(value)) for value in (1, 1.0, True)}

    assert len(digests) == 3


def test_a_changed_child_class_changes_the_fingerprint() -> None:
    assert _fingerprint(Branch(Leaf(), 2)) != _fingerprint(Branch(Other(), 2))


def test_dictionary_key_types_are_kept_distinct() -> None:
    integer = _fingerprint(Value({1: "named"}))
    number = _fingerprint(Value({1.0: "named"}))
    text = _fingerprint(Value({"1": "named"}))

    assert len({integer, number, text}) == 3


def test_a_changed_nested_container_value_changes_the_fingerprint() -> None:
    first = _fingerprint(Value({"a": [1, {"b": 2}]}))
    second = _fingerprint(Value({"a": [1, {"b": 3}]}))
    extended = _fingerprint(Value({"a": [1, {"b": 2}], "c": 0}))

    assert first != second
    assert first != extended
    assert first == _fingerprint(Value({"a": [1, {"b": 2}]}))


def _nan(payload: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", payload))[0]


def test_a_dictionary_is_ordered_by_the_encodings_of_its_keys_and_values() -> None:
    first_nan = _nan(0x7FF8000000000001)
    second_nan = _nan(0x7FF8000000000002)

    first = _fingerprint(Value({first_nan: 1, second_nan: 2}))
    second = _fingerprint(Value({second_nan: 2, first_nan: 1}))

    assert first == second


def test_float_bits_are_encoded_exactly() -> None:
    assert _fingerprint(Value(-0.0)) != _fingerprint(Value(0.0))
    assert _fingerprint(Value(float("nan"))) == _fingerprint(Value(float("nan")))
    assert _fingerprint(Value(_nan(0x7FF8000000000001))) == _fingerprint(
        Value(_nan(0xFFF8000000000002))
    )
    assert _fingerprint(Value(float("inf"))) != _fingerprint(Value(float("-inf")))


def test_an_opaque_value_keeps_its_place_in_the_digest() -> None:
    first = _fingerprint(Value([object(), 1]))
    second = _fingerprint(Value([1, object()]))

    assert first != second


def test_an_opaque_value_leaves_the_rest_of_the_digest_unchanged() -> None:
    first = _capture(Value({"a": object(), "b": 1}))
    second = _capture(Value({"a": object(), "b": 1}))
    third = _capture(Value({"a": object(), "b": 2}))

    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != third.fingerprint()
    assert [
        (item.position, item.parameter, item.type_name) for item in first.unverified
    ] == [(Position.root(), "value", "builtins.object")]
    assert len(first.fingerprint()) == 64


def test_unverified_values_are_listed_in_canonical_order() -> None:
    names = ["b", "a", "c"]
    first = _capture(Value({name: object() for name in names}))
    second = _capture(Value({name: object() for name in reversed(names)}))

    assert len(first.unverified) == 3
    assert first.unverified == second.unverified
    assert first.fingerprint() == second.fingerprint()


def test_a_cycle_in_an_argument_is_unverified() -> None:
    values: list[Any] = [1]
    values.append(values)
    component = Value(values)

    configuration = _capture(component)

    assert [item.type_name for item in configuration.unverified] == ["builtins.list"]
    assert configuration.fingerprint() == configuration.fingerprint()
    spec = configuration.to_spec()
    assert spec["params"]["value"] == {
        "list": [{"int": 1}, {"opaque": "builtins.list"}]
    }


def test_a_type_with_an_equality_metaclass_is_matched_by_identity() -> None:
    calls: list[str] = []

    class ComparingMeta(type):
        def __eq__(cls, other: object) -> bool:
            calls.append("__eq__")
            return True

        def __hash__(cls) -> int:
            calls.append("__hash__")
            return type.__hash__(cls)

    class Weird(metaclass=ComparingMeta):
        pass

    class UnhashableMeta(type):
        __hash__ = None

    class Unhashable(metaclass=UnhashableMeta):
        pass

    component = Value([Weird(), Unhashable()])
    calls.clear()

    configuration = _capture(component)

    assert configuration.fingerprint()
    assert [item.type_name for item in configuration.unverified] == [
        f"{Weird.__module__}.{Weird.__qualname__}",
        f"{Unhashable.__module__}.{Unhashable.__qualname__}",
    ]
    assert calls == []


def test_capture_does_not_hash_a_dictionary_key() -> None:
    calls: list[str] = []

    class Key:
        def __hash__(self) -> int:
            calls.append("__hash__")
            return 1

        def __eq__(self, other: object) -> bool:
            calls.append("__eq__")
            return False

    component = Value({Key(): 1})
    calls.clear()

    configuration = _capture(component)
    configuration.fingerprint()

    assert [item.type_name for item in configuration.unverified] == [
        "test_config.test_capture_does_not_hash_a_dictionary_key.<locals>.Key"
    ]
    assert calls == []


def test_numpy_values_are_encoded_by_dtype_shape_and_bytes() -> None:
    base = _fingerprint(Value(np.array([1.0, 2.0])))

    assert _fingerprint(Value(np.array([1.0, 2.0]))) == base
    assert _fingerprint(Value(np.array([1.0, 3.0]))) != base
    assert _fingerprint(Value(np.array([1.0, 2.0], dtype=np.float32))) != base
    assert _fingerprint(Value(np.array([[1.0, 2.0]]))) != base
    assert _fingerprint(Value(np.array(3.0))) != _fingerprint(Value(np.array([3.0])))
    assert _fingerprint(Value(np.float64(1.0))) == _fingerprint(Value(np.float64(1.0)))
    assert _fingerprint(Value(np.float64(1.0))) != _fingerprint(Value(np.array(1.0)))


def test_a_dtype_with_a_gap_between_fields_is_opaque() -> None:
    aligned = np.zeros(1, dtype=np.dtype([("a", "i4"), ("b", "f8")], align=True))

    configuration = _capture(Value(aligned))

    assert [item.type_name for item in configuration.unverified] == ["numpy.ndarray"]


def test_a_structured_dtype_is_encoded_by_its_fields() -> None:
    first = _fingerprint(Value(np.zeros(1, dtype=[("a", "i4")])))
    second = _fingerprint(Value(np.zeros(1, dtype=[("b", "i4")])))

    assert first != second


def test_a_numpy_spec_round_trip_keeps_the_shape_and_the_dtype() -> None:
    dtype = np.dtype([("a", "i4"), ("b", "f8")])
    values = np.zeros((2,), dtype=dtype)
    cast(Any, values)["a"] = [1, 2]
    component = Arrayed(values, np.array(3.0))

    rebuilt = cast(Any, build_from_spec(_capture(component).to_spec()))

    assert rebuilt.values.dtype == dtype
    assert rebuilt.values.shape == (2,)
    assert rebuilt.values["b"].tolist() == [0.0, 0.0]
    assert rebuilt.mask.shape == ()
    assert rebuilt.mask.dtype == np.dtype("float64")
    zero = cast(Any, build_from_spec(_capture(Value(np.array(3.0))).to_spec()))
    assert zero.value.shape == ()
    assert _fingerprint(rebuilt) == _fingerprint(component)


def test_a_masked_array_is_an_opaque_value() -> None:
    masked = np.ma.masked_array([1.0, 2.0], mask=[False, True])
    plain = np.array([1.0, 2.0])

    first = _capture(Value(masked))
    second = _capture(Value(np.ma.masked_array([1.0, 2.0], mask=[True, True])))

    assert first.fingerprint() == second.fingerprint()
    assert [item.type_name for item in first.unverified] == ["numpy.ma.MaskedArray"]
    assert first.fingerprint() != _fingerprint(Value(plain))


def test_an_object_array_is_unverified() -> None:
    first = _capture(Value(np.array([object()], dtype=object)))

    assert [item.type_name for item in first.unverified] == ["numpy.ndarray"]


def test_the_encoder_never_calls_the_users_protocols() -> None:
    class Counted:
        calls: ClassVar[dict[str, int]] = {"eq": 0, "hash": 0, "iter": 0, "repr": 0}

        def __repr__(self) -> str:
            Counted.calls["repr"] += 1
            return "counted"

        def __hash__(self) -> int:
            Counted.calls["hash"] += 1
            return 1

        def __eq__(self, other: object) -> bool:
            Counted.calls["eq"] += 1
            return False

        def __iter__(self) -> Any:
            Counted.calls["iter"] += 1
            return iter(())

    component = Value(Counted())
    for name in Counted.calls:
        Counted.calls[name] = 0

    configuration = _capture(component)
    configuration.fingerprint()
    configuration.to_spec()

    assert Counted.calls == {"eq": 0, "hash": 0, "iter": 0, "repr": 0}


def test_a_child_is_inlined_as_a_nested_spec() -> None:
    spec = _capture(Branch(Leaf("child"), 2)).to_spec()

    assert spec["type"].endswith(".Branch")
    assert spec["params"]["size"] == {"int": 2}
    assert spec["params"]["child"]["component"]["type"].endswith(".Leaf")
    assert spec["params"]["child"]["component"]["params"] == {"label": {"str": "child"}}


def test_a_plain_dictionary_with_marker_keys_survives_a_spec_round_trip() -> None:
    component = Value({"type": "x", "params": {}, "opaque": "plain"})

    spec = _capture(component).to_spec()
    pairs = spec["params"]["value"]["dict"]

    assert len(pairs) == 3
    assert all(isinstance(pair, list) and len(pair) == 2 for pair in pairs)
    rebuilt = cast(Any, build_from_spec(spec))
    assert rebuilt.value == {"type": "x", "params": {}, "opaque": "plain"}
    assert _fingerprint(rebuilt) == _fingerprint(component)


def test_a_spec_round_trip_yields_an_equal_fingerprint() -> None:
    component = Detailed(Leaf("child"))
    configuration = _capture(component)

    rebuilt = cast(Any, build_from_spec(configuration.to_spec()))

    assert _capture(rebuilt).fingerprint() == configuration.fingerprint()
    assert rebuilt.child.label == "child"
    assert rebuilt.items == (1, "two")
    assert rebuilt.mask is True
    assert rebuilt.weight == 0.0
    assert rebuilt.blob == b"raw"
    assert rebuilt.choice is Choice.SMALL
    assert rebuilt.kind is Leaf
    assert rebuilt.ratio == np.float64(0.25)


def test_a_spec_round_trip_keeps_a_child_inside_a_container() -> None:
    component = Group({"a": Leaf("a")}, Leaf("first"))

    rebuilt = cast(Any, build_from_spec(_capture(component).to_spec()))

    assert _capture(rebuilt).fingerprint() == _fingerprint(component)
    assert rebuilt.members["a"].label == "a"
    assert rebuilt.first.label == "first"


def test_positional_only_parameters_survive_a_spec_round_trip() -> None:
    component = PositionalOnly(7, flag=False)

    rebuilt = cast(Any, build_from_spec(_capture(component).to_spec()))

    assert rebuilt.value == 7
    assert rebuilt.flag is False
    assert _fingerprint(rebuilt) == _fingerprint(component)


def test_a_variadic_argument_survives_a_spec_round_trip() -> None:
    component = Variadic(1, 2, 3, scale=2.0, alpha=2)

    rebuilt = cast(Any, build_from_spec(_capture(component).to_spec()))

    assert rebuilt.rest == (2, 3)
    assert rebuilt.options == {"alpha": 2}
    assert _fingerprint(rebuilt) == _fingerprint(component)


def test_a_function_that_the_module_does_not_bind_is_opaque() -> None:
    def unbound() -> None:
        return None

    unbound.__module__ = "test_config"
    unbound.__qualname__ = "not_bound_here"

    configuration = _capture(Value(unbound))

    assert [item.type_name for item in configuration.unverified] == [
        "builtins.function"
    ]
    assert configuration.to_spec()["params"]["value"] == {"opaque": "builtins.function"}


def test_a_module_level_function_is_a_symbol() -> None:
    specification = _capture(Value(_capture)).to_spec()

    assert specification["params"]["value"] == {"symbol": "test_config._capture"}


def test_an_opaque_value_is_a_marker_in_the_spec() -> None:
    spec = _capture(Value(object())).to_spec()

    assert spec["params"]["value"] == {"opaque": "builtins.object"}
    with pytest.raises(ValidationError, match="opaque"):
        build_from_spec(spec)


def test_a_component_without_a_record_is_reported_with_a_warning() -> None:
    component = Leaf.__new__(Leaf)
    component.label = "raw"

    configuration = _capture(component)

    entry = configuration[Position.root()]
    assert entry.captured is False
    assert dict(entry.parameters) == {}
    assert entry.class_name.endswith(".Leaf")
    assert [diagnostic.code for diagnostic in configuration.diagnostics] == [
        "configuration_not_captured"
    ]
    with pytest.raises(ValidationError, match="no construction record"):
        configuration.to_spec()


def test_a_spec_that_is_not_a_component_spec_is_refused() -> None:
    with pytest.raises(ValidationError, match="component spec"):
        build_from_spec({"type": "test_config.Leaf"})
    with pytest.raises(ValidationError, match="does not name an object"):
        build_from_spec({"type": "test_config.Missing", "params": {}})
    with pytest.raises(ValidationError, match="component class"):
        build_from_spec({"type": "builtins.str", "params": {}})
    with pytest.raises(ValidationError, match="does not take the parameter"):
        build_from_spec({"type": "test_config.Leaf", "params": {"missing": {"int": 1}}})
    with pytest.raises(ValidationError, match="one tag"):
        build_from_spec({"type": "test_config.Leaf", "params": {"label": "plain"}})


def test_a_shared_child_cannot_be_exported() -> None:
    class Sharing(Component):
        def __init__(self, first: Leaf, second: Leaf) -> None:
            self.first = first
            self.second_size = second.label

    shared = Leaf("shared")
    component = Sharing(shared, shared)

    with pytest.raises(ValidationError, match="more than one argument"):
        _capture(component).to_spec()


def test_an_unreachable_child_cannot_be_exported() -> None:
    class Replacing(Component):
        def __init__(self) -> None:
            self.child = Leaf("default")

    component = Replacing()
    component.child = Leaf("replaced")

    configuration = _capture(component)

    assert configuration[Position.parse("child")].captured is True
    with pytest.raises(ValidationError, match="no argument refers to"):
        configuration.to_spec()


def test_public_parameters_are_independent_of_the_record() -> None:
    values = np.arange(3)
    component = Value(values)
    entry = _capture(component)[Position.root()]
    captured = entry.parameters["value"]
    assert isinstance(captured, np.ndarray)

    captured[0] = 99
    revision = _capture(component)[Position.root()]
    revision.parameters["value"][1] = 77

    assert _fingerprint(component) == _fingerprint(component)
    assert _capture(component)[Position.root()].parameters["value"].tolist() == [
        0,
        1,
        2,
    ]


def test_a_public_list_cannot_change_the_fingerprint_or_the_unverified_list() -> None:
    component = Value([1])
    configuration = _capture(component)
    values = configuration[Position.root()].parameters["value"]
    assert isinstance(values, list)

    values.append(object())

    assert configuration.fingerprint() == _fingerprint(component)
    assert configuration.unverified == ()
    assert configuration.to_spec()["params"]["value"] == {"list": [{"int": 1}]}


def test_a_deep_copy_shares_one_copy_of_a_child_with_the_record() -> None:
    component = Group({"a": Leaf("a")}, Leaf("first"))

    duplicate = copy.deepcopy(component)

    record = vars(duplicate)[_CONSTRUCTION_KEY]
    members = record.arguments[0].value
    assert members["a"] is duplicate.members["a"]
    assert members["a"] is not component.members["a"]


def test_a_deep_copy_keeps_an_equal_array_in_the_record() -> None:
    component = Arrayed(np.arange(3))

    duplicate = copy.deepcopy(component)

    record = vars(duplicate)[_CONSTRUCTION_KEY]
    values = record.arguments[0].value
    assert values is component.values or values.tolist() == duplicate.values.tolist()
    assert _fingerprint(duplicate) == _fingerprint(component)


class Chained(Component):
    states: ClassVar[list[str]] = []

    def __init__(self, child: Chained | None = None) -> None:
        self.child = child
        self.depth = 1 if child is None else child.depth + 1

    def __getstate__(self) -> dict[str, Any]:
        Chained.states.append("getstate")
        return {"child": self.child, "depth": self.depth}


class ListedChildren(Component):
    def __init__(self, children: dict[str, Component]) -> None:
        self.children = list(children.values())


class MixedArguments(Component):
    def __init__(self, pair: list[Any]) -> None:
        self.child = pair[0]


class HashKey:
    def __hash__(self) -> int:
        return 1

    def __eq__(self, other: object) -> bool:
        return other is self

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        return []


class NaNChoice(enum.Enum):
    FIRST = float("nan")
    SECOND = float("nan")


def test_a_variadic_only_constructor_round_trips() -> None:
    component = StarArguments(4)

    configuration = _capture(component)
    rebuilt = cast(Any, build_from_spec(configuration.to_spec()))

    assert configuration[Position.root()].parameters == {"args": (4,)}
    assert rebuilt.count == 1
    assert _fingerprint(rebuilt) == configuration.fingerprint()


def test_a_copy_that_drops_the_record_is_not_exported() -> None:
    component = OwnState(7)

    for duplicate in (copy.copy(component), copy.deepcopy(component)):
        assert _CONSTRUCTION_KEY not in vars(duplicate)
        configuration = _capture(duplicate)
        assert configuration[Position.root()].captured is False
        with pytest.raises(ValidationError, match="no construction record"):
            configuration.to_spec()


def test_a_pickled_copy_that_drops_the_record_is_not_exported() -> None:
    restored = pickle.loads(pickle.dumps(OwnState(7)))

    configuration = _capture(restored)

    assert configuration[Position.root()].captured is False
    with pytest.raises(ValidationError, match="no construction record"):
        configuration.to_spec()


def test_an_unrecorded_child_is_not_exported() -> None:
    parent = Branch(Leaf.__new__(Leaf), 2)
    parent.child.label = "raw"

    configuration = _capture(parent)

    assert configuration[Position.root()].captured is True
    assert configuration[Position.parse("child")].captured is False
    with pytest.raises(ValidationError, match=r"no construction record for child"):
        configuration.to_spec()


def test_a_deep_copy_maps_a_child_inside_an_argument_to_the_copy() -> None:
    value = Uncopyable()
    component = MixedArguments([Leaf("child"), value])

    duplicate = copy.deepcopy(component)

    configuration = _capture(duplicate)
    entry = configuration[Position.root()]
    assert entry.parameters["pair"][0] == ComponentReference(
        position=Position.parse("child")
    )
    assert entry.uncopied == ("pair",)
    assert [item.type_name for item in configuration.unverified] == [
        f"{__name__}.Uncopyable"
    ]


def test_pickling_a_chain_of_components_calls_getstate_once_per_component() -> None:
    node: Chained | None = None
    for _ in range(13):
        node = Chained(node)
    Chained.states.clear()

    pickle.dumps(node)

    assert len(Chained.states) == 13


def test_a_structured_scalar_with_an_object_field_is_unverified() -> None:
    scalar = np.array([("a",)], dtype=[("o", object)])[0]

    configuration = _capture(Value(scalar))

    assert [item.type_name for item in configuration.unverified] == ["numpy.void"]
    assert configuration.to_spec()["params"]["value"] == {"opaque": "numpy.void"}


def test_an_empty_void_array_is_unverified() -> None:
    configuration = _capture(Value(np.empty(2, dtype="V0")))

    assert [item.type_name for item in configuration.unverified] == ["numpy.ndarray"]


def test_a_dtype_with_metadata_is_unverified() -> None:
    first = _capture(Value(np.zeros(2, dtype=np.dtype("f8", metadata={"unit": "m"}))))
    second = _capture(Value(np.zeros(2, dtype=np.dtype("f8", metadata={"unit": "cm"}))))

    assert [item.type_name for item in first.unverified] == ["numpy.ndarray"]
    assert first.fingerprint() == second.fingerprint()


def test_a_dictionary_whose_copied_key_cannot_be_inserted_keeps_the_original() -> None:
    key = HashKey()
    values = {key: 1}
    component = Value(values)

    entry = _capture(component)[Position.root()]

    assert entry.uncopied == ("value",)
    assert _record(component).arguments[0].value is values
    assert list(entry.parameters["value"].values()) == [1]


def test_a_dictionary_keeps_its_order_in_the_record_and_the_spec() -> None:
    component = ListedChildren({"b": Leaf("b"), "a": Leaf("a")})

    configuration = _capture(component)
    spec = configuration.to_spec()

    assert [pair[0] for pair in spec["params"]["children"]["dict"]] == [
        {"str": "b"},
        {"str": "a"},
    ]
    rebuilt = cast(Any, build_from_spec(spec))
    assert [child.label for child in rebuilt.children] == ["b", "a"]
    assert _fingerprint(rebuilt) == configuration.fingerprint()


def test_a_dictionary_value_hashes_the_same_in_any_insertion_order() -> None:
    first = _fingerprint(Value({"a": 1, "b": 2}))
    second = _fingerprint(Value({"b": 2, "a": 1}))

    assert first == second


def test_a_dictionary_order_decides_the_positions_of_its_children() -> None:
    first = _fingerprint(ListedChildren({"b": Leaf("b"), "a": Leaf("a")}))
    second = _fingerprint(ListedChildren({"a": Leaf("a"), "b": Leaf("b")}))

    assert first != second


def test_pickle_drops_a_value_of_a_kind_it_cannot_carry() -> None:
    component = Value(object())

    restored = pickle.loads(pickle.dumps(component))

    entry = _capture(restored)[Position.root()]
    assert entry.unrecorded == ("value",)
    assert entry.parameters["value"] == UnrecordedValue(type_name="builtins.object")


def test_pickle_keeps_the_kinds_it_can_carry() -> None:
    component = Detailed(Leaf("child"))

    restored = pickle.loads(pickle.dumps(component))

    configuration = _capture(restored)
    assert configuration[Position.root()].uncopied == ()
    assert configuration[Position.root()].unrecorded == ()
    assert configuration.fingerprint() == _fingerprint(component)


def test_the_spec_of_a_dtype_does_not_share_the_captured_data() -> None:
    dtype = np.dtype([("a", "i4"), ("b", "f8")])
    component = Arrayed(np.zeros(1, dtype=dtype))
    configuration = _capture(component)

    spec = configuration.to_spec()
    spec["params"]["values"]["array"]["dtype"]["fields"][0]["name"] = "b"
    revision = configuration.to_spec()
    parameters = configuration[Position.root()].parameters

    assert revision["params"]["values"]["array"]["dtype"]["fields"][0]["name"] == "a"
    assert parameters["values"].dtype.names == ("a", "b")


def test_enum_members_are_identified_by_name() -> None:
    first = _fingerprint(Value(NaNChoice.FIRST))
    second = _fingerprint(Value(NaNChoice.SECOND))

    assert first != second
    spec = _capture(Value(NaNChoice.FIRST)).to_spec()
    assert spec["params"]["value"] == {
        "enum": {"name": "FIRST", "type": f"{__name__}.NaNChoice"}
    }
    rebuilt = cast(Any, build_from_spec(spec))
    assert rebuilt.value is NaNChoice.FIRST


def test_problem_arguments_are_recorded_by_reference_without_uncopied() -> None:
    problem = Problem(_objective, 2, 1, np.array([-1.0]), [-1.0, -1.0], [1.0, 1.0])
    optimizer = Optimizer(problem=problem)
    argument = next(
        item for item in _record(optimizer).arguments if item.name == "problem"
    )
    optimizer_entry = _capture(optimizer)[Position.root()]
    listed = _capture(Value([problem]))[Position.root()]
    tupled = _capture(Value((problem,)))[Position.root()]
    mapped = _capture(Value({"problem": problem}))[Position.root()]

    assert optimizer_entry.parameters["problem"] is problem
    assert optimizer_entry.uncopied == ()
    assert argument.copied is True
    assert argument.value is problem
    assert listed.parameters["value"][0] is problem
    assert tupled.parameters["value"][0] is problem
    assert mapped.parameters["value"]["problem"] is problem

    locked = Problem(
        _LockedObjective(), 2, 1, np.array([-1.0]), [-1.0, -1.0], [1.0, 1.0]
    )
    locked_optimizer = Optimizer(problem=locked)
    locked_entry = _capture(locked_optimizer)[Position.root()]

    assert locked_entry.parameters["problem"] is locked
    assert locked_entry.uncopied == ()
