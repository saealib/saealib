"""Unit tests for saealib.registry: register/get/build/to_spec resolution."""

import json
import math

import numpy as np
import pytest
import yaml

from saealib import (
    Optimizer,
    load_preset,
    max_gen,
    save_preset,
)
from saealib.component import Component
from saealib.crossover import SBX
from saealib.evaluation_planner import Ratio
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.initializer import Random
from saealib.registry import (
    _REGISTRY,
    _inject_params,
    _strip_params,
    build,
    get,
    register,
    to_spec,
)
from saealib.strategy import Direct


def _contains_numpy_scalar(value) -> bool:
    if isinstance(value, np.generic):
        return True
    if isinstance(value, dict):
        return any(
            _contains_numpy_scalar(key) or _contains_numpy_scalar(item)
            for key, item in value.items()
        )
    if isinstance(value, list | tuple):
        return any(_contains_numpy_scalar(item) for item in value)
    return False


class Engine:
    def __init__(self, power: int = 100):
        self.power = power


class Car:
    def __init__(self, engine=None, wheels: int = 4):
        self.engine = engine
        self.wheels = wheels


class Convoy:
    """Constructor takes *args — exercises the vararg spec path."""

    def __init__(self, *vehicles):
        self.vehicles = vehicles


class OptionalOnly:
    def __init__(self, note: str = "default"):
        self.note = note


class Opaque:
    """Opts out of generic reflection via ``_registry_spec``."""

    def __init__(self, spec=None):
        self._registry_spec = spec


class Powered:
    """Takes a callable param — exercises the callable-ref spec path."""

    def __init__(self, kernel=None):
        self.kernel = kernel


class KwargsPlugin:
    """Constructor takes **kwargs, stored under the same-named attribute."""

    def __init__(self, **settings):
        self.settings = settings


class KwargsWithNamed:
    """Constructor takes a named param plus **kwargs."""

    def __init__(self, name="base", **settings):
        self.name = name
        self.settings = settings


class ModuleLevelFallback:
    def __init__(self, note: str = "default"):
        self.note = note


class RenamedParameterComponent(Component):
    def __init__(self, label: str = "default", scale: float = 2.0):
        self._label = label
        self.scale = scale * 2


class SettingsHolder(Component):
    def __init__(self, settings=None):
        self.settings = settings


class SharedArgumentComponent(Component):
    def __init__(self, shared=None):
        self.value = shared


class ReservedRngHolder(Component):
    def __init__(self, child, ratio=0.5, rng=None):
        self._child = child
        self._ratio = ratio
        self._rng = rng


class ComponentWithoutSerializableState:
    def __init__(self, required):
        self._required = required


class FreshEngine:
    def __init__(self, power: int):
        self.power = power


class FreshBox:
    def __init__(self, engine: FreshEngine):
        self.power = engine.power

    @property
    def engine(self):
        return FreshEngine(self.power)


class TestRegisterAndGet:
    def test_register_default_name(self):
        register()(Engine)
        assert get("Engine") is Engine

    def test_register_explicit_name(self):
        register("MyEngine")(Engine)
        assert get("MyEngine") is Engine

    def test_get_unknown_name_raises_validation_error(self):
        with pytest.raises(ValidationError):
            get("NoSuchThing")

    def test_get_dotted_path_resolves_without_registration(self):
        from collections import OrderedDict

        resolved = get("collections.OrderedDict")
        assert resolved is OrderedDict

    def test_get_dotted_path_bad_module_raises_validation_error(self):
        with pytest.raises(ValidationError):
            get("no.such.module.Thing")

    def test_get_dotted_path_bad_attr_raises_validation_error(self):
        with pytest.raises(ValidationError):
            get("collections.NoSuchClass")


class TestBuild:
    def setup_method(self):
        register("Engine")(Engine)
        register("Car")(Car)

    def test_build_passthrough_live_instance(self):
        instance = Engine(power=200)
        assert build(instance) is instance

    def test_build_from_bare_string(self):
        obj = build("Engine")
        assert isinstance(obj, Engine)
        assert obj.power == 100

    def test_build_from_spec_with_params(self):
        obj = build({"type": "Engine", "params": {"power": 250}})
        assert isinstance(obj, Engine)
        assert obj.power == 250

    def test_build_recurses_into_nested_spec(self):
        obj = build(
            {
                "type": "Car",
                "params": {"engine": {"type": "Engine", "params": {"power": 300}}},
            }
        )
        assert isinstance(obj, Car)
        assert isinstance(obj.engine, Engine)
        assert obj.engine.power == 300

    def test_build_recurses_through_top_level_lists_and_mappings(self):
        values = build(to_spec([Ratio(0.25)]))
        mapping = build(to_spec({"planner": Ratio(0.5)}))
        plain_mapping = build(
            {"planner": {"type": "evaluation_planner.Ratio", "params": {"ratio": 0.75}}}
        )

        assert isinstance(values[0], Ratio)
        assert values[0].ratio == 0.25
        assert isinstance(mapping["planner"], Ratio)
        assert mapping["planner"].ratio == 0.5
        assert isinstance(plain_mapping, dict)
        assert isinstance(plain_mapping["planner"], Ratio)
        assert isinstance(build("Engine"), Engine)

    def test_build_leaves_non_spec_params_untouched(self):
        obj = build({"type": "Car", "params": {"wheels": 3}})
        assert obj.wheels == 3
        assert obj.engine is None

    def test_build_preserves_plain_literal_marker_dictionary_as_data(self):
        payload = {"$literal": {"a": 1}}
        assert build(payload) == payload
        obj = build({"type": "Car", "params": {"engine": payload}})
        assert obj.engine == payload

    def test_builds_a_component_registered_under_literal_type_name(self):
        class LiteralNamed:
            def __init__(self, n: int = 42):
                self.n = n

        existing = _REGISTRY.get("$literal")
        register("$literal")(LiteralNamed)
        try:
            spec = to_spec(LiteralNamed())
            assert spec == {"type": "$literal", "params": {"n": 42}}
            rebuilt = build(spec)
            assert isinstance(rebuilt, LiteralNamed)
            assert rebuilt.n == 42
            assert build({"type": "$literal", "value": {"x": 1}}) == {"x": 1}
        finally:
            if existing is None:
                _REGISTRY.pop("$literal", None)
            else:
                _REGISTRY["$literal"] = existing

    def test_build_unknown_type_raises_validation_error(self):
        with pytest.raises(ValidationError):
            build({"type": "NoSuchThing", "params": {}})

    def test_build_unknown_param_raises_validation_error(self):
        with pytest.raises(ValidationError):
            build({"type": "Engine", "params": {"not_a_param": 1}})

    def test_build_missing_required_param_raises_validation_error(self):
        class Needy:
            def __init__(self, required_arg):
                self.required_arg = required_arg

        register("Needy")(Needy)
        with pytest.raises(ValidationError):
            build({"type": "Needy", "params": {}})


class TestBuildVarargs:
    def setup_method(self):
        register("Engine")(Engine)
        register("Convoy")(Convoy)

    def test_list_params_call_positionally(self):
        obj = build(
            {
                "type": "Convoy",
                "params": [
                    {"type": "Engine", "params": {"power": 1}},
                    {"type": "Engine", "params": {"power": 2}},
                ],
            }
        )
        assert isinstance(obj, Convoy)
        assert [v.power for v in obj.vehicles] == [1, 2]

    def test_empty_list_params(self):
        obj = build({"type": "Convoy", "params": []})
        assert obj.vehicles == ()


class TestBuildCallableRef:
    def setup_method(self):
        register("Powered")(Powered)

    def test_build_resolves_callable_ref_param(self):
        import math

        obj = build(
            {"type": "Powered", "params": {"kernel": {"callable": "math.isnan"}}}
        )
        assert obj.kernel is math.isnan

    def test_build_top_level_callable_ref(self):
        import math

        assert build({"callable": "math.isnan"}) is math.isnan


class TestToSpec:
    def setup_method(self):
        register("Engine")(Engine)
        register("Car")(Car)
        register("Convoy")(Convoy)
        register("OptionalOnly")(OptionalOnly)
        register("Opaque")(Opaque)
        register("Powered")(Powered)
        register("KwargsPlugin")(KwargsPlugin)
        register("KwargsWithNamed")(KwargsWithNamed)

    @pytest.mark.parametrize(
        "value", [None, True, 1, 1.5, "s", [1, 2], (1, 2), {"a": 1}]
    )
    def test_primitives_and_containers_pass_through_structurally(self, value):
        assert to_spec(value) == (list(value) if isinstance(value, tuple) else value)

    def test_numpy_array_becomes_list(self):
        assert to_spec(np.array([1.0, 2.0])) == [1.0, 2.0]

    @pytest.mark.parametrize(
        ("scalar", "python_value"),
        [
            pytest.param(np.float32(5.5), 5.5, id="float32"),
            pytest.param(np.float64(5.5), 5.5, id="float64"),
            pytest.param(np.int32(-2), -2, id="int32"),
            pytest.param(np.int64(5), 5, id="int64"),
            pytest.param(np.bool_(True), True, id="bool"),
            pytest.param(np.str_("label"), "label", id="str"),
        ],
    )
    @pytest.mark.parametrize(
        "container", ["direct", "list", "tuple", "dict", "object_array"]
    )
    def test_numpy_scalars_round_trip_through_json_and_build(
        self, scalar, python_value, container
    ):
        if container == "direct":
            value, expected = scalar, python_value
        elif container == "list":
            value, expected = [scalar], [python_value]
        elif container == "tuple":
            value, expected = (scalar,), [python_value]
        elif container == "dict":
            value, expected = {"item": scalar}, {"item": python_value}
        else:
            value = np.array([scalar], dtype=object)
            expected = [python_value]

        spec = to_spec(SettingsHolder(value))
        loaded = json.loads(json.dumps(spec))
        rebuilt = build(loaded)

        assert not _contains_numpy_scalar(spec)
        assert not _contains_numpy_scalar(loaded)
        assert not _contains_numpy_scalar(rebuilt.settings)
        assert rebuilt.settings == expected

    @pytest.mark.parametrize(
        "scalar",
        [
            pytest.param(np.complex128(1 + 2j), id="complex"),
            pytest.param(np.array([1 + 2j]), id="complex_array"),
            pytest.param(np.datetime64("2020-01-01"), id="datetime64"),
            pytest.param(np.datetime64("2020-01-01", "ns"), id="datetime64_ns"),
            pytest.param(
                np.array(["2020-01-01"], dtype="datetime64[D]"),
                id="datetime64_array",
            ),
            pytest.param(np.timedelta64(5, "ns"), id="timedelta64_ns"),
            pytest.param(np.void(b"abc"), id="void"),
        ],
    )
    def test_numpy_value_without_plain_python_value_is_refused_with_path(self, scalar):
        with pytest.raises(
            ValidationError,
            match=r"value\['settings'\]\['items'\]\[0\].*NumPy (scalar|array)",
        ):
            to_spec(SettingsHolder({"items": [scalar]}))

    def test_function_becomes_callable_ref(self):
        import math

        assert to_spec(math.isnan) == {"callable": "math.isnan"}

    def test_registered_instance_reflects_constructor_params(self):
        obj = Engine(power=42)
        assert to_spec(obj) == {"type": "Engine", "params": {"power": 42}}

    def test_component_arguments_prefer_live_same_named_attributes(self):
        component = RenamedParameterComponent(label="kept", scale=1.5)
        spec = to_spec(component)
        assert spec["params"] == {"label": "kept", "scale": 3.0}
        rebuilt = build(spec)
        assert rebuilt._label == "kept"
        assert rebuilt.scale == 6.0

    def test_live_crossover_probability_is_serialized(self):
        operator = SBX(prob=0.9, eta=15.0)
        operator.prob = 0.5
        spec = to_spec(operator)
        assert spec["params"]["prob"] == pytest.approx(0.5)
        rebuilt = build(spec)
        assert rebuilt.prob == pytest.approx(0.5)

    def test_component_without_a_construction_record_is_refused(self):
        component = RenamedParameterComponent.__new__(RenamedParameterComponent)
        component._label = "raw"
        with pytest.raises(ValidationError, match="no construction record"):
            to_spec(component)

    @pytest.mark.parametrize(
        "settings",
        [
            {"type": "custom", "x": 1},
            {"callable": "math.isnan"},
            {"nested": {"type": "custom"}, "items": [{"callable": "math.isnan"}]},
        ],
        ids=["type_key", "callable_key", "nested"],
    )
    def test_user_dictionaries_survive_a_spec_round_trip(self, settings):
        spec = to_spec(SettingsHolder(settings))
        rebuilt = build(spec)
        assert rebuilt.settings == settings

    def test_reserved_rng_argument_serializes_the_construction_record(self):
        register("RegistryReservedRngHolder")(ReservedRngHolder)
        child = SBX(prob=0.9, eta=15.0)
        alias = ReservedRngHolder(child, ratio=0.42, rng=17)
        spec = to_spec(alias)
        assert spec["params"]["ratio"] == pytest.approx(0.42)
        assert spec["params"]["rng"] == 17
        rebuilt = build(spec)
        assert rebuilt._ratio == pytest.approx(0.42)
        assert rebuilt._rng == 17
        assert to_spec(rebuilt) == spec

    def test_build_reads_existing_stage_metadata(self):
        obj = build(
            {
                "type": "Engine",
                "params": {"power": 3},
                "_registry_stage_metadata": {"label": "stored"},
            }
        )
        assert obj.power == 3
        assert obj.label == "stored"

    def test_nested_registered_instance_recurses(self):
        car = Car(engine=Engine(power=7), wheels=3)
        assert to_spec(car) == {
            "type": "Car",
            "params": {
                "engine": {"type": "Engine", "params": {"power": 7}},
                "wheels": 3,
            },
        }

    def test_unregistered_class_falls_back_to_dotted_path_type(self):
        spec = to_spec(ModuleLevelFallback(note="x"))
        assert spec == {
            "type": f"{__name__}.{ModuleLevelFallback.__qualname__}",
            "params": {"note": "x"},
        }

    def test_local_reflected_type_is_rejected_with_location(self):
        class NotRegistered:
            def __init__(self, note: str = "default"):
                self.note = note

        with pytest.raises(ValidationError, match="value"):
            to_spec(NotRegistered(note="x"))

    def test_local_component_type_requires_importable_name(self):
        class LocalComponent:
            pass

        with pytest.raises(ValidationError, match=r"value.*not importable"):
            to_spec(LocalComponent())

    def test_missing_optional_attr_is_omitted(self):
        obj = OptionalOnly()
        del obj.note
        assert to_spec(obj) == {"type": "OptionalOnly", "params": {}}

    def test_missing_required_attr_raises_validation_error(self):
        class Hiding:
            def __init__(self, required_arg):
                pass  # does not store self.required_arg

        register("Hiding")(Hiding)
        with pytest.raises(ValidationError):
            to_spec(Hiding(1))

    def test_var_positional_becomes_list_params(self):
        convoy = Convoy(Engine(power=1), Engine(power=2))
        assert to_spec(convoy) == {
            "type": "Convoy",
            "params": [
                {"type": "Engine", "params": {"power": 1}},
                {"type": "Engine", "params": {"power": 2}},
            ],
        }

    def test_var_positional_missing_attr_raises_validation_error(self):
        class BadConvoy:
            def __init__(self, *vehicles):
                pass  # does not store self.vehicles

        register("BadConvoy")(BadConvoy)
        with pytest.raises(ValidationError):
            to_spec(BadConvoy())

    def test_var_positional_with_keyword_settings_raises_validation_error(self):
        class Both:
            def __init__(self, *args, **settings):
                self.args = args
                self.settings = settings

        register("BothVarargsKwargs")(Both)
        with pytest.raises(ValidationError, match=r"BothVarargsKwargs.*settings"):
            to_spec(Both(1, 2, alpha=3))

    def test_var_positional_without_keyword_settings_round_trips(self):
        class PositionalOnly:
            def __init__(self, *args, **settings):
                self.args = args
                self.settings = settings

        register("PositionalOnly")(PositionalOnly)
        obj = PositionalOnly(1, 2)
        assert to_spec(obj) == {"type": "PositionalOnly", "params": [1, 2]}
        rebuilt = build(to_spec(obj))
        assert rebuilt.args == (1, 2)
        assert rebuilt.settings == {}

    def test_var_positional_with_empty_settings_attribute_round_trips(self):
        class EmptySettings:
            def __init__(self, *args, **settings):
                self.args = args
                self.settings = settings

        register("EmptySettings")(EmptySettings)
        obj = EmptySettings(1, 2)
        obj.settings = {}
        rebuilt = build(to_spec(obj))
        assert rebuilt.args == (1, 2)
        assert rebuilt.settings == {}

    def test_var_positional_without_settings_attribute_round_trips(self):
        class UnstoredSettings:
            def __init__(self, *args, **settings):
                self.args = args

        register("UnstoredSettings")(UnstoredSettings)
        rebuilt = build(to_spec(UnstoredSettings(1, 2)))
        assert rebuilt.args == (1, 2)

    def test_registry_spec_hook_used_instead_of_reflection(self):
        obj = Opaque(spec={"type": "whatever", "params": {"x": 1}})
        assert to_spec(obj) == {"type": "whatever", "params": {"x": 1}}

    def test_missing_registry_spec_names_the_nested_argument(self):
        with pytest.raises(ValidationError, match=r"value.*engine.*no recorded spec"):
            to_spec(Car(engine=Opaque(spec=None)))

    def test_missing_constructor_state_names_the_nested_argument(self):
        with pytest.raises(ValidationError, match=r"value.*engine.*required"):
            to_spec(Car(engine=ComponentWithoutSerializableState(7)))

    def test_equal_distinct_components_remain_serializable(self):
        specs = to_spec([Engine(power=7), Engine(power=7)])
        assert specs[0] == specs[1]

    def test_shared_component_names_both_locations(self):
        shared = Engine(power=7)
        with pytest.raises(ValidationError, match=r"1.*shares.*0.*separate instances"):
            to_spec([shared, shared])

    def test_round_trip_build_to_spec_build(self):
        original = Car(engine=Engine(power=9), wheels=6)
        rebuilt = build(to_spec(original))
        assert isinstance(rebuilt, Car)
        assert rebuilt.wheels == 6
        assert rebuilt.engine.power == 9

    def test_round_trip_varargs(self):
        original = Convoy(Engine(power=1), Engine(power=2))
        rebuilt = build(to_spec(original))
        assert isinstance(rebuilt, Convoy)
        assert [v.power for v in rebuilt.vehicles] == [1, 2]

    def test_round_trip_function_param(self):
        import math

        original = Powered(kernel=math.isnan)
        spec = to_spec(original)
        assert spec == {
            "type": "Powered",
            "params": {"kernel": {"callable": "math.isnan"}},
        }
        rebuilt = build(spec)
        assert rebuilt.kernel is math.isnan

    def test_build_recurses_through_lists_and_plain_mappings(self):
        spec = {
            "type": "Car",
            "params": {
                "engine": [
                    {"type": "Engine", "params": {"power": 3}},
                    {
                        "metadata": {
                            "engine": {"type": "Engine", "params": {"power": 4}}
                        }
                    },
                ]
            },
        }
        rebuilt = build(spec)
        assert isinstance(rebuilt.engine[0], Engine)
        assert isinstance(rebuilt.engine[1]["metadata"]["engine"], Engine)
        assert rebuilt.engine[1]["metadata"]["engine"].power == 4

    def test_repeated_container_metadata_is_serializable(self):
        metadata = [1, {"label": "same"}]
        assert to_spec({"left": metadata, "right": metadata}) == {
            "left": [1, {"label": "same"}],
            "right": [1, {"label": "same"}],
        }

    def test_reference_cycle_is_rejected_with_location(self):
        values = []
        values.append(values)
        with pytest.raises(ValidationError, match=r"value.*cycle"):
            to_spec(values)

    def test_temporary_property_values_do_not_look_shared(self):
        register("FreshEngine")(FreshEngine)
        register("FreshBox")(FreshBox)

        boxes = [FreshBox(FreshEngine(power)) for power in range(20)]
        spec = to_spec(boxes)

        assert len(spec) == 20
        assert [item["params"]["engine"]["params"]["power"] for item in spec] == list(
            range(20)
        )

    def test_lambda_error_names_component_location(self):
        with pytest.raises(ValidationError, match=r"value.*kernel"):
            to_spec(Powered(kernel=lambda value: value))

    def test_no_init_class_serializes_with_empty_params(self):
        class NoInit:
            pass

        register("NoInit")(NoInit)
        assert to_spec(NoInit()) == {"type": "NoInit", "params": {}}

    def test_no_init_class_round_trips(self):
        class RoundTrip:
            pass

        register("RoundTrip")(RoundTrip)
        rebuilt = build(to_spec(RoundTrip()))
        assert isinstance(rebuilt, RoundTrip)

    def test_var_keyword_attrs_merged_into_params(self):
        obj = KwargsPlugin(alpha=1, beta="two")
        assert to_spec(obj) == {
            "type": "KwargsPlugin",
            "params": {"alpha": 1, "beta": "two"},
        }

    def test_var_keyword_round_trips(self):
        original = KwargsPlugin(alpha=1, beta="two")
        rebuilt = build(to_spec(original))
        assert isinstance(rebuilt, KwargsPlugin)
        assert rebuilt.settings == {"alpha": 1, "beta": "two"}

    def test_var_keyword_merged_alongside_named_params(self):
        obj = KwargsWithNamed(name="custom", scale=2.0)
        assert to_spec(obj) == {
            "type": "KwargsWithNamed",
            "params": {"name": "custom", "scale": 2.0},
        }

    def test_var_keyword_nested_spec_value_recurses(self):
        original = KwargsPlugin(engine=Engine(power=5))
        spec = to_spec(original)
        assert spec == {
            "type": "KwargsPlugin",
            "params": {"engine": {"type": "Engine", "params": {"power": 5}}},
        }
        rebuilt = build(spec)
        assert rebuilt.settings["engine"].power == 5

    def test_var_keyword_missing_attr_raises_validation_error(self):
        class DropsKwargs:
            def __init__(self, **settings):
                pass

        register("DropsKwargs")(DropsKwargs)
        with pytest.raises(ValidationError, match=r"DropsKwargs.*settings"):
            to_spec(DropsKwargs(alpha=1))

    def test_var_keyword_non_mapping_attr_raises_validation_error(self):
        class ListKwargs:
            def __init__(self, **settings):
                self.settings = list(settings)

        register("ListKwargs")(ListKwargs)
        with pytest.raises(ValidationError, match=r"not a.*mapping"):
            to_spec(ListKwargs(alpha=1))

    def test_var_keyword_key_colliding_with_named_param_raises(self):
        class Colliding:
            def __init__(self, name="base", **settings):
                self.name = name
                self.settings = {"name": "shadow", "extra": 1}

        register("Colliding")(Colliding)
        with pytest.raises(ValidationError, match=r"'name'.*collides"):
            to_spec(Colliding())

    def test_lambda_raises_validation_error(self):
        with pytest.raises(ValidationError):
            to_spec(lambda x: x)

    def test_nested_function_raises_validation_error(self):
        def inner(x):
            return x

        with pytest.raises(ValidationError):
            to_spec(inner)


class TestStripParams:
    def test_strips_key_from_flat_spec(self):
        spec = {"type": "Engine", "params": {"power": 1, "dim": 3}}
        stripped = _strip_params(spec, "dim")
        assert stripped == {"type": "Engine", "params": {"power": 1}}

    def test_strips_recursively_from_nested_dict_params(self):
        spec = {
            "type": "Car",
            "params": {
                "engine": {"type": "Engine", "params": {"power": 1, "direction": [1]}},
                "dim": 3,
            },
        }
        stripped = _strip_params(spec, "dim", "direction")
        assert stripped == {
            "type": "Car",
            "params": {"engine": {"type": "Engine", "params": {"power": 1}}},
        }

    def test_strips_recursively_from_list_params(self):
        spec = {
            "type": "Convoy",
            "params": [{"type": "Engine", "params": {"power": 1, "dim": 3}}],
        }
        stripped = _strip_params(spec, "dim")
        assert stripped == {
            "type": "Convoy",
            "params": [{"type": "Engine", "params": {"power": 1}}],
        }

    def test_is_non_destructive(self):
        spec = {"type": "Engine", "params": {"power": 1, "dim": 3}}
        _strip_params(spec, "dim")
        assert spec == {"type": "Engine", "params": {"power": 1, "dim": 3}}

    def test_leaves_literal_control_mapping_untouched(self):
        spec = {"type": "$literal", "value": {"dim": 3}}
        assert _strip_params(spec, "dim") == spec


class TestTopLevelExport:
    def test_register_importable_from_top_level(self):
        import saealib

        assert saealib.register is register
        assert "register" in saealib.__all__

    def test_get_build_to_spec_not_exported_at_top_level(self):
        import saealib

        assert "build" not in saealib.__all__
        assert "get" not in saealib.__all__
        assert "to_spec" not in saealib.__all__
        assert not hasattr(saealib, "build")
        assert not hasattr(saealib, "get")
        assert not hasattr(saealib, "to_spec")

    def test_get_build_to_spec_importable_via_registry_namespace(self):
        import saealib.registry

        assert saealib.registry.build is build
        assert saealib.registry.get is get
        assert saealib.registry.to_spec is to_spec


class TestInjectParams:
    def setup_method(self):
        register("Engine")(Engine)
        register("Car")(Car)

    def test_injects_missing_param(self):
        spec = {"type": "Engine", "params": {}}
        injected = _inject_params(spec, power=250)
        assert injected == {"type": "Engine", "params": {"power": 250}}

    def test_does_not_overwrite_existing_param(self):
        spec = {"type": "Engine", "params": {"power": 42}}
        injected = _inject_params(spec, power=250)
        assert injected == {"type": "Engine", "params": {"power": 42}}

    def test_does_not_inject_param_absent_from_signature(self):
        spec = {"type": "Engine", "params": {}}
        injected = _inject_params(spec, not_a_param=1)
        assert injected == {"type": "Engine", "params": {}}

    def test_injects_into_nested_spec(self):
        spec = {
            "type": "Car",
            "params": {"engine": {"type": "Engine", "params": {}}, "wheels": 4},
        }
        injected = _inject_params(spec, power=99)
        assert injected == {
            "type": "Car",
            "params": {
                "engine": {"type": "Engine", "params": {"power": 99}},
                "wheels": 4,
            },
        }

    def test_is_non_destructive(self):
        spec = {"type": "Engine", "params": {}}
        _inject_params(spec, power=250)
        assert spec == {"type": "Engine", "params": {}}

    def test_leaves_literal_control_mapping_untouched(self):
        spec = {"type": "$literal", "value": {"power": 1}}
        assert _inject_params(spec, power=250) == spec


def test_a_name_another_class_holds_is_refused():
    from saealib.registry import get

    original = get("surrogate.RBF")

    class RBF:
        pass

    with pytest.raises(ValidationError, match=r"surrogate\.RBF.*already registered"):
        register("surrogate.RBF")(RBF)
    assert get("surrogate.RBF") is original
    register("RenamedRBFSurrogate")(RBF)
    assert get("RenamedRBFSurrogate") is RBF


def test_defining_the_same_class_again_replaces_the_registration():
    from saealib.registry import get

    def define():
        @register()
        class RedefinedInPlace:
            pass

        return RedefinedInPlace

    first, second = define(), define()
    assert first is not second
    assert get("RedefinedInPlace") is second


def test_a_default_name_held_by_another_class_is_refused():
    register()(Engine)
    other = type("Engine", (), {"__qualname__": "Other.Engine"})
    with pytest.raises(ValidationError, match=r"'Engine' is already registered"):
        register()(other)
    assert get("Engine") is Engine


def _assert_same_shared_value(actual, expected) -> None:
    assert type(actual) is type(expected)
    if type(expected) is np.ndarray:
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.flags.writeable is False
        assert np.array_equal(actual, expected, equal_nan=True)
    elif type(expected) is tuple:
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_same_shared_value(left, right)
    elif type(expected) is float and math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == expected


_SHARED_VALUE_CASES = [
    pytest.param(True, id="bool"),
    pytest.param(7, id="int"),
    pytest.param(-12, id="negative-int"),
    pytest.param(1.5, id="float"),
    pytest.param(-0.0, id="negative-zero"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="negative-inf"),
    pytest.param(1.5 - 2.5j, id="complex"),
    pytest.param(2j, id="imaginary"),
    pytest.param("text", id="str"),
    pytest.param("日本語", id="unicode"),
    pytest.param(None, id="none"),
    pytest.param(np.array(3.5, dtype=np.float32), id="zero-dimensional"),
    pytest.param(np.zeros((0,), dtype=np.int32), id="empty-one-dimensional"),
    pytest.param(np.zeros((0, 3), dtype=np.float32), id="empty-row-shape"),
    pytest.param(np.zeros((2, 0), dtype=np.int16), id="empty-column-shape"),
    pytest.param(
        np.array([[True, False], [False, True]], dtype=np.bool_), id="array-bool"
    ),
    pytest.param(np.array([-1, 2], dtype=np.int8), id="array-int8"),
    pytest.param(np.array([1, 255], dtype=np.uint8), id="array-uint8"),
    pytest.param(np.array([-1, 2], dtype=np.int16), id="array-int16"),
    pytest.param(np.array([1, 65535], dtype=np.uint16), id="array-uint16"),
    pytest.param(np.array([-1, 2], dtype=np.int32), id="array-int32"),
    pytest.param(np.array([1, 4294967295], dtype=np.uint32), id="array-uint32"),
    pytest.param(np.array([-1, 2], dtype=np.int64), id="array-int64"),
    pytest.param(np.array([1, 2**63], dtype=np.uint64), id="array-uint64"),
    pytest.param(np.array([1.5, -2.25], dtype=np.float16), id="array-float16"),
    pytest.param(np.array([1.5, -2.25], dtype=np.float32), id="array-float32"),
    pytest.param(np.array([1.5, float("nan")], dtype=np.float64), id="array-float64"),
    pytest.param(np.array([1 + 2j, -3j], dtype=np.complex64), id="array-complex64"),
    pytest.param(np.array([1 + 2j, -3j], dtype=np.complex128), id="array-complex128"),
    pytest.param(
        (1, (2.5, "x", (None, 3 + 4j)), np.array([1, 2], dtype=np.int16), ()),
        id="nested-tuple",
    ),
]


@pytest.mark.parametrize("value", _SHARED_VALUE_CASES)
def test_shared_start_values_round_trip_through_spec_yaml_and_preset(
    value, tmp_path
) -> None:
    optimizer = Optimizer(shared={"v": value})

    spec = to_spec(optimizer)
    text = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
    rebuilt = build(yaml.safe_load(text))
    _assert_same_shared_value(
        rebuilt._shared_values["v"], optimizer._shared_values["v"]
    )

    path = save_preset(optimizer, tmp_path / "shared.yaml")
    loaded = Optimizer(**load_preset(path))
    _assert_same_shared_value(loaded._shared_values["v"], optimizer._shared_values["v"])


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.longdouble), id="longdouble"),
        pytest.param(np.dtype(np.clongdouble), id="clongdouble"),
    ],
)
def test_wide_shared_array_dtypes_are_refused_without_changing_files(
    dtype, tmp_path
) -> None:
    optimizer = Optimizer(shared={"wide": np.ones(2, dtype=dtype)})
    with pytest.raises(ConfigurationError) as refused:
        to_spec(optimizer)
    assert refused.value.code == "shared_values_not_serializable"
    assert "wide" in str(refused.value)
    assert str(dtype) in str(refused.value)
    assert "astype" in str(refused.value)

    existing = tmp_path / "existing.yaml"
    existing.write_text("keep\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as refused_save:
        save_preset(optimizer, existing)
    assert refused_save.value.code == "shared_values_not_serializable"
    assert existing.read_text(encoding="utf-8") == "keep\n"

    absent = tmp_path / "absent.yaml"
    with pytest.raises(ConfigurationError):
        save_preset(optimizer, absent)
    assert not absent.exists()


def test_shared_start_value_named_type_round_trips_as_data(tmp_path) -> None:
    optimizer = Optimizer(shared={"type": 1, "callable": 2})
    spec = to_spec(optimizer)
    rebuilt = build(yaml.safe_load(yaml.safe_dump(spec)))
    assert rebuilt._shared_values == {"type": 1, "callable": 2}
    path = save_preset(optimizer, tmp_path / "marker_names.yaml")
    loaded = Optimizer(**load_preset(path))
    assert loaded._shared_values == {"type": 1, "callable": 2}


def test_user_component_shared_argument_is_not_written_in_special_form() -> None:
    spec = to_spec(SharedArgumentComponent(shared=(1, 2)))
    assert spec["params"]["shared"] == [1, 2]

    spec = to_spec(SharedArgumentComponent(shared=np.array([1.0, 2.0])))
    assert spec["params"]["shared"] == [1.0, 2.0]


def test_optimizer_without_shared_values_keeps_its_spec_and_preset_shape(
    tmp_path,
) -> None:
    optimizer = Optimizer(
        strategy=Direct(),
        initializer=Random(1, 1),
        termination=max_gen(1),
    )
    spec = to_spec(optimizer)
    assert spec["params"]["shared"] is None
    assert to_spec(Optimizer(shared={}))["params"]["shared"] == {}

    path = save_preset(optimizer, tmp_path / "plain.yaml")
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "shared" not in saved


def test_optimizer_without_private_shared_values_counts_as_empty(tmp_path) -> None:
    optimizer = Optimizer(
        strategy=Direct(),
        initializer=Random(1, 1),
        termination=max_gen(1),
        shared={"v": 1},
    )
    del optimizer._shared_values

    spec = to_spec(optimizer)
    assert spec["params"]["shared"] is None
    assert build(spec)._shared_values == {}

    path = save_preset(optimizer, tmp_path / "old_pickle.yaml")
    loaded = load_preset(path)
    assert "shared" not in loaded
    assert Optimizer(**loaded)._shared_values == {}


_SHARED_MARKER_NAMES = (
    "type",
    "params",
    "callable",
    "value",
    "$literal",
    "unknown",
    "_registry_stage_metadata",
)
_SHARED_MARKER_VALUES = [
    pytest.param(True, id="bool"),
    pytest.param(3, id="int"),
    pytest.param(1.5, id="float"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(1 + 2j, id="complex"),
    pytest.param("Foo", id="str"),
    pytest.param(None, id="none"),
    pytest.param(("Foo", (1, "Bar")), id="nested-tuple-strings"),
    pytest.param(np.array([1, 2], dtype=np.int32), id="array"),
    pytest.param(np.zeros((0, 3), dtype=np.float32), id="empty-array"),
]


@pytest.mark.parametrize("name", _SHARED_MARKER_NAMES)
@pytest.mark.parametrize("value", _SHARED_MARKER_VALUES)
def test_shared_marker_names_round_trip_every_kind_through_preset(
    name, value, tmp_path
) -> None:
    optimizer = Optimizer(shared={name: value})

    path = save_preset(optimizer, tmp_path / "marker.yaml")
    loaded = Optimizer(**load_preset(path))

    _assert_same_shared_value(
        loaded._shared_values[name], optimizer._shared_values[name]
    )


def test_marker_strings_inside_unknown_entry_and_tuple_use_builtins_str(
    tmp_path,
) -> None:
    optimizer = Optimizer(shared={"unknown": "Foo", "v": ("Bar", (1, "Baz"))})
    path = save_preset(optimizer, tmp_path / "marker_strings.yaml")
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert saved["shared"]["unknown"] == {
        "type": "builtins.str",
        "params": ["Foo"],
    }
    tuple_parts = saved["shared"]["v"]["params"][0]
    assert tuple_parts[0] == {"type": "builtins.str", "params": ["Bar"]}
    assert tuple_parts[1]["params"][0][1] == {
        "type": "builtins.str",
        "params": ["Baz"],
    }

    loaded = Optimizer(**load_preset(path))
    assert loaded._shared_values == {
        "unknown": "Foo",
        "v": ("Bar", (1, "Baz")),
    }
