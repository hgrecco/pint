from decimal import Decimal
from fractions import Fraction

import pytest

from pint import Context, ConversionPath, DimensionalityError, UndefinedUnitError
from pint.conversion import (
    ContextStep,
    ReferenceStep,
    ScaleStep,
    _conversion_capture,
    _ConversionCapture,
)
from pint.facets.plain import PlainRegistry


def test_scale_path_with_cold_and_warm_cache(func_registry):
    quantity = func_registry.Quantity(1, "ft")

    converted, path = quantity.steps_to("in")
    again, warm_path = quantity.steps_to("in")

    assert converted == again == quantity.to("in")
    assert converted.magnitude == 12
    assert quantity.magnitude == 1
    assert isinstance(path, ConversionPath)
    assert path == warm_path
    assert path.source_units == {"foot": 1}
    assert path.target_units == {"inch": 1}
    (step,) = path.steps
    assert isinstance(step, ScaleStep)
    assert step.source_units == path.source_units
    assert step.target_units == path.target_units
    assert step.factor == 12
    assert step.definitions[0].reference_units == {"yard": 1}
    assert [(term.unit, term.exponent) for term in step.definitions] == [
        ("foot", 1),
        ("yard", 1),
        ("inch", -1),
        ("yard", -1),
    ]


def test_compound_unit_definitions(sess_registry):
    ureg = sess_registry
    quantity = ureg.Quantity(60, "mi**2 / h")

    converted, path = quantity.steps_to(ureg.Unit("km**2 / min"))

    assert converted == quantity.to("km**2 / min")
    (step,) = path.steps
    terms = {term.unit: term for term in step.definitions}
    assert terms["yard"].exponent == 2
    assert terms["kilometer"].scale == 1000
    assert terms["kilometer"].exponent == -2
    assert terms["hour"].exponent == -1


def test_identity_and_dimensionless_paths(sess_registry):
    ureg = sess_registry
    quantity = ureg.Quantity(2, "meter")
    converted, path = quantity.steps_to("m")

    assert converted == quantity
    assert converted is not quantity
    assert not path.steps

    percent = ureg.Quantity(25, "percent")
    converted, path = percent.steps_to()

    assert converted == percent.to()
    assert path.target_units == {}
    assert path.steps[0].factor == 0.01


def test_waypoints_match_chained_conversions(sess_registry):
    ureg = sess_registry
    quantity = ureg.Quantity(2, "foot")

    centimeters, first = quantity.steps_to("cm")
    meters, second = centimeters.steps_to(ureg.meter)
    inches, third = meters.steps_to("inch")
    converted, path = quantity.steps_to("inch", through=["cm", ureg.meter])

    assert converted == inches
    assert path.source_units == first.source_units
    assert path.target_units == third.target_units
    assert path.steps == first.steps + second.steps + third.steps
    assert [step.target_units for step in path.steps] == [
        {"centimeter": 1},
        {"meter": 1},
        {"inch": 1},
    ]


def test_empty_waypoints_use_the_direct_path(sess_registry):
    quantity = sess_registry.Quantity(2, "meter")

    assert quantity.steps_to("inch", through=[]) == quantity.steps_to("inch")


def test_waypoint_round_trip_with_repeated_units(sess_registry):
    quantity = sess_registry.Quantity(2, "meter")

    converted, path = quantity.steps_to("meter", through=("cm", "cm"))

    assert converted == quantity
    assert path.source_units == path.target_units == {"meter": 1}
    assert [step.target_units for step in path.steps] == [
        {"centimeter": 1},
        {"meter": 1},
    ]


def test_waypoints_must_be_a_sequence_of_targets(sess_registry):
    quantity = sess_registry.Quantity(2, "meter")

    with pytest.raises(TypeError, match="through must be a sequence"):
        quantity.steps_to("inch", through="cm")


def test_incompatible_waypoint_raises_for_the_failed_leg(sess_registry):
    quantity = sess_registry.Quantity(2, "meter")

    with pytest.raises(DimensionalityError) as exc:
        quantity.steps_to("inch", through=["cm", "second"])

    assert str(exc.value.units1) == "centimeter"
    assert str(exc.value.units2) == "second"


@pytest.mark.parametrize("magnitude", [Decimal("2.5"), Fraction(5, 2)])
def test_scale_path_reports_the_coerced_factor(sess_registry, magnitude):
    quantity = sess_registry.Quantity(magnitude, "foot")
    converted, path = quantity.steps_to("inch")

    assert converted == quantity.to("inch")
    assert isinstance(path.steps[0].factor, type(magnitude))


def test_offset_path(sess_registry):
    quantity = sess_registry.Quantity(0, "degC")
    converted, path = quantity.steps_to("degF")

    assert converted == quantity.to("degF")
    to_reference, scale, from_reference = path.steps
    assert isinstance(to_reference, ReferenceStep)
    assert to_reference.direction == "to_reference"
    assert to_reference.target_units == {"kelvin": 1}
    assert to_reference.converter.offset == 273.15
    assert isinstance(scale, ScaleStep)
    assert scale.factor == 1
    assert isinstance(from_reference, ReferenceStep)
    assert from_reference.direction == "from_reference"
    assert from_reference.source_units == {"kelvin": 1}


@pytest.mark.parametrize(
    ("source", "target", "index", "direction"),
    [("dBm", "mW", 0, "to_reference"), ("mW", "dBm", -1, "from_reference")],
)
def test_logarithmic_path(sess_registry, source, target, index, direction):
    quantity = sess_registry.Quantity(10, source)
    converted, path = quantity.steps_to(target)

    assert converted == quantity.to(target)
    step = path.steps[index]
    assert isinstance(step, ReferenceStep)
    assert step.direction == direction
    assert step.converter.logbase == 10


def test_spectroscopy_path(sess_registry):
    quantity = sess_registry.Quantity(540, "nm")
    converted, path = quantity.steps_to("eV", "spectroscopy", n=1.5)

    assert converted == quantity.to("eV", "spectroscopy", n=1.5)
    first, second, scale = path.steps
    assert isinstance(first, ContextStep)
    assert isinstance(second, ContextStep)
    assert first.context_name == second.context_name == "spectroscopy"
    assert first.target_dimensionality == second.source_dimensionality
    assert first.target_units == second.source_units
    assert second.target_units == scale.source_units


def test_spectroscopy_path_through_terahertz(sess_registry):
    quantity = sess_registry.Quantity(540, "nm")
    expected = quantity.to("THz", "spectroscopy", n=1.5).to("eV", "spectroscopy", n=1.5)

    converted, path = quantity.steps_to("eV", "spectroscopy", through=["THz"], n=1.5)

    assert converted == expected
    to_frequency, to_thz, to_energy, to_ev = path.steps
    assert isinstance(to_frequency, ContextStep)
    assert isinstance(to_thz, ScaleStep)
    assert isinstance(to_energy, ContextStep)
    assert isinstance(to_ev, ScaleStep)
    assert to_frequency.context_name == to_energy.context_name == "spectroscopy"
    assert to_thz.target_units == to_energy.source_units == {"terahertz": 1}
    assert to_ev.target_units == {"electron_volt": 1}


def test_context_precedence_and_nested_conversion_scope(func_registry):
    ureg = func_registry
    calls = []
    nested_paths = []

    def length_to_time(registry, quantity, factor):
        calls.append("winning")
        length, nested_path = quantity.steps_to("cm")
        nested_paths.append(nested_path)
        return registry.Quantity(length.m_as("m") * factor, "s")

    def time_to_mass(registry, quantity, factor):
        calls.append("next")
        return registry.Quantity(quantity.m_as("s") * factor, "kg")

    shadowed = Context("shadowed")
    shadowed.add_transformation(
        "[length]", "[time]", lambda *_: pytest.fail("shadowed")
    )
    winning = Context("winning")
    winning.add_transformation("[length]", "[time]", length_to_time)
    following = Context("next")
    following.add_transformation("[time]", "[mass]", time_to_mass)
    quantity = ureg.Quantity(2, "m")

    with ureg.context(shadowed, winning, following):
        converted, path = quantity.steps_to("g", factor=3)

    assert converted == ureg.Quantity(18_000, "g")
    assert calls == ["winning", "next"]
    assert [step.context_name for step in path.steps[:2]] == calls
    assert isinstance(path.steps[2], ScaleStep)
    assert len(path.steps) == 3
    (nested,) = nested_paths
    assert len(nested.steps) == 1
    assert nested.steps[0].factor == 100


def test_active_context_unit_definitions(func_registry):
    quantity = func_registry.Quantity(1, "pound")
    baseline = quantity.to("kg")
    context = Context("recipe")
    context.redefine("pound = 0.5 * kilogram")

    converted, path = quantity.steps_to("kg", context)

    assert converted == quantity.to("kg", context)
    assert quantity.to("kg") == baseline
    (step,) = path.steps
    assert step.factor == 0.5
    assert step.definitions[0].unit == "pound"
    assert step.definitions[0].scale == 0.5


@pytest.mark.parametrize(
    ("source", "target", "error"),
    [
        ("meter", "second", DimensionalityError),
        ("degC", "delta_degF", DimensionalityError),
        ("meter", "unknown_test_unit", UndefinedUnitError),
    ],
)
def test_path_preserves_conversion_errors(sess_registry, source, target, error):
    quantity = sess_registry.Quantity(1, source)
    with pytest.raises(error) as expected:
        quantity.to(target)
    with pytest.raises(error) as actual:
        quantity.steps_to(target)
    assert str(actual.value) == str(expected.value)


def test_failed_context_does_not_leak_capture(func_registry):
    def fail(*args):
        raise ValueError("callback failed")

    context = Context("failing")
    context.add_transformation("[length]", "[time]", fail)
    quantity = func_registry.Quantity(1, "m")

    with pytest.raises(ValueError, match="callback failed"):
        quantity.steps_to("s", context)
    with pytest.raises(DimensionalityError):
        quantity.steps_to("s")

    converted, path = quantity.steps_to("cm")
    assert converted == quantity.to("cm")
    (step,) = path.steps
    assert step.factor == 100


def test_capture_exit_restores_enclosing_capture():
    with _ConversionCapture() as outer:
        assert _conversion_capture.get() is outer
        with _ConversionCapture() as inner:
            assert _conversion_capture.get() is inner
        assert _conversion_capture.get() is outer
        with pytest.raises(ValueError, match="conversion failed"):
            with _ConversionCapture() as failing:
                assert _conversion_capture.get() is failing
                raise ValueError("conversion failed")
        assert _conversion_capture.get() is outer
    assert _conversion_capture.get() is None


def test_trace_on_plain_registry():
    ureg = PlainRegistry(None)
    ureg.define("meter = [length]")
    ureg.define("test_span = 3 * meter")

    converted, path = ureg.Quantity(2, "test_span").steps_to("meter")

    assert converted.magnitude == 6
    assert path.steps[0].factor == 3


def test_trace_numpy_conversion_is_out_of_place(sess_registry):
    np = pytest.importorskip("numpy")
    quantity = sess_registry.Quantity(np.array([0.0, 100.0]), "degC")

    converted, _ = quantity.steps_to("degF")

    np.testing.assert_array_equal(converted.magnitude, quantity.to("degF").magnitude)
    np.testing.assert_array_equal(quantity.magnitude, [0.0, 100.0])
