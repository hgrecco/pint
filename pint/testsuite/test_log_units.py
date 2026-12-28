from __future__ import annotations

import logging
import math
from decimal import Decimal, localcontext

import pytest

from pint import OffsetUnitCalculusError, Unit, UnitRegistry
from pint.facets.plain.unit import UnitsContainer
from pint.testsuite import QuantityTestCase, helpers


@pytest.fixture(scope="module")
def module_registry_auto_offset():
    return UnitRegistry(autoconvert_offset_to_baseunit=True)


@pytest.fixture(scope="module")
def decimal_registry():
    return UnitRegistry(non_int_type=Decimal)


def test_decimal_log_quantity_hash(decimal_registry):
    quantity = decimal_registry("dB")
    assert quantity in {quantity}
    assert hash(quantity) == hash(quantity.to_base_units())
    assert hash(decimal_registry("0 dB")) == hash(decimal_registry.Quantity(1, ""))


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("decimal_parameters", [False, True])
@pytest.mark.parametrize(
    "value, src, dst, expected",
    [
        (
            "1",
            "dB",
            "dimensionless",
            "1.2589254117941672104239541063958006060936174094669",
        ),
        (
            "2",
            "dimensionless",
            "dB",
            "3.0102999566398119521373889472449302676818988146211",
        ),
        (
            "1",
            "dBm",
            "watt",
            "0.0012589254117941672104239541063958006060936174094669",
        ),
        (
            "0.002",
            "watt",
            "dBm",
            "3.0102999566398119521373889472449302676818988146211",
        ),
    ],
)
def test_decimal_log_conversion(
    decimal_registry,
    module_registry,
    decimal_parameters,
    inplace,
    value,
    src,
    dst,
    expected,
):
    registry = decimal_registry if decimal_parameters else module_registry
    with localcontext() as context:
        context.prec = 50
        result = registry.convert(Decimal(value), src, dst, inplace=inplace)
        assert isinstance(result, Decimal)
        assert abs(result - Decimal(expected)) < Decimal("1e-48")


@pytest.mark.parametrize("inplace", [False, True])
def test_decimal_log_integer_conversion(decimal_registry, inplace):
    result = decimal_registry.convert(10, "dimensionless", "dB", inplace=inplace)
    assert isinstance(result, Decimal)
    assert abs(result - Decimal(10)) < Decimal("1e-25")


# TODO: do not subclass from QuantityTestCase
class TestLogarithmicQuantity(QuantityTestCase):
    def test_log_quantity_creation(self, caplog):
        # Following Quantity Creation Pattern
        for args in (
            (4.2, "dBm"),
            (4.2, UnitsContainer(decibelmilliwatt=1)),
            (4.2, self.ureg.dBm),
        ):
            x = self.Q_(*args)
            assert x.magnitude == 4.2
            assert x.units == UnitsContainer(decibelmilliwatt=1)

        x = self.Q_(self.Q_(4.2, "dBm"))
        assert x.magnitude == 4.2
        assert x.units == UnitsContainer(decibelmilliwatt=1)

        x = self.Q_(4.2, UnitsContainer(decibelmilliwatt=1))
        y = self.Q_(x)
        assert x.magnitude == y.magnitude
        assert x.units == y.units
        assert x is not y

        # Using multiplications for dB units requires autoconversion to baseunits
        new_reg = UnitRegistry(autoconvert_offset_to_baseunit=True)
        x = new_reg.Quantity("4.2 * dBm")
        assert x.magnitude == 4.2
        assert x.units == UnitsContainer(decibelmilliwatt=1)

        with caplog.at_level(logging.DEBUG):
            assert "wally" not in caplog.text
            assert 4.2 * new_reg.dBm == new_reg.Quantity(4.2, 2 * new_reg.dBm)

        assert len(caplog.records) == 1

    def test_log_convert(self):
        # # 1 dB = 1/10 * bel
        # helpers.assert_quantity_almost_equal(self.Q_(1.0, "dB").to("dimensionless"), self.Q_(1, "bell") / 10)
        # # Uncomment Bell unit in default_en.txt

        # ## Test dB to dB units octave - decade
        # 1 decade = log2(10) octave
        helpers.assert_quantity_almost_equal(
            self.Q_(1.0, "decade"), self.Q_(math.log2(10), "octave")
        )
        # ## Test dB to dB units dBm - dBu
        # 0 dBm = 1mW = 1e3 uW = 30 dBu
        helpers.assert_quantity_almost_equal(
            self.Q_(0.0, "dBm"), self.Q_(29.999999999999996, "dBu"), atol=1e-7
        )
        # ## Test dB to dB units dBm - dBW
        # 0 dBW = 1W = 1e3 mW = 30 dBm
        helpers.assert_quantity_almost_equal(
            self.Q_(0.0, "dBW"), self.Q_(29.999999999999996, "dBm"), atol=1e-7
        )

    def test_mix_regular_log_units(self):
        # Test regular-logarithmic mixed definition, such as dB/km or dB/cm

        # Multiplications and divisions with a mix of Logarithmic Units and regular Units is normally not possible.
        # The reason is that dB are considered by pint like offset units.
        # Multiplications and divisions that involve offset units are badly defined, so pint raises an error
        with pytest.raises(OffsetUnitCalculusError):
            (-10.0 * self.ureg.dB) / (1 * self.module_registry.cm)

        # However, if the flag autoconvert_offset_to_baseunit=True is given to UnitRegistry, then pint converts the unit to plain.
        # With this flag on multiplications and divisions are now possible:
        new_reg = UnitRegistry(autoconvert_offset_to_baseunit=True)
        helpers.assert_quantity_almost_equal(
            -10 * new_reg.dB / new_reg.cm, 0.1 / new_reg.cm
        )


log_unit_names = [
    "decibelwatt",
    "dBW",
    "decibelmilliwatt",
    "dBm",
    "decibelmicrowatt",
    "dBu",
    "decibel",
    "dB",
    "decade",
    "octave",
    "oct",
]


@pytest.mark.parametrize("unit_name", log_unit_names)
def test_unit_by_attribute(module_registry, unit_name):
    """Can the logarithmic units be accessed by attribute lookups?"""
    unit = getattr(module_registry, unit_name)
    assert isinstance(unit, Unit)


@pytest.mark.parametrize("unit_name", log_unit_names)
def test_unit_parsing(module_registry, unit_name):
    """Can the logarithmic units be understood by the parser?"""
    unit = module_registry.parse_units(unit_name)
    assert isinstance(unit, Unit)


@pytest.mark.parametrize("mag", [1.0, 4.2])
@pytest.mark.parametrize("unit_name", log_unit_names)
def test_quantity_by_constructor(module_registry, unit_name, mag):
    """Can Quantity() objects be constructed using logarithmic units?"""
    q = module_registry.Quantity(mag, unit_name)
    assert q.magnitude == pytest.approx(mag)
    assert q.units == getattr(module_registry, unit_name)


@pytest.mark.parametrize("mag", [1.0, 4.2])
@pytest.mark.parametrize("unit_name", log_unit_names)
def test_quantity_by_multiplication(module_registry_auto_offset, unit_name, mag):
    """Test that logarithmic units can be defined with multiplication

    Requires setting `autoconvert_offset_to_baseunit` to True
    """
    unit = getattr(module_registry_auto_offset, unit_name)
    q = mag * unit
    assert q.magnitude == pytest.approx(mag)
    assert q.units == unit


@pytest.mark.parametrize(
    "unit1,unit2",
    [
        ("decibelwatt", "dBW"),
        ("decibelmilliwatt", "dBm"),
        ("decibelmicrowatt", "dBu"),
        ("decibel", "dB"),
        ("octave", "oct"),
    ],
)
def test_unit_equivalence(module_registry, unit1, unit2):
    """Are certain pairs of units equivalent?"""
    assert getattr(module_registry, unit1) == getattr(module_registry, unit2)


@pytest.mark.parametrize(
    "db_value,scalar",
    [
        (0.0, 1.0),  # 0 dB == 1x
        (-10.0, 0.1),  # -10 dB == 0.1x
        (10.0, 10.0),
        (30.0, 1e3),
        (60.0, 1e6),
    ],
)
def test_db_conversion(module_registry, db_value, scalar):
    """Test that a dB value can be converted to a scalar and back."""
    Q_ = module_registry.Quantity
    assert Q_(db_value, "dB").to("dimensionless").magnitude == pytest.approx(scalar)
    assert Q_(scalar, "dimensionless").to("dB").magnitude == pytest.approx(db_value)


@pytest.mark.parametrize(
    "db_value,scalar",
    [
        (0.0, 1.0),
        (-20.0, 0.1),
        (20.0, 10.0),
        (40.0, 100.0),
        (60.0, 1000.0),
    ],
)
def test_db_amplitude_conversion(module_registry, db_value, scalar):
    """Test conversions between dB and amplitude ratios."""
    Q_ = module_registry.Quantity
    assert Q_(db_value, "dB").to(
        "dimensionless", "amplitude"
    ).magnitude == pytest.approx(scalar)
    assert Q_(scalar, "dimensionless").to("dB", "amplitude").magnitude == pytest.approx(
        db_value
    )


def test_db_amplitude_context_restoration(module_registry):
    """Ensure that the amplitude context does not affect default conversions."""
    Q_ = module_registry.Quantity
    assert Q_(100, "").to("dB").magnitude == pytest.approx(20)
    assert Q_(100, "").to("dB", "amplitude").magnitude == pytest.approx(40)
    assert Q_(100, "").to("dB").magnitude == pytest.approx(20)


@pytest.mark.parametrize(
    "octave,scalar",
    [
        (2.0, 4.0),  # 2 octave == 4x
        (1.0, 2.0),  # 1 octave == 2x
        (0.0, 1.0),
        (-1.0, 0.5),
        (-2.0, 0.25),
    ],
)
def test_octave_conversion(module_registry, octave, scalar):
    """Test that an octave can be converted to a scalar and back."""
    Q_ = module_registry.Quantity
    assert Q_(octave, "octave").to("dimensionless").magnitude == pytest.approx(scalar)
    assert Q_(scalar, "dimensionless").to("octave").magnitude == pytest.approx(octave)


@pytest.mark.parametrize(
    "decade,scalar",
    [
        (2.0, 100.0),  # 2 decades == 100x
        (1.0, 10.0),  # 1 octave == 2x
        (0.0, 1.0),
        (-1.0, 0.1),
        (-2.0, 0.01),
    ],
)
def test_decade_conversion(module_registry, decade, scalar):
    """Test that a decade can be converted to a scalar and back."""
    Q_ = module_registry.Quantity
    assert Q_(decade, "decade").to("dimensionless").magnitude == pytest.approx(scalar)
    assert Q_(scalar, "dimensionless").to("decade").magnitude == pytest.approx(decade)


@pytest.mark.parametrize(
    "dbm_value,mw_value",
    [
        (0.0, 1.0),  # 0.0 dBm == 1.0 mW
        (10.0, 10.0),
        (20.0, 100.0),
        (-10.0, 0.1),
        (-20.0, 0.01),
    ],
)
def test_dbm_mw_conversion(module_registry, dbm_value, mw_value):
    """Test dBm values can convert to mW and back."""
    Q_ = module_registry.Quantity
    assert Q_(dbm_value, "dBm").to("mW").magnitude == pytest.approx(mw_value)
    assert Q_(mw_value, "mW").to("dBm").magnitude == pytest.approx(dbm_value)


@pytest.mark.xfail(
    reason="ureg('dBm/Hz') evaluates 1 dBm before dividing, so it is converted"
)
def test_compound_log_unit_multiply_definition(module_registry_auto_offset):
    """Check that compound log units can be defined using multiply."""
    Q_ = module_registry_auto_offset.Quantity
    canonical_def = Q_(-161, "dBm") / module_registry_auto_offset.Hz
    mult_def = -161 * module_registry_auto_offset("dBm/Hz")
    assert mult_def == canonical_def


def test_compound_log_unit_quantity_definition(module_registry_auto_offset):
    """Check that compound log units can be defined using ``Quantity()``."""
    Q_ = module_registry_auto_offset.Quantity
    canonical_def = Q_(-161, "dBm") / module_registry_auto_offset.Hz
    quantity_def = Q_(-161, "dBm/Hz")
    assert quantity_def == canonical_def


def test_compound_log_unit_conversion(module_registry_auto_offset):
    """Compound log units are not turned into undefined delta units (#1162)."""
    Q_ = module_registry_auto_offset.Quantity
    q = Q_(-161, "dBm/Hz")
    assert str(q.units) == "decibelmilliwatt / hertz"
    helpers.assert_quantity_almost_equal(q.to("mW/Hz"), Q_(10**-16.1, "mW/Hz"))


@pytest.mark.parametrize(
    "reference, linear, db",
    [
        ("volt / ampere", "ohm", 0.0),
        ("volt * ampere", "watt", 0.0),
        ("volt * ampere", "10 watt", 10.0),
        ("meter / second ** 2", "100 cm/s**2", 0.0),
    ],
)
def test_log_unit_with_compound_reference(reference, linear, db):
    """Log units whose reference has several units convert correctly (#1840)."""
    ureg = UnitRegistry(autoconvert_offset_to_baseunit=True)
    ureg.define(f"decibelref = {reference}; logbase: 10; logfactor: 10 = dBref")
    lin = ureg.Quantity(linear)
    helpers.assert_quantity_almost_equal(lin.to("dBref"), ureg.Quantity(db, "dBref"))
    helpers.assert_quantity_almost_equal(ureg.Quantity(db, "dBref").to(lin.units), lin)


def test_compound_log_unit_parse_definition(module_registry_auto_offset):
    Q_ = module_registry_auto_offset.Quantity
    canonical_def = Q_(-161, "dBm") / module_registry_auto_offset.Hz
    parse_def = module_registry_auto_offset("-161 dBm/Hz")
    assert parse_def == canonical_def


def test_compound_log_unit_parse_expr(module_registry_auto_offset):
    """Check that compound log units can be defined using ``parse_expression()``."""
    Q_ = module_registry_auto_offset.Quantity
    canonical_def = Q_(-161, "dBm") / module_registry_auto_offset.Hz
    parse_def = module_registry_auto_offset.parse_expression("-161 dBm/Hz")
    assert canonical_def == parse_def


@pytest.mark.parametrize(
    "a, op, b, expected",
    [
        ("10 dB", "add", "20 dB", "30 dB"),
        ("10 dB", "sub", "20 dB", "-10 dB"),
        ("10 dBm", "add", "20 dB", "30 dBm"),
        ("10 dBm", "sub", "20 dB", "-10 dBm"),
        # This is not ideal, would rather it return 1000 mW^2 or 30 dBmW^2
        ("10 dBm", "add", "20 dBm", "0.001 kg^2 m^4 s^-6"),
    ],
)
def test_log_unit_arithmetic(a, op, b, expected, module_registry_auto_offset):
    """Test arithmetic operations with logarithmic units."""
    Q_ = module_registry_auto_offset.Quantity
    a_q = Q_(a)
    b_q = Q_(b)

    if op == "add":
        result = a_q + b_q
    elif op == "sub":
        result = a_q - b_q

    expected_q = Q_(expected)
    helpers.assert_quantity_almost_equal(result, expected_q)
    assert result.units == expected_q.units


@pytest.mark.xfail
@pytest.mark.parametrize(
    "freq1,octaves,freq2",
    [
        (100, 2.0, 400),
        (50, 1.0, 100),
        (200, 0.0, 200),
    ],  # noqa: E231
)
def test_frequency_octave_addition(module_registry_auto_offset, freq1, octaves, freq2):
    """Test an Octave can be added to a frequency correctly"""
    freq1 = freq1 * module_registry_auto_offset.Hz
    shift = octaves * module_registry_auto_offset.Octave
    new_freq = freq1 + shift
    assert new_freq.units == freq1.units
    assert new_freq.magnitude == pytest.approx(freq2)
