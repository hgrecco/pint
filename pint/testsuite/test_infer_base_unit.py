from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import pytest

from pint import UnitRegistry
from pint.testsuite import helpers
from pint.util import infer_base_unit


def test_infer_base_unit(sess_registry):
    test_units = sess_registry.Quantity(1, "meter**2").units
    registry = sess_registry

    assert (
        infer_base_unit(sess_registry.Quantity(1, "millimeter * nanometer"))
        == test_units
    )

    assert infer_base_unit("millimeter * nanometer", registry) == test_units

    assert (
        infer_base_unit(
            sess_registry.Quantity(1, "millimeter * nanometer").units, registry
        )
        == test_units
    )

    with pytest.raises(ValueError, match=r"No registry provided."):
        infer_base_unit("millimeter")


def test_infer_base_unit_decimal(sess_registry):
    ureg = UnitRegistry(non_int_type=Decimal)
    QD = ureg.Quantity

    ibu_d = infer_base_unit(QD(Decimal(1), "millimeter * nanometer"))

    assert ibu_d == QD(Decimal(1), "meter**2").units

    assert all(isinstance(v, Decimal) for v in ibu_d.values())


def test_infer_base_unit_fraction(sess_registry):
    ureg = UnitRegistry(non_int_type=Fraction)
    QD = ureg.Quantity

    ibu_d = infer_base_unit(QD(Fraction("1"), "millimeter * nanometer"))

    assert ibu_d == QD(Fraction("1"), "meter**2").units

    assert all(isinstance(v, Fraction) for v in ibu_d.values())


def test_units_adding_to_zero(sess_registry):
    assert (
        infer_base_unit(sess_registry.Quantity(1, "m * mm / m / um * s"))
        == sess_registry.Quantity(1, "s").units
    )


def test_to_compact(sess_registry):
    r = (
        sess_registry.Quantity(1000000000, "m")
        * sess_registry.Quantity(1, "mm")
        / sess_registry.Quantity(1, "s")
        / sess_registry.Quantity(1, "ms")
    )
    compact_r = r.to_compact()
    expected = sess_registry.Quantity(1000.0, "kilometer**2 / second**2")
    helpers.assert_quantity_almost_equal(compact_r, expected)

    r = (
        sess_registry.Quantity(1, "m")
        * sess_registry.Quantity(1, "mm")
        / sess_registry.Quantity(1, "m")
        / sess_registry.Quantity(2, "um")
        * sess_registry.Quantity(2, "s")
    ).to_compact()
    helpers.assert_quantity_almost_equal(r, sess_registry.Quantity(1000, "s"))


def test_to_compact_decimal(sess_registry):
    ureg = UnitRegistry(non_int_type=Decimal)
    Q = ureg.Quantity
    r = (
        Q(Decimal("1000000000.0"), "m")
        * Q(Decimal(1), "mm")
        / Q(Decimal(1), "s")
        / Q(Decimal(1), "ms")
    )
    compact_r = r.to_compact()
    expected = Q(Decimal("1000.0"), "kilometer**2 / second**2")
    assert compact_r == expected

    r = (
        Q(Decimal(1), "m") * Q(1, "mm") / Q(1, "m**2") / Q(2, "um") * Q(2, "s")
    ).to_compact()
    assert r == Q(1000, "s/m")


def test_to_compact_fraction(sess_registry):
    ureg = UnitRegistry(non_int_type=Fraction)
    Q = ureg.Quantity
    r = (
        Q(Fraction("10000000000/10"), "m")
        * Q(Fraction("1"), "mm")
        / Q(Fraction("1"), "s")
        / Q(Fraction("1"), "ms")
    )
    compact_r = r.to_compact()
    expected = Q(Fraction("1000.0"), "kilometer**2 / second**2")
    assert compact_r == expected

    r = (
        sess_registry.Quantity(Fraction(1), "m")
        * sess_registry.Quantity(1, "mm")
        / sess_registry.Quantity(1, "m**2")
        / sess_registry.Quantity(2, "um")
        * sess_registry.Quantity(2, "s")
    ).to_compact()
    assert r == Q(1000, "s/m")


@pytest.mark.parametrize("magnitude", [0.1, -0.5, 2500])
def test_to_compact_offset_unit(sess_registry, magnitude):
    # Offset (non-multiplicative) units such as degree_Celsius cannot take an
    # SI prefix, so to_compact must return the quantity unchanged instead of
    # raising OffsetUnitCalculusError (issue #2005).
    q = sess_registry.Quantity(magnitude, "degree_Celsius")
    compact = q.to_compact()
    assert compact.magnitude == magnitude
    assert compact.units == q.units


def test_to_compact_delta_offset_unit_still_compacts(sess_registry):
    # delta_degree_Celsius is multiplicative, so compacting must still apply a
    # prefix (no regression from the offset-unit guard).
    compact = sess_registry.Quantity(0.001, "delta_degree_Celsius").to_compact()
    expected = sess_registry.Quantity(1.0, "millidelta_degree_Celsius")
    helpers.assert_quantity_almost_equal(compact, expected)


def test_volts(sess_registry):
    r = (
        sess_registry.Quantity(1, "V")
        * sess_registry.Quantity(1, "mV")
        / sess_registry.Quantity(1, "kV")
    )
    b = infer_base_unit(r)
    assert b == sess_registry.Quantity(1, "V").units
    helpers.assert_quantity_almost_equal(r, sess_registry.Quantity(1, "uV"))


@pytest.mark.parametrize("magnitude", [0, 0.0, math.nan, math.inf, -math.inf])
def test_to_compact_unit_without_prefix(sess_registry, magnitude):
    # No prefix can be chosen for these magnitudes, but the requested unit
    # must still be used.
    q = sess_registry.Quantity(magnitude, "kg m/s^2")
    assert q.to_compact("N").units == "newton"


def test_to_compact_unit_from_offset_unit(sess_registry):
    q = sess_registry.Quantity(1000, "degree_Celsius")
    compact = q.to_compact("kelvin")
    helpers.assert_quantity_almost_equal(
        compact, sess_registry.Quantity(1.27315, "kilokelvin")
    )
    assert q.to_compact("degree_Fahrenheit").units == "degree_Fahrenheit"
    # absolute zero is 0 K, no prefix to pick
    zero = sess_registry.Quantity(-273.15, "degree_Celsius").to_compact("kelvin")
    assert zero.units == "kelvin"
