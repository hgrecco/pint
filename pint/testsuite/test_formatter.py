from __future__ import annotations

import locale

import pytest

from pint import UnitRegistry
from pint import formatting as fmt
from pint.delegates.formatter._format_helpers import formatter, join_u
from pint.formatting import formatter as pf_formatter


class TestFormatter:
    def test_join(self):
        for empty in ((), []):
            assert join_u("s", empty) == ""
        assert join_u("*", "1 2 3".split()) == "1*2*3"
        assert join_u("{0}*{1}", "1 2 3".split()) == "1*2*3"

    def test_formatter(self):
        assert formatter({}.items(), ()) == ""
        assert formatter(dict(meter=1).items(), ()) == "meter"
        assert formatter((), dict(meter=-1).items()) == "1 / meter"
        assert formatter((), dict(meter=-1).items(), as_ratio=False) == "meter ** -1"

        assert (
            formatter((), dict(meter=-1, second=-1).items(), as_ratio=False)
            == "meter ** -1 * second ** -1"
        )
        assert (
            formatter(
                (),
                dict(meter=-1, second=-1).items(),
            )
            == "1 / meter / second"
        )
        assert (
            formatter((), dict(meter=-1, second=-1).items(), single_denominator=True)
            == "1 / (meter * second)"
        )
        assert (
            formatter((), dict(meter=-1, second=-2).items())
            == "1 / meter / second ** 2"
        )
        assert (
            formatter((), dict(meter=-1, second=-2).items(), single_denominator=True)
            == "1 / (meter * second ** 2)"
        )

    def testparse_spec(self):
        assert fmt._parse_spec("") == ""
        assert fmt._parse_spec("") == ""
        with pytest.raises(ValueError):
            fmt._parse_spec("W")
        with pytest.raises(ValueError):
            fmt._parse_spec("PL")

    def test_format_unit(self):
        assert fmt.format_unit("", "C") == "dimensionless"
        with pytest.raises(ValueError):
            fmt.format_unit("m", "W")

    def test_pf_formatter(self):
        assert pf_formatter({}.items()) == ""
        assert pf_formatter(dict(meter=1).items()) == "meter"
        assert pf_formatter(dict(meter=-1).items()) == "1 / meter"
        assert pf_formatter(dict(meter=-1).items(), as_ratio=False) == "meter ** -1"

        assert (
            pf_formatter(dict(meter=-1, second=-1).items(), as_ratio=False)
            == "meter ** -1 * second ** -1"
        )
        assert (
            pf_formatter(
                dict(meter=-1, second=-1).items(),
            )
            == "1 / meter / second"
        )
        assert (
            pf_formatter(dict(meter=-1, second=-1).items(), single_denominator=True)
            == "1 / (meter * second)"
        )
        assert (
            pf_formatter(dict(meter=-1, second=-2).items()) == "1 / meter / second ** 2"
        )
        assert (
            pf_formatter(dict(second=-2, meter=-1).items(), sort=False)
            == "1 / second ** 2 / meter"
        )
        assert (
            pf_formatter(dict(meter=-1, second=-2).items(), single_denominator=True)
            == "1 / (meter * second ** 2)"
        )


@pytest.fixture
def numeric_locale():
    # A locale with a decimal comma if available, otherwise one that at least
    # groups thousands (en_US: 1000 -> "1,000").
    original = locale.setlocale(locale.LC_NUMERIC)
    for name in ("de_DE.UTF-8", "de_DE.utf8", "de_DE", "en_US.UTF-8", "en_US.utf8"):
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
            break
        except locale.Error:
            continue
    else:
        pytest.skip("no suitable locale available")
    try:
        yield
    finally:
        locale.setlocale(locale.LC_NUMERIC, original)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("", "meter ** 1.5 / second ** 1000"),
        ("~", "m ** 1.5 / s ** 1000"),
        ("C", "meter**1.5/second**1000"),
        ("P", "meter¹⋅⁵/second¹⁰⁰⁰"),
        ("L", r"\frac{\mathrm{meter}^{1.5}}{\mathrm{second}^{1000}}"),
        ("H", "meter<sup>1.5</sup>/second<sup>1000</sup>"),
    ],
)
def test_exponent_ignores_numeric_locale(numeric_locale, spec, expected):
    # Exponents must not use the locale's decimal point or digit grouping:
    # "meter ** 1,5" would be read back as meter ** 15.
    ureg = UnitRegistry()
    unit = ureg.Unit("m**1.5 / s**1000")
    assert format(unit, spec) == expected
    assert ureg.Unit(format(unit, "")) == unit
