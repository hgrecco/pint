from __future__ import annotations

import pytest

from pint import UnitRegistry
from pint.testsuite import QuantityTestCase

from .helpers import internal


class TestGroup:
    def _build_empty_reg_root(self):
        ureg = UnitRegistry(None)
        grp = ureg.get_group("root")
        grp.invalidate_members()
        return ureg, ureg.get_group("root")

    def test_units_programmatically(self):
        ureg, root = self._build_empty_reg_root()
        d = internal(ureg)._groups

        assert root._used_groups == set()
        assert root._used_by == set()
        root.add_units("meter", "second", "meter")
        assert root._unit_names == {"meter", "second"}
        assert root.members == {"meter", "second"}

        assert d.keys() == {"root"}

    def test_cyclic(self):
        ureg, root = self._build_empty_reg_root()
        g2 = ureg.Group("g2")
        g3 = ureg.Group("g3")
        g2.add_groups("g3")

        with pytest.raises(ValueError):
            g2.add_groups("root")
        with pytest.raises(ValueError):
            g3.add_groups("g2")
        with pytest.raises(ValueError):
            g3.add_groups("root")

    def test_groups_programmatically(self):
        ureg, root = self._build_empty_reg_root()
        d = internal(ureg)._groups
        g2 = ureg.Group("g2")

        assert d.keys() == {"root", "g2"}

        assert root._used_groups == {"g2"}
        assert root._used_by == set()

        assert g2._used_groups == set()
        assert g2._used_by == {"root"}

    def test_simple(self):
        lines = ["@group mygroup", "meter = 3", "second = 2"]

        ureg, root = self._build_empty_reg_root()
        d = internal(ureg)._groups

        grp = ureg.Group.from_lines(lines, lambda x: None)

        assert d.keys() == {"root", "mygroup"}

        assert grp.name == "mygroup"
        assert grp._unit_names == {"meter", "second"}
        assert grp._used_groups == set()
        assert grp._used_by == {root.name}
        assert grp.members == frozenset(["meter", "second"])

    def test_using1(self):
        lines = ["@group mygroup using group1", "meter = 2", "second = 3"]

        ureg, root = self._build_empty_reg_root()
        ureg.Group("group1")
        grp = ureg.Group.from_lines(lines, lambda x: None)
        assert grp.name == "mygroup"
        assert grp._unit_names == {"meter", "second"}
        assert grp._used_groups == {"group1"}
        assert grp.members == frozenset(["meter", "second"])

    def test_using2(self):
        lines = ["@group mygroup using group1,group2", "meter = 2", "second = 3"]

        ureg, root = self._build_empty_reg_root()
        ureg.Group("group1")
        ureg.Group("group2")
        grp = ureg.Group.from_lines(lines, lambda x: None)
        assert grp.name == "mygroup"
        assert grp._unit_names == {"meter", "second"}
        assert grp._used_groups == {"group1", "group2"}
        assert grp.members == frozenset(["meter", "second"])

    def test_spaces(self):
        lines = [
            "@group   mygroup   using   group1 , group2",
            " meter = 2",
            " second  = 3",
        ]

        ureg, root = self._build_empty_reg_root()
        ureg.Group("group1")
        ureg.Group("group2")
        grp = ureg.Group.from_lines(lines, lambda x: None)
        assert grp.name == "mygroup"
        assert grp._unit_names == {"meter", "second"}
        assert grp._used_groups == {"group1", "group2"}
        assert grp.members == frozenset(["meter", "second"])

    def test_invalidate_members(self):
        lines = ["@group mygroup using group1", "meter = 2 ", "second = 3"]

        ureg, root = self._build_empty_reg_root()
        ureg.Group("group1")
        grp = ureg.Group.from_lines(lines, lambda x: None)
        assert root._computed_members is None
        assert grp._computed_members is None
        assert grp.members == frozenset(["meter", "second"])
        assert root._computed_members is None
        assert grp._computed_members is not None
        assert root.members == frozenset(["meter", "second"])
        assert root._computed_members is not None
        assert grp._computed_members is not None
        grp.invalidate_members()
        assert root._computed_members is None
        assert grp._computed_members is None

    def test_with_defintions(self):
        lines = [
            "@group imperial",
            "kings_leg = 2 * meter",
            "kings_head = 52 * inch",
        ]
        defs = []

        def define(ud):
            defs.append(ud.name)

        ureg, root = self._build_empty_reg_root()
        ureg.Group.from_lines(lines, define)

        assert ["kings_leg", "kings_head"] == defs

    def test_members_including(self):
        ureg, root = self._build_empty_reg_root()

        g1 = ureg.Group("group1")
        g1.add_units("second", "inch")

        g2 = ureg.Group("group2")
        g2.add_units("second", "newton")

        g3 = ureg.Group("group3")
        g3.add_units("meter", "second")
        g3.add_groups("group1", "group2")

        assert root.members == frozenset(["meter", "second", "newton", "inch"])
        assert g1.members == frozenset(["second", "inch"])
        assert g2.members == frozenset(["second", "newton"])
        assert g3.members == frozenset(["meter", "second", "newton", "inch"])

    def test_get_compatible_units(self):
        ureg = UnitRegistry()

        g = ureg.get_group("test-imperial")
        g.add_units("inch", "yard", "pint")
        c = ureg.get_compatible_units("meter", "test-imperial")
        assert c == frozenset([ureg.inch, ureg.yard])


# TODO: do not subclass from QuantityTestCase
class TestSystem(QuantityTestCase):
    def _build_empty_reg_root(self):
        ureg = UnitRegistry(None)
        grp = ureg.get_group("root")
        grp.invalidate_members()
        return ureg, ureg.get_group("root")

    def test_implicit_root(self):
        lines = ["@system mks", "meter", "kilogram", "second"]

        ureg, root = self._build_empty_reg_root()
        s = ureg.System.from_lines(lines, lambda x: x)
        s._used_groups = {"root"}

    def test_simple_using(self):
        lines = ["@system mks using g1", "meter", "kilogram", "second"]

        ureg, root = self._build_empty_reg_root()
        s = ureg.System.from_lines(lines, lambda x: x)
        s._used_groups = {"root", "g1"}

    def test_members_group(self):
        lines = ["@system mk", "meter", "kilogram"]

        ureg, root = self._build_empty_reg_root()
        root.add_units("second")
        s = ureg.System.from_lines(lines, lambda x: x)
        assert s.members == frozenset(["second"])

    def test_get_compatible_units(self):
        sysname = "mysys1"
        ureg = UnitRegistry()

        g = ureg.get_group("test-imperial")

        g.add_units("inch", "yard", "pint")
        c = ureg.get_compatible_units("meter", "test-imperial")
        assert c == frozenset([ureg.inch, ureg.yard])

        lines = ["@system %s using test-imperial" % sysname, "inch"]

        ureg.System.from_lines(lines, lambda x: x)
        c = ureg.get_compatible_units("meter", sysname)
        assert c == frozenset([ureg.inch, ureg.yard])

    def test_get_base_units(self):
        sysname = "mysys2"
        ureg = UnitRegistry()

        g = ureg.get_group("test-imperial")
        g.add_units("inch", "yard", "pint")

        lines = ["@system %s using test-imperial" % sysname, "inch"]

        s = ureg.System.from_lines(lines, ureg.get_base_units)
        internal(ureg)._systems[s.name] = s

        # base_factor, destination_units
        c = ureg.get_base_units("inch", system=sysname)
        assert round(abs(c[0] - 1), 7) == 0
        assert c[1] == {"inch": 1}

        c = ureg.get_base_units("cm", system=sysname)
        assert round(abs(c[0] - 1.0 / 2.54), 7) == 0
        assert c[1] == {"inch": 1}

    def test_get_base_units_different_exponent(self):
        sysname = "mysys3"
        ureg = UnitRegistry()

        g = ureg.get_group("test-imperial")
        g.add_units("inch", "yard", "pint")
        ureg.get_compatible_units("meter", "test-imperial")

        lines = ["@system %s using test-imperial" % sysname, "pint:meter"]

        s = ureg.System.from_lines(lines, ureg.get_base_units)
        internal(ureg)._systems[s.name] = s

        # base_factor, destination_units
        c = ureg.get_base_units("inch", system=sysname)
        assert round(abs(c[0] - 0.326), 3) == 0
        assert c[1] == {"pint": 1.0 / 3}

        c = ureg.get_base_units("cm", system=sysname)
        assert round(abs(c[0] - 0.1283), 3) == 0
        assert c[1] == {"pint": 1.0 / 3}

        c = ureg.get_base_units("inch**2", system=sysname)
        assert round(abs(c[0] - 0.326**2), 3) == 0
        assert c[1] == {"pint": 2.0 / 3}

        c = ureg.get_base_units("cm**2", system=sysname)
        assert round(abs(c[0] - 0.1283**2), 3) == 0
        assert c[1] == {"pint": 2.0 / 3}

    def test_get_base_units_relation(self):
        sysname = "mysys4"
        ureg = UnitRegistry()

        g = ureg.get_group("test-imperial")
        g.add_units("inch", "yard", "pint")

        lines = ["@system %s using test-imperial" % sysname, "mph:meter"]

        s = ureg.System.from_lines(lines, ureg.get_base_units)
        internal(ureg)._systems[s.name] = s
        # base_factor, destination_units
        c = ureg.get_base_units("inch", system=sysname)
        assert round(abs(c[0] - 0.056), 2) == 0
        assert c[1] == {"mph": 1, "second": 1}

        c = ureg.get_base_units("kph", system=sysname)
        assert round(abs(c[0] - 0.6213), 3) == 0
        assert c[1] == {"mph": 1}

    def test_members_nowarning(self):
        ureg = self.ureg
        for name in dir(ureg.sys):
            dir(getattr(ureg.sys, name))

    def test_issue2048_imperial_system_units(self):
        """Test that UnitRegistry(system="imperial") correctly returns imperial units.

        When creating a registry with system="imperial", accessing units like
        gallon or pint should return the imperial variants, not the US variants.
        This test reproduces the bug reported in issue #2048.
        """
        # Create registries with different systems
        imperial_reg = UnitRegistry(system="imperial")
        us_reg = UnitRegistry(system="US")
        plain_reg = UnitRegistry()

        # Test that imperial_reg correctly identifies its system
        assert imperial_reg.default_system == "imperial"
        assert us_reg.default_system == "US"

        # Test pint volumes
        imp_reg_pint = 1 * imperial_reg.pint
        us_reg_pint = 1 * us_reg.pint
        plain_imp_pint = 1 * plain_reg.sys.imperial.pint
        plain_us_pint = 1 * plain_reg.sys.US.pint

        # Convert to a common unit (litre) to compare
        imp_pint_litres = imp_reg_pint.to("litre").magnitude
        us_pint_litres = us_reg_pint.to("litre").magnitude
        plain_imp_pint_litres = plain_imp_pint.to("litre").magnitude
        plain_us_pint_litres = plain_us_pint.to("litre").magnitude

        # The imperial_reg.pint should match plain_reg.sys.imperial.pint
        assert abs(imp_pint_litres - plain_imp_pint_litres) < 1e-8
        assert abs(us_pint_litres - plain_us_pint_litres) < 1e-8
        # And they should be different from each other
        assert abs(imp_pint_litres - us_pint_litres) > 0.01

        # Test gallon volumes
        imp_reg_gallon = 1 * imperial_reg.gallon
        us_reg_gallon = 1 * us_reg.gallon
        plain_imp_gallon = 1 * plain_reg.sys.imperial.gallon
        plain_us_gallon = 1 * plain_reg.sys.US.gallon

        # Convert to a common unit (litre) to compare
        imp_gallon_litres = imp_reg_gallon.to("litre").magnitude
        us_gallon_litres = us_reg_gallon.to("litre").magnitude
        plain_imp_gallon_litres = plain_imp_gallon.to("litre").magnitude
        plain_us_gallon_litres = plain_us_gallon.to("litre").magnitude

        # The imperial_reg.gallon should match plain_reg.sys.imperial.gallon
        assert abs(imp_gallon_litres - plain_imp_gallon_litres) < 1e-8
        assert abs(us_gallon_litres - plain_us_gallon_litres) < 1e-8
        # And they should be different from each other
        assert abs(imp_gallon_litres - us_gallon_litres) > 0.5


@pytest.mark.parametrize(
    ("rule", "old_unit", "expected_base_units", "sample_unit", "expected_units"),
    [
        (
            "newton: gram",
            "gram",
            {"meter": -1, "second": 2, "newton": 1},
            "kilogram",
            "newton * second ** 2 / meter",
        ),
        (
            "joule: meter",
            "meter",
            {"gram": -0.5, "second": 1, "joule": 0.5},
            "meter ** 2",
            "joule * second ** 2 / gram",
        ),
        (
            "watt: second",
            "second",
            {"gram": 1 / 3, "meter": 2 / 3, "watt": -1 / 3},
            "second ** 3",
            "gram * meter ** 2 / watt",
        ),
        (
            "volt: ampere",
            "ampere",
            {"gram": 1, "meter": 2, "second": -3, "volt": -1},
            "ampere",
            "gram * meter ** 2 / (second ** 3 * volt)",
        ),
    ],
)
def test_system_derived_unit_replacement_inversion(
    func_registry, rule, old_unit, expected_base_units, sample_unit, expected_units
):
    """Replacing a root unit with a derived unit must invert all exponents."""
    func_registry.define(f"@system custom_sys\n    {rule}\n@end")
    base_units = func_registry.sys.custom_sys.base_units[old_unit]
    assert base_units == pytest.approx(expected_base_units)

    q = func_registry.Quantity(1.0, sample_unit)
    converted = q.to_base_units(system="custom_sys")
    assert converted.units == func_registry.Unit(expected_units)
    assert converted.to(sample_unit).magnitude == pytest.approx(1.0)

    new_unit = rule.split(":", 1)[0].strip()
    q_new = func_registry.Quantity(5.0, new_unit)
    converted_new = q_new.to_base_units(system="custom_sys")
    assert converted_new.units == func_registry.Unit(new_unit)
    assert converted_new.magnitude == pytest.approx(5.0)
