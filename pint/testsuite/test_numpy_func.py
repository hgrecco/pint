from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

import pytest

import pint.facets.numpy.numpy_func
from pint import DimensionalityError, OffsetUnitCalculusError
from pint.compat import np
from pint.facets.numpy.numpy_func import (
    _is_quantity,
    _is_sequence_with_quantity_elements,
    convert_to_consistent_units,
    get_op_output_unit,
    implements,
    numpy_wrap,
    unwrap_and_wrap_consistent_units,
)
from pint.testsuite import helpers
from pint.testsuite.test_numpy import TestNumpyMethods


class TestNumPyFuncUtils(TestNumpyMethods):
    @patch("pint.facets.numpy.numpy_func.HANDLED_FUNCTIONS", {})
    @patch("pint.facets.numpy.numpy_func.HANDLED_UFUNCS", {})
    def test_implements(self):
        # Test for functions
        @implements("test", "function")
        def test_function():
            pass

        assert pint.facets.numpy.numpy_func.HANDLED_FUNCTIONS["test"] == test_function

        # Test for ufuncs
        @implements("test", "ufunc")
        def test_ufunc():
            pass

        assert pint.facets.numpy.numpy_func.HANDLED_UFUNCS["test"] == test_ufunc

        # Test for invalid func type
        with pytest.raises(ValueError):

            @implements("test", "invalid")
            def test_invalid():
                pass

    def test_is_quantity(self):
        assert _is_quantity(self.Q_(0))
        assert _is_quantity(np.arange(4) * self.ureg.m)
        assert not _is_quantity(1.0)
        assert not _is_quantity(np.array([1, 1, 2, 3, 5, 8]))
        assert not _is_quantity("not-a-quantity")
        # TODO (#905 follow-up): test other duck arrays that wrap or are wrapped by Pint

    def test_is_sequence_with_quantity_elements(self):
        assert _is_sequence_with_quantity_elements(
            (self.Q_(0, "m"), self.Q_(32.0, "degF"))
        )
        assert _is_sequence_with_quantity_elements(np.arange(4) * self.ureg.m)
        assert _is_sequence_with_quantity_elements((self.Q_(0), 0))
        assert _is_sequence_with_quantity_elements((0, self.Q_(0)))
        assert not _is_sequence_with_quantity_elements([1, 3, 5])
        assert not _is_sequence_with_quantity_elements(9 * self.ureg.m)
        assert not _is_sequence_with_quantity_elements(np.arange(4))
        assert not _is_sequence_with_quantity_elements("0123")
        assert not _is_sequence_with_quantity_elements([])
        assert not _is_sequence_with_quantity_elements(np.array([]))

    def test_convert_to_consistent_units_with_pre_calc_units(self):
        args, kwargs = convert_to_consistent_units(
            self.Q_(50, "cm"),
            np.arange(4).reshape(2, 2) * self.ureg.m,
            [0.042] * self.ureg.km,
            (self.Q_(0, "m"), self.Q_(1, "dam")),
            a=6378 * self.ureg.km,
            pre_calc_units=self.ureg.meter,
        )
        assert args[0] == 0.5
        self.assertNDArrayEqual(args[1], np.array([[0, 1], [2, 3]]))
        self.assertNDArrayEqual(args[2], np.array([42]))
        assert args[3][0] == 0
        assert args[3][1] == 10
        assert kwargs["a"] == 6.378e6

    def test_convert_to_consistent_units_with_dimensionless(self):
        args, kwargs = convert_to_consistent_units(
            np.arange(2), pre_calc_units=self.ureg.g / self.ureg.kg
        )
        self.assertNDArrayEqual(args[0], np.array([0, 1000]))
        assert kwargs == {}

    def test_convert_to_consistent_units_with_dimensionality_error(self):
        with pytest.raises(DimensionalityError):
            convert_to_consistent_units(
                self.Q_(32.0, "degF"),
                pre_calc_units=self.ureg.meter,
            )
        with pytest.raises(DimensionalityError):
            convert_to_consistent_units(
                np.arange(4),
                pre_calc_units=self.ureg.meter,
            )

    def test_convert_to_consistent_units_without_pre_calc_units(self):
        args, kwargs = convert_to_consistent_units(
            (self.Q_(0), self.Q_(10, "degC")),
            [1, 2, 3, 5, 7] * self.ureg.m,
            pre_calc_units=None,
        )
        assert args[0][0] == 0
        assert args[0][1] == 10
        self.assertNDArrayEqual(args[1], np.array([1, 2, 3, 5, 7]))
        assert kwargs == {}

    def test_unwrap_and_wrap_constistent_units(self):
        (a,), output_wrap_a = unwrap_and_wrap_consistent_units([2, 4, 8] * self.ureg.m)
        (b, c), output_wrap_c = unwrap_and_wrap_consistent_units(
            np.arange(4), self.Q_(1, "g/kg")
        )

        self.assertNDArrayEqual(a, np.array([2, 4, 8]))
        self.assertNDArrayEqual(b, np.array([0, 1000, 2000, 3000]))
        assert c == 1

        helpers.assert_quantity_equal(output_wrap_a(0), 0 * self.ureg.m)
        helpers.assert_quantity_equal(output_wrap_c(0), self.Q_(0, "g/kg"))

    def test_op_output_unit_sum(self):
        assert get_op_output_unit("sum", self.ureg.m) == self.ureg.m
        with pytest.raises(OffsetUnitCalculusError):
            get_op_output_unit("sum", self.ureg.degC)

    def test_op_output_unit_mul(self):
        assert (
            get_op_output_unit(
                "mul", self.ureg.s, (self.Q_(1, "m"), self.Q_(1, "m**2"))
            )
            == self.ureg.m**3
        )

    def test_op_output_unit_mul_offset_array_protocol(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = False
            temperature = (400 * self.ureg.K).to("degC")

            with pytest.raises(OffsetUnitCalculusError):
                np.array(2) * temperature
            with pytest.raises(OffsetUnitCalculusError):
                np.multiply(temperature, 2 * self.ureg.m)

    def test_op_output_unit_div_offset_array_protocol(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = False
            temperature = (400 * self.ureg.K).to("degC")

            with pytest.raises(OffsetUnitCalculusError):
                np.array(2) / temperature

    def test_op_output_unit_delta(self):
        assert get_op_output_unit("delta", self.ureg.m) == self.ureg.m
        assert get_op_output_unit("delta", self.ureg.degC) == self.ureg.delta_degC

    def test_op_output_unit_delta_div(self):
        assert (
            get_op_output_unit(
                "delta,div", self.ureg.m, (self.Q_(1, "m"), self.Q_(1, "s"))
            )
            == self.ureg.m / self.ureg.s
        )
        assert (
            get_op_output_unit(
                "delta,div", self.ureg.degC, (self.Q_(1, "degC"), self.Q_(1, "m"))
            )
            == self.ureg.delta_degC / self.ureg.m
        )

    def test_op_output_unit_div(self):
        assert (
            get_op_output_unit(
                "div", self.ureg.m, (self.Q_(1, "m"), self.Q_(1, "s"), self.Q_(1, "K"))
            )
            == self.ureg.m / self.ureg.s / self.ureg.K
        )
        assert (
            get_op_output_unit("div", self.ureg.s, (1, self.Q_(1, "s")))
            == self.ureg.s**-1
        )

    def test_op_output_unit_variance(self):
        assert get_op_output_unit("variance", self.ureg.m) == self.ureg.m**2
        # with pytest.raises(OffsetUnitCalculusError):
        assert get_op_output_unit("variance", self.ureg.degC) == self.ureg.delta_degC**2

    def test_op_output_unit_square(self):
        assert get_op_output_unit("square", self.ureg.m) == self.ureg.m**2

    def test_op_output_unit_sqrt(self):
        assert get_op_output_unit("sqrt", self.ureg.m) == self.ureg.m**0.5

    def test_op_output_unit_reciprocal(self):
        assert get_op_output_unit("reciprocal", self.ureg.m) == self.ureg.m**-1

    def test_op_output_unit_size(self):
        assert get_op_output_unit("size", self.ureg.m, size=3) == self.ureg.m**3
        with pytest.raises(ValueError):
            get_op_output_unit("size", self.ureg.m)

    def test_numpy_wrap(self):
        with pytest.raises(ValueError):
            numpy_wrap("invalid", np.ones, [], {}, [])
        # TODO (#905 follow-up): test that NotImplemented is returned when upcast types
        # present

    @pytest.mark.parametrize("func", ["isclose", "allclose"])
    def test_close_relative_tolerance(self, func):
        close = getattr(np, func)
        a = self.Q_([101, 103], "cm")
        b = self.Q_([1, 1], "m")
        expected = [True, False] if func == "isclose" else False
        self.assertNDArrayEqual(close(a, b, 2 * self.ureg.percent, 0), expected)
        assert np.all(close(a, b, rtol=self.Q_([2, 4], "percent")))
        with pytest.raises(DimensionalityError):
            close(a, b, rtol=1 * self.ureg.second)

    @pytest.mark.parametrize("func", ["isclose", "allclose"])
    def test_close_temperature_tolerance(self, func):
        close = getattr(np, func)
        a = self.Q_([20, 20], "degC")
        b = self.Q_([21, 23], "degC")
        expected = [True, False] if func == "isclose" else False
        self.assertNDArrayEqual(close(a, b, rtol=0, atol=2 * self.ureg.K), expected)
        assert np.all(close(a, b, rtol=0, atol=6 * self.ureg.delta_degF))

        # A 2 K interval spans 3.6 degrees Fahrenheit.
        f = self.Q_([71, 72], "degF")
        self.assertNDArrayEqual(close(f, a, rtol=0, atol=2 * self.ureg.K), expected)
        assert np.all(close(f, a, rtol=0, atol=4.1))

    @pytest.mark.parametrize("func", ["isclose", "allclose"])
    def test_close_temperature_sequence(self, func):
        close = getattr(np, func)
        # A sequence of quantities sets the comparison scale just like an array.
        c = self.Q_([20, 20], "degC")
        f = self.Q_([70, 73], "degF")
        expected = [True, False] if func == "isclose" else False
        self.assertNDArrayEqual(close(list(c), f, 0, 2 * self.ureg.K), expected)
        assert np.all(close(list(f), c, rtol=0, atol=3 * self.ureg.delta_degC))
        self.assertNDArrayEqual(close(list(c), f, 0, 2), expected)

    @pytest.mark.parametrize("func", ["isclose", "allclose"])
    def test_close_tolerance_sequence(self, func):
        close = getattr(np, func)
        c = self.Q_([20, 20], "degC")
        f = self.Q_([70, 73], "degF")
        expected = [True, False] if func == "isclose" else False
        intervals = [2 * self.ureg.K, 4 * self.ureg.delta_degF]
        self.assertNDArrayEqual(close(c, f, rtol=0, atol=intervals), expected)
        a = self.Q_([101, 103], "cm")
        b = self.Q_([1, 1], "m")
        ratios = [2 * self.ureg.percent, 2 * self.ureg.percent]
        self.assertNDArrayEqual(close(a, b, rtol=ratios, atol=0), expected)
        with pytest.raises(DimensionalityError):
            close(a, b, rtol=[ratios[0], 1 * self.ureg.second])

    def test_trapezoid(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            t = self.Q_(np.array([0.0, 4.0, 8.0]), "degC")
            z = self.Q_(np.array([0.0, 2.0, 4.0]), "m")
            helpers.assert_quantity_equal(
                np.trapezoid(t, x=z), self.Q_(1108.6, "kelvin meter")
            )

    def test_trapezoid_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 4.0, 8.0]), "degC")
        z = self.Q_(np.array([0.0, 2.0, 4.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.trapezoid(t, x=z)

    def test_correlate(self):
        a = self.Q_(np.array([1, 2, 3]), "m")
        v = self.Q_(np.array([0, 1, 0.5]), "s")
        res = np.correlate(a, v, "full")
        ref = np.array([0.5, 2.0, 3.5, 3.0, 0.0])
        assert np.array_equal(res.magnitude, ref)
        assert res.units == "meter * second"

    @pytest.mark.parametrize("quantity_position", ["a", "v", "both"])
    @pytest.mark.parametrize("mode", ["valid", "same", "full"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @helpers.requires_numpy
    def test_correlate_mixed_operands(
        self, sess_registry, quantity_position, mode, dtype
    ):
        signal = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
        template = np.array([0.5, 1.0], dtype=dtype)
        signal_before = signal.copy()
        template_before = template.copy()
        a = (
            sess_registry.Quantity(signal, "meter")
            if quantity_position in ("a", "both")
            else signal
        )
        v = (
            sess_registry.Quantity(template, "second")
            if quantity_position in ("v", "both")
            else template
        )
        result = np.correlate(a, v, mode=mode)
        units = (sess_registry.meter if quantity_position in ("a", "both") else 1) * (
            sess_registry.second if quantity_position in ("v", "both") else 1
        )
        expected = sess_registry.Quantity(
            np.correlate(signal_before, template_before, mode=mode), units
        )
        helpers.assert_quantity_almost_equal(result, expected)
        np.testing.assert_array_equal(signal, signal_before)
        np.testing.assert_array_equal(template, template_before)

    def test_dot(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
            z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
            helpers.assert_quantity_almost_equal(
                np.dot(t, z), self.Q_(1678.9, "kelvin meter")
            )

    def test_dot_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
        z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.dot(t, z)

    def test_cross(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
            z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
            helpers.assert_quantity_almost_equal(
                np.cross(t, z), self.Q_([268.15, -536.3, 268.15], "kelvin meter")
            )

    def test_cross_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
        z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.cross(t, z)

    def test_vdot(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            # Real case with offset
            t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
            z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
            helpers.assert_quantity_almost_equal(
                np.vdot(t, z), self.Q_(1678.9, "kelvin meter")
            )
            # Complex case
            a = self.Q_(np.array([1j, 2j]), "m")
            b = self.Q_(np.array([1j, 2j]), "s")
            # conj(1j)*1j + conj(2j)*2j = 1 + 4 = 5
            helpers.assert_quantity_almost_equal(np.vdot(a, b), self.Q_(5.0, "m * s"))

    def test_vdot_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
        z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.vdot(t, z)

    def test_inner(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
            z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
            helpers.assert_quantity_almost_equal(
                np.inner(t, z), self.Q_(1678.9, "kelvin meter")
            )

    def test_inner_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 5.0, 10.0]), "degC")
        z = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.inner(t, z)

    def test_outer(self):
        with ExitStack() as stack:
            stack.callback(
                setattr,
                self.ureg,
                "autoconvert_offset_to_baseunit",
                self.ureg.autoconvert_offset_to_baseunit,
            )
            self.ureg.autoconvert_offset_to_baseunit = True
            t = self.Q_(np.array([0.0, 5.0]), "degC")
            z = self.Q_(np.array([1.0, 2.0]), "m")
            # [273.15, 278.15] outer [1.0, 2.0] = [[273.15, 546.3], [278.15, 556.3]]
            expected = np.array([[273.15, 546.3], [278.15, 556.3]])
            helpers.assert_quantity_almost_equal(
                np.outer(t, z), self.Q_(expected, "kelvin meter")
            )

    def test_outer_no_autoconvert(self):
        t = self.Q_(np.array([0.0, 5.0]), "degC")
        z = self.Q_(np.array([1.0, 2.0]), "m")
        with pytest.raises(OffsetUnitCalculusError):
            np.outer(t, z)

    def test_vecdot(self):
        a = self.Q_(np.array([1.0, 2.0, 3.0]), "m")
        b = self.Q_(np.array([4.0, 5.0, 6.0]), "s")
        helpers.assert_quantity_almost_equal(np.vecdot(a, b), self.Q_(32.0, "m * s"))
        helpers.assert_quantity_almost_equal(
            np.linalg.vecdot(a, b), self.Q_(32.0, "m * s")
        )

    def test_matvec_vecmat(self):
        m = self.Q_(np.arange(6.0).reshape(2, 3), "m")
        v = self.Q_(np.array([1.0, 2.0, 3.0]), "s")
        w = self.Q_(np.array([1.0, 2.0]), "s")
        helpers.assert_quantity_almost_equal(
            np.matvec(m, v), self.Q_(np.matvec(m.magnitude, v.magnitude), "m * s")
        )
        helpers.assert_quantity_almost_equal(
            np.vecmat(w, m), self.Q_(np.vecmat(w.magnitude, m.magnitude), "m * s")
        )

    def test_mul_func_positional_args(self):
        a = self.Q_(np.arange(6.0).reshape(2, 3), "m")
        b = self.Q_(np.arange(6.0).reshape(3, 2), "s")
        helpers.assert_quantity_almost_equal(
            np.tensordot(a, b, 1),
            self.Q_(np.tensordot(a.magnitude, b.magnitude, 1), "m * s"),
        )
        u = self.Q_(np.array([[1.0, 2.0, 3.0]]), "m")
        v = self.Q_(np.array([[4.0], [5.0], [6.0]]), "s")
        helpers.assert_quantity_almost_equal(
            np.cross(u, v.T, -1, -1),
            self.Q_(np.cross(u.magnitude, v.magnitude.T, -1, -1), "m * s"),
        )
