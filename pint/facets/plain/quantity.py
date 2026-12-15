"""
pint.facets.plain.quantity
~~~~~~~~~~~~~~~~~~~~~~~~~

:copyright: 2022 by Pint Authors, see AUTHORS for more details.
:license: BSD, see LICENSE for more details.
"""
# pyright: reportInvalidTypeArguments=warning

from __future__ import annotations

import copy
import datetime
import locale
import numbers
import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
from types import NotImplementedType
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    Generic,
    Self,
    TypeVar,
    cast,
    overload,
)

from ..._typing import Magnitude, QuantityOrUnitLike, Scalar, UnitLike
from ...compat import (
    HAS_NUMPY,
    eq,
    is_ndarray_or_duck,
    is_upcast_type,
    np,
    zero_or_nan,
)
from ...errors import DimensionalityError, OffsetUnitCalculusError, PintTypeError
from ...util import (
    PrettyIPython,
    SharedRegistryObject,
    UnitsContainer,
    to_units_container,
)
from . import qto
from .definitions import UnitDefinition

if TYPE_CHECKING:
    import optype as opt
    import optype.numpy as npt
    from optype import do_neg, do_pos, do_round

    from ..context import Context
    from ..system import System
    from .unit import PlainUnit as Unit
    from .unit import UnitsContainer as UnitsContainerT

    if HAS_NUMPY:
        import numpy as np  # noqa

else:
    do_round = round
    do_pos = operator.pos
    do_neg = operator.neg

try:
    import uncertainties.unumpy as unp
    from uncertainties import ufloat

    HAS_UNCERTAINTIES = True
except ImportError:
    unp = np
    ufloat = Ufloat = None
    HAS_UNCERTAINTIES = False


def ireduce_dimensions[X, **P, R: PlainQuantity | NotImplementedType](
    f: Callable[Concatenate[X, P], R],
) -> Callable[Concatenate[X, P], R]:
    """This decorator applies the operations `ito_preferred()` and `ito_reduced_units()` to the result as needed."""

    def wrapped(self: X, *args: P.args, **kwargs: P.kwargs) -> R:
        result = f(self, *args, **kwargs)
        try:
            if result._REGISTRY.autoconvert_to_preferred:
                result._auto_convert(result.to_preferred, result.ito_preferred)
        except AttributeError:
            pass

        try:
            if result._REGISTRY.auto_reduce_dimensions:
                result._auto_convert(result.to_reduced_units, result.ito_reduced_units)
        except AttributeError:
            pass
        return result

    return wrapped


def check_implemented(f):
    def wrapped(self, *args, **kwargs):
        other = args[0]
        if is_upcast_type(type(other)):
            return NotImplemented
        # pandas often gets to arrays of quantities [ Q_(1,"m"), Q_(2,"m")]
        # and expects PlainQuantity * array[PlainQuantity] should return NotImplemented
        elif isinstance(other, list) and other and isinstance(other[0], type(self)):
            return NotImplemented
        return f(self, *args, **kwargs)

    return wrapped


# TODO: remove this utility function since it's not used anywhere
def method_wraps(numpy_func):
    if isinstance(numpy_func, str):
        numpy_func = getattr(np, numpy_func, None)

    def wrapper(func):
        func.__wrapped__ = numpy_func

        return func

    return wrapper


# TODO: remove all nonmultiplicative remnants

MagnitudeT_co = TypeVar("MagnitudeT_co", bound=Magnitude, covariant=True)


class PlainQuantity(PrettyIPython, SharedRegistryObject, Generic[MagnitudeT_co]):
    """Describes a physical quantity: the product of a numerical value and a unit of measurement.

    Parameters
    ----------
    value : str, PlainQuantity, datetime.timedelta or any numeric type
        Value of the physical quantity to be created.
    units : UnitsContainer, str, PlainQuantity or None, default: None
        Units of the physical quantity to be created.
        If this is a :class:`PlainQuantity`, its :attr:`.magnitude` will be ignored:
        in case it does not equal ``1``, pint will additionally issue a warning.

    Returns
    -------

    """

    # NOTE: The method signatures here must be kept in sync with Quantity's overloads
    #   (you can find the class in pint/registry.py)

    _magnitude: MagnitudeT_co

    @property
    def ndim(self) -> int:
        if isinstance(self.magnitude, numbers.Number):
            return 0
        if str(type(self.magnitude)) == "NAType":
            return 0
        return self.magnitude.ndim

    @property
    def force_ndarray(self) -> bool:
        return self._REGISTRY.force_ndarray

    @property
    def force_ndarray_like(self) -> bool:
        return self._REGISTRY.force_ndarray_like

    def __reduce__(
        self,
    ) -> tuple[
        Callable[
            [type[PlainQuantity[MagnitudeT_co]], MagnitudeT_co, UnitsContainer],
            PlainQuantity[MagnitudeT_co],
        ],
        tuple[type[PlainQuantity[MagnitudeT_co]], MagnitudeT_co, UnitsContainer],
    ]:
        """Allow pickling quantities. Since UnitRegistries are not pickled, upon
        unpickling the new object is always attached to the application registry.
        """
        from pint import _unpickle_quantity

        # Note: type(self) would be a mistake as subclasses built by
        # dynamically can't be pickled
        # TODO: Check if this is still the case.
        return _unpickle_quantity, (PlainQuantity, self.magnitude, self._units)

    @overload
    def __new__(
        cls, value: datetime.timedelta | np.timedelta64, units: UnitLike | None = None
    ) -> "PlainQuantity[float]": ...
    @overload
    def __new__(
        cls, value: str, units: UnitLike | None = None
    ) -> "PlainQuantity[Any]": ...
    @overload  # FIXME: This could be more precise
    def __new__[ScalarT: Scalar](  # type: ignore[misc]
        cls, value: Sequence[ScalarT], units: UnitLike | None = None
    ) -> "PlainQuantity[npt.Array1D]": ...
    @overload  # This overload allows for `PlainQuantity[Any](<T>)` to return `PlainQuantity[T]`.
    def __new__[T: Magnitude](
        cls,
        value: T,
        units: UnitLike | None = None,
    ) -> "PlainQuantity[T]": ...
    @overload
    def __new__(cls, value: Self, units: UnitLike | None = None) -> Self: ...

    def __new__(
        cls: type[PlainQuantity], value: object, units: UnitLike | None = None
    ) -> PlainQuantity:
        if is_upcast_type(type(value)):
            raise TypeError(f"PlainQuantity cannot wrap upcast type {type(value)}")

        if units is None and isinstance(value, str):
            if value == "":
                raise ValueError(
                    "Expression to parse as PlainQuantity cannot be an empty string."
                )
            ureg = SharedRegistryObject.__new__(cls)._REGISTRY
            inst = ureg.parse_expression(value)
            return cls.__new__(cls, inst)

        if units is None and isinstance(value, cls):
            return copy.copy(value)

        inst = SharedRegistryObject().__new__(cls)

        parts = inst._REGISTRY._as_magnitude_and_units(value)
        if parts is not None:
            m, u = parts
            inst._magnitude = m
            inst._units = inst._REGISTRY.parse_units(u)._units
            if units:
                inst._auto_convert(inst.to, inst.ito, units)
            return inst

        units = inst._REGISTRY._into_units(units, target_class_name="PlainQuantity")
        inst._magnitude = inst._REGISTRY._into_magnitude(
            value, units, parse_strings=True
        )
        inst._units = units

        return inst

    def _coerce_operand(self, other: object) -> PlainQuantity:
        """Turn an operand that carries its own units (e.g. a timedelta) into a quantity."""
        parts = self._REGISTRY._as_magnitude_and_units(other)
        if parts is None:
            return other
        return self.__class__(*parts)

    def __iter__[T: Magnitude](
        self: PlainQuantity[opt.CanIter[T]],
    ) -> Iterator[PlainQuantity[T]]:
        # Make sure that, if self.magnitude is not iterable, we raise TypeError as soon
        # as one calls iter(self) without waiting for the first element to be drawn from
        # the iterator
        it_magnitude: Iterator[T] = iter(self.magnitude)  # type: ignore

        def it_outer():
            for element in it_magnitude:
                cls: type[PlainQuantity[T]] = self.__class__  # type: ignore
                yield cls(element, self._units)

        return it_outer()

    def __copy__(self) -> Self:
        ret = self.__class__(copy.copy(self._magnitude), self._units)
        return ret

    def __deepcopy__(self, memo) -> Self:
        ret = self.__class__(
            copy.deepcopy(self._magnitude, memo), copy.deepcopy(self._units, memo)
        )
        return ret

    def __format__(self, spec: str) -> str:
        return self._REGISTRY.formatter.format_quantity(self, spec)

    def __str__(self) -> str:
        return self._REGISTRY.formatter.format_quantity(self)

    def __bytes__(self) -> bytes:
        return str(self).encode(locale.getpreferredencoding())

    def __repr__(self) -> str:
        return f'Quantity({repr(self._magnitude)}, "{self._units}")'

    def __hash__(self) -> int:
        self_base = self.to_base_units()
        if self_base.dimensionless:
            return hash(self_base.magnitude)

        return hash((self_base.__class__, self_base.magnitude, self_base.units))

    @property
    def magnitude(self) -> MagnitudeT_co:
        """PlainQuantity's magnitude. Long form for :py:attr:`.m`"""
        return self._magnitude

    @property
    def m(self) -> MagnitudeT_co:
        """PlainQuantity's magnitude. Short form for :py:attr:`.magnitude`"""
        return self._magnitude

    def m_as(self, units: QuantityOrUnitLike | None) -> MagnitudeT_co:
        """PlainQuantity's magnitude expressed in particular units.

        Parameters
        ----------
        units : pint.PlainQuantity, str or dict
            destination units

        Returns
        -------

        """
        return self.to(units).magnitude

    @property
    def units(self) -> Unit:
        """PlainQuantity's units. Long form for :py:attr:`.u`"""
        return self._REGISTRY.Unit(self._units)

    @property
    def u(self) -> Unit:
        """PlainQuantity's units. Short form for :py:attr:`.units`"""
        return self._REGISTRY.Unit(self._units)

    @property
    def unitless(self) -> bool:
        """Whether this quantity does not have any units."""
        # TODO: does this imply :py:attr:`self.dimensionless`? If so this can be added to the docstring.
        return not bool(self.to_root_units()._units)

    def unit_items(self) -> Iterable[tuple[str, Scalar]]:
        """A view of the unit items."""
        return self._units.unit_items()

    @property
    def dimensionless(self) -> bool:
        """Whether this quantity is dimensionless."""
        tmp = self.to_root_units()

        return not bool(tmp.dimensionality)

    _dimensionality: UnitsContainerT | None = None
    _dimensionality_units: UnitsContainerT | None = None

    @property
    def dimensionality(self) -> UnitsContainerT:
        """
        Returns
        -------
        dict
            Dimensionality of the PlainQuantity, e.g. ``{length: 1, time: -1}``
        """
        # In-place operations rebind ``_units``, which invalidates the cache.
        units = self._units
        if self._dimensionality_units is not units:
            self._dimensionality = self._REGISTRY._get_dimensionality(units)
            self._dimensionality_units = units

        return self._dimensionality

    def check(self, dimension: UnitLike) -> bool:
        """Return :py:const:`True` if the quantity's dimension matches passed dimension."""
        return self.dimensionality == self._REGISTRY.get_dimensionality(dimension)

    @classmethod
    def from_list[T: np.floating | np.integer](
        cls: type[PlainQuantity[opt.numpy.Array1D[np.float64]]],
        quant_list: list[
            PlainQuantity[np.floating]
            | PlainQuantity[np.integer]
            | PlainQuantity[float]
            | PlainQuantity[int]
        ],
        units: UnitLike | None = None,
    ) -> PlainQuantity[opt.numpy.Array1D[np.float64]]:
        """Transforms a list of Quantities into an numpy.array quantity.
        If no units are specified, the unit of the first element will be used.
        Same as from_sequence.

        If units is not specified and list is empty, the unit cannot be determined
        and a ValueError is raised.

        Parameters
        ----------
        quant_list : list of pint.PlainQuantity
            list of pint.PlainQuantity
        units : UnitsContainer, str or pint.PlainQuantity
            units of the physical quantity to be created (Default value = None)

        Returns
        -------
        pint.PlainQuantity
        """
        return cls.from_sequence(quant_list, units=units)

    @classmethod
    def from_sequence(
        cls: type[PlainQuantity[opt.numpy.Array1D[np.float64]]],
        seq: Sequence[
            PlainQuantity[np.floating]
            | PlainQuantity[np.integer]
            | PlainQuantity[float]
            | PlainQuantity[int]
        ],
        units: UnitLike | None = None,
    ) -> PlainQuantity[opt.numpy.Array1D[np.float64]]:
        """Transforms a sequence of Quantities into an numpy.array quantity.
        If no units are specified, the unit of the first element will be used.

        If units is not specified and sequence is empty, the unit cannot be determined
        and a ValueError is raised.

        Parameters
        ----------
        seq : sequence of pint.PlainQuantity
            sequence of pint.PlainQuantity
        units : UnitsContainer, str or pint.PlainQuantity
            units of the physical quantity to be created (Default value = None)

        Returns
        -------
        pint.PlainQuantity
        """

        len_seq = len(seq)
        if units is None:
            if len_seq:
                units = seq[0].u
            else:
                raise ValueError("Cannot determine units from empty sequence!")

        a = np.empty(len_seq)

        for i, seq_i in enumerate(seq):
            a[i] = seq_i.m_as(units)
            # raises DimensionalityError if incompatible units are used in the sequence

        return cls(a, units)

    @classmethod
    def from_tuple(
        cls, tup: tuple[MagnitudeT_co, Iterable[tuple[str, Scalar]]]
    ) -> Self:
        for units_tup in tup[1]:
            cls._REGISTRY.get_name(units_tup[0])
        return cls(tup[0], cls._REGISTRY.UnitsContainer(tup[1]))

    def to_tuple(self) -> tuple[MagnitudeT_co, tuple[tuple[str, Scalar], ...]]:
        return self.m, tuple(self._units.items())

    def compatible_units(self, *contexts) -> frozenset[Unit]:
        if contexts:
            with self._REGISTRY.context(*contexts):
                return self._REGISTRY.get_compatible_units(self._units)

        return self._REGISTRY.get_compatible_units(self._units)

    def is_compatible_with(
        self, other: Any, *contexts: str | Context, **ctx_kwargs: Any
    ) -> bool:
        """check if the other object is compatible

        Parameters
        ----------
        other
            The object to check. Treated as dimensionless if not a
            PlainQuantity, Unit or str.
        *contexts : str or pint.Context
            Contexts to use in the transformation.
        **ctx_kwargs :
            Values for the Context/s

        Returns
        -------
        bool
        """
        from .unit import PlainUnit

        if contexts or self._REGISTRY._active_ctx:
            try:
                self.to(other, *contexts, **ctx_kwargs)
                return True
            except DimensionalityError:
                return False

        if isinstance(other, (PlainQuantity, PlainUnit)):
            return self.dimensionality == other.dimensionality

        if isinstance(other, str):
            return (
                self.dimensionality
                == self._REGISTRY.parse_expression(other).dimensionality
            )

        return self.dimensionless

    @property
    def _is_numpy_view(self) -> bool:
        return (
            HAS_NUMPY
            and isinstance(self._magnitude, np.ndarray)
            and self._magnitude.base is not None
        )

    def _auto_convert(self, convert, convert_inplace, *args) -> None:
        """Convert automatically without rescaling a shared NumPy buffer."""
        if self._is_numpy_view:
            converted = convert(*args)
            # Keep 0-D arrays writable even if NumPy produced a scalar.
            self._magnitude = np.asanyarray(converted._magnitude)
            self._units = converted._units
        else:
            convert_inplace(*args)

    def _convert_magnitude_not_inplace(self, other, *contexts, **ctx_kwargs):
        if contexts:
            with self._REGISTRY.context(*contexts, **ctx_kwargs):
                return self._REGISTRY.convert(self._magnitude, self._units, other)

        return self._REGISTRY.convert(self._magnitude, self._units, other, **ctx_kwargs)

    def _convert_magnitude(self, other, *contexts, **ctx_kwargs):
        if contexts:
            with self._REGISTRY.context(*contexts, **ctx_kwargs):
                return self._REGISTRY.convert(self._magnitude, self._units, other)

        return self._REGISTRY.convert(
            self._magnitude,
            self._units,
            other,
            inplace=is_ndarray_or_duck(self._magnitude),
            **ctx_kwargs,
        )

    def ito(
        self, other: QuantityOrUnitLike | None = None, *contexts, **ctx_kwargs
    ) -> None:
        """Inplace rescale to different units.

        Parameters
        ----------
        other : pint.PlainQuantity, str or dict
            Destination units. (Default value = None)
        *contexts : str or pint.Context
            Contexts to use in the transformation.
        **ctx_kwargs :
            Values for the Context/s
        """

        other = (
            self.UnitsContainer({})
            if other is None
            else to_units_container(other, self._REGISTRY)
        )

        if self._is_numpy_view and self._units != other:
            with (
                self._REGISTRY.context(*contexts, **ctx_kwargs)
                if contexts
                else nullcontext()
            ):
                if self.check(other):
                    raise ValueError(
                        "Cannot change the units of a NumPy view in place. "
                        "Use to() to obtain a separate quantity."
                    )

        self._magnitude = self._convert_magnitude(other, *contexts, **ctx_kwargs)
        self._units = other

        return None

    def to(
        self, other: QuantityOrUnitLike | None = None, *contexts, **ctx_kwargs
    ) -> Self:
        """Return PlainQuantity rescaled to different units.

        Parameters
        ----------
        other : pint.PlainQuantity, str or dict
            destination units. (Default value = None)
        *contexts : str or pint.Context
            Contexts to use in the transformation.
        **ctx_kwargs :
            Values for the Context/s

        Returns
        -------
        pint.PlainQuantity
        """
        other = (
            self.UnitsContainer({})
            if other is None
            else to_units_container(other, self._REGISTRY)
        )

        magnitude = self._convert_magnitude_not_inplace(other, *contexts, **ctx_kwargs)

        return self.__class__(magnitude, other)

    def ito_root_units(self) -> None:
        """Return PlainQuantity rescaled to root units."""

        _, other = self._REGISTRY._get_root_units(self._units)

        self.ito(other)

    def to_root_units(self) -> Self:
        """Return PlainQuantity rescaled to root units."""

        _, other = self._REGISTRY._get_root_units(self._units)

        magnitude = self._convert_magnitude_not_inplace(other)

        return self.__class__(magnitude, other)

    def ito_base_units(self, system: str | System | None = None) -> None:
        """Return PlainQuantity rescaled to plain units.

        Parameters
        ----------
        system : str or System, optional
            The unit system to convert to. If None, uses the registry's
            default system.
        """

        _, other = self._REGISTRY._get_base_units(self._units, system=system)

        self.ito(other)

    def to_base_units(self, system: str | System | None = None) -> Self:
        """Return PlainQuantity rescaled to plain units.

        Parameters
        ----------
        system : str or System, optional
            The unit system to convert to. If None, uses the registry's
            default system.
        """

        _, other = self._REGISTRY._get_base_units(self._units, system=system)

        magnitude = self._convert_magnitude_not_inplace(other)

        return self.__class__(magnitude, other)

    # Functions not essential to a Quantity but it is
    # convenient that they live in PlainQuantity.
    # They are implemented elsewhere to keep Quantity class clean.
    to_compact = qto.to_compact
    to_preferred = qto.to_preferred
    ito_preferred = qto.ito_preferred
    to_reduced_units = qto.to_reduced_units
    ito_reduced_units = qto.ito_reduced_units
    to_unprefixed = qto.to_unprefixed
    ito_unprefixed = qto.ito_unprefixed

    # Mathematical operations
    def __int__(self: PlainQuantity[opt.CanInt]) -> int:
        if self.dimensionless:
            return int(self._convert_magnitude_not_inplace(UnitsContainer()))
        raise DimensionalityError(self._units, "dimensionless")

    def __float__(self: PlainQuantity[opt.CanFloat]) -> float:
        if self.dimensionless:
            return float(self._convert_magnitude_not_inplace(UnitsContainer()))
        raise DimensionalityError(self._units, "dimensionless")

    def __complex__(self: PlainQuantity[opt.CanComplex]) -> complex:
        if self.dimensionless:
            return complex(self._convert_magnitude_not_inplace(UnitsContainer()))
        raise DimensionalityError(self._units, "dimensionless")

    @check_implemented
    def _iadd_sub(
        self, other: PlainQuantity | list | tuple | Magnitude, op
    ) -> Self | NotImplementedType:
        """Perform addition or subtraction operation in-place and return the result.

        Parameters
        ----------
        other : pint.PlainQuantity or magnitude-like
            object to be added to / subtracted from self
        op : function
            operator function (e.g. operator.add, operator.isub)

        """
        other = self._coerce_operand(other)

        if not self._check(other):
            # NOTE: other is not a PlainQuantity (because if the registry does not match, _check() raises)
            # Normalize the rhs
            try:
                other_magnitude = self._REGISTRY._into_magnitude(other)
            except PintTypeError:
                raise
            except TypeError:
                return NotImplemented
            # Do the operation
            if zero_or_nan(other_magnitude, True):
                # If the other value is 0 (but not PlainQuantity 0) do the operation without checking units.
                # We do the calculation anyway instead of just returning the same value
                #   to enforce any shape checking and type casting due to the operation.
                self._magnitude = op(self._magnitude, other_magnitude)
                return self
            elif self.dimensionless:
                # Ensure the magnitude matches the dimensionless value before doing the calculation (#54)
                self._auto_convert(self.to, self.ito, self.UnitsContainer())
                self._magnitude = op(self._magnitude, other_magnitude)
                return self
            else:
                raise DimensionalityError(self._units, "dimensionless")

        if not self.dimensionality == other.dimensionality:
            raise DimensionalityError(
                self._units, other._units, self.dimensionality, other.dimensionality
            )

        # Next we define some variables to make if-clauses more readable.
        self_non_mul_units = self._get_non_multiplicative_units()
        is_self_multiplicative = len(self_non_mul_units) == 0
        if len(self_non_mul_units) == 1:
            self_non_mul_unit = self_non_mul_units[0]
        other_non_mul_units = other._get_non_multiplicative_units()
        is_other_multiplicative = len(other_non_mul_units) == 0
        if len(other_non_mul_units) == 1:
            other_non_mul_unit = other_non_mul_units[0]

        # Presence of non-multiplicative units gives rise to several cases.
        if is_self_multiplicative and is_other_multiplicative:
            if self._units == other._units:
                self._magnitude = op(self._magnitude, other._magnitude)
            # If only self has a delta unit, other determines unit of result.
            elif self._get_delta_units() and not other._get_delta_units():
                self._magnitude = op(
                    self._convert_magnitude(other._units), other._magnitude
                )
                self._units = other._units
            else:
                self._magnitude = op(self._magnitude, other.to(self._units)._magnitude)

        elif (
            op == operator.isub
            and len(self_non_mul_units) == 1
            and self._units[self_non_mul_unit] == 1
            and not other._has_compatible_delta(self_non_mul_unit)
        ):
            if self._units == other._units:
                self._magnitude = op(self._magnitude, other._magnitude)
            else:
                self._magnitude = op(self._magnitude, other.to(self._units)._magnitude)
            self._units = self._units.rename(
                self_non_mul_unit, "delta_" + self_non_mul_unit
            )

        elif (
            op == operator.isub
            and len(other_non_mul_units) == 1
            and other._units[other_non_mul_unit] == 1
            and not self._has_compatible_delta(other_non_mul_unit)
        ):
            # we convert to self directly since it is multiplicative
            self._magnitude = op(self._magnitude, other.to(self._units)._magnitude)

        elif (
            len(self_non_mul_units) == 1
            # order of the dimension of offset unit == 1 ?
            and self._units[self_non_mul_unit] == 1
            and other._has_compatible_delta(self_non_mul_unit)
        ):
            # Replace offset unit in self by the corresponding delta unit.
            # This is done to prevent a shift by offset in the to()-call.
            tu = self._units.rename(self_non_mul_unit, "delta_" + self_non_mul_unit)
            self._magnitude = op(self._magnitude, other.to(tu)._magnitude)
        elif (
            len(other_non_mul_units) == 1
            # order of the dimension of offset unit == 1 ?
            and other._units[other_non_mul_unit] == 1
            and self._has_compatible_delta(other_non_mul_unit)
        ):
            # Replace offset unit in other by the corresponding delta unit.
            # This is done to prevent a shift by offset in the to()-call.
            tu = other._units.rename(other_non_mul_unit, "delta_" + other_non_mul_unit)
            self._magnitude = op(self._convert_magnitude(tu), other._magnitude)
            self._units = other._units
        else:
            raise OffsetUnitCalculusError(self._units, other._units)

        return self

    @check_implemented
    def _add_sub(self, other, op):
        """Perform addition or subtraction operation and return the result.

        Parameters
        ----------
        other : pint.PlainQuantity or magnitude-like
            object to be added to / subtracted from self
        op : function
            operator function (e.g. operator.add, operator.isub)
        """
        other = self._coerce_operand(other)

        if not self._check(other):
            # NOTE: other is not a PlainQuantity (because if the registry does not match, _check() raises)
            # Normalize the rhs
            try:
                other_magnitude = self._REGISTRY._into_magnitude(other)
            except PintTypeError:
                raise
            except TypeError:
                return NotImplemented
            # Do the operation
            if zero_or_nan(other_magnitude, True):
                # If the other value is 0 or NaN (but not a PlainQuantity) do the operation without checking units.
                # We do the calculation anyway instead of just returning the same value
                #   to enforce any shape checking and type casting due to the operation.
                magnitude = op(self._magnitude, other_magnitude)
            elif self.dimensionless:
                # Ensure the magnitude matches the dimensionless value before doing the calculation (#54)
                self = self.to(self.UnitsContainer())
                magnitude = op(self._magnitude, other_magnitude)
            else:
                raise DimensionalityError(self._units, "dimensionless")
            return self.__class__(magnitude, self._units)

        # Since it has a registry, other must be a PlainQuantity (with the correct registry)
        other = cast(PlainQuantity, other)

        # Special case for logarithmic units: dB can be added to dBm, dBW, etc.
        # Get non-multiplicative units before checking dimensionality
        self_non_mul_units = self._get_non_multiplicative_units()
        other_non_mul_units = other._get_non_multiplicative_units()

        # Next we define some variables to make if-clauses more readable.
        # We already have self_non_mul_units and other_non_mul_units from our logarithmic check
        is_self_multiplicative = len(self_non_mul_units) == 0
        is_other_multiplicative = len(other_non_mul_units) == 0

        if len(self_non_mul_units) == 1:
            self_non_mul_unit = self_non_mul_units[0]
        if len(other_non_mul_units) == 1:
            other_non_mul_unit = other_non_mul_units[0]

        # Check if we're dealing with logarithmic units that can be added (dB + dBm, etc.)
        if self._is_logarithmic and other._is_logarithmic:
            self_base = self.to_base_units()
            other_base = other.to_base_units()
            if op == operator.add:
                result = self_base * other_base
            elif op == operator.sub:
                result = self_base / other_base

            if self_base.dimensionless and other_base.dimensionless:
                return result.to(self._units)
            elif self_base.dimensionless:
                return result.to(other._units)
            elif other_base.dimensionless:
                return result.to(self._units)
            else:
                return result

        if not self.dimensionality == other.dimensionality:
            raise DimensionalityError(
                self._units, other._units, self.dimensionality, other.dimensionality
            )

        # Presence of non-multiplicative units gives rise to several cases.
        if is_self_multiplicative and is_other_multiplicative:
            if self._units == other._units:
                magnitude = op(self._magnitude, other._magnitude)
                units = self._units
            # If only self has a delta unit, other determines unit of result.
            elif self._get_delta_units() and not other._get_delta_units():
                magnitude = op(
                    self._convert_magnitude_not_inplace(other._units), other._magnitude
                )
                units = other._units
            else:
                units = self._units
                magnitude = op(self._magnitude, other.to(self._units).magnitude)

        elif (
            op == operator.sub
            and len(self_non_mul_units) == 1
            and self._units[self_non_mul_unit] == 1
            and not other._has_compatible_delta(self_non_mul_unit)
        ):
            if self._units == other._units:
                magnitude = op(self._magnitude, other._magnitude)
            else:
                magnitude = op(self._magnitude, other.to(self._units)._magnitude)
            units = self._units.rename(self_non_mul_unit, "delta_" + self_non_mul_unit)

        elif (
            op == operator.sub
            and len(other_non_mul_units) == 1
            and other._units[other_non_mul_unit] == 1
            and not self._has_compatible_delta(other_non_mul_unit)
        ):
            # we convert to self directly since it is multiplicative
            magnitude = op(self._magnitude, other.to(self._units)._magnitude)
            units = self._units

        elif (
            len(self_non_mul_units) == 1
            # order of the dimension of offset unit == 1 ?
            and self._units[self_non_mul_unit] == 1
            and other._has_compatible_delta(self_non_mul_unit)
        ):
            # Replace offset unit in self by the corresponding delta unit.
            # This is done to prevent a shift by offset in the to()-call.
            tu = self._units.rename(self_non_mul_unit, "delta_" + self_non_mul_unit)
            magnitude = op(self._magnitude, other.to(tu).magnitude)
            units = self._units
        elif (
            len(other_non_mul_units) == 1
            # order of the dimension of offset unit == 1 ?
            and other._units[other_non_mul_unit] == 1
            and self._has_compatible_delta(other_non_mul_unit)
        ):
            # Replace offset unit in other by the corresponding delta unit.
            # This is done to prevent a shift by offset in the to()-call.
            tu = other._units.rename(other_non_mul_unit, "delta_" + other_non_mul_unit)
            magnitude = op(self._convert_magnitude_not_inplace(tu), other._magnitude)
            units = other._units
        else:
            raise OffsetUnitCalculusError(self._units, other._units)

        return self.__class__(magnitude, units)

    # Quantity[float] += datetime -> becomes datetime
    @overload
    def __iadd__[T: int | float](
        self: PlainQuantity[T], other: datetime.datetime
    ) -> datetime.datetime: ...
    # General overload (should work in most cases)
    @overload
    def __iadd__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanIAdd[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    def __iadd__(self, other):
        if isinstance(other, datetime.datetime):
            return cast("PlainQuantity[int | float]", self).to_timedelta() + other
        elif is_ndarray_or_duck(self._magnitude):
            return self._iadd_sub(other, operator.iadd)
        return self._add_sub(other, operator.add)

    # PlainQuantity[float] + datetime -> datetime
    @overload
    def __add__(
        self: PlainQuantity[int | float], other: datetime.datetime
    ) -> datetime.datetime: ...
    # PlainQuantity[float | array[float]] + timedelta -> PlainQuantity[float | array[float]]
    @overload
    def __add__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads (should work in most cases)
    @overload
    def __add__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanAdd[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __add__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRAdd[MagnitudeT_co, U]]
        | opt.CanRAdd[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __add__(self, other):
        if isinstance(other, datetime.datetime):
            return cast("PlainQuantity[int | float]", self).to_timedelta() + other
        return self._add_sub(other, operator.add)

    if TYPE_CHECKING:
        __radd__ = __add__
    else:
        # this way a subclass can override just `__add__`
        # and `__radd__` will have the same behavior
        def __radd__(self, other):
            return self.__add__(other)

    def __isub__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanISub[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if is_ndarray_or_duck(self._magnitude):
            return self._iadd_sub(other, operator.isub)

        return self._add_sub(other, operator.sub)

    # PlainQuantity[float | array[float]] - timedelta -> PlainQuantity[float | array[float]]
    @overload
    def __sub__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads (should work in most cases)
    @overload
    def __sub__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanSub[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __sub__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRSub[MagnitudeT_co, U]]
        | opt.CanRSub[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __sub__(self, other):
        return self._add_sub(other, operator.sub)

    # datetime - PlainQuantity[float] -> datetime
    @overload
    def __rsub__(
        self: PlainQuantity[int | float],
        other: datetime.datetime,
    ) -> datetime.datetime: ...
    # timedelta - PlainQuantity[float | array[float]] -> PlainQuantity[float | array[float]]
    @overload
    def __rsub__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads (should work in most cases)
    @overload
    def __rsub__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanRSub[T, U]], other: T
    ) -> PlainQuantity[U]: ...
    @overload
    def __rsub__[U: Magnitude](
        self,
        other: opt.CanSub[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __rsub__(self, other):
        if isinstance(other, datetime.datetime):
            return other - cast("PlainQuantity[int | float]", self).to_timedelta()

        return -self._add_sub(other, operator.sub)

    def _imul_div(self, other, magnitude_op, units_op=None):
        auto_convert = (
            self._REGISTRY.auto_reduce_dimensions
            or self._REGISTRY.autoconvert_to_preferred
        )
        if not (
            auto_convert and self._is_numpy_view and self._magnitude.flags.writeable
        ):
            return self._imul_div_inplace(other, magnitude_op, units_op)

        # The units after reduction determine whether the result can be written
        # back to the view. Use the in-place operator on a copy to retain NumPy's
        # casting and broadcasting rules without exposing an intermediate value.
        result = copy.copy(self)._mul_div(other, magnitude_op, units_op)
        if result is NotImplemented:
            return NotImplemented
        magnitude = np.asanyarray(result._magnitude)
        if result._units == self._units:
            self._magnitude[...] = magnitude.astype(
                self._magnitude.dtype, casting="same_kind", copy=False
            )
        else:
            self._magnitude = magnitude
            self._units = result._units
        return self

    @check_implemented
    @ireduce_dimensions
    def _imul_div_inplace(
        self: PlainQuantity,
        other,
        magnitude_op: Callable[[Magnitude, Magnitude], Magnitude],
        units_op: Callable[[UnitsContainer, UnitsContainer], UnitsContainer]
        | None = None,
    ):
        """Perform multiplication or division operation in-place and return the
        result.

        Parameters
        ----------
        other : pint.PlainQuantity or magnitude-like
            object to be multiplied/divided with self
        magnitude_op : function
            operator function to perform on the magnitudes
            (e.g. operator.mul)
        units_op : function or None
            operator function to perform on the units; if None,
            *magnitude_op* is used (Default value = None)

        Returns
        -------

        """
        if units_op is None:
            units_op = cast(
                Callable[[UnitsContainer, UnitsContainer], UnitsContainer], magnitude_op
            )

        other = self._coerce_operand(other)

        offset_units_self = self._get_non_multiplicative_units()
        no_offset_units_self = len(offset_units_self)

        if not self._check(other):
            if not self._ok_for_muldiv(no_offset_units_self):
                raise OffsetUnitCalculusError(self._units, getattr(other, "units", ""))
            if len(offset_units_self) == 1:
                if self._units[offset_units_self[0]] != 1 or magnitude_op not in (
                    operator.mul,
                    operator.imul,
                ):
                    raise OffsetUnitCalculusError(
                        self._units, getattr(other, "units", "")
                    )
            try:
                other_magnitude = self._REGISTRY._into_magnitude(other)
            except PintTypeError:
                raise
            except TypeError:
                return NotImplemented
            # do the operations first and only change self later (when they've both succeeded)
            magnitude = magnitude_op(self._magnitude, other_magnitude)
            units = units_op(self._units, self.UnitsContainer())
            self._magnitude = magnitude
            self._units = units
            return self

        if isinstance(other, self._REGISTRY.Unit):
            other = 1 * other
        # from now on, we know `other` is a `PlainQuantity`
        other = cast(PlainQuantity, other)

        if not self._ok_for_muldiv(no_offset_units_self):
            raise OffsetUnitCalculusError(self._units, other._units)
        elif no_offset_units_self == len(self._units) == 1:
            self._auto_convert(self.to_root_units, self.ito_root_units)

        no_offset_units_other = len(other._get_non_multiplicative_units())

        if not other._ok_for_muldiv(no_offset_units_other):
            raise OffsetUnitCalculusError(self._units, other._units)
        elif no_offset_units_other == len(other._units) == 1:
            if other._is_numpy_view:
                other = other.to_root_units()
            else:
                other.ito_root_units()

        magnitude = magnitude_op(self._magnitude, other._magnitude)
        units = units_op(self._units, other._units)
        self._magnitude = magnitude
        self._units = units

        return self

    @check_implemented
    @ireduce_dimensions
    def _mul_div(
        self,
        other,
        magnitude_op,
        units_op=None,
        parse_string_as_magnitude: bool = False,
    ):
        """Perform multiplication or division operation and return the result.

        Parameters
        ----------
        other : pint.PlainQuantity or magnitude-like
            object to be multiplied/divided with self
        magnitude_op : function
            operator function to perform on the magnitudes (e.g. :func:`operator.mul`)
        units_op : function or None
            operator function to perform on the units; if None,
            *magnitude_op* is used (Default value = None)
        parse_string_as_magnitude: bool, default = False
            if this flag is set and 'other' is a string, it will be interpreted as a
            magnitude and parsed as such; otherwise, the function will return NotImplemented.

        Returns
        -------

        """
        if units_op is None:
            units_op = magnitude_op

        other = self._coerce_operand(other)

        offset_units_self = self._get_non_multiplicative_units()
        no_offset_units_self = len(offset_units_self)

        if not self._check(other):
            if not self._ok_for_muldiv(no_offset_units_self):
                raise OffsetUnitCalculusError(self._units, getattr(other, "units", ""))
            if len(offset_units_self) == 1:
                if self._units[offset_units_self[0]] != 1 or magnitude_op not in (
                    operator.mul,
                    operator.imul,
                ):
                    raise OffsetUnitCalculusError(
                        self._units, getattr(other, "units", "")
                    )
            try:
                # NOTE: the operand must not already have units at this stage: this is accomplished
                #   by not setting the `units` parameter of `_into_magnitude()`.
                # This way we can reject things like `"3 m" * ureg.m` which otherwise would become Q(3, "m"),
                #   while still accepting `"3" * ureg.m -> Q(3, "m")` correctly.
                # Also note that `parse_string_as_magnitude` is set to `True` by `Unit.__mul__`, but
                #   `Quantity.__mul__` uses the default (`False`) instead.
                other_magnitude = self._REGISTRY._into_magnitude(
                    other, parse_strings=parse_string_as_magnitude
                )
            except PintTypeError:
                raise
            except TypeError:
                return NotImplemented

            magnitude = magnitude_op(self._magnitude, other_magnitude)
            units = units_op(self._units, self.UnitsContainer())

            return self.__class__(magnitude, units)

        if isinstance(other, self._REGISTRY.Unit):
            other = 1 * other
        other = cast(PlainQuantity, other)

        new_self = self

        if not self._ok_for_muldiv(no_offset_units_self):
            raise OffsetUnitCalculusError(self._units, other._units)
        elif no_offset_units_self == len(self._units) == 1:
            new_self = self.to_root_units()

        no_offset_units_other = len(other._get_non_multiplicative_units())

        if not other._ok_for_muldiv(no_offset_units_other):
            raise OffsetUnitCalculusError(self._units, other._units)
        elif no_offset_units_other == len(other._units) == 1:
            other = other.to_root_units()

        magnitude = magnitude_op(new_self._magnitude, other._magnitude)
        units = units_op(new_self._units, other._units)

        return self.__class__(magnitude, units)

    def __imul__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanIMul[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if is_ndarray_or_duck(self._magnitude):
            return self._imul_div(other, operator.imul)

        return self._mul_div(other, operator.mul)

    # Quantity[float | array[float]] * timedelta -> Quantity[float | array[float]]
    @overload
    def __mul__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads (should work in most cases)
    @overload
    def __mul__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanMul[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __mul__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRMul[MagnitudeT_co, U]]
        | opt.CanRMul[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __mul__(self: PlainQuantity, other) -> PlainQuantity:
        return self._mul_div(other, operator.mul)

    if TYPE_CHECKING:
        __rmul__ = __mul__
    else:
        # this way a subclass can override just `__mul__`
        # and `__rmul__` will have the same behavior
        def __rmul__(self, other):
            return self.__mul__(other)

    @overload
    def __matmul__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanMatmul[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __matmul__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRMatmul[MagnitudeT_co, U]]
        | opt.CanRMatmul[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __matmul__(self: PlainQuantity, other) -> PlainQuantity:
        return self._mul_div(other, operator.matmul, operator.mul)

    if TYPE_CHECKING:
        __rmatmul__ = __matmul__
    else:
        # this way a subclass can override just `__matmul__`
        # and `__rmatmul__` will have the same behavior
        def __rmatmul__(self, other):
            return self.__matmul__(other)

    def _truedivide_cast_int(self, a, b):
        """Like `operator.truediv`, but `int/int -> non_int_type` instead of `float`"""
        if isinstance(a, int) and isinstance(b, int):
            t = self._REGISTRY.non_int_type
            a, b = t(a), t(b)
        return operator.truediv(a, b)

    def __itruediv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanITruediv[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if is_ndarray_or_duck(self._magnitude):
            return self._imul_div(other, operator.itruediv)

        return self._mul_div(other, operator.truediv)

    # PlainQuantity[float | array[float]] / timedelta -> PlainQuantity[float | array[float]]
    @overload
    def __truediv__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads
    @overload
    def __truediv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanTruediv[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __truediv__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRTruediv[MagnitudeT_co, U]]
        | opt.CanRTruediv[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __truediv__(self: PlainQuantity, other) -> PlainQuantity:
        return self._mul_div(other, self._truedivide_cast_int, operator.truediv)

    # timedelta / PlainQuantity[float | array[float]] -> PlainQuantity[float | array[float]]
    @overload
    def __rtruediv__[T: int | float | npt.ArrayND[np.floating]](
        self: PlainQuantity[T], other: datetime.timedelta | np.timedelta64
    ) -> PlainQuantity[T]: ...
    # General overloads
    @overload
    def __rtruediv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanRTruediv[T, U]], other: T
    ) -> PlainQuantity[U]: ...
    @overload
    def __rtruediv__[U: Magnitude](
        self,
        other: opt.CanTruediv[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    def __rtruediv__(self: PlainQuantity, other) -> PlainQuantity:
        coerced = self._coerce_operand(other)
        if coerced is not other:
            return coerced / self

        try:
            other_magnitude = self._REGISTRY._into_magnitude(other, units=self._units)
        except PintTypeError:
            raise
        except TypeError:
            return NotImplemented

        no_offset_units_self = len(self._get_non_multiplicative_units())
        if not self._ok_for_muldiv(no_offset_units_self):
            raise OffsetUnitCalculusError(self._units, "")
        elif no_offset_units_self == len(self._units) == 1:
            self = self.to_root_units()

        return self.__class__(
            self._truedivide_cast_int(other_magnitude, self._magnitude),
            1 / self._units,
        )

    __div__ = __truediv__
    __rdiv__ = __rtruediv__
    __idiv__ = __itruediv__

    def __ifloordiv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanIFloordiv[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if self._check(other):
            self._magnitude //= other.to(self._units)._magnitude
        elif self.dimensionless:
            self._magnitude = self.to("")._magnitude // other
        else:
            raise DimensionalityError(self._units, "dimensionless")
        self._units = self.UnitsContainer({})
        return self

    @overload
    def __floordiv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanFloordiv[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __floordiv__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRFloordiv[MagnitudeT_co, U]]
        | opt.CanRTruediv[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __floordiv__(self: PlainQuantity, other) -> PlainQuantity:
        if self._check(other):
            magnitude = self._magnitude // other.to(self._units)._magnitude
        elif self.dimensionless:
            magnitude = self.to("")._magnitude // other
        else:
            raise DimensionalityError(self._units, "dimensionless")
        return self.__class__(magnitude, self.UnitsContainer({}))

    @overload
    def __rfloordiv__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanRFloordiv[T, U]], other: T
    ) -> PlainQuantity[U]: ...
    @overload
    def __rfloordiv__[U: Magnitude](
        self,
        other: opt.CanFloordiv[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __rfloordiv__(self: PlainQuantity, other) -> PlainQuantity:
        if self._check(other):
            magnitude = other._magnitude // self.to(other._units)._magnitude
        elif self.dimensionless:
            magnitude = other // self.to("")._magnitude
        else:
            raise DimensionalityError(self._units, "dimensionless")
        return self.__class__(magnitude, self.UnitsContainer({}))

    @check_implemented
    def __imod__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanIMod[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if not self._check(other):
            other = self.__class__(other, self.UnitsContainer({}))
        self._magnitude %= other.to(self._units)._magnitude
        return self

    @overload
    def __mod__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanMod[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __mod__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRMod[MagnitudeT_co, U]]
        | opt.CanRMod[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __mod__(self: PlainQuantity, other) -> PlainQuantity:
        if not self._check(other):
            other = self.__class__(other, self.UnitsContainer({}))
        magnitude = self._magnitude % other.to(self._units)._magnitude
        return self.__class__(magnitude, self._units)

    @overload
    def __rmod__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanRMod[T, U]], other: T
    ) -> PlainQuantity[U]: ...
    @overload
    def __rmod__[U: Magnitude](
        self,
        other: opt.CanMod[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __rmod__(self: PlainQuantity, other) -> PlainQuantity:
        if self._check(other):
            magnitude = other._magnitude % self.to(other._units)._magnitude
            return self.__class__(magnitude, other._units)
        elif self.dimensionless:
            magnitude = other % self.to("")._magnitude
            return self.__class__(magnitude, self.UnitsContainer({}))
        else:
            raise DimensionalityError(self._units, "dimensionless")

    @overload
    def __divmod__[T: Magnitude, U1: Magnitude, U2: Magnitude](
        self: PlainQuantity[opt.CanDivmod[T, tuple[U1, U2]]],
        other: PlainQuantity[T] | T,
    ) -> tuple[PlainQuantity[U1], PlainQuantity[U2]]: ...
    @overload
    def __divmod__[U1: Magnitude, U2: Magnitude](
        self,
        other: PlainQuantity[opt.CanRDivmod[MagnitudeT_co, tuple[U1, U2]]]
        | opt.CanRDivmod[MagnitudeT_co, tuple[U1, U2]],
    ) -> tuple[PlainQuantity[U1], PlainQuantity[U2]]: ...
    @check_implemented
    def __divmod__(self: PlainQuantity, other) -> tuple[PlainQuantity, PlainQuantity]:
        if not self._check(other):
            other = self.__class__(other, self.UnitsContainer({}))
        q, r = divmod(self._magnitude, other.to(self._units)._magnitude)
        return (
            self.__class__(q, self.UnitsContainer({})),
            self.__class__(r, self._units),
        )

    @overload
    def __rdivmod__[T: Magnitude, U1: Magnitude, U2: Magnitude](
        self: PlainQuantity[opt.CanRDivmod[T, tuple[U1, U2]]], other: T
    ) -> tuple[PlainQuantity[U1], PlainQuantity[U2]]: ...
    @overload
    def __rdivmod__[U1: Magnitude, U2: Magnitude](
        self, other: opt.CanDivmod[MagnitudeT_co, tuple[U1, U2]]
    ) -> tuple[PlainQuantity[U1], PlainQuantity[U2]]: ...
    @check_implemented
    def __rdivmod__(self: PlainQuantity, other) -> tuple[PlainQuantity, PlainQuantity]:
        if self._check(other):
            q, r = divmod(other._magnitude, self.to(other._units)._magnitude)
            unit = other._units
        elif self.dimensionless:
            q, r = divmod(other, self.to("")._magnitude)
            unit = self.UnitsContainer({})
        else:
            raise DimensionalityError(self._units, "dimensionless")
        return (self.__class__(q, self.UnitsContainer({})), self.__class__(r, unit))

    @check_implemented
    def __ipow__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanIPow[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]:
        if not is_ndarray_or_duck(self._magnitude):
            return self.__pow__(other)

        # Normalize the exponent and ensure it is dimensionless
        try:
            other = self._REGISTRY._into_magnitude(other, units=self.UnitsContainer())
        except PintTypeError:
            raise
        except TypeError:
            return NotImplemented
        # Ensure this unit supports multiplication
        if not self._ok_for_muldiv:
            raise OffsetUnitCalculusError(self._units)
        # Handle array exponents
        if is_ndarray_or_duck(other):
            # arrays are refused as exponent, because they would create
            # len(array) quantities of len(set(array)) different units
            # unless the plain is dimensionless. Ensure dimensionless
            # units are reduced to "dimensionless".
            # Note: this will strip Units of degrees or radians from PlainQuantity
            if self.dimensionless:
                self._magnitude = self.m_as("") ** other
                self._units = self.UnitsContainer()
                return self
            elif np.size(other) != 1:
                raise DimensionalityError(
                    self._units,
                    "dimensionless",
                    extra_msg=". PlainQuantity array exponents are only allowed if the "
                    "plain is dimensionless",
                )
            else:
                # we don't want array units!
                unit_exponent = other.item()
        else:
            unit_exponent = other
        # Unit calculation
        if other == 1:
            return self
        elif other == 0:
            new_units = self.UnitsContainer()
        else:
            if not self._is_multiplicative:
                if self._REGISTRY.autoconvert_offset_to_baseunit:
                    self._auto_convert(self.to_base_units, self.ito_base_units)
                else:
                    raise OffsetUnitCalculusError(self._units)

            new_units = self._units**unit_exponent
        # Magnitude calculation
        self._magnitude **= other
        # Result
        self._units = new_units
        return self

    @overload
    def __pow__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanPow2[T, U]], other: PlainQuantity[T] | T
    ) -> PlainQuantity[U]: ...
    @overload
    def __pow__[U: Magnitude](
        self,
        other: PlainQuantity[opt.CanRPow[MagnitudeT_co, U]]
        | opt.CanRPow[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __pow__(self: PlainQuantity, other) -> PlainQuantity:
        """Power operation (`self ** other`).

        Exponents must be dimensionless for the operation to make sense.

        If the base (`self`) is *not* dimensionless, then the exponent must be scalar (or scalar-like),
        otherwise the result would be an array with entry-dependent dimensions, objects that pint cannot represent.
        """
        # Normalize the exponent and ensure it is dimensionless
        try:
            other = self._REGISTRY._into_magnitude(other, units=self.UnitsContainer())
        except PintTypeError:
            raise
        except TypeError:
            return NotImplemented
        # Ensure this unit supports multiplication
        if not self._ok_for_muldiv:
            raise OffsetUnitCalculusError(self._units)
        # Handle array exponents
        if is_ndarray_or_duck(other):
            # Note: this will strip Units of degrees or radians from PlainQuantity
            if self.dimensionless:
                return self.__class__(
                    self._convert_magnitude_not_inplace(self.UnitsContainer()) ** other,
                )
            elif np.size(other) != 1:
                raise DimensionalityError(
                    self._units,
                    "dimensionless",
                    extra_msg=". PlainQuantity array exponents are only allowed if the base is dimensionless",
                )
            else:
                # we don't want array units!
                unit_exponent = other.item()
        else:
            unit_exponent = other
        # Unit calculation
        if other == 1:
            return self
        elif other == 0:
            other = 0
            units = self.UnitsContainer()
        else:
            if not self._is_multiplicative:
                if self._REGISTRY.autoconvert_offset_to_baseunit:
                    self = self.to_root_units()
                else:
                    raise OffsetUnitCalculusError(self._units)
            units = self._units**unit_exponent
        # Magnitude calculation
        magnitude = self._magnitude**other
        # Result
        return self.__class__(magnitude, units)

    @overload
    def __rpow__[T: Magnitude, U: Magnitude](
        self: PlainQuantity[opt.CanRPow[T, U]], other: T
    ) -> PlainQuantity[U]: ...
    @overload
    def __rpow__[U: Magnitude](
        self,
        other: opt.CanPow[MagnitudeT_co, U],
    ) -> PlainQuantity[U]: ...
    @check_implemented
    def __rpow__(self: PlainQuantity, other) -> PlainQuantity:
        try:
            other = self._REGISTRY._into_magnitude(other)
        except PintTypeError:
            raise
        except TypeError:
            return NotImplemented
        if not self.dimensionless:
            raise DimensionalityError(self._units, "dimensionless")
        return other ** self.to_root_units()._magnitude

    def __abs__[T: Magnitude](self: PlainQuantity[opt.CanAbs[T]]) -> PlainQuantity[T]:
        cls: type[PlainQuantity[T]] = self.__class__  # type: ignore
        return cls(abs(self._magnitude), self._units)

    @overload
    def __round__[T: Magnitude](
        self: PlainQuantity[opt.CanRound1[T]], ndigits: None = None
    ) -> PlainQuantity[T]: ...
    @overload
    def __round__[T: Magnitude](
        self: PlainQuantity[opt.CanRound2[int, T]], ndigits: int
    ) -> PlainQuantity[T]: ...
    def __round__[T: Magnitude, int](
        self: PlainQuantity[opt.CanRound1[T]] | PlainQuantity[opt.CanRound2[int, T]],
        ndigits: int | None = None,
    ) -> PlainQuantity[T]:
        cls: type[PlainQuantity[T]] = self.__class__  # type: ignore
        mag: opt.CanRound[int, T, T] = self._magnitude  # type: ignore
        return cls(do_round(mag, ndigits), self._units)

    def __pos__(self) -> Self:
        mag: MagnitudeT_co = do_pos(self._magnitude)  # type: ignore
        return self.__class__(mag, self._units)

    def __neg__(self) -> Self:
        mag: MagnitudeT_co = do_neg(self._magnitude)  # type: ignore
        return self.__class__(mag, self._units)

    @check_implemented
    def __eq__(self, other):
        def bool_result(value):
            nonlocal other

            if not is_ndarray_or_duck(self._magnitude):
                return value

            if isinstance(other, PlainQuantity):
                other = other._magnitude

            template, _ = np.broadcast_arrays(self._magnitude, other)
            return np.full_like(template, fill_value=value, dtype=np.bool_)

        # We compare to the plain class of PlainQuantity because
        # each PlainQuantity class is unique.
        if not isinstance(other, PlainQuantity):
            if other is None:
                # A loop in pandas-dev/pandas/core/common.py(86)consensus_name_attr() can result in OTHER being None
                return bool_result(False)
            if zero_or_nan(other, True):
                # Handle the special case in which we compare to zero or NaN
                # (or an array of zeros or NaNs)
                if self._is_multiplicative:
                    # compare magnitude
                    return eq(self._magnitude, other, False)
                else:
                    # compare the magnitude after converting the
                    # non-multiplicative quantity to plain units
                    if self._REGISTRY.autoconvert_offset_to_baseunit:
                        return eq(self.to_base_units()._magnitude, other, False)
                    else:
                        raise OffsetUnitCalculusError(self._units)

            if self.dimensionless:
                return eq(
                    self._convert_magnitude_not_inplace(self.UnitsContainer()),
                    other,
                    False,
                )

            return bool_result(False)

        # TODO: this might be expensive. Do we even need it?
        # Zero is only zero in every unit of a dimension when the units are
        # multiplicative: 0 degC and 0 degF are different temperatures.
        if (
            self._is_multiplicative
            and other._is_multiplicative
            and eq(self._magnitude, 0, True)
            and eq(other._magnitude, 0, True)
        ):
            return bool_result(self.dimensionality == other.dimensionality)

        if self._units == other._units:
            return eq(self._magnitude, other._magnitude, False)

        try:
            return eq(
                self._convert_magnitude_not_inplace(other._units),
                other._magnitude,
                False,
            )
        except DimensionalityError:
            return bool_result(False)

    @check_implemented
    def __ne__(self, other):
        out = self.__eq__(other)
        if is_ndarray_or_duck(out):
            return np.logical_not(out)
        return not out

    @check_implemented
    def compare(self, other, op):
        if not isinstance(other, PlainQuantity):
            if self.dimensionless:
                return op(
                    self._convert_magnitude_not_inplace(self.UnitsContainer()), other
                )
            elif zero_or_nan(other, True):
                # Handle the special case in which we compare to zero or NaN
                # (or an array of zeros or NaNs)
                if self._is_multiplicative:
                    # compare magnitude
                    return op(self._magnitude, other)
                else:
                    # compare the magnitude after converting the
                    # non-multiplicative quantity to plain units
                    if self._REGISTRY.autoconvert_offset_to_baseunit:
                        return op(self.to_base_units()._magnitude, other)
                    else:
                        raise OffsetUnitCalculusError(self._units)
            else:
                raise ValueError(f"Cannot compare PlainQuantity and {type(other)}")

        # Registry equality check based on util.SharedRegistryObject
        if self._REGISTRY is not other._REGISTRY:
            mess = "Cannot operate with {} and {} of different registries."
            raise ValueError(
                mess.format(self.__class__.__name__, other.__class__.__name__)
            )

        if self._units == other._units:
            return op(self._magnitude, other._magnitude)
        if self.dimensionality != other.dimensionality:
            raise DimensionalityError(
                self._units, other._units, self.dimensionality, other.dimensionality
            )
        return op(self.to_root_units().magnitude, other.to_root_units().magnitude)

    __lt__ = lambda self, other: self.compare(other, op=operator.lt)
    __le__ = lambda self, other: self.compare(other, op=operator.le)
    __ge__ = lambda self, other: self.compare(other, op=operator.ge)
    __gt__ = lambda self, other: self.compare(other, op=operator.gt)

    def __bool__[B: bool](self: PlainQuantity[opt.CanBool[B]]) -> B:
        # Only cast when non-ambiguous (when multiplicative unit)
        if self._is_multiplicative:
            return bool(self._magnitude)  # type: ignore
        else:
            raise ValueError(
                "Boolean value of PlainQuantity with offset unit is ambiguous."
            )

    __nonzero__ = __bool__

    @overload
    def tolist[T: opt.numpy.Array0D | np.number](
        self: PlainQuantity[T],
    ) -> PlainQuantity[T]: ...
    @overload
    def tolist[X: np.number](
        self: PlainQuantity[opt.numpy.Array1D[X]],
    ) -> list[PlainQuantity[X]]: ...
    @overload
    def tolist[X: np.number](
        self: PlainQuantity[opt.numpy.Array2D[X]],
    ) -> list[list[PlainQuantity[X]]]: ...
    @overload
    def tolist[X: np.number](
        self: PlainQuantity[opt.numpy.Array3D[X]],
    ) -> list[list[list[PlainQuantity[X]]]]: ...
    @overload
    def tolist[X: np.number](
        self: PlainQuantity[
            opt.numpy.Array[tuple[int, int, int, int, *tuple[int, ...]], X]
        ],
    ) -> list[list[list[list[Any]]]]: ...
    def tolist[T: opt.numpy.Array | np.number](
        self: PlainQuantity[T],
    ) -> PlainQuantity[T] | list[Any]:
        units = self._units

        try:
            values = self._magnitude.tolist()
        except AttributeError:
            raise AttributeError(
                f"Magnitude '{type(self._magnitude).__name__}' does not support tolist."
            )
        else:
            if not isinstance(values, list):
                return self.__class__(values, units)

            return [
                self.__class__(value, units).tolist()
                if isinstance(value, list)
                else self.__class__(value, units)
                for value in values
            ]

    def _get_unit_definition(self, unit: str) -> UnitDefinition:
        try:
            return self._REGISTRY._units[unit]
        except KeyError:
            # pint#1062: The __init__ method of this object added the unit to
            # UnitRegistry._units (e.g. units with prefix are added on the fly the
            # first time they're used) but the key was later removed, e.g. because
            # a Context with unit redefinitions was deactivated.
            self._REGISTRY.parse_units(unit)
            return self._REGISTRY._units[unit]

    # methods/properties that help for math operations with offset units
    @property
    def _is_multiplicative(self) -> bool:
        """Check if the PlainQuantity object has only multiplicative units."""
        return True

    def _get_non_multiplicative_units(self) -> list[str]:
        """Return a list of the of non-multiplicative units of the PlainQuantity object."""
        return []

    @property
    def _is_logarithmic(self) -> bool:
        """Check if the PlainQuantity object has logarithmic units."""
        return False

    def _get_delta_units(self) -> list[str]:
        """Return list of delta units ot the PlainQuantity object."""
        return [u for u in self._units if u.startswith("delta_")]

    def _has_compatible_delta(self, unit: str) -> bool:
        """ "Check if PlainQuantity object has a delta_unit that is compatible with unit"""
        return False

    def _ok_for_muldiv(self, no_offset_units=None) -> bool:
        return True

    def to_timedelta(self: PlainQuantity[int | float]) -> datetime.timedelta:
        return datetime.timedelta(microseconds=self.to("microseconds").magnitude)

    # We put this last to avoid overriding UnitsContainer
    # and I do not want to rename it.
    # TODO: Maybe in the future we need to change it to a more meaningful
    # non-colliding name.

    @property
    def UnitsContainer(self) -> Callable[..., UnitsContainerT]:
        return self._REGISTRY.UnitsContainer
