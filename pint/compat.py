"""
pint.compat
~~~~~~~~~~~

Compatibility layer.

:copyright: 2013 by Pint Authors, see AUTHORS for more details.
:license: BSD, see LICENSE for more details.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Iterable
from decimal import Decimal
from fractions import Fraction
from importlib import import_module
from importlib.util import find_spec
from numbers import Number
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    # Remove once all dependent packages change their imports.
    NoReturn,
    TypeAlias,  # noqa
    TypeGuard,
    TypeIs,  # noqa
    Unpack,  # noqa
    overload,
)
from warnings import deprecated  # noqa

from ._array_api_typing import Array, ArrayAPIModule


def coerce_scalar(value, scalar):
    """Coerce a scalar (a conversion scale or offset) to be arithmetically
    compatible with value (magnitude).

    Decimal refuses arithmetic with float (both directions raise TypeError);
    Fraction loses its type when combined with float. Promote the scalar to
    match a Decimal/Fraction magnitude, and demote a Decimal scalar to float
    when value is a plain float (the only case where float OP Decimal fails).
    int OP Decimal works fine and is left unchanged.
    """
    if isinstance(value, Decimal):
        if not isinstance(scalar, Decimal):
            return Decimal(str(scalar))
    elif isinstance(value, Fraction):
        if not isinstance(scalar, Fraction):
            return Fraction(str(scalar))
    elif isinstance(value, float) and isinstance(scalar, Decimal):
        return float(scalar)
    return scalar


def missing_dependency(
    package: str, display_name: str | None = None
) -> Callable[..., NoReturn]:
    """Return a helper function that raises an exception when used.

    It provides a way delay a missing dependency exception until it is used.
    """
    display_name = display_name or package

    def _inner(*args: Any, **kwargs: Any) -> NoReturn:
        raise Exception(
            "This feature requires %s. Please install it by running:\n"
            "pip install %s" % (display_name, package)
        )

    return _inner


def _missing_module(package: str, display_name: str | None = None) -> types.ModuleType:
    """Return a placeholder module that raises when any of its attributes is used.

    Unlike ``missing_dependency``, this works for code that uses the dependency
    as a module, e.g. ``scipy.optimize.milp(...)``.
    """
    raise_missing = missing_dependency(package, display_name)

    class _MissingModule(types.ModuleType):
        def __getattr__(self, name: str) -> NoReturn:
            if name.startswith("__"):
                raise AttributeError(name)
            raise_missing()

    return _MissingModule(package)


def fully_qualified_name(t: type) -> str:
    """Return the fully qualified name of a type."""
    module = t.__module__
    name = t.__qualname__

    if module is None or module == "builtins":
        return name

    return f"{module}.{name}"


def is_upcast_type(cls: type) -> bool:
    """Check if the type object is an upcast type."""
    # easy case: the class has already been cached
    if cls in upcast_type_map.values():
        return True

    # easy case: the class is not intended to be an upcast type
    fqn = fully_qualified_name(cls)
    if fqn not in upcast_type_map:
        return False

    # before caching this class, we want to make sure it's actually
    #   the exact type it claims to be
    module_name, class_name = fqn.rsplit(".", 1)
    try:
        real_cls = getattr(import_module(module_name), class_name)
    except ModuleNotFoundError:
        # this might happen if the user does not have the module installed,
        #   in which case the class has to be different from what its
        #   __qualname__ says
        return False
    else:
        # cache the actual class anyway
        upcast_type_map[fqn] = real_cls
        return cls is real_cls or cls == real_cls


#######
# Array support
#######

try:
    import array_api_compat as xpc

    has_array_api = xpc.is_array_api_obj  # pyright: ignore[reportAssignmentType]
    array_api_namespace = xpc.array_namespace  # pyright: ignore[reportAssignmentType]
    array_api_size = xpc.size

    # Bonus: cheap isinstance functions for array libraries
    is_dask_array = xpc.is_dask_array

except ModuleNotFoundError:
    xpc = None

    def has_array_api(x: object, /) -> TypeGuard[Array]:
        """Check if an object supports the Array API."""
        return hasattr(x, "__array_namespace__")

    def array_api_namespace(x: Array, /) -> ArrayAPIModule:
        return x.__array_namespace__()  # pyright: ignore[reportReturnType]

    def array_api_size(x: Array, /) -> int | None:
        return x.size

    def is_dask_array(x: object, /) -> TypeIs["dask_array.Array"]:  # pyright: ignore[reportPrivateImportUsage]
        return HAS_DASK and isinstance(x, dask_array.Array)  # pyright: ignore[reportPrivateImportUsage]


def is_duck_array(obj: object, /) -> TypeGuard[Array]:
    """Check if an object represents a (non-Quantity) duck array."""
    return (
        not hasattr(obj, "_magnitude")
        and not hasattr(obj, "_units")
        and hasattr(obj, "__array_function__")
        and hasattr(obj, "ndim")
        and hasattr(obj, "dtype")
    )


def is_ndarray_or_duck(obj: object, /) -> TypeGuard[Array]:
    """Check if an object represents either a NumPy array (np.ndarray) or a (non-Quantity) duck array."""
    return (HAS_NUMPY and isinstance(obj, ndarray)) or is_duck_array(obj)


def is_array_api_or_duck(obj: object, /) -> TypeGuard[Array]:
    """Check if an object represents either an Array API array or a (non-Quantity) duck array."""
    return has_array_api(obj) or is_duck_array(obj)


def array_namespace_or_np(obj: Array, /) -> ArrayAPIModule:
    """Find the array namespace for the given array (via the Array API) or duck array (default: `numpy`)."""
    if has_array_api(obj):
        return array_api_namespace(obj)
    return numpy  # pyright: ignore[reportReturnType]


def array_size(array: Array, /) -> int | None:
    """Return the size (i.e. number of elements) of the given array (via the Array API) or duck array."""
    if has_array_api(array):
        return array_api_size(array)
    else:  # this can happen if `array` is a duck-array
        return array.size


@overload
def eq(lhs: Any, rhs: Any, /, check_all: Literal[True]) -> bool: ...
@overload
def eq(lhs: Any, rhs: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]": ...
def eq(lhs: Any, rhs: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]":
    """Comparison of scalars and arrays.

    Parameters
    ----------
    lhs
        left-hand side
    rhs
        right-hand side
    check_all
        if True, reduce sequence to single bool;
        return True if all the elements are equal.

    Returns
    -------
    bool or array_like of bool
    """
    out = lhs == rhs
    if check_all:
        if has_array_api(out):
            return bool(array_api_namespace(out).all(out))
        elif is_duck_array(out):
            return bool(out.all())
    return out


@overload
def isnan(obj: Any, /, check_all: Literal[True]) -> bool: ...
@overload
def isnan(obj: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]": ...
def isnan(obj: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]":
    """Test for NaN or NaT.

    Parameters
    ----------
    obj
        scalar or vector
    check_all
        if True, reduce sequence to single bool;
        return True if any of the elements are NaN.

    Returns
    -------
    bool or array_like of bool.
        Always return False for non-numeric types.
    """
    # arrays
    if is_array_api_or_duck(obj):
        xp = array_namespace_or_np(obj)
        if xp.isdtype(obj.dtype, "numeric"):
            out = xp.isnan(obj)
        elif getattr(obj.dtype, "kind", "?") in "Mm":  # numpy datetime or timedelta
            out = xp.isnat(obj)  # pyright: ignore[reportAttributeAccessIssue]
        else:
            if HAS_UNCERTAINTIES:
                try:
                    out = unp.isnan(obj)
                except TypeError:
                    # Not a numeric, datetime or UFloat type
                    out = xp.full(obj.shape, False)
            else:
                # Not a numeric or datetime type
                out = xp.full(obj.shape, False)
        return bool(xp.any(out)) if check_all else out
    if isinstance(obj, np_datetime64):
        return np.isnat(obj)
    elif HAS_UNCERTAINTIES and isinstance(obj, UFloat):
        return unp.isnan(obj)
    try:
        return math.isnan(obj)
    except TypeError:
        return False


@overload
def zero_or_nan(obj: Any, /, check_all: Literal[True]) -> bool: ...
@overload
def zero_or_nan(obj: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]": ...
def zero_or_nan(obj: Any, /, check_all: bool) -> "bool | np.bool | Iterable[bool]":
    """Test if obj is zero, NaN, or NaT.

    Parameters
    ----------
    obj
        scalar or vector
    check_all
        if True, reduce sequence to single bool;
        return True if all the elements are zero, NaN, or NaT.

    Returns
    -------
    bool or array_like of bool.
        Always return False for non-numeric types.
    """
    out = (obj == 0) | isnan(obj, False)
    if check_all:
        if has_array_api(out):
            return bool(array_api_namespace(out).all(out))
        elif is_duck_array(out):
            return bool(out.all())
    return out


# TODO: remove this warning after v0.10
class BehaviorChangeWarning(UserWarning):
    pass


##############
# try imports
##############

try:
    import babel  # noqa: F401
    from babel import units as babel_units

    HAS_BABEL = hasattr(babel_units, "format_unit")
except ImportError:
    HAS_BABEL = False

try:
    import uncertainties  # noqa: F401

    HAS_UNCERTAINTIES = True
except ImportError:
    HAS_UNCERTAINTIES = False

try:
    import numpy  # noqa: F401

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import scipy  # noqa: F401

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

HAS_DASK = find_spec("dask") is not None


##############################
# Imports are handled here
# in order to be able to have
# them as constants
# in mypy configuration.
##############################

if HAS_BABEL:
    from babel import Locale
    from babel import units as babel_units

    babel_parse = Locale.parse
else:
    babel_parse = missing_dependency("Babel")  # noqa: F811 # type:ignore
    babel_units = babel_parse
    Locale = missing_dependency

if HAS_UNCERTAINTIES:
    from uncertainties import UFloat, ufloat

    unp = None
else:
    UFloat = ufloat = unp = None


if HAS_NUMPY:
    import numpy as np
    from numpy import datetime64 as np_datetime64
    from numpy import (
        exp,  # noqa: F401
        log,  # noqa: F401
        ndarray,
    )
    from numpy import timedelta64 as np_timedelta64

    NUMPY_VER = np.__version__
    if HAS_UNCERTAINTIES:
        from uncertainties import unumpy as unp

        NUMERIC_TYPES = (Number, Decimal, ndarray, np.number, UFloat)
    else:
        NUMERIC_TYPES = (Number, Decimal, ndarray, np.number)

    NP_NO_VALUE = np._NoValue

else:
    np = None

    class ndarray:
        pass

    class np_datetime64:
        pass

    class np_timedelta64:
        pass

    from math import (
        exp,  # noqa: F401
        log,  # noqa: F401
    )

    NUMPY_VER = "0"
    NUMERIC_TYPES = (Number, Decimal)
    NP_NO_VALUE = None


if HAS_SCIPY:
    import scipy
else:
    scipy = _missing_module("scipy")


# Define location of pint.Quantity in NEP-13 type cast hierarchy by defining upcast
# types using guarded imports

if HAS_DASK:
    from dask.base import compute, persist, visualize

    if TYPE_CHECKING:
        import dask.array as dask_array
    else:

        class _LazyDaskArray:
            def __getattr__(self, attr):
                return getattr(import_module("dask.array"), attr)

        dask_array = _LazyDaskArray()
else:
    compute, persist, visualize = None, None, None
    dask_array = None


#: Map type name to the actual type (for upcast types)
#
# NOTE: this dictionary is meant to be public API and it can
#   be extended by users to include other classes.
upcast_type_map: dict[str, type | None] = {
    k: None
    for k in (
        "pint_pandas.pint_array.PintArray",
        "xarray.core.dataarray.DataArray",
        "xarray.core.dataset.Dataset",
        "xarray.core.variable.Variable",
        "pandas.core.series.Series",
        "pandas.core.frame.DataFrame",
        "pandas.Series",
        "pandas.DataFrame",
        "xarray.core.dataarray.DataArray",
    )
}
