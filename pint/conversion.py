"""Structured steps of a quantity conversion and their text rendering."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Literal, Self

from ._typing import Scalar
from .converters import Converter
from .util import UnitsContainer

__all__ = [
    "ContextStep",
    "ConversionPath",
    "ConversionStep",
    "DefinitionTerm",
    "ReferenceStep",
    "ScaleStep",
]


@dataclass(frozen=True, slots=True)
class DefinitionTerm:
    """One derived unit's definition and its exponent in the unit ratio."""

    unit: str
    reference_units: UnitsContainer
    scale: Scalar
    exponent: Scalar


@dataclass(frozen=True, slots=True)
class ScaleStep:
    """Multiplication by the applied factor, with the current unit definitions."""

    source_units: UnitsContainer
    target_units: UnitsContainer
    factor: Scalar
    definitions: tuple[DefinitionTerm, ...]


@dataclass(frozen=True, slots=True)
class ReferenceStep:
    """An offset, logarithmic, or other nonmultiplicative converter call."""

    source_units: UnitsContainer
    target_units: UnitsContainer
    direction: Literal["to_reference", "from_reference"]
    converter: Converter


@dataclass(frozen=True, slots=True)
class ContextStep:
    """A selected context transformation and the units it received and returned."""

    source_units: UnitsContainer
    target_units: UnitsContainer
    source_dimensionality: UnitsContainer
    target_dimensionality: UnitsContainer
    context_name: str | None


type ConversionStep = ScaleStep | ReferenceStep | ContextStep


@dataclass(frozen=True, slots=True)
class ConversionPath:
    """The ordered operations of a successful conversion."""

    source_units: UnitsContainer
    target_units: UnitsContainer
    steps: tuple[ConversionStep, ...]

    def __str__(self) -> str:
        if not self.steps:
            return f"{self.source_units} → {self.target_units} (same units)"

        lines = []
        for step in self.steps:
            route = f"{step.source_units} → {step.target_units}"
            if isinstance(step, ScaleStep):
                lines.append(f"{route} × {step.factor}")
                if step.definitions:
                    lines.append("  Current unit definitions")
                    for term in step.definitions:
                        lines.append(
                            f"    {term.unit} = {term.scale} × {term.reference_units} "
                            f"(exponent {term.exponent})"
                        )
            elif isinstance(step, ReferenceStep):
                direction = step.direction.replace("_", " ")
                lines.append(f"{route} ({direction} using {step.converter!r})")
            else:
                name = step.context_name or "unnamed"
                dimensions = (
                    f"{step.source_dimensionality} → {step.target_dimensionality}"
                )
                lines.append(f"{route} (context {name}, {dimensions})")
        return "\n".join(lines)


@dataclass(slots=True, eq=False)
class _ConversionCapture:
    """Scope the steps for one conversion and restore the enclosing capture."""

    steps: list[ConversionStep] = field(default_factory=list)
    started: bool = False
    _token: Token[_ConversionCapture | None] = field(init=False, repr=False)

    def __enter__(self) -> Self:
        self._token = _conversion_capture.set(self)
        return self

    def __exit__(self, *_exc: object) -> None:
        _conversion_capture.reset(self._token)


_conversion_capture: ContextVar[_ConversionCapture | None] = ContextVar(
    "pint_conversion_capture", default=None
)


@contextmanager
def _without_conversion_capture() -> Iterator[None]:
    """Give nested operations their own scope when a conversion is being recorded."""
    token = _conversion_capture.set(None)
    try:
        yield
    finally:
        _conversion_capture.reset(token)
