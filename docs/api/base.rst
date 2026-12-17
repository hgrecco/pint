
Base API
========

.. currentmodule:: pint


These are the classes, exceptions and functions that you will most likely use.


Most important classes
----------------------

.. autoclass:: UnitRegistry
    :members:
    :exclude-members: Quantity, Unit, Measurement, Group, Context, System

.. autoclass:: Quantity
    :members:
    :inherited-members:
    :exclude-members: steps_to

.. autoclass:: Unit
    :members:
    :inherited-members:

.. autoclass:: Measurement
    :members:
    :inherited-members:
    :exclude-members: steps_to

Conversion paths
----------------

.. automethod:: Quantity.steps_to(other=None, *contexts, through=(), **ctx_kwargs)

.. autoclass:: ConversionPath(source_units, target_units, steps)

    ``source_units`` and ``target_units`` are the units at the start and end of
    the conversion. ``steps`` is an ordered tuple of scale, reference, and
    context steps.

.. autoclass:: pint.conversion.ScaleStep(source_units, target_units, factor, definitions)

    ``factor`` is the multiplier Pint applied to the magnitude. ``definitions``
    contains the :class:`~pint.conversion.DefinitionTerm` entries for the unit ratio.

.. autoclass:: pint.conversion.DefinitionTerm(unit, reference_units, scale, exponent)

    ``scale`` expresses the unit in terms of its ``reference_units``. A
    negative ``exponent`` places the term in the denominator of the ratio.

.. autoclass:: pint.conversion.ReferenceStep(source_units, target_units, direction, converter)

    ``direction`` is either ``to_reference`` or ``from_reference``. ``converter``
    is the Pint converter used for that operation.

.. autoclass:: pint.conversion.ContextStep(source_units, target_units, source_dimensionality, target_dimensionality, context_name)

    ``context_name`` is the name of the selected context, or ``None`` for an
    unnamed context. The dimensionalities describe the selected transformation.

Exceptions and warnings
-----------------------

.. autoexception:: PintError
    :members:

.. autoexception:: DefinitionSyntaxError
    :members:

.. autoexception:: LogarithmicUnitCalculusError
    :members:

.. autoexception:: DimensionalityError
    :members:

.. autoexception:: OffsetUnitCalculusError
    :members:

.. autoexception:: RedefinitionError
    :members:

.. autoexception:: UndefinedUnitError
    :members:

.. autoexception:: UnitStrippedWarning
    :members:


Sharing registry among packages
-------------------------------

.. autofunction:: get_application_registry
.. autofunction:: set_application_registry

Other functions
---------------

.. autofunction:: formatter
.. autofunction:: register_unit_format
.. autofunction:: pi_theorem
.. autoclass:: Context
