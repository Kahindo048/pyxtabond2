"""Exceptions and warnings of pyxtabond2.

Every error subclasses :class:`ValueError`, the type 0.0.4 raised, so existing
``except ValueError`` clauses keep catching them; the messages are those of 0.0.4.
"""

from __future__ import annotations

__all__ = [
    "DataError",
    "IdentificationError",
    "PyXtabond2Error",
    "PyXtabond2Warning",
    "SpecificationError",
]


class PyXtabond2Error(ValueError):
    """Base class of the errors raised by pyxtabond2."""


class SpecificationError(PyXtabond2Error):
    """Invalid or inconsistent model options (``model_type``, ``h``, ``artests``...)."""


class DataError(PyXtabond2Error):
    """Data that cannot be used as given (missing column, empty panel...)."""


class IdentificationError(PyXtabond2Error):
    """Fewer valid instruments than regressors."""


class PyXtabond2Warning(UserWarning):
    """Warnings issued by pyxtabond2."""
