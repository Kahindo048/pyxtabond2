"""Exceptions and warnings of pyxtabond2.

Every error subclasses :class:`ValueError`, the type 0.0.4 raised, so existing
``except ValueError`` clauses keep catching them; the messages are those of 0.0.4.
"""

from __future__ import annotations

import os
import sys
import warnings

__all__ = [
    "DataError",
    "IdentificationError",
    "MissingColumnError",
    "PyXtabond2Error",
    "PyXtabond2Warning",
    "SpecificationError",
    "TimeVariableError",
    "warn_user",
]

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


class PyXtabond2Error(ValueError):
    """Base class of the errors raised by pyxtabond2."""


class SpecificationError(PyXtabond2Error):
    """Invalid or inconsistent model options (``model_type``, ``h``, ``artests``...)."""


class DataError(PyXtabond2Error):
    """Data that cannot be used as given (missing column, empty panel...)."""


class MissingColumnError(DataError, KeyError):
    """A panel or time variable absent from the data frame (a ``KeyError`` in 0.0.4)."""

    def __str__(self) -> str:
        # KeyError would show the repr of the message, quotes included.
        return str(self.args[0]) if self.args else ""


class TimeVariableError(DataError, TypeError):
    """A time variable that is not numeric (0.0.4 failed with a ``TypeError`` or ``ValueError``)."""


class IdentificationError(PyXtabond2Error):
    """Fewer valid instruments than regressors."""


class PyXtabond2Warning(UserWarning):
    """Warnings issued by pyxtabond2."""


def warn_user(message: str) -> None:
    """Issue a :class:`PyXtabond2Warning` attributed to the first caller outside pyxtabond2."""
    frame = sys._getframe(1)
    level = 2
    while frame.f_back is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PACKAGE_DIR
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(message, PyXtabond2Warning, stacklevel=level)
