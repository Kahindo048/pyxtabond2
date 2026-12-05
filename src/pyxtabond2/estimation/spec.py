"""The xtabond2 model specification, normalised and validated once.

:class:`Xtabond2Spec` is what the estimation reads; the ``PyXtabond2`` façade builds it from its
0.0.4 arguments. Validation messages are those of 0.0.4, in the same order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .._errors import SpecificationError
from ..instruments.styles import GMMStyle, IVStyle, normalize_gmm_styles, normalize_iv_styles

__all__ = ["Xtabond2Spec"]


@dataclass(frozen=True)
class Xtabond2Spec:
    """Options of one xtabond2 model.

    ``gmm`` and ``iv`` are the normalised instrument groups (the ``gmm_vars`` / ``iv_vars``
    shortcuts already turned into one group each); ``lag_limits_diff`` and ``collapse`` are
    kept for display only.
    """

    id_col: str
    time_col: str
    dep_var: str
    x_vars: tuple[str, ...]
    gmm: tuple[GMMStyle, ...]
    iv: tuple[IVStyle, ...]
    model_type: str = "difference"
    twostep: bool = False
    robust: bool = False
    lag_limits_diff: tuple = (2, None)
    collapse: bool = False
    orthogonal: bool = False
    small: bool = False
    h: int = 3
    artests: int = 2
    arlevels: bool = False
    cluster: str | None = None

    @classmethod
    def build(  # noqa: PLR0913
        cls,
        *,
        id_col: str,
        time_col: str,
        dep_var: str,
        x_vars: Sequence[str],
        gmm_vars: Sequence[str] | None = None,
        iv_vars: Sequence[str] | None = None,
        model_type: str = "difference",
        twostep: bool = False,
        robust: bool = False,
        lag_limits_diff: tuple = (2, None),
        collapse: bool = False,
        gmm: Sequence[GMMStyle] | None = None,
        iv: Sequence[IVStyle] | None = None,
        orthogonal: bool = False,
        small: bool = False,
        h: int = 3,
        artests: int = 2,
        arlevels: bool = False,
        cluster: str | None = None,
    ) -> Xtabond2Spec:
        """Validate the ``PyXtabond2`` arguments and normalise the instrument groups."""
        validate_options(model_type=model_type, h=h, artests=artests, arlevels=arlevels)
        return cls(
            id_col=id_col,
            time_col=time_col,
            dep_var=dep_var,
            x_vars=tuple(x_vars),
            gmm=tuple(normalize_gmm_styles(gmm_vars, lag_limits_diff, collapse, gmm)),
            iv=tuple(normalize_iv_styles(iv_vars, iv)),
            model_type=model_type,
            twostep=twostep,
            robust=robust,
            lag_limits_diff=lag_limits_diff,
            collapse=collapse,
            orthogonal=orthogonal,
            small=small,
            h=h,
            artests=artests,
            arlevels=arlevels,
            cluster=cluster,
        )

    @property
    def system(self) -> bool:
        """System GMM (levels equation included)."""
        return self.model_type == "system"

    @property
    def gmm_vars(self) -> list[str]:
        """GMM-style variables, all groups flattened."""
        return [v for grp in self.gmm for v in grp.variables]

    @property
    def iv_vars(self) -> list[str]:
        """IV-style variables, all groups flattened."""
        return [v for grp in self.iv for v in grp.variables]


def validate_options(*, model_type: str, h: int, artests: int, arlevels: bool) -> None:
    """Check the model options, raising :class:`SpecificationError` with the 0.0.4 messages."""
    if model_type not in ["difference", "system"]:
        raise SpecificationError("model_type must be 'difference' or 'system'")
    if h not in (1, 2, 3):
        raise SpecificationError("h must be 1, 2, or 3 (Stata's h() option; default 3).")
    if artests < 1:
        raise SpecificationError("artests must be >= 1 (Stata's artests() option; default 2).")
    if arlevels and model_type != "system":
        raise SpecificationError(
            "arlevels is only valid for model_type='system' (invalid for Difference GMM)."
        )
