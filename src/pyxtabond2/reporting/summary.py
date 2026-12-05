"""Plain-text tables of ``summary()``, laid out as ``statsmodels``' ``Summary`` did in 0.0.4.

0.0.4 printed its header and coefficient tables through ``statsmodels.iolib.summary.Summary``
(``add_table_2cols``, ``add_table_params``). The rules of ``SimpleTable.as_text`` that those two
calls exercise are reproduced here, character for character (checked against ``statsmodels``
0.15 on random tables in ``tests/unit/test_summary_text.py``), so that ``statsmodels`` is no longer
needed (plan point E.4.1, decision D6).
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["forg", "header_table", "params_table", "summary_text"]


def forg(x: float, prec: int = 3) -> str:
    """Format x with 3 (width 9) or 4 (width 10) decimals, ``g`` format outside [1e-4, 1e4)."""
    x = float(x)
    if prec == 3:
        if abs(x) >= 1e4 or abs(x) < 1e-4:
            return f"{x:9.3g}"
        return f"{x:9.3f}"
    if prec == 4:
        if abs(x) >= 1e4 or abs(x) < 1e-4:
            return f"{x:10.4g}"
        return f"{x:10.4f}"
    raise ValueError(f"`prec` argument must be either 3 or 4, not {prec}")


def _rows_text(rows: list[list[tuple[str, str]]], min_width: int) -> list[str]:
    """Join cells ``(content, align)`` into lines, each column as wide as its widest cell."""
    n_cols = max(len(r) for r in rows)
    widths = [min_width] * n_cols
    for r in rows:
        for j, (content, _) in enumerate(r):
            widths[j] = max(widths[j], len(content))
    lines = []
    for r in rows:
        cells = []
        for (content, align), w in zip(r, widths, strict=False):
            if align == "l":
                cells.append(content.ljust(w))
            elif align == "r":
                cells.append(content.rjust(w))
            else:
                cells.append(content.center(w))
        lines.append(" ".join(cells))
    return lines


def header_table(
    title: str,
    left: Sequence[tuple[str, str]],
    right: Sequence[tuple[str, str]],
) -> list[str]:
    """Two label/value columns side by side under a centred title (``add_table_2cols``).

    Returns the lines without the closing rule, as ``Summary.as_text`` drops it when another
    table follows.
    """
    left, right = list(left), list(right)
    if right:
        if len(right) < len(left):
            right += [(" ", " ")] * (len(left) - len(right))
        elif len(right) > len(left):
            left += [(" ", " ")] * (len(right) - len(left))
    rows = []
    for i, (lab, val) in enumerate(left):
        row = [(lab, "l"), (f"{val:>18}", "r")]
        if right:
            r_lab, r_val = right[i]
            row += [(f"{'  ' + r_lab:<21}", "l"), (f"{r_val:>18}", "r")]
        rows.append(row)
    lines = _rows_text(rows, 18)
    rowlen = len(lines[-1])
    return [title.center(rowlen), "=" * rowlen, *lines]


def params_table(
    names: Sequence[str],
    params: Sequence[float],
    bse: Sequence[float],
    tvalues: Sequence[float],
    pvalues: Sequence[float],
    ci_lower: Sequence[float],
    ci_upper: Sequence[float],
    *,
    use_t: bool,
    alpha: float = 0.05,
) -> list[str]:
    """Lay out the coefficient table of ``add_table_params``, closing rule included."""
    stat = "t" if use_t else "z"
    ci = ["[" + str(alpha / 2), str(1 - alpha / 2) + "]"]
    header = ["coef", "std err", stat, f"P>|{stat}|", *ci]
    rows = [[("", "c")] + [(h, "r") for h in header]]
    for i, name in enumerate(names):
        rows.append(
            [
                (str(name), "l"),
                (forg(params[i], prec=4), "r"),
                (forg(bse[i]), "r"),
                (f"{forg(tvalues[i]):>8}", "r"),
                (f"{float(pvalues[i]):#6.3f}", "r"),
                (f"{forg(ci_lower[i]):>11}", "r"),
                (f"{forg(ci_upper[i]):>11}", "r"),
            ]
        )
    lines = _rows_text(rows, 10)
    rowlen = len(lines[-1])
    head = lines[0]
    return ["=" * rowlen, head, "-" * len(head), *lines[1:], "=" * rowlen]


def summary_text(header: list[str], params: list[str]) -> str:
    """Header table (without its closing rule) followed by the coefficient table."""
    return "\n".join(header + params)
