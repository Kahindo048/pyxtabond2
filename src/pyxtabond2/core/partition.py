"""Rows split into groups (panel units or clusters), addressed by offsets.

A :class:`Partition` replaces the per-group boolean masks of 0.0.4: building one mask per group
over all rows costs O(G x N), the cause of the quadratic run time noted in the plan (finding 2).
Group ``g`` holds the rows ``order[offsets[g]:offsets[g + 1]]``, in their original order; when
the rows are already stored group after group (the stacked system always is, by unit),
``order`` is ``None`` and group ``g`` is the range ``offsets[g]:offsets[g + 1]``.

The groups are numbered in the order of :func:`numpy.unique` of their labels, the order in which
0.0.4 visited its masks, so that every sum over groups is accumulated in the same order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Stata: none (data layout; xtabond2.mata walks units through panelsetup())


@dataclass(frozen=True)
class Partition:
    """Groups of rows: group ``g`` is ``rows(g)``, rows kept in their original order."""

    offsets: np.ndarray
    order: np.ndarray | None
    labels: np.ndarray

    @classmethod
    def from_labels(cls, labels: np.ndarray) -> Partition:
        """Partition rows by label, groups numbered in sorted label order."""
        labels = np.asarray(labels)
        uniq, inverse = np.unique(labels, return_inverse=True)
        inverse = inverse.reshape(-1)
        counts = np.bincount(inverse, minlength=len(uniq))
        offsets = np.zeros(len(uniq) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        order = np.argsort(inverse, kind="stable")
        if np.array_equal(order, np.arange(len(order))):
            return cls(offsets, None, uniq)
        return cls(offsets, order.astype(np.int64), uniq)

    @classmethod
    def from_masks(cls, labels: np.ndarray, masks: Sequence[np.ndarray]) -> Partition:
        """Partition given as one boolean mask per group (the 0.0.4 ``group_structure``)."""
        n = len(masks[0]) if masks else 0
        rows = [np.flatnonzero(m) for m in masks]
        counts = np.array([len(r) for r in rows], dtype=np.int64)
        offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        order = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, dtype=np.int64)
        if len(order) == n and np.array_equal(order, np.arange(n)):
            return cls(offsets, None, np.asarray(labels))
        return cls(offsets, order, np.asarray(labels))

    @classmethod
    def single(cls, n_rows: int) -> Partition:
        """All rows in one group."""
        return cls(np.array([0, n_rows], dtype=np.int64), None, np.array([0], dtype=np.int64))

    @property
    def n_groups(self) -> int:
        """Number of groups."""
        return len(self.offsets) - 1

    def rows(self, g: int) -> np.ndarray:
        """Return the indices of the rows of group ``g``, in their original order.

        Always an index array, never a slice: indexing with it copies the group's rows, as the
        0.0.4 boolean masks did. A view (slice) would start at an arbitrary offset of the
        parent buffer, and BLAS then takes another summation path: results move in the last
        bits (seen on the api baseline: 838 of 2268 numbers, up to 7e-11 relative). Block F
        replaces these loops with kernels and lifts the constraint.
        """
        start, end = int(self.offsets[g]), int(self.offsets[g + 1])
        if self.order is None:
            return np.arange(start, end)
        return self.order[start:end]

    def mask(self, g: int, n_rows: int) -> np.ndarray:
        """Boolean mask of group ``g`` over ``n_rows`` rows."""
        out = np.zeros(n_rows, dtype=bool)
        out[self.rows(g)] = True
        return out
