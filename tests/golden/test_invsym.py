"""core.linalg.invsym against Mata's invsym() (frozen Stata 17 results, from pyxtdpthresh)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pyxtabond2.core.linalg import invsym, invsym_dropped

MASTER = json.loads((Path(__file__).parent / "invsym_stata.json").read_text(encoding="utf-8"))
NAMES = list(MASTER["matrices"])
ATOL = 5e-5  # the D.2 rule: four decimals, or a relative difference of at most RTOL
RTOL = 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_invsym_against_stata(name: str) -> None:
    a = np.array(MASTER["matrices"][name], dtype=float)
    expected = np.array(MASTER["invsym"][name], dtype=float)
    got = invsym(a)
    assert got.shape == expected.shape
    assert np.array_equal(np.isnan(got), np.isnan(expected))
    ok = ~np.isnan(expected)
    diff = np.abs(got[ok] - expected[ok])
    rel = diff / np.maximum(np.abs(expected[ok]), 1e-300)
    rtol = MASTER["rtol_override"].get(name, RTOL)
    assert np.all((diff <= ATOL) | (rel <= rtol)), name


def test_singular_drops_pivots() -> None:
    x = np.random.default_rng(1).standard_normal((30, 3))
    x = np.column_stack([x, x[:, 0] - 2.0 * x[:, 1]])
    inv, dropped = invsym_dropped(x.T @ x)
    assert dropped == 1
    assert np.sum(np.all(inv == 0.0, axis=0)) == 1


def test_positive_definite_is_inverse() -> None:
    x = np.random.default_rng(2).standard_normal((50, 4))
    a = x.T @ x
    np.testing.assert_allclose(invsym(a) @ a, np.eye(4), atol=1e-12)
