"""core.gmm.z_cross: Z'[B_1 ... B_k] in one product, any mix of vectors and matrices."""

from __future__ import annotations

import numpy as np
import pytest

from pyxtabond2.core.gmm import z_cross

RNG = np.random.default_rng(11)
Z = RNG.normal(size=(500, 7))


@pytest.mark.parametrize(
    "shapes", [[(500,)], [(500, 1)], [(500, 3)], [(500,), (500, 1), (500, 2)], [(500, 4), (500,)]]
)
def test_z_cross(shapes: list[tuple[int, ...]]) -> None:
    blocks = [RNG.normal(size=s) for s in shapes]
    want = Z.T @ np.column_stack([b.reshape(500, -1) for b in blocks])
    got = z_cross(Z, *blocks)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
