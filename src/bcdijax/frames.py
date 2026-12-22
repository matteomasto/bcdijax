"""Object-grid frames: from the linear map B (idx -> q) to real-space voxel vectors.

The object grid is described by a 3x3 matrix A whose columns are the real-space
step vectors of the three array axes: position r = A @ (m - m0). Orthonormal
grid: A = diag(voxel sizes). FFT-stage grid: ``direct_space_matrix(B, shape)``.
"""
from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp


def direct_space_matrix(B: jnp.ndarray, shape: Sequence[int], unit: str = "nm") -> jnp.ndarray:
    """Real-space step vectors of the FFT-stage grid (columns = array axes).

    r(m) = A @ (m - shape//2). Chosen so that exp(-i dq.r) = exp(-2*pi*i k.m/N),
    i.e. an ordinary (fftshift-ed) FFT is the exact kinematic sum on this grid.
    """
    A = 2.0 * jnp.pi * jnp.linalg.inv(B.T) @ jnp.diag(1.0 / jnp.asarray(shape, dtype=B.dtype))
    return A / 10.0 if unit == "nm" else A  # q in 1/Angstrom -> A in Angstrom


def fft_grid_positions(A: jnp.ndarray, shape: Sequence[int], origin: str = "fft") -> jnp.ndarray:
    """Lab-frame positions of the grid voxels -> (*shape, 3), same unit as A.

    origin="fft":    r = A (m - N//2)      (the fftshift centre, voxel N//2)
    origin="center": r = A (m - (N-1)/2)   (geometric centre, as ConvexAD's make_coords)
    The two differ by half a voxel on even grids (a pure translation of the object).
    """
    if origin not in ("fft", "center"):
        raise ValueError("origin must be 'fft' or 'center'")
    c = (lambda s: s // 2) if origin == "fft" else (lambda s: (s - 1) / 2.0)
    axes = [jnp.arange(s, dtype=A.dtype) - c(s) for s in shape]
    m = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), -1)
    return m @ A.T


def voxel_lengths(A: jnp.ndarray) -> jnp.ndarray:
    """Length of the step along each array axis (column norms of A)."""
    return jnp.linalg.norm(A, axis=0)
