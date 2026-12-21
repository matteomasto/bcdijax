"""Convex-polytope (half-space) supports, defined in the lab frame.

Facets are planes n_k . r <= d_k in lab/sample coordinates. On the sheared
FFT-stage grid they are exact planes in voxel space too, so they are evaluated
there without interpolating the object. ``lab_planes_to_convexad`` converts them
to the parameters of ConvexAD's soft support
S(x) = prod_k sigmoid((d_k - n_k . x) / eps).

The orientation matrix UB (hkl -> q in the sample frame at zero angles, 1/Angstrom)
is OPTIONAL: without it, only the generic functions are available and facets
start from the solver's own initialisation.
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np


def _unit(v):
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def halfspace_support(r, normals, offsets, softness: float | None = None):
    """Convex polyhedron {r : n_k . r <= d_k for all k} at positions r (..., 3).

    ``softness`` (same unit as r) gives a differentiable product of sigmoids
    instead of a boolean mask.
    """
    normals = _unit(jnp.asarray(normals))
    s = jnp.einsum("...a,ka->...k", r, normals) - jnp.asarray(offsets)  # > 0 outside
    if softness is None:
        return jnp.all(s <= 0, axis=-1)
    return jnp.prod(jax.nn.sigmoid(-s / softness), axis=-1)


# --------------------------------------------------------------------------
# lab frame <-> ConvexAD voxel frame
# --------------------------------------------------------------------------
def lab_planes_to_convexad(normals_lab, offsets_lab, A):
    """Lab-frame facets -> ConvexAD plane parameters on the grid described by A.

    Facet k: n_k . r <= d_k, with r = A x the lab position of the voxel at ConvexAD
    coordinates x (origin = grid centre, i.e. ``fft_grid_positions(..., origin="center")``)
    and d_k a distance (unit of A) from that origin.

    ConvexAD (support.py) orders x as (x, y, z) = (array axis 2, 1, 0) and uses
    inside <=> d - n.x > 0, so:  n.r = (A^T n).x  ->  v = reverse(A^T n),  d_vox = d/|A^T n|.

    Returns ({"v": (K, 3), "d": (K,)}, width) with ``width`` (K,) = |A^T n|: multiply a
    softness ``eps`` in voxels by it to get the physical boundary width along the normal.
    """
    A = jnp.asarray(A)
    n = _unit(jnp.asarray(normals_lab, dtype=A.dtype))
    w = n @ A                          # row k = (A^T n_k)^T, array-axis order (0, 1, 2)
    width = jnp.linalg.norm(w, axis=-1)
    v = (w / width[:, None])[:, ::-1]  # -> ConvexAD (x, y, z) = reversed array axes
    return {"v": v, "d": jnp.asarray(offsets_lab, dtype=A.dtype) / width}, width


def convexad_planes_to_lab(params, A):
    """Inverse of ``lab_planes_to_convexad``: ConvexAD {"v","d"} -> (n_lab, d_lab).

    Reads the facet orientations (e.g. in crystal axes) off a reconstructed support.
    """
    A = jnp.asarray(A)
    v = _unit(jnp.asarray(params["v"]))[:, ::-1]      # back to array-axis order
    w = jnp.linalg.solve(A.T, v.T).T                  # A^{-T} v
    norm = jnp.linalg.norm(w, axis=-1)
    return w / norm[:, None], jnp.asarray(params["d"]) / norm


# --------------------------------------------------------------------------
# optional: facet priors from a UB matrix
# --------------------------------------------------------------------------
def cubic_family(hkl) -> np.ndarray:
    """All distinct signed permutations of (h, k, l): the {hkl} family of a cubic crystal."""
    h = tuple(int(i) for i in hkl)
    out = {tuple(s * v for s, v in zip(signs, perm))
           for perm in itertools.permutations(h) for signs in itertools.product((1, -1), repeat=3)}
    return np.array(sorted(out))


def facet_normals_from_hkl(UB, hkl) -> jnp.ndarray:
    """Unit facet normals (K, 3) in the sample frame: n_k = UB @ hkl_k, normalised."""
    return _unit(jnp.asarray(hkl, dtype=float) @ jnp.asarray(UB, dtype=float).T)


def bragg_misorientation_deg(UB, hkl, q_bragg) -> float:
    """Angle between UB @ hkl and the measured Bragg q (sanity check of a UB matrix).

    ``q_bragg`` = ``q_at`` at the peak with q_ref = 0 (same sample frame as UB).
    """
    a = _unit(jnp.asarray(UB, dtype=float) @ jnp.asarray(hkl, dtype=float))
    b = _unit(jnp.asarray(q_bragg, dtype=float))
    return float(jnp.degrees(jnp.arccos(jnp.clip(jnp.dot(a, b), -1.0, 1.0))))
