"""Stage hand-off: carry an object from the FFT-stage (sheared) grid to an orthonormal grid.

The FFT stage lives on the grid r = A_src (m - N//2); the NUFFT stages want the object on a
grid of your choice (typically orthonormal, A_dst = diag(voxel)). The amplitude a is
interpolated trilinearly and scaled by the voxel-volume ratio (a per-voxel amount stays a
density). The displacement u is NOT: the FFT and type-2 stages only see exp(-i|G|u), so u is
determined modulo one lattice spacing 2 pi/|G| there, and neighbouring voxels routinely differ
by a wrap. u is therefore interpolated as a support-weighted PHASOR (only its angle is used, so
ramps of ~1 rad/voxel lose no amplitude) and then unwrapped on the new grid (scikit-image if
installed, else a crude line-by-line unwrap) so that the type-3 stage starts from a continuous
field. Check the unwrapped u before trusting type 3: unwrapping is ambiguous where the
amplitude is low.

Lab-frame support planes (Angstrom) are grid-independent and are copied unchanged.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from .object import ObjectParams, inv_softplus, positions0, soft_support


def orthonormal_grid(A_src, src_shape, voxel, margin=0):
    """Orthonormal A_dst = voxel * I and a shape covering the bounding box of the source object."""
    A = np.asarray(A_src)
    corners = np.array([[i, j, k] for i in (0, src_shape[0]) for j in (0, src_shape[1])
                        for k in (0, src_shape[2])], float)
    r = (corners - np.asarray(src_shape) // 2) @ A.T
    ext = r.max(0) - r.min(0)
    shape = tuple(int(math.ceil(e / voxel)) + 2 * margin for e in ext)
    return jnp.eye(3, dtype=A.dtype) * voxel, shape


def max_voxel_for_nufft(dq):
    """Largest orthonormal voxel (Angstrom) meeting the type-2 sampling condition |A dq| <= pi."""
    dq = np.asarray(dq).reshape(-1, 3)
    return float(np.pi / np.abs(dq).max())


def _unwrap(phase, weight, rel=0.01):
    """Unwrap a 3D phase where the weight is significant; extend outward by the nearest 2 pi offset."""
    from scipy.ndimage import distance_transform_edt
    phase, weight = np.array(phase), np.array(weight)
    w = weight > rel * weight.max()
    try:
        from skimage.restoration import unwrap_phase
        out = np.ma.filled(unwrap_phase(np.ma.masked_array(phase, mask=~w)), 0.0)
    except ImportError:                                   # crude fallback: axis by axis
        out = phase.copy()
        for ax in range(3):
            m = np.moveaxis(out, ax, 0)
            for i in np.ndindex(*m.shape[1:]):
                col = m[(slice(None),) + i]
                ok = np.flatnonzero(np.moveaxis(w, ax, 0)[(slice(None),) + i])
                if ok.size > 1:
                    col[ok] = np.unwrap(col[ok])
    k = np.where(w, np.round((out - phase) / (2 * np.pi)), 0.0)          # 2 pi multiples found
    idx = distance_transform_edt(~w, return_distances=False, return_indices=True)
    return phase + 2 * np.pi * k[tuple(idx)]                              # nearest masked voxel's offset


def resample_object(params: ObjectParams, G, A_src, src_shape, A_dst, dst_shape, *,
                    softness=None, unwrap=True, S_src=None) -> ObjectParams:
    """ObjectParams on (A_src, src_shape) -> ObjectParams on (A_dst, dst_shape).

    softness: support edge width (Angstrom) used to weight the phasor (default: one source voxel).
    S_src:    free-form source support/occupancy array (overrides the planes for the phasor weight; the planes are then
              not used and may be None). The resampled support is NOT returned here: interpolate it with ``resample_array``.
    """
    G = jnp.asarray(G)
    gn = jnp.linalg.norm(G)
    r_src = positions0(A_src, src_shape)
    r_dst = positions0(A_dst, dst_shape)
    x = r_dst @ jnp.linalg.inv(jnp.asarray(A_src)).T + (jnp.asarray(src_shape) // 2)
    coords = [x[..., a] for a in range(3)]
    interp = lambda f: map_coordinates(f, coords, order=1, mode="constant", cval=0.0)
    vol = jnp.abs(jnp.linalg.det(jnp.asarray(A_dst))) / jnp.abs(jnp.linalg.det(jnp.asarray(A_src)))
    a = jax.nn.softplus(params.amp)
    a = (a if a.ndim == 0 else interp(a)) * vol            # support planes stay in params
    soft = float(jnp.linalg.norm(jnp.asarray(A_src), axis=0).mean()) if softness is None else softness
    w = (soft_support(params, r_src, soft) if S_src is None else jnp.asarray(S_src)) * jax.nn.softplus(params.amp)   # phasor weight
    ph = jnp.exp(-1j * gn * params.u) * w
    ph2 = interp(ph.real) + 1j * interp(ph.imag)
    phase = -jnp.angle(ph2)                                # |G| u modulo 2 pi
    if unwrap:
        phase = jnp.asarray(_unwrap(phase, jnp.abs(ph2)), dtype=phase.dtype)
    u = phase / gn
    raw = inv_softplus(jnp.maximum(a, 1e-6))               # scalar stays scalar
    return ObjectParams(amp=raw.astype(params.amp.dtype), u=u.astype(params.u.dtype),
                        log_scale=params.log_scale, planes=params.planes)


def resample_array(f, A_src, src_shape, A_dst, dst_shape):
    """Trilinear resampling of a scalar field (e.g. an occupancy in [0, 1], which is a fraction, not a density)."""
    x = positions0(A_dst, dst_shape) @ jnp.linalg.inv(jnp.asarray(A_src)).T + (jnp.asarray(src_shape) // 2)
    return map_coordinates(jnp.asarray(f), [x[..., a] for a in range(3)], order=1, mode="constant", cval=0.0)
