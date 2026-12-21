"""Object model: non-negative amplitude, displacement along the Bragg vector, soft support.

Free parameters (a pytree, so any optax optimiser works):

    amp    raw amplitude, a = softplus(amp) >= 0. SCALAR (default): every voxel scatters
           equally, all structure is the support and the displacement. A (obj_shape) array
           is the "free" alternative, which can absorb defects/absorption but also lets the
           fit hide phase noise in the amplitude.
    u      lattice displacement along G in Angstrom              (obj_shape)
    planes optional {"n": (K,3) lab normals, "d": (K,) offsets}  soft half-space support
    log_scale  global intensity scale

A single Bragg peak only constrains G . u, so u is a SCALAR field along G_hat = G/|G|.
It gives both the phase and the position shift of every voxel:

    rho_m = S_m a_m exp(-i |G| u_m),      position_m = r_m + u_m G_hat

(sign: the forward sum is sum rho exp(-i q.r); atoms sit on lattice sites at u=0, so the
G.r_m term is a multiple of 2 pi and drops out; dq = q - G is what the operators receive).
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp

from .frames import fft_grid_positions
from .support import halfspace_support


def inv_softplus(x):
    """Stable inverse of softplus for x > 0: x + log(1 - exp(-x)) (log(expm1(x)) overflows for x > ~88 in float32)."""
    x = jnp.asarray(x)
    return x + jnp.log(-jnp.expm1(-x))


class ObjectParams(NamedTuple):
    amp: jnp.ndarray
    u: jnp.ndarray
    log_scale: jnp.ndarray
    planes: Optional[dict] = None
    occ: Optional[jnp.ndarray] = None      # free-form occupancy logits (stage 2); used with BraggModel(band=...)


def box_planes(A, shape, frac=0.8):
    """Six lab-frame planes bounding the array box scaled by ``frac`` (a starting support).

    Plane a: n_a . r <= d_a with n_a = A^-1[a] / |A^-1[a]| and d_a = frac (N_a / 2) / |A^-1[a]|
    (index m_a = A^-1[a] . r), once for +n and once for -n. Normals are unit, offsets in Angstrom.
    """
    Ai = jnp.linalg.inv(jnp.asarray(A))
    norm = jnp.linalg.norm(Ai, axis=1)
    n = Ai / norm[:, None]
    d = frac * (jnp.asarray(shape, Ai.dtype) / 2.0) / norm
    return {"n": jnp.concatenate([n, -n]), "d": jnp.concatenate([d, d])}


def init_object(shape, *, amplitude="constant", amp0=1.0, planes=None, dtype=jnp.float32) -> ObjectParams:
    """amplitude="constant": scalar amplitude (needs ``planes``, e.g. box_planes(A, shape));
    amplitude="free": one amplitude per voxel (no support needed)."""
    if amplitude not in ("constant", "free"):
        raise ValueError("amplitude must be 'constant' or 'free'")
    if amplitude == "constant" and planes is None:
        raise ValueError("constant amplitude needs a support: pass planes=bj.box_planes(A, shape) "
                         "or your own half-spaces (otherwise the whole box scatters)")
    a0 = inv_softplus(jnp.asarray(amp0, dtype))
    amp = jnp.asarray(a0, dtype) if amplitude == "constant" else jnp.full(shape, a0, dtype)
    return ObjectParams(amp=amp, u=jnp.zeros(shape, dtype), log_scale=jnp.zeros((), dtype), planes=planes)


def positions0(A, shape):
    """Lattice positions r_m = A (m - N//2), (*shape, 3), Angstrom."""
    return fft_grid_positions(jnp.asarray(A), shape, origin="fft")


def soft_support(params: ObjectParams, r0, softness=1.0):
    """Soft support at positions r0 (Angstrom); all ones when no planes are given."""
    if params.planes is None:
        return jnp.ones(r0.shape[:-1], r0.dtype)
    return halfspace_support(r0, params.planes["n"], params.planes["d"], softness=softness)


def occupancy_support(params: ObjectParams, r0, A, softness, m=3):
    """Per-voxel volume fraction inside the polytope: mean of the soft indicator over m^3 sub-voxel samples.

    r0: voxel-centre positions (Angstrom), A: the grid matrix (columns = voxel edge vectors). ``softness`` is the
    edge width of each SUB-sample (keep it below a sub-voxel spacing, e.g. 0.1 voxel, so gradients exist but
    the fractions stay sharp). Partial occupancy of boundary voxels is what a single sigmoid per plane cannot give:
    a hard-edged particle on a 7 A grid is otherwise misfit by ~11% (sqrt-intensity) even with the exact phase.
    Sequential over samples (lax.map): memory stays one support array.
    """
    o = (jnp.arange(m) + 0.5) / m - 0.5
    off = jnp.stack(jnp.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3) @ jnp.asarray(A).T
    return jax.lax.map(lambda t: soft_support(params, r0 + t, softness), off).mean(0)


def density(params: ObjectParams, G, r0, softness=1.0, S=None):
    """Complex density rho = S a exp(-i |G| u); S defaults to the soft support at ``softness``."""
    a = jax.nn.softplus(params.amp) * (soft_support(params, r0, softness) if S is None else S)
    return a * jnp.exp(-1j * jnp.linalg.norm(G) * params.u)


def displaced_positions(params: ObjectParams, G, r0):
    """r_m + u_m G_hat -> (M, 3), Angstrom."""
    ghat = jnp.asarray(G) / jnp.linalg.norm(G)
    return (r0 + params.u[..., None] * ghat).reshape(-1, 3)
