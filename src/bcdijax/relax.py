"""Stage 2: free-form support border on the FFT grid.

The polytope support of stage 1 is binarised; voxels deeper than ``r`` voxels inside stay 1, voxels farther than
``r`` outside stay 0, and only the band in between carries free occupancy logits (occupancy = sigmoid(logit) in
[0, 1], so a boundary voxel can be partially filled). The amplitude stays a constant scalar; u stays free.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from scipy.ndimage import distance_transform_edt

from .frames import voxel_lengths
from .model import BraggModel
from .object import soft_support, positions0
from .loss import metrics, prepare_data
from .optimize import fit_scale_loss, train


def make_band(S0, A, r=2.0):
    """base (1 deep inside, 0 outside the band) and free (the band) from a stage-1 support S0 (>0.5 = inside)."""
    S0 = np.asarray(S0); b = S0 > 0.5
    vl = np.asarray(voxel_lengths(A)); vs = float(vl.mean())
    sd = np.where(b, distance_transform_edt(b, sampling=vl), -distance_transform_edt(~b, sampling=vl))
    free = np.abs(sd) <= r * vs
    return {"base": jnp.asarray((b & ~free).astype(float)), "free": jnp.asarray(free)}


def band_penalty(model, tv=1e-3, binar=0.0):
    """tv * mean |grad occupancy| over the band + binar * mean 4 occ (1 - occ) over the band."""
    free = model.band["free"].astype(float)

    def pen(p):
        o = jax.nn.sigmoid(p.occ)
        t = 0.0; w_tot = 0.0
        for ax in range(3):
            lo = tuple(slice(0, -1) if a == ax else slice(None) for a in range(3))
            hi = tuple(slice(1, None) if a == ax else slice(None) for a in range(3))
            w = jnp.maximum(free[lo], free[hi])
            t = t + jnp.sum(w * jnp.sqrt((o[hi] - o[lo]) ** 2 + 1e-6)); w_tot = w_tot + jnp.sum(w)
        b = jnp.sum(free * 4 * o * (1 - o)) / jnp.maximum(free.sum(), 1.0)
        return tv * t / jnp.maximum(w_tot, 1.0) + binar * b
    return pen


def relax_support(params1, data, *, A, G, data_shape, r=2.0, soft1=None, steps=150, lr=0.05, loss="l1",
                  tv=1e-3, binarize=(0.0, 1e-3, 1e-2), smooth=1e-2, mask=None, verbose=True):
    """Free the support border of a stage-1 solution (FFT model). Returns (params with .occ, BraggModel with .band).

    soft1: edge width of the stage-1 support (default 0.6 voxel, ConvexAD's eps = 0.6).
    binarize: successive weights of the 4 occ (1 - occ) penalty, one training chunk of ``steps`` each.
    """
    data, mask = prepare_data(data, mask)
    A = jnp.asarray(A); shape = params1.u.shape
    vs = float(jnp.mean(voxel_lengths(A)))
    soft1 = 0.6 * vs if soft1 is None else soft1
    S0 = soft_support(params1, positions0(A, shape), soft1)
    band = make_band(S0, A, r)
    m = BraggModel(shape, A, G, mode="fft", data_shape=data_shape, softness=soft1, band=band)
    occ0 = jnp.log(jnp.clip(S0, 1e-3, 1 - 1e-3) / (1 - jnp.clip(S0, 1e-3, 1 - 1e-3)))
    p = params1._replace(occ=occ0.astype(params1.u.dtype))
    for w in binarize:
        p = fit_scale_loss(m, p, data, loss, mask)
        p, h = train(m, p, data, mask=mask, loss=loss, steps=steps, lr=lr, frozen=("amp", "log_scale", "planes"),
                     smooth=smooth, penalty=band_penalty(m, tv, w))
        if verbose:
            q = metrics(m.intensity(p), data, mask)
            print(f"  band r={r} voxels ({int(band['free'].sum())} free voxels), binarisation {w:g}: "
                  f"L1 {q['l1']:.4f}, sqrtI misfit {q['misfit']:.4f}")
    return p, m
