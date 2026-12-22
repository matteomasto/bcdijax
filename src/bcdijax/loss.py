"""Losses on predicted intensity vs measured counts. ``mask`` is True where data is valid."""
from __future__ import annotations

import jax.numpy as jnp


def poisson_nll(I, data, mask=None, eps=1e-12):
    """Poisson negative log-likelihood (up to a constant), mean over valid pixels."""
    l = I - data * jnp.log(I + eps)
    return _mean(l, mask)


def amplitude_l2(I, data, mask=None, eps=1e-12):
    """Mean (sqrt I - sqrt data)^2; robust and fast, the usual choice at high counts."""
    l = (jnp.sqrt(I + eps) - jnp.sqrt(data)) ** 2
    return _mean(l, mask)


def _mean(l, mask):
    if mask is None:
        return jnp.mean(l)
    return jnp.sum(jnp.where(mask, l, 0.0)) / jnp.maximum(jnp.sum(mask), 1)


def l1_intensity(I, data, mask=None):
    """ConvexAD's data term: sum |I - data| / sum data (normalised L1 on intensity; dominated by the bright core)."""
    w = jnp.ones_like(data) if mask is None else mask.astype(data.dtype)
    return jnp.sum(w * jnp.abs(I - data)) / jnp.sum(w * data)


def prepare_data(data, mask=None):
    """Sanitise measured intensities: returns (data, mask) with data >= 0 and finite, mask True = usable pixel.

    NaN / inf pixels are dropped from the mask and zeroed (a NaN, even under a False mask, would poison the
    gradient: 0 * NaN = NaN); negative values (background-subtracted or flat-field-corrected data) are clipped to 0.
    """
    d = jnp.asarray(data)
    ok = jnp.isfinite(d)
    mask = ok if mask is None else (jnp.asarray(mask).astype(bool) & ok)
    d = jnp.where(mask, jnp.maximum(d, 0.0), 0.0)
    return d, mask


def metrics(I, data, mask=None):
    """Masked fit quality: dict(l1=sum|I-d|/sum d, misfit=|sqrt I - sqrt d| / |sqrt d|)."""
    data, mask = prepare_data(data, mask)
    w = mask.astype(data.dtype)
    a, b = jnp.sqrt(I) * w, jnp.sqrt(data) * w
    return dict(l1=float(jnp.sum(w * jnp.abs(I - data)) / jnp.sum(w * data)),
                misfit=float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b)))


LOSSES = {"poisson": poisson_nll, "amplitude": amplitude_l2, "l1": l1_intensity}


def phase_smoothness(model, params):
    """Mean over support-weighted neighbour pairs of 2 (1 - cos(|G| du)): ~ (rad/voxel)^2 for small steps.

    Wrap-invariant (u is only defined modulo 2 pi/|G| by the FFT/type-2 stages), so a jump of
    exactly one lattice spacing costs nothing; a genuine steep strain gradient does.
    """
    gn = jnp.linalg.norm(model.G)
    S = model.support(params)
    num = den = 0.0
    for ax in range(3):
        lo = tuple(slice(0, -1) if a == ax else slice(None) for a in range(3))
        hi = tuple(slice(1, None) if a == ax else slice(None) for a in range(3))
        w = S[lo] * S[hi]
        num = num + jnp.sum(w * 2.0 * (1.0 - jnp.cos(gn * (params.u[hi] - params.u[lo]))))
        den = den + jnp.sum(w)
    return num / jnp.maximum(den, 1e-12)
