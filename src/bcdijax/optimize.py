"""Thin optax driver: minimise loss(model(params), data) over any pytree of parameters.

``train`` keeps the solver out of the model: stages (FFT -> phase -> displacement) are
just successive calls with a different BraggModel and the parameters carried over.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from .loss import LOSSES, phase_smoothness, prepare_data


def _scale(tree, sc):
    if isinstance(tree, dict) and isinstance(sc, dict):
        return {k: _scale(v, sc.get(k, 1.0)) for k, v in tree.items()}
    return jax.tree_util.tree_map(lambda x: x * sc, tree)


def train(model, params, data, *, mask=None, loss="amplitude", steps=200, lr=1e-2,
          frozen=(), scales=None, smooth=0.0, optimizer=None, penalty=None):
    """Returns (params, loss_history).

    frozen: ObjectParams fields kept fixed.
    scales: per-field multiplier on the optimiser step, e.g. {"planes": {"d": 40.0}} so that
            plane offsets (hundreds of Angstrom) move as fast as u (a few Angstrom).
    penalty: optional callable params -> scalar added to the loss (e.g. relax.band_penalty).
    smooth: weight of the u-smoothness penalty, in units of mean(data) per (rad/voxel)^2
            (1e-3 .. 1e-1 are sensible; 0 = off). See loss.phase_smoothness.
    """
    data, mask = prepare_data(data, mask)
    scales = scales or {}
    lossf = LOSSES[loss] if isinstance(loss, str) else loss
    opt = optimizer or optax.adam(lr)
    state = opt.init(params)

    def objective(p):
        v = lossf(model.intensity(p), data, mask)
        if smooth:
            v = v + smooth * (1.0 if loss == "l1" else jnp.sum(jnp.where(mask, data, 0.0)) / jnp.maximum(jnp.sum(mask), 1)) * phase_smoothness(model, p)
        if penalty is not None:
            v = v + penalty(p)
        return v

    @jax.jit
    def step(p, s):
        v, g = jax.value_and_grad(objective)(p)
        g = g._replace(**{f: jax.tree_util.tree_map(lambda x: x * 0, getattr(g, f)) for f in frozen})
        up, s = opt.update(g, s, p)
        up = up._replace(**{f: _scale(getattr(up, f), sc) for f, sc in scales.items()})
        return optax.apply_updates(p, up), s, v

    hist = []
    for _ in range(steps):
        params, state, v = step(params, state)
        hist.append(float(v))
    return params, hist


def fit_scale(model, params, data, mask=None):
    """Set ``log_scale`` to its closed-form optimum for the amplitude-L2 loss, other parameters unchanged.

    sqrt(I) = exp(log_scale) |F|  ->  exp(log_scale) = sum(sqrt(data) |F|) / sum(|F|^2).
    Use it after a hand-off: changing the grid or the support edge width changes the total
    scattering mass, so the previous scale no longer applies.
    """
    data, mask = prepare_data(data, mask)
    F = jnp.abs(model.amplitude(params._replace(log_scale=jnp.zeros_like(params.log_scale))))
    w = mask.astype(F.dtype)
    ls = jnp.log(jnp.sum(w * jnp.sqrt(data) * F) / jnp.sum(w * F ** 2))
    return params._replace(log_scale=ls.astype(params.log_scale.dtype))


def fit_scale_loss(model, params, data, loss="l1", mask=None, span=0.5, n=41):
    """log_scale minimising any loss: closed-form start from ``fit_scale``, then a 1-D grid search of +-``span`` (natural log)."""
    data, mask = prepare_data(data, mask)
    lossf = LOSSES[loss] if isinstance(loss, str) else loss
    p0 = fit_scale(model, params, data, mask)
    F2 = jnp.abs(model.amplitude(p0._replace(log_scale=jnp.zeros_like(p0.log_scale)))) ** 2
    cand = p0.log_scale + jnp.linspace(-span, span, n)
    vals = jax.vmap(lambda l: lossf(jnp.exp(2 * l) * F2, data, mask))(cand)
    return p0._replace(log_scale=cand[jnp.argmin(vals)].astype(p0.log_scale.dtype))
