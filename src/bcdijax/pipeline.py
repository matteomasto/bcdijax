"""FFT-stage solution (e.g. from ConvexAD) -> exact-q refinement (type 2, then type 3).

``from_convexad`` converts a ConvexAD solution (plane parameters v, d in voxel space and a displacement
field u) to ObjectParams on the same grid; ``refine`` carries it to an orthonormal grid and refines it
with the exact measured q. Neither imports ConvexAD: they take its parameter arrays.

Conventions bridged here (all verified against ConvexAD's own support/forward model in tests):
  * planes: ConvexAD voxel-space (v, d) <-> lab-frame (n, d) in Angstrom, array axes reversed;
  * origin: ConvexAD centres its grid on (N-1)/2, bcdijax on N//2 (a half-voxel on even grids);
  * phase:  ConvexAD uses exp(+i Qnorm u), bcdijax exp(-i |G| u), so u_bcdijax = -u * Qnorm / |G|.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .frames import voxel_lengths
from .handoff import max_voxel_for_nufft, orthonormal_grid, resample_array, resample_object
from .model import BraggModel
from .object import ObjectParams, init_object, inv_softplus
from .loss import metrics, prepare_data
from .optimize import fit_scale_loss, train
from .relax import band_penalty, make_band
from .support import convexad_planes_to_lab


def from_convexad(params, A, G, *, amp, qnorm=None, dtype=jnp.float64) -> ObjectParams:
    """ConvexAD solution -> ObjectParams on the stage-1 grid described by A (Angstrom).

    params: ConvexAD ``best_params``: {"support": {"v","d"}, "phase": {"u"}}.
    amp:    ConvexAD's amplitude for that solution (``result.evaluate(Iobs)[1]``).
    qnorm:  the Qnorm ConvexAD used for ``u`` (its ``phase_kwargs`` hkl/lattice); default |G|, i.e. u in Angstrom.
    """
    A = jnp.asarray(A, dtype)
    sup = {"v": jnp.asarray(params["support"]["v"], dtype), "d": jnp.asarray(params["support"]["d"], dtype)}
    u = jnp.asarray(params["phase"]["u"], dtype)
    gn = jnp.linalg.norm(jnp.asarray(G, dtype))
    n_l, d_l = convexad_planes_to_lab(sup, A)
    shape = u.shape
    s = jnp.asarray([n // 2 - (n - 1) / 2.0 for n in shape], dtype)      # origin shift in voxels (0.5 if even)
    d_f = d_l - n_l @ (A @ s)
    p = init_object(shape, planes={"n": n_l, "d": d_f}, amp0=float(amp), dtype=dtype)
    return p._replace(u=-u * (gn if qnorm is None else qnorm) / gn)


def misfit(model, params, data, mask=None):
    """Relative amplitude misfit |sqrt(I_model) - sqrt(data)| / |sqrt(data)| over the valid pixels."""
    return metrics(model.intensity(params), data, mask)["misfit"]


def refine(params1, data, *, G, A, shape, dq, voxel=None, soft1=None, schedule=(0.8, 0.5, 0.25),
           steps=150, stages=("phase", "displacement"), lr=(0.03, 0.02), smooth=1e-2, eps=1e-6, occupancy=1, loss="amplitude", mask=None, verbose=True):
    """Refine a stage-1 solution with the exact measured q.

    params1:  ObjectParams on (A, shape), e.g. from ``from_convexad``.
    data:     measured intensity on the stage-1 detector grid, dq its (..., 3) q - q_ref (``q_grid``).
    voxel:    orthonormal voxel (Angstrom). Default 0.8 x min(largest voxel the q extent allows, stage-1 voxel).
              A finer voxel lowers the model's discretisation error (a quarter of the stage-1 voxel is a
              good production value; it costs time).
    soft1:    support edge width of the stage-1 model (ConvexAD: eps x voxel); default 0.6 voxel.
    schedule: support edge width of the refinement, in voxels, run wide -> narrow: wide edges give the
              planes a gradient from far away, narrow ones remove the smear. A fixed narrow edge stalls.
    loss:     "amplitude" (L2 on sqrt I), "poisson" or "l1" (ConvexAD's normalised L1 on intensity).
    stages:   "phase" (type 2) and/or "displacement" (type 3).
    occupancy: m > 1 models each boundary voxel by its volume fraction inside the polytope (m^3 sub-samples);
              ``schedule`` is then the sub-sample edge width in voxels (e.g. (0.15,)) and no annealing is needed.

    Returns (ObjectParams on the orthonormal grid, dict(A=, shape=, voxel=, softness=, history=[(stage, edge, misfit)])).
    """
    data, mask = prepare_data(data, mask)
    A = jnp.asarray(A)
    vs = float(jnp.mean(voxel_lengths(A)))
    soft1 = 0.6 * vs if soft1 is None else soft1
    if voxel is None:
        voxel = 0.8 * min(float(jnp.min(voxel_lengths(A))), max_voxel_for_nufft(dq))
    if voxel > max_voxel_for_nufft(dq):
        raise ValueError(f"voxel {voxel:.1f} A is too coarse for the measured q extent "
                         f"(maximum {max_voxel_for_nufft(dq):.1f} A: the type-2 sampling condition).")
    A2, N2 = orthonormal_grid(A, shape, voxel)
    sc = {"planes": {"d": voxel}}                       # plane offsets (hundreds of A) move like u (a few A)
    p = resample_object(params1, G, A, shape, A2, N2, softness=soft1)
    hist = []
    lrs = dict(zip(("phase", "displacement"), lr, strict=True))
    for mode in stages:
        for f in schedule:
            m = BraggModel(N2, A2, G, mode=mode, dq=dq, eps=eps, softness=f * voxel, occupancy=occupancy)
            p = fit_scale_loss(m, p, data, loss, mask)
            p, _ = train(m, p, data, mask=mask, loss=loss, steps=steps, lr=lrs[mode], scales=sc, frozen=("amp", "log_scale"), smooth=smooth)
            q = metrics(m.intensity(p), data, mask)
            hist.append((mode, f, q["misfit"]))
            if verbose:
                print(f"  {mode:12s} edge {f:4.2f} voxel: misfit {q['misfit']:.4f}  L1 {q['l1']:.4f}")
    return p, dict(A=A2, shape=N2, voxel=voxel, softness=schedule[-1] * voxel, history=hist)


def from_er(rho, G, A, *, S=None):
    """ER + shrinkwrap output (complex object on the FFT grid, at the data scale) -> constant-amplitude ObjectParams.

    The interior amplitude a0 is the median |rho| well inside the support; the occupancy is min(|rho| / a0, 1) (so dips
    near the surface become partial occupancy), u = -angle(rho) / |G| (still wrapped: the hand-off unwraps it on the new
    grid). Returns (params, S) with S the float occupancy on the FFT grid (log_scale = 0: the data scale is in a0).
    """
    from scipy.ndimage import binary_erosion
    a = np.abs(np.asarray(rho))
    if not np.isfinite(a).all() or a.max() == 0:
        raise ValueError("the ER object is empty or contains NaN.")
    inside = a > 0.5 * np.percentile(a[a > 0], 90) if S is None else np.asarray(S) > 0.5
    core = binary_erosion(inside, iterations=2)
    a0 = float(np.median(a[core if core.any() else inside]))
    occ = np.clip(a / a0, 0.0, 1.0)
    u = -np.angle(np.asarray(rho)) / float(jnp.linalg.norm(jnp.asarray(G)))
    dt = jnp.asarray(rho).real.dtype
    p = ObjectParams(amp=inv_softplus(jnp.asarray(a0, dt)), u=jnp.asarray(u, dt), log_scale=jnp.zeros((), dt), planes=None)
    return p, jnp.asarray(occ, dt)


def refine_free(params, S, data, *, G, A, shape, dq, voxel=None, r=1.0, stages=("phase", "displacement"), steps=150,
                lr=(0.03, 0.02), loss="l1", tv=1e-3, binarize=(0.0, 1e-3, 1e-2), smooth=1e-2, mask=None, eps=1e-6,
                verbose=True, on_stage=None):
    """NUFFT refinement of a free-form-support object (from ``from_er``): type 2 ("phase") then type 3 ("displacement").

    The support is the occupancy S resampled to the orthonormal grid; only a band of ``r`` FFT-stage voxels around its
    surface is free (the bulk stays 1), as in ``relax_support``. Amplitude is a constant scalar. ``mask`` (True = valid
    pixel) removes gaps and hot pixels from the loss. on_stage(mode, params, model) is called after each stage. Returns (ObjectParams with .occ, BraggModel of the last stage, info).
    """
    data, mask = prepare_data(data, mask)
    A = jnp.asarray(A)
    vs = float(jnp.mean(voxel_lengths(A)))
    if voxel is None:
        voxel = 0.8 * min(float(jnp.min(voxel_lengths(A))), max_voxel_for_nufft(dq))
    if voxel > max_voxel_for_nufft(dq):
        raise ValueError(f"voxel {voxel:.1f} A is too coarse for the measured q extent (maximum {max_voxel_for_nufft(dq):.1f} A).")
    A2, N2 = orthonormal_grid(A, shape, voxel)
    p = resample_object(params, G, A, shape, A2, N2, softness=vs, S_src=S)
    S2 = jnp.clip(resample_array(S, A, shape, A2, N2), 0.0, 1.0)
    band = make_band(S2, A2, r * vs / voxel)
    S2c = jnp.clip(S2, 1e-3, 1 - 1e-3)
    p = p._replace(occ=jnp.log(S2c / (1 - S2c)).astype(p.u.dtype))
    lrs = dict(zip(("phase", "displacement"), lr, strict=True))
    hist = []
    m = None
    for mode in stages:
        m = BraggModel(N2, A2, G, mode=mode, dq=dq, eps=eps, softness=0.25 * voxel, band=band)
        for w in binarize:
            p = fit_scale_loss(m, p, data, loss, mask)
            p, _ = train(m, p, data, mask=mask, loss=loss, steps=steps, lr=lrs[mode], frozen=("amp", "log_scale", "planes"),
                         smooth=smooth, penalty=band_penalty(m, tv, w))
            q = metrics(m.intensity(p), data, mask)
            hist.append((mode, w, q["misfit"], q["l1"]))
            if verbose:
                print(f"  {mode:12s} binarisation {w:g}: sqrtI misfit {q['misfit']:.4f}  L1 {q['l1']:.4f}")
        if on_stage is not None:
            on_stage(mode, p, m)
    return p, m, dict(A=A2, shape=N2, voxel=voxel, band=band, history=hist)


def run_stages(params1, data, *, G, A, dq, mask=None, er=None, nufft=None, verbose=True):
    """ConvexAD solution (ObjectParams from ``from_convexad``) -> ER + shrinkwrap (FFT) -> type 2 -> type 3.

    er / nufft: dicts of keyword arguments for ``er_shrinkwrap`` / ``refine_free``. Returns (params, model, info) with
    info["er"] = (rho, S) so the stage-2 result can be inspected.
    """
    from .operators import FFTOperator
    from .shrinkwrap import er_shrinkwrap
    data, mask = prepare_data(data, mask)
    A = jnp.asarray(A); shape = params1.u.shape; vs = float(jnp.mean(voxel_lengths(A)))
    m1 = BraggModel(shape, A, G, mode="fft", data_shape=data.shape, softness=0.6 * vs)
    p1 = fit_scale_loss(m1, params1, data, "l1", mask)
    rho0 = jnp.exp(p1.log_scale) * m1.support(p1) * jax.nn.softplus(p1.amp) * jnp.exp(-1j * jnp.linalg.norm(G) * p1.u)
    op = FFTOperator(shape, data.shape)
    rho, S = er_shrinkwrap(op, rho0, np.asarray(m1.support(p1)) > 0.5, data, mask=mask, verbose=verbose, **(er or {}))
    p2, occ = from_er(rho, G, A, S=S)
    out = refine_free(p2, occ, data, G=G, A=A, shape=shape, dq=dq, mask=mask, verbose=verbose, **(nufft or {}))
    return out[0], out[1], dict(out[2], er=(rho, S))
