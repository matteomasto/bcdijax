"""Stage 2 (classical): error reduction + shrinkwrap on the FFT grid, starting from the stage-1 solution.

PyNX's ER / SupportUpdate operators (pynx.cdi) implement the same two steps; PyNX needs OpenCL or CUDA, so they are
written here in JAX/numpy to run anywhere. Same parameters: ``tau`` = SupportUpdate(threshold_relative),
``sigma`` = SupportUpdate(smooth_width) (voxels, run from sigma[0] down to sigma[1]).

    ER:         rho <- S . F^-1[ sqrt(I) F rho / |F rho| ]          (Fourier modulus, then real-space support)
    shrinkwrap: S   <- gaussian(|rho|, sigma) > tau . max(...)      (every ``er_per_cycle`` iterations)

ER can only keep or shrink a support (it zeroes everything outside), so start from a LOOSE one:
``dilate`` voxels around the stage-1 support.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from scipy.ndimage import binary_dilation, gaussian_filter

from .loss import prepare_data


def er_step(op, rho, S, amp_data, mask=None):
    A = op.forward(rho)
    mod = jnp.abs(A)
    new = jnp.where(mod > 0, amp_data * A / jnp.maximum(mod, 1e-30), A)
    if mask is not None:
        new = jnp.where(mask, new, A)
    return op.adjoint(new) / float(np.prod(op.data_shape)) * S


def er_shrinkwrap(op, rho0, S0, data, *, mask=None, cycles=20, er_per_cycle=25, tau=0.2, sigma=(1.5, 0.5),
                  dilate=2, verbose=True):
    """Returns (rho, S) with S a float 0/1 array. ``op`` is an FFTOperator, rho0 the complex stage-1 object at the
    data scale (|F rho0| ~ sqrt(data)), S0 the stage-1 support (bool)."""
    data, mask = prepare_data(data, mask)
    amp = jnp.sqrt(data)
    rdt = jnp.asarray(rho0).real.dtype
    S = np.asarray(S0, bool)
    if dilate:
        S = binary_dilation(S, iterations=dilate)
    rho = jnp.asarray(rho0) * jnp.asarray(S, rho0.dtype if hasattr(rho0, "dtype") else float)
    sig = np.geomspace(sigma[0], sigma[1], cycles)
    for c in range(cycles):
        Sj = jnp.asarray(S, rdt)
        for _ in range(er_per_cycle):
            rho = er_step(op, rho, Sj, amp, mask)
        m = gaussian_filter(np.abs(np.asarray(rho)), sig[c])
        S = m > tau * m.max()
        if not S.any() or not np.isfinite(m.max()) or m.max() == 0:
            raise ValueError(f"shrinkwrap support is empty after cycle {c} (start object is empty/NaN, or tau={tau} is too high): "
                             "check the stage-1 solution.")
        if verbose and (c % 5 == 0 or c == cycles - 1):
            err = float(jnp.linalg.norm(jnp.abs(op.forward(rho)) - amp) / jnp.linalg.norm(amp))
            print(f"  cycle {c:2d} sigma {sig[c]:.2f}: support {int(S.sum())} voxels, modulus error {err:.4f}")
    Sj = jnp.asarray(S, rdt)
    for _ in range(er_per_cycle):
        rho = er_step(op, rho, Sj, amp, mask)
    return rho, S.astype(float)
