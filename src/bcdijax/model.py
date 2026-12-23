"""Forward model: ObjectParams -> predicted intensity, with a selectable operator.

modes
  "fft"          padded FFT on the FFT-stage grid (phase model, positions on the lattice)
  "phase"        type-2 NUFFT at the exact measured q (phase model, positions on the lattice)
  "displacement" type-3 NUFFT: voxels moved by u along G, exact q. The correct kinematic sum.
"""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp

from .object import ObjectParams, density, displaced_positions, occupancy_support, positions0, soft_support
from .operators import FFTOperator, NUFFT3Operator, NUFFTOperator

MODES = ("fft", "phase", "displacement")


class BraggModel:
    def __init__(self, obj_shape, A, G, *, mode="fft", data_shape=None, dq=None,
                 eps=1e-6, softness=None, check=True, occupancy=1, band=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not jax.config.jax_enable_x64:
            warnings.warn("jax_enable_x64 is off: the object and NUFFTs run in float32, which limits the NUFFT accuracy "
                          "(eps ~ 1e-6) and float64 inputs are silently truncated. Call bcdijax.enable_x64() (or "
                          "jax.config.update('jax_enable_x64', True)) before building any array.", stacklevel=2)
        self.mode, self.occupancy, self.A = mode, int(occupancy), jnp.asarray(A)
        self.band = band            # {"base": 0/1 array, "free": bool array}: support = base + free * sigmoid(params.occ)
        self.G = jnp.asarray(G)
        self.r0 = positions0(A, obj_shape)
        # support edge width (Angstrom). Default 0.25 voxel: a sigmoid of scale w has a 10-90% width of
        # 4.4 w, so one voxel smears the particle (measured amplitude misfit 29% vs 8% at 0.25 voxel);
        # much below 0.1 voxel the support has almost no gradient towards the planes.
        # a model choice, not a physical parameter: no geometry gradient through it (and no float(): A may be traced)
        if softness is None:
            softness = 0.25 * jax.lax.stop_gradient(jnp.linalg.norm(self.A, axis=0).mean())
        self.softness = softness
        if mode == "fft":
            if data_shape is None:
                raise ValueError("mode 'fft' needs data_shape")
            self.op = FFTOperator(obj_shape, data_shape)
        elif dq is None:
            raise ValueError(f"mode '{mode}' needs dq (q - q_ref at every pixel, (..., 3))")
        elif mode == "phase":
            self.op = NUFFTOperator(obj_shape, dq, A, eps=eps, check=check)
        else:
            self.op = NUFFT3Operator(dq, eps=eps)
        self.data_shape = self.op.data_shape

    def support(self, p: ObjectParams):
        if self.band is not None:
            return self.band["base"] + self.band["free"] * jax.nn.sigmoid(p.occ)
        if self.occupancy > 1:                     # sub-voxel volume fraction; softness = width of each sub-sample
            return occupancy_support(p, self.r0, self.A, self.softness, self.occupancy)
        return soft_support(p, self.r0, self.softness)

    def amplitude(self, p: ObjectParams):
        rho = density(p, self.G, self.r0, self.softness, S=self.support(p))
        if self.mode == "displacement":
            return self.op.forward(rho, displaced_positions(p, self.G, self.r0))
        return self.op.forward(rho)

    def intensity(self, p: ObjectParams):
        return jnp.exp(2.0 * p.log_scale) * jnp.abs(self.amplitude(p)) ** 2

    __call__ = intensity
