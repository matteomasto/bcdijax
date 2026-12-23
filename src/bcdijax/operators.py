"""Kinematic forward operators: object (complex) -> diffraction amplitude.

All operators compute the same physical sum on a grid of real-space step
vectors A (columns = array axes, in Angstrom), with the object centred on voxel
N//2 of each axis:

    amp(q) = sum_m  rho[m] * exp(-i q . r_m),    r_m = A @ (m - N//2)

and share one interface (``forward``, ``adjoint``, ``obj_shape``, ``data_shape``),
so a solver does not need to know which one it is using.

* ``FFTOperator``  : zero-pad (object centred) + FFT. Data on the FFT-stage grid
                     q_k = q_c + B (k - M//2); A = direct_space_matrix(B, data_shape).
* ``DFTOperator``  : the same result from rectangular DFT matrices, no padding.
                     Slower than the FFT on GPU, but exact on any (separable) grid.
* ``NUFFT3Operator``: type-3 NUFFT: sources at ARBITRARY positions (e.g. voxel + displacement
                     along G) AND arbitrary q points. The exact kinematic sum for a strained object.
* ``NUFFTOperator``: amplitudes at ARBITRARY q points (e.g. the measured q of every
                     voxel) for an object on an arbitrary grid A (e.g. orthonormal
                     lab frame). Needs ``pip install bcdijax[nufft]``.

``adjoint`` is the conjugate transpose (not an inverse).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def nufft_points(dq, A):
    """NUFFT coordinates x = A^T dq (array-index units); returns (x, max|x|).

    dq in 1/Angstrom, A in Angstrom. A NUFFT needs |x| <= pi on every axis: this is
    the sampling condition of the object grid relative to the measured q extent.
    """
    x = jnp.einsum("ab,...a->...b", jnp.asarray(A), jnp.asarray(dq))
    return x, jnp.max(jnp.abs(x))


class Operator:
    obj_shape: tuple[int, ...]
    data_shape: tuple[int, ...]

    def forward(self, obj):
        raise NotImplementedError

    def adjoint(self, amp):
        raise NotImplementedError

    def __call__(self, obj):
        return self.forward(obj)


def _offsets(obj_shape, data_shape):
    """Index of the object's voxel 0 inside the data-sized grid (object centre on N//2)."""
    off = tuple(m // 2 - n // 2 for n, m in zip(obj_shape, data_shape))
    if any(o < 0 for o in off):
        raise ValueError(f"data_shape {tuple(data_shape)} must be >= obj_shape {tuple(obj_shape)}")
    return off


class FFTOperator(Operator):
    def __init__(self, obj_shape: Sequence[int], data_shape: Sequence[int]):
        self.obj_shape, self.data_shape = tuple(obj_shape), tuple(data_shape)
        self._off = _offsets(self.obj_shape, self.data_shape)

    def forward(self, obj):
        pad = [(o, m - n - o) for o, n, m in zip(self._off, self.obj_shape, self.data_shape)]
        x = jnp.pad(obj, pad)
        return jnp.fft.fftshift(jnp.fft.fftn(jnp.fft.ifftshift(x)))

    def adjoint(self, amp):
        size = math.prod(self.data_shape)
        x = jnp.fft.fftshift(jnp.fft.ifftn(jnp.fft.ifftshift(amp))) * size
        return x[tuple(slice(o, o + n) for o, n in zip(self._off, self.obj_shape))]


class DFTOperator(Operator):
    """Separable rectangular DFT matrices W_a (M_a x N_a); same output as FFTOperator."""

    def __init__(self, obj_shape: Sequence[int], data_shape: Sequence[int], *,
                 dtype=None, precision=lax.Precision.HIGHEST):
        self.obj_shape, self.data_shape = tuple(obj_shape), tuple(data_shape)
        off = _offsets(self.obj_shape, self.data_shape)
        dtype = dtype or jnp.asarray(0j).dtype
        self._precision = precision
        self._W = []
        for n, m, o in zip(self.obj_shape, self.data_shape, off):
            k = np.arange(m)[:, None] - m // 2        # centred frequency index
            mu = np.arange(n)[None, :] + o - m // 2   # centred position index on the data grid
            phase = (-2j * np.pi / m) * ((k * mu) % m)  # reduced mod M: exact phases in float32 too
            self._W.append(jnp.asarray(np.exp(phase), dtype=dtype))

    def forward(self, obj):
        W0, W1, W2 = self._W
        p = self._precision
        x = jnp.einsum("ai,ijk->ajk", W0, obj, precision=p)
        x = jnp.einsum("bj,ajk->abk", W1, x, precision=p)
        return jnp.einsum("ck,abk->abc", W2, x, precision=p)

    def adjoint(self, amp):
        W0, W1, W2 = self._W
        p = self._precision
        y = jnp.einsum("ai,abc->ibc", W0.conj(), amp, precision=p)
        y = jnp.einsum("bj,ibc->ijc", W1.conj(), y, precision=p)
        return jnp.einsum("ck,ijc->ijk", W2.conj(), y, precision=p)


class NUFFTOperator(Operator):
    """Type-2 NUFFT (object grid -> arbitrary q points) via jax-finufft.

    dq:  (..., 3) q points in 1/Angstrom, relative to the object's reference (q - q_ref).
    A:   (3, 3) object-grid step vectors in Angstrom (orthonormal: diag(voxel sizes)).
    eps: requested relative accuracy of the NUFFT (1e-4 .. 1e-6 is plenty for noisy BCDI data).
    """

    def __init__(self, obj_shape: Sequence[int], dq, A, eps: float = 1e-6, check: bool = True):
        self.obj_shape = tuple(obj_shape)
        dq = jnp.asarray(dq)
        self.data_shape = tuple(dq.shape[:-1])
        x, xmax = nufft_points(dq, A)
        # under jax.grad / jit the q points are tracers and cannot be inspected
        if check and not isinstance(xmax, jax.core.Tracer) and float(xmax) > math.pi * (1 + 1e-9):
            raise ValueError(
                f"max|x| = {float(xmax):.3f} > pi: the object grid is too coarse for the measured "
                "q extent. Use smaller voxels (A) or crop the q range.")
        self.max_x = xmax
        self._pts = tuple(x[..., a].reshape(-1) for a in range(3))
        self._cdt = jnp.promote_types(x.dtype, jnp.complex64)
        self.eps = eps

    @staticmethod
    def _finufft():
        try:
            import jax_finufft
        except ImportError as e:  # pragma: no cover
            raise ImportError("NUFFTOperator needs jax-finufft: pip install 'bcdijax[nufft]'") from e
        return jax_finufft

    def forward(self, obj):
        c = self._finufft().nufft2(jnp.asarray(obj, dtype=self._cdt), *self._pts, iflag=-1, eps=self.eps)
        return c.reshape(self.data_shape)

    def adjoint(self, amp):
        c = jnp.asarray(amp, dtype=self._cdt).reshape(-1)
        return self._finufft().nufft1(self.obj_shape, c, *self._pts, iflag=1, eps=self.eps)


class NUFFT3Operator:
    """Type-3 NUFFT: amp(dq_k) = sum_m rho_m exp(-i dq_k . pos_m), both sets non-uniform.

    dq: (..., 3) q points (1/Angstrom, relative to the reference); pos: (M, 3) source
    positions in Angstrom, passed at call time so that they can be optimised (differentiable).
    Cost grows with the product of the position range and the q range (no grid, no
    sampling condition). eps is the requested relative accuracy.
    """

    def __init__(self, dq, eps: float = 1e-6):
        dq = jnp.asarray(dq)
        self.data_shape = tuple(dq.shape[:-1])
        self._s = tuple(dq[..., a].reshape(-1) for a in range(3))
        self._cdt = jnp.promote_types(dq.dtype, jnp.complex64)
        self.eps = eps

    def forward(self, rho, pos):
        c = jnp.asarray(rho, dtype=self._cdt).reshape(-1)
        pos = jnp.asarray(pos).reshape(-1, 3)
        out = NUFFTOperator._finufft().nufft3(
            c, pos[:, 0], pos[:, 1], pos[:, 2], *self._s, iflag=-1, eps=self.eps)
        return out.reshape(self.data_shape)

    __call__ = forward
