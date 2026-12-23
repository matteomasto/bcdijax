"""Differentiable scattering geometry for BCDI.

``q_at`` gives the momentum transfer q (1/Angstrom, including 2*pi) of every
(frame, detector row, detector column) voxel of a rocking scan from the usual
experimental parameters. Everything is plain JAX: jit-able, vmap-able and
differentiable with respect to any parameter (distance, beam centre, angle
offsets, detector tilt, Bragg reference q, ...).

Conventions (the xrayutilities / cdiutils internal "XU" frame)
--------------------------------------------------------------
* lab frame: x along the beam, y outboard (horizontal, perpendicular to the
  beam), z vertical up.
* a circle is a string such as "y-": rotation about the lab axis y, sense given
  by the sign (right-hand rule about +/- axis).
* circles are listed from the OUTERMOST to the INNERMOST one:
  R = R_outer(a1) @ ... @ R_inner(an), applied to column vectors.
* q is returned in the sample frame at zero sample angles:
  q = Rs^T (kf - ki), |ki| = |kf| = 2*pi/lambda.
* the instrument is described by a cdiutils ``Geometry`` (CXI or XU strings);
  circles are converted to the XU frame above with cdiutils' own ``cxi_to_xu``.
  Motor values and detector calibration are the differentiable inputs.
* detector pixel (i, j) sits at distance*beam + (i-cch1)*pwidth1*dir0
  + (j-cch2)*pwidth2*dir1 (lab frame, all motors at zero). i, j and cch1/2 must
  refer to the same pixel frame (e.g. both ROI-local).
"""
from __future__ import annotations

import copy
from typing import NamedTuple
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from cdiutils.geometry import Geometry

from .frames import direct_space_matrix

HC_EV_ANGSTROM = 12398.419843320026  # h*c in eV * Angstrom

_AXES = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------
# static description of the instrument (from cdiutils, not differentiated)
# --------------------------------------------------------------------------
def parse_circle(s: str) -> tuple[int, float]:
    """'y-' -> (1, -1.0)."""
    if len(s) != 2 or s[0] not in _AXES or s[1] not in "+-":
        raise ValueError(f"Invalid axis/circle string {s!r}; expected e.g. 'x+', 'y-', 'z+'.")
    return _AXES[s[0]], (1.0 if s[1] == "+" else -1.0)


def direction_vector(s: str) -> np.ndarray:
    axis, sign = parse_circle(s)
    v = np.zeros(3)
    v[axis] = sign
    return v


def to_xu(geometry: Geometry) -> Geometry:
    """The geometry in the XU convention. A copy: ``Geometry.cxi_to_xu`` works in place."""
    if not geometry.is_cxi:
        return geometry
    geometry = copy.deepcopy(geometry)
    geometry.cxi_to_xu()
    return geometry


# --------------------------------------------------------------------------
# differentiable parameters (pytrees)
# --------------------------------------------------------------------------
class GeometryParams(NamedTuple):
    """Every continuous quantity of the experiment; names follow cdiutils' ``det_calib_params``."""

    energy: jnp.ndarray            # eV
    distance: jnp.ndarray          # sample-detector distance (same unit as pwidth)
    pwidth1: jnp.ndarray           # pixel size along detector axis 0 (rows)
    pwidth2: jnp.ndarray           # pixel size along detector axis 1 (columns)
    cch1: jnp.ndarray              # direct-beam pixel along axis 0 (same frame as i)
    cch2: jnp.ndarray              # direct-beam pixel along axis 1 (same frame as j)
    tiltazimuth: jnp.ndarray       # [deg] xrayutilities / cdiutils detector angles
    tilt: jnp.ndarray              # [deg]
    detrot: jnp.ndarray            # [deg]
    sample_offsets: jnp.ndarray    # (2,) [deg] added to (out-of-plane, in-plane) sample angles
    detector_offsets: jnp.ndarray  # (2,) [deg] added to (in-plane, out-of-plane) detector angles
    q_ref: jnp.ndarray             # (3,) 1/Angstrom, subtracted from q


class ScanAngles(NamedTuple):
    sample: jnp.ndarray    # (n_frames, 2) degrees: out-of-plane, in-plane (outer -> inner circle)
    detector: jnp.ndarray  # (n_frames, 2) degrees: in-plane, out-of-plane (outer -> inner circle)


def make_params(det_calib, energy, *, roi: Sequence[int] | None = None, q_ref=None) -> GeometryParams:
    """GeometryParams from cdiutils ``det_calib_params`` and the energy in eV.

    ``roi=(row0, row1, col0, col1)`` makes cch1/cch2 ROI-local. Inputs may be JAX tracers.
    """
    f = lambda x: jnp.asarray(x, dtype=float)
    cch1, cch2 = det_calib["cch1"], det_calib["cch2"]
    if roi is not None:
        cch1, cch2 = cch1 - roi[0], cch2 - roi[2]
    return GeometryParams(
        energy=f(energy), distance=f(det_calib["distance"]),
        pwidth1=f(det_calib["pwidth1"]), pwidth2=f(det_calib["pwidth2"]), cch1=f(cch1), cch2=f(cch2),
        tiltazimuth=f(det_calib.get("tiltazimuth", 0.0)), tilt=f(det_calib.get("tilt", 0.0)),
        detrot=f(det_calib.get("detrot", 0.0)),
        sample_offsets=f(np.zeros(2)), detector_offsets=f(np.zeros(2)),
        q_ref=f(np.zeros(3) if q_ref is None else q_ref),
    )


def make_scan(angles) -> ScanAngles:
    """ScanAngles from a cdiutils angle dict (``Loader.load_motor_positions``): scalars or (n_frames,) arrays, degrees."""
    f = lambda x: jnp.asarray(x, dtype=float)

    def stack(*names):
        return [f(angles[name]) for name in names]

    entries = stack("sample_outofplane_angle", "sample_inplane_angle", "detector_inplane_angle",
                    "detector_outofplane_angle")
    lengths = {e.shape[0] for e in entries if e.ndim == 1}
    if len(lengths) > 1:
        raise ValueError(f"Inconsistent number of frames: {sorted(lengths)}")
    n = lengths.pop() if lengths else 1
    cols = [jnp.broadcast_to(e, (n,)) for e in entries]
    return ScanAngles(jnp.stack(cols[:2], -1), jnp.stack(cols[2:], -1))


# --------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------
def rotation_matrix(axis: int, angle) -> jnp.ndarray:
    """Right-handed rotation about lab axis `axis` (0,1,2); angle [rad], any shape -> (...,3,3)."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    zero, one = jnp.zeros_like(c), jnp.ones_like(c)
    if axis == 0:
        rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    elif axis == 1:
        rows = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
    else:
        rows = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return jnp.stack([jnp.stack(r, -1) for r in rows], -2)


def circle_chain(circles: Sequence[str], angles) -> jnp.ndarray:
    """R_outer(a_1) @ ... @ R_inner(a_n); angles [rad] shape (..., n) -> (...,3,3)."""
    R = jnp.broadcast_to(jnp.eye(3, dtype=angles.dtype), angles.shape[:-1] + (3, 3))
    for k, circle in enumerate(circles):
        axis, sign = parse_circle(circle)
        R = R @ rotation_matrix(axis, sign * angles[..., k])
    return R


def _angles_at(table: jnp.ndarray, n) -> jnp.ndarray:
    """Motor values (deg) at fractional frame index n (piecewise-linear, differentiable in n)."""
    idx = jnp.arange(table.shape[0], dtype=table.dtype)
    return jnp.stack([jnp.interp(n, idx, table[:, c]) for c in range(table.shape[1])], -1)


def _rotate_about(axis, angle):
    """Rodrigues rotation matrix about a unit vector; smooth at angle = 0."""
    x, y, z = axis
    zero = jnp.zeros_like(x)
    K = jnp.array([[zero, -z, y], [z, zero, -x], [-y, x, zero]])
    return jnp.eye(3, dtype=K.dtype) + jnp.sin(angle) * K + (1.0 - jnp.cos(angle)) * (K @ K)


def detector_rotation(p: GeometryParams, e1, e2, beam) -> jnp.ndarray:
    """xrayutilities' detector calibration angles as a rotation of the pixel offsets.

    tilt: rotation by ``-tilt`` about the in-plane axis normal to the azimuth direction
    (azimuth from detector axis 0 towards axis 1); detrot: rotation about the primary beam,
    applied after the tilt.
    """
    a = jnp.deg2rad(p.tiltazimuth)
    axis = -jnp.sin(a) * e1 + jnp.cos(a) * e2
    return _rotate_about(beam, jnp.deg2rad(p.detrot)) @ _rotate_about(axis, -jnp.deg2rad(p.tilt))


def q_at(geometry: Geometry, p: GeometryParams, scan: ScanAngles, n, i, j) -> jnp.ndarray:
    """q (1/Angstrom) at fractional frame n and detector pixel (i, j); broadcasting -> (..., 3)."""
    dt = p.distance.dtype
    n, i, j = jnp.broadcast_arrays(*(jnp.asarray(a, dtype=dt) for a in (n, i, j)))

    cfg = to_xu(geometry)
    if not np.allclose(cfg.beam_direction, [1, 0, 0]):
        raise ValueError("only a beam along +x (XU) is supported")
    beam = jnp.asarray([1.0, 0.0, 0.0], dtype=dt)
    dir0 = jnp.asarray(direction_vector(cfg.detector_axis0_orientation), dtype=dt)
    dir1 = jnp.asarray(direction_vector(cfg.detector_axis1_orientation), dtype=dt)

    # pixel position in the lab frame (all motors at zero)
    off = (i - p.cch1)[..., None] * p.pwidth1 * dir0 + (j - p.cch2)[..., None] * p.pwidth2 * dir1
    off = jnp.einsum("ab,...b->...a", detector_rotation(p, dir0, dir1, beam), off)
    pix = p.distance * beam + off
    kf_dir = pix / jnp.linalg.norm(pix, axis=-1, keepdims=True)

    # motors
    ang_s = jnp.deg2rad(_angles_at(scan.sample, n) + p.sample_offsets)
    ang_d = jnp.deg2rad(_angles_at(scan.detector, n) + p.detector_offsets)
    R_s = circle_chain(cfg.sample_circles, ang_s)
    R_d = circle_chain(cfg.detector_circles, ang_d)

    k = 2.0 * jnp.pi * p.energy / HC_EV_ANGSTROM  # 2*pi/lambda
    q_lab = k * (jnp.einsum("...ab,...b->...a", R_d, kf_dir) - beam)
    q_sample = jnp.einsum("...ba,...b->...a", R_s, q_lab)  # R_s^T q_lab
    return q_sample - p.q_ref


def q_grid(geometry, p, scan, shape: Sequence[int], stride: int = 1) -> jnp.ndarray:
    """q at every voxel of a (frames, rows, cols) grid -> (*shape/stride, 3).

    These are the target points of the DFT / NUFFT operators.
    """
    axes = [jnp.arange(0, s, stride, dtype=p.distance.dtype) for s in shape]
    N, I, J = jnp.meshgrid(*axes, indexing="ij")
    return q_at(geometry, p, scan, N, I, J)


def linearize(geometry, p, scan, shape: Sequence[int], method: str = "jacobian", stride: int | None = None):
    """Best linear map idx -> q around the centre voxel (shape // 2).

    Returns (q_centre, B) with  q(idx) ~= q_centre + B @ (idx - centre),
    B[a, b] = d q_a / d idx_b  (idx = (frame, row, col)).

    method "jacobian": exact tangent at the centre (jax.jacfwd).
    method "lstsq":    least-squares fit over the grid, as cdiutils does.
    """
    center = jnp.asarray([s // 2 for s in shape], dtype=p.distance.dtype)
    f = lambda idx: q_at(geometry, p, scan, idx[0], idx[1], idx[2])
    q_c = f(center)
    if method == "jacobian":
        B = jax.jacfwd(f)(center)
    elif method == "lstsq":
        stride = stride or max(1, min(shape) // 16)
        axes = [jnp.arange(0, s, stride, dtype=center.dtype) for s in shape]
        grid = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        dq = q_at(geometry, p, scan, grid[:, 0], grid[:, 1], grid[:, 2]) - q_c
        sol = jnp.linalg.lstsq(grid - center, dq)[0]
        B = sol.T
    else:
        raise ValueError("method must be 'jacobian' or 'lstsq'")
    return q_c, B


def geometry_arrays(geometry: Geometry, params: GeometryParams, scan: ScanAngles, shape: Sequence[int],
                    method: str = "jacobian"):
    """(G, dq, A, B) for a (frames, rows, cols) window: what ``BraggModel`` needs.

    Differentiable with respect to every leaf of ``params`` and ``scan``.
    G: q at voxel shape // 2; dq = q - G at every voxel (1/A); A: voxel matrix (A); B: d q / d idx.
    """
    G, B = linearize(geometry, params, scan, shape, method=method)
    dq = q_grid(geometry, params, scan, shape) - G
    A = direct_space_matrix(B, shape, unit="A")
    return G, dq, A, B
