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
* detector pixel (i, j) sits at distance*beam + (i-cch1)*pwidth1*dir0
  + (j-cch2)*pwidth2*dir1 (lab frame, all motors at zero). i, j and cch1/2 must
  refer to the same pixel frame (e.g. both ROI-local).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

HC_EV_ANGSTROM = 12398.419843320026  # h*c in eV * Angstrom

_AXES = {"x": 0, "y": 1, "z": 2}
# cdiutils CXI frame -> internal (XU-like) frame: x_cxi->y, y_cxi->z, z_cxi->x
_CXI_TO_LAB = {"x": "y", "y": "z", "z": "x"}


# --------------------------------------------------------------------------
# static description of the instrument (hashable, not differentiated)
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


def _cxi_str_to_lab(s: str) -> str:
    return _CXI_TO_LAB[s[0]] + s[1]


@dataclass(frozen=True)
class Diffractometer:
    """Static geometry of the instrument (circle order: outermost -> innermost)."""

    sample_circles: tuple[str, ...]
    detector_circles: tuple[str, ...]
    detector_axis0: str  # direction of increasing row index i
    detector_axis1: str  # direction of increasing column index j
    beam: str = "x+"
    name: str = "custom"

    def __post_init__(self):
        for s in (*self.sample_circles, *self.detector_circles, self.detector_axis0,
                  self.detector_axis1, self.beam):
            parse_circle(s)  # validate early

    @classmethod
    def from_cxi(cls, sample_circles, detector_circles, detector_axis0, detector_axis1,
                 beam: str = "z+", name: str = "custom") -> Diffractometer:
        """Build from cdiutils-style strings in the CXI convention."""
        return cls(
            tuple(map(_cxi_str_to_lab, sample_circles)),
            tuple(map(_cxi_str_to_lab, detector_circles)),
            _cxi_str_to_lab(detector_axis0),
            _cxi_str_to_lab(detector_axis1),
            _cxi_str_to_lab(beam),
            name,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sample_circles"] = list(d["sample_circles"])
        d["detector_circles"] = list(d["detector_circles"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Diffractometer:
        d = dict(d)
        d["sample_circles"] = tuple(d["sample_circles"])
        d["detector_circles"] = tuple(d["detector_circles"])
        return cls(**d)


# --------------------------------------------------------------------------
# differentiable parameters (pytrees) and scan angles
# --------------------------------------------------------------------------
class GeometryParams(NamedTuple):
    energy: jnp.ndarray            # eV
    distance: jnp.ndarray          # sample-detector distance (same unit as pwidth)
    pwidth1: jnp.ndarray           # pixel size along detector_axis0
    pwidth2: jnp.ndarray           # pixel size along detector_axis1
    cch1: jnp.ndarray              # direct-beam pixel along axis0 (same frame as i)
    cch2: jnp.ndarray              # direct-beam pixel along axis1 (same frame as j)
    det_tilt: jnp.ndarray          # (3,) small rotation vector [rad] of the detector plane
    sample_offsets: jnp.ndarray    # (n_sample_circles,) [deg] added to the motor values
    detector_offsets: jnp.ndarray  # (n_detector_circles,) [deg]
    q_ref: jnp.ndarray             # (3,) 1/Angstrom, subtracted from q (e.g. Bragg centre)


class ScanAngles(NamedTuple):
    sample: jnp.ndarray    # (n_frames, n_sample_circles) degrees
    detector: jnp.ndarray  # (n_frames, n_detector_circles) degrees


def make_params(cfg: Diffractometer, energy, distance, pwidth1, pwidth2, cch1, cch2, *,
                roi: Sequence[int] | None = None, det_tilt=None, q_ref=None) -> GeometryParams:
    """Assemble a GeometryParams. ``roi=(row0, row1, col0, col1)`` makes cch ROI-local."""
    f = lambda x: jnp.asarray(x, dtype=float)
    if roi is not None:
        cch1, cch2 = cch1 - roi[0], cch2 - roi[2]
    return GeometryParams(
        energy=f(energy), distance=f(distance), pwidth1=f(pwidth1), pwidth2=f(pwidth2),
        cch1=f(cch1), cch2=f(cch2),
        det_tilt=f(np.zeros(3) if det_tilt is None else det_tilt),
        sample_offsets=f(np.zeros(len(cfg.sample_circles))),
        detector_offsets=f(np.zeros(len(cfg.detector_circles))),
        q_ref=f(np.zeros(3) if q_ref is None else q_ref),
    )


def det_tilt_from_xu(cfg: Diffractometer, detrot=0.0, tiltazimuth=0.0, tilt=0.0) -> np.ndarray:
    """Rotation vector (rad) for ``make_params(det_tilt=...)`` from xrayutilities' / cdiutils' detector calibration angles.

    ``detrot``, ``tiltazimuth``, ``tilt`` in degrees as in ``init_area``. detrot: rotation about the primary beam, applied after the
    tilt; tilt: rotation by ``-tilt`` about the in-plane axis normal to the azimuth direction (azimuth from detector axis 0 towards
    axis 1). Verified against xrayutilities to 1e-15 1/A (tests/test_p10.py).
    """
    from scipy.spatial.transform import Rotation as Rot
    e1, e2, b = (np.asarray(direction_vector(x)) for x in (cfg.detector_axis0, cfg.detector_axis1, cfg.beam))
    a = np.radians(tiltazimuth)
    axis = -np.sin(a) * e1 + np.cos(a) * e2
    return (Rot.from_rotvec(np.radians(detrot) * b) * Rot.from_rotvec(-np.radians(tilt) * axis)).as_rotvec()


def make_scan(cfg: Diffractometer, sample: Sequence, detector: Sequence) -> ScanAngles:
    """Motor values in degrees, one entry per circle (outer->inner).

    Each entry is a scalar (motor not moving) or a (n_frames,) array (e.g. the
    rocking motor). Example (ID01): sample=[eta_array, phi], detector=[nu, delta].
    """
    if len(sample) != len(cfg.sample_circles) or len(detector) != len(cfg.detector_circles):
        raise ValueError("Need one angle entry per circle.")
    entries = [np.asarray(e, dtype=float) for e in (*sample, *detector)]
    lengths = {e.shape[0] for e in entries if e.ndim == 1}
    if len(lengths) > 1:
        raise ValueError(f"Inconsistent number of frames: {sorted(lengths)}")
    n = lengths.pop() if lengths else 1
    cols = [np.broadcast_to(e, (n,)) for e in entries]
    ns = len(sample)
    f = lambda x: jnp.asarray(np.stack(x, -1), dtype=float)
    return ScanAngles(f(cols[:ns]), f(cols[ns:]))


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


def _skew(v):
    z = jnp.zeros_like(v[0])
    return jnp.array([[z, -v[2], v[1]], [v[2], z, -v[0]], [-v[1], v[0], z]])


def q_at(cfg: Diffractometer, p: GeometryParams, scan: ScanAngles, n, i, j) -> jnp.ndarray:
    """q (1/Angstrom) at fractional frame n and detector pixel (i, j); broadcasting -> (..., 3)."""
    dt = p.distance.dtype
    n, i, j = jnp.broadcast_arrays(*(jnp.asarray(a, dtype=dt) for a in (n, i, j)))

    beam = jnp.asarray(direction_vector(cfg.beam), dtype=dt)
    dir0 = jnp.asarray(direction_vector(cfg.detector_axis0), dtype=dt)
    dir1 = jnp.asarray(direction_vector(cfg.detector_axis1), dtype=dt)

    # pixel position in the lab frame (all motors at zero)
    off = (i - p.cch1)[..., None] * p.pwidth1 * dir0 + (j - p.cch2)[..., None] * p.pwidth2 * dir1
    r_tilt = jax.scipy.linalg.expm(_skew(p.det_tilt))
    off = jnp.einsum("ab,...b->...a", r_tilt, off)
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


def q_grid(cfg, p, scan, shape: Sequence[int], stride: int = 1) -> jnp.ndarray:
    """q at every voxel of a (frames, rows, cols) grid -> (*shape/stride, 3).

    These are the target points of the DFT / NUFFT operators.
    """
    axes = [jnp.arange(0, s, stride, dtype=p.distance.dtype) for s in shape]
    N, I, J = jnp.meshgrid(*axes, indexing="ij")
    return q_at(cfg, p, scan, N, I, J)


def linearize(cfg, p, scan, shape: Sequence[int], method: str = "jacobian", stride: int | None = None):
    """Best linear map idx -> q around the centre voxel (shape // 2).

    Returns (q_centre, B) with  q(idx) ~= q_centre + B @ (idx - centre),
    B[a, b] = d q_a / d idx_b  (idx = (frame, row, col)).

    method "jacobian": exact tangent at the centre (jax.jacfwd).
    method "lstsq":    least-squares fit over the grid, as cdiutils does.
    """
    center = jnp.asarray([s // 2 for s in shape], dtype=p.distance.dtype)
    f = lambda idx: q_at(cfg, p, scan, idx[0], idx[1], idx[2])
    q_c = f(center)
    if method == "jacobian":
        B = jax.jacfwd(f)(center)
    elif method == "lstsq":
        stride = stride or max(1, min(shape) // 16)
        axes = [jnp.arange(0, s, stride, dtype=center.dtype) for s in shape]
        grid = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        dq = q_at(cfg, p, scan, grid[:, 0], grid[:, 1], grid[:, 2]) - q_c
        sol = jnp.linalg.lstsq(grid - center, dq)[0]
        B = sol.T
    else:
        raise ValueError("method must be 'jacobian' or 'lstsq'")
    return q_c, B
