"""Load a PETRA III P10 (EH1/EH2) BCDI scan and build the bcdijax geometry from it.

P10 stores the frames in ``{root}/{sample}_{scan:05d}/{detector}/{sample}_{scan:05d}_master.h5`` (``entry/data/data_000001``) and the
motors and energy in ``{root}/{sample}_{scan:05d}/{sample}_{scan:05d}.fio``. It stores no detector calibration: distance, pixel
sizes and the direct-beam position (cch1, cch2, full-detector pixels) must be supplied (cdiutils: ``det_calib_params``).

``load_p10`` uses cdiutils' ``P10Loader`` when cdiutils (and silx) are installed, so frames, chip-gap mask, flat field and
alien mask are exactly what cdiutils produces; otherwise a built-in reader of the same two files is used (no chip-gap mask).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .diffractometers import P10
from .frames import direct_space_matrix
from .geometry import det_tilt_from_xu, linearize, make_params, make_scan, q_grid
from .scans import ScanSource, find_peak_src, load_source

ANGLES = {"EH1": dict(sample_outofplane_angle="om", sample_inplane_angle="phi", detector_outofplane_angle="del",
                      detector_inplane_angle="gam"),
          "EH2": dict(sample_outofplane_angle="samth", sample_inplane_angle=None, detector_outofplane_angle="e2_t02",
                      detector_inplane_angle=None)}


def parse_fio(path):
    """(parameters {name: float}, columns {name: 1-D array}) of a P10 .fio file."""
    params, names, rows, section = {}, [], [], None
    for line in Path(path).read_text(encoding="utf8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("%"):
            section = s[1:].strip().lower(); continue
        w = s.split()
        if section == "p" and "=" in w:
            k = w.index("="); 
            try: params[w[k - 1]] = float(w[k + 1])
            except (ValueError, IndexError): pass
        elif section == "d":
            if w[0] == "Col": names.append(w[2])
            else:
                try: rows.append([float(x) for x in w])
                except ValueError: pass
    arr = np.asarray(rows, float).reshape(len(rows), -1)
    return params, {n: arr[:, i] for i, n in enumerate(names) if i < arr.shape[1]}


KEY = "entry/data/data_000001"


def _paths(root, sample, scan, detector):
    d = Path(root) / f"{sample}_{scan:05d}"
    return d / detector / f"{sample}_{scan:05d}_master.h5", d / f"{sample}_{scan:05d}.fio"


def _angles(root, sample, scan, detector, hutch, use_cdiutils):
    """Motor angles (cdiutils canonical names; scanned motor = 1-D array) and energy (eV or None)."""
    if use_cdiutils:
        try:
            from cdiutils.io import Loader
            L = Loader.from_setup("p10", experiment_data_dir_path=str(root), scan=scan, sample_name=sample,
                                  detector_name=detector, hutch=hutch.lower())
            return L.load_motor_positions(), L.load_energy(), "cdiutils"
        except ImportError as e:
            warnings.warn(f"cdiutils not usable ({e}); angles read with the built-in .fio parser.", stacklevel=2)
    _, fio = _paths(root, sample, scan, detector)
    params, cols = parse_fio(fio)
    angles = {}
    for canon, name in ANGLES[hutch].items():
        angles[canon] = 0.0 if name is None else (cols[name] if name in cols else params.get(name, 0.0))
    return angles, params.get("fmbenergy"), "builtin"


def p10_source(root, sample, scan, *, detector="e4m", hutch="EH1"):
    hutch = hutch.upper(); path, _ = _paths(root, sample, scan, detector)
    return ScanSource("P10", path, KEY, detector, lambda uc: _angles(root, sample, scan, detector, hutch, uc), cfg=P10)


def find_peak(root, sample, scan, *, detector="e4m", chunk_mb=256.0, smooth=2.0):
    """Peak of a P10 scan found by streaming (see ``scans.find_peak_src``)."""
    return find_peak_src(p10_source(root, sample, scan, detector=detector), chunk_mb=chunk_mb, smooth=smooth)


def load_p10(root, sample, scan, *, detector="e4m", hutch="EH1", **kw):
    """Frames, bad-pixel mask, motor angles and energy of a P10 scan, reading ONLY the region you ask for.

    The detector is never loaded whole. Where cdiutils' loader reads the entire dataset whenever ``rocking_angle_binning`` is set
    (and whole frames when no ROI is given), this reader slices the HDF5 dataset (frames, rows, cols) on disk and bins afterwards.

    roi        (row0, row1, col0, col1) in full-detector pixels. None: the peak is found by streaming through the file
               (``find_peak``) and a ``roi_size`` = (rows, cols) window is centred on it.
    frames     (f0, f1) frame range. None: all frames, or ``max_frames`` frames centred on the rocking-curve maximum if given.
    flat_field 2-D array (full detector), multiplied after binning; alien_mask: 2-D (full detector) or 3-D (frames, rows, cols
               of the loaded window) array, True/1 = bad pixel.
    rocking_binning  integer factor: frames are summed, angles averaged.
    max_gb     refuse to load more than this many GB (float64) - reduce roi/frames instead.

    Returns dict: data (frames, rows, cols), bad (True = invalid), angles (canonical names, degrees), energy (eV or None),
    roi (row0, row1, col0, col1), frames (f0, f1), origin (row0, col0), source ("cdiutils": angles/energy/gap mask from cdiutils;
    "builtin": own .fio parser, no chip-gap mask), calib (None for P10: not stored), cfg.
    """
    return load_source(p10_source(root, sample, scan, detector=detector, hutch=hutch), **kw)


def crop_around_peak(scan, shape, *, method="max", smooth=1.0):
    """Crop a loaded scan to ``shape`` (frames, rows, cols) centred on the Bragg peak (index shape // 2 = the peak).

    The window is shifted to stay inside the loaded data. Updates ``data``, ``bad``, the rocking angle(s) and ``origin``.
    """
    from scipy.ndimage import gaussian_filter, center_of_mass
    data = np.where(scan["bad"], 0.0, scan["data"])
    sm = gaussian_filter(data, smooth) if smooth else data
    c = np.unravel_index(np.argmax(sm), sm.shape) if method == "max" else tuple(int(round(x)) for x in center_of_mass(np.clip(sm, 0, None)))
    sl = []
    for ax, (ci, n) in enumerate(zip(c, shape)):
        lo = int(np.clip(ci - n // 2, 0, data.shape[ax] - n)); sl.append(slice(lo, lo + n))
    n_frames = data.shape[0]
    out = dict(scan); sl_t = tuple(sl)
    out["data"], out["bad"] = scan["data"][sl_t], scan["bad"][sl_t]
    out["angles"] = {k: (v[sl[0]] if np.ndim(v) == 1 and len(v) == n_frames else v) for k, v in scan["angles"].items()}
    out["origin"] = (scan["origin"][0] + sl[1].start, scan["origin"][1] + sl[2].start)
    out["peak_in_crop"] = tuple(int(ci - s.start) for ci, s in zip(c, sl))
    return out


def build_geometry(scan, det_calib=None, *, cfg=None, energy=None, hkl=None):
    """bcdijax geometry from a loaded (and cropped) scan of any beamline (P10, ID01, NanoMAX, ...).

    det_calib: None -> the calibration stored in the file (ID01: ``scan['calib']``); cfg: None -> the beamline's own (``scan['cfg']``).
    det_calib: dict with cch1, cch2 (direct beam, FULL-detector pixels), pwidth1, pwidth2 (m), distance (m); optional
    tiltazimuth, tilt, detrot (degrees, xrayutilities/cdiutils convention). Returns a dict with the intensity ``I`` (frames, rows,
    cols), ``mask`` (True = valid), ``G`` (q at the centre voxel, 1/A), ``dq`` (q - G at every voxel), ``A`` (voxel matrix, A),
    plus cfg, params, scan, B.
    """
    det_calib = scan.get("calib") if det_calib is None else det_calib
    if det_calib is None:
        raise ValueError("This beamline stores no detector calibration: pass det_calib=dict(cch1, cch2, pwidth1, pwidth2, distance).")
    cfg = cfg or scan.get("cfg") or P10
    dc = dict(det_calib); dc.pop("outerangle_offset", None)
    E = energy if energy is not None else scan["energy"]
    if E is None:
        raise ValueError("No energy found in the file: pass energy=... (eV).")
    shape = scan["data"].shape
    r0, c0 = scan["origin"]
    tilt = det_tilt_from_xu(cfg, dc.pop("detrot", 0.0), dc.pop("tiltazimuth", 0.0), dc.pop("tilt", 0.0))
    p = make_params(cfg, E, dc["distance"], dc["pwidth1"], dc["pwidth2"], dc["cch1"], dc["cch2"],
                    roi=(r0, r0 + shape[1], c0, c0 + shape[2]), det_tilt=tilt)
    a = scan["angles"]
    om, phi, gam, dl = (a[k] for k in ("sample_outofplane_angle", "sample_inplane_angle", "detector_inplane_angle",
                                       "detector_outofplane_angle"))
    sc = make_scan(cfg, sample=[om, phi], detector=[gam, dl])
    q_c, B = linearize(cfg, p, sc, shape)
    G = jnp.asarray(q_c); dq = q_grid(cfg, p, sc, shape) - G
    A = direct_space_matrix(jnp.asarray(B), shape, unit="A")
    info = dict(cfg=cfg, params=p, scan=sc, B=B, G=G, dq=dq, A=A, shape=shape, I=jnp.asarray(scan["data"]),
                mask=jnp.asarray(~scan["bad"]), energy=E)
    info["d_spacing"] = float(2 * np.pi / np.linalg.norm(np.asarray(G)))
    if hkl is not None:
        info["lattice_parameter"] = info["d_spacing"] * float(np.sqrt(np.sum(np.square(hkl))))
    return info
