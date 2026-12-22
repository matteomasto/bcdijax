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


def _open(path):
    import h5py
    try:                                   # registers the bitshuffle/lz4 filters Eiger files use (pip install hdf5plugin)
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    return h5py.File(path, "r")


def _flagged(raw):
    """Eiger flags gap / saturated / bad pixels with the maximum integer value (or -1 for signed types)."""
    return raw < 0 if raw.dtype.kind == "i" else raw >= np.iinfo(raw.dtype).max


def _gap_mask(detector):
    """2-D chip-gap mask (True = bad) from cdiutils when available, else None."""
    try:
        from cdiutils.io import Loader
        return np.asarray(Loader.get_mask(detector_name=detector), bool)
    except Exception:
        return None


def find_peak(root, sample, scan, *, detector="e4m", chunk_mb=256.0, smooth=2.0):
    """Locate the Bragg peak by STREAMING through the frames in chunks (never more than ~``chunk_mb`` in memory).

    Returns dict: row, col (full-detector pixels of the maximum of the summed, smoothed image), frame (maximum of the rocking
    curve), n_frames, shape (ny, nx), image (summed detector image), profile (counts per frame).
    """
    from scipy.ndimage import gaussian_filter, median_filter
    path, _ = _paths(root, sample, scan, detector)
    gap = _gap_mask(detector)
    with _open(path) as f:
        ds = f[KEY]; n, ny, nx = ds.shape
        per = max(1, int(chunk_mb * 1e6 // (ny * nx * 4)))
        img = np.zeros((ny, nx)); prof = np.zeros(n)
        for f0 in range(0, n, per):
            raw = ds[f0:f0 + per]
            ch = np.where(_flagged(raw), 0, raw).astype(np.float32)
            if gap is not None and gap.shape == (ny, nx):
                ch[:, gap] = 0
            img += ch.sum(0); prof[f0:f0 + len(ch)] = ch.sum((1, 2))
    sm = gaussian_filter(median_filter(img, 3), smooth)               # the median filter removes hot pixels
    row, col = np.unravel_index(np.argmax(sm), sm.shape)
    return dict(row=int(row), col=int(col), frame=int(np.argmax(prof)), n_frames=n, shape=(ny, nx), image=img, profile=prof)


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


def load_p10(root, sample, scan, *, detector="e4m", hutch="EH1", roi=None, roi_size=(128, 128), frames=None, max_frames=None,
             flat_field=None, alien_mask=None, rocking_binning=None, use_cdiutils=True, max_gb=2.0, verbose=True):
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
    "builtin": own .fio parser, no chip-gap mask).
    """
    hutch = hutch.upper(); path, _ = _paths(root, sample, scan, detector)
    peak = None
    with _open(path) as f:
        n, ny, nx = f[KEY].shape
    if roi is None or (frames is None and max_frames and n > max_frames):
        peak = find_peak(root, sample, scan, detector=detector)
        if verbose:
            print(f"  peak found at frame {peak['frame']}, row {peak['row']}, col {peak['col']} (dataset {n} x {ny} x {nx})")
    if roi is None:
        rs, cs = min(roi_size[0], ny), min(roi_size[1], nx)
        r0 = int(np.clip(peak["row"] - rs // 2, 0, ny - rs)); c0 = int(np.clip(peak["col"] - cs // 2, 0, nx - cs))
        roi = (r0, r0 + rs, c0, c0 + cs)
    if frames is None:
        if max_frames and n > max_frames:
            a = int(np.clip(peak["frame"] - max_frames // 2, 0, n - max_frames)); frames = (a, a + max_frames)
        else:
            frames = (0, n)
    f0, f1 = frames; r0, r1, c0, c1 = roi
    gb = (f1 - f0) * (r1 - r0) * (c1 - c0) * 8 / 1e9
    if gb > max_gb:
        raise ValueError(f"Requested window {(f1 - f0, r1 - r0, c1 - c0)} would need {gb:.1f} GB (> max_gb={max_gb}). "
                         "Reduce roi / frames / max_frames (or raise max_gb).")
    with _open(path) as f:
        raw = f[KEY][f0:f1, r0:r1, c0:c1]                      # a hyperslab read: only this window leaves the disk
    bad = _flagged(raw)
    data = np.where(bad, 0, raw).astype(np.float64)
    gap = _gap_mask(detector) if use_cdiutils else None
    if gap is not None and gap.shape == (ny, nx):
        bad |= gap[r0:r1, c0:c1][None]
    if alien_mask is not None:
        am = np.load(alien_mask) if isinstance(alien_mask, (str, Path)) else np.asarray(alien_mask)
        bad |= (am[r0:r1, c0:c1][None] if am.ndim == 2 else am).astype(bool)
    angles, energy, source = _angles(root, sample, scan, detector, hutch, use_cdiutils)
    angles = {k: (np.asarray(v)[f0:f1] if np.ndim(v) == 1 and len(v) == n else v) for k, v in angles.items()}
    b = int(rocking_binning or 1)
    if b > 1:
        m = (data.shape[0] // b) * b
        data = data[:m].reshape(-1, b, *data.shape[1:]).sum(1)
        bad = bad[:m].reshape(-1, b, *bad.shape[1:]).any(1)
        angles = {k: (v[:m].reshape(-1, b).mean(1) if np.ndim(v) == 1 else v) for k, v in angles.items()}
    if flat_field is not None:
        ff = np.load(flat_field) if isinstance(flat_field, (str, Path)) else np.asarray(flat_field)
        data = data * ff[r0:r1, c0:c1][None]
    if verbose:
        print(f"  loaded window {data.shape} ({data.nbytes / 1e6:.0f} MB), frames {f0}:{f1}, roi {roi}, source={source}")
    return dict(data=data, bad=bad, angles=angles, energy=energy, roi=roi, frames=(f0, f1), origin=(r0, c0), source=source,
                hutch=hutch, peak=peak)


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


def build_geometry(scan, det_calib, *, cfg=P10, energy=None, hkl=None):
    """bcdijax geometry from a loaded (and cropped) P10 scan.

    det_calib: dict with cch1, cch2 (direct beam, FULL-detector pixels), pwidth1, pwidth2 (m), distance (m); optional
    tiltazimuth, tilt, detrot (degrees, xrayutilities/cdiutils convention). Returns a dict with the intensity ``I`` (frames, rows,
    cols), ``mask`` (True = valid), ``G`` (q at the centre voxel, 1/A), ``dq`` (q - G at every voxel), ``A`` (voxel matrix, A),
    plus cfg, params, scan, B.
    """
    dc = dict(det_calib); dc.pop("outerangle_offset", None)
    E = energy if energy is not None else scan["energy"]
    if E is None:
        raise ValueError("No energy in the .fio file: pass energy=... (eV).")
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
