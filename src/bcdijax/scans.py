"""Beamline-independent, ROI-first reading of BCDI rocking scans stored in HDF5.

A ``ScanSource`` says where a scan lives (file, dataset key), which detector it used and how to read its motors / energy /
calibration; ``load_source`` then reads ONLY the requested window (frames x rows x cols) with HDF5 hyperslabs. ``load_p10``,
``load_id01`` and ``load_nanomax`` build the right source. Nothing here ever loads a whole detector.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable

import numpy as np


def open_h5(path):
    import h5py
    try:                                   # registers the bitshuffle/lz4 filters Eiger files use (pip install hdf5plugin)
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    return h5py.File(path, "r")


def flagged(raw):
    """Eiger flags gap / saturated / bad pixels with the maximum integer value (or -1 for signed types)."""
    if raw.dtype.kind == "f":
        return ~np.isfinite(raw)
    return raw < 0 if raw.dtype.kind == "i" else raw >= np.iinfo(raw.dtype).max


def bad_pixels(raw, flag_saturated=True):
    """Invalid pixels: the integer maximum (Eiger, if ``flag_saturated``) and always NaN/inf in float frames."""
    if raw.dtype.kind == "f" or flag_saturated:
        return flagged(raw)
    return np.zeros(raw.shape, bool)


def gap_mask(detector):
    """2-D chip-gap mask (True = bad) from cdiutils when available, else None."""
    try:
        from cdiutils.io import Loader
        return np.asarray(Loader.get_mask(detector_name=detector), bool)
    except Exception:
        return None


@dataclass
class ScanSource:
    """Where a scan is and how to read its metadata.

    meta: callable(use_cdiutils) -> (angles {canonical name: scalar | 1-D array}, energy in eV or None, source label)
    calib: callable() -> detector-calibration dict (cch1, cch2, pwidth1, pwidth2, distance, ...) or None
    """
    name: str
    path: Path
    key: str
    detector: str
    meta: Callable
    calib: Callable = lambda: None
    cfg: object = None
    flag_saturated: bool = True
    extra: dict = field(default_factory=dict)


def find_peak_src(src, *, chunk_mb=256.0, smooth=2.0, use_cdiutils=True):
    """Locate the Bragg peak by STREAMING through the frames in chunks (never more than ~``chunk_mb`` in memory).

    Returns dict: row, col (full-detector pixels of the maximum of the summed, smoothed image), frame (maximum of the rocking
    curve), n_frames, shape (ny, nx), image (summed detector image), profile (counts per frame).
    """
    from scipy.ndimage import gaussian_filter, median_filter
    gap = gap_mask(src.detector) if use_cdiutils else None
    with open_h5(src.path) as f:
        ds = f[src.key]
        if ds.ndim != 3:
            raise ValueError(f"{src.key} has shape {ds.shape}; a rocking scan with (frames, rows, cols) is expected.")
        n, ny, nx = ds.shape
        per = max(1, int(chunk_mb * 1e6 // (ny * nx * 4)))
        img = np.zeros((ny, nx)); prof = np.zeros(n)
        for f0 in range(0, n, per):
            raw = ds[f0:f0 + per]
            ch = np.where(bad_pixels(raw, src.flag_saturated), 0, raw).astype(np.float32)
            if gap is not None and gap.shape == (ny, nx):
                ch[:, gap] = 0
            img += ch.sum(0); prof[f0:f0 + len(ch)] = ch.sum((1, 2))
    sm = gaussian_filter(median_filter(img, 3), smooth)               # the median filter removes hot pixels
    row, col = np.unravel_index(np.argmax(sm), sm.shape)
    return dict(row=int(row), col=int(col), frame=int(np.argmax(prof)), n_frames=n, shape=(ny, nx), image=img, profile=prof)


def load_source(src, *, roi=None, roi_size=(128, 128), frames=None, max_frames=None, flat_field=None, alien_mask=None,
                rocking_binning=None, use_cdiutils=True, max_gb=2.0, verbose=True):
    """Read a window of ``src``. See ``load_p10`` for the parameters; returns the same dict plus ``calib`` and ``cfg``."""
    with open_h5(src.path) as f:
        n, ny, nx = f[src.key].shape
    peak = None
    if roi is None or (frames is None and max_frames and n > max_frames):
        peak = find_peak_src(src, use_cdiutils=use_cdiutils)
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
    if not (0 <= r0 < r1 <= ny and 0 <= c0 < c1 <= nx and 0 <= f0 < f1 <= n):
        raise ValueError(f"roi {roi} / frames {frames} fall outside the dataset {(n, ny, nx)} (frames, rows, cols).")
    gb = (f1 - f0) * (r1 - r0) * (c1 - c0) * 8 / 1e9
    if gb > max_gb:
        raise ValueError(f"Requested window {(f1 - f0, r1 - r0, c1 - c0)} would need {gb:.1f} GB (> max_gb={max_gb}). "
                         "Reduce roi / frames / max_frames (or raise max_gb).")
    with open_h5(src.path) as f:
        raw = f[src.key][f0:f1, r0:r1, c0:c1]                  # a hyperslab read: only this window leaves the disk
    bad = bad_pixels(raw, src.flag_saturated)
    data = np.where(bad, 0, raw).astype(np.float64)
    gap = gap_mask(src.detector) if use_cdiutils else None
    if gap is not None and gap.shape == (ny, nx):
        bad |= gap[r0:r1, c0:c1][None]
    if alien_mask is not None:
        am = np.load(alien_mask) if isinstance(alien_mask, (str, Path)) else np.asarray(alien_mask)
        bad |= (am[r0:r1, c0:c1][None] if am.ndim == 2 else am).astype(bool)
    angles, energy, source = src.meta(use_cdiutils)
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
                beamline=src.name, peak=peak, calib=src.calib(), cfg=src.cfg)


def scanned_or_fixed(h5, positioner_group, names, n_frames, measurement_group=None):
    """Canonical-name -> motor value. A positioner that is an array is the scanned one; if every positioner is a scalar,
    the ``measurement`` counter of the same name (one value per frame) is used when it varies."""
    out = {}
    for canon, name in names.items():
        if name is None:
            out[canon] = 0.0; continue
        v = np.squeeze(h5[positioner_group + name][()]) if (positioner_group + name) in h5 else np.asarray(0.0)
        if v.ndim == 0 and measurement_group and (measurement_group + name) in h5:
            m = np.squeeze(h5[measurement_group + name][()])
            if m.ndim == 1 and len(m) == n_frames and np.ptp(m) > 0:
                v = m
        out[canon] = float(v) if v.ndim == 0 else v.astype(float)
    return out
