"""Experimental data, geometry and metadata, all read through cdiutils.

``load_scan`` asks a cdiutils ``Loader`` for the frames, motor angles, energy,
detector calibration and chip-gap mask, and a cdiutils ``Geometry`` for the
diffractometer. ``crop_around_peak`` and ``build_geometry`` turn that into the
arrays the JAX models need. Everything differentiable lives in ``geometry.py``.
"""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from cdiutils.geometry import Geometry
from cdiutils.io import Loader, P10Loader
from cdiutils.utils import bin_along_axis

from .geometry import geometry_arrays, make_params, make_scan

ROCKING = ("sample_outofplane_angle", "sample_inplane_angle")


def make_loader(beamline_setup, **loader_kwargs):
    """``cdiutils.io.Loader.from_setup``, without its P10 EH2 side effect.

    cdiutils 0.2.1 writes the EH2 motor names into the CLASS dictionary of
    ``P10Loader``, so a later EH1 loader would read the EH2 motors. Here each
    loader gets its own copy and the class is restored.
    """
    saved = dict(P10Loader.angle_names)
    try:
        loader = Loader.from_setup(beamline_setup, **loader_kwargs)
        if isinstance(loader, P10Loader):
            loader.angle_names = dict(loader.angle_names)
    finally:
        P10Loader.angle_names.clear()
        P10Loader.angle_names.update(saved)
    return loader


def _angles(loader):
    """All motor positions of the scan (scanned motor: 1-D array) and the number of frames."""
    angles = {k: np.squeeze(np.asarray(v, float)) for k, v in loader.load_motor_positions().items()}
    scanned = [k for k in ROCKING if angles[k].ndim == 1]
    if not scanned:
        raise ValueError("cdiutils returned no scanned sample motor: is this a rocking scan?")
    return angles, len(angles[scanned[0]])


def _saturated(raw, detector):
    """Pixels to reject: NaN/inf, negative integers, and the integer maximum on Eiger detectors."""
    if raw.dtype.kind == "f":
        return ~np.isfinite(raw)
    if not str(detector).lower().startswith(("eiger", "e4m", "e2500", "e9m")):
        return np.zeros(raw.shape, bool)
    # P10Loader multiplies by an int64 mask, which loses the file's uint32 dtype.
    top = np.iinfo(raw.dtype).max if raw.dtype.kind == "u" else np.iinfo(np.uint32).max
    return (raw < 0) | (raw >= top)


def _gap_mask(loader, shape, r, c):
    """2-D chip-gap mask (True = bad) of the window, from cdiutils."""
    try:
        full = np.asarray(loader.get_mask(detector_name=loader.detector_name), bool)
    except ValueError:
        warnings.warn(f"cdiutils has no mask for detector {loader.detector_name!r}: pass alien_mask.", stacklevel=3)
        return np.zeros((r.stop - r.start, c.stop - c.start), bool)
    if full.shape != shape:
        warnings.warn(f"cdiutils mask {full.shape} does not match the frames {shape}: not applied.", stacklevel=3)
        return np.zeros((r.stop - r.start, c.stop - c.start), bool)
    return full[r, c]


def find_peak(loader, *, chunk=16, smooth=2.0):
    """Bragg peak found by reading ``chunk`` frames at a time through the cdiutils loader.

    Returns dict: row, col (full-detector pixels), frame (rocking-curve maximum), shape (frames, rows, cols).
    """
    from scipy.ndimage import gaussian_filter, median_filter

    _, n = _angles(loader)
    image, profile = 0.0, np.zeros(n)
    for f0 in range(0, n, chunk):
        f1 = min(f0 + chunk, n)
        raw = loader.load_detector_data(roi=(slice(f0, f1), slice(None), slice(None)))
        frames = np.where(_saturated(raw, loader.detector_name), 0, raw).astype(np.float32)
        image = image + frames.sum(0)
        profile[f0:f1] = frames.sum((1, 2))
    row, col = np.unravel_index(np.argmax(gaussian_filter(median_filter(image, 3), smooth)), image.shape)
    return dict(row=int(row), col=int(col), frame=int(np.argmax(profile)), shape=(n, *image.shape))


def load_scan(beamline_setup, *, roi=None, roi_size=(128, 128), frames=None, max_frames=None, rocking_binning=None,
              energy=None, det_calib=None, sample_orientation=None, max_gb=2.0, verbose=True, **loader_kwargs):
    """Read one rocking scan with cdiutils.

    beamline_setup  any cdiutils setup: "id01", "id01spec", "p10", "p10eh2", "nanomax", "sixs2022", "cristal", "id27", "i16".
    loader_kwargs   passed to ``Loader.from_setup`` (scan, sample_name, experiment_file_path or
                    experiment_data_dir_path, detector_name, flat_field, alien_mask, ...).
    roi             (row0, row1, col0, col1), full-detector pixels. None: the peak is searched and a ``roi_size`` window is used.
    frames          (f0, f1) raw frame range; ``max_frames`` instead centres a window on the rocking-curve maximum.
    rocking_binning frames are summed and angles averaged, after the window is applied.
    energy, det_calib  override what the file holds (required where the beamline stores none, e.g. P10, NanoMAX).

    Returns dict: data (frames, rows, cols), bad (True = invalid pixel), angles (cdiutils names, degrees), energy (eV),
    det_calib (cdiutils keys), geometry (cdiutils ``Geometry``), beamline, detector, roi, frames, origin (row0, col0).
    """
    loader = make_loader(beamline_setup, **loader_kwargs)
    # cdiutils would apply these inside load_detector_data; apply them after flagging saturated pixels instead.
    flat, alien = loader.flat_field, loader.alien_mask
    loader.flat_field = loader.alien_mask = None

    angles, n = _angles(loader)
    if roi is None or (frames is None and max_frames and n > max_frames):
        peak = find_peak(loader)
        if verbose:
            print(f"  peak found at frame {peak['frame']}, row {peak['row']}, col {peak['col']}, dataset {peak['shape']}")
    first = loader.load_detector_data(roi=(slice(0, 1), slice(None), slice(None)))
    ny, nx = first.shape[1:]
    if roi is None:
        rs, cs = min(roi_size[0], ny), min(roi_size[1], nx)
        r0 = int(np.clip(peak["row"] - rs // 2, 0, ny - rs))
        c0 = int(np.clip(peak["col"] - cs // 2, 0, nx - cs))
        roi = (r0, r0 + rs, c0, c0 + cs)
    if frames is None:
        frames = (0, n)
        if max_frames and n > max_frames:
            a = int(np.clip(peak["frame"] - max_frames // 2, 0, n - max_frames))
            frames = (a, a + max_frames)
    (f0, f1), (r0, r1, c0, c1) = frames, roi
    if not (0 <= r0 < r1 <= ny and 0 <= c0 < c1 <= nx and 0 <= f0 < f1 <= n):
        raise ValueError(f"roi {roi} / frames {frames} fall outside the dataset {(n, ny, nx)} (frames, rows, cols).")
    gb = (f1 - f0) * (r1 - r0) * (c1 - c0) * 8 / 1e9
    if gb > max_gb:
        raise ValueError(f"Requested window {(f1 - f0, r1 - r0, c1 - c0)} would need {gb:.1f} GB (> max_gb={max_gb}).")

    window = (slice(f0, f1), slice(r0, r1), slice(c0, c1))
    raw = loader.load_detector_data(roi=window)          # no binning here: see below
    if raw.shape != (f1 - f0, r1 - r0, c1 - c0):
        raise ValueError(f"cdiutils returned {raw.shape} frames for {n} motor positions and window {window}.")
    bad = _saturated(raw, loader.detector_name)
    data = np.where(bad, 0, raw).astype(np.float64)
    bad |= _gap_mask(loader, (ny, nx), window[1], window[2])[None]
    if alien is not None:                                # cdiutils convention: 1 = bad
        bad |= (alien[window[1:]][None] if alien.ndim == 2 else alien[window]).astype(bool)

    # Binning is done here with cdiutils' helpers rather than inside the loaders: in 0.2.1, P10Loader does not apply
    # the detector ROI when binning, and NanoMAXLoader does not bin the rocking angle.
    angles = {k: (v[f0:f1] if v.ndim == 1 else float(v)) for k, v in angles.items()}
    if rocking_binning and rocking_binning > 1:
        # cdiutils keeps leftover frames as a partial bin (fewer counts, another angular step): drop them first
        m = len(data) // rocking_binning * rocking_binning
        data, bad = data[:m], bad[:m]
        angles = {k: (v[:m] if np.ndim(v) else v) for k, v in angles.items()}
        data = bin_along_axis(data, rocking_binning, "sum", axis=0)
        bad = bin_along_axis(bad.astype(np.uint8), rocking_binning, "max", axis=0).astype(bool)
        angles = {k: (Loader.bin_rocking_angle_values(v, rocking_binning) if np.ndim(v) else v)
                  for k, v in angles.items()}
    if flat is not None:
        data = data * flat[window[1:]]

    if energy is None:
        energy = loader.load_energy()
        if energy is None:
            raise ValueError("No energy found in the file: pass energy=... (eV).")
        energy = float(np.mean(energy))
        energy = energy * 1e3 if energy < 1000 else energy     # NanoMAXLoader returns keV
    if det_calib is None:
        det_calib = loader.load_det_calib_params()             # None where the beamline stores none
    geometry = Geometry.from_setup(beamline_setup, sample_orientation=sample_orientation)
    if verbose:
        print(f"  loaded window {data.shape}, frames {f0}:{f1}, roi {roi}, energy {energy:.1f} eV")
    return dict(data=data, bad=bad, angles=angles, energy=energy, det_calib=det_calib, geometry=geometry,
                beamline=beamline_setup, detector=loader.detector_name, roi=tuple(roi), frames=(f0, f1), origin=(r0, c0))


def crop_around_peak(scan, shape, *, method="max", smooth=1.0):
    """Crop a loaded scan to ``shape`` (frames, rows, cols) centred on the Bragg peak (index shape // 2 = the peak).

    The window is shifted to stay inside the loaded data. Updates ``data``, ``bad``, the rocking angle(s) and ``origin``.
    """
    from scipy.ndimage import center_of_mass, gaussian_filter

    data = np.where(scan["bad"], 0.0, scan["data"])
    sm = gaussian_filter(data, smooth) if smooth else data
    if method == "max":
        c = np.unravel_index(np.argmax(sm), sm.shape)
    else:
        c = tuple(int(round(x)) for x in center_of_mass(np.clip(sm, 0, None)))
    sl = []
    for ax, (ci, n) in enumerate(zip(c, shape, strict=True)):
        lo = int(np.clip(ci - n // 2, 0, data.shape[ax] - n))
        sl.append(slice(lo, lo + n))
    n_frames = data.shape[0]
    out = dict(scan)
    out["data"], out["bad"] = scan["data"][tuple(sl)], scan["bad"][tuple(sl)]
    out["angles"] = {k: (v[sl[0]] if np.ndim(v) == 1 and len(v) == n_frames else v) for k, v in scan["angles"].items()}
    out["origin"] = (scan["origin"][0] + sl[1].start, scan["origin"][1] + sl[2].start)
    out["peak_in_crop"] = tuple(int(ci - s.start) for ci, s in zip(c, sl))
    return out


def build_geometry(scan, det_calib=None, *, geometry=None, energy=None, hkl=None):
    """JAX geometry of a loaded (and cropped) scan.

    Returns a dict with the intensity ``I``, ``mask`` (True = valid), ``G`` (q at the centre voxel, 1/A), ``dq`` (q - G),
    ``A`` (voxel matrix, A), ``B``, ``d_spacing``, and the inputs of ``geometry_arrays``: ``geometry`` (cdiutils),
    ``params`` (GeometryParams) and ``scan`` (ScanAngles). Differentiate through ``geometry_arrays``, not through this.
    """
    det_calib = scan.get("det_calib") if det_calib is None else det_calib
    if det_calib is None:
        raise ValueError("This beamline stores no detector calibration: "
                         "pass det_calib=dict(cch1, cch2, pwidth1, pwidth2, distance).")
    geometry = geometry or scan["geometry"]
    energy = scan["energy"] if energy is None else energy
    shape = scan["data"].shape
    r0, c0 = scan["origin"]
    params = make_params(det_calib, energy, roi=(r0, r0 + shape[1], c0, c0 + shape[2]))
    angles = make_scan(scan["angles"])
    G, dq, A, B = geometry_arrays(geometry, params, angles, shape)
    info = dict(geometry=geometry, params=params, scan=angles, B=B, G=G, dq=dq, A=A, shape=shape, energy=energy,
                I=jnp.asarray(scan["data"]), mask=jnp.asarray(~scan["bad"]))
    info["d_spacing"] = float(2 * jnp.pi / jnp.linalg.norm(jax.lax.stop_gradient(G)))
    if hkl is not None:
        info["lattice_parameter"] = info["d_spacing"] * float(np.sqrt(np.sum(np.square(hkl))))
    return info
