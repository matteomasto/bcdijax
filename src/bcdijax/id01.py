"""ESRF ID01 (BLISS) and MAX IV NanoMAX loaders, ROI-first, reading the same files and keys as cdiutils.

ID01 (BLISS master file ``{sample}.h5``, group ``{sample}_{scan}.1``):
    frames        ``measurement/{detector}``                      (mpxgaas, mpx1x4, eiger2M, citius)
    motors        ``instrument/positioners/{eta,phi,delta,nu}``   (a scanned motor is an array)
    energy        ``instrument/positioners/mononrj`` (keV -> eV)
    calibration   ``instrument/{detector}/{beam_center_y,beam_center_x,y_pixel_size,x_pixel_size,distance}``; tilts are 0 (not
                  stored by BLISS). Returned as ``scan['calib']`` so ``build_geometry(scan)`` needs no further input.

NanoMAX (one HDF5 file per scan):
    frames        ``entry/measurement/{detector}/frames``         (eiger500k)
    motors        ``entry/snapshots/post_scan/{gontheta,gonphi,delta,gamma}``; the scanned one from ``entry/measurement/``
    energy        ``entry/snapshots/post_scan/energy`` (keV or eV, detected)
    calibration   not stored: pass ``det_calib`` to ``build_geometry``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .diffractometers import ID01, NANOMAX
from .scans import ScanSource, find_peak_src, load_source, open_h5, scanned_or_fixed

ID01_ANGLES = dict(sample_outofplane_angle="eta", sample_inplane_angle="phi", detector_outofplane_angle="delta",
                   detector_inplane_angle="nu")
NANOMAX_ANGLES = dict(sample_outofplane_angle="gontheta", sample_inplane_angle="gonphi", detector_outofplane_angle="delta",
                      detector_inplane_angle="gamma")
ID01_DETECTORS = ("mpxgaas", "mpx1x4", "eiger2M", "citius")
# Facts per detector family. Citius (ESRF ID01 page): 1184 x 728 pixels of 72.6 um, charge integrating (counts are not
# photon-quantised and can be negative after pedestal subtraction; prepare_data clips them). Eiger flags bad pixels with the
# maximum integer value. The BLISS name and the orientation (rows x cols) of Citius are taken from the file, not assumed.
DETECTOR_INFO = {"citius": dict(pixel_size=72.6e-6, flag_saturated=False),
                 "eiger2M": dict(pixel_size=75e-6, flag_saturated=True),
                 "mpxgaas": dict(pixel_size=55e-6, flag_saturated=False),
                 "mpx1x4": dict(pixel_size=55e-6, flag_saturated=False)}


# ----------------------------------------------------------------------------------------------------------------- ID01
def _id01_detector(path, sample, scan, detector):
    if detector is not None:
        return detector
    with open_h5(path) as f:
        grp = f[f"{sample}_{scan}.1/measurement"]
        found = [d for d in ID01_DETECTORS if d in grp]
        if not found:        # unknown BLISS name (e.g. a new detector): accept a unique 3-D image stack
            found = [k for k in grp if getattr(grp[k], "ndim", 0) == 3 and min(grp[k].shape[1:]) >= 64]
    if len(found) != 1:
        raise ValueError(f"Detector not unique in {sample}_{scan}.1/measurement (found {found}): pass detector=...")
    return found[0]


def id01_source(h5file, sample, scan, *, detector=None):
    path = Path(h5file); det = _id01_detector(path, sample, scan, detector); g = f"{sample}_{scan}.1/"

    def meta(use_cdiutils):
        with open_h5(path) as f:
            n = f[g + f"measurement/{det}"].shape[0]
            ang = scanned_or_fixed(f, g + "instrument/positioners/", ID01_ANGLES, n, g + "measurement/")
            k = g + "instrument/positioners/mononrj"
            e = float(np.squeeze(f[k][()])) * 1e3 if k in f else None
        return ang, e, "builtin"

    def calib():
        with open_h5(path) as f:
            d = g + f"instrument/{det}/"
            try:
                return dict(cch1=float(f[d + "beam_center_y"][()]), cch2=float(f[d + "beam_center_x"][()]),
                            pwidth1=float(f[d + "y_pixel_size"][()]), pwidth2=float(f[d + "x_pixel_size"][()]),
                            distance=float(f[d + "distance"][()]), tiltazimuth=0.0, tilt=0.0, detrot=0.0)
            except KeyError:
                return None

    return ScanSource("ID01", path, g + f"measurement/{det}", det, meta, calib, cfg=ID01)


def _flagged_source(h5file, sample, scan, detector):
    src = id01_source(h5file, sample, scan, detector=detector)
    info = DETECTOR_INFO.get(src.detector) or DETECTOR_INFO.get(next((k for k in DETECTOR_INFO if k.lower() == src.detector.lower()), ""), {})
    src.flag_saturated = info.get("flag_saturated", src.detector.lower().startswith("eiger"))
    return src


def load_id01(h5file, sample, scan, *, detector=None, **kw):
    """Window of an ID01 BLISS scan: the same arguments and return value as ``load_p10`` (roi, roi_size, frames, max_frames,
    flat_field, alien_mask, rocking_binning, max_gb, verbose). ``detector=None`` auto-detects mpxgaas / mpx1x4 / eiger2M / citius (or any single 3-D image stack under ``measurement``).

    ``scan['calib']`` holds the calibration stored in the file (direct beam in FULL-detector pixels, pixel sizes, distance);
    it is whatever the beamline last calibrated, so check it against your own calibration before trusting it. Only Eiger frames have their maximum
    value flagged as a bad pixel; Maxipix and Citius (charge integrating, values may be negative) are not.
    """
    src = _flagged_source(h5file, sample, scan, detector)
    return load_source(src, **kw)


def find_peak_id01(h5file, sample, scan, *, detector=None, **kw):
    return find_peak_src(_flagged_source(h5file, sample, scan, detector), **kw)


# -------------------------------------------------------------------------------------------------------------- NanoMAX
def nanomax_source(h5file, *, detector="eiger500k"):
    path = Path(h5file)

    def meta(use_cdiutils):
        with open_h5(path) as f:
            n = f[f"entry/measurement/{detector}/frames"].shape[0]
            post = "entry/snapshots/post_scan/"
            ang = {}
            for canon, name in NANOMAX_ANGLES.items():
                v = np.squeeze(f[post + name][()]) if post + name in f else np.asarray(0.0)
                ang[canon] = float(v) if v.ndim == 0 else float(v.ravel()[0])
            for canon in ("sample_inplane_angle", "sample_outofplane_angle"):      # the scanned sample motor
                name = NANOMAX_ANGLES[canon]; k = f"entry/measurement/{name}"
                if k in f:
                    v = np.squeeze(f[k][()])
                    if v.ndim == 1 and len(v) == n and np.ptp(v) > 0:
                        ang[canon] = v.astype(float)
            e = None
            if post + "energy" in f:
                e = float(np.ravel(f[post + "energy"][()])[0]); e = e * 1e3 if e < 1000 else e      # keV -> eV if needed
        return ang, e, "builtin"

    return ScanSource("NanoMAX", path, f"entry/measurement/{detector}/frames", detector, meta, cfg=NANOMAX)


def load_nanomax(h5file, *, detector="eiger500k", **kw):
    """Window of a NanoMAX scan file; same arguments and return value as ``load_p10``. No detector calibration is stored:
    ``build_geometry(scan, det_calib=dict(cch1, cch2, pwidth1, pwidth2, distance))``."""
    return load_source(nanomax_source(h5file, detector=detector), **kw)


def find_peak_nanomax(h5file, *, detector="eiger500k", **kw):
    return find_peak_src(nanomax_source(h5file, detector=detector), **kw)
