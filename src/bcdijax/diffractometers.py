"""Diffractometer presets and ways to define a new one.

A beamline is *data*, not code: add a preset, load a JSON file, or adapt a
cdiutils ``Geometry`` object. Only presets that were cross-checked are shipped.
"""
from __future__ import annotations

import json
from pathlib import Path

from .geometry import Diffractometer

# ID01: eta, phi / nu, delta. Derived from the cdiutils CXI definition
# (sample ["x-","y-"], detector ["y-","x-"], axes "y-","x+"); checked in the tests.
ID01 = Diffractometer(
    sample_circles=("y-", "z-"),
    detector_circles=("z-", "y-"),
    detector_axis0="z-",
    detector_axis1="y+",
    name="ID01",
)

# P10 (PETRA III, EH1): om, phi / gam, del. From cdiutils Geometry.from_setup("p10") (CXI: sample ["x-","y-"], detector
# ["y+","x-"], axes "y-","x-"); checked against xrayutilities in tests/test_p10.py. EH2 is the same geometry with the
# phi and gam angles fixed at 0 (samth / e2_t02 play the roles of om / del).
P10 = Diffractometer.from_cxi(["x-", "y-"], ["y+", "x-"], "y-", "x-", name="P10")

# NanoMAX (MAX IV): gontheta, gonphi / gamma, delta. From cdiutils Geometry.from_setup("nanomax") (CXI: sample ["x-","y-"],
# detector ["y-","x-"], axes "y-","x-"); compared with cdiutils in tests/test_beamline_loaders.py when cdiutils is installed.
NANOMAX = Diffractometer.from_cxi(["x-", "y-"], ["y-", "x-"], "y-", "x-", name="NanoMAX")

PRESETS: dict[str, Diffractometer] = {"ID01": ID01, "P10": P10, "NanoMAX": NANOMAX}


def get(name: str) -> Diffractometer:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"No preset {name!r}. Available: {sorted(PRESETS)}. "
                       "Define one with Diffractometer(...), from_cxi(...) or load_json(...).") from None


def save_json(cfg: Diffractometer, path) -> None:
    Path(path).write_text(json.dumps(cfg.to_dict(), indent=2))


def load_json(path) -> Diffractometer:
    return Diffractometer.from_dict(json.loads(Path(path).read_text()))


def from_cdiutils(geometry) -> Diffractometer:
    """Adapt a cdiutils ``Geometry`` (duck-typed: cdiutils is not imported).

    Uses sample_circles, detector_circles, detector_axis0_orientation and
    detector_axis1_orientation. ``geometry.is_cxi`` selects the convention
    (SpaceConverter converts its geometry to XU in place).
    """
    args = (list(geometry.sample_circles), list(geometry.detector_circles),
            geometry.detector_axis0_orientation, geometry.detector_axis1_orientation)
    name = getattr(geometry, "name", None) or "cdiutils"
    if getattr(geometry, "is_cxi", True):
        return Diffractometer.from_cxi(*args, name=name)
    return Diffractometer(tuple(args[0]), tuple(args[1]), args[2], args[3], "x+", name)
