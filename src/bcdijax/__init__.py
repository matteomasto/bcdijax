"""bcdijax: differentiable, beamline-agnostic BCDI geometry, operators and supports in JAX."""
# ruff: noqa: F401, F822
from .diffractometers import ID01, NANOMAX, P10, PRESETS, from_cdiutils, get, load_json, save_json
from .frames import direct_space_matrix, fft_grid_positions, voxel_lengths
from .geometry import (
    Diffractometer,
    det_tilt_from_xu,
    GeometryParams,
    ScanAngles,
    linearize,
    make_params,
    make_scan,
    q_at,
    q_grid,
)
from .handoff import max_voxel_for_nufft, orthonormal_grid, resample_array, resample_object
from .loss import LOSSES, amplitude_l2, metrics, poisson_nll, prepare_data
from .model import BraggModel
from .object import ObjectParams, box_planes, density, displaced_positions, init_object, occupancy_support, positions0, soft_support
from .operators import DFTOperator, FFTOperator, NUFFT3Operator, NUFFTOperator, nufft_points
from .optimize import fit_scale, fit_scale_loss, train
from .pipeline import from_er, refine_free, run_stages, from_convexad, misfit, refine
from .support import (
    bragg_misorientation_deg,
    convexad_planes_to_lab,
    cubic_family,
    facet_normals_from_hkl,
    halfspace_support,
    lab_planes_to_convexad,
)

__version__ = "0.0.5"


def enable_x64():
    """Switch JAX to float64 (needed for accurate NUFFTs); call before creating any array."""
    import jax
    jax.config.update("jax_enable_x64", True)


from .relax import band_penalty, make_band, relax_support  # noqa: E402
from .shrinkwrap import er_shrinkwrap, er_step  # noqa: E402
from .p10 import build_geometry, crop_around_peak, find_peak, load_p10, parse_fio  # noqa: E402

from .id01 import find_peak_id01, find_peak_nanomax, load_id01, load_nanomax  # noqa: E402
from .scans import ScanSource, find_peak_src, load_source  # noqa: E402

__all__ = sorted(n for n in dir() if not n.startswith("_") and n not in ("annotations",))
