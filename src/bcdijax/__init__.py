"""bcdijax: differentiable, beamline-agnostic BCDI geometry, operators and supports in JAX."""
from .diffractometers import ID01, PRESETS, from_cdiutils, get, load_json, save_json
from .frames import direct_space_matrix, fft_grid_positions, voxel_lengths
from .geometry import (
    Diffractometer,
    GeometryParams,
    ScanAngles,
    linearize,
    make_params,
    make_scan,
    q_at,
    q_grid,
)
from .handoff import max_voxel_for_nufft, orthonormal_grid, resample_object
from .loss import LOSSES, amplitude_l2, poisson_nll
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

__version__ = "0.0.1"

from .relax import band_penalty, make_band, relax_support  # noqa: E402
from .shrinkwrap import er_shrinkwrap, er_step  # noqa: E402
