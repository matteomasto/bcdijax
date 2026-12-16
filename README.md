# bcdijax

Differentiable, beamline-agnostic building blocks for Bragg coherent diffraction
imaging (BCDI) in JAX: scattering geometry, forward operators (FFT, DFT, NUFFT)
and convex-polytope supports. Not a solver: it is meant to sit under one
(e.g. [ConvexAD](https://github.com/matteomasto/convexad)).

Status: pre-alpha (0.0.1). Working name, easy to change.

## Install

```bash
pip install -e .              # core: jax + numpy
pip install -e ".[nufft]"     # + jax-finufft for NUFFTOperator
pip install -e ".[dev]"       # + pytest, xrayutilities (cross-checks)
```

## What is in it

| module | role |
|---|---|
| `geometry` | `Diffractometer`, `GeometryParams`, `q_at`, `q_grid`, `linearize`: motor angles + detector calibration to q, differentiable in every parameter |
| `diffractometers` | presets (ID01), JSON files, adapter for cdiutils `Geometry` objects |
| `frames` | linear map B to real-space grid A (`direct_space_matrix`), voxel positions |
| `operators` | `FFTOperator`, `DFTOperator`, `NUFFTOperator`: one interface (`forward`, `adjoint`) for the same kinematic sum |
| `object`, `model` | constant-amplitude object (scalar a inside a convex polytope) + displacement u along G; `amplitude="free"` optional; `BraggModel(mode="fft"\|"phase"\|"displacement")` |
| `loss`, `optimize` | Poisson / amplitude losses, thin optax `train` |
| `handoff` | `resample_object`, `orthonormal_grid`, `max_voxel_for_nufft`: FFT-stage grid to orthonormal grid |
| `support` | half-space supports in the lab frame, ConvexAD plane conversion, optional UB-based facet priors |

Typical use (see `examples/quickstart.py`): `linearize` the geometry, reconstruct
on the FFT-stage grid with `FFTOperator`, then refine with `NUFFTOperator` at the
exact measured q on an orthonormal grid.

## Conventions (read once)

* Lab frame (xrayutilities-like): x along the beam, y outboard, z up. Circles are
  strings such as `"y-"` (rotation about -y), listed outermost to innermost.
* q is in 1/Angstrom (including 2 pi), expressed in the sample frame at zero
  sample angles, so a UB matrix (hkl to q) lives in the same frame.
* Pixel indices and beam centre must be in the same frame (e.g. both ROI-local).
* Data axes are (frames, rows, cols). Object centred on voxel N//2.
* Object grids are described by A (3x3, Angstrom, columns = array axes):
  `r = A (m - N//2)`. Orthonormal grid: `A = diag(voxel sizes)`.

## Adding a beamline

```python
import bcdijax as bj
cfg = bj.Diffractometer(sample_circles=("y-", "z-"), detector_circles=("z-", "y-"),
                        detector_axis0="z-", detector_axis1="y+", name="mybeamline")
# or, from cdiutils CXI-convention values:
cfg = bj.Diffractometer.from_cxi(["x-", "y-"], ["y-", "x-"], "y-", "x+")
bj.save_json(cfg, "mybeamline.json")      # share it; bj.load_json() reads it back
```

Check any new definition against xrayutilities (see `tests/test_geometry.py`) and
against a scan with a known Bragg peak before using it for strain.

## Known limits

* Only ID01 ships as a preset (the only one cross-checked here).
* Detector tilt is a small rotation vector, not xrayutilities' `tilt`/`tiltazimuth`/`detrot`.
* Displacement is a scalar field along G (one Bragg peak); type 3 is slower than type 2.
* Solver is a thin optax loop; no regularisers or I/O loaders yet.
* FFT/type-2 stages determine u only modulo 2 pi/|G|; `resample_object` interpolates the phasor and unwraps before type 3. Unwrapping is ambiguous where the amplitude is low: inspect u before the type-3 stage.
* Support edge width is a physical length (Angstrom): pass the same `softness` to every stage. Plane offsets (hundreds of A) need `train(..., scales={"planes": {"d": voxel}})`.
* Benchmark on your GPU: `python benchmarks/bench_modes.py --n 100`; staged demo: `examples/staged.py`.

## Validation (independent of the model)

`validation/independent_check.py` and `tests/test_independent.py` build an explicit crystal (equal scatterers on a
lattice containing G, truncated cube, atoms displaced along G) and compute exact atom-by-atom amplitudes at the
real ID01 q of every pixel. Findings:

* Type-3 model at the TRUE parameters: amplitude misfit 11% / 6% / 4% at 60 / 40 / 25 A voxels (quarter-voxel
  support edge). A one-voxel edge gives 37% / 26% / 17%: the default `softness` is therefore 0.25 voxel.
* Started within ~20 A / 0.3 A of the truth, the optimiser recovers u to 0.07 rad (of 1.6 rad rms), data misfit 1%.
* NOT solved: from a generic start (flat u, mis-sized cube) the staged pipeline does not converge on a truth with an
  even (non-twin-symmetric) strain field. Expect to need multi-start, a better initialisation, or HIO/ER-type
  projections before gradient descent. The u smoothness penalty (`train(..., smooth=...)`) did not change this.
* Intensities are blind to translation, a constant in u, and the twin rho*(-r): compare reconstructions modulo these.

## ConvexAD as the FFT stage

`validation/convexad_chain.py` runs ConvexAD (generic start, 8 restarts, 2000 steps) on the atomistic data, converts its
solution (`planes` -> lab frame, `u` -> -u, half-voxel origin shift of the plane offsets; verified voxel-for-voxel against
ConvexAD's own support) and refines with type 2 then type 3. What it showed (noiseless, particle only ~8 voxels wide, so
discretisation is harsh):

* ConvexAD's loss at its solution (0.2906) is below its loss at the true object (0.3056, eps = 0.6): it is not stuck; the
  floor comes from the soft edge on a tiny particle. Its support comes out about one voxel too small.
* After the hand-off, **refit the scale** (`bj.fit_scale`): ConvexAD's amplitude is normalised for its soft edge. Misfit 1.11 -> 0.41.
* **Anneal the support edge** in the refinement (0.8 -> 0.5 -> 0.25 voxel): with a fixed 0.25 voxel the planes get no gradient
  and the misfit stalls at 0.17; with the schedule it reaches 0.01-0.02.
* The refinement voxel matters: 48 A gave support IoU 0.64, u error 0.89 rad; 32 A gave IoU 0.80, u error 0.55 rad (true u rms 1.6 rad).
* Same-region comparison (truth's core, 1.5 stage-1 voxels inside every facet), 32 A voxel: ConvexAD alone u error 0.11 rad,
  support IoU 0.26, data misfit 0.19; after refinement u error 0.38 rad, IoU 0.81, misfit 0.01. So on this noiseless test the
  exact-q refinement fixes the support and the data fit but does NOT improve u (it is below the model's own 6% floor at the true
  parameters, i.e. it bends u/support to absorb model error). Untested remedies: freeze u (or low-pass it) during refinement,
  stronger smoothness, finer voxel.

```python
p1 = bj.from_convexad(result.best_params, A, G, amp=amp)                 # ConvexAD (u in Angstrom: Qnorm = |G|)
p2, info = bj.refine(p1, I, G=G, A=A, shape=p1.u.shape, dq=dq)            # type 2 -> type 3, edge annealed
```

## Simulated dataset check (`validation/sim_*.py`)

On a simulated Au(111) particle (64^3 box, 7.65 A voxels, ~18 nm; `psi` from the exact kinematic sum, `obj` = IFFT(psi), q given
as hkl/a without 2 pi). NOTE: `obj` is data-consistent by construction (psi = FFT(obj)), so it is the best an FFT-model method
can return, not the physical structure. ConvexAD (6 restarts, 2000 steps, `Qnorm = 2 pi |q|`) vs `obj`, modulo translation,
global phase and twin:

| | complex overlap | support IoU | interior phase rms | interior amplitude | intensity L1 |
|---|---|---|---|---|---|
| ConvexAD | 0.946 | 0.924 | 0.147 rad | 1.018 | 0.029 |
| + type 2, edge 0.8->0.25 voxel | 0.974 | 0.959 | 0.067 rad | 0.908 | 0.160 |
| + type 2, edge 0.8->0.6 voxel | 0.944 | 0.904 | 0.128 rad | 0.986 | 0.066 |

* `from_convexad` reproduces ConvexAD's data misfit to 4 digits (0.0289) at full scale, through geometry built from the q grid.
* The refinement is not free: annealing the edge narrows the support and gets the object closer, but the amplitude-L2 loss then
  lets the core intensity drift (9% low). ConvexAD's L1-intensity loss would weigh the core more; not yet ported.
* Refining at the data's native voxel (no finer grid) should not anneal below ConvexAD's eps (0.6 voxel); the default schedule
  assumes a finer refinement voxel.
* Type 3 (u along G) at the native voxel: misfit 0.0651 -> 0.0637, i.e. almost nothing. The error budget is the edge, not the
  displacement: with obj's own phase, a constant amplitude on a BINARY support reproduces the data to 11-12% (sqrt-misfit);
  keeping partial occupancy (|obj| clipped to the interior value) gives 3.7%. The soft-sigmoid support reaches ~6%.
  A sub-voxel occupancy support (volume fraction of each voxel inside the polytope) is the obvious next model improvement.
* `occupancy=m` (per-voxel volume fraction from m^3 sub-samples; `bj.occupancy_support`) is implemented and unit-tested (exact
  fractions, volume within 1%, plane gradients) but did NOT help in a like-for-like test on this data (FFT model on the stage-1
  grid, 200 steps from ConvexAD's solution): sigmoid edge 0.6 voxel 0.074 -> 0.059; sigmoid 0.25 voxel 0.210 -> 0.081;
  occupancy m=3 (0.15 voxel sub-samples) 0.232 -> 0.091, at ~30x the cost. The 3.7% floor is a bound for the model class, not
  something the optimiser reached. Untested: more steps, or running ConvexAD itself with an occupancy support.
* `refine(loss="l1")` is ConvexAD's normalised L1 on intensity (scale refit under the same loss). Type-2 phase refinement on
  this data, L1 (ConvexAD's own solution: 0.0289): stage-1 voxel 7.65 A, edge 0.6 -> 0.0302 (phase error vs obj 0.137 rad,
  same as ConvexAD's 0.147); half voxel 3.8 A, edge 0.6 -> 0.4: 0.060 -> 0.045. A finer voxel did not beat ConvexAD here.
* Oblique ID01 simulation (`validation/sim_oblique.py`, `obl_chain.py`, `obl_floor.py`): the LAMMPS atoms rotated so [111] || q_c, 40^3 scan,
  rocking axis 73 deg from the detector axes (voxel 13 A in the FFT stage). ConvexAD treats the grid as orthogonal: its FFT-model
  misfit is L1 0.0635 (0.0289 on the orthogonal sim). Exact-q type 2 (voxel 8 A) lowers it to L1 0.028-0.048, at/below the floor of the
  atom-binned truth (0.034-0.043 at 6-8.5 A), but with the L1 loss the support IoU vs truth FELL (0.84 -> 0.43-0.53) while the data fit
  improved; with the amplitude loss and edge 0.8 -> 0.3 the IoU stayed 0.81 and the phase error improved 0.183 -> 0.128 rad (true spread
  0.28 rad) although the data misfit got worse. A better data fit is therefore not evidence of a better object here (model degeneracy).
* Stage 2, free support border (`bj.relax_support`, `validation/sim_relax.py`): the ConvexAD polytope is binarised; only voxels within r
  voxels of the surface carry free occupancy (sigmoid logits, TV + binarisation penalty), bulk fixed at 1, amplitude constant, FFT model,
  L1 loss. On the orthogonal sim (vs obj, single noiseless run per r): ConvexAD alone: IoU 0.924, phase error 0.147 rad (voxels >= 2 from
  the surface), L1 0.0289. r=1: IoU 0.993, 0.036 rad, L1 0.0183. r=2: IoU 0.994, 0.107 rad, L1 0.0206. r=3: IoU 0.990, 0.123 rad, L1 0.0105.
  A wider band fits the data better and recovers the phase worse, so r is a prior, not a free knob: use the smallest band that contains the
  stage-1 support error (here ~1 voxel). The band only works if the true surface lies inside it.
* Stage 2 as ER + shrinkwrap (`bj.er_shrinkwrap`, `validation/sim_ersw.py`; JAX versions of PyNX's ER and SupportUpdate, same parameters;
  PyNX itself needs OpenCL/CUDA and could not run here). Start: ConvexAD object, support dilated by 2 voxels, 20 cycles x 25 ER,
  gaussian sigma 1.5 -> 0.5 voxel, threshold 0.2 x max. Orthogonal sim, vs obj: IoU 0.999, complex overlap 0.997, phase error 0.042 rad
  (voxels >= 2 from the surface), L1 0.0126. Threshold 0.35: IoU 0.993, 0.054 rad, L1 0.0256, so the threshold is the main knob.
  CAVEAT: obj = IFFT(psi), so a free-amplitude FFT method that converges to the data-consistent object is expected to land on obj
  ("inverse crime"); obj itself differs from the atom-binned truth by 0.042 rad rms, which is the floor of this comparison. This test does
  not show that the result is right beyond that, nor how ER+SW behaves on a skewed grid or with noise.
* Full chain `bj.run_stages` (ConvexAD -> `er_shrinkwrap` on the FFT grid -> `from_er` -> `refine_free`: type 2 then type 3 with a band-limited
  free-form support, optional detector `mask`). Oblique ID01 sim, scored vs the atoms on the orthonormal grid (voxel ~8.8 A, tau 0.2, band 1
  voxel): ConvexAD resampled: overlap 0.913, IoU 0.820, phase 0.183 rad, FFT-model L1 0.0635. After ER+SW: L1 0.040 (FFT grid). After type 2:
  overlap 0.931, IoU 0.860, phase 0.184 rad, L1 0.020. After type 3: overlap 0.925, IoU 0.854, phase 0.192 rad, L1 0.016 (true phase spread
  0.28 rad). So on skewed data the exact-q stages fit the data far better but do not improve the recovered phase; the support improves a
  little. One run, noiseless. The type-3 stage gave no further gain here (dq spans only ~20 voxels; its use case is much larger q extents).
* Full chain on the orthogonal sim (`validation/sim_full.py`, vs obj, tau 0.2, band 1 voxel, 120 steps x 3 per stage, 7.65 A voxel): ER+SW 0.042 rad
  (see above) -> type 2: IoU 0.997, overlap 0.996, phase 0.076 rad (voxels >= 2 from the surface), L1 0.0152 -> type 3: IoU 0.993,
  overlap 0.997, phase 0.034 rad, L1 0.0131. Type 2 was worse than ER alone, type 3 recovered it; one noiseless run, and obj = IFFT(psi)
  (which also differs from the atom-binned truth by 0.042 rad), so this shows the hand-off keeps the quality, not independent accuracy.
* Scored against the LAMMPS atoms instead of obj (atoms binned to the voxel grid, phase = exp(-i G.u_par); orthogonal sim, phase error for
  voxels >= 2 from the surface / whole support / IoU): obj itself 0.017 / 0.042 rad / 0.991 (the floor of this comparison); ConvexAD 0.141 /
  0.198 / 0.918; ER+SW 0.047 / 0.058 / 0.991; type 2 0.082 / 0.079 / 0.987; type 3 0.043 / 0.056 / 0.987. 1 rad = 0.375 A of u along [111];
  the true u_par has rms 0.17 A (0.44 rad). (The 0.042 rad quoted above for obj vs atoms is the whole-support figure; interior 0.017.)
* Bug found by this data and fixed: the softplus inverse overflowed for amplitudes above ~88 (float32) / ~700 (float64).

## Notebook
`notebooks/bcdijax_test.ipynb` runs the full chain on the simulated dataset (ConvexAD -> ER+SW -> type 2 -> type 3), scores it against `obj` and, optionally, the LAMMPS atoms; `QUICK = True` is a smoke test (numbers not meaningful), `QUICK = False` the real run. It also has Poisson-noise and detector-gap switches and a template for ID01 data (untested on real data).

## Tests

```bash
pytest -s                                             # xrayutilities / jax-finufft tests skip if absent
CONVEXAD_SRC=/path/to/convexad/src/convexad pytest    # also cross-checks the ConvexAD plane conversion
```
