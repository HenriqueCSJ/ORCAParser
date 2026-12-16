# Density generation and rendering: first-test findings

This is an implementation note for a working candidate, not a scientific figure
release. Measurements below are a small local feasibility test. They do not
establish the performance of every molecule, basis set, grid, or computer.

**Current product route:** the Workbench generates supported fields internally
from Parser-owned printed wavefunction records. See [INTERNAL_FIELDS.md](INTERNAL_FIELDS.md)
for implementation, CPU-parallel timings and numerical limitations. The native
ORCA timings below remain historical reference/fallback measurements; they are
not the latency or dependency of the new internal generation button.

## Separate the expensive stages

Field generation, text parsing, surface extraction, and interactive rendering
are different operations. A change to surface color, opacity, camera, or
clipping must not regenerate a quantum-chemical field. An isovalue change needs
a new surface, but can reuse the same field. A slice change samples the existing
field.

For the initial implementation, use Python for orchestration and native
numerical routines for array work. NumPy, SciPy, and scikit-image already provide
compiled operations and surface extraction. The measured surface extraction
cost does not justify a separate handwritten C, Cython, or Julia implementation
at this stage. Keep those kernels replaceable if later profiling identifies a
real bottleneck.

## Real source used for the first tests

The retained test pair contains SCF total electron density and alpha-minus-beta
spin density for six-atom F3CNO from a legacy DeltaSCF calculation. The retained
ORCA output identifies version 6.1.0, unrestricted orbitals, multiplicity 1, and
48 electrons, and terminates normally. This is a visualization test lineage;
do not relabel it as a generic ground-state density or a new calculation.

The two original cubes use the same 120 x 120 x 120 grid and atom order
C/F/N/F/F/O. Cube coordinates and axis vectors are in Bohr; field values are in
electrons per cubic Bohr. Grid steps are anisotropic. Preserve the complete
three-vector transform rather than replacing it with one scalar spacing.

The retained property checks report:

- Total electron density is nonnegative. Its rectangular-grid integral is
  48.35408553 electrons rather than exactly 48. The retained check explicitly
  allows a 0.5-electron nuclear-cusp quadrature deviation; values were not
  renormalized.
- Spin density ranges from -0.457484 to +0.273450 electrons per cubic Bohr and
  integrates to -0.000055188 electrons. Positive values mean alpha excess;
  negative values mean beta excess. They are not charge-transfer labels.
- Both grids align directly with the matching structure, without a fitted
  rotation; the retained coordinate RMSD is approximately 2.49e-7 angstrom.

The current cube hashes were checked against the retained generator/QA records.
Machine-specific source, plan, utility, transcript, and QA locations belong in
the ignored local `output/density-viewer/source-audit.json`, not in repository
configuration or public documentation. No cubes or calculation containers are
bundled with this note.

## Measured reading and extraction costs

The local server interpreter successfully imports NumPy 2.3.5, SciPy 1.16.3,
and scikit-image 0.25.2. A single read-only feasibility run on the retained
1,728,000-value cubes found:

- Each ASCII cube occupies approximately 24.48 MB. The scalar field alone needs
  6.91 MB as float32, before temporary arrays, meshes, or render buffers.
- NumPy text conversion and reshape took approximately 617-640 ms per field;
  the measured complete read/hash/header/parse pass took 677-684 ms.
- Compiled marching cubes took approximately 17-25 ms per isosurface.
- Total density at 0.002 yielded 37,264 triangles; at 0.010, 28,320 triangles.
- Spin density at +0.002 and -0.002 yielded 13,542 and 13,198 triangles,
  respectively.

These are isolated parser/extractor observations, not browser frame rates or
end-to-end request measurements. They are not grid-generation timings.

The subsequent Workbench backend test on the same retained fields measured
approximately 360 ms for total-density loading and 341 ms for spin-density
loading. Its mesh calls took approximately 58 ms for the positive total-density
surface and 59 ms for both signed spin-density surfaces together. These backend
calls include more work than the isolated extractor test above and are not
directly interchangeable with those measurements. The resulting triangle
counts match the isolated test. Backend integrals differ from the retained QA
by approximately 2.84e-8 electrons for total density and 4.47e-11 electrons for
spin density. Three orthogonal central slices were also checked for each field.
Sampling spin density on the total-density surface was tested; this does not
constitute a test of an electrostatic-potential source.

The read-only measurement used `numpy.fromstring(..., sep=" ", dtype=float32)`
on values after the cube header, followed by
`skimage.measure.marching_cubes(field, level=..., allow_degenerate=False)`.
This measurement is not a substitute for a complete cube parser: normal import
must validate dataset descriptors, signed dimensions, value counts, finite
values, atomic identities, units, and transforms.

## Fresh native generation tests

After the read-only audit, two guarded developer-command tests generated total
electron density from the existing matching ORCA 6.1.0 containers in fresh
staging directories. These were native `orca_plot` postprocessing runs, not new
electronic-structure calculations. Reported wall times include staging and
source-hash verification, not just native field evaluation:

- The 48 x 48 x 48 preview took approximately **4.91 seconds**. All 110,592
  scalar values are finite, nonnegative, and complete, and the source geometry
  matches. However, its integral is **44.58117034 electrons**, 3.41882966 below
  the expected 48 (approximately 7.12%). It fails the quantitative electron-count
  check and must remain a coarse visual preview. Successful generation did not
  make this field adequate for quantitative integration.
- The 120 x 120 x 120 reference test took approximately **50.96 seconds**. Its
  cube is byte-identical to the retained 120-cubed source. Its integral is
  **48.35408553 electrons**, passing the explicitly recorded 0.5-electron
  nuclear-cusp quadrature tolerance. This is a tolerance-bound field check,
  not a claim of exact integration or scientific figure approval.

The old retained 120-cubed receipts do not contain historical timing data; both
times above come from fresh runs in this iteration. They describe one small
molecule and basis set, not an upper bound for other systems. These results
reinforce the need to cache expensive generated fields and separate coarse
visualization from quantitative analysis. No field was renormalized to make its
integral match the expected electron count.

Local evidence is recorded in the ignored
`output/density-viewer/native-preview48-timing.json`,
`native-reference120-timing.json`, their corresponding `*-qa.json` files, and
`backend-real-source-check.json`.

**Generation is currently a guarded developer command outside the Workbench
UI. There is no one-click native generation in the viewer yet.** The viewer
imports retained cubes; integrating native generation, job progress,
cancellation, and generation-cache reuse remains separate implementation work.

## Portable generation and cache contract

1. Import an existing compatible cube before offering regeneration. Preserve
   original bytes and metadata. Reject a truncated or nonfinite scalar field;
   handle or explicitly reject multiple datasets instead of reading the first
   field accidentally.
2. Cache parsed numeric arrays separately from surface meshes. Mesh identity
   includes field identity, actual isovalue, sign, sampling choice, and extractor
   version. Render styling is not part of field-generation identity.
3. Send typed binary buffers to the renderer. Avoid converting millions of
   scalar values into a JSON number array. Use bounded caches and discard
   superseded requests so dragging an isovalue control cannot display stale
   results.
4. Preview display sampling can use 48-cubed or 80-cubed data derived from an
   already retained 120-cubed field. Mark it as display resampling. It does not
   replace the source field and must not launch a new postprocessor run.
5. When a grid really is absent, use the native postprocessor matching the
   calculation build. For ORCA, this means `orca_plot`, not an electronic-
   structure calculation, conversion run, or rescue run. Exact patch versions
   matter: a locally documented 6.1.1 utility rejected a 6.1.0 GBW.
6. Native generation uses a fresh staging directory, immutable source copies,
   explicit property/state/orbital/operator identity, and an explicit grid.
   Cache identity binds those choices and the exact native utility build.
   Reuse a verified completed generation rather than overwriting it.
7. Offer generation presets of 48 cubed for a marked preview, 80 cubed for an
   intermediate view, and 120 cubed as a reference default. Grid-point counts
   alone cannot predict elapsed generation time; basis size and the requested
   property also matter. A coarse preview is not automatically adequate for
   integration or nuclear-cusp analysis.
8. Keep native generation in a bounded queue. Expose useful progress and
   cancellation, and coalesce identical requests. Reusing a completed field is
   preferable to launching concurrent duplicate postprocessors.

The first local guarded route is the Molecular Figure Studio property-plan
wrapper. It accepts a primary input, explicit companion files, a property menu
plan, a fresh staging directory, a native utility, a WSL distribution, and a
memory limit. It checks utility/source hashes, stages copies, validates the
transcript and output count, and refuses changed input containers. A portable
Workbench adapter should preserve those safeguards while supporting native
platform process invocation rather than assuming WSL or a personal tool path.

## Scientific and interaction checks

Preserve the cube transform when building surfaces, slices, and molecular
overlays. Transform normals appropriately for anisotropic or skew axes. Keep
length conversion separate from scalar-field units.

Arithmetic needs compatible atom identities/order, geometry, origin, all axis
vectors, dimensions, and property units. Explicitly label subtraction order.
An optional future resampling operation must be visible and distinguishable
from exact congruent-grid arithmetic; never silently resample or normalize.

Test both signs of spin density, independent visibility and colors, 2D physical
slice positions, colormap limits, clipping, stale-response rejection, cache
reuse, and export fidelity. Compare first-test values and geometry with the
retained QA. A readable or attractive surface alone does not establish correct
scientific identity or numerical quality.
