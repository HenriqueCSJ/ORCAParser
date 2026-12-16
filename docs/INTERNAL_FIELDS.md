# Internal orbital and density generation

17 September 2026. Software **working candidate**. Pre-change checkpoint:
`checkpoint/internal-density-before-20260917` at `25a22cc`.

The subsequent [physics audit](DENSITY_PHYSICS.md) hardens source checks,
retains float64 data and exports, adds compensated spin summation and explicit
high-spin contracts, and isolates the F3CNO mismatch to printed versus saved
source representations. Its current conclusions supersede the historical
unresolved-comparison discussion below. Source fidelity, analytical normalization
and grid convergence are separate checks.

## Use

For saved data the default [Parser reader](BINARY_READER.md) obtains the
basis, orbital coefficients and selected density matrices directly from
supported files. This route works without a local ORCA installation or printed
MO tables. [Saved fields](NATIVE_FIELDS.md) explains source selection and the
optional matching ORCA utilities. The printed route below is independent.

Install `pip install -e ".[workbench]"`. Parse a retained ORCA output containing
`PrintMOs` and `PrintBasis`; open **Densities → Generate from output**. Under **Source options** choose
**Printed output** and the exact MO block, then the field and grid. For an orbital, choose its
spin channel and zero-based ORCA orbital index. Generate, cancel, inspect 3D
surfaces/2D sections, change display settings, perform compatible-grid operations,
or export with the same tools as imported fields. No input CUBE or ORCA executable
is involved in generation. CUBE is an optional output/interchange format.

Preview 48³, standard 80³ and fine 128³ are sampling presets, not accuracy
guarantees. Custom dimensions, padding and CPU workers are available beside the
presets. Increasing density-grid resolution reruns evaluation; changing camera,
colors, opacity or section does not. An isovalue change only extracts a surface.

Generation immediately shows a spinner and a persistent status panel beside the
viewer, including the selected property/grid, backend stage, actual progress,
elapsed time and cancellation. Submitting/queued requests use an indeterminate
bar rather than invented progress. Status stays visible across control tabs;
completion, cancellation and errors remain until dismissed. Surface extraction
and section loading also have visible activity indicators.

The instrument uses Workbench's shared theme colors, typography and horizontal
analysis tabs. Only supported properties appear in the generation selector. If
source data cannot be used, a single explanation identifies the affected orbital
table and offers source details or grid import; unused property/grid controls are
hidden. A sole printed block is selected automatically; multiple blocks still
require an explicit choice, and incomplete blocks never trigger substitution.

## Ownership and implementation

- ORCA Parser owns all output grammar and compatible source association.
  `molecular_orbitals`, `basis_definitions` and `wavefunction_sources` retain
  coefficients, occupations, basis primitives, geometry and source identities.
- `orca_fields` owns normalization, analytic overlaps and numerical field
  evaluation. It accepts Parser records, never ORCA text. Install `.[fields]`
  to use it independently of the Workbench.
- `orca_workbench/wavefunction_api.py` owns bounded tasks, prepared-source cache,
  progress and cancellation. Generated fields enter the existing `VolumeStore`.
- The density instrument and shared molecular viewer own viewing and export.
  The browser receives compact source choices and field data, not AO matrices.

Numba compiles Gaussian kernels to native CPU code; NumPy BLAS contracts orbitals.
Point batches run concurrently with bounded working storage and BLAS threading
controlled to avoid nested oversubscription. Calculations, retained grids,
operations and section data use float64; mesh rendering transport uses float32.
No AO cutoff, density rescaling or MO renormalization
is applied. GPU generation is **not** implemented. WebGL accelerates 3D display.
First use can include compilation latency; the timings below use a warm cache.

## Supported representations

Real spherical s/p/d/f/g shells follow ORCA's component order and phases, with
normalized primitives and contractions. Before generation, analytical Gaussian
overlaps and full `Cᵀ S C` are checked against printed-resolution-aware tolerances
(capped at 0.005). Unsupported or inconsistent sources fail explicitly.

- RHF/RKS: shared spatial orbitals, actual occupations, total electron density;
  closed-shell spin density is zero.
- UHF/UKS: distinct alpha/beta orbitals; total density is their sum and spin
  density is alpha minus beta, using actual fractional occupations if present.
- ROHF/ROKS: shared orbital amplitudes and total electron density. Spin density
  additionally requires the Parser's affirmative high-spin, exact-population
  and multiplicity contract. General open-shell coupling is not inferred from
  total spatial occupations. Native restricted high-spin validation is pending.
- CASSCF: matched original final spatial orbitals, inactive pairs and full
  active-space electron/spin 1-RDMs, with explicit state or weighted ensemble
  identity. See [CASSCF_FIELDS.md](CASSCF_FIELDS.md) for supported print patterns
  and real-file verification. Spin is never inferred from natural occupations.

An SCF result represents the selected printed SCF orbital block. This can belong
to a DeltaSCF state; it is not automatically a ground-state or correlated density.
Use [saved fields](NATIVE_FIELDS.md) for supported root-specific binary records.
A saved corrected-reference matrix does not imply a full NEVPT2 density.
Response and transition matrices, complex spinors, shells above g and internal
electrostatic potential evaluation remain outside this route.

## API and resource limits

The density workspace now uses one full-width 3D or 2D view at a time, with
retained camera/section settings, reusable mesh/slice results, collapsible
controls and fullscreen viewing. Research, interaction decisions and verification
are recorded in [DENSITY_INTERFACE.md](DENSITY_INTERFACE.md).

`GET /api/jobs/{job_id}/wavefunctions` lists printed sources.
`POST /api/jobs/{job_id}/native-wavefunctions` discovers saved sources.
The [reader API](BINARY_READER.md#workbench-http-api) describes file inspection,
selection IDs and how to bind generation to the current job revision.
`POST /api/volumes/generate` accepts `job_id`, `mo_block_id`, `kind`, `shape`,
`padding_angstrom`, `workers`, and optional `channel`/`orbital_index`; it returns
a task. Poll or cancel through `GET`/`DELETE /api/volumes/generations/{id}`.
Completion publishes ordinary field metadata. Failed/cancelled tasks publish
no field; a stale UI result cannot replace a newer active-field selection.

The API accepts 8–192 samples per dimension, at most 4 million grid points,
0.1–20 Å padding and 1–8 CPU workers. One field task evaluates at a time, with at
most four outstanding tasks. Prepared sources have a two-entry/256 MiB cache;
the engine caps AO count at 4,096 and primitives per shell at 128. Numerical batch
storage is budgeted separately from the final grid, prepared arrays, Python
records and renderer. These limits are not a measured total-process memory cap.

## Root verification and performance

The initial combined Python checks passed 183 tests across the engine, API, parser
association, CUBE reading, volume operations, server and privacy boundaries.
Engine checks include independent Gauss–Hermite quadrature of all 25 spherical
components and displaced overlaps (error about 5×10⁻¹⁴), all six reference
spellings, fractional occupations, open-shell rejection, physical skew grids,
serial/parallel equality, cancellation, malformed inputs and resource limits.
Frontend model/lifecycle tests and the production build pass. Root also parsed
the retained output through the actual application and generated an 80³ electron
density and alpha orbital 23, inspecting their shared 3D/2D views. The existing
volume browser regression passed with two retained real fields, camera/display
changes, operations and CSV/PNG exports. The final 70 engine/API tests passed
again after the label and experimental-spin-warning changes.

The real local API generated electron density, spin density and alpha orbital
23 directly from the final retained F3CNO block; surfaces and CUBE export/re-read
passed. A running 150³ task cancelled in approximately 0.21 seconds and published
no field. This checks the actual API and numerical engine, not mocked responses.

Measured on Windows/Python 3.13.9, an Intel Family 6 Model 170 CPU, NumPy/Numba:

- Retained F3CNO legacy DeltaSCF: six atoms, 342 AOs, 102 shells through g,
  alpha/beta occupations of 24 each. Normal `mos` parsing took about 6.96 s;
  cached native preparation about 0.49 s. An 80³ electron grid took 5.46 s with
  one CPU worker and 1.77 s with four; the stored arrays were identical.
  A 120³ grid took approximately 5–6 s with four workers.
- Retained RDB_LMMP restricted output: 87 atoms, 1,722 AOs, 684 shells through f,
  340 electrons. Normal `mos` parsing took 19.33 s, preparation 0.78 s, and a 48³
  electron-density preview 1.95 s with four workers. This source has no independent
  native pointwise comparison in this iteration.
- Retained AsC unrestricted output: 1,943 AOs in each spin channel, 393 electrons.
  Its large positive printed coefficients exposed a Parser tokenizer defect:
  adjacent fixed-width numeric cells could touch without whitespace. Reading the
  independently printed column boundaries repairs six falsely incomplete beta
  rows; all 1,943 × 1,943 coefficients in each channel are retained. Normal `mos`
  parsing took 39.85 s, preparation 1.32 s and a 32³ electron-density preview
  0.69 s with four workers. Analytical checks passed unchanged tolerances, giving
  392.99994488 electrons. This is a reconstruction/preview check, not an independent
  native-grid comparison. Malformed/truncated rows are still rejected.

After the AsC parser repair and generation-interface changes, root reran the
combined Python suite: 200 tests passed. The generation model/browser regression
and production build also passed, including delayed submission, cancellation,
failure, completion, tab switching, a scrolled viewport and 390-pixel controls.
Root reparsed the actual AsC output through the full Workbench and generated a
48³ electron field through the live API (1.81 s preparation, 6.23 s evaluation
while another full import was active). A subsequent 80³ UI run completed in
12 s as displayed by the task timer. Root inspected its shared molecular surface
and section, and observed real progress at 45% after switching to Section.
These timings describe distinct local conditions, not a scaling benchmark.

Parsing is a separate one-time stage; the UI's full-section import takes longer
than `mos`-only import. Fresh compiler startup, peak process RSS and huge-molecule
scaling were not measured. These small local tests are not universal speed claims.

## Historical accuracy comparison and subsequent diagnosis

For F3CNO the maximum MO orthonormality deviations are 3.51×10⁻⁶ (alpha) and
3.14×10⁻⁶ (beta); analytic integration gives 47.99999965 electrons without repair.
RDB_LMMP gives 340.00003393 electrons with maximum deviation 7.71×10⁻⁶.

F3CNO electron density on the retained ORCA 120³ grid agrees to relative L2 error
5.88×10⁻⁶. The six-decimal CUBE header rounds its axis increments; using the box
endpoints independently recorded in the retained generator transcript and dividing
by 119 intervals avoids accumulated coordinate error near the nuclei. No density
or coordinates were fitted. The original rounded-header comparison is retained
as a failed diagnostic, rather than hidden.

**Original printed-spin comparison failed:** relative L2 error is 8.81×10⁻⁵ and maximum
absolute error is 1.18×10⁻⁴ e/bohr³ against the retained native spin grid. It fails
the original 5×10⁻⁵ relative-L2/peak-scaled field comparison criterion. Coefficient rounding plus a
first-order coordinate-precision diagnostic does not explain every sample; it is
not valid to attribute the whole difference to rounding. The source stopped SCF
by its energy check while density/gradient thresholds remained unmet, which makes
the retained density-vs-printed-orbital correspondence another unresolved factor.
This printed/native comparison alone was not a quantitative spin validation.
The subsequent audit exported existing binary MOs/density matrices and isolated
their difference from the printed representation: binary MOs in the same evaluator
give 1.61×10⁻⁶ relative L2 spin error. No acceptance tolerance was relaxed.
See [the full diagnosis and remaining limits](DENSITY_PHYSICS.md).

Printed coefficients cannot supply binary-wavefunction precision. Furthermore,
finite-grid integration is separate from orbital reconstruction: the native
F3CNO 120³ grid integrates to about 48.3541 electrons and the RDB 48³ preview to
334.593 electrons. No normalization hides these quadrature errors. Refine extent
and spacing before using grid integrals quantitatively.

Local numerical/API evidence is retained under ignored `output/density-viewer/`;
browser regression artifacts are under ignored `output/playwright/`. No new ORCA
electronic-structure calculation or native postprocessing was run for this internal
initial implementation. Retained native grids were used as comparison references.
The later physics audit used the matching native JSON exporter only to diagnose
existing binary artifacts, without a new electronic-structure calculation.
