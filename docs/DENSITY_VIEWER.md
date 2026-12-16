# Density viewer

17 September 2026. Software implementation and exploratory rendering **working candidate**; no publication-figure approval is claimed. Pre-change checkpoint: `checkpoint/density-viewer-before-20260917` at `269896f`.

## Using the instrument

Open a completed output with its saved files in the same directory. Under
**Densities → Generate from output**, choose the orbital set or density record,
the property and grid, then **Generate field**. When saved sources are detected,
Workbench tries the [Parser binary reader](BINARY_READER.md) first.
**Source options** lets you require the direct reader, select a compatible
ORCA installation or use **Printed output**. Check **Source details** before
comparing roots. See the [saved-field guide](NATIVE_FIELDS.md).

For a parsed output containing complete `PrintMOs` and `PrintBasis` records, open **Densities → Generate from output**. Select the exact printed block, property and sampling grid, then **Generate field**. Internal generation supports real SCF electron density, orbital amplitudes and supported spin density. The numerical package uses compiled CPU kernels and bounded parallel batches; no input CUBE or ORCA executable is needed. See [INTERNAL_FIELDS.md](INTERNAL_FIELDS.md) for reference coverage, validation and limits.

Alternatively, open **Densities → Import CUBE**, even without a parsed output. Open a Gaussian CUBE or enter its local path. Declare the quantity, value units and state/source label: a CUBE does not reliably encode these semantics. Imported scalar fields can include electron density, spin density, orbital amplitude, electrostatic potential and density differences. Coordinates are taken from the same CUBE as the field. Import support does not imply an internal generator for every quantity.

- **Surface:** signed cutoffs; independent positive/negative visibility and colors; opacity; wireframe; grid boundary; explicit full-grid or sampled-preview mesh extraction; mapping another compatible field onto the surface. An ESP field can color an electron-density surface. The test using real spin density as a mapped field is not an ESP validation.
- **Section:** each of the three grid planes, sample index, physical coordinate/value probing and keyboard sampling; sequential/diverging color maps; automatic or fixed limits; coordinate grid; signed contours; 3D clipping at the selected plane. Skew grids retain their physical angles and distances. A slice is a sampled grid plane, not an arbitrary interpolated oblique plane.
- **Operations:** add, subtract, multiply, divide, scale, absolute value and square. Binary operations require matching physical grids and atom order; addition/subtraction also check units. Division by zero is rejected. Derived fields retain their equation and parents. There is no automatic alignment or renormalization.
- **Resample:** create a separate trilinearly interpolated grid with the same extent. Increasing point count does not add calculated information.
- **Export:** original/derived CUBE, complete section CSV with physical coordinates and units, section PNG with axes and numeric colorbar, view-settings JSON including source/mapped fields and the molecular camera protocol. The shared Export menu saves the 3D view as PNG or SVG containing a surface image; surface geometry is re-rendered at export resolution within an 8192-pixel/24-megapixel GPU budget. Atoms, labels and camera remain part of the same scene. Volume SVG is not fully vector. Atom-only standalone HTML export is unavailable for volume scenes.

Orbital signs describe phase, not positive/negative electron density. Spin-density signs are meaningful only with the declared source convention. Native ORCA spin fields used here are alpha minus beta. Fixed color ranges are important for comparisons; automatic ranges may differ between fields or slices. Saved settings currently document the view; importing a saved session is not implemented.

## Shared architecture and speed

`orca_parser/cube.py` owns scalar-grid parsing and its reusable data model. The Workbench imports that reader; `volumes.py` owns field operations and meshing, and `volume_api.py` exposes them. NumPy parses values and performs field arithmetic. Surface extraction uses scikit-image's compiled marching cubes; interpolation uses SciPy's compiled routines. There is no Python per-voxel extraction loop. The module reads scalar CUBEs with Bohr/angstrom and anisotropic, skew or left-handed grids. Multi-dataset CUBEs must first be separated into scalar files.

`MoleculeVolumeLayer` is a lazy GPU backend of the existing `MoleculeViewerScene`. It shares the molecular projection, camera, atom identity, element colors, labels, measurements and menu controls. It uses instanced atoms/bonds and cached mesh buffers, with no continuous idle animation loop. Camera, opacity, clipping and palette updates do not regenerate the field or request a new mesh. Ordinary molecular and vibration views retain their existing SVG/Canvas backends.

Sources and surfaces have separate bounded caches: 512 MiB/32 fields and 128 MiB/64 encoded meshes. Input limits are 256 MiB and 32 million scalar samples. A surface crossing more than 200,000 cells is rejected before allocating an unbounded mesh; use an explicitly coarser stride or cutoff. No lobe is silently discarded. Fields survive module navigation within the page, but not a page reload/backend restart; an evicted field must be reopened.

## Real-source checks

The first retained source is a six-atom, 48-electron **legacy F3CNO DeltaSCF** ORCA 6.1.0 lineage. Its SCF electron and spin densities are not relabeled as generic ground-state results. No new electronic-structure calculation was run. Native `orca_plot` postprocessing was staged from unchanged retained inputs using the matching ORCA patch build.

- Fresh 120³ electron-density generation: **50.96 s**, including staging and source verification; identical to the retained reference CUBE. Integrated value **48.35408553 e** passes the explicitly retained **0.5 e** grid-quadrature tolerance. No rescaling was applied.
- Fresh 48³ preview: **4.91 s**, but integral **44.58117034 e** fails that quantitative check. This is a visual preview, not the quantitative reference.
- Root rechecked 120³ parsing: approximately **360 ms** electron / **341 ms** spin; surfaces at absolute cutoff 0.002: approximately **58 ms** / **59 ms**. These are processing times for existing grids, separate from generation time, not promises for every molecule or computer.
- Both real fields retain coordinates, physical grid, values, signed surfaces and full section ordering. Spin integral is approximately **−5.51881 × 10⁻⁵ e**. The electron and spin integrals agree with the retained QA within **2.84 × 10⁻⁸ e** and **4.47 × 10⁻¹¹ e** respectively.

Generation evidence and further performance rationale: [DENSITY_GENERATION_OPTIONS.md](DENSITY_GENERATION_OPTIONS.md). Local test artifacts are ignored under `output/density-viewer/` and `output/playwright/volume-ui/`.

## Validation and limits

Root checks: 28 Python volume tests; 19 existing instrument-model suites plus the new physical-section model suite; production TypeScript/build; existing vibration and 420-atom Canvas/export/measurement browser regressions; full density browser workflow against actual backend APIs, analytic fixtures and both retained 120³ fields. Tests cover operations, incompatible grids, normal transformations, resampling, cache bounds, slice geometry, saddle contours, signed GPU surfaces, exports and post-export restoration. Existing model tests emit Vite dependency-scan shutdown warnings but complete successfully.

Saved and printed generation share the same viewer. Compatible external ORCA
utilities are available from **ORCA installation settings** for optional
extraction. ESP evaluation, arbitrary oblique sections and persistent reloadable
investigations remain outside this workflow.

WebGL 2 is required for surfaces; failures show an explicit diagnostic. Standard alpha blending can show sorting artifacts where translucent surfaces intersect; order-independent transparency is not implemented. No claim is made that huge molecules/very large grids are already benchmarked smoothly in this density backend.

Frontend build retains its large-bundle warning. An audit found seven already-present affected dependency packages (four high, one moderate, two low), unchanged from the checkpoint; no advisory was reported for the newly added Three.js. Updating existing build dependencies is separate maintenance work.

Run volume regressions with a Workbench API server already running at `WORKBENCH_VOLUME_URL` (default `http://127.0.0.1:8768/`): `npm run test:volumes` from `orca_workbench/web`. The real-data extension runs only when the ignored local source audit is available; portable analytic tests always run. Python: `python -m pytest tests/test_workbench_volumes.py -q`.

See the [printed-wavefunction contract](PRINTED_WAVEFUNCTION_CONTRACT.md) for the PrintMOs and PrintBasis requirements and the distinction between printed and saved sources.
