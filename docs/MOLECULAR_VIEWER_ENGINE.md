# One molecular viewer engine

20 September 2026. Software implementation and synthetic interaction checks;
no scientific calculation or publication-figure approval.

All interactive molecular scenes use `MoleculeViewer`, including optimization
trajectory comparison. The viewer owns the camera, retained fit, gesture queue,
visibility and export targeting. Optimization supplies structures, colors,
opacity and role labels through `structureLayers`; it no longer implements a
camera, projection or atom/bond renderer. Live fit remains off by default.
Role changes retain the camera. Initial comparison framing covers the trajectory;
explicit Fit and Live fit use the currently visible comparison structures.

Population maps and density sections feed projected molecular coordinates into
`MoleculeProjectedGeometryLayer`, also used by the shared comparison layer. They
retain their scientific field/contour calculations, RDKit layout and physical
plane/slab coordinates. Atom/bond glyphs and their drawing now live in the engine,
not those scientific modules. Disconnected legacy property/bond scene renderers
and the unused population molecule-map helper were removed.

SVG, Canvas and WebGL are rendering backends inside this shared engine. Standard
large/animated structures keep the existing automatic Canvas path; density scenes
keep WebGL. Transparent comparison layers and embedded 2D map geometry use SVG.
This change does not claim a new large-comparison performance benchmark.

Each viewer can supply its own SVG target ID. Export controls now use that target,
so the simultaneously mounted trajectory and comparison cannot export each other.
Comparison SVG/PNG preserve the current scene; CSV reads the shared camera and
per-layer visibility at export time. Comparison retains its role selectors,
metrics, hydrogen filters, opacity, labels and bond switch.

## Validation

Root independently passed:

- Six engine architecture/rendering tests: one camera owner, shared drawing entry
  points, retired legacy paths, supplied-coordinate and identity preservation,
  endpoint filtering, inferred bonds, shaded and skeletal appearance.
- Nine fit/projection tests and all six browser interaction cases (SVG, Canvas,
  density, compact, empty density and changing density bounds).
- Focused optimization browser regression: rotate/pan/zoom, stable fit through
  cycle/color/visibility/opacity changes, Live fit, hydrogen/bond controls,
  metrics, camera-aware CSV/SVG/PNG and simultaneous-viewer export targets.
- Population/solvation workflow; actual-backend density-section workflow,
  including molecular labels, metric coordinates, slab selection, retained zoom,
  profiles and exports; section component/model/analysis and optimization and
  population model regressions.
- Comparison desktop and 390px screenshots inspected; no horizontal overflow.
  Actual section workflow also passed 1280/1008/390 layouts.
- TypeScript and production build. Existing bundle-size warning remains.

Focused new tests are `workbench-molecule-engine-contract.cjs` and
`workbench-optimization-viewer-ui.cjs` under `orca_workbench/web/tests`.
Both are included in the corresponding model/UI groups of the instrument suite.
The broad UI smoke comparison checks were updated and syntax checked; the entire
broad smoke suite was not rerun. Earlier Home/opening changes remain separate.

## Observed agent roster

All identities observed as `gpt-6-astra / other / ultra`; all assigned work complete.

- `/root`: engine integration, independent checks, checkpoint and Obsidian sync;
  3 direct workers.
- `/root/engine_contract`: architecture audit and six regression tests; 0 workers.
- `/root/projected_layers`: shared population/section geometry layer and legacy
  removal; 0 workers.
- `/root/comparison_adapter`: optimization migration and browser coverage;
  0 workers.
