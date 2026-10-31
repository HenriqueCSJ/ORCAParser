# Shared molecular viewer performance

17 September 2026. The user requested faster vibrational animation and support for large molecules while preserving the developed molecular appearance. Pre-change checkpoint: `checkpoint/viewer-performance-before-20260917` at `925dbaa`.

The 20 September followup adds stable camera fitting, optional Live fit and
robust input handling; see [interaction robustness](MOLECULAR_VIEWER_INTERACTIONS.md)
for implementation, current validation and before/after rotation measurements.

## Implementation

The shared viewer now uses Canvas for normal modes and static structures with at least 400 visible atoms. Smaller static structures retain SVG. This is one viewer with shared scientific state, geometry, camera, palettes, radii, bond primitives and controls; modules do not acquire independent molecular renderers.

- `MoleculeCanvasLayer.tsx` compiles the existing atom and bond drawing primitives into retained paint commands. Cached atom surfaces preserve the layered lighting and shadows. Large scenes quantize only cached display radii (one eighth of a scene pixel) and lighting (32 intervals); coordinates, atom identities, property colors and vector exports retain their original precision.
- One animation clock moves atoms and bond endpoints, with at most 60 paints per second. Mode arrows are a separate static overlay. Bitmap resolution follows the visible panel size, zoom and device pixel ratio. Padding retains displaced atoms and arrows outside the untransformed scene rectangle. Idle, offscreen and hidden-tab animation stops repainting.
- Depth ordering is shared with SVG. Native picking maps screen coordinates back to the same atoms and bonds; keyboard access includes every atom. SVG retains labels, measurement records, linked selections, annotations and overlays.
- Sprite caching has a bounded pixel budget; exhausted caching draws the remaining primitives directly. No atom or bond is removed to meet that budget. Unavailable Canvas contexts or excessive bitmap dimensions fall back to SVG.
- `moleculeSpatialIndex.ts` restricts inferred connectivity candidates to nearby spatial cells. Existing distance cutoffs, valence rules, stable pair ordering and parser-supplied bonds remain unchanged. Hydrogen donor membership is computed once. Large-array bounds use loops instead of argument spreading.
- The controller memoizes projection-dependent collections and skips unused ring detection, label placement and export-manifest construction in embedded vibration views. Hover no longer causes an unused React state update.
- `moleculeSceneExport.ts` temporarily restores complete vector geometry during serialization. SVG, PNG and standalone HTML use the existing export path, then restore the interactive Canvas. Exported SVG contains atom/bond/vector elements, with no embedded Canvas raster.

## Measured browser workload

Synthetic three-dimensional geometry, two displacement modes, moving bonds and visible displacement arrows; Microsoft Edge 153.0.4234.32, headless, 1440 x 1100 viewport, device scale 1, three-second animation sample on this machine. These are software stress fixtures, not calculated molecules or vibrational results. Opening time measures opening the already-loaded vibration instrument, not ORCA parsing or file loading.

| Atoms | Visible bonds | Viewer opening | Actual Canvas paints/s | SVG descendants |
| ---: | ---: | ---: | ---: | ---: |
| 126 | 233 | 0.21 s | 60.0 | 37 |
| 1,000 | 1,864 | 0.29 s | 46.7 | 37 |
| 5,000 | 9,301 | 0.97 s | 10.0 | 37 |
| 10,000 | 18,428 | 2.16 s | 5.6 | 37 |

All atoms were retained. Every case passed motion, rotation, camera preservation across mode changes, play/pause, bond-animation switching, last-atom keyboard access and pointer identity checks. Every paused sample recorded zero Canvas paints. At 10,000 atoms animation is functional but not smooth; this is not an unlimited-size or uniform-frame-rate claim.

Root independently repeated the 1,000- and 10,000-atom cases against the final production build. Both passed all interaction checks: opening took 0.30 s and 1.96 s; actual paints/s were 46.6 and 4.7, respectively. The repeat report is `root-final-canvas.json`. This variation is why 10,000-atom animation should be described as roughly 5 frames/s on this machine.

At the checkpoint, the 5,000-atom SVG scene created 120,139 SVG descendants and 42,204 native animation timelines, and yielded only one browser animation callback during the three-second sample. The final scenes have zero such timelines. Timing comparisons have a background-load difference: another animated browser tab was open during the checkpoint run and closed before the final run. Consequently, no controlled speedup ratio or CPU-saving percentage is claimed. Global browser animation callbacks are recorded separately from actual Canvas paints.

Reproduce from `orca_workbench/web` against a running built frontend:

```powershell
$env:WORKBENCH_PERFORMANCE_URL = 'http://127.0.0.1:8767/'
$env:WORKBENCH_PERFORMANCE_LABEL = 'local-canvas'
$env:WORKBENCH_PERFORMANCE_COUNTS = '126,1000,5000,10000'
$env:WORKBENCH_PERFORMANCE_EXPECT_RENDERER = 'canvas'
node tests/workbench-molecule-performance.cjs
```

The test intercepts API responses with its synthetic fixture. Reports and screenshots are local ignored artifacts under `output/playwright/molecule-performance/`. The reviewed final report is `final-canvas.json`; the exact-checkpoint report is `checkpoint-svg.json`.

## Verification and remaining limits

- Production TypeScript/Vite build passes; the existing large-bundle warning remains.
- Root ran all 19 specialist model suites successfully, the focused Canvas export/interaction regression, the vibration regression, and the 1,000/10,000-atom benchmark repeat. Root also inspected the checkpoint and final screenshots for retained molecular styling.
- Connectivity parity covers existing bond/contact decisions, element classes, cutoff boundaries, disconnected fragments and candidate ordering against the retained brute-force implementation. Projection, bounds, depth and dipole placement also retain 150,000 atoms without argument-limit overflow; that is a model test, not a 150,000-atom browser claim.
- Vector-export lifecycle tests cover nested serialization, replacement-safe cleanup and restoration after serialization failure.
- The vibration browser regression covers geometry ambiguity, missing displacement data, mode controls, preserved camera, complete vector serialization and offscreen suspension/resumption.
- Focused Canvas UI regression covers 420 atoms and 399 bonds, SVG/PNG/standalone downloads, restoration, atom inspection, distance measurements and dark space-filling representation.
- Existing contact-inference limits remain: no inferred contact layer above 1,200 atoms, at most 160 displayed contacts and four per atom. These are distinct from atoms and covalent/parser bond geometry, which the renderer does not truncate.
- Very dense structures, very large vector exports, high DPI, many labels and continuous large-scene rotation can remain expensive. Cross-browser, mobile and integrated-GPU performance are unmeasured. Legacy monolithic UI smoke assertions have not been certified for this renderer change.

This records software implementation and regression checks; it is not formal approval of a scientific figure or completion of the overall Workbench redesign.

## Agent roster

| Agent | Observed model / family / effort | Work | Direct workers |
| --- | --- | --- | ---: |
| /root | gpt-6-astra / other / ultra; identity state partial | Shared Canvas renderer, integration, root verification, checkpoint and project notes | 3 |
| /root/molecule_spatial_index | gpt-6-astra / other / ultra | Spatial connectivity, large-array bounds, parity tests and renderer review | 0 |
| /root/viewer_performance_audit | gpt-6-astra / other / ultra | Controller optimization, visibility suspension and browser benchmarks | 0 |
| /root/viewer_vector_exports | gpt-6-astra / other / ultra | Vector-export integration, exact-checkpoint build and export/interaction regression | 0 |

All four agents completed their assigned work. Worker results are advisory; root reverified the implementation and checks recorded above.
