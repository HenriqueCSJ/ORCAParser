# Molecular viewer interaction robustness

20 September 2026. Scope: improve the shared molecular viewer's responsiveness
and camera control while retaining its rendering style. Software implementation
and synthetic regression checks; no scientific figure approval or calculation.

Followup: [one molecular viewer engine](MOLECULAR_VIEWER_ENGINE.md) migrates the
remaining optimization comparison camera and centralizes molecular drawing in
population maps and density sections.

## Camera behavior

- **Live fit is off by default.** Rotation preserves the fitted scale and pivot.
  The checkbox beside Fit enables continuous bounds fitting when wanted. Both
  controls are also available in compact embedded viewers.
- **Fit** fits the current visible structure/reference at the current orientation
  and resets pan/zoom. Reset view also restores the original orientation.
  New molecular geometry, viewport changes and the first arriving density bounds
  establish a fit; subsequent density cutoff/overlay changes retain it unless
  Live fit is enabled or Fit is pressed.
- Left drag rotates, Shift-drag rolls, right/middle drag pans; Pan mode also uses
  left drag. Drags can begin on atoms and bonds. A small initial movement threshold
  separates picking from dragging; subsequent fine movements are all accumulated.
- A shared animation-frame queue commits rotation, pan and zoom together. Pending
  deltas survive event bursts. Release flushes the final pending state; pointer
  cancellation, lost capture, window blur and hidden tabs terminate gestures.
- Wheel zoom remains centered at the cursor. Pan and zoom use the actual SVG
  screen transform, including letterboxing and density legends. Pixel, line and
  page wheel units are normalized. Existing zoom/pan limits are retained.

## Rendering and compatibility

The shared viewer still selects SVG for smaller static structures, Canvas for
large structures/normal modes, and WebGL for density scenes. Element palettes,
atom lighting, bond styles, scientific coordinates, selection and measurements
remain shared. No module gains a separate molecular renderer.

Rotation matrices are computed once per projection batch. Canvas retains cached
atom drawings and avoids reassigning unchanged bitmap dimensions. WebGL retains
sphere/cylinder meshes, instance buffers, materials and grid geometry through
camera updates, updating their positions/colors instead of reallocating them.
Hover picking is skipped during drags. Export manifests are built on request,
removing atom/bond copies from camera rendering. Exported camera metadata includes
the retained fit; standalone HTML preserves it, honors zero rotation angles and
can explicitly refit after rotation.

## Reproduction

From `orca_workbench/web`:

```powershell
node tests/workbench-molecule-fit-frame.cjs
node tests/workbench-molecule-volume-resources.cjs
node tests/workbench-molecule-volume-lifecycle.cjs
node tests/workbench-molecule-standalone-camera.cjs
node tests/workbench-molecule-interaction-ui.cjs
node tests/workbench-molecule-canvas-ui.cjs
node tests/workbench-vibrations-ui.cjs
node tests/workbench-orbital-overlay-ui.cjs
npm run build
$env:WORKBENCH_DRAG_BASELINE = 'bae9401905cf36dee5ea277b17fe69adc218e0d4'
node tests/workbench-molecule-drag-benchmark.cjs
```

The benchmark loads baseline source read-only from Git. Run it without other
browser benchmarks. It uses three repeats of the same pointer drag in full-control
SVG126, Canvas1000 and WebGL126 synthetic scenes. Both variants use the same Vite
development pipeline and styles. Input-to-update measures DOM/Canvas mutation,
not GPU completion or physical display latency; headless animation callbacks are
not a hardware FPS guarantee. Reports remain under ignored `output/playwright/`.

## Verification and limits

Root independently passed all six browser interaction cases (SVG30, Canvas420,
WebGL30, compact SVG30, atom-free density and changing density bounds), with no
page errors. Each 120-event burst produced one camera commit while retaining the
full motion. Root also passed 9 fit/projection tests, 9 generated-standalone camera
tests, 10 connectivity tests, 6 bond/viewer model tests, density proportions,
volume metadata/export, vector export restoration, 180-update resource retention
and 60-update renderer lifecycle regressions. Existing Canvas export/selection and
vibration UI suites passed against the production build; orbital-overlay UI
(including settings export and 390px overflow) passed. Production TypeScript/Vite
build passed with the existing large-bundle warning. Root inspected the SVG,
Canvas, density and compact-view screenshots for retained styling.

Clean root benchmark repeat: Edge 153.0.4234.48, 1200 x 1040, three repeats of
48 real pointer steps. Median task CPU time per drag and median of repeat p95
input-to-update times:

- SVG126: 1955 -> 1870 ms CPU; 45.1 -> 45.0 ms update delay (essentially unchanged).
- Canvas1000: 3796 -> 3241 ms CPU; 198.2 -> 112.7 ms update delay (about 43% lower).
- WebGL126: 1174 -> 775 ms CPU; 20.3 -> 13.6 ms update delay (about 33% lower).

These are development-pipeline measurements, not production FPS promises. The
root repeated the complete benchmark without concurrent worker benchmarking
before retaining the final report. `output/playwright/molecule-drag-benchmark/report.json`
and `output/playwright/molecule-interaction/report.json` record the final runs.

Updated local Workbench: http://127.0.0.1:8765/; health and frontend checks passed.
Production asset: `index-B9LD1JtX.js`. Earlier Home/opening
changes remain separate and uncommitted. No remote push.
No universal frame-rate claim is made. Very large structures, many visible labels,
integrated GPUs and high DPI can still require substantial drawing work. Touch
pinch gestures, other browsers and physical multi-monitor/DPI transitions are not
certified by the mouse/headless regression suite.

## Observed agent roster

- `/root` — `gpt-6-astra / other / ultra`; implementation, integration, independent
  verification, checkpoint and Obsidian continuity; 3 direct workers.
- `/root/render_performance` — `gpt-6-astra / other / ultra`; retained renderer
  resources, lifecycle tests and interaction benchmark; 0 workers.
- `/root/interaction_audit` — `gpt-6-astra / other / ultra`; interaction audit and
  synthetic browser regression coverage; 0 workers.
- `/root/stable_projection` — `gpt-6-astra / other / ultra`; retained fit model,
  batched rotation projection and standalone camera tests; 0 workers.

All four agents completed their assigned work. Identities were observed in the
permanent runtime register. Workers supply
advisory evidence; the final validation record is the root's independent rerun.
