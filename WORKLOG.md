# Project worklog

Development checkpoints appear in reverse chronological order.

## 2026-09-20 - One molecular viewer engine

Optimization comparison now supplies structure layers to the shared MoleculeViewer
instead of owning camera/projection/drawing. Population maps and density sections
delegate molecular glyphs to a shared projected geometry layer; disconnected legacy
renderers removed. One camera owner, optional Live fit off, per-view export targets.
Root verified architecture, interaction and optimization regressions, population
workflow, actual-backend section workflow, model/component tests and production
build. Desktop/390px comparison checked; existing bundle warning retained. The
updated broad smoke comparison block was syntax checked, not fully rerun.
Implementation, validation, limitations and observed four-agent roster:
[One molecular viewer engine](docs/MOLECULAR_VIEWER_ENGINE.md).

## 2026-09-20 - Molecular viewer robustness and optional live fit

Shared viewer now keeps camera scale/pivot stable by default, with optional Live
fit beside Fit in full and compact viewers. Atom-start drags, precise pan and
cursor-centered zoom, wheel units and cancellation/capture recovery are repaired;
input is committed once per frame. Canvas cache reuse, retained WebGL resources,
batched projection matrices and lazy export data reduce camera overhead. Existing
molecular styling, measurements, mode animation and exports are preserved.

Root passed model/lifecycle/export regressions, all six interaction cases,
existing Canvas/vibration/orbital UI suites and production build. Clean repeated
benchmarks showed 43% lower Canvas1000 and 33% lower WebGL126 input-to-update
latency; SVG126 was unchanged. These are local synthetic development-pipeline
measurements, not universal FPS promises. Existing bundle warning remains.
Full changes, verification, limits and observed roster:
[Viewer interaction robustness](docs/MOLECULAR_VIEWER_INTERACTIONS.md).
Updated Workbench: http://127.0.0.1:8765/; health/page checks passed. Obsidian task
and project notes updated. Scoped checkpoint; prior unrelated Home/opening edits
preserved; no push.

## 2026-09-19 — Correct density-view molecular proportions

Fixed atoms retaining constant pixel radii while surface fitting shrank bond
distances. Density scenes now scale the shared atom/bond style with molecular
coordinates; WebGL and SVG/Canvas fallbacks agree. Ordinary Geometry defaults,
source coordinates, inferred connectivity and density data are unchanged.
Root density-proportion regression, 10 connectivity tests, orbital-overlay UI
regression, build and compact/wide synthetic browser inspection passed. Live
8768 serves index-CSvlEjAQ.js. Scoped checkpoint and Obsidian notes record the
iteration; earlier Home/opening edits remain uncommitted. No push. See
[density display controls](docs/DENSITY_DISPLAY_CONTROLS.md).

## 2026-09-19 — Orbital overlays and paired spin selectors

Implemented side-by-side alpha/beta checkbox lists with occupations, sequential
multi-orbital generation and overlays on the shared molecule with individual
visibility controls beside the viewer. Exact source identities, compatible
geometry/units, cancellation/stale-response handling and complete scene exports
are preserved. Root passed seven focused regressions, TypeScript/build, desktop
synthetic-fixture checks and live health/page checks; narrow overflow is covered
by the browser regression. No new electronic-structure calculation or scientific
figure approval. Scoped git checkpoint includes the orbital changes and
[full record](docs/ORBITAL_OVERLAYS.md); earlier Home/opening-progress changes
remain uncommitted. Obsidian task and project-state notes updated. Running
Workbench: http://127.0.0.1:8768/; synthetic preview stopped. No push.

## 2026-09-19 — Output opening progress

Added persistent opening activity with real backend stages, filename, elapsed
time, batch counts, results-loading feedback, reconnection and retry. Fixed
overlapping/stale batch polling and aborts superseded detail downloads. Retained
the current Home layout and all parser extraction/scientific semantics.

Root: 33 Python tests, focused loading lifecycle browser regression, TypeScript,
production build, desktop/390px delayed-fixture inspection and live launch checks
passed. Existing bundle-size warning remains; no full specialist suite or
large-file performance benchmark. Updated instance runs on 8768; the prior
8767 instance remains available with its in-memory calculations/fields.
Full behaviour, runtime, limits and observed roster:
[Output opening progress](docs/WORKBENCH_OPENING_PROGRESS.md). Obsidian project
state and the dated task note mirror the iteration. No commit/push.

## 2026-09-18 — Product Home and Compound authoring direction

Latest user steering: all three Home visual concepts were rejected; set aside
drastic changes. Incremental polish is implemented on the existing layout:
Lucide icons, subtle icon colors, visible hints, format labels, softer cards,
hover/focus treatment, better empty-state copy and accessible link cues. Pinned
`lucide-react` 1.47.0; build, desktop/390px inspection and path disclosure passed;
no browser console errors. No analysis behavior changed. The user has not yet
accepted the visual result. Obsidian records the rejection and the scoped polish.

Added a dedicated Home with file/folder/path intake, direct field-viewer entry,
current-batch navigation and a clearly planned input/workflow builder section.
Home preserves the mounted analysis workspace. Intake submissions are guarded;
picker cancellation preserves selection and screen switches transfer focus.
Read official ORCA 6.1 Compound introduction, language reference, examples and
tutorial; documented typed connections, structured loops/conditions, shared
resources and a graph-to-script compiler as future design, without generating
inputs or executing calculations.

Production build and root live-browser Home/navigation checks passed; existing
bundle-size warning remains. Desktop and narrow layouts were inspected. Native
pickers and the full specialist test suite were not rerun. Broad smoke intake
selectors were updated and syntax-checked. Full scope, limits, sources and observed
agent roster: [Home and Compound direction](docs/WORKBENCH_HOME_AND_COMPOUND.md).
Obsidian project state and the full dated task note mirror this iteration.

## 2026-09-16 — Source reconciliation and documented checkpoint

Branch: `orca-workbench`. Source commit: `61bc9e0` — `Reconcile Workbench development and harden startup and batch handling`.

The mixed old-main/new-local checkout was reconciled with the existing August
development branch. Original overlapping files and duplicate metadata remain in
the ignored `.codex_recovery/2026-09-16_reconciliation/` hold. Later parser and
Workbench work was preserved. Startup discovery, shared output naming, batch
failure handling, selected-job request races, and wheel assets were repaired.

Validation: **124 Python tests passed, 1 skipped** (missing real Raman sample),
**1 deselected** (optional scientific renderer). Frontend build, focused mocked
browser regression, isolated wheel installation/startup/assets, whitespace, and
privacy checks passed. Broad visual/export smoke was not rerun; the existing
frontend bundle-size warning remains. No calculations or remote push occurred.

See the [complete handoff](docs/RECONCILIATION_2026-09-16.md) for source lineage,
architecture, exact Python test commands, preservation details, known follow-ups,
and the runtime-observed agent roster. Obsidian project state and task records
are synchronized with this checkpoint. Git background maintenance has finished.
This worklog is now included in the documentation checkpoint; the historical
entry below is preserved and does not claim current validation or identity.

## 2026-06-25 21:24 — UV-Vis (Spectra) flagship: tool-first redesign, prose removed

This change was made on the `orca-workbench` branch.

Scope decided with user: make Spectra the flagship tool-first module; **remove** (not collapse) the gate/ledger/protocol/audit/claim-language prose panels.

Files changed:
- `orca_workbench/web/src/App.tsx` (42,815 -> ~41,020 lines, -1,795)
- `orca_workbench/web/src/workbenchModules/pluginManifest.ts` (Spectra entry)
- `orca_workbench/web/src/workbenchModules/modulePresentation.ts` (Spectra entry)
- `orca_workbench/web/tests/workbench-ui-smoke.cjs`

What changed (Spectra):
- Removed Spectra `ModuleAuditDrawer` + 8 prose panels (interpretation gate, method audit, assumption ledger, mapspc profile, exchange package CSV/JCAMP/manifest, simulation protocol, calibration ledger, bandshape route ledger) and deleted their 21 dead builder/helper functions + dead `const` computations.
- Kept the instrument: stick + broadened-envelope plot (Gaussian/Lorentzian/pseudo-Voigt, FWHM, shift, normalization, window), band table (width/area + contributors), transition editor, sensitivity fan, comparison overlay, SVG/PNG + band-CSV export.
- Moved `SpectrumDiagnosticsPanel` to **below** the plot (was above, pushing the chart down).
- Preserved the useful calibration action as a compact **"Align to reference"** button; dropped the ledger prose.
- Rewrote the Spectra manifest/presentation text from a 200-word run-on + 30/35-item lists to concise, honest, instrument-focused copy; evidence checklist now lists only real parser signals.

Verification (all PASS): `tsc --noEmit`, `vite build` (pre-existing chunk-size warning only), `node --check`, and the **Playwright UI smoke (exit 0, no console/page errors)** against a local server on :8765 with the default Diox TDDFT sample. New green checks: align button present, diagnostics below plot, evidence chips >= 4, exports intact.

Implementation notes
- The smoke test's Setup + **SCF** interaction blocks were accidentally clobbered by a mis-anchored patch during this session and **reconstructed** from the current (unchanged) Setup/SCF DOM so their assertions (`exit 43`/`exit 44`) pass again. If you had unrelated uncommitted tweaks in those exact smoke sections, double-check them.
- The 4 changed files were re-normalized to CRLF to match the repo convention.

Next: roll the same prose-removal + instrument-first pattern across the remaining ~22 modules (~134 prose components left); consider code-splitting App.tsx.
