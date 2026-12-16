# Orbital overlays and paired spin selectors

Implemented 19 September 2026. The user selected multiple orbital amplitudes
overlaid on the same molecule, with independent visibility controls.

## Using the controls

1. Choose an orbital source in the field workspace. Alpha and beta channels
   appear side by side, with searchable, independently scrolling checkbox lists.
   Each orbital retains its zero-based index and supplied occupation; missing
   occupations are explicitly unknown.
2. Select any combination and generate the selection. Fields are generated one
   at a time, with batch progress and cancellation. Completed fields are retained
   if a later item fails or the remaining queue is cancelled.
3. Use **Show orbitals together**, beside the viewer controls, to show or hide
   each loaded orbital, including the active one. Each layer has a phase color
   pair. Cutoff, signs and opacity are shared across the visible layers.

The selector sidebar widens while paired orbital lists are present. Occupation
labels stay on one line; full values also remain in accessible labels and titles.
Visibility, phase signs and surface settings survive switching workspace views.

## Data and lifecycle boundaries

- Selection preserves exact channel, spin, orbital index, occupation, source
  route and MO block identity. Alpha and beta partners are never inferred.
- Overlays require orbital amplitudes with equal known units and matching ordered
  atoms, elements and coordinates within 1e-6 angstrom. No geometry alignment,
  amplitude addition or scientific extraction is performed in the frontend.
- Existing generation and surface APIs are reused. A batch owns one generation
  ticket; selecting another field or changing the scene prevents late completions
  from replacing the user's current view. Completed fields remain available.
- Superseded mesh requests are cancelled. The bounded cache retains at most
  12 entries and 32 MiB of encoded mesh strings. Responses belong to their exact
  field and cutoff; stale partner meshes cannot appear under a newer cutoff.
- Visible orbital bounds contribute to camera fitting. Failed or pending selected
  meshes disable image export with an explanation until the scene is complete.
- SVG, camera JSON and settings exports retain layer identities, occupations,
  source metadata, cutoff, visibility and phase colors. The SVG phase legend
  wraps with the number of layers. CUBE download explicitly targets the active
  orbital; an overlay is not exported as a summed scalar field.

## Verification

Root reran and passed these focused regressions from `orca_workbench/web`:

- `node tests/workbench-orbital-scene-model.cjs`
- `node tests/workbench-volume-scene-export-model.cjs`
- `node tests/workbench-volume-generation-model.cjs`
- `node tests/workbench-volume-surface-model.cjs`
- `node tests/workbench-orbital-overlay-ui.cjs`
- `node tests/workbench-orbital-generation-ui.cjs`
- `node tests/workbench-volume-generation-ui.cjs`
- `npm run build` (TypeScript and production build)
- `git diff --check`

Coverage includes exact spin/occupation selection, sequential generation,
cancellation, partial failure, unmount/pending-request cleanup, stale responses,
geometry/unit rejection, independent visibility, export readiness, complete
SVG/settings/camera identities and a 390-pixel overflow check.

Root also inspected the desktop interface using deliberately fabricated
triangle meshes: selected alpha and beta MO 11 with different occupations,
generated both in sequence, inspected the shared scene and phase legend, and
checked visibility controls. Long fractional occupations fit the paired lists.
No browser console errors were observed. These fixtures test software behavior;
no physical orbital figure was generated or scientifically approved. No new
electronic-structure calculation was launched. Backend/scientific calculations
were unchanged; the broad specialist suite was not rerun. The existing Vite
bundle-size warning remains.

## Runtime and checkpoint scope

The running Workbench at http://127.0.0.1:8768/ serves the updated frontend;
health and main-page checks passed, with asset `index-MYKUogC-.js`. Its backend
process is retained. The earlier 8767 process is also retained to preserve its
in-memory calculation/field store. The temporary synthetic preview was stopped.

This checkpoint contains only orbital selection, overlay, shared export changes,
their focused tests and this document. Earlier Home and output-opening-progress
edits remain separately uncommitted. No push was requested or performed.
Obsidian project state and the dated orbital-overlay task note record the exact
checkpoint and current runtime.

## Observed worker roster

All three agents were recorded by the runtime identity ledger as model
`gpt-6-astra`, family `other`, reasoning effort `ultra`.
Worker conclusions were advisory; root reran validation before handoff.

| Canonical agent | Work | Final status | Subagents |
| --- | --- | --- | --- |
| `/root` | Overlay state/lifecycle, shared viewer integration, fixes, final checks, checkpoint and project notes | Complete | 2 |
| `/root/orbital_selection_generation` | Paired selector and sequential generation, tests and advisory review | Complete | 0 |
| `/root/orbital_overlay_review` | Shared export metadata/legend, regression coverage and advisory review | Complete | 0 |
