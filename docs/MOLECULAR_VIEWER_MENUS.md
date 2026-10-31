# Molecular viewer menus

17 September 2026. The user likes the molecular viewer's direction and requested more professional, less messy menus. This iteration changes the shared control surface and disclosure behavior; it preserves the molecular renderer and scientific models.

Pre-change checkpoint: `checkpoint/viewer-menus-before-20260917` at `6a8c54e`.

## Findings and implemented organization

The old dock gave many quick controls equal emphasis, wrapped menus onto the side of the control area, and opened full-width panels. Property coloring and its scale were separated. The revised dock has a menu row and one immediate camera strip: Rotate, Pan, Fit. Related settings stay together:

| Menu | Controls |
| --- | --- |
| View | Projection, orientation presets and roll, axes, zoom, reset, focus |
| Appearance | Representation, atomic radii, element colors, background, depth, hydrogen visibility |
| Properties | Atom coloring, palette, color scale, dipole vector and scale |
| Labels | Visibility, independent property labels and selected stack, density, placement, size and colors |
| Bonds | Source and cutoff, drawing and thickness, value labels, rings, contacts and bond classes |
| Measure | Atom picking, distance/angle/dihedral, value labels, saved measurements, CSV/JSON |
| Inspect | Existing property legend, orientation and selected-atom/local-environment readouts |
| Export | SVG, configurable PNG, standalone HTML, quick 4x PNG |

Controls use aligned labels, restrained borders, visible section headings and quieter secondary hints. Panels are bounded and scroll within the available workspace. The inspector retains its existing scientific content. Narrow-window placement accounts for the navigation rail, scroll containers and scrollbar width.

`MoleculeViewerControls.tsx` owns grouping, `MoleculeMenuBehavior.ts` owns shared opening/positioning/dismissal, and `MoleculeViewer.tsx` retains scientific state and camera actions. NBO and other shared-viewer consumers inherit the same controls. No alternate NBO toolbar was introduced.

## Interaction contract

- One panel opens at a time. Opening a panel leaves the molecular canvas in place.
- Outside pointer/focus dismisses it; Escape closes it and returns focus to its summary.
- Left/Right and Home/End navigate summaries. Down opens a panel and focuses its first enabled control. Native Enter/Space/Tab remain available.
- Panels follow scroll and resize. On a narrow dock they may extend beyond the dock, but remain within the visible workspace.
- Closing a menu preserves settings, atom selection and recorded measurements.

## Root verification

1. Production TypeScript/Vite build passed. The existing large-bundle warning remains.
2. All 15 specialist model suites passed. No parser or scientific-model changes were made.
3. Built UI opened a retained 44-atom RDB vinyl payload. Representation switching, automatic van der Waals radii in space filling, hydrogen hiding (44 to 27 atoms and back), NPA coloring, atom/property labels, projection, and Pan were exercised.
4. Atom picking saved one distance measurement; it remained recorded after closing and reopening Measure. Measurement export controls remained enabled for that record.
5. Root inspected Appearance, Properties, Labels, Bonds, Measure, Inspect and Export; checked one-open-panel behavior, keyboard opening/navigation, Escape focus return, outside dismissal and unchanged canvas placement.
6. Layout was inspected at 1280x720, 800x700 and 390x844. The final small-window Export panel had no horizontal content overflow and remained inside the scrollable workspace. Temporary viewport override was reset.
7. NBO was reopened with explicit geometry and showed the shared eight-menu dock and 44 atoms.
8. Legacy monolithic smoke-test menu interactions and expectations were updated and syntax checked. The entire legacy smoke suite and new downloads were not executed this iteration; prior export verification remains historical evidence.

Local screenshots are in ignored `output/playwright/viewer-menus/`: `01-before-toolbar.png`, `02-before-style.png`, `11-final-small-390.png`, `12-final-appearance-desktop.png`, `13-final-nbo-shared-menu.png`. Intermediate screenshots document issues corrected during inspection.

This is an implementation completion record, not acceptance of the overall Workbench redesign or formal approval of a scientific render.

## Agent roster

| Agent | Observed model / family / effort | Work | Status | Direct workers |
| --- | --- | --- | --- | --- |
| /root | gpt-6-astra / other / ultra (identity state partial) | Shared menu behavior, styling, build/model checks, browser verification, checkpoint and project notes | Complete | 1 |
| /root/viewer_menu_structure | gpt-6-astra / other / ultra | Menu inventory, controls regrouping, legacy test compatibility | Complete; advisory, root reverified | 0 |
