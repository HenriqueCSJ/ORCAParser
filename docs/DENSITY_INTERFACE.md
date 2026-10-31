# Density workspace: one active scientific view

The subsequent [2D section analysis refinement](DENSITY_SECTIONS.md) adds physical
plane placement, molecular context, quantitative probes/profiles, independent
contours and signed contrast while retaining this single-view decision.

Decision date: 17 September 2026. The user rejected the side-by-side 3D/2D
layout because it made both representations too small. The workspace now gives
the available plot area to one representation at a time. This is a decision for
this instrument and its available space, not a universal prohibition on multiple
scientific views.

## Research and interpretation

Only official application documentation was used for the design references.

| Reference | Documented pattern | Application to Workbench |
| --- | --- | --- |
| [ParaView: displaying data](https://docs.paraview.org/en/latest/UsersGuide/displayingData.html#multiple-views-in-paraview) | A central Render View is created by default. Splitting into additional views is explicit. Individual views can be maximized or made fullscreen; properties follow the active view and representation. | Give the active representation the full plot column; expose fullscreen and matching controls. |
| [ChimeraX: Volume Viewer](https://www.cgl.ucsf.edu/chimerax/docs/user/tools/volumeviewer.html) | Surface, mesh, volume and plane are display choices. Plane display exposes a slice slider and plane movement. | Treat surface inspection and section inspection as distinct tasks. |
| [ChimeraX: Orthoplanes](https://www.cgl.ucsf.edu/chimerax/docs/user/tools/orthoplanes.html) | Slices have a dedicated optional panel with model/orientation selection, a nearby slice slider, depth readout and keyboard movement. | Keep section position, orientation and color controls next to the section. |
| [3D Slicer: user interface](https://slicer.readthedocs.io/en/latest/user_guide/user_interface.html) | Users choose layouts and can maximize individual views; view controls may be temporarily revealed or pinned. | Let the user hide controls and reclaim space without losing the current view. |

These references support control locality and user-controlled view space. The
specific two-mode switch, retained React component and request caching are our
engineering choices. Slicer and ParaView also support multiple simultaneous
views; their documentation does not establish that tabs are always superior.
No user study or formal usability score is claimed.

## Bounded interface audit and implemented response

The initial live Workbench was inspected at its current state with AsC density
loaded. The selected `3D + section` mode produced a long stacked workflow at
1280 pixels; the source stylesheet split it into two columns above 1300 pixels.
The controls and molecular toolbar consumed additional space. Selecting Surface
or Section changed only the controls, allowing them to disagree with the visible
representation. Switching the representation unmounted the molecular viewer,
losing its internal camera state, and requested unchanged meshes/slices again.

1. **Open a field — repaired.** 3D is the initial view, occupying the entire plot
   column. No unseen section is requested. The split option is removed at every
   width. Field identity, units and cutoff remain visible.
2. **Inspect a section and return — repaired.** Selecting 2D displays one full
   section and its controls. Surface/Section controls also select their matching
   representation. The mounted molecular viewer preserves camera and appearance;
   section position, palette, limits and contours remain retained. Unchanged
   results reuse one bounded cache entry per representation.
3. **Concentrate on the active view — repaired.** Hide controls returns the
   inspector width to the plot; Show controls or a control tab restores it.
   Fullscreen uses the browser's fullscreen API and has an explicit Exit
   fullscreen action. The shared molecular command dock remains available.
4. **Relate a section to 3D — retained and clarified.** Section offers Inspect
   this plane in 3D. It selects the surface view and enables clipping at the same
   plane. Clipping controls are on Surface, where their result is visible.

Generation feedback remains visible independently of the selected representation
or hidden settings. Hidden controls stay mounted so switching or collapsing does
not cancel an active generation task. Section exports are offered in the section
view; molecular exports remain in the shared molecular viewer. The scalar data,
rendering identity and numerical generation implementation are unchanged.

## Verification and evidence limits

Root ran the production build, generation model tests, generation lifecycle
browser regression and the expanded real-backend volume regression. The latter
passed with explicit analytic software fixtures and two retained real CUBE
fields, including actual mesh/slice requests, arithmetic safeguards and CSV/PNG
exports. It checks one visible full-width representation, camera/component
retention, cache reuse, settings retention, hide/show controls, fullscreen
entry/exit and no horizontal overflow at 1620, 1280 and 390 pixels.

Root inspected saved screenshots from this run, including
`output/playwright/volume-ui/analytic-surface-fullscreen.png`,
`analytic-2d-1280.png` and `analytic-3d-390.png`. These are interface test evidence,
not scientific figures. The small-screen command dock is functional but consumes
a larger share of vertical space; desktop remains the main environment.

Root also reloaded the final application and reopened the unchanged generated
AsC 80-cubed field through a local CUBE roundtrip, verifying 3D, 2D, hide controls
and fullscreen/explicit exit in the actual in-app browser. This reused a field
already generated internally; no ORCA run or new density calculation was needed.

Keyboard section probing and accessible control names are retained. These checks
do not constitute a full screen-reader or WCAG audit. Browser-native Escape from
fullscreen was not certified by the automation; the explicit exit button passed.
The existing production bundle-size warning remains.

Pre-change tag: `checkpoint/density-layout-before-20260917` at `083e997`.
The preceding source/progress repair remains documented in
[INTERNAL_FIELDS.md](INTERNAL_FIELDS.md).
