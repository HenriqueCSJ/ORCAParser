# Quantitative 2D section workspace

17 September 2026. Pre-change checkpoint:
`checkpoint/section-analysis-before-20260917` at `2da5122`.

The user requested a useful scientific 2D representation. This iteration turns
the existing grid image into a section analysis tool while keeping the established
Workbench styling and one full-width representation at a time.

## Bounded interface audit

The root inspected the current application with a signed Gaussian software
fixture, explicitly labelled as a test rather than a molecular calculation.
The exact before screenshot is retained as
`output/section-analysis/01-before.png`.

1. **Find a meaningful plane — previously limited.** Only grid-axis planes and
   a sample-index slider were available; no molecular context explained where
   the plane lay. The new workflow supports retained grid planes, the nearest
   grid plane through an atom, an exact plane through three atoms, and an
   arbitrary point/normal plane. Position is reported in Angstrom; plane
   orientation and normal offset are explicit.
2. **Read the field — previously incomplete.** A transient mouse probe and one
   pair of contours shared the 3D cutoff. New controls add zoom/pan, pinning,
   physical coordinates, independent contour levels, zero contours, contour-only
   display and signed asinh contrast. Molecular projection provides ORCA atom
   identities and clearly identified near-plane context.
3. **Extract and reproduce — previously limited.** Section CSV/PNG were already
   available. Self-contained SVG, raw line-profile CSV and complete plane/scale/
   overlay/view settings now accompany them. A line profile follows a retained
   section row or column through the pinned sample.

The baseline retained useful physical axes, signed field values, unknown imported
units and the full-width 3D/2D switch. These were preserved. The audit concerns
this bounded analysis flow; it does not establish formal WCAG compliance or
general usability through a user study.

## Scientific interaction references

Only primary application documentation informed the comparison:

- [ChimeraX Orthoplanes](https://www.cgl.ucsf.edu/chimerax/docs/user/tools/orthoplanes.html):
  local plane movement, depth, keyboard interaction, zoom and translation.
- [ChimeraX volume](https://www.cgl.ucsf.edu/chimerax/docs/user/commands/volume.html):
  explicit orientation, normal, offset, spacing and slab concepts.
- [ParaView Slice](https://docs.paraview.org/en/latest/UsersGuide/filteringData.html#slice):
  a plane defined by origin/normal; slicing and clipping are distinct operations.
- [ParaView color mapping](https://docs.paraview.org/en/latest/ReferenceManual/colorMapping.html):
  explicit fixed/automatic limits, missing-data colors and restrictions of
  ordinary logarithmic scales.

The chosen three-atom workflow, bounded sampler, signed asinh transformation and
module boundaries are Workbench engineering decisions, not claims that these
reference products require exactly this interface.

## Physical and numerical contract

- A native grid section returns retained float64 samples without interpolation.
- An arbitrary section samples a physical parallelogram using trilinear scalar
  interpolation. U/V vectors are full spans, endpoints included; float64 rows
  vary along U. Skewed and left-handed source grids use the full affine transform.
- Outside the sample envelope is **unavailable**, encoded as binary NaN and
  displayed grey. There is no extrapolation or zero padding. Only floating-point
  boundary roundoff within the documented 64-ulp grid-index tolerance is snapped.
- Three atoms are explicitly ordered: A-to-B defines U; A/B/C define the normal.
  Repeated or nearly collinear atoms are rejected. The default triplet seeks
  separated, noncollinear atoms rather than silently fitting a plane.
- Normal offsets have units of Angstrom. The overlay depth controls which atoms
  are projected onto the plane; it does **not** average or integrate the field.
  Inferred display bonds retain their inferred identity. Atom labels remain
  zero-based ORCA notation, such as `0-C`.
- The section samples and the 3D clipping plane use the same physical definition.
  A 3D clipped surface is a spatial orientation aid, not a second section image.
- Fixed color limits and asinh width persist as a plane moves. Current-section
  contrast is an explicit alternative. Signed diverging maps anchor neutral
  color at zero even with asymmetric negative/positive limits.
- Asinh is a display transform only. The legend is inverted back to actual
  field values; probes, contours, profile CSV and section CSV retain raw values.
  Ordinary log scaling, which would discard negative values, is not substituted.
- Raster display uses nearest section samples. Contour interpolation occurs on
  scalar samples with bilinear marching squares and an asymptotic saddle decider;
  it does not interpolate colors to invent apparent nodal structure.
- Skew planes retain Euclidean geometry. Rulers use orthonormal in-plane distances;
  the perpendicular ruler is identified as v-perpendicular where needed. Grid
  crosshairs and row/column profiles follow the actual source-section axes.
- Zoom/pan does not request new field samples or alter raw values. During plane
  movement the last completed section remains visible with its own physical
  label, while an update indicator identifies the requested plane. Completed
  intermediate planes advance during a sustained drag. Section/profile export
  stays disabled until the requested plane is displayed. Invalid definitions
  hide the plot. Parallel-plane movement preserves magnification; a changed
  field/orientation resets it. A pin resets when its sampled plane changes.
- Arbitrary sections are bounded to 512 by 512 samples. Increasing section
  resolution adds no underlying wavefunction information and does not certify
  source-grid convergence.

## Implementation boundaries

The existing Parser owns CUBE and wavefunction interpretation. No ORCA text parser
was added to the Workbench. `volumes.planar_section` and the `/section` adapter
reuse retained scalar samples. `volumeSectionModel` owns physical plane
construction; `VolumeSectionControls` owns placement controls;
`volumeSliceModel` owns projection/scale/probe/profile/contour geometry;
`VolumeSlicePlot` owns the interactive display. `volumeSectionLoader` owns the
single active section read, replaceable latest target and bounded recent-section
cache. Atom colors and inferred connectivity reuse the shared molecular helpers.

The density-generation physics limitations in `DENSITY_PHYSICS.md` continue to
apply, including printed-versus-binary source identity, X2C picture-change and
finite-grid convergence. Better section controls do not remove those limits.

## Verification

Root numerical/backend verification passed 83 focused tests. New tests exercise
known affine/trilinear scalar fields independently, arbitrary orientation,
skew/left-handed grids, boundary equivalence, unavailable regions, singleton
source dimensions and malformed requests. Plane model tests cover atom ordering,
normal offsets, rotation, collinearity and reciprocal-axis atom placement.

The production build passed (151 modules). The placement, section-model,
existing slice-model and generation-model checks passed. The existing actual
volume browser regression also passed with two retained real fields, including
the single-view invariant, cached switches, surfaces, field arithmetic and
exports.

The new actual-backend browser regression passed on the final build. It checks
an independent affine software field, atom and arbitrary planes, scalar
interpolation and missing-data masks, rejected degenerate planes, cache-label
identity, preserved zoom during parallel movement, the exact 2D/3D clipping
round-trip, pinned values, raw profiles, settings and CSV/SVG/PNG exports.
It caught a shared SVG-export defect that discarded `image-rendering`, causing
PNG colors to be smoothed between samples. The shared serializer now preserves
that property; exported interior pixels match the native sample RGBA exactly.

Root reviewed the saved final UI screenshot
`output/section-analysis/02-after.png`, the responsive browser screenshots and
the exported PNG. The browser report is
`output/playwright/volume-sections-ui/report.json`. At 1280 and 1008 pixel window
widths, the smallest numeric section labels measure about 9.8 and 10 screen
pixels; controls scroll independently without displacing the plot. The
390-pixel layout has no horizontal overflow, but its numeric labels remain
smaller (about 7.8 pixels), so a desktop window or fullscreen is preferable for
detailed inspection. This is not a claim of completed mobile accessibility.

Software fixture exports and UI screenshots are diagnostic test evidence,
not approved publication figures. No new ORCA calculation was run in this
iteration. The existing source-grid and wavefunction-identity limitations
remain explicit.

## Continuous position slider follow-up

Pre-change checkpoint `checkpoint/section-slider-before-20260917` preserves
`4c12044`. The previous 90 ms trailing debounce postponed every read until input
stopped and hid the plot in the meantime. Section requests now start on the
next animation frame, with one request in flight and only the newest queued
target. Recently visited planes are reused from an LRU cache bounded by 24
entries and a conservative 16 MiB payload allowance. No density recalculation,
image crossfade or invented intermediate scalar field is involved.

The visible section keeps its exact values, physical label and coordinates
together. Raster generation is memoized in the same render as the contours and
labels, eliminating the earlier one-frame possibility of old colors beneath
new metadata. A stable status area avoids vertical plot movement while pending.
An older network completion cannot replace a newer cached selection; invalid
planes, field changes and unmounting cancel pending work safely. Failed reads
retain the correctly labelled earlier plane and disable exports until recovery.

Focused loader tests cover sustained input, coalescing, cache entry/byte limits,
cache/network races, cancellation, field disposal and failure recovery. The
existing numerical section model and full actual-backend section browser suite
pass, including exact export colors and the 2D/3D round-trip. The production
build passes with the existing bundle-size warning. This is software behavior
verification, not a publication-figure release.

Root reran the delayed-response scrub regression on the final build: 121 slider
events produced 20 section requests with at most one in flight; 11 intermediate
planes appeared during movement, without blank frames or plot-size changes.
The final 1,681 exported samples and coordinates matched the analytic fixture.
A cached revisit took two observed frames (17.5 ms in this run) without HTTP.
These are bounded software-fixture observations, not a general frame-rate
guarantee. The test deliberately adds 150 ms per response. An earlier short
gesture failed the intermediate-count threshold because of a browser
route-fulfillment timing outlier; the initial report is retained and subsequent
request-stage timings separate that delay from backend sampling. The passing
report is `output/playwright/volume-section-scrub/report.json`.
