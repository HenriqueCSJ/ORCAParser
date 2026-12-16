# Density display controls

The shared field viewer supports generated wavefunction fields and imported CUBE grids. These display changes do not alter the density engine or the input samples.

## Molecular proportions in density views (19 September 2026)

Fixed the default appearance of oversized atoms and apparently short bonds.
Surface fitting previously reduced the projected distances between atoms while
leaving their sphere radii fixed in pixels. A sufficiently wide surface could
make bonded atoms overlap even though their source coordinates were unchanged.

Density/orbital scenes now size the molecular scaffold in the same coordinate
scale as its positions. The existing shared style is calibrated at 50 pixels per
angstrom: atom radii, bond thickness, multiple-bond offsets and outlines scale
together as surface bounds, viewport or zoom change. This is a display-style
calibration, not a new atomic radius dataset. Orthographic atom sizes and bond
widths no longer acquire an artificial depth-size adjustment in these scenes;
depth shading remains. The ordinary Geometry viewer keeps its existing defaults.
The shared WebGL renderer and SVG/Canvas fallback consume the same sizing data.
No coordinates, bond inference, scalar samples or surface geometry are changed.

Root validation: new density-proportion regression passed across fit extents,
390/720/1360-pixel viewports, zoom, depth, unchanged coordinates and legacy
defaults; existing connectivity suite (10 tests), orbital-overlay UI suite and
TypeScript/production build passed. Root manually inspected compact and wide
fabricated density scenes in the browser, including the default ball-and-stick
appearance, with no console errors. These are synthetic software fixtures; no
new electronic-structure calculation or scientific figure approval is claimed.
The broad specialist suite was not rerun; the existing bundle warning remains.
The live 8768 Workbench serves `index-CSvlEjAQ.js`; health/page checks passed.
Reload a Workbench page to load the corrected viewer code. Existing server
processes were retained and the temporary test server was stopped.

Observed roster (model / family / effort): `/root` and
`/root/density_proportions_review` both `gpt-6-astra / other / ultra`.
Root implemented, verified and recorded the fix (complete, 1 worker); the worker
investigated, added the regression and reviewed (complete, 0 subagents).

## Isosurface cutoff

The cutoff, logarithmic slider, signed-surface selector and opacity control are immediately above the 3D molecular viewer. They remain available with the settings sidebar hidden. Mesh sampling, colors, wireframe, mapping and clipping remain in Surface settings.

- The number is the **absolute field value**, in the active field's units. It is not a fraction of the electron population, an orbital occupation, or an enclosed-probability target.
- The slider spans weak and strong levels logarithmically. Exact numeric entry also accepts positive values outside the slider interval, including very small scientific-notation values.
- Reset restores the source's initial display suggestion. Input values are not rounded after user entry; only the initial suggestion and slider-generated numbers receive display precision.
- A missing level crossing is explained. Invalid/zero cutoffs do not request a surface.
- When only the cutoff changes, the existing mesh remains visible during preparation. Its own cutoff remains in the heading and exported molecular-view metadata until the replacement arrives. Field, mapping, sign and mesh-stride changes do not reuse an incompatible mesh. View-settings export waits for a completed surface.

## Quantitative sections

3D and 2D occupy the plotting area one at a time. In 2D, plane direction, position, contrast and range controls stay near the plot even with the sidebar hidden. Plane placement through atoms or a point/normal, colormap, explicit contour levels and molecular context remain in Section settings.

1. Use Whole field for a consistent range while stepping through sections. Current section changes the range adaptively; a nearby notice makes this explicit. **Lock current range** copies the displayed bounds into Fixed range for comparison. These are color limits, independent of the 3D cutoff.
2. The color bar reports how many finite section samples lie below and above the displayed limits. End triangles identify saturation. Exact-bound samples are not counted as clipped; unavailable samples are separate. Raw probes and CSV values are unchanged. The notes and markers are embedded in SVG/PNG export. Contours-only display does not claim color clipping.
3. Optional numeric contour labels identify magnitudes independently of color and sign. At most one label per level is placed, omitting crowded labels. Negative contours remain dashed; positive contours solid; zero dotted. Contour levels remain raw field values under asinh contrast.
4. Pin a sample to inspect its Cartesian position and value. The selected row/column follows parallel planes of the same field and grid basis. Coordinates and values update with the section. Field, dimensions, units or basis changes clear the selection.
5. Open the profile panel and choose **Two points in this plane** to select endpoints on the map, or assign pinned samples as A/B. The profile follows physical distance on the actual plane, including skew planes. Its shared bilinear sampler refuses extrapolation and preserves unavailable-data gaps. Profile CSV includes Cartesian positions, fractional grid coordinates, distance, raw field values, units and interpolation method. Existing grid-u/grid-v profiles retain the original samples.

## Limits

Profiles between two points are in-plane interpolations of the retained section, not an independent wavefunction evaluation or an automatic atom-to-atom bond analysis. More profile samples do not add spatial information. Pinning follows grid coordinates through parallel sections; it does not lock a fixed point in three-dimensional space. Color clipping counts cover all retained section samples, not only the current zoomed viewport. A contour label can be omitted when there is no readable placement.

Finite-grid convergence, native wavefunction validity and source-specific relativity limitations remain governed by [internal field generation](INTERNAL_FIELDS.md), [CASSCF sources](CASSCF_FIELDS.md), and [native sources](NATIVE_FIELDS.md). UI verification is not scientific approval of an exported figure.

## Validation on 18 September 2026

- 59 Python volume/section tests passed.
- Surface cutoff model, slice geometry, section model/placement/loader and new section-analysis numerical tests passed.
- New server-rendered component test verifies clipping diagnostics and numeric contour labels inside export markup, plus contour-only behavior and profile choices.
- TypeScript and production build passed; the existing large-bundle warning remains.
- Live in-app browser: retained BiC CAS quartet-root-0 spin CUBE; cutoff 0.00485734 to 0.002 changed 328 to 380 mesh triangles; slider keyboard adjustment and zero-cutoff feedback worked with the sidebar closed. The pending label retained the old mesh's cutoff.
- Live 2D: pin [13,12] survived z = -0.311676 to +0.311675 angstrom; Fixed range remained unchanged. With limits 0 to 0.006, the plot reported 20 saturated samples out of 576 finite samples while preserving the inspected value 0.024286. Contour labels at 0.0005, 0.002 and 0.01 were visible. Two pinned endpoints produced a profile spanning approximately 0.88155 angstrom. No browser errors were reported.

The retained 24-cubed CUBE is a coarse software-verification example, not a grid-converged density demonstration. Automated browser suites were not rerun; actual interface checks used the in-app browser. Screen-reader, touch and exhaustive display-size compliance are not claimed.

The focused review also consulted established visualization behavior in ParaView's official [color mapping](https://docs.paraview.org/en/latest/ReferenceManual/colorMapping.html#color-mapping-parameters) and [Plot Over Line documentation](https://docs.paraview.org/en/latest/Tutorials/ClassroomTutorials/beginningPlotting.html).
