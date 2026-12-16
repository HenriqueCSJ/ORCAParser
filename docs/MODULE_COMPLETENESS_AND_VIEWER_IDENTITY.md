# Specialist completeness and the molecular viewer's identity

Status: recovered requirements and source review, 2026-09-16. This is a design and implementation contract, not a declaration that the modules are complete. No application code changed during this review. The earlier implementation and both mockup rounds have not been accepted as the product's visual direction.

Implementation began subsequently at the user-authorized checkpoint `afe4f08`. The dated source findings below describe that baseline; use [implementation and verification](SPECIALIST_INSTRUMENT_IMPLEMENTATION.md) and the [current 26-module review](MODULE_CAPABILITY_REVIEW.md) for repaired behavior and remaining gaps.

## The correction

The user clarified that coherent workflows and shared controls are necessary but insufficient: **each module must be a complete specialist instrument**. Spectra, Vibrations, Orbitals, Bonding and the molecular viewer were named explicitly. CASSCF is one domain among all 26 registered modules; it is not the universal screen template or the sole priority.

The molecular viewer already has an identity developed through detailed user feedback. Recover that intent before changing it. Consistency means shared behavior and recognizable controls, not identical arrangements or removal of domain-specific capabilities. Browser delivery does not change the requirement to behave like scientific software.

## What the original conversations actually established

The original authored instructions were reread in the June 22, June 28 and June 30 development conversations, including later messages through July 1. Dates below identify the instruction, not necessarily its implementation date. Obsidian retains the exact local session references for continuation.

- **June 24–25:** explanatory panels had squeezed the results into a minority of the screen. Controls were too far from their instruments. The user requested removing audit/gate prose, not merely collapsing it. Retain the underlying analysis and source information as usable controls and on-demand inspection. `CLAUDE_WORKLOG.md` preserves this change.
- **June 26–28:** the viewer was refined through cage/endofullerene examples, opaque atoms, depth ordering, neutral bonds, coherent zoom, conventional interaction, independent measurement labels, configurable property labels and stable tool placement. These were substantive product decisions.
- **June 28:** the user said the default molecular rendering was already "super fine" and requested the old "charming 2D" appearance as **an additional mode**. The default was not to be replaced. The original attached clipboard image is no longer available at its recorded path; its exact pixels have not been recovered. The explicit instruction and subsequent schematic implementation are available.
- **June 28:** the user requested a full vibration inspector: useful spectral processing, smooth atom displacement, local animation controls, a mode picker immediately below the molecule, complete mode information, thermochemistry and exports. The instruction was explicit: "Browser is just the medium."
- **June 30:** the master Spectra plan consolidated shared plotting, processing, comparison, styling, annotation, selection and exports into one adaptive engine. Spectra itself does not contain a molecule. Vibrations retains the molecule, displacement analysis, thermochemistry and its specialist context. This later direction supersedes interpreting the earlier family specialization as a mandate for separate plotting engines.
- **July 1:** the user explicitly liked the Spectra plugin because it "feels like a real software", then requested remaining controls and completeness checks. Preserve that useful foundation and finish its migration.

These statements are historical decisions, not approval of every current screen. Neither the recent rejected redesign nor an arbitrary old checkpoint defines the desired final product.

## Molecular viewer preservation contract

The viewer's identity is both visual and behavioral. Preserve these characteristics while improving implementation:

1. **A recognizable molecular rendering.** Shaded, opaque atoms; readable spatial depth; neutral structural bonds with geometric multiplicity; conventional element palettes. Property coloring is deliberate and separately configurable. Do not assign arbitrary colors to bond classes.
2. **Correct occlusion.** A bond behind an atom must be hidden; a foreground cage bond must remain in front of an internal atom. Preserve joint depth ordering of atoms and bonds rather than simply drawing all atoms last.
3. **Distinct representations.** Keep the developed default and the additional schematic/2D-like mode. Covalent and van der Waals radius models must have meaningful, visibly different behavior. Representation choice is not an excuse to flatten the viewer into a generic preview.
4. **Predictable manipulation.** Coherent camera zoom scales atoms and bonds together; screen-space rotation, right-button pan, fit/reset and click-versus-drag discrimination remain stable. Picking must not accidentally rotate the molecule.
5. **Smart, independent labels.** Labels start unobtrusively and allow density, size, color/contrast, selected properties and placement control. Atom coloring and label properties are independent. Multiple properties can be displayed coherently. Measurement and bond-order labels have their own toggles and styling, independent of global atom labels.
6. **Scientific interaction.** Atom/pair selection, retained distance/angle/dihedral measurements, property maps and correctly defined vectors belong to the viewer. Keep coordinate-derived connectivity distinct from bond-order annotations; arbitrary matrix entries must not become structural bonds.
7. **Local, stable controls.** Tools sit beside the instrument without covering the molecule or resizing its canvas whenever a menu opens. Embedded contexts use appropriate control profiles. For Vibrations, the mode picker and animation controls remain immediately below the animation.
8. **Matching outputs.** Vector/raster/standalone exports must preserve the selected representation, camera, radii, labels, vectors and scientific settings. Complete measurement/session export requires more than a snapshot of the latest measurement.

Historical anchors include `6329cbc` (neutral bonds), `e87d4562` (later neutral multiplicity geometry), `ec0d0726` and `f50ee6b0` (depth/opaque atoms), `8a484611` (camera), `b3bab36f` and `ab5ba07` (radii), `1fe7ab1` (schematic mode), `3fe8205c` and `796d674a` (stable toolbar/menu placement), and the June 28 label/measurement refinements. They must be read chronologically; intermediate defaults were deliberately revised.

The current core is in `MoleculeViewer`, `MoleculeViewerScene`, `MoleculeViewerControls`, `moleculeRenderPrimitives` and `MoleculeGeometryBonds`. The recent redesign commit `5a14668` did not replace these core viewer files. Source presence is not a fresh visual or interaction test.

Every module displaying a molecule must use this shared capability with domain inputs. Sharing only a few drawing primitives is insufficient if camera, picking, measurements, label behavior or export fidelity diverge between modules.

## The five named instruments: what completion means

### Electronic Spectra

Preserve the current master workbench's adaptive datasets, independent series styling, sticks/envelopes, processing, annotation, selections, reference import and exports. Complete these operations together:

- Select the actual calculation, method, repeated table/block and transition identity; distinguish signed signals and different physical quantities.
- Use appropriate line shapes, FWHM, axis conversions, shifts, normalization and ranges. Keep source quantities alongside transformed values, and record processing assumptions.
- Select peaks, transitions and ranges; inspect all contributors; retain named selections; navigate to the corresponding state/NTO evidence and return with settings intact.
- Compare compatible calculated/imported spectra, inspect residuals and supported alignment/area metrics, and distinguish display overlays from scientifically meaningful numerical comparisons.
- Control colors, widths, dashes, opacity, sticks, labels, legends and annotations per series. Export the exact figure, plotted curves, complete/filtered/selected transitions, selections and reusable settings.
- Migrate the existing canonical/NTO assignments, per-transition editor, sensitivity fan and reference alignment before removing the legacy electronic plotter. Preserve each useful operation without retaining two competing engines indefinitely.

The same engine can support other families through explicit adapters. An available generic table or a future-family label is not proof of scientifically correct emission, vibronic, EPR, NMR or other spectral support.

### Vibrations

Preserve the existing IR/Raman and shared molecular animation core. A specialist must be able to:

- Select any mode and inspect frequency, available intensity/activity, reduced mass, force constant, displacement and reported classification with the correct geometry and calculation block.
- Distinguish raw, scaled and shifted frequencies; imaginary/low-frequency diagnostics; Raman activity versus a derived intensity model, including its laser and temperature settings.
- Animate actual atom displacement smoothly, with local play/pause, amplitude, speed, vector visibility/scale, alignment, fit and representation controls. Mode changes should retain an intentional camera/view state.
- Inspect all displacement rows and all available thermochemistry terms, with temperature, pressure, units and reported assumptions. Missing vectors or scalar fields remain explicit.
- Use shared spectral processing and export behavior while retaining mode-specific analysis. Export all/selected modes, displacement data, thermochemistry, plots and the settings needed to reproduce them.

A reduced control profile is appropriate; a separate inferior molecular renderer is not. Large molecules and missing displacement data are required review cases, not peripheral exceptions.

### Orbital analyzer

Preserve the occupation-aware energy ladder, spin lanes, fractional occupations, degeneracy handling, unit controls and data/figure exports. Complete the scientific object behind that view:

- Select orbital source, method/stage/block, spin and printed orbital index. Keep repeated orbital tables separate unless a justified relationship is explicitly represented.
- Inspect all occupied, partially occupied and virtual orbitals with meaningful precision; missing occupation is unknown, not automatically unoccupied. An incomplete spin channel is not proof of a restricted calculation.
- Persist selection across the ladder, searchable orbital rows, available atom/fragment composition and corresponding molecular view. Support comparisons only with a declared reference and correspondence.
- Associate actual volume artifacts with the selected orbital and geometry before offering surface inspection. Presence of an unrelated cube file is not surface readiness. Controls for phase, isovalue and representation apply only when the necessary data can actually be rendered.
- Export selected/complete orbital data, scientific identity, ladder and supported surface views with their settings. Use [Densities](DENSITY_VIEWER.md) to generate supported fields from saved or printed wavefunctions, or import a matching CUBE grid. Reserve the external handoff for unsupported sources and optional comparisons.

### Bond inspector

Preserve distinct bond-order definitions, thresholds, distances, structural context, matrices, valence and comparisons. Complete the linked analysis:

- Select the source definition, density/pass/block and matching geometry. A bond order is not a unique universal quantity; comparisons retain source identity and use the same atom mapping.
- Select a pair consistently in the molecule, full sortable/filterable table, matrix and comparison view. Retain the full underlying dataset regardless of display thresholds or viewport limits.
- Use the shared interactive viewer, including camera, picking, measurements and representation controls. A static shared drawing does not satisfy the same inspection behavior.
- Distinguish structural connectivity from numerical bond-order annotations and distance-based inference. Examine weak interactions without silently deleting them during source construction.
- Export complete/filtered/selected pairs and matrices, with geometry/source/cutoff context and a figure matching the current view.

### Molecular/Geometry viewer

The preservation contract above is the starting point. Complete geometry/source selection, persistent camera and scientific selection, reproducible overlays, the entire retained measurement collection, and consistent embedding/export behavior across consumers. Test ordinary molecules, cages/endofullerenes, dense labels, heavy elements, property maps and animated geometries. Improve generic geometry handling rather than hard-coding individual molecule families.

## Concrete current gaps reverified by the root

These are source findings at the preserved application baseline, not new download or browser reproductions. Their existence is sufficient to prevent a specialist-complete claim; the corresponding fixes still require meaningful regression and interaction checks.

| Finding | Source location | Required correction |
| --- | --- | --- |
| Converted spectral stick coordinates are exported with the original source unit. | `SpectraMasterWorkbench.tsx`: `buildMasterStickPoints` and `buildStickRows`. | Export plotted coordinates with the display unit; retain native values/units separately and test a nonlinear axis conversion. |
| Master peak and stick lists stop at 12 and 80 entries, respectively. | `SpectraMasterWorkbench.tsx`: peak/transition list rendering. | Provide complete searchable/paged or virtualized access; counts and export scope must agree. |
| Useful electronic operations remain in a second, legacy plotter. | `SpectraWorkspace.tsx`: legacy electronic plotter and its assignment/editor/alignment controls. | Migrate capabilities explicitly into the shared instrument before retiring the old implementation. |
| Bond sources are truncated to the strongest 2,500 rows before downstream analysis and export. | `BondingWorkspace.tsx`: source-row construction. | Retain all source rows; apply limits only to display or explicit selections, never silently to the scientific dataset. |
| Bond rendering shares primitives but uses a fixed rotation instead of the full viewer interaction. | `SharedMoleculeScenes.tsx`: `SharedMoleculeBondOrderScene`. | Expose the same viewer behavior with bond-specific inputs and controls. |
| Orbital extraction picks the first property family and combines its tables without retaining each point's block identity. | `OrbitalsWorkspace.tsx`: `findOrbitalPoints`. | Preserve source/block identity and provide explicit selection before aggregation or deduplication. |
| Missing orbital occupation is treated as unoccupied; a lone spin channel falls into the restricted branch. | `OrbitalsWorkspace.tsx`: occupation and channel classification. | Represent unavailable/incomplete evidence explicitly. |
| Orbital surface readiness can be set by any available 3D surface artifact. | `OrbitalsWorkspace.tsx`: surface readiness/handoff. | Require a verified association to the actual selected orbital and geometry. |
| The molecular view manifest receives the latest measurement rather than the entire retained measurement collection. | `MoleculeViewer.tsx`: export manifest construction. | Persist/export all retained measurements and their identities/settings. |
| Vibration vectors and bond animation have atom-count limits. | `VibrationsWorkspace.tsx`: mode-view animation flags. | Review performance and fallback behavior on representative large systems; do not equate a missing display with absent source data. |

Further worker findings include limited displacement/thermochemistry previews, comparison compatibility, geometry-block association and several bond previews. These are follow-up inspection targets; they were not all independently reverified by the root in this iteration.

## Shared implementation without flattened modules

Maintain one molecular viewer, one spectral engine, reusable complete-data grids, common export/session machinery and a scientific selection transport. Domain modules own object identity, valid comparisons, physical meaning, available controls and the arrangement appropriate to the investigation. ORCA text extraction remains exclusively in ORCA Parser; the Workbench consumes structured data.

Do not replace a working specialist capability merely to make the screen match another module. Conversely, copying a renderer into a second module is not acceptable preservation: extend the shared instrument with a domain adapter/control profile.

For **every** module, completion requires a recorded capability checklist covering source/block identity, all available domain data, useful analysis, interaction, comparisons, missing/incomplete cases, complete-data access, reproducible outputs and session behavior. Demonstrate the actual operations on retained real results, including large and repeated-block cases. A feature label, a screenshot, a passing build or a worker recommendation alone does not establish completion or user acceptance.

All 26 modules remain in scope; the inventory is in [VISUAL_IDENTITY_EXPLORATION.md](VISUAL_IDENTITY_EXPLORATION.md#module-review-coverage-required). This iteration recovered detailed history and reviewed source for the five named instruments. It is not a completed audit of the other 21 modules.

## Implementation order and review boundary

1. Preserve the molecular identity and useful Spectra/Vibrations behavior above; use these as concrete existing foundations.
2. Correct unit/data-loss/identity defects and establish shared context, complete-data and export contracts. Do not begin with another visual reskin.
3. Finish the named instruments' domain gaps and shared-viewer/spectral migration, using explicit capability checks rather than feature-count claims.
4. Apply the same depth of review to every remaining module, with layouts and controls derived from its specialist tasks.
5. Review visual identity in functioning software with real data. Typography, density, spacing and navigation should support the instruments; preserve the molecular viewer's established character.

This complements [SCIENTIFIC_WORKBENCH_BEHAVIOR.md](SCIENTIFIC_WORKBENCH_BEHAVIOR.md): complete modules and coherent investigations are separate requirements that must both be satisfied. Documentation completion here does not mean application implementation or scientific-output approval.
