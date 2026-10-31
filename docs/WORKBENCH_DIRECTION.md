# ORCA Workbench: scientific workflow and visual identity

Status: historical direction under revision. On 2026-09-16 the user rejected the implemented visual direction and the emphasis on a CASSCF pilot, requesting a full specialist behavior review and five distinct visual identity mockups. The [current exploration brief](VISUAL_IDENTITY_EXPLORATION.md) governs that next step; no visual direction is accepted yet. The [implementation record](WORKBENCH_REDESIGN_IMPLEMENTATION.md) remains a record of delivered code and technical checks, not user acceptance. Starting design checkpoint: `0351c8a`; pre-implementation checkpoint: `4b797a2`; preserved application checkpoint: `5a14668`, branch `orca-workbench`. Application verification does not constitute scientific figure approval.

## Product purpose

ORCA Parser makes ORCA results reliably accessible. ORCA Workbench helps a scientist understand, inspect, compare, and reuse those results.

Every module should be designed around the questions an expert in that property would ask. Completeness means that all supported evidence can be reached and exported with its context. A quiet interface means showing the relevant evidence at the right time, not discarding the rest.

The defining interaction is: select a scientific object, inspect its evidence, compare compatible objects, export the result and its data.

## Authority and continuity

This document governs future interaction design, visual identity, and development priorities. The [CASSCF brief](CASSCF_WORKSPACE_BRIEF.md) defines the first detailed pilot. The existing [property visualization standard](../orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md) remains the domain evidence reference. Where its older wording puts gates, claim matrices, ledgers, or protocols before the instrument, this document supersedes that presentation order. Retain necessary scientific qualifications beside the affected values and keep extended explanations in optional details.

Preserve the existing parser boundary, plugin registry, shared molecular viewer, shared Spectra instrument, and useful module controls. Spectra remains an existing reference for local controls and exports. CASSCF is the next pilot for deeper state and block navigation; it is not a reason to duplicate Spectra or the molecule viewer.

## Common module contract

Each module brief must answer these questions before implementation:

1. Who is using it, and which scientific decision or interpretation are they trying to make?
2. What is the scientific object: a state, orbital, density, tensor, normal mode, structure, cycle, or ensemble?
3. Which parser fields identify that object and establish its method, block, units, reference, and source?
4. Which instrument best explains it, and which controls belong next to that instrument?
5. What can be compared, what establishes correspondence, and what remains unmatched?
6. Which evidence is absent, partial, inferred, or unsupported?
7. Can the user reach all supported data, including values outside the initial preview?
8. Can the user export the figure, matching data, and settings without reconstructing the analysis elsewhere?

Keep these contracts in developer documentation and manifest metadata. Do not render the contract itself as the main user experience.

## Workspace behavior

### Scientific context stays visible

Use a compact context strip for the selected job, method, geometry/cycle, state/block, and relevant diagnostic status. Show only applicable fields. A generic `FINAL S1` card does not belong in every calculation family.

Treat parser completion, calculation convergence, data availability, and scientific adequacy as separate concepts. A successful parse or an evidence-count fraction is not a scientific quality score. Prefer precise labels such as `Parsed`, `Partial data`, `Convergence not confirmed`, or `Density source unassigned`.

### One main task at a time

Use a module-specific task switcher and one primary instrument, with a linked table or inspector. Keep secondary diagnostics and full method notes available through disclosure. Show context-sensitive warnings where they matter; opening a drawer must not be necessary to discover an invalid comparison.

For CASSCF, the task areas are States, Active space, Convergence, and Populations, with conditional Spin-orbit properties. Comparison is an action on selected objects and exports stay beside each instrument. Other modules choose their own task vocabulary.

### Controls stay near their effects

Place a state selector beside the state analysis, a density selector beside the population map, and the energy-reference selector above the views it changes. Controls shared by linked views belong at the top of that group. Keep the import queue collapsible after parsing; it must not consume a permanent large fraction of the analysis area.

Group navigation by purpose: calculation and structure; electronic structure; excitations and response; data and exports. Preserve specialist modules and provide contextual links between them. Charges & spin, Populations, and NBO should share population selection rather than presenting unrelated copies of the same scheme.

### Detail must be reachable

Keep complete data in the model. Rendering limits may use pagination, search, virtualization, or a stated threshold, but must report `shown / total` and offer complete access. Never silently discard states, configurations, nuclei, columns, or population passes in a view-model builder. Missing values remain missing; they do not become zero or a guessed state label.

Keep user choices per job and module, reset incompatible selections explicitly, and never carry an old state into a newly selected job. The same selected root should survive a move to its transition orbitals or spectrum when a valid mapping exists.

## Comparison and export contract

Comparisons must declare object A, object B, correspondence, units, energy reference, geometry, method, and relevant environment. Show unmatched or ambiguous objects. Root number, energy rank, or atom row index alone is insufficient for cross-job identity.

Provide one local Export menu with:

- Figure: SVG and PNG for supported 2D visuals; explicit dimensions/background. Additional formats only when actually supported and verified.
- Plotted data: exactly the selected points/rows with object identities, units, and transformation settings.
- Complete data: all supported rows for the selected analysis, independent of preview limits.
- Analysis settings: selection, filters, thresholds, reference, transformations, and concise source context.

Preserve numerical precision in data exports; choose readable display precision from the quantity and source resolution. CSV and JSON exports must distinguish original and derived values. Filenames should identify the job, module, selected object, and scope without exposing unnecessary absolute paths. Bulk export belongs in Exports; users should not need to visit it for one chart.

Use shared export components and style-aware serialization. A protocol JSON alone does not fulfill figure export. An SVG on the page alone does not prove that standalone SVG export works. Reopen actual downloads and compare their content with the selected view during implementation verification.

## Visual identity: a precise, quiet scientific instrument

Keep the current recognizable foundation: ORCA Workbench name, OW mark, light surfaces, dark header, blue action accent, and sans-serif typography. Use ORCA Parser consistently for extraction and ORCA Workbench for analysis. A new logo is not a prerequisite for improving the interface.

### Palette and semantics

Proposed baseline tokens retain current source colors: canvas `#F4F7FB`, surface `#FFFFFF`, primary text `#111827`, secondary text `#607080`, border `#DBE4EF`, primary action `#2563EB`, active/hover action `#1D4ED8`. These are a starting palette, not a claim that every existing color pairing passes contrast requirements.

Reserve status colors for status, and use text/icons alongside them. Domain accents may identify navigation groups but should not color every card. Scientific scales are independent of branding: use categorical palettes for states/series, sequential scales for unsigned magnitude, and signed diverging scales with an explicit zero where scientifically appropriate. Preserve labels, units, legends, line styles, and selection cues in monochrome and exported figures. Do not turn a heuristic occupation category into a universal red/green validity verdict.

### Typography and density

Use the current Inter/system stack without requiring remote font loading. Proposed baseline: 14 px control/data text, 14–16 px explanatory text, 18–20 px workspace headings, and 12 px minimum auxiliary labels. Use tabular numerals for aligned numerical readouts. Reserve monospaced text for identifiers, configuration strings, or code. Preserve subscripts, superscripts, signs, and units.

Use regular/medium body weights and semibold headings; avoid pervasive heavy bold and all-caps microcopy. Adopt a 4/8/12/16/24 px spacing scale and 6–8 px ordinary panel radii. Use borders and spacing for grouping; reduce repeated shadows, gradients, badges, and nested metric-card grids. Support comfortable and compact density without changing information availability.

### Resizing and access

Use desktop workspaces as the primary environment, including split-window use. At 1440 and 1280 px, keep the selected task and local controls visible. Around 1000 px and below, collapse intake/secondary inspectors and reflow the shell. Wide scientific grids may scroll locally; ordinary text and global actions should remain reachable. Test narrow layouts and zoom rather than relying on a global minimum width.

Use semantic controls, visible focus, keyboard selection, labels for chart controls, and a tabular alternative for plotted values. Hover must not be the only way to retrieve a value. Aim for WCAG 2.2 AA; assess actual contrast, keyboard behavior, reflow, and screen-reader output before claiming conformance. The W3C allows necessary two-dimensional scientific content to scroll, but that exception does not apply automatically to the whole interface: [reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html), [use of color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html), [contrast](https://www.w3.org/WAI/WCAG21/Understanding/contrast-minimum).

## Specialist direction for every registered module

This is the target behavior for the 26 current modules, not a declaration that it is all implemented. Existing capabilities should be retained and checked before adding replacements.

| Module | Scientist's question and primary work | Detail and comparison requirement |
| --- | --- | --- |
| Overview | What ran, what is available, and what needs attention? Compact job context and routes to analysis. | Separate parser health, calculation status, and capability availability; move architecture inventories to developer details. |
| Setup | Which model was actually used? Method, reference, basis/ECP, charge, multiplicity, environment. | Requested versus reported settings and block-specific differences. |
| SCF | Did this electronic solution converge? Block-scoped residuals, energy, algorithm events, spin evidence. | Thresholds, stopping evidence, stability when printed; distinguish convergence from validity. |
| Geometry | Which structure am I inspecting? Shared molecule, measurements, atom selection. | Coordinate frame, units, source step, stable atom identity, coordinate export. |
| Optimization | How did the structure evolve and why did optimization stop? Linked trajectory and residuals. | Selected-cycle geometry, criteria, incomplete trajectories, frequency/Hessian evidence when available. |
| Conformers | Which ensemble members matter under the stated model? Ranked structures and populations. | All members, temperature and energy basis, exclusions, degeneracy/weighting assumptions. |
| Surface scans | How does energy change along the printed coordinate? Profile linked to structures. | Converged/failed points, coordinate definition, energy reference, scan direction and gaps. |
| Orbitals | Which orbitals are relevant and what is their character? Ladder, occupations, spin, selected orbital. | Full orbital access, degeneracies, orbital provenance; real surface availability and viewer handoff. |
| NBO | What localized bonding and donor–acceptor evidence is present? NPA/NBO selection and interactions. | Density/pass, full contributions, method-specific quantities, supported orbital links. |
| Bond orders | How does bonding evidence vary across definitions? Molecule network plus matrix/table. | Source/threshold, distances, stable atom pairing, full weak-bond access. |
| Charges & spin | Where are charge and spin localized? Molecule map and fragment sums. | Density/pass and scheme selector, balance, sign, compatible comparison. |
| Populations | How sensitive are partitions to scheme and density? Detailed partition analysis. | Shared population model with Charges & spin/NBO; full atom and pass data, no scheme-only identity. |
| Densities | Which density exists and can it be inspected spatially? Source/artifact choice and real viewer. | Corrected/unrelaxed/relaxed/state-average distinctions; no decorative volume substitute. |
| Electrostatics | How are moments oriented and composed? Molecular frame and vector/tensor components. | Units, origin/frame when relevant, nuclear/electronic parts and density context. |
| Solvation | What environment and contributions were calculated? Model-specific terms and context. | Compare like quantities and explicit standard states; expose incomplete term sets. |
| Spectra | Which transitions make this feature? Shared sticks/envelope instrument. | Assignments, line shape, width, shifts, normalization, linked state selection and figure/data export. |
| Vibrations | Which motion explains this mode? Mode list and shared molecule animation. | Imaginary/low modes, IR/Raman quantities, scaling, thermochemical assumptions; reuse Spectra for spectral work. |
| Excited states | Which electronic state and transition am I analyzing? Root roster, ladder and character. | Multiplicity, method, block, printed root versus rank; all contributions, brightness and selection linkage. |
| Transition orbitals | What hole/particle pairs characterize the selected transition? Pair browser. | All pairs and weights, root mapping, actual orbital files, supported surface handoff. |
| CASSCF / NEVPT2 | What are the states, active space, convergence, and effects of correlation/mixing? See the pilot brief. | Averaging versus configuration weights, complete block/root/pass selection, valid method comparisons. |
| Coupled cluster | What supports this CC result and each EOM/STEOM state? Diagnostics and state analysis. | Reference/core/approximation context, residuals, amplitudes, method-specific roots and export parity. |
| EPR | Which spin-Hamiltonian quantities belong to this manifold? Tensor and frame selection. | All nuclei/isotopes, units, g/A/D/EFG context; separate tensors and approximations from a simulated spectrum. |
| Tables | Can I inspect every value? Searchable rows and selectable columns. | Units, identity columns, missingness, full versus filtered export. |
| Provenance | Which source and calculation block produced this value? Contextual source inspection. | Source spans when available, parser transformations and warnings, minimal interruption of analysis. |
| Raw data | What structured payload is actually available? Searchable schema and JSON. | Link back to selected scientific object and export full or explicit subset. |
| Exports | Can I reuse this analysis without losing its meaning? Clear export scope and format. | Job/object selection, data/settings agreement, incomplete data notices, reproducible downloads. |

## Architecture and development sequence

All ORCA text extraction remains in ORCA Parser. Add missing context there, with parser tests. Workbench adapters may select, convert units, sort, join verified identities, and compute explicitly named display transformations. They must not recover missing chemistry with text searches or undocumented guesses.

Extend the existing module contracts rather than adding a second registry. Introduce a shared selected-object/compare context and typed capability checks. Preserve method-specific adapters; generic components must not erase domain semantics. Consolidate duplicate table/export controls when the relevant module is migrated.

Deliver incremental, usable checkpoints:

1. **Semantic foundation and high-priority defects.** Fix unsafe state joins, unknown multiplicity labels, population-pass shape/context handling, QDPT block scoping, and convergence-status distinctions. Add small, distributable fixtures for reordered, repeated, partial, and missing data.
2. **CASSCF pilot.** Implement the selected-state workflow, linked active-space/convergence/population tasks, explicit QDPT variants, and complete-data access. Preserve all supported current analyses.
3. **Export parity and shell refinement.** Add common figure/data/settings actions to the pilot; reduce import/header overhead; remove architectural readiness scoring from the main instrument. Consolidate semantic visual tokens and verify resizing/keyboard behavior.
4. **Migrate related families.** Apply the contracts to Excited states/Transition orbitals/Coupled cluster/EPR, then population/density/orbital families, then structure/ensemble/scan families. Preserve working SCF, Optimization, Spectra, and Vibrations interactions while bringing remaining gaps into the same standard.
5. **Persistent analysis projects.** Design saved selections, comparison sets, annotations, and reproducible reopening once object identity and export semantics are stable. Do not mistake today's in-memory job queue for a persistent project model.

For each module, require an expert task walkthrough, source-correct selections and comparisons, all-data reachability, reopened downloads, and relevant partial/large-input tests. Reuse existing regressions and add tests for meaningful failure cases. Test counts, chart counts, source counts, and screenshots alone do not establish scientific correctness.

## Iteration record

The original guideline/brief iteration was design-only. Its live audit covered intake, a parsed-job overview, CASSCF entry, and population/state access using one existing local output. Other module findings came from source inspection. The original private screenshot report stays under ignored `output/interface-review-2026-09-16/`. The later implementation is documented separately in the linked implementation record, with its own checks and limits.

Observed agent roster: `/root` — `gpt-6-astra`, family `other`, effort `ultra`, integration/live review/guideline, completed, 2 workers; `/root/casscf_review` — same observed identity, advisory CASSCF review, completed, 0 workers; `/root/module_review` — same observed identity, advisory module review, completed, 0 workers. Starts were verified in the permanent identity ledger.
