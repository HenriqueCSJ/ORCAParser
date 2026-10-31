# Scientist-oriented Workbench implementation

Date: 2026-09-16. Branch: `orca-workbench`.

The user requested a checkpoint before implementation. The clean-tree checkpoint is `4b797a2`, immediately after the product direction and CASSCF brief at `04d97ba`. All changes described here follow that checkpoint.

## Interaction and visual identity

The shared application shell now groups analyses by scientific purpose. Intake collapses after parsing; the calculation queue and selected analysis remain accessible. The overview presents calculation context and analysis links. Developer architecture information and extended method references are optional disclosures, not readiness scores in the main workspace.

`workbenchTheme.css` owns application colors, typography, spacing, focus treatment, and responsive behavior. Neutral surfaces and one blue action color distinguish controls from scientific data colors. Module color scales retain their domain meaning. The stage, sidebar, inspector, and wide data regions scroll independently where needed. New module work must follow [WORKBENCH_DIRECTION.md](WORKBENCH_DIRECTION.md).

The shared table component supports complete row access, all-column selection, text and nested-data search, explicit preview counts, and full or filtered CSV. Column discovery covers every row and retains nested values as JSON. A module may choose useful initial columns, but all columns remain selectable and the full export retains them.

The shared plot menu exports the local SVG, PNG at a selected scale, plotted data, and analysis/export settings. Background choices are applied to the exported SVG and PNG. Exported figures retain their scientific axes and necessary legend/reference information; data and settings remain separate reusable files.

## CASSCF / NEVPT2

The default task is States. Active space, Convergence, Populations, and conditional Spin-orbit tasks separate different scientific questions without removing their data.

- State inspection exposes method stage, block, multiplicity, root, printed state label, energy reference, and all retained configurations. State-averaging weights are separate from configuration weights.
- Direct CASSCF/NEVPT2 comparisons use supported correspondence. Ambiguous or unmatched records remain explicit. QD eigenstates do not inherit uncorrected root character merely because their numbers coincide.
- Convergence distinguishes reported convergence, reported failure, incomplete output, and unconfirmed status. Iteration phase and final-printing information remain available.
- Population analysis selects a density pass, scheme, and quantity. All retained passes and nested scheme fields can be inspected and exported. Unknown density ownership remains visible.
- Spin-orbit inspection selects the QDPT variant and its own levels, eigenvectors, g matrices, and D tensors. A tensor from one variant is never shown as if it belonged to a variant lacking that tensor.

The parser retains occurrence/source context and avoids joins by ordinal position. Repeated or incompletely identified candidates are not silently overwritten. CSV/Markdown reports carry explicit convergence status while preserving legacy parser boolean compatibility. The parser still selects the existing first summary for repeated calculation summaries; it has not become a complete multi-calculation history model.

## Related module corrections

Excited states and transition orbitals retain access to full root, transition, and NTO-pair arrays. Unknown and non-singlet/non-triplet multiplicities are no longer labeled as singlets. Coupled-cluster state matching includes available energy evidence. Conformers retain access to the entire ensemble; EPR exposes all nuclei and ranks the advertised largest hyperfine magnitude correctly. Orbitals, conformers, scans, excited states, coupled cluster, EPR, and density dipoles use local plot/data/settings exports.

Density shows actual parsed source/file availability. The decorative volume illustration and controls that implied a working volumetric renderer were removed. A listed cube or density source does not imply a spatial surface was loaded or rendered.

The shared shell, table, and visual treatment apply across the 26 registered modules. This implementation does not imply every future specialist feature in the direction document is already delivered. Persistent projects, general cross-job comparison/selection, and a real volumetric renderer remain separate development work. Existing molecular and spectra instruments are retained.

## Verification

- Production TypeScript/Vite build.
- Focused CASSCF parser tests plus existing CASSCF and Workbench service/server/app tests: 75 passed.
- CASSCF frontend model: 23 retained semantic assertions passed, including reported method-occurrence correspondence and explicit parser-mapped block identity.
- Job-detail race regressions: stale success/error suppression, selection clearing, and polling behavior passed.
- Scientist-workflow browser regressions: complete rows/columns/nested values; full versus filtered CSV; SVG, PNG, data and settings downloads; CASSCF roots/density passes/QDPT scoping; TDDFT multiplicities; EPR nuclei; density availability; responsive controls.
- Migrated broad reference-output smoke: passed for the default TDDFT output across 19 available domains, with zero browser errors or unexpected scroll containers. This run did not exercise CASSCF-specific broad-smoke branches; the model/synthetic suites and live CASSCF review cover that pilot.
- Real-output walkthrough used existing CASSCF and TDDFT outputs. The final CASSCF review confirmed 20 roots across two blocks, the common reported energy reference, parser-mapped NEVPT2 blocks, selection of the last of 22 density passes, three QDPT variants and variant-scoped tensors, convergence history, and 1280/990 px layouts. It parsed files only; no ORCA calculations were launched.

The pre-existing large frontend bundle warning remains. Scientific figure/table publication approval, accessibility certification, and optional external-renderer integration are not claimed by these application checks.
