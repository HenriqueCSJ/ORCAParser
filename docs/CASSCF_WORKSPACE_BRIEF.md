# CASSCF / NEVPT2 workspace implementation brief

Status: implementation brief and acceptance direction, 2026-09-16. Parent direction: [ORCA Workbench](WORKBENCH_DIRECTION.md). Audit baseline: `0351c8a`; pre-implementation checkpoint: `4b797a2`. Findings below record the original audit. See the [implementation record](WORKBENCH_REDESIGN_IMPLEMENTATION.md) for delivered changes and verification limits. These documents do not certify the scientific values of a loaded calculation.

## User outcome

A scientist can identify every electronic state in its calculation and multiplicity/symmetry block; inspect its character, orbital and density context; understand convergence; compare supported method stages; and export the chosen analysis with complete data. The first screen makes that workflow obvious without displaying every panel simultaneously.

## Existing capability to preserve

`orca_parser/modules/casscf.py` already retains active-space settings, CI-step blocks and root weights, printed configurations, macro iterations, NEVPT2 corrections, QD-NEVPT2 Hamiltonians and corrected density/orbital data, QDPT variants, spectra, and repeated population passes. Population parsing delegates to shared population modules. Parser CSV/JSON and the generic Workbench table exports already provide useful data access.

`MultiReferenceWorkspace.tsx` already presents active occupations/composition, dominant configurations, convergence, PT2 shifts, QDPT levels, population-pass labels, and a generic state ladder. Its long explanatory method material is in a collapsed drawer. Improve selection, scope, completeness, and export rather than rebuilding those capabilities from scratch.

## Source-confirmed priorities

Paths below are relative to the repository. Line anchors describe the inspected baseline and may move during implementation.

| Priority | Finding | Source anchor and required change |
| --- | --- | --- |
| P0 | State comparisons use a global `state` ordinal before root/multiplicity. Reordering can associate different states. | `orca_workbench/web/src/modules/MultiReferenceWorkspace.tsx:1836`, `:1887`; use explicit identities and correspondence. |
| P0 | Parser assignment joins can discard block identity too. This is not only a display problem. | `orca_parser/modules/casscf.py:2048`; `_root_lookup` uses `(multiplicity, root)` and assignment decoration prioritizes global state ordinals. Preserve occurrence/block and ambiguous matches. |
| P0 | QDPT displays `blocks[0]`, while g/D summaries can take first tensors aggregated from other blocks. | `MultiReferenceWorkspace.tsx:600`; scope the whole instrument to one explicitly selected variant. |
| P1 | Population schemes are read from `sections` as an array, although the parser provides an object and `section_keys`. Labels are not pass selectors. | `MultiReferenceWorkspace.tsx:702`; `casscf.py:1201`; use authoritative scheme keys and pass payloads. |
| P1 | Averaging weights are retained but not displayed. A route can be marked OK from generic state evidence. | `casscf.py:501`; `MultiReferenceWorkspace.tsx:1352`; show block/root averaging weights separately from configuration weights. |
| P1 | Convergence absence can be reduced to false; one-point histories are omitted and phase flags do not survive the chart adapter. | `casscf.py`, `_parse_convergence`; `MultiReferenceWorkspace.tsx`, `CasscfConvergencePanel` and `buildCasscfMacroPoints`; distinguish explicit failure, incomplete output, and unconfirmed status. |
| P1 | Preview limits restrict 8 configuration cards, 16 PT2 states, 40 first-variant QDPT levels, and 28 pass labels. | Owning panels in `MultiReferenceWorkspace.tsx`; retain complete models and provide searchable detail/explicit counts. |
| P1 | Dedicated actions export method/claim JSON but do not export the CASSCF charts locally. | `MultiReferenceWorkspace.tsx` imports and download actions; add figure plus matching data/settings via shared exports. |

These are source risks, not a claim that an incorrect state association was reproduced in the single live sample. Likewise, the generic state-table CSV export is already complete; it should be preserved.

## Scientific identity and correspondence

Treat a record identity and a relationship between records as different things.

- Record identity: job/calculation occurrence, source section or block occurrence, method/stage, block index, multiplicity, symmetry/irrep when printed, and original root or relativistic-state identifier. Include geometry/cycle and density-pass identity where applicable.
- Presentation labels: printed root, global state ordinal, energy rank, and chemical annotation remain distinct fields. Show `M=2, root 0` rather than inventing a singlet label for a doublet or unknown multiplicity.
- Correspondence: a separate link between identified records, with its basis (`reported`, `unambiguous parser join`, or `user assigned`) and unresolved cases. Merely including method in an identity is not enough to match states across methods.
- Inferred ownership: retain the parser's source spans and label inferred population context as inferred. An ambiguous pass remains unassigned. Do not deduplicate two passes because their population-scheme names match.

The ORCA manual defines state averaging over blocks and roots and permits separate weighting. Therefore the design must expose the averaging model as its own information, independent of the CI configuration weights. [ORCA CASSCF documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/CASSCF.html).

NEVPT2 may correct only selected roots, and its orbital/canonicalization choices matter. Missing corrections must remain absent rather than being filled with zero. [ORCA NEVPT2 documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/NEVPT2.html).

After QD mixing or SOC, do not imply preserved pure-state character merely by connecting equal ordinal numbers. Use printed mixing/eigenvector information when available; otherwise state that correspondence is unresolved. Distinguish nonrelativistic CASSCF, NEVPT2, QD-NEVPT2, and the selected QDPT/SOC variant.

## Proposed interaction

### Entry: States

The compact header shows job/method, CAS definition, block/multiplicity coverage, and reported convergence status. The default task is States: a complete, searchable state roster linked to an energy ladder and a selected-state inspector. Let the user return directly to another last-used task for the same job.

The roster offers block/multiplicity, method stage, and energy-reference controls. Essential columns are printed root, multiplicity/block, energy and reference, and character summary. Additional fields belong in selectable columns. Keep absolute energy and relative excitation energy distinct. Preserve ground states at zero energy as valid values.

The inspector shows full printed configurations, their weights, dominant contributions, and linked orbital/density evidence for the selected state. A top-contributor preview reports how much printed weight is shown and offers all configurations. Do not renormalize a truncated printed CI list to 100% without explicit labeling.

Always distinguish three different meanings of weight: state-average optimization weight, configuration weight within a state, and any thermal population. They must not share an unlabeled `Population` field.

### Active space

Show the active orbital roster, occupation pattern, atom/AO composition, and source orbital type. Explicitly identify state-averaged versus state-specific and corrected versus uncorrected occupations. Keep block/root averaging weights accessible here and from States.

Select an orbital to reveal contributions and link to the shared molecular viewer when a real orbital artifact exists. A composition diagram is not an orbital surface. Do not imply occupations alone prove that an active space is adequate. Make any heuristic thresholds inspectable and label them as diagnostics.

### Convergence

Show optimization phase, reported stopping evidence, energy changes and residuals on labeled scales. Offer orbital/CI/density diagnostics only when supplied, with parsed thresholds when available. Mark final-print-only records separately from optimization iterations. A one-point or incomplete history still deserves a readable record.

Distinguish `Converged (reported)`, `Not converged (reported)`, `Incomplete output`, `Not confirmed`, and `Not applicable` according to actual evidence. Parser success is a separate status. Missing a success phrase is not, by itself, evidence of explicit failure. Convergence does not establish the best active space or global solution.

### Populations

Start with a density-pass selector carrying method/stage, block/root when established, source span, and explicit/inferred/unknown ownership. Then choose a population scheme or density quantity. Feed that selection into the existing shared population model and molecular viewer; do not create new population parsers.

Offer atom values, spin/charge balance and selected fragment sums. Compare two compatible passes with explicit atom correspondence and A/B labels. A scheme change and a density change are separate operations. State-specific corrected natural occupations must not be silently substituted for the state-averaged CASSCF occupations.

### Spin-orbit properties, when available

Select the QDPT variant by printed mode and diagonal-energy model. Keep levels, mixing/eigenvectors, g/D tensors, thermal populations and spectra attached to that variant; do not aggregate tensors across variants into a single summary. Every parsed level is reachable, with a visible preview count.

Show temperature and degeneracy context when a thermal population is available. Distinguish thermal population from atomic charge/spin population and CI weights. Link to EPR and Spectra through explicit selected-state/variant context.

### Compare

Allow within-calculation block comparisons, method-stage comparisons, and later cross-job comparison. Start with two selected objects or small explicitly chosen sets. Show changed context next to the compared quantity, including unmatched states and different references.

For relative-energy comparisons, expose whether each method uses its own selected ground/reference state or a common baseline that is mathematically available. A difference of excitation energies is not the absolute PT2 correction to a state's total energy. Export these as separate named quantities. Never draw a matched connector solely because roots have the same rank.

## Exports

Every supported analytical chart has a local Figure / Plotted data / Complete data / Settings action. State CSV carries method, occurrence/block/root, multiplicity, symmetry when present, absolute/relative energy, units and reference. Configurations should also be available in long form with state identity, occupation string, coefficient/weight semantics, and printed coverage. Convergence export retains phase and status. Population export carries density-pass and atom identity. QDPT export carries variant and level identity.

Use shared SVG/PNG serialization and download controls. Preserve existing parser CSV, JSON, Markdown and HDF5 routes where supported. A local figure export must reopen with the same labels, legend, units, selected scope, and values. Do not place a long interpretation protocol on the figure canvas.

## Implementation slices and acceptance

### A. Correct selection foundations

Add a typed CASSCF adapter and explicit identity/correspondence model. Fix upstream parser joins where source context exists; leave unresolved context explicit when it does not. Preserve source-compatible fields or document schema migration. Repair the population object/array mismatch and scope QDPT selection. Add shared unknown/partial statuses without falsifying older payloads.

Required cases: identical root numbers in distinct blocks; same multiplicity in multiple symmetry/occurrence blocks; reordered method states; selected/uncomputed NEVPT2 roots; QD mixing without unique character mapping; multiple QDPT variants whose tensor sets differ; unknown population ownership; no convergence phrase; truncated and single-point histories.

### B. Make the scientist workflow navigable

Implement States, Active space, Convergence, Populations and conditional Spin-orbit tasks. Keep one selected object coherent across their linked views. Show all averaging weights separately from configurations. Use progressive disclosure rather than fixed data loss. Keep export and comparison actions local.

Acceptance: a user can reach the last parsed root, configuration, population pass, column, and QDPT level; identify their source and method; change a block without retaining another block's tensors; and navigate using the keyboard. Test large inputs and a job switch that invalidates the old selection.

### C. Prove export agreement and usability

Download and reopen actual figures and data. Compare exported object keys, row counts, selected references, numerical values and display transforms with the active view. Test full and filtered exports separately. Verify standalone styles, long state labels, degenerate states, missing values, and local scrolling at desktop/split-window sizes.

Existing CASSCF smoke checks in `orca_workbench/web/tests/workbench-ui-smoke.cjs:3288` provide useful coverage of panels and protocol downloads. Add tests for the semantic failures above; counting plots cannot verify state correspondence. Use small synthetic/distributable fixtures in normal CI and optional private real outputs for broader integration. Keep private outputs and screenshots out of source control.

The pilot is implemented only when A–C are satisfied. Any later scientific artifact approval remains subject to its applicable owner review; this brief is not that approval.
