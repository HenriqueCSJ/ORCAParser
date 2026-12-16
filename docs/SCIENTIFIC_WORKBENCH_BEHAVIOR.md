# Workbench: scientific operations before visual selection

Status: governing behavior foundation after both rejected visual explorations. Implementation began at the user-authorized checkpoint `afe4f08`; completed changes and verification are tracked in [SPECIALIST_INSTRUMENT_IMPLEMENTATION.md](SPECIALIST_INSTRUMENT_IMPLEMENTATION.md). This document still includes unimplemented product contracts. No visual direction is accepted.

The user's subsequent clarification adds an equally binding requirement: every module must be a complete specialist instrument, and the molecular viewer's deliberately developed identity must be preserved. Read [MODULE_COMPLETENESS_AND_VIEWER_IDENTITY.md](MODULE_COMPLETENESS_AND_VIEWER_IDENTITY.md) alongside this document. Cross-module workflows alone are insufficient; the recovered history, existing capabilities and concrete source gaps govern the next implementation work.

## The design failure

The previous work chose screen arrangements and visual treatments before demonstrating how a scientist completes an investigation. Scientific vocabulary and a plot/table combination do not establish a useful scientific workflow.

On 2026-09-16 the user stated: "To me you are not thinking about this as a software for scientists." Stop treating the immediate decision as choosing one of ten images. Preserve those images as exploration history. The next design work must demonstrate operations on real retained ORCA results, including ambiguous, incomplete and repeated data.

## What the application works on

The product's working objects need to be explicit:

- A study groups calculations and explicit relationships chosen or reviewed by the scientist. Filenames alone do not establish correspondence.
- A calculation contains its model, geometries, stages, repeated blocks, reported outcomes and available properties.
- A scientific selection identifies the relevant calculation, geometry, stage/block and object: electronic state, orbital, atom, tensor, normal mode or iteration.
- A comparison identifies its reference, target, quantity, units, energy/frame convention and supported correspondence.
- A view records selection, transformations, presentation settings and arrangement without modifying the source result.
- An export is a reusable result of that view: figure, underlying data and the settings/source context required to reproduce it.

These are proposed product contracts, not a declaration that parser fields or runtime services already provide every relationship. Unknown identity and unsupported associations must stay explicit.

## Concrete investigations the design must support

### Diagnose a calculation

A scientist selects a suspicious geometry step, sees that geometry and its optimization criteria, and opens the electronic convergence evidence associated with that step when the parser provides that association. The selection survives moving between these views and returning.

An energy curve is accompanied by the actual available criteria and reported outcomes. Missing criteria or an unassociated SCF block must not be silently replaced by a file-wide final block. A frequency result can be connected only to its correct geometry/calculation context.

Interaction review: select a nonfinal step, inspect the reported failure/criterion, move to SCF, return to the same step, and compare with another explicitly selected step. Record where association is unavailable.

### Understand and compare electronic states

The scientist selects a state by its actual method, block, spin and printed identity; follows available configuration, occupation and population evidence; and compares another method stage or calculation using a reviewed correspondence.

CASSCF, perturbative corrections and spin-orbit mixed states retain their own identities and conventions. Equal root numbers alone are insufficient correspondence. State-average optimization weights, configuration weights and thermal populations are different quantities.

Interaction review: inspect two spin blocks and repeated stages; select a state; retain it while changing analysis; show a mapped comparison and an unmatched case; export the intended states with their references. This is one required domain, not the template for all modules.

### Explain a spectral feature

A scientist selects a feature in an explicitly processed spectrum, identifies contributing transitions or modes, and inspects the corresponding state or displacement evidence. The molecule, orbital or mode view uses the same source and selection. The master Spectra instrument remains focused on spectral data; the linked specialist module supplies molecular inspection rather than embedding a molecule in Spectra.

Broadening, shifts, scale factors and normalization remain editable and reversible; source values stay accessible. Imported reference spectra keep their own identity. Return navigation preserves selection and processing settings.

Interaction review: select a band, inspect its contributors, open one available state/mode view, return without resetting the work, change a processing parameter and export the visible figure with its actual plotted data.

### Investigate a local electronic or magnetic property

The scientist selects an atom, fragment, orbital or tensor, sees the method/density/state and frame that define its values, and compares compatible alternatives. A selected atom connects a molecular view to the relevant rows and values.

Charge schemes, population passes, NBO blocks, orbital spin channels and QDPT variants cannot be hidden behind one ambiguous file-level value. Missing surface or displacement data produce a useful unavailable state, never a substitute attractive rendering.

Interaction review: retain a selected object across table/structure views; change the relevant density/pass or tensor variant; verify every linked value changes coherently; inspect a missing-data case.

### Resume and reuse an investigation

The scientist works with several calculations, retains a reference, configures views, leaves and returns to the same investigation. Imported datasets, selections and processing survive the intended session boundary.

Export controls distinguish the current figure, actual plotted data and complete/filtered/selected tables. Figures expose necessary units and references. Copy, multi-selection, keyboard navigation and batch operations are designed where repeated research work needs them. View edits need a recoverable history; source results remain unchanged.

Interaction review: reopen a saved investigation; recover the same sources, selection and settings; reproduce one figure and its data without reconstructing the view manually.

## Modular ownership

Root source review confirmed concrete gaps behind these requirements: OptimizationWorkspace keeps its cycle selection locally; ScfWorkspace independently defaults to the last SCF block; ExcitedStatesWorkspace chooses its own bright-state default; TransitionOrbitalsWorkspace independently selects its first available state; SpectraMasterWorkbench stores its transition/peak selection and processing controls locally. WorkbenchModuleRenderProps.onNavigate transports only the module ID. These findings identify missing context handoffs; they do not establish that every required parser association already exists.

Share capabilities at the correct level; do not flatten distinct scientific semantics into a generic page or universal matcher.

| Shared capability | Domain responsibility |
| --- | --- |
| Selection transport, persistence, navigation and linked-view updates | Define object identity, valid relationships and what a changed selection means. |
| Reference/target comparison session | Define comparability, correspondence, frame/reference conventions and supported transformations. |
| Molecular scene, camera, picking, measurements and rendering infrastructure | Supply the correct geometry, overlays, displacements or actual volume sources. |
| Plot interaction, axes, labels, zoom and export infrastructure; one spectral engine | Define the scientific object, dimensionality, line shape, transformations and appropriate plot type. |
| Data grid, search, sorting, complete-data access and export scope | Define quantities, units, meaningful precision and domain-specific columns. |
| Session storage, reversible view edits and export packaging | Declare the domain settings and data necessary to restore or reproduce a view. |
| ORCA Parser extraction | Workbench consumes structured results; it does not add an independent text parser. |

This does not require every module to show the same controls, permanently expose all data, or adopt identical panes. Interface density follows the task. Controls belong beside the affected instrument or linked group; detailed evidence can open on demand without losing place.

## Scope and sequence

All 26 registered modules remain in scope; the complete inventory is in VISUAL_IDENTITY_EXPLORATION.md. The investigations above are cross-module review scenarios, not a new narrowing to Spectra or CASSCF.

1. Recover the user's prior decisions and preserve the molecular viewer's established identity. For every module, specify the expert's questions, scientific objects, available evidence, actions, linked selections, comparisons, missing states and reusable outputs. Review depth within each module as well as investigations between them.
2. Inventory existing shared capabilities and duplication. Preserve useful domain functions while consolidating engines and context. Correct data-loss, unit and object-identity defects before treating the interface as specialist-complete.
3. Establish the shared context and session contracts, then test representative complete investigations using retained real outputs. Separate missing parser associations from missing interface behavior.
4. Build a behavior prototype with real data across contrasting modules. Demonstrate the investigations before choosing visual identity from that functioning software.
5. Refine typography, color, spacing, iconography, density and layout as a coherent system supporting those operations.

No new generated-image batch is requested by the latest correction. Use the linked implementation record and module capability review for current code state and remaining work.
