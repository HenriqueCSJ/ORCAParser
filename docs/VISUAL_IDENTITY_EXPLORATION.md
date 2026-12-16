# Workbench visual identity and behavior redesign

Status: visual selection is paused after the user challenged the scientific-software framing of both explorations. No visual direction is accepted. The [scientific behavior foundation](SCIENTIFIC_WORKBENCH_BEHAVIOR.md) now governs the next design work; the two sets below remain exploration history.

The subsequent clarification requires completeness within every specialist module and preservation of the molecular viewer's user-developed identity. [Recovered requirements and current gaps](MODULE_COMPLETENESS_AND_VIEWER_IDENTITY.md) record the original instructions, the five explicitly named instruments, and the implementation boundary. There is existing viewer and Spectra work to preserve; the product is not a blank-slate visual exercise.

## Current decision

On 2026-09-16 the user rejected the implemented visual direction at `5a14668`: the interface felt repetitive and generic, the redesign concentrated excessively on CASSCF, and behavior and modularity needed a deeper review. Passing the earlier technical checks is not user acceptance of that design.

Two requested batches of five visual mockups were delivered. The latest correction is that the work still does not treat the product as software for scientists. The next step is to establish and demonstrate scientific operations, context and shared behavior using real results before further visual selection. The application remains unchanged at its preserved baseline. The old CASSCF-pilot ordering and visual tokens in WORKBENCH_DIRECTION.md are historical proposals, not the current approved product direction.

## Second exploration: five further concepts

The user answered "None. try 5 more" to the first set. The second set holds the illustrative UV/Vis workflow constant while varying composition, navigation, typography and visual treatment. In displayed order: **1 Porcelain**, **2 Colorfield**, **3 Plum**, **4 Atlas**, **5 Register**. Numeric choices now refer to this most recent set unless the user explicitly identifies an earlier concept.

Local deliverables: `output/visual-identity-2026-09-16-round-2/`, containing five independent PNGs, README and exact prompts. The first set remains preserved in its separate directory.

Porcelain explores a continuous light canvas; Colorfield uses a cobalt spine and asymmetric transition register; Plum uses a dark focus view with a temporary tray and navigation dock; Atlas uses linked movable analysis documents; Register expands the selected state directly within the state list. These are proposals, not implemented capabilities. The application remains unchanged during this iteration.

The same shared scientific tools and full 26-module review obligations below still apply. Do not turn alternative compositions into duplicated plot, table, selection, viewer or export engines.

## First exploration: five rejected concepts

Local deliverables: `output/visual-identity-2026-09-16/` (ignored output directory), containing five PNGs, a README, and exact ImageGen prompts.

1. **Instrument** — compact light scientific software; UV/Vis plot, transition data and object inspector.
2. **Graphite** — dark molecular graphics workspace; orbitals, an energy ladder and source-linked surfaces.
3. **Folio** — interactive analysis sheet; geometry/SCF convergence, criteria and scoped iteration data.
4. **Compare** — paired analytical workspace; multireference methods, reviewed correspondence and explicit energy references.
5. **Signal** — trace-based spectroscopy workspace; aligned IR/Raman views and selected-mode inspection.

These are static visual proposals with illustrative data, not functional prototypes or validated scientific artifacts. Molecular surfaces, configuration notation and chart details are not implementation specifications. Real renderers must use source-backed numerical and structural data. Volume rendering and general comparison sessions are proposed capabilities, not newly implemented features.

The concepts deliberately cover different scientific tasks to avoid another CASSCF-only redesign. After selection, apply the chosen system to several contrasting modules before treating its design language as settled.

## Shared behavior and ownership

A coherent visual identity must not force every module into the same layout. Share instruments and behavior; let each domain determine its scientific hierarchy.

- **Scientific selection/context:** persistent calculation, geometry step, block, state, mode, orbital and atom identities, including cross-module handoff. Printed identifiers and inferred labels remain distinguishable.
- **Comparison session:** explicit reference and target, compatible quantity/units, source context and reviewed correspondence. Equal indices alone do not establish matching states, atoms or orbitals.
- **Molecular scene:** one camera, selection, measurement, trajectory and overlay infrastructure. Real volume display requires real volume data and a supported renderer.
- **Plot infrastructure:** shared axes, zoom, selection, annotations and export, with domain-owned transformations and units. One spectral engine serves eligible spectral families.
- **Data grid:** shared search, sort, columns, precision, complete-data access and clear full/filtered/selected export scope.
- **Export service:** figures, plotted data, settings and source identities share consistent behavior and naming across modules.
- **Parser boundary:** extraction stays in ORCA Parser. Workbench consumes structured data and labels presentation derivations explicitly.

Root inspection reconfirmed three current integration gaps: module navigation carries only a destination identifier rather than a transferable scientific selection; changing the job remounts WorkspaceContent; and Spectra still exposes a second legacy plotter in a migration-oriented panel. These are concrete behavior-refactor targets, not fixed by this mockup iteration.

## Module review coverage required

The following covers all 26 registered modules. These are review obligations, not a claim that the full specialist audit is complete.

| Family | Modules | Required behavior review |
| --- | --- | --- |
| Calculation | Overview, Setup, SCF | Actual calculation identity, model settings, parsed availability, scientific convergence versus parser status, scoped histories and thresholds. |
| Structure and trajectories | Geometry, Optimization, Conformers, Surface scans | Shared molecular scene; linked frames, criteria and energy; atom correspondence; populations and conditions; profile/ensemble comparisons. |
| Electronic structure | Orbitals, NBO, Bond orders, Charges & spin, Populations, Densities, Electrostatics, Solvation | Correct wavefunction/density/block source; shared atom/orbital selection; scheme and fragment context; genuine volume availability; meaningful units and comparisons. |
| Spectroscopy | Spectra, Vibrations, Excited states, Transition orbitals | One spectral engine; linked band/transition/mode/state selection; explicit processing; source-linked orbital pictures; imaginary modes and missing data; figure/data exports. |
| Correlated and magnetic properties | CASSCF/NEVPT2, Coupled cluster, EPR | Method/block/root/manifold identity; state character and correspondence; tensor variant/frame; distinguish optimization weights, CI weights and thermal populations; method-specific convergence. |
| Data access | Tables, Provenance, Raw data, Exports | Complete scientific data, contextual source access, shared filtering and export scope, no duplicated scientific extraction. |

Each module needs a concrete scientist task, information hierarchy, source/selection contract, empty and incomplete states, comparison rules, keyboard and pointer interactions, export behavior and representative validation cases. Existing useful functions must be retained while duplicated engines and migration UI are consolidated.

## Continuation

Follow SCIENTIFIC_WORKBENCH_BEHAVIOR.md: review each module's scientific operations and shared context, then demonstrate complete investigations with real results before returning to visual identity. Do not interpret a static image as scientific validation or as permission to collapse all domains into one repeated layout.
