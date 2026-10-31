# Specialist instruments: implementation checkpoint

17 September 2026. The user authorized implementation after recovery of the project history and required a checkpoint first. `afe4f08` is the untouched preimplementation checkpoint; `77527c5` contains the recovered specialist/viewer requirements. This integration starts the behavior refactor across the application. Neither rejected visual exploration is accepted, and this checkpoint does not declare the full redesign complete.

## What changed

The changes prioritize complete data, identified scientific objects, truthful missing-data behavior and reusable instruments. [MODULE_CAPABILITY_REVIEW.md](MODULE_CAPABILITY_REVIEW.md) covers all 26 registered modules, including the remaining work.

- **Shared grid:** complete search/sort/page/column/row-selection and full/filtered CSV. Tables now uses this grid, with structure/source details on demand; discovery no longer stops at 90 tables or depth 5. Cyclic references are guarded without dropping a second legitimate source path.
- **Shared molecular instrument:** retained the developed default appearance, camera, neutral bonds, atom rendering, labels and controls. Bond orders, Charges & spin, Electrostatics and density dipoles now reuse the full viewer. Complete measurement collections export with ordered atoms, coordinates, values and units. Coordinate selection and its unverified property association travel with supported view exports.
- **Complete source access:** removed data-model caps affecting bond pairs, coordinates, optimization trajectories, orbital rows, localized NBO records, spectral peaks/contributors and setup input. Display paging/label budgets are separate from source and export scope. Invalid/missing data remain available for inspection where the parser supplies them.
- **Spectra and vibrations:** display-axis/native units remain paired correctly; signed comparisons include negative values; numerical comparison requires compatible quantities/units. Vibration mode changes preserve the camera; vectors are actual supplied displacements and large molecules are not silently disabled.
- **Electronic identity:** orbital sources/blocks/spin channels stay separate. Missing occupation is not an empty orbital. NTO printed root, nearest parser candidate, compatible reference and alignment status are distinct; known mismatches and ambiguity cannot borrow reference metadata. EPR/QDPT tensor sources cannot borrow each other's missing tensors.
- **Convergence and calculations:** SCF block-local iterations, markers, events and last-iteration energy stay separate from unassociated file-final sections. Missing criteria cannot produce a pass. Solvation model agreement uses aligned/mismatched/unknown. Population statistics use full paired data before rendering limits.
- **Conformer and scan behavior:** explicit population/degeneracy assumptions govern retention and export; incomplete ensemble records remain unknown. Scan records retain missing energies/coordinate slots, choose coordinates explicitly, preserve separate actual/SCF series and gaps, and use only unique explicit frame/step links.
- **Tensor/vector integrity:** matrix diagonals do not stand in for principal tensor values; complete nuclei remain in parameter exports; missing draft parameters remain missing. Incomplete dipole components do not become a fabricated vector direction.

ORCA text extraction remains in ORCA Parser. No ORCA calculation was launched by this implementation. No new image mockup batch or replacement molecular aesthetic was introduced.

## Reuse and ownership

`ModulePanels.TablePreview` and `MoleculeViewer` remain the shared instruments. `GeometrySourceSelection` provides reusable coordinate choice, while Vibrations and Surface scans preserve their stricter domain association rules. New small models own orbital, bond, NBO, spectral, vibration, SCF, NTO, EPR, population, solvation, conformer and scan semantics. They are testable independently of screen composition.

Module-specific layouts remain different. Bond analysis puts source/cutoff/pair selection beside its molecular instrument and matrix; Spectra centers processing/curve inspection; Vibrations retains local mode controls; Tables begins with the working grid. Detailed method/protocol material remains available on demand. A universal card page is not the visual identity contract.

## Retained verification

Root verification: **27 suites passed** in the consolidated runner (14 model/adapter suites and 13 browser/workflow suites). Production TypeScript/Vite build passed; the existing large-bundle warning remains (about 1.66 MB JavaScript before gzip). A built-UI/real-parser run parsed **12 retained outputs**, opened **188 module entries across 24 distinct module types**, and reported no page errors. These are software checks, not validation of every scientific interpretation. Parser artifact writing was disabled; existing parser warnings remain visible. CASSCF and Surface scans have focused synthetic coverage here; those two module types were not present in that real-file sample batch.

Run from `orca_workbench/web`:

- `npm run test:instrument-models`: source identity, missing-data semantics, full data scope and relevant workspace rendering/export adapters.
- `npm run test:instrument-ui`: real browser interactions and downloaded bytes over synthetic parser payloads; the runner provides its own frontend server. Tests use the installed Edge channel by default, overrideable with `WORKBENCH_BROWSER_CHANNEL`.
- `npm run test:instruments`: both groups in sequence, fails at the first failed suite.
- `npm run build`: TypeScript and production Vite bundle.
- `node tests/workbench-retained-files.cjs`: separate real-parser/built-UI smoke against a running backend (`WORKBENCH_URL`, default localhost:8767); reads retained sample outputs with parser artifact writing disabled. It never launches ORCA.

Boundary cases include 3,160 bond pairs, coordinates beyond 500 atoms, a 301-point optimization history, 1,603 localized NBO records, 120 electronic transitions, 40 spectral peaks, actual 126-atom mode animation, 300-atom population statistics with a late outlier, 117 setup token/block entries, repeated root/block/tensor identities, missing thresholds/vectors/energies and more than eight magnetic nuclei. Tests inspect actual CSV/JSON/standalone downloads, rather than only generated filenames.

The legacy `workbench-ui-smoke.cjs` is an older broad script containing source-text/layout assertions for replaced implementations. Its earlier result is historical; it is not represented as a passing check of this integration. The new suites retain operation-level coverage and the separate retained-output smoke checks parser-to-built-UI behavior. Very-large-molecule frame rates, full scientific coverage of every parser family and new visual identity acceptance are not certified.

## Remaining redesign work

Shared result context, general cross-job comparison and saved investigations are still required. Some comparison scenes and specialized plot exports retain separate behavior. The subsequent [NBO viewer and canonical pairing fix](NBO_VIEWER_AND_CMO_PAIRING.md) moved NBO onto the shared viewer and added the missing default excited-state CMO descriptions. Master Spectra still needs complete migration of legacy electronic controls. Actual orbital/density volume loading/rendering is a separate missing capability. Several modules still need explicit repeated-source selection and deeper specialist analysis; the capability review lists them individually.

The next visual work should be evaluated through complete investigations on retained outputs, with the molecular viewer's developed identity preserved. This is a substantial implementation checkpoint in that process, not an assertion that all 26 modules are specialist-complete.

## Agent roster

Observed identities were recorded by the user-global runtime ledger. All four agents completed this checkpoint scope. Workers supplied bounded implementation and evidence; the root rechecked integration. The larger redesign remains open.

| Agent | Observed model / family / effort | Role and concrete work | Subagents |
| --- | --- | --- | --- |
| `/root` | `gpt-6-astra` / `other` / `ultra` | Checkpoint; shared grid/viewer, Bonding, EPR, Tables, Charges/Electrostatics/Density integration; aggregate verification and continuity. | 3 |
| `/root/casscf_review` | `gpt-6-astra` / `other` / `ultra` | Spectra, Optimization, SCF, Setup; final property-viewer/source-mapping review and fixes. | 0 |
| `/root/module_review` | `gpt-6-astra` / `other` / `ultra` | Vibrations; all-module source audit; NTO identity and surface scans. | 0 |
| `/root/parser_semantics` | `gpt-6-astra` / `other` / `ultra` | Orbitals, NBO, population/solvation semantics and conformer populations. | 0 |
