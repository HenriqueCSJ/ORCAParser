# NBO viewer and canonical orbital pairing

17 September 2026. The user reported that NBO did not use the default molecular viewer and flagged the ORCA/NBO counting convention. Pre-fix checkpoint: `checkpoint/nbo-viewer-pairing-before-20260917`, pointing to `ca01c41`.

## Corrected behavior

NBO now uses `MoleculeViewer`, including its existing default element appearance, scaffold, camera, labels, atom inspection, measurements, property coloring and exports. Coordinate choice uses the shared selector; multiple available geometries require an explicit choice. NPA coloring is offered only when atom count, indices and elements match. The property/geometry calculation association remains unverified.

The plugin supplies generic atom/pair annotations to the shared molecular scene. Annotations start off; selecting a localized-orbital table row shows that orbital and highlights its atoms. Class overviews remain optional, with the existing declared 220-per-kind display limit; selecting a table row is independent of that limit. All source rows remain searchable and exportable. These are atom-center annotations, not orbital surfaces.

SVG and standalone HTML exports include annotations. The standalone renderer recreates them from atom identities on rotation, reset and redraw. Its previously malformed XML string was also fixed; browser tests now execute the downloaded HTML instead of checking only its serialized contents.

The default Excited States workspace previously lacked the CMO/NBO lookup present in electronic Spectra. Both now use `nboCmoModel`. Parser-supplied `orca_orbital_index` is already zero-based; older NBO-only records are converted once. ORCA orbital 0 corresponds to NBO CMO 1. Donor/acceptor character, both indices and source metadata are present in the default workspace and complete transition CSV. Ambiguous identity or unreported spin cannot borrow another channel. Supplemental CMO source blocks retain their own provenance.

Two parser fixes support this: a spin-specific CMO search stops before the opposite-spin section, and the final CMO record is retained when its optional following section is absent. Workbench does not parse raw ORCA text.

## Verification

- All **29** consolidated specialist model/browser suites passed.
- **8** focused Python NBO/CMO tests passed, including retained-file extraction and block selection.
- Production TypeScript/Vite build passed. Existing large JavaScript bundle warning remains.
- Retained `sample_outs/Diox/TDDFT/RDB_vinyl_a_TDDFT_Diox.out`: 100 states and 4,290 linked canonical-orbital endpoints; ORCA 109 = NBO 110 with leading `n(S17)`, ORCA 110 = NBO 111 with leading `pi*(C7-C8)`.
- Retained parser payload opened in the built UI: default NBO appearance, explicit geometry, selected annotations and visible excited-state CMO counterparts verified. Actual standalone HTML executed and retained its annotation through Fit, Reset 3D and rotation. Shared bond/property viewer regressions passed.
- Local server restarted on `http://127.0.0.1:8767/` with the corrected parser and production frontend; health and built asset response verified. Reload outputs after refreshing to use the new parser.

Commands from `orca_workbench/web`: `npm run test:instruments`, `npm run build`. Focused browser tests: `node tests/workbench-nbo-workflow.cjs` and `node tests/workbench-excited-cmo-ui.cjs`. The CMO model/UI tests also accept a parser JSON path as their first argument for retained-output verification; `WORKBENCH_URL` selects an existing production server.

Python command from repository root: `python -m pytest tests/test_nbo_cmo_identity.py tests/test_nbo_block_selection.py tests/test_flawless_regressions.py -k 'cmo or nbo' -q`.

This fixes the reported viewer/pairing behavior. It does not complete repeated NBO block selection, cross-job orbital correspondence or actual volume rendering. No ORCA calculations were launched.

## Agent roster

Runtime-observed identities; workers supplied bounded implementation/review and the root reran integration checks.

| Agent | Model / family / effort | Work and final status | Subagents |
| --- | --- | --- | --- |
| `/root` | `gpt-6-astra` / `other` / `ultra` | Shared NBO viewer, annotation API, integration, retained UI, checkpoint and continuity; complete | 2 |
| `/root/excited_nbo_pairing` | `gpt-6-astra` / `other` / `ultra` | Shared CMO pairing, parser fixes and regressions; complete | 0 |
| `/root/nbo_integration_review` | `gpt-6-astra` / `other` / `ultra` | Bounded viewer review and standalone annotation/runtime fix; complete | 0 |
