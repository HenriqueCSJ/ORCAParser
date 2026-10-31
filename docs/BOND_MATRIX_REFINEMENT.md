# Bond-order matrix repair

17 September 2026. Pre-change checkpoint: `checkpoint/bond-matrix-before-20260917` at `e980fd8`.

The reported problems were reproduced in the built UI: generic A2/A3 labels without selected geometry, dark text on dark cells, weak interaction feedback, and an uninformative matrix display. Investigation also found source-index guessing and incomplete NBO column-block parsing.

## Implemented behavior

- Native ORCA atom labels (`0-C`, `3-N`, etc.) come from the bond source, including when no coordinates are selected. ORCA Mayer is zero-based; NBO indices convert once. Geometry no longer chooses the source indexing convention or invents its element identities. Unknown/conflicting symbols are explicit.
- Wiberg, NBO Mayer, NBI and NLMO readers join every printed column block. Signed values and reported zeros survive; absent/overflow cells stay null. Conflicting repeated values remain evidence. NLMO lookup reaches the full matrix after individual LMO contributions without crossing a later block/spin boundary.
- The matrix uses a labeled sequential or zero-centered diverging scale. Text color follows measured luminance; normal text contrast is at least 4.5:1. A shared scale is the default across definitions and can be turned off.
- Hover/pointer movement and keyboard focus expose a pair readout. Arrow keys/Home/End move between cells; Enter/click selects both symmetric cells. A selected pair shows each available definition separately, with source-block attribution. Atom search, go-to-atom, cell size, value visibility, sticky axes, local scrolling and expanded view are available. Escape closes expanded view.
- Selection links to molecular inspection and survives explicit coordinate selection; atom highlights require source element/index correspondence. Coordinate/block association remains unverified.
- Cutoff mutes values rather than removing them. Zero, missing, diagonal and conflicting values have distinct states. Cell labels show 3 significant digits, readouts up to 12, and CSV retains the parsed numbers and explicit ORCA indices. Export includes all reported source pairs regardless of cutoff/search/window.
- Individual LMO contribution sums and the full NLMO matrix are separate choices. Supplemental-block ownership remains explicit in source/row provenance and the matrix source note.

## Shared implementation

`PropertyMatrix.tsx` owns reusable grid interaction and rendering; `propertyMatrixModel.ts` owns scale, contrast and formatting. `BondOrderMatrix.tsx` and `bondMatrixModel.ts` adapt bond sources and comparison readouts. `bondOrderSources.ts` owns source identity; `orca_parser/modules/nbo.py` owns printed-block parsing. No Workbench parsing grammar or duplicate molecule renderer was added.

## Root verification

1. Before/after built-UI inspection with retained RDB vinyl data: native ORCA labels without geometry, expanded view, filtering, go-to-atom, keyboard selection, symmetric selection and stable grid position passed. Selecting Wiberg 9-C–10-C gives 1.3865; all definitions are visible in the readout. Selecting coordinates after a matrix pair retains the selected pair.
2. Actual computed styles across 1,892 off-diagonal cells: minimum contrast 4.597:1, zero failures below 4.5:1. Separate color tests sample 2,001 positions on the signed ramp.
3. Desktop 1280×720, narrow 800×700 and 390×844 checked. No document horizontal overflow; large matrices scroll locally. Temporary viewport override reset.
4. `npm run build` passed; existing large-bundle warning remains. All 17 specialist model suites passed. Final targeted matrix tests passed after display/export refinements.
5. `python -m pytest tests/test_nbo_matrix_blocks.py tests/test_nbo_cmo_identity.py tests/test_nbo_block_selection.py -q`: 15 passed.
6. Root reran retained-payload model verification: each of the four 44×44 matrices contains 946 unique off-diagonal pairs, with source-owned element labels and no missing pair cells. Wiberg 42-H–43-H=0.0006; NLMO 0-C–3-N=−0.0387. NLMO's supplemental source block remains identified.
7. Production backend restarted at http://127.0.0.1:8767/ with the corrected parser and rebuilt frontend (PID 31880, managed session 79248, last observed this iteration). Existing outputs must be reopened/reparsed. No ORCA calculation was run.

Full legacy browser suites and actual CSV download files were not rerun; export row content/precision was tested directly. This record covers software implementation and retained-data checks, not formal scientific-figure approval or completion of the overall redesign.

Local UI evidence: ignored `output/playwright/bond-matrix/01-before.png`, `04-final-selected-pair.png`, `05-small-window.png`.

## Agent roster

| Agent | Observed model / family / effort | Work | Status | Direct workers |
| --- | --- | --- | --- | --- |
| /root | gpt-6-astra / other / ultra (identity state partial) | Matrix components, contrast/model tests, integration, browser verification, runtime, checkpoint and notes | Complete |2 |
| /root/bond_atom_identity | gpt-6-astra / other / ultra | Source indexing, atom labels, provenance, NLMO source and tests | Complete; root reverified |0 |
| /root/nbo_matrix_blocks | gpt-6-astra / other / ultra | Complete printed NBO matrices and Python tests | Complete; root reverified |0 |
