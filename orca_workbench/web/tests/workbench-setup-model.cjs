// Complete source-scoped Setup input and missing symmetry semantics.
const assert = require("node:assert/strict");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

function fixture() {
  const bang_tokens = Array.from({ length: 96 }, (_, index) => `Keyword${index + 1}`);
  const blocks = Object.fromEntries(Array.from({ length: 21 }, (_, index) => [`block${index + 1}`, {
    name: `block${index + 1}`,
    settings: Object.fromEntries(Array.from({ length: 9 }, (_, setting) => [`setting${setting + 1}`, `value-${index + 1}-${setting + 1}`])),
    raw_lines: Array.from({ length: 11 }, (_, line) => `source line ${index + 1}-${line + 1}`),
    parser_extra: { preserved: [index + 1, false, { detail: "unshortened" }] }
  }]));
  const context = { input_echo: { input_name: "full-input.inp", bang_tokens, bang_lines: [bang_tokens.join(" ")], block_names: Object.keys(blocks), blocks, structure_input: { kind: "xyzfile", charge: 0, multiplicity: 1, source: "model.xyz" } }, n_atoms: 2, atom_symbols: ["H", "H"] };
  return { metadata: { method: "HF", basis_set: "STO-3G", input_keywords: ["MetadataOnly"], input_blocks: ["metadataOnly"], orca_version: "6.1", source_relpath: "fixture.out" }, context, job_snapshot: { symmetry: { has_symmetry: false, symmetry_label: "" } } };
}

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true } });
  try {
    const { CalculationSetupWorkspace, buildSetupTokenRows, buildSetupBlockRows, buildSetupProtocolManifest, buildSetupSymmetryEvidence } = await server.ssrLoadModule("/src/modules/SetupWorkspace.tsx");
    const properties = fixture();
    const { metadata, context, job_snapshot: snapshot } = properties;
    const tokens = buildSetupTokenRows(metadata, context, snapshot);
    const blocks = buildSetupBlockRows(metadata, context);
    assert.equal(tokens.length, 117, "All 96 simple tokens and 21 named block tokens remain accessible after former 48/64 caps");
    assert.equal(tokens[95].token, "Keyword96");
    assert.equal(tokens[95].source, "context.input_echo.bang_tokens");
    assert.equal(tokens[95].source_index, 96);
    assert.equal(tokens.at(-1).token, "%block21");
    assert.equal(tokens.at(-1).source_index, 21);
    assert.ok(!tokens.some(row => row.token === "MetadataOnly"), "Echoed tokens keep their source precedence rather than mixing duplicate/fallback metadata");
    assert.equal(blocks.length, 21);
    assert.equal(blocks.at(-1).settings.setting9, "value-21-9");
    assert.equal(blocks.at(-1).raw_lines[10], "source line 21-11");
    assert.deepEqual(blocks.at(-1).parsed_block, context.input_echo.blocks.block21);
    const manifest = buildSetupProtocolManifest(null, metadata, context, null, snapshot, [], tokens, blocks, [], [], [], "warn");
    const downloaded = JSON.parse(JSON.stringify(manifest));
    assert.deepEqual(downloaded.inputContract.echoedInput, context.input_echo, "Export preserves all echoed input, including unfamiliar parser fields");
    assert.deepEqual(downloaded.inputContract.metadataInputKeywords, ["MetadataOnly"]);
    assert.deepEqual(downloaded.inputContract.metadataInputBlocks, ["metadataOnly"]);
    assert.equal(downloaded.inputContract.tokens.length, 117);
    assert.equal(downloaded.inputContract.blocks[20].raw_lines[10], "source line 21-11");
    assert.equal(downloaded.molecularState.symmetryEvidence.status, "not-reported");

    const fallbackMetadata = { input_keywords: Array.from({ length: 88 }, (_, index) => `Fallback${index + 1}`), input_blocks: Array.from({ length: 19 }, (_, index) => `fallbackBlock${index + 1}`) };
    const fallbackTokens = buildSetupTokenRows(fallbackMetadata, null, null);
    const fallbackBlocks = buildSetupBlockRows(fallbackMetadata, null);
    assert.equal(fallbackTokens.length, 107);
    assert.equal(fallbackTokens[87].source, "metadata.input_keywords");
    assert.equal(fallbackTokens[87].source_index, 88);
    assert.equal(fallbackBlocks.length, 19);
    assert.equal(fallbackBlocks[18].source, "metadata.input_blocks");
    assert.equal(fallbackBlocks[18].settings, null, "A block name alone does not invent parsed settings");
    const sparse = buildSetupTokenRows({ input_keywords: ["", "HF"], input_blocks: ["HF", "scf"] }, null, null);
    assert.deepEqual(sparse.map(row => [row.token, row.source_index]), [["HF", 2], ["%scf", 2]], "Source positions survive omissions and duplicate block-keyword display entries");
    assert.equal(buildSetupBlockRows({ input_blocks: ["", "scf"] }, null)[0].source_index, 2);

    assert.equal(buildSetupSymmetryEvidence(null, null).status, "not-reported");
    assert.equal(buildSetupSymmetryEvidence(null, { symmetry: { has_symmetry: false, symmetry_label: "" } }).status, "not-reported", "Default false means absence of evidence, not an explicit symmetry-off request");
    assert.equal(buildSetupSymmetryEvidence({ input_use_sym: false }, null).status, "off");
    assert.equal(buildSetupSymmetryEvidence(null, { symmetry: { input_use_sym: true } }).status, "on");
    assert.equal(buildSetupSymmetryEvidence(null, { symmetry: { point_group: "C2v" } }).status, "reported");
    assert.equal(buildSetupSymmetryEvidence({ symmetry: { use_sym: false } }, { symmetry: { use_sym: true } }).status, "conflicting");
    const html = renderToStaticMarkup(React.createElement(CalculationSetupWorkspace, { job: null, properties: { properties, property_keys: Object.keys(properties) }, visibleKeys: [], tables: [] }));
    assert.match(html, /96 simple-input token/);
    assert.match(html, /Showing 48 of 117 keyword\/block tokens and 12 of 21 block summaries/);
    assert.match(html, /symmetry not reported/);
    assert.doesNotMatch(html, /symmetry tracked/);
    assert.match(html, /source line 21-11/, "Full echoed input remains available in the actual expanded JSON content");
    console.log("PASS: 96 echoed tokens/21 blocks and metadata fallbacks remain complete; late settings/raw lines/unknown parser fields survive export; original source positions and precedence retained; missing/off/on/reported/conflicting symmetry; explicit bounded previews with full input access.");
  } finally { await server.close(); }
}
module.exports = { fixture };
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
