// Complete localized-orbital records and honest geometry-mapping regressions.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const ts = require("typescript");
const cache = new Map();
function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
  }).outputText;
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const localRequire = name => name.startsWith(".") ? loadModule(path.resolve(path.dirname(absolute), `${name}.ts`)) : require(name);
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}
const model = loadModule(path.resolve(__dirname, "../src/modules/nboLocalizedModel.ts"));
const rows = Array.from({ length: 1601 }, (_, index) => ({
  nbo_index: index + 1, character_class: "LP", occupancy: 1.9, energy_Eh: -0.5,
  atom1_orca_index: 0, atom1_symbol: "N", atom2_orca_index: null, atom2_symbol: null
}));
rows.push({ nbo_index: 1602, character_class: "BD*", occupancy: 0.01, note: "unmapped-tail-orbital" });
rows.push({ character_class: "unknown", occupancy: null, note: "no-index-or-atoms" });
const nbo = { nbo_block_index: 0, stage: "CASSCF", density_kind: "state-specific", root: 2, line_start: 300, nbo_summary: rows, nbo_orbitals: [{ nbo_index: 9000, character_class: "LP" }] };
const orbitals = model.buildNboLocalizedOrbitals(nbo);
assert.equal(orbitals.length, 1603, "Underlying localized data must not stop at 1500 or discard unmapped entries");
assert.equal(orbitals[1601].printedIndex, 1602);
assert.equal(orbitals[1602].printedIndex, null, "A row ordinal must not become a printed NBO index");
assert.equal(orbitals[1602].occupancy, null);
assert.equal(new Set(orbitals.map(row => row.id)).size, 1603);
assert.deepEqual(model.nboLocalizedSources(nbo), ["nbo_summary", "nbo_orbitals"]);
assert.equal(model.buildNboLocalizedOrbitals(nbo, "nbo_orbitals")[0].printedIndex, 9000, "Detailed orbital table remains explicitly reachable when summary exists");
const repeated = model.buildNboLocalizedOrbitals({ nbo_summary: [rows[0], { ...rows[0], occupancy: 1.8 }] });
assert.equal(repeated.length, 2, "Repeated printed indices retain separate source records");
assert.notEqual(repeated[0].id, repeated[1].id);
assert.equal(repeated[1].occupancy, 1.8);
const atoms = [{ row: 1, symbol: "N" }, { row: 2, symbol: "C" }];
assert.equal(model.nboOrbitalMappingStatus(orbitals[0], atoms), "mapped", "Null atom2 fields do not imply a second center for a lone pair");
assert.equal(model.nboOrbitalMappingStatus(orbitals[1601], atoms), "atom indices not reported");
assert.equal(model.nboOrbitalMappingStatus(orbitals[0], []), "geometry unavailable");
const mapped = row => model.buildNboLocalizedOrbitals({ nbo_summary: [row] })[0];
assert.equal(model.nboOrbitalMappingStatus(mapped({ character_class: "BD", atom1_orca_index: 0 }), atoms), "partial atom indices", "A partially specified bond must not be drawn as a one-center orbital");
assert.equal(model.nboOrbitalMappingStatus(mapped({ character_class: "LP", atom1_orca_index: 50 }), atoms), "atom index absent from geometry");
assert.equal(model.nboOrbitalMappingStatus(mapped({ character_class: "LP", atom1_orca_index: 0, atom1_symbol: "C" }), atoms), "atom symbol mismatch");
assert.equal(model.nboOrbitalMappingStatus(mapped({ character_class: "LP", atom1_orca_index: 0.5 }), atoms), "atom indices not reported", "Nonintegral indices are not rounded onto atoms");
assert.equal(model.nboOrbitalMappingStatus(mapped({ character_class: "3C", atom1_orca_index: 0, atom2_orca_index: 1, atom3_orca_index: 2 }), atoms), "more than two centers (table only)");
const exported = model.nboLocalizedExportRow(orbitals[1601], atoms);
assert.equal(exported.note, "unmapped-tail-orbital");
assert.equal(exported.source_table, "nbo.nbo_summary");
assert.equal(exported.source_row, 1602);
assert.equal(exported.source_block_index, 0);
assert.equal(exported.source_root, 2);
assert.equal(exported.source_density_kind, "state-specific");
assert.equal(exported.geometry_mapping, "atom indices not reported");
assert.deepEqual(exported.reported_atom_rows, []);
assert.equal(model.nboClassLabel("sigma"), "\u03c3");
assert.equal(model.nboClassLabel("pi*"), "\u03c0*");
console.log("NBO model passed: all 1603 rows, separate source tables, complete context and explicit unmapped/partial/invalid geometry.");
