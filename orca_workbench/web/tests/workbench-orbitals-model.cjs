// Orbital identity and missing-evidence regressions; synthetic parser tables only.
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
  const localRequire = name => name.startsWith(".")
    ? loadModule(path.resolve(path.dirname(absolute), `${name}.ts`)) : require(name);
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}
const model = loadModule(path.resolve(__dirname, "../src/modules/orbitalAnalysisModel.ts"));
const table = (id, sourcePath, rows) => ({
  id, title: "Orbital energies", propertyKey: "orbital_energies", path: sourcePath,
  rows, columns: [...new Set(rows.flatMap(row => Object.keys(row)))]
});
const first = table("first", "orbital_energies.blocks.0.alpha_orbitals", [
  { index: 0, energy_eV: -5, occupation: 1, block: 0 },
  { index: 1, energy_eV: 2, occupation: 0, block: 0 }
]);
const second = table("second", "orbital_energies.blocks.1.alpha_orbitals", [
  { index: 0, energy_eV: -5, occupation: 1, block: 1 },
  { index: 1, energy_eV: 4, occupation: 0, block: 1 }
]);
let sources = model.buildOrbitalSources([first, second]);
assert.equal(sources.length, 2, "Repeated tables in the same property remain separate sources");
assert.equal(sources[0].orbitals.length, 2);
assert.equal(sources[1].orbitals.length, 2);
assert.notEqual(sources[0].orbitals[0].id, sources[1].orbitals[0].id, "Identical printed MOs in distinct blocks retain different identities");
assert.equal(model.orbitalExportRow(sources[1].orbitals[0]).source_path, second.path);
assert.equal(model.orbitalExportRow(sources[1].orbitals[0]).block, 1, "Retain original row context in exports");
assert.equal(model.orbitalExportRow(sources[0].orbitals[0]).printed_orbital_index, 0, "Zero is a printed orbital index, not missing");
const repeated = model.buildOrbitalSources([first, first]);
assert.notEqual(repeated[0].id, repeated[1].id, "Even duplicate table identifiers preserve separate occurrences");
assert.equal(model.buildOrbitalSources([{ ...first, rows: [first.rows[0], first.rows[0]] }])[0].orbitals.length, 2, "No scientific rows are deduplicated by numeric equality");
const nested = model.buildOrbitalSources([table("blocks", "orbital_energies.blocks", [
  { block_index: 0, method: "SCF", alpha_orbitals: first.rows },
  { block_index: 1, method: "SCF", alpha_orbitals: second.rows }
])]);
assert.equal(nested.length, 2, "Nested repeated tables remain reachable when the shared collector stops at the parent array");
assert.equal(nested[1].context.block_index, 1);
assert.equal(nested[1].orbitals[0].sourceContext.method, "SCF");
assert.ok(nested[1].table.path.includes("[1].alpha_orbitals"));

const missing = table("missing", "orbital_energies.blocks.2.beta_orbitals", [
  { index: 0, energy_eV: -6, occupation: 1 },
  { index: 1, energy_eV: -2, occupation: null },
  { index: 2, energy_eV: 1, occupation: 0 },
  { index: 3, energy_eV: null, occupation: 0 }
]);
const partial = model.buildOrbitalSources([missing])[0];
assert.equal(partial.rows.length, 4, "Complete table retains rows without energy");
assert.equal(partial.orbitals.length, 3, "Missing energy is not plotted as zero");
assert.equal(partial.rows[1].occupation, null);
assert.equal(partial.rows[1].occupation_status, "not reported");
assert.equal(model.orbitalOccupationStatus(partial.orbitals[1], 0.1), "unknown", "Missing occupation is neither occupied nor virtual");
assert.deepEqual(model.orbitalFrontierPositions(partial.orbitals, 0.1), { homoPosition: null, lumoPosition: -1, occupationComplete: false }, "Partial occupations cannot establish a definitive HOMO/LUMO gap");
assert.deepEqual(model.orbitalFrontierPositions(sources[0].orbitals, 0.1), { homoPosition: 0, lumoPosition: 1, occupationComplete: true });
assert.equal(model.orbitalChannelGroups(sources[0].orbitals)[0].spin, "alpha", "Lone alpha stays alpha");
assert.equal(model.orbitalChannelGroups(partial.orbitals)[0].spin, "beta", "Lone beta stays beta");
assert.deepEqual(model.orbitalChannelGroups([...sources[0].orbitals, ...partial.orbitals]).map(channel => channel.spin), ["alpha", "beta"]);

const unrelated = model.orbitalSurfaceEvidence(["fixture.eldens.cube", "fixture.esp.cube"]);
assert.equal(unrelated.status, "blocked", "Density and ESP files do not supply orbital data");
assert.equal(unrelated.candidates.length, 0);
assert.equal(unrelated.selectedOrbitalVerified, false);
const candidate = model.orbitalSurfaceEvidence(["fixture.mo0a.cube"]);
assert.equal(candidate.selectedOrbitalVerified, false, "Filename alone does not verify selected source/block/geometry");
assert.notEqual(candidate.status, "ready");
assert.equal(candidate.candidates.length, 1);
assert.equal(model.orbitalSurfaceEvidence(["fixture.gbw"]).status, "generate", "A wavefunction is a generation candidate, never a validated surface");

for (const suffix of ["qro", "uno", "loc", "natorbs", "loc.gbw"]) {
  const evidence = model.orbitalSurfaceEvidence(["job." + suffix]);
  assert.equal(evidence.status, "generate");
  assert.equal(evidence.selectedOrbitalVerified, false);
}

const state = { sourceId: sources[1].id, selectedBySource: { [sources[0].id]: sources[0].orbitals[1].id, [sources[1].id]: sources[1].orbitals[0].id } };
assert.equal(model.validOrbitalSelection(state, sources).selected.sourcePath, second.path);
assert.equal(model.validOrbitalSelection({ ...state, sourceId: sources[0].id }, sources).selected.printedIndex, 1, "Each source retains its own selected orbital");
assert.equal(model.validOrbitalSelection({ sourceId: sources[0].id, selectedBySource: { [sources[0].id]: sources[1].orbitals[0].id } }, sources).selected, null, "Never transfer an orbital id across sources");
const withoutEnergy = model.validOrbitalSelection({ sourceId: partial.id, selectedBySource: { [partial.id]: partial.rows[3].orbital_id } }, [partial]);
assert.equal(withoutEnergy.selected, null);
assert.equal(withoutEnergy.selectedRow.printed_orbital_index, 3, "A row without a ladder point is still selectable and exportable");
console.log("Orbital model regressions passed: repeated tables, source identity, missing occupation/energy, spin channels, surface evidence and selection.");
