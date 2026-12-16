/* Scientific identity/unknown-value regressions; no browser or private output required. */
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

const model = loadModule(path.resolve(__dirname, "../src/modules/casscfWorkflowModel.ts"));
const configurations = [{ occupation_string: "20", weight: 0.8 }];
const sample = {
  state_blocks: [{ block_index: 0, multiplicity: 1, roots: [
    { root: 0, energy_Eh: -10, configurations }, { root: 1, energy_Eh: -9, configurations }
  ] }],
  transition_energies: {
    lowest_root: { root: 0, multiplicity: 1, energy_Eh: -10 },
    states: [{ state: 1, root: 1, multiplicity: 1, delta_energy_eV: 2 }]
  },
  nevpt2: {
    // Ordinals intentionally disagree with CASSCF root order.
    total_energies: [{ state: 0, root: 1, multiplicity: 1, energy_Eh: -11 }, { state: 1, root: 0, multiplicity: 1, energy_Eh: -12 }],
    transition_energies: {
      lowest_root: { root: 0, multiplicity: 1, energy_Eh: -12 },
      states: [{ state: 0, root: 1, multiplicity: 1, delta_energy_eV: 3 }]
    },
    state_assignments: [
      { state: 0, root: 1, multiplicity: 1, correspondence: { casscf_root: { status: "matched" } } },
      { state: 1, root: 0, multiplicity: 1, correspondence: { casscf_root: { status: "matched" } } }
    ],
    // Legacy QD assignments may contain inherited CASSCF configurations without provenance.
    qd_nevpt2: { state_assignments: [{ root: 0, multiplicity: 1, delta_energy_eV: 0, configurations }] }
  }
};

let rows = model.buildCasscfScientificStates(sample);
assert.equal(rows.find(row => row.method === "NEVPT2" && row.root === 1).relativeEnergyEv, 3, "match printed root, not state ordinal");
assert.equal(rows.find(row => row.method === "NEVPT2" && row.root === 0).relativeEnergyEv, 0, "zero is a valid ground-state excitation energy");
assert.equal(rows.find(row => row.method === "NEVPT2" && row.root === 0).configurations.length, 1, "retain parser-matched reference configurations");
assert.equal(rows.find(row => row.method === "QD-NEVPT2").configurations.length, 0, "do not relabel unqualified legacy configurations as QD character");
assert.equal(rows.find(row => row.method === "QD-NEVPT2").absoluteEnergyEh, null, "missing total energy is not zero");

const duplicateBlocks = { ...sample, state_blocks: [...sample.state_blocks,
  { block_index: 1, multiplicity: 1, roots: [{ root: 0, energy_Eh: -8, relative_energy_eV: 0, configurations }] }
] };
rows = model.buildCasscfScientificStates(duplicateBlocks);
assert.equal(rows.filter(row => row.method === "CASSCF" && row.root === 0).length, 2, "keep equal roots in different blocks");
assert.equal(rows.find(row => row.method === "NEVPT2" && row.root === 0).configurations.length, 0, "ambiguous block ownership cannot inherit character");
assert.equal(rows.find(row => row.method === "CASSCF" && row.root === 0 && row.block === 0).relativeEnergyEv, null, "unscoped transition cannot be attributed to multiple blocks");

const legacy = structuredClone(sample);
delete legacy.nevpt2.state_assignments;
assert.equal(model.buildCasscfScientificStates(legacy).find(row => row.method === "NEVPT2" && row.root === 0).configurations.length, 0, "unverified cross-method character remains absent");
assert.equal(model.casscfConvergenceLabel({ summary: { converged: false }, convergence: { status: "not_confirmed" } }), "Convergence not confirmed", "legacy false does not imply reported failure");
assert.equal(model.casscfConvergenceLabel({ summary: { converged: true }, convergence: { status: "incomplete" } }), "Incomplete output", "explicit current status overrides legacy flag");
assert.deepEqual(model.casscfPopulationSchemes({ section_keys: ["mulliken", "missing"], sections: { mulliken: {}, loewdin: {} } }), ["mulliken", "loewdin"], "read object schemes and retain all existing payloads");

const partialScope = structuredClone(sample);
partialScope.nevpt2.total_energies[0].method_occurrence = 0;
assert.ok(!model.buildCasscfScientificStates(partialScope).find(row => row.method === "NEVPT2" && row.source.method_occurrence === 0).correspondence.startsWith("Unique"), "one-sided occurrence scope cannot establish a match");
assert.equal(model.casscfAveragingRows({ ci_step: { blocks: [{ block_index: 0, weight: 0.4, root_weights: [{ root: 0, weight: 0.7 }] }] } })[0].root_averaging_weight, 0.7, "root averaging weight stays distinct from block and configuration weights");

const mappedScope = structuredClone(sample);
mappedScope.state_blocks[0].block_index = 7;
mappedScope.state_blocks[0].block_occurrence = 2;
for (const assignment of mappedScope.nevpt2.state_assignments) {
  assignment.block_index = 7;
  assignment.block_occurrence = 2;
}
const mappedState = model.buildCasscfScientificStates(mappedScope).find(row => row.method === "NEVPT2" && row.root === 0);
assert.equal(mappedState.block, 7, "retain parser-matched NEVPT2 reference block when the total-energy row lacks it");
assert.equal(mappedState.blockOccurrence, 2, "retain the matched block occurrence");
const mappedExport = model.casscfStateExportRow(mappedState);
assert.equal(mappedExport.source_block_index, null, "preserve that the original total-energy row had no printed block");
assert.equal(mappedExport.parser_mapped_identity_fields, "block_index;block_occurrence", "identify precisely which fields came from parser correspondence");

const ambiguousScope = structuredClone(mappedScope);
ambiguousScope.nevpt2.state_assignments[1].correspondence.casscf_root.status = "ambiguous";
assert.equal(model.buildCasscfScientificStates(ambiguousScope).find(row => row.method === "NEVPT2" && row.root === 0).block, null, "ambiguous assignment cannot supply missing block context");

const qdScope = structuredClone(mappedScope);
qdScope.nevpt2.qd_nevpt2 = {
  total_energies: [{ root: 0, multiplicity: 1, energy_Eh: -13 }],
  state_assignments: [{ root: 0, multiplicity: 1, block_index: 7, block_occurrence: 2, correspondence: { casscf_root: { status: "matched" } } }]
};
assert.equal(model.buildCasscfScientificStates(qdScope).find(row => row.method === "QD-NEVPT2").block, null, "QD eigenstates do not acquire heuristic CASSCF block mapping");

const scopedCasscf = structuredClone(sample);
const printedContext = { calculation_occurrence: 0, method_stage: "CASSCF", method_occurrence: 0 };
for (const root of scopedCasscf.state_blocks[0].roots) Object.assign(root, printedContext);
Object.assign(scopedCasscf.transition_energies.lowest_root, printedContext);
for (const transition of scopedCasscf.transition_energies.states) Object.assign(transition, printedContext);
const scopedStates = model.buildCasscfScientificStates(scopedCasscf).filter(row => row.method === "CASSCF");
assert.equal(scopedStates.find(row => row.root === 0).relativeEnergyEv, 0, "grounded CASSCF method occurrence preserves the zero-energy reference");
assert.equal(scopedStates.find(row => row.root === 1).relativeEnergyEv, 2, "grounded CASSCF method occurrence joins its transition table");
delete scopedCasscf.state_blocks[0].roots[1].method_occurrence;
assert.equal(model.buildCasscfScientificStates(scopedCasscf).find(row => row.method === "CASSCF" && row.root === 1).relativeEnergyEv, null, "missing one-sided method scope remains unresolved");

console.log("CASSCF scientific model: 23 semantic regression assertions passed.");
