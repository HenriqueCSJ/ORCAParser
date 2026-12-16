// Synthetic state-identity regressions; no calculations or scientific artifact exports.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const ts = require("typescript");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const cache = new Map();

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (absolute.endsWith(".json")) return JSON.parse(fs.readFileSync(absolute, "utf8"));
  if (cache.has(absolute)) return cache.get(absolute).exports;
  const module = { exports: {} };
  cache.set(absolute, module);
  let compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
  }).outputText;
  // Inspect the actual workspace's private adapters/exports, without a test-only production API.
  if (absolute.endsWith("ExcitedStatesWorkspace.tsx")) compiled += `\nmodule.exports.inspect = { buildTddftStatePoints, buildTransitionOrbitalStatePoints, buildTransitionOrbitalProtocolRows, buildTransitionOrbitalReportProtocolManifest, buildTransitionOrbitalExportRows, TransitionOrbitalHeroPanel, TransitionOrbitalReadinessPanel };`;
  const localRequire = name => {
    if (!name.startsWith(".")) return require(name);
    const base = path.resolve(path.dirname(absolute), name);
    const resolved = [base, `${base}.ts`, `${base}.tsx`, `${base}/index.ts`].find(candidate => fs.existsSync(candidate) && fs.statSync(candidate).isFile());
    if (!resolved) throw new Error(`Cannot resolve ${name} from ${absolute}`);
    return loadModule(resolved);
  };
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const model = loadModule(path.resolve(__dirname, "../src/modules/transitionOrbitalIdentity.ts"));
const shared = loadModule(path.resolve(__dirname, "../src/modules/excitedStateShared.ts"));
const workspace = loadModule(path.resolve(__dirname, "../src/modules/ExcitedStatesWorkspace.tsx")).inspect;
let checks = 0;
function check(name, run) { run(); checks++; console.log(`PASS: ${name}`); }
const reference = (state = 1, energyEv = 3, extra = {}) => ({ state, energyEv, method: "TDDFT", manifold: "singlet", multiplicity: 1, blockIndex: 0, ...extra });
const pair = { from_index: 4, to_index: 5, occupation: 0.9 };
const nto = (extra = {}) => ({ state: 1, energy_eV: 3, pairs: [pair], ...extra });
const confirmed = (extra = {}) => nto({ energy_match_consistent: true, root_energy_match_within_tolerance: true, energy_match_within_tolerance: true, energy_matched_state: 1, ...extra });
const properties = (ntos, states = [{ state: 1, energy_eV: 3, multiplicity: 1, oscillator_strength: 0.25 }], block = {}) => ({
  property_keys: ["tddft"], properties: { tddft: { final_excited_state_block: { block_index: 0, method: "TDDFT", manifold: "singlet", states, ...block }, nto_states: ntos } }
});

check("same root at incompatible energy does not attach", () => {
  const result = model.resolveNtoAssociation(nto({ energy_eV: 4 }), [reference()]);
  assert.equal(result.matched, null); assert.equal(result.alignment, false);
});
check("explicit rejected nearest candidate cannot be rescued by equal current energy", () => {
  const result = model.resolveNtoAssociation(nto({ state: 8, energy_matched_state: 1, energy_match_within_tolerance: false }), [reference()]);
  assert.equal(result.matched, null); assert.equal(result.alignment, false);
});
check("printed same-root consistency wins over a different near-degenerate nearest root", () => {
  const refs = [reference(1, 3.002), reference(2, 3)];
  const result = model.resolveNtoAssociation(confirmed({ energy_matched_state: 2 }), refs);
  assert.equal(result.matched, refs[0]); assert.equal(result.alignment, true);
});
check("duplicate root identities stay ambiguous even with a parser-positive flag", () => {
  const result = model.resolveNtoAssociation(confirmed(), [reference(), reference(1, 3, { blockIndex: 1 })]);
  assert.equal(result.matched, null); assert.equal(result.alignment, null); assert.match(result.reason, /Several/);
});
check("reported block disambiguates references before energy matching", () => {
  const refs = [reference(), reference(1, 3, { blockIndex: 1 })];
  assert.equal(model.resolveNtoAssociation(confirmed({ block_index: 1 }), refs).matched, refs[1]);
});
check("known method and manifold contradictions prohibit attachment", () => {
  assert.equal(model.resolveNtoAssociation(confirmed({ method: "CIS" }), [reference()]).matched, null);
  assert.equal(model.resolveNtoAssociation(confirmed({ manifold: "triplet", multiplicity: 3 }), [reference()]).matched, null);
});
check("energy equality never matches a different unassigned root", () => {
  assert.equal(model.resolveNtoAssociation(nto({ state: 7 }), [reference()]).matched, null);
});
check("unvalidated energy_matched_state is only a candidate", () => {
  assert.equal(model.resolveNtoAssociation(nto({ state: 7, energy_matched_state: 1 }), [reference()]).matched, null);
});
check("explicit nearest association does not fabricate printed-root alignment", () => {
  const result = model.resolveNtoAssociation(nto({ state: 7, energy_matched_state: 1, energy_match_within_tolerance: true }), [reference()]);
  assert.equal(result.matched.state, 1); assert.equal(result.alignment, null); assert.equal(result.basis, "parser-energy-match");
});
check("same-root rejection is retained even when the nearest candidate is within tolerance", () => {
  const result = model.resolveNtoAssociation(nto({ energy_matched_state: 2, energy_match_within_tolerance: true, energy_match_consistent: false }), [reference(2)]);
  assert.equal(result.matched, null); assert.equal(result.alignment, false);
});
check("missing alignment remains unknown despite a unique root and energy match", () => {
  const result = model.resolveNtoAssociation(nto(), [reference()]);
  assert.ok(result.matched); assert.equal(result.alignment, null);
  assert.equal(model.ntoAlignmentLabel(result.alignment), "unknown");
  assert.deepEqual(model.ntoAlignmentCounts([{ energyConsistent: true }, { energyConsistent: null }, { energyConsistent: false }]), { aligned: 1, unknown: 1, review: 1 });
});
check("parser energy tolerance is 0.005 eV, including its boundary", () => {
  assert.equal(model.resolveNtoAssociation(confirmed({ energy_eV: 3.007 }), [reference()]).matched, null);
  assert.ok(model.resolveNtoAssociation(confirmed({ energy_eV: 3.005 }), [reference()]).matched);
});
check("missing energy cannot inherit reference data from a positive flag", () => {
  assert.equal(model.resolveNtoAssociation(confirmed({ energy_eV: null }), [reference()]).matched, null);
});
check("CC three-argument caller keeps unique same-root pair attachment without TDDFT flags", () => {
  // Shape used by buildEomSteomRootPoints: root.root, root.energy_eV, eomSteom.nto_states.
  const root = { root: 3, energy_eV: 4 };
  const row = nto({ state: 3, energy_eV: 4 });
  assert.equal(shared.findAssignedNtoState([row], root.root, root.energy_eV), row);
  assert.equal(shared.findAssignedNtoState([row], 2, root.energy_eV), null);
  assert.equal(shared.findAssignedNtoState([{ ...row, energy_match_within_tolerance: false }], root.root, root.energy_eV), null);
});
check("shared caller rejects duplicate NTO rows and supports an explicit block context", () => {
  const first = nto({ block_index: 0 }); const second = nto({ block_index: 1 });
  assert.equal(shared.findAssignedNtoState([first, second], 1, 3), null);
  assert.equal(shared.findAssignedNtoState([first, second], 1, 3, { blockIndex: 1 }), second);
  assert.equal(shared.findAssignedNtoState([nto(), nto()], 1, 3), null);
});
check("mismatched NTO retains every pair, printed root, candidate and its own source metadata", () => {
  const row = nto({ state: 7, energy_eV: 5, energy_matched_state: 1, energy_match_within_tolerance: false, pairs: [pair, { ...pair, from_index: 2, occupation: 0.1 }], output_file: "source.nto" });
  const selected = workspace.buildTransitionOrbitalStatePoints(properties([row]))[0];
  assert.equal(selected.state, 7); assert.equal(selected.parserMatchedState, 1); assert.equal(selected.matchedState, null);
  assert.equal(selected.pairs.length, 2); assert.equal(selected.sourceRecord, row);
  assert.equal(selected.energyEv, 5); assert.equal(selected.oscillator, null); assert.equal(selected.method, "TDDFT/CIS"); assert.equal(selected.manifold, "");
  assert.equal(selected.outputFile, "source.nto"); assert.equal(selected.energyConsistent, false);
  assert.match(selected.label, /State 7/); assert.doesNotMatch(selected.label, /S1/);
});
check("ambiguous ladder rows do not supply labels, oscillator strength or NTO attachments", () => {
  const data = properties([confirmed()], [{ state: 1, energy_eV: 3, method: "TDDFT", multiplicity: 1 }, { state: 1, energy_eV: 3, method: "CIS", multiplicity: 3 }]);
  const selected = workspace.buildTransitionOrbitalStatePoints(data)[0];
  assert.equal(selected.matchedState, null); assert.equal(selected.oscillator, null); assert.equal(selected.manifold, ""); assert.equal(selected.energyConsistent, null);
  assert.ok(workspace.buildTddftStatePoints(data.properties.tddft).every(state => !state.ntoPairs.length));
});
check("unknown alignment is unknown in actual UI, CSV rows and protocol counts", () => {
  const states = workspace.buildTransitionOrbitalStatePoints(properties([nto()]));
  const selected = states[0];
  const rows = workspace.buildTransitionOrbitalProtocolRows(selected, states);
  const manifest = workspace.buildTransitionOrbitalReportProtocolManifest(selected, states, rows);
  assert.equal(rows.find(row => row.key === "alignment").value, "unknown");
  assert.equal(rows.find(row => row.key === "alignment").status, "missing");
  assert.equal(manifest.coverage.energyAlignedCount, 0); assert.equal(manifest.coverage.energyUnknownCount, 1);
  assert.equal(manifest.selectedState.energyAlignment, "unknown");
  assert.equal(workspace.buildTransitionOrbitalExportRows(states)[0].energy_alignment, "unknown");
  const hero = renderToStaticMarkup(React.createElement(workspace.TransitionOrbitalHeroPanel, { selected, states }));
  const readiness = renderToStaticMarkup(React.createElement(workspace.TransitionOrbitalReadinessPanel, { selected, states }));
  assert.match(hero, /alignment unknown/); assert.doesNotMatch(hero, /root-aligned/); assert.match(readiness, /unknown/); assert.match(readiness, /0\/1 state/);
});
check("explicitly consistent NTO retains verified metadata and alignment", () => {
  const selected = workspace.buildTransitionOrbitalStatePoints(properties([confirmed()]))[0];
  assert.equal(selected.state, 1); assert.equal(selected.matchedState, 1); assert.equal(selected.oscillator, 0.25); assert.equal(selected.method, "TDDFT"); assert.equal(selected.manifold, "singlet"); assert.equal(selected.energyConsistent, true);
});
check("source-provided values survive even when reference association is rejected", () => {
  const selected = workspace.buildTransitionOrbitalStatePoints(properties([nto({ energy_eV: 5, oscillator_strength: 0, method: "CIS", manifold: "triplet" })]))[0];
  assert.equal(selected.oscillator, 0); assert.equal(selected.method, "CIS"); assert.equal(selected.manifold, "triplet");
});
check("repeated NTO headers/files remain separately reachable", () => {
  const rows = workspace.buildTransitionOrbitalStatePoints(properties([nto({ output_file: "same.nto" }), nto({ output_file: "same.nto" })]));
  assert.equal(rows.length, 2); assert.notEqual(rows[0].id, rows[1].id);
});
check("spectrum assignments must match block and energy before supplying oscillator strength", () => {
  const data = properties([], [{ state: 1, energy_eV: 3 }]).properties.tddft;
  data.spectra = { absorption_electric_dipole: { transitions: [{ assignment_state: 1, assignment_block_index: 1, energy_eV: 3, oscillator_strength: 0.7 }] } };
  assert.equal(workspace.buildTddftStatePoints(data)[0].oscillator, null);
  data.spectra.absorption_electric_dipole.transitions[0].assignment_block_index = 0;
  assert.equal(workspace.buildTddftStatePoints(data)[0].oscillator, 0.7);
});
console.log(`PASS: ${checks} NTO identity, caller, UI and export regressions`);
