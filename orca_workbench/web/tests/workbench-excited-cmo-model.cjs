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
  if (absolute.endsWith("ExcitedStatesWorkspace.tsx")) compiled += `\nmodule.exports.inspect = { buildTddftStatePoints, ExcitedStateCompositionPanel };`;
  if (absolute.endsWith("SpectraWorkspace.tsx")) compiled += `\nmodule.exports.inspect = { buildSpectrumCmoLookup, formatSpectrumTransitionCmoCharacter };`;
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

const model = loadModule(path.resolve(__dirname, "../src/modules/nboCmoModel.ts"));
const workspace = loadModule(path.resolve(__dirname, "../src/modules/ExcitedStatesWorkspace.tsx")).inspect;
const spectra = loadModule(path.resolve(__dirname, "../src/modules/SpectraWorkspace.tsx")).inspect;
const cmo = (nbo, label, extra = {}) => ({ mo_index: nbo, nbo_mo_index: nbo, orca_orbital_index: nbo - 1, nbo_contributions: [{ character_label: label, approx_percent: 90 }], ...extra });
const transition = { from_index: 0, from_spin: "a", to_index: 1, to_spin: "a", weight: 0.8 };
const nbo = { nbo_block_index: 2, density_kind: "ground_state", cmo_analysis: [cmo(1, "n(N1)"), cmo(2, "pi*(C2-C3)"), cmo(3, "WRONG-NEXT-ORBITAL")] };
const lookup = model.buildNboCmoLookup(nbo);
let pair = model.pairTransitionCmo(transition, lookup);
assert.equal(pair.from.nboIndex, 1);
assert.equal(pair.to.nboIndex, 2);
assert.equal(pair.from.character, "n(N1)");
assert.equal(pair.to.character, "pi*(C2-C3)");
assert.equal(model.formatTransitionCmo(pair), "n(N1) -> pi*(C2-C3)");
assert.match(model.cmoEndpointCaption(pair.from), /ORCA 0a = NBO CMO 1a/);
const legacy = model.buildNboCmoLookup({ cmo_analysis: [{ mo_index: 1, character_label: "legacy first" }, { nbo_mo_index: 2, character_label: "legacy second" }] });
assert.equal(model.pairTransitionCmo(transition, legacy).to.character, "legacy second", "Legacy 1-based rows convert exactly once");
const conflicting = model.buildNboCmoLookup({ cmo_analysis: [cmo(2, "contradictory", { orca_orbital_index: 0 })] });
assert.equal(model.pairTransitionCmo(transition, conflicting).from.status, "Ambiguous CMO identity");
const duplicate = model.buildNboCmoLookup({ cmo_analysis: [cmo(1, "first"), cmo(1, "second")] });
assert.equal(model.pairTransitionCmo(transition, duplicate).from.character, "");
const invalid = model.buildNboCmoLookup({ cmo_analysis: [cmo(1, "fractional", { orca_orbital_index: 0.4 })] });
assert.equal(model.pairTransitionCmo(transition, invalid).from.character, "");
const channels = model.buildNboCmoLookup({ alpha_spin: { cmo_analysis: [cmo(1, "alpha donor"), cmo(2, "alpha acceptor")] }, beta_spin: { cmo_analysis: [cmo(1, "beta donor"), cmo(2, "beta acceptor")] } });
assert.equal(model.pairTransitionCmo(transition, channels).from.character, "alpha donor");
assert.equal(model.pairTransitionCmo({ from_orbital: "0b", to_orbital: "1b" }, channels).from.character, "beta donor");
assert.equal(model.pairTransitionCmo({ from_index: 0, to_index: 1 }, channels).from.status, "Spin required for CMO pairing");
assert.equal(model.pairTransitionCmo({ ...transition, from_orbital: "0b" }, channels).from.character, "", "Contradictory label and spin cannot pick a channel");
const alphaOnly = model.buildNboCmoLookup({ alpha_spin: { cmo_analysis: [cmo(1, "alpha only")] } });
assert.equal(model.pairTransitionCmo({ from_index: 0, from_spin: "b" }, alphaOnly).from.character, "", "Missing beta is not filled by alpha");
assert.equal(model.pairTransitionCmo({ from_index: 0 }, alphaOnly).from.status, "Spin required for CMO pairing", "A sole printed channel does not establish transition spin");
const mixed = model.buildNboCmoLookup({ cmo_analysis: [cmo(1, "generic alpha copy")], alpha_spin: { cmo_analysis: [cmo(1, "alpha only")] } });
assert.equal(model.pairTransitionCmo({ from_index: 0, from_spin: "b" }, mixed).from.character, "", "A generic table cannot fill an absent spin-resolved beta channel");
const sourceLookup = model.buildNboCmoLookup({ ...nbo, density_kind: "excited_state", root: 4, supplemental_nbo_blocks: [{ provided_sections: ["cmo_analysis"], nbo_block_index: 1, density_kind: "ground_state", root: null }] });
pair = model.pairTransitionCmo(transition, sourceLookup);
assert.equal(pair.from.source.block, 1);
assert.equal(pair.from.source.density, "ground_state");
assert.equal(pair.from.source.root, null);
assert.equal(pair.from.source.supplemental, true);
assert.equal(model.cmoPairExportFields(pair).from_cmo_block, 1);
const tddft = { final_excited_state_block: { method: "TDDFT", manifold: "SINGLET", states: [{ state: 1, energy_eV: 3, transitions: [transition] }] } };
const state = workspace.buildTddftStatePoints(tddft, lookup)[0];
assert.equal(state.transitions[0].cmo.to.character, "pi*(C2-C3)");
const rendered = renderToStaticMarkup(React.createElement(workspace.ExcitedStateCompositionPanel, { selected: state }));
assert.match(rendered, /NBO CMO 1a/);
assert.match(rendered, /NBO CMO 2a/);
assert.match(rendered, /pi\*\(C2-C3\)/);
assert.ok(!rendered.includes("WRONG-NEXT-ORBITAL"));
assert.equal(spectra.formatSpectrumTransitionCmoCharacter(transition, spectra.buildSpectrumCmoLookup({ properties: { nbo } })), "n(N1) -> pi*(C2-C3)", "Electronic spectra and default excited states share the exact association");
if (process.argv[2]) {
  const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const realLookup = model.buildNboCmoLookup(data.nbo);
  const states = workspace.buildTddftStatePoints(data.tddft, realLookup);
  let linked = 0;
  for (const state of states) for (const row of state.transitions) {
    for (const endpoint of [row.cmo.from, row.cmo.to]) if (endpoint.nboIndex !== null) {
      assert.equal(endpoint.nboIndex, endpoint.orcaIndex + 1);
      if (endpoint.character) linked++;
    }
  }
  const homo = model.pairTransitionCmo({ from_index: 109, from_spin: "a", to_index: 110, to_spin: "a" }, realLookup);
  assert.equal(homo.from.nboIndex, 110);
  assert.equal(homo.to.nboIndex, 111);
  assert.match(homo.from.character, /n\(S17\)/);
  assert.match(homo.to.character, /pi\*\(C7-C8\)/);
  assert.ok(linked > 0);
  console.log(`Real retained output: ${states.length} states, ${linked} linked canonical orbital endpoints; ORCA 109/110 -> NBO 110/111 verified.`);
}
console.log("Excited-state CMO pairing passed: normalized/legacy indices, MO zero, spin identity, ambiguity, source context, rendered state rows, and shared spectral mapper.");
