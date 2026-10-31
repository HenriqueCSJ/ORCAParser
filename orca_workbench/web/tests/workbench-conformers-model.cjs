const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");
const cache = new Map();
function load(file) {
  const absolute = path.resolve(file);
  if (cache.has(absolute)) return cache.get(absolute);
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const localRequire = name => name.startsWith(".") ? load(path.resolve(path.dirname(absolute), `${name}.ts`)) : require(name);
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}
const model = load(path.resolve(__dirname, "../src/modules/conformerPopulationModel.ts"));
const ensemble = [
  { conformer: 1, relative_energy_kcal_mol: 0, degeneracy: 1, percent_total: 90, percent_cumulative: 90 },
  { conformer: 2, relative_energy_kcal_mol: 1, degeneracy: 1, percent_total: 9, percent_cumulative: 99 },
  { conformer: 3, relative_energy_kcal_mol: 2, degeneracy: 1, percent_total: 1, percent_cumulative: 100 }
];
const retained = points => model.filterConformerPoints(points, 3, 10).map(point => point.conformer);
assert.deepEqual(retained(model.buildConformerPoints(ensemble, 100, "reported")), [1]);
assert.deepEqual(retained(model.buildConformerPoints(ensemble, 1000, "reported")), [1], "Changing the comparison temperature cannot mutate reported weights");
const cold = model.buildConformerPoints(ensemble, 100, "recomputed");
const hot = model.buildConformerPoints(ensemble, 1000, "recomputed");
assert.deepEqual(retained(cold), [1]);
assert.deepEqual(retained(hot), [1, 2, 3], "Selected temperature governs recomputed-basis retention");
assert.equal(hot[1].printedPercent, 9);
assert.equal(hot[1].cumulative, 99, "Printed cumulative values remain intact");
assert.ok(Math.abs(model.conformerPopulationSum(hot) - 100) < 1e-10);
assert.ok(Math.abs(hot[2].activeCumulative - 100) < 1e-10);
assert.notEqual(hot[1].activeCumulative, hot[1].cumulative);
assert.equal(model.conformerCoverageCount(hot, 90), 3);

const missingEnergy = [...ensemble, { conformer: 4, percent_total: 0.5, degeneracy: 1, note: "unresolved-tail" }];
const incomplete = model.buildConformerPoints(missingEnergy, 300, "recomputed");
assert.equal(incomplete.length, 4, "Missing-energy conformers are retained as source records");
assert.ok(incomplete.every(point => point.percent === null && point.boltzmannPercent === null), "A partial ensemble cannot receive complete normalized weights");
assert.ok(incomplete.every(point => model.conformerRetentionStatus(point, 3, 10) === "unknown"));
assert.equal(model.conformerPopulationSum(incomplete), null);
assert.equal(model.conformerRetainedCoverage(incomplete, []), null);
assert.equal(model.conformerParticipationRatio(incomplete), null);
assert.equal(model.conformerCoverageCount(incomplete, 90), null);
assert.equal(model.conformerRetentionStatus(model.buildConformerPoints(missingEnergy, 300, "reported")[3], 3, 10), "unknown");
const exported = model.buildConformerExportRows(incomplete, 3, 10);
assert.equal(exported[3].note, "unresolved-tail");
assert.equal(exported[3].source_row, 4);
assert.equal(exported[3].selected_population_percent, null);
assert.equal(exported[3].retention_status, "unknown");

const absentDegeneracy = ensemble.map(({ degeneracy, ...row }) => row);
assert.ok(model.buildConformerPoints(absentDegeneracy, 300, "recomputed").every(point => point.percent === null));
const equal = model.buildConformerPoints(absentDegeneracy, 300, "recomputed", "equal");
assert.ok(equal.every(point => point.percent !== null && point.degeneracy === null && point.usedDegeneracy === 1));
assert.equal(model.buildConformerExportRows(equal)[0].degeneracy_basis, "equal");
assert.equal(model.buildConformerExportRows(equal)[0].recomputation_degeneracy, 1);
const shifted = model.buildConformerPoints(ensemble.map(row => ({ ...row, relative_energy_kcal_mol: row.relative_energy_kcal_mol + 10000 })), 1000, "recomputed");
assert.deepEqual(shifted.map(point => point.percent), hot.map(point => point.percent), "Stable normalization must not turn all large-energy weights into zero");
assert.ok(model.buildConformerPoints(ensemble, 0, "recomputed").every(point => point.percent === null));
console.log("Conformer model regressions passed: explicit population/degeneracy basis, temperature-dependent retention and preserved unknown records.");
