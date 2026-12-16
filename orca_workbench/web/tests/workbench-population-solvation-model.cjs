const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");
function load(name) {
  const file = path.resolve(__dirname, `../src/modules/${name}.ts`);
  const compiled = ts.transpileModule(fs.readFileSync(file, "utf8"), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const module = { exports: {} };
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: file })(require, module, module.exports);
  return module.exports;
}
const { populationPairwiseStatistics } = load("populationPairwiseModel");
const rows = Array.from({ length: 300 }, (_, index) => ({ atomRow: index + 1, activeValue: index === 299 ? 1 : 0, referenceValue: 0, delta: null }));
const statistics = populationPairwiseStatistics(rows);
assert.equal(statistics.points.length, 300);
assert.equal(statistics.rms, Math.sqrt(1 / 300), "A paired outlier beyond row240 contributes to full-scope RMS even if cached delta is missing");
assert.equal(statistics.max, 1, "The full range includes undisplayed outliers");
assert.equal(statistics.min, 0);
assert.equal(populationPairwiseStatistics(rows.toReversed()).rms, statistics.rms, "Changing row order cannot change the scientific scope");
const incomplete = [{ activeValue: 4, referenceValue: null }, { activeValue: null, referenceValue: 7 }, { activeValue: NaN, referenceValue: 1 }];
assert.equal(populationPairwiseStatistics(incomplete).rms, null, "Missing measurements are not zero differences");
assert.equal(populationPairwiseStatistics([...rows, ...incomplete]).points.length, 300);
assert.equal(populationPairwiseStatistics(rows.slice(0, 10)).rms, 0, "An intentional scientific filter defines the statistic's scope");

const { solvationInputOutputConsistent, solvationAlignmentStatus, solvationAlignmentTone } = load("solvationAlignmentModel");
for (const summary of [ {}, { input_model: "CPCM" }, { output_model: "CPCM" }, { input_model: "CPCM", primary_model: "CPCM" }, { input_model: " ", output_model: "CPCM" }, { input_model: "N/A", output_model: "CPCM" } ]) {
  assert.equal(solvationInputOutputConsistent(summary), null, "Missing independent model evidence must remain unknown");
  assert.equal(solvationAlignmentStatus(solvationInputOutputConsistent(summary)), "unknown");
  assert.equal(solvationAlignmentTone(solvationInputOutputConsistent(summary)), "muted");
}
assert.equal(solvationInputOutputConsistent({ input_model: " cpcm ", output_model: "CPCM" }), true);
assert.equal(solvationInputOutputConsistent({ input_model: "CPCMC", output_model: "CPCM" }), true, "Existing CPCMC input alias remains compatible");
assert.equal(solvationInputOutputConsistent({ input_model: "SMD", output_model: "CPCM" }), false);
assert.equal(solvationAlignmentStatus(true), "aligned");
assert.equal(solvationAlignmentStatus(false), "mismatched");
console.log("Population/solvation model regressions passed: full-scope statistics and explicit alignment uncertainty.");
