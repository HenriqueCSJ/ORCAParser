const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const filename = path.resolve(__dirname, '../src/modules/volumeSurfaceModel.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const loaded = { exports: {} }; vm.runInThisContext(`(function(exports){${code}\n})`, { filename })(loaded.exports);
const { suggestedSurfaceCutoff: suggested, surfaceCutoffRange: range, surfaceCutoffPosition: position, surfaceCutoffAtPosition: value, surfaceCutoffMessage: message } = loaded.exports;

// A logarithmic slider must cover weak amplitudes and core peaks without changing
// field units or treating its position as an enclosed population.
for (const field of [{ min: -2, max: 3, suggested_isovalue: .002 }, { min: -1e-12, max: 0 }, { min: 0, max: 1e5 }, { min: 0, max: 0 }, { min: -3, max: -1 }]) {
  const r = range(field);
  assert.ok(r.minimum > 0 && Number.isFinite(r.maximum) && r.maximum > r.minimum);
  for (const p of [0, 100, 333, 500, 750, 1000]) {
    const cutoff = value(p, r.minimum, r.maximum);
    assert.ok(Math.abs(position(cutoff, r.minimum, r.maximum) - p) < .002);
  }
  const a = value(250, r.minimum, r.maximum), b = value(500, r.minimum, r.maximum), c = value(750, r.minimum, r.maximum);
  assert.ok(Math.abs(b / a - c / b) / (b / a) < 1e-5, 'equal travel means equal cutoff ratios');
}
assert.equal(suggested({ min: -1, max: 1, suggested_isovalue: .004857340000000001 }), .00485734);
assert.equal(suggested({ min: 0, max: 2, suggested_isovalue: NaN }), .2);
for (const invalid of ['', ' ', '-1', '0', 'Infinity', 'NaN']) assert.match(message({ min: -1, max: 1 }, invalid, 'both'), /finite cutoff/);
assert.equal(message({ min: -.3, max: .2 }, '.1', 'both'), '');
assert.equal(message({ min: -.3, max: .2 }, '.25', 'negative'), '');
assert.match(message({ min: -.3, max: .2 }, '.25', 'positive'), /No selected/);
assert.match(message({ min: -.3, max: .2 }, '.4', 'both'), /No selected/);
assert.equal(message({ min: .1, max: .2 }, '.15', 'positive'), '');
assert.match(message({ min: .1, max: .2 }, '.05', 'positive'), /No selected/, 'constant-above-threshold boxes have no level crossing');
assert.match(message({ min: 0, max: 0 }, '.002', 'both'), /No selected/);
console.log('Surface cutoff regression passed: physical-value log slider, signed level crossings, zero/invalid values, and stable starting precision.');
