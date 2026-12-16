// Spectral coordinates, comparison semantics and complete row access; no private outputs required.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");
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

const model = loadModule(path.resolve(__dirname, "../src/modules/spectraMasterModel.ts"));
const kernels = loadModule(path.resolve(__dirname, "../src/modules/spectralKernels.ts"));
function dataset(overrides = {}) {
  return {
    id: "calculation-1", title: "Absorption block 1", family: "electronic", kind: "uv-vis-absorption",
    source: { propertyKey: "tddft", path: "tddft.spectra.absorption", tableId: "block-1" },
    primaryAxis: { unit: "eV", transformableUnits: ["eV", "nm", "cm-1"] },
    primarySignal: { kind: "oscillator-strength", unit: "dimensionless", signed: false, label: "oscillator strength" },
    ...overrides
  };
}
function stick(index, axisUnit = "nm") {
  const nativeX = 2 + index / 100;
  return {
    key: `block-1:stick:${index}`, label: `State ${index}`, datasetId: "calculation-1",
    x: model.convertSpectralAxisValue(nativeX, "eV", axisUnit), scaledIntensity: 0.4,
    rawX: nativeX, rawY: 0.2,
    source: { id: `block-1:stick:${index}`, label: `State ${index}`, x: nativeX, xUnit: "eV", value: 0.2, sourceRowIndex: index, signalKind: "oscillator-strength", metadata: {} }
  };
}

test("nm stick export pairs displayed and native coordinates with their own units", () => {
  const [row] = model.buildSpectralStickExportRows(dataset(), [stick(0)], "nm");
  assert.equal(row.x, 619.920992);
  assert.equal(row.axis_unit, "nm");
  assert.equal(row.raw_x, 2);
  assert.equal(row.raw_axis_unit, "eV");
  assert.equal(row.intensity, 0.4);
  assert.equal(row.raw_intensity, 0.2);
  assert.equal(row.raw_signal_unit, "dimensionless");
  assert.equal(row.source_path, "tddft.spectra.absorption");
  assert.equal(row.stick_id, "block-1:stick:0");
});

test("nonlinear axis conversion round trips and rejects undefined zero wavelength", () => {
  const wavelength = model.convertSpectralAxisValue(3.1, "eV", "nm");
  assert.ok(Math.abs(model.convertSpectralAxisValue(wavelength, "nm", "eV") - 3.1) < 1e-12);
  assert.equal(model.convertSpectralAxisValue(0, "eV", "nm"), null);
  assert.equal(model.convertSpectralAxisValue(300, "mT", "eV"), null);
});

test("complete transition rows retain the final row and source identity beyond former limits", () => {
  const rows = model.buildSpectralStickExportRows(dataset(), Array.from({ length: 2501 }, (_, index) => stick(index)), "nm");
  assert.equal(rows.length, 2501);
  assert.equal(rows[80].label, "State 80");
  assert.equal(rows[2500].stick_id, "block-1:stick:2500");
  assert.equal(rows[2500].source_row, 2501);
});

test("all peak rows retain their original selection ordinal beyond twelve peaks", () => {
  const peaks = Array.from({ length: 40 }, (_, index) => ({ x: index + 1, y: 1, nearest: stick(index), contributors: [] }));
  const rows = model.buildSpectralPeakTableRows(peaks, "eV");
  assert.equal(rows.length, 40);
  assert.equal(rows[39].peak, 40);
  assert.equal(rows[39].lead, "State 39");
  assert.equal(rows[39].axis_unit, "eV");
});

test("the shared peak finder retains more than twelve separated maxima", () => {
  const sticks = Array.from({ length: 30 }, (_, index) => ({ key: `peak-${index}`, label: `Peak ${index}`, x: index + 1, scaledIntensity: 1 }));
  const curve = kernels.buildSpectralEnvelopeCurve(sticks, 0, 31, 0.1, "gaussian", 3101);
  const peaks = kernels.estimateSpectralPeaks(curve, sticks, 0.1, "gaussian", 0.08);
  assert.equal(peaks.length, 30, "Peak finding must not reduce the scientific dataset to the strongest twelve");
  assert.equal(peaks[29].nearest.key, "peak-29");
});

test("all overlapping contributors survive and their complete fractions sum to one", () => {
  const sticks = Array.from({ length: 8 }, (_, index) => ({ key: `contributor-${index}`, label: `Contributor ${index}`, x: 2, scaledIntensity: index + 1 }));
  const curve = kernels.buildSpectralEnvelopeCurve(sticks, 1, 3, 0.2, "gaussian", 201);
  const [peak] = kernels.estimateSpectralPeaks(curve, sticks, 0.2, "gaussian", 0.08);
  assert.equal(peak.contributors.length, 8);
  assert.ok(Math.abs(peak.contributors.reduce((sum, contributor) => sum + contributor.fraction, 0) - 1) < 1e-12);
  assert.equal(peak.contributors[7].point.key, "contributor-0");
  assert.equal(peak.contributors[7].fraction, 1 / 36);
});

test("a negative overlay is included even when the active signal is positive", () => {
  const range = model.spectralYDomain([0, 0.3, -1.8], false);
  assert.ok(range.min < -1.8);
  assert.ok(range.max > 0.3);
});

test("declared signed signal keeps zero centered even when sampled values are positive", () => {
  assert.ok(model.spectralYDomain([0.1, 0.2], true).min < 0);
  assert.equal(model.spectralYDomain([0.1, 0.2], false).min, 0);
  assert.ok(Number.isFinite(model.spectralYDomain([NaN, Infinity], false).max));
});

test("different signal quantities remain overlay-only and cannot produce numerical scores", () => {
  const cd = dataset({ primarySignal: { kind: "rotatory-strength", unit: "cgs", signed: true } });
  const compatibility = model.spectralComparisonCompatibility(dataset(), cd, "nm");
  assert.equal(compatibility.status, "overlay-only");
  assert.equal(compatibility.canOverlay, true);
  const metrics = model.buildSpectralComparisonMetrics([{ x: 1, y: 1 }, { x: 2, y: 2 }], [{ x: 1, y: -1 }, { x: 2, y: -2 }], [], [], compatibility);
  assert.equal(metrics.rmse, null);
  assert.equal(metrics.cosine, null);
  assert.deepEqual(metrics.residualCurve, []);
});

test("unspecified imported signal units do not acquire quantitative meaning through normalization", () => {
  const imported = dataset({ primarySignal: { kind: "oscillator-strength", unit: "imported units", signed: false } });
  const compatibility = model.spectralComparisonCompatibility(dataset(), imported, "eV");
  assert.equal(compatibility.status, "overlay-only");
  assert.equal(compatibility.canCalculateMetrics, false);
});

test("matching quantity with different signal units stays a visual overlay", () => {
  const candidate = dataset({ primarySignal: { kind: "oscillator-strength", unit: "arbitrary units", signed: false } });
  assert.equal(model.spectralComparisonCompatibility(dataset(), candidate, "eV").canCalculateMetrics, false);
});

test("unsupported comparison axes neither overlay nor produce metrics", () => {
  const field = dataset({ primaryAxis: { unit: "mT", transformableUnits: ["mT"] } });
  const compatibility = model.spectralComparisonCompatibility(dataset(), field, "eV");
  assert.equal(compatibility.status, "incompatible-axis");
  assert.equal(compatibility.canOverlay, false);
});

test("compatible curves produce a negative residual which is included in the display domain", () => {
  const compatibility = model.spectralComparisonCompatibility(dataset(), dataset({ id: "second" }), "eV");
  const metrics = model.buildSpectralComparisonMetrics([{ x: 1, y: 1 }, { x: 2, y: 2 }], [{ x: 1, y: 2 }, { x: 2, y: 4 }], [], [], compatibility);
  assert.equal(compatibility.status, "quantitative");
  assert.equal(metrics.overlapCount, 2);
  assert.equal(metrics.rmse, Math.sqrt(2.5));
  assert.deepEqual(metrics.residualCurve, [{ x: 1, y: -1 }, { x: 2, y: -2 }]);
  assert.ok(model.spectralYDomain([1, 2, 4, ...metrics.residualCurve.map(point => point.y)], false).min < -2);
});

test("nonoverlapping compatible data do not report an invented score", () => {
  const compatibility = model.spectralComparisonCompatibility(dataset(), dataset(), "eV");
  const metrics = model.buildSpectralComparisonMetrics([{ x: 1, y: 1 }, { x: 2, y: 2 }], [{ x: 3, y: 1 }, { x: 4, y: 2 }], [], [], compatibility);
  assert.equal(metrics.overlapCount, 0);
  assert.equal(metrics.rmse, null);
});
