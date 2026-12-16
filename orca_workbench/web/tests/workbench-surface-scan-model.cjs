// Synthetic scan records and UI semantics; no ORCA run, server or figure artifacts.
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
  const module = { exports: {} }; cache.set(absolute, module);
  let compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
  }).outputText;
  if (absolute.endsWith("SurfaceScanWorkspace.tsx")) compiled += `\nmodule.exports.inspect = { buildSurfaceScanFrames, SurfaceScanChart, SurfaceScanControlsPanel, buildSurfaceScanInterpretationGate, buildSurfaceScanProtocolManifest, findSurfaceScanLocalExtrema, SurfaceScanStructurePanel };`;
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
const model = loadModule(path.resolve(__dirname, "../src/modules/surfaceScanModel.ts"));
const workspace = loadModule(path.resolve(__dirname, "../src/modules/SurfaceScanWorkspace.tsx"));
const inspect = workspace.inspect;
let checks = 0;
function check(name, run) { run(); checks++; console.log(`PASS: ${name}`); }
const rawStep = (step, energy = 0, extra = {}) => ({ step, coordinate_values: [step], coordinate_labels: ["R(C1,C2)"], relative_actual_energy_kcal_mol: energy, ...extra });
const frame = (extra = {}) => ({ frame: 1, reportedFrame: 1, step: null, atoms: [], comment: "", atomCount: 0, energyEh: null, ...extra });

check("missing-energy and failed steps remain complete records", () => {
  const source = [rawStep(1, 0), rawStep(2, null, { status: "failed", optimized_xyz_file: "failed.xyz" }), rawStep(3, 2)];
  const points = model.buildSurfaceScanPoints(source);
  assert.equal(points.length, 3); assert.equal(points[1].energy, null); assert.equal(points[1].sourceRecord, source[1]);
  const exported = model.buildSurfaceScanExportRows(points);
  assert.equal(exported.length, 3); assert.equal(exported[1].relative_actual_energy_kcal_mol, null);
  assert.equal(exported[1].source_record.status, "failed"); assert.equal(exported[1].optimized_xyz_file, "failed.xyz");
});
check("coordinate selection preserves null slots and every coordinate", () => {
  const source = [rawStep(1, 0, { coordinate_values: [null, 140], coordinate_labels: ["R", "Angle"] })];
  const first = model.buildSurfaceScanPoints(source, 0)[0];
  const second = model.buildSurfaceScanPoints(source, 1)[0];
  assert.equal(first.coord, null); assert.equal(second.coord, 140); assert.equal(second.coordinateLabel, "Angle");
  assert.deepEqual(second.coordinateValues, [null, 140]);
});
check("missing coordinates never become invented coordinate values", () => {
  assert.equal(model.buildSurfaceScanPoints([rawStep(4, 0, { coordinate_values: [] })])[0].coord, null);
  assert.equal(model.buildSurfaceScanPoints([rawStep(4, 0, { coordinate_values: [] })], -1)[0].coord, 4);
  assert.equal(model.buildSurfaceScanPoints([rawStep(null)], -1)[0].coord, null);
});
check("explicit frame identity selects a unique frame independently of array position", () => {
  const point = model.buildSurfaceScanPoints([rawStep(7, 0, { structure_frame: 42 })])[0];
  const expected = frame({ frame: 42, reportedFrame: 42, step: 7 });
  assert.equal(model.findSurfaceScanFrame([expected, frame()], point), expected);
});
check("positional frame fallback is removed", () => {
  const point = model.buildSurfaceScanPoints([rawStep(1)])[0];
  assert.equal(model.findSurfaceScanFrame([frame({ reportedFrame: null })], point), null);
});
check("a unique printed step can associate a frame", () => {
  const point = model.buildSurfaceScanPoints([rawStep(7)])[0];
  const expected = frame({ step: 7 });
  assert.equal(model.findSurfaceScanFrame([frame({ step: 3 }), expected], point), expected);
});
check("unreported step cannot use the display row number as identity", () => {
  const point = model.buildSurfaceScanPoints([rawStep(null)])[0];
  assert.equal(point.row, 1); assert.equal(point.reportedStep, null);
  assert.equal(model.findSurfaceScanFrame([frame({ step: 1 })], point), null);
});
check("contradictory explicit frame and step do not fall back to another match", () => {
  const point = model.buildSurfaceScanPoints([rawStep(1, 0, { structure_frame: 2 })])[0];
  assert.equal(model.findSurfaceScanFrame([frame({ step: 1 }), frame({ frame: 2, reportedFrame: 2, step: 3 })], point), null);
  assert.equal(model.findSurfaceScanFrame([frame({ step: 1 })], point), null);
});
check("duplicate frame or step identities remain unresolved", () => {
  const point = model.buildSurfaceScanPoints([rawStep(1, 0, { structure_frame: 1 })])[0];
  assert.equal(model.findSurfaceScanFrame([frame(), frame()], point), null);
  assert.equal(model.findSurfaceScanFrame([frame({ step: 1 }), frame({ step: 1 })], { ...point, structureFrame: null }), null);
});
check("workspace frame adapter does not invent an explicit frame ID", () => {
  const frames = inspect.buildSurfaceScanFrames({ structure_frames: [{ step: 8, atoms: [] }] });
  assert.equal(frames[0].reportedFrame, null);
  const point = model.buildSurfaceScanPoints([rawStep(1, 0, { structure_frame: 1 })])[0];
  assert.equal(model.findSurfaceScanFrame(frames, point), null);
});
check("missing energies split each series instead of connecting across the gap", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1, 0), rawStep(2, 1), rawStep(3, null, { relative_scf_energy_kcal_mol: 9 }), rawStep(4, 2)]);
  const segments = model.scanSeriesSegments(points, "actualEnergy");
  assert.deepEqual(segments.map(segment => segment.map(sample => sample.point.step)), [[1, 2], [4]]);
  assert.deepEqual(model.scanSeriesSegments(points, "scfEnergy").map(segment => segment.map(sample => sample.point.step)), [[3]]);
});
check("missing coordinates and numbered scan steps also split the path", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1), rawStep(2, 1, { coordinate_values: [] }), rawStep(4, 2), rawStep(6, 3)]);
  assert.deepEqual(model.scanSeriesSegments(points, "actualEnergy").map(segment => segment.map(sample => sample.point.step)), [[1], [4], [6]]);
});
check("analysis does not mix actual and SCF surfaces at missing values", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1, 0), rawStep(2, null, { relative_scf_energy_kcal_mol: 50 }), rawStep(3, 2)]);
  assert.deepEqual(model.availableScanProfile(points).map(point => point.step), [1, 3]);
  assert.equal(inspect.findSurfaceScanLocalExtrema(points).maxima.length, 0);
  assert.deepEqual(model.scanProfilePoints(points, "scf").map(point => point.energy), [null, 50, null]);
});
check("an unbracketed interior high point is not promoted to a transition-state seed", () => {
  const scan = { steps: [rawStep(1, 0), rawStep(2, null), rawStep(3, 4), rawStep(4, null), rawStep(5, 0)] };
  const points = model.buildSurfaceScanPoints(scan.steps);
  const gate = inspect.buildSurfaceScanInterpretationGate(scan, points, [], {}, []);
  const protocol = inspect.buildSurfaceScanProtocolManifest(scan, points, [], {}, [], points[1], null, "both", gate);
  assert.equal(protocol.energyProfile.pointCount, 5); assert.equal(protocol.energyProfile.points[1].actualEnergyKcalMol, null);
  assert.equal(protocol.extrema.interiorMaximum, false); assert.equal(protocol.extrema.endpointMaximum, false);
  assert.match(protocol.extrema.transitionStateSeed, /No bracketed/);
});
check("valid local extrema survive in the selected energy series", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1, 0, { relative_scf_energy_kcal_mol: 3 }), rawStep(2, 2, { relative_scf_energy_kcal_mol: 1 }), rawStep(3, 0, { relative_scf_energy_kcal_mol: 3 })]);
  assert.equal(inspect.findSurfaceScanLocalExtrema(points).maxima[0].step, 2);
  assert.equal(inspect.findSurfaceScanLocalExtrema(points, "scf").minima[0].step, 2);
});
check("unknown coordinate or step identity cannot establish a bracketed scan extremum", () => {
  const missingCoordinate = model.buildSurfaceScanPoints([rawStep(1, 0), rawStep(2, 2, { coordinate_values: [] }), rawStep(3, 0)]);
  const missingStep = model.buildSurfaceScanPoints([rawStep(1, 0), rawStep(null, 2), rawStep(3, 0)]);
  assert.equal(inspect.findSurfaceScanLocalExtrema(missingCoordinate).maxima.length, 0);
  assert.equal(inspect.findSurfaceScanLocalExtrema(missingStep).maxima.length, 0);
});
check("actual-only chart cannot substitute an SCF-only dataset", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1, null, { relative_scf_energy_kcal_mol: 1 }), rawStep(2, null, { relative_scf_energy_kcal_mol: 2 })]);
  const html = renderToStaticMarkup(React.createElement(inspect.SurfaceScanChart, { points, energyUnit: "kcal/mol", surfaceMode: "actual", selectedStep: 1, onSelectStep() {} }));
  assert.match(html, /No energies and coordinates/); assert.doesNotMatch(html, /<polyline/);
});
check("actual chart renders distinct gap-separated lines without invalid SVG numbers", () => {
  const points = model.buildSurfaceScanPoints([rawStep(1, 0), rawStep(2, 1), rawStep(3, null), rawStep(4, 2)]);
  const html = renderToStaticMarkup(React.createElement(inspect.SurfaceScanChart, { points, energyUnit: "kcal/mol", surfaceMode: "actual", selectedStep: 3, onSelectStep() {} }));
  assert.equal((html.match(/<polyline/g) || []).length, 2); assert.doesNotMatch(html, /NaN|Infinity/); assert.match(html, /remain gaps/);
});
check("all steps and an explicit coordinate selector reach the workspace", () => {
  const steps = Array.from({ length: 125 }, (_, index) => rawStep(index + 1, index === 124 ? null : index, { coordinate_values: [index, index * 2], coordinate_labels: ["R", "Angle"] }));
  const html = renderToStaticMarkup(React.createElement(workspace.SurfaceScanWorkspace, { properties: { property_keys: ["surface_scan"], properties: { surface_scan: { steps, parameters: [{ label: "R" }, { label: "Angle", unit: "degree" }] } } }, visibleKeys: ["surface_scan"], tables: [], renderMoleculeViewer() { throw new Error("Unlinked geometry must not render"); } }));
  assert.match(html, /Surface scan coordinate/); assert.match(html, /Angle \(degree\)/);
  assert.match(html, /value="125"/); assert.match(html, /Step 125/); assert.match(html, /Complete scan step records/);
  assert.equal(model.buildSurfaceScanExportRows(model.buildSurfaceScanPoints(steps)).length, 125);
});
console.log(`PASS: ${checks} surface scan identity, completeness, series and UI regressions`);
