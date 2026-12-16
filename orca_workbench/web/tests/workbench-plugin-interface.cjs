// Plugin registration, shared spectral preparation and lazy legacy rendering.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");
const ts = require("typescript");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const cache = new Map();
function loadModule(filename) {
  let absolute = path.resolve(filename);
  if (!path.extname(absolute)) absolute += fs.existsSync(absolute + ".ts") ? ".ts" : ".tsx";
  if (cache.has(absolute)) return cache.get(absolute).exports;
  const module = { exports: {} };
  cache.set(absolute, module);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(
    name => name.startsWith(".") ? loadModule(path.resolve(path.dirname(absolute), name)) : require(name), module, module.exports);
  return module.exports;
}
const source = name => path.resolve(__dirname, "../src/", name);
const { discoverWorkbenchPlugins, loadWorkbenchExtensions } = loadModule(source("workbenchModules/pluginDiscovery"));
const { WORKBENCH_INTERFACE_CONTRACT } = loadModule(source("workbenchModules/types"));
const spectral = loadModule(source("workbenchModules/spectralDatasets"));
function plugin(id = "extension_probe") {
  return { id, label: "Extension probe", hint: "Contract test", tone: "neutral", category: "scientific",
    scientificContract: "Reuse parser data", presentationPriority: [], researchSources: [],
    presentation: { primaryQuestion: "Test?", recommendedView: "Panel", auditSignal: "Missing data", scientistCaution: "Synthetic fixture", evidenceChecklist: [] },
    count: () => 1, render: () => React.createElement("p", null, "Discovered renderer") };
}
function bundle(id, modules) { return { WORKBENCH_PLUGIN: { id, modules, interfaceContract: WORKBENCH_INTERFACE_CONTRACT } }; }
function table(method = "tddft", signal = "oscillator_strength") {
  return { id: method, title: `${method} absorption spectrum`, propertyKey: method, path: `${method}.spectra.absorption`,
    columns: ["state", "energy_eV", signal], rows: [{ state: 1, energy_eV: 3, [signal]: 0.2 }] };
}
test("discovery accepts namespaced IDs, orders files and preserves renderer identity", () => {
  const a = plugin("lab_a"), z = plugin("lab_z");
  const found = discoverWorkbenchPlugins({ "z.plugin.tsx": bundle("z", [z]), "nested/a.plugin.tsx": bundle("a", [a]) }, [plugin("scf")]);
  assert.deepEqual(found.map(p => p.id), ["lab_a", "lab_z"]);
  assert.equal(found[0], a);
  assert.deepEqual(discoverWorkbenchPlugins({}, []), []);
});
test("duplicate built-ins, extension IDs and bundle IDs are rejected with source paths", () => {
  assert.throws(() => discoverWorkbenchPlugins({ "lab.plugin.tsx": bundle("lab", [plugin("scf")]) }, [plugin("scf")]), /lab.plugin.tsx: duplicate module id scf/);
  assert.throws(() => discoverWorkbenchPlugins({ a: bundle("a", [plugin()]), b: bundle("b", [plugin()]) }, []), /duplicate module id/);
  assert.throws(() => discoverWorkbenchPlugins({ a: bundle("same", []), b: bundle("same", []) }, []), /duplicate plugin bundle/);
});
test("incompatible UI versions, incomplete presentation and invalid callbacks fail early", () => {
  for (const value of [{}, { WORKBENCH_PLUGIN: { id: "old", modules: [], interfaceContract: "v0" } },
    bundle("bad", [{ ...plugin(), presentation: { evidenceChecklist: [] } }]),
    bundle("bad", [{ ...plugin(), count: 4 }]), bundle("bad", [{ ...plugin(), researchSources: [3] }])]) {
    assert.throws(() => discoverWorkbenchPlugins({ "invalid.plugin.tsx": value }, []), /invalid.plugin.tsx:/);
  }
});
test("an invalid extension returns an actionable error while preserving the built-in registry", () => {
  const builtins = [plugin("scf")];
  const result = loadWorkbenchExtensions({ "lab.plugin.tsx": bundle("lab", [plugin("scf")]) }, builtins);
  assert.equal(result.plugins.length, 0);
  assert.match(result.error, /lab.plugin.tsx: duplicate module id scf/);
  assert.equal(builtins.length, 1);
  assert.equal(builtins[0].id, "scf");
});
test("counts and consumers reuse one projection until parser or table snapshot changes", () => {
  const properties = { properties: {}, property_keys: [] };
  const t = table(); let reads = 0;
  const rows = t.rows;
  Object.defineProperty(t, "rows", { get() { reads++; return rows; } });
  const tables = [t];
  const first = spectral.buildWorkbenchSpectralDatasets(properties, tables);
  const preparedReads = reads;
  assert.equal(first.length, 1);
  assert.equal(spectral.countWorkbenchSpectralDatasets(properties, tables), 1);
  assert.equal(spectral.buildWorkbenchSpectralDatasets(properties, tables), first);
  assert.equal(reads, preparedReads, "Navigation must not read and transform every transition again");
  assert.notEqual(spectral.buildWorkbenchSpectralDatasets({ ...properties }, tables), first);
  assert.notEqual(spectral.buildWorkbenchSpectralDatasets(properties, [...tables]), first);
  const revised = spectral.buildWorkbenchSpectralDatasets(properties, [{ ...table(), rows: [{ state: 1, energy_eV: 4, oscillator_strength: 0.3 }] }]);
  assert.equal(revised[0].sticks[0].x, 4);
});
test("TDDFT, CASSCF, STEOM and signed CD use the same dataset adapter", () => {
  const datasets = spectral.buildWorkbenchSpectralDatasets(null, [table(), table("casscf"), table("steom"), table("ecd", "rotatory_strength")]);
  assert.equal(datasets.length, 4);
  assert.ok(datasets.every(d => d.source.adapter === "electronic-table" && d.schema === "orca-workbench/spectral-dataset.v1"));
  assert.deepEqual(datasets.map(d => d.source.propertyKey), ["tddft", "casscf", "steom", "ecd"]);
  assert.equal(datasets[3].kind, "electronic-cd");
});
test("new module appears in navigation and renders inside the common interface shell", () => {
  const { WorkbenchSidePanel, WorkspaceContent } = loadModule(source("modules/WorkbenchShell"));
  const p = discoverWorkbenchPlugins({ "lab.plugin.tsx": bundle("lab", [plugin()]) }, [])[0];
  const job = { id: "fixture", name: "synthetic.out", status: "parsed" };
  const html = renderToStaticMarkup(React.createElement(WorkbenchSidePanel, { files: [], jobs: [job], selectedJob: job,
    pathText: "", domains: [{ ...p, available: true, count: 1 }], activeView: p.id, collapsed: false }));
  assert.match(html, /Extensions/); assert.match(html, /Extension probe/);
  const workspace = renderToStaticMarkup(React.createElement(WorkspaceContent, { activeView: p.id, job, properties: null,
    visibleKeys: [], focusedProperty: "", tables: [], plugins: [p], exportOptions: {} }));
  assert.match(workspace, /data-workbench-interface="orca-workbench\/interface.v1"/);
  assert.match(workspace, /data-module-id="extension_probe"/);
  assert.match(workspace, /Discovered renderer/);
});
test("collapsed migration audit does not mount a second spectral instrument", () => {
  const { SpectraWorkspace } = loadModule(source("modules/SpectraWorkspace"));
  const html = renderToStaticMarkup(React.createElement(SpectraWorkspace, { tables: [table()], properties: null, visibleKeys: ["tddft"] }));
  assert.match(html, /spectra-master-svg/);
  assert.match(html, /Legacy electronic plot audit/);
  assert.doesNotMatch(html, /class="spectrum-workbench"/);
});

test("appearance, annotation and selection changes reuse convolution; numerical changes invalidate it", () => {
  // A deterministic hook host drives the real component's public event handlers.
  // No DOM is needed to count calls into the actual shared numerical kernels.
  let cursor = 0; const states = new Map(), memos = new Map();
  const hooks = { ...React,
    useState(initial) { const id = cursor++; if (!states.has(id)) states.set(id, typeof initial === "function" ? initial() : initial);
      return [states.get(id), value => states.set(id, typeof value === "function" ? value(states.get(id)) : value)]; },
    useMemo(build, deps) { const id = cursor++; const prior = memos.get(id);
      if (prior && deps.length === prior.deps.length && deps.every((value, i) => Object.is(value, prior.deps[i]))) return prior.value;
      const value = build(); memos.set(id, { deps, value }); return value; },
    useEffect() { cursor++; }
  };
  const kernels = loadModule(source("modules/spectralKernels"));
  const originals = { buildSpectralEnvelopeCurve: kernels.buildSpectralEnvelopeCurve, estimateSpectralPeaks: kernels.estimateSpectralPeaks };
  const calls = { envelopes: 0, peaks: 0 };
  kernels.buildSpectralEnvelopeCurve = (...args) => { calls.envelopes++; return originals.buildSpectralEnvelopeCurve(...args); };
  kernels.estimateSpectralPeaks = (...args) => { calls.peaks++; return originals.estimateSpectralPeaks(...args); };
  try {
    const filename = source("modules/SpectraMasterWorkbench.tsx"), module = { exports: {} };
    const compiled = ts.transpileModule(fs.readFileSync(filename, "utf8"), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX } }).outputText;
    vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename })(
      name => name === "react" ? hooks : name.startsWith(".") ? loadModule(path.resolve(path.dirname(filename), name)) : require(name), module, module.exports);
    const datasets = spectral.buildWorkbenchSpectralDatasets(null, [table()]);
    const props = { datasets, summary: spectral.summarizeSpectralDatasets(datasets) };
    function render() { cursor = 0; return module.exports.SpectraMasterWorkbench(props); }
    function find(node, predicate) {
      if (!node || typeof node !== "object") return null;
      if (Array.isArray(node)) { for (const child of node) { const found = find(child, predicate); if (found) return found; } return null; }
      return predicate(node) ? node : find(node.props?.children, predicate);
    }
    let tree = render(); const initial = { ...calls };
    const change = (label, value) => { const input = find(tree, node => node.props?.["aria-label"] === label); assert.ok(input, label); input.props.onChange({ target: { value } }); tree = render(); };
    change("Spectral series color", "#ff0000");
    change("Spectral annotation text", "Band A");
    const plot = find(tree, node => node.type?.name === "SpectraMasterPlot");
    plot.props.onSelectPeak(0); tree = render();
    assert.deepEqual(calls, initial);
    change("Master spectra FWHM", "0.3");
    assert.ok(calls.envelopes > initial.envelopes && calls.peaks > initial.peaks);
    const broadened = { ...calls };
    change("Master spectra peak cutoff", "15");
    assert.equal(calls.envelopes, broadened.envelopes);
    assert.ok(calls.peaks > broadened.peaks);
    change("Spectral stick scale", "2");
    assert.ok(calls.envelopes > broadened.envelopes);
  } finally { Object.assign(kernels, originals); }
});

test("the real host glob discovers a newly added source plugin without central registration", async () => {
  const directory = source("workbenchModules/plugins");
  const filename = path.join(directory, "contract_probe.plugin.tsx");
  const { createServer } = await import("vite");
  let server, created = false;
  try {
    fs.writeFileSync(filename, "export const WORKBENCH_PLUGIN = { id: 'contract-probe', modules: [], interfaceContract: 'orca-workbench/interface.v1' };\n", { flag: "wx" });
    created = true;
    server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true, hmr: false } });
    const host = await server.transformRequest("/src/App.tsx");
    assert.match(host.code, /plugins\/contract_probe\.plugin\.tsx/);
    const extension = await server.transformRequest("/src/workbenchModules/plugins/contract_probe.plugin.tsx");
    assert.match(extension.code, /WORKBENCH_PLUGIN/);
  } finally {
    if (server) await server.close();
    if (created) fs.unlinkSync(filename); // Only the temporary fixture created with exclusive ownership above.
  }
});
