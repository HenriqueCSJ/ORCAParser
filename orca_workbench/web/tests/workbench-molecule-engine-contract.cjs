// Architecture regressions for the Workbench runtime, not scientific results.
// Scalar plots may own field/plane coordinates; molecular projection, glyphs,
// and 3D interaction must stay behind the common viewer/layer APIs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");
const vm = require("node:vm");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

const sourceRoot = path.resolve(__dirname, "../src");
const engineFiles = new Set([
  "MoleculeViewer.tsx", "MoleculeViewerScene.tsx", "MoleculeCanvasLayer.tsx",
  "MoleculeVolumeLayer.tsx", "MoleculeProjectedGeometryLayer.tsx",
  "MoleculeStructureLayers.tsx", "moleculeRenderPrimitives.tsx",
  "MoleculeAnnotations.tsx", "MoleculeDipoleVector.tsx", "MoleculeViewerPanels.tsx"
]);
const engineOperations = new Set([
  "projectMoleculeAtoms", "createMoleculeFitFrame", "projectMoleculePoint",
  "createMoleculePointProjector", "useMoleculeCamera", "MoleculeAtomSurface",
  "renderMoleculeBondSegments", "MoleculeCanvasLayer", "MoleculeVolumeLayer",
  "MoleculeViewerScene", "SharedMoleculePropertyScene", "SharedMoleculeBondOrderScene"
]);

function walk(node, visit) {
  visit(node);
  ts.forEachChild(node, child => walk(child, visit));
}

function parse(text, filename = "Fixture.tsx") {
  return ts.createSourceFile(filename, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
}

function importedNames(source) {
  const names = new Map();
  for (const statement of source.statements) {
    if (!ts.isImportDeclaration(statement)) continue;
    const bindings = statement.importClause?.namedBindings;
    if (bindings && ts.isNamedImports(bindings)) {
      for (const item of bindings.elements) names.set(item.name.text, item.propertyName?.text ?? item.name.text);
    }
  }
  return names;
}

function operationName(expression, names) {
  if (ts.isIdentifier(expression)) return names.get(expression.text) ?? expression.text;
  if (ts.isPropertyAccessExpression(expression)) return expression.name.text;
  return null;
}

function usedOperations(source) {
  const names = importedNames(source), uses = [];
  walk(source, node => {
    const expression = ts.isCallExpression(node) ? node.expression
      : ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node) ? node.tagName : null;
    if (!expression) return;
    const name = operationName(expression, names);
    if (engineOperations.has(name)) uses.push({ name, line: source.getLineAndCharacterOfPosition(node.getStart()).line + 1 });
  });
  return uses;
}

function elementName(node) {
  if (ts.isJsxElement(node)) return node.openingElement.tagName.getText();
  if (ts.isJsxSelfClosingElement(node)) return node.tagName.getText();
  return null;
}

function ownsMolecularGlyph(node) {
  const opening = ts.isJsxElement(node) ? node.openingElement : ts.isJsxSelfClosingElement(node) ? node : null;
  if (!opening || !/^[a-z]/.test(opening.tagName.getText())) return false;
  const attrs = opening.attributes.properties.filter(ts.isJsxAttribute);
  const molecular = attrs.some(attribute => ["data-atom-row", "data-orca-index"].includes(attribute.name.getText()))
    || attrs.some(attribute => attribute.name.getText() === "className"
      && /(?:molecule-(?:atom|bond)|population-field-atom|volume-section-atom|optimization-overlay-state)/.test(attribute.initializer?.getText() ?? ""));
  if (!molecular) return false;
  let glyph = false;
  walk(node, child => { if (["circle", "ellipse", "line", "path", "polygon"].includes(elementName(child))) glyph = true; });
  return glyph;
}

function violations(source, filename) {
  if (engineFiles.has(path.basename(filename))) return [];
  const issues = usedOperations(source).map(use => `${filename}:${use.line} bypasses the shared engine with ${use.name}`);
  walk(source, node => {
    if (ownsMolecularGlyph(node)) issues.push(`${filename}:${source.getLineAndCharacterOfPosition(node.getStart()).line + 1} owns molecular SVG glyphs outside the engine`);
  });
  return issues;
}

function sourceFiles(directory) {
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const full = path.join(directory, entry.name);
    return entry.isDirectory() ? sourceFiles(full) : entry.name.endsWith(".tsx") ? [full] : [];
  });
}

const sources = sourceFiles(sourceRoot).map(filename => ({
  filename: path.relative(sourceRoot, filename).replaceAll("\\", "/"),
  source: parse(fs.readFileSync(filename, "utf8"), filename)
}));
const moduleSource = name => {
  const item = sources.find(item => path.basename(item.filename) === name);
  assert.ok(item, `Missing module ${name}`);
  return item.source;
};
function componentUses(source, component) {
  const names = importedNames(source), uses = [];
  walk(source, node => {
    if (!(ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node))) return;
    if (operationName(node.tagName, names) === component) uses.push(node);
  });
  return uses;
}

test("all Workbench molecular projection, glyphs and 3D camera calls stay in the engine", () => {
  const issues = sources.flatMap(({ source, filename }) => violations(source, filename));
  assert.deepEqual(issues, [], issues.join("\n"));
});

test("the interactive camera has one owner and optimization uses that viewer", () => {
  const cameraOwners = sources.flatMap(({ source, filename }) => usedOperations(source)
    .filter(use => use.name === "useMoleculeCamera").map(() => path.basename(filename)));
  assert.deepEqual(cameraOwners, ["MoleculeViewer.tsx"], "All 3D scenes must inherit the same interaction lifecycle");
  assert.ok(componentUses(moduleSource("OptimizationWorkspace.tsx"), "MoleculeViewer").length > 0,
    "The comparison scene must use the shared viewer, not a private camera");
});

test("scientific maps delegate their molecular context to the shared projected layer", () => {
  for (const module of ["PopulationWorkspace.tsx", "VolumeSlicePlot.tsx"]) {
    assert.ok(componentUses(moduleSource(module), "MoleculeProjectedGeometryLayer").length > 0,
      `${module} must delegate atoms and bonds while retaining scientific field/plane coordinates`);
  }
  assert.equal(fs.existsSync(path.join(sourceRoot, "modules/SharedMoleculeScenes.tsx")), false,
    "Retire the disconnected property/bond renderers instead of leaving a second engine to re-use");
});

test("the guard catches aliases and private glyphs without classifying scalar plots as viewers", () => {
  const bad = parse(`
    import { projectMoleculeAtoms as project, MoleculeAtomSurface as Atom } from './engine';
    import * as engine from './engine';
    const points = project(atoms); engine.renderMoleculeBondSegments(bond);
    const scene = <><Atom point={point}/><g data-atom-row={1}><circle cx={point.x} cy={point.y}/></g></>;
  `);
  assert.equal(violations(bad, "modules/PrivateWorkspace.tsx").length, 4);
  const good = parse(`
    import { projectMoleculeAtoms } from './engine'; // An unused import is not a second renderer.
    const scalar = <svg><path d={contourPath}/><line x1={0} y1={0}/></svg>;
    const molecule = <MoleculeProjectedGeometryLayer projected={planeCoordinates} bonds={bonds}/>;
  `);
  assert.deepEqual(violations(good, "modules/ScalarWorkspace.tsx"), []);
});

const moduleCache = new Map();
function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (moduleCache.has(absolute)) return moduleCache.get(absolute).exports;
  const module = { exports: {} };
  moduleCache.set(absolute, module);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    fileName: absolute,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020,
      esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  const localRequire = name => {
    if (!name.startsWith(".")) return require(name);
    const dependency = path.resolve(path.dirname(absolute), name);
    return name.endsWith(".json") ? require(dependency)
      : loadModule(fs.existsSync(`${dependency}.ts`) ? `${dependency}.ts` : `${dependency}.tsx`);
  };
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const { MoleculeProjectedGeometryLayer } = loadModule(path.join(sourceRoot, "modules/MoleculeProjectedGeometryLayer.tsx"));
const fixtureAtom = (row, symbol = "C") => ({ row, symbol, label: `${symbol}${row}`, x: row, y: 0, z: 0, xAng: row, yAng: 0, zAng: 0 });
const fixturePoint = (row, symbol, x, y, depth) => ({ atom: fixtureAtom(row, symbol), x, y, depth, radius: 4 });
const fixtureBond = (from, to, source = "parser") => ({ from: from.atom, to: to.atom, source, distanceAng: 1, bondOrder: 1 });
const renderLayer = props => renderToStaticMarkup(React.createElement("svg", null,
  React.createElement(MoleculeProjectedGeometryLayer, { width: 400, height: 300, ...props })));

test("shared plotted geometry preserves supplied plane coordinates, endpoint filtering and atom identity", () => {
  const one = fixturePoint(1, "N", 101, 31, -10), two = fixturePoint(2, "O", 202, 42, 0),
    three = fixturePoint(3, "C", 303, 53, 10), missing = fixturePoint(4, "C", 999, 999, 0);
  const projected = [three, one, two];
  const bonds = [fixtureBond(two, three), fixtureBond(one, two, "inferred"), fixtureBond(three, missing)];
  const before = structuredClone({ projected, bonds });
  const output = renderLayer({ projected, bonds, opacity: 0.4,
    bondAppearance: { glyph: "line", stroke: "#234567", inferredDashArray: "3 2", underlay: { stroke: "#ffffff", strokeWidth: 4 } },
    atomAppearance: point => ({ glyph: "circle", fill: "#123456", strokeWidth: 1.5,
      dataAttributes: { "data-fixture-row": point.atom.row }, title: `${point.atom.label} <retained>`,
      label: { text: point.atom.label, mode: "offset", dx: 7, dy: -6 } })
  });
  assert.deepEqual([...output.matchAll(/data-fixture-row="(\d+)"/g)].map(match => Number(match[1])), [1, 2, 3],
    "Depth ordering must retain the source atom IDs");
  for (const point of projected) {
    assert.ok(output.includes(`<circle cx="${point.x}" cy="${point.y}" r="4"`), "Plane coordinates cannot be refitted or recentered");
    assert.ok(output.includes(`<text x="${point.x + 7}" y="${point.y - 6}"`), "Labels follow caller coordinates");
  }
  assert.equal((output.match(/<line /g) ?? []).length, 4, "Only the two complete bonds and their underlays render");
  assert.equal((output.match(/stroke-dasharray="3 2"/g) ?? []).length, 1, "Only inferred bonds receive inferred styling");
  assert.ok(!output.includes('="999"'), "A slab-filtered endpoint must not reappear as a bond");
  assert.ok(output.includes('opacity="0.4"'));
  assert.ok(output.includes("N1 &lt;retained&gt;"), "Titles are plain text, not injected SVG");
  assert.deepEqual({ projected, bonds }, before, "Drawing must not mutate the scientific coordinates or topology");
});

test("the same projected layer supports skeletal and shaded atom depictions", () => {
  const projected = [fixturePoint(1, "C", 40, 80, 0), fixturePoint(2, "O", 80, 80, 0),
    fixturePoint(3, "H", 120, 80, 0), fixturePoint(4, "H", 160, 80, 0)];
  const skeletal = renderLayer({ projected, bonds: [], atomAppearance: point => ({
    glyph: "skeletal", selected: point.atom.row === 3, dataAttributes: { "data-fixture-row": point.atom.row }
  }) });
  assert.equal((skeletal.match(/population-skeletal-atom-hit/g) ?? []).length, 4, "Skeletal atoms retain hit targets");
  assert.equal((skeletal.match(/population-skeletal-atom-selected/g) ?? []).length, 1);
  assert.ok(!skeletal.includes('element-c"'), "Implicit skeletal carbon must remain implicit");
  assert.equal((skeletal.match(/element-o"/g) ?? []).length, 1, "Heteroatoms remain explicit");
  assert.equal((skeletal.match(/element-h"/g) ?? []).length, 1, "Only the selected or emphasized explicit hydrogen is labeled");
  const shaded = renderLayer({ projected, bonds: [], atomAppearance: () => ({ glyph: "surface", fill: "#abcdef", stroke: "#012345" }) });
  assert.equal((shaded.match(/molecule-atom-core/g) ?? []).length, projected.length, "Shaded maps use the common atom surface primitives");
  assert.ok(shaded.includes('fill="#abcdef"'));
});
