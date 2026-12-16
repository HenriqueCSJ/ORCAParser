// Evaluate generated standalone JavaScript in memory with fabricated geometry.
// No scientific data, published artifact, browser download, or network is used.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const ts = require('typescript');
const cache = new Map();
const modules = path.resolve(__dirname, '../src/modules');

function compile(source, filename) {
  return ts.transpileModule(source, {
    fileName: filename,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
}

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const localRequire = name => {
    if (!name.startsWith('.')) return require(name);
    const dependency = path.resolve(path.dirname(absolute), name);
    return name.endsWith('.json') ? require(dependency)
      : loadModule(fs.existsSync(`${dependency}.ts`) ? `${dependency}.ts` : `${dependency}.tsx`);
  };
  vm.runInThisContext(`(function(require,module,exports){${compile(fs.readFileSync(absolute, 'utf8'), absolute)}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const { createMoleculeFitFrame, projectMoleculeAtoms } = loadModule(path.join(modules, 'moleculeSceneProjection.ts'));
const { moleculeAtomRadius } = loadModule(path.join(modules, 'moleculeViewerModel.ts'));
const { DEFAULT_MOLECULE_ROTATION } = loadModule(path.join(modules, '../workbenchDomain.ts'));
const atom = (row, x, y, z) => ({ row, symbol: 'C', label: `fixture-${row}`, x, y, z, xAng: x, yAng: y, zAng: z });
const reference = [atom(1, -8, -2, 1), atom(2, 3, 6, -4), atom(3, 2, 1, 2), atom(4, 1, -1, 1), atom(5, 12, -3, 8)];
const visible = reference.slice(1);
const zero = { x: 0, y: 0, z: 0 };
const width = 1040, height = 660;
const inset = { left: 184, right: 26, top: 38, bottom: 74 };
const close = (actual, expected, label) => assert.ok(Math.abs(actual - expected) < 1e-9 * Math.max(1, Math.abs(expected)), `${label}: ${actual} != ${expected}`);

function scene(atoms = reference, rotation = zero, projection = 'free') {
  return {
    atoms: atoms.map(point => ({ row: point.row, symbol: point.symbol, x: point.xAng, y: point.yAng, z: point.zAng,
      display_radius_px: moleculeAtomRadius(point.symbol, 'ball-stick', 'auto') })),
    width, height, fit_inset: inset, rotation_rad: { ...rotation }, projection,
    representation: 'ball-stick', depth_cue_strength: 1, zoom: 1, pan: { x: 0, y: 0 }
  };
}

function generatedCamera(manifest) {
  let download;
  class StubSVGElement {}
  const sourceSvg = new StubSVGElement();
  const module = { exports: {} };
  const exporterPath = path.join(modules, 'MoleculeStandaloneExport.ts');
  const exporter = vm.createContext({
    module, exports: module.exports, SVGElement: StubSVGElement,
    document: { getElementById: () => sourceSvg },
    require: name => {
      if (name === './workbenchShared') return { downloadFile: (filename, mime, html) => { download = { filename, mime, html }; } };
      if (name === './workbenchSvgExport') return { serializeSvgElementForExport: () => '<svg xmlns="http://www.w3.org/2000/svg"></svg>' };
      throw new Error(`Unexpected exporter dependency: ${name}`);
    }
  });
  vm.runInContext(compile(fs.readFileSync(exporterPath, 'utf8'), exporterPath), exporter, { filename: exporterPath });
  module.exports.downloadStandaloneSvgViewer('fixture', 'fixture.html', 'Camera fixture', manifest, 'Software fixture only');
  assert.ok(download?.html, 'public export creates the in-memory standalone document');
  assert.equal(download.mime, 'text/html;charset=utf-8');
  const script = download.html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
  assert.ok(script, 'generated document contains the standalone runtime');
  new vm.Script(script, { filename: 'generated-standalone.js' });
  const encodedManifest = download.html.match(/<pre id="manifestJson">([\s\S]*?)<\/pre>/)?.[1];
  assert.ok(encodedManifest, 'generated document contains its serialized manifest');
  const decodedManifest = encodedManifest.replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
  const cameraSectionEnd = script.indexOf('    const svgElement =');
  assert.ok(cameraSectionEnd > script.indexOf('    const projectedSceneAtoms ='), 'numeric camera section ends before SVG rendering');
  const resetStart = script.indexOf('    document.getElementById("reset3d").addEventListener');
  const resetEnd = script.indexOf('    const stopSceneSpin', resetStart);
  assert.ok(resetStart > cameraSectionEnd && resetEnd > resetStart, 'generated runtime contains the Reset 3D handler');
  const events = new Map();
  const numeric = vm.createContext({ events, cancelAnimationFrame: () => {}, document: {
    getElementById: id => id === 'manifestJson' ? { textContent: decodedManifest } : {
      style: { setProperty: () => {} }, addEventListener: (event, handler) => events.set(`${id}:${event}`, handler)
    },
    querySelectorAll: () => [], createElementNS: () => ({})
  } });
  const drawStub = '\nlet renderedPoints; const renderStandaloneScene = () => { renderedPoints = projectedSceneAtoms(); };\n';
  const exposed = '\nglobalThis.camera = { sceneState, state, projectedSceneAtoms, projectRawPoint, fitView, reset3d: () => events.get("reset3d:click")(), get renderedPoints() { return renderedPoints; } };';
  vm.runInContext(script.slice(0, cameraSectionEnd) + drawStub + script.slice(resetStart, resetEnd) + exposed, numeric,
    { filename: 'generated-standalone-camera.js' });
  return numeric.camera;
}

function comparePoints(actual, expected, label) {
  assert.equal(actual.length, expected.length, `${label} atom count`);
  actual.forEach((point, index) => {
    assert.equal(point.atom.row, expected[index].atom.row, `${label} atom identity`);
    for (const key of ['x', 'y', 'depth', 'radius']) close(point[key], expected[index][key], `${label} ${key} of atom ${point.atom.row}`);
  });
}

test('generated standalone honors zero Euler angles and the retained center of hidden atoms', () => {
  const frame = createMoleculeFitFrame(reference, 'free', width, height, zero, inset);
  const camera = generatedCamera({ camera: { live_fit: false, fit_frame: frame }, standalone_scene: scene(visible) });
  assert.equal(camera.sceneState.rotation.x, 0);
  assert.equal(camera.sceneState.rotation.y, 0);
  assert.equal(camera.sceneState.rotation.z, 0);
  const expected = projectMoleculeAtoms(visible, 'free', width, height, zero, 'ball-stick', 1, inset, 'auto', reference, false, frame);
  comparePoints(camera.projectedSceneAtoms(), expected, 'retained exported frame');
  assert.notEqual(frame.referenceCenter.x, visible.reduce((sum, point) => sum + point.xAng, 0) / visible.length,
    'fixture distinguishes the original molecular pivot from the visible-subset center');
});

test('generated standalone retains scale and pivot while rotating after export', () => {
  const fittedRotation = { x: .4, y: -.7, z: 0 };
  const frame = createMoleculeFitFrame(reference, 'free', width, height, fittedRotation, inset);
  const camera = generatedCamera({ camera: { live_fit: false, fit_frame: frame }, standalone_scene: scene(reference, fittedRotation) });
  for (const rotation of [fittedRotation, zero, { x: -.9, y: 1.2, z: .6 }, { x: 2.2, y: -.2, z: -.7 }]) {
    camera.sceneState.rotation = { ...rotation };
    const actual = camera.projectedSceneAtoms();
    const expected = projectMoleculeAtoms(reference, 'free', width, height, rotation, 'ball-stick', 1, inset, 'auto', reference, false, frame);
    comparePoints(actual, expected, 'rotated retained frame');
    close(actual.reduce((sum, point) => sum + point.x, 0) / actual.length, frame.screenOffset.x, 'stable molecular pivot x');
    close(actual.reduce((sum, point) => sum + point.y, 0) / actual.length, frame.screenOffset.y, 'stable molecular pivot y');
    assert.equal(camera.sceneState.fitFrame.scale, frame.scale);
  }
});

test('legacy and explicit live-fit manifests preserve automatic fitting', () => {
  const initial = { x: .4, y: -.7, z: 0 };
  const frame = createMoleculeFitFrame(reference, 'free', width, height, initial, inset);
  for (const metadata of [undefined, {}, { live_fit: true, fit_frame: frame }]) {
    const camera = generatedCamera({ ...(metadata ? { camera: metadata } : {}), standalone_scene: scene(reference, initial) });
    for (const rotation of [initial, zero, { x: .8, y: 1.4, z: -.3 }]) {
      camera.sceneState.rotation = { ...rotation };
      const expected = projectMoleculeAtoms(reference, 'free', width, height, rotation, 'ball-stick', 1, inset);
      comparePoints(camera.projectedSceneAtoms(), expected, 'legacy automatic fit');
    }
    assert.ok(!camera.sceneState.fitFrame, 'legacy and explicit live-fit cameras do not retain a frame');
  }
});

test('stable manifests without a frame initialize one fit and retain it on subsequent rotation', () => {
  const camera = generatedCamera({ camera: { live_fit: false }, standalone_scene: scene() });
  comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(reference, 'free', width, height, zero,
    'ball-stick', 1, inset), 'initial automatic fit for missing frame');
  const frame = camera.sceneState.fitFrame;
  assert.ok(frame, 'explicit stable mode captures its missing initial frame');
  const rotation = { x: .8, y: -.4, z: .2 };
  camera.sceneState.rotation = rotation;
  comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(reference, 'free', width, height, rotation,
    'ball-stick', 1, inset, 'auto', reference, false, frame), 'initialized stable frame');
  assert.equal(camera.sceneState.fitFrame, frame);
});

test('standalone Fit recaptures the current orientation and retains the new frame through rotation', () => {
  const originalFrame = createMoleculeFitFrame(reference, 'free', width, height, zero, inset);
  const camera = generatedCamera({ camera: { live_fit: false, fit_frame: originalFrame }, standalone_scene: scene(visible) });
  const fittedRotation = { x: .8, y: 1.4, z: -.3 };
  camera.sceneState.rotation = fittedRotation;
  camera.state.zoom = 1.8;
  camera.state.x = 65;
  camera.state.y = -37;
  camera.fitView();
  const newFrame = createMoleculeFitFrame(visible, 'free', width, height, fittedRotation, inset);
  assert.notEqual(camera.sceneState.fitFrame.scale, originalFrame.scale, 'explicit Fit updates the old camera scale');
  assert.equal(camera.state.zoom, 1);
  assert.equal(camera.state.x, 0);
  assert.equal(camera.state.y, 0);
  comparePoints(camera.renderedPoints, projectMoleculeAtoms(visible, 'free', width, height, fittedRotation,
    'ball-stick', 1, inset, 'auto', visible, false, newFrame), 'Fit redraws the newly fitted orientation');
  const retained = camera.sceneState.fitFrame;
  const afterRotation = { x: -.6, y: -.9, z: .5 };
  camera.sceneState.rotation = afterRotation;
  comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(visible, 'free', width, height, afterRotation,
    'ball-stick', 1, inset, 'auto', visible, false, newFrame), 'rotation after Fit');
  assert.equal(camera.sceneState.fitFrame, retained, 'later rotation does not refit again');
});

test('standalone Reset 3D restores the exported rotation and frame after an explicit refit', () => {
  const originalRotation = { x: 0, y: .9, z: 0 };
  const frame = createMoleculeFitFrame(reference, 'free', width, height, originalRotation, inset);
  const camera = generatedCamera({ camera: { live_fit: false, fit_frame: frame }, standalone_scene: scene(visible, originalRotation) });
  camera.sceneState.rotation = { x: -.6, y: .4, z: 1.7 };
  camera.fitView();
  assert.notEqual(camera.sceneState.fitFrame.scale, frame.scale);
  camera.reset3d();
  for (const key of ['x', 'y', 'z']) assert.equal(camera.sceneState.rotation[key], originalRotation[key]);
  assert.equal(camera.sceneState.fitFrame.scale, frame.scale);
  comparePoints(camera.renderedPoints, projectMoleculeAtoms(visible, 'free', width, height, originalRotation,
    'ball-stick', 1, inset, 'auto', reference, false, frame), 'Reset 3D restores the exported view');
});

test('standalone Fit leaves legacy and live-fit manifests in automatic-fitting mode', () => {
  for (const cameraMetadata of [undefined, { live_fit: true }]) {
    const camera = generatedCamera({ ...(cameraMetadata ? { camera: cameraMetadata } : {}), standalone_scene: scene() });
    camera.sceneState.rotation = { x: .8, y: 1.4, z: -.3 };
    camera.fitView();
    assert.ok(!camera.sceneState.fitFrame);
    const nextRotation = { x: -.6, y: .4, z: 1.7 };
    camera.sceneState.rotation = nextRotation;
    comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(reference, 'free', width, height, nextRotation,
      'ball-stick', 1, inset), 'automatic fit continues after Fit');
  }
});

test('retained export camera preserves axis projections and partially zero rotations', () => {
  for (const projection of ['xy', 'xz', 'yz', 'iso', 'free']) {
    const rotation = projection === 'iso' ? DEFAULT_MOLECULE_ROTATION : { x: 0, y: .9, z: 0 };
    const frame = createMoleculeFitFrame(reference, projection, width, height, rotation, inset);
    const camera = generatedCamera({ camera: { live_fit: false, fit_frame: frame }, standalone_scene: scene(reference, rotation, projection) });
    assert.equal(camera.sceneState.rotation.x, rotation.x);
    assert.equal(camera.sceneState.rotation.y, rotation.y);
    assert.equal(camera.sceneState.rotation.z, rotation.z);
    comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(reference, projection, width, height, rotation,
      'ball-stick', 1, inset, 'auto', reference, false, frame), `${projection} projection`);
  }
});

test('generated standalone retains scene zoom and pan alongside a fixed fit frame', () => {
  const frame = createMoleculeFitFrame(reference, 'free', width, height, zero, inset);
  const standalone = scene();
  standalone.zoom = 1.65;
  standalone.pan = { x: -67, y: 42 };
  const camera = generatedCamera({ camera: { projection: 'free', zoom: 1.65, pan: standalone.pan,
    live_fit: false, fit_frame: frame }, standalone_scene: standalone });
  assert.equal(camera.state.zoom, 1.65);
  assert.equal(camera.state.x, -67);
  assert.equal(camera.state.y, 42);
  comparePoints(camera.projectedSceneAtoms(), projectMoleculeAtoms(reference, 'free', width, height, zero,
    'ball-stick', 1, inset, 'auto', reference, false, frame), 'camera transform remains separate from molecule fit');
});
