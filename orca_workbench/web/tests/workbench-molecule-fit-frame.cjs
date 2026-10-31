// Fabricated geometry fixtures validate camera behavior, not scientific results.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const ts = require('typescript');
const cache = new Map();

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, 'utf8'), {
    fileName: absolute,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  const localRequire = name => {
    if (!name.startsWith('.')) return require(name);
    const dependency = path.resolve(path.dirname(absolute), name);
    return name.endsWith('.json') ? require(dependency)
      : loadModule(fs.existsSync(`${dependency}.ts`) ? `${dependency}.ts` : `${dependency}.tsx`);
  };
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const { createMoleculeFitFrame, projectMoleculeAtoms, moleculeFitViewport } = loadModule(path.resolve(__dirname, '../src/modules/moleculeSceneProjection.ts'));
const { createMoleculePointProjector, projectMoleculePoint } = loadModule(path.resolve(__dirname, '../src/modules/moleculeViewerMath.ts'));
const { DEFAULT_MOLECULE_ROTATION } = loadModule(path.resolve(__dirname, '../src/workbenchDomain.ts'));
const { moleculeAtomRadius } = loadModule(path.resolve(__dirname, '../src/modules/moleculeViewerModel.ts'));
const atom = (row, x, y = 0, z = 0) => ({ row, symbol: 'C', label: `fixture-${row}`, x, y, z, xAng: x, yAng: y, zAng: z });
const close = (actual, expected, label) => assert.ok(Math.abs(actual - expected) < 1e-9 * Math.max(1, Math.abs(expected)), `${label}: ${actual} != ${expected}`);
const zero = { x: 0, y: 0, z: 0 };
const inset = { left: 184, right: 26, top: 38, bottom: 74 };
const asymmetric = [atom(1, -8, -2, 1), atom(2, 3, 6, -4), atom(3, 2, 1, 2), atom(4, 1, -1, 1), atom(5, 12, -3, 8)];
const project = (atoms, rotation, frame, molecularSizing = false, reference = atoms) => projectMoleculeAtoms(
  atoms, 'free', 1040, 660, rotation, 'ball-stick', 1, inset, 'auto', reference, molecularSizing, frame
);

// Independently apply the documented rotations to each point: Y, then X, then Z.
function sequentialRotation(x, y, z, rotation) {
  const yawX = Math.cos(rotation.y) * x + Math.sin(rotation.y) * z;
  const yawZ = -Math.sin(rotation.y) * x + Math.cos(rotation.y) * z;
  const pitchY = Math.cos(rotation.x) * y - Math.sin(rotation.x) * yawZ;
  const pitchZ = Math.sin(rotation.x) * y + Math.cos(rotation.x) * yawZ;
  return { x: Math.cos(rotation.z) * yawX - Math.sin(rotation.z) * pitchY,
    y: Math.sin(rotation.z) * yawX + Math.cos(rotation.z) * pitchY, depth: pitchZ };
}

test('precomputed projections retain independent coordinate and rotation conventions', () => {
  const points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-12.7, 2.9, 5.1], [1e12, -3e12, 2e12]];
  const rotations = [zero, { x: Math.PI / 2, y: 0, z: 0 }, { x: 0, y: Math.PI / 2, z: 0 },
    { x: 0, y: 0, z: Math.PI / 2 }, { x: -.7, y: 1.1, z: 2.8 }, DEFAULT_MOLECULE_ROTATION];
  for (const projection of ['xy', 'xz', 'yz', 'iso', 'free']) {
    for (const rotation of rotations) {
      const projector = createMoleculePointProjector(projection, rotation);
      for (const [x, y, z] of points) {
        const expected = projection === 'xy' ? { x, y, depth: z }
          : projection === 'xz' ? { x, y: z, depth: y }
          : projection === 'yz' ? { x: y, y: z, depth: x }
          : sequentialRotation(x, y, z, projection === 'free' ? rotation : DEFAULT_MOLECULE_ROTATION);
        const actual = projector(x, y, z);
        for (const key of ['x', 'y', 'depth']) close(actual[key], expected[key], `${projection} ${key}`);
        assert.deepEqual(projectMoleculePoint(x, y, z, projection, rotation), actual, 'single-point API remains compatible');
      }
    }
  }
  const rotation = { x: .1, y: .2, z: .3 };
  const snapshot = createMoleculePointProjector('free', rotation);
  const before = snapshot(2, 3, 4);
  rotation.x += 1;
  assert.deepEqual(snapshot(2, 3, 4), before, 'projector snapshots rotation instead of retaining a mutable camera');
});

test('batched projection computes trigonometry once regardless of atom or reference count', () => {
  const points = Array.from({ length: 1000 }, (_, index) => atom(index + 1, index % 19, index % 23, index % 29));
  const reference = points.map(point => ({ ...point }));
  const originalSin = Math.sin, originalCos = Math.cos;
  let calls = 0;
  Math.sin = value => { calls++; return originalSin(value); };
  Math.cos = value => { calls++; return originalCos(value); };
  try {
    const projector = createMoleculePointProjector('free', zero);
    for (const point of points) projector(point.xAng, point.yAng, point.zAng);
    assert.equal(calls, 6, 'free batch evaluates only one rotation matrix');
    calls = 0;
    const frame = createMoleculeFitFrame(reference, 'free', 1040, 660, zero, inset);
    assert.equal(calls, 6, 'frame fitting evaluates only one rotation matrix');
    calls = 0;
    project(points, zero, frame, false, reference);
    assert.equal(calls, 6, 'retained camera projection evaluates only one rotation matrix');
    calls = 0;
    project(points, zero, null, false, reference);
    assert.equal(calls, 6, 'live fit shares one matrix for atom and reference projections');
    calls = 0;
    projectMoleculeAtoms(points, 'xy', 1040, 660);
    assert.equal(calls, 0, 'axis views require no trigonometry');
  } finally {
    Math.sin = originalSin;
    Math.cos = originalCos;
  }
});

test('one-time fit matches existing orientation, inset framing, depth cues and density proportions', () => {
  for (const projection of ['xy', 'xz', 'yz', 'iso', 'free']) {
    for (const zoom of [.65, 1, 1.8]) {
      for (const fitInset of [null, inset]) {
        const rotation = { x: .3, y: -.6, z: .8 };
        const frame = createMoleculeFitFrame(asymmetric, projection, 1040, 660, rotation, fitInset, zoom);
        for (const molecularSizing of [false, true]) {
          const args = [asymmetric, projection, 1040, 660, rotation, 'ball-stick', zoom, fitInset, 'auto', asymmetric, molecularSizing];
          const expected = projectMoleculeAtoms(...args);
          const actual = projectMoleculeAtoms(...args, frame);
          actual.forEach((point, index) => {
            for (const key of ['x', 'y', 'depth', 'radius']) close(point[key], expected[index][key], `fitted ${projection} ${key}`);
            assert.equal(point.displayScale, expected[index].displayScale);
            assert.equal(point.atom, asymmetric[index]);
          });
        }
      }
    }
  }
});

test('the initial fit centers visible bounds inside the inset viewport', () => {
  const frame = createMoleculeFitFrame(asymmetric, 'free', 1040, 660, zero, inset);
  const points = project(asymmetric, zero, frame);
  const viewport = moleculeFitViewport(1040, 660, inset);
  const xs = points.map(point => point.x), ys = points.map(point => point.y);
  close((Math.min(...xs) + Math.max(...xs)) / 2, viewport.centerX, 'initial horizontal bounds center');
  close((Math.min(...ys) + Math.max(...ys)) / 2, viewport.centerY, 'initial vertical bounds center');
  assert.ok(Math.min(...xs) >= viewport.left + 52);
  assert.ok(Math.max(...xs) <= viewport.left + viewport.width - 52);
  assert.ok(Math.min(...ys) >= viewport.top + 41);
  assert.ok(Math.max(...ys) <= viewport.top + viewport.height - 41);
});

test('rotation retains the molecular pivot and camera scale even for asymmetric geometry', () => {
  const frame = createMoleculeFitFrame(asymmetric, 'free', 1040, 660, zero, inset);
  const center = frame.referenceCenter;
  const probes = [atom(-1, center.x, center.y, center.z), atom(-2, center.x + 1, center.y, center.z),
    atom(-3, center.x, center.y + 1, center.z), atom(-4, center.x, center.y, center.z + 1)];
  const rotations = [zero, { x: .7, y: 1.3, z: -.8 }, { x: -2, y: -.9, z: 2.8 }, { x: Math.PI, y: Math.PI / 2, z: 0 }];
  for (const rotation of rotations) {
    const [origin, ...axes] = project(probes, rotation, frame);
    close(origin.x, frame.screenOffset.x, 'fixed horizontal pivot');
    close(origin.y, frame.screenOffset.y, 'fixed vertical pivot');
    close(origin.depth, 0, 'centered pivot depth');
    const dx = axes.map(point => point.x - origin.x), dy = axes.map(point => point.y - origin.y);
    close(Math.hypot(...dx), frame.scale, 'horizontal camera scale');
    close(Math.hypot(...dy), frame.scale, 'vertical camera scale');
    close(dx.reduce((sum, value, index) => sum + value * dy[index], 0), 0, 'orthogonal screen axes');
    const molecule = project(asymmetric, rotation, frame);
    close(molecule.reduce((sum, point) => sum + point.x, 0) / molecule.length, frame.screenOffset.x, 'molecular center remains fixed horizontally');
    close(molecule.reduce((sum, point) => sum + point.y, 0) / molecule.length, frame.screenOffset.y, 'molecular center remains fixed vertically');
  }
  const legacy = projectMoleculeAtoms(asymmetric, 'free', 1040, 660, rotations[1], 'ball-stick', 1, inset);
  assert.ok(Math.abs(legacy.reduce((sum, point) => sum + point.x, 0) / legacy.length - frame.screenOffset.x) > 1, 'fixture detects the previous live re-centering behavior');
});

test('shared fixed frame keeps density affine probes and molecular coordinates aligned after rotation', () => {
  const corners = Array.from({ length: 8 }, (_, index) => atom(-index - 1,
    40 + (index & 1 ? 1 : -1) * 12 + (index & 2 ? 1 : -1) * 3,
    -25 + (index & 2 ? 1 : -1) * 9,
    18 + (index & 4 ? 1 : -1) * 6));
  const scaffold = asymmetric.map(point => atom(point.row, point.xAng + 40, point.yAng - 25, point.zAng + 18));
  const frame = createMoleculeFitFrame(corners, 'free', 1040, 660, zero, inset);
  const probes = [atom(-20, 0), atom(-21, 1), atom(-22, 0, 1), atom(-23, 0, 0, 1)];
  const expectedRadius = moleculeAtomRadius('C', 'ball-stick', 'auto') * frame.scale / 50;
  for (const rotation of [zero, { x: .9, y: -.4, z: .2 }, { x: -1.4, y: .2, z: 1.8 }]) {
    const [origin, ...axes] = project(probes, rotation, frame, false, corners);
    const projected = project(scaffold, rotation, frame, true, corners);
    for (const point of projected) {
      const coordinates = [point.atom.xAng, point.atom.yAng, point.atom.zAng];
      for (const key of ['x', 'y', 'depth']) {
        const affine = origin[key] + coordinates.reduce((sum, value, index) => sum + value * (axes[index][key] - origin[key]), 0);
        close(point[key], affine, `density affine ${key}`);
      }
      close(point.radius, expectedRadius, 'density molecular radius remains in the fitted Cartesian scale');
      close(point.displayScale, frame.scale / 50, 'shared density display scale');
    }
  }
});

test('retained fits are immutable snapshots and only an explicit re-fit changes the camera', () => {
  const reference = asymmetric.map(point => ({ ...point }));
  const frame = createMoleculeFitFrame(reference, 'free', 1040, 660, zero, inset);
  const snapshot = JSON.stringify(frame);
  assert.ok(Object.isFrozen(frame));
  assert.ok(Object.isFrozen(frame.referenceCenter));
  assert.ok(Object.isFrozen(frame.screenOffset));
  reference[0].xAng -= 100;
  assert.equal(JSON.stringify(frame), snapshot, 'subsequent reference mutation does not alter fitted values');
  const alternate = createMoleculeFitFrame(reference, 'free', 1040, 660, zero, inset);
  assert.notEqual(alternate.scale, frame.scale, 'explicit fit establishes new scene scale');
  assert.notEqual(alternate.referenceCenter.x, frame.referenceCenter.x, 'explicit fit establishes new pivot');
  const expected = project(asymmetric, zero, frame);
  const retained = projectMoleculeAtoms(asymmetric, 'free', 200, 200, zero, 'ball-stick', 1.8, null, 'auto', reference, false, frame);
  assert.deepEqual(retained, expected, 'retained frame is authoritative until an explicit fit');
});

test('empty, single and coincident geometries produce finite frames and projections', () => {
  for (const points of [[], [atom(1, 7, -2, 3)], [atom(1, 7, -2, 3), atom(2, 7, -2, 3)]]) {
    const frame = createMoleculeFitFrame(points, 'free', 1040, 660, zero, inset);
    assert.ok([frame.scale, ...Object.values(frame.referenceCenter), ...Object.values(frame.screenOffset)].every(Number.isFinite));
    for (const rotation of [zero, { x: .3, y: .7, z: -.1 }]) {
      const projected = project(points, rotation, frame);
      assert.equal(projected.length, points.length);
      assert.ok(projected.every(point => [point.x, point.y, point.depth, point.radius].every(Number.isFinite)));
      for (const point of projected) {
        close(point.x, frame.screenOffset.x, 'degenerate horizontal pivot');
        close(point.y, frame.screenOffset.y, 'degenerate vertical pivot');
      }
    }
  }
});

test('150000-atom fit and retained rotation avoid argument-limit overflow or truncation', () => {
  const points = Array.from({ length: 150000 }, (_, index) => atom(index + 1,
    index % 100 * 1.42, Math.floor(index / 100) % 100 * 1.42, Math.floor(index / 10000) * 1.42));
  const frame = createMoleculeFitFrame(points, 'free', 1040, 660, zero, inset);
  const projected = project(points, { x: .4, y: -.6, z: .7 }, frame, true);
  assert.equal(projected.length, points.length);
  assert.equal(projected.at(-1).atom, points.at(-1));
  assert.ok(projected.every(point => [point.x, point.y, point.depth, point.radius, point.displayScale].every(Number.isFinite)));
  assert.ok(Number.isFinite(frame.scale) && frame.scale > 0);
});
