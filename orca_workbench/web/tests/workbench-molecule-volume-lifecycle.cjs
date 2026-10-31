// Exercise the real layer and Three geometry with a bounded renderer/DOM adapter.
// Pixel appearance and browser input are covered by the browser interaction test.
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const ts = require('typescript'), THREE = require('three'), React = require('react');

let hookIndex = 0, pendingEffects = [], nextFrame = 1, lastScene, renderCount = 0, resizeCount = 0, styleReads = 0;
const hooks = [], frames = new Map(), cache = new Map();
const changed = (a, b) => !a || a.length !== b.length || a.some((value, i) => value !== b[i]);
const react = {
  ...React,
  useRef: initial => hooks[hookIndex++] ??= { current: initial },
  useMemo: (build, deps) => {
    const index = hookIndex++;
    if (!hooks[index] || changed(hooks[index].deps, deps)) hooks[index] = { value: build(), deps };
    return hooks[index].value;
  },
  useLayoutEffect: (effect, deps) => {
    const index = hookIndex++;
    if (!hooks[index] || changed(hooks[index].deps, deps)) pendingEffects.push(() => {
      hooks[index]?.cleanup?.(); hooks[index] = { deps, cleanup: effect() };
    });
  }
};
class Renderer {
  constructor({ canvas }) { this.canvas = canvas; this.capabilities = { maxTextureSize: 8192 }; }
  setClearColor() {}
  setSize(width, height) { resizeCount++; this.canvas.width = width; this.canvas.height = height; }
  render(scene) { lastScene = scene; renderCount++; }
  dispose() {}
}
function load(filename) {
  filename = path.resolve(filename);
  if (cache.has(filename)) return cache.get(filename).exports;
  const module = { exports: {} }; cache.set(filename, module);
  const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true } }).outputText;
  const localRequire = request => {
    if (request === 'react') return react;
    if (request === 'three') return { ...THREE, WebGLRenderer: Renderer };
    if (!request.startsWith('.')) return require(request);
    const target = path.resolve(path.dirname(filename), request);
    if (request.endsWith('.json')) return require(target);
    return load(fs.existsSync(`${target}.tsx`) ? `${target}.tsx` : `${target}.ts`);
  };
  vm.runInThisContext(`(function(exports,require,module){${code}\n})`, { filename })(module.exports, localRequire, module);
  return module.exports;
}
const element = () => ({ style: {}, setAttribute() {}, remove() {}, addEventListener() {}, removeEventListener() {} });
const svg = { ...element(), appendChild() {} }, host = { ...element(), ownerSVGElement: svg };
const canvas = { ...element(), width: 0, height: 0, dataset: {}, getBoundingClientRect: () => ({ width: 848 }), toDataURL: () => 'data:image/png;base64,test' };
global.document = { createElementNS: element };
global.window = { devicePixelRatio: 1 };
global.ResizeObserver = class { observe() {} disconnect() {} };
global.getComputedStyle = () => { styleReads++; return { stroke: '#657387', strokeDasharray: 'none' }; };
global.requestAnimationFrame = callback => { const id = nextFrame++; frames.set(id, callback); return id; };
global.cancelAnimationFrame = id => frames.delete(id);
const flush = () => { const queued = [...frames]; frames.clear(); queued.forEach(([, callback]) => callback()); };
const { MoleculeVolumeLayer } = load(path.resolve(__dirname, '../src/modules/MoleculeVolumeLayer.tsx'));
function update(props) {
  hookIndex = 0; pendingEffects = [];
  const tree = MoleculeVolumeLayer(props);
  tree.props.ref.current = host; tree.props.children.props.ref.current = canvas;
  pendingEffects.forEach(effect => effect()); flush();
}
const atom = (row, x) => ({ atom: { row, symbol: 'C', xAng: x, yAng: 0, zAng: 0 }, x: x * 30 + 200, y: 200, depth: 0, radius: 10 });
const atoms = [atom(1, 0), atom(2, 1.4)];
const bond = { from: atoms[0].atom, to: atoms[1].atom, source: 'inferred', bondOrder: 1 };
const matrix = [30, 0, 0, 0, 0, 30, 0, 0, 0, 0, 30, 0, 200, 200, 0, 1];
const gridCorners = Array.from({ length: 8 }, (_, index) => [index >> 2, index >> 1 & 1, index & 1]);
let handle;
let props = { width: 720, height: 540, projectedAtoms: atoms, sortedBonds: [{ bond, from: atoms[0], to: atoms[1] }], atomAppearance: () => ({ fill: '#64748b', stroke: '#334155', classes: '' }), representation: 'ball-stick', depthRange: { min: -1, span: 2 }, surfaces: [], worldToScene: matrix, gridCorners, showGrid: true, onUnavailable: message => { throw new Error(message); }, onReady: value => { handle = value; } };
update(props);
const [molecule, fields, grid] = lastScene.children.filter(child => child instanceof THREE.Group);
const [atomMesh, bondMesh] = molecule.children, gridMesh = grid.children[0];
const atomGeometry = atomMesh.geometry, bondGeometry = bondMesh.geometry;
const initialResizeCount = resizeCount, initialStyleReads = styleReads;
const initialMatrixVersion = atomMesh.instanceMatrix.version, initialFillVersion = atomGeometry.getAttribute('atomFill').version;
let disposals = 0;
[atomMesh, bondMesh, atomGeometry, bondGeometry, atomMesh.material, bondMesh.material, gridMesh.geometry].forEach(object => object.addEventListener('dispose', () => disposals++));
for (let frame = 1; frame <= 60; frame++) {
  const moved = atoms.map(point => ({ ...point, x: point.x + frame }));
  props = { ...props, projectedAtoms: moved, sortedBonds: [{ bond, from: moved[0], to: moved[1] }], worldToScene: matrix.map((value, index) => index === 12 ? value + frame : value) };
  update(props);
  assert.equal(molecule.children[0], atomMesh);
  assert.equal(molecule.children[1], bondMesh);
  assert.equal(grid.children[0], gridMesh);
}
assert.equal(disposals, 0, 'camera updates retain all molecule/grid allocations');
assert.equal(resizeCount, initialResizeCount, 'camera changes do not reset an unchanged drawing buffer');
assert.equal(styleReads, initialStyleReads, 'camera changes do not trigger CSS layout reads');
assert.equal(atomMesh.instanceMatrix.version, initialMatrixVersion + 60);
assert.equal(atomGeometry.getAttribute('atomFill').version, initialFillVersion + 60);
const finalMatrix = new THREE.Matrix4(); atomMesh.getMatrixAt(0, finalMatrix);
assert.equal(finalMatrix.elements[12], 260, 'retained atom geometry receives new projected coordinates');
assert.equal(grid.matrix.elements[12], 260, 'retained grid follows the shared molecular transform');
assert.equal(fields.matrix.elements[12], 260);
assert.equal(bondMesh.instanceColor.version, 61, 'retained bond colors are uploaded after updates');
assert.equal(handle.captureDataUrl(2), 'data:image/png;base64,test');
assert.equal(frames.size, 0, 'synchronous export restoration does not leave a duplicate queued draw');
const before = renderCount; flush(); assert.equal(renderCount, before);
hooks.forEach(hook => hook?.cleanup?.());
assert.equal(handle, null);
assert.equal(disposals, 7, 'unmount releases each observed mesh, geometry, and material once');
for (const name of ['document', 'window', 'ResizeObserver', 'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame']) delete global[name];
console.log('PASS: real Volume layer retains meshes, buffers, grid, CSS styles and bitmap across 60 camera updates; uploads current coordinates/colors and cleans up exports/unmount.');
