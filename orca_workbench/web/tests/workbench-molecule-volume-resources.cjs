const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const ts = require('typescript'), THREE = require('three');
const filename = path.resolve(__dirname, '../src/modules/moleculeVolumeResources.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
}).outputText;
const loaded = { exports: {} };
vm.runInThisContext(`(function(exports,require,module){${code}\n})`, { filename })(loaded.exports, require, loaded);
const { retainMoleculeInstances } = loaded.exports;

const group = new THREE.Group();
let allocations = 0, meshDisposals = 0, geometryDisposals = 0, materialDisposals = 0;
const create = capacity => {
  allocations++;
  const geometry = new THREE.SphereGeometry(1, 12, 8), material = new THREE.MeshPhongMaterial();
  const mesh = new THREE.InstancedMesh(geometry, material, capacity);
  mesh.addEventListener('dispose', () => meshDisposals++);
  geometry.addEventListener('dispose', () => geometryDisposals++);
  material.addEventListener('dispose', () => materialDisposals++);
  return mesh;
};
let slot = retainMoleculeInstances(group, undefined, 420, 'smooth', create);
const original = slot.mesh, originalBuffer = original.instanceMatrix.array;
assert.equal(original.count, 420);
assert.equal(original.instanceMatrix.usage, THREE.DynamicDrawUsage);
assert.ok(original.instanceMatrix.count >= 420 && original.instanceMatrix.count < 840);

// Dragging, selection, and hide/show must update live buffers without destroying
// the GPU mesh. A changing visible count must never expose unused instances.
const matrix = new THREE.Matrix4(), result = new THREE.Matrix4();
for (let frame = 0; frame < 180; frame++) {
  const visibleCount = frame % 2 ? 420 : 400;
  slot = retainMoleculeInstances(group, slot, visibleCount, 'smooth', create);
  matrix.makeTranslation(frame / 10, 2, 3);
  slot.mesh.setMatrixAt(visibleCount - 1, matrix);
  slot.mesh.instanceMatrix.needsUpdate = true;
  slot.mesh.getMatrixAt(visibleCount - 1, result);
  assert.ok(Math.abs(result.elements[12] - frame / 10) < 1e-5);
  assert.equal(slot.mesh.count, visibleCount);
  assert.equal(slot.mesh, original);
  assert.equal(slot.mesh.instanceMatrix.array, originalBuffer);
}
slot = retainMoleculeInstances(group, slot, 0, 'smooth', create);
assert.equal(slot.mesh.visible, false);
assert.equal(slot.mesh.count, 0);
slot = retainMoleculeInstances(group, slot, 421, 'smooth', create);
assert.equal(slot.mesh.visible, true);
assert.equal(slot.mesh, original);
assert.equal(allocations, 1);
assert.equal(meshDisposals + geometryDisposals + materialDisposals, 0);

// Capacity and sphere-resolution changes release every replaced allocation once.
slot = retainMoleculeInstances(group, slot, 513, 'smooth', create);
assert.notEqual(slot.mesh, original);
assert.equal(slot.mesh.count, 513);
assert.equal(group.children.length, 1);
assert.deepEqual([meshDisposals, geometryDisposals, materialDisposals], [1, 1, 1]);
slot = retainMoleculeInstances(group, slot, 4201, 'compact', create);
assert.equal(slot.variant, 'compact');
assert.equal(group.children.length, 1);
assert.deepEqual([meshDisposals, geometryDisposals, materialDisposals], [2, 2, 2]);
slot = retainMoleculeInstances(group, slot, 0, 'smooth', create);
assert.equal(slot, undefined);
assert.equal(group.children.length, 0);
assert.deepEqual([meshDisposals, geometryDisposals, materialDisposals], [3, 3, 3]);
assert.equal(retainMoleculeInstances(group, undefined, 0, 'smooth', create), undefined);
assert.equal(allocations, 3);
console.log('PASS: 180 molecule updates retain GPU resources; hide/show, capacity growth, resolution changes, and resource disposal remain correct.');
