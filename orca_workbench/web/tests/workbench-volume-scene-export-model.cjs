const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const filename = path.resolve(__dirname, '../src/modules/volumeSceneExportModel.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const loaded = { exports: {} }; vm.runInThisContext(`(function(exports){${code}\n})`, { filename })(loaded.exports);
const { volumeSceneExportMetadata, volumeSceneDescription, volumeOverlayLegendLayout } = loaded.exports;

function scene(count) {
  const layers = Array.from({ length: count }, (_, i) => ({
    field: { id: `orbital-${i}`, label: `${i % 2 ? 'β' : 'α'} MO ${i}`, units: 'bohr^-3/2',
      source: { mo_block_id: 'test-source', channel: i % 2 ? 'beta' : 'alpha', orbital_index: i, occupation: .75 } },
    isovalue: .02, positive: '#f00', negative: '#00f', opacity: .48
  }));
  return { source: { label: 'Test orbitals', units: 'bohr^-3/2', isovalue: .02, layers },
    surfaces: layers.flatMap(({ field }, i) => [-1, 1].map(sign => ({ id: `${field.id}:${sign}`, color: sign < 0 ? '#00f' : '#f00',
      opacity: .48, positions: new Float32Array([i, sign, 0]), visible: i !== 1 || sign > 0 }))),
    legend: layers.flatMap(({ field }) => [{ color: '#f00', label: `${field.label} +` }, { color: '#00f', label: `${field.label} −` }]) };
}

// Single-field exports retain the existing layout and source vocabulary.
const single = { ...scene(1), source: { label: 'Density', units: 'e/bohr^3', isovalue: .002 } };
assert.equal(volumeOverlayLegendLayout(single, 720, 540), null);
assert.equal(volumeSceneDescription(single), 'Density; isovalue 0.002 e/bohr^3');
assert.equal(volumeSceneExportMetadata(single).source, single.source);

for (const count of [1, 2, 3, 6, 12]) for (const width of [320, 580, 720, 1360]) {
  const fixture = scene(count);
  fixture.legend[1].label += ' with an unusually long source description that must wrap instead of crossing the adjacent key';
  const layout = volumeOverlayLegendLayout(fixture, width, 540);
  assert.equal(layout.entries.length, count * 2, 'every visible phase receives a key');
  assert.equal(layout.top, 482, 'the molecular scene keeps the same reserved footer start');
  assert.equal(layout.top + layout.height, layout.sceneHeight - 8, 'the whole legend remains inside the exported viewport');
  for (const entry of layout.entries) {
    assert.ok(entry.x >= 18 && entry.x + 12 + entry.maxTextWidth <= width - 18 + 1e-6);
    assert.ok(entry.y + (entry.lines.length - 1) * 15 + 4 < layout.height);
    assert.equal(entry.lines.join(' ').replace(/\s/g, ''), entry.label.replace(/\s/g, ''), 'wrapping preserves source identity');
    const later = layout.entries.filter(next => next.x === entry.x && next.y > entry.y);
    if (later.length) assert.ok(Math.min(...later.map(next => next.y)) > entry.y + entry.lines.length * 15);
  }
}
assert.equal(volumeOverlayLegendLayout(scene(0), 720, 540).entries.length, 0, 'explicit all-hidden overlay remains a valid empty legend');

const fixture = scene(2), metadata = JSON.parse(JSON.stringify(volumeSceneExportMetadata(fixture)));
assert.equal(metadata.source.layers.length, 2);
assert.deepEqual(metadata.source.layers.map(layer => layer.field.source.channel), ['alpha', 'beta']);
assert.deepEqual(metadata.source.layers.map(layer => layer.field.source.orbital_index), [0, 1]);
assert.deepEqual(metadata.source.layers.map(layer => layer.field.source.occupation), [.75, .75]);
assert.equal(metadata.surfaces.length, 4);
assert.equal(metadata.surfaces[2].visible, false);
assert.ok(metadata.surfaces.every(surface => !('positions' in surface)), 'metadata omits duplicated mesh buffers');
assert.match(volumeSceneDescription(fixture), /α MO 0.*β MO 1/);
console.log('Volume scene export model passed: all layer identities and phase colors retained, no mesh buffer duplication, and wrapped multi-orbital legends stay inside the viewport.');
