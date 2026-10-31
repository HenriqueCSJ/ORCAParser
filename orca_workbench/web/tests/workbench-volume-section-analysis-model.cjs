const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const filename = path.resolve(__dirname, '../src/modules/volumeSliceModel.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const loaded = { exports: {} }; vm.runInThisContext(`(function(exports){${code}\n})`, { filename })(loaded.exports);
const m = loaded.exports;
const close = (actual, expected, tolerance = 1e-11) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} != ${expected}`);

const source = new Float64Array([-3, -1, 0, 1, 4, NaN, Infinity, -Infinity, 1 + 1e-12]);
const snapshot = Array.from(source);
assert.deepEqual(m.volumeSliceRangeStats(source, -1, 1), { finite: 6, missing: 3, below: 1, above: 2, minimum: -3, maximum: 4 });
assert.deepEqual(m.volumeSliceRangeStats([NaN], -1, 1), { finite: 0, missing: 1, below: 0, above: 0, minimum: null, maximum: null });
assert.deepEqual(Array.from(source), snapshot, 'color clipping diagnostics never change retained values');

const corners = [[0, 0, 0], [3, 0, 0], [4, 3, 4], [1, 3, 4]];
const result = m.buildVolumeSlicePlane(corners); assert.ok(result.ok); const plane = result.plane;
const width = 5, height = 4, world = (col, row) => m.volumeSliceWorldPoint(plane, col / (width - 1), row / (height - 1));
const affine = ([x, y, z]) => 2 * x - 3 * y + .5 * z + 1e-9;
const field = Float64Array.from({ length: width * height }, (_, i) => affine(world(i % width, Math.floor(i / width))));
for (const point of [{ col: 0, row: 0 }, { col: 4, row: 3 }, { col: .25, row: 2.375 }, { col: 3.8, row: .2 }]) {
  close(m.volumeSliceBilinearSample(field, width, height, point), affine(world(point.col, point.row)));
}
const bilinear = new Float64Array([0, 2, 3, 9]);
close(m.volumeSliceBilinearSample(bilinear, 2, 2, { col: .3, row: .7 }), 2 * .3 + 3 * .7 + 4 * .3 * .7);
for (const point of [{ col: -1e-12, row: 0 }, { col: 4 + 1e-12, row: 1 }, { col: 1, row: -1 }, { col: 2, row: Infinity }]) {
  assert.ok(Number.isNaN(m.volumeSliceBilinearSample(field, width, height, point)), 'no extrapolation');
}
const mask = new Float64Array([1, 2, NaN, 4]);
close(m.volumeSliceBilinearSample(mask, 2, 2, { col: .4, row: 0 }), 1.4); // A zero-weight missing neighbor must not poison an edge.
assert.ok(Number.isNaN(m.volumeSliceBilinearSample(mask, 2, 2, { col: .4, row: .1 })), 'a contributing missing sample stays missing');
close(m.volumeSliceBilinearSample(mask, 2, 2, { col: 1, row: 1 }), 4);

const start = { col: .25, row: .4 }, end = { col: 3.75, row: 2.6 };
const line = m.volumeSliceLineProfile(field, width, height, plane, start, end, 43);
const length = Math.hypot(...world(start.col, start.row).map((v, i) => world(end.col, end.row)[i] - v));
assert.equal(line.length, 43); close(line[0].distance, 0); close(line.at(-1).distance, length);
for (let i = 0; i < line.length; i++) { close(line[i].value, affine(line[i].point)); close(line[i].distance, length * i / 42); }
const reversed = m.volumeSliceLineProfile(field, width, height, plane, end, start, 43);
line.forEach((sample, i) => close(sample.value, reversed[42 - i].value));
assert.deepEqual(m.volumeSliceLineProfile(field, width, height, plane, start, start), []);
assert.deepEqual(m.volumeSliceLineProfile(field, width, height, plane, start, end, 2049), []);
assert.deepEqual(m.volumeSliceLineProfile(field, width, height, plane, { col: -1, row: 0 }, end), []);
const maskedLine = m.volumeSliceLineProfile(new Float64Array([0, 1, NaN, 3, 4, 0, 1, NaN, 3, 4]), 5, 2, plane, { col: 0, row: 0 }, { col: 4, row: 0 }, 9);
assert.ok(Number.isFinite(maskedLine[0].value) && Number.isFinite(maskedLine.at(-1).value));
assert.ok(Number.isNaN(maskedLine[3].value) && Number.isNaN(maskedLine[4].value) && Number.isNaN(maskedLine[5].value), 'mask crossing cannot invent a bridging value');

const frame = { id: 'field-a', width, height, units: 'e/bohr^3', corners_angstrom: corners };
const translated = { ...frame, corners_angstrom: corners.map(p => p.map((v, i) => v + [2, -.4, 1.1][i])) };
assert.ok(m.volumeSliceSameFrame(frame, translated), 'parallel grid frames preserve pinned indices and line endpoints');
for (const changed of [{ ...translated, id: 'field-b' }, { ...translated, width: 6 }, { ...translated, units: 'other' }, { ...translated, corners_angstrom: corners.map(([x, y, z]) => [y, x, z]) }, { ...translated, corners_angstrom: [] }]) {
  assert.equal(m.volumeSliceSameFrame(frame, changed), false);
}
const shiftedSample = m.volumeSliceWorldPoint(m.buildVolumeSlicePlane(translated.corners_angstrom).plane, .25, .5);
world(1, 1.5).forEach((value, i) => close(shiftedSample[i], value + [2, -.4, 1.1][i]));

const magnified = m.volumeSliceViewPlane(plane, { zoom: 2, panX: 15, panY: -10 });
const fractional = m.volumeSliceGridPoint(magnified, m.volumeSliceScreenPoint(magnified, .31, .57), width, height);
close(fractional.col, .31 * 4); close(fractional.row, .57 * 3);
const contours = [-3, -1, 1, 3].map(level => ({ level, text: String(level), segments: m.volumeSliceContours(field, width, height, level) }));
const labels = m.volumeSliceContourLabels(contours, plane, width, height);
assert.ok(labels.length > 1, 'several same-sign and signed contour levels can be identified');
for (let i = 0; i < labels.length; i++) {
  const label = labels[i];
  assert.ok(label.x > plane.left + label.halfWidth && label.x < plane.left + plane.width - label.halfWidth);
  assert.ok(label.y > plane.top + 12 && label.y < plane.top + plane.height - 12);
  const p = m.volumeSliceGridPoint(plane, label, width, height); assert.ok(p);
  close(m.volumeSliceBilinearSample(field, width, height, p), label.level);
  for (const previous of labels.slice(0, i)) assert.ok(Math.abs(previous.x - label.x) > previous.halfWidth + label.halfWidth + 10 || Math.abs(previous.y - label.y) > 22);
}
console.log('PASS: clipping counts preserve raw precision; masked bilinear interpolation and no extrapolation; oblique two-point profiles with physical lengths; parallel-frame pin retention and incompatible resets; bounded nonoverlapping numeric contour labels.');
