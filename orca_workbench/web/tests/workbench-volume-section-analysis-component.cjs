const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const React = require('react'), { renderToStaticMarkup } = require('react-dom/server');
const cache = new Map();
function load(filename) {
  filename = path.resolve(filename);
  if (cache.has(filename)) return cache.get(filename).exports;
  const module = { exports: {} }; cache.set(filename, module);
  const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true } }).outputText;
  const localRequire = request => {
    if (request.endsWith('.css')) return {};
    if (request === './workbenchShared') return { downloadFile: () => { throw new Error('No export action should run during rendering.'); } };
    if (!request.startsWith('.')) return require(request);
    const resolved = path.resolve(path.dirname(filename), request);
    if (request.endsWith('.json')) return require(resolved);
    return load(fs.existsSync(`${resolved}.tsx`) ? `${resolved}.tsx` : `${resolved}.ts`);
  };
  vm.runInThisContext(`(function(exports,require,module){${code}\n})`, { filename })(module.exports, localRequire, module);
  return module.exports;
}
const { VolumeSlicePlot } = load(path.resolve(__dirname, '../src/modules/VolumeSlicePlot.tsx'));
// A bounded canvas substitute exercises the component and SVG export markup
// without starting a browser or pretending to verify raster appearance.
global.document = { createElement: name => {
  assert.equal(name, 'canvas');
  return { getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData: () => {} }), toDataURL: () => 'data:image/png;base64,fixture' };
} };
const samples = new Float64Array([-4, -3, -2, -1, 0, 1, 2, 3, 4]);
const slice = { id: 'section-fixture', width: 3, height: 3, corners_angstrom: [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], value_dtype: 'float64', values: Buffer.from(samples.buffer).toString('base64'), min: -4, max: 4, units: 'e/bohr^3' };
const props = { slice, palette: 'balance', low: -1, high: 1, grid: false, contours: true, contourLevels: [-2, -1, 1, 2], cutoff: .1, label: 'Analytic fixture', planeLabel: 'z = 0 Å' };
const html = renderToStaticMarkup(React.createElement(VolumeSlicePlot, props));
const svg = html.slice(html.indexOf('<svg'), html.indexOf('</svg>') + 6);
assert.match(svg, /Section range: -4 to 4 e\/bohr\^3/);
assert.match(svg, /Color clipping: 3 below -1 · 3 above 1 · 9 finite samples; values unchanged/);
assert.match(svg, /data-color-clipping="below"/); assert.match(svg, /data-color-clipping="above"/);
for (const level of [-2, -1, 1, 2]) assert.match(svg, new RegExp(`data-contour-label="${level}"`), 'same-sign contours have visible numeric labels in export markup');
assert.match(html, /aria-label="Label section contours"[^>]*checked=""/);
assert.match(html, /<option value="line">Two points in this plane<\/option>/);
assert.match(html, /Line profile through pinned sample/, 'the existing default profile interaction remains available');
assert.match(html, /Pin a sample to inspect a row or column/);
const unbounded = renderToStaticMarkup(React.createElement(VolumeSlicePlot, { ...props, low: -4, high: 4 }));
assert.doesNotMatch(unbounded, /data-color-clipping=/, 'samples at exact bounds are not clipped');
const contourOnly = renderToStaticMarkup(React.createElement(VolumeSlicePlot, { ...props, displayMode: 'contours' }));
assert.doesNotMatch(contourOnly, /Color clipping:|data-color-clipping=/, 'contour-only plots must not claim that contours are color-clipped');
assert.match(contourOnly, /data-volume-section-mask="true"/);
assert.equal(slice.values, Buffer.from(samples.buffer).toString('base64'));
assert.deepEqual(Array.from(samples), [-4, -3, -2, -1, 0, 1, 2, 3, 4], 'rendering cannot change the supplied numerical samples');
delete global.document;
console.log('PASS: rendered SVG includes exact clipping diagnostics and contour values, omits clipping claims for contours-only, and exposes optional two-point profiles while preserving the existing pinned-sample workflow.');
