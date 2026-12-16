const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const filename = path.resolve(__dirname, '../src/modules/volumeSliceModel.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const loaded = { exports: {} }; vm.runInThisContext(`(function(exports){${code}\n})`, { filename })(loaded.exports);
const { buildVolumeSlicePlane: build, volumeSliceProjectPoint: project, volumeSliceInSlab: inSlab, volumeSliceViewPlane: viewPlane, volumeSliceScreenPoint: screen, volumeSliceProbe: probe, volumeSliceColorFraction: colorFraction, volumeSliceLegendValue: legendValue, volumeSliceTransform: transform, volumeSliceInverseTransform: inverse, volumeSliceContourLevels: levels, volumeSliceProfile: profile } = loaded.exports;
const close = (actual, expected, tolerance = 1e-10) => assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${actual} != ${expected}`);
const result = build([[0,0,0],[2,0,0],[3,3,4],[1,3,4]]); assert.ok(result.ok);
const plane = result.plane;
for (const available of [280, 360, 462, 1000]) {
  const responsive = build([[0,0,0],[2,0,0],[3,3,4],[1,3,4]], available); assert.ok(responsive.ok);
  assert.equal(responsive.plane.viewWidth, Math.max(360, available));
  assert.ok(responsive.plane.left + responsive.plane.width < responsive.plane.viewWidth);
  const origin = screen(responsive.plane,0,0), end = screen(responsive.plane,1,1);
  close(Math.hypot(end.x-origin.x,end.y-origin.y)/responsive.plane.scale,Math.sqrt(34));
}
const wrapped = loaded.exports.volumeSliceWrapText('Contour levels: -0.0001, 0, 0.0001 e/bohr^3', 24);
assert.ok(wrapped.every(line => line.length <= 24)); assert.equal(wrapped.join(' '),'Contour levels: -0.0001, 0, 0.0001 e/bohr^3');
const atom = project(plane, [1,1.18,2.24]); close(atom.u,.25); close(atom.v,.5); close(atom.signedDistance,.4);
const below = project(plane,[1,1.82,1.76]); close(below.signedDistance,-.4);
assert.equal(inSlab(atom.signedDistance,.5),false); assert.equal(inSlab(atom.signedDistance,.8),true);
assert.equal(inSlab(NaN,1),false); assert.equal(inSlab(0,-1),false); assert.equal(inSlab(0,NaN),false); assert.equal(inSlab(0,0),true);
assert.equal(project(plane,[NaN,0,0]),null);
const magnified = viewPlane(plane,{zoom:3,panX:37,panY:-21});
const p = screen(magnified,.25,.5), q = screen(magnified,.75,.5);
close(Math.hypot(q.x-p.x,q.y-p.y)/magnified.scale,1);
assert.deepEqual(probe(magnified,p,9,7), {col:2,row:3,point:[1,1.5,2]});
for (const scale of ['linear','asinh']) {
  close(colorFraction(0,-1,3,scale,.1,true),.5);
  close(colorFraction(-1,-1,3,scale,.1,true),0);
  close(colorFraction(3,-1,3,scale,.1,true),1);
  for (const f of [0,.125,.25,.5,.75,.875,1]) close(colorFraction(legendValue(f,-1,3,scale,.1,true),-1,3,scale,.1,true),f);
  for (const f of [0,.25,.5,.75,1]) close(colorFraction(legendValue(f,-1,3,scale,.1,false),-1,3,scale,.1,false),f);
}
close(legendValue(.25,-1,3,'linear',.1,true),-.5); close(legendValue(.75,-1,3,'linear',.1,true),1.5);
close(legendValue(.5,-1,3,'asinh',.1,true),0);
assert.ok(legendValue(.75,-1,3,'asinh',.1,true)<1.5,'asinh expands near-zero contrast while labels retain raw units');
close(colorFraction(.5,0,1,'linear',.1,true),.75);
close(colorFraction(-.5,-1,0,'linear',.1,true),.25);
for (const value of [-1e300,-1,0,1,1e300]) close(inverse(transform(value,'asinh',1e-310),'asinh',1e-310),value,1e-9);
assert.deepEqual(levels([.02,-.02,0,.02,NaN,Infinity],.1,true),[-.02,0,.02]);
assert.deepEqual(levels([.02,0,-.02],.1,false),[-.02,0,.02],'an explicitly requested zero contour is retained without a separate checkbox');
assert.deepEqual(levels(undefined,.1,false),[-.1,.1]); assert.deepEqual(levels([], .1, true),[0]);
const samples = new Float64Array([1,1+1e-10,3,4,NaN,6]);
const lineU = profile(samples,3,2,plane,{col:1,row:0},'u'); assert.equal(lineU.length,3); assert.equal(lineU[1].value,1+1e-10); close(lineU[2].distance,2); assert.deepEqual(lineU[2].point,[2,0,0]);
const lineV = profile(samples,3,2,plane,{col:1,row:0},'v'); assert.equal(lineV.length,2); assert.ok(Number.isNaN(lineV[1].value),'missing samples remain missing'); close(lineV[1].distance,Math.sqrt(26)); assert.deepEqual(lineV[1].point,[2,3,4]);
console.log('PASS: tilted/skew projection and signed slab distance, metric-preserving pan/zoom and inverse probing, zero-anchored asymmetric linear/asinh colors, physical inverse legend ticks, contour levels and unmodified float64 profiles.');

