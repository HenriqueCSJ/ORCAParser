const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm'), ts = require('typescript');
const filename = path.resolve(__dirname, '../src/modules/volumeSectionLoader.ts');
const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const loaded = { exports: {} }; vm.runInThisContext(`(function(exports){${code}\n})`, { filename })(loaded.exports);
const target = n => ({ key: String(n), path: '/fixture/slice', body: { axis: 2, index: n }, label: `plane ${n}` });
const slice = n => ({ id: 'fixture', axis: 2, index: n, width: 2, height: 2, values: `sample${n}` });
const tick = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };
function harness(limits) {
  let counter = 0; const frames = new Map(), reads = [], states = [];
  const loader = loaded.exports.createVolumeSectionLoader((request, signal) => new Promise((resolve, reject) => reads.push({ request, signal, resolve, reject })), state => states.push(state), callback => { frames.set(++counter, callback); return counter; }, id => frames.delete(id), limits);
  return { loader, reads, states, get state() { return states.at(-1); }, frame() { const ready = [...frames.values()]; frames.clear(); ready.forEach(callback => callback()); } };
}
async function done(h, n) { h.reads.at(-1).resolve(slice(n)); await tick(); }
(async () => {
  const h = harness(); h.loader.select(target(0)); h.frame(); await done(h, 0);
  h.loader.select(target(1)); h.frame();
  for (let n = 2; n < 80; n++) { h.loader.select(target(n)); h.frame(); }
  assert.equal(h.reads.length, 2, 'a drag does not create parallel requests or restart the active one');
  assert.equal(h.reads[1].signal.aborted, false);
  assert.equal(h.state.slice.index, 0, 'completed plot remains present');
  await done(h, 1);
  assert.equal(h.state.slice.index, 1, 'completed intermediate planes advance during continuous input');
  assert.equal(h.state.slice.plane_label, 'plane 1'); assert.equal(h.state.pending, true);
  h.frame(); assert.equal(h.reads.at(-1).request.body.index, 79, 'queued intermediate targets are replaced');
  await done(h, 79); assert.equal(h.state.slice.index, 79); assert.equal(h.state.pending, false);
  h.loader.select(target(0)); assert.equal(h.state.slice.index, 0); assert.equal(h.state.pending, false);
  assert.equal(h.reads.length, 3, 'revisited plane is served from cache');

  h.loader.select(target(80)); h.frame(); const pending = h.reads.at(-1);
  h.loader.select({ ...target(1), label: 'same plane, updated atom identities' });
  assert.equal(h.state.slice.plane_label, 'same plane, updated atom identities');
  const selectedSlice = h.state.slice;
  pending.resolve(slice(80)); await tick(); h.frame();
  assert.equal(h.state.slice.index, 1, 'old network completion cannot overwrite a newer cache selection');
  assert.equal(h.state.slice.plane_label, 'same plane, updated atom identities');
  assert.equal(h.state.slice, selectedSlice, 'reconfirmation preserves probe/pin input identity');

  h.loader.select(target(81)); h.frame(); const cancelled = h.reads.at(-1);
  h.loader.pause(); const count = h.states.length;
  cancelled.resolve(slice(81)); await tick(); h.frame();
  assert.equal(cancelled.signal.aborted, true); assert.equal(h.states.length, count);
  h.loader.select(target(82)); h.frame(); h.reads.at(-1).reject(new Error('unavailable')); await tick();
  assert.equal(h.state.pending, false); assert.equal(h.state.error, 'unavailable');
  assert.equal(h.state.slice.index, 1, 'failure preserves a correctly labelled previous section');
  const reads = h.reads.length; h.frame(); assert.equal(h.reads.length, reads, 'no automatic failure retry loop');
  h.loader.select(target(82)); h.frame(); await done(h, 82); assert.equal(h.state.error, '');

  h.loader.select(target(83)); h.frame(); const abandoned = h.reads.at(-1); h.loader.dispose();
  const sealed = h.states.length; abandoned.resolve(slice(83)); await tick(); h.frame();
  assert.equal(h.states.length, sealed, 'disposed field cannot publish old data');

  const bounded = harness({ entries: 2, bytes: 20000 });
  for (let n = 0; n < 3; n++) { bounded.loader.select(target(n)); bounded.frame(); await done(bounded, n); }
  bounded.loader.select(target(0)); bounded.frame(); assert.equal(bounded.reads.length, 4, 'entry limit evicts least recently used data');
  const byteBounded = harness({ entries: 20, bytes: 4200 });
  for (let n = 0; n < 2; n++) { byteBounded.loader.select(target(n)); byteBounded.frame(); await done(byteBounded, n); }
  byteBounded.loader.select(target(0)); byteBounded.frame(); assert.equal(byteBounded.reads.length, 3, 'byte budget independently bounds cache');
  console.log('PASS: continuous latest-target section loading, coherent intermediate frames, bounded cache, cancellation, source disposal and failure recovery');
})().catch(error => { console.error(error); process.exitCode = 1; });
