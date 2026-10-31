// Application lifecycle fixture: fabricated triangular meshes, not scientific data.
const assert = require('node:assert/strict'), path = require('node:path');
const { chromium } = require('playwright');
const webRoot = path.resolve(__dirname, '..');
const atoms = [{ atomic_number: 8, x: 0, y: 0, z: 0 }, { atomic_number: 1, x: .7, y: .7, z: 0 }];
const base = (id, spin, index) => ({ id, label: `${spin} MO ${index} · synthetic fixture`, kind: 'orbital', units: 'bohr^-3/2',
  shape: [8, 8, 8], origin_angstrom: [-2, -2, -2], axes_angstrom: [[.6, 0, 0], [0, .6, 0], [0, 0, .6]],
  atoms: structuredClone(atoms), min: -1, max: 1, integral: 0, voxel_volume: .216, suggested_isovalue: .02, warnings: [],
  source: { type: 'synthetic UI fixture', spin, channel: spin, orbital_index: index, occupation: .75,
    workbench_source: { job_id: 'fixture', mo_block_id: 'fixture-block', snapshot_id: 'fixture-snapshot', source_route: 'printed' } } });
const fixtures = { alpha: base('alpha', 'alpha', 0), beta: base('beta', 'beta', 0), third: base('third', 'alpha', 1),
  moved: base('moved', 'alpha', 2), reordered: base('reordered', 'beta', 2), units: base('units', 'alpha', 3) };
fixtures.third.shape = [10, 9, 8]; // Overlay coordinates need not share the same sampled grid.
fixtures.third.origin_angstrom = [-2.3, -2.4, -2.5];
fixtures.moved.atoms[1].x += .1;
fixtures.reordered.atoms.reverse();
fixtures.units.units = 'angstrom^-3/2';
const encoded = array => Buffer.from(array.buffer, array.byteOffset, array.byteLength).toString('base64');
function mesh(id, settings) {
  const shift = id === 'alpha' ? -.8 : id === 'beta' ? .8 : 0;
  const signs = settings.sign === 'both' ? [-1, 1] : [settings.sign === 'negative' ? -1 : 1];
  return { id, step_size: settings.step_size, warnings: [], meshes: signs.map(sign => ({ level: sign * settings.isovalue,
    positions: encoded(new Float32Array([shift, .5 * sign, -.8, shift + .65, .6 * sign, .3, shift - .4, 1.4 * sign, .2])),
    normals: encoded(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])), indices: encoded(new Uint32Array([0, 1, 2])) })) };
}
const wait = async (predicate, message = 'Condition timed out') => {
  const until = Date.now() + 12000;
  while (!(await predicate())) { if (Date.now() > until) throw Error(message); await new Promise(resolve => setTimeout(resolve, 25)); }
};

(async () => {
  const { createServer } = await import('vite');
  const serve = process.argv.includes('--serve');
  const state = { meshRequests: [], deferCutoff: null, held: [], failCutoff: null };
  const generationTasks = new Map(); let generationSequence = 0;
  const json = (res, body, status = 200) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
  const html = `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
    import React from '/node_modules/.vite/deps/react.js'; import ReactDOM from '/node_modules/.vite/deps/react-dom_client.js';
    import {VolumeWorkspace} from '/src/modules/VolumeWorkspace.tsx'; import '/src/styles.css'; import '/src/workbenchTheme.css';
    ReactDOM.createRoot(document.getElementById('root')).render(React.createElement('main',{className:'analysis-stage',style:{height:'100vh'}},
      React.createElement('p',{style:{padding:'10px',margin:0}},'Software fixture: fabricated triangles, no scientific data. Import paths: alpha, beta, third, moved, reordered, units.'),
      React.createElement(VolumeWorkspace,${serve ? "{jobId:'fixture'}" : '{}'})));
    </script></body></html>`;
  const server = await createServer({ root: webRoot, optimizeDeps: { include: ['react', 'react-dom/client', 'three'] },
    server: { host: '127.0.0.1', port: 0 }, plugins: [{ name: 'orbital-overlay-fixture', configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const pathname = new URL(req.url, 'http://fixture').pathname;
        if (pathname === '/__orbital_overlay') { res.setHeader('Content-Type', 'text/html'); res.end(await server.transformIndexHtml(pathname, html)); return; }
        if (!pathname.startsWith('/api/')) return next();
        try {
          let text = ''; for await (const chunk of req) text += chunk;
          const body = text ? JSON.parse(text) : {};
          if (pathname === '/api/jobs/fixture/wavefunctions') return json(res, { job_id: 'fixture', diagnostics: [], sources: [{
            mo_block_id: 'fixture-block', reference_type: 'UHF', source_line: 120, status: 'ready_for_validation',
            available_kinds: ['orbital'], diagnostics: ['Software fixture only; coefficients and surfaces are fabricated.'],
            channels: ['alpha', 'beta'].map(spin => ({ id: spin, spin, mo_indices: [0, 3, 11, 12, 13, 14, 15, 16, 17, 18],
              occupations: spin === 'alpha' ? [1, 1, .834125, .231875, 0, 0, 0, 0, 0, 0] : [1, .83275, .16725, 0, 0, 0, 0, 0, 0, 0] }))
          }] });
          if (pathname === '/api/volumes/generate') {
            const id = `fixture-generation-${++generationSequence}`, field = base(`generated-${body.channel}-${body.orbital_index}`, body.channel, body.orbital_index);
            generationTasks.set(id, { polls: 0, field, status: 'queued' });
            return json(res, { id, status: 'queued', progress: 0, message: 'Queued synthetic fixture', volume: null, error: null }, 202);
          }
          const generation = pathname.match(/^\/api\/volumes\/generations\/([^/]+)$/);
          if (generation) {
            const id = generation[1], task = generationTasks.get(id);
            if (!task) return json(res, { detail: 'Unknown synthetic generation task' }, 404);
            if (req.method === 'DELETE') task.status = 'cancelled';
            else if (task.status !== 'cancelled') task.status = ++task.polls >= 2 ? 'complete' : 'running';
            return json(res, { id, status: task.status, progress: task.status === 'complete' ? 1 : .5,
              message: task.status === 'cancelled' ? 'Synthetic generation cancelled' : task.status === 'complete' ? 'Synthetic field complete' : 'Preparing fabricated fixture mesh',
              volume: task.status === 'complete' ? task.field : null, error: null });
          }
          if (pathname === '/api/volumes/load') {
            const id = (body.path ?? '').split(/[\\/]/).pop().replace(/\.cube$/, '');
            return fixtures[id] ? json(res, fixtures[id]) : json(res, { detail: 'Use alpha, beta, third, moved, reordered or units as the fixture path.' }, 422);
          }
          const match = pathname.match(/^\/api\/volumes\/([^/]+)\/mesh$/);
          if (match) {
            const id = match[1]; state.meshRequests.push({ id, ...body });
            if (id === 'alpha' && body.isovalue === state.failCutoff) return json(res, { detail: 'Synthetic overlay mesh failure' }, 500);
            if (id === 'alpha' && body.isovalue === state.deferCutoff) { state.held.push(() => json(res, mesh(id, body))); return; }
            return json(res, mesh(id, body));
          }
          if (pathname === '/api/native-tools') return json(res, { tools: [], diagnostics: [] });
          if (pathname === '/api/renderers/geometry') return json(res, { renderers: [] });
          return json(res, { detail: `Unexpected fixture route ${pathname}` }, 404);
        } catch (error) { if (!res.writableEnded) json(res, { detail: String(error) }, 500); }
      });
    } }] });
  await server.listen();
  const url = `http://127.0.0.1:${server.httpServer.address().port}/__orbital_overlay`;
  if (serve) { console.log(`ORBITAL_OVERLAY_FIXTURE_URL=${url}`); return; }
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1080 }, acceptDownloads: true }), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url);
    const workspace = page.locator('.volume-workspace'), select = workspace.getByLabel('Active density field', { exact: true });
    const save = workspace.getByRole('button', { name: 'Save view settings', exact: true });
    const imageExports = ['Export SVG with surface image', 'Export PNG', 'Export PNG 4x'].map(name => workspace.getByRole('button', { name, exact: true, includeHidden: true }));
    const svg = workspace.locator('#moleculeStructurePlot');
    const meta = async () => JSON.parse(await svg.locator('metadata[data-volume-scene]').textContent());
    const layerIds = async () => (await meta()).source.layers?.map(layer => layer.field.id).sort() ?? [];
    const check = id => workspace.getByRole('checkbox', { name: `Show ${fixtures[id].label} together`, exact: true });
    const load = async id => {
      await workspace.getByRole('tab', { name: 'Sources', exact: true }).click();
      await workspace.getByLabel('Imported field type', { exact: true }).selectOption('orbital');
      await workspace.getByLabel('Local cube path', { exact: true }).fill(id);
      await workspace.getByRole('button', { name: 'Load path', exact: true }).click();
      await wait(async () => await select.inputValue() === id && await save.isEnabled(), `Loaded ${id}`);
    };
    for (const id of ['alpha', 'beta', 'moved', 'reordered', 'units', 'third']) await load(id);
    await workspace.locator('.orbital-scene-controls summary').click();
    for (const id of ['moved', 'reordered', 'units']) assert.ok(await check(id).isDisabled(), `${id} cannot overlay incompatible sources`);
    assert.ok(await check('alpha').isEnabled()); assert.ok(await check('beta').isEnabled(), 'different sampled grid remains compatible in Cartesian coordinates');
    await check('alpha').check(); await check('beta').check();
    await wait(async () => (await layerIds()).join() === 'alpha,beta,third' && await save.isEnabled(), 'Three independent orbitals ready');
    assert.equal(await svg.getAttribute('data-volume-layer-count'), '3');
    let metadata = await meta();
    assert.equal(metadata.surfaces.length, 6);
    assert.equal(new Set(metadata.surfaces.map(surface => surface.id)).size, 6, 'distinct fields have distinct GPU mesh identities');
    assert.deepEqual(metadata.source.layers.map(layer => [layer.field.id, layer.field.source.channel, layer.field.source.orbital_index]).sort(), [['alpha', 'alpha', 0], ['beta', 'beta', 0], ['third', 'alpha', 1]]);
    assert.ok(metadata.source.layers.every(layer => layer.field.source.workbench_source.snapshot_id === 'fixture-snapshot'));
    assert.equal(await svg.locator('[data-volume-overlay-legend] circle').count(), 6);
    await check('third').uncheck();
    await wait(async () => (await layerIds()).join() === 'alpha,beta');
    assert.equal((await meta()).surfaces.filter(surface => surface.visible).length, 4, 'active surface may be hidden independently');
    await check('beta').uncheck();
    await wait(async () => (await layerIds()).join() === 'alpha');
    assert.equal(await svg.locator('[data-volume-overlay-legend] circle').count(), 2, 'one remaining overlay keeps wrapping-safe phase labels');
    await check('third').check(); await check('beta').check();
    await wait(async () => (await layerIds()).length === 3 && await save.isEnabled());

    const cutoff = workspace.getByLabel('Density isovalue', { exact: true });
    state.deferCutoff = .03;
    await cutoff.fill('.03');
    await wait(() => state.held.length === 1, 'Overlay request is in flight');
    assert.ok(await save.isDisabled(), 'exports wait for every selected layer');
    for (const button of imageExports) assert.ok(await button.isDisabled(), 'image export waits for all selected surfaces');
    await cutoff.fill('.04');
    await wait(async () => await save.isEnabled() && (await meta()).source.layers?.length === 3 && (await meta()).source.layers.every(layer => layer.isovalue === .04), 'Newest cutoff wins');
    for (const button of imageExports) assert.ok(await button.isEnabled(), 'image export resumes after every selected surface is ready');
    state.held.splice(0).forEach(release => release());
    await page.waitForTimeout(100);
    assert.ok((await meta()).source.layers.every(layer => layer.isovalue === .04), 'obsolete cutoff cannot replace the current scene');
    state.failCutoff = .05;
    await cutoff.fill('.05');
    await workspace.getByRole('alert').filter({ hasText: 'Synthetic overlay mesh failure' }).waitFor();
    assert.ok(await save.isDisabled(), 'failed selected layer blocks complete-scene settings export');
    for (const button of imageExports) assert.ok(await button.isDisabled(), 'failed selected layer blocks image export');
    assert.ok(!(await layerIds()).includes('alpha'), 'failed overlay is never relabelled as a successful surface');
    state.failCutoff = null;
    await cutoff.fill('.06');
    await wait(async () => await save.isEnabled() && (await layerIds()).length === 3);
    for (const button of imageExports) assert.ok(await button.isEnabled(), 'image export resumes after failed surface recovers');
    const download = page.waitForEvent('download'); await save.click();
    const item = await download, stream = await item.createReadStream(), chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    const settings = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    assert.deepEqual(settings.orbital_layers.map(layer => layer.field.id).sort(), ['alpha', 'beta', 'third']);
    assert.deepEqual(settings.molecule.volume.source.layers.map(layer => layer.field.id).sort(), ['alpha', 'beta', 'third'], 'molecule camera manifest preserves each source');
    assert.ok(settings.orbital_layers.every(layer => layer.isovalue === .06 && layer.field.source.workbench_source.snapshot_id === 'fixture-snapshot'), 'scene settings preserve actual cutoff and original field provenance');
    await workspace.locator('.molecule-tool-menu-export > summary').click();
    const svgDownload = page.waitForEvent('download');
    await workspace.getByRole('button', { name: 'Export SVG with surface image', exact: true }).click();
    const svgItem = await svgDownload, svgStream = await svgItem.createReadStream(), svgChunks = [];
    for await (const chunk of svgStream) svgChunks.push(chunk);
    const svgExport = await page.evaluate(text => {
      const document = new DOMParser().parseFromString(text, 'image/svg+xml');
      return { metadata: JSON.parse(document.querySelector('metadata[data-volume-scene]').textContent),
        legendCount: document.querySelectorAll('[data-volume-overlay-legend] circle').length,
        raster: document.querySelector('image[data-density-raster]')?.getAttribute('aria-label'),
        foreignObjects: document.querySelectorAll('foreignObject').length };
    }, Buffer.concat(svgChunks).toString('utf8'));
    assert.deepEqual(svgExport.metadata.source.layers.map(layer => layer.field.id).sort(), ['alpha', 'beta', 'third']);
    assert.equal(svgExport.legendCount, 6);
    assert.match(svgExport.raster, /alpha MO 0.*beta MO 0|beta MO 0.*alpha MO 0/);
    assert.equal(svgExport.foreignObjects, 0, 'portable exported SVG materializes the entire shared surface layer');
    await workspace.locator('.molecule-tool-menu-export > summary').click();

    await page.setViewportSize({ width: 390, height: 844 });
    await wait(async () => await check('alpha').isVisible());
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1), 'no document overflow at 390px');
    const legendBounds = await svg.locator('[data-volume-overlay-legend]').evaluate(node => { const b = node.getBBox(), box = node.ownerSVGElement.viewBox.baseVal; return { bottom: b.y + b.height + node.transform.baseVal.consolidate().matrix.f, height: box.height, width: b.width, viewportWidth: box.width }; });
    assert.ok(legendBounds.bottom <= legendBounds.height && legendBounds.width <= legendBounds.viewportWidth, 'all orbital phase keys fit inside SVG export bounds');
    assert.deepEqual(errors, []);
    console.log('PASS: simultaneous imported orbitals, source/channel identity, phase legends, active/extra visibility, geometry/unit rejection, stale cutoff and failure gating, settings export, and 390px layout.');
  } finally { for (const release of state.held.splice(0)) release(); await browser.close(); await server.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
