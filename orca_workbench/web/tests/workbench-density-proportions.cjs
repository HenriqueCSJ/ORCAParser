// Molecular display sizing regression. All coordinates and meshes below are
// fabricated software fixtures, not retained calculations or scientific figures.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const webRoot = path.resolve(__dirname, '..');
const cache = new Map();

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const code = ts.transpileModule(fs.readFileSync(absolute, 'utf8'), {
    fileName: absolute,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  const localRequire = name => {
    if (!name.startsWith('.')) return require(name);
    const dependency = path.resolve(path.dirname(absolute), name);
    return name.endsWith('.json') ? require(dependency)
      : loadModule(fs.existsSync(`${dependency}.ts`) ? `${dependency}.ts` : `${dependency}.tsx`);
  };
  vm.runInThisContext(`(function(require,module,exports){${code}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const atom = (row, x, y = 0, z = 0) => ({ row, symbol: 'C', label: `fixture-${row}`, x, y, z, xAng: x, yAng: y, zAng: z });
const chain = Array.from({ length: 5 }, (_, index) => atom(index + 1, (index - 2) * 1.4));
const corners = extent => Array.from({ length: 8 }, (_, index) => atom(-index - 1,
  (index & 1 ? 1 : -1) * extent, (index & 2 ? 1 : -1) * extent, (index & 4 ? 1 : -1) * extent));
const close = (actual, expected, label) => assert.ok(Math.abs(actual - expected) < 1e-9 * Math.max(1, Math.abs(expected)), `${label}: ${actual} != ${expected}`);
function lines(nodes) {
  return (Array.isArray(nodes) ? nodes : [nodes]).flatMap(node => !node || typeof node !== 'object' ? []
    : [...(node.type === 'line' ? [node.props] : []), ...lines(node.props?.children)]);
}

function regression() {
  const { projectMoleculeAtoms } = loadModule(path.join(webRoot, 'src/modules/moleculeSceneProjection.ts'));
  const { moleculeAtomRadius } = loadModule(path.join(webRoot, 'src/modules/moleculeViewerModel.ts'));
  const { renderMoleculeBondSegments } = loadModule(path.join(webRoot, 'src/modules/moleculeRenderPrimitives.tsx'));
  const referenceRadius = moleculeAtomRadius('C', 'ball-stick', 'auto') / 50;
  const cases = [
    { extent: 4, width: 720, height: 580, zoom: 1 },
    { extent: 15, width: 720, height: 580, zoom: 1 },
    { extent: 25, width: 720, height: 580, zoom: 1 },
    { extent: 15, width: 390, height: 420, zoom: 1 },
    { extent: 15, width: 1360, height: 860, zoom: 1 },
    { extent: 15, width: 720, height: 580, zoom: .65 },
    { extent: 15, width: 720, height: 580, zoom: 1.8 }
  ];
  let expectedBondRatios;
  for (const entry of cases) {
    const args = [chain, 'xy', entry.width, entry.height, undefined, 'ball-stick', entry.zoom, null, 'auto', corners(entry.extent)];
    const screen = projectMoleculeAtoms(...args);
    const explicitScreen = projectMoleculeAtoms(...args, false);
    const molecular = projectMoleculeAtoms(...args, true);
    assert.deepEqual(explicitScreen, screen, 'existing non-density projection remains the default');
    assert.deepEqual(molecular.map(({ x, y, depth }) => ({ x, y, depth })), screen.map(({ x, y, depth }) => ({ x, y, depth })), 'sizing does not change coordinates or camera fit');
    const distance = Math.hypot(molecular[1].x - molecular[0].x, molecular[1].y - molecular[0].y);
    for (const point of molecular) {
      close(point.radius / distance, referenceRadius / 1.4, 'atom-to-bond proportion independent of fit, viewport and zoom');
      close(point.displayScale, distance / 1.4 / 50, 'display scale follows the same Cartesian projection');
      assert.ok(point.radius * 2 < distance, 'ordinary bonded carbon spheres leave a visible bond');
    }
    const bond = { from: chain[0], to: chain[1], distanceAng: 1.4, source: 'parser', bondOrder: 2 };
    const rendered = lines(renderMoleculeBondSegments(bond, molecular[0], molecular[1], true, 'multiplicity', 'ball-stick', { min: 0, span: 1 }));
    const visible = rendered.filter(line => /(?:^|\s)molecule-bond(?:\s|$)/.test(line.className));
    assert.equal(visible.length, 2, 'both double-bond lines remain present');
    const ratios = rendered.map(line => [line.className, line.strokeWidth / distance]);
    ratios.push(['multiplicity-separation', Math.abs(visible[0].y1 - visible[1].y1) / distance]);
    if (!expectedBondRatios) expectedBondRatios = ratios;
    else ratios.forEach(([kind, ratio], index) => {
      assert.equal(kind, expectedBondRatios[index][0]);
      close(ratio, expectedBondRatios[index][1], `shared SVG/Canvas ${kind} scales with fitted molecule`);
    });
  }
  const depthChain = chain.map((point, index) => ({ ...point, z: index * .4, zAng: index * .4 }));
  const depthMolecular = projectMoleculeAtoms(depthChain, 'xy', 720, 580, undefined, 'ball-stick', 1, null, 'auto', corners(10), true);
  assert.ok(depthMolecular.every(point => point.radius === depthMolecular[0].radius), 'orthographic molecular radii do not change with atom depth');
  const legacy = projectMoleculeAtoms(chain, 'xy', 720, 580);
  close(legacy[0].radius, moleculeAtomRadius('C', 'ball-stick', 'auto') * .86, 'legacy geometry-view radius is unchanged');
  assert.ok(legacy.every(point => point.displayScale === undefined || point.displayScale === 1), 'legacy bonds retain their existing display scale');
  console.log('Density proportions regression passed: atoms and shared bonds keep proportions across surface extents, viewports and zoom; ordinary geometry defaults remain unchanged.');
}

async function serve() {
  const { createServer } = await import('vite');
  const fixtureAtoms = Array.from({ length: 12 }, (_, index) => ({ atomic_number: 6, x: (index - 5.5) * 1.4, y: (index % 2 ? .35 : -.35), z: 0 }));
  const metadata = id => ({ id, label: `${id} fabricated density display fixture`, kind: 'electron', units: 'bohr^-3',
    shape: [8, 8, 8], origin_angstrom: [-25, -25, -25], axes_angstrom: [[50 / 7, 0, 0], [0, 50 / 7, 0], [0, 0, 50 / 7]],
    atoms: fixtureAtoms, min: 0, max: 1, integral: 0, voxel_volume: 1, suggested_isovalue: .02,
    warnings: ['Fabricated software fixture; no physical interpretation.'], source: { type: 'synthetic UI fixture' } });
  const encoded = array => Buffer.from(array.buffer, array.byteOffset, array.byteLength).toString('base64');
  const mesh = (id, settings) => {
    const extent = id === 'wide' ? 25 : 10;
    return { id, step_size: settings.step_size, requested_isovalue: settings.isovalue, warnings: [], meshes: [{ level: settings.isovalue,
      positions: encoded(new Float32Array([-extent, -3, -1, extent, -3, -1, 0, -3, 3, -extent, 3, -1, 0, 3, 3, extent, 3, -1])),
      normals: encoded(new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0])), indices: encoded(new Uint32Array([0, 1, 2, 3, 4, 5])) }] };
  };
  const html = `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
    import React from '/node_modules/.vite/deps/react.js'; import ReactDOM from '/node_modules/.vite/deps/react-dom_client.js';
    import {VolumeWorkspace} from '/src/modules/VolumeWorkspace.tsx'; import '/src/styles.css'; import '/src/workbenchTheme.css';
    ReactDOM.createRoot(document.getElementById('root')).render(React.createElement('main',{className:'analysis-stage',style:{height:'100vh'}},
      React.createElement('p',{style:{padding:'10px',margin:0}},'Software fixture only: fabricated carbon chain and triangles. Import compact or wide to compare fit bounds; no scientific data.'),
      React.createElement(VolumeWorkspace,{})));
    </script></body></html>`;
  const json = (res, body, status = 200) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
  const server = await createServer({ root: webRoot, optimizeDeps: { include: ['react', 'react-dom/client', 'three'] },
    server: { host: '127.0.0.1', port: 0 }, plugins: [{ name: 'density-proportions-fixture', configureServer(vite) {
      vite.middlewares.use(async (req, res, next) => {
        const pathname = new URL(req.url, 'http://fixture').pathname;
        if (pathname === '/__density_proportions') { res.setHeader('Content-Type', 'text/html'); res.end(await vite.transformIndexHtml(pathname, html)); return; }
        if (!pathname.startsWith('/api/')) return next();
        try {
          let text = ''; for await (const chunk of req) text += chunk;
          const body = text ? JSON.parse(text) : {};
          if (pathname === '/api/volumes/load') {
            const id = (body.path ?? '').split(/[\\/]/).pop().replace(/\.cube$/, '');
            return ['compact', 'wide'].includes(id) ? json(res, metadata(id)) : json(res, { detail: 'Use compact or wide as the fabricated fixture path.' }, 422);
          }
          const match = pathname.match(/^\/api\/volumes\/(compact|wide)\/mesh$/);
          if (match) return json(res, mesh(match[1], body));
          if (pathname === '/api/native-tools') return json(res, { tools: [], diagnostics: [] });
          if (pathname === '/api/renderers/geometry') return json(res, { renderers: [] });
          return json(res, { detail: `Unexpected fixture route ${pathname}` }, 404);
        } catch (error) { if (!res.writableEnded) json(res, { detail: String(error) }, 500); }
      });
    } }] });
  await server.listen();
  console.log(`DENSITY_PROPORTIONS_FIXTURE_URL=http://127.0.0.1:${server.httpServer.address().port}/__density_proportions`);
}

if (process.argv.includes('--serve')) serve().catch(error => { console.error(error); process.exitCode = 1; });
else regression();
