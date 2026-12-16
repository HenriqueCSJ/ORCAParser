// Bounded before/after benchmark: real pointer input, synthetic geometry, no exports.
// Baseline source is read from Git, never checked out over the working tree.
const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const { execFileSync } = require('node:child_process');
const { chromium } = require('playwright');
const root = path.resolve(__dirname, '..'), repository = path.resolve(root, '../..');
const output = path.resolve(root, '../../output/playwright/molecule-drag-benchmark');
const reportPath = path.join(output, 'report.json');
const variants = (process.env.WORKBENCH_DRAG_VARIANTS || 'baseline,current').split(',');
const baselineRef = process.env.WORKBENCH_DRAG_BASELINE || 'HEAD';
assert.ok(variants.every(variant => ['baseline', 'current'].includes(variant)));
const fixtureSource = fs.readFileSync(path.join(__dirname, 'workbench-molecule-interaction-ui.cjs'), 'utf8');
const fixtureHtml = vm.runInThisContext(`(${fixtureSource.slice(fixtureSource.indexOf('function fixtureHtml('), fixtureSource.indexOf('\nasync function settle(')).trim()})`);
const baselineFiles = ['MoleculeViewer.tsx', 'MoleculeViewerScene.tsx', 'MoleculeViewerControls.tsx', 'MoleculeCanvasLayer.tsx', 'MoleculeVolumeLayer.tsx', 'moleculeSceneProjection.ts', 'moleculeViewerMath.ts'];
const cases = [{ name: 'svg', count: 126, renderer: 'svg' }, { name: 'canvas', count: 1000, renderer: 'canvas' }, { name: 'volume', count: 126, renderer: 'webgl-volume' }];
const percentile = (values, q) => { const sorted = values.slice().sort((a, b) => a - b); return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] ?? null; };
const summary = values => ({ count: values.length, median: percentile(values, .5), p95: percentile(values, .95), max: values.length ? Math.max(...values) : null });
const metrics = async session => Object.fromEntries((await session.send('Performance.getMetrics')).metrics.map(item => [item.name, item.value]));

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const { createServer } = await import('vite');
  const browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || 'msedge', headless: true });
  const report = variants.length === 1 && fs.existsSync(reportPath) ? JSON.parse(fs.readFileSync(reportPath, 'utf8')) : { recordedAt: new Date().toISOString(), baselineCommit: execFileSync('git', ['rev-parse', baselineRef], { cwd: repository, encoding: 'utf8' }).trim(), browser: browser.version(), notes: 'Headless local measurements; eventToCommit measures DOM/Canvas draw mutation after latest pointer input, not physical display latency or completed GPU work. RAF intervals describe this headless environment, not monitor presentation. Same full-controls fixture and current CSS; baseline seven viewer source modules loaded from the recorded Git commit. Three repeats per case. No frame-rate target asserted.', cases: [] };
  if (process.env.WORKBENCH_DRAG_BASELINE) report.baselineCommit = execFileSync('git', ['rev-parse', baselineRef], { cwd: repository, encoding: 'utf8' }).trim();
  try {
    for (const variant of variants) {
      report.cases = report.cases.filter(item => item.variant !== variant);
      const sources = new Map(variant === 'baseline' ? baselineFiles.map(file => [path.join(root, 'src/modules', file).replace(/\\/g, '/'), execFileSync('git', ['show', `${report.baselineCommit}:orca_workbench/web/src/modules/${file}`], { cwd: repository, encoding: 'utf8', maxBuffer: 5_000_000 })]) : []);
      const server = await createServer({ root, cacheDir: `node_modules/.vite-drag-benchmark-${variant}`, optimizeDeps: { include: ['react', 'react-dom/client', 'three'] }, server: { host: '127.0.0.1', port: 0 }, plugins: [{
        name: 'molecule-drag-benchmark', enforce: 'pre',
        load(id) { return sources.get(id.split('?')[0]) ?? null; },
        configureServer(server) { server.middlewares.use(async (req, res, next) => {
          if (!req.url.startsWith('/__drag_benchmark/')) return next();
          const testCase = cases.find(item => req.url.split('/').pop() === item.name); if (!testCase) return next();
          const html = fixtureHtml(testCase).replaceAll('/node_modules/.vite/deps/', `/node_modules/.vite-drag-benchmark-${variant}/deps/`);
          res.setHeader('Content-Type', 'text/html'); res.end(await server.transformIndexHtml(req.url, html));
        }); }
      }] });
      await server.listen();
      const url = `http://127.0.0.1:${server.httpServer.address().port}`;
      try {
        for (const testCase of cases) {
          const context = await browser.newContext({ viewport: { width: 1200, height: 1040 } });
          const page = await context.newPage(), session = await context.newCDPSession(page), errors = [];
          page.on('pageerror', error => errors.push(error.message)); await session.send('Performance.enable');
          const result = { variant, name: testCase.name, atomCount: testCase.count, measuredAt: new Date().toISOString(), repeats: [] };
          try {
            for (let repeat = 0; repeat < 3; repeat++) {
              await page.goto(`${url}/__drag_benchmark/${testCase.name}`);
              const viewer = page.locator('#moleculeStructurePlot'); await viewer.waitFor(); await viewer.scrollIntoViewIfNeeded();
              await page.waitForFunction(renderer => document.querySelector('#moleculeStructurePlot')?.dataset.renderer === renderer, testCase.renderer);
              if (testCase.renderer !== 'svg') await page.waitForFunction(count => Number(document.querySelector('#moleculeStructurePlot canvas')?.dataset.renderedAtoms) === count, testCase.count);
              await page.waitForTimeout(150);
              const start = await viewer.evaluate(svg => { const box = svg.viewBox.baseVal, p = new DOMPoint(box.x + box.width * .9, box.y + box.height * .82).matrixTransform(svg.getScreenCTM()); return { x: p.x, y: p.y }; });
              await page.mouse.move(start.x, start.y); await page.mouse.down();
              await page.evaluate(() => {
                const svg = document.querySelector('#moleculeStructurePlot'), state = { intervals: [], commits: [], inputCount: 0, drawCount: 0, lastInput: null, lastFrame: null, active: true };
                const move = event => { if (event.buttons) { state.inputCount++; state.lastInput = performance.now(); } };
                document.addEventListener('pointermove', move, true);
                const observer = new MutationObserver(records => {
                  if (records.some(record => record.attributeName === 'data-rendered-frames' || (record.target.classList.contains('molecule-atom-core') && ['cx', 'cy'].includes(record.attributeName)))) {
                    state.drawCount++;
                    if (state.lastInput !== null) { state.commits.push(performance.now() - state.lastInput); state.lastInput = null; }
                  }
                }); observer.observe(svg, { subtree: true, attributes: true });
                const frame = now => { if (!state.active) return; if (state.lastFrame !== null) state.intervals.push(now - state.lastFrame); state.lastFrame = now; requestAnimationFrame(frame); }; requestAnimationFrame(frame);
                window.finishDragBenchmark = () => { state.active = false; observer.disconnect(); document.removeEventListener('pointermove', move, true); return state; };
              });
              const before = await metrics(session), started = performance.now();
              for (let step = 1; step <= 48; step++) {
                await page.mouse.move(start.x - step * 3, start.y + Math.sin(step / 8) * 25);
                await new Promise(resolve => setTimeout(resolve, 12));
              }
              await page.mouse.up();
              await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
              const durationMs = performance.now() - started, after = await metrics(session), sample = await page.evaluate(() => window.finishDragBenchmark());
              assert.ok(sample.drawCount > 10 && sample.inputCount > 30, `${variant}/${testCase.name}: actual camera drawing occurred`);
              const measured = { durationMs, pointerEvents: sample.inputCount, drawCommits: sample.drawCount, frameIntervalMs: summary(sample.intervals), eventToCommitMs: summary(sample.commits), taskMs: (after.TaskDuration - before.TaskDuration) * 1000, scriptMs: (after.ScriptDuration - before.ScriptDuration) * 1000, layoutMs: (after.LayoutDuration - before.LayoutDuration) * 1000, styleMs: (after.RecalcStyleDuration - before.RecalcStyleDuration) * 1000 };
              result.repeats.push(measured);
              console.log(JSON.stringify({ variant, case: testCase.name, repeat: repeat + 1, taskMs: Math.round(measured.taskMs), scriptMs: Math.round(measured.scriptMs), frameP95: measured.frameIntervalMs.p95, eventP95: measured.eventToCommitMs.p95 }));
            }
            assert.deepEqual(errors, []);
            report.cases.push(result); fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
          } finally { await context.close(); }
        }
      } finally { await server.close(); }
    }
  } finally { await browser.close(); }
  console.log(`Report: ${path.join(output, 'report.json')}`);
})().catch(error => { console.error(error); process.exitCode = 1; });
