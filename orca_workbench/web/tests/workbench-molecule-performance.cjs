// Repeatable browser benchmark and interaction regression using synthetic data.
// No ORCA calculations or scientific figure exports are created by this test.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const output = path.resolve(__dirname, "../../../output/playwright/molecule-performance");
const label = (process.env.WORKBENCH_PERFORMANCE_LABEL || "current").replace(/[^a-z0-9_-]/gi, "-");
const counts = (process.env.WORKBENCH_PERFORMANCE_COUNTS || "1000,5000").split(",").map(Number);
const sampleMs = Number(process.env.WORKBENCH_PERFORMANCE_SAMPLE_MS || 3000);
const expectedRenderer = process.env.WORKBENCH_PERFORMANCE_EXPECT_RENDERER;
assert.ok(counts.every(count => Number.isInteger(count) && count >= 2));
assert.ok(Number.isFinite(sampleMs) && sampleMs >= 500);

function fixture(count) {
  const side = Math.ceil(Math.cbrt(count));
  const atoms = Array.from({ length: count }, (_, index) => {
    const layer = Math.floor(index / (side * side));
    const row = Math.floor(index / side) % side;
    const column = index % side;
    return {
      atom_index: index,
      element: index % 19 === 0 ? "O" : index % 13 === 0 ? "N" : "C",
      x: (row % 2 ? side - 1 - column : column) * 1.5,
      y: (layer % 2 ? side - 1 - row : row) * 1.5,
      z: layer * 1.5
    };
  });
  const modes = [6, 7].map((mode, modeIndex) => ({
    mode, "frequency_cm-1": 800 + modeIndex * 140, ir_intensity_km_mol: 20 - modeIndex * 4,
    displacements: atoms.map((_, index) => ({
      atom_index: index,
      dx: 0.12 + Math.sin(index * 0.37 + modeIndex) * 0.04,
      dy: Math.cos(index * 0.23 + modeIndex) * 0.065,
      dz: Math.sin(index * 0.13 + modeIndex) * 0.04
    }))
  }));
  return {
    geometry: { cartesian_coordinates: atoms },
    vibrations: { modes, n_modes: 2, imaginary_modes: [], near_zero_modes: [] },
    mayer: { bond_orders: atoms.slice(1).map((atom, index) => ({
      atom_i: index, atom_j: index + 1,
      symbol_i: atoms[index].element, symbol_j: atom.element, bond_order: 1
    })) }
  };
}

async function mockApi(page, count) {
  const properties = fixture(count);
  const job = { id: "performance", batch_id: "fixture", name: `synthetic-${count}-atoms.out`,
    path: `/fixture/synthetic-${count}-atoms.out`, status: "parsed", warnings: [], output_paths: [] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Synthetic molecular performance fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
    else if (pathname.endsWith("/provenance")) body = { text: "Synthetic browser regression fixture", warnings: [] };
    else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
}

async function centerViewer(viewer) {
  await viewer.evaluate(element => element.scrollIntoView({ block: "center", inline: "nearest" }));
  await viewer.page().waitForTimeout(120);
}

async function sceneCounts(viewer) {
  return viewer.evaluate(svg => ({
    renderer: svg.getAttribute("data-renderer") || "svg",
    svgDescendants: svg.querySelectorAll("*").length,
    smilTimelines: svg.querySelectorAll("animate, animateTransform, animateMotion").length,
    svgAtomGroups: svg.querySelectorAll(".molecule-atom").length,
    svgBondGroups: svg.querySelectorAll(".molecule-bond-group").length,
    canvasCount: svg.querySelectorAll("canvas").length,
    canvasRenderedAtoms: Number(svg.querySelector(".molecule-canvas-layer canvas")?.getAttribute("data-rendered-atoms") || 0),
    visibleAtomCount: Number(svg.getAttribute("data-visible-atom-count") || svg.querySelectorAll(".molecule-atom").length),
    visibleBondCount: Number(svg.getAttribute("data-visible-bond-count") || svg.querySelectorAll(".molecule-bond-group").length),
    animation: svg.getAttribute("data-mode-animation"),
    bondAnimation: svg.getAttribute("data-mode-bond-animation"),
    animationVectorCount: Number(svg.getAttribute("data-mode-animation-vector-count") || 0)
  }));
}

async function measure(page, cdp, duration) {
  const before = await cdp.send("Performance.getMetrics");
  const frames = await page.evaluate(ms => new Promise(resolve => {
    const start = performance.now();
    const canvas = document.querySelector(".vibration-molecule-mode-panel .molecule-canvas-layer canvas");
    const paintStart = canvas?.getAttribute("data-rendered-frames");
    const intervals = [];
    let last = null, request = 0;
    const frame = now => {
      if (last !== null) intervals.push(now - last);
      last = now;
      request = requestAnimationFrame(frame);
    };
    request = requestAnimationFrame(frame);
    setTimeout(() => {
      cancelAnimationFrame(request);
      const elapsedMs = performance.now() - start;
      const sorted = intervals.slice().sort((a, b) => a - b);
      const percentile = q => sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : null;
      const paintEnd = canvas?.getAttribute("data-rendered-frames");
      const canvasDraws = paintStart != null && paintEnd != null ? Number(paintEnd) - Number(paintStart) : null;
      resolve({ elapsedMs, frames: intervals.length + Number(last !== null), meanIntervalMs: intervals.length ? intervals.reduce((a, b) => a + b, 0) / intervals.length : null,
        medianIntervalMs: percentile(0.5), p95IntervalMs: percentile(0.95), maxIntervalMs: percentile(1),
        intervalsOver50ms: intervals.filter(interval => interval > 50).length,
        canvasDraws, canvasDrawsPerSecond: canvasDraws === null ? null : canvasDraws / (elapsedMs / 1000) });
    }, ms);
  }), duration);
  const after = await cdp.send("Performance.getMetrics");
  const metric = (snapshot, name) => snapshot.metrics.find(item => item.name === name)?.value ?? 0;
  const taskSeconds = metric(after, "TaskDuration") - metric(before, "TaskDuration");
  return { ...frames, taskSeconds, taskBusyFraction: taskSeconds / (frames.elapsedMs / 1000),
    scriptSeconds: metric(after, "ScriptDuration") - metric(before, "ScriptDuration"),
    layoutSeconds: metric(after, "LayoutDuration") - metric(before, "LayoutDuration"),
    heapUsedBytes: metric(after, "JSHeapUsedSize") };
}

async function checkMotion(page, viewer, renderer) {
  await centerViewer(viewer);
  if (renderer === "canvas") {
    const canvas = viewer.locator(".molecule-canvas-layer canvas");
    const before = await canvas.evaluate(element => element.toDataURL());
    await page.waitForTimeout(180);
    const after = await canvas.evaluate(element => element.toDataURL());
    assert.notEqual(after, before, "Canvas bitmap changes while mode animation plays");
    return { observed: true, method: "Canvas bitmap comparison" };
  } else {
    const read = () => viewer.evaluate(svg => ({
      clock: svg.getCurrentTime(), paused: svg.animationsPaused(),
      points: [...svg.querySelectorAll(".molecule-mode-animated-atom")].slice(0, 8).map(element => {
        const matrix = element.getCTM(); return [matrix.e, matrix.f];
      })
    }));
    const before = await read();
    let after = before;
    for (let attempt = 0; attempt < 5; attempt++) {
      await page.waitForTimeout(250);
      after = await read();
      if (JSON.stringify(before.points) !== JSON.stringify(after.points)) break;
    }
    // Preserve baseline observations even if an old browser/SVG path stalls;
    // the report explicitly distinguishes its requested state from observed motion.
    return { observed: JSON.stringify(before.points) !== JSON.stringify(after.points),
      method: "SVG CTM sampling", before, after };
  }
}

async function interactions(page, viewer, renderer, count) {
  const result = {};
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  assert.equal(await viewer.getAttribute("data-mode-animation"), "paused");
  await centerViewer(viewer);
  if (renderer === "canvas") {
    const before = await viewer.locator(".molecule-canvas-layer canvas").evaluate(element => element.toDataURL());
    await page.waitForTimeout(150);
    assert.equal(await viewer.locator(".molecule-canvas-layer canvas").evaluate(element => element.toDataURL()), before, "Paused Canvas stays still");
  }
  const box = await viewer.boundingBox();
  const initialRotation = await viewer.getAttribute("data-rotation-y");
  await page.mouse.move(box.x + box.width * 0.96, box.y + box.height * 0.88);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.84, box.y + box.height * 0.76, { steps: 6 });
  await page.mouse.up();
  const rotated = await viewer.getAttribute("data-rotation-y");
  assert.notEqual(rotated, initialRotation, "Pointer drag rotates the large molecular scene");
  result.rotation = true;
  const handle = await viewer.elementHandle();
  await page.getByLabel("Vibrational normal mode", { exact: true }).selectOption("7");
  assert.equal(await viewer.getAttribute("data-rotation-y"), rotated, "Mode switch preserves camera rotation");
  assert.equal(await handle.evaluate(element => element.isConnected), true, "Mode switch keeps the same viewer");
  assert.equal(await viewer.getAttribute("data-mode-label"), "Mode 7");
  result.modeSwitchPreservesCamera = true;
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByLabel("Animate bond endpoints", { exact: true }).uncheck();
  assert.equal(await viewer.getAttribute("data-mode-bond-animation"), "paused");
  await page.getByLabel("Animate bond endpoints", { exact: true }).check();
  assert.equal(await viewer.getAttribute("data-mode-bond-animation"), "running");
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  result.playPauseAndBondToggle = true;
  await centerViewer(viewer);
  if (renderer === "canvas") {
    const canvas = viewer.locator(".molecule-canvas-layer canvas");
    await canvas.focus();
    await canvas.press("End");
    assert.match(await canvas.getAttribute("aria-label"), new RegExp(`Atom ${count - 1}-`));
    await canvas.press("Enter");
    assert.equal(await viewer.locator(".molecule-atom.inspected").count(), 1, "Canvas keyboard picking retains last atom");
    result.lastAtomKeyboardPick = true;
    const ring = viewer.locator(".molecule-atom.inspected .molecule-local-env-ring");
    const point = await ring.evaluate(element => {
      const point = new DOMPoint(Number(element.getAttribute("cx")), Number(element.getAttribute("cy"))).matrixTransform(element.getScreenCTM());
      return { x: point.x, y: point.y };
    });
    await page.mouse.move(point.x, point.y);
    const pointerLabel = await canvas.getAttribute("title");
    assert.match(pointerLabel || "", /^\d+-[A-Z]/, "Canvas hover identifies the painted atom under the pointer");
    const pointerRow = Number(pointerLabel.match(/^(\d+)-/)[1]) + 1;
    const selectedRow = Number(await viewer.locator(".molecule-atom.inspected").getAttribute("data-atom-row"));
    await page.mouse.click(point.x, point.y);
    // The keyboard can inspect an occluded atom. Pointer picking must select the
    // frontmost painted atom; therefore its first click may select another atom.
    const picked = await viewer.locator(".molecule-atom.inspected").count();
    assert.equal(picked, selectedRow === pointerRow ? 0 : 1);
    if (picked) assert.equal(Number(await viewer.locator(".molecule-atom.inspected").getAttribute("data-atom-row")), pointerRow, "Pointer selection matches the ORCA identity under the pointer");
    await page.mouse.click(point.x, point.y);
    assert.equal(await viewer.locator(".molecule-atom.inspected").count(), 1 - picked, "Repeated pointer picking toggles the frontmost atom");
    if (picked === 1) {
      await page.mouse.click(point.x, point.y);
      assert.equal(await viewer.locator(".molecule-atom.inspected").count(), 1, "Canvas pointer picking selects the frontmost atom again");
    }
    result.pointerPick = true;
    result.pointerAtom = pointerLabel;
  } else result.picking = "Baseline SVG; Canvas-specific picking checks omitted";
  return result;
}

async function runCase(browser, url, count, onProgress) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  page.setDefaultTimeout(120000);
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  await mockApi(page, count);
  const cdp = await context.newCDPSession(page);
  await cdp.send("Performance.enable");
  const result = { atoms: count };
  const checkpoint = stage => {
    result.stage = stage;
    onProgress(result);
    console.log(`${label} ${count}: ${stage}`);
  };
  const watchdog = setTimeout(() => context.close().catch(() => {}), Number(process.env.WORKBENCH_PERFORMANCE_CASE_TIMEOUT_MS || 180000));
  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    const start = performance.now();
    await page.getByRole("button", { name: "Vibrations", exact: true }).click();
    const viewer = page.locator(".vibration-molecule-mode-panel #moleculeStructurePlot");
    await viewer.waitFor();
    if (await viewer.locator(".molecule-canvas-layer canvas").count()) {
      await page.waitForFunction(expected => Number(document.querySelector(".vibration-molecule-mode-panel .molecule-canvas-layer canvas")?.dataset.renderedAtoms) === expected, count);
    } else assert.equal(await viewer.locator(".molecule-atom").count(), count, "Every source atom is present");
    result.openViewerMs = performance.now() - start;
    await centerViewer(viewer);
    result.scene = await sceneCounts(viewer);
    checkpoint("scene-open");
    if (expectedRenderer) assert.equal(result.scene.renderer, expectedRenderer);
    assert.equal(result.scene.visibleAtomCount, count, "No large-system atom truncation");
    assert.equal(result.scene.animation, "running");
    assert.equal(result.scene.bondAnimation, "running");
    assert.ok(result.scene.animationVectorCount > count * 0.95, "Varying displacement vectors remain active");
    if (result.scene.renderer === "canvas") {
      assert.equal(result.scene.canvasRenderedAtoms, count, "Canvas paints all atoms");
      assert.equal(result.scene.smilTimelines, 0, "Large unselected scene uses a single Canvas animation clock");
      assert.ok(result.scene.svgDescendants < 100, "Geometry no longer creates one SVG subtree per atom or bond");
    }
    result.motion = await checkMotion(page, viewer, result.scene.renderer);
    checkpoint("motion-checked");
    await page.mouse.move(5, 5);
    await page.waitForTimeout(600);
    result.running = await measure(page, cdp, sampleMs);
    checkpoint("running-measured");
    result.screenshot = `${label}-${count}-atoms.png`;
    await page.screenshot({ path: path.join(output, result.screenshot), fullPage: false });
    result.interactions = await interactions(page, viewer, result.scene.renderer, count);
    checkpoint("interactions-checked");
    await centerViewer(viewer);
    result.paused = await measure(page, cdp, Math.min(sampleMs, 1000));
    assert.deepEqual(errors, [], "No browser exceptions");
    result.status = "passed";
    return result;
  } catch (error) {
    result.status = "failed";
    result.error = String(error.stack || error);
    result.pageErrors = errors;
    await page.screenshot({ path: path.join(output, `${label}-${count}-failure.png`), fullPage: false }).catch(() => {});
    return result;
  } finally {
    clearTimeout(watchdog);
    await cdp.detach().catch(() => {});
    await context.close().catch(() => {});
  }
}

async function main() {
  fs.mkdirSync(output, { recursive: true });
  let server, browser;
  try {
    let url = process.env.WORKBENCH_PERFORMANCE_URL;
    if (!url) {
      const { createServer } = await import("vite");
      server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen();
      url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    const report = { label, url, browser: browser.version(), recordedAt: new Date().toISOString(), sampleMs,
      viewport: { width: 1440, height: 1100, deviceScaleFactor: 1 },
      caveat: "Synthetic browser workload on this machine; RAF cadence is not a GPU throughput claim. Main-thread TaskDuration includes all page work during the sample. Compare identical browser, fixture, viewport and duration.", cases: [] };
    for (const count of counts) {
      console.log(`Benchmarking ${label}: ${count} atoms`);
      const result = await runCase(browser, url, count, partial => {
        const index = report.cases.findIndex(item => item.atoms === count);
        if (index < 0) report.cases.push(partial);
        else report.cases[index] = partial;
        fs.writeFileSync(path.join(output, `${label}.json`), JSON.stringify(report, null, 2));
      });
      const index = report.cases.findIndex(item => item.atoms === count);
      if (index < 0) report.cases.push(result);
      else report.cases[index] = result;
      fs.writeFileSync(path.join(output, `${label}.json`), JSON.stringify(report, null, 2));
      console.log(JSON.stringify(result, null, 2));
    }
    assert.ok(report.cases.every(item => item.status === "passed"), "Molecular performance interaction regressions failed; inspect the saved JSON report");
    console.log(`PASS: ${counts.join("/")}-atom rendering, mode controls, camera persistence and browser performance observations.`);
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
