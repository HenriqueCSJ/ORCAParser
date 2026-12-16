// Synthetic vibration workflow regression; temporary downloads only, no scientific artifacts.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

async function downloadText(page, action) {
  const pending = page.waitForEvent("download"); await action();
  const stream = await (await pending).createReadStream(); const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

async function run(browser, url) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 }, acceptDownloads: true });
  const page = await context.newPage(); const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  const atoms = Array.from({ length: 126 }, (_, i) => ({ element: "C", x: (i % 14) * 1.5, y: Math.floor(i / 14) * 1.5, z: Math.sin(i) * 0.3 }));
  const modes = [6, 7, 8].map(mode => ({ mode, "frequency_cm-1": 600 + mode * 30, ir_intensity_km_mol: 10 - mode,
    ...(mode === 8 ? {} : { displacements: atoms.map((_, i) => ({ atom_index: i, dx: 0.1, dy: 0, dz: 0 })) }) }));
  const properties = {
    geometry: { cartesian_coordinates: atoms },
    vibrations: { modes, n_modes: 3, imaginary_modes: [], near_zero_modes: [],
      thermochemistry: { temperature_K: 298.15, pressure: { value: 1, unit: "atm" }, quasi_rrho: false,
        ...Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`term_${i}_Eh`, -10 + i / 100])),
        components: { entropy: { value: 24.5, unit: "J/mol/K" }, assumption: "nested-tail-assumption" } } }
  };
  const jobs = ["vibration", "ambiguous"].map(id => ({ id, batch_id: "fixture", name: `${id}.out`, path: `/fixture/${id}.out`, status: "parsed", warnings: [], output_paths: [] }));
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname; let body;
    if (pathname === "/api/health") body = { ok: true, name: "Vibration fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(job => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = { id: "fixture", status: "finished", jobs };
    else if (/\/properties$/.test(pathname)) {
      const data = pathname.includes("/ambiguous/") ? { ...properties, geometry: { ...properties.geometry, alternative_coordinates: atoms.map(atom => ({ ...atom, z: atom.z + 1 })) } } : properties;
      body = { property_keys: Object.keys(data), properties: data };
    } else if (/\/provenance$/.test(pathname)) body = { text: "Synthetic fixture", warnings: [] };
    else if (/\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else throw new Error(`Unexpected request ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Vibrations", exact: true }).click();
    const viewer = page.locator(".vibration-molecule-mode-panel #moleculeStructurePlot");
    await viewer.waitFor();
    assert.match(await page.locator("[data-geometry-association]").getAttribute("data-geometry-association"), /unverified/);
    assert.equal(await page.getByLabel("Show normal-mode vectors", { exact: true }).isEnabled(), true, "large-system vectors remain controllable");
    assert.equal(await page.getByLabel("Animate bond endpoints", { exact: true }).isEnabled(), true, "large-system bond animation remains controllable");
    assert.equal(await viewer.getAttribute("data-mode-animation-vector-count"), "126");
    assert.equal(await viewer.getAttribute("data-mode-animation"), "running", "126-atom animation must not be silently disabled");
    assert.equal(await viewer.getAttribute("data-mode-bond-animation"), "running", "bond animation follows its user toggle");
    assert.equal(await viewer.getAttribute("data-renderer"), "canvas");
    await viewer.scrollIntoViewIfNeeded();
    assert.equal(await viewer.locator(".molecule-canvas-layer canvas").getAttribute("data-rendered-atoms"), "126");
    const transform = await viewer.locator(".molecule-canvas-layer canvas").evaluate(element => element.toDataURL());
    await page.waitForFunction(initial => {
      const current = document.querySelector(".vibration-molecule-mode-panel canvas");
      return current && current.toDataURL() !== initial;
    }, transform);
    await page.getByLabel("Animate bond endpoints", { exact: true }).uncheck();
    assert.equal(await viewer.getAttribute("data-mode-bond-animation"), "paused");
    await page.getByLabel("Animate bond endpoints", { exact: true }).check();
    assert.equal(await viewer.getAttribute("data-mode-bond-animation"), "running");
    const vectorExport = await page.evaluate(async () => {
      const { serializeSvgElementForExport } = await import("/src/modules/workbenchSvgExport.ts");
      const svg = document.querySelector(".vibration-molecule-mode-panel #moleculeStructurePlot");
      const source = serializeSvgElementForExport(svg);
      const exported = new DOMParser().parseFromString(source, "image/svg+xml");
      return {
        atoms: exported.querySelectorAll(".molecule-atom-core").length,
        vectors: exported.querySelectorAll(".molecule-mode-vector").length,
        raster: exported.querySelectorAll("foreignObject,canvas,image").length,
        restored: svg.querySelectorAll("canvas").length,
        vectorLayerLast: exported.querySelector(".molecule-scene-camera").lastElementChild.classList.contains("molecule-mode-vector-layer")
      };
    });
    assert.deepEqual(vectorExport, { atoms: 126, vectors: 126, raster: 0, restored: 2, vectorLayerLast: true });
    await page.locator(".vibration-displacement-table").scrollIntoViewIfNeeded();
    await page.waitForFunction(() => document.querySelector(".vibration-molecule-mode-panel #moleculeStructurePlot").dataset.animationVisibility === "hidden");
    const hiddenFrame = await viewer.locator(".molecule-canvas-layer canvas").getAttribute("data-rendered-frames");
    await page.waitForTimeout(150);
    assert.equal(await viewer.locator(".molecule-canvas-layer canvas").getAttribute("data-rendered-frames"), hiddenFrame, "offscreen animation consumes no drawing frames");
    await viewer.scrollIntoViewIfNeeded();
    await page.waitForFunction(previous => document.querySelector(".vibration-molecule-mode-panel .molecule-canvas-layer canvas").dataset.renderedFrames !== previous, hiddenFrame);

    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await viewer.scrollIntoViewIfNeeded();
    const box = await viewer.boundingBox();
    const before = await viewer.getAttribute("data-rotation-y");
    await page.mouse.move(box.x + box.width * 0.91, box.y + box.height * 0.8);
    await page.mouse.down(); await page.mouse.move(box.x + box.width * 0.79, box.y + box.height * 0.7, { steps: 8 }); await page.mouse.up();
    const rotated = await viewer.getAttribute("data-rotation-y");
    assert.notEqual(rotated, before, "rotation must respond to a real drag");
    const node = await viewer.elementHandle();
    await page.getByLabel("Vibrational normal mode", { exact: true }).selectOption("7");
    assert.equal(await viewer.getAttribute("data-rotation-y"), rotated, "mode change preserves intentional camera orientation");
    assert.equal(await node.evaluate(element => element.isConnected), true, "mode change does not remount the viewer");
    assert.equal(await viewer.getAttribute("data-mode-label"), "Mode 7");

    const displacement = page.locator(".vibration-displacement-table .table-preview");
    await displacement.getByRole("button", { name: "Last page", exact: true }).click();
    assert.match(await displacement.innerText(), /C126/, "last displacement is reachable through paging");
    await displacement.getByLabel("Search Mode 7 atom displacements", { exact: true }).fill("C126");
    assert.equal(await displacement.locator("tbody tr").count(), 1);
    const exported = JSON.parse(await downloadText(page, () => page.getByRole("button", { name: "Export selected JSON", exact: true }).click()));
    assert.equal(exported.displacementRows.length, 126); assert.match(exported.context.geometry_association, /unverified/);

    const thermo = page.locator(".vibration-thermo-table .table-preview");
    await thermo.getByLabel("Search Thermochemistry terms", { exact: true }).fill("nested-tail-assumption");
    assert.equal(await thermo.locator("tbody tr").count(), 1, "nested assumptions remain on-screen searchable");
    const thermoExport = JSON.parse(await downloadText(page, () => page.getByRole("button", { name: "Export thermo JSON", exact: true }).click()));
    assert.ok(thermoExport.rows.length > 32); assert.equal(thermoExport.raw.components.entropy.unit, "J/mol/K");

    await page.getByLabel("Vibrational normal mode", { exact: true }).selectOption("8");
    assert.equal(await viewer.getAttribute("data-rotation-y"), rotated);
    assert.equal(await viewer.getAttribute("data-mode-animation-vector-count"), "0");
    assert.equal(await page.getByRole("button", { name: "Play", exact: true }).isDisabled(), true);
    assert.match(await page.locator(".vibration-mode-inspector-panel").innerText(), /displacements not reported/);
    assert.doesNotMatch(await page.locator(".vibration-mode-inspector-panel").innerText(), /assignment-ready/);

    await page.locator(".job-row").filter({ has: page.locator(".job-name", { hasText: "ambiguous.out" }) }).click();
    await page.getByRole("button", { name: "Vibrations", exact: true }).click();
    await page.locator('[data-geometry-association="unselected"]').waitFor();
    assert.equal(await viewer.count(), 0, "ambiguous geometries are not silently assigned");
    const geometryPicker = page.getByLabel("Vibration geometry source", { exact: true });
    await geometryPicker.selectOption({ index: 2 });
    await viewer.waitFor();
    assert.match(await page.locator("[data-geometry-association]").getAttribute("data-geometry-association"), /user-selected; association unverified/);
    assert.deepEqual(errors, []);
    console.log("PASS: full displacement/thermochemistry access, source ambiguity, missing vectors, live126-atom animation/bond toggles, no page errors and camera persistence across modes (not an FPS benchmark).");
  } finally { await context.close(); }
}

(async () => {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: Number(process.env.VIBRATION_TEST_PORT || 5186), strictPort: true, open: false } });
  let browser;
  try {
    await server.listen();
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    await run(browser, `http://127.0.0.1:${server.httpServer.address().port}/`);
  } finally { if (browser) await browser.close(); await server.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
