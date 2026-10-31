// Synthetic renderer regression; downloaded bytes stay temporary and are not scientific artifacts.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const ATOM_COUNT = 420;
const CHAIN_LENGTH = 20;
const atoms = Array.from({ length: ATOM_COUNT }, (_, i) => ({
  element: ["C", "N", "O"][i % 3],
  x: (i % CHAIN_LENGTH) * 1.45,
  y: Math.floor(i / CHAIN_LENGTH) * 2.8,
  z: Math.sin(i) * 0.08
}));
const expectedPairs = atoms.flatMap((_, i) => i % CHAIN_LENGTH < CHAIN_LENGTH - 1 ? [`${i + 1}:${i + 2}`] : []);

async function download(page, action) {
  const pending = page.waitForEvent("download", { timeout: 30000 });
  await action();
  const result = await pending;
  const stream = await result.createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { name: result.suggestedFilename(), bytes: Buffer.concat(chunks) };
}

async function svgInventory(page, source) {
  return page.evaluate(text => {
    const parsed = new DOMParser().parseFromString(text, "image/svg+xml");
    const svg = parsed.documentElement;
    return {
      parseErrors: parsed.querySelectorAll("parsererror").length,
      atoms: svg.querySelectorAll(".molecule-atom-core").length,
      bonds: svg.querySelectorAll(".molecule-bond").length,
      rasterLayers: svg.querySelectorAll("foreignObject, canvas, image").length,
      labels: Array.from(svg.querySelectorAll(".molecule-label")).map(node => node.textContent).sort(),
      radii: Array.from(svg.querySelectorAll(".molecule-atom-core")).map(node => Number(node.getAttribute("r"))),
      fills: Array.from(svg.querySelectorAll(".molecule-atom-core")).map(node => node.style.fill),
      background: svg.querySelector(".molecule-bg")?.style.fill,
      representation: svg.getAttribute("class"),
      viewBox: svg.getAttribute("viewBox").split(/\s+/).map(Number)
    };
  }, source);
}

async function run(browser, url) {
  const context = await browser.newContext({ viewport: { width: 1500, height: 1100 }, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  const properties = { geometry: { cartesian_coordinates: atoms } };
  const jobs = [{ id: "canvas", batch_id: "fixture", name: "canvas-420.out", path: "/fixture/canvas-420.out", status: "parsed", warnings: [], output_paths: [] }];
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Canvas regression fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/renderers/geometry") body = { renderers: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(job => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = { id: "fixture", status: "finished", jobs };
    else if (/\/properties$/.test(pathname)) body = { property_keys: Object.keys(properties), properties };
    else if (/\/provenance$/.test(pathname)) body = { text: "Synthetic renderer fixture", warnings: [] };
    else if (/\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else throw new Error(`Unexpected request ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });

  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.locator(".domain-button").filter({ hasText: "Geometry" }).click();
    const viewer = page.locator("#moleculeStructurePlot");
    const canvas = viewer.locator("canvas");
    const dock = page.locator(".molecule-command-dock");
    const menu = name => dock.locator(`details[data-menu-title="${name}"]`);
    const openMenu = async name => {
      if (await menu(name).getAttribute("open") === null) await menu(name).locator("summary").click();
    };
    const closeMenu = async name => {
      if (await menu(name).getAttribute("open") !== null) await menu(name).locator("summary").click();
    };
    await viewer.waitFor();
    await viewer.scrollIntoViewIfNeeded();
    await page.waitForFunction(count => document.querySelector("#moleculeStructurePlot canvas")?.dataset.renderedAtoms === String(count), ATOM_COUNT);
    assert.equal(await viewer.getAttribute("data-renderer"), "canvas");
    assert.equal(Number(await viewer.getAttribute("data-visible-atom-count")), ATOM_COUNT);
    assert.equal(Number(await viewer.getAttribute("data-visible-bond-count")), expectedPairs.length);
    assert.equal(await viewer.locator(".molecule-atom-core").count(), 0, "interactive display does not retain a duplicate SVG atom scene");
    const liveCanvas = await canvas.elementHandle();
    const assertRestored = async () => {
      assert.equal(await liveCanvas.evaluate(node => node.isConnected), true, "export restores the original Canvas element");
      assert.equal(await viewer.locator("foreignObject canvas").count(), 1);
      assert.equal(await viewer.locator(".molecule-atom-core").count(), 0, "temporary vector geometry is removed after export");
      assert.equal(Number(await canvas.getAttribute("data-rendered-atoms")), ATOM_COUNT);
    };

    await openMenu("Labels");
    const labelsToggle = dock.getByRole("button", { name: "Toggle molecule atom and property labels", exact: true });
    if (await labelsToggle.getAttribute("aria-pressed") !== "true") await labelsToggle.click();
    await closeMenu("Labels");
    const visibleLabels = (await viewer.locator(".molecule-label").allTextContents()).sort();
    assert.ok(visibleLabels.length > 0, "label overlay is retained for the large geometry");

    await openMenu("Export");
    const svgDownload = await download(page, () => dock.getByRole("button", { name: "Export SVG", exact: true }).click());
    assert.equal(svgDownload.name, "orca-molecule-structure.svg");
    const svgSource = svgDownload.bytes.toString("utf8");
    const svg = await svgInventory(page, svgSource);
    assert.equal(svg.parseErrors, 0);
    assert.equal(svg.atoms, ATOM_COUNT, "SVG contains every atom as a vector circle");
    assert.equal(svg.bonds, expectedPairs.length, "SVG contains every visible chain bond");
    assert.equal(svg.rasterLayers, 0, "SVG has no Canvas, foreignObject, or flattened raster replacement");
    assert.deepEqual(svg.labels, visibleLabels, "SVG labels match the visible overlay without duplication");
    assert.ok(svg.fills.every(fill => fill && !fill.includes("var(")), "materialized vector atoms receive computed export styles");
    await assertRestored();

    await dock.getByLabel("Molecule PNG scale", { exact: true }).selectOption("2");
    const png = await download(page, () => dock.getByRole("button", { name: "Export publication PNG", exact: true }).click());
    assert.match(png.name, /2x-white\.png$/);
    assert.equal(png.bytes.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
    const decoded = await page.evaluate(async dataUrl => {
      const image = new Image();
      image.src = dataUrl;
      await image.decode();
      const probe = document.createElement("canvas");
      probe.width = 180; probe.height = 120;
      const ctx = probe.getContext("2d");
      ctx.drawImage(image, 0, 0, probe.width, probe.height);
      const pixels = ctx.getImageData(0, 0, probe.width, probe.height).data;
      let coloredPixels = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i + 3] > 0 && Math.min(pixels[i], pixels[i + 1], pixels[i + 2]) < 220) coloredPixels++;
      }
      return { width: image.naturalWidth, height: image.naturalHeight, coloredPixels };
    }, `data:image/png;base64,${png.bytes.toString("base64")}`);
    assert.equal(decoded.width, svg.viewBox[2] * 2);
    assert.equal(decoded.height, svg.viewBox[3] * 2);
    assert.ok(decoded.coloredPixels > 100, "downloaded PNG decodes and contains a rendered molecule");
    await assertRestored();

    const html = await download(page, () => dock.getByRole("button", { name: "Export standalone HTML", exact: true }).click());
    assert.equal(html.name, "orca-molecule-viewer.html");
    const htmlSource = html.bytes.toString("utf8");
    const standalone = await page.evaluate(source => {
      const parsed = new DOMParser().parseFromString(source, "text/html");
      const scene = JSON.parse(parsed.querySelector("#manifestJson").textContent).standalone_scene;
      const embedded = parsed.querySelector("#moleculeStructurePlot");
      return { scene, atoms: embedded.querySelectorAll(".molecule-atom-core").length,
        bonds: embedded.querySelectorAll(".molecule-bond").length,
        rasterLayers: embedded.querySelectorAll("foreignObject, canvas, image").length };
    }, htmlSource);
    assert.equal(standalone.atoms, ATOM_COUNT);
    assert.equal(standalone.bonds, expectedPairs.length);
    assert.equal(standalone.rasterLayers, 0);
    assert.deepEqual(standalone.scene.atoms.map(atom => ({ element: atom.symbol, x: atom.x, y: atom.y, z: atom.z })), atoms, "standalone manifest preserves all original coordinates and atom identities");
    assert.deepEqual(standalone.scene.bonds.map(bond => [bond.from, bond.to].sort((a, b) => a - b).join(":")).sort(), [...expectedPairs].sort());
    await assertRestored();
    const standalonePage = await context.newPage();
    standalonePage.on("pageerror", error => errors.push(String(error)));
    await standalonePage.setContent(htmlSource);
    await standalonePage.locator("#standaloneSceneSvg").waitFor();
    assert.equal(await standalonePage.locator("#standaloneSceneSvg .molecule-atom-core").count(), ATOM_COUNT, "downloaded standalone page opens with the complete vector scene");
    await standalonePage.close();
    await page.bringToFront();

    await closeMenu("Export");
    await viewer.scrollIntoViewIfNeeded();
    const hitPoint = await page.evaluate(source => {
      const svg = document.querySelector("#moleculeStructurePlot");
      const matrix = svg.querySelector(".molecule-scene-camera").getScreenCTM();
      const parsed = new DOMParser().parseFromString(source, "image/svg+xml");
      const points = Array.from(parsed.querySelectorAll(".molecule-atom-core")).reverse();
      for (const node of points) {
        const p = new DOMPoint(Number(node.getAttribute("cx")), Number(node.getAttribute("cy"))).matrixTransform(matrix);
        const target = document.elementFromPoint(p.x, p.y);
        if (target && svg.contains(target)) return { x: p.x, y: p.y };
      }
      return null;
    }, svgSource);
    assert.ok(hitPoint, "a rendered atom is available for a real pointer pick");
    await page.mouse.move(hitPoint.x, hitPoint.y);
    const picked = (await canvas.getAttribute("title")).match(/^(\d+)-([A-Z][a-z]?)$/);
    assert.ok(picked, "Canvas hit testing identifies the atom under the pointer");
    await page.mouse.click(hitPoint.x, hitPoint.y);
    await openMenu("Inspect");
    assert.match(await dock.locator(".molecule-atom-inspector-panel h3").innerText(), new RegExp(`${picked[2]}${Number(picked[1]) + 1} parser row ${Number(picked[1]) + 1}`));
    await closeMenu("Inspect");

    await openMenu("Measure");
    await dock.getByLabel("Enable measure", { exact: true }).check();
    await dock.getByLabel("Measure", { exact: true }).selectOption("distance");
    await closeMenu("Measure");
    await canvas.focus();
    await canvas.press("Home"); await canvas.press("Enter");
    await canvas.press("ArrowRight"); await canvas.press("Enter");
    await viewer.locator(".molecule-measurement-distance").waitFor();
    await openMenu("Measure");
    const measurements = JSON.parse((await download(page, () => dock.getByRole("button", { name: "Export measurements JSON", exact: true }).click())).bytes.toString("utf8"));
    assert.equal(measurements.length, 1);
    assert.deepEqual(measurements[0].atom_rows, [1, 2]);
    assert.ok(Math.abs(measurements[0].value - Math.hypot(atoms[1].x - atoms[0].x, atoms[1].y - atoms[0].y, atoms[1].z - atoms[0].z)) < 1e-10);
    await closeMenu("Measure");

    const lightFrame = await canvas.evaluate(node => node.toDataURL());
    await openMenu("Appearance");
    await dock.getByLabel("Molecule background", { exact: true }).selectOption("dark");
    await dock.getByLabel("Quick molecule representation", { exact: true }).selectOption("spacefill");
    await closeMenu("Appearance");
    await page.waitForFunction(before => document.querySelector("#moleculeStructurePlot canvas").toDataURL() !== before, lightFrame);
    assert.equal(await viewer.getAttribute("data-background-mode"), "dark");
    assert.match(await viewer.getAttribute("class"), /molecule-representation-spacefill/);
    await openMenu("Export");
    const darkSource = (await download(page, () => dock.getByRole("button", { name: "Export SVG", exact: true }).click())).bytes.toString("utf8");
    const darkSvg = await svgInventory(page, darkSource);
    assert.equal(darkSvg.atoms, ATOM_COUNT);
    assert.equal(darkSvg.bonds, expectedPairs.length);
    assert.equal(darkSvg.rasterLayers, 0);
    assert.notEqual(darkSvg.background, svg.background, "dark background reaches exported vector styles");
    assert.ok(Math.max(...darkSvg.radii) > Math.max(...svg.radii), "spacefill radii reach exported geometry");
    await assertRestored();
    assert.deepEqual(errors, []);
    console.log(`PASS: Canvas ${ATOM_COUNT}-atom/${expectedPairs.length}-bond geometry, complete styled SVG/decoded PNG/working standalone exports, Canvas restoration, pointer inspection, exact keyboard distance measurement, and dark spacefill redraw (not an FPS benchmark).`);
  } finally {
    await context.close();
  }
}

(async () => {
  let server, browser;
  try {
    let url = process.env.WORKBENCH_URL || process.env.WORKBENCH_BASE_URL;
    if (!url) {
      const { createServer } = await import("vite");
      server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: Number(process.env.MOLECULE_CANVAS_TEST_PORT || 0), strictPort: true, open: false } });
      await server.listen();
      url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    await run(browser, url);
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
