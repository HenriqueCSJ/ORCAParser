// Browser regression against the real volume API. Synthetic fields are explicit
// software fixtures; optional retained real CUBEs are read without modification.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "../../..");
const output = path.join(root, "output/playwright/volume-ui");
const url = process.env.WORKBENCH_VOLUME_URL || process.env.WORKBENCH_URL || "http://127.0.0.1:8768/";
const n = 32;

function analyticCube(factor = 1, offset = 0, negativeOnly = false) {
  const origin = [-3 + offset, -3, -3], spacing = 6 / (n - 1);
  const lines = ["Analytic signed Gaussian UI fixture; not a calculation", "C order, Z fastest", `3 ${origin.join(" ")}`,
    `-${n} ${spacing} 0 0`, `-${n} 0 ${spacing} 0`, `-${n} 0 0 ${spacing}`,
    "8 8 0 0 0", "1 1 0.7 0.7 0", "1 1 -0.7 0.7 0"];
  const values = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    const x = -3 + i * spacing, y = -3 + j * spacing, z = -3 + k * spacing;
    const value = factor * x * Math.exp(-(x * x + y * y + z * z));
    values.push((negativeOnly ? -Math.abs(value) : value).toExponential(8));
  }
  lines.push(values.join(" "));
  return lines.join("\n") + "\n";
}

async function download(page, action) {
  const pending = page.waitForEvent("download", { timeout: 30000 });
  await action();
  const item = await pending, stream = await item.createReadStream(), chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { name: item.suggestedFilename(), bytes: Buffer.concat(chunks) };
}

async function pngInventory(page, bytes) {
  assert.equal(bytes.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  return page.evaluate(async source => {
    const image = new Image(); image.src = source; await image.decode();
    const canvas = document.createElement("canvas"); canvas.width = 160; canvas.height = 120;
    const context = canvas.getContext("2d"); context.drawImage(image, 0, 0, 160, 120);
    const pixels = context.getImageData(0, 0, 160, 120).data;
    let colored = 0;
    for (let index = 0; index < pixels.length; index += 4) if (pixels[index + 3] && Math.max(pixels[index], pixels[index + 1], pixels[index + 2]) - Math.min(pixels[index], pixels[index + 1], pixels[index + 2]) > 30) colored++;
    return { width: image.naturalWidth, height: image.naturalHeight, colored };
  }, `data:image/png;base64,${bytes.toString("base64")}`);
}

async function run(browser) {
  fs.mkdirSync(output, { recursive: true });
  const context = await browser.newContext({ viewport: { width: 1620, height: 1180 }, acceptDownloads: true });
  const page = await context.newPage(), errors = [], requests = [], sliceRequests = [], meshes = new Map();
  page.on("pageerror", error => errors.push(String(error)));
  page.on("request", request => {
    const pathname = new URL(request.url()).pathname;
    if (/\/api\/volumes\/[^/]+\/mesh$/.test(pathname)) requests.push(request.postDataJSON());
    if (/\/api\/volumes\/[^/]+\/slice$/.test(pathname)) sliceRequests.push(request.postDataJSON());
  });
  page.on("response", async response => {
    if (/\/api\/volumes\/[^/]+\/mesh$/.test(new URL(response.url()).pathname) && response.ok()) {
      try { const result = await response.json(); meshes.set(result.id, result); } catch { /* Superseded fetch can be aborted. */ }
    }
  });
  // Only the calculation shell is a fixture; every density request reaches the
  // real Python parser, native mesh engine, cache, arithmetic, and exporter.
  const jobs = [{ id: "volume-ui", batch_id: "fixture", name: "density-ui-fixture.out", path: "/fixture/density-ui-fixture.out", status: "parsed", warnings: [], output_paths: [] }];
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname.startsWith("/api/volumes")) return route.continue();
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Volume browser regression", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/renderers/geometry") body = { renderers: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(job => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = { id: "fixture", status: "finished", jobs };
    else if (/\/properties$/.test(pathname)) body = { property_keys: [], properties: {} };
    else if (/\/provenance$/.test(pathname)) body = { text: "Synthetic UI shell; imported fields retain their declared source", warnings: [] };
    else if (/\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else return route.continue();
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  const report = { status: "running", url, analytic: {}, real: [] };
  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Densities", exact: true }).click();
    const workbench = page.locator(".volume-workspace");
    await workbench.waitFor();
    const viewer = workbench.locator("#moleculeStructurePlot");
    const canvas = () => viewer.locator(".molecule-volume-layer canvas");
    const panel = name => workbench.getByRole("tab", { name, exact: true }).click();
    const representation = name => workbench.getByRole("button", { name, exact: true }).click();
    const assertFocusedView = async mode => {
      const surface = mode === "3d";
      assert.equal(await workbench.getByRole("button", { name: "3D surface", exact: true }).getAttribute("aria-pressed"), String(surface));
      assert.equal(await workbench.getByRole("button", { name: "2D section", exact: true }).getAttribute("aria-pressed"), String(!surface));
      assert.equal(await workbench.locator(".volume-3d-view").isVisible(), surface, "only the requested representation occupies the viewport");
      assert.equal(await workbench.locator(".volume-2d-view").isVisible(), !surface, "3D and 2D must never share the available plot area");
      assert.equal(await workbench.getByRole("button", { name: "3D + section", exact: true }).count(), 0, "the split layout is not offered");
      const host = await workbench.locator(".volume-viewports").boundingBox();
      const plot = await workbench.locator(surface ? ".volume-3d-view" : ".volume-2d-view").boundingBox();
      assert.ok(host && plot && plot.width >= host.width - 2, "the active representation uses the entire plot column");
    };
    const selected = () => workbench.getByLabel("Active density field", { exact: true });
    const waitScene = async (id, minimumSurfaces = 1) => {
      const deadline = Date.now() + 30000;
      while (!meshes.has(id) && Date.now() < deadline) await page.waitForTimeout(40);
      const result = meshes.get(id);
      assert.ok(result, `mesh response arrived for ${id}`);
      assert.ok(result.meshes.length >= minimumSurfaces, `expected at least ${minimumSurfaces} signed surfaces`);
      const triangles = result.meshes.reduce((sum, item) => sum + item.indices.length, 0);
      assert.ok(triangles > 0);
      await page.waitForFunction(expected => {
        const plot = document.querySelector(".volume-workspace #moleculeStructurePlot"), canvas = plot?.querySelector(".molecule-volume-layer canvas");
        return plot?.dataset.renderer === "webgl-volume" && Number(canvas?.dataset.surfaceTriangles) === expected;
      }, result.meshes.reduce((sum, item) => sum + item.triangle_count, 0));
      assert.equal(await selected().inputValue(), id);
      return result;
    };
    const load = async ({ text, path: sourcePath, name, kind = "spin-density" }) => {
      await panel("Sources");
      await workbench.getByRole("button", { name: "Import CUBE", exact: true }).click();
      await workbench.getByLabel("Imported field type", { exact: true }).selectOption(kind);
      await workbench.getByLabel("Imported field units", { exact: true }).fill("e/bohr^3");
      await workbench.getByLabel("Imported field label", { exact: true }).fill(name);
      const response = page.waitForResponse(item => new URL(item.url()).pathname === "/api/volumes/load" && item.request().method() === "POST");
      if (sourcePath) {
        await workbench.getByLabel("Local cube path", { exact: true }).fill(sourcePath);
        await workbench.getByRole("button", { name: "Load path", exact: true }).click();
      } else await workbench.locator('input[type="file"]').setInputFiles({ name: `${name}.cube`, mimeType: "text/plain", buffer: Buffer.from(text) });
      const loaded = await response;
      assert.equal(loaded.status(), 200, await loaded.text());
      const metadata = await loaded.json();
      await waitScene(metadata.id, metadata.min < -.03 && metadata.max > .03 ? 2 : 1);
      return metadata;
    };
    const selectField = async id => {
      meshes.delete(id);
      await selected().selectOption(id);
      return waitScene(id);
    };

    await panel("Sources");
    await workbench.getByRole("button", { name: "Import CUBE", exact: true }).click();
    assert.equal(await workbench.getByLabel("Imported field type", { exact: true }).inputValue(), "unknown", "import does not invent a physical quantity");
    assert.equal(await workbench.getByLabel("Imported field units", { exact: true }).inputValue(), "unknown", "import does not assume density units");
    const tiny = await load({ text: analyticCube(1e-10), name: "Small signed field" });
    assert.equal(await workbench.getByLabel("Density surface signs", { exact: true }).inputValue(), "both");
    assert.ok(await workbench.getByLabel("Density isovalue", { exact: true }).evaluate(node => node.checkValidity()), "a finite positive cutoff below 1e-7 remains a valid control value");
    assert.deepEqual(meshes.get(tiny.id).meshes.map(item => Math.sign(item.level)), [1, -1], "changing scale cannot remove a sign from the default display");
    const negativeOnly = await load({ text: analyticCube(1, 0, true), name: "Negative-only field" });
    assert.equal(await workbench.getByLabel("Density surface signs", { exact: true }).inputValue(), "negative");
    assert.deepEqual(meshes.get(negativeOnly.id).meshes.map(item => Math.sign(item.level)), [-1]);
    const first = await load({ text: analyticCube(), name: "Analytic signed A" });
    await assertFocusedView("3d");
    assert.equal(sliceRequests.length, 0, "opening a field in 3D does not request an unseen section");
    assert.equal(first.shape.join(","), `${n},${n},${n}`);
    assert.equal(Number(await canvas().getAttribute("data-rendered-atoms")), 3);
    assert.deepEqual(meshes.get(first.id).meshes.map(item => Math.sign(item.level)), [1, -1]);
    assert.equal(await workbench.getByLabel("Positive density color", { exact: true }).inputValue(), "#dd8c50");
    assert.equal(await workbench.getByLabel("Negative density color", { exact: true }).inputValue(), "#438fbd");
    await viewer.scrollIntoViewIfNeeded();
    const initialFrame = await canvas().evaluate(node => node.toDataURL());
    const initialRequests = requests.length;
    await workbench.getByLabel("Density opacity", { exact: true }).press("Home");
    await page.waitForFunction(before => document.querySelector(".molecule-volume-layer canvas")?.toDataURL() !== before, initialFrame);
    const rotation = await viewer.getAttribute("data-rotation-y");
    const box = await viewer.boundingBox();
    await page.mouse.move(box.x + 35, box.y + 70); await page.mouse.down();
    await page.mouse.move(box.x + 115, box.y + 120, { steps: 7 }); await page.mouse.up();
    await page.waitForFunction(before => document.querySelector(".volume-workspace #moleculeStructurePlot")?.dataset.rotationY !== before, rotation);
    await page.waitForTimeout(300);
    assert.equal(requests.length, initialRequests, "camera and opacity changes reuse the mesh without a backend recomputation");

    const retainedCanvas = await canvas().elementHandle();
    const retainedRotation = await viewer.getAttribute("data-rotation-y");
    const inspectorWidth = (await workbench.locator(".volume-viewports").boundingBox()).width;
    await workbench.getByRole("button", { name: "Hide controls", exact: true }).click();
    assert.equal(await workbench.locator(".volume-settings").isVisible(), false);
    assert.ok((await workbench.locator(".volume-viewports").boundingBox()).width > inspectorWidth + 180, "hiding controls returns the inspector width to the plot");
    await assertFocusedView("3d");
    await workbench.getByRole("button", { name: "Show controls", exact: true }).click();
    assert.equal(await workbench.locator(".volume-settings").isVisible(), true);
    assert.ok(Math.abs((await workbench.locator(".volume-viewports").boundingBox()).width - inspectorWidth) < 2, "showing controls restores their previous width");
    await workbench.getByRole("button", { name: "Fullscreen density viewer", exact: true }).click();
    await page.waitForFunction(() => document.fullscreenElement?.contains(document.querySelector(".volume-viewports")));
    await assertFocusedView("3d");
    await page.screenshot({ path: path.join(output, "analytic-surface-fullscreen.png") });
    await workbench.getByRole("button", { name: "Exit fullscreen", exact: true }).click();
    await page.waitForFunction(() => !document.fullscreenElement);
    assert.equal(await viewer.getAttribute("data-rotation-y"), retainedRotation, "fullscreen changes preserve the molecular camera");

    await panel("Section");
    await assertFocusedView("2d");
    assert.ok(await retainedCanvas.evaluate(node => node.isConnected), "the 3D canvas stays mounted while the section is visible");
    await workbench.getByLabel("Density section plane", { exact: true }).selectOption("1");
    const sectionIndex = Number(await workbench.getByLabel("Density slice index", { exact: true }).inputValue()) + 2;
    const sectionResponse = page.waitForResponse(item => /\/slice$/.test(new URL(item.url()).pathname)
      && item.request().postDataJSON()?.axis === 1 && item.request().postDataJSON()?.index === sectionIndex);
    await workbench.getByLabel("Density slice index", { exact: true }).press("ArrowRight");
    await workbench.getByLabel("Density slice index", { exact: true }).press("ArrowRight");
    assert.equal((await sectionResponse).status(), 200);
    await workbench.getByLabel("Density section contours", { exact: true }).check();
    await workbench.getByLabel("Section color map", { exact: true }).selectOption("inferno");
    await workbench.locator("#volumeSlicePlot").waitFor();
    await page.waitForFunction(() => document.querySelectorAll("#volumeSlicePlot path[d]").length >= 2);
    assert.ok(await workbench.locator("#volumeSlicePlot").getByText("Field value / e/bohr^3", { exact: true }).isVisible(), "the exported plot contains its quantitative color scale and units");
    const viewSettings = async () => JSON.parse((await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click())).bytes.toString("utf8"));
    assert.equal(await workbench.getByLabel("Density color limits", { exact: true }).inputValue(), "field");
    const fieldLimits = (await viewSettings()).color_limits;
    assert.equal(fieldLimits.slice_minimum, first.min);
    assert.equal(fieldLimits.slice_maximum, first.max, "the section uses whole-field limits by default");
    await workbench.getByLabel("Density color limits", { exact: true }).selectOption("section");
    const localLimits = (await viewSettings()).color_limits;
    assert.ok(localLimits.slice_maximum < fieldLimits.slice_maximum, "explicit current-section contrast uses only that section");
    await workbench.getByLabel("Density color limits", { exact: true }).selectOption("manual");
    await workbench.getByLabel("Density color minimum", { exact: true }).fill("-0.5");
    await workbench.getByLabel("Density color maximum", { exact: true }).fill("0.5");
    const fixedLimits = (await viewSettings()).color_limits;
    assert.equal(fixedLimits.slice_minimum, -0.5); assert.equal(fixedLimits.slice_maximum, 0.5);
    await workbench.getByLabel("Density color limits", { exact: true }).selectOption("field");
    const restoredLimits = (await viewSettings()).color_limits;
    assert.equal(restoredLimits.slice_minimum, fieldLimits.slice_minimum); assert.equal(restoredLimits.slice_maximum, fieldLimits.slice_maximum);
    const csv = await download(page, () => workbench.getByRole("button", { name: "Section data CSV", exact: true }).click());
    const rows = csv.bytes.toString("utf8").trim().split(/\r?\n/);
    assert.equal(rows.length, n * n + 1);
    assert.equal(rows[0], "column,row,x_A,y_A,z_A,value,units");
    for (const row of rows.slice(1)) assert.ok(row.split(",").slice(0, 6).map(Number).every(Number.isFinite), "every section sample retains finite coordinates/value");
    const sectionY = -3 + sectionIndex * 6 / (n - 1);
    const expectedFirstSample = Number((-3 * Math.exp(-(18 + sectionY * sectionY))).toExponential(8));
    assert.equal(Number(rows[1].split(",")[5]), expectedFirstSample, "section CSV preserves retained float64 samples without a float32 display round-trip");
    const png = await download(page, () => workbench.getByRole("button", { name: "Section PNG", exact: true }).click());
    const pngStats = await pngInventory(page, png.bytes);
    assert.ok(pngStats.width >= 600 && pngStats.colored > 100, "section PNG decodes with its color field");
    const cachedMeshes = requests.length, cachedSlices = sliceRequests.length;
    assert.equal(cachedMeshes, initialRequests, "section settings do not rebuild the hidden isosurface");
    await representation("3D surface");
    await assertFocusedView("3d");
    assert.equal(await workbench.getByRole("tab", { name: "Surface", exact: true }).getAttribute("aria-selected"), "true");
    assert.equal(await viewer.getAttribute("data-rotation-y"), retainedRotation, "switching back restores the same molecular camera");
    assert.ok(await retainedCanvas.evaluate(node => node.isConnected), "view changes retain the original WebGL canvas");
    await page.waitForTimeout(350);
    assert.equal(requests.length, cachedMeshes, "returning to an unchanged surface reuses its mesh");
    assert.equal(sliceRequests.length, cachedSlices, "no section request runs while the surface is visible");
    await representation("2D section");
    await assertFocusedView("2d");
    assert.equal(await workbench.getByRole("tab", { name: "Section", exact: true }).getAttribute("aria-selected"), "true");
    assert.equal(await workbench.getByLabel("Density section plane", { exact: true }).inputValue(), "1");
    assert.equal(await workbench.getByLabel("Density slice index", { exact: true }).inputValue(), String(sectionIndex));
    assert.equal(await workbench.getByLabel("Density section contours", { exact: true }).isChecked(), true);
    assert.equal(await workbench.getByLabel("Section color map", { exact: true }).inputValue(), "inferno");
    await page.waitForTimeout(350);
    assert.equal(sliceRequests.length, cachedSlices, "returning to an unchanged section reuses its samples");

    report.layouts = [];
    for (const viewport of [{ width: 1620, height: 1180 }, { width: 1280, height: 900 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      if (viewport.width < 720 && await workbench.getByRole("button", { name: "Hide controls", exact: true }).isVisible()) {
        await workbench.getByRole("button", { name: "Hide controls", exact: true }).click();
      }
      for (const [mode, name] of [["2d", "2D section"], ["3d", "3D surface"]]) {
        await representation(name);
        // A representation change may open its inspector to expose the matching
        // settings. Hide it explicitly for the focused narrow-screen view.
        if (viewport.width < 720 && await workbench.getByRole("button", { name: "Hide controls", exact: true }).isVisible()) {
          await workbench.getByRole("button", { name: "Hide controls", exact: true }).click();
        }
        await assertFocusedView(mode);
        const geometry = await workbench.evaluate(node => {
          const viewport = node.querySelector(".volume-viewports").getBoundingClientRect();
          return { width: node.getBoundingClientRect().width, scrollWidth: node.scrollWidth, clientWidth: node.clientWidth, plotWidth: viewport.width, windowWidth: window.innerWidth };
        });
        assert.ok(geometry.width <= viewport.width + 2, "the density workspace fits the available browser width");
        assert.ok(geometry.scrollWidth <= geometry.clientWidth + 2, "density controls and plot do not overflow horizontally");
        await workbench.locator(mode === "3d" ? ".volume-3d-view" : ".volume-2d-view").scrollIntoViewIfNeeded();
        await page.screenshot({ path: path.join(output, `analytic-${mode}-${viewport.width}.png`), fullPage: true });
        report.layouts.push({ mode, viewport, ...geometry });
      }
    }
    await page.setViewportSize({ width: 1620, height: 1180 });
    if (await workbench.getByRole("button", { name: "Show controls", exact: true }).isVisible()) await workbench.getByRole("button", { name: "Show controls", exact: true }).click();
    await panel("Surface");
    await assertFocusedView("3d");
    assert.equal(requests.length, cachedMeshes, "resizing and switching representations do not rebuild an unchanged mesh");
    assert.equal(sliceRequests.length, cachedSlices, "resizing and switching representations do not reload an unchanged section");

    const second = await load({ text: analyticCube(2), name: "Analytic signed B = 2A" });
    await selectField(first.id);
    await panel("Surface");
    const mappedResponse = page.waitForResponse(item => /\/mesh$/.test(new URL(item.url()).pathname) && item.request().postDataJSON()?.mapping_id === second.id);
    await workbench.getByLabel("Mapped surface field", { exact: true }).selectOption(second.id);
    const mapping = await (await mappedResponse).json();
    assert.ok(mapping.meshes.every(item => item.values), "compatible scalar mapping supplies one value per vertex");
    await page.waitForTimeout(100);
    const mappedRequests = requests.length;
    await workbench.getByLabel("Density opacity", { exact: true }).press("End");
    await workbench.getByLabel("Surface color map", { exact: true }).selectOption("inferno");
    await page.waitForTimeout(300);
    assert.equal(requests.length, mappedRequests, "mapped opacity and palette updates remain local");
    const settings = JSON.parse((await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click())).bytes.toString("utf8"));
    assert.equal(settings.field.id, first.id);
    assert.equal(settings.mapped_field.id, second.id);
    assert.ok(settings.molecule, "density settings include the molecular camera protocol");
    assert.ok(settings.molecule.camera && Number.isFinite(settings.molecule.camera.zoom));
    assert.ok(Object.values(settings.molecule.camera.free_rotation_rad).every(Number.isFinite));
    assert.ok(settings.colors.positive && settings.colors.negative);
    assert.equal(typeof settings.grid, "boolean");
    assert.equal(typeof settings.wireframe, "boolean");
    assert.equal(settings.palette, "inferno");
    const dock = workbench.locator(".molecule-command-dock");
    const exportMenu = dock.locator('details[data-menu-title="Export"]');
    if (await exportMenu.getAttribute("open") === null) await exportMenu.locator("summary").click();
    const surfaceSvg = await download(page, () => dock.getByRole("button", { name: "Export SVG with surface image", exact: true }).click());
    const surfaceInventory = await page.evaluate(source => {
      const svg = new DOMParser().parseFromString(source, "image/svg+xml");
      return { errors: svg.querySelectorAll("parsererror").length, rasters: svg.querySelectorAll('image[data-density-raster="true"]').length,
        image: svg.querySelector('image[data-density-raster="true"]')?.getAttribute("href"), canvases: svg.querySelectorAll("canvas,foreignObject").length,
        legend: svg.querySelector(".volume-export-legend")?.textContent, viewBox: svg.documentElement.getAttribute("viewBox").split(/\s+/).map(Number) };
    }, surfaceSvg.bytes.toString("utf8"));
    assert.equal(surfaceInventory.errors, 0); assert.equal(surfaceInventory.rasters, 1); assert.equal(surfaceInventory.canvases, 0);
    assert.match(surfaceInventory.image, /^data:image\/png;base64,/);
    assert.ok(surfaceInventory.legend.includes(first.label) && surfaceInventory.legend.includes("|value| = 0.03") && surfaceInventory.legend.includes("e/bohr^3"), "surface SVG retains its field, cutoff and unit legend");
    await dock.getByLabel("Molecule PNG scale", { exact: true }).selectOption("2");
    const surfacePng = await download(page, () => dock.getByRole("button", { name: "Export PNG", exact: true }).click());
    const surfacePngStats = await pngInventory(page, surfacePng.bytes);
    assert.equal(surfacePngStats.width, surfaceInventory.viewBox[2] * 2);
    assert.equal(surfacePngStats.height, surfaceInventory.viewBox[3] * 2);
    assert.ok(surfacePngStats.width >= 1440 && surfacePngStats.height >= 1080 && surfacePngStats.colored > 50, "3D PNG retains the mapped surface at the requested native pixel size");
    assert.equal(await canvas().count(), 1, "3D export restores the GPU canvas");
    assert.equal(await dock.getByRole("button", { name: "Export standalone HTML", exact: true }).count(), 0, "atom-only standalone export is unavailable for a volume scene");
    await exportMenu.locator("summary").click();
    await viewer.scrollIntoViewIfNeeded();
    const afterExportRotation = await viewer.getAttribute("data-rotation-y"), afterExportBox = await viewer.boundingBox();
    await page.mouse.move(afterExportBox.x + 35, afterExportBox.y + 70); await page.mouse.down();
    await page.mouse.move(afterExportBox.x + 115, afterExportBox.y + 110, { steps: 7 }); await page.mouse.up();
    await page.waitForFunction(before => document.querySelector(".volume-workspace #moleculeStructurePlot")?.dataset.rotationY !== before, afterExportRotation);

    await panel("Operations");
    await workbench.getByLabel("Density operation", { exact: true }).selectOption("subtract");
    await workbench.getByLabel("Density operand B", { exact: true }).selectOption(second.id);
    const operationResponse = page.waitForResponse(item => new URL(item.url()).pathname === "/api/volumes/operate");
    await workbench.getByRole("button", { name: "Create derived field", exact: true }).click();
    const operationHttp = await operationResponse;
    assert.equal(operationHttp.status(), 200, await operationHttp.text());
    const difference = await operationHttp.json();
    assert.equal(difference.source.equation, "A - B");
    assert.ok(Math.abs(difference.min + first.max) < 2e-7 && Math.abs(difference.max + first.min) < 2e-7, "A - 2A = -A without normalization");
    await waitScene(difference.id, 2);
    const cubeDownload = await download(page, () => workbench.getByRole("link", { name: "Download cube", exact: true }).click());
    assert.match(cubeDownload.bytes.toString("utf8").slice(0, 500), /A - B/);

    const incompatible = await load({ text: analyticCube(1, .3), name: "Incompatible origin" });
    await selectField(first.id); await panel("Operations");
    await workbench.getByLabel("Density operand B", { exact: true }).selectOption(incompatible.id);
    const refused = page.waitForResponse(item => new URL(item.url()).pathname === "/api/volumes/operate");
    await workbench.getByRole("button", { name: "Create derived field", exact: true }).click();
    assert.equal((await refused).status(), 422);
    await workbench.getByRole("alert").filter({ hasText: "different grids" }).waitFor();
    await panel("Section");
    await workbench.getByLabel("Density section plane", { exact: true }).selectOption("0");
    await page.waitForTimeout(300);
    assert.ok(await workbench.getByRole("alert").filter({ hasText: "different grids" }).isVisible(), "successful slice fetch does not erase an arithmetic error");
    report.analytic = { signed_surfaces: 2, field_shape: first.shape, section_png: pngStats, surface_png: surfacePngStats, settings_mapping: settings.mapped_field.id, arithmetic: difference.source.equation, incompatible_grid: "rejected", mesh_requests: requests.length, section_requests: sliceRequests.length, focused_view_switching: "passed", retained_camera_and_section_settings: "passed", cached_representation_switching: "passed", hide_controls: "passed", native_fullscreen: "passed" };

    const auditPath = process.env.WORKBENCH_VOLUME_AUDIT || path.join(root, "output/density-viewer/source-audit.json");
    if (process.env.WORKBENCH_VOLUME_REAL !== "0" && fs.existsSync(auditPath)) {
      const audit = JSON.parse(fs.readFileSync(auditPath, "utf8"));
      for (const source of audit.fields || []) {
        if (!fs.existsSync(source.cube.path)) continue;
        const metadata = await load({ path: source.cube.path, name: `Retained real ${source.property}`, kind: source.property === "spin-density" ? "spin-density" : "electron-density" });
        assert.deepEqual(metadata.shape, source.grid.counts);
        assert.ok(Math.abs(metadata.integral - source.integrals.net.value) < 1e-6);
        assert.equal(Number(await canvas().getAttribute("data-rendered-atoms")), audit.source_identity.atoms);
        const realMesh = meshes.get(metadata.id);
        report.real.push({ property: source.property, shape: metadata.shape, atoms: metadata.atoms.length, integral: metadata.integral, surfaces: realMesh.meshes.length, triangles: realMesh.meshes.reduce((sum, item) => sum + item.triangle_count, 0) });
        await page.screenshot({ path: path.join(output, `real-${source.property}.png`), fullPage: true });
      }
    }
    assert.deepEqual(errors, [], "no unhandled browser errors");
    report.status = "passed";
    fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
    console.log(`PASS: one full-width density representation, preserved camera/section settings, cached view switches, hide/show controls, native fullscreen and responsive layouts; actual CUBE/API/GPU workflow, signed surfaces, local appearance changes, finite CSV/PNG exports, compatible arithmetic and rejected incompatible grids; ${report.real.length} retained real fields checked.`);
  } catch (error) {
    report.status = "failed"; report.error = String(error); report.browser_errors = errors;
    fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
    await page.screenshot({ path: path.join(output, "failure.png"), fullPage: true }).catch(() => {});
    throw error;
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
  try { await run(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
