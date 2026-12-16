// Actual-backend 2D-section regression. All fields and molecular positions below
// are explicit software fixtures, not an ORCA result or scientific figure.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "../../..");
const output = path.join(root, "output/playwright/volume-sections-ui");
const url = process.env.WORKBENCH_VOLUME_URL || process.env.WORKBENCH_URL || "http://127.0.0.1:8768/";
const n = 17;
const affine = (x, y, z) => 2 * x - 3 * y + z;
const atoms = [[6, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 2, 0, 0], [1, 0, 0, 1]];

function cube() {
  const lines = ["Affine scalar section software fixture; not a calculation", "f(x,y,z)=2x-3y+z; Angstrom coordinates", "5 -2 -2 -2",
    `-${n} 0.25 0 0`, `-${n} 0 0.25 0`, `-${n} 0 0 0.25`, ...atoms.map(([z, x, y, zz]) => `${z} ${z} ${x} ${y} ${zz}`)];
  const values = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) values.push(affine(-2 + i / 4, -2 + j / 4, -2 + k / 4));
  return [...lines, values.join(" ")].join("\n") + "\n";
}

function samples(section) {
  assert.equal(section.value_dtype, "float64");
  const bytes = Buffer.from(section.values, "base64");
  return Array.from({ length: bytes.length / 8 }, (_, index) => bytes.readDoubleLE(index * 8));
}

function verifyAffine(section) {
  const values = samples(section), [a, b, , d] = section.corners_angstrom;
  let finite = 0;
  for (let row = 0; row < section.height; row++) for (let col = 0; col < section.width; col++) {
    const value = values[row * section.width + col];
    if (!Number.isFinite(value)) continue;
    const point = a.map((v, i) => v + col / (section.width - 1) * (b[i] - v) + row / (section.height - 1) * (d[i] - v));
    assert.ok(Math.abs(value - affine(...point)) < 2e-11, "trilinear sampling preserves an affine scalar field in physical coordinates");
    finite++;
  }
  return { finite, missing: values.length - finite };
}

async function download(page, action) {
  const pending = page.waitForEvent("download", { timeout: 30000 });
  await action();
  const item = await pending, stream = await item.createReadStream(), chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { name: item.suggestedFilename(), bytes: Buffer.concat(chunks) };
}

async function run(browser) {
  fs.mkdirSync(output, { recursive: true });
  const context = await browser.newContext({ viewport: { width: 1280, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage(), errors = [], sections = [], sectionRequests = [];
  page.on("pageerror", error => errors.push(String(error)));
  page.on("request", request => {
    if (/\/api\/volumes\/[^/]+\/(slice|section)$/.test(new URL(request.url()).pathname)) sectionRequests.push(request.postDataJSON());
  });
  page.on("response", async response => {
    if (/\/api\/volumes\/[^/]+\/(slice|section)$/.test(new URL(response.url()).pathname) && response.ok()) {
      try { sections.push(await response.json()); } catch { /* Superseded requests may be cancelled. */ }
    }
  });
  const jobs = [{ id: "sections-ui", batch_id: "fixture", name: "section-software-fixture.out", path: "/fixture/section-software-fixture.out", status: "parsed", warnings: [], output_paths: [] }];
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname.startsWith("/api/volumes")) return route.continue();
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Section browser regression", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/renderers/geometry") body = { renderers: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(job => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = { id: "fixture", status: "finished", jobs };
    else if (/\/properties$/.test(pathname)) body = { property_keys: [], properties: {} };
    else if (/\/provenance$/.test(pathname)) body = { text: "Synthetic software fixture", warnings: [] };
    else if (/\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else return route.continue();
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  const report = { status: "running", url, fixture: "Affine software field, not a calculation", checks: {}, layouts: [] };
  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Densities", exact: true }).click();
    const workbench = page.locator(".volume-workspace");
    await workbench.getByRole("button", { name: "Import CUBE", exact: true }).click();
    await workbench.getByLabel("Imported field type", { exact: true }).selectOption("unknown");
    await workbench.getByLabel("Imported field units", { exact: true }).fill("fixture units");
    await workbench.getByLabel("Imported field label", { exact: true }).fill("Affine section software fixture");
    const loading = page.waitForResponse(response => new URL(response.url()).pathname === "/api/volumes/load");
    await workbench.locator('input[type="file"]').setInputFiles({ name: "affine-section-fixture.cube", mimeType: "text/plain", buffer: Buffer.from(cube()) });
    const loaded = await loading;
    assert.equal(loaded.status(), 200, await loaded.text());
    const metadata = await loaded.json();
    const endpoint = new URL(`/api/volumes/${metadata.id}/section`, url).href;
    const body = { origin_angstrom: [-1.25, -1, -.5], u_angstrom: [2, .5, .25], v_angstrom: [.25, 2, .5], width: 23, height: 19 };
    const oblique = await context.request.post(endpoint, { data: body });
    assert.equal(oblique.status(), 200, await oblique.text());
    const obliqueData = await oblique.json();
    assert.deepEqual(verifyAffine(obliqueData), { finite: 23 * 19, missing: 0 });
    assert.equal(obliqueData.interpolation.method, "trilinear");
    assert.equal(obliqueData.interpolation.new_wavefunction_evaluation, false);
    const masked = await context.request.post(endpoint, { data: { ...body, origin_angstrom: [-3, -1, 0], u_angstrom: [6, 0, 0], v_angstrom: [0, 2, 0], width: 25, height: 17 } });
    assert.equal(masked.status(), 200, await masked.text());
    const maskedData = await masked.json(), maskedCounts = verifyAffine(maskedData);
    assert.ok(maskedCounts.missing > 0 && maskedCounts.finite > 0);
    assert.equal(maskedCounts.missing, maskedData.missing_count);
    assert.ok(Number.isNaN(samples(maskedData)[0]), "outside-grid samples are missing, not invented zeros");
    const invalid = await context.request.post(endpoint, { data: { ...body, v_angstrom: [4, 1, .5] } });
    assert.equal(invalid.status(), 422, "parallel arbitrary-plane spans are rejected");
    report.checks.backend = { affine: "passed", oblique: [23, 19], mask: maskedCounts, collinear: "rejected" };

    await workbench.getByRole("tab", { name: "Section", exact: true }).click();
    const plot = workbench.locator("#volumeSlicePlot");
    await plot.waitFor();
    const waitSection = async action => {
      await action();
      // Different atom choices can define the identical physical plane. Such
      // changes correctly reuse the section cache without making an HTTP call.
      await page.waitForTimeout(160);
      await plot.waitFor();
      assert.ok(sections.length > 0, "a real backend section supplies the displayed data");
      return sections.at(-1);
    };
    assert.equal(await workbench.getByLabel("Section placement", { exact: true }).inputValue(), "grid");
    let atomic = await waitSection(() => workbench.getByLabel("Section placement", { exact: true }).selectOption("atoms"));
    for (const [letter, value] of [["A", "0"], ["B", "1"], ["C", "2"]]) {
      const control = workbench.getByLabel(`Plane atom ${letter}`, { exact: true });
      if (await control.inputValue() !== value) atomic = await waitSection(() => control.selectOption(value));
    }
    assert.equal(await workbench.getByLabel("Plane atom A", { exact: true }).inputValue(), "0");
    assert.equal(await workbench.getByLabel("Plane atom B", { exact: true }).inputValue(), "1");
    assert.equal(await workbench.getByLabel("Plane atom C", { exact: true }).inputValue(), "2");
    assert.match(await plot.textContent(), /Atoms 0 \/ 1 \/ 2/, "a cached physical plane uses the current atom-selection label");
    assert.ok(atomic.corners_angstrom.every(point => Math.abs(point[2]) < 1e-10), "atoms 0/1/2 define z=0 in the source coordinate frame");
    verifyAffine(atomic);
    const beforeInvalid = sectionRequests.length;
    await workbench.getByLabel("Plane atom C", { exact: true }).selectOption("3");
    await workbench.getByRole("alert").filter({ hasText: /collinear/i }).waitFor();
    assert.equal(await plot.isVisible(), false, "an invalid plane does not continue showing an old section as its result");
    for (const name of ["Section PNG", "Section SVG", "Section data CSV", "Save view settings"]) {
      assert.equal(await workbench.getByRole("button", { name, exact: true }).isDisabled(), true, `${name} is unavailable for an invalid plane`);
    }
    await page.waitForTimeout(350);
    assert.equal(sectionRequests.length, beforeInvalid, "invalid atom planes do not request a guessed backend section");
    await waitSection(() => workbench.getByLabel("Plane atom C", { exact: true }).selectOption("2"));
    const samplingControls = workbench.locator("details").filter({ has: page.locator("summary", { hasText: /^Sampling and orientation$/ }) });
    if (await samplingControls.getAttribute("open") === null) await samplingControls.locator("summary").click();
    const resampled = await waitSection(() => workbench.getByLabel("Section sampling", { exact: true }).fill("33"));
    assert.equal(Math.max(resampled.width, resampled.height), 33);
    await workbench.getByRole("button", { name: "Zoom section in", exact: true }).click();
    const atomZoom = await plot.getAttribute("data-zoom");
    const offset = await waitSection(() => workbench.getByLabel("Section normal offset", { exact: true }).fill("0.5"));
    assert.ok(offset.corners_angstrom.every(point => Math.abs(point[2] - .5) < 1e-10), "normal offset is a physical Angstrom displacement");
    assert.equal(await plot.getAttribute("data-zoom"), atomZoom, "moving a plane parallel to itself retains the user's zoom");
    verifyAffine(offset);
    report.checks.atom_plane = { atoms: ["0-C", "1-H", "2-H"], z: 0, offset_A: .5, collinear: "rejected" };

    await waitSection(() => workbench.getByLabel("Section placement", { exact: true }).selectOption("custom"));
    await workbench.getByLabel("Plane point z", { exact: true }).fill("0");
    await workbench.getByLabel("Plane normal x", { exact: true }).fill("1");
    await workbench.getByLabel("Plane normal y", { exact: true }).fill("1");
    await workbench.getByLabel("Plane normal z", { exact: true }).fill("1");
    if (await samplingControls.getAttribute("open") === null) await samplingControls.locator("summary").click();
    const custom = await waitSection(() => workbench.getByLabel("Plane in-plane rotation", { exact: true }).fill("25"));
    verifyAffine(custom);
    const planeSum = custom.corners_angstrom[0].reduce((sum, value) => sum + value, 0);
    assert.ok(custom.corners_angstrom.every(point => Math.abs(point.reduce((sum, value) => sum + value, 0) - planeSum) < 1e-10), "custom normal (1,1,1) determines the actual sampled plane");
    assert.ok(custom.missing_count > 0, "oblique sections retain outside-volume masking");
    const maskedPixels = await plot.locator('image[data-volume-section-raster="true"]').evaluate(async node => {
      const image = new Image(); image.src = node.getAttribute("href"); await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = image.width; canvas.height = image.height;
      const context = canvas.getContext("2d"); context.drawImage(image, 0, 0);
      const pixels = context.getImageData(0, 0, image.width, image.height).data;
      let missing = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i] === 0) missing++;
      return missing;
    });
    assert.equal(maskedPixels, custom.missing_count, "missing section data exposes the separate grey background rather than a zero-density color");
    report.checks.custom_plane = { interpolation: custom.interpolation, valid: custom.valid_count, missing: custom.missing_count };
    const before3d = JSON.parse((await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click())).bytes.toString("utf8"));
    const before3dSamples = sections.at(-1).values, before3dRequests = sectionRequests.length;
    await workbench.getByRole("button", { name: "Inspect this plane in 3D", exact: true }).click();
    await workbench.locator(".volume-3d-view").waitFor();
    assert.equal(await workbench.locator(".volume-2d-view").isVisible(), false, "the molecular orientation occupies one full view");
    const during3d = JSON.parse((await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click())).bytes.toString("utf8"));
    assert.equal(during3d.view, "3d"); assert.equal(during3d.clip, true);
    assert.deepEqual(during3d.slice.placement, before3d.slice.placement);
    assert.deepEqual(during3d.slice.definition, before3d.slice.definition, "3D clipping retains the actual physical point, normal and spans");
    await workbench.getByRole("button", { name: "2D section", exact: true }).click();
    await plot.waitFor();
    assert.equal(await workbench.locator(".volume-3d-view").isVisible(), false);
    const after3d = JSON.parse((await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click())).bytes.toString("utf8"));
    assert.equal(after3d.view, "2d"); assert.equal(after3d.clip, true);
    assert.deepEqual(after3d.slice.placement, before3d.slice.placement);
    assert.deepEqual(after3d.slice.definition, before3d.slice.definition);
    assert.equal(sections.at(-1).values, before3dSamples);
    assert.equal(sectionRequests.length, before3dRequests, "switching representation reuses the retained section samples");
    report.checks.representation_roundtrip = { clipping: true, same_physical_plane: true, reused_samples: true };

    await waitSection(() => workbench.getByLabel("Section placement", { exact: true }).selectOption("grid"));
    await workbench.getByLabel("Density section plane", { exact: true }).selectOption("2");
    const index = workbench.getByLabel("Density slice index", { exact: true });
    if (await index.inputValue() !== "8") await waitSection(() => workbench.getByRole("button", { name: "Center section", exact: true }).click());
    await workbench.getByLabel("Section color map", { exact: true }).selectOption("balance");
    await workbench.getByLabel("Density color limits", { exact: true }).selectOption("manual");
    await workbench.getByLabel("Density color minimum", { exact: true }).fill("-1");
    await workbench.getByLabel("Density color maximum", { exact: true }).fill("3");
    await workbench.getByLabel("Section scale transform", { exact: true }).selectOption("asinh");
    await workbench.getByLabel("Section asinh width", { exact: true }).fill("0.1");
    const raster = plot.locator('image[data-volume-section-raster="true"]');
    const zeroPixel = await raster.evaluate(async node => {
      const image = new Image(); image.src = node.getAttribute("href"); await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = image.width; canvas.height = image.height;
      const context = canvas.getContext("2d"); context.drawImage(image, 0, 0);
      return { size: [image.width, image.height], color: Array.from(context.getImageData(Math.floor(image.width / 2), Math.floor(image.height / 2), 1, 1).data) };
    });
    assert.deepEqual(zeroPixel.size, [17, 17]);
    assert.ok(zeroPixel.color.slice(0, 3).every((value, i) => Math.abs(value - [240, 240, 231][i]) <= 2), "zero remains the neutral signed color under asymmetric limits and asinh");
    assert.equal(zeroPixel.color[3], 255);
    report.checks.signed_asinh = zeroPixel;
    const nearestReference = await raster.evaluate(async node => {
      const image = new Image(); image.src = node.getAttribute("href"); await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = image.width; canvas.height = image.height;
      const context = canvas.getContext("2d"); context.drawImage(image, 0, 0);
      const col = 9, row = 7; // Interior negative sample, away from clipping and plot annotations.
      const matrix = node.transform.baseVal.consolidate().matrix;
      const points = [0, .23].map(offset => new DOMPoint((col + offset) / (image.width - 1), (row + offset) / (image.height - 1)).matrixTransform(matrix)).map(point => [point.x, point.y]);
      return { points, color: Array.from(context.getImageData(col, row, 1, 1).data), viewBox: node.ownerSVGElement.viewBox.baseVal.width };
    });
    const nearestPng = await download(page, () => workbench.getByRole("button", { name: "Section PNG", exact: true }).click());
    const exportedCellColors = await page.evaluate(async ({ source, reference }) => {
      const image = new Image(); image.src = source; await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = image.width; canvas.height = image.height;
      const context = canvas.getContext("2d"); context.drawImage(image, 0, 0);
      const scale = image.width / reference.viewBox;
      return reference.points.map(([x, y]) => Array.from(context.getImageData(Math.round(x * scale), Math.round(y * scale), 1, 1).data));
    }, { source: `data:image/png;base64,${nearestPng.bytes.toString("base64")}`, reference: nearestReference });
    report.checks.nearest_sample_export = { reference: nearestReference.color, exported: exportedCellColors };
    for (const color of exportedCellColors) assert.ok(color.every((channel, i) => Math.abs(channel - nearestReference.color[i]) <= 2), `PNG export preserves each nearest sample color: expected ${nearestReference.color}, observed ${color}`);

    await workbench.getByLabel("Density section contours", { exact: true }).check();
    await workbench.getByLabel("Section contour levels", { exact: true }).fill("-2, -1, -0.5, 0.5, 1, 2");
    await workbench.getByLabel("Section zero contour", { exact: true }).check();
    assert.deepEqual(await plot.locator("[data-contour-level]").evaluateAll(nodes => nodes.map(node => Number(node.getAttribute("data-contour-level"))).sort((a, b) => a - b)), [-2, -1, -.5, 0, .5, 1, 2]);
    const molecularControls = workbench.locator("details").filter({ has: page.locator("summary", { hasText: /^Molecular context$/ }) });
    if (await molecularControls.getAttribute("open") === null) await molecularControls.locator("summary").click();
    await workbench.getByLabel("Section molecular context", { exact: true }).check();
    await workbench.getByLabel("Section atom labels", { exact: true }).check();
    await workbench.getByLabel("Section atom slab thickness", { exact: true }).fill("0.2");
    await plot.locator('.volume-section-atom[data-orca-index="0"]').waitFor();
    assert.ok((await plot.textContent()).includes("0-C"), "molecular section labels preserve zero-based ORCA atom identity");
    assert.ok(Number.isFinite(Number(await plot.locator('.volume-section-atom[data-orca-index="0"]').getAttribute("data-distance"))));
    assert.equal(await plot.locator('.volume-section-atom[data-orca-index="4"]').count(), 0, "atom at z=1 is not portrayed as lying in the z=0 overlay slab");
    await workbench.getByLabel("Section contour-only", { exact: true }).check();
    assert.equal(await raster.count(), 0, "contour-only view hides the color field");
    assert.equal(await plot.locator('[data-volume-section-mask="true"]').count(), 1, "contour-only mode retains the separate missing-data mask");
    assert.ok(await plot.locator("[data-contour-level]").count() > 0);
    await workbench.getByLabel("Section contour-only", { exact: true }).uncheck();
    const beforeZoom = await plot.getAttribute("data-zoom");
    await workbench.getByRole("button", { name: "Zoom section in", exact: true }).click();
    assert.ok(Number(await plot.getAttribute("data-zoom")) > Number(beforeZoom));
    const gridZoom = await plot.getAttribute("data-zoom");
    await waitSection(() => workbench.getByRole("button", { name: "Next section", exact: true }).click());
    assert.equal(await index.inputValue(), "9");
    assert.equal(await plot.getAttribute("data-zoom"), gridZoom, "parallel native grid slices retain zoom");
    await waitSection(() => workbench.getByRole("button", { name: "Previous section", exact: true }).click());
    assert.equal(await index.inputValue(), "8");
    assert.equal(await plot.getAttribute("data-zoom"), gridZoom);
    await workbench.getByRole("button", { name: "Reset section view", exact: true }).click();
    const hit = plot.getByRole("button", { name: "Inspect section samples. Click to pin; arrow keys move between samples.", exact: true });
    await hit.hover();
    await workbench.getByRole("button", { name: "Pin sample", exact: true }).click();
    await workbench.getByRole("button", { name: "Unpin sample", exact: true }).click();
    await hit.focus(); await hit.press("ArrowRight");
    await workbench.getByRole("button", { name: "Pin sample", exact: true }).click();
    await workbench.getByRole("button", { name: "Unpin sample", exact: true }).waitFor();
    await page.mouse.move(2, 2);
    assert.ok(await workbench.getByRole("button", { name: "Unpin sample", exact: true }).isVisible(), "a pinned probe survives pointer departure");
    const pinnedReadout = await workbench.locator(".volume-section-readout").textContent();
    await workbench.getByRole("button", { name: "Zoom section in", exact: true }).click();
    assert.equal(await workbench.locator(".volume-section-readout").textContent(), pinnedReadout, "zoom does not alter the pinned physical sample");
    const profile = workbench.locator("details").filter({ has: page.locator("summary", { hasText: "Line profile through pinned sample" }) });
    if (await profile.getAttribute("open") === null) await profile.locator("summary").click();
    await workbench.getByLabel("Profile direction", { exact: true }).selectOption("u");
    const profileCsv = await download(page, () => workbench.getByRole("button", { name: "Profile data CSV", exact: true }).click());
    const profileRows = profileCsv.bytes.toString("utf8").trim().split(/\r?\n/);
    assert.equal(profileRows[0], "distance_A,x_A,y_A,z_A,column,row,value,units");
    assert.equal(profileRows.length, n + 1);
    for (const row of profileRows.slice(1)) { const values = row.split(",").slice(0, 7).map(Number); assert.ok(Math.abs(values[6] - affine(...values.slice(1, 4))) < 2e-11, "profile CSV contains raw field values, not color-transformed values"); }
    report.checks.interaction = { zoom: "passed", parallel_plane_zoom: "passed", pinned_probe: "passed", profile_csv: profileCsv.bytes.length };

    const csv = await download(page, () => workbench.getByRole("button", { name: "Section data CSV", exact: true }).click());
    const rows = csv.bytes.toString("utf8").trim().split(/\r?\n/);
    assert.equal(rows.length, n * n + 1);
    for (const row of rows.slice(1)) { const values = row.split(",").slice(0, 6).map(Number); assert.ok(Math.abs(values[5] - affine(...values.slice(2, 5))) < 2e-11); }
    const png = await download(page, () => workbench.getByRole("button", { name: "Section PNG", exact: true }).click());
    assert.equal(png.bytes.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
    const pngInventory = await page.evaluate(async source => {
      const image = new Image(); image.src = source; await image.decode();
      const canvas = document.createElement("canvas"); canvas.width = 160; canvas.height = 120;
      const context = canvas.getContext("2d"); context.drawImage(image, 0, 0, 160, 120);
      const pixels = context.getImageData(0, 0, 160, 120).data;
      let colored = 0;
      for (let i = 0; i < pixels.length; i += 4) if (pixels[i + 3] && Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) - Math.min(pixels[i], pixels[i + 1], pixels[i + 2]) > 30) colored++;
      return { width: image.width, height: image.height, colored };
    }, `data:image/png;base64,${png.bytes.toString("base64")}`);
    assert.ok(pngInventory.width >= 600 && pngInventory.height >= 300 && pngInventory.colored > 100, "exported PNG decodes with the actual section color field");
    const svg = await download(page, () => workbench.getByRole("button", { name: "Section SVG", exact: true }).click());
    const svgText = svg.bytes.toString("utf8");
    assert.match(svgText, /data-volume-section-raster/); assert.match(svgText, /data:image\/png;base64,/);
    assert.match(svgText, /image-rendering:\s*pixelated/, "SVG export retains the field's nearest-sample display semantics");
    assert.doesNotMatch(svgText, /<foreignObject|<canvas/);
    assert.match(svgText, /0-C/); assert.match(svgText, /asinh/i);
    const settingsDownload = await download(page, () => workbench.getByRole("button", { name: "Save view settings", exact: true }).click());
    const settings = JSON.parse(settingsDownload.bytes.toString("utf8"));
    assert.equal(settings.slice.color_scale, "asinh"); assert.equal(settings.slice.asinh_softening, .1);
    assert.equal(settings.slice.definition.ok, true); assert.equal(settings.slice.zeroContour, true);
    assert.deepEqual(settings.slice.contour_levels, [-2, -1, -.5, .5, 1, 2]);
    assert.equal(settings.slice.molecule_overlay, true); assert.equal(settings.slice.atom_labels, true);
    assert.equal(settings.slice.atom_overlay_thickness_angstrom, .2);
    assert.equal(settings.slice.plot_view.zoom, 1.5);
    assert.equal(settings.slice.plot_view.probe.pinned, true);
    assert.ok(settings.slice.plot_view.probe.point_angstrom.every(Number.isFinite));
    assert.deepEqual(settings.slice.plot_view.profile, { direction: "u", open: true });
    fs.writeFileSync(path.join(output, "section-export.png"), png.bytes);
    fs.writeFileSync(path.join(output, "section-export.svg"), svg.bytes);
    fs.writeFileSync(path.join(output, "section-data.csv"), csv.bytes);
    fs.writeFileSync(path.join(output, "profile-data.csv"), profileCsv.bytes);
    fs.writeFileSync(path.join(output, "section-view.json"), settingsDownload.bytes);
    report.checks.exports = { png_bytes: png.bytes.length, png: pngInventory, svg_bytes: svg.bytes.length, csv_samples: rows.length - 1 };

    for (const viewport of [{ width: 1280, height: 1000 }, { width: 1008, height: 1000 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      await page.waitForTimeout(100); // Allow the responsive SVG's ResizeObserver to update its viewBox.
      const withControls = await workbench.evaluate(node => ({ width: node.getBoundingClientRect().width, scrollWidth: node.scrollWidth, clientWidth: node.clientWidth }));
      assert.ok(withControls.width <= viewport.width + 2 && withControls.scrollWidth <= withControls.clientWidth + 2, "the expanded section inspector fits the browser width");
      if (viewport.width < 720) await page.screenshot({ path: path.join(output, `section-controls-${viewport.width}.png`), fullPage: true });
      if (viewport.width < 720 && await workbench.getByRole("button", { name: "Hide controls", exact: true }).isVisible()) await workbench.getByRole("button", { name: "Hide controls", exact: true }).click();
      await plot.scrollIntoViewIfNeeded();
      const dimensions = await workbench.evaluate(node => ({ width: node.getBoundingClientRect().width, scrollWidth: node.scrollWidth, clientWidth: node.clientWidth }));
      assert.ok(dimensions.width <= viewport.width + 2 && dimensions.scrollWidth <= dimensions.clientWidth + 2, "section controls and plot fit without horizontal overflow");
      const textSizes = await plot.locator("text").evaluateAll(nodes => nodes.filter(node => /^[−+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?$/.test(node.textContent.trim())).map(node => {
        const matrix = node.getScreenCTM();
        return matrix ? parseFloat(getComputedStyle(node).fontSize) * Math.hypot(matrix.a, matrix.b) : 0;
      }));
      assert.ok(textSizes.length >= 4, "the section presents numeric axis/legend ticks");
      const minimumTickPx = Math.min(...textSizes);
      if (viewport.width >= 1000) assert.ok(minimumTickPx >= 8, `desktop numeric ticks remain readable (${minimumTickPx.toFixed(2)} screen pixels)`);
      assert.equal(await workbench.locator(".volume-3d-view").isVisible(), false);
      await page.screenshot({ path: path.join(output, `section-${viewport.width}.png`), fullPage: true });
      report.layouts.push({ viewport, ...dimensions, minimum_tick_px: minimumTickPx });
    }
    assert.deepEqual(errors, [], "no unhandled browser errors");
    report.status = "passed";
    console.log("PASS: actual-backend grid/atom/custom sections, affine interpolation, outside-grid mask, invalid-plane export refusal, 2D/3D plane identity, signed asinh zero, molecular labels, pinned probes, retained zoom, profiles, exports and 1280/1008/390 layouts.");
  } catch (error) {
    report.status = "failed"; report.error = String(error); report.browser_errors = errors;
    await page.screenshot({ path: path.join(output, "failure.png"), fullPage: true }).catch(() => {});
    throw error;
  } finally {
    fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
  try { await run(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
