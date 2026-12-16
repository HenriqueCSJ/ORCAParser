// Complete NBO access and actual CSV download with unmapped synthetic orbitals.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright");
async function downloadText(page, action) {
  const pending = page.waitForEvent("download");
  await action();
  const stream = await (await pending).createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}
async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
  await server.listen();
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  page.on("console", message => { if (/same key/i.test(message.text())) errors.push(message.text()); });
  const rows = Array.from({ length: 1601 }, (_, index) => ({
    nbo_index: index + 1, character_class: "LP", occupancy: 1.9, energy_Eh: -0.5,
    atom1_orca_index: 0, atom1_symbol: "N", atom2_orca_index: null, atom2_symbol: null
  }));
  rows[1].nbo_index = rows[0].nbo_index;
  rows.push({ nbo_index: 1602, character_class: "BD*", occupancy: 0.01, note: "unmapped-tail-marker" });
  rows.push({ character_class: "unknown", occupancy: null, note: "no-index-or-atoms" });
  const properties = {
    geometry: { atoms: [{ symbol: "N", x: 0, y: 0, z: 0 }, { symbol: "C", x: 1.4, y: 0, z: 0 }] },
    nbo: { nbo_block_index: 2, nbo_block_count: 3, stage: "CASSCF", density_kind: "state-specific", root: 1,
      npa_summary: [{ atom: "N", index: 1, natural_charge: -0.3 }, { atom: "C", index: 2, natural_charge: 0.3 }],
      nbo_summary: rows, nbo_orbitals: [{ nbo_index: 9000, character_class: "LP", note: "detail-source-unmapped" }] }
  };
  const job = { id: "nbo-fixture", batch_id: "fixture", name: "nbo-fixture.out", path: "/fixture/nbo-fixture.out", status: "parsed", warnings: [], output_paths: [] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "NBO fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
    else if (pathname.endsWith("/provenance")) body = { text: "Synthetic NBO fixture", warnings: [] };
    else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  try {
    await page.goto(process.env.WORKBENCH_URL || `http://127.0.0.1:${server.httpServer.address().port}/`);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "NBO", exact: true }).click();
    const workspace = page.locator(".nbo-workspace");
    const table = workspace.locator(".table-preview").filter({ has: page.getByRole("heading", { name: "Localized NBO orbitals", exact: true }) });
    assert.ok((await workspace.locator(".nbo-metric-card").filter({ hasText: "Localized NBOs" }).innerText()).includes("1603"));
    assert.equal(await page.getByLabel("Localized NBO source", { exact: true }).locator("option").count(), 2);
    const scene = workspace.locator("#moleculeStructurePlot");
    assert.equal(await workspace.locator("#nboLocalizedMap").count(), 0, "NBO must not render its own molecular scene");
    assert.equal(await scene.locator(".molecule-atom-core").count(), 2);
    assert.ok(await scene.locator(".molecule-bond").count() > 0, "Normal scaffold bonds remain visible for lone-pair-only data");
    assert.equal(await page.getByLabel("Atom property", { exact: true }).inputValue(), "element", "NBO starts with the same element styling as Geometry");
    assert.equal(await scene.locator(".molecule-annotation").count(), 0, "Orbital annotations are opt-in");
    await workspace.getByRole("button", { name: "Fit molecule view", exact: true }).click();
    await page.getByLabel("NBO class", { exact: true }).selectOption("all");
    await page.getByLabel("Show NBO annotations", { exact: true }).check();
    assert.equal(await scene.locator(".molecule-atom-annotation").count(), 220, "Only the overview applies its stated rendering budget");
    const readout = await page.getByLabel("NBO mapping summary", { exact: true }).innerText();
    assert.ok(readout.includes("2 lack a supported atom mapping"));
    assert.ok(readout.includes("All 1603 source rows remain"));
    await table.getByRole("button", { name: "Inspect NBO", exact: true }).first().click();
    assert.equal(await scene.locator(".molecule-atom-annotation").count(), 1);
    assert.equal(await scene.locator(".molecule-atom-annotation").getAttribute("data-atom-rows"), "1", "ORCA atom 0 maps to coordinate row 1 once");
    await scene.scrollIntoViewIfNeeded();
    const initialRotation = await scene.getAttribute("data-rotation-y");
    const box = await scene.boundingBox();
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4);
    await page.mouse.down(); await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.5, { steps: 8 }); await page.mouse.up();
    assert.notEqual(await scene.getAttribute("data-rotation-y"), initialRotation, "NBO uses shared interactive rotation");
    assert.equal(await scene.locator(".molecule-atom-annotation").count(), 1, "Annotation survives camera changes");
    await workspace.locator(".molecule-tool-menu-export summary").click();
    const svg = await downloadText(page, () => workspace.getByRole("button", { name: "Export SVG", exact: true }).click());
    assert.ok(svg.includes("molecule-atom-annotation") && svg.includes("data-atom-rows=\"1\""), "Shared SVG includes the selected NBO annotation");
    assert.ok(svg.includes("molecule-atom-core") && svg.includes("molecule-bond"));
    const html = await downloadText(page, () => workspace.getByRole("button", { name: "Export standalone HTML", exact: true }).click());
    assert.ok(html.includes("molecule-atom-annotation") && html.includes("geometry_source"));
    assert.ok(html.includes("annotations"), "Standalone view retains machine-readable annotation identities");
    const standalone = await context.newPage();
    standalone.on("pageerror", error => errors.push(String(error)));
    await standalone.setContent(html);
    const exportedScene = standalone.locator("#standaloneSceneSvg");
    assert.equal(await exportedScene.locator(".molecule-atom-annotation").count(), 1, "Interactive standalone renderer retains NBO annotations after initial redraw");
    await standalone.getByRole("button", { name: "Fit", exact: true }).click();
    await standalone.getByRole("button", { name: "Reset 3D", exact: true }).click();
    assert.equal(await exportedScene.locator(".molecule-atom-annotation").getAttribute("data-atom-rows"), "1");
    const exportBox = await exportedScene.boundingBox();
    const initialExportRotation = await exportedScene.getAttribute("data-rotation-y");
    await standalone.mouse.move(exportBox.x + exportBox.width * 0.4, exportBox.y + exportBox.height * 0.4);
    await standalone.mouse.down(); await standalone.mouse.move(exportBox.x + exportBox.width * 0.55, exportBox.y + exportBox.height * 0.5, { steps: 8 }); await standalone.mouse.up();
    assert.notEqual(await exportedScene.getAttribute("data-rotation-y"), initialExportRotation);
    assert.equal(await exportedScene.locator(".molecule-atom-annotation").count(), 1, "Annotations survive standalone 3D rotation");
    await standalone.close();
    await workspace.locator(".molecule-tool-menu-export summary").click();
    await workspace.getByRole("button", { name: "Clear NBO selection", exact: true }).click();
    await table.getByRole("textbox", { name: "Search Localized NBO orbitals", exact: true }).fill("unmapped-tail-marker");
    assert.equal(await table.locator("tbody tr").count(), 1, "An unmapped entry after1500 remains searchable");
    assert.ok((await table.locator("tbody").innerText()).includes("atom indices not reported"));
    const csv = await downloadText(page, () => table.getByRole("button", { name: "Export table", exact: true }).click());
    assert.equal(csv.trim().split(/\r?\n/).length, 1604, "Full CSV preserves all rows despite the map limit and table search");
    assert.ok(csv.includes("unmapped-tail-marker"));
    assert.ok(csv.includes("source_block_index"));
    assert.ok(csv.includes("source_density_kind"));
    await page.getByLabel("Localized NBO source", { exact: true }).selectOption("nbo_orbitals");
    assert.equal(await scene.locator(".molecule-annotation").count(), 0, "An unmapped-only source cannot draw a molecular orbital overlay");
    assert.ok((await page.getByLabel("NBO mapping summary", { exact: true }).innerText()).includes("1 lack a supported atom mapping"));
    assert.ok((await table.locator("tbody").innerText()).includes("9000"));
    const detailCsv = await downloadText(page, () => table.getByRole("button", { name: "Export table", exact: true }).click());
    assert.ok(detailCsv.includes("nbo.nbo_orbitals"));
    await page.getByLabel("Localized NBO source", { exact: true }).selectOption("nbo_summary");
    await table.getByRole("textbox", { name: "Search Localized NBO orbitals", exact: true }).fill("");
    await page.getByLabel("Show NBO annotations", { exact: true }).uncheck();
    await scene.scrollIntoViewIfNeeded();
    fs.mkdirSync(path.resolve(__dirname, "../../../output/playwright"), { recursive: true });
    await workspace.locator(".nbo-map-panel").screenshot({ path: path.resolve(__dirname, "../../../output/playwright/nbo-shared-viewer.png") });
    properties.geometry_other = { atoms: [{ symbol: "C", x: 0, y: 0, z: 0 }, { symbol: "N", x: 1.4, y: 0, z: 0 }] };
    properties.nbo.nbo_summary = [{ nbo_index: 1, character_class: "BD", occupancy: 1.95,
      atom1_nbo_index: 1, atom1_symbol: "N", atom2_nbo_index: 2, atom2_symbol: "C" }];
    await page.reload();
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "NBO", exact: true }).click();
    assert.equal(await scene.count(), 0, "Multiple coordinate tables require an explicit choice");
    await page.getByLabel("NBO coordinates", { exact: true }).selectOption({ label: "Geometry / Atoms" });
    await page.getByLabel("Show NBO annotations", { exact: true }).check();
    assert.equal(await scene.locator(".molecule-pair-annotation").getAttribute("data-atom-rows"), "1,2", "Printed NBO atom indices are already 1-based");
    assert.equal(await page.getByLabel("Atom property", { exact: true }).locator('option[value="charge-npa"]').count(), 1, "Compatible NPA coloring is supplied to the shared viewer");
    await page.getByLabel("NBO coordinates", { exact: true }).selectOption({ label: "Geometry Other / Atoms" });
    assert.equal(await scene.locator(".molecule-annotation").count(), 0, "Conflicting element identities cannot be overlaid on another geometry");
    assert.equal(await page.getByLabel("Atom property", { exact: true }).locator('option[value="charge-npa"]').count(), 0, "Conflicting NPA atom identities cannot color the molecule");
    assert.deepEqual(errors, []);
    console.log("NBO workflow passed: shared viewer, rotation, selected annotations and shared SVG/HTML exports; all 1603 rows, complete CSV and honest atom mapping.");
  } finally { await context.close(); await browser.close(); await server.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
