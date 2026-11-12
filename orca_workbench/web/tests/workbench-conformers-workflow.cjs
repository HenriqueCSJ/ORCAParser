const assert = require("node:assert/strict");
const { chromium } = require("playwright");
async function downloadedText(page, action) {
  const pending = page.waitForEvent("download");
  await action();
  const stream = await (await pending).createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}
async function main() {
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  const ensemble = [
    { conformer: 1, relative_energy_kcal_mol: 0, degeneracy: 1, percent_total: 90, percent_cumulative: 90 },
    { conformer: 2, relative_energy_kcal_mol: 1, degeneracy: 1, percent_total: 9, percent_cumulative: 99 },
    { conformer: 3, relative_energy_kcal_mol: 2, degeneracy: 1, percent_total: 1, percent_cumulative: 100 }
  ];
  const properties = { goat: { temperature_K: 298.15, conformer_energy_window_kcal_mol: 3, ensemble } };
  const job = { id: "conformer-fixture", batch_id: "fixture", name: "conformer-fixture.out", path: "/fixture/conformer-fixture.out", status: "parsed", warnings: [], output_paths: [] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Conformer fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
    else if (pathname.endsWith("/provenance")) body = { text: "Synthetic conformer fixture", warnings: [] };
    else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  async function load() {
    await page.goto(process.env.WORKBENCH_URL || "http://127.0.0.1:8766/");
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Conformers", exact: true }).click();
    await page.locator(".conformer-ranked-row").first().waitFor();
  }
  async function protocol() {
    const drawer = page.locator("details").filter({ has: page.getByText("Conformer method notes and exports", { exact: true }) });
    if (!(await drawer.getAttribute("open"))) {
      if (!(await drawer.evaluate(element => element.open))) await page.getByText("Conformer method notes and exports", { exact: true }).click();
    }
    return JSON.parse(await downloadedText(page, () => page.getByRole("button", { name: "Export conformer protocol", exact: true }).click()));
  }
  try {
    await load();
    assert.equal(await page.getByLabel("Conformer population basis", { exact: true }).inputValue(), "reported");
    await page.getByLabel("Conformer population cutoff value", { exact: true }).fill("10");
    await page.getByLabel("Conformer temperature", { exact: true }).fill("100");
    assert.equal(await page.locator(".conformer-export-box strong").innerText(), "1/3");
    await page.getByLabel("Conformer temperature", { exact: true }).fill("1000");
    assert.equal(await page.locator(".conformer-export-box strong").innerText(), "1/3", "Reported basis is unchanged by comparison temperature");
    await page.getByLabel("Conformer population basis", { exact: true }).selectOption("recomputed");
    assert.equal(await page.locator(".conformer-export-box strong").innerText(), "3/3");
    const hotProtocol = await protocol();
    assert.equal(hotProtocol.curation.populationBasis, "recomputed");
    assert.equal(hotProtocol.curation.retainedCount, 3);
    assert.equal(hotProtocol.weighting.temperatureK, 1000);
    assert.equal(hotProtocol.weighting.allConformers[1].orca_percent_total, 9);
    assert.equal(hotProtocol.weighting.allConformers[1].reported_temperature_K, 298.15);
    assert.ok(hotProtocol.weighting.allConformers[1].selected_population_percent > 10);
    const retainedCsv = await downloadedText(page, () => page.getByRole("button", { name: "Export retained CSV", exact: true }).click());
    assert.equal(retainedCsv.trim().split(/\r?\n/).length, 4);
    assert.ok(retainedCsv.includes("population_basis") && retainedCsv.includes("recomputed") && retainedCsv.includes("retention_status"));
    await page.getByLabel("Conformer temperature", { exact: true }).fill("100");
    assert.equal(await page.locator(".conformer-export-box strong").innerText(), "1/3");

    properties.goat.ensemble = [...ensemble, { conformer: 4, degeneracy: 1, percent_total: 0.5, note: "missing-energy-tail" }];
    await load();
    assert.equal(await page.locator(".conformer-ranked-row").count(), 4);
    assert.ok((await page.locator(".conformer-ranked-row").filter({ hasText: "#4" }).innerText()).includes("retention unknown"));
    await page.getByLabel("Conformer population basis", { exact: true }).selectOption("recomputed");
    assert.equal(await page.locator(".conformer-ranked-row.unknown").count(), 4);
    assert.equal(await page.locator(".goat-population-stick").count(), 0, "Unavailable populations cannot become zero-height plotted weights");
    const unknownProtocol = await protocol();
    assert.equal(unknownProtocol.curation.excludedCount, 0);
    assert.equal(unknownProtocol.curation.unknownCount, 4);
    assert.equal(unknownProtocol.curation.retainedPopulationPercent, null);
    assert.equal(unknownProtocol.selectedConformer.retained, null);
    assert.ok(unknownProtocol.weighting.allConformers.every(row => row.selected_population_percent === null && row.retention_status === "unknown"));
    const fullCsv = await downloadedText(page, () => page.getByRole("button", { name: "Export full ensemble CSV", exact: true }).click());
    assert.equal(fullCsv.trim().split(/\r?\n/).length, 5);
    assert.ok(fullCsv.includes("missing-energy-tail") && fullCsv.includes("incomplete ensemble energies"));

    properties.goat.ensemble = ensemble.map(({ degeneracy, ...row }) => row);
    await load();
    await page.getByLabel("Conformer population basis", { exact: true }).selectOption("recomputed");
    assert.equal(await page.locator(".conformer-ranked-row.unknown").count(), 3);
    await page.getByLabel("Conformer degeneracy basis", { exact: true }).selectOption("equal");
    assert.equal(await page.locator(".conformer-ranked-row.unknown").count(), 0);
    const equalProtocol = await protocol();
    assert.equal(equalProtocol.weighting.degeneracyBasis, "equal");
    assert.ok(equalProtocol.weighting.allConformers.every(row => row.degeneracy === null && row.recomputation_degeneracy === 1 && row.degeneracy_basis === "equal"));
    assert.deepEqual(errors, []);
    console.log("Conformer workflow passed: basis/temperature drive retention and real exports; missing evidence remains unknown; equal degeneracy is explicit.");
  } finally { await context.close(); await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
