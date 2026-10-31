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
  const atoms = Array.from({ length: 300 }, (_, index) => ({ symbol: "C", x: (index % 20) * 3, y: Math.floor(index / 20) * 3, z: 0 }));
  const charges = Array.from({ length: 300 }, (_, index) => ({ index, symbol: "C", charge: index === 299 ? 1 : 0 }));
  const properties = {
    geometry: { atoms }, mulliken: { atomic_charges: charges }, loewdin: { atomic_charges: charges.map(row => ({ ...row, charge: 0 })) },
    solvation: { summary: { input_model: "CPCM", primary_model: "CPCM" } }
  };
  const job = { id: "property-fixture", batch_id: "fixture", name: "property-fixture.out", path: "/fixture/property-fixture.out", status: "parsed", warnings: [], output_paths: [] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Property fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
    else if (pathname.endsWith("/provenance")) body = { text: "Synthetic property fixture", warnings: [] };
    else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
    else if (pathname.includes("molecule") && pathname.includes("graph")) body = { rdkit_available: false, coordinates: [], bonds: [], warnings: ["No graph requested by this fixture"], selected_source: "fixture", bond_count: 0 };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  const url = process.env.WORKBENCH_URL || "http://127.0.0.1:8766/";
  async function load(module) {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: module, exact: true }).click();
  }
  try {
    await load("Populations");
    await page.getByLabel(/Sort atoms/i).selectOption("atom");
    const scatter = page.locator(".population-scatter-panel");
    assert.match(await scatter.innerText(), /RMS 0\.0577 across all 300 paired atom/);
    assert.equal(await scatter.locator("circle").count(), 240);
    const table = page.locator(".population-atom-table-panel .table-preview");
    await table.getByRole("button", { name: "Last page", exact: true }).click();
    const last = table.locator("tbody tr").filter({ hasText: "C300" });
    await last.getByRole("button", { name: "Select atom", exact: true }).click();
    assert.ok((await scatter.locator("circle.selected title").textContent()).includes("C300"), "Table selection exposes an atom outside the initial plot display budget");
    await page.getByLabel(/Sort atoms/i).selectOption("delta");
    assert.match(await scatter.innerText(), /RMS 0\.0577 across all 300 paired atom/, "Sorting cannot change the full-scope RMS");
    await table.getByRole("textbox", { name: "Search Atom population comparisons", exact: true }).fill("C300");
    assert.equal(await table.locator("tbody tr").count(), 1);
    const csv = await downloadedText(page, () => table.getByRole("button", { name: "Export table", exact: true }).click());
    assert.equal(csv.trim().split(/\r?\n/).length, 301);
    assert.ok(csv.includes("active_source") && csv.includes("reference_source") && csv.includes("C300"));

    for (const [summary, expected, consistent] of [
      [{ input_model: "CPCM", primary_model: "CPCM" }, "unknown", null],
      [{ output_model: "CPCM", primary_model: "CPCM" }, "unknown", null],
      [{}, "unknown", null],
      [{ input_model: "CPCM", output_model: "CPCM", primary_model: "CPCM" }, "aligned", true],
      [{ input_model: "SMD", output_model: "CPCM", primary_model: "CPCM" }, "mismatched", false]
    ]) {
      properties.solvation.summary = summary;
      await load("Solvation");
      assert.equal(await page.locator(".solvation-hero-panel .density-badge").innerText(), `input/output ${expected}`);
      assert.equal(await page.locator(".solvation-model-panel .density-badge").innerText(), expected);
      await page.getByText("Solvation method notes and exports", { exact: true }).click();
      const json = JSON.parse(await downloadedText(page, () => page.getByRole("button", { name: "Export solvation protocol", exact: true }).click()));
      assert.equal(json.model.inputOutputConsistent, consistent);
      assert.equal(json.model.inputOutputAlignment, expected);
      assert.equal(json.comparabilityLedger.model.inputOutputAlignment, expected);
      if (expected === "unknown") assert.ok(!json.comparabilityLedger.rows.some(row => /input-output aligned/.test(row.currentEvidence)));
      if (!summary.output_model) assert.equal(json.model.outputModel, "N/A", "An input-derived primary model must not be exported as output evidence");
    }
    assert.deepEqual(errors, []);
    console.log("Population/solvation workflow passed: complete RMS/grid/selection/CSV and unknown, aligned, mismatched UI/JSON states.");
  } catch (error) { console.error((await page.locator("body").innerText()).slice(-9000)); throw error; }
  finally { await context.close(); await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
