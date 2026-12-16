// Real browser interactions and downloaded bytes over synthetic parser payloads.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

function parseCsv(text) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') { cell += '"'; index += 1; }
      else quoted = !quoted;
    } else if (!quoted && char === ",") { row.push(cell); cell = ""; }
    else if (!quoted && (char === "\n" || char === "\r")) {
      if (char === "\r" && text[index + 1] === "\n") index += 1;
      row.push(cell); if (row.some(value => value.length)) rows.push(row); row = []; cell = "";
    } else cell += char;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  const [columns, ...values] = rows;
  return values.map(values => Object.fromEntries(columns.map((column, index) => [column, values[index]])));
}

async function downloadText(page, click) {
  const pending = page.waitForEvent("download");
  await click();
  const download = await pending;
  const stream = await download.createReadStream();
  assert.ok(stream, "Downloaded bytes are available");
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { filename: download.suggestedFilename(), text: Buffer.concat(chunks).toString("utf8") };
}

async function loadFixture(page, url) {
  const primary = Array.from({ length: 120 }, (_, index) => ({ state: index + 1, energy_eV: 1 + index / 10, oscillator_strength: 0.1 }));
  const properties = { tddft: {
    primary_absorption: primary,
    comparison_absorption: primary.map(row => ({ ...row, oscillator_strength: 0.2 })),
    signed_cd: primary.map(({ state, energy_eV }) => ({ state, energy_eV, rotatory_strength: -0.5 }))
  } };
  const job = { id: "spectra", batch_id: "fixture", name: "spectra-fixture.out", path: "/fixture/spectra-fixture.out", status: "parsed", warnings: [], output_paths: [] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Synthetic Spectra regression", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname === "/api/jobs/spectra/properties") body = { property_keys: ["tddft"], properties };
    else if (pathname === "/api/jobs/spectra/provenance") body = { text: "Synthetic fixture; no calculation", warnings: [] };
    else if (pathname === "/api/jobs/spectra/snapshots") body = { snapshots: {} };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  await page.goto(url);
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await page.locator(".job-row").waitFor();
  await page.getByRole("button", { name: "Spectra", exact: true }).click();
  await page.locator(".spectra-master-svg").waitFor();
  const options = await page.getByLabel("Active spectral dataset", { exact: true }).locator("option").evaluateAll(nodes => nodes.map(node => ({ value: node.value, label: node.textContent })));
  const findDataset = phrase => {
    const option = options.find(option => phrase.test(option.label));
    assert.ok(option, `Expected dataset ${phrase}; got ${JSON.stringify(options)}`);
    return option.value;
  };
  const ids = { primary: findDataset(/primary.*absorption/i), comparison: findDataset(/comparison.*absorption/i), cd: findDataset(/signed.*cd/i) };
  await page.getByLabel("Active spectral dataset", { exact: true }).selectOption(ids.primary);
  return ids;
}

async function testRowsAndDownload(page) {
  await page.getByLabel("Master spectra FWHM", { exact: true }).fill("0.04");
  const peaks = page.locator(".spectra-peak-table");
  await peaks.getByLabel("Rows shown for Spectral peaks", { exact: true }).selectOption("all");
  const peakCount = await peaks.locator("tbody tr").count();
  const lastPeak = peaks.locator("tbody tr").last();
  await lastPeak.getByRole("button", { name: "Select peak", exact: true }).click();
  assert.equal(await lastPeak.getAttribute("data-selected"), "true");
  assert.ok((await page.locator(".spectra-annotation-card").innerText()).includes(`Peak ${peakCount} selected`));

  await page.getByLabel("Spectra data tabs", { exact: true }).getByRole("button", { name: "sticks", exact: true }).click();
  const sticks = page.locator(".spectra-stick-table");
  await sticks.getByRole("button", { name: "Last page", exact: true }).click();
  assert.ok((await sticks.locator("tbody").innerText()).includes("State 120"), "Paging reaches the last transition beyond the former eighty-row cap");
  await sticks.getByLabel("Search Spectral transitions and modes", { exact: true }).fill("State 120");
  assert.equal(await sticks.locator("tbody tr").count(), 1);
  await sticks.getByRole("button", { name: "Select transition or mode", exact: true }).click();
  assert.equal(await sticks.locator("tbody tr").getAttribute("data-selected"), "true");
  assert.equal(await page.locator(".spectra-selection-card strong").first().innerText(), "State 120");
  assert.equal(await page.locator(".spectra-master-stick.selected").count(), 1);
  await sticks.getByLabel("Search Spectral transitions and modes", { exact: true }).fill("");
  await sticks.getByLabel("Rows shown for Spectral transitions and modes", { exact: true }).selectOption("all");
  assert.equal(await sticks.locator("tbody tr").count(), 120);
  await sticks.getByRole("button", { name: "Sort Spectral transitions and modes by Position / eV", exact: true }).click();
  await sticks.getByRole("button", { name: "Sort Spectral transitions and modes by Position / eV", exact: true }).click();
  assert.ok((await sticks.locator("tbody tr").first().innerText()).includes("State 120"), "Sorting preserves each transition's original identity");

  await page.getByLabel("Master spectra axis", { exact: true }).selectOption("nm");
  await page.locator(".spectra-export-menu summary").click();
  const result = await downloadText(page, () => page.getByRole("button", { name: "Export master sticks CSV", exact: true }).click());
  assert.equal(result.filename, "orca-spectra-master-sticks.csv");
  const rows = parseCsv(result.text);
  assert.equal(rows.length, 120);
  const first = rows.find(row => row.label === "State 1");
  const last = rows.find(row => row.label === "State 120");
  assert.equal(first.axis_unit, "nm");
  assert.equal(first.raw_axis_unit, "eV");
  assert.equal(Number(first.raw_x), 1);
  assert.ok(Math.abs(Number(first.x) - 1239.841984) < 1e-9);
  assert.equal(Number(last.raw_x), 12.9);
  assert.ok(Math.abs(Number(last.x) - 1239.841984 / 12.9) < 1e-9);
  assert.equal(last.source_row, "120");
  assert.ok(last.stick_id.length > 0);
  await page.locator(".spectra-export-menu summary").click();
  return { peakCount, transitionCount: rows.length };
}

async function testComparisons(page, ids) {
  const master = page.locator(".spectra-master-workbench");
  const plot = page.locator(".spectra-master-svg");
  await page.getByLabel("Master spectra axis", { exact: true }).selectOption("eV");
  await page.getByLabel("Comparison spectral dataset", { exact: true }).selectOption(ids.cd);
  assert.equal(await master.getAttribute("data-comparison-status"), "overlay-only");
  assert.ok(Number(await plot.getAttribute("data-y-min")) < -0.5, "Negative signed overlay is inside the axis domain");
  assert.equal(await plot.locator(".spectra-master-curve.comparison").count(), 1);
  assert.equal(await plot.locator(".spectra-master-curve.residual").count(), 0, "Different signal quantities do not produce a residual");

  await page.getByLabel("Comparison spectral dataset", { exact: true }).selectOption(ids.comparison);
  assert.equal(await master.getAttribute("data-comparison-status"), "quantitative");
  assert.ok(Number(await plot.getAttribute("data-y-min")) < 0, "Negative residuals remain visible for two positive spectra");
  await page.locator(".spectra-export-menu summary").click();
  const quantitative = await downloadText(page, () => page.getByRole("button", { name: "Export master analysis JSON", exact: true }).click());
  const analysis = JSON.parse(quantitative.text);
  assert.equal(analysis.comparisonCompatibility.status, "quantitative");
  assert.ok(analysis.comparison.residualCurve.some(point => point.y < 0));
  assert.ok(analysis.comparison.rmse > 0);
  await page.locator(".spectra-export-menu summary").click();

  await page.getByLabel("Imported spectrum title", { exact: true }).fill("Unit-undeclared reference");
  await page.getByLabel("Imported spectrum axis unit", { exact: true }).selectOption("eV");
  await page.getByLabel("Imported spectrum signal kind", { exact: true }).selectOption("oscillator-strength");
  await page.getByLabel("Imported spectrum XY data", { exact: true }).fill("x,y\n1,0.1\n2,0.2\n3,0.1");
  await page.getByRole("button", { name: "Load imported spectrum", exact: true }).click();
  const importedId = await page.getByLabel("Active spectral dataset", { exact: true }).inputValue();
  await page.getByLabel("Active spectral dataset", { exact: true }).selectOption(ids.primary);
  await page.getByLabel("Comparison spectral dataset", { exact: true }).selectOption(importedId);
  assert.equal(await master.getAttribute("data-comparison-status"), "overlay-only");
  await page.locator(".spectra-export-menu summary").click();
  const imported = await downloadText(page, () => page.getByRole("button", { name: "Export master analysis JSON", exact: true }).click());
  const importedAnalysis = JSON.parse(imported.text);
  assert.equal(importedAnalysis.comparison.rmse, null);
  assert.deepEqual(importedAnalysis.comparison.residualCurve, []);
  assert.match(importedAnalysis.comparisonCompatibility.reason, /units have not been established/);
}

async function main() {
  let server, browser, context;
  try {
    let url = process.env.WORKBENCH_BASE_URL;
    if (!url) {
      const { createServer } = await import("vite");
      server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen();
      url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    context = await browser.newContext({ viewport: { width: 1600, height: 1000 }, acceptDownloads: true });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(String(error)));
    const ids = await loadFixture(page, url);
    const counts = await testRowsAndDownload(page);
    await testComparisons(page, ids);
    assert.ok(counts.peakCount > 12, `Fixture resolves more than twelve accessible peaks (${counts.peakCount})`);
    assert.deepEqual(errors, []);
    console.log(`PASS: ${counts.transitionCount} complete/searchable/selectable transitions; ${counts.peakCount} accessible peaks; nm/native CSV bytes; negative overlay and residual axes; incompatible quantity/unit comparison rules; no page errors.`);
  } finally {
    if (context) await context.close();
    if (browser) await browser.close();
    if (server) await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
