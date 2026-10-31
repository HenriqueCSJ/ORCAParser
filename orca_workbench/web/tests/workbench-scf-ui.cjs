// Selected SCF block controls and real JSON downloads over a synthetic parser payload.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");
const { fixture } = require("./workbench-scf-model.cjs");

async function downloadJson(page, name) {
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name, exact: true }).click();
  const download = await pending;
  const stream = await download.createReadStream();
  assert.ok(stream);
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { filename: download.suggestedFilename(), json: JSON.parse(Buffer.concat(chunks).toString("utf8")) };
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
    const scf = fixture();
    const job = { id: "scf", batch_id: "fixture", name: "scf-fixture.out", path: "/fixture/scf-fixture.out", status: "parsed", warnings: [], output_paths: [] };
    const batch = { id: "fixture", status: "finished", jobs: [job] };
    await page.route("**/api/**", async route => {
      const pathname = new URL(route.request().url()).pathname;
      let body;
      if (pathname === "/api/health") body = { ok: true, name: "Synthetic SCF regression", version: "test" };
      else if (pathname === "/api/plugin-options") body = { options: [] };
      else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
      else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
      else if (pathname === "/api/jobs/scf/properties") body = { property_keys: ["scf"], properties: { scf } };
      else if (pathname === "/api/jobs/scf/provenance") body = { text: "Synthetic fixture; no calculation", warnings: [] };
      else if (pathname === "/api/jobs/scf/snapshots") body = { snapshots: {} };
      else throw new Error(`Unexpected fixture request: ${pathname}`);
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    });
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.locator(".job-row").waitFor();
    await page.getByRole("button", { name: "SCF", exact: true }).click();
    const workspace = page.locator(".scf-workspace");
    const hero = workspace.locator(".scf-hero-panel");
    await workspace.waitFor();
    assert.equal(await workspace.getAttribute("data-active-scf-block"), "2");
    assert.equal(await workspace.getAttribute("data-scf-evidence-scope"), "iteration-block");
    assert.match(await hero.innerText(), /Last iteration energy/);
    assert.match(await hero.innerText(), /-23\.00000000 Eh/);
    assert.doesNotMatch(await hero.innerText(), /-999/);
    assert.equal(await page.getByLabel("Selected SCF threshold status", { exact: true }).innerText(), "Thresholds not reported");
    assert.match(await workspace.locator(".scf-event-panel").innerText(), /TRAH final-block-only event/);

    await page.getByLabel("Active SCF block", { exact: true }).selectOption("1");
    assert.equal(await workspace.getAttribute("data-active-scf-block"), "1");
    assert.match(await hero.innerText(), /-11\.00000000 Eh/);
    assert.match(await hero.innerText(), /Early check signals convergence/);
    assert.doesNotMatch(await hero.innerText(), /Final check|-999|-23\.00000000/);
    assert.match(await hero.innerText(), /Spin quality\s+Not reported/);
    assert.equal(await page.getByLabel("Selected SCF threshold status", { exact: true }).innerText(), "Thresholds not reported");
    assert.doesNotMatch(await workspace.locator(".scf-event-panel").innerText(), /final-block-only|Final check/);
    assert.equal(await workspace.locator(".scf-threshold-card").count(), 0);

    await workspace.locator(".module-audit-details > summary").click();
    const early = await downloadJson(page, "Export SCF protocol");
    assert.equal(early.filename, "orca-scf-wavefunction-protocol.json");
    assert.equal(early.json.scope.blockIndex, 1);
    assert.equal(early.json.scope.parserFinalBlockIndex, 2);
    assert.equal(early.json.scope.finalFileSectionsAssociated, false);
    assert.equal(early.json.energy.lastIterationEnergyEh, -11);
    assert.equal(early.json.energy.finalEnergyEh, null);
    assert.equal(early.json.spin.spinContamination, null);
    assert.equal(early.json.convergence.thresholdStatus, "not-reported");
    assert.deepEqual(early.json.algorithm.events, []);
    const handoff = await downloadJson(page, "Export SCF handoff");
    assert.equal(handoff.json.scope.blockIndex, 1);
    assert.equal(handoff.json.counts.pass, 0);

    const fileData = workspace.locator(".scf-file-final-data");
    await fileData.locator(":scope > summary").click();
    await fileData.getByLabel("Search SCF file-level final data", { exact: true }).fill("final_single_point_energy_Eh");
    assert.equal(await fileData.locator("tbody tr").count(), 1);
    assert.match(await fileData.locator("tbody").innerText(), /-999/);
    assert.match(await fileData.innerText(), /no reported association to the selected iteration block/);

    await page.getByLabel("Active SCF block", { exact: true }).selectOption("2");
    const final = await downloadJson(page, "Export SCF protocol");
    assert.equal(final.json.scope.blockIndex, 2);
    assert.equal(final.json.energy.lastIterationEnergyEh, -23);
    assert.equal(final.json.energy.finalEnergyEh, null);
    assert.equal(final.json.convergence.thresholdStatus, "not-reported");
    assert.equal(final.json.convergence.signal, "Final check signals convergence");
    assert.deepEqual(final.json.algorithm.events.map(({ blockIndex, iteration, line }) => ({ blockIndex, iteration, line })), [{ blockIndex: 2, iteration: 2, line: 60 }]);
    assert.deepEqual(errors, []);
    console.log("PASS: real SCF block switching preserves local energy/markers/events; missing threshold badge; scoped JSON protocol/handoff downloads; unassociated final-file table remains available; no page errors.");
  } finally {
    if (context) await context.close();
    if (browser) await browser.close();
    if (server) await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
