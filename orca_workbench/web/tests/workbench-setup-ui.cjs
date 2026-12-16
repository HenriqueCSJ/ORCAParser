// Complete Setup input grids and downloaded JSON in the real application.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");
const { fixture } = require("./workbench-setup-model.cjs");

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
    const properties = fixture();
    const job = { id: "setup", batch_id: "fixture", name: "setup-fixture.out", path: "/fixture/setup-fixture.out", status: "parsed", warnings: [], output_paths: [] };
    const batch = { id: "fixture", status: "finished", jobs: [job] };
    await page.route("**/api/**", async route => {
      const pathname = new URL(route.request().url()).pathname;
      let body;
      if (pathname === "/api/health") body = { ok: true, name: "Synthetic Setup regression", version: "test" };
      else if (pathname === "/api/plugin-options") body = { options: [] };
      else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
      else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
      else if (pathname === "/api/jobs/setup/properties") body = { property_keys: Object.keys(properties), properties };
      else if (pathname === "/api/jobs/setup/provenance") body = { text: "Synthetic fixture; no calculation", warnings: [] };
      else if (pathname === "/api/jobs/setup/snapshots") body = { snapshots: {} };
      else throw new Error(`Unexpected fixture request: ${pathname}`);
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    });
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.locator(".job-row").waitFor();
    await page.getByRole("button", { name: "Setup", exact: true }).click();
    const workspace = page.locator(".setup-workspace");
    await workspace.waitFor();
    assert.equal(await page.getByLabel("Setup symmetry status", { exact: true }).innerText(), "symmetry not reported");
    assert.equal(await workspace.locator(".setup-token-chip").count(), 48, "Routine preview stays bounded");
    assert.equal(await workspace.locator(".setup-block-card").count(), 12);
    assert.match(await workspace.locator(".setup-input-panel").innerText(), /Showing 48 of 117 keyword\/block tokens and 12 of 21 block summaries/);
    await workspace.locator(".setup-complete-input > summary").click();
    await page.getByLabel("Search Setup input tokens", { exact: true }).fill("Keyword96");
    const tokenGrid = workspace.locator(".table-preview").filter({ has: page.getByLabel("Search Setup input tokens", { exact: true }) });
    assert.equal(await tokenGrid.locator("tbody tr").count(), 1);
    assert.match(await tokenGrid.locator("tbody").innerText(), /Keyword96/);
    await page.getByLabel("Search Setup input tokens", { exact: true }).fill("");
    await page.getByLabel("Rows shown for Setup input tokens", { exact: true }).selectOption("all");
    assert.equal(await tokenGrid.locator("tbody tr").count(), 117);
    await page.getByLabel("Search Setup input blocks", { exact: true }).fill("block21");
    const blockGrid = workspace.locator(".table-preview").filter({ has: page.getByLabel("Search Setup input blocks", { exact: true }) });
    assert.equal(await blockGrid.locator("tbody tr").count(), 1);
    await blockGrid.getByText("View full settings", { exact: true }).click();
    await blockGrid.getByText("View full raw lines", { exact: true }).click();
    assert.match(await blockGrid.locator("tbody").innerText(), /value-21-9/);
    assert.match(await blockGrid.locator("tbody").innerText(), /source line 21-11/);
    await workspace.locator(".module-audit-details > summary").click();
    const pending = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export setup protocol", exact: true }).click();
    const download = await pending;
    assert.equal(download.suggestedFilename(), "orca-calculation-setup-protocol.json");
    const chunks = [];
    const stream = await download.createReadStream();
    assert.ok(stream);
    for await (const chunk of stream) chunks.push(chunk);
    const manifest = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    assert.equal(manifest.inputContract.tokens.length, 117);
    assert.equal(manifest.inputContract.blocks.length, 21);
    assert.deepEqual(manifest.inputContract.echoedInput, properties.context.input_echo);
    assert.equal(manifest.inputContract.blocks[20].settings.setting9, "value-21-9");
    assert.equal(manifest.molecularState.symmetryEvidence.status, "not-reported");
    assert.deepEqual(errors, []);
    console.log("PASS: real Setup grid reaches token 96 and block 21/full late settings and lines; all 117 combined tokens accessible; actual JSON preserves complete echoed input; missing symmetry stays not reported; no page errors.");
  } finally {
    if (context) await context.close();
    if (browser) await browser.close();
    if (server) await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
