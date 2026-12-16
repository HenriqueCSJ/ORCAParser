// Closed audits perform no work; opening/closing preserves the complete audit.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
  let browser;
  try {
    await server.listen();
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    const context = await browser.newContext();
    const page = await context.newPage(), errors = [], unexpected = [];
    page.on("pageerror", error => errors.push(String(error)));
    const job = { id: "snapshot", batch_id: "snapshot", name: "snapshot.out", path: "/fixture/snapshot.out", status: "parsed", warnings: [], output_paths: [],
      summary: { method: "HF", basis_set: "STO-3G", calculation_type: "Single point", energy_Eh: -1, parsed_sections: ["scf"] } };
    const batch = { id: "snapshot", status: "finished", jobs: [job] };
    await page.route("**/api/**", async route => {
      const pathname = new URL(route.request().url()).pathname;
      let body;
      if (pathname === "/api/health") body = { ok: true, name: "Snapshot UI test", version: "test" };
      else if (pathname === "/api/plugin-options") body = { options: [] };
      else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
      else if (pathname === "/api/batches" || pathname === "/api/batches/snapshot") body = batch;
      else if (pathname.endsWith("/properties")) body = { property_keys: ["scf"], properties: { scf: { final_single_point_energy_Eh: -1 } } };
      else if (pathname.endsWith("/provenance")) body = { text: "Synthetic snapshot test", warnings: [] };
      else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
      else { unexpected.push(pathname); body = {}; }
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    });
    await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/`);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Inspector 1/1", exact: true }).waitFor();
    const details = page.locator(".overview-workspace .developer-details");
    const panel = details.locator(".overview-architecture-panel");
    assert.equal(await panel.count(), 0, "The closed audit is absent from the rendered tree");
    async function readAudit() {
      const pending = page.waitForEvent("download");
      await panel.getByRole("button", { name: "Export module audit", exact: true }).click();
      const download = await pending;
      return JSON.parse(await fs.readFile(await download.path(), "utf8"));
    }
    await details.locator("summary").click();
    await panel.waitFor({ state: "visible" });
    const first = await readAudit();
    assert.equal(first.schema, "orca-workbench/plugin-architecture-audit.v1");
    assert.equal(first.source.jobName, job.name);
    assert.equal(first.source.selectedParserGroups, 1);
    assert.equal(first.summary.moduleCount, first.architectureRows.length);
    assert.ok(first.architectureRows.some(row => row.id === "scf" && row.available));
    await details.locator("summary").click();
    await panel.waitFor({ state: "detached" });
    await details.locator("summary").click();
    await panel.waitFor({ state: "visible" });
    const reopened = await readAudit();
    delete first.generatedAt; delete reopened.generatedAt;
    assert.deepEqual(reopened, first, "Reopening keeps the complete source-scoped audit");
    assert.deepEqual(errors, []); assert.deepEqual(unexpected, []);
    console.log("PASS: deferred audit, complete exports and reopen ownership.");
  } finally {
    if (browser) await browser.close();
    await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
