// Controlled end-to-end loading benchmark: supporting response delayed by 1 s.
// Run unchanged against the checkpoint and working source trees. No ORCA runs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { performance } = require("node:perf_hooks");
const { chromium } = require("playwright");

async function main() {
  const args = Object.fromEntries(process.argv.slice(2).reduce((pairs, value, index, all) => {
    if (index % 2 === 0) pairs.push([value.replace(/^--/, ""), all[index + 1]]);
    return pairs;
  }, []));
  assert.ok(args.root && args.out, "Pass --root REPOSITORY --out EXTERNAL_JSON");
  const root = path.resolve(args.root, "orca_workbench/web");
  const dependencies = path.resolve(__dirname, "../node_modules");
  if (!fs.existsSync(path.join(root, "node_modules"))) fs.symlinkSync(dependencies, path.join(root, "node_modules"), "junction");
  const { createServer } = await import("vite");
  const server = await createServer({ root, logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
  let browser;
  const samples = [];
  try {
    await server.listen();
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    const url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    for (let trial = 0; trial < 5; trial++) {
      const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
      try {
        const page = await context.newPage(), errors = [];
        page.on("pageerror", error => errors.push(String(error)));
        const job = { id: "perf", batch_id: "perf", name: "perf.out", path: "/fixture/perf.out", status: "parsed", warnings: [], output_paths: [] };
        const batch = { id: "perf", status: "finished", jobs: [job] };
        let supportingDone;
        const supporting = new Promise(resolve => supportingDone = resolve);
        await page.route("**/api/**", async route => {
          const pathname = new URL(route.request().url()).pathname;
          let body;
          if (pathname === "/api/health") body = { ok: true, name: "Loading benchmark", version: "test" };
          else if (pathname === "/api/plugin-options") body = { options: [] };
          else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
          else if (pathname === "/api/batches" || pathname === "/api/batches/perf") body = batch;
          else if (pathname.endsWith("/properties")) body = { property_keys: ["scf"], properties: { scf: { final_single_point_energy_Eh: -1.125 } } };
          else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
          else if (pathname.endsWith("/provenance")) { await new Promise(resolve => setTimeout(resolve, 1000)); body = { text: "Synthetic loading benchmark", warnings: [] }; }
          else throw new Error(`Unexpected endpoint ${pathname}`);
          await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
          if (pathname.endsWith("/provenance")) supportingDone();
        });
        await page.goto(url);
        const started = performance.now();
        await page.getByRole("button", { name: "Load samples", exact: true }).click();
        await page.getByRole("button", { name: "Inspector 1/1", exact: true }).waitFor();
        samples.push(performance.now() - started);
        await supporting;
        assert.deepEqual(errors, []);
      } finally { await context.close(); }
    }
  } finally { if (browser) await browser.close(); await server.close(); }
  const sorted = [...samples].sort((a,b) => a-b);
  const report = { root, scenario: "1000 ms supporting-response delay; small synthetic properties; click-to-visible-scientific-data",
    samples_ms: samples, median_ms: sorted[2], maximum_ms: sorted[4], trials: 5 };
  fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
  fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
