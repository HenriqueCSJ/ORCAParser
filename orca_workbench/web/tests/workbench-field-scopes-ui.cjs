// Field projections are complete literal object members, never partial roots.
// node tests/workbench-field-scopes-ui.cjs [--root REPO] [--out EXTERNAL_JSON]
//   [--checks SUBSTRING]; optional WORKBENCH_URL supplies a frontend only.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");
const FIELD_SCHEMA = "orca-workbench/property-fields.v1";
const SPECTRAL_FIELD = "spectra.bundle";
let lastEvidence = null;
function deferred() { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; }
async function until(predicate, message, timeout = 15000) {
  const end = Date.now() + timeout;
  while (!(await predicate())) { if (Date.now() >= end) throw new Error(message); await new Promise(done => setTimeout(done, 20)); }
}
async function flush(page) { await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))); }

function publication(id, revision = 1) {
  const root = {
    leading_scalar: { job: id, revision, native_ratio: 0.125 },
    [SPECTRAL_FIELD]: [null, { key: "projection_driver", title: "Native projected spectrum", transitions: [null,
      { from: "0-A", to: `${id.toUpperCase()}_R${revision}`, energy_eV: 3 + revision / 10,
        wavelength_nm: 400.1, fosc: 0.123456789, source_record_tag: `${id}-revision-${revision}` }] }],
    native_history: [{ field: `COMPLETE_${id.toUpperCase()}_R${revision}`, literal: "all original rows", zero: 0, flag: false }],
    empty_field: null
  };
  const properties = { metadata: { method: `Field_${id.toUpperCase()}_R${revision}` }, future_plugin: root,
    extra: { rows: [{ job: id, revision, value: -0.125 }] } };
  const job = { id, batch_id: "field-fixture", result_revision: revision, name: `${id}.out`, path: `/fixture/${id}.out`,
    status: "parsed", warnings: [], output_paths: [], summary: { method: `Field_${id.toUpperCase()}_R${revision}`, calculation_type: "Synthetic field regression" } };
  const property_keys = Object.keys(properties);
  const tables = [
    { id: "future_plugin:future_plugin.spectra.bundle:0", propertyKey: "future_plugin", path: "future_plugin.spectra.bundle",
      segments: [SPECTRAL_FIELD], columns: ["key", "title", "transitions"], row_count: 1, all_rows_are_objects: false },
    { id: "future_plugin:future_plugin.native_history:1", propertyKey: "future_plugin", path: "future_plugin.native_history",
      segments: ["native_history"], columns: ["field", "literal", "zero", "flag"], row_count: 1, all_rows_are_objects: true },
    { id: "extra:extra.rows:2", propertyKey: "extra", path: "extra.rows", segments: ["rows"], columns: ["job", "revision", "value"], row_count: 1, all_rows_are_objects: true },
    { id: "future_plugin:future_plugin.spectra.bundle.1.transitions:3", propertyKey: "future_plugin", path: "future_plugin.spectra.bundle.1.transitions",
      segments: [SPECTRAL_FIELD, "1", "transitions"], block: { key: "projection_driver", title: "Native projected spectrum", segments: [SPECTRAL_FIELD, "1"] },
      columns: ["from", "to", "energy_eV", "wavelength_nm", "fosc", "source_record_tag"], row_count: 1, all_rows_are_objects: false }
  ];
  const catalog = { schema: "orca-workbench/property-catalog.v1", revision, job, property_keys, tables,
    property_fields: { schema: FIELD_SCHEMA }, sections: property_keys.map(key => ({ key, kind: "object", fields: Object.keys(properties[key]) })) };
  return { job, full: { property_keys, properties }, catalog };
}

async function fixture(browser, url, hook = () => null) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const page = await context.newPage(); page.setDefaultTimeout(15000);
  const state = { revisions: { a: 1, b: 1 }, requests: [], pageErrors: [], consoleErrors: [], protocolErrors: [], aborted: [], gates: [] };
  page.on("pageerror", error => state.pageErrors.push(String(error)));
  page.on("console", message => { if (message.type() === "error") state.consoleErrors.push(message.text()); });
  page.on("requestfailed", request => state.aborted.push({ url: request.url(), error: request.failure()?.errorText }));
  await context.addInitScript(() => {
    const create = URL.createObjectURL.bind(URL), blobs = new Map(); window.__fieldDownloads = [];
    URL.createObjectURL = blob => { const url = create(blob); blobs.set(url, blob); return url; };
    document.addEventListener("click", event => {
      const link = event.target.closest?.("a[download]"); if (!link || !blobs.has(link.href)) return;
      event.preventDefault(); const filename = link.download;
      void blobs.get(link.href).text().then(text => window.__fieldDownloads.push({ filename, text }));
    }, true);
  });
  await context.route("**/api/**", async route => {
    const request = route.request(), url = new URL(request.url());
    const match = url.pathname.match(/^\/api\/jobs\/(a|b)\/(properties|property-fields|provenance|snapshots)$/);
    const item = { path: url.pathname, id: match?.[1], kind: match?.[2], method: request.method(),
      view: url.searchParams.get("view") || request.headers()["x-workbench-view"] || "full",
      keys: url.searchParams.getAll("keys"), revision: url.searchParams.has("revision") ? Number(url.searchParams.get("revision")) : null,
      property_key: null, fields: [], fulfilled: false };
    state.requests.push(item); let body, status = 200;
    try {
      if (url.pathname === "/api/health") body = { ok: true, name: "Field scope fixture", version: "test" };
      else if (url.pathname === "/api/plugin-options") body = { options: [] };
      else if (url.pathname === "/api/sample-files") body = { files: ["a", "b"].map(id => ({ path: `/fixture/${id}.out`, name: `${id}.out`, parent: "/fixture" })) };
      else if (["/api/batches", "/api/batches/field-fixture"].includes(url.pathname)) body = { id: "field-fixture", status: "finished", comparison_path: null, warning: "",
        jobs: ["a", "b"].map(id => publication(id, state.revisions[id]).job) };
      else {
        assert.ok(match, `Unmocked endpoint ${url.pathname}`);
        const data = publication(item.id, state.revisions[item.id]);
        if (item.kind === "property-fields") {
          assert.equal(request.method(), "POST"); assert.equal(url.search, "");
          const payload = request.postDataJSON(); assert.deepEqual(Object.keys(payload).sort(), ["fields", "property_key", "revision"]);
          Object.assign(item, payload, { view: "fields" });
          assert.equal(payload.revision, data.catalog.revision, "Field request used a stale revision");
          const section = data.catalog.sections.find(section => section.key === payload.property_key && section.kind === "object");
          assert.ok(section && Array.isArray(payload.fields) && payload.fields.length && new Set(payload.fields).size === payload.fields.length);
          assert.ok(payload.fields.every(name => section.fields.includes(name)), "Fields were split on dots or unavailable");
          const names = section.fields.filter(name => payload.fields.includes(name));
          body = { schema: FIELD_SCHEMA, revision: data.catalog.revision, property_key: payload.property_key, field_names: names,
            fields: Object.fromEntries(names.map(name => [name, data.full.properties[payload.property_key][name]])) };
        } else if (item.kind === "properties") {
          assert.equal(request.method(), "GET");
          if (item.view === "catalog") body = data.catalog;
          else {
            assert.equal(item.view, "scope", "Tests require catalog and scoped negotiation");
            assert.equal(item.revision, data.catalog.revision);
            assert.ok(item.keys.length && item.keys.every(key => data.full.property_keys.includes(key)));
            const keys = data.full.property_keys.filter(key => item.keys.includes(key));
            body = { schema: "orca-workbench/property-scope.v1", revision: data.catalog.revision, property_keys: keys,
              properties: Object.fromEntries(keys.map(key => [key, data.full.properties[key]])) };
          }
        } else {
          assert.equal(item.revision, data.catalog.revision, "Supporting details lost the catalog revision");
          body = item.kind === "provenance" ? { text: `Field fixture ${item.id} R${data.catalog.revision}`, warnings: [] } : { snapshots: {} };
        }
        const decision = await hook(item, state, body);
        if (decision?.body !== undefined) body = decision.body;
        if (decision?.status) status = decision.status;
        if (decision?.gate) { state.gates.push(decision.gate); await decision.gate.promise; }
      }
    } catch (error) { state.protocolErrors.push(String(error)); status = 501; body = { detail: String(error) }; }
    item.status = status;
    try { await route.fulfill({ status, contentType: "application/json", body: typeof body === "string" ? body : JSON.stringify(body) }); item.fulfilled = true; }
    catch (error) { item.fulfillError = String(error); }
  });
  const test = { page, context, state,
    fields: () => state.requests.filter(item => item.kind === "property-fields"),
    scopes: () => state.requests.filter(item => item.kind === "properties" && item.view === "scope"),
    catalogs: () => state.requests.filter(item => item.kind === "properties" && item.view === "catalog"),
    downloads: () => page.evaluate(() => window.__fieldDownloads),
    async close() {
      lastEvidence = { requests: state.requests, page_errors: state.pageErrors, protocol_errors: state.protocolErrors,
        console_errors: state.consoleErrors, aborted: state.aborted,
        active_text: await page.locator(".analysis-stage").innerText().then(text => text.slice(0, 3500)).catch(() => "unavailable") };
      state.gates.forEach(gate => gate.resolve()); await context.close();
    },
    check() { assert.deepEqual(state.pageErrors, []); assert.deepEqual(state.protocolErrors, []); }
  };
  try {
    await page.goto(url, {timeout: 60000, waitUntil: "domcontentloaded"});
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.locator('[data-module-id="overview"] .overview-job-context p').filter({ hasText: "3 parsed sections" }).waitFor();
  } catch (error) {await test.close(); throw error;}
  return test;
}
async function navigate(test, label) { await test.page.getByRole("navigation", { name: "Workbench views", exact: true }).getByRole("button", { name: label, exact: true }).click(); }
async function spectraReady(test) { await test.page.locator('[data-module-id="spectra"] .spectra-master-workbench:not(.empty)').waitFor(); await flush(test.page); }
async function fullExport(test, id = "a", revision = test.state.revisions[id]) {
  const count = (await test.downloads()).length;
  await test.page.locator(".stage-header").getByRole("button", { name: "Export view JSON", exact: true }).click();
  await until(async () => (await test.downloads()).length > count, "Complete property export did not finish");
  const download = (await test.downloads())[count]; assert.equal(download.filename, "orca-workbench-selected-properties.json");
  assert.deepEqual(JSON.parse(download.text), publication(id, revision).full.properties, "Complete assembly changed/missed native fields or retained stale values");
}
function assertNoWholeSpectralReload(test) { assert.ok(test.scopes().every(item => !item.keys.includes("future_plugin")), "A projected object was fetched again as a whole section"); }

async function successAndRaw(browser, url) {
  const completion = deferred();
  const test = await fixture(browser, url, item => item.kind === "property-fields" && item.fields.includes("leading_scalar") ? { gate: completion } : null);
  try {
    assert.equal(test.fields().length, 0); assert.equal(test.scopes().length, 0);
    await navigate(test, "Spectra"); await spectraReady(test);
    assert.deepEqual(test.fields().map(item => [item.property_key, item.fields]), [["future_plugin", [SPECTRAL_FIELD]]]);
    assert.equal(test.scopes().length, 0, "Field-only readiness loaded unrelated complete sections");
    await navigate(test, "Overview"); await navigate(test, "Spectra"); await spectraReady(test);
    assert.equal(test.fields().length, 1, "Returning to a resident projection refetched it");
    await navigate(test, "Raw data");
    await until(() => test.fields().length === 2, "Raw did not request the missing object members");
    assert.deepEqual(test.fields()[1].fields, ["leading_scalar", "native_history", "empty_field"]);
    assert.equal(await test.page.locator('[data-module-id="raw"]').count(), 0, "Partial fields were exposed as a complete Raw object");
    completion.resolve(); await test.page.locator('[data-module-id="raw"]').waitFor();
    await fullExport(test);
    assertNoWholeSpectralReload(test);
    assert.deepEqual(test.scopes().map(item => item.keys), [["metadata", "extra"]]);
    assert.equal(test.fields().length, 2, "Raw/export refetched resident fields");
    assert.equal(test.catalogs().length, 1);
    test.check();
  } finally { completion.resolve(); await test.close(); }
}
async function pendingRaw(browser, url) {
  const first = deferred(); let delayed = false;
  const test = await fixture(browser, url, item => {
    if (item.kind === "property-fields" && !delayed) { delayed = true; return { gate: first }; }
  });
  try {
    await navigate(test, "Spectra"); await until(() => delayed, "No pending projected request");
    await navigate(test, "Raw data"); await until(() => test.fields().length === 2, "Raw did not complete alongside the pending projection");
    assert.deepEqual(test.fields().map(item => item.fields), [[SPECTRAL_FIELD], ["leading_scalar", "native_history", "empty_field"]]);
    first.resolve(); await test.page.locator('[data-module-id="raw"]').waitFor(); await fullExport(test);
    assert.equal(test.fields().length, 2); assertNoWholeSpectralReload(test); test.check();
  } finally { first.resolve(); await test.close(); }
}
async function fieldRetry(browser, url) {
  let failed = false;
  const test = await fixture(browser, url, item => {
    if (item.kind === "property-fields" && !failed) { failed = true; return { status: 500, body: "FIELD_LOAD_FAILURE" }; }
  });
  try {
    await navigate(test, "Spectra"); await test.page.getByRole("button", { name: "Retry loading results", exact: true }).waitFor();
    assert.equal(await test.page.locator('[data-module-id="spectra"]').count(), 0);
    await test.page.getByRole("button", { name: "Retry loading results", exact: true }).click(); await spectraReady(test);
    assert.deepEqual(test.fields().map(item => item.fields), [[SPECTRAL_FIELD], [SPECTRAL_FIELD]]);
    assert.equal(test.scopes().length, 0); assert.equal(test.catalogs().length, 1); test.check();
  } finally { await test.close(); }
}
async function activationRace(browser, url, status) {
  const gate = deferred(); let delayed = false;
  const test = await fixture(browser, url, (item, state, body) => {
    if (item.kind !== "property-fields" || item.id !== "a" || delayed) return null;
    delayed = true;
    const stale = structuredClone(body);
    stale.fields[SPECTRAL_FIELD][1].transitions[1].source_record_tag = "STALE_ACTIVATION";
    return { gate, status, body: status === 200 ? stale : "STALE_ACTIVATION_FAILURE" };
  });
  try {
    await navigate(test, "Spectra"); await until(() => delayed, "No delayed A projection");
    for (const id of ["b", "a"]) {
      await test.page.locator(".job-row").filter({ has: test.page.locator(".job-name", { hasText: `${id}.out` }) }).click();
      await test.page.locator(`.stage-header[data-job-name="${id}.out"]`).waitFor(); await spectraReady(test);
    }
    gate.resolve();
    await until(() => test.state.aborted.some(item => item.url.includes("/api/jobs/a/property-fields")), "Old A field request was not aborted");
    await fullExport(test, "a", 1);
    assert.equal(await test.page.getByRole("button", { name: "Retry loading results", exact: true }).count(), 0);
    assert.ok(!(await test.page.locator(".analysis-stage").innerText()).includes("STALE_ACTIVATION"));
    assert.equal(test.catalogs().filter(item => item.id === "a").length, 2); test.check();
  } finally { gate.resolve(); await test.close(); }
}
async function wrongRevisionResponse(browser, url) {
  let bad = true;
  const test = await fixture(browser, url, (item, state, body) => {
    if (item.kind === "property-fields" && bad) { bad = false; return { body: { ...body, revision: 99 } }; }
  });
  try {
    await navigate(test, "Spectra"); await test.page.getByRole("button", { name: "Retry loading results", exact: true }).waitFor();
    assert.equal(await test.page.locator('[data-module-id="spectra"]').count(), 0, "Wrong-revision fields made the instrument ready");
    await test.page.getByRole("button", { name: "Retry loading results", exact: true }).click(); await spectraReady(test); await fullExport(test);
    assert.deepEqual(test.fields().slice(0, 2).map(item => item.revision), [1, 1]);
    assert.equal(test.catalogs().length, 1); assertNoWholeSpectralReload(test); test.check();
  } finally { await test.close(); }
}
async function revisionRefresh(browser, url) {
  let conflict = true;
  const test = await fixture(browser, url, (item, state) => {
    if (item.kind === "property-fields" && conflict) { conflict = false; state.revisions.a = 2; return { status: 409, body: "field publication changed" }; }
  });
  try {
    await navigate(test, "Spectra"); await spectraReady(test);
    assert.equal(test.catalogs().length, 2); assert.deepEqual(test.fields().map(item => item.revision), [1, 2]);
    assert.ok((await test.page.locator(".overview-job-context, .stage-header").allTextContents()).join(" ").includes("a.out"));
    await fullExport(test, "a", 2); assertNoWholeSpectralReload(test); test.check();
  } finally { await test.close(); }
}

async function main() {
  const args = {};
  for (let i = 2; i < process.argv.length; i += 2) {
    assert.ok(["--root", "--out", "--checks"].includes(process.argv[i]) && process.argv[i + 1], "Use --root/--out/--checks VALUE");
    const key = process.argv[i].slice(2); args[key] = key === "checks" ? process.argv[i + 1] : path.resolve(process.argv[i + 1]);
  }
  const root = args.root ? path.join(args.root, "orca_workbench/web") : path.resolve(__dirname, "..");
  const checks = [
    ["field-only Spectra and complete Raw assembly without resident refetch", successAndRaw],
    ["pending field request and Raw completion share ownership", pendingRaw],
    ["field failure has independent scoped retry", fieldRetry],
    ...[200, 500].map(status => [`A/B/A late field${status} ignored and aborted`, (browser, url) => activationRace(browser, url, status)]),
    ["wrong revision fields never become ready", wrongRevisionResponse],
    ["field409 refresh adopts new catalog publication", revisionRefresh]
  ].filter(([name]) => !args.checks || name.toLowerCase().includes(args.checks.toLowerCase()));
  assert.ok(checks.length, "No selected checks");
  const report = { schema_version: 1, source_root: root, check_filter: args.checks || null, checks: [] }; let server, browser;
  try {
    let url = process.env.WORKBENCH_URL;
    if (!url) {
      const { createServer } = await import("vite"); const parent = args.out ? path.dirname(args.out) : os.tmpdir(); fs.mkdirSync(parent, { recursive: true });
      const cacheDir = path.join(fs.mkdtempSync(path.join(parent, "workbench-field-ui-")), "node_modules", ".vite");
      server = await createServer({ root, cacheDir, logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen(); url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true }); report.browser_version = browser.version();
    for (const [name, check] of checks) {
      const entry = { name, status: "running" }; lastEvidence = null;
      try { await check(browser, url); entry.status = "passed"; }
      catch (error) { entry.status = "failed"; entry.error = String(error.stack || error); entry.evidence = lastEvidence; }
      report.checks.push(entry); console.log(`${entry.status === "passed" ? "PASS" : "FAIL"}: ${name}${entry.error ? `: ${entry.error.split("\n")[0]}` : ""}`);
    }
  } finally {
    if (browser) await browser.close(); if (server) await server.close();
    report.status = report.checks.length === checks.length && report.checks.every(entry => entry.status === "passed") ? "passed" : "failed";
    if (args.out) { fs.mkdirSync(path.dirname(args.out), { recursive: true }); fs.writeFileSync(args.out, JSON.stringify(report, null, 2)); }
  }
  if (report.status !== "passed") process.exitCode = 1;
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
