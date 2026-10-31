// Focused scoped-loading UI regressions. Plain Playwright, synthetic API data.
// node tests/workbench-scoped-ui.cjs [--root REPO] [--out EXTERNAL_JSON] [--checks SUBSTRING]
// WORKBENCH_URL can reuse an explicitly supplied frontend; no backend is called.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");
let lastFixtureEvidence = null;

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

async function until(predicate, message, timeout = 10000) {
  const deadline = Date.now() + timeout;
  while (!(await predicate())) {
    if (Date.now() >= deadline) throw new Error(message);
    await new Promise(resolve => setTimeout(resolve, 20));
  }
}

async function flush(page) {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

function publication(id, revision) {
  const method = `Fixture_${id.toUpperCase()}_R${revision}`;
  const properties = {
    metadata: { method, charge: 0, multiplicity: 1, input_line: "! Synthetic scoped UI fixture" },
    scf: { final_single_point_energy_Eh: -(id === "a" ? revision : 100 + revision), converged: true,
      iterations: [{ iteration: 1, energy_Eh: -(id === "a" ? revision : 100 + revision) }] },
    fixture_payload: { rows: [{ id, marker: `COMPLETE_${id.toUpperCase()}_REV_${revision}`, value: revision + 0.125 }] }
  };
  const job = { id, batch_id: "scoped-fixture", result_revision: revision, name: `${id}.out`, path: `/fixture/${id}.out`,
    status: "parsed", warnings: [], output_paths: [], summary: { method, basis_set: "Fixture basis",
      calculation_type: "Synthetic regression", charge: 0, multiplicity: 1, energy_Eh: properties.scf.final_single_point_energy_Eh } };
  const property_keys = Object.keys(properties);
  const tables = [
    { id: "scf:scf.iterations:0", propertyKey: "scf", path: "scf.iterations", segments: ["iterations"],
      columns: ["iteration", "energy_Eh"], row_count: 1, all_rows_are_objects: true },
    { id: "fixture_payload:fixture_payload.rows:1", propertyKey: "fixture_payload", path: "fixture_payload.rows", segments: ["rows"],
      columns: ["id", "marker", "value"], row_count: 1, all_rows_are_objects: true }
  ];
  const full = { property_keys, properties };
  const catalog = { schema: "orca-workbench/property-catalog.v1", revision, job, property_keys, tables,
    sections: property_keys.map(key => ({ key, kind: "object", fields: Object.keys(properties[key]) })) };
  return { job, full, catalog };
}

async function createFixture(browser, url, options = {}) {
  const publish = options.publication || publication;
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const state = { revisions: { a: 1, b: 1 }, requests: [], aborted: [], pageErrors: [], consoleErrors: [], protocolErrors: [],
    gates: [], hook: options.hook || (() => null), legacy: Boolean(options.legacy) };
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  page.on("pageerror", error => state.pageErrors.push(String(error)));
  page.on("console", message => { if (message.type() === "error") state.consoleErrors.push(message.text()); });
  page.on("requestfailed", request => state.aborted.push({ url: request.url(), failure: request.failure()?.errorText }));
  // Inspect the exact Blob requested by the real export code without creating
  // downloads on disk; preserve the application-generated filename and content.
  await context.addInitScript(() => {
    const create = URL.createObjectURL.bind(URL);
    const blobs = new Map();
    window.__scopedDownloads = [];
    URL.createObjectURL = blob => { const href = create(blob); blobs.set(href, blob); return href; };
    document.addEventListener("click", event => {
      const link = event.target.closest?.("a[download]");
      if (!link || !blobs.has(link.href)) return;
      event.preventDefault();
      const blob = blobs.get(link.href), filename = link.download;
      void blob.text().then(text => window.__scopedDownloads.push({ filename, text }));
    }, true);
  });
  await context.route("**/api/**", async route => {
    const request = route.request(), url = new URL(request.url());
    const match = url.pathname.match(/^\/api\/jobs\/(a|b)\/(properties|provenance|snapshots)$/);
    const header = request.headers()["x-workbench-view"];
    const queryView = url.searchParams.get("view");
    const keys = url.searchParams.getAll("keys");
    const item = { path: url.pathname, id: match?.[1], kind: match?.[2],
      view: queryView || header || (keys.length ? "scope" : "full"), keys,
      revision: url.searchParams.has("revision") ? Number(url.searchParams.get("revision")) : null, fulfilled: false };
    state.requests.push(item);
    let status = 200, body;
    try {
      if (url.pathname === "/api/health") body = { ok: true, name: "Scoped UI fixture", version: "test" };
      else if (url.pathname === "/api/plugin-options") body = { options: [] };
      else if (url.pathname === "/api/sample-files") body = { files: ["a", "b"].map(id => ({ path: `/fixture/${id}.out`, name: `${id}.out`, parent: "/fixture" })) };
      else if (url.pathname === "/api/batches" || url.pathname === "/api/batches/scoped-fixture") {
        body = { id: "scoped-fixture", status: "finished", comparison_path: null, warning: "",
          jobs: ["a", "b"].map(id => publish(id, state.revisions[id]).job) };
      } else {
        assert.ok(match, `Unexpected endpoint ${url.pathname}`);
        const current = publish(item.id, state.revisions[item.id]);
        assert.ok(!header || !queryView || header === queryView, "Conflicting property views");
        if (item.kind === "properties") {
          if (item.view === "catalog") body = state.legacy ? current.full : current.catalog;
          else if (item.view === "scope") {
            assert.equal(item.revision, current.catalog.revision, "Scope revision does not match publication");
            assert.ok(keys.length, "Empty scopes are not expected in these UI tests");
            assert.equal(new Set(keys).size, keys.length, "Duplicate scoped key");
            assert.ok(keys.every(key => current.full.property_keys.includes(key)), "Unknown scoped key");
            const canonicalKeys = current.full.property_keys.filter(key => keys.includes(key));
            body = { schema: "orca-workbench/property-scope.v1", revision: current.catalog.revision,
              property_keys: canonicalKeys, properties: Object.fromEntries(canonicalKeys.map(key => [key, current.full.properties[key]])) };
          } else throw new Error(`Unexpected property view ${item.view}; tests require catalog negotiation`);
        } else {
          if (!state.legacy) assert.equal(item.revision, current.catalog.revision, "Supporting request lost catalog revision");
          body = item.kind === "provenance" ? { text: `Provenance ${item.id} revision ${state.revisions[item.id]}`, warnings: [] }
            : { snapshots: { fixture: item.id, revision: state.revisions[item.id] } };
        }
        const decision = await state.hook(item, state, body);
        if (decision?.body !== undefined) body = decision.body;
        if (decision?.status) status = decision.status;
        if (decision?.gate) { state.gates.push(decision.gate); await decision.gate.promise; }
      }
    } catch (error) {
      state.protocolErrors.push(String(error));
      status = 501; body = { detail: String(error) };
    }
    try {
      item.status = status;
      await route.fulfill({ status, contentType: "application/json", body: typeof body === "string" ? body : JSON.stringify(body) });
      item.fulfilled = true;
    } catch (error) {
      item.fulfillError = String(error);
      if (!page.isClosed() && !state.aborted.some(failed => failed.url === request.url())) state.protocolErrors.push(String(error));
    }
  });
  const test = { context, page, state,
    requests: (kind, id) => state.requests.filter(item => item.kind === "properties" && item.view === kind && (!id || item.id === id)),
    downloads: () => page.evaluate(() => window.__scopedDownloads),
    async close() {
      lastFixtureEvidence = { requests: state.requests, aborted: state.aborted, page_errors: state.pageErrors,
        console_errors: state.consoleErrors, protocol_errors: state.protocolErrors,
        active_page_text: await page.locator(".analysis-stage").innerText().then(text => text.slice(0, 4000)).catch(() => "Page unavailable") };
      state.gates.forEach(gate => gate.resolve());
      await context.close();
    },
    check() {
      assert.deepEqual(state.pageErrors, [], "Browser page errors");
      assert.deepEqual(state.protocolErrors, [], "Fixture protocol errors");
    }
  };
  await page.goto(url);
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await page.locator(".job-row").first().waitFor();
  if (options.waitReady !== false) await overview(test, "a");
  return test;
}

async function overview(test, id) {
  await test.page.locator(`.stage-header[data-job-name="${id}.out"]`).waitFor();
  await test.page.locator('[data-module-id="overview"] .overview-job-context p').filter({ hasText: "3 parsed sections" }).waitFor();
  await test.page.getByRole("button", { name: "Inspector 3/3", exact: true }).waitFor();
  await flush(test.page);
}

async function navigate(test, label, moduleId) {
  await test.page.getByRole("navigation", { name: "Workbench views", exact: true }).getByRole("button", { name: label, exact: true }).click();
  if (moduleId) await test.page.locator(`[data-module-id="${moduleId}"]`).waitFor();
}

async function select(test, id, moduleId = "overview") {
  await test.page.locator(".job-row").filter({ has: test.page.locator(".job-name", { hasText: `${id}.out` }) }).click();
  await test.page.locator(`.stage-header[data-job-name="${id}.out"]`).waitFor();
  await test.page.locator(`[data-module-id="${moduleId}"]`).waitFor();
}

async function exported(test, filename, trigger) {
  const count = (await test.downloads()).length;
  await trigger();
  await until(async () => (await test.downloads()).length > count, `No ${filename} export captured`);
  const download = (await test.downloads())[count];
  assert.equal(download.filename, filename);
  return download.text;
}

async function lazyAndRetry(browser, url) {
  let failScf = true, failSupporting = true;
  const test = await createFixture(browser, url, { hook: item => {
    if (item.id === "a" && item.kind === "provenance" && failSupporting) { failSupporting = false; return { status: 503, body: "supporting fixture failure" }; }
    if (item.view === "scope" && item.keys.includes("scf") && failScf) { failScf = false; return { status: 500, body: "scoped fixture failure" }; }
  } });
  try {
    assert.equal(test.requests("scope").length, 0, "Overview must use only the catalog");
    await navigate(test, "Setup", "setup");
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["metadata"]], "Setup fetched unrelated data");
    await navigate(test, "SCF");
    await test.page.getByRole("button", { name: "Retry loading results", exact: true }).waitFor();
    await test.page.getByRole("button", { name: "Retry loading results", exact: true }).click();
    await test.page.locator('[data-module-id="scf"] .scf-workspace').waitFor();
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["metadata"], ["scf"], ["scf"]]);
    const count = test.requests("scope").length;
    await navigate(test, "Overview", "overview");
    await navigate(test, "Setup", "setup");
    await navigate(test, "SCF", "scf");
    assert.equal(test.requests("scope").length, count, "Returning to loaded views refetched sections");
    await test.page.getByRole("button", { name: "Retry supporting details", exact: true }).click();
    await until(() => test.state.requests.filter(item => item.kind === "provenance").length === 2, "Supporting retry was not sent");
    assert.equal(test.requests("scope").length, count, "Supporting retry refetched scientific sections");
    assert.equal(test.requests("catalog").length, 1, "Scoped/supporting retry refetched the catalog");
    test.check();
  } finally { await test.close(); }
}

async function pendingViewReuse(browser, url) {
  const gate = deferred();
  const test = await createFixture(browser, url, { hook: item => item.view === "scope" && item.keys.includes("metadata") ? { gate } : null });
  try {
    await navigate(test, "Setup");
    await until(() => test.requests("scope").length === 1, "Setup did not request metadata");
    await navigate(test, "SCF", "scf");
    await navigate(test, "Setup");
    gate.resolve();
    await test.page.locator('[data-module-id="setup"]').waitFor();
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["metadata"], ["scf"]], "Pending section was requested twice");
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function activationRace(browser, url, kind, status) {
  const gate = deferred();
  let delayed = false;
  const test = await createFixture(browser, url, { waitReady: kind !== "catalog", hook: (item, state, body) => {
    if (item.id !== "a" || item.view !== kind || delayed) return null;
    delayed = true;
    if (status !== 200) return { gate, status, body: "STALE_FAILURE_FROM_A" };
    const stale = structuredClone(body);
    if (kind === "catalog") stale.job.summary.method = "STALE_A_RESPONSE";
    else stale.properties.metadata.method = "STALE_A_RESPONSE";
    return { gate, body: stale };
  } });
  try {
    const moduleId = kind === "catalog" ? "overview" : "setup";
    if (kind === "scope") { await navigate(test, "Setup"); await until(() => delayed, "Delayed scope was not requested"); }
    else await until(() => delayed, "Delayed catalog was not requested");
    await select(test, "b", moduleId);
    await select(test, "a", moduleId);
    gate.resolve();
    await until(() => test.state.aborted.some(item => {
      const failed = new URL(item.url);
      return failed.pathname === "/api/jobs/a/properties" && (kind === "catalog" ? !failed.searchParams.has("view") : failed.searchParams.get("view") === "scope");
    }), `Old A ${kind} request was not aborted`);
    await flush(test.page);
    const text = await test.page.locator("body").innerText();
    assert.ok(!text.includes("STALE_A_RESPONSE") && !text.includes("STALE_FAILURE_FROM_A"), "Stale activation changed the active page");
    assert.ok(text.includes("Fixture_A_R1"), "Latest A activation was not retained");
    assert.equal(test.requests("catalog", "a").length, 2, "A/B/A did not recreate A's activation");
    assert.equal(await test.page.getByRole("button", { name: "Retry loading results", exact: true }).count(), 0);
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function revisionRefresh(browser, url, repeatedConflict) {
  let conflict = true;
  const test = await createFixture(browser, url, { hook: (item, state) => {
    if (item.view !== "scope" || !conflict) return null;
    if (!repeatedConflict) { conflict = false; state.revisions.a = 2; }
    return { status: 409, body: "result publication changed" };
  } });
  try {
    await navigate(test, "SCF");
    if (repeatedConflict) {
      await test.page.getByRole("button", { name: "Retry loading results", exact: true }).waitFor();
      await flush(test.page);
      assert.equal(test.requests("catalog").length, 2, "Repeated 409 did not stop after one automatic refresh");
      assert.equal(test.requests("scope").length, 2, "Repeated 409 retried without a bound");
      conflict = false;
      await test.page.getByRole("button", { name: "Retry loading results", exact: true }).click();
    }
    await test.page.locator('[data-module-id="scf"] .scf-workspace').waitFor();
    assert.equal(test.requests("catalog").length, 2, "409 refresh catalog count differs");
    assert.deepEqual(test.requests("scope").map(item => item.revision), repeatedConflict ? [1, 1, 1] : [1, 2]);
    assert.ok(test.requests("scope").every(item => item.keys.length === 1 && item.keys[0] === "scf"));
    if (!repeatedConflict) assert.ok((await test.page.locator(".stage-header").innerText()).includes("a.out"));
    test.check();
  } finally { await test.close(); }
}

async function completeExport(browser, url, format) {
  const test = await createFixture(browser, url);
  try {
    assert.equal(test.requests("scope").length, 0);
    let text;
    if (format === "audit") {
      await test.page.locator(".developer-details > summary").click();
      await test.page.getByRole("region", { name: "Plugin architecture audit", exact: true }).waitFor();
      text = await exported(test, "orca-workbench-plugin-architecture-audit.json", () => test.page.getByRole("button", { name: "Export module audit", exact: true }).click());
      const audit = JSON.parse(text);
      assert.equal(audit.schema, "orca-workbench/plugin-architecture-audit.v1");
      assert.deepEqual(audit.source, { jobName: "a.out", sourcePath: "/fixture/a.out", selectedParserGroups: 3, tableDatasets: 2, tableRows: 2 });
    } else if (format === "json") {
      text = await exported(test, "orca-workbench-selected-properties.json", () => test.page.getByRole("button", { name: "Export view JSON", exact: true }).click());
      assert.deepEqual(JSON.parse(text), publication("a", 1).full.properties, "Header JSON omitted or changed an unloaded section");
    } else {
      text = await exported(test, "orca-workbench-selected-tables.csv", () => test.page.getByRole("button", { name: "Export tables CSV", exact: true }).click());
      assert.ok(text.includes("iteration,energy_Eh") && text.includes("1,-1"), "SCF rows missing from complete CSV");
      assert.ok(text.includes("id,marker,value") && text.includes("a,COMPLETE_A_REV_1,1.125"), "Previously unloaded rows missing from complete CSV");
    }
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["metadata", "scf", "fixture_payload"]], `${format} did not request the complete inventory`);
    test.check();
  } finally { await test.close(); }
}

async function exportRace(browser, url, change, status = 200) {
  const gate = deferred();
  let delayed = false;
  const test = await createFixture(browser, url, { hook: item => {
    if (item.id === "a" && item.view === "scope" && !delayed) {
      delayed = true; return { gate, status, body: status === 500 ? "stale export failure" : undefined };
    }
  } });
  try {
    const csv = change === "job", label = csv ? "Export tables CSV" : "Export view JSON";
    await test.page.getByRole("button", { name: label, exact: true }).click();
    await until(() => delayed, "Export did not request complete sections");
    if (change === "job") await select(test, "b");
    else {
      await test.page.locator(".inspector-toggle").click();
      const property = test.page.locator(".property-toggle").filter({ has: test.page.locator('button[title="fixture_payload"]') });
      await property.locator("input[type=checkbox]").uncheck();
      await test.page.getByRole("button", { name: "Close inspector", exact: true }).click();
    }
    gate.resolve();
    await until(() => test.requests("scope", "a")[0].fulfilled || test.state.aborted.some(item => item.url.includes("/api/jobs/a/properties?")), "Old export request neither finished nor aborted");
    await until(() => test.page.getByRole("button", { name: label, exact: true }).isEnabled(), "Export remained busy after ownership changed");
    await flush(test.page);
    assert.deepEqual(await test.downloads(), [], "Export downloaded data from an obsolete job/selection");
    assert.ok(!(await test.page.locator("body").innerText()).includes("stale export failure"), "An obsolete export failure changed the active selection's message");
    const filename = csv ? "orca-workbench-selected-tables.csv" : "orca-workbench-selected-properties.json";
    const text = await exported(test, filename, () => test.page.getByRole("button", { name: label, exact: true }).click());
    if (csv) {
      assert.ok(text.includes("COMPLETE_B_REV_1") && !text.includes("COMPLETE_A_REV_1"), "New export belongs to the wrong job");
      assert.ok(test.state.aborted.some(item => item.url.includes("/api/jobs/a/properties?")), "Job change did not abort the old export request");
    } else {
      const { metadata, scf } = publication("a", 1).full.properties;
      assert.deepEqual(JSON.parse(text), { metadata, scf }, "Selection change was not respected by the new export");
      assert.equal(test.requests("scope").length, status === 500 ? 2 : 1, "Export did not reuse completed data or retry its failed request");
    }
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function legacyFallback(browser, url) {
  const test = await createFixture(browser, url, { legacy: true });
  try {
    await navigate(test, "Setup", "setup");
    await navigate(test, "SCF", "scf");
    assert.equal(test.requests("scope").length, 0, "Legacy full response triggered scope requests");
    const text = await exported(test, "orca-workbench-selected-properties.json", () => test.page.getByRole("button", { name: "Export view JSON", exact: true }).click());
    assert.deepEqual(JSON.parse(text), publication("a", 1).full.properties);
    test.check();
  } finally { await test.close(); }
}

function spectralPublication(id, revision) {
  const { job, full: original } = publication(id, revision);
  const properties = {
    metadata: original.properties.metadata,
    tddft: { absorption_spectrum: [{ state: 1, wavelength_nm: 310, energy_eV: 4, fosc: 0.5 }] },
    // No spectral columns here: NBO is available for the legacy orbital audit,
    // but cannot legitimately become an initial master-Spectra dependency.
    nbo: { fixture_marker: `NBO_${id.toUpperCase()}_REV_${revision}`, analysis_status: "synthetic fixture" }
  };
  const property_keys = Object.keys(properties);
  const full = { property_keys, properties };
  const catalog = { schema: "orca-workbench/property-catalog.v1", revision, job, property_keys,
    sections: property_keys.map(key => ({ key, kind: "object", fields: Object.keys(properties[key]) })),
    tables: [{ id: "tddft:tddft.absorption_spectrum:0", propertyKey: "tddft", path: "tddft.absorption_spectrum",
      segments: ["absorption_spectrum"], columns: ["state", "wavelength_nm", "energy_eV", "fosc"],
      row_count: 1, all_rows_are_objects: true }] };
  return { job, full, catalog };
}

async function spectraLazyNboAudit(browser, url) {
  const gate = deferred();
  const test = await createFixture(browser, url, { publication: spectralPublication,
    hook: item => item.view === "scope" && item.keys.includes("nbo") ? { gate } : null });
  try {
    assert.equal(test.requests("scope").length, 0, "Spectral catalog caused an Overview section request");
    await navigate(test, "Spectra", "spectra");
    const spectra = test.page.locator('[data-module-id="spectra"]');
    await spectra.locator('.spectra-master-workbench:not(.empty)').waitFor();
    await spectra.getByRole("combobox", { name: "Active spectral dataset", exact: true }).waitFor();
    const audit = spectra.locator(".spectra-legacy-details");
    const auditToggle = audit.locator(":scope > summary");
    await auditToggle.waitFor();
    assert.equal(await audit.evaluate(element => element.open), false, "Legacy audit starts open");
    assert.equal(await audit.locator(".spectrum-workbench").count(), 0, "Closed legacy instrument was mounted");
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["tddft"]], "Master Spectra fetched NBO or unrelated sections");

    await auditToggle.click();
    await until(() => test.requests("scope").length === 2, "Opening the audit did not request NBO");
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["tddft"], ["nbo"]], "Audit did not request only its missing NBO section");
    await audit.getByText("Loading orbital-character details for the electronic audit…", { exact: true }).waitFor();
    assert.equal(await audit.locator(".spectrum-workbench").count(), 0, "Legacy instrument mounted before NBO completed");
    gate.resolve();
    await audit.locator(".spectrum-workbench").waitFor();
    await audit.locator(".table-preview tbody tr").first().waitFor();
    assert.equal(await audit.locator('[aria-busy="true"]').count(), 0, "Audit remained busy after NBO completed");

    await auditToggle.click();
    await until(async () => await audit.locator(".spectrum-workbench").count() === 0, "Closing did not unmount the legacy instrument");
    await auditToggle.click();
    await audit.locator(".spectrum-workbench").waitFor();
    await flush(test.page);
    assert.deepEqual(test.requests("scope").map(item => item.keys), [["tddft"], ["nbo"]], "Reopening refetched an already loaded section");
    assert.equal(test.requests("catalog").length, 1, "Legacy audit refetched the catalog");
    assert.ok(test.requests("scope").every(item => item.revision === 1 && item.fulfilled), "Audit scopes did not complete at the catalog revision");
    assert.deepEqual(test.state.consoleErrors, [], "Unexpected console errors in lazy audit");
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function main() {
  const args = {};
  for (let i = 2; i < process.argv.length; i += 2) {
    assert.ok(["--root", "--out", "--checks"].includes(process.argv[i]) && process.argv[i + 1], "Use [--root REPO] [--out EXTERNAL_JSON] [--checks SUBSTRING]");
    const key = process.argv[i].slice(2);
    args[key] = key === "checks" ? process.argv[i + 1] : path.resolve(process.argv[i + 1]);
  }
  const root = args.root ? path.join(args.root, "orca_workbench/web") : path.resolve(__dirname, "..");
  let server, browser;
  const report = { schema_version: 1, source_root: root, check_filter: args.checks || null,
    browser_channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", checks: [] };
  const checks = [
    ["catalog-only overview; dependencies; scoped/supporting retries; loaded reuse", lazyAndRetry],
    ["pending sections shared across view changes", pendingViewReuse],
    ...["catalog", "scope"].flatMap(kind => [200, 500].map(status => [`A/B/A ${kind} late ${status}; activation abort`, (browser, url) => activationRace(browser, url, kind, status)])),
    ["409 refresh adopts new catalog revision", (browser, url) => revisionRefresh(browser, url, false)],
    ["repeated 409 bounded; manual retry", (browser, url) => revisionRefresh(browser, url, true)],
    ...["json", "csv", "audit"].map(format => [`complete ${format} from unloaded inventory`, (browser, url) => completeExport(browser, url, format)]),
    ...["selection", "job"].map(change => [`export suppressed after ${change} change`, (browser, url) => exportRace(browser, url, change)]),
    ...["selection", "job"].map(change => [`export suppressed after ${change} change late 500`, (browser, url) => exportRace(browser, url, change, 500)]),
    ["older-server complete-response compatibility", legacyFallback],
    ["Spectra legacy audit lazily loads NBO once and reuses it", spectraLazyNboAudit]
  ].filter(([name]) => !args.checks || name.toLowerCase().includes(args.checks.toLowerCase()));
  assert.ok(checks.length, "--checks did not select any check");
  try {
    let url = process.env.WORKBENCH_URL;
    if (!url) {
      const { createServer } = await import("vite");
      const cacheParent = args.out ? path.dirname(args.out) : os.tmpdir();
      fs.mkdirSync(cacheParent, { recursive: true });
      const cacheDir = path.join(fs.mkdtempSync(path.join(cacheParent, "workbench-scoped-ui-")), "node_modules", ".vite");
      server = await createServer({ root, cacheDir, logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen();
      url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: report.browser_channel, headless: true });
    report.browser_version = browser.version();
    for (const [name, check] of checks) {
      const entry = { name, status: "running" };
      lastFixtureEvidence = null;
      try { await check(browser, url); entry.status = "passed"; }
      catch (error) { entry.status = "failed"; entry.error = String(error.stack || error); entry.evidence = lastFixtureEvidence; }
      report.checks.push(entry);
      console.log(`${entry.status === "passed" ? "PASS" : "FAIL"}: ${name}${entry.error ? `: ${entry.error.split("\n")[0]}` : ""}`);
    }
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
    report.status = report.checks.length === checks.length && report.checks.every(check => check.status === "passed") ? "passed" : "failed";
    if (args.out) { fs.mkdirSync(path.dirname(args.out), { recursive: true }); fs.writeFileSync(args.out, JSON.stringify(report, null, 2)); }
  }
  if (report.status !== "passed") process.exitCode = 1;
}

main().catch(error => { console.error(error); process.exitCode = 1; });
