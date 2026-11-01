// Plain Playwright regression for catalog/query-page table transport.
// node tests/workbench-paged-tables-ui.cjs [--root REPO] [--out EXTERNAL_JSON]
//   [--checks SUBSTRING]; WORKBENCH_URL may supply an existing frontend.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const QUERY_SCHEMA = "orca-workbench/table-query.v1";
let lastEvidence = null;
const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
function deferred() { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; }
async function until(predicate, message, timeout = 15000) {
  const end = Date.now() + timeout;
  while (!(await predicate())) { if (Date.now() >= end) throw new Error(message); await new Promise(done => setTimeout(done, 20)); }
}
async function flush(page) { await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))); }
function resolveTable(properties, descriptor) {
  let value = properties[descriptor.propertyKey];
  for (const segment of descriptor.segments) value = value[segment];
  assert.ok(Array.isArray(value), `Not a table array: ${descriptor.id}`);
  return value;
}
function collectRecords(array) { return array.flatMap((row, index) => isRecord(row) ? [{ row, index }] : []); }
function labelText(value) {
  if (Array.isArray(value)) return value.map(item => item == null ? "" : labelText(item)).join(",");
  return isRecord(value) ? "[object Object]" : String(value);
}
function compareCells(left, right) {
  if (left == null || right == null) return Number(left == null) - Number(right == null);
  const aNumber = typeof left === "number", bNumber = typeof right === "number";
  if (aNumber && bNumber) return (left > right) - (left < right);
  if (aNumber !== bNumber) return aNumber ? -1 : 1;
  const a = labelText(left).toLowerCase().split(/([0-9]+)/), b = labelText(right).toLowerCase().split(/([0-9]+)/);
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    let x = a[i], y = b[i];
    if (/^[0-9]+$/.test(x) && /^[0-9]+$/.test(y)) {
      x = x.replace(/^0+/, "") || "0"; y = y.replace(/^0+/, "") || "0";
      if (x.length !== y.length) return x.length > y.length ? 1 : -1;
    }
    if (x !== y) return x > y ? 1 : -1;
  }
  return (a.length > b.length) - (a.length < b.length);
}
function buildQueryPage(descriptor, array, revision, { offset = 0, limit = 50, q = "", sort = null, descending = false } = {}) {
  assert.ok(Number.isInteger(offset) && offset >= 0 && Number.isInteger(limit) && limit > 0 && limit <= 10000, "Invalid page range");
  assert.ok(sort === null || descriptor.columns.includes(sort), "Unknown sort column");
  assert.ok(!descending || sort, "Descending without a sort column");
  const text = q.trim().toLowerCase();
  let records = collectRecords(array);
  assert.equal(records.length, descriptor.row_count, "Catalog/table row count mismatch");
  if (text) records = records.filter(({ row }) => descriptor.columns.some(column => {
    const value = row[column];
    return (value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value)).toLowerCase().includes(text);
  }));
  if (sort) records.sort((a, b) => {
    const x = a.row[sort], y = b.row[sort], order = compareCells(x, y);
    return (descending && x != null && y != null ? -order : order) || a.index - b.index;
  });
  const page = records.slice(offset, offset + limit);
  return { schema: "orca-workbench/property-table-query.v1", revision, table: descriptor,
    query: { schema: QUERY_SCHEMA, text, sort, descending }, offset, limit,
    total_rows: descriptor.row_count, matched_rows: records.length,
    source_rows: page.map(item => item.index), rows: page.map(item => item.row) };
}
function utf8Csv(rows, columns) {
  const cell = value => {
    const text = value == null || value === "" ? "N/A" : typeof value === "object" ? JSON.stringify(value) : String(value);
    return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [columns.map(cell).join(","), ...rows.map(row => columns.map(column => cell(row[column])).join(","))].join("\n");
}

function publication(id, revision = 1, capability = true) {
  const array = [null];
  for (let i = 0; i < 2125; i++) {
    array.push({ label: `${id.toUpperCase()} R${revision} row${i + 1}`, value: i === 2124 ? null : i + 0.125,
      group: i % 2 === 0 ? "EVEN" : "ODD", deep: { tag: i === 2124 ? "NEEDLE_OFF_PAGE" : `native_${i}`, revision },
      printed: i === 2 ? "a,quoted\nlabel" : i === 3 ? false : `item${i + 1}` });
    if (i % 17 === 0) array.push("non-record source gap");
  }
  const properties = { metadata: { method: `TableFixture_${id}_R${revision}` }, records: { rows: array },
    unrelated: { rows: Array.from({ length: 4 }, (_, i) => ({ label: `OTHER_${id.toUpperCase()}_${i}`, value: 100 + i })) } };
  const job = { id, batch_id: "tables-fixture", result_revision: revision, name: `${id}.out`, path: `/fixture/${id}.out`,
    status: "parsed", warnings: [], output_paths: [], summary: { method: `TableFixture_${id}_R${revision}`, calculation_type: "Synthetic regression" } };
  const tables = [
    { id: "records:records.rows:0", propertyKey: "records", path: "records.rows", segments: ["rows"],
      columns: ["label", "value", "group", "deep", "printed"], row_count: 2125, all_rows_are_objects: false },
    { id: "unrelated:unrelated.rows:1", propertyKey: "unrelated", path: "unrelated.rows", segments: ["rows"],
      columns: ["label", "value"], row_count: 4, all_rows_are_objects: true }
  ];
  const property_keys = Object.keys(properties), full = { property_keys, properties };
  const catalog = { schema: "orca-workbench/property-catalog.v1", revision, job, property_keys, tables,
    sections: property_keys.map(key => ({ key, kind: "object", fields: Object.keys(properties[key]) })),
    ...(capability ? { table_queries: { schema: QUERY_SCHEMA, max_page_size: 10000 } } : {}) };
  return { job, full, catalog };
}

function captureDownloads() {
  const create = URL.createObjectURL.bind(URL), blobs = new Map();
  window.__tableDownloads = [];
  URL.createObjectURL = blob => { const url = create(blob); blobs.set(url, blob); return url; };
  document.addEventListener("click", event => {
    const link = event.target.closest?.("a[download]");
    if (!link || !blobs.has(link.href)) return;
    event.preventDefault();
    const filename = link.download;
    void blobs.get(link.href).text().then(text => window.__tableDownloads.push({ filename, text }));
  }, true);
}

async function fixture(browser, url, options = {}) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  // Cold Vite compilation is outside the grid interaction/latency checks.
  page.setDefaultNavigationTimeout(60000);
  const state = { revisions: { a: 1, b: 1 }, requests: [], pageErrors: [], consoleErrors: [], protocolErrors: [], aborted: [], gates: [],
    legacy: Boolean(options.legacy), capability: options.capability !== false, hook: options.hook || (() => null) };
  page.on("pageerror", error => state.pageErrors.push(String(error)));
  page.on("console", message => { if (message.type() === "error") state.consoleErrors.push(message.text()); });
  page.on("requestfailed", request => state.aborted.push({ url: request.url(), error: request.failure()?.errorText }));
  await context.addInitScript(captureDownloads);
  await context.route("**/api/**", async route => {
    const request = route.request(), url = new URL(request.url());
    const match = url.pathname.match(/^\/api\/jobs\/(a|b)\/(properties|provenance|snapshots)$/);
    const params = url.searchParams;
    const item = { path: url.pathname, id: match?.[1], kind: match?.[2],
      view: params.get("view") || request.headers()["x-workbench-view"] || (params.has("keys") ? "scope" : "full"),
      revision: params.has("revision") ? Number(params.get("revision")) : null, keys: params.getAll("keys"),
      table: params.get("table"), offset: Number(params.get("offset") || 0), limit: Number(params.get("limit") || 200),
      q: params.get("q") || "", sort: params.get("sort") || null, descending: params.get("descending") === "true", fulfilled: false };
    state.requests.push(item);
    let body, status = 200;
    try {
      if (url.pathname === "/api/health") body = { ok: true, name: "Paged tables fixture", version: "test" };
      else if (url.pathname === "/api/plugin-options") body = { options: [] };
      else if (url.pathname === "/api/sample-files") body = { files: ["a", "b"].map(id => ({ path: `/fixture/${id}.out`, name: `${id}.out`, parent: "/fixture" })) };
      else if (["/api/batches", "/api/batches/tables-fixture"].includes(url.pathname)) body = { id: "tables-fixture", status: "finished",
        comparison_path: null, warning: "", jobs: ["a", "b"].map(id => publication(id, state.revisions[id], state.capability).job) };
      else {
        assert.ok(match, `Unmocked endpoint ${url.pathname}`);
        const data = publication(item.id, state.revisions[item.id], state.capability);
        if (item.kind === "properties") {
          if (item.view === "catalog") body = state.legacy ? data.full : data.catalog;
          else if (item.view === "scope") {
            assert.equal(item.revision, data.catalog.revision, "Wrong scope revision");
            assert.ok(item.keys.length && item.keys.every(key => data.full.property_keys.includes(key)), "Unexpected scope keys");
            const keys = data.full.property_keys.filter(key => item.keys.includes(key));
            body = { schema: "orca-workbench/property-scope.v1", revision: data.catalog.revision, property_keys: keys,
              properties: Object.fromEntries(keys.map(key => [key, data.full.properties[key]])) };
          } else if (item.view === "table-query" || item.view === "table") {
            assert.equal(item.revision, data.catalog.revision, "Wrong table revision");
            const table = data.catalog.tables.find(table => table.id === item.table);
            assert.ok(table, "Unknown table id");
            body = buildQueryPage(table, resolveTable(data.full.properties, table), data.catalog.revision, item);
            if (item.view === "table") { body.schema = "orca-workbench/property-table.v1"; delete body.query; delete body.matched_rows; }
            item.source_rows = body.source_rows;
          } else throw new Error(`Unexpected property view ${item.view}`);
        } else {
          if (!state.legacy) assert.equal(item.revision, data.catalog.revision, "Wrong supporting revision");
          body = item.kind === "provenance" ? { text: `Tables ${item.id} R${data.catalog.revision}`, warnings: [] } : { snapshots: {} };
        }
        const decision = await state.hook(item, state, body);
        if (decision?.body !== undefined) body = decision.body;
        if (decision?.status) status = decision.status;
        if (decision?.gate) { state.gates.push(decision.gate); await decision.gate.promise; }
      }
    } catch (error) { state.protocolErrors.push(String(error)); status = 501; body = { detail: String(error) }; }
    item.status = status;
    try { await route.fulfill({ status, contentType: "application/json", body: typeof body === "string" ? body : JSON.stringify(body) }); item.fulfilled = true; }
    catch (error) { item.fulfillError = String(error); }
  });
  const test = { page, context, state, publication: id => publication(id || "a", state.revisions[id || "a"], state.capability),
    requests: view => state.requests.filter(item => item.kind === "properties" && (!view || item.view === view)),
    downloads: () => page.evaluate(() => window.__tableDownloads),
    async close() {
      lastEvidence = { requests: state.requests, page_errors: state.pageErrors, console_errors: state.consoleErrors,
        protocol_errors: state.protocolErrors, aborted: state.aborted,
        active_text: await page.locator(".analysis-stage").innerText().then(text => text.slice(0, 4000)).catch(() => "unavailable") };
      state.gates.forEach(gate => gate.resolve()); await context.close();
    },
    check() { assert.deepEqual(state.pageErrors, []); assert.deepEqual(state.protocolErrors, []); }
  };
  try {
    await page.goto(url, {waitUntil: "domcontentloaded"});
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.locator('[data-module-id="overview"] .overview-job-context p').filter({ hasText: "3 parsed sections" }).waitFor();
    return test;
  } catch (error) {
    await test.close();
    throw error;
  }
}

async function navigate(test, name) {
  await test.page.getByRole("navigation", { name: "Workbench views", exact: true }).getByRole("button", { name, exact: true }).click();
}
function grid(test, table = "records:records.rows:0") { return test.page.locator(`.table-preview[data-table-id=${JSON.stringify(table)}]`).first(); }
async function ready(test, table = "records:records.rows:0") { const target = grid(test, table); await target.waitFor(); await until(async () => await target.getAttribute("data-state") === "ready", "Table grid did not become ready"); return target; }
async function assertRows(test, expected, columns, table = "records:records.rows:0") {
  const target = await ready(test, table);
  const wanted = expected.rows.map((row, i) => ({ source: expected.source_rows[i], cells: columns.map(column => {
    const value = row[column]; return value == null ? "Not reported" : typeof value === "object" ? JSON.stringify(value) : String(value);
  }) }));
  await until(async () => {
    const actual = await target.locator("tbody tr").evaluateAll(rows => rows.map(row => ({ source: Number(row.getAttribute("data-source-row")), cells: [...row.querySelectorAll("td")].map(cell => cell.getAttribute("title")) })));
    return JSON.stringify(actual) === JSON.stringify(wanted);
  }, "Visible records/precision/source indices differ from the complete-query reference");
}
function expectedPage(test, query = {}, tableIndex = 0, id = "a") {
  const data = test.publication(id), table = data.catalog.tables[tableIndex];
  return buildQueryPage(table, resolveTable(data.full.properties, table), data.catalog.revision, { limit: 50, ...query });
}
async function download(test, filename, action) {
  const count = (await test.downloads()).length; await action();
  await until(async () => (await test.downloads()).length > count, `Missing ${filename} export`);
  const result = (await test.downloads())[count]; assert.equal(result.filename, filename); return result.text;
}
async function chooseTable(test, index) { await test.page.getByRole("navigation", { name: "Available parsed tables", exact: true }).getByRole("button").nth(index).click(); }
function isPage(item) { return item.kind === "properties" && ["table-query", "table"].includes(item.view); }

async function pagedControlsAndExports(browser, url) {
  const test = await fixture(browser, url);
  try {
    assert.equal(test.requests().filter(isPage).length, 0);
    await navigate(test, "Tables");
    await test.page.locator('.tables-workspace[data-source-mode="paged"]').waitFor();
    const first = expectedPage(test), table = first.table;
    await assertRows(test, first, table.columns);
    assert.equal(test.requests("scope").length, 0, "Tables entry loaded complete sections");
    assert.deepEqual(test.requests("table-query").map(item => [item.table, item.offset, item.limit]), [[table.id, 0, 50]], "Entry did not fetch exactly one visible page");
    await navigate(test, "Overview"); await navigate(test, "Tables"); await assertRows(test, first, table.columns);
    assert.equal(test.requests("table-query").length, 1, "Reopening refetched the cached first page");
    let target = grid(test);
    await target.getByRole("button", { name: "Next page", exact: true }).click();
    await assertRows(test, expectedPage(test, { offset: 50 }), table.columns);
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("  NEEDLE_OFF_PAGE  ");
    await assertRows(test, expectedPage(test, { q: "NEEDLE_OFF_PAGE" }), table.columns);
    assert.equal(expectedPage(test, { q: "NEEDLE_OFF_PAGE" }).rows.length, 1, "Fixture lost its off-page nested match");
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("");
    await assertRows(test, first, table.columns);
    const sort = target.getByRole("button", { name: "Sort Records / Rows by Value", exact: true });
    await sort.click(); await assertRows(test, expectedPage(test, { sort: "value" }), table.columns);
    await sort.click(); await assertRows(test, expectedPage(test, { sort: "value", descending: true }), table.columns);
    const descending = expectedPage(test, { sort: "value", descending: true, limit: 10000 });
    assert.equal(descending.rows[0].value, 2123.125, "Numerical global sort did not include off-page values");
    assert.equal(descending.rows.at(-1).value, null, "Missing numerical values must remain last");
    await target.getByRole("button", { name: "Last page", exact: true }).click();
    await assertRows(test, expectedPage(test, { offset: 2100, sort: "value", descending: true }), table.columns);
    await target.getByRole("combobox", { name: "Rows shown for Records / Rows", exact: true }).selectOption("25");
    await assertRows(test, expectedPage(test, { limit: 25, sort: "value", descending: true }), table.columns);
    await target.getByRole("combobox", { name: "Rows shown for Records / Rows", exact: true }).selectOption("all");
    await assertRows(test, descending, table.columns);
    await target.getByRole("combobox", { name: "Rows shown for Records / Rows", exact: true }).selectOption("50");
    await assertRows(test, expectedPage(test, { sort: "value", descending: true }), table.columns);

    const complete = await download(test, "records-rows.csv", () => target.getByRole("button", { name: "Export table", exact: true }).click());
    const all = expectedPage(test, { limit: 10000 });
    assert.deepEqual(Buffer.from(complete), Buffer.from(utf8Csv(all.rows, table.columns)), "Whole-table CSV is a truncated/filtered/rounded page");
    await target.locator(".table-column-picker > summary").click();
    await target.locator('.table-column-picker label[title="deep"] input').uncheck();
    const selectedColumns = table.columns.filter(column => column !== "deep");
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("EVEN");
    await assertRows(test, expectedPage(test, { q: "EVEN", sort: "value", descending: true }), selectedColumns);
    const filtered = await download(test, "records-rows-filtered.csv", () => target.getByRole("button", { name: "Export filtered CSV", exact: true }).click());
    const matched = expectedPage(test, { q: "EVEN", sort: "value", descending: true, limit: 10000 });
    assert.equal(matched.rows.length, 1063);
    assert.deepEqual(Buffer.from(filtered), Buffer.from(utf8Csv(matched.rows, selectedColumns)), "Filtered CSV lost global matches, sort order, or selected columns");
    const beforeDetails = test.requests().length;
    await test.page.getByText("Table structure and source details", { exact: true }).click();
    await test.page.locator('[data-table-details="ready"]').waitFor();
    const details = test.page.locator('[data-table-details="ready"]');
    const protocol = JSON.parse(await download(test, "orca-table-reuse-protocol.json", () => details.getByRole("button", { name: "Export table protocol", exact: true }).click()));
    assert.equal(protocol.activeTable.id, table.id); assert.equal(protocol.activeTable.rows, 2125); assert.equal(protocol.activeTable.columns, 5);
    assert.ok(test.requests().filter(isPage).some(item => item.offset >= 2000), "Full table actions never fetched their second complete page");
    assert.ok(test.requests().slice(beforeDetails).filter(isPage).every(item => item.table === table.id), "Details loaded another table");
    assert.equal(test.requests("scope").length, 0, "Complete table details loaded unrelated sections");
    test.check();
  } finally { await test.close(); }
}

async function loadedSectionsReused(browser, url) {
  const test = await fixture(browser, url);
  try {
    assert.equal(test.requests("scope").length, 0);
    assert.equal(test.requests().filter(isPage).length, 0);
    await navigate(test, "Raw data");
    await test.page.locator('[data-module-id="raw"]').waitFor();
    const sections = test.requests("scope");
    assert.equal(sections.length, 1, "Raw data did not load one complete canonical scope");
    assert.deepEqual(sections[0].keys, test.publication().full.property_keys);
    assert.ok(sections[0].fulfilled, "Raw data mounted before its canonical scope completed");

    await navigate(test, "Tables");
    await test.page.locator('.tables-workspace[data-source-mode="paged"]').waitFor();
    const first = expectedPage(test), columns = first.table.columns;
    await assertRows(test, first, columns);
    const target = grid(test);
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("NEEDLE_OFF_PAGE");
    await assertRows(test, expectedPage(test, { q: "NEEDLE_OFF_PAGE" }), columns);
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("");
    await assertRows(test, first, columns);
    const sort = target.getByRole("button", { name: "Sort Records / Rows by Value", exact: true });
    await sort.click(); await assertRows(test, expectedPage(test, { sort: "value" }), columns);
    await sort.click(); await assertRows(test, expectedPage(test, { sort: "value", descending: true }), columns);
    const text = await download(test, "records-rows.csv", () => target.getByRole("button", { name: "Export table", exact: true }).click());
    const complete = expectedPage(test, { limit: 10000 });
    assert.deepEqual(Buffer.from(text), Buffer.from(utf8Csv(complete.rows, columns)), "Loaded canonical table export changed rows or native precision");
    assert.equal(test.requests().filter(isPage).length, 0, "Loaded canonical sections caused a table/page refetch");
    assert.equal(test.requests("scope").length, 1, "Tables/search/sort/export refetched an already loaded section");
    assert.equal(test.requests("catalog").length, 1, "Reusing loaded sections refreshed the catalog");
    test.check();
  } finally { await test.close(); }
}

async function pageRetry(browser, url) {
  let failed = false;
  const test = await fixture(browser, url, { hook: item => {
    if (isPage(item) && !failed) { failed = true; return { status: 500, body: "FIRST_PAGE_FAILURE" }; }
  } });
  try {
    await navigate(test, "Tables"); await test.page.getByRole("button", { name: "Retry table data", exact: true }).waitFor();
    assert.equal(await grid(test).getAttribute("data-state"), "error");
    await test.page.getByRole("button", { name: "Retry table data", exact: true }).click();
    await assertRows(test, expectedPage(test), expectedPage(test).table.columns);
    assert.equal(test.requests("table-query").length, 2); assert.equal(test.requests("catalog").length, 1); assert.equal(test.requests("scope").length, 0);
    test.check();
  } finally { await test.close(); }
}

async function stalePage(browser, url, change, status) {
  const gate = deferred(); let delayed = false;
  const test = await fixture(browser, url, { hook: (item, state, body) => {
    if (!isPage(item) || delayed || (change === "query" && item.q !== "late")) return null;
    delayed = true;
    return { gate, status, body: status === 200 ? { ...body, rows: body.rows.map(row => ({ ...row, label: "STALE_PAGE_RESPONSE" })) } : "STALE_PAGE_FAILURE" };
  } });
  try {
    await navigate(test, "Tables");
    if (change === "query") {
      await assertRows(test, expectedPage(test), expectedPage(test).table.columns);
      await grid(test).getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("late");
    }
    await until(() => delayed, "Expected delayed page request was not sent");
    if (change === "table") { await chooseTable(test, 1); await assertRows(test, expectedPage(test, {}, 1), ["label", "value"], "unrelated:unrelated.rows:1"); }
    else {
      await grid(test).getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("EVEN");
      await assertRows(test, expectedPage(test, { q: "EVEN" }), expectedPage(test).table.columns);
    }
    gate.resolve(); await flush(test.page);
    if (change === "table") await assertRows(test, expectedPage(test, {}, 1), ["label", "value"], "unrelated:unrelated.rows:1");
    else await assertRows(test, expectedPage(test, { q: "EVEN" }), expectedPage(test).table.columns);
    assert.ok(!(await test.page.locator(".analysis-stage").innerText()).includes("STALE_PAGE"), "Old page overwrote the current selection/error state");
    assert.equal(await test.page.getByRole("button", { name: "Retry table data", exact: true }).count(), 0);
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function revisionChange(browser, url, repeated) {
  let conflict = true;
  const test = await fixture(browser, url, { hook: (item, state) => {
    if (!isPage(item) || !conflict) return null;
    state.revisions.a = repeated ? Math.min(item.revision + 1, 3) : 2;
    if (!repeated) conflict = false;
    return { status: 409, body: "table revision changed" };
  } });
  try {
    await navigate(test, "Tables");
    if (repeated) {
      await test.page.getByRole("button", { name: "Retry table data", exact: true }).waitFor();
      assert.equal(test.requests("catalog").length, 2); assert.equal(test.requests("table-query").length, 2);
      conflict = false; await test.page.getByRole("button", { name: "Retry table data", exact: true }).click();
    }
    await assertRows(test, expectedPage(test), expectedPage(test).table.columns);
    assert.equal(test.requests("catalog").length, repeated ? 3 : 2);
    assert.deepEqual(test.requests("table-query").map(item => item.revision), repeated ? [1, 2, 3] : [1, 2]);
    test.check();
  } finally { await test.close(); }
}

async function detailsRetry(browser, url) {
  let detailsRequested = false, failed = false;
  const test = await fixture(browser, url, { hook: item => {
    if (detailsRequested && isPage(item) && !failed) { failed = true; return { status: 500, body: "DETAILS_PAGE_FAILURE" }; }
  } });
  try {
    await navigate(test, "Tables"); await assertRows(test, expectedPage(test), expectedPage(test).table.columns);
    detailsRequested = true;
    await test.page.getByText("Table structure and source details", { exact: true }).click();
    await test.page.locator('[data-table-details="error"]').waitFor();
    await test.page.getByRole("button", { name: "Retry table details", exact: true }).click();
    await test.page.locator('[data-table-details="ready"]').waitFor();
    assert.equal(await grid(test).getAttribute("data-state"), "ready", "Details failure replaced the usable grid");
    assert.equal(test.requests("scope").length, 0);
    assert.ok(test.requests().filter(isPage).every(item => item.table === "records:records.rows:0"));
    test.check();
  } finally { await test.close(); }
}

async function fallback(browser, url, legacy) {
  const test = await fixture(browser, url, { capability: false, legacy });
  try {
    await navigate(test, "Tables"); await test.page.locator(".tables-workspace .table-preview tbody tr").first().waitFor();
    assert.equal(await test.page.locator('.tables-workspace[data-source-mode="paged"]').count(), 0);
    assert.equal(test.requests().filter(isPage).length, 0, "Fallback used unsupported table queries");
    assert.equal(test.requests("scope").length, legacy ? 0 : 1);
    const target = test.page.locator(".tables-workspace .table-preview").first();
    await target.getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("NEEDLE_OFF_PAGE");
    await until(async () => await target.locator("tbody tr").count() === 1, "Fallback search ignored off-page rows");
    const text = await download(test, "records-rows.csv", () => target.getByRole("button", { name: "Export table", exact: true }).click());
    const all = expectedPage(test, { limit: 10000 });
    assert.deepEqual(Buffer.from(text), Buffer.from(utf8Csv(all.rows, all.table.columns)));
    test.check();
  } finally { await test.close(); }
}

async function staleExport(browser, url, change, status) {
  const gate = deferred(); let armed = false, delayed = false;
  const test = await fixture(browser, url, { hook: item => {
    if (armed && isPage(item) && !delayed) { delayed = true; return { gate, status, ...(status === 200 ? {} : { body: "STALE_EXPORT_FAILURE" }) }; }
  } });
  try {
    await navigate(test, "Tables"); await assertRows(test, expectedPage(test), expectedPage(test).table.columns);
    armed = true;
    await grid(test).getByRole("button", { name: "Export table", exact: true }).click();
    await until(() => delayed, "Complete export did not request missing rows");
    if (change === "table") { await chooseTable(test, 1); await ready(test, "unrelated:unrelated.rows:1"); }
    else if (change === "query") await grid(test).getByRole("textbox", { name: "Search Records / Rows", exact: true }).fill("EVEN");
    else if (change === "column") {
      await grid(test).locator(".table-column-picker > summary").click();
      await grid(test).locator('.table-column-picker label[title="deep"] input').uncheck();
    } else {
      await test.page.locator(".job-row").filter({ has: test.page.locator(".job-name", { hasText: "b.out" }) }).click();
      await test.page.locator('.stage-header[data-job-name="b.out"]').waitFor();
      await assertRows(test, expectedPage(test, {}, 0, "b"), expectedPage(test).table.columns);
    }
    gate.resolve();
    await until(() => test.requests().filter(isPage).filter(item => item.id === "a").every(item => item.fulfilled || item.fulfillError || test.state.aborted.some(failed => failed.url.includes("/api/jobs/a/properties"))), "Old export page remained unresolved");
    await flush(test.page);
    assert.deepEqual(await test.downloads(), [], "Obsolete table/query/columns/job export downloaded data");
    assert.ok(!(await test.page.locator(".analysis-stage").innerText()).includes("STALE_EXPORT_FAILURE"), "Obsolete export failure affected the current view");
    test.check();
  } finally { gate.resolve(); await test.close(); }
}

async function main() {
  const args = {};
  for (let i = 2; i < process.argv.length; i += 2) {
    assert.ok(["--root", "--out", "--checks"].includes(process.argv[i]) && process.argv[i + 1], "Use --root/--out/--checks VALUE");
    const key = process.argv[i].slice(2); args[key] = key === "checks" ? process.argv[i + 1] : path.resolve(process.argv[i + 1]);
  }
  const root = args.root ? path.join(args.root, "orca_workbench/web") : path.resolve(__dirname, "..");
  const checks = [
    ["catalog-only paged entry; cache; whole-table controls; exact exports; complete lazy details", pagedControlsAndExports],
    ["loaded canonical sections feed paged Tables with zero refetch", loadedSectionsReused],
    ["page failure has independent retry", pageRetry],
    ...["table", "query"].flatMap(change => [200, 500].map(status => [`stale ${change} page ${status} ignored`, (browser, url) => stalePage(browser, url, change, status)])),
    ["revision refresh preserves Tables and adopts revision2", (browser, url) => revisionChange(browser, url, false)],
    ["repeated table409 is bounded; manual retry", (browser, url) => revisionChange(browser, url, true)],
    ["complete table details retry leaves grid usable", detailsRetry],
    ["catalog without query capability falls back to full sections", (browser, url) => fallback(browser, url, false)],
    ["old server complete-response fallback", (browser, url) => fallback(browser, url, true)],
    ...["table", "query", "column", "job"].flatMap(change => [200, 500].map(status => [`export ${change} change late${status} suppressed`, (browser, url) => staleExport(browser, url, change, status)]))
  ].filter(([name]) => !args.checks || name.toLowerCase().includes(args.checks.toLowerCase()));
  assert.ok(checks.length, "No selected checks");
  const report = { schema_version: 1, source_root: root, check_filter: args.checks || null, checks: [] };
  let server, browser;
  try {
    let url = process.env.WORKBENCH_URL;
    if (!url) {
      const { createServer } = await import("vite");
      const parent = args.out ? path.dirname(args.out) : os.tmpdir(); fs.mkdirSync(parent, { recursive: true });
      const cacheDir = path.join(fs.mkdtempSync(path.join(parent, "workbench-paged-ui-")), "node_modules", ".vite");
      server = await createServer({ root, cacheDir, logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen(); url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    report.browser_version = browser.version();
    for (const [name, check] of checks) {
      const result = { name, status: "running" }; lastEvidence = null;
      try { await check(browser, url); result.status = "passed"; }
      catch (error) { result.status = "failed"; result.error = String(error.stack || error); result.evidence = lastEvidence; }
      report.checks.push(result); console.log(`${result.status === "passed" ? "PASS" : "FAIL"}: ${name}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
    }
  } finally {
    if (browser) await browser.close(); if (server) await server.close();
    report.status = report.checks.length === checks.length && report.checks.every(item => item.status === "passed") ? "passed" : "failed";
    if (args.out) { fs.mkdirSync(path.dirname(args.out), { recursive: true }); fs.writeFileSync(args.out, JSON.stringify(report, null, 2)); }
  }
  if (report.status !== "passed") process.exitCode = 1;
}

module.exports = { buildQueryPage, collectRecords, resolveTable, utf8Csv };
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
