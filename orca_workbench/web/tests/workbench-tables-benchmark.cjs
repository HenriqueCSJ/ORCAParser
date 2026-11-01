// Real captured responses only; no backend/parser/ORCA work or source mutations.
// Run this same harness against before and after source roots:
// node tests/workbench-tables-benchmark.cjs --root REPO --fixtures-dir DIR
//   --out EXTERNAL_JSON --trials N [--cases casscf,tddft,frequencies]
//   [--label before|after] [--largest true|false]
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");
const { buildQueryPage, resolveTable } = require("./workbench-paged-tables-ui.cjs");

function args() {
  const result = {};
  const allowed = ["root", "fixtures-dir", "out", "trials", "cases", "label", "largest"];
  for (let i = 2; i < process.argv.length; i += 2) {
    const flag = process.argv[i];
    assert.ok(flag?.startsWith("--") && allowed.includes(flag.slice(2)) && process.argv[i + 1] && !process.argv[i + 1].startsWith("--"), `Invalid flag/value ${flag}`);
    assert.ok(!(flag.slice(2) in result), `Duplicate ${flag}`); result[flag.slice(2)] = process.argv[i + 1];
  }
  for (const key of ["root", "fixtures-dir", "out", "trials"]) assert.ok(result[key], `Pass --${key}`);
  for (const key of ["root", "fixtures-dir", "out"]) result[key] = path.resolve(result[key]);
  result.trials = Number(result.trials); assert.ok(Number.isInteger(result.trials) && result.trials > 0, "Invalid trials");
  assert.ok([undefined, "true", "false"].includes(result.largest), "--largest must be true or false");
  result.largest = result.largest !== "false";
  result.cases = result.cases ? result.cases.split(",").map(item => item.trim()) : ["casscf", "tddft", "frequencies"];
  assert.ok(result.cases.length && new Set(result.cases).size === result.cases.length);
  for (const name of result.cases) assert.match(name, /^[a-zA-Z0-9_-]+$/);
  const relative = path.relative(result.root, result.out);
  assert.ok(relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative), "Output must be external to the source root");
  return result;
}
function encoded(value) { const body = JSON.stringify(value); return { body, bytes: Buffer.byteLength(body) }; }
function tableQueryKey(table, offset, limit, text, sort, descending) { return JSON.stringify([table, offset, limit, text, sort, descending]); }
function prepare(name, directory, largest) {
  const file = path.join(directory, `${name}.json`), data = JSON.parse(fs.readFileSync(file, "utf8"));
  for (const field of ["job", "properties", "catalog", "provenance", "snapshots"]) assert.ok(data[field], `${file}: missing ${field}`);
  assert.equal(data.job.status, "parsed"); assert.equal(data.catalog.revision, data.job.result_revision);
  assert.deepEqual(data.catalog.property_keys, data.properties.property_keys);
  const catalog = { ...data.catalog, table_queries: { schema: "orca-workbench/table-query.v1", max_page_size: 10000 } };
  assert.ok(catalog.tables.length, "Fixture has no tables");
  const indices = [0];
  const largestIndex = catalog.tables.reduce((index, table, current) => table.row_count > catalog.tables[index].row_count ? current : index, 0);
  if (largest && largestIndex !== 0) indices.push(largestIndex);
  const expected = new Map(), pages = new Map();
  for (const index of indices) {
    const descriptor = catalog.tables[index];
    const page = buildQueryPage(descriptor, resolveTable(data.properties.properties, descriptor), catalog.revision, { offset: 0, limit: 50 });
    expected.set(index, page);
    pages.set(tableQueryKey(descriptor.id, 0, 50, "", null, false), encoded(page));
  }
  const job = data.job;
  const batch = { id: job.batch_id, status: "finished", comparison_path: null, warning: "", jobs: [job] };
  const responses = new Map(Object.entries({
    "/api/health": { ok: true, name: "Tables benchmark", version: "captured-fixture" },
    "/api/plugin-options": { options: [] },
    "/api/sample-files": { files: [{ path: job.path, name: job.name, parent: path.dirname(job.path) }] },
    "/api/batches": batch, [`/api/batches/${job.batch_id}`]: batch,
    [`/api/jobs/${job.id}/provenance`]: data.provenance,
    [`/api/jobs/${job.id}/snapshots`]: data.snapshots
  }).map(([key, value]) => [key, encoded(value)]));
  // Every body, including all-section compatibility scopes and exact selected
  // query pages, is serialized before server/browser startup and measured clicks.
  const full = encoded(data.properties);
  const scope = encoded({ ...data.properties, schema: "orca-workbench/property-scope.v1", revision: catalog.revision });
  return { name, file, job, catalog, indices, largestIndex, expected, pages, responses,
    full, scope, catalogResponse: encoded(catalog), scopeKeys: JSON.stringify([...catalog.property_keys].sort()) };
}
function responseFor(fixture, request) {
  const url = new URL(request.url()), params = url.searchParams, header = request.headers()["x-workbench-view"];
  const view = params.get("view") || header || (params.has("keys") ? "scope" : "full");
  const revision = params.get("revision");
  assert.ok(!header || !params.get("view") || header === params.get("view"), "Conflicting views");
  if (url.pathname.endsWith("/properties")) {
    assert.equal(url.pathname, `/api/jobs/${fixture.job.id}/properties`); assert.equal(request.method(), "GET");
    if (view === "catalog") return { response: fixture.catalogResponse, view };
    if (view === "full") { assert.equal(params.size, params.has("view") ? 1 : 0, "Unexpected complete-response parameters"); return { response: fixture.full, view }; }
    assert.equal(revision, String(fixture.catalog.revision), "Table/scope revision mismatch");
    if (view === "scope") {
      assert.equal(JSON.stringify([...params.getAll("keys")].sort()), fixture.scopeKeys, "Only the baseline's complete scope was prepared");
      return { response: fixture.scope, view };
    }
    assert.equal(view, "table-query", "Unsupported benchmark property view");
    for (const key of params.keys()) assert.ok(["view", "revision", "table", "offset", "limit", "q", "sort", "descending"].includes(key), `Unexpected query parameter ${key}`);
    const descending = params.get("descending") || "false";
    assert.ok(["true", "false"].includes(descending), "Invalid descending value");
    const key = tableQueryKey(params.get("table"), Number(params.get("offset") || 0), Number(params.get("limit") || 200),
      (params.get("q") || "").trim().toLowerCase(), params.get("sort") || null, descending === "true");
    const response = fixture.pages.get(key); assert.ok(response, `Unprepared real table query ${key}`);
    return { response, view };
  }
  if (url.pathname.endsWith("/provenance") || url.pathname.endsWith("/snapshots")) {
    if (revision !== null) assert.equal(revision, String(fixture.catalog.revision), "Supporting revision mismatch");
  }
  const response = fixture.responses.get(url.pathname); assert.ok(response, `Unprepared endpoint ${url.pathname}`);
  return { response, view: null };
}

function instrumentPage() {
  const state = { armed: false, start: null, longTasks: [] };
  state.collect = entries => { for (const entry of entries) state.longTasks.push({ start_ms: entry.startTime, duration_ms: entry.duration }); };
  if (PerformanceObserver.supportedEntryTypes.includes("longtask")) {
    state.observer = new PerformanceObserver(list => state.collect(list.getEntries()));
    state.observer.observe({ type: "longtask", buffered: true });
  }
  document.addEventListener("click", () => { if (state.armed) { state.armed = false; state.start = performance.now(); } }, true);
  window.__tablesBenchmark = state;
}
async function metrics(cdp) {
  const names = ["TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "JSHeapUsedSize", "Nodes", "LayoutCount"];
  return Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.filter(item => names.includes(item.name)).map(item => [item.name, item.value]));
}
async function until(predicate, message, timeout = 60000) {
  const end = Date.now() + timeout;
  while (!(await predicate())) { if (Date.now() >= end) throw new Error(message); await new Promise(done => setTimeout(done, 20)); }
}
async function overviewReady(page, fixture) {
  await page.locator('[data-module-id="overview"] .overview-job-context p').filter({ hasText: `${fixture.catalog.property_keys.length} parsed sections` }).waitFor();
  await page.getByRole("button", { name: `Inspector ${fixture.catalog.property_keys.length}/${fixture.catalog.property_keys.length}`, exact: true }).waitFor();
  await page.locator(".opening-progress").waitFor({ state: "hidden" });
}
async function tableReady(page, fixture, index) {
  const workspace = page.locator(".tables-workspace").first(); await workspace.waitFor();
  const nav = workspace.getByRole("navigation", { name: "Available parsed tables", exact: true });
  await until(async () => /\bactive\b/.test(await nav.getByRole("button").nth(index).getAttribute("class") || ""), "Expected table was not selected");
  const target = workspace.locator(".table-preview").first(); await target.waitFor();
  await until(async () => {
    const state = await target.getAttribute("data-state");
    return (!state || state === "ready") && await target.locator("tbody tr").count() === fixture.expected.get(index).rows.length;
  }, "Visible table page did not become ready");
}
async function verifyCells(page, fixture, index) {
  const expected = fixture.expected.get(index), columns = expected.table.columns;
  const actual = await page.locator(".tables-workspace .table-preview").first().locator("tbody tr").evaluateAll(rows => rows.map(row => ({
    source: row.getAttribute("data-source-row"), cells: [...row.querySelectorAll("td")].map(cell => cell.getAttribute("title"))
  })));
  const wanted = expected.rows.map(row => columns.map(column => {
    const value = row[column]; return value == null ? "Not reported" : typeof value === "object" ? JSON.stringify(value) : String(value);
  }));
  assert.ok(JSON.stringify(actual.map(row => row.cells)) === JSON.stringify(wanted), "Displayed real table values/precision/order differ from the captured complete source");
  const paged = await page.locator(".tables-workspace").first().getAttribute("data-source-mode") === "paged";
  if (paged) assert.deepEqual(actual.map(row => Number(row.source)), expected.source_rows, "Paged source-row indices changed");
  return { mode: paged ? "paged" : "complete", rows_verified: expected.rows.length, columns_verified: columns.length,
    numeric_cells_verified: expected.rows.reduce((count, row) => count + columns.filter(column => typeof row[column] === "number").length, 0) };
}
async function phase(page, cdp, fixture, name, action, ready, transport) {
  transport.phase = name;
  const before = await metrics(cdp);
  await page.evaluate(() => { window.__tablesBenchmark.armed = true; window.__tablesBenchmark.start = null; });
  await action(); await ready();
  const timing = await page.evaluate(async () => {
    await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
    const state = window.__tablesBenchmark, end = performance.now(), start = state.start;
    if (start === null) throw new Error("No browser click timestamp");
    state.collect(state.observer?.takeRecords() || []);
    const tasks = state.longTasks.filter(task => task.start_ms < end && task.start_ms + task.duration_ms > start);
    return { browser_click_ms: start, browser_ready_ms: end, elapsed_ms: end - start, long_tasks: tasks,
      long_task_total_ms: tasks.reduce((sum, task) => sum + task.duration_ms, 0), long_task_max_ms: Math.max(0, ...tasks.map(task => task.duration_ms)) };
  });
  const after = await metrics(cdp); transport.phase = null;
  return { name, ...timing, cdp: { before, after, delta: Object.fromEntries(Object.keys(after).map(key => [key, after[key] - before[key]])) } };
}
async function runTrial(browser, url, fixture, trial) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const result = { case: fixture.name, trial, status: "running", requests: [], errors: [], console_errors: [], page_errors: [], request_failures: [], phases: [] };
  const transport = { phase: null }; let cdp;
  try {
    await context.addInitScript(instrumentPage);
    const page = await context.newPage(); page.setDefaultTimeout(60000);
    page.on("pageerror", error => result.page_errors.push(String(error)));
    page.on("console", message => { if (message.type() === "error") result.console_errors.push(message.text()); });
    page.on("requestfailed", request => result.request_failures.push({ url: request.url(), error: request.failure()?.errorText }));
    await context.route("**/api/**", async route => {
      const request = route.request(), url = new URL(request.url());
      const record = { path: url.pathname, view: null, header_view: request.headers()["x-workbench-view"] || null,
        query: url.search, table: url.searchParams.get("table"), revision: url.searchParams.get("revision"),
        keys: url.searchParams.getAll("keys"), phase: transport.phase, fulfilled: false };
      result.requests.push(record);
      try {
        const { response, view } = responseFor(fixture, request);
        Object.assign(record, { view, status: 200, body_bytes: response.bytes });
        await route.fulfill({ status: 200, contentType: "application/json", body: response.body }); record.fulfilled = true;
      } catch (error) {
        result.errors.push(String(error)); const body = JSON.stringify({ detail: String(error) });
        Object.assign(record, { status: 501, body_bytes: Buffer.byteLength(body) });
        await route.fulfill({ status: 501, contentType: "application/json", body });
      }
    });
    cdp = await context.newCDPSession(page); await cdp.send("Performance.enable");
    await page.goto(url); await page.getByRole("button", { name: "Load samples", exact: true }).waitFor();
    result.phases.push(await phase(page, cdp, fixture, "load-overview", () => page.getByRole("button", { name: "Load samples", exact: true }).click(), () => overviewReady(page, fixture), transport));
    result.phases.push(await phase(page, cdp, fixture, "open-tables-first", () => page.getByRole("navigation", { name: "Workbench views", exact: true }).getByRole("button", { name: "Tables", exact: true }).click(), () => tableReady(page, fixture, 0), transport));
    Object.assign(result.phases.at(-1), { table_index: 0, table_id: fixture.catalog.tables[0].id, ...await verifyCells(page, fixture, 0) });
    if (fixture.indices.length > 1) {
      const index = fixture.indices[1];
      result.phases.push(await phase(page, cdp, fixture, "select-largest-table", () => page.getByRole("navigation", { name: "Available parsed tables", exact: true }).getByRole("button").nth(index).click(), () => tableReady(page, fixture, index), transport));
      Object.assign(result.phases.at(-1), { table_index: index, table_id: fixture.catalog.tables[index].id, ...await verifyCells(page, fixture, index) });
    }
    for (const key of ["errors", "console_errors", "page_errors", "request_failures"]) assert.deepEqual(result[key], [], `${key} during real table benchmark`);
    result.status = "passed";
  } catch (error) { result.status = "failed"; result.error = String(error.stack || error); }
  finally {
    for (const item of result.phases) {
      const requests = result.requests.filter(request => request.phase === item.name);
      item.request_count = requests.length; item.response_body_bytes = requests.reduce((sum, request) => sum + (request.body_bytes || 0), 0);
      item.property_response_bytes = requests.filter(request => request.path.endsWith("/properties")).reduce((sum, request) => sum + (request.body_bytes || 0), 0);
    }
    result.total_response_body_bytes = result.requests.reduce((sum, request) => sum + (request.body_bytes || 0), 0);
    if (cdp) await cdp.detach().catch(() => {}); await context.close();
  }
  return result;
}
function summarize(trials) {
  const groups = new Map();
  for (const trial of trials.filter(item => item.status === "passed")) for (const phase of trial.phases) {
    const key = `${trial.case}/${phase.name}`; if (!groups.has(key)) groups.set(key, []); groups.get(key).push(phase);
  }
  return [...groups].map(([phase, values]) => {
    const times = values.map(item => item.elapsed_ms).sort((a, b) => a - b), mid = Math.floor(times.length / 2);
    return { phase, samples_ms: values.map(item => item.elapsed_ms), median_ms: times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2,
      min_ms: times[0], max_ms: times.at(-1), response_body_bytes: values.map(item => item.response_body_bytes) };
  });
}
async function main() {
  const options = args(), webRoot = path.join(options.root, "orca_workbench/web");
  assert.ok(fs.existsSync(path.join(webRoot, "src/App.tsx")), "Invalid source root");
  const fixtures = options.cases.map(name => prepare(name, options["fixtures-dir"], options.largest));
  fs.mkdirSync(path.dirname(options.out), { recursive: true });
  const { createServer } = await import("vite"), { default: react } = await import("@vitejs/plugin-react");
  const dependencies = path.resolve(__dirname, "../node_modules");
  const cacheDir = path.join(fs.mkdtempSync(path.join(path.dirname(options.out), "workbench-tables-vite-")), "node_modules", ".vite");
  const server = await createServer({ configFile: false, root: webRoot, cacheDir, logLevel: "error", plugins: [react()],
    resolve: { alias: [{ find: "react-dom/server", replacement: require.resolve("react-dom/server.browser") },
      ...["react-dom", "react", "lucide-react", "three"].map(find => ({ find, replacement: path.join(dependencies, find) }))] },
    server: { host: "127.0.0.1", port: 0, open: false, fs: { allow: [webRoot, dependencies] } } });
  const report = { schema_version: 1, measurement_status: "preliminary", label: options.label || "unlabeled", source_root: options.root,
    fixtures_dir: options["fixtures-dir"], trials_per_case: options.trials, browser_channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge",
    host: { platform: process.platform, arch: process.arch, node: process.version, logical_cpus: os.cpus().length }, viewport: { width: 1280, height: 900 },
    scenario: "Captured catalog/full scopes and exact real table pages; Overview -> first Tables page -> largest table first page",
    timing: "Browser capture-phase click through ready DOM and two animation frames; complete cell verification follows outside measured intervals",
    limits: ["Development Vite build; no warmup/sample exclusions; first server transforms can affect bootstrap",
      "One fresh context per case/trial; shared disposable browser/server, no existing live backend",
      "Bodies pre-stringified outside clicks; no server JSON encoding, query-index work, ORCA parsing, real network latency or compression",
      "Byte counts are complete uncompressed UTF-8 response bodies, not wire transfer sizes; phases group requests by initiation",
      "CDP duration metrics are seconds; JS heap metrics are bytes; CPU/long tasks include browser automation readiness overhead",
      "All visible row/column values and order are checked against complete retained source; paged mode also checks original source indices",
      "No scientific figure/table approval; timings require independent coordinator verification"],
    fixtures: fixtures.map(item => ({ case: item.name, job_name: item.job.name, catalog_body_bytes: item.catalogResponse.bytes,
      complete_body_bytes: item.full.bytes, complete_scope_body_bytes: item.scope.bytes,
      selected_tables: item.indices.map(index => ({ index, id: item.catalog.tables[index].id, total_rows: item.catalog.tables[index].row_count,
        columns: item.catalog.tables[index].columns.length, page_body_bytes: item.pages.get(tableQueryKey(item.catalog.tables[index].id, 0, 50, "", null, false)).bytes })) })),
    trials: [], summaries: [] };
  let browser;
  try {
    await server.listen(); browser = await chromium.launch({ channel: report.browser_channel, headless: true }); report.browser_version = browser.version();
    const url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    trialLoop: for (let trial = 1; trial <= options.trials; trial++) for (const item of fixtures) {
      const result = await runTrial(browser, url, item, trial); report.trials.push(result); report.summaries = summarize(report.trials);
      fs.writeFileSync(options.out, JSON.stringify(report, null, 2)); console.log(`${item.name} trial${trial}: ${result.status}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
      if (result.status !== "passed") break trialLoop;
    }
  } finally {
    if (browser) await browser.close(); await server.close();
    report.status = report.trials.length === options.trials * fixtures.length && report.trials.every(item => item.status === "passed") ? "passed" : "failed";
    report.summaries = summarize(report.trials); fs.writeFileSync(options.out, JSON.stringify(report, null, 2));
  }
  if (report.status !== "passed") process.exitCode = 1;
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
