// Real-payload frontend profiling; no parser/backend calls or production edits.
// node tests/workbench-real-loading-benchmark.cjs --root REPO --fixtures-dir DIR
//   --out EXTERNAL_JSON --trials 5 [--cases casscf,tddft,frequencies]
//   [--profile-dir EXTERNAL_DIR] [--casscf-spectra true]
// The optional flag appends an independent CASE-spectra context for each CASSCF
// fixture; MR loads first so its Spectra phase can measure reuse of that source.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const DEFAULT_CASES = ["casscf", "tddft", "frequencies"];
const METRICS = ["TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration",
  "JSHeapUsedSize", "JSHeapTotalSize", "Nodes", "Documents", "LayoutCount", "RecalcStyleCount"];

function parseArgs() {
  const args = {};
  const allowed = ["root", "fixtures-dir", "out", "trials", "cases", "profile-dir", "casscf-spectra"];
  for (let i = 2; i < process.argv.length; i += 2) {
    const flag = process.argv[i];
    assert.ok(flag.startsWith("--") && allowed.includes(flag.slice(2)), `Unknown flag ${flag}`);
    assert.ok(process.argv[i + 1] && !process.argv[i + 1].startsWith("--"), `Missing value for ${flag}`);
    assert.ok(!(flag.slice(2) in args), `Repeated flag ${flag}`);
    args[flag.slice(2)] = process.argv[i + 1];
  }
  for (const flag of ["root", "fixtures-dir", "out", "trials"]) assert.ok(args[flag], `Pass --${flag}`);
  args.trials = Number(args.trials);
  assert.ok(Number.isInteger(args.trials) && args.trials > 0, "--trials must be a positive integer");
  args.root = path.resolve(args.root);
  args.out = path.resolve(args.out);
  args["fixtures-dir"] = path.resolve(args["fixtures-dir"]);
  args["profile-dir"] = args["profile-dir"] ? path.resolve(args["profile-dir"]) : null;
  assert.ok([undefined, "true", "false"].includes(args["casscf-spectra"]), "--casscf-spectra must be true or false");
  args["casscf-spectra"] = args["casscf-spectra"] === "true";
  args.cases = args.cases ? args.cases.split(",").map(value => value.trim()) : DEFAULT_CASES;
  assert.ok(args.cases.length && new Set(args.cases).size === args.cases.length, "Use unique, nonempty cases");
  for (const name of args.cases) assert.match(name, /^[a-zA-Z0-9_-]+$/, "Unsafe fixture name");
  for (const output of [args.out, args["profile-dir"]].filter(Boolean)) {
    const relative = path.relative(args.root, output);
    assert.ok(relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative),
      "Reports and profiles must be outside the source repository");
  }
  return args;
}

function fixture(name, directory, casscfSpectra = false) {
  const file = path.join(directory, `${name}.json`);
  const data = JSON.parse(fs.readFileSync(file, "utf8"));
  for (const key of ["job", "properties", "provenance", "snapshots"]) assert.ok(data[key], `${file}: missing ${key}`);
  assert.ok(data.job.id && data.job.batch_id && data.job.status === "parsed", `${file}: expected a parsed job`);
  assert.ok(data.properties.property_keys.length > 0, `${file}: empty properties`);
  const job = data.job;
  // Keep all real response fields. Serialization and byte counting precede timing.
  const objects = {
    "/api/health": { ok: true, name: "Real-payload benchmark", version: "fixture" },
    "/api/plugin-options": { options: [] },
    "/api/sample-files": { files: [{ path: job.path, name: job.name, parent: path.dirname(job.path) }] },
    "/api/batches": { id: job.batch_id, status: "finished", comparison_path: null, warning: "", jobs: [job] },
    [`/api/batches/${job.batch_id}`]: { id: job.batch_id, status: "finished", comparison_path: null, warning: "", jobs: [job] },
    [`/api/jobs/${job.id}/properties`]: data.properties,
    [`/api/jobs/${job.id}/provenance`]: data.provenance,
    [`/api/jobs/${job.id}/snapshots`]: data.snapshots
  };
  const responses = Object.fromEntries(Object.entries(objects).map(([url, object]) => {
    const body = JSON.stringify(object);
    return [url, { body, bytes: Buffer.byteLength(body) }];
  }));
  const instruments = [];
  if (data.properties.properties.casscf) instruments.push("multireference");
  if (data.properties.properties.tddft || data.properties.properties.vibrations) instruments.push("spectra");
  if (data.properties.properties.vibrations) instruments.push("vibrations");
  if (casscfSpectra) {
    assert.ok(data.properties.properties.casscf, `${file}: separate CASSCF Spectra scenario requires CASSCF data`);
    assert.ok(data.scope_keys?.spectra?.length, `${file}: no declared CASSCF spectral dependencies`);
    instruments.splice(0, instruments.length, "multireference", "spectra");
  }
  assert.equal(data.catalog?.schema, "orca-workbench/property-catalog.v1", `${file}: catalog fixture required`);
  assert.equal(data.catalog.revision, job.result_revision, `${file}: incoherent fixture revision`);
  assert.deepEqual(data.catalog.property_keys, data.properties.property_keys, `${file}: catalog inventory differs`);
  assert.deepEqual(data.scope_keys?.overview, [], `${file}: overview must remain catalog-only`);
  const catalogBody = JSON.stringify(data.catalog);
  const catalog = { body: catalogBody, bytes: Buffer.byteLength(catalogBody) };
  const scopes = {};
  const fieldResponses = {};
  const prepareScope = keys => {
    if (!keys.length) return;
    const canonical = data.catalog.property_keys.filter(key => keys.includes(key));
    assert.equal(canonical.length, keys.length, `${file}: unavailable/duplicate section requirement`);
    const signature = JSON.stringify([...canonical].sort());
    if (scopes[signature]) return;
    const properties = Object.fromEntries(canonical.map(key => [key, data.properties.properties[key]]));
    const body = JSON.stringify({ ...data.properties, schema: "orca-workbench/property-scope.v1",
      revision: data.catalog.revision, property_keys: canonical, properties });
    scopes[signature] = { body, bytes: Buffer.byteLength(body), keys: canonical };
  };
  const loaded = new Set();
  // Prepare only the missing-key combinations encountered in the fixed sequence.
  // Never serialize a scientific section inside a measured request handler.
  for (const moduleId of ["overview", ...instruments]) {
    const required = data.scope_keys[moduleId];
    assert.ok(Array.isArray(required), `${file}: missing declared ${moduleId} requirements`);
    const missing = required.filter(key => !loaded.has(key));
    missing.forEach(key => assert.ok(data.catalog.property_keys.includes(key), `${file}: unavailable scoped key ${key}`));
    if (missing.length) {
      prepareScope(missing);
      missing.forEach(key => loaded.add(key));
    }
  }
  // Model the projected client separately. Legacy scope_keys above are retained
  // unchanged, so a detached historical client and the current client receive
  // identical canonical values from the same fixture without timed encoding.
  if (data.catalog.property_fields?.schema === "orca-workbench/property-fields.v1") {
    assert.ok(data.field_scope_keys && data.scope_fields, `${file}: field-capable fixtures need both new requirement maps`);
    const wholeLoaded = new Set(), resident = new Map();
    const prepareFields = (key, requested) => {
      if (wholeLoaded.has(key)) return;
      const section = data.catalog.sections.find(section => section.key === key && section.kind === "object");
      assert.ok(section, `${file}: projected property is not an object: ${key}`);
      assert.ok(requested.every(name => section.fields.includes(name)), `${file}: unknown literal field in ${key}`);
      if (!resident.has(key)) resident.set(key, new Set());
      const present = resident.get(key);
      const missing = section.fields.filter(name => requested.includes(name) && !present.has(name));
      if (missing.length) {
        const fields = Object.fromEntries(missing.map(name => {
          assert.ok(Object.prototype.hasOwnProperty.call(data.properties.properties[key], name), `${file}: missing original field ${key}/${name}`);
          return [name, data.properties.properties[key][name]];
        }));
        const body = JSON.stringify({ schema: "orca-workbench/property-fields.v1", revision: data.catalog.revision,
          property_key: key, field_names: missing, fields });
        fieldResponses[JSON.stringify([key, missing])] = { body, bytes: Buffer.byteLength(body), property_key: key, fields: missing };
        missing.forEach(name => present.add(name));
      }
      if (section.fields.every(name => present.has(name))) wholeLoaded.add(key);
    };
    for (const moduleId of ["overview", ...instruments]) {
      const complete = data.field_scope_keys[moduleId];
      assert.ok(Array.isArray(complete), `${file}: missing new complete-section requirements for ${moduleId}`);
      const whole = [];
      for (const key of complete) {
        assert.ok(data.catalog.property_keys.includes(key), `${file}: unknown complete property ${key}`);
        if (wholeLoaded.has(key)) continue;
        if (resident.has(key)) prepareFields(key, data.catalog.sections.find(section => section.key === key).fields);
        else { whole.push(key); wholeLoaded.add(key); }
      }
      prepareScope(whole);
      for (const [key, fields] of Object.entries(data.scope_fields[moduleId] || {})) {
        assert.ok(Array.isArray(fields), `${file}: field declaration must be an array`);
        if (!complete.includes(key)) prepareFields(key, fields);
      }
    }
  }
  return { name: casscfSpectra ? `${name}-spectra` : name, fixtureName: name,
    scenarioVariant: casscfSpectra ? "casscf-spectra-after-multireference" : "historical",
    hasCasscf: Boolean(data.properties.properties.casscf),
    file, job, sectionCount: data.properties.property_keys.length, responses, instruments,
    catalog, scopes, fieldResponses, revision: data.catalog.revision, scopeKeys: data.scope_keys,
    fieldScopeKeys: data.field_scope_keys || null, scopeFields: data.scope_fields || null };
}

function chooseResponse(selected, request) {
  const url = new URL(request.url());
  const pathname = url.pathname;
  const header = request.headers()["x-workbench-view"];
  const queryView = url.searchParams.get("view");
  const keys = url.searchParams.getAll("keys");
  const revision = url.searchParams.get("revision");
  const view = queryView || header || (keys.length ? "scope" : "full");
  if (pathname.endsWith("/property-fields")) {
    assert.equal(pathname, `/api/jobs/${selected.job.id}/property-fields`, "Unexpected field job identity");
    assert.equal(request.method(), "POST", "Property fields require POST");
    assert.equal(url.search, "", "Unexpected field endpoint query");
    const payload = request.postDataJSON();
    assert.deepEqual(Object.keys(payload).sort(), ["fields", "property_key", "revision"], "Unexpected field body shape");
    assert.equal(payload.revision, selected.revision, "Field request needs exact catalog revision");
    assert.ok(Array.isArray(payload.fields) && payload.fields.length && new Set(payload.fields).size === payload.fields.length, "Invalid field names");
    const response = selected.fieldResponses[JSON.stringify([payload.property_key, payload.fields])];
    assert.ok(response, `Unprepared property fields: ${payload.property_key}/${payload.fields.join(",")}`);
    return { response, view: "fields", keys: [], revision: payload.revision, property_key: payload.property_key, fields: payload.fields };
  }
  if (header && queryView && header !== queryView) throw new Error("Conflicting header/query views");
  if (pathname.endsWith("/properties")) {
    assert.equal(pathname, `/api/jobs/${selected.job.id}/properties`, "Unexpected property job identity");
    assert.equal(request.method(), "GET", "Properties require GET");
    for (const key of url.searchParams.keys()) assert.ok(["view", "revision", "keys"].includes(key), `Unexpected property parameter ${key}`);
    if (view === "catalog") {
      assert.equal(keys.length, 0, "Catalog request included section keys");
      if (revision !== null) assert.equal(revision, String(selected.revision), "Catalog revision mismatch");
      return { response: selected.catalog, view, keys, revision };
    }
    if (view === "scope") {
      assert.equal(revision, String(selected.revision), "Scoped request needs the exact catalog revision");
      assert.ok(keys.length, "Empty scope was not prepared for this navigation sequence");
      assert.equal(new Set(keys).size, keys.length, "Duplicate scope keys");
      const response = selected.scopes[JSON.stringify([...keys].sort())];
      assert.ok(response, `Unprepared scoped request: ${keys.join(",")}`);
      return { response, view, keys, revision };
    }
    assert.equal(view, "full", `Unsupported benchmark property view ${view}`);
    assert.equal(keys.length, 0, "Full response requested with scoped keys");
    assert.equal(revision, null, "Unexpected versioned full request");
  } else if (pathname.endsWith("/provenance") || pathname.endsWith("/snapshots")) {
    if (revision !== null) assert.equal(revision, String(selected.revision), "Supporting revision mismatch");
    assert.deepEqual([...url.searchParams.keys()].filter(key => key !== "revision"), [], "Unexpected supporting parameters");
  }
  const response = selected.responses[pathname];
  assert.ok(response, `Unmocked benchmark endpoint ${pathname}`);
  return { response, view: pathname.endsWith("/properties") ? view : null, keys, revision };
}

async function metrics(cdp) {
  const result = await cdp.send("Performance.getMetrics");
  return Object.fromEntries(result.metrics.filter(item => METRICS.includes(item.name)).map(item => [item.name, item.value]));
}

function summarizeProfile(profile) {
  const nodes = new Map(profile.nodes.map(node => [node.id, node]));
  const self = new Map();
  // timeDeltas are microseconds. Unattributed intervals are deliberately omitted.
  for (let i = 0; i < (profile.samples || []).length; i++) {
    const id = profile.samples[i];
    self.set(id, (self.get(id) || 0) + (profile.timeDeltas?.[i] || 0));
  }
  return [...self].sort((a, b) => b[1] - a[1]).slice(0, 15).map(([id, us]) => {
    const frame = nodes.get(id)?.callFrame || {};
    return { function: frame.functionName || "(anonymous)", url: frame.url || "", line_1based: (frame.lineNumber ?? -1) + 1,
      column_1based: (frame.columnNumber ?? -1) + 1, self_ms: us / 1000 };
  });
}

async function ready(page, selected, moduleId) {
  const module = page.locator(`[data-module-id="${moduleId}"]`);
  await module.waitFor({ state: "visible" });
  if (moduleId === "overview") {
    await page.locator(`.stage-header[data-job-name=${JSON.stringify(selected.job.name)}]`).waitFor();
    await module.locator(".overview-job-context p").filter({ hasText: `${selected.sectionCount} parsed sections` }).waitFor();
    await page.getByRole("button", { name: `Inspector ${selected.sectionCount}/${selected.sectionCount}`, exact: true }).waitFor();
    await page.locator(".opening-progress").waitFor({ state: "hidden" });
  } else if (moduleId === "multireference") {
    await module.locator(".casscf-states-workspace").waitFor();
    await module.getByRole("combobox", { name: "CASSCF method stage", exact: true }).waitFor();
    await module.locator(".casscf-states-workspace table tbody tr").first().waitFor();
  } else if (moduleId === "spectra") {
    await module.locator('.spectra-master-workbench:not(.empty)').waitFor();
    await module.getByRole("combobox", { name: "Active spectral dataset", exact: true }).waitFor();
    await module.locator('[aria-label="Spectra plot instrument"] svg').waitFor();
  } else if (moduleId === "vibrations") {
    await module.locator('[data-inspector="vibrational-mode-inspector"]').waitFor();
    await module.locator(".vibration-spectrum-svg").waitFor();
  }
}

async function phase(page, cdp, selected, name, button, moduleId, profileDir, trial, transport) {
  transport.phase = name;
  const before = await metrics(cdp);
  await page.evaluate(() => {
    window.__realBenchmark.clickStart = null;
    window.__realBenchmark.armed = true;
  });
  if (profileDir) await cdp.send("Profiler.start");
  let result;
  try {
    await button.click();
    await ready(page, selected, moduleId);
    result = await page.evaluate(async () => {
      // Two animation frames permit a rendering opportunity after the ready DOM.
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const benchmark = window.__realBenchmark;
      const end = performance.now();
      benchmark.collect(benchmark.observer?.takeRecords() || []);
      const start = benchmark.clickStart;
      if (start === null) throw new Error("Click timestamp was not captured");
      const tasks = benchmark.longTasks.filter(task => task.start_ms < end && task.start_ms + task.duration_ms > start);
      return { browser_click_start_ms: start, browser_ready_ms: end, elapsed_ms: end - start,
        long_tasks: tasks, long_task_count: tasks.length,
        long_task_total_ms: tasks.reduce((sum, task) => sum + task.duration_ms, 0),
        long_task_max_ms: Math.max(0, ...tasks.map(task => task.duration_ms)) };
    });
  } finally {
    if (profileDir) {
      const { profile } = await cdp.send("Profiler.stop");
      const file = path.join(profileDir, `${selected.name}-trial-${trial}-${name}.cpuprofile`);
      fs.writeFileSync(file, JSON.stringify(profile));
      if (result) result.cpu_profile = { file, top_self_time: summarizeProfile(profile) };
    }
  }
  const after = await metrics(cdp);
  transport.phase = null;
  result.cdp = { before, after, delta: Object.fromEntries(METRICS.filter(key => key in after && key in before)
    .map(key => [key, after[key] - before[key]])) };
  return { name, module: moduleId, ...result };
}

async function runTrial(browser, url, selected, trial, profileDir) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const result = { case: selected.name, trial, status: "running", page_errors: [], console_errors: [],
    request_failures: [], unexpected_api_requests: [], api_responses: [], phases: [] };
  const transport = { phase: null };
  let cdp;
  try {
    await context.addInitScript(() => {
      const benchmark = { armed: false, clickStart: null, longTasks: [], supported: PerformanceObserver.supportedEntryTypes.includes("longtask") };
      benchmark.collect = entries => {
        for (const entry of entries) benchmark.longTasks.push({ start_ms: entry.startTime, duration_ms: entry.duration,
          name: entry.name, attribution: (entry.attribution || []).map(item => ({ name: item.name, containerType: item.containerType })) });
      };
      if (benchmark.supported) {
        benchmark.observer = new PerformanceObserver(list => benchmark.collect(list.getEntries()));
        benchmark.observer.observe({ type: "longtask", buffered: true });
      }
      document.addEventListener("click", () => {
        if (benchmark.armed) { benchmark.clickStart = performance.now(); benchmark.armed = false; }
      }, true);
      window.__realBenchmark = benchmark;
    });
    const page = await context.newPage();
    page.setDefaultTimeout(60000);
    page.on("pageerror", error => result.page_errors.push(String(error)));
    page.on("console", message => { if (message.type() === "error") result.console_errors.push(message.text()); });
    page.on("requestfailed", request => result.request_failures.push({ url: request.url(), error: request.failure()?.errorText }));
    await context.route("**/api/**", async route => {
      const request = route.request();
      const url = new URL(request.url());
      const entry = { path: url.pathname, query: url.search, method: request.method(),
        header_view: request.headers()["x-workbench-view"] || null, query_view: url.searchParams.get("view"),
        keys: url.searchParams.getAll("keys"), revision: url.searchParams.get("revision"), phase: transport.phase,
        property_key: null, requested_fields: [], request_body_bytes: Buffer.byteLength(request.postData() || "") };
      result.api_responses.push(entry);
      try {
        const { response, view, revision, property_key, fields } = chooseResponse(selected, request);
        Object.assign(entry, { status: 200, view, revision: revision ?? entry.revision,
          property_key: property_key || null, requested_fields: fields || [], uncompressed_body_bytes: response.bytes });
        await route.fulfill({ status: 200, contentType: "application/json", body: response.body });
      } catch (error) {
        result.unexpected_api_requests.push({ ...entry, error: String(error) });
        const body = JSON.stringify({ detail: String(error) });
        Object.assign(entry, { status: 501, uncompressed_body_bytes: Buffer.byteLength(body) });
        await route.fulfill({ status: 501, contentType: "application/json", body });
      }
    });
    cdp = await context.newCDPSession(page);
    await cdp.send("Performance.enable");
    if (profileDir) { await cdp.send("Profiler.enable"); await cdp.send("Profiler.setSamplingInterval", { interval: 1000 }); }
    let rejectBootstrap;
    const bootstrapError = new Promise((resolve, reject) => { rejectBootstrap = reject; });
    const failBootstrap = error => rejectBootstrap(new Error(`Bootstrap page error: ${error}`));
    page.on("pageerror", failBootstrap);
    try {
      await Promise.race([
        (async () => {
          await page.goto(url);
          await page.getByRole("button", { name: "Load samples", exact: true }).waitFor();
        })(),
        bootstrapError
      ]);
    } finally { page.off("pageerror", failBootstrap); }
    result.long_tasks_supported = await page.evaluate(() => window.__realBenchmark.supported);
    result.phases.push(await phase(page, cdp, selected, "load-overview",
      page.getByRole("button", { name: "Load samples", exact: true }), "overview", profileDir, trial, transport));
    for (const instrument of selected.instruments) {
      const labels = { multireference: "CASSCF / NEVPT2", spectra: "Spectra", vibrations: "Vibrations" };
      const nav = page.getByRole("navigation", { name: "Workbench views", exact: true });
      result.phases.push(await phase(page, cdp, selected, `open-${instrument}`,
        nav.getByRole("button", { name: labels[instrument], exact: true }), instrument, profileDir, trial, transport));
      result.phases.push(await phase(page, cdp, selected, `return-overview-from-${instrument}`,
        nav.getByRole("button", { name: "Overview", exact: true }), "overview", profileDir, trial, transport));
    }
    result.total_api_response_bytes = result.api_responses.reduce((sum, item) => sum + item.uncompressed_body_bytes, 0);
    assert.deepEqual(result.page_errors, [], "Browser page error");
    assert.deepEqual(result.console_errors, [], "Browser console error");
    assert.deepEqual(result.unexpected_api_requests, [], "Unmocked API request");
    assert.deepEqual(result.request_failures, [], "Browser request failure");
    result.status = "passed";
  } catch (error) {
    result.status = "failed";
    result.error = String(error.stack || error);
  } finally {
    for (const phase of result.phases) {
      phase.api_request_count = result.api_responses.filter(request => request.phase === phase.name).length;
      phase.api_response_bytes = result.api_responses.filter(request => request.phase === phase.name)
        .reduce((sum, request) => sum + (request.uncompressed_body_bytes || 0), 0);
      phase.field_response_bytes = result.api_responses.filter(request => request.phase === phase.name && request.view === "fields")
        .reduce((sum, request) => sum + (request.uncompressed_body_bytes || 0), 0);
    }
    result.total_api_response_bytes = result.api_responses.reduce((sum, request) => sum + (request.uncompressed_body_bytes || 0), 0);
    if (cdp) await cdp.detach().catch(() => {});
    await context.close();
  }
  return result;
}

function summaries(trials) {
  const groups = new Map();
  for (const trial of trials.filter(item => item.status === "passed")) {
    for (const phase of trial.phases) {
      const key = `${trial.case}/${phase.name}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(phase.elapsed_ms);
    }
  }
  return [...groups].map(([phase, samples_ms]) => {
    const sorted = [...samples_ms].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return { phase, samples_ms, median_ms: sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2,
      maximum_ms: sorted.at(-1), minimum_ms: sorted[0] };
  });
}

async function main() {
  const args = parseArgs();
  const webRoot = path.join(args.root, "orca_workbench", "web");
  assert.ok(fs.existsSync(path.join(webRoot, "src", "App.tsx")), "--root must point to the repository");
  const selected = args.cases.map(name => fixture(name, args["fixtures-dir"]));
  if (args["casscf-spectra"]) {
    const casscfCases = selected.filter(item => item.hasCasscf);
    assert.ok(casscfCases.length, "--casscf-spectra requires a selected CASSCF fixture");
    selected.push(...casscfCases.map(item => fixture(item.fixtureName, args["fixtures-dir"], true)));
  }
  fs.mkdirSync(path.dirname(args.out), { recursive: true });
  if (args["profile-dir"]) fs.mkdirSync(args["profile-dir"], { recursive: true });
  const { createServer } = await import("vite");
  const { default: react } = await import("@vitejs/plugin-react");
  const dependencies = path.resolve(__dirname, "../node_modules");
  // Resolve dependencies from this harness, including when the source root is a
  // clean checkpoint without node_modules. No dependency junction is created.
  const cacheDir = fs.mkdtempSync(path.join(path.dirname(args.out), ".workbench-vite-"));
  const server = await createServer({ configFile: false, root: webRoot, cacheDir, logLevel: "error",
    plugins: [react({ exclude: [/node_modules/, /[\\/]\.workbench-vite-[^\\/]+[\\/]/] })],
    resolve: { alias: [
      // Directory aliases bypass package export conditions for subpaths: keep
      // the browser server renderer used by MoleculeViewerScene explicit.
      { find: "react-dom/server", replacement: require.resolve("react-dom/server.browser") },
      ...["react-dom", "react", "lucide-react", "three"].map(find => ({ find, replacement: path.join(dependencies, find) }))
    ] },
    server: { host: "127.0.0.1", port: 0, open: false, fs: { allow: [webRoot, dependencies] } } });
  const report = {
    schema_version: 1, created_at: new Date().toISOString(), measurement_status: "preliminary",
    source_root: args.root, fixtures_dir: args["fixtures-dir"], output: args.out, trials_per_case: args.trials,
    optional_casscf_spectra: args["casscf-spectra"],
    harness: __filename, browser_channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge",
    viewport: { width: 1280, height: 900 }, cpu_profiling: Boolean(args["profile-dir"]), cpu_sampling_interval_us: 1000,
    host: { platform: process.platform, arch: process.arch, logical_cpus: os.cpus().length, node: process.version },
    scenario: "Real legacy complete payload or negotiated catalog/complete-section/object-field payloads, all pre-stringified; one parsed job per isolated context",
    timing: "Browser capture-phase click to source-derived ready DOM plus two animation frames; bootstrap/navigation excluded",
    limits: ["Vite development build; shared Vite server/process and browser, fresh browser context per trial",
      "First trial can include Vite transforms; no warmup or sample exclusion is performed",
      "API route mocks exclude parser, backend storage, network latency, compression, and server JSON encoding",
      "Response bytes are exact UTF-8 JSON body sizes, not network transfer sizes",
      "Per-phase bytes group requests initiated during that phase; requests outside phases remain in trial totals",
      "Long-task observer reports tasks >=50 ms, including any task overlapping a phase boundary",
      "CDP time metrics are seconds; heap metrics are bytes; delta heap is not retained allocation",
      "Optional CPU profiles include readiness/protocol overhead and add sampling cost; compare profiled runs separately",
      "Ready DOM plus rendering opportunities does not establish visual correctness or instrument scientific validity",
      "All timing results remain preliminary until coordinator re-verification"],
    dependency_root: dependencies, vite_cache_dir: cacheDir,
    fixtures: selected.map(item => ({ name: item.name, fixture_name: item.fixtureName, scenario_variant: item.scenarioVariant,
      file: item.file, job_name: item.job.name,
      parsed_sections: item.sectionCount, instruments: item.instruments,
      revision: item.revision, scope_keys: item.scopeKeys, catalog_body_bytes: item.catalog.bytes,
      field_scope_keys: item.fieldScopeKeys, scope_fields: item.scopeFields,
      prepared_field_body_bytes: Object.fromEntries(Object.entries(item.fieldResponses).map(([key, value]) => [key, value.bytes])),
      prepared_scope_body_bytes: Object.fromEntries(Object.entries(item.scopes).map(([keys, value]) => [keys, value.bytes])),
      response_body_bytes: Object.fromEntries(Object.entries(item.responses).map(([url, value]) => [url, value.bytes])) })),
    trials: [], summaries: []
  };
  let browser;
  try {
    await server.listen();
    browser = await chromium.launch({ channel: report.browser_channel, headless: true });
    report.browser_version = browser.version();
    const url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    // Round-robin order reduces contiguous case bias; preserve all samples.
    trialLoop: for (let trial = 1; trial <= args.trials; trial++) {
      for (const item of selected) {
        const result = await runTrial(browser, url, item, trial, args["profile-dir"]);
        report.trials.push(result);
        console.log(`${item.name} trial ${trial}: ${result.status}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
        report.summaries = summaries(report.trials);
        fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
        if (result.status !== "passed") break trialLoop;
      }
    }
  } finally {
    if (browser) await browser.close();
    await server.close();
    report.summaries = summaries(report.trials);
    report.status = report.trials.length === args.trials * selected.length && report.trials.every(item => item.status === "passed") ? "passed" : "failed";
    fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
  }
  console.log(`Preliminary ${report.status}: ${args.out}`);
  if (report.status !== "passed") process.exitCode = 1;
}

main().catch(error => { console.error(error); process.exitCode = 1; });
