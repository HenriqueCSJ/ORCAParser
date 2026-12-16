// Real-payload frontend profiling; no parser/backend calls or production edits.
// node tests/workbench-real-loading-benchmark.cjs --root REPO --fixtures-dir DIR
//   --out EXTERNAL_JSON --trials 5 [--cases casscf,tddft,frequencies]
//   [--dist BUILT_DIST] [--profile-dir EXTERNAL_DIR] [--casscf-spectra true]
//   [--casscf-deferred true] [--casscf-correctness baseline|candidate]
//   [--casscf-export-baseline BASELINE_REPORT]
//   [--specialist-checks true]
//   [--startup true] [--warm-specialists true]
// Deferred-panel timings use independent States→Spectra, audit, and NEVPT2 contexts.
// Correctness runs after all timing samples in its own context for each CASSCF fixture.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const DEFAULT_CASES = ["casscf", "tddft", "frequencies"];
const CASSCF_STATES_SPECTRA = "casscf-states-spectra";
const CASSCF_AUDIT = "casscf-open-audit";
const CASSCF_NEVPT2 = "casscf-open-nevpt2";
const METRICS = ["TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration",
  "JSHeapUsedSize", "JSHeapTotalSize", "Nodes", "Documents", "LayoutCount", "RecalcStyleCount"];

function parseArgs() {
  const args = {};
  const allowed = ["root", "fixtures-dir", "out", "trials", "cases", "dist", "profile-dir", "casscf-spectra",
    "casscf-deferred", "casscf-correctness", "casscf-export-baseline", "startup", "warm-specialists", "specialist-checks"];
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
  for (const flag of ["dist", "profile-dir", "casscf-export-baseline"]) {
    args[flag] = args[flag] ? path.resolve(args[flag]) : null;
  }
  for (const flag of ["casscf-spectra", "casscf-deferred", "startup", "warm-specialists", "specialist-checks"]) {
    assert.ok([undefined, "true", "false"].includes(args[flag]), `--${flag} must be true or false`);
    args[flag] = args[flag] === "true";
  }
  if (args["specialist-checks"]) assert.ok(args.dist, "Specialist checks require --dist");
  assert.ok([undefined, "baseline", "candidate"].includes(args["casscf-correctness"]),
    "--casscf-correctness must be baseline or candidate");
  if (args["casscf-export-baseline"]) {
    assert.equal(args["casscf-correctness"], "candidate", "--casscf-export-baseline requires --casscf-correctness candidate");
    assert.notEqual(args["casscf-export-baseline"], args.out, "Use a separate candidate output path");
  }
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

function fixture(name, directory, scenarioVariant = "historical") {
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
  const casscfSpectra = ["casscf-spectra-after-multireference", CASSCF_STATES_SPECTRA].includes(scenarioVariant);
  if (scenarioVariant !== "historical") {
    assert.ok(data.properties.properties.casscf, `${file}: ${scenarioVariant} requires CASSCF data`);
    instruments.splice(0, instruments.length, "multireference");
  }
  if (casscfSpectra) {
    assert.ok(data.scope_keys?.spectra?.length, `${file}: no declared CASSCF spectral dependencies`);
    instruments.push("spectra");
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
  const caseName = scenarioVariant === "historical" ? name : `${name}-${scenarioVariant.replace(/^casscf-/, "")}`;
  const reportName = scenarioVariant === "casscf-spectra-after-multireference" ? `${name}-spectra` : caseName;
  return { name: reportName, fixtureName: name, scenarioVariant,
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

async function recordPhase(page, cdp, selected, name, moduleId, profileDir, trial, transport, waitForReady) {
  const navigation = name === "cold-startup";
  transport.phase = name;
  const before = await metrics(cdp);
  if (!navigation) await page.evaluate(() => {
    window.__realBenchmark.clickStart = null;
    window.__realBenchmark.armed = true;
  });
  if (profileDir) await cdp.send("Profiler.start");
  let result;
  try {
    await waitForReady();
    result = await page.evaluate(async ({ navigation, trackScripts }) => {
      // Two animation frames permit a rendering opportunity after the ready DOM.
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const benchmark = window.__realBenchmark;
      const end = performance.now();
      benchmark.collect(benchmark.observer?.takeRecords() || []);
      const start = navigation ? 0 : benchmark.clickStart;
      if (start === null) throw new Error("Click timestamp was not captured");
      const tasks = benchmark.longTasks.filter(task => task.start_ms < end && task.start_ms + task.duration_ms > start);
      const result = { [navigation ? "browser_navigation_start_ms" : "browser_click_start_ms"]: start,
        browser_ready_ms: end, elapsed_ms: end - start,
        long_tasks: tasks, long_task_count: tasks.length,
        long_task_total_ms: tasks.reduce((sum, task) => sum + task.duration_ms, 0),
        long_task_max_ms: Math.max(0, ...tasks.map(task => task.duration_ms)) };
      if (trackScripts) {
        const scripts = performance.getEntriesByType("resource")
          .filter(entry => entry.startTime >= start && entry.responseEnd <= end
            && (entry.initiatorType === "script" || /\.[cm]?js$/i.test(new URL(entry.name).pathname)))
          .map(entry => ({ url: entry.name, initiator_type: entry.initiatorType,
            start_ms: entry.startTime, response_end_ms: entry.responseEnd, decoded_body_bytes: entry.decodedBodySize,
            encoded_body_bytes: entry.encodedBodySize, transfer_size_bytes: entry.transferSize }));
        result.js_resources = scripts;
        result.js_resource_count = scripts.length;
        result.js_decoded_body_bytes = scripts.reduce((sum, script) => sum + script.decoded_body_bytes, 0);
        result.js_encoded_body_bytes = scripts.reduce((sum, script) => sum + script.encoded_body_bytes, 0);
        result.js_transfer_size_bytes = scripts.reduce((sum, script) => sum + script.transfer_size_bytes, 0);
      }
      return result;
    }, { navigation, trackScripts: transport.trackScripts });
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

async function phase(page, cdp, selected, name, button, moduleId, profileDir, trial, transport, contentReady) {
  return recordPhase(page, cdp, selected, name, moduleId, profileDir, trial, transport, async () => {
    await button.click();
    if (contentReady) await contentReady();
    else await ready(page, selected, moduleId);
  });
}

function casscfPanels(page) {
  const module = page.locator('[data-module-id="multireference"]');
  return {
    module,
    audit: {
      summary: module.locator(".module-audit-summary").filter({ hasText: "CASSCF/NEVPT2 method notes and exports" }),
      content: module.locator(".casscf-gate-panel, .casscf-route-panel, .casscf-protocol-panel"),
      ready: () => module.locator(".casscf-protocol-panel button").waitFor()
    },
    nevpt2: {
      summary: module.locator(".scientific-context > summary").filter({ hasText: "Compare CASSCF and NEVPT2 excitation energies" }),
      content: module.locator(".casscf-nevpt2-panel"),
      ready: () => module.locator(".casscf-nevpt2-svg").waitFor()
    }
  };
}

async function downloadCasscfExports(page, module) {
  const contents = {};
  for (const [label, file, schema] of [
    ["Export CASSCF claim routes", "orca-casscf-claim-route-matrix.json", "orca-workbench/casscf-claim-route-matrix.v1"],
    ["Export CASSCF protocol", "orca-casscf-report-protocol.json", "orca-workbench/casscf-report-protocol.v1"]
  ]) {
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      module.getByRole("button", { name: label, exact: true }).click()
    ]);
    assert.equal(download.suggestedFilename(), file);
    const bytes = fs.readFileSync(await download.path());
    assert.equal(JSON.parse(bytes.toString("utf8")).schema, schema, `Unexpected ${file} schema`);
    contents[file] = bytes;
  }
  return contents;
}

async function checkCasscf(page, nav, selected, mode) {
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await ready(page, selected, "overview");
  await nav.getByRole("button", { name: "CASSCF / NEVPT2", exact: true }).click();
  await ready(page, selected, "multireference");
  const { module, audit, nevpt2 } = casscfPanels(page);
  await audit.summary.waitFor();
  await nevpt2.summary.waitFor();
  const tablesSummary = module.locator(".scientific-context > summary").filter({ hasText: "Additional parsed state tables" });
  const tables = tablesSummary.locator("xpath=..").locator(".canvas-toolbar > select");
  await tablesSummary.waitFor();
  const initialCounts = { audit: await audit.content.count(), nevpt2: await nevpt2.content.count(), tables: await tables.count() };
  assert.deepEqual(initialCounts, mode === "candidate" ? { audit: 0, nevpt2: 0, tables: 0 } : { audit: 3, nevpt2: 1, tables: 1 },
    `Unexpected collapsed ${mode} panel DOM`);

  await tablesSummary.click();
  await tables.waitFor();
  const initialTable = await tables.inputValue();
  await tables.selectOption({ index: 1 });
  const selectedTable = await tables.inputValue();
  assert.notEqual(selectedTable, initialTable);
  await tablesSummary.click();
  await tables.waitFor({ state: "hidden" });
  await tablesSummary.click();
  await tables.waitFor();
  assert.equal(await tables.inputValue(), selectedTable, "Parsed state table selection did not survive close/reopen");
  await tablesSummary.click();
  await tables.waitFor({ state: "hidden" });

  const energy = module.getByRole("combobox", { name: "CASSCF energy reference", exact: true });
  await energy.selectOption("absolute");
  await nevpt2.summary.click();
  await nevpt2.ready();
  const search = nevpt2.content.getByRole("textbox", { name: "Search Complete state comparison data", exact: true });
  await search.fill("NEVPT2");
  await nevpt2.summary.click();
  await search.waitFor({ state: "hidden" });
  await nevpt2.summary.click();
  await nevpt2.ready();
  assert.equal(await search.inputValue(), "NEVPT2", "NEVPT2 comparison filter did not survive close/reopen");
  await nevpt2.summary.click();
  await search.waitFor({ state: "hidden" });

  await audit.summary.click();
  await audit.ready();
  const first = await downloadCasscfExports(page, module);
  await audit.summary.click();
  await module.locator(".casscf-protocol-panel").waitFor({ state: "hidden" });
  await audit.summary.click();
  await audit.ready();
  const reopened = await downloadCasscfExports(page, module);
  assert.equal(await energy.inputValue(), "absolute", "States energy selection did not survive panel interactions");

  const exports = {};
  for (const [file, bytes] of Object.entries(first)) {
    assert.ok(bytes.equals(reopened[file]), `Reopening audit changed ${file} bytes`);
    exports[file] = { bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
  }
  return { mode, initial_collapsed_dom: initialCounts, additional_state_table_retained: true,
    nevpt2_filter_retained: true, states_energy_retained: true,
    audit_reopen_bytes_equal: true, exports };
}

const casscfChunk = /\/assets\/MultiReferenceWorkspace-[^/]+\.js$/;

async function interceptCasscfChunk(context, reject) {
  let release;
  const hold = new Promise(resolve => { release = resolve; });
  const requests = [];
  await context.route(casscfChunk, async route => {
    requests.push(route.request().url());
    if (reject) await route.abort();
    else {
      await hold;
      await route.continue();
    }
  });
  return { requests, release };
}

async function checkSpecialist(page, nav, selected, chunk, reject) {
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await ready(page, selected, "overview");
  assert.equal(chunk.requests.length, 0, "CASSCF renderer downloaded before selection");
  const selectCasscf = () => nav.getByRole("button", { name: "CASSCF / NEVPT2", exact: true }).click();
  const code = page.waitForRequest(casscfChunk);
  const data = page.waitForResponse(response => response.ok() && response.url().endsWith("/property-fields")
    && response.request().postDataJSON()?.property_key === "casscf");
  await selectCasscf();
  await Promise.all([code, data]);
  if (reject) {
    await page.getByRole("alert").getByRole("button", { name: "Reload Workbench", exact: true }).waitFor();
  } else {
    assert.equal(await page.locator(".casscf-states-workspace").count(), 0, "States mounted before the held renderer arrived");
  }
  await nav.getByRole("button", { name: "Spectra", exact: true }).click();
  await ready(page, selected, "spectra");
  if (!reject) {
    const completed = page.waitForResponse(response => casscfChunk.test(response.url()) && response.ok());
    chunk.release();
    await completed;
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await ready(page, selected, "spectra");
    assert.equal(await page.locator(".casscf-states-workspace").count(), 0, "Late CASSCF code changed the active view");
    await selectCasscf();
    await ready(page, selected, "multireference");
    assert.equal(chunk.requests.length, 1, "Switching back downloaded the CASSCF renderer again");
  }
  return { rejected_chunk: reject, chunk_requests: chunk.requests.length, scoped_data_started_with_code: true };
}

async function runTrial(browser, url, selected, trial, profileDir, correctnessMode, { startup, warmSpecialists } = {}) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, serviceWorkers: "block" });
  const result = { case: selected.name, trial, status: "running", page_errors: [], console_errors: [],
    request_failures: [], unexpected_api_requests: [], api_responses: [], phases: [] };
  const transport = { phase: null, trackScripts: Boolean(startup || warmSpecialists) };
  const specialist = correctnessMode === "specialist-race" || correctnessMode === "specialist-failure";
  const rejectChunk = correctnessMode === "specialist-failure";
  let chunk;
  let cdp;
  try {
    if (specialist) chunk = await interceptCasscfChunk(context, rejectChunk);
    if (!correctnessMode) await context.addInitScript(() => {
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
    if (!correctnessMode) {
      cdp = await context.newCDPSession(page);
      await cdp.send("Performance.enable");
      if (profileDir) { await cdp.send("Profiler.enable"); await cdp.send("Profiler.setSamplingInterval", { interval: 1000 }); }
    }
    let rejectBootstrap;
    const bootstrapError = new Promise((resolve, reject) => { rejectBootstrap = reject; });
    const failBootstrap = error => rejectBootstrap(new Error(`Bootstrap page error: ${error}`));
    const samples = page.getByRole("button", { name: "Load samples", exact: true });
    const bootstrap = async () => {
      if (startup) {
        await page.goto(url, { waitUntil: "commit" });
        const home = page.getByRole("main", { name: "Workbench home", exact: true });
        await home.waitFor({ state: "visible" });
        await home.getByRole("button", { name: "Load samples", exact: true }).and(page.locator(":enabled"))
          .waitFor({ state: "visible" });
      } else {
        await page.goto(url);
        await samples.waitFor();
      }
    };
    page.on("pageerror", failBootstrap);
    try {
      const waitForHome = () => Promise.race([bootstrap(), bootstrapError]);
      if (startup) {
        result.phases.push(await recordPhase(page, cdp, selected, "cold-startup", "home", profileDir, trial, transport, waitForHome));
      } else await waitForHome();
    } finally { page.off("pageerror", failBootstrap); }
    const nav = page.getByRole("navigation", { name: "Workbench views", exact: true });
    if (specialist) {
      result.correctness = await checkSpecialist(page, nav, selected, chunk, rejectChunk);
    } else if (correctnessMode) {
      result.correctness = await checkCasscf(page, nav, selected, correctnessMode);
    } else {
      result.long_tasks_supported = await page.evaluate(() => window.__realBenchmark.supported);
      result.phases.push(await phase(page, cdp, selected, "load-overview",
        samples, "overview", profileDir, trial, transport));
      const labels = { multireference: "CASSCF / NEVPT2", spectra: "Spectra", vibrations: "Vibrations" };
      for (const instrument of selected.instruments) {
        result.phases.push(await phase(page, cdp, selected, `open-${instrument}`,
          nav.getByRole("button", { name: labels[instrument], exact: true }), instrument, profileDir, trial, transport));
        if (selected.scenarioVariant === CASSCF_STATES_SPECTRA && instrument === "multireference") continue;
        if ([CASSCF_AUDIT, CASSCF_NEVPT2].includes(selected.scenarioVariant)) {
          const panel = casscfPanels(page)[selected.scenarioVariant === CASSCF_AUDIT ? "audit" : "nevpt2"];
          result.phases.push(await phase(page, cdp, selected, selected.scenarioVariant,
            panel.summary, instrument, profileDir, trial, transport, panel.ready));
          break;
        }
        result.phases.push(await phase(page, cdp, selected, `return-overview-from-${instrument}`,
          nav.getByRole("button", { name: "Overview", exact: true }), "overview", profileDir, trial, transport));
      }
      if (warmSpecialists && selected.scenarioVariant === "historical") {
        for (const instrument of selected.instruments) {
          result.phases.push(await phase(page, cdp, selected, `open-${instrument}-warm`,
            nav.getByRole("button", { name: labels[instrument], exact: true }), instrument, profileDir, trial, transport));
          result.phases.push(await phase(page, cdp, selected, `return-overview-from-${instrument}-warm`,
            nav.getByRole("button", { name: "Overview", exact: true }), "overview", profileDir, trial, transport));
        }
      }
    }
    result.total_api_response_bytes = result.api_responses.reduce((sum, item) => sum + item.uncompressed_body_bytes, 0);
    assert.deepEqual(result.page_errors, [], "Browser page error");
    assert.deepEqual(result.unexpected_api_requests, [], "Unmocked API request");
    if (rejectChunk) {
      assert.ok(result.request_failures.length && result.request_failures.every(request => casscfChunk.test(request.url)));
      assert.ok(result.console_errors.every(message => /ERR_FAILED|SpecialistLoadError|could not load this analysis module/.test(message)), "Unexpected console error");
    } else {
      assert.deepEqual(result.console_errors, [], "Browser console error");
      assert.deepEqual(result.request_failures, [], "Browser request failure");
    }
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
    chunk?.release();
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

async function startServer(webRoot, dist, outputDirectory, dependencies) {
  const { createServer, preview } = await import("vite");
  const host = { host: "127.0.0.1", port: 0, open: false };
  if (dist) {
    assert.ok(fs.statSync(path.join(dist, "index.html"), { throwIfNoEntry: false })?.isFile(),
      "--dist must point to a built frontend containing index.html");
    const server = await preview({ configFile: false, root: webRoot, logLevel: "error",
      build: { outDir: dist }, preview: host });
    return { server, cacheDir: null };
  }
  const { default: react } = await import("@vitejs/plugin-react");
  // Resolve dependencies from this harness, including when the source root is a
  // clean checkpoint without node_modules. No dependency junction is created.
  const cacheDir = fs.mkdtempSync(path.join(outputDirectory, ".workbench-vite-"));
  const server = await createServer({ configFile: false, root: webRoot, cacheDir, logLevel: "error",
    plugins: [react({ exclude: [/node_modules/, /[\\/]\.workbench-vite-[^\\/]+[\\/]/] })],
    resolve: { alias: [
      // Directory aliases bypass package export conditions for subpaths: keep
      // the browser server renderer used by MoleculeViewerScene explicit.
      { find: "react-dom/server", replacement: require.resolve("react-dom/server.browser") },
      ...["react-dom", "react", "lucide-react", "three"].map(find => ({ find, replacement: path.join(dependencies, find) }))
    ] },
    server: { ...host, fs: { allow: [webRoot, dependencies] } } });
  try {
    await server.listen();
    return { server, cacheDir };
  } catch (error) {
    await server.close();
    throw error;
  }
}

async function main() {
  const args = parseArgs();
  const webRoot = path.join(args.root, "orca_workbench", "web");
  assert.ok(fs.existsSync(path.join(webRoot, "src", "App.tsx")), "--root must point to the repository");
  const selected = args.cases.map(name => fixture(name, args["fixtures-dir"]));
  const casscfCases = selected.filter(item => item.hasCasscf);
  if (args["specialist-checks"]) assert.ok(casscfCases.length, "Specialist checks need a CASSCF fixture");
  const variants = [];
  if (args["casscf-spectra"]) variants.push("casscf-spectra-after-multireference");
  if (args["casscf-deferred"]) variants.push(CASSCF_STATES_SPECTRA, CASSCF_AUDIT, CASSCF_NEVPT2);
  if (variants.length || args["casscf-correctness"]) {
    assert.ok(casscfCases.length, "CASSCF options require a selected CASSCF fixture");
  }
  for (const item of casscfCases) {
    selected.push(...variants.map(variant => fixture(item.fixtureName, args["fixtures-dir"], variant)));
  }
  let baseline;
  if (args["casscf-export-baseline"]) {
    baseline = JSON.parse(fs.readFileSync(args["casscf-export-baseline"], "utf8"));
    assert.equal(baseline.status, "passed", "Expected a passing baseline benchmark report");
    assert.equal(baseline.casscf_correctness_mode, "baseline", "Expected a report from --casscf-correctness baseline");
  }
  const outputDirectory = path.dirname(args.out);
  fs.mkdirSync(outputDirectory, { recursive: true });
  if (args["profile-dir"]) fs.mkdirSync(args["profile-dir"], { recursive: true });
  const dependencies = path.resolve(__dirname, "../node_modules");
  const { server, cacheDir } = await startServer(webRoot, args.dist, outputDirectory, dependencies);
  const options = { startup: args.startup, warmSpecialists: args["warm-specialists"] };
  const report = {
    schema_version: 1, created_at: new Date().toISOString(), measurement_status: "preliminary",
    source_root: args.root, fixtures_dir: args["fixtures-dir"], output: args.out, trials_per_case: args.trials,
    frontend_mode: args.dist ? "vite-production-preview" : "vite-development", dist: args.dist,
    optional_casscf_spectra: args["casscf-spectra"],
    optional_casscf_deferred: args["casscf-deferred"], casscf_correctness_mode: args["casscf-correctness"] || null,
    casscf_export_baseline: args["casscf-export-baseline"],
    harness: __filename, browser_channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge",
    viewport: { width: 1280, height: 900 }, cpu_profiling: Boolean(args["profile-dir"]), cpu_sampling_interval_us: 1000,
    host: { platform: process.platform, arch: process.arch, logical_cpus: os.cpus().length, node: process.version },
    scenario: "Real legacy complete payload or negotiated catalog/complete-section/object-field payloads, all pre-stringified; one parsed job per isolated context",
    timing: options.startup
      ? "Cold startup uses browser navigation start to visible Workbench Home and enabled Load samples plus two animation frames; other phases use capture-phase click to ready DOM plus two frames"
      : "Browser capture-phase click to source-derived ready DOM plus two animation frames; bootstrap/navigation excluded",
    limits: ["Shared Vite server/process and browser, fresh browser context per trial",
      args.dist ? "Vite preview serves prebuilt production assets; no warmup or sample exclusion is performed"
        : "First development trial can include Vite transforms; no warmup or sample exclusion is performed",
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
    trials: [], summaries: [], correctness: []
  };
  if (options.startup || options.warmSpecialists) {
    report.optional_startup = options.startup;
    report.optional_warm_specialists = options.warmSpecialists;
    report.limits.push("Per-phase JavaScript bytes cover resources started and completed within the phase; modulepreloads are included");
  }
  if (options.startup) {
    report.limits.push("Startup CDP snapshots span navigation; counters can reset if Chromium changes renderers");
  }
  if (options.warmSpecialists) {
    report.limits.push("Warm specialist opens run after the original opens in the same page and job; loaded modules and data can be reused");
  }
  let browser;
  try {
    browser = await chromium.launch({ channel: report.browser_channel, headless: true });
    report.browser_version = browser.version();
    const url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    // Round-robin order reduces contiguous case bias; preserve all samples.
    trialLoop: for (let trial = 1; trial <= args.trials; trial++) {
      for (const item of selected) {
        const result = await runTrial(browser, url, item, trial, args["profile-dir"], null, options);
        report.trials.push(result);
        console.log(`${item.name} trial ${trial}: ${result.status}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
        report.summaries = summaries(report.trials);
        fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
        if (result.status !== "passed") break trialLoop;
      }
    }
    if (args["casscf-correctness"] && report.trials.every(item => item.status === "passed")) {
      for (const item of casscfCases) {
        const result = await runTrial(browser, url, item, null, null, args["casscf-correctness"]);
        if (baseline && result.status === "passed") {
          try {
            const expected = baseline.correctness.find(check => check.case === item.name && check.status === "passed");
            assert.ok(expected, `Baseline report has no passing export check for ${item.name}`);
            assert.deepEqual(result.correctness.exports, expected.correctness.exports, "CASSCF export size or SHA-256 differs from baseline");
            result.correctness.baseline_export_digests_equal = true;
          } catch (error) {
            result.status = "failed";
            result.error = String(error.stack || error);
          }
        }
        report.correctness.push(result);
        console.log(`${item.name} correctness: ${result.status}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
        if (result.status !== "passed") break;
      }
    }
    if (args["specialist-checks"] && report.trials.every(item => item.status === "passed")) {
      const item = fixture(casscfCases[0].fixtureName, args["fixtures-dir"], CASSCF_STATES_SPECTRA);
      for (const mode of ["specialist-race", "specialist-failure"]) {
        const result = await runTrial(browser, url, item, null, null, mode);
        report.correctness.push(result);
        console.log(`${mode}: ${result.status}${result.error ? `: ${result.error.split("\n")[0]}` : ""}`);
      }
    }
  } finally {
    if (browser) await browser.close();
    await server.close();
    report.summaries = summaries(report.trials);
    const correctnessCount = (args["casscf-correctness"] ? casscfCases.length : 0) + (args["specialist-checks"] ? 2 : 0);
    report.status = report.trials.length === args.trials * selected.length && report.trials.every(item => item.status === "passed")
      && report.correctness.length === correctnessCount && report.correctness.every(item => item.status === "passed") ? "passed" : "failed";
    fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
  }
  console.log(`Preliminary ${report.status}: ${args.out}`);
  if (report.status !== "passed") process.exitCode = 1;
}

main().catch(error => { console.error(error); process.exitCode = 1; });
