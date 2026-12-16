// Isolated API-contract fixture. This verifies UI lifecycle, not numerical reconstruction.
const assert = require("node:assert/strict"), path = require("node:path"), fs = require("node:fs");
const { chromium } = require("playwright");
const webRoot = path.resolve(__dirname, "..");
const output = path.resolve(webRoot, "../../output/playwright/volume-generation-ui");
const source = { mo_block_id: "mo-block-2", reference_type: "UHF", source_line: 730, status: "ready_for_validation", available_kinds: ["electron-density", "spin-density", "orbital"], diagnostics: ["Rounded printed coefficients; overlap validation runs before evaluation."], channels: [{ id: "alpha", spin: "alpha", mo_indices: [0, 3, 11], occupations: [1, 1, 0] }, { id: "beta", spin: "beta", mo_indices: [0, 5, 11], occupations: [1, .5, 0] }] };
source.representation_note = "X2C orbital representation: relativistic property picture-change transformations are not applied.";
const incompleteSource = { ...source, mo_block_id: "mo-block-4", source_line: 1492, status: "unavailable", available_kinds: [], diagnostics: ["Beta printed coefficient matrix contains 12 missing entries."], channels: source.channels.map(channel => ({ ...channel, status: channel.spin === "beta" ? "partial" : "complete", missing_coefficient_count: channel.spin === "beta" ? 12 : 0 })) };
const nativeSources = [
  { mo_block_id: "saved-total-0", native_source_id: "saved-total-0", source_route: "saved", reference_type: "CASSCF", source_line: 0, orbital_file: "fixture.gbw", density_name: "casscf.root0.total", status: "ready_for_validation", available_kinds: ["electron-density"], channels: [], diagnostics: [], density_context: { method: "CASSCF", scope: "state_specific", label: "CASSCF root 0 total density" } },
  { mo_block_id: "saved-spin-0", native_source_id: "saved-spin-0", source_route: "saved", reference_type: "CASSCF", source_line: 0, orbital_file: "fixture.gbw", density_name: "casscf.root0.spin", status: "ready_for_validation", available_kinds: ["spin-density"], channels: [], diagnostics: [], density_context: { method: "CASSCF", scope: "state_specific", label: "CASSCF root 0 spin density" } },
  { mo_block_id: "saved-natural-0", native_source_id: "saved-natural-0", source_route: "saved", reference_type: "CASSCF", source_line: 0, orbital_file: "fixture.root0.natorbs", density_name: null, status: "ready_for_validation", available_kinds: ["orbital", "electron-density"], channels: [{ id: "spatial", spin: "restricted", mo_indices: [0, 3, 11], occupations: [1.98, .5, .02] }], diagnostics: [], density_context: { method: "CASSCF", scope: "unknown", label: "Saved natural orbitals" } }
];
const meta = id => ({ id, label: `Fixture ${id}`, kind: "orbital", units: "bohr^-3/2", shape: [8, 8, 8], origin_angstrom: [-1, -1, -1], axes_angstrom: [[.3, 0, 0], [0, .3, 0], [0, 0, .3]], atoms: [], min: -1, max: 1, integral: 0, voxel_volume: .1, warnings: [], source: { generation: "synthetic UI fixture" } });

(async () => {
  const { createServer } = await import("vite");
  const viteCache = "node_modules/.vite-volume-generation-test";
  const html = `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
  import React from '/${viteCache}/deps/react.js'; import ReactDOM from '/${viteCache}/deps/react-dom_client.js';
  import {DensityWorkspace} from '/src/modules/DensityWorkspace.tsx'; import '/src/styles.css'; import '/src/workbenchTheme.css';
  function Fixture(){
    const [job,setJob]=React.useState('A'),[mount,setMount]=React.useState(0),[evidenceJob,setEvidenceJob]=React.useState(null);
    const jobs = [['B','Switch fixture job'],['A','Reset fixture to printed job'],['C','Unique printed fixture'],['D','Unique saved fixture'],['E','Orbital-only printed fixture'],[null,'Clear fixture job']];
    const properties = job && evidenceJob === job ? {property_keys:['density_analysis'],properties:{density_analysis:{summary:{},sidecar_files:[{role:'density_container',file:'fixture.densities'}]}}} : null;
    return React.createElement('div',{className:'analysis-stage',style:{height:'100vh'}},
      ...jobs.map(([id,label])=>React.createElement('button',{key:label,onClick:()=>setJob(id)},label)),
      React.createElement('button',{onClick:()=>{setJob(null);setMount(value=>value+1)}},'New empty fixture workspace'),
      React.createElement('button',{onClick:()=>setEvidenceJob(job)},'Load parsed density evidence'),
      React.createElement(DensityWorkspace,{key:mount,jobId:job,resultRevision:job === 'D' ? 3 : undefined,properties,visibleKeys:[],tables:[],buildMoleculeBonds:()=>[]})
    );
  }
  ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(Fixture));</script></body></html>`;
  const server = await createServer({ root: webRoot, cacheDir: viteCache, optimizeDeps: { include: ["react", "react-dom/client", "three"] }, server: { host: "127.0.0.1", port: 0 }, plugins: [{ name: "generation-test", configureServer(server) { server.middlewares.use((req, res, next) => { if (req.url !== "/__generation") return next(); res.setHeader("Content-Type", "text/html"); server.transformIndexHtml(req.url, html).then(value => res.end(value)); }); } }] });
  await server.listen();
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  try {
    fs.mkdirSync(output, { recursive: true });
    const page = await browser.newPage({ viewport: { width: 1500, height: 1150 } }), errors = [], requests = [], deletions = [];
    page.on("pageerror", error => errors.push(error.message));
    const tasks = new Map(); let sequence = 0, deferredPost = null, delayNextPost = false, loads = 0;
    const nativeRequests = [], installations = [], nativeToolReads = [];
    let deferredNative = null, delayNative = true, failNative = false;
    const nativeTool = { id: "orca611", label: "ORCA 6.1.1", version: "6.1.1", transport: "wsl" };
    const json = (route, body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    await page.route("**/api/**", async route => {
      const request = route.request(), pathname = new URL(request.url()).pathname;
      if (/\/jobs\/[^/]+\/wavefunctions$/.test(pathname)) {
        const jobId = pathname.split("/")[3];
        const printed = jobId === "A" ? [source, { ...source, mo_block_id: "mo-block-3", reference_type: "ROHF",
          available_kinds: ["electron-density", "orbital"], diagnostics: ["Spin-density reconstruction is unavailable for restricted open-shell printed occupations."] }, incompleteSource]
          : jobId === "C" ? [source, incompleteSource]
          : jobId === "E" ? [{ ...source, available_kinds: ["orbital"] }] : [];
        return json(route, { job_id: jobId, sources: printed, diagnostics: printed.length ? [] : ["PrintBasis and PrintMOs are required."] });
      }
      if (pathname === "/api/native-tools") {
        if (request.method() === "GET") {
          nativeToolReads.push(pathname);
          return json(route, { tools: [nativeTool], diagnostics: [] });
        }
        const body = request.postDataJSON(); installations.push(body);
        if (body.directory === "missing") return json(route, { detail: "No ORCA tools were found in this directory." }, 422);
        return json(route, { tool: { ...nativeTool, id: "custom-orca", label: "User ORCA installation" } });
      }
      if (/\/jobs\/[^/]+\/native-wavefunctions$/.test(pathname)) {
        assert.equal(request.method(), "POST");
        const body = request.postDataJSON(); nativeRequests.push(body);
        if (failNative) { failNative = false; return json(route, { detail: "The saved orbital file could not be read; select its matching ORCA version." }, 422); }
        const jobId = pathname.split("/")[3];
        const response = { job_id: jobId, source_route: "saved", toolchain_id: body.toolchain_id || nativeTool.id,
          sources: jobId === "D" ? nativeSources.slice(0, 2) : nativeSources, diagnostics: [] };
        if (delayNative) { delayNative = false; deferredNative = () => json(route, response).catch(() => {}); return; }
        return json(route, response);
      }
      if (pathname === "/api/volumes/generate") {
        const body = request.postDataJSON(); requests.push(body);
        const task = { id: `task-${++sequence}`, status: "running", progress: .2, message: "Validating printed overlap", volume: null, error: null }; tasks.set(task.id, task);
        if (delayNextPost) { delayNextPost = false; deferredPost = () => json(route, task, 202); return; }
        return json(route, task, 202);
      }
      if (pathname.startsWith("/api/volumes/generations/")) {
        const id = pathname.split("/").pop(), task = tasks.get(id);
        if (request.method() === "DELETE") { deletions.push(id); task.status = "cancelled"; task.message = "Generation cancelled."; }
        return json(route, task);
      }
      if (pathname === "/api/volumes/load") { loads++; return json(route, meta("imported")); }
      if (pathname.endsWith("/slice")) return json(route, { width: 8, height: 8, values: Buffer.from(new Float32Array(Array.from({ length: 64 }, (_, i) => i / 32 - 1)).buffer).toString("base64"), corners_angstrom: [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], min: -1, max: 1, units: "bohr^-3/2" });
      if (pathname.endsWith("/mesh")) return json(route, { meshes: [], warnings: [] });
      return json(route, { detail: `Unexpected fixture route ${pathname}` }, 404);
    });
    await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/__generation`);
    const workspace = page.locator(".volume-workspace"), controls = page.getByLabel("Generate field from wavefunction", { exact: true });
    const activity = workspace.getByRole("region", { name: "Volume generation status", exact: true });
    const progress = activity.getByRole("progressbar", { name: "Volume calculation progress", exact: true });
    const progressPercent = () => progress.evaluate(node => node instanceof HTMLProgressElement ? node.value / node.max * 100 : Number(node.getAttribute("aria-valuenow")) / Number(node.getAttribute("aria-valuemax") || 100) * 100);
    const select = () => workspace.getByLabel("Active density field", { exact: true });
    const sources = async () => { await workspace.getByRole("tab", { name: "Sources", exact: true }).click(); await workspace.getByRole("button", { name: "Generate from output", exact: true }).click(); };
    const wait = async condition => { for (let i = 0; i < 120; i++) { if (await condition()) return; await page.waitForTimeout(50); } throw Error("Condition timed out"); };
    assert.equal(await workspace.getByRole("button", { name: "Generate from output", exact: true }).getAttribute("aria-pressed"), "true", "a fresh workspace with a parsed job starts with generation");
    await workspace.getByRole("button", { name: "2D section", exact: true }).click(); await sources();
    const generate = controls.getByRole("button", { name: "Generate field", exact: true });
    const sourceRoute = controls.getByLabel("Wavefunction source", { exact: true });
    const sourceOptions = controls.getByText("Source options", { exact: true });
    const advanced = controls.getByText("Advanced settings", { exact: true });
    const openSourceOptions = async () => {
      if (await advanced.isVisible() && !await sourceOptions.isVisible()) await advanced.press("Enter");
      if (!await sourceRoute.isVisible()) await sourceOptions.click();
    };
    const automatic = () => sourceRoute.locator("option:checked").textContent();
    const property = controls.getByLabel("Generated field property", { exact: true });
    const printedBlock = controls.getByLabel("Printed MO block", { exact: true });
    const findSaved = controls.getByRole("button", { name: "Find saved density", exact: true });
    assert.equal(await sourceRoute.inputValue(), "auto");
    assert.equal(await automatic(), "Automatic");
    await printedBlock.waitFor();
    assert.equal(await sourceRoute.isVisible(), false, "The technical source route starts collapsed");
    assert.equal(await printedBlock.inputValue(), "", "Competing printed choices must remain unselected");
    await findSaved.waitFor();
    assert.equal(nativeToolReads.length, 0);
    assert.equal(nativeRequests.length, 0);
    assert.equal(requests.length, 0);

    await page.getByRole("button", { name: "Unique printed fixture", exact: true }).click();
    await property.waitFor();
    assert.equal(await automatic(), "Automatic");
    assert.equal(await property.inputValue(), "electron-density");
    assert.equal(await printedBlock.inputValue(), "mo-block-2");
    assert.ok(await generate.isEnabled());
    assert.equal(nativeToolReads.length, 0, "Unique printed mode must not start native discovery");
    assert.equal(nativeRequests.length, 0);
    assert.equal(requests.length, 0, "Automatically selecting a source never generates a field");
    const gridSettings = controls.getByText("Grid settings", { exact: true });
    await gridSettings.waitFor();
    assert.equal(await gridSettings.evaluate(node => node.parentElement.hasAttribute("open")), false);
    assert.equal(await controls.getByRole("group", { name: "Generation grid presets", exact: true }).isVisible(), false);
    await gridSettings.click();
    await controls.getByRole("group", { name: "Generation grid presets", exact: true }).waitFor();
    await gridSettings.click();

    await page.getByRole("button", { name: "Orbital-only printed fixture", exact: true }).click();
    await findSaved.waitFor();
    assert.equal(await sourceRoute.inputValue(), "auto");
    assert.equal(await printedBlock.inputValue(), "", "Automatic does not suggest a non-density source");
    assert.equal(await property.count(), 0);
    await openSourceOptions();
    await sourceRoute.selectOption("printed");
    await property.waitFor();
    assert.equal(await printedBlock.inputValue(), "mo-block-2", "Explicit Printed retains orbital-only generation");
    assert.equal(await property.inputValue(), "orbital");
    assert.equal(nativeToolReads.length, 0);
    assert.equal(nativeRequests.length, 0);
    assert.equal(requests.length, 0);

    await page.getByRole("button", { name: "Unique saved fixture", exact: true }).click();
    await findSaved.waitFor();
    assert.equal(nativeToolReads.length, 0);
    assert.equal(nativeRequests.length, 0, "Saved files wait for explicit discovery");
    delayNative = true;
    await page.getByRole("button", { name: "Load parsed density evidence", exact: true }).click();
    await page.getByText("Parsed density analyses, dipoles and source files", { exact: true }).waitFor();
    await wait(() => Boolean(deferredNative));
    assert.equal(await sourceRoute.inputValue(), "saved", "Late sidecar evidence starts discovery without a separate action");
    assert.deepEqual(nativeRequests[0], { result_revision: 3 });
    deferredNative();
    deferredNative = null;
    const savedQuantity = controls.locator(".volume-generation-fixed-quantity");
    await savedQuantity.waitFor();
    assert.match(await savedQuantity.innerText(), /Electron density[\s\S]*fixture\.gbw · casscf\.root0\.total[\s\S]*80 × 80 × 80/);
    assert.equal(await property.count(), 0, "A single supported density quantity is not a choice");
    const generateDensity = controls.getByRole("button", { name: "Generate electron density", exact: true });
    assert.ok(await generateDensity.isEnabled());
    assert.ok(await advanced.isVisible());
    for (const label of ["Grid settings", "Source options", "Source details", "ORCA installation settings", "Output requirements & accuracy"]) {
      assert.equal(await controls.getByText(label, { exact: true }).isVisible(), false, label);
    }
    assert.ok(await workspace.getByRole("button", { name: "Import CUBE", exact: true }).isVisible());
    const autoSaved = controls.getByLabel("Saved wavefunction source", { exact: true });
    assert.equal(await autoSaved.inputValue(), "saved-total-0");
    assert.equal(await autoSaved.isVisible(), false, "The preselected exact density is summarized, with alternate sources in Source options");
    await openSourceOptions();
    assert.equal(await autoSaved.isVisible(), true, "Alternate saved records remain accessible");
    await advanced.press("Enter");
    assert.equal(await autoSaved.isVisible(), false, "Advanced settings can also be closed from the keyboard");
    assert.equal(nativeRequests.length, 1);
    assert.equal(requests.length, 0, "Saved discovery must not start generation");

    await page.getByRole("button", { name: "Switch fixture job", exact: true }).click();
    assert.equal(await sourceRoute.inputValue(), "auto");
    await findSaved.waitFor();
    assert.equal(nativeRequests.length, 1, "Automatic saved consent does not carry to another calculation");
    await findSaved.click();
    await autoSaved.waitFor();
    assert.equal(await autoSaved.inputValue(), "", "Competing saved records require a choice");
    assert.deepEqual(await autoSaved.locator("optgroup").evaluateAll(nodes => nodes.map(node => node.label)),
      ["Electron density records", "Spin density records", "Orbital sets"]);
    assert.equal(await property.count(), 0);
    assert.equal(requests.length, 0);

    await page.getByRole("button", { name: "Reset fixture to printed job", exact: true }).click();
    await openSourceOptions();
    await sourceRoute.selectOption("printed");
    nativeRequests.length = 0;
    delayNative = true;
    await controls.getByText("Choose an orbital block to see the fields it can generate.", { exact: true }).waitFor();
    assert.equal(await generate.count(), 0, "generation appears only after a usable source is selected");
    assert.equal(await controls.getByLabel("Generated field property").count(), 0);
    await controls.getByLabel("Printed MO block", { exact: true }).selectOption("mo-block-4");
    await controls.getByText("This block cannot generate a field yet", { exact: true }).waitFor();
    assert.ok(await controls.getByText("The beta orbital table could not be read completely. A complete coefficient set is required for generation.", { exact: true }).isVisible());
    assert.equal(await controls.getByLabel("Generated field property").count(), 0, "unavailable sources do not show an unusable property menu");
    assert.equal(await controls.getByRole("group", { name: "Generation grid presets", exact: true }).count(), 0);
    assert.equal(await generate.count(), 0);
    assert.equal(await controls.locator("option").filter({ hasText: /unavailable/i }).count(), 0);
    const sourceDetails = controls.getByText("Source details", { exact: true });
    assert.equal(await sourceDetails.evaluate(node => node.parentElement.hasAttribute("open")), false, "raw source diagnostics start collapsed");
    assert.equal(await controls.getByText(incompleteSource.diagnostics[0], { exact: true }).isVisible(), false);
    await controls.getByText("Source details", { exact: true }).click();
    await controls.getByText(incompleteSource.diagnostics[0], { exact: true }).waitFor();
    await controls.getByText("Source details", { exact: true }).click();
    await page.screenshot({ path: path.join(output, "generation-unavailable.png"), fullPage: true });
    await controls.getByRole("button", { name: "Import a grid instead", exact: true }).click();
    assert.equal(await workspace.getByRole("button", { name: "Import CUBE", exact: true }).getAttribute("aria-pressed"), "true");
    await sources();
    await controls.getByLabel("Printed MO block", { exact: true }).selectOption("mo-block-3");
    await controls.getByText("Spin density is unavailable for this source. See Source details for its reported capabilities.", { exact: true }).waitFor();
    assert.equal(await controls.getByLabel("Generated field property").locator('option[value="spin-density"]').count(), 0);
    await controls.getByText("Source details", { exact: true }).click();
    await controls.getByText(/Spin-density reconstruction is unavailable/).waitFor();
    assert.ok(await controls.getByText(/Spin-density reconstruction is unavailable/).isVisible());
    await controls.getByText("Source details", { exact: true }).click();
    await controls.getByLabel("Printed MO block", { exact: true }).selectOption("mo-block-2");
    await controls.getByText(source.representation_note, { exact: true }).waitFor();
    await controls.getByLabel("Generated field property").selectOption("spin-density");
    await controls.getByText("α − β electron density from this printed orbital block. It can differ from ORCA’s saved binary density; normalization alone does not establish that they are identical.", { exact: true }).waitFor();
    await controls.getByLabel("Generated field property").selectOption("orbital");
    await controls.getByText(/normalization alone does not establish/).waitFor({ state: "hidden" });
    await controls.getByRole("checkbox", { name: "Beta (β) MO 11, occupation 0", exact: true }).check();
    await controls.getByText("Grid settings", { exact: true }).click();
    const legacyGridDetails = controls.getByText("Grid dimensions & resources", { exact: true });
    if (await legacyGridDetails.count()) await legacyGridDetails.click();
    for (const axis of ["X", "Y", "Z"]) await controls.getByLabel(`Generated grid ${axis} points`).fill("192");
    await controls.getByText(/at most 4,000,000/).waitFor();
    assert.equal(await generate.isDisabled(), true); assert.ok(await controls.getByText(/at most 4,000,000/).isVisible());
    await controls.getByRole("button", { name: /Preview/ }).click();
    await controls.getByLabel("Generated grid padding").fill("2.5"); await controls.getByLabel("Generation CPU workers").selectOption("2");
    await page.setViewportSize({ width: 1500, height: 650 });
    await generate.scrollIntoViewIfNeeded();
    assert.ok(await page.locator(".analysis-stage").evaluate(node => node.scrollTop) > 0, "desktop fixture is scrolled down to the Generate control");
    delayNextPost = true; await generate.click(); await wait(() => requests.length === 1 && deferredPost !== null);
    await activity.waitFor();
    const submittingBounds = await activity.boundingBox();
    assert.ok(submittingBounds && submittingBounds.y >= 0 && submittingBounds.y + submittingBounds.height <= 650, `submission status must be on screen after the scrolled Generate click: ${JSON.stringify(submittingBounds)}`);
    await page.screenshot({ path: path.join(output, "generation-submit-scrolled.png") });
    await page.setViewportSize({ width: 1500, height: 1150 });
    assert.ok(await activity.getByText("Submitting volume…", { exact: true }).isVisible(), "submission is visible before the POST responds");
    assert.equal(await activity.evaluate(node => node.closest(".volume-settings") === null), true, "activity is outside the hidden source controls");
    assert.equal(await progress.evaluate(node => node instanceof HTMLProgressElement ? node.hasAttribute("value") : node.hasAttribute("aria-valuenow")), false, "submission has indeterminate progress rather than invented percentage");
    assert.equal(await workspace.locator(".volume-empty").getAttribute("aria-busy"), "true", "the empty viewer reports active work");
    assert.deepEqual(requests[0], { job_id: "A", mo_block_id: "mo-block-2", kind: "orbital", shape: [48, 48, 48], padding_angstrom: 2.5, workers: 2, channel: "beta", orbital_index: 11 });
    await deferredPost(); deferredPost = null;
    await wait(async () => Math.abs(await progressPercent() - 20) < .01);
    await activity.getByText("Validating printed overlap", { exact: true }).waitFor();
    assert.ok((await activity.innerText()).includes("20%"), "the actual backend percentage is readable");
    const elapsed = activity.getByText(/elapsed/i);
    await elapsed.waitFor(); const firstElapsed = await elapsed.innerText();
    await wait(async () => await elapsed.innerText() !== firstElapsed);
    for (const name of ["Section", "Surface", "Sources"]) {
      await workspace.getByRole("tab", { name, exact: true }).click();
      assert.ok(await activity.isVisible(), `activity remains visible on ${name}`);
      assert.ok(await elapsed.isVisible(), `elapsed time remains visible on ${name}`);
    }
    await workspace.getByRole("button", { name: "Import CUBE", exact: true }).click();
    assert.ok(await activity.isVisible(), "import mode cannot hide running generation");
    tasks.set("task-1", { ...tasks.get("task-1"), progress: .64, message: "Evaluating orbital grid" });
    await wait(async () => Math.abs(await progressPercent() - 64) < .01);
    await activity.getByText("Evaluating orbital grid", { exact: true }).waitFor();
    assert.ok((await activity.innerText()).includes("64%"), "updated percentage comes from the backend");
    await page.screenshot({ path: path.join(output, "generation-active.png"), fullPage: true });
    await workspace.getByRole("tab", { name: "Section", exact: true }).click();
    await page.setViewportSize({ width: 390, height: 844 });
    const mobileShell = await page.evaluate(() => ({ viewport: window.innerWidth, documentWidth: document.documentElement.scrollWidth, minimumWidth: getComputedStyle(document.documentElement).minWidth }));
    assert.ok(mobileShell.documentWidth <= mobileShell.viewport, "themed instrument does not overflow the 390px viewport");
    await activity.scrollIntoViewIfNeeded();
    const mobileCancel = activity.getByRole("button", { name: "Cancel generation", exact: true });
    await mobileCancel.click({ trial: true });
    const cancelBounds = await mobileCancel.boundingBox();
    assert.ok(cancelBounds && cancelBounds.x >= 0 && cancelBounds.x + cancelBounds.width <= 390 && cancelBounds.y >= 0 && cancelBounds.y + cancelBounds.height <= 844, "cancel remains reachable inside the 390px viewport");
    assert.ok(await elapsed.isVisible());
    await page.screenshot({ path: path.join(output, "generation-active-390.png") });
    await page.setViewportSize({ width: 1500, height: 1150 });
    await workspace.getByRole("tab", { name: "Section", exact: true }).click();
    tasks.set("task-1", { ...tasks.get("task-1"), status: "complete", progress: 1, volume: meta("generated-1"), message: "Complete" });
    await wait(async () => await select().inputValue() === "generated-1"); assert.equal(loads, 0, "generated fields bypass CUBE import");
    assert.ok(await activity.isVisible(), "completed activity remains visible after automatic Surface navigation");
    assert.match(await activity.innerText(), /complete|generated/i);
    await sources(); await generate.click(); await wait(() => requests.length === 2);
    await workspace.getByRole("button", { name: "Import CUBE", exact: true }).click();
    await workspace.getByLabel("Local cube path", { exact: true }).fill("fixture.cube"); await workspace.getByRole("button", { name: "Load path", exact: true }).click();
    await wait(async () => await select().inputValue() === "imported");
    tasks.set("task-2", { ...tasks.get("task-2"), status: "complete", progress: 1, volume: meta("generated-2"), message: "Complete" });
    await wait(async () => await select().locator('option[value="generated-2"]').count() === 1);
    assert.equal(await select().inputValue(), "imported", "late generation cannot replace a newer selection");
    await activity.getByText(/newer active-field selection was preserved/).waitFor();
    await sources();
    await generate.click(); await wait(() => requests.length === 3);
    await workspace.getByRole("tab", { name: "Surface", exact: true }).click();
    await activity.getByRole("button", { name: "Cancel generation", exact: true }).click();
    await wait(() => deletions.includes("task-3")); await activity.getByText("Generation cancelled.", { exact: true }).waitFor();
    assert.ok(await activity.isVisible(), "cancelled terminal status remains outside the hidden Sources panel");
    await sources();
    await generate.click(); await wait(() => requests.length === 4);
    await workspace.getByRole("tab", { name: "Section", exact: true }).click();
    tasks.set("task-4", { ...tasks.get("task-4"), status: "failed", error: "C^T S C validation failed; no field was generated.", message: "Preparation failed" });
    await activity.getByText(/C\^T S C validation failed/).waitFor();
    assert.ok(await activity.isVisible(), "failure details remain visible on Section");
    await activity.getByRole("button", { name: "Import a CUBE", exact: true }).click();
    assert.equal(await workspace.getByRole("button", { name: "Import CUBE", exact: true }).getAttribute("aria-pressed"), "true");
    const cubePicker = workspace.getByRole("button", { name: "Open cube file", exact: true });
    assert.equal(await cubePicker.evaluate(node => node === document.activeElement), true, "Import focuses the CUBE picker");
    assert.equal(await requests.length, 4, "Importing after a failure does not resubmit generation");
    await activity.getByRole("button", { name: "Review generation source", exact: true }).press("Enter");
    const sourcesTab = workspace.getByRole("tab", { name: "Sources", exact: true });
    assert.equal(await sourcesTab.getAttribute("aria-selected"), "true");
    const reviewedDetails = controls.getByText("Source details", { exact: true });
    assert.equal(await reviewedDetails.evaluate(node => node === document.activeElement && node.parentElement.open), true, "Review opens and focuses diagnostics");
    await reviewedDetails.press("Enter");
    assert.equal(await printedBlock.inputValue(), "mo-block-2", "Review preserves the exact failed task source");
    const gridSummary = controls.getByText("Grid settings", { exact: true });
    if (!await gridSummary.evaluate(node => node.parentElement.hasAttribute("open"))) await gridSummary.click();
    await page.screenshot({ path: path.join(output, "generation-controls.png"), fullPage: true });
    delayNextPost = true; await generate.click(); await wait(() => deferredPost !== null);
    await activity.getByText("Submitting volume…", { exact: true }).waitFor();
    await workspace.getByRole("button", { name: "Import CUBE", exact: true }).click();
    await page.getByRole("button", { name: "Switch fixture job", exact: true }).click();
    await activity.waitFor({ state: "hidden" });
    await deferredPost(); await wait(() => deletions.includes("task-5"));
    assert.equal(await activity.isVisible(), false, "a late task response cannot restore stale-job progress");
    assert.equal(await workspace.getByRole("button", { name: "Import CUBE", exact: true }).getAttribute("aria-pressed"), "true", "changing jobs preserves the user's source choice");
    await sources();
    await openSourceOptions();
    await sourceRoute.selectOption("printed");
    await controls.getByText("Source details", { exact: true }).click();
    await controls.getByText("PrintBasis and PrintMOs are required.", { exact: true }).waitFor();
    assert.equal(await select().inputValue(), "imported");
    assert.equal(await controls.getByLabel("Printed MO block").locator('option[value="mo-block-2"]').count(), 0);
    await controls.getByLabel("Wavefunction source", { exact: true }).selectOption("saved");
    await wait(() => deferredNative !== null);
    await controls.getByText("Finding saved density and orbital records…", { exact: true }).waitFor();
    assert.equal(await controls.getByLabel("Generated field property", { exact: true }).count(), 0, "saved-source extraction does not expose stale printed properties");
    assert.deepEqual(nativeRequests[0], {}, "the backend selects the matching installed ORCA version automatically");
    await controls.getByLabel("Wavefunction source", { exact: true }).selectOption("printed");
    await deferredNative(); deferredNative = null;
    await controls.getByText("No printed orbital coefficients found", { exact: true }).waitFor();
    assert.equal(await controls.getByLabel("Saved wavefunction source", { exact: true }).count(), 0, "a late extraction response cannot replace the current source route");
    await controls.getByLabel("Wavefunction source", { exact: true }).selectOption("saved");
    const nativeSelect = controls.getByLabel("Saved wavefunction source", { exact: true });
    await nativeSelect.waitFor();
    assert.equal(await nativeSelect.inputValue(), "", "several saved states require explicit source selection");
    await nativeSelect.selectOption("saved-natural-0");
    await controls.getByText("A matched spin-density source is required; total natural-orbital occupations alone do not determine spin density.", { exact: true }).waitFor();
    assert.deepEqual(await controls.getByLabel("Generated field property", { exact: true }).locator("option").evaluateAll(nodes => nodes.map(node => node.value)), ["electron-density", "orbital"]);
    await controls.getByLabel("Generated field property", { exact: true }).selectOption("electron-density");
    await generate.click(); await wait(() => requests.length === 6);
    assert.deepEqual(requests[5], { job_id: "B", mo_block_id: "saved-natural-0", kind: "electron-density", shape: [80, 80, 80], padding_angstrom: 3, workers: 4, source_route: "saved", native_source_id: "saved-natural-0", toolchain_id: "orca611" });
    assert.equal(await controls.getByLabel("Wavefunction source", { exact: true }).isDisabled(), true, "a running native task retains its explicit source choice");
    await activity.waitFor();
    assert.ok((await activity.innerText()).includes("fixture.root0.natorbs"), "progress identifies the exact saved orbital source");
    tasks.set("task-6", { ...tasks.get("task-6"), status: "complete", progress: 1, volume: meta("native-generated"), message: "Complete" });
    await wait(async () => await select().inputValue() === "native-generated");
    await sources();
    await nativeSelect.selectOption("saved-spin-0");
    assert.equal(await property.count(), 0, "A saved spin record exposes only its declared quantity");
    assert.match(await savedQuantity.innerText(), /Spin density · α − β/);
    await controls.getByText("α − β electron density from the selected saved ORCA spin-density record.", { exact: true }).waitFor();
    await generate.click(); await wait(() => requests.length === 7);
    assert.equal(requests[6].native_source_id, "saved-spin-0"); assert.equal(requests[6].kind, "spin-density");
    await workspace.getByRole("tab", { name: "Surface", exact: true }).click();
    await activity.getByRole("button", { name: "Cancel generation", exact: true }).click();
    await wait(() => deletions.includes("task-7"));
    await activity.getByText("Generation cancelled.", { exact: true }).waitFor();
    await sources();
    await controls.getByText("ORCA installation settings", { exact: true }).click();
    await controls.getByLabel("ORCA installation directory", { exact: true }).fill("missing");
    await controls.getByRole("button", { name: "Use this installation", exact: true }).click();
    await controls.getByText("No ORCA tools were found in this directory.", { exact: true }).waitFor();
    await controls.getByLabel("ORCA installation directory", { exact: true }).fill("/opt/orca611");
    await controls.getByLabel("ORCA WSL distribution", { exact: true }).fill("Ubuntu");
    await controls.getByRole("button", { name: "Use this installation", exact: true }).click();
    await wait(() => nativeRequests.some(request => request.toolchain_id === "custom-orca"));
    await nativeSelect.waitFor();
    assert.deepEqual(installations[1], { directory: "/opt/orca611", distro: "Ubuntu" });
    const installationSettings = controls.getByText("ORCA installation settings", { exact: true });
    if (!await installationSettings.evaluate(node => node.parentElement.hasAttribute("open"))) await installationSettings.click();
    const installation = controls.getByLabel("Saved wavefunction ORCA installation", { exact: true });
    await installation.waitFor();
    assert.equal(await installation.inputValue(), "custom-orca");
    await nativeSelect.selectOption("saved-total-0");
    if (!await controls.getByText("Source details", { exact: true }).evaluate(node => node.parentElement.hasAttribute("open"))) await controls.getByText("Source details", { exact: true }).click();
    failNative = true;
    await controls.getByRole("button", { name: "Refresh source availability", exact: true }).click();
    await controls.getByText("The saved orbital file could not be read; select its matching ORCA version.", { exact: true }).waitFor();
    assert.equal(await controls.getByLabel("Generated field property", { exact: true }).count(), 0, "failed extraction does not keep a previous source eligible");
    await controls.getByRole("button", { name: "Retry source reading", exact: true }).click();
    await nativeSelect.waitFor(); await nativeSelect.selectOption("saved-total-0");
    await controls.getByText("ORCA installation settings", { exact: true }).click();
    await page.screenshot({ path: path.join(output, "generation-saved-wavefunction.png"), fullPage: true });
    await page.getByRole("button", { name: "Clear fixture job", exact: true }).click();
    await controls.getByText(/Select a parsed calculation/).waitFor();
    assert.equal(await workspace.getByRole("button", { name: "Generate from output", exact: true }).getAttribute("aria-pressed"), "true", "clearing the job does not force a different source mode");
    await page.getByRole("button", { name: "New empty fixture workspace", exact: true }).click();
    await wait(async () => await workspace.getByRole("button", { name: "Import CUBE", exact: true }).getAttribute("aria-pressed") === "true");
    assert.deepEqual(errors, []);
    console.log("PASS: automatic unique/ambiguous printed and saved choices without implicit calculation; printed and saved source routes, exact native record/property selection, automatic ORCA matching and explicit installation override, extraction loading/error/retry and stale-response exclusion, natural-orbital spin exclusion; unavailable-source guidance, shared grid/progress/cancellation, stale-job cleanup, ORCA indices and preserved selection.");
  } finally { await browser.close(); await server.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
