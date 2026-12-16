// Actual-backend interaction regression, with delayed section responses.
// The affine grids are software fixtures, not molecular calculation results.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "../../..");
const output = path.join(root, "output/playwright/volume-section-scrub");
const url = process.env.WORKBENCH_VOLUME_URL || "http://127.0.0.1:8768/";
const n = 41, origin = -5, step = .25;
const affine = (x, y, z, shift = 0) => 2 * x - 3 * y + z + shift;
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

function cube(shift) {
  const values = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) values.push(affine(origin + i * step, origin + j * step, origin + k * step, shift));
  return ["Section scrubbing software fixture; not a calculation", `f=2x-3y+z+${shift}; Angstrom coordinates`,
    `3 ${origin} ${origin} ${origin}`, `-${n} ${step} 0 0`, `-${n} 0 ${step} 0`, `-${n} 0 0 ${step}`,
    "6 6 0 0 0", "1 1 1 0 0", "1 1 0 1 0", values.join(" "), ""].join("\n");
}

async function download(page, action) {
  const pending = page.waitForEvent("download", { timeout: 30000 });
  await action();
  const item = await pending, stream = await item.createReadStream(), chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return Buffer.concat(chunks);
}

async function run(browser) {
  fs.mkdirSync(output, { recursive: true });
  const context = await browser.newContext({ viewport: { width: 1280, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage(), errors = [], requests = [];
  let delayMs = 150, inFlight = 0, maxInFlight = 0;
  async function waitForRequest(after) {
    const deadline = Date.now() + 10000;
    while (requests.length === after && Date.now() < deadline) await pause(10);
    assert.ok(requests.length > after, "the intended uncached plane starts a backend request");
  }
  const jobs = [{ id: "section-scrub", batch_id: "fixture", name: "section-software-fixture.out", path: "/fixture/section-software-fixture.out", status: "parsed", warnings: [], output_paths: [] }];
  const report = { status: "running", url, fixture: "Two affine software fields; no electronic-structure calculation", checks: {} };
  page.on("pageerror", error => errors.push(String(error)));
  await page.route("**/api/**", async route => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    if (/\/api\/volumes\/[^/]+\/(slice|section)$/.test(pathname)) {
      const record = { pathname, body: request.postDataJSON(), started: Date.now(), delay_ms: delayMs };
      requests.push(record);
      inFlight++; maxInFlight = Math.max(maxInFlight, inFlight);
      try {
        const response = await route.fetch();
        record.fetched = Date.now();
        record.status = response.status();
        if (response.ok()) record.response = await response.json();
        record.body_read = Date.now();
        await pause(record.delay_ms);
        record.fulfill_started = Date.now();
        await route.fulfill({ response });
        record.completed = Date.now();
      } catch (error) {
        // A changed source or invalid plane may deliberately cancel this route.
        record.cancelled = String(error);
      } finally { inFlight--; }
      return;
    }
    if (pathname.startsWith("/api/volumes")) return route.continue();
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Section scrubbing regression", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/renderers/geometry") body = { renderers: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(job => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = { id: "fixture", status: "finished", jobs };
    else if (/\/properties$/.test(pathname)) body = { property_keys: [], properties: {} };
    else if (/\/provenance$/.test(pathname)) body = { text: "Synthetic software fixture", warnings: [] };
    else if (/\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else return route.continue();
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });

  try {
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Densities", exact: true }).click();
    const workspace = page.locator(".volume-workspace"), view = workspace.locator(".volume-2d-view"), plot = workspace.locator("#volumeSlicePlot");
    async function loadField(label, shift) {
      await workspace.getByRole("tab", { name: "Sources", exact: true }).click();
      await workspace.getByRole("button", { name: "Import CUBE", exact: true }).click();
      await workspace.getByLabel("Imported field type", { exact: true }).selectOption("unknown");
      await workspace.getByLabel("Imported field units", { exact: true }).fill("fixture units");
      await workspace.getByLabel("Imported field label", { exact: true }).fill(label);
      const loading = page.waitForResponse(response => new URL(response.url()).pathname === "/api/volumes/load");
      await workspace.locator('input[type="file"]').setInputFiles({ name: `${label}.cube`, mimeType: "text/plain", buffer: Buffer.from(cube(shift)) });
      const loaded = await loading;
      assert.equal(loaded.status(), 200, await loaded.text());
      const metadata = await loaded.json();
      await page.waitForFunction(id => document.querySelector('[aria-label="Active density field"]')?.value === id, metadata.id);
      return metadata;
    }
    const fieldB = await loadField("Affine B +100 software fixture", 100);
    const fieldA = await loadField("Affine A software fixture", 0);
    await workspace.getByRole("tab", { name: "Section", exact: true }).click();
    await plot.waitFor();
    const slider = workspace.getByLabel("Density slice index", { exact: true });
    async function setIndex(index) {
      await slider.evaluate((input, value) => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(value));
        input.dispatchEvent(new Event("input", { bubbles: true }));
      }, index);
    }
    async function settled(index) {
      await page.waitForFunction(index => {
        const view = document.querySelector(".volume-2d-view"), plot = document.querySelector("#volumeSlicePlot");
        return view?.getAttribute("data-section-index") === String(index) && view.getAttribute("aria-busy") === "false" && plot?.getBoundingClientRect().width > 0;
      }, index);
    }
    const exports = ["Section PNG", "Section SVG", "Section data CSV", "Save view settings"];
    async function assertExportState(disabled) {
      for (const name of exports) assert.equal(await workspace.getByRole("button", { name, exact: true }).isDisabled(), disabled, `${name} ${disabled ? "cannot" : "can"} export the current plane`);
    }
    await settled(20);
    await workspace.getByRole("button", { name: "Zoom section in", exact: true }).click();
    const zoom = await plot.getAttribute("data-zoom");

    // Probe each animation frame while events continue faster than responses.
    // A trailing debounce would produce no intermediate planes and fail this.
    const beforeScrub = requests.length;
    maxInFlight = inFlight;
    await page.evaluate(() => {
      window.__sectionScrubFrames = [];
      window.__sectionScrubRecording = true;
      const observe = () => {
        if (!window.__sectionScrubRecording) return;
        const view = document.querySelector(".volume-2d-view"), plot = document.querySelector("#volumeSlicePlot"), box = plot?.getBoundingClientRect();
        const styles = plot ? getComputedStyle(plot) : null;
        const button = [...document.querySelectorAll(".volume-export-bar button")].find(node => node.textContent === "Section data CSV");
        window.__sectionScrubFrames.push({ time: performance.now(), index: view?.getAttribute("data-section-index"), busy: view?.getAttribute("aria-busy"),
          heading: view?.querySelector(".volume-viewport-heading")?.textContent, plotText: plot?.textContent,
          visible: Boolean(box?.width && box?.height && styles?.visibility !== "hidden" && !plot.closest("[hidden]")),
          width: box?.width, height: box?.height, exportDisabled: button?.disabled });
        requestAnimationFrame(observe);
      };
      requestAnimationFrame(observe);
    });
    // A few continuous sweeps outlast cold-start/network outliers while still
    // submitting targets faster than either debounce or delayed responses.
    const sequence = [...Array.from({ length: 120 }, (_, index) => index % 40), 40];
    const streamTimes = await slider.evaluate(async (input, sequence) => {
      const start = performance.now();
      for (const value of sequence) {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(value));
        input.dispatchEvent(new Event("input", { bubbles: true }));
        await new Promise(resolve => setTimeout(resolve, 30));
      }
      return { start, end: performance.now() };
    }, sequence);
    await settled(40);
    const frames = await page.evaluate(() => { window.__sectionScrubRecording = false; return window.__sectionScrubFrames; });
    const during = frames.filter(frame => frame.time >= streamTimes.start && frame.time < streamTimes.end);
    assert.ok(during.length >= 15, "the sustained gesture was observed over multiple displayed frames");
    assert.ok(during.every(frame => frame.visible), "the existing section never blanks during slider movement");
    const displayed = [...new Set(during.map(frame => Number(frame.index)))];
    const intermediate = displayed.filter(index => index !== 20 && index !== 40);
    assert.ok(intermediate.length >= 2, `at least two intermediate planes display while the slider is moving: ${displayed}`);
    assert.ok(during.some(frame => frame.busy === "true"), "the pending state is visible during delayed requests");
    assert.ok(during.filter(frame => frame.busy === "true").every(frame => frame.exportDisabled), "export stays disabled while the slider target is ahead of the shown data");
    for (const frame of during) {
      const expectedLabel = `z = ${origin + Number(frame.index) * step} Å`;
      assert.ok(frame.heading?.includes(expectedLabel), `viewport heading describes the displayed plane: ${frame.heading} vs ${expectedLabel}`);
      assert.ok(frame.plotText?.includes(expectedLabel), "plot annotation and viewport heading describe the same samples");
    }
    for (const dimension of ["width", "height"]) assert.ok(Math.max(...during.map(frame => frame[dimension])) - Math.min(...during.map(frame => frame[dimension])) < 2, `plot ${dimension} does not jump while loading`);
    assert.equal(await plot.getAttribute("data-zoom"), zoom, "the section's zoom survives the gesture");
    assert.equal(maxInFlight, 1, "only one section request runs at a time");
    const scrubRequests = requests.slice(beforeScrub);
    assert.ok(scrubRequests.length < sequence.length / 2, `intermediate targets are coalesced instead of queueing every event (${scrubRequests.length}/${sequence.length})`);
    assert.ok(scrubRequests.every(request => !request.cancelled), "rapid movement does not create an abort/restart storm");
    await assertExportState(false);
    report.checks.scrub = { input_count: sequence.length, observed_frames: during.length, displayed_indices: displayed, intermediate_planes: intermediate.length,
      request_indices: scrubRequests.map(request => request.body.index), max_in_flight: maxInFlight, latency_ms: delayMs, zoom_retained: zoom, no_blank_frames: true, stable_geometry: true };

    const finalData = requests.findLast(request => request.pathname.includes(fieldA.id) && request.body.index === 40)?.response;
    assert.ok(finalData, "the final exact slider target was sampled by the backend");
    assert.equal(finalData.index, 40); assert.equal(finalData.axis, 2);
    assert.ok(finalData.corners_angstrom.every(point => Math.abs(point[2] - 5) < 1e-12));
    const csv = (await download(page, () => workspace.getByRole("button", { name: "Section data CSV", exact: true }).click())).toString("utf8");
    const rows = csv.trim().split(/\r?\n/);
    assert.equal(rows.length, n * n + 1);
    for (const row of rows.slice(1)) {
      const values = row.split(",").slice(0, 6).map(Number);
      assert.ok(Math.abs(values[4] - 5) < 1e-12, "exported coordinates belong to the final z=5 plane");
      assert.ok(Math.abs(values[5] - affine(...values.slice(2, 5))) < 2e-11, "exported raw values remain exact after scrubbing");
    }
    const settings = JSON.parse((await download(page, () => workspace.getByRole("button", { name: "Save view settings", exact: true }).click())).toString("utf8"));
    assert.equal(settings.slice.index, 40); assert.equal(settings.slice.axis, 2);
    assert.deepEqual(settings.slice.definition.body, { axis: 2, index: 40 });
    report.checks.final_plane = { index: 40, axis: 2, z_angstrom: 5, verified_csv_samples: rows.length - 1, view_settings: "coherent" };

    // Revisit an actually shown plane, rather than merely a target skipped by
    // coalescing. It must not wait for the artificial backend latency again.
    const cached = intermediate.at(-1), beforeCache = requests.length;
    const cacheTiming = await slider.evaluate(async (input, index) => {
      const start = performance.now();
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(index));
      input.dispatchEvent(new Event("input", { bubbles: true }));
      for (let i = 0; i < 4; i++) {
        await new Promise(resolve => requestAnimationFrame(resolve));
        const view = document.querySelector(".volume-2d-view");
        if (view?.getAttribute("data-section-index") === String(index) && view.getAttribute("aria-busy") === "false") return { ready: true, frames: i + 1, elapsed_ms: performance.now() - start };
      }
      return { ready: false, elapsed_ms: performance.now() - start };
    }, cached);
    assert.ok(cacheTiming.ready, "a cached revisit becomes ready within four animation frames");
    assert.equal(requests.length, beforeCache, "revisiting a retained section makes no backend request");
    await assertExportState(false);
    report.checks.cache = { index: cached, no_request: true, ...cacheTiming };

    // A late uncached result cannot overwrite a newer cached selection.
    delayMs = 400;
    const uncached = sequence.find(index => !requests.some(request => request.pathname.includes(fieldA.id) && request.body.index === index));
    assert.ok(Number.isInteger(uncached));
    const beforeLate = requests.length;
    await setIndex(uncached);
    await page.waitForFunction(() => document.querySelector(".volume-2d-view")?.getAttribute("aria-busy") === "true");
    await waitForRequest(beforeLate);
    await setIndex(cached);
    await settled(cached);
    await pause(500);
    assert.equal(await view.getAttribute("data-section-index"), String(cached), "late uncached response cannot replace a newer cached plane");
    await assertExportState(false);
    report.checks.late_cache_selection = "preserved";

    // Invalidation while a physical-plane response is pending must not publish
    // that old plane as if it satisfied a now-invalid normal.
    const beforeInvalid = requests.length;
    await workspace.getByLabel("Section placement", { exact: true }).selectOption("custom");
    await waitForRequest(beforeInvalid);
    await workspace.getByLabel("Plane normal z", { exact: true }).fill("0");
    await workspace.getByRole("alert").filter({ hasText: /nonzero/i }).waitFor();
    await pause(500);
    assert.equal(await plot.isVisible(), false, "a late response cannot revive a section with an invalid normal");
    await assertExportState(true);
    report.checks.invalid_plane = "late response ignored; plot hidden and exports disabled";

    // A source switch is a separate identity boundary even for equal grids.
    await workspace.getByLabel("Section placement", { exact: true }).selectOption("grid");
    await settled(cached);
    const neverLoaded = sequence.find(index => !requests.some(request => request.pathname.includes(fieldA.id) && request.body.index === index));
    assert.ok(Number.isInteger(neverLoaded));
    const beforeSource = requests.length;
    await setIndex(neverLoaded);
    await waitForRequest(beforeSource);
    await workspace.getByLabel("Active density field", { exact: true }).selectOption(fieldB.id);
    await settled(20);
    await pause(500);
    assert.match(await plot.getAttribute("aria-label"), /Affine B \+100/, "the new field supplies the plot identity");
    assert.equal(await view.getAttribute("data-section-index"), "20");
    const sourceCsv = (await download(page, () => workspace.getByRole("button", { name: "Section data CSV", exact: true }).click())).toString("utf8");
    for (const row of sourceCsv.trim().split(/\r?\n/).slice(1)) {
      const values = row.split(",").slice(0, 6).map(Number);
      assert.ok(Math.abs(values[4]) < 1e-12);
      assert.ok(Math.abs(values[5] - affine(...values.slice(2, 5), 100)) < 2e-11, "source-switch export contains only the new field's samples");
    }
    await assertExportState(false);
    report.checks.source_switch = { old_field: fieldA.id, new_field: fieldB.id, exact_new_samples: true, stale_response_ignored: true };
    assert.deepEqual(errors, [], "no unhandled browser errors");
    report.status = "passed";
    console.log("PASS: delayed rapid section scrubbing keeps the plot visible, shows intermediate planes, bounds requests, preserves zoom and labels, exports exact final samples, reuses cache and rejects stale invalid/source responses.");
  } catch (error) {
    report.status = "failed"; report.error = String(error); report.browser_errors = errors;
    await page.screenshot({ path: path.join(output, "failure.png"), fullPage: true }).catch(() => {});
    throw error;
  } finally {
    report.requests = requests.map(({ response, ...request }) => request);
    fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
  try { await run(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
