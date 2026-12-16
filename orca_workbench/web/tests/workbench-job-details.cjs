// Focused state regressions: synthetic API metadata only, no exports or screenshots.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

async function waitUntil(predicate, message) {
  const deadline = Date.now() + 10000;
  while (!predicate()) {
    if (Date.now() >= deadline) throw new Error(message);
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

async function fixture(browser, url, { delayedJob, delayedKind = "properties", failDelayed = false, polling = false, opening = false, clock = false } = {}) {
  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  const aborted = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  page.on("requestfailed", (request) => aborted.push(new URL(request.url()).pathname));
  const gate = deferred();
  const requests = { polls: 0, a: 0, b: 0 };
  const state = { complete: false, failPoll: false, failDetails: failDelayed };
  const jobs = ["a", "b"].map((id) => ({
    id, batch_id: "fixture", name: `${id}.out`, path: `/fixture/${id}.out`,
    status: polling && id === "b" ? "queued" : "parsed", warnings: [], output_paths: []
  }));
  const batch = () => ({
    id: "fixture", status: opening ? (state.complete ? "finished" : "running") : polling && requests.polls < 2 ? "running" : "finished",
    jobs: opening ? jobs.map((job) => ({ ...job, status: state.complete ? "parsed" : job.id === "a" ? "running" : "queued",
      progress: { stage: state.complete ? "finished" : "parsing", message: "Reading output and extracting calculation data", elapsed_seconds: 65 }
    })) : jobs
  });
  await page.route("**/api/**", async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: jobs.map((job) => ({ ...job, parent: "/fixture" })) };
    else if (pathname === "/api/batches") body = batch();
    else if (pathname === "/api/batches/fixture") {
      requests.polls += 1;
      if (state.failPoll) {
        await route.fulfill({ status: 503, body: "Temporary connection failure" });
        return;
      }
      body = batch();
    } else {
      const match = pathname.match(/^\/api\/jobs\/(a|b)\/(properties|provenance|snapshots)$/);
      assert.ok(match, `Unexpected API request: ${pathname}`);
      const [, id, kind] = match;
      if (kind === "properties") requests[id] += 1;
      if (id === delayedJob && kind === delayedKind) {
        await gate.promise;
        if (state.failDetails) {
          await route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ detail: "fixture details failure" }) });
          return;
        }
      }
      if (kind === "properties") {
        body = { property_keys: [`fixture_${id}`], properties: { [`fixture_${id}`]: { value: id } } };
      } else if (kind === "provenance") body = { text: `fixture ${id}`, warnings: [] };
      else body = { snapshots: { fixture: id } };
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  if (clock) await page.clock.install();
  await page.goto(url);
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await page.locator(".job-row").first().waitFor();
  return { context, page, gate, requests, errors, state, aborted };
}

async function openInspector(page) {
  await page.locator(".inspector-toggle").click();
  await page.locator(".inspector-panel").waitFor();
}

async function selectJob(page, id) {
  await page.locator(".job-row").filter({ has: page.locator(".job-name", { hasText: `${id}.out` }) }).click();
}

async function flushRender(page) {
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

async function run(browser, url) {
  for (const failDelayed of [false, true]) {
    const test = await fixture(browser, url, { delayedJob: "a", delayedKind: "provenance", failDelayed });
    try {
      await openInspector(test.page);
      await test.page.locator('.property-toggle-list button[title="fixture_a"]').waitFor();
      assert.equal(await test.page.locator(".opening-progress").count(), 0, "Supporting data cannot gate scientific results");
      await test.page.getByRole("button", { name: "Close inspector", exact: true }).click();
      await selectJob(test.page, "b");
      await openInspector(test.page);
      await test.page.locator('.property-toggle-list button[title="fixture_b"]').waitFor();
      test.gate.resolve();
      await waitUntil(() => test.aborted.includes("/api/jobs/a/provenance"), "Old supporting request was not aborted");
      await flushRender(test.page);
      assert.equal(await test.page.getByRole("button", { name: "Retry supporting details", exact: true }).count(), 0);
      assert.equal(await test.page.locator('.property-toggle-list button[title="fixture_b"]').count(), 1);
      assert.deepEqual(test.errors, []);
    } finally { test.gate.resolve(); await test.context.close(); }
  }
  const supportingFailure = await fixture(browser, url, { delayedJob: "a", delayedKind: "provenance", failDelayed: true });
  try {
    const { page, gate, requests, state } = supportingFailure;
    await openInspector(page);
    await page.locator('.property-toggle-list button[title="fixture_a"]').waitFor();
    gate.resolve();
    const retry = page.getByRole("button", { name: "Retry supporting details", exact: true });
    await retry.waitFor();
    assert.equal(await page.locator(".opening-progress").count(), 0);
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    state.failDetails = false;
    await retry.click();
    await retry.waitFor({ state: "detached" });
    assert.equal(requests.a, 1, "Supporting retry must not refetch the large properties payload");
    await openInspector(page);
    assert.equal(await page.locator('.property-toggle-list button[title="fixture_a"]').count(), 1);
    assert.deepEqual(supportingFailure.errors, []);
  } finally { supportingFailure.gate.resolve(); await supportingFailure.context.close(); }
  for (const failDelayed of [false, true]) {
    const test = await fixture(browser, url, { delayedJob: "a", failDelayed });
    try {
      await waitUntil(() => test.requests.a === 1, "A detail request was not issued");
      await selectJob(test.page, "b");
      await openInspector(test.page);
      await test.page.locator('.property-toggle-list button[title="fixture_b"]').waitFor();
      test.gate.resolve();
      await waitUntil(() => test.aborted.includes("/api/jobs/a/properties"), "Previous job's large request was not aborted");
      await flushRender(test.page);
      assert.equal(await test.page.locator('.property-toggle-list button[title="fixture_b"]').count(), 1);
      assert.equal(await test.page.locator('.property-toggle-list button[title="fixture_a"]').count(), 0);
      assert.ok(!(await test.page.locator("body").innerText()).includes("fixture details failure"));
      assert.deepEqual(test.errors, []);
    } finally {
      test.gate.resolve();
      await test.context.close();
    }
  }

  const failedSelection = await fixture(browser, url, { delayedJob: "b", failDelayed: true });
  try {
    const { page, requests, gate } = failedSelection;
    await openInspector(page);
    await page.locator('.property-toggle-list button[title="fixture_a"]').waitFor();
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    await selectJob(page, "b");
    await waitUntil(() => requests.b === 1, "B detail request was not issued");
    await page.getByRole("region", { name: "Output opening progress" }).filter({ hasText: "Loading results into the Workbench" }).waitFor();
    await openInspector(page);
    assert.equal(await page.locator(".property-toggle-list button").count(), 0);
    gate.resolve();
    await page.locator(".message-bar").filter({ hasText: "fixture details failure" }).waitFor();
    assert.equal(await page.locator(".opening-progress").count(), 0, "Failed detail load must stop the loading indicator");
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    failedSelection.state.failDetails = false;
    await page.getByRole("button", { name: "Retry loading results", exact: true }).click();
    await openInspector(page);
    await page.locator('.property-toggle-list button[title="fixture_b"]').waitFor();
    assert.equal(requests.b, 2, "Retry should reload selected job details");
    assert.deepEqual(failedSelection.errors, []);
  } finally {
    failedSelection.gate.resolve();
    await failedSelection.context.close();
  }

  const polled = await fixture(browser, url, { polling: true });
  try {
    const { page, requests } = polled;
    await openInspector(page);
    await page.locator('.property-toggle-list button[title="fixture_a"]').waitFor();
    const checkbox = page.locator(".property-toggle-list input[type=checkbox]");
    await checkbox.uncheck();
    await waitUntil(() => requests.polls >= 2, "Batch was not polled twice");
    await flushRender(page);
    assert.equal(requests.a, 1, "Same parsed job should not reload details on each poll");
    assert.equal(await checkbox.isChecked(), false, "Polling must preserve property visibility");
    await page.getByRole("button", { name: "Close inspector", exact: true }).click();
    await selectJob(page, "b");
    await openInspector(page);
    assert.equal(await page.locator(".property-toggle-list button").count(), 0);
    assert.deepEqual(polled.errors, []);
  } finally {
    await polled.context.close();
  }

  const opening = await fixture(browser, url, { opening: true, delayedJob: "a" });
  try {
    const { page, state, gate, requests } = opening;
    const progress = page.getByRole("region", { name: "Output opening progress" });
    await progress.filter({ hasText: "Reading output and extracting calculation data" }).waitFor();
    assert.ok((await progress.innerText()).includes("0 of 2 processed"));
    assert.ok((await progress.innerText()).includes("a.out"));
    const firstElapsed = await progress.locator(".opening-elapsed").innerText();
    await page.waitForFunction((previous) => document.querySelector(".opening-elapsed")?.textContent !== previous, firstElapsed);
    await page.getByRole("button", { name: "Home", exact: true }).click();
    assert.equal(await progress.isVisible(), true, "Progress must remain visible on Home");
    state.failPoll = true;
    await progress.filter({ hasText: "Reconnecting to the Workbench" }).waitFor();
    assert.equal(await progress.locator(".opening-elapsed").count(), 0, "Connection loss must not imply live backend progress");
    state.failPoll = false;
    await progress.filter({ hasText: "Reading output and extracting calculation data" }).waitFor();
    state.complete = true;
    await waitUntil(() => requests.a === 1, "Completed parse did not load details");
    await progress.filter({ hasText: "Loading results into the Workbench" }).waitFor();
    gate.resolve();
    await progress.waitFor({ state: "detached" });
    assert.deepEqual(opening.errors, []);
  } finally {
    opening.gate.resolve();
    await opening.context.close();
  }

  const timedOut = await fixture(browser, url, { delayedJob: "a", clock: true });
  try {
    await waitUntil(() => timedOut.requests.a === 1, "Detail request was not issued");
    await timedOut.page.clock.fastForward(120001);
    await timedOut.page.locator(".message-bar").filter({ hasText: "Loading results timed out" }).waitFor();
    assert.equal(await timedOut.page.locator(".opening-progress").count(), 0);
    timedOut.gate.resolve();
    await timedOut.page.getByRole("button", { name: "Retry loading results", exact: true }).click();
    await openInspector(timedOut.page);
    await timedOut.page.locator('.property-toggle-list button[title="fixture_a"]').waitFor();
    assert.deepEqual(timedOut.errors, []);
  } finally {
    timedOut.gate.resolve();
    await timedOut.context.close();
  }
}

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({
    root: path.resolve(__dirname, ".."), logLevel: "error",
    server: { host: "127.0.0.1", port: 0, open: false }
  });
  let browser;
  try {
    await server.listen();
    const port = server.httpServer.address().port;
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    await run(browser, `http://127.0.0.1:${port}/`);
    console.log("PASS: nonblocking supporting data and independent retry; stale primary/supporting success/error suppression; progress, timeout, selection, Home and reconnect.");
  } finally {
    if (browser) await browser.close();
    await server.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
