// Default excited-state interface and actual downloaded transition data.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright");
async function main() {
  let server;
  let browser;
  try {
    let url = process.env.WORKBENCH_URL || process.env.WORKBENCH_BASE_URL;
    if (!url) {
      const { createServer } = await import("vite");
      server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
      await server.listen();
      url = `http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    browser = await chromium.launch({ channel: "msedge", headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
    const errors = [];
    page.on("pageerror", error => errors.push(String(error)));
    const cmo = (nbo, label) => ({ mo_index: nbo, nbo_mo_index: nbo, orca_orbital_index: nbo - 1, nbo_contributions: [{ character_label: label, approx_percent: 95 }] });
    const retainedPath = process.argv[2];
    const properties = retainedPath ? JSON.parse(fs.readFileSync(retainedPath, "utf8")) : {
      tddft: { final_excited_state_block: { method: "TDDFT", manifold: "SINGLET", states: [
        { state: 1, energy_eV: 3, oscillator_strength: 0.2, transitions: [
          { from_index: 0, from_spin: "a", to_index: 1, to_spin: "a", weight: 0.7, coefficient: 0.83 },
          { from_index: 0, from_spin: "b", to_index: 1, to_spin: "b", weight: 0.3, coefficient: 0.55 }
        ] }
      ] } },
      nbo: { nbo_block_index: 2, density_kind: "unrelaxed", root: 1,
        alpha_spin: { cmo_analysis: [cmo(1, "alpha-donor"), cmo(2, "alpha-acceptor"), cmo(3, "WRONG-OFFSET")] },
        beta_spin: { cmo_analysis: [cmo(1, "beta-donor"), cmo(2, "beta-acceptor")] }
      }
    };
    const job = { id: "cmo-fixture", batch_id: "fixture", name: "cmo-fixture.out", path: "/fixture/cmo-fixture.out", status: "parsed", warnings: [], output_paths: [] };
    const batch = { id: "fixture", status: "finished", jobs: [job] };
    await page.route("**/api/**", async route => {
      const pathname = new URL(route.request().url()).pathname;
      let body;
      if (pathname === "/api/health") body = { ok: true, name: "CMO fixture", version: "test" };
      else if (pathname === "/api/plugin-options") body = { options: [] };
      else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
      else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
      else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
      else if (pathname.endsWith("/provenance")) body = { text: "Synthetic CMO fixture", warnings: [] };
      else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
      else throw new Error(`Unexpected fixture request: ${pathname}`);
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    });
    await page.goto(url);
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Excited states", exact: true }).click();
    const panel = page.locator(".excited-composition-panel");
    const rows = panel.locator(".excited-transition-row");
    if (retainedPath) {
      assert.ok(await rows.count() > 0);
      assert.match(await panel.innerText(), /NBO CMO \d+/);
      for (const row of await rows.all()) {
        for (const side of ["from", "to"]) {
          const title = await row.locator(`.excited-cmo-${side}`).getAttribute("title");
          const pair = /ORCA (\d+)[ab]? = NBO CMO (\d+)/.exec(title || "");
          if (pair) assert.equal(Number(pair[2]), Number(pair[1]) + 1);
        }
      }
      const folder = path.resolve(__dirname, "../../../output/playwright");
      fs.mkdirSync(folder, { recursive: true });
      await panel.screenshot({ path: path.join(folder, "excited-cmo-retained.png") });
      await page.getByRole("button", { name: "NBO", exact: true }).click();
      const coordinates = page.getByLabel("NBO coordinates", { exact: true });
      if (await coordinates.inputValue() === "") await coordinates.selectOption({ index: 1 });
      const molecular = page.locator(".nbo-map-panel");
      assert.ok(await molecular.locator(".molecule-atom-core").count() > 10);
      assert.equal(await molecular.locator(".molecule-annotation").count(), 0);
      assert.equal(await page.getByLabel("Atom property", { exact: true }).inputValue(), "element");
      await molecular.screenshot({ path: path.join(folder, "nbo-retained-default-viewer.png") });
      const orbitalTable = page.locator(".table-preview").filter({ has: page.getByRole("heading", { name: "Localized NBO orbitals", exact: true }) });
      await orbitalTable.getByRole("button", { name: "Inspect NBO", exact: true }).first().click();
      assert.equal(await molecular.locator(".molecule-annotation").count(), 1);
      await molecular.screenshot({ path: path.join(folder, "nbo-retained-selected.png") });
      assert.deepEqual(errors, []);
      console.log("Retained parser payload UI passed: visible ORCA/NBO index pairs, shared default molecular viewer, explicit geometry and selected orbital annotation.");
      return;
    }
    assert.equal(await rows.count(), 2);
    assert.match(await rows.nth(0).innerText(), /0a -> 1a/);
    assert.match(await rows.nth(0).innerText(), /alpha-donor.*NBO CMO 1a/s);
    assert.match(await rows.nth(0).innerText(), /alpha-acceptor.*NBO CMO 2a/s);
    assert.match(await rows.nth(1).innerText(), /beta-donor.*NBO CMO 1b/s);
    assert.match(await rows.nth(1).innerText(), /beta-acceptor.*NBO CMO 2b/s);
    assert.ok(!(await panel.innerText()).includes("WRONG-OFFSET"));
    assert.match(await rows.nth(0).locator(".excited-cmo-from").getAttribute("title"), /ORCA 0a = NBO CMO 1a; nbo.alpha_spin.cmo_analysis, block 2/);
    const pending = page.waitForEvent("download");
    await panel.getByRole("button", { name: "Export all transitions", exact: true }).click();
    const stream = await (await pending).createReadStream();
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    const csv = Buffer.concat(chunks).toString("utf8");
    assert.equal(csv.trim().split(/\r?\n/).length, 3);
    for (const text of ["from_orca_index", "from_nbo_cmo_index", "to_nbo_character", "from_cmo_source", "alpha-donor", "beta-acceptor", "nbo.alpha_spin.cmo_analysis", "nbo.beta_spin.cmo_analysis"]) assert.ok(csv.includes(text), text);
    assert.deepEqual(errors, []);
    console.log("Default excited-state CMO browser passed: MO zero, separate alpha/beta character, visible 1-based counterpart, source details, and complete downloaded CSV.");
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
