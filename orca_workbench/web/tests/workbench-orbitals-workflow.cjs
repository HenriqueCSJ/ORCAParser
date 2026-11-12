// Linked orbital-source/row/ladder regressions against a synthetic API, with real downloads.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function downloadText(page, action) {
  const pending = page.waitForEvent("download");
  await action();
  const download = await pending;
  const stream = await download.createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

async function main() {
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  const alpha = Array.from({ length: 120 }, (_, index) => ({
    index, energy_eV: -12 + index / 5, occupation: index < 60 ? 1 : 0,
    note: index === 119 ? "last-orbital-marker" : "ordinary orbital"
  }));
  const properties = { orbital_energies: { blocks: [
    { block_index: 0, method: "SCF", alpha_orbitals: alpha },
    { block_index: 1, method: "SCF", alpha_orbitals: alpha.slice(0, 8).map(row => ({ ...row, energy_eV: row.energy_eV - 1 })) },
    { block_index: 2, method: "SCF", beta_orbitals: [
      { index: 0, energy_eV: -6, occupation: 1 },
      { index: 1, energy_eV: -2, occupation: null },
      { index: 2, energy_eV: 1, occupation: 0 },
      { index: 3, energy_eV: null, occupation: 0 }
    ] }
  ] } };
  const job = { id: "orbital-fixture", batch_id: "fixture", name: "orbital-fixture.out", path: "/fixture/orbital-fixture.out", status: "parsed", warnings: [], output_paths: ["fixture.eldens.cube", "fixture.esp.cube"] };
  const batch = { id: "fixture", status: "finished", jobs: [job] };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Orbital fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: [] };
    else if (pathname === "/api/sample-files") body = { files: [{ ...job, parent: "/fixture" }] };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (pathname.endsWith("/properties")) body = { property_keys: Object.keys(properties), properties };
    else if (pathname.endsWith("/provenance")) body = { text: "Synthetic orbital fixture; no calculation", warnings: [] };
    else if (pathname.endsWith("/snapshots")) body = { snapshots: {} };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  try {
    await page.goto(process.env.WORKBENCH_URL || "http://127.0.0.1:8766/");
    await page.getByRole("button", { name: "Load samples", exact: true }).click();
    await page.getByRole("button", { name: "Orbitals", exact: true }).click();
    const workspace = page.locator(".orbitals-workspace");
    const sourceSelect = page.getByLabel("Orbital source / block", { exact: true });
    await sourceSelect.waitFor();
    const options = await sourceSelect.locator("option").evaluateAll(rows => rows.map(row => ({ value: row.value, label: row.textContent })));
    assert.equal(options.length, 3, "Every nested repeated orbital table must be selectable");
    const source0 = options.find(row => row.label.includes("block_index=0")).value;
    const source1 = options.find(row => row.label.includes("block_index=1")).value;
    const source2 = options.find(row => row.label.includes("block_index=2")).value;
    await sourceSelect.selectOption(source0);
    assert.equal(await workspace.locator(".orbital-channel-label").first().textContent(), "Alpha spin");
    assert.ok((await workspace.innerText()).includes("Only alpha spin is present"));
    const table = workspace.locator(".table-preview");
    await table.getByRole("textbox", { name: "Search Orbital rows", exact: true }).fill("last-orbital-marker");
    await table.getByRole("button", { name: "Inspect orbital", exact: true }).click();
    assert.ok((await workspace.locator('[role="status"]').innerText()).includes("MO 119"));
    assert.equal(await workspace.locator('.orbital-group[aria-pressed="true"]').count(), 1, "A table selection must appear on the ladder even outside the original window");
    assert.equal(await workspace.locator(".gap-pointer").count(), 0, "Do not draw an off-window frontier gap inside an arbitrary-orbital view");
    const selected = JSON.parse(await downloadText(page, () => workspace.getByRole("button", { name: "Export selected orbital", exact: true }).click()));
    assert.equal(selected.row.printed_orbital_index, 119);
    assert.equal(selected.row.source_context.block_index, 0);
    assert.equal(selected.surface_association.selectedOrbitalVerified, false);
    const completeCsv = await downloadText(page, () => table.getByRole("button", { name: "Export table", exact: true }).click());
    assert.equal(completeCsv.trim().split(/\r?\n/).length, 121, "Complete table export ignores search/paging and preserves all orbitals");
    await sourceSelect.selectOption(source1);
    assert.equal(await page.getByLabel("Inspect orbital", { exact: true }).inputValue(), "", "A different source does not inherit a same-index orbital");
    await sourceSelect.selectOption(source0);
    assert.ok((await workspace.locator('[role="status"]').innerText()).includes("MO 119"), "Returning to a source restores its own orbital selection");
    await page.getByRole("button", { name: "Overview", exact: true }).click();
    await page.getByRole("button", { name: "Orbitals", exact: true }).click();
    assert.ok((await workspace.locator('[role="status"]').innerText()).includes("MO 119"), "Module navigation preserves source and orbital selection");
    await sourceSelect.selectOption(source2);
    assert.equal(await workspace.locator(".orbital-channel-label").first().textContent(), "Beta spin");
    assert.ok((await workspace.innerText()).includes("Occupation is not reported for 1 orbital"));
    assert.equal(await workspace.locator(".gap-pointer").count(), 0, "Missing occupation must not become a virtual orbital or a gap");
    await workspace.locator(".orbital-group").first().press("Enter");
    assert.equal(await table.locator('tbody tr[data-selected="true"]').count(), 1, "Keyboard ladder selection must select the matching source row");
    await page.getByLabel("Inspect orbital", { exact: true }).selectOption({ label: "MO 3 · beta · energy not reported · occ 0" });
    assert.ok((await workspace.locator('[role="status"]').innerText()).includes("no reported orbital energy"));
    await workspace.locator(".module-audit-details > summary").click();
    const handoff = JSON.parse(await downloadText(page, () => workspace.getByRole("button", { name: "Export viewer handoff", exact: true }).click()));
    assert.equal(handoff.rows.find(row => row.key === "mo-natural-cube").status, "blocked", "An unrelated density cube cannot establish selected-MO readiness");
    assert.equal(handoff.association.selectedOrbitalVerified, false);
    assert.deepEqual(errors, []);
    console.log("Orbital workflow passed: repeated blocks, complete table download, linked selection, retained navigation, unknown occupations/energy, lone spin and unrelated volume.");
  } finally {
    await context.close();
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
