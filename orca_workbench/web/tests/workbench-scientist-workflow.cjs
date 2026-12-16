// Synthetic interaction regressions; downloaded plot bytes remain in Playwright's temporary context.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

function scientificFixture() {
  const transitions = Array.from({ length: 24 }, (_, index) => ({
    from_index: index, to_index: index + 24, weight: 1 / (index + 2), coefficient: 0.01 * (index + 1)
  }));
  const states = Array.from({ length: 180 }, (_, index) => ({
    state: index + 1, energy_eV: 1 + index / 100, multiplicity: index === 0 ? null : index === 1 ? 2 : index === 2 ? 3 : 1,
    oscillator_strength: 0.01, method: "TDDFT", manifold: "synthetic", energy_rank: index + 1,
    diagnostic_1: index, diagnostic_2: index, diagnostic_3: index, diagnostic_4: index,
    last_column: index === 179 ? "tail-row-only" : "ordinary-row",
    transitions, significant_transitions: transitions.slice(0, 1)
  }));
  const roots = Array.from({ length: 30 }, (_, root) => ({
    root, energy_Eh: -10 + root / 100, relative_energy_eV: root / 10,
    configurations: Array.from({ length: 20 }, (_, index) => ({ weight: 1 / (index + 2), occupation_string: `configuration-${index}`, configuration_index: index }))
  }));
  states[179].late_only = "last-only-column";
  states[179].transitions = transitions.map((row, index) => index === 23 ? { ...row, annotation: "nested-only-marker" } : row);
  const properties = {
    tddft: { summary: { final_method: "TDDFT", n_states: states.length }, final_excited_state_block: { method: "TDDFT", states } },
    mulliken: { atomic_charges: Array.from({ length: 12 }, (_, atom_index) => ({ atom_index, element: "C", charge: (atom_index - 6) / 20, spin_population: atom_index / 100 })) },
    loewdin: { atomic_charges: Array.from({ length: 12 }, (_, atom_index) => ({ atom_index, element: "C", charge: (atom_index - 6) / 22, spin_population: atom_index / 110 })) },
    density_analysis: { summary: {}, analyses: [], sidecar_files: [{ role: "spin_density_cube", file: "fixture.spin.cube", size_bytes: 2000 }] },
    epr: { hyperfine: { nuclei: Array.from({ length: 35 }, (_, index) => ({
      atom_index: index, element: "N", isotope: "14N",
      principal_components: { "A(Tot)": { values_MHz: [index + 1, -(index + 1) * 2, 0] } }
    })) } },
    casscf: {
      summary: { active_electrons: 2, active_orbitals: 2, convergence_status: "not_confirmed" },
      state_blocks: [{ block_index: 0, multiplicity: 1, roots }],
      ci_step: { blocks: [{ block_index: 0, multiplicity: 1, weight: 1, root_weights: roots.map(root => ({ root: root.root, weight: 1 / roots.length })) }] },
      population_analyses: Array.from({ length: 31 }, (_, index) => ({
        label: `density-pass-${index + 1}`, start_line: index * 10, end_line: index * 10 + 5,
        section_keys: ["mulliken"], sections: { mulliken: { atomic_charges: [{ atom_index: 0, element: "C", charge: index / 100, spin_population: 0.2 }] } }
      })),
      relativistic: { qdpt_blocks: [
        { label: "CASSCF DIAGONAL ENERGIES", mode: "SOC", levels: [{ state: 0, "energy_cm-1": 0, energy_eV: 0, boltzmann_population: 1 }], g_matrices: [{ g_factors: { iso: 2.1 } }], d_tensors: [{ "D_cm-1": 0.1, E_over_D: 0.2 }] },
        { label: "NEVPT2 DIAGONAL ENERGIES", mode: "SOC", levels: [{ state: 0, "energy_cm-1": 0 }], g_matrices: [], d_tensors: [] }
      ] }
    }
  };
  return { states, properties };
}

function parseCsv(text) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') { cell += '"'; index += 1; }
      else quoted = !quoted;
    } else if (!quoted && char === ",") { row.push(cell); cell = ""; }
    else if (!quoted && (char === "\n" || char === "\r")) {
      if (char === "\r" && text[index + 1] === "\n") index += 1;
      row.push(cell); if (row.some(value => value.length)) rows.push(row); row = []; cell = "";
    } else cell += char;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

async function downloadBytes(page, action) {
  const pending = page.waitForEvent("download");
  await action();
  const download = await pending;
  const stream = await download.createReadStream();
  assert.ok(stream, "Download should expose complete bytes");
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { filename: download.suggestedFilename(), bytes: Buffer.concat(chunks) };
}

async function fixture(browser, url) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  const data = scientificFixture();
  const secondProperties = { ...data.properties, casscf: { ...data.properties.casscf,
    summary: { ...data.properties.casscf.summary, active_electrons: 4, active_orbitals: 5 } } };
  const job = { id: "science", batch_id: "fixture", name: "scientist.out", path: "/fixture/scientist.out", status: "parsed", warnings: [], output_paths: [] };
  const jobs = [job, { ...job, id: "science2", name: "second-calculation.out", path: "/fixture/second-calculation.out" }];
  const batch = { id: "fixture", status: "finished", jobs };
  await page.route("**/api/**", async route => {
    const pathname = new URL(route.request().url()).pathname;
    let body;
    if (pathname === "/api/health") body = { ok: true, name: "Synthetic scientist fixture", version: "test" };
    else if (pathname === "/api/plugin-options") body = { options: Array.from({ length: 16 }, (_, index) => ({ dest: `synthetic_${index + 1}`, flags: [`--synthetic-option-${index + 1}`], default: "", help: "Synthetic UI regression input" })) };
    else if (pathname === "/api/sample-files") body = { files: jobs.map(row => ({ ...row, parent: "/fixture" })) };
    else if (pathname === "/api/batches" || pathname === "/api/batches/fixture") body = batch;
    else if (/^\/api\/jobs\/science2?\/properties$/.test(pathname)) {
      const properties = pathname.includes("/science2/") ? secondProperties : data.properties;
      body = { property_keys: Object.keys(properties), properties };
    }
    else if (/^\/api\/jobs\/science2?\/provenance$/.test(pathname)) body = { text: "Synthetic fixture; no calculation", warnings: [] };
    else if (/^\/api\/jobs\/science2?\/snapshots$/.test(pathname)) body = { snapshots: {} };
    else if (/^\/api\/jobs\/science2?\/wavefunctions$/.test(pathname)) body = { job_id: pathname.split("/")[3], sources: [], diagnostics: ["Synthetic fixture has no wavefunction data."] };
    else if (pathname === "/api/native-tools") body = { tools: [], diagnostics: [] };
    else throw new Error(`Unexpected fixture request: ${pathname}`);
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  await page.goto(url);
  await page.getByRole("button", { name: "Load samples", exact: true }).click();
  await page.locator(".job-row").first().waitFor();
  assert.equal(await page.locator(".job-row").count(), 2);
  const searchBounds = await page.getByLabel("Find analysis", { exact: true }).boundingBox();
  const lastJobBounds = await page.locator(".job-row").last().boundingBox();
  assert.ok(searchBounds.y >= lastJobBounds.y + lastJobBounds.height, "Module search must not overlap the second calculation row");
  await page.getByRole("button", { name: "Excited states", exact: true }).click();
  await page.locator(".excited-ladder-panel svg").waitFor();
  return { page, context, errors, data };
}

async function testExcitedAndTables(page, data) {
  const select = page.locator(".excited-control-panel select").first();
  assert.equal(await select.locator("option").count(), 180, "Every TDDFT root must remain selectable");
  const labels = await select.locator("option").allTextContents();
  assert.ok(labels[0].includes("multiplicity unknown"));
  assert.ok(labels[1].includes("multiplicity 2"));
  assert.ok(labels[2].includes("T3"));
  await select.selectOption("180");
  assert.ok((await page.locator(".excited-composition-panel").innerText()).includes("S180"));
  await page.getByLabel("Transition rows", { exact: true }).selectOption("0");
  assert.equal(await page.locator(".excited-transition-row").count(), 24, "Complete transitions must take precedence over the significant-only subset");

  const table = page.locator(".excited-workspace .table-preview").first();
  const expectedColumns = Array.from(new Set(data.states.flatMap(row => Object.keys(row))));
  assert.equal(await table.locator("thead th").count(), expectedColumns.length, "Columns after the old eighth-column limit must be visible");
  await table.locator("select").selectOption("all");
  assert.equal(await table.locator("tbody tr").count(), 180);
  await table.locator('input[placeholder="Find a value"]').fill("tail-row-only");
  assert.equal(await table.locator("tbody tr").count(), 1, "Search must inspect columns beyond the first eight");
  await table.locator(".table-column-picker summary").click();
  await table.locator('.table-column-picker label[title="diagnostic_1"] input').uncheck();
  const filtered = await downloadBytes(page, () => table.getByRole("button", { name: "Export filtered CSV", exact: true }).click());
  const filteredRows = parseCsv(filtered.bytes.toString("utf8"));
  assert.equal(filteredRows.length, 2);
  assert.ok(!filteredRows[0].includes("diagnostic_1"));
  assert.ok(filteredRows[0].includes("last_column"));
  assert.ok(filteredRows[0].includes("late_only"), "Column discovery must include keys first appearing after row 12");
  const full = await downloadBytes(page, () => table.getByRole("button", { name: "Export table", exact: true }).click());
  const fullRows = parseCsv(full.bytes.toString("utf8"));
  assert.equal(fullRows.length, 181, "Full export must ignore display/filter limits");
  assert.equal(fullRows[0].length, expectedColumns.length);
  await table.locator('input[placeholder="Find a value"]').fill("nested-only-marker");
  assert.equal(await table.locator("tbody tr").count(), 1, "Search must inspect nested array/object text");
  for (const checkbox of await table.locator('.table-column-picker input[type="checkbox"]').all()) await checkbox.uncheck();
  assert.equal(await table.getByRole("button", { name: "Export filtered CSV", exact: true }).isDisabled(), true);
  assert.ok((await table.innerText()).includes("Select at least one column"));
  assert.equal(await table.getByRole("button", { name: "Export table", exact: true }).isEnabled(), true, "Complete export remains available when the filtered view has no columns");
  await table.getByRole("button", { name: "Show all columns", exact: true }).click();
  await table.locator('input[placeholder="Find a value"]').fill("");
}

async function testLocalExports(page) {
  const plot = page.locator(".excited-ladder-panel");
  await plot.locator(".plot-export-menu summary").click();
  const svg = await downloadBytes(page, () => plot.getByRole("button", { name: "SVG figure", exact: true }).click());
  assert.ok(svg.filename.startsWith("scientist-"));
  assert.ok(svg.bytes.toString("utf8").includes("TDDFT excited-state ladder"));
  const png = await downloadBytes(page, () => plot.getByRole("button", { name: "PNG figure", exact: true }).click());
  assert.equal(png.bytes.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  assert.equal(png.bytes.readUInt32BE(16), 2080);
  assert.equal(png.bytes.readUInt32BE(20), 1040);
  const csv = await downloadBytes(page, () => plot.getByRole("button", { name: "Plotted data CSV", exact: true }).click());
  assert.equal(parseCsv(csv.bytes.toString("utf8")).length, 181);
  const settings = await downloadBytes(page, () => plot.getByRole("button", { name: "Settings JSON", exact: true }).click());
  const parsed = JSON.parse(settings.bytes.toString("utf8"));
  assert.equal(parsed.row_count, 180);
  assert.equal(parsed.energy_unit, "eV");
  assert.equal(parsed.selected_state, 180);
}

async function testCasscf(page) {
  await page.getByRole("button", { name: "CASSCF / NEVPT2", exact: true }).click();
  const roots = page.getByLabel("Inspect CASSCF electronic state", { exact: true });
  await roots.waitFor();
  assert.equal(await roots.locator("option").count(), 30);
  await roots.selectOption({ index: 29 });
  await page.getByRole("tab", { name: "Populations", exact: true }).click();
  const passes = page.getByLabel("CASSCF density pass", { exact: true });
  assert.equal(await passes.locator("option").count(), 31);
  await passes.selectOption({ index: 30 });
  await page.getByRole("tab", { name: "Spin-orbit", exact: true }).click();
  const variants = page.getByLabel("QDPT variant", { exact: true });
  assert.equal(await variants.locator("option").count(), 2);
  await variants.selectOption({ index: 1 });
  assert.equal(await page.getByLabel("QDPT g tensor", { exact: true }).count(), 0, "An empty variant must not borrow the first variant's tensor");
}

async function testCasscfAuditOwnership(page) {
  const drawer = page.locator(".multireference-workspace .module-audit-details");
  const gate = drawer.locator(".casscf-gate-panel");
  const openAndExport = async casLabel => {
    await page.locator(".casscf-workspace-context").filter({ hasText: casLabel }).waitFor();
    assert.equal(await gate.count(), 0, "The newly selected calculation starts with its audit unmounted");
    await drawer.evaluate(element => { element.open = true; });
    await gate.waitFor();
    const { bytes } = await downloadBytes(page, () => drawer.getByRole("button", { name: "Export CASSCF protocol", exact: true }).click());
    assert.equal(JSON.parse(bytes.toString("utf8")).activeSpace.casLabel, casLabel);
    return bytes;
  };

  // Queue the native toggle for A, then select B in the same browser task.
  await drawer.evaluate(element => {
    const next = [...document.querySelectorAll(".job-row")].find(row => row.textContent.includes("second-calculation.out"));
    if (!next) throw new Error("Second fixture job was not available");
    element.open = true;
    next.click();
  });
  const second = await openAndExport("CAS(4, 5)");
  await page.locator(".job-row").filter({ hasText: "scientist.out" }).click();
  const first = await openAndExport("CAS(2, 2)");
  assert.notDeepEqual(second, first);
  await page.locator(".job-row").filter({ hasText: "second-calculation.out" }).click();
  assert.deepEqual(await openAndExport("CAS(4, 5)"), second);
  await page.locator(".job-row").filter({ hasText: "scientist.out" }).click();
  assert.deepEqual(await openAndExport("CAS(2, 2)"), first, "Returning to the first job must reproduce its original export bytes");
  console.log("PASS: queued CASSCF audit toggle and job switch preserve A/B/A export ownership.");
}

async function testEpr(page) {
  await page.getByRole("button", { name: "EPR", exact: true }).click();
  const limit = page.getByLabel("Hyperfine nuclei shown", { exact: true });
  await limit.waitFor();
  const panel = limit.locator("xpath=ancestor::section[1]");
  assert.equal(await panel.locator(".epr-card").count(), 10);
  assert.ok((await panel.locator(".epr-card").first().innerText()).startsWith("N 34"), "Hyperfine cards must sort by magnitude, not parser order");
  await limit.selectOption("0");
  assert.equal(await panel.locator(".epr-card").count(), 35);
  const exported = await downloadBytes(page, () => panel.getByRole("button", { name: "Export all nuclei CSV", exact: true }).click());
  assert.equal(parseCsv(exported.bytes.toString("utf8")).length, 36);
}

async function testPopulationToolbarBounds(page) {
  await page.getByRole("button", { name: "Populations", exact: true }).click();
  await page.locator(".population-control-panel").waitFor();
  for (const width of [1440, 1280, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const layout = await page.locator(".analysis-stage").evaluate(stage => {
      const bounds = stage.getBoundingClientRect();
      const targets = Array.from(stage.querySelectorAll(".population-analysis-workspace, .population-control-panel, .population-control-panel select, .population-control-panel button, .population-export-panel button"));
      return { count: targets.length, violations: targets.flatMap(element => {
        const rect = element.getBoundingClientRect();
        return rect.width > 0 && (rect.left < bounds.left - 2 || rect.right > bounds.right + 2)
          ? [{ name: element.textContent.trim().slice(0, 65), left: rect.left, right: rect.right, stageLeft: bounds.left, stageRight: bounds.right }] : [];
      }) };
    });
    assert.ok(layout.count > 12, "Population toolbar and export controls must be present in the fixture");
    assert.deepEqual(layout.violations, [], `Population controls must fit the analysis stage at ${width}px, independently of body overflow clipping`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
}

async function testDensityAndResponsive(page) {
  await page.getByRole("button", { name: /^(?:Open )?Densities$/ }).click();
  await page.getByText("Parsed density analyses, dipoles and source files", { exact: true }).click();
  await page.getByLabel("Density source file", { exact: true }).waitFor();
  assert.equal(await page.locator(".density-volume-stage").count(), 0);
  assert.equal(await page.locator(".density-surface-panel input[type=number]").count(), 0);
  assert.ok((await page.locator(".density-surface-panel").innerText()).includes("does not render a density surface"));
  assert.equal(await page.getByRole("button", { name: "Copy source path", exact: true }).count(), 1);
  for (const width of [1440, 1280, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const dimensions = await page.locator(".analysis-stage").evaluate(element => {
      const bounds = element.getBoundingClientRect();
      return { left: bounds.left, right: bounds.right, width: bounds.width, viewport: innerWidth, documentWidth: document.documentElement.scrollWidth };
    });
    assert.ok(dimensions.width > 0 && dimensions.right <= width + 2 && dimensions.left >= -2, `Main viewport must fit at ${width}px: ${JSON.stringify(dimensions)}`);
    assert.ok(dimensions.documentWidth <= width + 2, `Page must not overflow at ${width}px: ${JSON.stringify(dimensions)}`);
  }
  await page.locator(".inspector-toggle").click();
  const lastOption = page.getByLabel("--synthetic-option-16", { exact: true });
  await lastOption.scrollIntoViewIfNeeded();
  await lastOption.click();
  await lastOption.fill("reachable");
  assert.equal(await lastOption.inputValue(), "reachable");
  const inspector = await page.locator(".inspector-panel").evaluate(element => ({ scrollTop: element.scrollTop, overflowY: getComputedStyle(element).overflowY }));
  assert.ok(inspector.scrollTop > 0 && ["auto", "scroll"].includes(inspector.overflowY), "Lower inspector controls must be reachable by scrolling at narrow width");
  await page.getByRole("button", { name: "Close inspector", exact: true }).click();
}

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { host: "127.0.0.1", port: 0, open: false } });
  let browser, test;
  try {
    await server.listen();
    browser = await chromium.launch({ channel: process.env.WORKBENCH_BROWSER_CHANNEL || "msedge", headless: true });
    test = await fixture(browser, `http://127.0.0.1:${server.httpServer.address().port}/`);
    await testExcitedAndTables(test.page, test.data);
    await testLocalExports(test.page);
    await testCasscf(test.page);
    await testCasscfAuditOwnership(test.page);
    await testEpr(test.page);
    await testPopulationToolbarBounds(test.page);
    await testDensityAndResponsive(test.page);
    assert.deepEqual(test.errors, []);
    console.log("PASS: complete tables and filtered/full exports; TDDFT identity and full detail; local SVG/PNG/CSV/settings; CASSCF full root/pass selection; density status; desktop/mobile viewport.");
  } finally {
    if (test) await test.context.close();
    if (browser) await browser.close();
    await server.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
