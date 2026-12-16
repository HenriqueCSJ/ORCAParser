// The output list describes files. It cannot validate an orbital or a sampled grid.
const assert = require("node:assert/strict");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({
    root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true }
  });
  try {
    const load = (name) => server.ssrLoadModule("/src/modules/" + name);
    const viewer = await load("MoleculeViewerProtocolExports.ts");
    const job = { id: "one", path: "job.out", output_paths: ["job.gbw", "job.densities"] };
    const context = { job, atoms: [], activePropertyScheme: null, dipole: null };
    const rows = viewer.buildMoleculeSurfaceReadinessRows(context);
    const recipe = viewer.buildMoleculeSurfaceReadinessRecipe(job, rows);
    const manifest = viewer.buildMoleculeSurfaceReadinessManifest({ ...context, rows, recipe });
    assert.equal(manifest.schema, "orca-workbench.molecule-surface-readiness.v1");
    assert.match(recipe, /Densities.*Generate from output/);
    assert.match(recipe, /ORCA Parser binary reader first[\s\S]*Printed output[\s\S]*Optional orca_plot[\s\S]*orca_plot job\.gbw -i/);
    for (const key of ["electron-density-surface", "spin-density-surface", "orbital-natural-orbital-surface"]) {
      const row = rows.find(row => row.key === key);
      assert.notEqual(row.status, "ok", key);
      assert.match(row.viewerAction, /Densities/);
      assert.doesNotMatch(row.viewerAction, /orca_plot/);
    }
    assert.match(rows.find(row => row.target.includes("ESP")).viewerAction, /external tool/);
    const { DensityWorkspace } = await load("DensityWorkspace.tsx");
    const sidecar_files = [{ file: "job.gbw", role: "saved_wavefunction" }];
    const properties = { properties: { density_analysis: { summary: {}, sidecar_files } }, property_keys: ["density_analysis"] };
    const density = renderToStaticMarkup(React.createElement(DensityWorkspace, {
      jobId: job.id, properties, visibleKeys: [], tables: [], buildMoleculeBonds: () => []
    }));
    assert.match(density, /Raw data → Binary companion files/);
    assert.match(density, /0 linked volume types/);

    const { OrbitalsWorkspace } = await load("OrbitalsWorkspace.tsx");
    const table = { id: "mo", title: "Orbital energies", propertyKey: "orbital_energies",
      path: "orbital_energies.blocks.0.alpha_orbitals", columns: ["index", "occupation", "energy_eV"],
      rows: [{ index: 0, occupation: 1, energy_eV: -1 }, { index: 1, occupation: 0, energy_eV: 1 }] };
    const orbitals = renderToStaticMarkup(React.createElement(OrbitalsWorkspace, {
      job, tables: [table], properties: null, summary: null
    }));
    assert.match(orbitals, /ORCA Parser binary reader first/);
    assert.doesNotMatch(orbitals, /first with orca_plot/);
    console.log("PASS: direct field guidance, optional plotting, ESP boundary and orbital source evidence");
  } finally {
    await server.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
