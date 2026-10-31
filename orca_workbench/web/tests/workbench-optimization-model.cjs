// Complete parsed geometries and ordered trajectories; no calculation outputs required.
const assert = require("node:assert/strict");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true } });
  try {
    const { buildGeometryAtomsFromParsedList, buildOptimizationPoints, buildOptimizationCyclePoints, OptimizationWorkspace } = await server.ssrLoadModule("/src/modules/OptimizationWorkspace.tsx");
    const geometry = Array.from({ length: 705 }, (_, index) => ({ element: index === 704 ? "U" : "C", x: index / 10, y: -index / 20, z: index / 30 }));
    const atoms = buildGeometryAtomsFromParsedList(geometry);
    assert.equal(atoms.length, 705, "The optimization viewer/export input must retain atoms after 500");
    assert.equal(atoms[704].row, 705);
    assert.equal(atoms[704].symbol, "U");
    assert.equal(atoms[704].xAng, geometry[704].x);
    assert.equal(atoms[704].yAng, geometry[704].y);
    assert.equal(atoms[704].zAng, geometry[704].z);

    const invalidGeometry = geometry.map((row, index) => index === 3 ? { ...row, y: null } : row);
    const validAtoms = buildGeometryAtomsFromParsedList(invalidGeometry);
    assert.equal(validAtoms.length, 704);
    assert.equal(validAtoms[3].row, 5, "An invalid coordinate must not renumber later source atom rows");
    assert.equal(validAtoms.at(-1).row, 705);
    assert.equal(buildGeometryAtomsFromParsedList([{ element: "C", x: 1, y: 2 }]).length, 0, "Missing z is not an invented zero coordinate");

    const rows = Array.from({ length: 301 }, (_, index) => ({ cycle: 1001 + index * 2, energy_Eh: -10 - index / 100 }));
    const table = { id: "optimization-long-series", title: "Optimization trajectory", propertyKey: "geom_opt", path: "geom_opt.iterations", columns: ["cycle", "energy_Eh"], rows };
    const series = buildOptimizationPoints(table);
    assert.equal(series.points.length, 301, "Chart and diagnostics need every ordered point after 250");
    assert.deepEqual(series.points.at(-1), { x: 1601, y: -13, row: 301 });
    const sparse = buildOptimizationPoints({ ...table, rows: rows.map((row, index) => index === 10 ? { ...row, energy_Eh: null } : row) }).points;
    assert.equal(sparse.length, 300);
    assert.deepEqual(sparse[10], { x: 1023, y: -10.11, row: 12 }, "Missing numeric data preserve the printed cycle and source row");
    assert.deepEqual(sparse.at(-1), { x: 1601, y: -13, row: 301 });

    const cycles = buildOptimizationCyclePoints({ cycles: rows.map((row, index) => ({ ...row, geometry_angstrom: index === rows.length - 1 ? geometry : [], orca_converged: index === rows.length - 1 })) });
    assert.equal(cycles.length, 301);
    const finalCycle = cycles.at(-1);
    assert.equal(finalCycle.cycle, 1601);
    assert.equal(finalCycle.row, 301);
    assert.equal(finalCycle.orcaConverged, true);
    assert.equal(finalCycle.relativeEnergyKcal, 0);
    assert.equal(finalCycle.geometryAtoms.length, 705, "Final-cycle molecular and export data must include the complete geometry");

    const html = renderToStaticMarkup(React.createElement(OptimizationWorkspace, { tables: [table], properties: null, visibleKeys: [], buildMoleculeBonds: () => [], renderMoleculeViewer: () => null }));
    assert.equal((html.match(/class="trajectory-point"/g) || []).length, 301, "The actual trajectory component must draw the final point");
    assert.match(html, /rows 1 to 301/);
    assert.match(html, /Showing 301 ordered optimization point/);
    console.log("PASS: 705-atom shared extraction; invalid-coordinate source identity; 301-point trajectory and final cycle; 301 rendered chart points and final diagnostics.");
  } finally {
    await server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
