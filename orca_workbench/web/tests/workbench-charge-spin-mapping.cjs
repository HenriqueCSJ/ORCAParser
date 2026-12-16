// Population identity must not change when coordinates change; mapping is separate.
const assert = require("node:assert/strict");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

async function main() {
  const { createServer } = await import("vite");
  const server = await createServer({ root: path.resolve(__dirname, ".."), logLevel: "error", server: { middlewareMode: true } });
  try {
    const { ChargeSpinWorkspace, buildChargeSpinSchemes, buildChargeSpinGeometryMapping, buildChargeSpinPartitionRows, chargeSpinExportRows } = await server.ssrLoadModule("/src/modules/ChargeSpinWorkspace.tsx");
    const { extractGeometryAtoms } = await server.ssrLoadModule("/src/modules/geometryTables.ts");
    const { buildPopulationPoints } = await server.ssrLoadModule("/src/modules/PopulationShared.ts");
    const table = symbols => ({ id: "selected-geometry", title: "Selected coordinates", path: "alternate_geometry.atoms", propertyKey: "geometry", columns: ["element", "x", "y", "z"], rows: symbols.map((element, index) => ({ element, x: index * 1.1, y: 0, z: 0 })) });
    const geometry = extractGeometryAtoms(table(["C", "H"]));
    const reordered = extractGeometryAtoms(table(["H", "C"]));
    const payload = rows => ({ properties: { mulliken: { atomic_charges: rows } }, property_keys: ["mulliken"] });
    const sourceRows = [{ atom_index: 0, element: "C", label: "Source C0", charge: -0.2, spin_population: 0.8 }, { atom_index: 1, element: "H", label: "Source H1", charge: 0.2, spin_population: 0.2 }];
    const properties = payload(sourceRows);
    const original = buildChargeSpinSchemes(properties, [], geometry);
    const alternative = buildChargeSpinSchemes(properties, [], reordered);
    const noCoordinates = buildChargeSpinSchemes(properties, [], []);
    assert.deepEqual(original, alternative, "Selecting reordered coordinates cannot relabel source population atoms");
    assert.deepEqual(original, noCoordinates, "Coordinate availability cannot change source values or normalized source identity");
    const charge = original.find(scheme => scheme.kind === "charge");
    assert.equal(buildChargeSpinGeometryMapping(charge, geometry).status, "compatible");
    assert.equal(buildChargeSpinGeometryMapping(charge, geometry).propertyGeometryAssociation, "unverified", "Compatible indexing does not establish calculation/state association");
    assert.equal(buildChargeSpinGeometryMapping(charge, reordered).status, "incompatible");
    assert.equal(buildChargeSpinGeometryMapping(charge, reordered).mappedAtomCount, 0);
    assert.equal(buildChargeSpinGeometryMapping(charge, []).status, "not-selected");
    assert.equal(buildChargeSpinGeometryMapping(charge, geometry.slice(0, 1)).status, "incompatible");
    assert.equal(buildChargeSpinGeometryMapping(charge, geometry.map((atom, index) => ({ ...atom, row: index + 2 }))).status, "incompatible");
    assert.ok(buildChargeSpinPartitionRows(charge, geometry, []).length > 0);
    assert.deepEqual(buildChargeSpinPartitionRows(charge, reordered, []), [], "Mismatched elements must not become geometry-derived element or connectivity partitions");
    assert.deepEqual(buildChargeSpinPartitionRows(charge, geometry.slice(0, 1), []), []);
    assert.deepEqual(buildChargeSpinPartitionRows(charge, [], []), []);
    const csvRows = chargeSpinExportRows(charge, []);
    assert.deepEqual(csvRows.map(({ atom, source_atom_index, source_element, value }) => ({ atom, source_atom_index, source_element, value })), [
      { atom: "Source C0", source_atom_index: 0, source_element: "C", value: -0.2 },
      { atom: "Source H1", source_atom_index: 1, source_element: "H", value: 0.2 }
    ]);
    assert.deepEqual(csvRows, chargeSpinExportRows(alternative.find(scheme => scheme.kind === "charge"), []));

    for (const indices of [[0, 0], [0, 0.5], [1, 3]]) {
      const scheme = buildChargeSpinSchemes(payload(sourceRows.map((row, index) => ({ ...row, atom_index: indices[index] }))), [], geometry).find(scheme => scheme.kind === "charge");
      assert.equal(scheme.rows.length, 2, "Unmappable source rows stay available");
      assert.notEqual(buildChargeSpinGeometryMapping(scheme, geometry).status, "compatible");
      assert.deepEqual(buildChargeSpinPartitionRows(scheme, geometry, []), []);
    }
    const oneBased = buildChargeSpinSchemes(payload(sourceRows.map((row, index) => ({ ...row, atom_index: index + 1 }))), [], geometry).find(scheme => scheme.kind === "charge");
    assert.equal(buildChargeSpinGeometryMapping(oneBased, geometry).status, "compatible");
    const missingIndices = buildChargeSpinSchemes(payload(sourceRows.map(({ atom_index, ...row }) => row)), [], geometry).find(scheme => scheme.kind === "charge");
    assert.equal(buildChargeSpinGeometryMapping(missingIndices, geometry).status, "unresolved");
    const missingElements = buildChargeSpinSchemes(payload(sourceRows.map(({ element, ...row }) => row)), [], geometry).find(scheme => scheme.kind === "charge");
    assert.equal(buildChargeSpinGeometryMapping(missingElements, extractGeometryAtoms(table(["At", "At"]))).status, "unresolved", "Unknown 'Atom' must not be normalized into astatine");

    const largeRows = Array.from({ length: 605 }, (_, atom_index) => ({ atom_index, element: "C", charge: atom_index / 1000 }));
    const generic = { id: "large-mulliken", title: "Mulliken charges", propertyKey: "mulliken", path: "mulliken.atomic_charges", columns: ["atom_index", "element", "charge"], rows: largeRows };
    assert.equal(buildPopulationPoints(generic).points.length, 605, "The shared numeric model cannot cap source rows at500");
    const largeScheme = buildChargeSpinSchemes(null, [generic], [])[0];
    assert.equal(largeScheme.rows.length, 605);
    assert.equal(chargeSpinExportRows(largeScheme, []).find(row => row.source_atom_index === 604).value, 0.604);
    const largeAtoms = extractGeometryAtoms(table(Array.from({ length: 605 }, () => "C")));
    assert.equal(buildChargeSpinGeometryMapping(largeScheme, largeAtoms).mappedAtomCount, 605);
    const labelTable = { ...generic, id: "label-identities", columns: ["atom", "charge"], rows: [{ atom: "C0", charge: -0.2 }, { atom: "H1", charge: 0.2 }] };
    const labelScheme = buildChargeSpinSchemes(null, [labelTable], [])[0];
    assert.deepEqual(labelScheme.rows.map(row => row.symbol), ["C", "H"], "Explicit source atom labels can supply their own element identity");
    assert.deepEqual(chargeSpinExportRows(labelScheme, []).map(row => row.atom), ["C0", "H1"], "Printed source labels retain their own atom numbering");
    assert.equal(buildChargeSpinGeometryMapping(labelScheme, geometry).status, "compatible");

    const badHtml = renderToStaticMarkup(React.createElement(ChargeSpinWorkspace, { properties, visibleKeys: ["mulliken"], tables: [table(["H", "C"])], buildMoleculeBonds: () => [] }));
    assert.match(badHtml, /data-property-mapping-status="incompatible"/);
    assert.match(badHtml, /Property mapping unavailable/);
    assert.match(badHtml, /Source C0/);
    assert.doesNotMatch(badHtml, /class="charge-spin-partition-panel"/);
    assert.match(badHtml, /<strong>Not mapped<\/strong>/);
    console.log("PASS: source-owned population identities/CSV survive changed coordinates; count/index/element checks gate coloring and geometry partitions; unknown mapping retains source rows;605 generic values and source indices survive shared model/export.");
  } finally { await server.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
