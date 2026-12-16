// Synthetic vibration semantics: no ORCA calculation or scientific figure output.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const ts = require("typescript");
const filename = path.resolve(__dirname, "../src/modules/vibrationInspectorModel.ts");
const compiled = ts.transpileModule(fs.readFileSync(filename, "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
}).outputText;
const loaded = { exports: {} };
vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename })(require, loaded, loaded.exports);
const model = loaded.exports;
let checks = 0;
function check(name, run) { run(); checks++; console.log(`PASS: ${name}`); }

const geometry = (id, propertyKey = "geometry") => ({ id, propertyKey, path: `${propertyKey}.${id}`, title: id, rows: [], columns: [] });
const atoms = Array.from({ length: 180 }, (_, i) => ({ row: i + 1, symbol: "C", label: `${i + 1} C`, x: i, y: 0, z: 0, xAng: i, yAng: 0, zAng: 0 }));
const mode = { mode: 7, "frequency_cm-1": 1200, ir_intensity_km_mol: 4, displacements: atoms.map((atom, i) => ({ atom_index: i, dx: i / 100, dy: 0, dz: 0.05 })) };

check("multiple coordinate candidates require selection", () => assert.equal(model.resolveVibrationGeometrySource([geometry("a"), geometry("b")], "").table, null));
check("one available coordinate set is not verified frequency ownership", () => {
  const result = model.resolveVibrationGeometrySource([geometry("a")], "");
  assert.equal(result.table.id, "a"); assert.equal(result.confirmed, false); assert.match(result.association, /unverified/);
});
check("manual selection is preserved without inventing parser association", () => {
  const result = model.resolveVibrationGeometrySource([geometry("a"), geometry("b")], "b");
  assert.equal(result.table.id, "b"); assert.equal(result.confirmed, false);
});
check("coordinates nested in frequency result carry explicit ownership", () => {
  const result = model.resolveVibrationGeometrySource([geometry("a"), geometry("matched", "vibrations")], "");
  assert.equal(result.table.id, "matched"); assert.equal(result.confirmed, true);
});
check("all displacement rows survive including the final atom", () => {
  const rows = model.buildVibrationDisplacementData(mode, atoms);
  assert.equal(rows.length, 180); assert.equal(rows[179].atom_label, "C180"); assert.equal(rows[179].source_record.atom_index, 179);
  assert.ok(Math.abs(rows.reduce((sum, row) => sum + row.share, 0) - 1) < 1e-12);
});
check("missing components stay null and do not form a fabricated displacement norm", () => {
  const rows = model.buildVibrationDisplacementData({ mode: 1, displacements: [{ atom_index: 0, dx: 1, dy: 0 }, { dx: 2, dy: 0, dz: 0 }] }, atoms);
  assert.equal(rows.length, 2); assert.equal(rows[0].dz, null); assert.equal(rows[0].magnitude, null); assert.equal(rows[0].share, null);
  assert.equal(rows[1].atom_row, null); assert.match(rows[1].geometry_mapping, /invalid/);
});
check("missing displacement evidence cannot be assignment ready", () => assert.equal(model.vibrationAssignmentEvidence({ mode: 1, frequency: 1000, ir_intensity: 3 }, atoms, true).label, "displacements not reported"));
check("matching vector count does not prove geometry association", () => assert.equal(model.vibrationAssignmentEvidence(mode, atoms, false).label, "verify geometry association"));
check("duplicate atom indices fail complete mapping", () => {
  const duplicate = { ...mode, displacements: mode.displacements.map(row => ({ ...row, atom_index: 0 })) };
  assert.equal(model.vibrationAssignmentEvidence(duplicate, atoms, true).completeMapping, false);
});
check("frequency and activity must be reported, not inferred", () => {
  assert.equal(model.vibrationAssignmentEvidence({ ...mode, "frequency_cm-1": null }, atoms, true).label, "frequency not reported");
  assert.equal(model.vibrationAssignmentEvidence({ ...mode, ir_intensity_km_mol: null }, atoms, true).label, "intensity/activity not reported");
});
check("zero activity is distinct from missing activity", () => assert.equal(model.vibrationAssignmentEvidence({ ...mode, ir_intensity_km_mol: 0 }, atoms, true).label, "no positive reported IR/Raman signal"));
check("positive complete evidence is available for interpretation, not a chemical assignment", () => assert.equal(model.vibrationAssignmentEvidence(mode, atoms, true).label, "evidence available for interpretation"));
check("imaginary displacement remains a diagnostic", () => assert.equal(model.vibrationAssignmentEvidence({ ...mode, "frequency_cm-1": -240 }, atoms, true).label, "inspect imaginary displacement"));
check("nested/repeated thermochemistry preserves all values, units and assumptions", () => {
  const terms = model.flattenVibrationThermochemistry({ temperature: { value: 298.15, unit: "K" }, quasi_rrho: false, absent: null, records: Array.from({ length: 40 }, (_, i) => ({ energy: { value: -10 + i, unit: "Eh" }, assumption: "reported" })) });
  assert.equal(terms.length, 83); assert.equal(terms.find(row => row.key === "records[39].energy").value, 29);
  assert.equal(terms.find(row => row.key === "records[39].energy").unit, "Eh");
  assert.equal(terms.find(row => row.key === "quasi_rrho").value, false); assert.equal(terms.find(row => row.key === "absent").value, null);
});
console.log(`PASS: ${checks} vibration model regressions.`);
