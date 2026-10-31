// Spectral coordinates, comparison semantics and complete row access; no private outputs required.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");
const ts = require("typescript");
const cache = new Map();

function loadModule(filename) {
  const absolute = path.resolve(filename);
  if (cache.has(absolute)) return cache.get(absolute);
  const compiled = ts.transpileModule(fs.readFileSync(absolute, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true }
  }).outputText;
  const module = { exports: {} };
  cache.set(absolute, module.exports);
  const localRequire = name => name.startsWith(".")
    ? name.endsWith(".json") ? require(path.resolve(path.dirname(absolute), name)) : loadModule(path.resolve(path.dirname(absolute), `${name}.ts`)) : require(name);
  vm.runInThisContext(`(function(require,module,exports){${compiled}\n})`, { filename: absolute })(localRequire, module, module.exports);
  return module.exports;
}

const { buildBondOrderSources } = loadModule(path.resolve(__dirname, "../src/modules/bondOrderSources.ts"));
const { extractGeometryAtoms } = loadModule(path.resolve(__dirname, "../src/modules/geometryTables.ts"));
const { collectTableDatasets } = loadModule(path.resolve(__dirname, "../src/workbenchModules/moduleSelectors.ts"));
const { buildMoleculeMeasurementRecord, exportMoleculeMeasurements } = loadModule(path.resolve(__dirname, "../src/modules/moleculeMeasurement.ts"));
const geometry = count => ({ id:"geometry", title:"Geometry", path:"geometry.atoms", propertyKey:"geometry", columns:["element","x","y","z"], rows:Array.from({length:count},(_,index)=>({element:"C",x:index,y:0,z:0})) });

test("bond sources preserve weak rows beyond former 2500 cap", () => {
  const bond_orders=Array.from({length:2601},(_,index)=>({atom_i:0,atom_j:index+1,bond_order:1/(index+1)}));
  const [source]=buildBondOrderSources({properties:{mayer:{bond_orders}}},[]);
  assert.equal(source.rows.length,2601);
  assert.equal(source.rows.at(-1).value,1/2601);
  assert.equal(source.rows.at(-1).detail,"row 2601");
});
test("direct and final snapshot sources retain distinct values and provenance",()=>{
  const sources=buildBondOrderSources({properties:{mayer:{bond_orders:[{atom_i:0,atom_j:1,bond_order:1}]},final_snapshot:{mayer:{bond_orders:[{atom_i:0,atom_j:1,bond_order:0.5}]}}}},[]);
  assert.equal(sources.length,2);
  assert.notEqual(sources[0].key,sources[1].key);
  assert.deepEqual(sources.map(source=>source.rows[0].value),[1,0.5]);
  assert.notEqual(sources[0].rows[0].provenance,sources[1].rows[0].provenance);
});
test("coordinate extraction retains every valid atom beyond500 and preserves original row mapping",()=>{
  const table=geometry(503);table.rows[501].x="not-a-coordinate";
  const atoms=extractGeometryAtoms(table);
  assert.equal(atoms.length,502);
  assert.equal(atoms.at(-1).row,503);
  assert.equal(atoms.at(-1).xAng,502);
});
test("measurement export retains all records, ordered atoms, values and units",()=>{
  const atoms=extractGeometryAtoms(geometry(4));atoms[2].yAng=1;atoms[3].zAng=1;
  const records=[buildMoleculeMeasurementRecord("distance",atoms.slice(0,2),1),buildMoleculeMeasurementRecord("angle",atoms.slice(0,3),2),buildMoleculeMeasurementRecord("dihedral",atoms,3)];
  assert.ok(records.every(Boolean));
  const rows=exportMoleculeMeasurements(records);
  assert.equal(rows.length,3);
  assert.deepEqual(rows.map(row=>row.unit),["angstrom","degree","degree"]);
  assert.deepEqual(rows[2].atom_rows,[1,2,3,4]);
  assert.deepEqual(rows[2].coordinates_A[3],[3,0,1]);
  assert.equal(rows[0].value,1);
  atoms[0].xAng=99;
  assert.equal(rows[0].coordinates_A[0][0],0,"export snapshots do not retain mutable coordinate references");
});

test("shared table discovery retains more than90 tables and deep source paths",()=>{
  const properties=Object.fromEntries(Array.from({length:120},(_,index)=>[`property_${index}`,{rows:[{value:index}]}]));
  properties.deep={a:{b:{c:{d:{e:{f:{rows:[{value:"deep-final"}]}}}}}}};
  const tables=collectTableDatasets({properties},Object.keys(properties));
  assert.equal(tables.length,121);
  assert.equal(tables.at(-1).path,"deep.a.b.c.d.e.f.rows");
  assert.equal(tables[119].rows[0].value,119);
});

test("shared table discovery guards cycles without hiding a separate source path",()=>{
  const shared={rows:[{value:1}]};shared.self=shared;
  const tables=collectTableDatasets({properties:{first:shared,second:shared}},["first","second"]);
  assert.equal(tables.length,2);
  assert.deepEqual(tables.map(table=>table.path),["first.rows","second.rows"]);
});
