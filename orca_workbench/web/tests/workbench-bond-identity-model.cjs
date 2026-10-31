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

const properties = value => ({ properties: value });
const nboSources = value => buildBondOrderSources(properties({ nbo: value }), []);
const sourcePair = (source, left, right) => source.rows.find(row => row.atomIOrcaIndex === left && row.atomJOrcaIndex === right);
const geometryAtom = (row, symbol, x) => ({row, symbol, label:`${row} ${symbol}`, x,y:0,z:0,xAng:x,yAng:0,zAng:0});

test("sparse ORCA Mayer indices never become one-based guesses", () => {
  const atoms=[geometryAtom(1,"O",0),geometryAtom(2,"C",1),geometryAtom(3,"N",2),geometryAtom(4,"H",3)];
  const [source]=buildBondOrderSources(properties({mayer:{bond_orders:[{atom_i:1,symbol_i:"C",atom_j:2,symbol_j:"N",bond_order:1.23}]}}),atoms);
  const row=source.rows[0];
  assert.deepEqual([row.atomIRow,row.atomJRow],[2,3]);
  assert.deepEqual([row.atomIOrcaIndex,row.atomJOrcaIndex],[1,2]);
  assert.deepEqual([row.atomILabel,row.atomJLabel],["1-C","2-N"]);
  assert.equal(row.distanceAng,1);
});

test("geometry symbols and distances cannot shift source atom identity", () => {
  const atoms=[geometryAtom(1,"C",0),geometryAtom(2,"N",1),geometryAtom(3,"O",2)];
  const [source]=buildBondOrderSources(properties({mayer:{bond_orders:[{atom_i:1,symbol_i:"C",atom_j:2,symbol_j:"N",bond_order:0.77}]}}),atoms);
  const row=source.rows[0];
  assert.deepEqual([row.atomIRow,row.atomJRow],[2,3]);
  assert.deepEqual([row.atomILabel,row.atomJLabel],["1-C","2-N"]);
  assert.equal(row.distanceAng,null,"mismatched selected geometry cannot supply distance");
});

test("Mayer atomic metadata identifies omitted pair symbols without geometry", () => {
  const [source]=buildBondOrderSources(properties({mayer:{atomic_data:[{index:0,symbol:"Br"},{index:1,symbol:"C"}],bond_orders:[{atom_i:0,atom_j:1,bond_order:1.12}]}}),[]);
  assert.deepEqual([source.rows[0].atomILabel,source.rows[0].atomJLabel],["0-Br","1-C"]);
});

test("NBO one-based matrix identity converts exactly once and uses explicitly indexed symbols", () => {
  const [source]=nboSources({wiberg_bond_indices:{matrix:[
    {atom:3,symbol:"Cl",values:[0.2,0.3,0]},
    {atom:1,atom_nbo_index:1,atom_orca_index:0,symbol:"C",values:[0,1.4,0.2]},
    {atom:2,atom_nbo_index:2,atom_orca_index:1,symbol:"O",values:[1.4,0,0.3]}
  ]}});
  assert.equal(source.rows.length,3,"symmetric copies are one pair");
  const pair=sourcePair(source,0,1);
  assert.equal(pair.value,1.4);
  assert.deepEqual([pair.atomIRow,pair.atomJRow],[1,2]);
  assert.deepEqual([pair.atomILabel,pair.atomJLabel],["0-C","1-O"]);
  assert.deepEqual([pair.atomISymbol,pair.atomJSymbol],["C","O"]);
  assert.equal(sourcePair(source,0,2).atomJLabel,"2-Cl");
});

test("NBO annotated zero-based identity works without legacy printed keys", () => {
  const [source]=nboSources({natural_binding_index:[
    {atom_orca_index:0,symbol:"S",values:[0,0.6]},
    {atom_orca_index:1,symbol:"O",values:[0.6,0]}
  ]});
  assert.deepEqual([source.rows[0].atomILabel,source.rows[0].atomJLabel],["0-S","1-O"]);
});

test("reported zeros and weak values remain distinct from missing entries", () => {
  const [source]=nboSources({wiberg_bond_indices:{matrix:[
    {atom:1,symbol:"C",values:[0,0,null,1e-12]},
    {atom:2,symbol:"O",values:[0,0]},
    {atom:3,symbol:"N",values:[null]},
    {atom:4,symbol:"H",values:[]}
  ]}});
  assert.equal(source.rows.length,2);
  assert.equal(sourcePair(source,0,1).value,0);
  assert.equal(sourcePair(source,0,3).value,1e-12);
  assert.equal(sourcePair(source,0,2),undefined);
});

test("partial NBO column blocks retain reported lower-triangle pairs", () => {
  const [source]=nboSources({wiberg_bond_indices:{matrix:[
    {atom:1,symbol:"C",values:[0,1.4]},
    {atom:2,symbol:"O",values:[1.4,0]},
    {atom:3,symbol:"H",values:[0.01,0.9]},
    {atom:4,symbol:"H",values:[0,0.8]}
  ]}});
  assert.equal(source.rows.length,5);
  assert.equal(sourcePair(source,1,3).value,0.8);
  assert.equal(sourcePair(source,1,3).atomJLabel,"3-H");
  assert.equal(sourcePair(source,2,3),undefined,"unparsed later block is not synthesized");
});

test("missing matrix row identity is not invented from row position", () => {
  const sources=nboSources({wiberg_bond_indices:{matrix:[{symbol:"O",values:[0,0.7]},{symbol:"H",values:[0.7,0]}]}});
  assert.equal(sources.length,0);
});

test("unknown symbols remain explicit ORCA indices and cannot borrow selected geometry labels", () => {
  const [source]=buildBondOrderSources(properties({mayer:{bond_orders:[{atom_i:0,atom_j:2,bond_order:0.1}]}}),[geometryAtom(1,"C",0),geometryAtom(3,"O",2)]);
  assert.deepEqual([source.rows[0].atomILabel,source.rows[0].atomJLabel],["ORCA 0","ORCA 2"]);
  assert.equal(source.rows[0].atomISymbol,undefined);
  assert.equal(source.rows[0].distanceAng,null);
});

test("LMO sums retain signed contributions and source-owned one-based atom mapping", () => {
  const [source]=nboSources({npa_summary:[{index:2,symbol:"N"},{index:3,symbol:"C"}],lmo_bond_orders:[
    {atom_i:2,atom_j:3,bond_order:0.7,hybrid_overlap:0.2},
    {atom_i:3,atom_j:2,bond_order:-0.1,hybrid_overlap:-0.3}
  ]});
  const pair=source.rows[0];
  assert.deepEqual([pair.atomIOrcaIndex,pair.atomJOrcaIndex],[1,2]);
  assert.deepEqual([pair.atomIRow,pair.atomJRow],[2,3]);
  assert.deepEqual([pair.atomILabel,pair.atomJLabel],["1-N","2-C"]);
  assert.ok(Math.abs(pair.value-0.6)<1e-12);
  assert.match(pair.detail,/2 LMO term/);
});

test("invalid or fractional atom indices are excluded rather than rounded", () => {
  const result=buildBondOrderSources(properties({mayer:{bond_orders:[
    {atom_i:-1,atom_j:1,bond_order:0.2},
    {atom_i:0.5,atom_j:1,bond_order:0.2}
  ]},nbo:{lmo_bond_orders:[{atom_i:0,atom_j:1,bond_order:0.7}]}}),[]);
  assert.equal(result.length,0);
});

test("conflicting symmetric matrix entries remain separate source evidence", () => {
  const [source]=nboSources({wiberg_bond_indices:{matrix:[
    {atom:1,symbol:"C",values:[0,1.41]},
    {atom:2,symbol:"O",values:[1.39,0]}
  ]}});
  assert.equal(source.rows.length,2);
  assert.deepEqual(source.rows.map(row=>row.value),[1.41,1.39]);
  assert.notEqual(source.rows[0].key,source.rows[1].key);
  assert.ok(source.rows.every(row=>row.atomIOrcaIndex===0 && row.atomJOrcaIndex===1));
});

test("contradictory repeated NBO cells retain every reported alternative", () => {
  const [source]=nboSources({wiberg_bond_indices:{matrix:[
    {atom:1,symbol:"C",values:[0,1.41],value_conflicts:[{column_nbo_index:2,column_orca_index:1,values:[1.41,1.39]}]},
    {atom:2,symbol:"O",values:[1.41,0]}
  ]}});
  assert.equal(source.rows.length,2);
  assert.deepEqual(source.rows.map(row=>row.value),[1.41,1.39]);
  assert.notEqual(source.rows[0].key,source.rows[1].key);
  assert.match(source.rows[1].detail,/conflicting printed value/);
});

test("individual LMO contributions and full NLMO matrix remain independently selectable", () => {
  const sources=nboSources({
    npa_summary:[{index:1,symbol:"C"},{index:2,symbol:"O"}],
    lmo_bond_orders:[{atom_i:1,atom_j:2,bond_order:0.7}],
    nlmo_bond_orders:{nlmo_bond_order_matrix:[{atom:1,symbol:"C",values:[0,1.31]},{atom:2,symbol:"O",values:[1.31,0]}]}
  });
  assert.deepEqual(sources.map(source=>source.key),["lmo","nlmo"]);
  assert.deepEqual(sources.map(source=>source.rows[0].value),[0.7,1.31]);
  assert.deepEqual(sources.map(source=>source.rows[0].sourceLabel),["LMO","NLMO"]);
});

test("NBO section provenance follows supplemental block ownership without borrowing selected density context", () => {
  const sources=nboSources({
    selected_nbo_block:{nbo_block_index:2,nbo_block_count:2,line_start:201,line_end:400,density_context:"excited_state",density_kind:"relaxed"},
    supplemental_nbo_blocks:[{nbo_block_index:1,nbo_block_count:2,line_start:1,line_end:200,density_context:"reference_scf",density_kind:"scf",provided_sections:["lmo_bond_orders","nlmo_bond_orders"]}],
    wiberg_bond_indices:{matrix:[{atom:1,symbol:"C",values:[0,1.4]},{atom:2,symbol:"O",values:[1.4,0]}]},
    lmo_bond_orders:[{atom_i:1,atom_j:2,bond_order:0.7}],
    nlmo_bond_orders:{nlmo_bond_order_matrix:[{atom:1,symbol:"C",values:[0,1.31]},{atom:2,symbol:"O",values:[1.31,0]}]}
  });
  const selected=sources.find(source=>source.key==="wiberg");
  assert.match(selected.provenance,/NBO block 2 of 2; source lines 201–400; density context excited_state \(relaxed\)/);
  assert.match(selected.rows[0].provenance,/NBO block 2 of 2/);
  for(const key of ["lmo","nlmo"]){
    const source=sources.find(source=>source.key===key);
    assert.match(source.provenance,/NBO block 1 of 2; source lines 1–200; density context reference_scf \(scf\)/);
    assert.match(source.rows[0].provenance,/NBO block 1 of 2/);
    assert.match(source.provenance,/supplemental section/);
    assert.doesNotMatch(source.rows[0].provenance,/excited_state|relaxed/);
  }
});
