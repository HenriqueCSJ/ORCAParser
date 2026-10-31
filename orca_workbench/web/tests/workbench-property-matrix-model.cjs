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


const {matrixColorScale,matrixCellColor,matrixDisplayValue,matrixReadoutValue,relativeLuminance}=loadModule(path.resolve(__dirname,'../src/modules/propertyMatrixModel.ts'));
const {bondMatrixAxes,bondMatrixCells,bondMatrixExport}=loadModule(path.resolve(__dirname,'../src/modules/bondMatrixModel.ts'));
const point=(value,extra={})=>({atomIRow:1,atomJRow:2,atomILabel:'0-C',atomJLabel:'1-O',atomIOrcaIndex:0,atomJOrcaIndex:1,value,provenance:'fixture',...extra});
const source=rows=>({key:'mayer',label:'Mayer',rows});
test('matrix colors maintain readable text for every signed ramp step',()=>{
  const scale=matrixColorScale([-2,2]);
  for(let i=0;i<=2000;i++){
    const {background,color}=matrixCellColor(-2+i/500,scale);
    const a=relativeLuminance(background),b=relativeLuminance(color);
    assert.ok((Math.max(a,b)+.05)/(Math.min(a,b)+.05)>=4.5,`${background}/${color}`);
  }
});
test('unsigned and signed scales retain zero, signs and finite extents',()=>{
  assert.deepEqual(matrixColorScale([null,0,2,NaN]),{min:0,max:2,signed:false});
  assert.deepEqual(matrixColorScale([-.2,1]),{min:-1,max:1,signed:true});
  assert.deepEqual(matrixColorScale([0,0]),{min:0,max:1,signed:false});
  assert.notEqual(matrixCellColor(-1,matrixColorScale([-1,1])).background,matrixCellColor(1,matrixColorScale([-1,1])).background);
});
test('source-owned ORCA axis labels do not need coordinates or lose weak-only atoms',()=>{
  const axes=bondMatrixAxes([source([point(1),point(.0001,{atomJRow:45,atomJLabel:'44-H'})])]);
  assert.deepEqual(axes,[{id:1,label:'0-C'},{id:2,label:'1-O'},{id:45,label:'44-H'}]);
});
test('reported zero, unreported pair, diagonal and conflicting evidence stay distinct',()=>{
  const cell=bondMatrixCells([point(0),point(.1,{atomIRow:2,atomJRow:3}),point(.2,{atomIRow:3,atomJRow:2})]);
  assert.deepEqual(cell(1,2),{value:0,status:'reported'});
  assert.deepEqual(cell(1,3),{value:null,status:'missing'});
  assert.deepEqual(cell(1,1),{value:null,status:'diagonal'});
  assert.deepEqual(cell(2,3),{value:null,status:'conflict'});
});
test('matrix export retains all data below cutoff with explicit zero-based identities',()=>{
  const s=source([point(0),point(.0001,{atomJRow:3,atomJLabel:'2-H',atomJOrcaIndex:2})]);
  const out=bondMatrixExport(s,bondMatrixAxes([s]),.05);
  assert.equal(out.length,2);
  assert.deepEqual(out.map(r=>r.bond_order),[0,.0001]);
  assert.deepEqual(out.map(r=>r.above_cutoff),[false,false]);
  assert.deepEqual([out[0].atom_i,out[0].orca_index_i,out[1].atom_j,out[1].orca_index_j],['0-C',0,'2-H',2]);
});
test('contradictory element identities never borrow a preferred source symbol',()=>{
  assert.deepEqual(bondMatrixAxes([source([point(1)]),source([point(1,{atomILabel:'0-N'})])])[0],{id:1,label:'0-?'});
});

test('small cell labels use concise numbers while export keeps full values',()=>{
 assert.equal(matrixDisplayValue(.00012345),'1.23e-4');
 assert.equal(matrixDisplayValue(-.0001),'-1e-4');
 assert.equal(matrixDisplayValue(1.3865),'1.39');
 assert.equal(matrixDisplayValue(0),'0');
 assert.equal(matrixReadoutValue(1.2788494000000001),'1.2788494');
});

if(process.argv[2]) test('retained 44-atom matrices preserve every unique source pair and late columns',()=>{
 const properties=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
 const {buildBondOrderSources}=loadModule(path.resolve(__dirname,'../src/modules/bondOrderSources.ts'));
 const sources=buildBondOrderSources({properties},[]);
 for(const key of ['nbo-mayer','wiberg','nbi','nlmo']){
  const s=sources.find(item=>item.key===key);assert.ok(s,key);assert.equal(s.rows.length,946,key);
  assert.equal(bondMatrixAxes([s]).length,44,key);
  assert.ok(s.rows.every(row=>/^\d+-[A-Z][a-z]?$/.test(row.atomILabel)&&/^\d+-[A-Z][a-z]?$/.test(row.atomJLabel)),key);
  const cell=bondMatrixCells(s.rows);
  for(let i=1;i<=44;i++)for(let j=i+1;j<=44;j++)assert.equal(cell(i,j).status,'reported',`${key} ${i}:${j}`);
 }
 assert.equal(bondMatrixCells(sources.find(s=>s.key==='wiberg').rows)(43,44).value,.0006);
 assert.equal(bondMatrixCells(sources.find(s=>s.key==='nlmo').rows)(1,4).value,-.0387);
 console.log('Retained payload: four complete matrices, 946 unique pairs each, source-owned ORCA labels.');
});
