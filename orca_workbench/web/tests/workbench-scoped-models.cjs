const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const deferred = () => { let resolve, reject; const promise = new Promise((a,b) => {resolve=a;reject=b;}); return {promise,resolve,reject}; };
const catalog = (id='a', revision=1) => ({schema:'orca-workbench/property-catalog.v1', revision,
  job:{id,status:'parsed',result_revision:revision}, property_keys:['scf','geometry','nbo'],
  sections:[], tables:[{id:'geometry:geometry.atoms:0',propertyKey:'geometry',path:'geometry.atoms',segments:['atoms'],columns:['atom','x','y','z'],row_count:1,all_rows_are_objects:true}]});
const response = (keys, revision=1) => ({schema:'orca-workbench/property-scope.v1',revision,property_keys:keys,
  properties:Object.fromEntries(keys.map(key => [key,key==='geometry'?{atoms:[{atom:'C',x:0,y:0,z:0}]}:{value:key}]))});

async function main() {
  const {createServer} = await import('vite');
  const server = await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',server:{middlewareMode:true}});
  try {
    const {PropertySession} = await server.ssrLoadModule('/src/workbenchModules/propertySession.ts');
    const {moduleDataState} = await server.ssrLoadModule('/src/workbenchModules/moduleLoading.ts');
    const {evaluateWorkbenchModule} = await server.ssrLoadModule('/src/workbenchModules/moduleCapabilities.ts');
    const {collectTableDatasets} = await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const {adoptPropertySnapshot:adopt,markWorkbenchSnapshot:mark} = await server.ssrLoadModule('/src/workbenchModules/snapshotMemo.ts');
    const {buildBondOrderSources} = await server.ssrLoadModule('/src/modules/bondOrderSources.ts');
    const {buildChargeSpinSchemes} = await server.ssrLoadModule('/src/modules/ChargeSpinWorkspace.tsx');
    const {buildWorkbenchSpectralDatasets} = await server.ssrLoadModule('/src/workbenchModules/spectralDatasets.ts');
    await test('overlapping scopes deduplicate missing keys and publish immutable maps', async () => {
      const calls=[], publications=[], signal=new AbortController().signal;
      const session=new PropertySession('a',catalog(),signal,x=>publications.push(x),(id,rev,keys)=>{const d=deferred();calls.push({id,rev,keys,...d});return d.promise;});
      const empty=session.snapshot, one=session.ensure(['scf','geometry']), two=session.ensure(['geometry','nbo']);
      await Promise.resolve();
      assert.deepEqual(calls.map(c=>c.keys),[['scf','geometry'],['nbo']]);
      calls[1].resolve(response(['nbo'])); await Promise.resolve(); await Promise.resolve();
      calls[0].resolve(response(['scf','geometry'])); await Promise.all([one,two]);
      assert.equal(publications.length,2); assert.deepEqual(empty.properties,{});
      assert.notStrictEqual(empty.properties,session.snapshot.properties);
      assert.strictEqual(publications[0].properties.nbo,session.snapshot.properties.nbo);
      assert.strictEqual(await session.ensure(['scf']),session.snapshot); assert.equal(calls.length,2);
      assert.deepEqual(session.snapshot.property_keys,catalog().property_keys);
    });
    await test('failed scopes retry and invalid revisions/sections never publish', async () => {
      let calls=0, publications=0;
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>publications++,async(id,rev,keys)=>{
        calls++; if(calls===1)throw new Error('temporary'); return calls===2?response(keys,99):response(keys);
      });
      await assert.rejects(session.ensure(['scf']),/temporary/);
      await assert.rejects(session.ensure(['scf']),/revision/);
      assert.equal(publications,0); await session.ensure(['scf']); assert.equal(publications,1);
      await assert.rejects(session.ensure(['hidden']),/unavailable/);
      assert.throws(()=>new PropertySession('b',catalog(),new AbortController().signal,()=>{}),/catalog/);
    });
    await test('A/B/A activations and late responses retain separate ownership', async () => {
      const oldController=new AbortController(), oldRequest=deferred(), published=[];
      const old=new PropertySession('a',catalog(),oldController.signal,x=>published.push(x),()=>oldRequest.promise);
      const pending=old.ensure(['scf']); await Promise.resolve(); oldController.abort();
      const fresh=new PropertySession('a',catalog('a',2),new AbortController().signal,x=>published.push(x),async(id,rev,keys)=>response(keys,rev));
      await fresh.ensure(['geometry']); oldRequest.resolve(response(['scf']));
      await assert.rejects(pending,/cancelled/); assert.equal(published.length,1);
      assert.equal(fresh.snapshot.properties.scf,undefined); assert.deepEqual(old.snapshot.properties,{});
    });
    await test('legacy responses are already complete and undeclared plugins require full scoped data', async () => {
      const raw={property_keys:['scf'],properties:{scf:{energy:-1}}};
      const complete=new PropertySession('a',raw,new AbortController().signal,()=>{throw new Error('unexpected');});
      assert.strictEqual(await complete.ensure(['scf']),raw);
      let counts=0;
      const plugin={count:()=>{counts++;return 3;},isAvailable:()=>true};
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>{});
      const context={job:catalog().job,properties:session.snapshot,visibleKeys:catalog().property_keys,tables:[]};
      assert.deepEqual(moduleDataState(plugin,context),{keys:catalog().property_keys,available:true,ready:false});
      assert.equal(evaluateWorkbenchModule(plugin,context).pending,true); assert.equal(counts,0);
      assert.equal(evaluateWorkbenchModule(plugin,{...context,properties:raw}).count,3); assert.equal(counts,1);
    });
    await test('catalog table IDs and references survive unrelated scope publications and filtering', async () => {
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>{},async(id,rev,keys)=>response(keys));
      await session.ensure(['geometry']);
      const keys=mark(session.snapshot.property_keys), first=collectTableDatasets(session.snapshot,keys);
      await session.ensure(['scf']); const next=collectTableDatasets(session.snapshot,keys);
      assert.strictEqual(next,first); assert.strictEqual(next[0],first[0]);
      const filtered=collectTableDatasets(session.snapshot,mark(['geometry'])); assert.strictEqual(filtered[0],first[0]);
      assert.equal(filtered[0].id,'geometry:geometry.atoms:0');
      const mutable=JSON.parse(JSON.stringify(session.snapshot)), before=collectTableDatasets(mutable,['geometry']);
      mutable.properties.geometry.atoms[0].x=5;
      assert.notStrictEqual(collectTableDatasets(mutable,['geometry']),before);
      assert.equal(collectTableDatasets(mutable,['geometry'])[0].rows[0].x,5);
    });
    await test('bond and population owners share unchanged sections across wrapper revisions', () => {
      const first=adopt({property_keys:['mayer','mulliken'],properties:{mayer:{bond_orders:[{atom_i:0,symbol_i:'C',atom_j:1,symbol_j:'H',bond_order:.5}]},mulliken:{atomic_charges:[{atom_index:0,element:'C',charge:-.1}]}}});
      const second=adopt({...first,properties:{...first.properties,scf:{energy:-1}}});
      assert.strictEqual(buildBondOrderSources(first,[]),buildBondOrderSources(second,[]));
      assert.strictEqual(buildChargeSpinSchemes(first,[]),buildChargeSpinSchemes(second,[]));
    });
    await test('the shared spectral owner ignores unrelated section and table arrivals', () => {
      const vibrations={modes:[{mode:1,frequency_cm1:1000,ir_intensity_km_mol:1}]};
      const first=adopt({property_keys:['vibrations'],properties:{vibrations}});
      const second=adopt({...first,properties:{...first.properties,scf:{energy:-1}}});
      const before=buildWorkbenchSpectralDatasets(first,mark([]));
      const unrelated=mark({id:'scf:scf.iterations:0',propertyKey:'scf',title:'SCF / Iterations',path:'scf.iterations',columns:['energy','iteration'],rows:[{energy:-1,iteration:1}]});
      assert.strictEqual(buildWorkbenchSpectralDatasets(second,mark([unrelated])),before);
    });
  } finally {await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
