const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const deferred = () => {let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
const data = {summary:{method:'CASSCF'}, states:[{root:0,energy_eV:-0.0}], spectra:[{energy_eV:2.3,fosc:1}], 'a.b':null};
const catalog = (revision=1) => ({schema:'orca-workbench/property-catalog.v1',revision,job:{id:'a',status:'parsed',result_revision:revision},
  property_keys:['casscf','scf'],sections:[{key:'casscf',kind:'object',fields:Object.keys(data)},{key:'scf',kind:'object',fields:['energy']}],
  property_fields:{schema:'orca-workbench/property-fields.v1'},table_queries:{schema:'orca-workbench/table-query.v1',max_page_size:10000},
  tables:[{id:'cas',propertyKey:'casscf',path:'casscf.states',segments:['states'],columns:['root','energy_eV'],row_count:1,all_rows_are_objects:true}]});
const response = (fields,revision=1) => ({schema:'orca-workbench/property-fields.v1',revision,property_key:'casscf',
  field_names:Object.keys(data).filter(key=>fields.includes(key)),fields:Object.fromEntries(Object.entries(data).filter(([key])=>fields.includes(key)))});
async function main() {
  const {createServer}=await import('vite');
  const server=await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',optimizeDeps:{noDiscovery:true},server:{middlewareMode:true,hmr:false}});
  try {
    const {PropertySession}=await server.ssrLoadModule('/src/workbenchModules/propertySession.ts');
    const {moduleDataState}=await server.ssrLoadModule('/src/workbenchModules/moduleLoading.ts');
    const {builtinDataScope}=await server.ssrLoadModule('/src/workbenchModules/builtinDataScopes.ts');
    const {collectTableDatasets}=await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const {getCasscfAnalysisObject}=await server.ssrLoadModule('/src/workbenchModules/propertyFields.ts');
    const {buildCasscfScientificStates}=await server.ssrLoadModule('/src/modules/casscfWorkflowModel.ts');
    const {buildWorkbenchSpectralDatasets}=await server.ssrLoadModule('/src/workbenchModules/spectralDatasets.ts');
    const {markWorkbenchSnapshot:mark}=await server.ssrLoadModule('/src/workbenchModules/snapshotMemo.ts');
    const forbid=()=>{throw new Error('unexpected whole-section request');};
    await test('overlapping complete fields deduplicate and never publish a partial root',async()=>{
      const calls=[],published=[];
      const session=new PropertySession('a',catalog(),new AbortController().signal,x=>published.push(x),forbid,(id,rev,key,fields)=>{
        const d=deferred();calls.push({fields,...d});return d.promise;
      });
      const first=session.ensureFields('casscf',['summary','states']),second=session.ensureFields('casscf',['states','a.b']);
      await Promise.resolve();assert.deepEqual(calls.map(c=>c.fields),[['summary','states'],['a.b']]);
      const empty=session.snapshot;calls[1].resolve(response(calls[1].fields));await Promise.resolve();await Promise.resolve();
      calls[0].resolve(response(calls[0].fields));await Promise.all([first,second]);
      assert.equal(published.length,2);assert.deepEqual(empty.properties,{});assert.equal(session.snapshot.properties.casscf,undefined);
      assert.equal(session.snapshot.field_scopes.casscf['a.b'].value,null);
      assert.strictEqual(session.snapshot.field_scopes.casscf.states.value,data.states);assert.ok(Object.is(data.states[0].energy_eV,-0));
      const plugin={id:'projection',dataScope:()=>({keys:[],fields:{casscf:['summary','states','a.b']},available:true})};
      assert.equal(moduleDataState(plugin,{properties:session.snapshot}).ready,true);
      assert.equal(moduleDataState({...plugin,dataScope:()=>({keys:[],fields:{casscf:['spectra']},available:true})},{properties:session.snapshot}).ready,false);
      const keys=mark(catalog().property_keys),table=collectTableDatasets(session.snapshot,keys)[0];
      assert.strictEqual(table.rows[0],data.states[0]);
      const page=await session.tableSource.page('cas');assert.strictEqual(page.rows[0],data.states[0]);
      assert.deepEqual(page.source_rows,[0]);
    });
    await test('full completion requests missing fields only; analysis and table owners retain identity',async()=>{
      const calls=[];
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>{},forbid,async(id,rev,key,fields)=>{calls.push(fields);return response(fields);});
      await session.ensureFields('casscf',['summary','states','a.b']);
      const input=getCasscfAnalysisObject(session.snapshot),states=buildCasscfScientificStates(input),keys=mark(catalog().property_keys);
      const table=collectTableDatasets(session.snapshot,keys)[0],slots=session.snapshot.field_scopes.casscf;
      await session.ensure(['casscf']);
      assert.deepEqual(calls,[['summary','states','a.b'],['spectra']]);
      assert.deepEqual(Object.keys(session.snapshot.properties.casscf),Object.keys(data));
      assert.deepEqual(session.snapshot.properties.casscf,data);
      assert.strictEqual(session.snapshot.field_scopes.casscf.states,slots.states);
      assert.strictEqual(getCasscfAnalysisObject(session.snapshot),input);
      assert.strictEqual(buildCasscfScientificStates(getCasscfAnalysisObject(session.snapshot)),states);
      assert.strictEqual(collectTableDatasets(session.snapshot,keys)[0],table);
      await session.ensureFields('casscf',['states']);assert.equal(calls.length,2);
    });
    await test('field-first full overlap and full-first field overlap avoid duplicate transfer',async()=>{
      const pending=deferred(),calls=[];
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>{},forbid,(id,rev,key,fields)=>{
        calls.push(fields);return calls.length===1?pending.promise:Promise.resolve(response(fields));
      });
      const field=session.ensureFields('casscf',['states']);const whole=session.ensure(['casscf']);
      await Promise.resolve();assert.deepEqual(calls,[['states'],['summary','spectra','a.b']]);
      pending.resolve(response(['states']));await Promise.all([field,whole]);assert.deepEqual(session.snapshot.properties.casscf,data);
      const original=deferred();let sectionCalls=0;
      const full=new PropertySession('a',catalog(),new AbortController().signal,()=>{},()=>{sectionCalls++;return original.promise;},forbid);
      const a=full.ensure(['casscf']),b=full.ensureFields('casscf',['states']);await Promise.resolve();
      original.resolve({schema:'orca-workbench/property-scope.v1',revision:1,property_keys:['casscf'],properties:{casscf:data}});
      await Promise.all([a,b]);assert.equal(sectionCalls,1);
    });
    await test('failed or malformed fields retry without publishing and stale activations cannot publish',async()=>{
      let attempt=0,published=0;
      const session=new PropertySession('a',catalog(),new AbortController().signal,()=>published++,forbid,async(id,rev,key,fields)=>{
        attempt++;if(attempt===1)throw new Error('temporary');return response(fields,attempt===2?99:1);
      });
      await assert.rejects(session.ensureFields('casscf',['states']),/temporary/);
      await assert.rejects(session.ensureFields('casscf',['states']),/revision/);assert.equal(published,0);
      await session.ensureFields('casscf',['states']);assert.equal(published,1);
      await assert.rejects(session.ensureFields('casscf',['unknown']),/unavailable/);
      const controller=new AbortController(),late=deferred();
      const old=new PropertySession('a',catalog(),controller.signal,()=>published++,forbid,()=>late.promise);
      const request=old.ensureFields('casscf',['states']);await Promise.resolve();controller.abort();late.resolve(response(['states']));
      await assert.rejects(request,/cancelled/);assert.equal(published,1);assert.equal(old.snapshot.field_scopes,undefined);
      const fresh=new PropertySession('a',catalog(2),new AbortController().signal,()=>{},forbid,async(id,rev,key,fields)=>response(fields,rev));
      await fresh.ensureFields('casscf',['states']);assert.strictEqual(fresh.snapshot.field_scopes.casscf.states.value,data.states);
    });
    await test('legacy capability falls back to complete sections and malformed plugin fields are rejected',async()=>{
      const old=catalog();delete old.property_fields;let calls=0;
      const session=new PropertySession('a',old,new AbortController().signal,()=>{},async()=>{
        calls++;return {schema:'orca-workbench/property-scope.v1',revision:1,property_keys:['casscf'],properties:{casscf:data}};
      },forbid);
      await session.ensureFields('casscf',['states']);assert.equal(calls,1);assert.strictEqual(session.snapshot.properties.casscf,data);
      const plugin={id:'extension',dataScope:()=>({keys:[],fields:{casscf:['states']},available:true})};
      assert.deepEqual(moduleDataState(plugin,{properties:session.snapshot}),{keys:['casscf'],available:true,ready:true});
      assert.throws(()=>moduleDataState({...plugin,dataScope:()=>({keys:[],fields:{casscf:['unknown']},available:true})},{properties:session.snapshot}),/unavailable field/);
    });
    await test('unknown producers retain literal dotted and prototype member names as data',async()=>{
      const native=JSON.parse('{"prototype":null,"spectra.bundle":[false,{"atom":0,"value":-0.125}],"__proto__":{"kept":true},"constructor":0}');
      const c=catalog();c.property_keys=['constructor'];c.sections=[{key:'constructor',kind:'object',fields:Object.keys(native)}];
      c.tables=[{id:'extension',propertyKey:'constructor',path:'constructor.spectra.bundle',segments:['spectra.bundle'],columns:['atom','value'],row_count:1,all_rows_are_objects:false}];
      const session=new PropertySession('a',c,new AbortController().signal,()=>{},forbid,async(id,revision,property_key,fields)=>({
        schema:'orca-workbench/property-fields.v1',revision,property_key,field_names:fields,
        fields:Object.fromEntries(fields.map(name=>[name,native[name]]))
      }));
      await session.ensureFields('constructor',['prototype','spectra.bundle']);
      assert.equal(session.snapshot.properties.constructor,Object);
      assert.equal(Object.hasOwn(session.snapshot.properties,'constructor'),false);
      const table=collectTableDatasets(session.snapshot,mark(c.property_keys))[0];assert.strictEqual(table.rows[0],native['spectra.bundle'][1]);
      const page=await session.tableSource.page('extension');assert.deepEqual(page.source_rows,[1]);assert.strictEqual(page.rows[0],table.rows[0]);
      await session.ensure(['constructor']);assert.deepEqual(session.snapshot.properties.constructor,native);
      assert.equal(Object.getPrototypeOf(session.snapshot.properties),Object.prototype);
    });
    await test('spectral adaptation is shared when complete analysis fields arrive later',async()=>{
      const c=catalog();c.tables.push({id:'spectrum',propertyKey:'casscf',path:'casscf.spectra',segments:['spectra'],
        columns:['energy_eV','fosc'],row_count:1,all_rows_are_objects:true});
      const session=new PropertySession('a',c,new AbortController().signal,()=>{},forbid,async(id,rev,key,fields)=>response(fields));
      await session.ensureFields('casscf',['spectra']);
      const keys=mark(c.property_keys),tables=collectTableDatasets(session.snapshot,keys);
      const datasets=buildWorkbenchSpectralDatasets(session.snapshot,tables);assert.equal(datasets.length,1);
      await session.ensure(['casscf']);
      assert.strictEqual(buildWorkbenchSpectralDatasets(session.snapshot,collectTableDatasets(session.snapshot,keys)),datasets);
      assert.strictEqual(collectTableDatasets(session.snapshot,keys).find(table=>table.id==='spectrum'),tables[0]);
    });
    await test('immutable metadata shares declarations while selection/revision and mutable callers stay independent',()=>{
      const c=mark(catalog()),job=mark(c.job),keys=mark(c.property_keys),scope=builtinDataScope('multireference');
      const first=scope({catalog:c,job,visibleKeys:keys});
      assert.strictEqual(scope({catalog:c,job,visibleKeys:keys}),first);
      assert.notStrictEqual(scope({catalog:c,job,visibleKeys:mark([])}),first);
      assert.notStrictEqual(scope({catalog:mark(catalog(2)),job,visibleKeys:keys}),first);
      const mutable=catalog(),before=scope({catalog:mutable,job,visibleKeys:keys});
      mutable.sections[0].fields.push('future_field');
      const after=scope({catalog:mutable,job,visibleKeys:keys});
      assert.notStrictEqual(after,before);assert.equal(before.fields.casscf.includes('future_field'),false);
      assert.equal(after.fields.casscf.includes('future_field'),true);
    });
  } finally {await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
