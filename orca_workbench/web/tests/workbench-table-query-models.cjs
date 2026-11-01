const assert=require('node:assert/strict');
const test=require('node:test');
const path=require('node:path');
function deferred(){let resolve;const promise=new Promise(done=>resolve=done);return {promise,resolve};}
async function main(){
  const {createServer}=await import('vite');
  const server=await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',optimizeDeps:{noDiscovery:true,include:[]},server:{middlewareMode:true,hmr:false}});
  try{
    const {TableQuerySource}=await server.ssrLoadModule('/src/workbenchModules/tableQuerySource.ts');
    const {queryTableRows,emptyTableQuery:empty}=await server.ssrLoadModule('/src/workbenchModules/tableGridModel.ts');
    const {PropertySession}=await server.ssrLoadModule('/src/workbenchModules/propertySession.ts');
    const {builtinDataScope}=await server.ssrLoadModule('/src/workbenchModules/builtinDataScopes.ts');
    const descriptor={id:'extension:extension.records:0',propertyKey:'extension',path:'extension.records',segments:['records'],
      columns:['id','label','value','nested'],row_count:5005,all_rows_are_objects:true};
    const catalog={schema:'orca-workbench/property-catalog.v1',revision:2,job:{id:'a',status:'parsed',result_revision:2},
      property_keys:['extension'],sections:[],tables:[descriptor],table_queries:{schema:'orca-workbench/table-query.v1',max_page_size:10000}};
    const rows=Array.from({length:5005},(_,id)=>({id,label:`root-${id}`,value:id===0?-0:id+.125,nested:{native:`record-${id}`}}));
    const response=(spec,offset,limit)=>({schema:'orca-workbench/property-table-query.v1',revision:2,table:descriptor,
      query:{schema:'orca-workbench/table-query.v1',...spec},offset,limit,total_rows:rows.length,matched_rows:rows.length,
      rows:rows.slice(offset,offset+limit),source_rows:rows.slice(offset,offset+limit).map(row=>row.id)});
    await test('local table owner searches complete nested/hidden cells and sorts stable natural labels with missing last',()=>{
      const values=[null,'root-10',0,-2,'root-02','ROOT-2',false,'root-1',undefined];
      const records=values.map((value,id)=>({id,value}));
      assert.deepEqual(queryTableRows(records,['id','value'],{text:'',sort:'value',descending:false}).map(row=>row.id),[3,2,6,7,4,5,1,0,8]);
      assert.deepEqual(queryTableRows(records,['id','value'],{text:'',sort:'value',descending:true}).map(row=>row.id),[1,4,5,7,6,2,3,0,8]);
      assert.deepEqual(queryTableRows(rows,descriptor.columns,{text:' RECORD-5004 ',sort:null,descending:false}).map(row=>row.id),[5004]);
      assert.ok(Object.is(rows[0].value,-0));
      const structured=[{value:{toString:'native field',valueOf:'not code'}},{value:{normal:'record'}}];
      assert.deepEqual(queryTableRows(structured,['value'],{text:'',sort:'value',descending:false}),structured);
    });
    await test('table capability avoids section hydration; old catalog and full responses retain complete fallback',()=>{
      const args={catalog,job:catalog.job,visibleKeys:catalog.property_keys};
      assert.deepEqual(builtinDataScope('tables')(args),{keys:[],available:true});
      const old={...catalog};delete old.table_queries;
      assert.deepEqual(builtinDataScope('tables')({...args,catalog:old}),{keys:['extension'],available:true});
      assert.ok(new PropertySession('a',catalog,new AbortController().signal,()=>{}).tableSource);
      assert.equal(new PropertySession('a',old,new AbortController().signal,()=>{}).tableSource,undefined);
      assert.equal(new PropertySession('a',{property_keys:['extension'],properties:{extension:{records:rows}}},new AbortController().signal,()=>{}).tableSource,undefined);
    });
    await test('overlapping requests share one read; cache is bounded and original data is not published as a section',async()=>{
      const gate=deferred(),calls=[];
      const source=new TableQuerySource(catalog,new AbortController().signal,async(...args)=>{calls.push(args);return gate.promise;});
      const first=source.page(descriptor.id,empty),second=source.page(descriptor.id,empty);
      await Promise.resolve();assert.equal(calls.length,1);gate.resolve(response(empty,0,50));
      const [a,b]=await Promise.all([first,second]);assert.strictEqual(a,b);
      assert.strictEqual(await source.page(descriptor.id,empty),a);assert.equal(calls.length,1);
      assert.strictEqual(a.rows[0],rows[0]);assert.ok(Object.is(a.rows[0].value,-0));
      let reads=0;
      const bounded=new TableQuerySource(catalog,new AbortController().signal,async(id,rev,table,spec,offset,limit)=>{reads++;return response(spec,offset,limit);});
      for(let offset=0;offset<=2000;offset+=500)await bounded.page(descriptor.id,empty,offset,500);
      await bounded.page(descriptor.id,empty,0,500);assert.equal(reads,6,'oldest page should be evicted');
      await bounded.page(descriptor.id,empty,0,500);assert.equal(reads,6,'current page should be reused');
    });
    await test('wrong revision, query, descriptor, duplicate positions or incomplete page reject and can retry',async()=>{
      for(const corrupt of [page=>({...page,revision:1}),page=>({...page,query:{...page.query,text:'wrong'}}),
        page=>({...page,table:{...page.table,columns:['missing']}}),page=>({...page,source_rows:Array(50).fill(0)}),
        page=>({...page,source_rows:page.source_rows.map(()=>99999)}),page=>({...page,rows:page.rows.slice(1)})]){
        let calls=0;
        const source=new TableQuerySource(catalog,new AbortController().signal,async()=>++calls===1?corrupt(response(empty,0,50)):response(empty,0,50));
        await assert.rejects(source.page(descriptor.id,empty),/does not match/);
        assert.equal((await source.page(descriptor.id,empty)).rows.length,50);assert.equal(calls,2);
      }
    });
    await test('already loaded canonical sections reuse exact records and original positions without another request',async()=>{
      let loaded={},requests=0;
      const mixed={...descriptor,all_rows_are_objects:false},native=rows.map(row=>({...row}));
      const source=new TableQuerySource({...catalog,tables:[mixed]},new AbortController().signal,
        async()=>{requests++;return {...response(empty,0,50),table:mixed};},()=>loaded);
      await source.page(mixed.id);assert.equal(requests,1);
      loaded={extension:{records:[null,...native,false]}};
      const page=await source.page(mixed.id);assert.equal(requests,1);
      assert.strictEqual(page.rows[0],native[0]);assert.equal(page.source_rows[0],1);
      const sorted=await source.page(mixed.id,{text:'record-5004',sort:'value',descending:true});
      assert.equal(requests,1);assert.strictEqual(sorted.rows[0],native[5004]);assert.equal(sorted.source_rows[0],5005);
      const complete=await source.complete(mixed.id);assert.equal(requests,1);assert.deepEqual(complete.rows,native);
    });
    await test('A/B/A activation cancellation suppresses late successes and never fills a newer cache',async()=>{
      const abort=new AbortController(),gate=deferred();let oldSignal;
      const old=new TableQuerySource(catalog,abort.signal,async(...args)=>{oldSignal=args[6];return gate.promise;});
      const pending=old.page(descriptor.id);await Promise.resolve();abort.abort();assert.ok(oldSignal.aborted);
      const fresh=new TableQuerySource(catalog,new AbortController().signal,async()=>response(empty,0,50));
      gate.resolve(response(empty,0,50));await assert.rejects(pending,/cancelled/);
      assert.equal((await fresh.page(descriptor.id)).rows.length,50);
      await assert.rejects(old.page(descriptor.id),/cancelled/);
    });
    await test('complete explicit reads retain all 5005 records and original positions across pages',async()=>{
      const calls=[],before=JSON.stringify(rows);
      const source=new TableQuerySource(catalog,new AbortController().signal,async(id,rev,table,spec,offset,limit)=>{calls.push([offset,limit]);return response(spec,offset,limit);});
      const complete=await source.complete(descriptor.id);
      assert.equal('offset' in complete,false); assert.equal('limit' in complete,false); assert.equal('schema' in complete,false);
      assert.deepEqual(calls,[[0,2000],[2000,2000],[4000,2000]]);
      assert.deepEqual(complete.rows,rows);assert.deepEqual(complete.source_rows,rows.map(row=>row.id));
      assert.equal(complete.rows.at(-1).nested.native,'record-5004');assert.equal(JSON.stringify(rows),before);
    });
    await test('closing a complete-read observer stops remaining pages without aborting the activation',async()=>{
      const observer=new AbortController(),activation=new AbortController();let calls=0;
      const source=new TableQuerySource(catalog,activation.signal,async(id,rev,table,spec,offset,limit)=>{
        calls++;observer.abort();return response(spec,offset,limit);
      });
      await assert.rejects(source.complete(descriptor.id,empty,observer.signal),/cancelled/);
      assert.equal(calls,1);assert.equal(activation.signal.aborted,false);
    });
  }finally{await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
