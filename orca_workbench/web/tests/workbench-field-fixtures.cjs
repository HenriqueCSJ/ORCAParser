// Prepare private replay requirements without parsing, timing or browser work.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
async function main(){
  const args=Object.fromEntries(process.argv.slice(2).reduce((a,v,i,all)=>{if(i%2===0)a.push([v.slice(2),all[i+1]]);return a;},[]));
  assert.ok(args['fixtures-dir']);
  const {createServer}=await import('vite');
  const server=await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',optimizeDeps:{noDiscovery:true},server:{middlewareMode:true,hmr:false}});
  try {
    const {builtinDataScope}=await server.ssrLoadModule('/src/workbenchModules/builtinDataScopes.ts');
    const {collectTableDatasets}=await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const {adoptPropertySnapshot:adopt,markWorkbenchSnapshot:mark}=await server.ssrLoadModule('/src/workbenchModules/snapshotMemo.ts');
    for(const name of ['casscf','tddft','frequencies']){
      const file=path.join(args['fixtures-dir'],name+'.json'),fixture=JSON.parse(fs.readFileSync(file,'utf8'));
      const original=JSON.stringify(fixture.properties.properties);
      const complete=adopt({...fixture.properties,catalog:fixture.catalog}),keys=mark(fixture.properties.property_keys);
      const field_scopes=Object.fromEntries(fixture.catalog.sections.filter(section=>section.kind==='object').map(section=>[
        section.key,Object.fromEntries(section.fields.map(field=>[field,mark({value:fixture.properties.properties[section.key][field]})]))
      ]));
      const partial=adopt({...fixture.properties,catalog:fixture.catalog,field_scopes,
        properties:Object.fromEntries(fixture.catalog.sections.filter(section=>section.kind!=='object').map(section=>[section.key,fixture.properties.properties[section.key]]))});
      const all=collectTableDatasets(complete,keys),fromFields=collectTableDatasets(partial,keys);
      assert.equal(all.length,fixture.catalog.tables.length);assert.equal(fromFields.length,all.length);
      all.forEach((table,index)=>assert.strictEqual(fromFields[index],table,`${name}/${table.id}: original records/table owner changed`));
      assert.equal(JSON.stringify(fixture.properties.properties),original);
      fixture.field_scope_keys={};fixture.scope_fields={};
      const sizes={};
      for(const id of Object.keys(fixture.scope_keys)){
        const scope=builtinDataScope(id)({catalog:fixture.catalog,job:fixture.job,visibleKeys:fixture.catalog.property_keys});
        fixture.field_scope_keys[id]=scope.keys;fixture.scope_fields[id]=scope.fields??{};
        const values={whole:Object.fromEntries(scope.keys.map(key=>[key,fixture.properties.properties[key]])),
          fields:Object.fromEntries(Object.entries(scope.fields??{}).map(([key,fields])=>[key,Object.fromEntries(fields.map(field=>[field,fixture.properties.properties[key][field]]))]))};
        sizes[id]=Buffer.byteLength(JSON.stringify(values));
      }
      if(args['validate-only']!=='true')fs.writeFileSync(file,JSON.stringify(fixture));
      console.log(name,JSON.stringify({table_count:all.length,record_count:all.reduce((n,table)=>n+table.rows.length,0),
        ...(args['validate-only']==='true'?{}:{keys:fixture.field_scope_keys,fields:fixture.scope_fields,bytes:sizes})}));
    }
  }finally{await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
