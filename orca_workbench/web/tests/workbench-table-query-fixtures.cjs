// Actual JS query owner versus all source positions computed by Python.
// --fixtures-dir DIR --expected FILE --out FILE; no parser or ORCA execution.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const args=Object.fromEntries(process.argv.slice(2).reduce((out,value,i,argv)=>{if(i%2===0)out.push([value.slice(2),argv[i+1]]);return out;},[]));
async function main(){
  assert.ok(args['fixtures-dir']&&args.expected&&args.out);
  const {createServer}=await import('vite');
  const server=await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',optimizeDeps:{noDiscovery:true,include:[]},server:{middlewareMode:true,hmr:false}});
  try{
    const {queryTableRows,tableCellSearchText}=await server.ssrLoadModule('/src/workbenchModules/tableGridModel.ts');
    const expected=JSON.parse(fs.readFileSync(args.expected,'utf8')),report={cases:[]};
    for(const item of expected.cases){
      const fixture=JSON.parse(fs.readFileSync(path.join(args['fixtures-dir'],item.case+'.json'),'utf8'));
      const before=JSON.stringify(fixture.properties.properties),tables=new Map();
      for(const descriptor of fixture.catalog.tables){
        let raw=fixture.properties.properties[descriptor.propertyKey];
        for(const segment of descriptor.segments)raw=raw[segment];
        const rows=raw.filter(row=>row!==null&&typeof row==='object'&&!Array.isArray(row));
        const positions=new Map(raw.flatMap((row,index)=>row!==null&&typeof row==='object'&&!Array.isArray(row)?[[row,index]]:[]));
        tables.set(descriptor.id,{rows,positions,columns:descriptor.columns});
      }
      for(const query of item.queries){
        const table=tables.get(query.table),rows=queryTableRows(table.rows,table.columns,query.spec);
        assert.equal(rows.length,query.matched_rows,`${item.case}/${query.table}/matched`);
        assert.deepEqual(rows.map(row=>table.positions.get(row)),query.source_rows,`${item.case}/${query.table}/${JSON.stringify(query.spec)}`);
      }
      assert.equal(JSON.stringify(fixture.properties.properties),before,'Query mutated parser-owned records');
      report.cases.push({case:item.case,tables:item.tables,records:item.records,queries:item.queries.length});
    }
    expected.cell_text.values.forEach((value,i)=>assert.equal(tableCellSearchText(value),expected.cell_text.expected[i],`numeric/JSON spelling case ${i}`));
    report.cell_text_cases=expected.cell_text.values.length;
    fs.writeFileSync(args.out,JSON.stringify(report,null,2));console.log(JSON.stringify(report));
  }finally{await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
