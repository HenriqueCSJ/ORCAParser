// Retained-response verification; no ORCA runs. Private fixture/report paths required.
// node tests/workbench-named-spectra-fixtures.cjs --fixtures-dir DIR --out FILE [--before-root REPO]
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const args = Object.fromEntries(process.argv.slice(2).reduce((all,value,i,argv)=>{
  if(i%2===0) all.push([value.slice(2),argv[i+1]]); return all;
},[]));

async function main() {
  assert.ok(args['fixtures-dir'] && args.out);
  const directory=path.resolve(args['fixtures-dir']);
  const {createServer}=await import('vite');
  const server=await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',server:{middlewareMode:true,hmr:false}});
  try {
    const {collectTableDatasets}=await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const {buildWorkbenchSpectralDatasets}=await server.ssrLoadModule('/src/workbenchModules/spectralDatasets.ts');
    const {buildSpectralStickExportRows}=await server.ssrLoadModule('/src/modules/spectraMasterModel.ts');
    const {builtinDataScope}=await server.ssrLoadModule('/src/workbenchModules/builtinDataScopes.ts');
    const {adoptPropertySnapshot:adopt}=await server.ssrLoadModule('/src/workbenchModules/snapshotMemo.ts');
    let beforeSelectors, beforeSpectra;
    if(args['before-root']) {
      const prefix='/@fs/'+path.resolve(args['before-root'],'orca_workbench/web/src').replaceAll('\\','/')+'/';
      beforeSelectors=await server.ssrLoadModule(prefix+'workbenchModules/moduleSelectors.ts');
      beforeSpectra=await server.ssrLoadModule(prefix+'workbenchModules/spectralDatasets.ts');
    }
    // Historical response captures passed through JSON.stringify, which makes
    // -0 into 0. Check numeric equality at that same capture boundary; synthetic
    // model tests independently require an actual supplied -0 to survive.
    const expected=JSON.parse(JSON.stringify(JSON.parse(fs.readFileSync(path.join(directory,'printed-spectra.json'),'utf8'))));
    const report={method:'actual shared JS collector and adapter versus backend descriptors and independent printed records',cases:[]};
    for(const name of ['casscf','tddft','frequencies']) {
      const file=path.join(directory,name+'.json'),fixture=JSON.parse(fs.readFileSync(file,'utf8'));
      const before=JSON.stringify(fixture.properties.properties);
      const rawTables=collectTableDatasets(fixture.properties,fixture.properties.property_keys);
      assert.equal(rawTables.length,fixture.catalog.tables.length);
      const scoped=adopt({...fixture.properties,catalog:fixture.catalog});
      const scopedTables=collectTableDatasets(scoped,scoped.property_keys);
      for(const [i,descriptor] of fixture.catalog.tables.entries()) {
        const raw=rawTables[i], materialized=scopedTables[i];
        for(const field of ['id','propertyKey','path','columns','block']) assert.deepEqual(raw[field],descriptor[field],`${name}/${i}/${field}`);
        assert.equal(raw.rows.length,descriptor.row_count);
        assert.deepEqual(raw,materialized,`${name}/${i}: catalog and raw collectors differ`);
      }
      const datasets=buildWorkbenchSpectralDatasets(scoped,scopedTables);
      assert.deepEqual(datasets,buildWorkbenchSpectralDatasets(fixture.properties,rawTables));
      if(beforeSpectra) {
        const oldTables=beforeSelectors.collectTableDatasets(fixture.properties,fixture.properties.property_keys);
        const oldDatasets=beforeSpectra.buildWorkbenchSpectralDatasets(fixture.properties,oldTables);
        if(name==='casscf') assert.equal(oldDatasets.length,0,'Coverage baseline changed');
        else if(name==='tddft') {
          const withoutLabels=items=>items.map(dataset=>({...dataset,sticks:dataset.sticks.map(stick=>({...stick,label:null}))}));
          assert.deepEqual(withoutLabels(datasets),withoutLabels(oldDatasets),'Existing TDDFT numbers/units/identities changed');
          for(const dataset of datasets) {
            const table=rawTables.find(table=>table.id===dataset.source.tableId);
            dataset.sticks.forEach(stick=>{
              const row=table.rows[stick.sourceRowIndex];
              assert.equal(stick.label,`${row.from_state_label} → ${row.to_state_label}`);
            });
          }
        } else assert.deepEqual(datasets,oldDatasets,'Existing vibrational dataset changed');
      }
      let printedRecords=0;
      if(name==='casscf') {
        assert.equal(datasets.length,12);
        assert.equal(datasets.filter(dataset=>dataset.kind==='electronic-cd').length,6);
        for(const dataset of datasets) {
          assert.equal(dataset.source.adapter,'electronic-table');
          const channel=dataset.kind==='electronic-cd'?'cd':'absorption';
          const printed=expected[dataset.source.block.key][channel];
          assert.equal(dataset.sticks.length,printed.length);
          if(channel==='cd') assert.equal(dataset.primarySignal.unit,'10^-40 cgs');
          const points=dataset.sticks.map(stick=>({datasetId:dataset.id,key:stick.id,label:stick.label,x:stick.x,
            scaledIntensity:stick.value,rawX:stick.x,rawY:stick.value,source:stick}));
          const exported=buildSpectralStickExportRows(dataset,points,'eV');
          for(const [i,stick] of dataset.sticks.entries()) {
            const native=printed[i];
            assert.deepEqual(stick.metadata.sourceRow,native);
            assert.equal(stick.sourceRowIndex,i);
            assert.equal(stick.label,`${native.from} → ${native.to}`);
            assert.equal(stick.x,native.energy_eV);
            assert.equal(stick.value,native[channel==='cd'?'rotatory_strength_1e40_cgs':'oscillator_strength']);
            assert.equal(stick.metadata.wavelengthNm,native.wavelength_nm);
            assert.equal(stick.metadata.wavenumberCm1,native['energy_cm-1']);
            assert.deepEqual(exported[i].source_record_json,native);
            assert.equal(exported[i].source_block,dataset.source.block.key);
            assert.equal(exported[i].source_row,i+1);
          }
          printedRecords+=printed.length;
        }
        assert.equal(printedRecords,2874);
      }
      // Derive benchmark scope declarations from real plugin requirements.
      fixture.scope_keys=Object.fromEntries(['overview','spectra','multireference','vibrations'].map(id=>[
        id,builtinDataScope(id)({catalog:fixture.catalog,job:fixture.job,visibleKeys:fixture.catalog.property_keys}).keys
      ]));
      assert.equal(JSON.stringify(fixture.properties.properties),before,'Shared models mutated retained data');
      fs.writeFileSync(file,JSON.stringify(fixture));
      report.cases.push({name,tables:rawTables.length,datasets:datasets.length,sticks:datasets.reduce((n,d)=>n+d.sticks.length,0),
        independently_checked_rows:printedRecords,scope_keys:fixture.scope_keys});
    }
    report.baseline_comparison=args['before-root']?{root:path.resolve(args['before-root']),
      result:'CASSCF newly covered; TDDFT native labels only; all existing numerical spectral fields and frequency datasets unchanged'}:null;
    fs.writeFileSync(args.out,JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
  } finally {await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
