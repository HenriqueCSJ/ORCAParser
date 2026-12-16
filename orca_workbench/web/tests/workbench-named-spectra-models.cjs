const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');

async function main() {
  const {createServer} = await import('vite');
  const server = await createServer({root:path.resolve(__dirname,'..'),logLevel:'error',server:{middlewareMode:true,hmr:false}});
  try {
    const {collectTableDatasets} = await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const {buildWorkbenchSpectralDatasets} = await server.ssrLoadModule('/src/workbenchModules/spectralDatasets.ts');
    const {buildSpectralStickExportRows} = await server.ssrLoadModule('/src/modules/spectraMasterModel.ts');
    const {adoptPropertySnapshot:adopt,markWorkbenchSnapshot:mark} = await server.ssrLoadModule('/src/workbenchModules/snapshotMemo.ts');
    const {builtinDataScope} = await server.ssrLoadModule('/src/workbenchModules/builtinDataScopes.ts');
    const row = extra => ({from:'0-4A',to:'1-4A',from_root:0,to_root:1,from_multiplicity:4,to_multiplicity:4,
      from_irrep:'A',to_irrep:'A',energy_eV:3,wavelength_nm:413.3,'energy_cm-1':24196.6,
      source_table:'native electric dipole',spectrum_kind:'absorption_electric_dipole',soc_corrected:false,...extra});
    await test('unknown producer named blocks reach the common engine with stable old tables and native provenance', () => {
      const absorption=row({oscillator_strength:0,to:'116-2.1A',to_multiplicity:2.1}), cd=row({rotatory_strength_1e40_cgs:-.32833,spectrum_kind:'cd_electric_dipole'});
      const raw={property_keys:['future_plugin'],properties:{future_plugin:{'bundles.v1':[null,{key:'driver_a',title:'Native UV, CD spectra',absorption:[null,absorption],cd:[cd]}],flat:[{n:1}]}}};
      const unchanged=JSON.stringify(raw), tables=collectTableDatasets(raw,raw.property_keys);
      assert.equal(tables[1].id,'future_plugin:future_plugin.flat:1'); assert.equal(tables.length,4);
      const datasets=buildWorkbenchSpectralDatasets(raw,tables);
      assert.equal(datasets.length,2); assert.deepEqual(datasets.map(x=>x.kind),['uv-vis-absorption','electronic-cd']);
      assert.deepEqual(datasets.map(x=>x.primarySignal.unit),['dimensionless','10^-40 cgs']);
      assert.ok(datasets.every(x=>x.source.adapter==='electronic-table'&&x.source.block.key==='driver_a'));
      const stick=datasets[0].sticks[0];
      assert.equal(stick.sourceRowIndex,1); assert.equal(stick.label,'0-4A → 116-2.1A');
      assert.equal(stick.metadata.sourceRow.to_multiplicity,2.1);
      assert.equal(stick.value,0); assert.strictEqual(stick.metadata.sourceRow,absorption);
      assert.equal(stick.metadata.wavelengthNm,413.3); assert.equal(stick.metadata.wavenumberCm1,24196.6);
      const [exported]=buildSpectralStickExportRows(datasets[0],[{datasetId:datasets[0].id,key:stick.id,label:stick.label,x:stick.x,scaledIntensity:stick.value,rawX:stick.x,rawY:stick.value,source:stick}],'eV');
      assert.equal(exported.source_row,2); assert.equal(exported.source_block,'driver_a');
      assert.equal(exported.soc_corrected,false); assert.strictEqual(exported.source_record_json,absorption);
      assert.equal(JSON.stringify(raw),unchanged);
    });
    await test('different gauges and SOC contexts never share a curve or lose original row indices', () => {
      const raw={property_keys:['extension'],properties:{extension:{blocks:[{key:'run',title:'UV and CD',transitions:[
        row({oscillator_strength:.1}),row({oscillator_strength:.2,spectrum_kind:'absorption_velocity_dipole',source_table:'native velocity dipole'}),
        row({oscillator_strength:.3}),row({rotatory_strength_1e40_cgs:-0,spectrum_kind:'cd_electric_dipole'}),
        row({oscillator_strength:.4,soc_corrected:true})]}]}}};
      const datasets=buildWorkbenchSpectralDatasets(raw,collectTableDatasets(raw,raw.property_keys));
      assert.equal(datasets.length,4);
      assert.deepEqual(datasets.map(x=>x.sticks.map(s=>s.sourceRowIndex)),[[0,2],[1],[3],[4]]);
      assert.equal(new Set(datasets.map(x=>x.id)).size,4);
      assert.equal(datasets[2].kind,'electronic-cd'); assert.ok(Object.is(datasets[2].sticks[0].value,-0));
      assert.equal(datasets[3].source.group.soc,true);
    });
    await test('catalog metadata discovers a named source before rows load and materializes the same datasets', () => {
      const block={key:'plugin_driver',title:'UV, CD',segments:['spectra','0']};
      const table={id:'unknown:unknown.spectra.0.absorption:1',propertyKey:'unknown',path:'unknown.spectra.0.absorption',segments:['spectra','0','absorption'],block,columns:['energy_eV','oscillator_strength','from','to'],row_count:1,all_rows_are_objects:true};
      const catalog=mark({schema:'orca-workbench/property-catalog.v1',revision:1,job:{id:'a',status:'parsed',result_revision:1},property_keys:['unknown'],sections:[],tables:[table]});
      const required=builtinDataScope('spectra')({catalog,job:catalog.job,visibleKeys:catalog.property_keys});
      assert.deepEqual(required,{keys:['unknown'],available:true});
      const properties=adopt({catalog,property_keys:catalog.property_keys,properties:{unknown:{spectra:[{key:block.key,title:block.title,absorption:[row({oscillator_strength:.2})]}]}}});
      const tables=collectTableDatasets(properties,mark(properties.property_keys)), dataset=buildWorkbenchSpectralDatasets(properties,tables)[0];
      assert.equal(dataset.source.tableId,table.id); assert.equal(dataset.primarySignal.kind,'oscillator-strength');
      assert.equal(dataset.source.block.title,'UV, CD');
      assert.strictEqual(buildWorkbenchSpectralDatasets(properties,tables)[0],dataset);
    });
    await test('named discovery retains ancestor cycle guards without expanding atomic row metadata', () => {
      const block={key:'a',title:'Spectrum',rows:[row({oscillator_strength:.1})]};
      const plugin={blocks:[block],atomic:[{atom:0,orbitals:[{charge:1}]}]};
      block.parent=plugin; block.cycle=block;
      const tables=collectTableDatasets({property_keys:['plugin'],properties:{plugin}},['plugin']);
      assert.deepEqual(tables.map(table=>table.path),['plugin.blocks','plugin.atomic','plugin.blocks.0.rows']);
    });
  } finally {await server.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
