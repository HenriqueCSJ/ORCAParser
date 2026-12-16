// Complete shared-model comparison. Pass --root REPO --fixtures-dir PRIVATE_DIR --out EXTERNAL_JSON.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {createRequire} = require('node:module');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const args = Object.fromEntries(process.argv.slice(2).reduce((all,value,i,array)=>{if(i%2===0)all.push([value.slice(2),array[i+1]]);return all;},[]));
async function main() {
  assert.ok(args.root && args['fixtures-dir'] && args.out);
  const root=path.resolve(args.root), web=path.join(root,'orca_workbench/web');
  const dependencyRequire=createRequire(path.join(web,'package.json'));
  const {createServer}=await import(pathToFileURL(dependencyRequire.resolve('vite')).href);
  const server=await createServer({root:web,logLevel:'error',server:{middlewareMode:true}});
  const load=file=>server.ssrLoadModule('/src/'+file);
  try {
    const selectors=await load('workbenchModules/moduleSelectors.ts');
    const bonds=await load('modules/bondOrderSources.ts');
    const charge=await load('modules/ChargeSpinWorkspace.tsx');
    const cas=await load('modules/casscfWorkflowModel.ts');
    const cmo=await load('modules/nboCmoModel.ts');
    const geometry=await load('modules/geometryTables.ts');
    const registry=await load('workbenchModules/registry.tsx');
    const bonding=await load('modules/BondingWorkspace.tsx');
    const excited=await load('modules/ExcitedStatesWorkspace.tsx');
    const multireference=await load('modules/MultiReferenceWorkspace.tsx');
    const architecture=await load('workbenchModules/pluginArchitecture.ts');
    const spectra=await load('workbenchModules/spectralDatasets.ts');
    const snapshots=fs.existsSync(path.join(web,'src/workbenchModules/snapshotMemo.ts'))?await load('workbenchModules/snapshotMemo.ts'):null;
    const bindings=new Proxy({countBondingPanels:bonding.countBondingWorkbenchPanels,countChargeSpinPanels:charge.countChargeSpinWorkbenchPanels,
      countTransitionOrbitalPanels:excited.countTransitionOrbitalWorkbenchPanels,countCasscfPanels:multireference.countCasscfWorkbenchPanels},
      {get:(target,key)=>key in target?target[key]:()=>null});
    const plugins=registry.createWorkbenchModuleRegistry(bindings);
    const report={source_root:root,snapshots_registered:Boolean(snapshots),cases:[]};
    const digest=value=>crypto.createHash('sha256').update(JSON.stringify(value,(_,v)=>v instanceof Map?{map_entries:[...v.entries()]}:v)).digest('hex');
    for(const name of ['casscf','tddft','frequencies']) {
      const fixture=JSON.parse(fs.readFileSync(path.join(args['fixtures-dir'],name+'.json'),'utf8'));
      const originalData=JSON.stringify(fixture.properties.properties);
      if(snapshots) snapshots.markWorkbenchSnapshot(fixture.job);
      const input=args.scoped==='true'?{...fixture.properties,catalog:fixture.catalog}:fixture.properties;
      if(args.scoped==='true') assert.ok(fixture.catalog,'Scoped comparisons require a protocol fixture');
      const properties=snapshots?snapshots.adoptPropertySnapshot(input):input;
      const keys=properties.property_keys,tables=selectors.collectTableDatasets(properties,keys);
      const atoms=geometry.extractGeometryAtoms(tables.find(geometry.isGeometryTable)||null);
      const states=properties.properties.casscf?cas.buildCasscfScientificStates(properties.properties.casscf):[];
      const manifest=architecture.buildOverviewPluginArchitectureManifest(plugins,{job:fixture.job,properties,visibleKeys:keys,tables});
      delete manifest.generatedAt;
      const values={bond_sources:bonds.buildBondOrderSources(properties,[]),bonds_with_coordinates:bonds.buildBondOrderSources(properties,atoms),
        population_schemes:charge.buildChargeSpinSchemes(properties,tables,atoms),casscf_states:states,casscf_exports:states.map(cas.casscfStateExportRow),
        cmo_lookup:cmo.buildNboCmoLookup(properties.properties.nbo||null),domains:selectors.buildDomainItems(plugins,fixture.job,properties,keys,tables),
        architecture:manifest,spectral_datasets:spectra.buildWorkbenchSpectralDatasets(properties,tables)};
      const fingerprints=Object.fromEntries(Object.entries(values).map(([key,value])=>[key,digest(value)]));
      const dependencyChecks=[];
      if(args.scoped==='true') {
        const partialContext=id=>{
          const plugin=plugins.find(plugin=>plugin.id===id), declaration=plugin.dataScope({catalog:fixture.catalog,job:fixture.job,visibleKeys:keys});
          const field_scopes=Object.fromEntries(Object.entries(declaration.fields??{}).map(([key,names])=>[key,
            Object.fromEntries(names.map(name=>[name,snapshots.markWorkbenchSnapshot({value:properties.properties[key][name]})]))]));
          const partial=snapshots.adoptPropertySnapshot({...properties,properties:Object.fromEntries(declaration.keys.map(key=>[key,properties.properties[key]])),field_scopes});
          return {job:fixture.job,properties:partial,visibleKeys:keys,tables:selectors.collectTableDatasets(partial,keys)};
        };
        for(const plugin of plugins) {
          const full={job:fixture.job,properties,visibleKeys:keys,tables}, partial=partialContext(plugin.id);
          const before=plugin.count(full), after=plugin.count(partial);
          assert.equal(after,before,`${name}/${plugin.id}/dependency count`);
          if(plugin.isAvailable) assert.equal(plugin.isAvailable(partial,after),plugin.isAvailable(full,before),`${name}/${plugin.id}/availability`);
          dependencyChecks.push(plugin.id);
        }
        const bondContext=partialContext('bonding'), populationContext=partialContext('charges'), spectralContext=partialContext('spectra');
        assert.equal(digest(bonds.buildBondOrderSources(bondContext.properties,atoms)),fingerprints.bonds_with_coordinates,`${name}/scoped bonds`);
        assert.equal(digest(charge.buildChargeSpinSchemes(populationContext.properties,populationContext.tables,atoms)),fingerprints.population_schemes,`${name}/scoped populations`);
        assert.equal(digest(spectra.buildWorkbenchSpectralDatasets(spectralContext.properties,spectralContext.tables)),fingerprints.spectral_datasets,`${name}/scoped spectra`);
        if(properties.properties.casscf) {
          const {getCasscfAnalysisObject}=await load('workbenchModules/propertyFields.ts');
          const mr=partialContext('multireference');
          assert.equal(digest(cas.buildCasscfScientificStates(getCasscfAnalysisObject(mr.properties))),fingerprints.casscf_states,`${name}/scoped CASSCF states`);
        }
      }
      const row={case:name,table_count:tables.length,atom_count:atoms.length,fingerprints,...(dependencyChecks.length?{dependency_checks:dependencyChecks}:{})};
      assert.ok(JSON.stringify(fixture.properties.properties)===originalData,`${name}: shared models mutated parser-owned data`);
      report.cases.push(row);
      console.log(name,tables.length,'tables; complete model fingerprints recorded');
    }
    fs.writeFileSync(args.out,JSON.stringify(report,null,2));
  } finally {await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
