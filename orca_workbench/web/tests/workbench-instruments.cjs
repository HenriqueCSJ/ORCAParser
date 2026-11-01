// One command for the retained specialist-instrument regressions; no ORCA runs.
const {spawn}=require("node:child_process");
const path=require("node:path");
const models=[
  "workbench-field-scope-models.cjs",
  "workbench-table-query-models.cjs",
  "workbench-named-spectra-models.cjs",
  "workbench-scoped-models.cjs",
  "workbench-snapshot-models.cjs",
  "workbench-plugin-interface.cjs",
  "workbench-molecule-engine-contract.cjs",
  "workbench-volume-slice-model.cjs",
  "workbench-molecule-connectivity.cjs",
  "workbench-molecule-export-model.cjs",
  "workbench-casscf-model.cjs", "workbench-bond-viewer-model.cjs", "workbench-bond-identity-model.cjs", "workbench-property-matrix-model.cjs", "workbench-spectra-model.cjs",
  "workbench-vibrations-model.cjs", "workbench-orbitals-model.cjs", "workbench-nbo-model.cjs", "workbench-excited-cmo-model.cjs",
  "workbench-optimization-model.cjs", "workbench-scf-model.cjs", "workbench-nto-identity.cjs",
  "workbench-population-solvation-model.cjs", "workbench-setup-model.cjs",
  "workbench-conformers-model.cjs", "workbench-surface-scan-model.cjs", "workbench-charge-spin-mapping.cjs"
];
const workflows=[
  "workbench-field-scopes-ui.cjs",
  "workbench-paged-tables-ui.cjs",
  "workbench-scoped-ui.cjs",
  "workbench-snapshot-ui.cjs",
  "workbench-optimization-viewer-ui.cjs",
  "workbench-molecule-canvas-ui.cjs",
  "workbench-bond-viewer-ui.cjs", "workbench-spectra-ui.cjs", "workbench-vibrations-ui.cjs",
  "workbench-orbitals-workflow.cjs", "workbench-nbo-workflow.cjs", "workbench-excited-cmo-ui.cjs", "workbench-epr-selection.cjs",
  "workbench-scf-ui.cjs", "workbench-population-solvation-workflow.cjs", "workbench-property-viewers.cjs",
  "workbench-setup-ui.cjs", "workbench-conformers-workflow.cjs", "workbench-scientist-workflow.cjs", "workbench-job-details.cjs"
];
async function main() {
  const mode=process.argv[2]||"all";
  if(!["all","models","ui"].includes(mode))throw new Error(`Unknown instrument test group: ${mode}`);
  let server;
  const env={...process.env};
  try {
    if(mode!=="models") {
      const {createServer}=await import("vite");
      server=await createServer({root:path.resolve(__dirname,".."),logLevel:"error",server:{host:"127.0.0.1",port:0,open:false}});
      await server.listen();
      env.WORKBENCH_URL=env.WORKBENCH_BASE_URL=`http://127.0.0.1:${server.httpServer.address().port}/`;
    }
    const tests=mode==="models"?models:mode==="ui"?workflows:[...models,...workflows];
    const failures=[];
    for(const file of tests) {
      console.log(`Running ${file}`);
      const code=await new Promise((resolve,reject)=>{
        const child=spawn(process.execPath,[path.join(__dirname,file)],{cwd:path.resolve(__dirname,".."),env,stdio:"inherit",windowsHide:true});
        child.once("error",reject);child.once("exit",resolve);
      });
      if(code!==0)failures.push(`${file} (exit ${code})`);
    }
    if(failures.length)throw new Error(`${failures.length}/${tests.length} instrument suites failed: ${failures.join(", ")}`);
    console.log(`PASS: ${tests.length} specialist instrument suites (${mode}).`);
  } finally {if(server)await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
