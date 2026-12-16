// Source-scoped tensor and export checks; synthetic parser payloads only.
const assert=require("node:assert/strict");
const path=require("node:path");
const {chromium}=require("playwright");
async function main(){
 const {createServer}=await import("vite");
 const server=await createServer({root:path.resolve(__dirname,".."),logLevel:"error",server:{host:"127.0.0.1",port:5192,strictPort:true,open:false}});
 let browser;
 try{
  await server.listen();
  const model=await server.ssrLoadModule("/src/modules/eprTensorSelection.ts");
  const component=await server.ssrLoadModule("/src/modules/EprWorkspace.tsx");
  const nuclei=Array.from({length:12},(_,index)=>({atom_index:index,element:"N",isotope:"14N",principal_components:{"A(Tot)":{values_MHz:[index,index+1,index+2]}}}));
  nuclei.push({atom_index:12,element:"N",isotope:"14N",principal_components:{"A(Tot)":{values_MHz:[1,null,3],A_iso_MHz:8}}});
  nuclei.push({atom_index:13,element:"N",total_HFC_matrix_MHz:[[1,4,0],[4,2,0],[0,0,3]]});
  nuclei.push({atom_index:14,element:"H",isotope:1,principal_components:{"A(Tot)":{values_MHz:[0,0,0]}}});
  const epr={g_tensor:{breakdown:{"g(tot)":{values:[2.01,2.02,2.03],iso:2.02}}},zero_field_splitting:{"D_cm-1":0.3,E_over_D:0.1},hyperfine:{nuclei}};
  const blocks=[{label:"CASSCF",g_matrices:[{g_factors:{x:3,y:3.1,z:3.2,iso:3.1}}],d_tensors:[{"D_cm-1":5,E_over_D:0.2}]},{label:"NEVPT2",g_matrices:[],d_tensors:[{"D_cm-1":9}]}];
  assert.equal(model.selectEprTensorSource(epr,blocks,"").key,"epr");
  const second=model.selectEprTensorSource(epr,blocks,"qdpt:1");assert.equal(second.epr,null);assert.equal(second.gMatrices.length,0);assert.equal(second.selectedD["D_cm-1"],9);
  assert.deepEqual(component.eprPrincipalGValues({g_matrix:[[2,0.4,0],[0.4,3,0],[0,0,4]]}),[null,null,null],"Cartesian diagonal is not principal g");
  const rows=component.buildEprHyperfineSummaryRows(nuclei);assert.equal(rows.length,15,"Zero and missing nuclei remain present");
  assert.deepEqual(rows.find(row=>row.label.includes("#13")).principalMHz,[null,null,null],"Cartesian A diagonal is not principal A");
  const snippet=component.buildEprEasySpinSnippet({spinS:0.5,gx:2,gy:2,gz:2,gIso:2,dValue:null,eOverD:null,hyperfineRows:rows,qdptBlocks:[],gMatrices:[],dTensors:[]});
  assert.match(snippet,/\b1(?:\.0+)? NaN 3(?:\.0+)?;/,"Missing principal values are not replaced by Aiso orzero");
  assert.ok(snippet.includes("isotope not reported"));
  assert.ok(snippet.includes("#11"),"Draft includes nuclei after eighth");
  assert.match(snippet,/\b0(?:\.0+)? 0(?:\.0+)? 0(?:\.0+)?;/,"Reported zero tensor retained");
  browser=await chromium.launch({channel:process.env.WORKBENCH_BROWSER_CHANNEL||"msedge",headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});const page=await context.newPage(),errors=[];page.on("pageerror",error=>errors.push(String(error)));
  const properties={epr,casscf:{relativistic:{qdpt_blocks:blocks}}};
  const job={id:"epr",batch_id:"fixture",name:"epr-fixture.out",path:"/fixture/epr.out",status:"parsed",warnings:[],output_paths:[]};const batch={id:"fixture",status:"finished",jobs:[job]};
  await page.route("**/api/**",async route=>{const name=new URL(route.request().url()).pathname;let body;
   if(name==="/api/health")body={ok:true,name:"EPR fixture",version:"test"};else if(name==="/api/plugin-options")body={options:[]};else if(name==="/api/sample-files")body={files:[{...job,parent:"/fixture"}]};else if(name==="/api/batches"||name==="/api/batches/fixture")body=batch;else if(name.endsWith("/properties"))body={properties,property_keys:Object.keys(properties)};else if(name.endsWith("/provenance"))body={warnings:[]};else if(name.endsWith("/snapshots"))body={snapshots:{}};else throw Error(name);await route.fulfill({status:200,contentType:"application/json",body:JSON.stringify(body)});});
  await page.goto("http://127.0.0.1:5192");await page.getByRole("button",{name:"Load samples",exact:true}).click();await page.getByRole("button",{name:"EPR",exact:true}).click();
  const picker=page.getByRole("combobox",{name:"EPR tensor source",exact:true});assert.equal(await picker.inputValue(),"epr");assert.ok((await page.locator(".epr-hero-panel").innerText()).includes("2.0200000"));
  await picker.selectOption("qdpt:0");assert.ok((await page.locator(".epr-hero-panel").innerText()).includes("3.1000000"));
  await picker.selectOption("qdpt:1");const text=await page.locator(".epr-hero-panel").innerText();assert.ok(!text.includes("3.1000000")&&!text.includes("2.0200000"));assert.ok(text.includes("9.000000"));
  const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("button",{name:"Export selected tensor source",exact:true}).click()]);let content="";for await(const chunk of await download.createReadStream())content+=chunk;const exported=JSON.parse(content);assert.equal(exported.source.qdpt_block_index,1);assert.equal(exported.data.label,"NEVPT2");assert.equal(exported.data.g_matrices.length,0);
  await picker.selectOption("epr");await page.getByLabel("Hyperfine nuclei shown",{exact:true}).selectOption("0");assert.equal(await page.locator(".epr-panel").filter({has:page.getByLabel("Hyperfine nuclei shown",{exact:true})}).locator(".epr-card").count(),15);
  assert.deepEqual(errors,[]);await context.close();console.log("PASS: isolated EPR/QDPT source switching and download, no cross-source fallback, all15 nuclei, incomplete/zero tensor export semantics and no diagonal-as-principal substitution.");
 }finally{if(browser)await browser.close();await server.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
