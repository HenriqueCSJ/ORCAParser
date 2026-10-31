// Real parser-to-built-UI smoke. Uses retained repository outputs, never launches ORCA.
// Start the local backend first; WORKBENCH_URL selects it. No artifact exports are written.
const assert=require("node:assert/strict");
const path=require("node:path");
const fs=require("node:fs");
const {chromium}=require("playwright");
async function main() {
  const url=process.env.WORKBENCH_URL||"http://127.0.0.1:8767/";
  const browser=await chromium.launch({channel:process.env.WORKBENCH_BROWSER_CHANNEL||"msedge",headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1600,height:1050}});
    const errors=[];page.on("pageerror",error=>errors.push(String(error)));
    await page.route("**/api/batches",async route=>{
      if(route.request().method()!=="POST")return route.continue();
      const data=route.request().postDataJSON();
      data.export_options={...data.export_options,write_json:false,write_csv:false,write_markdown:false,write_hdf5:false,compare_markdown:false};
      await route.continue({postData:JSON.stringify(data)});
    });
    await page.goto(url);
    const responsePromise=page.waitForResponse(response=>new URL(response.url()).pathname==="/api/batches"&&response.request().method()==="POST");
    await page.getByRole("button",{name:"Load samples",exact:true}).click();
    const batch=await (await responsePromise).json();
    let result=batch;
    const deadline=Date.now()+180000;
    while(result.status!=="finished"&&Date.now()<deadline) {
      await new Promise(resolve=>setTimeout(resolve,1000));
      result=await (await page.request.get(`${url.replace(/\/$/,"")}/api/batches/${batch.id}`)).json();
    }
    assert.equal(result.status,"finished","Retained sample parsing finishes");
    assert.ok(result.jobs.length>=1);
    assert.ok(result.jobs.every(job=>job.status==="parsed"),JSON.stringify(result.jobs.map(job=>({name:job.name,status:job.status,error:job.error}))));
    const visited=new Set();let inspections=0;let savedVibration=false;
    const folder=path.resolve(__dirname,"../../../output/playwright");fs.mkdirSync(folder,{recursive:true});
    for(let index=0;index<result.jobs.length;index++) {
      const detailsReady=index===0?Promise.resolve():page.waitForResponse(response=>response.url().includes(`/api/jobs/${result.jobs[index].id}/properties`)&&response.ok());
      await page.locator(".job-list .job-row").nth(index).click();
      await detailsReady;
      await page.waitForFunction(()=>Array.from(document.querySelectorAll(".stage-header button")).some(button=>button.textContent.includes("Export view JSON")&&!button.disabled));
      const buttons=page.locator(".domain-nav button");
      const labels=await buttons.allTextContents();
      for(const label of labels) {
        const button=buttons.filter({hasText:label.trim()});
        if(await button.count()!==1||await button.isDisabled())continue;
        await button.click();
        await page.locator(".stage-header").waitFor();
        assert.ok((await page.locator(".analysis-stage").innerText()).trim().length>0);
        visited.add(label.trim());inspections++;
        if(label.trim()==="Vibrations") {
          const coordinates=page.getByLabel("Vibration geometry source",{exact:true});
          if(await coordinates.count()&&await coordinates.inputValue()===""&&await coordinates.locator("option").count()>1)await coordinates.selectOption({index:1});
          const box=await page.locator(".vibration-molecule-mode-panel").boundingBox();
          assert.ok(box&&box.x+box.width<=1601,"Mode inspection stays inside the desktop viewport");
          const contentRight=await page.locator(".vibration-molecule-mode-panel > *").evaluateAll(elements=>Math.max(...elements.map(element=>element.getBoundingClientRect().right)));
          const selectBox=await coordinates.boundingBox();
          assert.ok(contentRight<=1601&&selectBox&&selectBox.x+selectBox.width<=1601,"Long geometry paths and shared viewer content cannot overflow the pane");
          await page.screenshot({path:path.join(folder,"specialist-retained-vibrations.png"),fullPage:false});savedVibration=true;
        }
      }
      console.log(`Inspected ${path.basename(path.dirname(result.jobs[index].path))}/${result.jobs[index].name}: ${labels.map(label=>label.trim()).join(", ")}`);
    }
    assert.ok(inspections>10,`Expected scientific module navigation; inspected ${inspections}`);
    assert.deepEqual(errors,[]);
    if(!savedVibration)await page.screenshot({path:path.join(folder,"specialist-retained-last-module.png"),fullPage:false});
    console.log(`PASS: ${result.jobs.length} retained output files parsed; ${inspections} module entries (${visited.size} distinct); no page errors; parser artifact writing disabled.`);
  } finally {await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
