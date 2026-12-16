// API-contract fixture for orbital selection and sequential generation. No chemistry is run.
const assert = require("node:assert/strict"), path = require("node:path");
const { chromium } = require("playwright");
const root = path.resolve(__dirname, "..");
const source = { mo_block_id: "mo-block-2", reference_type: "UHF", source_line: 80, status: "ready_for_validation", available_kinds: ["orbital", "electron-density"], diagnostics: [], channels: [
  { id: "beta/source:2", spin: "beta", mo_indices: [0, 11], occupations: [1, null] },
  { id: "alpha/source:2", spin: "alpha", mo_indices: [0, 3, 11], occupations: [1, .25, 0] }
] };
const field = id => ({ id, label: id, kind: "orbital", source: { backend_key: "retained" } });
(async () => {
  const { createServer } = await import("vite");
  const html = `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
  import React from '/node_modules/.vite/deps/react.js'; import ReactDOM from '/node_modules/.vite/deps/react-dom_client.js';
  import {VolumeGenerationControls} from '/src/modules/VolumeGenerationControls.tsx'; import '/src/modules/volumeWorkspace.css';
  function Fixture(){const [mount,setMount]=React.useState(0),[starts,setStarts]=React.useState(0),[results,setResults]=React.useState([]),[activity,setActivity]=React.useState(null),ticket=React.useRef(0);
    return React.createElement('main',{className:'volume-workspace',style:{width:'min(350px, calc(100vw - 24px))'}},
      React.createElement('button',{onClick:()=>{setMount(n=>n+1);setActivity(null)}},'Remount controls'),
      React.createElement('output',{id:'starts'},starts), React.createElement('pre',{id:'results'},JSON.stringify(results)),
      React.createElement('p',{id:'activity'},activity?.status+' '+activity?.message+' '+activity?.error),
      React.createElement('button',{onClick:()=>activity?.cancel()},'Cancel fixture generation'),
      React.createElement('div',{className:'volume-control-panel'},React.createElement(VolumeGenerationControls,{key:mount,jobId:'A',onImport:()=>{},onStart:()=>{setStarts(n=>n+1);return ++ticket.current},onComplete:(field,ticket,options)=>{setResults(v=>[...v,{id:field.id,ticket,options,source:field.source}]);return true},onActivity:setActivity})));
  }
  ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(Fixture));</script></body></html>`;
  const server = await createServer({ root, optimizeDeps: { include: ["react", "react-dom/client", "three"] }, server: { host: "127.0.0.1", port: 0 }, plugins: [{ name: "orbital-generation-fixture", configureServer(server) { server.middlewares.use((req,res,next) => { if(req.url!=="/__orbitals")return next();res.setHeader("Content-Type","text/html");server.transformIndexHtml(req.url,html).then(text=>res.end(text)); }); } }] });
  await server.listen(); const browser = await chromium.launch({ channel: "msedge", headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 1100 } });
    const tasks = new Map(), requests = [], deletes = [], errors = []; let sequence = 0, delayPost = false, pendingPost = null;
    page.on("pageerror", error => errors.push(error.message));
    const json = (route,body,status=200) => route.fulfill({status,contentType:"application/json",body:JSON.stringify(body)});
    await page.route("**/api/**", async route => {
      const request = route.request(), pathname = new URL(request.url()).pathname;
      if(pathname.endsWith("/wavefunctions")) return json(route,{job_id:"A",sources:[source,{...source,mo_block_id:"mo-block-3"}],diagnostics:[]});
      if(pathname==="/api/volumes/generate") {
        requests.push(request.postDataJSON());
        const task = {id:`task-${++sequence}`,status:"running",progress:.2,message:"Evaluating orbital grid",volume:null,error:null}; tasks.set(task.id,task);
        if(delayPost){delayPost=false;pendingPost=()=>json(route,task,202);return;}
        return json(route,task,202);
      }
      if(pathname.startsWith("/api/volumes/generations/")) {
        const id=pathname.split("/").pop(),task=tasks.get(id);
        if(request.method()==="DELETE"){deletes.push(id);task.status="cancelled";task.message="Generation cancelled.";}
        return json(route,task);
      }
      return json(route,{detail:pathname},404);
    });
    await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/__orbitals`);
    const controls=page.getByLabel("Generate field from wavefunction",{exact:true});
    const checkbox=(spin,index,occupation)=>controls.getByRole("checkbox",{name:`${spin} MO ${index}, occupation ${occupation}`,exact:true});
    const results=()=>page.locator("#results").innerText().then(JSON.parse);
    const wait=async condition=>{for(let i=0;i<150;i++){if(await condition())return;await page.waitForTimeout(40);}throw Error("Condition timed out");};
    const chooseSource=async()=>{await controls.getByLabel("Printed MO block",{exact:true}).selectOption("mo-block-2");await controls.getByLabel("Generated field property").selectOption("orbital");};
    const chooseThree=async()=>{await controls.getByRole("button",{name:"Clear selection",exact:true}).click();await checkbox("Alpha (α)",0,1).check();await checkbox("Beta (β)",0,1).check();await checkbox("Beta (β)",11,"unknown").check();};
    const finish=id=>tasks.set(id,{...tasks.get(id),status:"complete",progress:1,message:"Complete",volume:field(`field-${id}`)});
    await chooseSource();
    const alpha=controls.getByRole("region",{name:"Alpha (α) orbitals",exact:true}),beta=controls.getByRole("region",{name:"Beta (β) orbitals",exact:true});
    const a=await alpha.boundingBox(),b=await beta.boundingBox();assert.ok(a.x<b.x&&Math.abs(a.y-b.y)<1,"alpha and beta are aligned side by side even if the API lists beta first");
    assert.ok(await checkbox("Beta (β)",11,"unknown").isVisible(),"missing occupations are explicitly unknown");
    await controls.getByLabel("Find Alpha (α) orbital index").fill("3");
    assert.equal(await checkbox("Alpha (α)",0,1).count(),0);assert.ok(await checkbox("Beta (β)",0,1).isVisible(),"channel search is independent");
    await controls.getByLabel("Find Alpha (α) orbital index").fill("");
    await checkbox("Alpha (α)",0,1).check();await checkbox("Beta (β)",0,1).check();
    await controls.getByRole("button",{name:"Generate 2 orbitals",exact:true}).click();await wait(()=>requests.length===1);
    assert.equal(requests[0].channel,"alpha/source:2");assert.equal(requests[0].orbital_index,0);
    await page.waitForTimeout(800);assert.equal(requests.length,1,"second orbital waits for first completion");
    finish("task-1");await wait(()=>requests.length===2);
    assert.equal(requests[1].channel,"beta/source:2");assert.equal(requests[1].orbital_index,0);
    await wait(async()=>/Orbital 2 of 2/.test(await page.locator("#activity").innerText()));
    finish("task-2");await wait(async()=>(await results()).length===2);
    const firstResults=await results();assert.equal(await page.locator("#starts").innerText(),"1");assert.deepEqual(firstResults.map(item=>item.ticket),[1,1]);assert.ok(firstResults.every(item=>item.options.appendToScene));
    assert.equal(firstResults[0].source.backend_key,"retained");
    assert.deepEqual(firstResults[1].source.orbital_selection,{channel:"beta/source:2",spin:"beta",orbital_index:0,occupation:1,mo_block_id:"mo-block-2",source_route:"printed"});
    await chooseThree();await controls.getByRole("button",{name:"Generate 3 orbitals",exact:true}).click();await wait(()=>requests.length===3);
    finish("task-3");await wait(()=>requests.length===4);
    await page.getByRole("button",{name:"Cancel fixture generation",exact:true}).click();await wait(()=>deletes.includes("task-4"));
    await wait(async()=>/Completed fields are retained/.test(await page.locator("#activity").innerText()));
    await page.waitForTimeout(800);assert.equal(requests.length,4,"cancel stops all remaining orbitals");assert.equal((await results()).length,3);
    await controls.getByRole("button",{name:"Generate 3 orbitals",exact:true}).click();await wait(()=>requests.length===5);
    finish("task-5");await wait(()=>requests.length===6);
    tasks.set("task-6",{...tasks.get("task-6"),status:"failed",message:"Generation failed",error:"Fixture grid evaluation failed"});
    await wait(async()=>/Fixture grid evaluation failed/.test(await page.locator("#activity").innerText()));
    assert.match(await page.locator("#activity").innerText(),/1 of 3 orbitals generated/);await page.waitForTimeout(800);assert.equal(requests.length,6);assert.equal((await results()).length,4);
    await controls.getByLabel("Printed MO block",{exact:true}).selectOption("mo-block-3");
    assert.equal(await controls.locator('input[type="checkbox"]:checked').count(),0,"changing source clears both channels even when indices match");
    assert.ok(await controls.getByRole("button",{name:"Generate field",exact:true}).isDisabled());
    await controls.getByLabel("Printed MO block",{exact:true}).selectOption("mo-block-2");
    await checkbox("Beta (β)",11,"unknown").check();await checkbox("Alpha (α)",3,.25).check();
    delayPost=true;await controls.getByRole("button",{name:"Generate 2 orbitals",exact:true}).click();await wait(()=>pendingPost!==null);
    await page.getByRole("button",{name:"Cancel fixture generation",exact:true}).click();await pendingPost();pendingPost=null;
    await wait(()=>deletes.includes("task-7"));await page.waitForTimeout(800);assert.equal(requests.length,7,"cancel during initial POST cancels its returned ID and never starts the next orbital");
    delayPost=true;await controls.getByRole("button",{name:"Generate 2 orbitals",exact:true}).click();await wait(()=>pendingPost!==null);
    await page.getByRole("button",{name:"Remount controls",exact:true}).click();await pendingPost();pendingPost=null;
    await wait(()=>deletes.includes("task-8"));await page.waitForTimeout(800);assert.equal(requests.length,8);assert.equal((await results()).length,4,"unmounted queue cannot publish fields or start its next orbital");
    await chooseSource();await page.setViewportSize({width:390,height:844});
    const ma=await alpha.boundingBox(),mb=await beta.boundingBox();assert.ok(ma.x<mb.x&&Math.abs(ma.y-mb.y)<1);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"paired selectors fit the mobile width");
    await checkbox("Alpha (α)",0,1).check();await checkbox("Beta (β)",11,"unknown").check();
    await controls.getByText("Source details",{exact:true}).click();await controls.getByRole("button",{name:"Refresh source availability",exact:true}).click();
    await chooseSource();assert.equal(await controls.locator('input[type="checkbox"]:checked').count(),0,"refreshing source availability clears previous orbital identities");
    assert.deepEqual(errors,[]);
    console.log("PASS: paired channel selectors, exact occupations and unknown values, independent search, source reset, exact channel/index requests, sequential queue, stable scene ticket, cancellation, partial failure, pending-POST cleanup and mobile width.");
  } finally { await browser.close();await server.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
