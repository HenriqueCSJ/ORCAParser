// Synthetic interaction regressions for the shared viewer, not scientific figures.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const webRoot = path.resolve(__dirname, "..");
const output = path.resolve(webRoot, "../../output/playwright/molecule-interaction");
const cases = [
  { name: "svg", count: 30, renderer: "svg" },
  { name: "canvas", count: 420, renderer: "canvas" },
  { name: "volume", count: 30, renderer: "webgl-volume" },
  { name: "compact", count: 30, renderer: "svg", compact: true },
  { name: "volume-empty", count: 0, renderer: "webgl-volume", densityFit: true },
  { name: "fit-bounds", count: 30, renderer: "webgl-volume", densityFit: true }
].filter(item => !process.env.WORKBENCH_INTERACTION_CASES || process.env.WORKBENCH_INTERACTION_CASES.split(",").includes(item.name));

function fixtureHtml(testCase) {
  return `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
    import React from '/node_modules/.vite/deps/react.js';
    import ReactDOM from '/node_modules/.vite/deps/react-dom_client.js';
    import { MoleculeViewer } from '/src/modules/MoleculeViewer.tsx';
    import '/src/styles.css'; import '/src/workbenchTheme.css';
    const testCase = ${JSON.stringify(testCase)};
    const columns = testCase.count > 100 ? 20 : 10;
    const atoms = Array.from({ length: testCase.count }, (_, i) => {
      const symbol = ['C','N','O'][i % 3], x = i % columns * 1.45, y = Math.floor(i / columns) * 2.8, z = Math.sin(i * .6) * .5;
      return {row:i + 1, label:symbol + (i + 1), symbol, x, y, z, xAng:x, yAng:y, zAng:z};
    });
    const bonds = atoms.flatMap((atom, i) => i % columns === columns - 1 || i === atoms.length - 1 ? [] : [{
      from:atom, to:atoms[i + 1], distanceAng:Math.hypot(atom.x - atoms[i + 1].x, atom.y - atoms[i + 1].y, atom.z - atoms[i + 1].z), bondOrder:1, source:'parser'
    }]);
    const volumeScene = testCase.renderer === 'webgl-volume' ? {
      source:{label:'Fabricated triangle interaction fixture', units:'arbitrary', isovalue:.02},
      surfaces:[{id:'synthetic-surface',positions:new Float32Array([0,0,0, 4,0,0, 0,4,0]),normals:new Float32Array([0,0,1, 0,0,1, 0,0,1]),indices:new Uint32Array([0,1,2]),color:'#dd8c50',opacity:.7}],
      gridCorners:[[0,0,0],[13,6,1]],legend:[{color:'#dd8c50',label:'Fabricated surface'}]
    } : null;
    const propertySchemes = testCase.name === 'svg' ? [{
      id: 'fixture-charge', label: 'Fixture charges', kind: 'charge', provenance: 'test', sourcePriority: 0,
      min: -.2, max: .2, maxAbs: .2, net: 0, rows: atoms.map(atom => ({
        atomRow: atom.row, atomIndex: atom.row - 1, symbol: atom.symbol, label: atom.label,
        value: atom.row % 2 ? -.2 : .2, schemeId: 'fixture-charge', schemeLabel: 'Fixture charges', kind: 'charge'
      }))
    }] : undefined;
    function Harness() {
      const [projection,setProjection] = React.useState('free');
      const [labels,setLabels] = React.useState(false);
      const [generation,setGeneration] = React.useState(0);
      const [mounted,setMounted] = React.useState(true);
      const [,rerender] = React.useReducer(value=>value+1,0);
      const protocolRef = React.useRef(null);
      const [protocolJson,setProtocolJson] = React.useState('');
      const [boundScale,setBoundScale] = React.useState(0);
      const fitReferenceAtoms = React.useMemo(()=>boundScale ? [0,1,2,3,4,5,6,7].map(i=>{
        const x = 6 + (i&1 ? 14 : -14) * boundScale, y = 3 + (i&2 ? 9 : -9) * boundScale, z = (i&4 ? 4 : -4) * boundScale;
        return {row:1000+i,label:'grid',symbol:'X',x,y,z,xAng:x,yAng:y,zAng:z};
      }) : null,[boundScale]);
      return React.createElement('main',{className:'analysis-stage',style:{width:'780px',maxWidth:'100%',margin:'0 auto',height:'auto',overflow:'visible'}},
        React.createElement('p',null,'Synthetic software interaction fixture; no calculated molecule or scientific export.'),
        React.createElement('button',{onClick:()=>{setGeneration(value=>value+1);setProjection('free');setMounted(true);}},'Reset fixture'),
        React.createElement('button',{onClick:()=>setMounted(value=>!value)},'Toggle viewer'),
        React.createElement('button',{onClick:rerender},'Rerender parent'),
        testCase.name==='fit-bounds' && React.createElement('button',{onClick:()=>setBoundScale(value=>value?value*2:1)},'Expand fit bounds'),
        React.createElement('button',{onClick:()=>setProtocolJson(JSON.stringify({callable:typeof protocolRef.current==='function',protocol:typeof protocolRef.current==='function'?protocolRef.current():null}))},'Read protocol JSON'),
        React.createElement('output',{id:'protocol-json',hidden:true},protocolJson),
        mounted && React.createElement(MoleculeViewer,{key:generation,job:null,atoms,bonds,projection,showLabels:labels,dipole:null,
          propertySchemes,preferredPropertySchemeId:propertySchemes?.[0].id,volumeScene,fitReferenceAtoms,viewProtocolRef:protocolRef,controlsVariant:testCase.compact?'hidden':'full',onProjectionChange:setProjection,onShowLabelsChange:setLabels}));
    }
    ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(Harness));
  </script></body></html>`;
}

async function settle(page) {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

async function camera(viewer) {
  return viewer.evaluate(svg => ({
    rotation: [svg.dataset.rotationX, svg.dataset.rotationY, svg.dataset.rotationZ].map(Number),
    pan: svg.dataset.scenePan.split(",").map(Number),
    zoom: Number(svg.dataset.sceneZoom), fit: Number(svg.dataset.fitScale),
    dragging: svg.classList.contains("dragging"), live: svg.dataset.liveFit
  }));
}

async function point(viewer, x = .88, y = .83) {
  return viewer.evaluate((svg, fraction) => {
    const box = svg.viewBox.baseVal;
    const p = new DOMPoint(box.x + box.width * fraction.x, box.y + box.height * fraction.y).matrixTransform(svg.getScreenCTM());
    return { x: p.x, y: p.y };
  }, { x, y });
}

async function drag(page, from, delta, button = "left", steps = 8) {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down({ button });
  await page.mouse.move(from.x + delta.x, from.y + delta.y, { steps });
  await page.mouse.up({ button });
  await settle(page);
}

async function atomPoint(page, viewer, renderer) {
  if (renderer !== "svg" && await viewer.locator(".molecule-atom.inspected").count() === 0) {
    const canvas = viewer.locator("canvas");
    await canvas.focus();
    await canvas.press("Home");
    await canvas.press("Enter");
    await settle(page);
  }
  const found = await viewer.evaluate(svg => {
    const nodes = [...svg.querySelectorAll(".molecule-atom.inspected .molecule-local-env-ring, .molecule-atom-core")].reverse();
    for (const node of nodes) {
      const p = new DOMPoint(Number(node.getAttribute("cx")), Number(node.getAttribute("cy"))).matrixTransform(node.getScreenCTM());
      const hit = document.elementFromPoint(p.x, p.y);
      if (hit && svg.contains(hit)) return {x:p.x,y:p.y};
    }
    return null;
  });
  assert.ok(found, "A visible atom is available for an actual pointer gesture");
  return found;
}

async function runCase(browser, url, testCase) {
  const context = await browser.newContext({ viewport: { width: 1200, height: 1040 } });
  const page = await context.newPage(), errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const result = { name: testCase.name, atomCount: testCase.count, checks: [] };
  const check = name => { result.checks.push(name); console.log(`${testCase.name}: ${name}`); };
  try {
    await page.goto(`${url}/__molecule_interaction/${testCase.name}`);
    const viewer = page.locator("#moleculeStructurePlot");
    await viewer.waitFor(); await viewer.scrollIntoViewIfNeeded(); await settle(page);
    if (testCase.renderer !== "svg") {
      await viewer.locator("canvas").waitFor();
      await page.waitForFunction(count => Number(document.querySelector("#moleculeStructurePlot canvas")?.dataset.renderedAtoms) === count, testCase.count);
    }
    await page.waitForFunction(renderer => document.querySelector("#moleculeStructurePlot")?.dataset.renderer === renderer, testCase.renderer);
    assert.equal(await viewer.getAttribute("data-visible-atom-count"), String(testCase.count));
    assert.equal(await viewer.getAttribute("data-live-fit"), "false", "Live fitting is opt-in");
    const liveFit = page.getByRole("checkbox", { name: "Live fit", exact: true });
    assert.equal(await liveFit.isChecked(), false);
    const initial = await camera(viewer);
    assert.ok(initial.fit > 0 && Number.isFinite(initial.fit), "Fit scale is observable and finite");

    const initialAtoms = await viewer.locator(".molecule-atom-core").count();
    await drag(page, await atomPoint(page, viewer, testCase.renderer), { x: 45, y: 17 });
    let current = await camera(viewer);
    assert.notDeepEqual(current.rotation, initial.rotation, "Drag starts on an atom, not only empty background");
    assert.equal(current.fit, initial.fit, "Rotation never changes the fixed fit scale");
    assert.equal(current.dragging, false);
    check("atom-start rotation and fixed scale");

    const expand = page.getByRole("button", { name: "Fullscreen molecular viewer", exact: true });
    if (testCase.renderer === "webgl-volume") {
      assert.equal(await expand.count(), 0, "The volume workspace owns its fullscreen command");
    } else {
      const original = await camera(viewer);
      const originalBox = await viewer.boundingBox();
      const svg = await viewer.elementHandle();
      const scale = page.locator(".molecule-inline-property-scale").filter({ hasText: "Fixture charges" });
      if (testCase.name === "svg") await scale.waitFor();
      await expand.press("Enter");
      const exit = page.getByRole("button", { name: "Exit molecular fullscreen", exact: true });
      await exit.waitFor();
      await page.waitForFunction(element => {
        const box = element.getBoundingClientRect();
        return document.fullscreenElement?.contains(element) && box.width > innerWidth * .92 &&
          box.height > innerHeight * .65 && Math.abs(element.viewBox.baseVal.width - box.width) <= 2;
      }, svg);
      assert.deepEqual((await camera(viewer)).rotation, original.rotation);
      assert.equal((await camera(viewer)).zoom, original.zoom);
      assert.deepEqual((await camera(viewer)).pan, original.pan);
      assert.equal(await viewer.evaluate((element, originalSvg) => element === originalSvg, svg), true);
      if (testCase.name === "svg") assert.equal(await scale.isVisible(), true);
      if (testCase.compact) {
        await page.evaluate(() => document.exitFullscreen());
      } else {
        await exit.press("Enter");
      }
      await expand.waitFor();
      assert.equal(await expand.evaluate(node => node === document.activeElement), true);
      assert.equal(await viewer.evaluate(node => document.fullscreenElement?.contains(node) ?? false), false);
      assert.deepEqual(await camera(viewer), original);
      assert.equal((await viewer.boundingBox()).width, originalBox.width);
      check("fullscreen expands the same scene and retains camera and active property");
    }

    const selectedRow = () => viewer.evaluate(svg => svg.querySelector(".molecule-atom.inspected")?.getAttribute("data-atom-row") ?? null);
    const selectedBefore = await selectedRow();
    for (const button of ["right", "middle"]) {
      const before = await camera(viewer), from = await atomPoint(page, viewer, testCase.renderer);
      const matrix = await viewer.evaluate(svg => { const m=svg.getScreenCTM(); return {a:m.a,b:m.b,c:m.c,d:m.d}; });
      await drag(page, from, { x: 23, y: 13 }, button);
      const after = await camera(viewer);
      assert.deepEqual(after.rotation, before.rotation, `${button} pan does not rotate`);
      const displayDx = matrix.a * (after.pan[0] - before.pan[0]) + matrix.c * (after.pan[1] - before.pan[1]);
      const displayDy = matrix.b * (after.pan[0] - before.pan[0]) + matrix.d * (after.pan[1] - before.pan[1]);
      assert.ok(Math.abs(displayDx - 23) < .3 && Math.abs(displayDy - 13) < .3, `${button} pan follows exact screen displacement under SVG letterboxing`);
      assert.equal(await selectedRow(), selectedBefore);
    }
    if (!testCase.compact) {
      await page.getByRole("button", { name: "Pan", exact: true }).click();
      const before = await camera(viewer);
      await drag(page, await atomPoint(page, viewer, testCase.renderer), { x: 18, y: 10 });
      assert.deepEqual((await camera(viewer)).rotation,before.rotation,"Left-button pan mode does not rotate");
      assert.equal(await selectedRow(),selectedBefore,"An atom-start left pan does not become a click selection");
      await page.getByRole("button", { name: "Rotate", exact: true }).click();
    }
    const clickTarget = await atomPoint(page,viewer,testCase.renderer);
    await page.mouse.click(clickTarget.x,clickTarget.y); await settle(page);
    assert.notEqual(await selectedRow(),selectedBefore,"A normal click still picks atoms after dragging");
    check("atom-start pan does not pick, and a later click still picks");

    const fitButton = page.getByRole("button", { name: "Fit molecule view", exact: true });
    await fitButton.click(); await settle(page);
    assert.equal((await camera(viewer)).zoom, 1);
    assert.deepEqual((await camera(viewer)).pan, [0, 0]);
    const focal = await point(viewer, .59, .39);
    const modelPoint = await viewer.locator(".molecule-scene-camera").evaluate((node, p) => {
      const q = new DOMPoint(p.x,p.y).matrixTransform(node.getScreenCTM().inverse()); return {x:q.x,y:q.y};
    }, focal);
    await page.mouse.move(focal.x, focal.y); await page.mouse.wheel(0, -160); await settle(page);
    assert.ok((await camera(viewer)).zoom > 1);
    const screenPoint = await viewer.locator(".molecule-scene-camera").evaluate((node, p) => {
      const q=new DOMPoint(p.x,p.y).matrixTransform(node.getScreenCTM()); return {x:q.x,y:q.y};
    }, modelPoint);
    assert.ok(Math.hypot(screenPoint.x-focal.x,screenPoint.y-focal.y) < .3, "Zoom retains the exact point beneath the cursor under letterboxing");
    check("cursor-anchored wheel zoom");

    const readProtocol = async () => {
      await page.getByRole("button",{name:"Read protocol JSON",exact:true}).click();
      const result=JSON.parse(await page.locator("#protocol-json").textContent());
      assert.equal(result.callable,true,"Protocol reference is a lazy callable builder");
      return result.protocol;
    };
    const beforeRead=await camera(viewer), manifest=await readProtocol();
    assert.equal(manifest.camera.projection,"free");
    assert.equal(manifest.camera.view_box,await viewer.getAttribute("viewBox"));
    assert.deepEqual(Object.values(manifest.camera.free_rotation_rad).map(value=>Number(value.toFixed(5))),beforeRead.rotation);
    assert.equal(Number(manifest.camera.zoom.toFixed(3)),beforeRead.zoom);
    assert.deepEqual([manifest.camera.pan.x,manifest.camera.pan.y].map(value=>Number(value.toFixed(1))),beforeRead.pan);
    assert.equal(manifest.camera.live_fit,false);
    assert.equal(manifest.camera.fit_frame.scale,beforeRead.fit,"Protocol captures the exact displayed fit frame");
    assert.equal(manifest.standalone_scene.atoms.length,testCase.count);
    assert.deepEqual(await camera(viewer),beforeRead,"Building JSON does not mutate the camera");
    await page.getByRole("button",{name:"Rerender parent",exact:true}).click(); await settle(page);
    assert.deepEqual(await camera(viewer),beforeRead,"An unrelated parent rerender preserves the view");
    check("lazy protocol retains the current camera and fit");

    const wheelZoom = async (deltaY, deltaMode) => {
      await fitButton.click(); await settle(page);
      await viewer.evaluate((svg, args) => {
        const rect=svg.getBoundingClientRect();
        svg.dispatchEvent(new WheelEvent("wheel",{bubbles:true,cancelable:true,clientX:rect.x+rect.width/2,clientY:rect.y+rect.height/2,deltaY:args.deltaY,deltaMode:args.deltaMode}));
      }, {deltaY,deltaMode});
      await settle(page); return (await camera(viewer)).zoom;
    };
    const pixelZoom = await wheelZoom(-48,0), lineZoom = await wheelZoom(-3,1);
    assert.ok(Math.abs(pixelZoom-lineZoom) < .004, "Line wheel deltas normalize to pixel units");
    assert.ok(await wheelZoom(-.25,2) > pixelZoom, "Page wheel units produce a meaningful viewport-relative zoom");
    check("pixel, line and page wheel units");

    await fitButton.click(); await settle(page);
    const fixed = (await camera(viewer)).fit;
    await liveFit.check(); await settle(page);
    const liveBefore = (await camera(viewer)).fit;
    await drag(page, await point(viewer), {x:90,y:10});
    assert.ok(Math.abs((await camera(viewer)).fit-liveBefore) > .001, "Live fit recalculates scale when explicitly enabled");
    await liveFit.uncheck(); await settle(page);
    const frozen = (await camera(viewer)).fit;
    await drag(page, await point(viewer), {x:25,y:7});
    assert.equal((await camera(viewer)).fit,frozen,"Disabling live fit freezes the current view");
    assert.ok(fixed > 0);
    check("live fit opt-in and freeze");

    const reset = async () => { await page.getByRole("button",{name:"Reset fixture",exact:true}).click(); await viewer.waitFor(); await settle(page); };
    await reset();
    const start = await point(viewer,.72,.76);
    await drag(page,start,{x:36,y:0},"left",1);
    const coarse = (await camera(viewer)).rotation;
    await reset();
    await drag(page,await point(viewer,.72,.76),{x:36,y:0},"left",36);
    const fine = (await camera(viewer)).rotation;
    assert.ok(coarse.every((value,index)=>Math.abs(value-fine[index]) < .002), "One-pixel moves accumulate to the same rotation as one full move");
    check("small pointer moves retain their total displacement");

    await reset();
    const coalescing = await viewer.evaluate(async svg => {
      const matrix=svg.getScreenCTM(), box=svg.viewBox.baseVal;
      const p=new DOMPoint(box.width*.75,box.height*.72).matrixTransform(matrix);
      let cameraChanges=0;
      const observer=new MutationObserver(records=>{cameraChanges+=records.filter(record=>record.attributeName==="data-rotation-y").length;});
      observer.observe(svg,{attributes:true,attributeFilter:["data-rotation-y"]});
      const event=(type,x,buttons)=>new PointerEvent(type,{bubbles:true,pointerId:99,pointerType:"mouse",isPrimary:true,button:0,buttons,clientX:p.x+x,clientY:p.y});
      svg.dispatchEvent(event("pointerdown",0,1));
      for(let index=1;index<=120;index++)svg.dispatchEvent(event("pointermove",index*.3,1));
      svg.dispatchEvent(event("pointerup",36,0));
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      observer.disconnect();
      return {cameraChanges,rotation:[svg.dataset.rotationX,svg.dataset.rotationY,svg.dataset.rotationZ].map(Number)};
    });
    assert.ok(coalescing.cameraChanges > 0 && coalescing.cameraChanges <= 2, "A burst of 120 pointer events commits at most once per frame plus the final release");
    assert.ok(coarse.every((value,index)=>Math.abs(value-coalescing.rotation[index]) < .002), "Coalescing preserves every pointer delta");
    result.burstCameraCommits=coalescing.cameraChanges;
    check("camera updates coalesce without discarding motion");

    if(testCase.renderer!=="svg") {
      const menu=page.locator('details[data-menu-title="Measure"]');
      await menu.locator("summary").click();
      await menu.getByLabel("Enable measure",{exact:true}).check();
      await menu.getByLabel("Measure",{exact:true}).selectOption("distance");
      await menu.locator("summary").click();
      await drag(page,await point(viewer),{x:15,y:5});
      const canvas=viewer.locator("canvas");
      await canvas.focus();await canvas.press("Home");await canvas.press("Enter");
      await canvas.press("ArrowRight");await canvas.press("Enter");await settle(page);
      const measured=await readProtocol();
      assert.equal(measured.measurements.length,1,"Keyboard measurement still completes after a camera drag");
      assert.equal(measured.measurements[0].atom_rows.length,2);
      assert.ok(Number.isFinite(measured.measurements[0].value)&&measured.measurements[0].value>0);
      assert.equal(await viewer.locator(".molecule-measurement-distance").count(),1);
      if (testCase.renderer === "canvas") {
        await expand.press("Enter");
        const exit = page.getByRole("button", { name: "Exit molecular fullscreen", exact: true });
        await exit.waitFor();
        assert.equal(await viewer.locator(".molecule-measurement-distance").count(), 1);
        await exit.press("Enter");
        await expand.waitFor();
        assert.deepEqual((await readProtocol()).measurements, measured.measurements);
      }
      check("keyboard measurement works after drag");
    }

    for (const ending of ["pointercancel","lostpointercapture","blur"]) {
      await reset();
      const from=await point(viewer,.77,.73);
      await page.mouse.move(from.x,from.y); await page.mouse.down();
      await page.mouse.move(from.x+12,from.y+8); await settle(page);
      const before=await camera(viewer);
      if (ending === "blur") await page.evaluate(()=>window.dispatchEvent(new Event("blur")));
      else await viewer.evaluate((svg,type)=>svg.dispatchEvent(new PointerEvent(type,{bubbles:true,pointerId:1,pointerType:"mouse"})),ending);
      await settle(page);
      assert.equal((await camera(viewer)).dragging,false,`${ending} releases the gesture`);
      await page.mouse.move(from.x+33,from.y+20); await page.mouse.up(); await settle(page);
      assert.deepEqual((await camera(viewer)).rotation,before.rotation,`${ending} prevents a stuck rotation`);
      await drag(page,await point(viewer),{x:16,y:9});
      assert.notDeepEqual((await camera(viewer)).rotation,before.rotation,`A fresh gesture works after ${ending}`);
    }
    check("cancel, lost capture and window blur recover cleanly");

    await reset();
    const edge=await point(viewer,.96,.5);
    const rotationBeforeOutside=(await camera(viewer)).rotation;
    await drag(page,edge,{x:100,y:25});
    assert.notDeepEqual((await camera(viewer)).rotation,rotationBeforeOutside);
    assert.equal((await camera(viewer)).dragging,false,"Release outside the viewer terminates capture");
    const finalRotation=(await camera(viewer)).rotation;
    await page.mouse.move(edge.x,edge.y); await settle(page);
    assert.deepEqual((await camera(viewer)).rotation,finalRotation,"Hover after outside release never rotates");
    check("pointer capture outside viewer");

    await page.getByRole("button",{name:"Toggle viewer",exact:true}).click();
    await page.mouse.move(100,100); await page.mouse.wheel(0,-40);
    await page.getByRole("button",{name:"Toggle viewer",exact:true}).click(); await viewer.waitFor(); await settle(page);
    assert.equal(await viewer.getAttribute("data-visible-atom-count"),String(testCase.count));
    if(testCase.renderer==="svg") assert.equal(await viewer.locator(".molecule-atom-core").count(),initialAtoms);
    assert.deepEqual(errors,[],"No browser exceptions during camera gestures or unmount");
    check("unmount/remount and complete atom retention");
    result.status="passed";
    await page.screenshot({path:path.join(output,`${testCase.name}.png`),fullPage:true});
  } catch(error) {
    result.status="failed";result.error=String(error.stack||error);result.pageErrors=errors;
    await page.screenshot({path:path.join(output,`${testCase.name}-failure.png`),fullPage:true}).catch(()=>{});
  } finally { await context.close(); }
  return result;
}

async function runDensityFitCase(browser,url,testCase) {
  const context=await browser.newContext({viewport:{width:1200,height:1040}});
  const page=await context.newPage(),errors=[];
  page.on("pageerror",error=>errors.push(error.message));
  const result={name:testCase.name,atomCount:testCase.count,checks:[]};
  const check=name=>{result.checks.push(name);console.log(`${testCase.name}: ${name}`);};
  try {
    await page.goto(`${url}/__molecule_interaction/${testCase.name}`);
    const viewer=page.locator("#moleculeStructurePlot");
    await viewer.waitFor();await viewer.locator("canvas").waitFor();await settle(page);
    assert.equal(await viewer.getAttribute("data-renderer"),"webgl-volume");
    assert.equal(await viewer.getAttribute("data-visible-atom-count"),String(testCase.count));
    const liveFit=page.getByRole("checkbox",{name:"Live fit",exact:true});
    const fit=page.getByRole("button",{name:"Fit molecule view",exact:true});
    const initial=await camera(viewer);
    assert.ok(Number.isFinite(initial.fit)&&initial.fit>1&&initial.fit<1000,"Density fit uses meaningful finite coordinate bounds");
    if(testCase.name==="volume-empty") {
      await drag(page,await point(viewer),{x:38,y:14});
      const rotated=await camera(viewer);
      assert.notDeepEqual(rotated.rotation,initial.rotation,"A density without atoms still rotates");
      assert.equal(rotated.fit,initial.fit,"Empty-density fixed fit retains its grid-derived scale");
      await drag(page,await point(viewer),{x:17,y:12},"right");
      assert.notDeepEqual((await camera(viewer)).pan,initial.pan,"A density without atoms still pans");
      const p=await point(viewer,.56,.44);await page.mouse.move(p.x,p.y);await page.mouse.wheel(0,-100);await settle(page);
      assert.ok((await camera(viewer)).zoom>1,"A density without atoms still zooms");
      check("grid-derived fixed fit and empty-density gestures");
      await liveFit.check();await settle(page);
      const liveBefore=(await camera(viewer)).fit;
      await drag(page,await point(viewer),{x:54,y:19});
      const liveAfter=(await camera(viewer)).fit;
      assert.ok(Number.isFinite(liveAfter)&&liveAfter>1&&liveAfter<1000,"Live fit retains finite moderate grid scaling with zero atoms");
      assert.ok(Math.abs(liveAfter-liveBefore)>.001,"Live fit responds to the rotated grid extent");
      await fit.click();await settle(page);
      assert.equal((await camera(viewer)).zoom,1);assert.deepEqual((await camera(viewer)).pan,[0,0]);
      check("empty-density live fit remains finite and Fit resets camera");
    } else {
      const expand=page.getByRole("button",{name:"Expand fit bounds",exact:true});
      await expand.click();await settle(page);
      const arrived=await camera(viewer);
      assert.ok(arrived.fit<initial.fit,"First surface bounds arrival fits the density extent");
      await expand.click();await settle(page);
      assert.equal((await camera(viewer)).fit,arrived.fit,"Later surface extent changes preserve fixed fit");
      assert.deepEqual((await camera(viewer)).pan,arrived.pan);
      check("first bounds arrival fits once and later updates keep scale");
      await fit.click();await settle(page);
      const explicit=(await camera(viewer)).fit;
      assert.ok(explicit<arrived.fit*.75,"Explicit Fit adopts expanded surface bounds");
      await liveFit.check();await settle(page);
      const liveBefore=(await camera(viewer)).fit;
      await expand.click();await settle(page);
      assert.ok((await camera(viewer)).fit<liveBefore*.75,"Live fit follows changing surface extents");
      await liveFit.uncheck();await settle(page);
      const frozen=(await camera(viewer)).fit;
      await expand.click();await settle(page);
      assert.equal((await camera(viewer)).fit,frozen,"Disabling live fit freezes subsequent extent updates");
      check("explicit Fit and optional live fit adopt updated bounds");
    }
    assert.deepEqual(errors,[],"Density fitting creates no browser exceptions");
    result.status="passed";
    await page.screenshot({path:path.join(output,`${testCase.name}.png`),fullPage:true});
  } catch(error) {
    result.status="failed";result.error=String(error.stack||error);result.pageErrors=errors;
    await page.screenshot({path:path.join(output,`${testCase.name}-failure.png`),fullPage:true}).catch(()=>{});
  } finally {await context.close();}
  return result;
}

(async()=>{
  fs.mkdirSync(output,{recursive:true});
  let server,browser;
  try {
    const {createServer}=await import("vite");
    server=await createServer({root:webRoot,optimizeDeps:{include:["react","react-dom/client","three"]},server:{host:"127.0.0.1",port:0},plugins:[{
      name:"molecule-interaction-fixture",configureServer(server){server.middlewares.use(async(req,res,next)=>{
        const name=new URL(req.url,"http://fixture").pathname.split("/").pop();
        const fixture=cases.find(item=>item.name===name);
        if(!req.url.startsWith("/__molecule_interaction/")||!fixture)return next();
        res.setHeader("Content-Type","text/html");res.end(await server.transformIndexHtml(req.url,fixtureHtml(fixture)));
      });}
    }]});
    await server.listen();
    const url=`http://127.0.0.1:${server.httpServer.address().port}`;
    browser=await chromium.launch({channel:process.env.WORKBENCH_BROWSER_CHANNEL||"msedge",headless:true});
    const report={recordedAt:new Date().toISOString(),browser:browser.version(),cases:[]};
    for(const testCase of cases){
      const result=await (testCase.densityFit?runDensityFitCase:runCase)(browser,url,testCase);report.cases.push(result);
      fs.writeFileSync(path.join(output,"report.json"),JSON.stringify(report,null,2));
      if(result.status!=="passed")console.error(result.error);
    }
    assert.ok(report.cases.every(item=>item.status==="passed"),"Interaction regression failed; inspect output/playwright/molecule-interaction/report.json");
    console.log(`PASS: shared molecular viewer gestures and fit behavior across ${cases.map(item=>item.name).join(", ")}.`);
  } finally {if(browser)await browser.close();if(server)await server.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
