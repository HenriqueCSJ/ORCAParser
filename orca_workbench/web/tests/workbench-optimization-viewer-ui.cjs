// Fabricated geometries exercise application behavior, not a scientific render.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const webRoot = path.resolve(__dirname, '..');
const output = path.resolve(webRoot, '../../output/playwright/optimization-viewer');

function fixtureHtml() {
  return `<!doctype html><html><head><link rel="icon" href="data:,"></head><body><div id="root"></div><script type="module">
    import React from '/node_modules/.vite/deps/react.js';
    import ReactDOM from '/node_modules/.vite/deps/react-dom_client.js';
    import { OptimizationWorkspace } from '/src/modules/OptimizationWorkspace.tsx';
    import { MoleculeViewer } from '/src/modules/MoleculeViewer.tsx';
    import '/src/styles.css'; import '/src/workbenchTheme.css';
    const seed = [
      ['C',0,0,0], ['C',1.4,.1,.2], ['O',2.7,.7,.35], ['N',4,.1,.8],
      ['H',-.8,.3,.4], ['H',1.4,-.8,.2], ['H',4.7,.6,1], ['C',5.3,-.1,.6]
    ];
    const cycles = [1,2,3,4].map(cycle=>({cycle,energy_Eh:-20-cycle*.001,orca_converged:cycle===4,
      geometry_angstrom:seed.map(([element,x,y,z],i)=>({element,x:x*(1+cycle*.04),y:y+cycle*.07*Math.sin(i),z:z+cycle*.08*Math.cos(i)}))}));
    const properties = {properties:{geom_opt:{cycles,converged:true}}};
    function buildMoleculeBonds(atoms) {
      return [[0,1],[1,2],[2,3],[0,4],[1,5],[3,6],[3,7]].map(([i,j])=>({from:atoms[i],to:atoms[j],
        distanceAng:Math.hypot(atoms[i].xAng-atoms[j].xAng,atoms[i].yAng-atoms[j].yAng,atoms[i].zAng-atoms[j].zAng),bondOrder:1,source:'parser'}));
    }
    function Harness() {
      const [,rerender] = React.useReducer(value=>value+1,0);
      return React.createElement('main',{className:'analysis-stage',style:{width:'1180px',maxWidth:'100%',margin:'0 auto',overflow:'visible',height:'auto'}},
        React.createElement('p',null,'Synthetic molecular interaction fixture'),
        React.createElement('button',{onClick:rerender},'Rerender workspace'),
        React.createElement(OptimizationWorkspace,{tables:[],properties,visibleKeys:['geom_opt'],buildMoleculeBonds,
          renderMoleculeViewer:props=>React.createElement(MoleculeViewer,props)}));
    }
    ReactDOM.createRoot(document.getElementById('root')).render(React.createElement(Harness));
  </script></body></html>`;
}

const settle = page => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
const camera = viewer => viewer.evaluate(svg => ({
  projection:svg.dataset.projection,
  rotation:[svg.dataset.rotationX,svg.dataset.rotationY,svg.dataset.rotationZ].map(Number),
  pan:svg.dataset.scenePan.split(',').map(Number), zoom:Number(svg.dataset.sceneZoom),
  fit:Number(svg.dataset.fitScale), live:svg.dataset.liveFit, dragging:svg.classList.contains('dragging')
}));
async function gesture(page, viewer, dx, dy, button='left') {
  await viewer.scrollIntoViewIfNeeded();
  const p=await viewer.evaluate(svg=>{
    const v=svg.viewBox.baseVal, point=new DOMPoint(v.width*.65,v.height*.63).matrixTransform(svg.getScreenCTM());
    return {x:point.x,y:point.y};
  });
  await page.mouse.move(p.x,p.y);await page.mouse.down({button});
  await page.mouse.move(p.x+dx,p.y+dy,{steps:7});await page.mouse.up({button});await settle(page);
}
async function download(page, button, name) {
  const promise=page.waitForEvent('download');await button.click();const item=await promise;
  assert.equal(item.suggestedFilename(),name);const file=path.join(output,name);await item.saveAs(file);return file;
}

(async()=>{
  fs.mkdirSync(output,{recursive:true});let server,browser;
  const report={checks:[],status:'running'};
  const check=name=>{report.checks.push(name);console.log(name);};
  try {
    const {createServer}=await import('vite');
    server=await createServer({root:webRoot,logLevel:'error',optimizeDeps:{include:['react','react-dom/client','three']},server:{host:'127.0.0.1',port:0},plugins:[{
      name:'optimization-viewer-fixture',configureServer(server){server.middlewares.use(async(req,res,next)=>{
        if(!req.url.startsWith('/__optimization_viewer'))return next();
        res.setHeader('Content-Type','text/html');res.end(await server.transformIndexHtml(req.url,fixtureHtml()));
      });}
    }]});
    await server.listen();browser=await chromium.launch({channel:process.env.WORKBENCH_BROWSER_CHANNEL||'msedge',headless:true});
    report.browser=browser.version();const page=await browser.newPage({viewport:{width:1360,height:1040}}), errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/__optimization_viewer`);
    const panel=page.locator('.optimization-comparison-panel'), viewer=panel.locator('#optimizationComparisonSvg');
    await viewer.waitFor();await viewer.scrollIntoViewIfNeeded();await settle(page);
    assert.equal(await page.locator('section[data-shared-molecule-source="orca-workbench-molecule-viewer"]').count(),2,'Playback and comparison instantiate the one viewer');
    assert.equal(await page.locator('#moleculeStructurePlot').count(),1,'Two mounted viewers have unique export targets');
    assert.equal(await panel.locator('section[data-shared-molecule-source="orca-workbench-molecule-viewer"]').count(),1);
    const initial=await camera(viewer);assert.equal(initial.live,'false');assert.ok(initial.fit>0);
    const layers=viewer.locator('[data-structure-key]');
    assert.equal(await layers.count(),3,'Three role layers are rendered by the shared engine');
    check('shared playback/comparison engine, unique targets and fixed fit default');

    await gesture(page,viewer,55,18);const rotated=await camera(viewer);
    assert.notDeepEqual(rotated.rotation,initial.rotation);assert.equal(rotated.fit,initial.fit);assert.equal(rotated.dragging,false);
    await gesture(page,viewer,22,13,'right');const panned=await camera(viewer);
    assert.deepEqual(panned.rotation,rotated.rotation);assert.notDeepEqual(panned.pan,rotated.pan);assert.equal(panned.fit,initial.fit);
    const bounds=await viewer.boundingBox();await page.mouse.move(bounds.x+bounds.width*.62,bounds.y+bounds.height*.58);
    await page.mouse.wheel(0,-140);await settle(page);assert.ok((await camera(viewer)).zoom>panned.zoom);
    check('shared rotate/pan/zoom gestures retain fixed fit');

    const retained=await camera(viewer), readoutBefore=await panel.locator('.optimization-comparison-readout').innerText();
    await panel.getByLabel('Comparison compare cycle',{exact:true}).selectOption('2');await settle(page);
    assert.deepEqual(await camera(viewer),retained,'Changing compared cycles must retain camera');
    assert.notEqual(await panel.locator('.optimization-comparison-readout').innerText(),readoutBefore,'Cycle change updates geometry metrics');
    assert.match(await viewer.textContent(),/Compare: cycle 2/);
    const color=panel.getByLabel('Comparison reference color',{exact:true});await color.fill('#9333ea');await settle(page);
    assert.deepEqual(await camera(viewer),retained,'Layer color changes must retain camera');
    assert.match(await viewer.locator('[data-structure-key="reference"]').evaluate(node=>node.outerHTML),/#9333ea/);
    await panel.getByLabel('Show target overlay',{exact:true}).uncheck();await settle(page);
    assert.equal(await layers.count(),2);assert.deepEqual(await camera(viewer),retained,'Hiding a layer must retain camera');
    await panel.getByLabel('Show target overlay',{exact:true}).check();await settle(page);
    await panel.getByLabel('Comparison overlay opacity',{exact:true}).fill('0.4');await settle(page);
    assert.deepEqual(await camera(viewer),retained,'Opacity changes must retain camera');
    await page.getByRole('button',{name:'Rerender workspace',exact:true}).click();await settle(page);
    assert.deepEqual(await camera(viewer),retained,'Parent rerenders must retain camera');
    check('cycle/color/visibility/opacity and parent updates retain camera while refreshing contents');

    const live=panel.getByRole('checkbox',{name:'Live fit',exact:true});await live.check();await settle(page);
    const liveBefore=await camera(viewer);await gesture(page,viewer,41,26);const liveAfter=await camera(viewer);
    assert.equal(liveAfter.live,'true');assert.ok(Math.abs(liveAfter.fit-liveBefore.fit)>.001,'Opt-in live fit responds to rotation');
    await live.uncheck();await settle(page);const frozen=await camera(viewer);await gesture(page,viewer,24,12);
    assert.equal((await camera(viewer)).fit,frozen.fit,'Disabling Live fit freezes scale');
    await panel.getByRole('button',{name:'Fit molecule view',exact:true}).click();await settle(page);
    assert.equal((await camera(viewer)).zoom,1);assert.deepEqual((await camera(viewer)).pan,[0,0]);
    check('Live fit is optional; explicit Fit resets shared camera');

    const allAtoms=await viewer.locator('[data-structure-key] circle').count();
    await panel.getByRole('checkbox',{name:'Hide H',exact:true}).check();await settle(page);
    const heavyAtoms=await viewer.locator('[data-structure-key] circle').count();assert.ok(heavyAtoms<allAtoms,'Hydrogen filter applies to all layers');
    await panel.getByRole('checkbox',{name:'Bonds',exact:true}).uncheck();await settle(page);
    assert.equal(await viewer.locator('[data-structure-key] line').count(),0,'Shared bond control filters all layers');
    await panel.getByRole('checkbox',{name:'Bonds',exact:true}).check();await settle(page);
    assert.ok(await viewer.locator('[data-structure-key] line').count()>0);
    const beforeExport=await camera(viewer);
    const csvPath=await download(page,panel.getByRole('button',{name:'Export optimization comparison CSV',exact:true}),'orca-optimization-comparison.csv');
    const csv=fs.readFileSync(csvPath,'utf8'), lines=csv.trim().split(/\r?\n/), headers=lines[0].split(',').map(value=>value.replace(/^"|"$/g,''));
    const reference=Object.fromEntries(lines[1].split(',').map((value,i)=>[headers[i],value.replace(/^"|"$/g,'')]));
    assert.equal(reference.role,'Reference');assert.equal(reference.color,'#9333ea');assert.equal(reference.hide_hydrogens,'true');
    assert.equal(Number(reference.hidden_atoms),3);assert.equal(Number(reference.visible_atoms),5);
    assert.equal(Number(reference.zoom),beforeExport.zoom);assert.equal(Number(reference.overlay_opacity),.4);
    assert.match(csv,/reference_to_target/);assert.match(csv,/bond_distance_delta/);
    const svgPath=await download(page,panel.getByRole('button',{name:'Export optimization comparison SVG',exact:true}),'orca-optimization-comparison.svg');
    const exportedSvg=fs.readFileSync(svgPath,'utf8');assert.match(exportedSvg,/data-structure-key="reference"/);assert.match(exportedSvg,/Compare: cycle 2/);
    assert.doesNotMatch(exportedSvg,/id="moleculeStructurePlot"/,'Comparison export cannot capture the simultaneously mounted playback');
    assert.equal((exportedSvg.match(/data-structure-key=/g)||[]).length,3,'Comparison SVG contains every comparison layer exactly once');
    const pngPath=await download(page,panel.getByRole('button',{name:'Export optimization comparison PNG',exact:true}),'orca-optimization-comparison.png');
    const png=fs.readFileSync(pngPath);assert.equal(png.subarray(1,4).toString(),'PNG');assert.ok(png.length>2000);
    assert.deepEqual(await camera(viewer),beforeExport,'Export does not mutate shared camera');
    check('shared hydrogen/bond controls and current-camera CSV/SVG/PNG exports');
    await panel.getByRole('button',{name:'Reset view',exact:true}).click();await settle(page);
    await viewer.scrollIntoViewIfNeeded();await panel.screenshot({path:path.join(output,'comparison-desktop.png')});
    await page.setViewportSize({width:390,height:844});await settle(page);await viewer.scrollIntoViewIfNeeded();
    const overflow=await page.evaluate(()=>({viewport:innerWidth,document:document.documentElement.scrollWidth,
      comparison:document.querySelector('.optimization-comparison-panel').getBoundingClientRect().right}));
    assert.ok(overflow.document<=overflow.viewport+1,`390px page has no horizontal overflow: ${JSON.stringify(overflow)}`);
    assert.ok(overflow.comparison<=overflow.viewport+1,'Comparison stays within the small viewport');
    await panel.screenshot({path:path.join(output,'comparison-mobile-390.png')});
    check('desktop and 390px shared comparison controls remain within viewport');
    assert.deepEqual(errors,[],'No browser exceptions');report.status='passed';
    console.log('PASS: Optimization comparison uses shared molecular engine with stable layers, controls, metrics and exports.');
  } catch(error) {report.status='failed';report.error=String(error.stack||error);throw error;}
  finally {fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(report,null,2));if(browser)await browser.close();if(server)await server.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
