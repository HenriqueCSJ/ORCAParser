const { chromium } = require("playwright");
const fs = require("node:fs/promises");
const path = require("node:path");

const repoRoot = path.resolve(__dirname, "..", "..", "..");
const defaultSample = path.join(repoRoot, "sample_outs", "Diox", "TDDFT", "RDB_vinyl_a_TDDFT_Diox.out");
const url = process.env.WORKBENCH_URL || "http://127.0.0.1:8765/";
const samplePath = process.env.WORKBENCH_SAMPLE || defaultSample;
const screenshotDir = path.join(repoRoot, "output", "playwright");
const appSourcePath = path.join(repoRoot, "orca_workbench", "web", "src", "App.tsx");
const moduleRegistryPath = path.join(repoRoot, "orca_workbench", "web", "src", "workbenchModules", "registry.tsx");
const moduleManifestPath = path.join(repoRoot, "orca_workbench", "web", "src", "workbenchModules", "pluginManifest.ts");
const modulePresentationPath = path.join(repoRoot, "orca_workbench", "web", "src", "workbenchModules", "modulePresentation.ts");
const moduleArchitectureReadmePath = path.join(repoRoot, "orca_workbench", "web", "src", "workbenchModules", "README.md");
const spectralDatasetsPath = path.join(repoRoot, "orca_workbench", "web", "src", "workbenchModules", "spectralDatasets.ts");
const spectraMasterWorkbenchPath = path.join(repoRoot, "orca_workbench", "web", "src", "modules", "SpectraMasterWorkbench.tsx");
const visualizationStandardPath = path.join(repoRoot, "orca_workbench", "PROPERTY_VISUALIZATION_STANDARD.md");
const vibrationsWorkspaceSourcePath = path.join(repoRoot, "orca_workbench", "web", "src", "modules", "VibrationsWorkspace.tsx");
const atomicPropertiesPath = path.join(repoRoot, "orca_workbench", "web", "src", "data", "atomicProperties.json");
process.on("exit", (code) => { if (code) console.error(`Workbench UI smoke failed with assertion/exit code ${code}`); });

async function main() {
  await fs.mkdir(screenshotDir, { recursive: true });
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const context = await browser.newContext({ acceptDownloads: true, viewport: { width: 1680, height: 1120 } });
  const page = await context.newPage();
  // Edge can stop surfacing download events after many blob exports; keep validating generated filenames.
  await page.addInitScript(() => {
    if (window.__workbenchSmokeDownloadHooked) {
      return;
    }
    window.__workbenchSmokeDownloadHooked = true;
    window.__workbenchSmokeDownloads = [];
    window.__workbenchSmokeBlobTextByUrl = {};
    const originalCreateObjectUrl = URL.createObjectURL.bind(URL);
    URL.createObjectURL = function(blob) {
      const url = originalCreateObjectUrl(blob);
      if (blob && typeof blob.text === "function" && String(blob.type || "").includes("text/html")) {
        blob.text().then((text) => {
          window.__workbenchSmokeBlobTextByUrl[url] = text;
        }).catch(() => {
          window.__workbenchSmokeBlobTextByUrl[url] = "";
        });
      }
      return url;
    };
    const originalAnchorClick = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function() {
      if (this.download) {
        window.__workbenchSmokeDownloads.push({
          filename: this.download,
          href: String(this.href),
          hrefPrefix: String(this.href).slice(0, 24)
        });
      }
      return originalAnchorClick.call(this);
    };
  });
  let observedDownloadCount = 0;
  const setModuleAuditDrawers = async (open) => {
    await page.locator(".module-audit-details").evaluateAll((details, shouldOpen) => {
      details.forEach((detail) => {
        detail.open = shouldOpen;
      });
    }, open);
  };
  const captureToolFirstLayout = async (workspaceSelector, toolSelector) => page.evaluate(
    ({ workspaceSelector, toolSelector }) => {
      const workspace = document.querySelector(workspaceSelector);
      const tool = workspace?.querySelector(toolSelector) || document.querySelector(toolSelector);
      const drawer = workspace?.querySelector(".module-audit-details");
      const follows = (first, second) => first && second
        ? Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)
        : false;
      const workspaceRect = workspace?.getBoundingClientRect();
      const toolRect = tool?.getBoundingClientRect();
      return {
        drawerClosed: drawer ? !drawer.open : true,
        toolBeforeDrawer: drawer ? follows(tool, drawer) : true,
        toolTopFromWorkspacePx: workspaceRect && toolRect ? toolRect.top - workspaceRect.top : null
      };
    },
    { workspaceSelector, toolSelector }
  );
  const captureWheelScroll = async (selector) => {
    const target = page.locator(selector).first();
    await page.evaluate(() => window.scrollTo(0, 0));
    await target.scrollIntoViewIfNeeded();
    const box = await target.boundingBox();
    if (!box) {
      return { moved: false, pageMoved: false, nestedMoved: false, before: null, after: null, max: null, selector };
    }
    const before = await page.evaluate(() => window.scrollY);
    const stageBefore = await page.locator(".analysis-stage").evaluate((element) => element.scrollTop);
    const targetBefore = await target.evaluate((element) => element.scrollTop);
    const max = await page.locator(".analysis-stage").evaluate((element) => Math.max(0, element.scrollHeight - element.clientHeight));
    const deltaY = stageBefore >= max - 8 ? -360 : 360;
    await page.mouse.move(box.x + Math.min(Math.max(box.width / 2, 12), Math.max(box.width - 12, 12)), box.y + Math.min(Math.max(box.height / 2, 12), Math.max(box.height - 12, 12)));
    await page.mouse.wheel(0, deltaY);
    await page.waitForTimeout(120);
    const after = await page.evaluate(() => window.scrollY);
    const stageAfter = await page.locator(".analysis-stage").evaluate((element) => element.scrollTop);
    const targetAfter = await target.evaluate((element) => element.scrollTop);
    const pageMoved = Math.abs(after - before) > 4;
    const nestedMoved = Math.abs(stageAfter - stageBefore) > 4 || Math.abs(targetAfter - targetBefore) > 4;
    return {
      moved: !pageMoved && Math.abs(stageAfter - stageBefore) > 4,
      pageMoved,
      nestedMoved,
      before,
      after,
      max,
      stageBefore,
      stageAfter,
      targetBefore,
      targetAfter,
      deltaY,
      selector
    };
  };
  const captureVisibleVerticalScrollContainers = async () => page.evaluate(() => {
    const formatSelector = (element) => {
      const className = Array.from(element.classList || []).slice(0, 4).join(".");
      const id = element.id ? `#${element.id}` : "";
      return `${element.tagName.toLowerCase()}${id}${className ? `.${className}` : ""}`;
    };
    return Array.from(document.body.querySelectorAll("*"))
      .map((element) => {
        const style = window.getComputedStyle(element);
        const rect = element.getBoundingClientRect();
        const overflowY = style.overflowY;
        const hasVerticalScroller = ["auto", "scroll"].includes(overflowY)
          && element.scrollHeight > element.clientHeight + 3
          && rect.width > 1
          && rect.height > 1
          && style.display !== "none"
          && style.visibility !== "hidden";
        return hasVerticalScroller ? {
          selector: formatSelector(element),
          intentional: element.matches(".analysis-stage, .workbench-side-panel, .inspector-panel, .job-list, .mini-table-wrap, .table-column-picker > div, .mini-table td pre"),
          overflowY,
          scrollHeight: element.scrollHeight,
          clientHeight: element.clientHeight,
          rectHeight: Math.round(rect.height)
        } : null;
      })
      .filter(Boolean)
      .slice(0, 25);
  });
  const captureSidePanelContract = async () => page.evaluate(() => {
    const layout = document.querySelector(".workbench-layout");
    const sidePanel = document.querySelector(".workbench-side-panel");
    const stage = document.querySelector(".analysis-stage");
    const sidePanelStyle = sidePanel ? getComputedStyle(sidePanel) : null;
    const sidePanelRect = sidePanel?.getBoundingClientRect();
    const stageRect = stage?.getBoundingClientRect();
    const layoutColumns = layout ? getComputedStyle(layout).gridTemplateColumns : "";
    return {
      exists: Boolean(sidePanel),
      tagName: sidePanel?.tagName ?? "",
      collapsed: sidePanel?.getAttribute("data-collapsed") === "true",
      ariaLabel: sidePanel?.getAttribute("aria-label") ?? "",
      layoutColumns,
      columnCount: String(layoutColumns).trim().split(/\s+/).filter(Boolean).length,
      overflowY: sidePanelStyle?.overflowY ?? "",
      hasOwnVerticalScroller: sidePanel
        ? sidePanel.scrollHeight > sidePanel.clientHeight + 3 && ["auto", "scroll"].includes(sidePanelStyle?.overflowY ?? "")
        : true,
      panelLeftOfStage: sidePanelRect && stageRect ? sidePanelRect.right <= stageRect.left + 2 : false,
      panelAboveStage: sidePanelRect && stageRect ? sidePanelRect.bottom <= stageRect.top + 1 : false,
      width: sidePanelRect?.width ?? 0,
      miniButtonCount: document.querySelectorAll(".side-panel-mini-button").length,
      fullDomainButtonCount: document.querySelectorAll(".domain-button").length,
      miniNavVisible: Boolean(document.querySelector(".side-panel-mini-nav")),
      fullNavVisible: Boolean(document.querySelector(".domain-nav"))
    };
  });
  const openMoleculeMenu = async (label) => {
    await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
      menus.forEach((menu) => {
        menu.open = false;
      });
    });
    await page.locator(".molecule-tool-menu > summary").filter({ hasText: new RegExp(`^${label}$`) }).click();
    await page.waitForFunction((targetLabel) =>
      Array.from(document.querySelectorAll(".molecule-tool-menu")).some((menu) =>
        menu.open && menu.querySelector("summary")?.textContent?.trim() === targetLabel &&
        Boolean(menu.querySelector(".molecule-tool-menu-panel")?.style.getPropertyValue("--molecule-menu-width"))
      ),
    label);
  };
  const originalWaitForEvent = page.waitForEvent.bind(page);
  page.waitForEvent = (eventName, options) => {
    if (eventName !== "download") {
      return originalWaitForEvent(eventName, options);
    }
    const timeout = options?.timeout ?? 30000;
    const previousCount = observedDownloadCount;
    const browserDownload = originalWaitForEvent("download", options)
      .then((download) => ({ download }))
      .catch((error) => ({ error }));
    const anchorDownload = page.waitForFunction(
      (count) => {
        const downloads = window.__workbenchSmokeDownloads || [];
        if (downloads.length <= count) {
          return "";
        }
        return downloads[downloads.length - 1].filename;
      },
      previousCount,
      { timeout }
    )
      .then(async (handle) => {
        const filename = await handle.jsonValue();
        return { download: { suggestedFilename: () => filename } };
      })
      .catch((error) => ({ error }));
    const rememberDownload = async (download) => {
      try {
        const latestCount = await page.evaluate(() => window.__workbenchSmokeDownloads?.length ?? 0);
        observedDownloadCount = Math.max(observedDownloadCount, latestCount, previousCount + 1);
      } catch {
        observedDownloadCount = Math.max(observedDownloadCount, previousCount + 1);
      }
      return download;
    };
    return (async () => {
      const anchorPreferred = await Promise.race([
        anchorDownload,
        new Promise((resolve) => setTimeout(() => resolve(null), 250))
      ]);
      if (anchorPreferred?.download) {
        return rememberDownload(anchorPreferred.download);
      }
      const first = await Promise.race([browserDownload, anchorDownload]);
      if (first.download) {
        return rememberDownload(first.download);
      }
      const [browserResult, anchorResult] = await Promise.all([browserDownload, anchorDownload]);
      if (browserResult.download) {
        return rememberDownload(browserResult.download);
      }
      if (anchorResult.download) {
        return rememberDownload(anchorResult.download);
      }
      throw browserResult.error || anchorResult.error;
    })();
  };
  const consoleErrors = [];
  const pageErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") {
      consoleErrors.push(message.text());
    }
  });
  page.on("pageerror", (error) => pageErrors.push(error.message));

  await page.goto(url, { waitUntil: "networkidle" });
  await page.getByText("Open using file or folder paths", { exact: true }).click();
  await page.getByLabel("Local output files or folders, one per line", { exact: true }).fill(samplePath);
  await page.getByRole("button", { name: "Discover and open", exact: true }).click();
  await page.waitForFunction(
    () => Array.from(document.querySelectorAll(".status-pill")).some((el) => el.textContent?.trim() === "parsed"),
    null,
    { timeout: 90000 }
  );
  await page.waitForFunction(
    () => document.querySelector(".message-bar")?.textContent?.includes("Parsed 1 of 1"),
    null,
    { timeout: 10000 }
  );
  await page.waitForFunction(
    () => document.querySelector(".inspector-toggle")?.textContent?.trim().match(/Inspector\s+[1-9][0-9]*\/[1-9][0-9]*/),
    null,
    { timeout: 20000 }
  );
  await page.waitForFunction(
    () => Array.from(document.querySelectorAll(".domain-button")).some((el) => el.textContent?.includes("Tables")),
    null,
    { timeout: 20000 }
  );

  const checks = {};
  const [appSource, moduleRegistrySource, moduleManifestSource, modulePresentationSource, moduleArchitectureReadmeSource, spectralDatasetsSource, spectraMasterWorkbenchSource, visualizationStandardSource, vibrationsWorkspaceSource, atomicPropertiesSource] = await Promise.all([
    fs.readFile(appSourcePath, "utf8"),
    fs.readFile(moduleRegistryPath, "utf8"),
    fs.readFile(moduleManifestPath, "utf8"),
    fs.readFile(modulePresentationPath, "utf8"),
    fs.readFile(moduleArchitectureReadmePath, "utf8"),
    fs.readFile(spectralDatasetsPath, "utf8"),
    fs.readFile(spectraMasterWorkbenchPath, "utf8"),
    fs.readFile(visualizationStandardPath, "utf8"),
    fs.readFile(vibrationsWorkspaceSourcePath, "utf8"),
    fs.readFile(atomicPropertiesPath, "utf8")
  ]);
  const atomicProperties = JSON.parse(atomicPropertiesSource);
  const atomicElementBySymbol = new Map((atomicProperties.elements || []).map((element) => [element.symbol, element]));
  checks.atomicPropertiesSchema = atomicProperties.schema;
  checks.atomicPropertiesElementCount = atomicProperties.elements?.length ?? 0;
  checks.atomicPropertiesCovalentPriority = atomicProperties.viewerRadiusPriority?.covalent ?? [];
  checks.atomicPropertiesVdwPriority = atomicProperties.viewerRadiusPriority?.vanDerWaals ?? [];
  checks.atomicPropertiesVdwFallbackPriority = atomicProperties.viewerRadiusPriority?.displayFallbackForMissingVanDerWaals ?? [];
  checks.atomicPropertiesAuCorderoPm = atomicElementBySymbol.get("Au")?.radiiPm?.covalentCorderoPm ?? null;
  checks.atomicPropertiesAuAlvarezPm = atomicElementBySymbol.get("Au")?.radiiPm?.vanDerWaalsAlvarezPm ?? null;
  checks.atomicPropertiesHydrogenCorderoPm = atomicElementBySymbol.get("H")?.radiiPm?.covalentCorderoPm ?? null;
  checks.atomicPropertiesOganessonPyykkoPm = atomicElementBySymbol.get("Og")?.radiiPm?.covalentPyykkoSinglePm ?? null;
  checks.atomicPropertiesMetadataHasSources =
    atomicProperties.sourceUrls?.Cordero2008 &&
    atomicProperties.sourceUrls?.Pyykko2009 &&
    atomicProperties.sourceUrls?.Alvarez2013 &&
    atomicProperties.radiusFieldMetadata?.covalentCorderoPm?.citationKeys?.includes("Cordero2008") &&
    atomicProperties.radiusFieldMetadata?.vanDerWaalsAlvarezPm?.citationKeys?.includes("Alvarez2013");
  const manifestIds = Array.from(moduleManifestSource.matchAll(/^\s{2}([a-z_]+): \{\s*$/gm), (match) => match[1]);
  const registryIds = Array.from(moduleRegistrySource.matchAll(/defineWorkbenchModule\("([^"]+)"/g), (match) => match[1]);
  const presentationIds = Array.from(modulePresentationSource.matchAll(/^\s{2}([a-z_]+): \{\s*$/gm), (match) => match[1]);
  checks.manifestModuleCount = manifestIds.length;
  checks.manifestContractCount = (moduleManifestSource.match(/^\s{4}scientificContract:/gm) || []).length;
  checks.manifestPriorityCount = (moduleManifestSource.match(/^\s{4}presentationPriority:/gm) || []).length;
  checks.manifestSourceCount = (moduleManifestSource.match(/^\s{4}researchSources:/gm) || []).length;
  checks.presentationProfileCount = presentationIds.length;
  checks.presentationQuestionCount = (modulePresentationSource.match(/^\s{4}primaryQuestion:/gm) || []).length;
  checks.presentationViewCount = (modulePresentationSource.match(/^\s{4}recommendedView:/gm) || []).length;
  checks.presentationAuditCount = (modulePresentationSource.match(/^\s{4}auditSignal:/gm) || []).length;
  checks.presentationCautionCount = (modulePresentationSource.match(/^\s{4}scientistCaution:/gm) || []).length;
  checks.presentationEvidenceCount = (modulePresentationSource.match(/^\s{4}evidenceChecklist:/gm) || []).length;
  checks.spectroscopyFamilyArchitectureDocumented =
    moduleArchitectureReadmeSource.includes("Spectroscopy Workbench Boundary") &&
    moduleArchitectureReadmeSource.includes("Spectra is the master spectral workbench") &&
    moduleArchitectureReadmeSource.includes("shared spectral dataset inventory") &&
    moduleArchitectureReadmeSource.includes("normal-mode and molecule-animation specialist") &&
    visualizationStandardSource.includes("Spectra is the master spectral workbench");
  checks.electronicSpectraManifestIsSpecialized =
    moduleManifestSource.includes("master spectral workbench") &&
    moduleManifestSource.includes("electronic UV/Vis absorption, CD/ECD, vibrational IR, Raman") &&
    modulePresentationSource.includes("Master spectra workbench") &&
    modulePresentationSource.includes("shared spectral dataset inventory");
  checks.vibrationalSpectraManifestIsSpecialized =
    moduleManifestSource.includes("normal-mode and thermochemistry instrument") &&
    moduleManifestSource.includes("frequency scale factor") &&
    moduleManifestSource.includes("Spectra master workbench") &&
    modulePresentationSource.includes("Normal-mode inspector") &&
    modulePresentationSource.includes("Spectra master workbench");
  checks.spectralDatasetContractImplemented =
    spectralDatasetsSource.includes("orca-workbench/spectral-dataset.v1") &&
    spectralDatasetsSource.includes("buildElectronicSpectralDatasets") &&
    spectralDatasetsSource.includes("buildVibrationalSpectralDatasets") &&
    spectralDatasetsSource.includes("buildImportedSpectralDataset") &&
    spectralDatasetsSource.includes("countWorkbenchSpectralDatasets") &&
    spectralDatasetsSource.includes("SpectralSeriesStyle") &&
    spectralDatasetsSource.includes("SpectralSelectionSet") &&
    spectralDatasetsSource.includes("guessSpectralDefaultFwhm") &&
    spectralDatasetsSource.includes("defaultFwhmReason") &&
    spectralDatasetsSource.includes("vibrational-spectra") &&
    spectralDatasetsSource.includes("imaginaryModeCount") &&
    spectralDatasetsSource.includes("nearZeroModeCount") &&
    spectralDatasetsSource.includes("supportsStyleEditing") &&
    spectralDatasetsSource.includes("parserBacked") &&
    spectralDatasetsSource.includes("parserBoundary") &&
    spectraMasterWorkbenchSource.includes("positiveOrOne(Math.max(...yValues.map((value) => Math.abs(value)), 0))") &&
    !spectraMasterWorkbenchSource.includes("Math.max(...yValues.map((value) => Math.abs(value)), 1)") &&
    moduleRegistrySource.includes("countWorkbenchSpectralDatasets");
  checks.vibrationalRamanDerivationImplemented =
    vibrationsWorkspaceSource.includes("RamanAnalysisPanel") &&
    vibrationsWorkspaceSource.includes("buildRamanDerivedMetrics") &&
    vibrationsWorkspaceSource.includes("RAMAN_STOKES_EQUATION") &&
    vibrationsWorkspaceSource.includes("Raman intensity basis") &&
    vibrationsWorkspaceSource.includes("Raman laser wavelength") &&
    vibrationsWorkspaceSource.includes("Raman temperature") &&
    vibrationsWorkspaceSource.includes("Selected stick is linked to the molecule normal-mode animation");
  checks.registryModuleCount = registryIds.length;
  checks.registryManifestAligned =
    manifestIds.length > 0 &&
    manifestIds.length === registryIds.length &&
    manifestIds.every((id) => registryIds.includes(id));
  checks.presentationManifestAligned =
    manifestIds.length > 0 &&
    manifestIds.length === presentationIds.length &&
    manifestIds.every((id) => presentationIds.includes(id));
  checks.registryUsesManifestFactory =
    moduleRegistrySource.includes("defineWorkbenchModule") &&
    appSource.includes("createWorkbenchModuleRegistry") &&
    !appSource.includes("defineWorkbenchModule") &&
    registryIds.length > 0;
  checks.domainTexts = await page.locator(".domain-button").allTextContents();
  checks.visibleDomainCount = await page.locator(".domain-button").count();
  checks.hasSetupPanel = checks.domainTexts.some((text) => text.startsWith("Setup"));
  checks.hasCasscfPanel = checks.domainTexts.some((text) => text.includes("CASSCF"));
  checks.hasScfPanel = checks.domainTexts.some((text) => text.startsWith("SCF"));
  checks.hasElectrostaticsPanel = checks.domainTexts.some((text) => text.includes("Electrostatics"));
  checks.hasNboPanel = checks.domainTexts.some((text) => text.startsWith("NBO"));
  checks.hasBondingPanel = checks.domainTexts.some((text) => text.includes("Bond orders"));
  checks.hasChargesPanel = checks.domainTexts.some((text) => text.includes("Charges & spin"));
  checks.hasSpectraPanel = checks.domainTexts.some((text) => text.includes("Spectra"));
  checks.hasSolvationPanel = checks.domainTexts.some((text) => text.includes("Solvation"));
  checks.hasTransitionOrbitalPanel = checks.domainTexts.some((text) => text.includes("Transition orbitals"));
  checks.hasTablesPanel = checks.domainTexts.some((text) => text.includes("Tables"));
  checks.hasProvenancePanel = checks.domainTexts.some((text) => text.includes("Provenance"));
  checks.hasRawPanel = checks.domainTexts.some((text) => text.includes("Raw data"));
  checks.hasExportsPanel = checks.domainTexts.some((text) => text.includes("Exports"));
  checks.isCasscfSample = /casscf|nevpt2/i.test(samplePath);
  checks.isFrequencySample = /freq|vibr/i.test(samplePath);
  checks.isOptimizationSample = /(?:^|[\\/])OPT[^\\/]*(?:[\\/]|$)|_OPT/i.test(samplePath);
  checks.isTddftSample = /(?:^|[\\/])TDDFT(?:[\\/]|$)|_TDDFT/i.test(samplePath);
  checks.isEomSample = /(?:^|[\\/])EOM(?:[\\/]|$)|_EOM/i.test(samplePath);
  checks.isSteomSample = /(?:^|[\\/])STEOM/i.test(samplePath);
  checks.isGoatSample = /(?:^|[\\/])GOAT(?:[\\/]|$)|_GOAT/i.test(samplePath);
  checks.isDefaultSample = path.resolve(samplePath).toLowerCase() === path.resolve(defaultSample).toLowerCase();
  checks.summaryFields = await page.locator(".summary-field").count();
  checks.overviewJobContexts = await page.locator(".overview-job-context").count();
  checks.overviewAnalysisLinks = await page.locator(".overview-analysis-link").count();
  checks.overviewDataLinks = await page.locator(".overview-data-links button").count();
  checks.overviewHeroText = await page.locator(".overview-job-context").innerText();
  checks.overviewScopeNote = await page.locator(".overview-data-links").innerText();
  checks.overviewDeveloperClosed = await page.locator(".developer-details").evaluate(element => !element.open);
  await page.locator(".developer-details > summary").click();
  checks.overviewArchitecturePanels = await page.locator(".overview-architecture-panel").count();
  checks.overviewArchitectureSummaryCards = await page.locator(".overview-architecture-summary article").count();
  checks.overviewArchitectureRows = await page.locator(".overview-architecture-row").count();
  checks.overviewArchitectureText = checks.overviewArchitecturePanels
    ? await page.locator(".overview-architecture-panel").innerText()
    : "";
  if (checks.overviewArchitecturePanels) {
    const moduleAuditDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export module audit", exact: true }).click();
    checks.overviewArchitectureDownloadName = (await moduleAuditDownload).suggestedFilename();
  } else {
    checks.overviewArchitectureDownloadName = "";
  }
  await page.locator(".developer-details > summary").click();
  const activeContext = page.locator(".module-workspace-frame > .module-context-details");
  checks.activeContractPanels = await activeContext.count();
  checks.activeContractText = await activeContext.textContent();
  checks.activeContractSummaryText = await activeContext.locator("summary").innerText();
  checks.activeContractDetailsOpen = await activeContext.evaluate(element => element.open);
  checks.activeContractHeight = await activeContext.evaluate((element) => Math.round(element.getBoundingClientRect().height));
  checks.activeContextReferences = await activeContext.locator("li").count();
  const firstOverviewRoute = page.locator(".overview-analysis-link").first();
  checks.overviewRouteLabel = await firstOverviewRoute.locator("strong").innerText();
  await firstOverviewRoute.click();
  checks.overviewRouteDestination = await page.locator(".stage-header h2").innerText();
  await page.locator(".domain-button").filter({ hasText: /^Overview$/ }).click();
  await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-overview.png"), fullPage: false });

  if (checks.hasSetupPanel) {
    await page.locator(".domain-button").filter({ hasText: /^Setup/ }).click();
    await page.locator(".setup-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.setupToolFirstLayout = await captureToolFirstLayout(".setup-workspace", ".setup-hero-panel");
    await setModuleAuditDrawers(true);
    checks.setupHeroPanels = await page.locator(".setup-hero-panel").count();
    checks.setupHeroText = await page.locator(".setup-hero-panel").innerText();
    checks.setupMetricCards = await page.locator(".setup-metric-card").count();
    checks.setupTokenChips = await page.locator(".setup-token-chip").count();
    checks.setupMethodTokens = await page.locator(".setup-token-chip.method").count();
    checks.setupBasisTokens = await page.locator(".setup-token-chip.basis").count();
    checks.setupBasislessModel = checks.setupBasisTokens < 1;
    checks.setupBlockCards = await page.locator(".setup-block-card").count();
    checks.setupBasisCards = await page.locator(".setup-basis-card").count();
    checks.setupBasisText = await page.locator(".setup-basis-panel").innerText();
    checks.setupElementRows = await page.locator(".setup-element-row").count();
    checks.setupRecordCards = await page.locator(".setup-record-card").count();
    checks.setupProtocolPanels = await page.locator(".setup-protocol-panel").count();
    checks.setupProtocolCards = await page.locator(".setup-protocol-card").count();
    checks.setupProtocolText = await page.locator(".setup-protocol-panel").innerText();
    const setupProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export setup protocol", exact: true }).click();
    checks.setupProtocolDownloadName = (await setupProtocolDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-setup.png"), fullPage: false });
  }

  if (checks.hasScfPanel) {
    await page.locator(".domain-button").filter({ hasText: /^SCF/ }).click();
    await page.locator(".scf-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.scfHeroPanels = await page.locator(".scf-hero-panel").count();
    checks.scfBlockControls = await page.locator(".scf-block-control-panel").count();
    checks.scfBlockChips = await page.locator(".scf-block-chip").count();
    checks.scfStoryPanels = await page.locator(".scf-story-panel").count();
    checks.scfAlgorithmSegments = await page.locator(".scf-algorithm-segment").count();
    checks.scfRatioSparks = await page.locator(".scf-ratio-spark").count();
    checks.scfEnergyMiniRows = await page.locator(".scf-energy-mini-row").count();
    checks.scfConvergenceSvgs = await page.locator(".scf-convergence-svg").count();
    checks.scfTracePoints = await page.locator(".scf-trace-point").count();
    checks.scfFocusableTracePoints = await page.locator(".scf-trace-point[tabindex='0']").count();
    checks.scfAxisTicks = await page.locator(".scf-convergence-svg .scf-axis-tick text").count();
    checks.scfAxisTitleText = await page.locator(".scf-convergence-svg .axis-title").evaluateAll((nodes) =>
      nodes.map((node) => node.textContent || "")
    );
    checks.scfPointReadoutInitial = checks.scfTracePoints > 0 ? await page.locator(".scf-point-readout").first().innerText() : "";
    if (checks.scfTracePoints > 0) {
      await page.locator(".scf-trace-point").first().hover();
      checks.scfPointReadoutHover = await page.locator(".scf-point-readout").first().innerText();
      await page.locator(".scf-trace-point").first().focus();
      checks.scfPointReadoutFocus = await page.locator(".scf-point-readout").first().innerText();
    }
    const scfSvgDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export SVG", exact: true }).click();
    checks.scfSvgDownloadName = (await scfSvgDownload).suggestedFilename();
    const scfPointsDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export points", exact: true }).click();
    checks.scfPointsDownloadName = (await scfPointsDownload).suggestedFilename();
    checks.scfThresholdCards = await page.locator(".scf-threshold-card").count();
    checks.scfEventChips = await page.locator(".scf-event-chip").count();
    checks.scfEnergyRows = await page.locator(".scf-energy-row").count();
    await setModuleAuditDrawers(true);
    checks.scfQualityPanels = await page.locator(".scf-quality-panel").count();
    checks.scfQualityCards = await page.locator(".scf-quality-card").count();
    checks.scfQualityEvidenceRows = await page.locator(".scf-quality-evidence-row").count();
    checks.scfQualityResidualRows = await page.locator(".scf-quality-residual-row").count();
    checks.scfQualityText = await page.locator(".scf-quality-panel").innerText();
    checks.scfProtocolPanels = await page.locator(".scf-protocol-panel").count();
    checks.scfProtocolCards = await page.locator(".scf-protocol-card").count();
    checks.scfProtocolText = await page.locator(".scf-protocol-panel").innerText();
    const scfProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export SCF protocol", exact: true }).click();
    checks.scfProtocolDownloadName = (await scfProtocolDownload).suggestedFilename();
    checks.scfHandoffPanels = await page.locator(".scf-handoff-panel").count();
    checks.scfHandoffRows = await page.locator(".scf-handoff-row").count();
    checks.scfHandoffText = await page.locator(".scf-handoff-panel").innerText();
    const scfHandoffDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export SCF handoff", exact: true }).click();
    checks.scfHandoffDownloadName = (await scfHandoffDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-scf.png"), fullPage: false });
  }

  if (checks.hasSpectraPanel && !checks.isFrequencySample) {
    await page.locator(".domain-button").filter({ hasText: /^Spectra/ }).click();
    await page.locator(".spectra-master-svg").waitFor({ state: "visible", timeout: 10000 });
    checks.spectraContractText = await page.locator(".module-workspace-frame > .module-context-details").textContent();
    checks.spectraContextReferences = await page.locator(".module-workspace-frame > .module-context-details li").count();
    const spectraWorkspace = page.locator(".spectra-workspace-shell");
    checks.electronicSpectraViewerKind = await spectraWorkspace.getAttribute("data-spectroscopy-viewer");
    checks.spectraActiveSpectralFamily = await spectraWorkspace.getAttribute("data-active-spectral-family");
    checks.spectralDatasetCount = Number(await spectraWorkspace.getAttribute("data-spectral-dataset-count"));
    checks.spectralDatasetInventoryPanels = await spectraWorkspace.locator(".spectrum-dataset-inventory").count();
    checks.spectralDatasetInventoryCompact = await spectraWorkspace.locator(".spectrum-dataset-inventory.compact").count();
    checks.spectralDatasetInventoryText = await spectraWorkspace.locator(".spectrum-dataset-inventory").first().textContent();
    checks.spectraMasterWorkbenchPanels = await spectraWorkspace.locator(".spectra-master-workbench").count();
    checks.spectraMasterInstrumentShell = await spectraWorkspace.locator(".spectra-instrument-shell").count();
    checks.spectraMasterCommandBar = await spectraWorkspace.locator(".spectra-command-bar").count();
    checks.spectraMasterToolbarGeometry = await spectraWorkspace.locator(".spectra-master-toolbar").evaluate((toolbar) => {
      const toolbarRect = toolbar.getBoundingClientRect();
      const groups = Array.from(toolbar.querySelectorAll(".spectra-control-group"));
      const rows = Array.from(new Set(groups.map((group) => Math.round(group.getBoundingClientRect().top))));
      return {
        groupCount: groups.length,
        rowCount: rows.length,
        hasOverflow: groups.some((group) => {
          const rect = group.getBoundingClientRect();
          return rect.left < toolbarRect.left - 1 || rect.right > toolbarRect.right + 1;
        })
      };
    });
    checks.spectraMasterSvg = await spectraWorkspace.locator(".spectra-master-svg").count();
    checks.spectraMasterMoleculeViews = await spectraWorkspace.locator(".spectra-master-workbench [class*='molecule'], .spectra-master-workbench canvas").count();
    checks.spectraMasterSourceRail = await spectraWorkspace.locator(".spectra-source-rail").count();
    checks.spectraMasterInspector = await spectraWorkspace.locator(".spectra-master-inspector").count();
    checks.spectraMasterBottomPanels = await spectraWorkspace.locator(".spectra-master-bottom .spectra-master-panel").count();
    checks.spectraMasterTabs = await spectraWorkspace.locator(".spectra-bottom-tabs button").count();
    checks.spectraMasterImportControls = await spectraWorkspace.locator(".spectra-import-panel textarea[aria-label='Imported spectrum XY data']").count();
    checks.spectraMasterStyleControls = await spectraWorkspace.locator(".spectra-style-editor input, .spectra-style-editor select, .spectra-style-editor textarea").count();
    checks.spectraMasterStyleTargets = await spectraWorkspace.getByLabel("Spectral style target").locator("option").allTextContents();
    checks.spectraMasterLabelControls = await spectraWorkspace.locator(".spectra-label-card input, .spectra-label-card select").count();
    checks.spectraMasterAnnotationControls = await spectraWorkspace.locator(".spectra-annotation-card input, .spectra-annotation-card button").count();
    checks.spectraMasterProcessingControls = await spectraWorkspace.locator("select[aria-label='Spectra baseline correction'], input[aria-label='Spectra smoothing window'], select[aria-label='Spectra derivative order']").count();
    checks.spectraMasterSelectionControls = await spectraWorkspace.locator(".spectra-selection-card button").count();
    checks.spectraMasterExportMenu = await spectraWorkspace.locator(".spectra-export-menu").count();
    checks.spectraMasterExportGroups = await spectraWorkspace.locator(".spectra-export-menu fieldset").count();
    checks.spectraMasterExportButtons = await spectraWorkspace.locator(".spectra-export-menu button").count();
    checks.spectraMasterAlertText = await spectraWorkspace.locator(".spectra-control-alerts").textContent().catch(() => "");
    checks.spectraMasterAxisOptions = await spectraWorkspace.getByLabel("Master spectra axis").locator("option").allTextContents();
    checks.spectraMasterStickToggle = await spectraWorkspace.getByLabel("Show master sticks", { exact: true }).count();
    checks.spectraMasterStickMarksBefore = await spectraWorkspace.locator(".spectra-master-svg .spectra-master-stick").count();
    await spectraWorkspace.getByLabel("Show master sticks", { exact: true }).uncheck();
    checks.spectraMasterStickMarksAfterHide = await spectraWorkspace.locator(".spectra-master-svg .spectra-master-stick").count();
    await spectraWorkspace.getByLabel("Show master sticks", { exact: true }).check();
    await spectraWorkspace.getByLabel("Spectral style target").selectOption("active");
    await spectraWorkspace.getByLabel("Spectral series color").fill("#dc2626");
    checks.spectraMasterStyleColor = await spectraWorkspace.locator(".spectra-master-svg").getAttribute("data-line-width");
    checks.spectraMasterSvgDash = await spectraWorkspace.locator(".spectra-master-svg").getAttribute("data-line-dash");
    checks.spectraMasterImportButton = await spectraWorkspace.getByRole("button", { name: "Load imported spectrum", exact: true }).count();
    checks.spectraMasterReportExport = await spectraWorkspace.locator(".spectra-export-menu button").filter({ hasText: "Export master report MD" }).count();
    checks.spectraLegacyDetails = await spectraWorkspace.locator(".spectra-legacy-details").count();
    checks.spectraLegacyDetailsOpenInitial = await spectraWorkspace.locator(".spectra-legacy-details[open]").count();
    if (checks.spectraLegacyDetails) {
      await spectraWorkspace.locator(".spectra-legacy-details").evaluate((details) => {
        details.open = true;
      });
    }
    checks.electronicSpectraFrequencyScaleControls = await spectraWorkspace.getByLabel("Frequency scale factor", { exact: true }).count();
    checks.electronicSpectraAnimationSpeedControls = await spectraWorkspace.getByLabel("Animation speed", { exact: true }).count();
    checks.spectrumCharts = await page.locator(".spectrum-svg").count();
    checks.spectrumControls = await page.locator(".spectrum-control-grid input, .spectrum-control-grid select").count();
    const spectrumControlGrid = page.locator(".spectrum-control-grid");
    await spectrumControlGrid.getByLabel("Axis").selectOption("nm");
    await spectrumControlGrid.getByLabel("Normalize").selectOption("max");
    await spectrumControlGrid.getByLabel("Shape").selectOption("lorentzian");
    await spectrumControlGrid.getByLabel("FWHM").fill("20");
    await spectrumControlGrid.getByLabel("Peak cutoff", { exact: true }).fill("8");
    await spectrumControlGrid.getByLabel("Assignment cutoff", { exact: true }).fill("5");
    await spectrumControlGrid.getByLabel("Reference peak", { exact: true }).fill("300");
    await spectrumControlGrid.getByLabel("From").fill("");
    await page.locator(".spectrum-toggle-row").getByLabel("NTO transitions").check();
    await page.locator(".spectrum-toggle-row").getByLabel("CMO/NBO transitions").check();
    await page.getByLabel("Per-transition assignment cutoff", { exact: true }).fill("5");
    await page.locator(".spectrum-transition-row input").first().fill("0.05");
    checks.spectrumCurves = await page.locator(".spectrum-curve.primary").count();
    checks.spectrumSensitivityToggle = await page.locator(".spectrum-toggle-row label").filter({ hasText: "Sensitivity fan" }).count();
    checks.spectrumSensitivityCurves = await page.locator(".spectrum-curve.sensitivity").count();
    checks.spectrumBandMarkers = await page.locator(".spectrum-band-marker").count();
    checks.spectrumBandLabels = await page.locator(".spectrum-band-label").count();
    checks.spectrumTransitionRows = await page.locator(".spectrum-transition-row").count();
    checks.spectrumPeakRows = await page.locator(".peak-row").count();
    checks.spectrumBandRows = await page.locator(".spectrum-band-row").count();
    checks.spectrumBandContributorRows = await page.locator(".spectrum-band-contributors").count();
    checks.spectrumTransitionLabels = await page.locator(".spectrum-transition-label").count();
    checks.spectrumTransitionLabelText = await page.locator(".spectrum-transition-label").evaluateAll((items) =>
      items.map((item) => item.textContent || "").join("\n")
    );
    checks.spectrumAssignmentCutoffControls = await page.getByLabel(/Assignment cutoff/i).count();
    checks.spectrumTransitionSortButtons = await page.locator(".spectrum-transition-sortbar button").count();
    checks.spectrumTransitionHeaderText = await page.locator(".spectrum-transition-header").innerText();
    await page.locator(".spectrum-transition-sortbar button").filter({ hasText: "CMO/NBO" }).click();
    checks.spectrumTransitionSortActive = await page.locator(".spectrum-transition-sortbar button.active").innerText();
    checks.spectrumSensitivityPanels = await page.locator(".spectrum-sensitivity-panel").count();
    checks.spectrumSensitivityRows = await page.locator(".spectrum-sensitivity-row").count();
    checks.spectrumSensitivityText = await page.locator(".spectrum-sensitivity-panel").innerText();
    checks.spectrumBandAuditPanels = await page.locator(".spectrum-band-audit-panel").count();
    checks.spectrumBandAuditRows = await page.locator(".spectrum-band-audit-row").count();
    checks.spectrumBandAuditText = await page.locator(".spectrum-band-audit-panel").innerText();
    const spectrumBandDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export band CSV", exact: true }).click();
    checks.spectrumBandCsvDownloadName = (await spectrumBandDownload).suggestedFilename();
    checks.spectrumToolFirstLayout = await captureToolFirstLayout(".plot-workspace", ".spectrum-svg");
    checks.spectrumZoomControls = await page.locator(".spectrum-control-grid button").filter({ hasText: /Zoom|Full range/i }).count();
    await page.locator(".spectrum-control-grid").getByRole("button", { name: "Zoom in", exact: true }).click();
    await page.locator(".spectrum-control-grid").getByRole("button", { name: "Zoom out", exact: true }).click();
    await page.locator(".spectrum-control-grid").getByRole("button", { name: "Full range", exact: true }).click();
    checks.spectrumAlignButton = await page.getByRole("button", { name: "Align to reference", exact: true }).count();
    checks.spectrumDiagnosticsPanels = await page.locator(".spectrum-diagnostics-panel").count();
    checks.spectrumDiagnosticsBelowPlot = await page.evaluate(() => {
      const chart = document.querySelector(".spectrum-chart");
      const diag = document.querySelector(".spectrum-diagnostics-panel");
      if (!chart || !diag) return false;
      return Boolean(chart.compareDocumentPosition(diag) & Node.DOCUMENT_POSITION_FOLLOWING);
    });
    checks.spectrumFirstAssignment = await page.locator(".spectrum-transition-row:not(.spectrum-transition-header) em").first().innerText();
    const spectrumSvgDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export SVG", exact: true }).click();
    checks.spectrumSvgDownloadName = (await spectrumSvgDownload).suggestedFilename();
    const spectrumPngDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export PNG", exact: true }).click();
    checks.spectrumPngDownloadName = (await spectrumPngDownload).suggestedFilename();
    const spectrumPrintPngDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export print PNG", exact: true }).click();
    checks.spectrumPrintPngDownloadName = (await spectrumPrintPngDownload).suggestedFilename();
    const spectrumPlotCsvDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export plot CSV", exact: true }).click();
    checks.spectrumPlotCsvDownloadName = (await spectrumPlotCsvDownload).suggestedFilename();
    const spectrumFigureJsonDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export figure JSON", exact: true }).click();
    checks.spectrumFigureJsonDownloadName = (await spectrumFigureJsonDownload).suggestedFilename();
    checks.spectrumReadout = await page.locator(".plot-readout").first().innerText();
    checks.spectrumPlotTextHasEllipsis = await page.locator(".spectrum-svg text").evaluateAll((items) =>
      items.some((item) => (item.textContent || "").includes("..."))
    );
    checks.spectrumBandPanelHasEllipsis = await page.locator(".spectrum-band-audit-list, .peak-list, .spectrum-selected-band-card").evaluateAll((items) =>
      items.some((item) => (item.textContent || "").includes("..."))
    );
    checks.spectrumSelectedBandCards = await page.locator(".spectrum-selected-band-card").count();
    checks.spectrumSelectedBandText = checks.spectrumSelectedBandCards
      ? await page.locator(".spectrum-selected-band-card").first().innerText()
      : "";
    checks.spectrumTablePreviewPanels = await page.locator(".plot-workspace .table-preview").count();
    checks.spectrumTablePreviewDefaultRows = await page.locator(".plot-workspace .table-preview .mini-table tbody tr").count();
    checks.spectrumTablePreviewRowSelects = await page.locator(".plot-workspace .table-preview select").count();
    checks.spectrumTablePreviewRowOptions = checks.spectrumTablePreviewRowSelects
      ? await page.locator(".plot-workspace .table-preview select option").allTextContents()
      : [];
    if (checks.spectrumTablePreviewRowSelects) {
      await page.locator(".plot-workspace .table-preview select").selectOption("all");
      checks.spectrumTablePreviewAllRows = await page.locator(".plot-workspace .table-preview .mini-table tbody tr").count();
      checks.spectrumTablePreviewNote = await page.locator(".plot-workspace .table-preview .table-note").innerText();
    } else {
      checks.spectrumTablePreviewAllRows = 0;
      checks.spectrumTablePreviewNote = "";
    }
    if (checks.spectrumBandLabels > 0) {
      await page.locator(".spectrum-band-label").first().click({ force: true });
      checks.spectrumBandClickReadout = await page.locator(".plot-readout").first().innerText();
    } else {
      checks.spectrumBandClickReadout = "";
    }
    checks.spectrumWheelScroll = {
      controls: await captureWheelScroll(".spectrum-control-grid"),
      chart: await captureWheelScroll(".primary-chart"),
      diagnostics: await captureWheelScroll(".spectrum-diagnostics-panel")
    };
    await page.locator(".plot-workspace").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-spectra.png"), fullPage: false });
    await page.setViewportSize({ width: 1366, height: 900 });
    checks.spectrumResponsive = await page.evaluate(() => {
      const control = document.querySelector(".spectrum-control-grid");
      const toggle = document.querySelector(".spectrum-toggle-row");
      const analysis = document.querySelector(".spectrum-analysis-grid");
      const chart = document.querySelector(".spectrum-chart");
      const svg = document.querySelector(".spectrum-svg");
      const contract = document.querySelector(".module-workspace-frame > .module-context-details");
      const workspace = document.querySelector(".plot-workspace");
      const workbench = document.querySelector(".spectrum-workbench");
      return {
        controlOverflow: control ? control.scrollWidth - control.clientWidth : 999,
        toggleOverflow: toggle ? toggle.scrollWidth - toggle.clientWidth : 999,
        svgOverflow: svg ? svg.scrollWidth - svg.clientWidth : 999,
        contractOverflow: contract ? contract.scrollWidth - contract.clientWidth : 999,
        workspaceOverflow: workspace ? workspace.scrollWidth - workspace.clientWidth : 999,
        workbenchOverflow: workbench ? workbench.scrollWidth - workbench.clientWidth : 999,
        analysisColumns: analysis ? getComputedStyle(analysis).gridTemplateColumns : "",
        chartHeight: chart?.getBoundingClientRect().height ?? 0,
        documentOverflow: document.documentElement.scrollWidth - window.innerWidth
      };
    });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-spectra-compact.png"), fullPage: false });
    await page.setViewportSize({ width: 1680, height: 1120 });
  }

  if (checks.domainTexts.some((text) => text.startsWith("Orbitals"))) {
    await page.locator(".domain-button").filter({ hasText: /^Orbitals/ }).click();
    await page.locator(".orbitals-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.orbitalToolFirstLayout = await captureToolFirstLayout(".orbitals-workspace", ".orbital-svg");
    checks.orbitalCharts = await page.locator(".orbital-svg").count();
    checks.orbitalEmptyStates = await page.locator(".orbitals-workspace .empty-state").count();
    checks.orbitalScalarBars = await page.locator(".scalar-bar-row").count();
    checks.orbitalOccupationDots = await page.locator(".orbital-occupation-dot").count();
    checks.orbitalNoFractionalText = await page.getByText("No fractional occupations detected", { exact: true }).count();
    checks.orbitalLegendCount = await page.locator(".orbital-occupation-legend").count();
    checks.orbitalLegendMaxHeight = checks.orbitalLegendCount
      ? await page.locator(".orbital-occupation-legend").evaluateAll((items) => Math.max(...items.map((item) => item.getBoundingClientRect().height)))
      : 0;
    const windowInput = page.getByRole("spinbutton", { name: "Window" });
    checks.orbitalWindowDefault = await windowInput.inputValue();
    checks.orbitalWindowMin = await windowInput.getAttribute("min");
    await windowInput.fill("1");
    checks.orbitalWindowValue = await windowInput.inputValue();
    checks.orbitalMinimalReadout = await page.locator(".plot-readout").first().innerText();
    if (checks.orbitalCharts > 0) {
      await windowInput.fill("30");
      checks.orbitalDenseLabelMinGap = await page.locator(".orbital-svg").evaluate((svg) => {
        const byX = new Map();
        svg.querySelectorAll(".orbital-label-text").forEach((label) => {
          const x = Math.round(Number(label.getAttribute("x") || "0"));
          const y = Number(label.getAttribute("y") || "0");
          const current = byX.get(x) || [];
          current.push(y);
          byX.set(x, current);
        });
        let minGap = Infinity;
        for (const ys of byX.values()) {
          ys.sort((a, b) => a - b);
          for (let index = 1; index < ys.length; index += 1) {
            minGap = Math.min(minGap, ys[index] - ys[index - 1]);
          }
        }
        return Number.isFinite(minGap) ? minGap : 999;
      });
      await page.getByRole("combobox", { name: "Units" }).selectOption("hartree");
      await page.locator(".orbitals-workspace .plot-export-menu > summary").click();
      const orbitalSvgDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "SVG figure", exact: true }).click();
      checks.orbitalSvgDownloadName = (await orbitalSvgDownload).suggestedFilename();
    } else {
      checks.orbitalDenseLabelMinGap = 999;
      checks.orbitalSvgDownloadName = "";
    }
    checks.orbitalMetricCards = await page.locator(".orbitals-workspace .metric-card").count();
    checks.orbitalAuditDrawersClosed = await page.locator(".orbitals-workspace .module-audit-details[open]").count();
    await setModuleAuditDrawers(true);
    checks.orbitalScientificPanels = await page.locator(".orbital-scientific-panel").count();
    checks.orbitalScientificText = checks.orbitalScientificPanels
      ? await page.locator(".orbital-scientific-panel").innerText()
      : "";
    if (checks.orbitalScientificPanels) {
      const orbitalProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export orbital protocol", exact: true }).click();
      checks.orbitalProtocolDownloadName = (await orbitalProtocolDownload).suggestedFilename();
      const orbitalRecipeDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export plot recipe", exact: true }).click();
      checks.orbitalRecipeDownloadName = (await orbitalRecipeDownload).suggestedFilename();
    } else {
      checks.orbitalProtocolDownloadName = "";
      checks.orbitalRecipeDownloadName = "";
    }
    checks.orbitalGatePanels = await page.locator(".orbital-gate-panel").count();
    checks.orbitalGateCards = await page.locator(".orbital-gate-card").count();
    checks.orbitalProtocolRows = await page.locator(".orbital-protocol-row").count();
    checks.orbitalGateText = await page.locator(".orbital-gate-panel").innerText();
    checks.orbitalClaimPanels = await page.locator(".orbital-claim-panel").count();
    checks.orbitalClaimCards = await page.locator(".orbital-claim-card").count();
    checks.orbitalClaimText = checks.orbitalClaimPanels
      ? await page.locator(".orbital-claim-panel").innerText()
      : "";
    if (checks.orbitalClaimPanels) {
      const orbitalClaimDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export orbital claim ledger", exact: true }).click();
      checks.orbitalClaimDownloadName = (await orbitalClaimDownload).suggestedFilename();
    } else {
      checks.orbitalClaimDownloadName = "";
    }
    checks.orbitalTargetMatrixPanels = await page.locator(".orbital-target-matrix-panel").count();
    checks.orbitalTargetRows = await page.locator(".orbital-target-row").count();
    checks.orbitalTargetMatrixText = checks.orbitalTargetMatrixPanels
      ? await page.locator(".orbital-target-matrix-panel").innerText()
      : "";
    if (checks.orbitalTargetMatrixPanels) {
      const orbitalTargetDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export target matrix", exact: true }).click();
      checks.orbitalTargetDownloadName = (await orbitalTargetDownload).suggestedFilename();
    } else {
      checks.orbitalTargetDownloadName = "";
    }
    checks.orbitalSurfaceHandoffPanels = await page.locator(".orbital-surface-handoff-panel").count();
    checks.orbitalSurfaceHandoffCards = await page.locator(".orbital-surface-handoff-card").count();
    checks.orbitalSurfaceHandoffText = checks.orbitalSurfaceHandoffPanels
      ? await page.locator(".orbital-surface-handoff-panel").innerText()
      : "";
    if (checks.orbitalSurfaceHandoffPanels) {
      const orbitalSurfaceHandoffDownload = page.waitForEvent("download");
      await page.locator(".orbital-surface-handoff-panel").getByRole("button", { name: "Export viewer handoff", exact: true }).click();
      checks.orbitalSurfaceHandoffDownloadName = (await orbitalSurfaceHandoffDownload).suggestedFilename();
    } else {
      checks.orbitalSurfaceHandoffDownloadName = "";
    }
    checks.orbitalDiagnosticCards = await page.locator(".orbital-diagnostic-card").count();
    checks.orbitalChannelRows = await page.locator(".orbital-channel-row").count();
    checks.orbitalSurfaceChips = await page.locator(".orbital-surface-chip").count();
    checks.orbitalRecipeBoxes = await page.locator(".orbital-recipe-box").count();
    checks.orbitalWindowReadout = await page.locator(".plot-readout").first().innerText();
    await setModuleAuditDrawers(false);
    await page.locator(".orbitals-workspace").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-orbitals.png"), fullPage: false });
  }

  if (checks.hasNboPanel) {
    await page.locator(".domain-button").filter({ hasText: /^NBO/ }).click();
    await page.locator(".nbo-workspace, .domain-empty").first().waitFor({ state: "visible", timeout: 10000 });
    checks.nboRichWorkspace = await page.locator(".nbo-workspace").count();
    if (checks.nboRichWorkspace) {
      checks.nboToolFirstLayout = await captureToolFirstLayout(".nbo-workspace", ".nbo-map-svg");
      await setModuleAuditDrawers(true);
      checks.nboHeroPanels = await page.locator(".nbo-hero-panel").count();
      checks.nboGatePanels = await page.locator(".nbo-gate-panel").count();
      checks.nboGateCards = await page.locator(".nbo-gate-card").count();
      checks.nboEvidenceRows = await page.locator(".nbo-evidence-row").count();
      checks.nboReportRows = await page.locator(".nbo-report-row").count();
      checks.nboGateText = await page.locator(".nbo-gate-panel").innerText();
      checks.nboClaimPanels = await page.locator(".nbo-claim-panel").count();
      checks.nboClaimCards = await page.locator(".nbo-claim-card").count();
      checks.nboClaimText = checks.nboClaimPanels
        ? await page.locator(".nbo-claim-panel").innerText()
        : "";
      if (checks.nboClaimPanels) {
        const nboClaimDownload = page.waitForEvent("download");
        await page.getByRole("button", { name: "Export NBO claim ledger", exact: true }).click();
        checks.nboClaimDownloadName = (await nboClaimDownload).suggestedFilename();
      } else {
        checks.nboClaimDownloadName = "";
      }
      checks.nboRoutePanels = await page.locator(".nbo-route-panel").count();
      checks.nboRouteRows = await page.locator(".nbo-route-row").count();
      checks.nboRouteText = checks.nboRoutePanels
        ? await page.locator(".nbo-route-panel").innerText()
        : "";
      if (checks.nboRoutePanels) {
        const nboRouteDownload = page.waitForEvent("download");
        await page.getByRole("button", { name: "Export NBO claim routes", exact: true }).click();
        checks.nboRouteDownloadName = (await nboRouteDownload).suggestedFilename();
      } else {
        checks.nboRouteDownloadName = "";
      }
      checks.nboProtocolPanels = await page.locator(".nbo-protocol-panel").count();
      checks.nboProtocolCards = await page.locator(".nbo-protocol-card").count();
      checks.nboProtocolText = checks.nboProtocolPanels
        ? await page.locator(".nbo-protocol-panel").innerText()
        : "";
      if (checks.nboProtocolPanels) {
        const nboProtocolDownload = page.waitForEvent("download");
        await page.getByRole("button", { name: "Export NBO protocol", exact: true }).click();
        checks.nboProtocolDownloadName = (await nboProtocolDownload).suggestedFilename();
      }
      checks.nboMetricCards = await page.locator(".nbo-metric-card").count();
      checks.nboMapSvgs = await page.locator(".nbo-map-svg").count();
      checks.nboClassCards = await page.locator(".nbo-class-card").count();
      checks.nboChargeRows = await page.locator(".nbo-charge-row").count();
      checks.nboInteractionPanels = await page.locator(".nbo-interaction-panel").count();
      checks.nboInteractionRows = await page.locator(".nbo-interaction-row").count();
      checks.nboCmoRows = await page.locator(".nbo-cmo-row").count();
      checks.nboCmoText = await page.locator(".nbo-cmo-panel").innerText();
      checks.nboCmoUsesGreekOrbitalLabels = /[πσ]/.test(checks.nboCmoText);
      checks.nboCmoUsesRawAsciiOrbitalLabels = /\b(?:pi|sigma)\s*(?:\*|\()/i.test(checks.nboCmoText);
      checks.nboReadinessCards = await page.locator(".nbo-readiness-card").count();
      checks.nboRecipeBoxes = await page.locator(".nbo-recipe-box").count();
      checks.nboTablePreviews = await page.locator(".nbo-table-panel .table-preview").count();
      checks.nboProjectionOptions = await page.getByLabel("NBO projection").locator("option").evaluateAll((options) =>
        options.map((option) => option.value)
      );
      await page.getByLabel("NBO class").selectOption("lone");
      checks.nboMapReadout = await page.locator(".nbo-map-panel .plot-readout").innerText();
      await setModuleAuditDrawers(false);
      await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-nbo.png"), fullPage: false });
    }
  }

  if (checks.domainTexts.some((text) => text.includes("Geometry"))) {
    await page.locator(".domain-button").filter({ hasText: "Geometry" }).click();
    await page.locator(".molecule-viewer-panel, .geometry-bond-panel").first().waitFor({ state: "visible", timeout: 10000 });
    const moleculeDock = page.locator(".molecule-command-dock");
    checks.geometrySummaryCards = await page.locator(".geometry-summary-grid .metric-card").count();
    checks.moleculePrimaryLayout = await page.locator(".molecule-primary-layout").count();
    checks.moleculeScienceDetails = await page.locator(".molecule-science-details").count();
    checks.moleculeScienceDetailsOpen = await page.locator(".molecule-science-details[open]").count();
    checks.moleculeLayerReadoutCount = await page.locator(".molecule-layer-readout").count();
    checks.moleculePostCanvasReadoutCount = await page.locator(".molecule-viewer-panel > .plot-readout, .molecule-canvas-shell > .plot-readout").count();
    checks.moleculeLayout = await page.evaluate(() => {
      const panel = document.querySelector(".molecule-viewer-panel");
      const controls = document.querySelector(".molecule-controls");
      const quickActions = document.querySelector(".molecule-quick-actions");
      const commandDock = document.querySelector(".molecule-command-dock");
      const canvas = document.querySelector(".molecule-canvas-shell");
      const svg = document.querySelector(".molecule-svg");
      const triad = document.querySelector(".molecule-orientation-triad");
      const inspector = document.querySelector(".molecule-atom-inspector-panel");
      const ledger = document.querySelector(".geometry-ledger-panel");
      const atomCircles = Array.from(document.querySelectorAll(".molecule-atom-core"));
      const follows = (first, second) => first && second
        ? Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)
        : false;
      const rect = (node) => node ? node.getBoundingClientRect() : null;
      const panelRect = rect(panel);
      const controlsRect = rect(controls);
      const commandDockRect = rect(commandDock);
      const svgRect = rect(svg);
      const triadRect = rect(triad);
      const atomRects = atomCircles.map(rect).filter(Boolean);
      const atomTop = atomRects.length ? Math.min(...atomRects.map((item) => item.top)) : null;
      const overlapArea = (first, second) => {
        if (!first || !second) return 0;
        const overlapX = Math.max(0, Math.min(first.right, second.right) - Math.max(first.left, second.left));
        const overlapY = Math.max(0, Math.min(first.bottom, second.bottom) - Math.max(first.top, second.top));
        return overlapX * overlapY;
      };
      return {
        commandDockBeforeSvg: follows(commandDock, svg),
        shellContainsControls: Boolean(canvas && controls && canvas.contains(controls)),
        shellContainsQuickActions: Boolean(canvas && quickActions && canvas.contains(quickActions)),
        shellContainsInspector: Boolean(canvas && inspector && canvas.contains(inspector)),
        inspectorInsideControls: Boolean(controls && inspector && controls.contains(inspector)),
        controlsBeforeSvg: follows(controls, svg),
        canvasBeforeInspector: follows(canvas, inspector),
        viewerBeforeGeometryLedger: follows(panel, ledger),
        postCanvasReadoutsRemoved: !document.querySelector(".molecule-layer-readout, .molecule-viewer-panel > .plot-readout, .molecule-canvas-shell > .plot-readout, .molecule-science-details"),
        commandDockToSvgPx: commandDockRect && svgRect ? svgRect.top - commandDockRect.bottom : null,
        commandDockOutsideSvg: Boolean(commandDockRect && svgRect && commandDockRect.bottom <= svgRect.top - 1),
        commandDockSvgOverlapArea: overlapArea(commandDockRect, svgRect),
        controlsToSvgPx: controlsRect && svgRect ? svgRect.top - controlsRect.bottom : null,
        svgTopDeltaFromPanelPx: panelRect && svgRect ? svgRect.top - panelRect.top : null,
        atomCirclesBelowCommandDock: Boolean(commandDockRect && atomTop !== null && atomTop >= commandDockRect.bottom + 4),
        triadBelowCommandDock: Boolean(commandDockRect && triadRect && triadRect.top >= commandDockRect.bottom + 4),
        triadInsideCanvas: Boolean(canvas && triad && canvas.contains(triad))
      };
    });
    checks.moleculeControlMenus = await page.locator(".molecule-tool-menu > summary").evaluateAll((items) =>
      items.map((item) => item.textContent?.trim() || "")
    );
    checks.moleculeInitialInspectedAtoms = await page.locator(".molecule-atom.inspected").count();
    checks.moleculeInitialInspectorText = await page.locator(".molecule-atom-inspector-panel").textContent();
    checks.moleculeMenuControlLabels = await page.locator(".molecule-controls .molecule-tool-menu-panel label").evaluateAll((items) =>
      items.map((item) => item.textContent?.replace(/\s+/g, " ").trim() || "")
    );
    checks.moleculeMenuControlPlacement = await page.evaluate(() => {
      const menuLabels = Array.from(document.querySelectorAll(".molecule-controls .molecule-tool-menu-panel label"))
        .map((item) => item.textContent?.replace(/\s+/g, " ").trim().toLowerCase() || "");
      return {
        representation: menuLabels.some((label) => label.startsWith("representation")),
        atomicRadius: menuLabels.some((label) => label.startsWith("atomic radii")),
        labels: document.querySelectorAll('.molecule-tool-menu-labels button[aria-label="Toggle molecule atom and property labels"]').length === 1,
        quickSelectCount: document.querySelectorAll(".molecule-quick-actions select").length
      };
    });
    checks.moleculeQuickActions = await moleculeDock.locator(".molecule-quick-actions button").evaluateAll((items) =>
      items.map((item) => item.textContent?.trim() || item.getAttribute("aria-label") || "")
    );
    checks.moleculeFactStripItems = await page.locator(".molecule-fact-strip span").count();
    checks.moleculeFactStripText = await page.locator(".molecule-fact-strip").innerText();
    checks.moleculeAxesInitial = await page.locator(".molecule-svg").getAttribute("data-show-axes");
    checks.moleculeBackgroundInitial = await page.locator(".molecule-svg").getAttribute("data-background-mode");
    checks.moleculeAromaticRingCount = Number(await page.locator(".molecule-svg").getAttribute("data-aromatic-rings"));
    checks.moleculeAromaticRingCirclesInitial = await page.locator(".molecule-aromatic-ring-circle").count();
    await openMoleculeMenu("View");
    const moleculeAxesToggle = moleculeDock.getByRole("checkbox", { name: "Axes", exact: true });
    checks.moleculeAxesToggle = await moleculeAxesToggle.count();
    if (checks.moleculeAxesToggle) {
      await moleculeAxesToggle.uncheck();
      checks.moleculeAxesAfterToggleOff = await page.locator(".molecule-svg").getAttribute("data-show-axes");
      await moleculeAxesToggle.check();
      checks.moleculeAxesAfterToggleOn = await page.locator(".molecule-svg").getAttribute("data-show-axes");
    }
    await openMoleculeMenu("Bonds");
    const moleculeRingsToggle = moleculeDock.getByRole("checkbox", { name: "Rings", exact: true });
    checks.moleculeRingsToggle = await moleculeRingsToggle.count();
    checks.moleculeRingsToggleEnabled = checks.moleculeRingsToggle ? await moleculeRingsToggle.isEnabled() : false;
    if (checks.moleculeRingsToggleEnabled) {
      await moleculeRingsToggle.check();
      checks.moleculeAromaticRingCirclesAfterToggle = await page.locator(".molecule-aromatic-ring-circle").count();
      checks.moleculeAromaticRingsDataAfterToggle = await page.locator(".molecule-svg").getAttribute("data-show-aromatic-rings");
      checks.moleculeAromaticRingTransformAfterToggle = await page.locator(".molecule-aromatic-ring-circle").first().getAttribute("transform");
      checks.moleculeAromaticRingAngleAfterToggle = await page.locator(".molecule-aromatic-ring-circle").first().getAttribute("data-ring-angle");
      await moleculeRingsToggle.uncheck();
    }
    await openMoleculeMenu("Appearance");
    const moleculeBackgroundSelect = moleculeDock.getByLabel("Molecule background", { exact: true });
    checks.moleculeBackgroundControl = await moleculeBackgroundSelect.count();
    if (checks.moleculeBackgroundControl) {
      await moleculeBackgroundSelect.selectOption("dark");
      checks.moleculeBackgroundAfterDark = await page.locator(".molecule-svg").getAttribute("data-background-mode");
      const moleculeDipoleOverlayForDark = page.locator(".molecule-dipole-overlay");
      checks.moleculeDipoleDarkOverlay = await moleculeDipoleOverlayForDark.count();
      checks.moleculeDipoleDarkStyle = checks.moleculeDipoleDarkOverlay
        ? await moleculeDipoleOverlayForDark.evaluate((overlay) => {
            const styleOf = (selector) => {
              const node = overlay.querySelector(selector);
              if (!node) return null;
              const style = window.getComputedStyle(node);
              return {
                fill: style.fill,
                opacity: style.opacity,
                stroke: style.stroke,
                strokeWidth: style.strokeWidth
              };
            };
            return {
              halo: styleOf(".molecule-dipole-halo"),
              shaft: styleOf(".molecule-dipole-shaft"),
              head: styleOf(".molecule-dipole-head"),
              label: styleOf(".molecule-dipole-label")
            };
          })
        : null;
      await moleculeBackgroundSelect.selectOption("transparent");
      checks.moleculeBackgroundAfterTransparent = await page.locator(".molecule-svg").getAttribute("data-background-mode");
      await moleculeBackgroundSelect.selectOption("light");
      checks.moleculeBackgroundAfterRestore = await page.locator(".molecule-svg").getAttribute("data-background-mode");
    }
    checks.moleculeControlHorizontalOverflow = await page.locator(".molecule-controls").evaluate((controls) =>
      Math.max(0, controls.scrollWidth - controls.clientWidth)
    );
    checks.moleculeQuickActionHorizontalOverflow = await page.locator(".molecule-quick-actions").evaluate((controls) =>
      Math.max(0, controls.scrollWidth - controls.clientWidth)
    );
    checks.moleculeCanvasBeforeMenus = await page.evaluate(() => {
      const dock = document.querySelector(".molecule-command-dock");
      const svg = document.querySelector(".molecule-svg");
      const shell = document.querySelector(".molecule-canvas-shell");
      const rect = (node) => node ? node.getBoundingClientRect() : null;
      const dockRect = rect(dock);
      const svgRect = rect(svg);
      const shellRect = rect(shell);
      return {
        dockTop: dockRect?.top ?? null,
        dockHeight: dockRect?.height ?? null,
        svgTop: svgRect?.top ?? null,
        svgHeight: svgRect?.height ?? null,
        shellHeight: shellRect?.height ?? null
      };
    });
    await openMoleculeMenu("Bonds");
    checks.moleculeBondMenuLayout = await page.evaluate(() => {
      const dock = document.querySelector(".molecule-command-dock");
      const panel = document.querySelector(".molecule-tool-menu[open] .molecule-tool-menu-panel");
      const controls = document.querySelector(".molecule-controls");
      const quickActions = document.querySelector(".molecule-quick-actions");
      const shell = document.querySelector(".molecule-canvas-shell");
      const svg = document.querySelector(".molecule-svg");
      const doc = document.documentElement;
      const rect = (node) => node ? node.getBoundingClientRect() : null;
      const dockRect = rect(dock);
      const panelRect = rect(panel);
      const controlsRect = rect(controls);
      const quickActionsRect = rect(quickActions);
      const shellRect = rect(shell);
      const svgRect = rect(svg);
      const panelTransform = panel ? window.getComputedStyle(panel).transform : "";
      const panelStyle = panel ? window.getComputedStyle(panel) : null;
      return {
        panelWithinDockX: Boolean(dockRect && panelRect && panelRect.left >= dockRect.left - 1 && panelRect.right <= dockRect.right + 1),
        panelWithinShellX: Boolean(shellRect && panelRect && panelRect.left >= shellRect.left - 1 && panelRect.right <= shellRect.right + 1),
        panelWithinShellY: Boolean(shellRect && panelRect && panelRect.top >= shellRect.top - 1 && panelRect.bottom <= shellRect.bottom + 1),
        panelWithinViewportX: Boolean(panelRect && panelRect.left >= -1 && panelRect.right <= window.innerWidth + 1),
        panelWithinViewportY: Boolean(panelRect && panelRect.top >= -1 && panelRect.bottom <= window.innerHeight + 1),
        panelUsesNoSideShift: !panelTransform || panelTransform === "none",
        panelPosition: panelStyle?.position ?? "",
        panelOverflowY: panelStyle?.overflowY ?? "",
        panelHasVerticalScroller: panel ? panel.scrollHeight > panel.clientHeight + 3 && ["auto", "scroll"].includes(panelStyle?.overflowY ?? "") : true,
        panelHeight: panelRect?.height ?? null,
        panelOverflowX: panel ? Math.max(0, panel.scrollWidth - panel.clientWidth) : null,
        controlsOverflowX: controls ? Math.max(0, controls.scrollWidth - controls.clientWidth) : null,
        quickActionsOverflowX: quickActions ? Math.max(0, quickActions.scrollWidth - quickActions.clientWidth) : null,
        documentOverflowX: Math.max(0, doc.scrollWidth - doc.clientWidth),
        panelWidth: panelRect ? panelRect.width : null,
        dockWidth: dockRect ? dockRect.width : null,
        dockHeight: dockRect ? dockRect.height : null,
        svgTop: svgRect ? svgRect.top : null,
        svgHeight: svgRect ? svgRect.height : null,
        shellHeight: shellRect ? shellRect.height : null,
        controlsWidth: controlsRect ? controlsRect.width : null,
        quickActionsWidth: quickActionsRect ? quickActionsRect.width : null
      };
    });
    await openMoleculeMenu("Inspect");
    checks.moleculeInspectMenuLayout = await page.evaluate(() => {
      const dock = document.querySelector(".molecule-command-dock");
      const panel = document.querySelector(".molecule-tool-menu[open] .molecule-tool-menu-panel");
      const shell = document.querySelector(".molecule-canvas-shell");
      const svg = document.querySelector(".molecule-svg");
      const inspector = document.querySelector(".molecule-tool-menu[open] .molecule-atom-inspector-panel");
      const legend = document.querySelector(".molecule-tool-menu[open] .molecule-property-legend, .molecule-tool-menu[open] .molecule-element-legend");
      const doc = document.documentElement;
      const rect = (node) => node ? node.getBoundingClientRect() : null;
      const dockRect = rect(dock);
      const panelRect = rect(panel);
      const shellRect = rect(shell);
      const svgRect = rect(svg);
      const panelStyle = panel ? window.getComputedStyle(panel) : null;
      return {
        inspectorPresent: Boolean(inspector),
        legendPresent: Boolean(legend),
        panelWidth: panelRect?.width ?? null,
        panelWithinDockX: Boolean(dockRect && panelRect && panelRect.left >= dockRect.left - 1 && panelRect.right <= dockRect.right + 1),
        panelWithinShellX: Boolean(shellRect && panelRect && panelRect.left >= shellRect.left - 1 && panelRect.right <= shellRect.right + 1),
        panelWithinViewportX: Boolean(panelRect && panelRect.left >= -1 && panelRect.right <= window.innerWidth + 1),
        panelWithinViewportY: Boolean(panelRect && panelRect.top >= -1 && panelRect.bottom <= window.innerHeight + 1),
        panelPosition: panelStyle?.position ?? "",
        panelOverflowY: panelStyle?.overflowY ?? "",
        panelHasVerticalScroller: panel ? panel.scrollHeight > panel.clientHeight + 3 && ["auto", "scroll"].includes(panelStyle?.overflowY ?? "") : true,
        panelHeight: panelRect?.height ?? null,
        panelOverflowX: panel ? Math.max(0, panel.scrollWidth - panel.clientWidth) : null,
        documentOverflowX: Math.max(0, doc.scrollWidth - doc.clientWidth),
        dockHeight: dockRect ? dockRect.height : null,
        svgTop: svgRect ? svgRect.top : null,
        svgHeight: svgRect ? svgRect.height : null,
        shellHeight: shellRect ? shellRect.height : null
      };
    });
    checks.moleculeSvg = await page.locator(".molecule-svg").count();
    checks.moleculeAtoms = await page.locator(".molecule-atom").count();
    checks.moleculeBonds = await page.locator(".molecule-bond").count();
    checks.moleculeBondGroups = await page.locator(".molecule-bond-group").count();
    checks.moleculeGeometryDepthSort = await page.locator(".molecule-svg").getAttribute("data-geometry-depth-sort");
    checks.moleculeGeometryDepthOrder = await page.locator(".molecule-scene-camera").evaluate((camera) => {
      const geometryItems = Array.from(camera.children)
        .filter((item) => item.classList.contains("molecule-atom") || item.classList.contains("molecule-bond-group"))
        .map((item, index) => ({
          index,
          kind: item.classList.contains("molecule-atom") ? "atom" : "bond",
          depth: Number.parseFloat(item.getAttribute("data-depth") || "NaN")
        }));
      const firstAtomIndex = geometryItems.findIndex((item) => item.kind === "atom");
      const lastBondIndex = geometryItems.reduce((last, item, index) => item.kind === "bond" ? index : last, -1);
      return {
        itemCount: geometryItems.length,
        firstAtomIndex,
        lastBondIndex,
        hasBondAfterAtom: firstAtomIndex >= 0 && lastBondIndex > firstAtomIndex,
        allDepthsFinite: geometryItems.every((item) => Number.isFinite(item.depth)),
        sortedAscending: geometryItems.every((item, index) => index === 0 || item.depth + 0.0001 >= geometryItems[index - 1].depth)
      };
    });
    checks.moleculeAtomCores = await page.locator(".molecule-atom-core").count();
    checks.moleculeAtomOcclusions = await page.locator(".molecule-atom-occlusion").count();
    checks.moleculeAtomCoreOpacityValues = await page.locator(".molecule-atom-core").evaluateAll((atoms) =>
      atoms.map((atom) => ({
        attrOpacity: atom.getAttribute("opacity") || "",
        cssOpacity: window.getComputedStyle(atom).opacity,
        cssFillOpacity: window.getComputedStyle(atom).fillOpacity
      }))
    );
    checks.moleculeAtomCoreStrokeWidths = await page.locator(".molecule-atom-core").evaluateAll((atoms) =>
      atoms
        .map((atom) => Number.parseFloat(window.getComputedStyle(atom).strokeWidth || atom.getAttribute("stroke-width") || "0"))
        .filter((value) => Number.isFinite(value))
    );
    checks.moleculeAtomCoreMaxStrokeWidth = checks.moleculeAtomCoreStrokeWidths.length
      ? Math.max(...checks.moleculeAtomCoreStrokeWidths)
      : null;
    checks.moleculeAtomOcclusionOpacityValues = await page.locator(".molecule-atom-occlusion").evaluateAll((atoms) =>
      atoms.map((atom) => ({
        attrOpacity: atom.getAttribute("opacity") || "",
        attrFillOpacity: atom.getAttribute("fill-opacity") || "",
        cssOpacity: window.getComputedStyle(atom).opacity,
        cssFillOpacity: window.getComputedStyle(atom).fillOpacity,
        stroke: window.getComputedStyle(atom).stroke
      }))
    );
    checks.moleculeAtomHighlights = await page.locator(".molecule-atom-highlight").count();
    checks.moleculeAtomDepthShadows = await page.locator(".molecule-atom-depth-shadow").count();
    checks.moleculeAtomRimShades = await page.locator(".molecule-atom-rim-shade").count();
    checks.moleculeBondHalos = await page.locator(".molecule-bond-halo").count();
    checks.moleculeBondHighlights = await page.locator(".molecule-bond-highlight").count();
    checks.moleculeBondDepthShadows = await page.locator(".molecule-bond-depth-shadow").count();
    checks.moleculeOrientationAxes = await page.locator(".molecule-orientation-axis").count();
    checks.moleculeOrientationShafts = await page.locator(".molecule-orientation-shaft").count();
    checks.moleculeOrientationHeads = await page.locator(".molecule-orientation-head").count();
    checks.moleculeOrientationHighlights = await page.locator(".molecule-orientation-highlight").count();
    checks.moleculeOrientationOrigin = await page.locator(".molecule-orientation-origin").count();
    checks.moleculeOrientationLabels = await page.locator(".molecule-orientation-label").evaluateAll((labels) =>
      labels.map((label) => label.textContent?.trim() || "")
    );
    checks.moleculeOrientationReadout = await page.locator(".molecule-orientation-readout-panel").count();
    checks.moleculeOrientationReadoutText = checks.moleculeOrientationReadout
      ? await page.locator(".molecule-orientation-readout-panel").innerText()
      : "";
    checks.moleculeLayerReadoutCountAfterRender = await page.locator(".molecule-layer-readout").count();
    checks.moleculeDipoleOverlay = await page.locator(".molecule-dipole-overlay").count();
    checks.moleculeDipoleText = checks.moleculeDipoleOverlay
      ? await page.locator(".molecule-dipole-overlay").textContent()
      : "";
    checks.moleculeDipoleHead = await page.locator(".molecule-dipole-head").count();
    checks.moleculeDipoleShadow = await page.locator(".molecule-dipole-shadow-line").count();
    checks.moleculeDipoleShaft = await page.locator(".molecule-dipole-shaft").count();
    checks.moleculeDipoleTailCross = await page.locator(".molecule-dipole-tail-cross").count();
    checks.moleculeDipoleLabel = checks.moleculeDipoleOverlay
      ? await page.locator(".molecule-dipole-label").textContent()
      : "";
    await openMoleculeMenu("Appearance");
    const moleculeDepthCue = moleculeDock.getByLabel("Molecule depth cue", { exact: true });
    checks.moleculeDepthCueControl = await moleculeDepthCue.count();
    checks.moleculeDepthCueOptions = checks.moleculeDepthCueControl
      ? await moleculeDepthCue.locator("option").evaluateAll((options) => options.map((option) => option.value))
      : [];
    checks.moleculeDepthCueValue = checks.moleculeDepthCueControl ? await moleculeDepthCue.inputValue() : "";
    await openMoleculeMenu("Properties");
    const moleculeDipoleScale = moleculeDock.getByLabel("Dipole vector scale", { exact: true });
    checks.moleculeDipoleScaleControl = await moleculeDipoleScale.count();
    if (checks.moleculeDipoleScaleControl) {
      checks.moleculeDipoleScaleEnabled = await moleculeDipoleScale.isEnabled();
      checks.moleculeDipoleScaleInitial = await moleculeDipoleScale.inputValue();
      checks.moleculeDipoleScaleShaftBefore = await page.locator(".molecule-dipole-shaft").first().evaluate((shaft) => [
        shaft.getAttribute("x1"),
        shaft.getAttribute("y1"),
        shaft.getAttribute("x2"),
        shaft.getAttribute("y2"),
        shaft.getAttribute("stroke-width")
      ].join("|"));
      if (checks.moleculeDipoleScaleEnabled) {
        await moleculeDipoleScale.evaluate((input) => {
          const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
          setter?.call(input, "1.4");
          input.dispatchEvent(new Event("input", { bubbles: true }));
          input.dispatchEvent(new Event("change", { bubbles: true }));
        });
        await page.waitForFunction((before) => {
          const shaft = document.querySelector(".molecule-dipole-shaft");
          const current = [
            shaft?.getAttribute("x1"),
            shaft?.getAttribute("y1"),
            shaft?.getAttribute("x2"),
            shaft?.getAttribute("y2"),
            shaft?.getAttribute("stroke-width")
          ].join("|");
          return current !== before;
        }, checks.moleculeDipoleScaleShaftBefore, { timeout: 3000 });
      }
      checks.moleculeDipoleScaleAfter = await moleculeDipoleScale.inputValue();
      checks.moleculeDipoleScaleShaftAfter = await page.locator(".molecule-dipole-shaft").first().evaluate((shaft) => [
        shaft.getAttribute("x1"),
        shaft.getAttribute("y1"),
        shaft.getAttribute("x2"),
        shaft.getAttribute("y2"),
        shaft.getAttribute("stroke-width")
      ].join("|"));
      checks.moleculeDipoleScaleChanged = checks.moleculeDipoleScaleShaftAfter !== checks.moleculeDipoleScaleShaftBefore;
    }
    await openMoleculeMenu("Labels");
    const moleculeLabelsButton = moleculeDock.getByRole("button", { name: "Toggle molecule atom and property labels", exact: true });
    checks.moleculeLabelsButton = await moleculeLabelsButton.count();
    checks.moleculeLabelsButtonPressedBefore = checks.moleculeLabelsButton ? await moleculeLabelsButton.first().getAttribute("aria-pressed") : "";
    if (checks.moleculeLabelsButton && checks.moleculeLabelsButtonPressedBefore !== "true") {
      await moleculeLabelsButton.first().click();
    }
    checks.moleculeLabelsButtonPressedAfter = checks.moleculeLabelsButton ? await moleculeLabelsButton.first().getAttribute("aria-pressed") : "";
    await openMoleculeMenu("Labels");
    const moleculeMenuLabelsToggle = moleculeDock.locator(".molecule-tool-menu-labels").getByRole("button", { name: "Toggle molecule atom and property labels", exact: true });
    checks.moleculeMenuLabelsToggle = await moleculeMenuLabelsToggle.count();
    if (checks.moleculeMenuLabelsToggle) {
      checks.moleculeMenuLabelsTogglePressedInitial = await moleculeMenuLabelsToggle.first().getAttribute("aria-pressed");
      await moleculeMenuLabelsToggle.first().click();
      checks.moleculeMenuLabelsTogglePressedAfterOff = await moleculeMenuLabelsToggle.first().getAttribute("aria-pressed");
      checks.moleculeLabelsStateAfterMenuOff = checks.moleculeLabelsButton
        ? await moleculeLabelsButton.first().getAttribute("aria-pressed")
        : "";
      await moleculeMenuLabelsToggle.first().click();
      checks.moleculeMenuLabelsTogglePressedAfterOn = await moleculeMenuLabelsToggle.first().getAttribute("aria-pressed");
      checks.moleculeLabelsStateAfterMenuOn = checks.moleculeLabelsButton
        ? await moleculeLabelsButton.first().getAttribute("aria-pressed")
        : "";
    }
    const moleculeLabelAmount = moleculeDock.getByLabel("Molecule label amount", { exact: true });
    checks.moleculeLabelAmountControl = await moleculeLabelAmount.count();
    checks.moleculeLabelAmountInitial = checks.moleculeLabelAmountControl ? await moleculeLabelAmount.inputValue() : "";
    if (checks.moleculeLabelAmountControl) {
      const smartPositionButton = moleculeDock.getByRole("button", { name: "Smart positioning", exact: true });
      checks.moleculeSmartPositionButton = await smartPositionButton.count();
      if (checks.moleculeSmartPositionButton) {
        await smartPositionButton.click();
        checks.moleculeLabelAmountAfterSmart = await moleculeLabelAmount.inputValue();
      }
      await moleculeLabelAmount.evaluate((input) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(input, "1.6");
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      checks.moleculeLabelAmountAfter = await moleculeLabelAmount.inputValue();
    }
    const moleculeLabelSize = moleculeDock.getByLabel("Molecule label size", { exact: true });
    checks.moleculeLabelSizeControl = await moleculeLabelSize.count();
    checks.moleculeLabelSizeInitial = checks.moleculeLabelSizeControl ? await moleculeLabelSize.inputValue() : "";
    if (checks.moleculeLabelSizeControl) {
      await moleculeLabelSize.evaluate((input) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(input, "1.25");
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      checks.moleculeLabelSizeAfter = await moleculeLabelSize.inputValue();
    }
    const moleculeLabelColorMode = moleculeDock.getByLabel("Molecule label color mode", { exact: true });
    checks.moleculeLabelColorModeControl = await moleculeLabelColorMode.count();
    if (checks.moleculeLabelColorModeControl) {
      await moleculeLabelColorMode.selectOption("light");
      checks.moleculeLabelColorModeAfter = await moleculeLabelColorMode.inputValue();
    }
    const moleculePropertyLabels = moleculeDock.getByLabel("Molecule property labels", { exact: true });
    checks.moleculePropertyLabelsControl = await moleculePropertyLabels.count();
    const moleculeLabelProperty = moleculeDock.getByLabel("Molecule label property", { exact: true });
    checks.moleculeLabelPropertyControl = await moleculeLabelProperty.count();
    if (checks.moleculeLabelPropertyControl) {
      checks.moleculeLabelPropertyInitial = await moleculeLabelProperty.inputValue();
      checks.moleculeLabelPropertyOptions = await moleculeLabelProperty.locator("option").evaluateAll((options) =>
        options.map((option) => option.textContent?.trim() || "")
      );
      if ((checks.moleculeLabelPropertyOptions?.length ?? 0) > 1) {
        await moleculeLabelProperty.selectOption({ index: 1 });
        checks.moleculeLabelPropertyAfterSelect = await moleculeLabelProperty.inputValue();
      }
    }
    const hidePropertyLabelsButton = moleculeDock.getByRole("button", { name: "Hide property labels", exact: true });
    checks.moleculeHidePropertyLabelsButton = await hidePropertyLabelsButton.count();
    if (checks.moleculeHidePropertyLabelsButton && checks.moleculePropertyLabelsControl) {
      checks.moleculePropertyLabelsTogglePressedInitial = await hidePropertyLabelsButton.first().getAttribute("aria-pressed");
      await hidePropertyLabelsButton.first().click();
      checks.moleculePropertyLabelsModeAfterHide = await moleculePropertyLabels.inputValue();
      const showPropertyLabelsButton = moleculeDock.getByRole("button", { name: "Show property labels", exact: true });
      checks.moleculeShowPropertyLabelsButton = await showPropertyLabelsButton.count();
      if (checks.moleculeShowPropertyLabelsButton) {
        await showPropertyLabelsButton.first().click();
        checks.moleculePropertyLabelsModeAfterShow = await moleculePropertyLabels.inputValue();
      }
    }
    if (checks.moleculePropertyLabelsControl) {
      await moleculePropertyLabels.selectOption("selected");
      checks.moleculePropertyLabelsModeAfter = await moleculePropertyLabels.inputValue();
      const propertyRows = page.locator(".molecule-label-property-row");
      checks.moleculeLabelPropertyRows = await propertyRows.count();
      const selectedRows = Math.min(2, checks.moleculeLabelPropertyRows);
      for (let index = 0; index < selectedRows; index += 1) {
        await propertyRows.nth(index).locator('input[type="checkbox"]').check();
      }
      checks.moleculeLabelPropertyChecked = await page.locator(".molecule-label-property-row input[type='checkbox']:checked").count();
      checks.moleculePropertyStackLabelCount = await page.locator(".molecule-property-value-label").count();
      checks.moleculePropertyStackedLabelCount = await page.locator(".molecule-property-value-label.stacked").count();
      await moleculePropertyLabels.selectOption("selected-atom");
      checks.moleculePropertyLabelsSelectedAtomMode = await moleculePropertyLabels.inputValue();
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          if (menu instanceof HTMLDetailsElement) menu.open = false;
        });
      });
      const selectedAtomLabelTestAtoms = page.locator(".molecule-atom-core");
      const selectedAtomLabelTestCount = await selectedAtomLabelTestAtoms.count();
      if (selectedAtomLabelTestCount > 0) {
        await selectedAtomLabelTestAtoms.nth(selectedAtomLabelTestCount - 1).click();
        checks.moleculeSelectedAfterClick = await page.locator(".molecule-atom.inspected").count();
        checks.moleculeSelectedAtomOnlyAtomLabels = await page.locator(".molecule-label").count();
        checks.moleculeSelectedAtomOnlyPropertyLabels = await page.locator(".molecule-property-value-label").count();
        await selectedAtomLabelTestAtoms.nth(selectedAtomLabelTestCount - 1).click();
        checks.moleculeSelectedAfterSecondClick = await page.locator(".molecule-atom.inspected").count();
      }
      await openMoleculeMenu("Labels");
      await moleculePropertyLabels.selectOption("selected");
    }
    checks.moleculeLabelCssVars = await page.locator(".molecule-svg").evaluate((svg) => {
      const style = window.getComputedStyle(svg);
      return {
        scale: style.getPropertyValue("--molecule-label-scale").trim(),
        fill: style.getPropertyValue("--molecule-label-fill").trim(),
        stroke: style.getPropertyValue("--molecule-label-stroke").trim()
      };
    });
    await openMoleculeMenu("Export");
    const moleculeSvgDownload = page.waitForEvent("download");
    await moleculeDock.getByRole("button", { name: "Export SVG", exact: true }).click();
    checks.moleculeSvgDownloadName = (await moleculeSvgDownload).suggestedFilename();
    const moleculePngDownload = page.waitForEvent("download");
    await moleculeDock.getByRole("button", { name: "Export PNG 4x", exact: true }).click();
    checks.moleculePngDownloadName = (await moleculePngDownload).suggestedFilename();
    const moleculePngScale = moleculeDock.getByLabel("Molecule PNG scale", { exact: true });
    checks.moleculePngScaleOptions = await moleculePngScale.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculePngScaleValue = await moleculePngScale.inputValue();
    await moleculePngScale.selectOption("8");
    const moleculePngBackground = moleculeDock.getByLabel("Molecule PNG background", { exact: true });
    checks.moleculePngBackgroundOptions = await moleculePngBackground.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculePngBackgroundValue = await moleculePngBackground.inputValue();
    await moleculePngBackground.selectOption("transparent");
    const moleculePublicationPngDownload = page.waitForEvent("download");
    await moleculeDock.getByRole("button", { name: "Export publication PNG", exact: true }).click();
    checks.moleculePublicationPngDownloadName = (await moleculePublicationPngDownload).suggestedFilename();
    checks.moleculePngScaleAfterSelect = await moleculePngScale.inputValue();
    checks.moleculePngBackgroundAfterSelect = await moleculePngBackground.inputValue();
    const moleculeStandaloneDownload = page.waitForEvent("download", {
      predicate: (download) => download.suggestedFilename() === "orca-molecule-viewer.html"
    });
    await moleculeDock.getByRole("button", { name: "Export standalone HTML", exact: true }).click();
    const moleculeStandaloneDownloadResult = await moleculeStandaloneDownload;
    checks.moleculeStandaloneDownloadName = moleculeStandaloneDownloadResult.suggestedFilename();
    await page.waitForFunction(() => {
      const downloads = window.__workbenchSmokeDownloads || [];
      const download = downloads.slice().reverse().find((entry) => entry.filename === "orca-molecule-viewer.html");
      return Boolean(download && window.__workbenchSmokeBlobTextByUrl?.[download.href]);
    }, null, { timeout: 5000 }).catch(() => {});
    const moleculeStandaloneHtml = await page.evaluate(() => {
      const downloads = window.__workbenchSmokeDownloads || [];
      const download = downloads.slice().reverse().find((entry) => entry.filename === "orca-molecule-viewer.html");
      return download ? window.__workbenchSmokeBlobTextByUrl?.[download.href] || "" : "";
    });
    if (moleculeStandaloneHtml) {
      await fs.writeFile(path.join(screenshotDir, "workbench-standalone-molecule-viewer.html"), moleculeStandaloneHtml, "utf8");
      checks.moleculeStandaloneHtmlHasEmbeddedSvg = moleculeStandaloneHtml.includes('id="moleculeStructurePlot"');
      checks.moleculeStandaloneInteractiveHtml =
        moleculeStandaloneHtml.includes('data-standalone-molecule-viewer="true"') &&
        moleculeStandaloneHtml.includes('id="stage"') &&
        moleculeStandaloneHtml.includes('id="viewerBackground"') &&
        moleculeStandaloneHtml.includes('id="viewerLabels"') &&
        moleculeStandaloneHtml.includes('id="viewerDragMode"') &&
        moleculeStandaloneHtml.includes('id="standaloneBondClasses"') &&
        moleculeStandaloneHtml.includes('data-bond-class="weak"') &&
        moleculeStandaloneHtml.includes('data-bond-class="metallic"') &&
        moleculeStandaloneHtml.includes('data-bond-class="aromatic"') &&
        moleculeStandaloneHtml.includes('id="reset3d"') &&
        moleculeStandaloneHtml.includes('id="exportSvg"') &&
        moleculeStandaloneHtml.includes('id="exportPng"') &&
        moleculeStandaloneHtml.includes("standalone_scene") &&
        moleculeStandaloneHtml.includes("standaloneSceneSvg") &&
        moleculeStandaloneHtml.includes("renderStandaloneScene") &&
        moleculeStandaloneHtml.includes("sceneState.rotation") &&
        moleculeStandaloneHtml.includes("applyLabelMode") &&
        moleculeStandaloneHtml.includes("standaloneBondClassVisible") &&
        moleculeStandaloneHtml.includes("bond_class_visibility") &&
        moleculeStandaloneHtml.includes("bond_class_counts") &&
        moleculeStandaloneHtml.includes("bond_drawing_mode") &&
        moleculeStandaloneHtml.includes("radius_model") &&
        moleculeStandaloneHtml.includes("effective_radius_model") &&
        moleculeStandaloneHtml.includes("display_radius_px") &&
        moleculeStandaloneHtml.includes("covalent_radius_A") &&
        moleculeStandaloneHtml.includes("vdw_radius_A") &&
        moleculeStandaloneHtml.includes("buildStandaloneLabelLayout") &&
        moleculeStandaloneHtml.includes("placeStandaloneBondLabel") &&
        moleculeStandaloneHtml.includes("molecule-bond-label-leader") &&
        moleculeStandaloneHtml.includes("molecule-bond-halo") &&
        moleculeStandaloneHtml.includes("molecule-bond-highlight") &&
        moleculeStandaloneHtml.includes("molecule-bond-depth-shadow") &&
        moleculeStandaloneHtml.includes("molecule-atom-occlusion") &&
        moleculeStandaloneHtml.includes("fill-opacity") &&
        moleculeStandaloneHtml.includes("molecule-atom-depth-shadow") &&
        moleculeStandaloneHtml.includes("molecule-atom-highlight") &&
        moleculeStandaloneHtml.includes("orientation_matrix") &&
        moleculeStandaloneHtml.includes("standalone-orientation-state") &&
        moleculeStandaloneHtml.includes("element_color_palette") &&
        moleculeStandaloneHtml.includes("standalone-element-legend") &&
        moleculeStandaloneHtml.includes("standaloneDipoleGradient") &&
        moleculeStandaloneHtml.includes("molecule-dipole-shaft") &&
        moleculeStandaloneHtml.includes("molecule-dipole-tail-cross") &&
        moleculeStandaloneHtml.includes("molecule-dipole-head") &&
        moleculeStandaloneHtml.includes("chemistry-positive-tail-to-negative-head") &&
        (moleculeStandaloneHtml.includes('"visual_scale": 1.4') || moleculeStandaloneHtml.includes("&quot;visual_scale&quot;: 1.4")) &&
        (moleculeStandaloneHtml.includes('"depth_cue_mode": "balanced"') || moleculeStandaloneHtml.includes("&quot;depth_cue_mode&quot;: &quot;balanced&quot;")) &&
        moleculeStandaloneHtml.includes("molecule-orientation-shaft") &&
        moleculeStandaloneHtml.includes("molecule-orientation-head") &&
        moleculeStandaloneHtml.includes("molecule-orientation-origin") &&
        moleculeStandaloneHtml.includes("standalonePropertyGradient") &&
        moleculeStandaloneHtml.includes("standalone-property-legend") &&
        moleculeStandaloneHtml.includes("placeStandaloneVectorLabel") &&
        moleculeStandaloneHtml.includes("standalone-dipole-overlay") &&
        moleculeStandaloneHtml.includes('stage.addEventListener("wheel"') &&
        moleculeStandaloneHtml.includes('stage.addEventListener("pointerdown"') &&
        moleculeStandaloneHtml.includes("orca-molecule-standalone-4x-");
    }
    checks.moleculeBondOrderLabelsInitial = await page.locator(".molecule-bond-order-label").count();
    checks.moleculeBondLabelLeadersInitial = await page.locator(".molecule-bond-label-leader").count();
    checks.moleculeInteractions = await page.locator(".molecule-interaction").count();
    checks.moleculeAtomFills = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      Array.from(new Set(circles.map((circle) => circle.getAttribute("fill"))))
    );
    await openMoleculeMenu("Appearance");
    const elementColorSelect = moleculeDock.getByLabel("Element color scheme", { exact: true });
    checks.moleculeElementColorOptions = await elementColorSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculeElementColorValue = await elementColorSelect.inputValue();
    await openMoleculeMenu("Inspect");
    checks.moleculeElementLegend = await page.locator(".molecule-element-legend").count();
    checks.moleculeElementLegendText = checks.moleculeElementLegend
      ? await page.locator(".molecule-element-legend").innerText()
      : "";
    await openMoleculeMenu("Appearance");
    const elementColorSelectForPalette = moleculeDock.getByLabel("Element color scheme", { exact: true });
    if (checks.moleculeElementColorOptions.includes("pubchem")) {
      await elementColorSelectForPalette.selectOption("pubchem");
      checks.moleculePubChemAtomFills = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
        Array.from(new Set(circles.map((circle) => circle.getAttribute("fill"))))
      );
      await elementColorSelectForPalette.selectOption(checks.moleculeElementColorValue || "cpk");
    }
    const quickRepresentationSelect = moleculeDock.getByLabel("Quick molecule representation", { exact: true });
    checks.moleculeQuickRepresentationControls = await quickRepresentationSelect.count();
    checks.moleculeQuickRepresentationValue = checks.moleculeQuickRepresentationControls
      ? await quickRepresentationSelect.inputValue()
      : "";
    const quickRadiusSelect = moleculeDock.getByLabel("Quick atomic radius model", { exact: true });
    checks.moleculeQuickRadiusControls = await quickRadiusSelect.count();
    checks.moleculeQuickRadiusValue = checks.moleculeQuickRadiusControls
      ? await quickRadiusSelect.inputValue()
      : "";
    checks.moleculeRepresentationOptions = await quickRepresentationSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculeRepresentationInitial = await quickRepresentationSelect.inputValue();
    checks.moleculeRadiusOptions = await quickRadiusSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculeRadiusInitial = await quickRadiusSelect.inputValue();
    checks.moleculeRadiusDataInitial = await page.locator(".molecule-svg").getAttribute("data-radius-model");
    checks.moleculeEffectiveRadiusDataInitial = await page.locator(".molecule-svg").getAttribute("data-effective-radius-model");
    checks.moleculeBallStickRadii = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      circles.slice(0, 6).map((circle) => Number(circle.getAttribute("r")))
    );
    await quickRadiusSelect.selectOption("vdw");
    checks.moleculeRadiusAfterVdw = await quickRadiusSelect.inputValue();
    checks.moleculeRadiusDataAfterVdw = await page.locator(".molecule-svg").getAttribute("data-radius-model");
    checks.moleculeEffectiveRadiusDataAfterVdw = await page.locator(".molecule-svg").getAttribute("data-effective-radius-model");
    checks.moleculeVdwRadii = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      circles.slice(0, 6).map((circle) => Number(circle.getAttribute("r")))
    );
    await quickRadiusSelect.selectOption("covalent");
    checks.moleculeRadiusAfterQuickCovalent = await quickRadiusSelect.inputValue();
    checks.moleculeCovalentRadii = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      circles.slice(0, 6).map((circle) => Number(circle.getAttribute("r")))
    );
    await quickRadiusSelect.selectOption("auto");
    checks.moleculeRadiusAfterQuickAuto = await quickRadiusSelect.inputValue();
    await quickRepresentationSelect.selectOption("licorice");
    checks.moleculeLicoriceRadii = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      circles.slice(0, 6).map((circle) => Number(circle.getAttribute("r")))
    );
    await quickRepresentationSelect.selectOption("spacefill");
    checks.moleculeSpacefillRadii = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      circles.slice(0, 6).map((circle) => Number(circle.getAttribute("r")))
    );
    checks.moleculeSpacefillBondOpacity = await page.locator(".molecule-svg").evaluate((svg) => {
      const bond = svg.querySelector(".molecule-bond");
      return bond ? getComputedStyle(bond).opacity : "";
    });
    await quickRepresentationSelect.selectOption("ball-stick");
    await openMoleculeMenu("Properties");
    const propertySelect = moleculeDock.getByLabel("Atom property", { exact: true });
    const propertyPaletteSelect = moleculeDock.getByLabel("Property color palette", { exact: true });
    checks.moleculePropertyOptions = await propertySelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.textContent?.trim() || "")
    );
    checks.moleculePropertyPaletteOptions = await propertyPaletteSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculePropertyPaletteOptionLabels = await propertyPaletteSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.textContent?.trim() || "")
    );
    checks.moleculePropertyPaletteInitial = await propertyPaletteSelect.inputValue();
    checks.moleculePropertyPaletteDisabledInitial = await propertyPaletteSelect.isDisabled();
    if (checks.moleculePropertyOptions.length > 1) {
      await propertySelect.selectOption({ index: 1 });
      checks.moleculePropertyPaletteDisabledAfterProperty = await propertyPaletteSelect.isDisabled();
      if (checks.moleculePropertyPaletteOptions.includes("rgb-classic")) {
        await propertyPaletteSelect.selectOption("rgb-classic");
        checks.moleculeRgbPaletteValue = await propertyPaletteSelect.inputValue();
        checks.moleculeRgbPaletteGradient = await page.locator(".molecule-inline-property-gradient").evaluate((node) =>
          getComputedStyle(node).backgroundImage
        );
      }
      if (checks.moleculePropertyPaletteOptions.includes("blue-orange")) {
        await propertyPaletteSelect.selectOption("blue-orange");
      }
    }
    checks.moleculePropertyValue = await propertySelect.inputValue();
    checks.moleculePropertyPaletteValue = await propertyPaletteSelect.inputValue();
    checks.moleculeInlinePropertyScale = await page.locator(".molecule-inline-property-scale").count();
    checks.moleculeInlinePropertyScaleText = checks.moleculeInlinePropertyScale
      ? await page.locator(".molecule-inline-property-scale").innerText()
      : "";
    const moleculeScaleToggle = moleculeDock.getByLabel("Molecule property color scale", { exact: true });
    checks.moleculeScaleToggle = await moleculeScaleToggle.count();
    checks.moleculeScaleToggleEnabled = checks.moleculeScaleToggle ? await moleculeScaleToggle.isEnabled() : false;
    if (checks.moleculeScaleToggleEnabled) {
      await moleculeScaleToggle.uncheck();
      checks.moleculePropertyScaleAfterToggleOff = await page.locator(".molecule-svg").getAttribute("data-property-scale");
      await moleculeScaleToggle.check();
      checks.moleculePropertyScaleAfterToggleOn = await page.locator(".molecule-svg").getAttribute("data-property-scale");
    }
    checks.moleculePropertyLegend = await page.locator(".molecule-property-legend").count();
    checks.moleculePropertyLabels = await page.locator(".molecule-property-value-label").count();
    checks.moleculePropertyLabelLeaders = await page.locator(".molecule-property-label-leader").count();
    checks.moleculeAtomLabelLeaders = await page.locator(".molecule-label-leader").count();
    checks.moleculeAtomLabels = await page.locator(".molecule-label").count();
    checks.moleculeLabelLayout = await page.evaluate(() => {
      const labels = Array.from(document.querySelectorAll(".molecule-property-value-label, .molecule-label, .molecule-bond-order-label"));
      const dock = document.querySelector(".molecule-command-dock")?.getBoundingClientRect();
      const triad = document.querySelector(".molecule-orientation-triad")?.getBoundingClientRect();
      const atoms = Array.from(document.querySelectorAll(".molecule-atom-core")).map((circle) => circle.getBoundingClientRect());
      const area = (a, b) => {
        const overlapX = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
        const overlapY = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
        return overlapX * overlapY;
      };
      let dockOverlaps = 0;
      let triadOverlaps = 0;
      let atomOverlaps = 0;
      let maxAtomOverlapArea = 0;
      for (const label of labels) {
        const rect = label.getBoundingClientRect();
        if (dock && area(rect, dock) > 1) dockOverlaps += 1;
        if (triad && area(rect, triad) > 1) triadOverlaps += 1;
        for (const atom of atoms) {
          const overlapArea = area(rect, atom);
          if (overlapArea > 6) {
            atomOverlaps += 1;
            maxAtomOverlapArea = Math.max(maxAtomOverlapArea, overlapArea);
          }
        }
      }
      return { labelCount: labels.length, dockOverlaps, triadOverlaps, atomOverlaps, maxAtomOverlapArea };
    });
    await openMoleculeMenu("Inspect");
    checks.moleculePropertyReadout = checks.moleculePropertyLegend
      ? await page.locator(".molecule-property-legend").innerText()
      : "";
    checks.moleculePropertyPaletteScaleBackground = checks.moleculePropertyLegend
      ? await page.locator(".molecule-property-scale i").evaluate((node) => getComputedStyle(node).backgroundImage)
      : "";
    if (checks.moleculePropertyOptions.length > 1) {
      await openMoleculeMenu("Export");
      const propertyStandaloneDownloadCount = await page.evaluate(() => window.__workbenchSmokeDownloads?.length || 0);
      const moleculePropertyStandaloneDownload = page.waitForEvent("download");
      await moleculeDock.getByRole("button", { name: "Export standalone HTML", exact: true }).click();
      const moleculePropertyStandaloneDownloadResult = await moleculePropertyStandaloneDownload;
      checks.moleculePropertyStandaloneDownloadName = moleculePropertyStandaloneDownloadResult.suggestedFilename();
      await page.waitForFunction((downloadCount) => {
        const downloads = window.__workbenchSmokeDownloads || [];
        if (downloads.length <= downloadCount) return false;
        const download = downloads[downloads.length - 1];
        return download?.filename === "orca-molecule-viewer.html" && Boolean(window.__workbenchSmokeBlobTextByUrl?.[download.href]);
      }, propertyStandaloneDownloadCount, { timeout: 5000 }).catch(() => {});
      const moleculePropertyStandaloneHtml = await page.evaluate((downloadCount) => {
        const downloads = window.__workbenchSmokeDownloads || [];
        const download = downloads.slice(downloadCount).reverse().find((entry) => entry.filename === "orca-molecule-viewer.html");
        return download ? window.__workbenchSmokeBlobTextByUrl?.[download.href] || "" : "";
      }, propertyStandaloneDownloadCount);
      if (moleculePropertyStandaloneHtml) {
        await fs.writeFile(path.join(screenshotDir, "workbench-standalone-molecule-viewer-property.html"), moleculePropertyStandaloneHtml, "utf8");
        checks.moleculePropertyStandaloneHtmlHasGradientLegend =
          moleculePropertyStandaloneHtml.includes("standalonePropertyGradient") &&
          moleculePropertyStandaloneHtml.includes("standalone-property-legend") &&
          moleculePropertyStandaloneHtml.includes("property_overlay");
        checks.moleculePropertyStandaloneHtmlHasPalette =
          moleculePropertyStandaloneHtml.includes("blue-orange") &&
          moleculePropertyStandaloneHtml.includes("#ea580c");
      }
    }
    await openMoleculeMenu("Bonds");
    const bondDrawingModeSelect = moleculeDock.getByLabel("Bond drawing mode", { exact: true });
    checks.moleculeBondDrawingOptions = await bondDrawingModeSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.moleculeBondDrawingInitial = await bondDrawingModeSelect.inputValue();
    checks.moleculeBondDrawingDataInitial = await page.locator(".molecule-svg").getAttribute("data-bond-drawing-mode");
    checks.moleculeBondSegmentsInitial = await page.locator(".molecule-bond").count();
    checks.moleculeAromaticOffsetsInitial = await page.locator(".molecule-bond.aromatic-offset").count();
    await bondDrawingModeSelect.selectOption("clean");
    checks.moleculeBondDrawingAfterClean = await bondDrawingModeSelect.inputValue();
    checks.moleculeBondDrawingDataAfterClean = await page.locator(".molecule-svg").getAttribute("data-bond-drawing-mode");
    checks.moleculeBondSegmentsClean = await page.locator(".molecule-bond").count();
    checks.moleculeAromaticOffsetsClean = await page.locator(".molecule-bond.aromatic-offset").count();
    await bondDrawingModeSelect.selectOption("multiplicity");
    checks.moleculeBondDrawingAfterSelect = await bondDrawingModeSelect.inputValue();
    checks.moleculeBondDrawingDataAfterSelect = await page.locator(".molecule-svg").getAttribute("data-bond-drawing-mode");
    checks.moleculeBondSegmentsMultiplicity = await page.locator(".molecule-bond").count();
    checks.moleculeAromaticOffsetsMultiplicity = await page.locator(".molecule-bond.aromatic-offset").count();
    checks.moleculeBondDrawingAfterReset = await bondDrawingModeSelect.inputValue();
    const bondOrderSourceSelect = moleculeDock.getByLabel("Bond order source", { exact: true });
    checks.moleculeBondOrderSourceOptions = await bondOrderSourceSelect.locator("option").evaluateAll((options) =>
      options.map((option) => ({
        value: option.value,
        text: option.textContent?.trim() || ""
      }))
    );
    checks.moleculeBondOrderSourceValue = await bondOrderSourceSelect.inputValue();
    const bondOrderCutoffInput = moleculeDock.getByLabel("Bond order cutoff", { exact: true });
    checks.moleculeBondOrderCutoffValue = await bondOrderCutoffInput.inputValue();
    checks.moleculeBondOrderCutoffEnabled = await bondOrderCutoffInput.isEnabled();
    await openMoleculeMenu("View");
    const moleculeZoom = moleculeDock.getByLabel("Molecule zoom", { exact: true });
    checks.moleculeZoomValue = await moleculeZoom.inputValue();
    await moleculeZoom.focus();
    for (let index = 0; index < 5; index += 1) {
      await page.keyboard.press("ArrowRight");
    }
    await page.waitForFunction(() => Math.abs(Number(document.querySelector(".molecule-svg")?.getAttribute("data-scene-zoom")) - 1.25) < 0.001);
    checks.moleculeZoomAfterInput = await moleculeZoom.inputValue();
    checks.moleculeZoomDataAfterInput = await page.locator(".molecule-svg").getAttribute("data-scene-zoom");
    const moleculeFocus = moleculeDock.getByRole("button", { name: "Focus viewer", exact: true });
    checks.moleculeFocusButton = await moleculeFocus.count();
    if (checks.moleculeFocusButton) {
      await moleculeFocus.click();
      checks.moleculeFocusMode = await page.locator(".molecule-primary-layout.focus-mode").count();
      checks.moleculeFocusedViewBox = await page.locator(".molecule-svg").getAttribute("viewBox");
      await openMoleculeMenu("View");
      await moleculeDock.getByRole("button", { name: "Dock viewer", exact: true }).click();
      await page.keyboard.press("Escape");
      await moleculeDock.getByRole("button", { name: "Fit molecule view", exact: true }).click();
    }
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-geometry-primary.png"), fullPage: false });
    checks.moleculeRemovedProtocolPanels = await page.locator(
      ".molecule-gate-panel, .molecule-diagnostics-grid, .molecule-representation-panel, .molecule-view-protocol-panel, .molecule-scene-quality-panel, .molecule-render-budget-panel, .molecule-capability-panel, .molecule-handoff-panel, .molecule-surface-readiness-panel"
    ).count();
    const inspectorAtoms = page.locator(".molecule-atom-core");
    const inspectorAtomCount = await inspectorAtoms.count();
    if (inspectorAtomCount > 0) {
      await inspectorAtoms.nth(inspectorAtomCount - 1).click();
    }
    await openMoleculeMenu("Inspect");
    checks.moleculeAtomInspectorPanels = await page.locator(".molecule-atom-inspector-panel").count();
    checks.moleculeAtomInspectorCards = await page.locator(".molecule-atom-inspector-card").count();
    checks.moleculeAtomInspectorText = await page.locator(".molecule-atom-inspector-panel").innerText();
    checks.moleculeAtomNeighborRows = await page.locator(".molecule-atom-neighbor-row").count();
    checks.moleculeInspectedAtoms = await page.locator(".molecule-atom.inspected").count();
    checks.moleculeLocalEnvPanels = await page.locator(".molecule-local-env-panel").count();
    checks.moleculeLocalEnvCards = await page.locator(".molecule-local-env-card").count();
    checks.moleculeLocalEnvRows = await page.locator(".molecule-local-env-row").count();
    checks.moleculeLocalEnvRings = await page.locator(".molecule-local-env-ring").count();
    checks.moleculeLocalEnvText = await page.locator(".molecule-local-env-panel").innerText();
    await openMoleculeMenu("Measure");
    const initialMeasureToggle = moleculeDock.getByLabel("Enable measure", { exact: true });
    const initialMeasureSelect = moleculeDock.getByLabel("Measure", { exact: true });
    const initialClearPicksButton = moleculeDock.getByRole("button", { name: "Clear picks", exact: true });
    const initialClearMeasurementsButton = moleculeDock.getByRole("button", { name: "Clear measurements", exact: true });
    checks.moleculeMeasureInitiallyChecked = await initialMeasureToggle.isChecked();
    checks.moleculeMeasureSelectInitiallyEnabled = await initialMeasureSelect.isEnabled();
    checks.moleculeClearPicksInitiallyEnabled = await initialClearPicksButton.isEnabled();
    checks.moleculeClearMeasurementsInitiallyEnabled = await initialClearMeasurementsButton.isEnabled();
    checks.moleculeAtomFillsWithProperty = await page.locator(".molecule-atom-core").evaluateAll((circles) =>
      Array.from(new Set(circles.map((circle) => circle.getAttribute("fill"))))
    );
    await page.locator(".domain-button").filter({ hasText: "Overview" }).click();
    await page.locator(".domain-button").filter({ hasText: "Geometry" }).click();
    await page.locator(".molecule-svg").waitFor({ state: "visible", timeout: 10000 });
    await openMoleculeMenu("View");
    const projectionSelect = moleculeDock.getByLabel("Projection", { exact: true });
    checks.moleculeProjectionOptions = await projectionSelect.locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    await projectionSelect.selectOption("iso");
    await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
      menus.forEach((menu) => {
        menu.open = false;
      });
    });
    await moleculeDock.locator(".molecule-quick-actions button").filter({ hasText: /^Rotate$/ }).click();
    await page.waitForFunction(() => document.querySelector(".molecule-svg")?.dataset.rotationMode === "free", null, { timeout: 5000 });
    checks.moleculeRotateButtonActivatesFree = await projectionSelect.inputValue();
    checks.moleculeProjectionValue = await projectionSelect.inputValue();
    const moleculeBox = await page.locator(".molecule-svg").boundingBox();
    if (moleculeBox) {
      const zoomBeforeWheel = Number(await page.locator(".molecule-svg").getAttribute("data-scene-zoom"));
      checks.moleculeCameraBeforeZoom = await page.evaluate(() => {
        const atom = document.querySelector(".molecule-atom-core")?.getBoundingClientRect();
        const bond = document.querySelector(".molecule-bond")?.getBoundingClientRect();
        return {
          transform: document.querySelector(".molecule-scene-camera")?.getAttribute("transform") || "",
          atomDiameter: atom ? (atom.width + atom.height) / 2 : null,
          bondSpan: bond ? Math.hypot(bond.width, bond.height) : null
        };
      });
      await page.mouse.move(moleculeBox.x + moleculeBox.width / 2, moleculeBox.y + moleculeBox.height / 2);
      await page.mouse.wheel(0, -420);
      await page.waitForFunction((initialZoom) => {
        const zoom = Number(document.querySelector(".molecule-svg")?.getAttribute("data-scene-zoom") || 0);
        return zoom > initialZoom;
      }, zoomBeforeWheel, { timeout: 1200 });
      checks.moleculeWheelZoom = await page.locator(".molecule-svg").getAttribute("data-scene-zoom");
      checks.moleculeCameraAfterZoom = await page.evaluate(() => {
        const atom = document.querySelector(".molecule-atom-core")?.getBoundingClientRect();
        const bond = document.querySelector(".molecule-bond")?.getBoundingClientRect();
        return {
          transform: document.querySelector(".molecule-scene-camera")?.getAttribute("transform") || "",
          atomDiameter: atom ? (atom.width + atom.height) / 2 : null,
          bondSpan: bond ? Math.hypot(bond.width, bond.height) : null
        };
      });
      checks.moleculeCameraZoomScaleCoherent = (() => {
        const beforeAtom = checks.moleculeCameraBeforeZoom?.atomDiameter;
        const afterAtom = checks.moleculeCameraAfterZoom?.atomDiameter;
        const beforeBond = checks.moleculeCameraBeforeZoom?.bondSpan;
        const afterBond = checks.moleculeCameraAfterZoom?.bondSpan;
        if (!beforeAtom || !afterAtom || !beforeBond || !afterBond) return false;
        const atomRatio = afterAtom / beforeAtom;
        const bondRatio = afterBond / beforeBond;
        return Math.abs(atomRatio - bondRatio) <= 0.08 && atomRatio > 1 && bondRatio > 1;
      })();
      checks.moleculeWheelZoomDataAfter = await page.locator(".molecule-svg").getAttribute("data-scene-zoom");
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      await moleculeDock.locator(".molecule-quick-actions button").filter({ hasText: /^Pan$/ }).click();
      await page.waitForFunction(() => document.querySelector(".molecule-svg")?.getAttribute("data-drag-mode") === "pan", null, { timeout: 5000 });
      checks.moleculePanMode = await page.locator(".molecule-svg").getAttribute("data-drag-mode");
      checks.moleculePanBeforeDrag = await page.locator(".molecule-svg").getAttribute("data-scene-pan");
      const panPoint = await page.locator(".molecule-svg").evaluate((svg) => {
        const rect = svg.getBoundingClientRect();
        const candidates = [[0.82, 0.78], [0.18, 0.78], [0.82, 0.22], [0.18, 0.22], [0.5, 0.88]];
        for (const [fx, fy] of candidates) {
          const x = rect.left + rect.width * fx;
          const y = rect.top + rect.height * fy;
          const hit = document.elementFromPoint(x, y);
          if (hit === svg || hit?.classList?.contains("molecule-bg")) {
            return { x, y };
          }
        }
        return { x: rect.left + rect.width * 0.82, y: rect.top + rect.height * 0.78 };
      });
      await page.mouse.move(panPoint.x, panPoint.y);
      await page.mouse.down();
      await page.mouse.move(panPoint.x + 96, panPoint.y + 44, { steps: 6 });
      await page.mouse.up();
      await page.waitForFunction((initialPan) => {
        const pan = document.querySelector(".molecule-svg")?.getAttribute("data-scene-pan") || "";
        return pan && pan !== initialPan && pan !== "0.0,0.0";
      }, checks.moleculePanBeforeDrag, { timeout: 1200 });
      checks.moleculePanAfterDrag = await page.locator(".molecule-svg").getAttribute("data-scene-pan");
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      await moleculeDock.locator(".molecule-quick-actions button").filter({ hasText: /^Rotate$/ }).click();
      await page.waitForFunction(() => document.querySelector(".molecule-svg")?.getAttribute("data-drag-mode") === "rotate", null, { timeout: 5000 });
      checks.moleculeRightButtonPanEnabled = await page.locator(".molecule-svg").getAttribute("data-right-button-pan");
      checks.moleculeRightButtonPanStart = await page.locator(".molecule-svg").getAttribute("data-right-button-pan-start");
      checks.moleculeRightPanBeforeDrag = await page.locator(".molecule-svg").getAttribute("data-scene-pan");
      checks.moleculeRotationYBeforeRightPan = Number(await page.locator(".molecule-svg").getAttribute("data-rotation-y"));
      const rightPanPoint = await page.locator(".molecule-atom-core").first().evaluate((atom) => {
        const rect = atom.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
      });
      await page.mouse.move(rightPanPoint.x, rightPanPoint.y);
      await page.mouse.down({ button: "right" });
      await page.mouse.move(rightPanPoint.x - 24, rightPanPoint.y - 12, { steps: 1 });
      await page.waitForFunction((initialPan) => {
        const pan = document.querySelector(".molecule-svg")?.getAttribute("data-scene-pan") || "";
        return pan && pan !== initialPan;
      }, checks.moleculeRightPanBeforeDrag, { timeout: 1200 });
      checks.moleculeRightPanAfterFirstMove = await page.locator(".molecule-svg").getAttribute("data-scene-pan");
      await page.mouse.move(rightPanPoint.x - 72, rightPanPoint.y - 34, { steps: 5 });
      await page.mouse.up({ button: "right" });
      checks.moleculeRightPanAfterDrag = await page.locator(".molecule-svg").getAttribute("data-scene-pan");
      checks.moleculeRotationYAfterRightPan = Number(await page.locator(".molecule-svg").getAttribute("data-rotation-y"));
      checks.moleculeRotationYBeforeDrag = Number(await page.locator(".molecule-svg").getAttribute("data-rotation-y"));
      const rotatePoint = await page.locator(".molecule-svg").evaluate((svg) => {
        const rect = svg.getBoundingClientRect();
        const candidates = [[0.82, 0.78], [0.18, 0.78], [0.82, 0.22], [0.18, 0.22], [0.5, 0.88]];
        for (const [fx, fy] of candidates) {
          const x = rect.left + rect.width * fx;
          const y = rect.top + rect.height * fy;
          const hit = document.elementFromPoint(x, y);
          if (hit === svg || hit?.classList?.contains("molecule-bg")) {
            return { x, y };
          }
        }
        return { x: rect.left + rect.width * 0.82, y: rect.top + rect.height * 0.78 };
      });
      await page.mouse.move(rotatePoint.x, rotatePoint.y);
      await page.mouse.down();
      await page.mouse.move(rotatePoint.x + 80, rotatePoint.y - 36, { steps: 6 });
      await page.mouse.up();
      await page.waitForFunction(() => document.querySelector(".molecule-svg")?.getAttribute("data-rotation-mode") === "free", null, { timeout: 1200 });
      checks.moleculeRotationYAfterRightDrag = Number(await page.locator(".molecule-svg").getAttribute("data-rotation-y"));
    }
    checks.moleculeRotationModeAfterDrag = await page.locator(".molecule-svg").getAttribute("data-rotation-mode");
    checks.moleculeAtomsAfterFreeRotation = await page.locator(".molecule-atom").count();
    if (checks.moleculeAromaticRingCount > 0 && checks.moleculeRingsToggleEnabled) {
      await openMoleculeMenu("Bonds");
      const ringsShownAfterRotation = await page.locator(".molecule-svg").getAttribute("data-show-aromatic-rings");
      if (ringsShownAfterRotation !== "true") {
        await moleculeDock.getByRole("checkbox", { name: "Rings", exact: true }).check();
      }
      checks.moleculeAromaticRingTransformAfterFreeRotation = await page.locator(".molecule-aromatic-ring-circle").first().getAttribute("transform");
      checks.moleculeAromaticRingAngleAfterFreeRotation = await page.locator(".molecule-aromatic-ring-circle").first().getAttribute("data-ring-angle");
      await moleculeDock.getByRole("checkbox", { name: "Rings", exact: true }).uncheck();
    }
    checks.moleculeViewPresetButtons = await page.locator(".molecule-view-preset-group button").count();
    if (checks.moleculeViewPresetButtons) {
      await openMoleculeMenu("View");
      await moleculeDock.getByRole("button", { name: "View +Z", exact: true }).click();
      checks.moleculeAtomsAfterViewPreset = await page.locator(".molecule-atom").count();
      await openMoleculeMenu("View");
      await moleculeDock.getByRole("button", { name: "Roll view right", exact: true }).click();
      checks.moleculeAtomsAfterRoll = await page.locator(".molecule-atom").count();
    }
    await page.locator(".domain-button").filter({ hasText: "Overview" }).click();
    await page.locator(".domain-button").filter({ hasText: "Geometry" }).click();
    await page.locator(".molecule-svg").waitFor({ state: "visible", timeout: 10000 });
    await openMoleculeMenu("Labels");
    const measurementLabelsButtonBeforeUse = moleculeDock.getByRole("button", { name: "Toggle molecule atom and property labels", exact: true });
    checks.moleculeMeasurementLabelsButtonBeforeUse = await measurementLabelsButtonBeforeUse.count();
    checks.moleculeMeasurementLabelsPressedBeforeUse = checks.moleculeMeasurementLabelsButtonBeforeUse
      ? await measurementLabelsButtonBeforeUse.first().getAttribute("aria-pressed")
      : "";
    if (checks.moleculeMeasurementLabelsButtonBeforeUse && checks.moleculeMeasurementLabelsPressedBeforeUse !== "false") {
      await measurementLabelsButtonBeforeUse.first().click();
    }
    checks.moleculeMeasurementLabelsPressedForUse = checks.moleculeMeasurementLabelsButtonBeforeUse
      ? await measurementLabelsButtonBeforeUse.first().getAttribute("aria-pressed")
      : "";
    await openMoleculeMenu("Labels");
    const measurementLabelAmountSetup = moleculeDock.getByLabel("Molecule label amount", { exact: true });
    await measurementLabelAmountSetup.evaluate((input) => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
      setter?.call(input, "1.6");
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    const measurementLabelSizeSetup = moleculeDock.getByLabel("Molecule label size", { exact: true });
    await measurementLabelSizeSetup.evaluate((input) => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
      setter?.call(input, "1.25");
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await moleculeDock.getByLabel("Molecule label color mode", { exact: true }).selectOption("light");
    await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
      menus.forEach((menu) => {
        menu.open = false;
      });
    });
    await openMoleculeMenu("Measure");
    const measurementSelect = moleculeDock.getByLabel("Measure", { exact: true });
    const measureToggle = moleculeDock.getByLabel("Enable measure", { exact: true });
    const measurementValuesToggle = moleculeDock.locator(".molecule-tool-menu-measure .inline-toggle").filter({ hasText: /^Values$/ }).locator("input");
    const measurementValueColor = moleculeDock.getByLabel("Measurement value color", { exact: true });
    checks.moleculeMeasureEnabledBeforeUse = await measureToggle.isChecked();
    checks.moleculeMeasurementValuesToggle = await measurementValuesToggle.count();
    checks.moleculeMeasurementValueColorControl = await measurementValueColor.count();
    if (checks.moleculeMeasurementValueColorControl) {
      await measurementValueColor.fill("#be123c");
    }
    await measureToggle.check();
    await measurementSelect.selectOption("distance");
    const clearPicksButton = moleculeDock.getByRole("button", { name: "Clear picks", exact: true });
    const clearMeasurementsButton = moleculeDock.getByRole("button", { name: "Clear measurements", exact: true });
    if (await clearMeasurementsButton.isEnabled()) {
      await clearMeasurementsButton.click();
      await openMoleculeMenu("Measure");
      await measureToggle.check();
      await measurementSelect.selectOption("distance");
    }
    await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
      menus.forEach((menu) => {
        menu.open = false;
      });
    });
    const measurementAtoms = page.locator(".molecule-atom-core");
    const measurementAtomCount = await measurementAtoms.count();
    const measurementAtom = (offsetFromFront) => measurementAtoms.nth(measurementAtomCount - 1 - offsetFromFront);
    if (measurementAtomCount >= 4) {
      await measurementAtom(0).click();
      await measurementAtom(1).click();
      await page.waitForFunction(() => document.querySelectorAll(".molecule-measurement-distance").length > 0, null, { timeout: 5000 });
      checks.moleculeDistanceOverlay = await page.locator(".molecule-measurement-distance").count();
      checks.moleculeDistanceLabel = await page.locator(".molecule-measurement-distance .molecule-measurement-label").first().textContent();
      checks.moleculeDistanceMeasurementKeys = await page.locator(".molecule-measurement-distance").evaluateAll((items) =>
        items.map((item) => item.getAttribute("data-measurement-key") || "")
      );
      await measurementAtom(1).click();
      await measurementAtom(0).click();
      await page.waitForTimeout(80);
      checks.moleculeDistanceOverlayAfterDuplicatePick = await page.locator(".molecule-measurement-distance").count();
      checks.moleculeDistanceMeasurementKeysAfterDuplicatePick = await page.locator(".molecule-measurement-distance").evaluateAll((items) =>
        items.map((item) => item.getAttribute("data-measurement-key") || "")
      );
      await openMoleculeMenu("Measure");
      await measurementSelect.selectOption("angle");
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      await measurementAtom(0).click();
      await measurementAtom(1).click();
      await measurementAtom(2).click();
      await page.waitForFunction(() => document.querySelectorAll(".molecule-measurement-angle").length > 0, null, { timeout: 5000 });
      checks.moleculeAngleOverlay = await page.locator(".molecule-measurement-angle").count();
      checks.moleculeDistanceOverlayAfterAngle = await page.locator(".molecule-measurement-distance").count();
      checks.moleculeAngleLabel = await page.locator(".molecule-measurement-angle .molecule-measurement-label").first().textContent();
      checks.moleculeAngleLabelStyle = await page.locator(".molecule-measurement-angle .molecule-measurement-label").first().evaluate((label) => {
        const style = window.getComputedStyle(label);
        return {
          fill: style.fill,
          fontSize: style.fontSize,
          stroke: style.stroke
        };
      });
      checks.moleculeAngleLabelAtomOverlapPx2 = await page.evaluate(() => {
        const label = document.querySelector(".molecule-measurement-angle .molecule-measurement-label");
        const labelRect = label?.getBoundingClientRect();
        if (!labelRect) return null;
        const overlapArea = (first, second) => {
          const overlapX = Math.max(0, Math.min(first.right, second.right) - Math.max(first.left, second.left));
          const overlapY = Math.max(0, Math.min(first.bottom, second.bottom) - Math.max(first.top, second.top));
          return overlapX * overlapY;
        };
        return Math.max(
          0,
          ...Array.from(document.querySelectorAll(".molecule-atom-core")).map((atom) =>
            overlapArea(labelRect, atom.getBoundingClientRect())
          )
        );
      });
      await openMoleculeMenu("Labels");
      const measurementLabelAmount = moleculeDock.getByLabel("Molecule label amount", { exact: true });
      await measurementLabelAmount.evaluate((input) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(input, "0.2");
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      checks.moleculeMeasurementLabelsAfterLowDensity = await page.locator(".molecule-measurement-label").count();
      await openMoleculeMenu("Labels");
      await measurementLabelAmount.evaluate((input) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(input, "1.6");
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      checks.moleculeMeasurementLabelsAfterRestoredDensity = await page.locator(".molecule-measurement-label").count();
      await openMoleculeMenu("Labels");
      const measurementLabelsButton = moleculeDock.getByRole("button", { name: "Toggle molecule atom and property labels", exact: true });
      checks.moleculeMeasurementLabelsAfterLabelsOff = await page.locator(".molecule-measurement-label").count();
      checks.moleculeMeasurementOverlaysAfterLabelsOff = await page.locator(".molecule-measurement").count();
      await measurementLabelsButton.first().click();
      checks.moleculeMeasurementLabelsAfterLabelsOn = await page.locator(".molecule-measurement-label").count();
      await measurementLabelsButton.first().click();
      await openMoleculeMenu("Measure");
      const measurementValuesToggleAfterLabels = moleculeDock.locator(".molecule-tool-menu-measure .inline-toggle").filter({ hasText: /^Values$/ }).locator("input");
      checks.moleculeMeasurementValuesToggleCheckedBeforeOff = await measurementValuesToggleAfterLabels.isChecked();
      await measurementValuesToggleAfterLabels.uncheck();
      checks.moleculeMeasurementLabelsAfterValuesOff = await page.locator(".molecule-measurement-label").count();
      checks.moleculeMeasurementOverlaysAfterValuesOff = await page.locator(".molecule-measurement").count();
      await measurementValuesToggleAfterLabels.check();
      checks.moleculeMeasurementLabelsAfterValuesOn = await page.locator(".molecule-measurement-label").count();
      await openMoleculeMenu("Measure");
      await measurementSelect.selectOption("dihedral");
      await page.locator(".molecule-tool-menu").evaluateAll((menus) => {
        menus.forEach((menu) => {
          menu.open = false;
        });
      });
      await measurementAtom(0).click();
      await measurementAtom(1).click();
      await measurementAtom(2).click();
      await measurementAtom(3).click();
      await page.waitForFunction(() => document.querySelectorAll(".molecule-measurement-dihedral").length > 0, null, { timeout: 5000 });
      checks.moleculeDihedralOverlay = await page.locator(".molecule-measurement-dihedral").count();
      checks.moleculeMeasurementCountBeforeClear = await page.locator(".molecule-measurement").count();
      checks.moleculeDihedralLabel = await page.locator(".molecule-measurement-dihedral .molecule-measurement-label").first().textContent();
      await openMoleculeMenu("Measure");
      checks.moleculeClearPicksEnabledAfterComplete = await clearPicksButton.isEnabled();
      await moleculeDock.getByRole("button", { name: "Clear measurements", exact: true }).click();
      checks.moleculeMeasurementAfterClear = await page.locator(".molecule-measurement").count();
    }
    await openMoleculeMenu("Bonds");
    const moleculeBondOrders = moleculeDock.getByLabel("Bond orders", { exact: true });
    const moleculeBondOrderValues = moleculeDock.getByLabel("BO values", { exact: true });
    const moleculeBondOrderValueColor = moleculeDock.getByLabel("Bond order value color", { exact: true });
    const moleculeBondThickness = moleculeDock.getByLabel("Molecule bond thickness", { exact: true });
    checks.moleculeBondOrderToggle = await moleculeBondOrders.count();
    checks.moleculeBondOrderValueToggle = await moleculeBondOrderValues.count();
    checks.moleculeBondOrderValueColorControl = await moleculeBondOrderValueColor.count();
    checks.moleculeBondThicknessControl = await moleculeBondThickness.count();
    checks.moleculeBondOrderLabelsBeforeValueToggle = await page.locator(".molecule-bond-order-label").count();
    checks.moleculeBondLabelLeadersBeforeValueToggle = await page.locator(".molecule-bond-label-leader").count();
    checks.moleculeBondOrderValueToggleCheckedInitial = checks.moleculeBondOrderValueToggle
      ? await moleculeBondOrderValues.isChecked()
      : null;
    checks.moleculeBondOrderValueToggleEnabled = checks.moleculeBondOrderValueToggle
      ? await moleculeBondOrderValues.isEnabled()
      : false;
    checks.moleculeBondThicknessInitial = checks.moleculeBondThicknessControl ? await moleculeBondThickness.inputValue() : "";
    checks.moleculeBondOrderValueColorEnabledInitial = checks.moleculeBondOrderValueColorControl
      ? await moleculeBondOrderValueColor.isEnabled()
      : false;
    if (checks.moleculeBondOrderValueToggleEnabled) {
      await moleculeBondOrderValues.check();
    }
    checks.moleculeBondOrderValueColorEnabled = checks.moleculeBondOrderValueColorControl
      ? await moleculeBondOrderValueColor.isEnabled()
      : false;
    if (checks.moleculeBondOrderValueColorEnabled) {
      await moleculeBondOrderValueColor.fill("#0f766e");
    }
    if (checks.moleculeBondThicknessControl) {
      checks.moleculeBondWidthBeforeThickness = await page.locator(".molecule-bond").first().getAttribute("stroke-width");
      await moleculeBondThickness.fill("1.8");
      checks.moleculeBondWidthAfterThickness = await page.locator(".molecule-bond").first().getAttribute("stroke-width");
      await moleculeBondThickness.fill(checks.moleculeBondThicknessInitial || "1");
      checks.moleculeBondThicknessChanged = Number(checks.moleculeBondWidthAfterThickness) > Number(checks.moleculeBondWidthBeforeThickness);
    }
    checks.moleculeBondWidthsWithOrders = await page.locator(".molecule-bond").evaluateAll((bonds) =>
      Array.from(new Set(bonds.map((bond) => bond.getAttribute("stroke-width"))))
    );
    checks.moleculeBondOrderLabels = await page.locator(".molecule-bond-order-label").count();
    checks.moleculeBondLabelLeaders = await page.locator(".molecule-bond-label-leader").count();
    checks.moleculeBondOrderLabelTextsSample = await page.locator(".molecule-bond-order-label").evaluateAll((labels) =>
      labels.slice(0, 24).map((label) => label.textContent?.trim() || "")
    );
    checks.moleculeBondOrderLabelText = await page.locator(".molecule-bond-order-label").first().textContent().catch(() => "");
    checks.moleculeBondOrderLabelStyle = await page.locator(".molecule-bond-order-label").first().evaluate((label) => {
      const style = window.getComputedStyle(label);
      return {
        fill: style.fill,
        stroke: style.stroke,
        fontSize: style.fontSize
      };
    }).catch(() => null);
    checks.moleculeBondClassControls = await page.locator(".molecule-bond-class-controls").count();
    checks.moleculeBondClassLabels = await page.locator(".molecule-bond-class-options label").evaluateAll((labels) =>
      labels.map((label) => label.textContent?.trim() || "")
    );
    checks.moleculeHasSchematicBondClass = checks.moleculeBondClassLabels.some((label) => {
      const text = label.toLowerCase();
      const count = Number((text.match(/(\d+)\s*$/) || [])[1] || 0);
      return count > 0 && (text.includes("double") || text.includes("triple") || text.includes("aromatic"));
    });
    checks.moleculeHasAromaticBondClass = checks.moleculeBondClassLabels.some((label) => {
      const text = label.toLowerCase();
      const count = Number((text.match(/(\d+)\s*$/) || [])[1] || 0);
      return count > 0 && text.includes("aromatic");
    });
    checks.moleculeBondClassGlyphs = await page.locator(".molecule-bond").evaluateAll((bonds) =>
      Array.from(new Set(bonds.flatMap((bond) =>
        Array.from(bond.classList).filter((className) => className.startsWith("molecule-bond-order-"))
      )))
    );
    checks.moleculeBondStrokeByClass = await page.locator(".molecule-bond").evaluateAll((bonds) => {
      const byClass = {};
      bonds.forEach((bond) => {
        const className = Array.from(bond.classList).find((item) => item.startsWith("molecule-bond-order-"));
        if (className && !byClass[className]) {
          byClass[className] = getComputedStyle(bond).stroke;
        }
      });
      return byClass;
    });
    checks.moleculeBondOpacityRange = await page.locator(".molecule-bond").evaluateAll((bonds) => {
      const values = bonds.map((bond) => Number(bond.style.opacity || getComputedStyle(bond).opacity || 0)).filter(Number.isFinite);
      return {
        min: values.length ? Math.min(...values) : null,
        max: values.length ? Math.max(...values) : null
      };
    });
    if (checks.moleculeBondOrderToggle) {
      await moleculeBondOrders.uncheck();
      checks.moleculeBondWidthsWithoutOrders = await page.locator(".molecule-bond").evaluateAll((bonds) =>
        Array.from(new Set(bonds.map((bond) => bond.getAttribute("stroke-width"))))
      );
      checks.moleculeBondOrderLabelsAfterBondOrdersOff = await page.locator(".molecule-bond-order-label").count();
      await moleculeBondOrders.check();
    }
    if (checks.moleculeBondOrderValueToggle) {
      await moleculeBondOrderValues.uncheck();
      checks.moleculeBondOrderLabelsAfterValueOff = await page.locator(".molecule-bond-order-label").count();
      await moleculeBondOrderValues.check();
      checks.moleculeBondOrderLabelsAfterValueOn = await page.locator(".molecule-bond-order-label").count();
    }
    const moleculeInteractions = moleculeDock.getByLabel("Intermolecular", { exact: true });
    checks.moleculeInteractionToggle = await moleculeInteractions.count();
    if (checks.moleculeInteractionToggle) {
      checks.moleculeInteractionsBeforeToggle = await page.locator(".molecule-interaction").count();
      await moleculeInteractions.uncheck();
      checks.moleculeInteractionsAfterToggleOff = await page.locator(".molecule-interaction").count();
      await moleculeInteractions.check();
      checks.moleculeInteractionsAfterToggleOn = await page.locator(".molecule-interaction").count();
    }
    await openMoleculeMenu("Properties");
    const moleculeDipole = moleculeDock.getByLabel("Dipole", { exact: true });
    checks.moleculeDipoleToggle = await moleculeDipole.count();
    if (checks.moleculeDipoleToggle) {
      checks.moleculeDipoleToggleEnabled = await moleculeDipole.isEnabled();
      if (checks.moleculeDipoleToggleEnabled) {
        await moleculeDipole.uncheck();
        checks.moleculeDipoleAfterToggleOff = await page.locator(".molecule-dipole-overlay").count();
        await moleculeDipole.check();
        checks.moleculeDipoleAfterToggleOn = await page.locator(".molecule-dipole-overlay").count();
      }
    }
    await openMoleculeMenu("Appearance");
    const hideHydrogens = moleculeDock.getByLabel("Hide H", { exact: true });
    checks.hideHydrogenToggle = await hideHydrogens.count();
    if (checks.hideHydrogenToggle) {
      await hideHydrogens.check();
      checks.moleculeAtomsAfterHideH = await page.locator(".molecule-atom").count();
      await hideHydrogens.uncheck();
    }
    const hideCarbonHydrogens = moleculeDock.getByLabel("Hide C-H", { exact: true });
    checks.hideCarbonHydrogenToggle = await hideCarbonHydrogens.count();
    if (checks.hideCarbonHydrogenToggle) {
      await hideCarbonHydrogens.check();
      checks.moleculeAtomsAfterHideCH = await page.locator(".molecule-atom").count();
      await hideCarbonHydrogens.uncheck();
    }
    checks.publicationRenderPanel = await page.locator(".publication-render-panel").count();
    checks.publicationBondOrdersToggle = await page.locator(".publication-render-panel .inline-toggle").filter({ hasText: /^Bond orders$/ }).locator("input").count();
    checks.publicationInteractionsToggle = await page.locator(".publication-render-panel .inline-toggle").filter({ hasText: /^Intermolecular$/ }).locator("input").count();
    checks.bondRows = await page.locator(".bond-row").count();
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-geometry.png"), fullPage: false });
  }

  if (checks.hasBondingPanel) {
    await page.locator(".domain-button").filter({ hasText: /^Bond orders/ }).click();
    await page.locator(".bonding-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.bondingToolFirstLayout = await captureToolFirstLayout(".bonding-workspace", ".bonding-network-svg");
    await setModuleAuditDrawers(true);
    checks.bondingHeroPanels = await page.locator(".bonding-hero-panel").count();
    checks.bondingMetricCards = await page.locator(".bonding-metric-card").count();
    checks.bondingGatePanels = await page.locator(".bonding-gate-panel").count();
    checks.bondingGateCards = await page.locator(".bonding-gate-card").count();
    checks.bondingGateEvidenceRows = await page.locator(".bonding-gate-evidence-row").count();
    checks.bondingGateReportRows = await page.locator(".bonding-gate-report-row").count();
    checks.bondingGateText = await page.locator(".bonding-gate-panel").innerText();
    checks.bondingProtocolPanels = await page.locator(".bonding-protocol-panel").count();
    checks.bondingProtocolCards = await page.locator(".bonding-protocol-card").count();
    checks.bondingProtocolText = await page.locator(".bonding-protocol-panel").innerText();
    checks.bondingNetworkSvgs = await page.locator(".bonding-network-svg").count();
    checks.bondingSharedSceneSource = await page.locator(".bonding-network-svg").getAttribute("data-shared-molecule-source");
    checks.bondingSharedSceneType = await page.locator(".bonding-network-svg").getAttribute("data-shared-molecule-scene");
    checks.bondingSharedSceneBonds = Number(await page.locator(".bonding-network-svg").getAttribute("data-bond-count")) || 0;
    checks.bondingSharedSceneParserBonds = Number(await page.locator(".bonding-network-svg").getAttribute("data-parser-bond-count")) || 0;
    checks.bondingBondSegments = await page.locator(".bonding-network-svg .molecule-bond").count();
    checks.bondingAtoms = await page.locator(".bonding-network-svg .molecule-shared-bond-order-atom").count();
    checks.bondingBondValueLabels = await page.locator(".bonding-network-svg .molecule-bond-order-label").count();
    checks.bondingLegacyEdges = await page.locator(".bonding-edge").count();
    const bondingRepresentation = page.getByLabel("Bond-order representation", { exact: true });
    checks.bondingRepresentationControls = await bondingRepresentation.count();
    checks.bondingRepresentationOptions = checks.bondingRepresentationControls
      ? await bondingRepresentation.locator("option").evaluateAll((options) => options.map((option) => option.value))
      : [];
    checks.bondingRepresentationInitial = checks.bondingRepresentationControls ? await bondingRepresentation.inputValue() : "";
    const bondingRadius = page.getByLabel("Bond-order radius model", { exact: true });
    checks.bondingRadiusControls = await bondingRadius.count();
    checks.bondingRadiusOptions = checks.bondingRadiusControls
      ? await bondingRadius.locator("option").evaluateAll((options) => options.map((option) => option.value))
      : [];
    checks.bondingRadiusInitial = checks.bondingRadiusControls ? await bondingRadius.inputValue() : "";
    checks.bondingRadiusDataInitial = await page.locator(".bonding-network-svg").getAttribute("data-radius-model");
    checks.bondingEffectiveRadiusDataInitial = await page.locator(".bonding-network-svg").getAttribute("data-effective-radius-model");
    if (checks.bondingRadiusControls) {
      await bondingRadius.selectOption("vdw");
      checks.bondingRadiusAfterVdw = await page.locator(".bonding-network-svg").getAttribute("data-radius-model");
      checks.bondingEffectiveRadiusAfterVdw = await page.locator(".bonding-network-svg").getAttribute("data-effective-radius-model");
      await bondingRadius.selectOption("auto");
    }
    checks.bondingAromaticRingCount = Number(await page.locator(".bonding-network-svg").getAttribute("data-aromatic-rings")) || 0;
    const bondingRingToggle = page.locator(".bonding-network-panel label.inline-toggle").filter({ hasText: "Rings" }).locator("input");
    checks.bondingRingControl = await bondingRingToggle.count();
    if (checks.bondingRingControl && checks.bondingAromaticRingCount > 0) {
      await bondingRingToggle.check();
      checks.bondingRingOverlays = await page.locator(".bonding-network-svg .molecule-aromatic-ring-circle").count();
      await bondingRingToggle.uncheck();
    } else {
      checks.bondingRingOverlays = 0;
    }
    const bondingValueToggle = page.locator(".bonding-network-panel label.inline-toggle").filter({ hasText: "BO values" }).locator("input");
    checks.bondingValueControl = await bondingValueToggle.count();
    checks.bondingValuesDataInitial = await page.locator(".bonding-network-svg").getAttribute("data-show-bond-values");
    if (checks.bondingValueControl) {
      await bondingValueToggle.uncheck();
      checks.bondingValuesDataAfterOff = await page.locator(".bonding-network-svg").getAttribute("data-show-bond-values");
      checks.bondingBondValueLabelsAfterOff = await page.locator(".bonding-network-svg .molecule-bond-order-label").count();
      await bondingValueToggle.check();
    }
    checks.bondingSourceCards = await page.locator(".bonding-source-card").count();
    checks.bondingMatrixCells = await page.locator(".bonding-matrix-cell").count();
    checks.bondingValenceRows = await page.locator(".bonding-valence-row").count();
    checks.bondingComparisonRows = await page.locator(".bonding-comparison-row").count();
    checks.bondingSensitivityPanels = await page.locator(".bonding-sensitivity-panel").count();
    checks.bondingSensitivityCards = await page.locator(".bonding-sensitivity-card").count();
    checks.bondingSensitivityRows = await page.locator(".bonding-sensitivity-row").count();
    checks.bondingSensitivityText = await page.locator(".bonding-sensitivity-panel").innerText();
    checks.bondingPreviewRows = await page.locator(".bonding-row").count();
    checks.bondingProjectionOptions = await page.getByLabel("Bond-order projection").locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    await page.getByLabel("Bond-order cutoff").fill("0.2");
    checks.bondingReadout = await page.locator(".bonding-network-panel .plot-readout").innerText();
    const bondingProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export report protocol", exact: true }).click();
    checks.bondingProtocolDownloadName = (await bondingProtocolDownload).suggestedFilename();
    const bondingCsvDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export active rows", exact: true }).click();
    checks.bondingCsvDownloadName = (await bondingCsvDownload).suggestedFilename();
    const bondingSensitivityDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export definition ledger", exact: true }).click();
    checks.bondingSensitivityDownloadName = (await bondingSensitivityDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.locator(".analysis-stage").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-bonding.png"), fullPage: false });
  }

  if (checks.hasChargesPanel) {
    await page.locator(".domain-button").filter({ hasText: /^Charges & spin/ }).click();
    await page.locator(".charge-spin-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.chargeSpinToolFirstLayout = await captureToolFirstLayout(".charge-spin-workspace", ".charge-spin-map-svg");
    await setModuleAuditDrawers(true);
    checks.chargeSpinHeroPanels = await page.locator(".charge-spin-hero-panel").count();
    checks.chargeSpinMetricCards = await page.locator(".charge-spin-metric-card").count();
    checks.chargeSpinMapSvgs = await page.locator(".charge-spin-map-svg").count();
    checks.chargeSpinAtoms = await page.locator(".charge-spin-map-atom").count();
    checks.chargeSpinSourceCards = await page.locator(".charge-spin-source-card").count();
    checks.chargeSpinDecisionPanels = await page.locator(".charge-spin-decision-panel").count();
    checks.chargeSpinDecisionCards = await page.locator(".charge-spin-decision-card").count();
    checks.chargeSpinDecisionText = checks.chargeSpinDecisionPanels
      ? await page.locator(".charge-spin-decision-panel").innerText()
      : "";
    const chargeSpinDecisionDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export decision matrix", exact: true }).click();
    checks.chargeSpinDecisionDownloadName = (await chargeSpinDecisionDownload).suggestedFilename();
    checks.chargeSpinGuardrailPanels = await page.locator(".charge-spin-interpretation-panel").count();
    checks.chargeSpinGuardrailCards = await page.locator(".charge-spin-guardrail-card").count();
    checks.chargeSpinGuardrailText = await page.locator(".charge-spin-interpretation-panel").innerText();
    checks.chargeSpinClaimLedgerPanels = await page.locator(".charge-spin-claim-ledger-panel").count();
    checks.chargeSpinClaimLedgerCards = await page.locator(".charge-spin-claim-ledger-card").count();
    checks.chargeSpinClaimLedgerText = await page.locator(".charge-spin-claim-ledger-panel").innerText();
    checks.chargeSpinSurfaceBridgePanels = await page.locator(".charge-spin-surface-bridge-panel").count();
    checks.chargeSpinSurfaceBridgeCards = await page.locator(".charge-spin-surface-bridge-card").count();
    checks.chargeSpinSurfaceBridgeText = checks.chargeSpinSurfaceBridgePanels
      ? await page.locator(".charge-spin-surface-bridge-panel").innerText()
      : "";
    const chargeSpinSurfaceBridgeDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export surface bridge", exact: true }).click();
    checks.chargeSpinSurfaceBridgeDownloadName = (await chargeSpinSurfaceBridgeDownload).suggestedFilename();
    checks.chargeSpinProtocolPanels = await page.locator(".charge-spin-protocol-panel").count();
    checks.chargeSpinProtocolCards = await page.locator(".charge-spin-protocol-card").count();
    checks.chargeSpinProtocolText = await page.locator(".charge-spin-protocol-panel").innerText();
    const chargeSpinProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export report protocol", exact: true }).click();
    checks.chargeSpinProtocolDownloadName = (await chargeSpinProtocolDownload).suggestedFilename();
    checks.chargeSpinPartitionPanels = await page.locator(".charge-spin-partition-panel").count();
    checks.chargeSpinPartitionCards = await page.locator(".charge-spin-partition-card").count();
    checks.chargeSpinPartitionRows = await page.locator(".charge-spin-partition-row").count();
    checks.chargeSpinPartitionText = await page.locator(".charge-spin-partition-panel").innerText();
    const chargeSpinGroupCsvDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export group CSV", exact: true }).click();
    checks.chargeSpinGroupCsvDownloadName = (await chargeSpinGroupCsvDownload).suggestedFilename();
    checks.chargeSpinConsensusRows = await page.locator(".charge-spin-consensus-row").count();
    checks.chargeSpinSignFlipRows = await page.locator(".charge-spin-consensus-row.sign-flip").count();
    checks.chargeSpinUncertaintyPanels = await page.locator(".charge-spin-uncertainty-panel").count();
    checks.chargeSpinUncertaintyRows = await page.locator(".charge-spin-uncertainty-row").count();
    checks.chargeSpinUncertaintyText = checks.chargeSpinUncertaintyPanels
      ? await page.locator(".charge-spin-uncertainty-panel").innerText()
      : "";
    const chargeSpinUncertaintyDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export uncertainty ledger", exact: true }).click();
    checks.chargeSpinUncertaintyDownloadName = (await chargeSpinUncertaintyDownload).suggestedFilename();
    checks.chargeSpinLocalPanels = await page.locator(".charge-spin-local-panel").count();
    checks.chargeSpinPreviewRows = await page.locator(".charge-spin-row").count();
    checks.chargeSpinPropertyOptions = await page.getByLabel("Charge/spin property").locator("option").evaluateAll((options) =>
      options.map((option) => option.value)
    );
    checks.chargeSpinSchemeOptions = await page.getByLabel("Charge/spin scheme").locator("option").evaluateAll((options) =>
      options.map((option) => option.textContent || "")
    );
    const chargeSpinRepresentation = page.getByLabel("Charge/spin representation", { exact: true });
    checks.chargeSpinRepresentationControls = await chargeSpinRepresentation.count();
    checks.chargeSpinRepresentationOptions = checks.chargeSpinRepresentationControls
      ? await chargeSpinRepresentation.locator("option").evaluateAll((options) => options.map((option) => option.value))
      : [];
    checks.chargeSpinRepresentationInitial = checks.chargeSpinRepresentationControls ? await chargeSpinRepresentation.inputValue() : "";
    const chargeSpinRadius = page.getByLabel("Charge/spin radius model", { exact: true });
    checks.chargeSpinRadiusControls = await chargeSpinRadius.count();
    checks.chargeSpinRadiusOptions = checks.chargeSpinRadiusControls
      ? await chargeSpinRadius.locator("option").evaluateAll((options) => options.map((option) => option.value))
      : [];
    checks.chargeSpinRadiusInitial = checks.chargeSpinRadiusControls ? await chargeSpinRadius.inputValue() : "";
    checks.chargeSpinSharedSceneSource = await page.locator(".charge-spin-map-svg").getAttribute("data-shared-molecule-source");
    checks.chargeSpinRadiusDataInitial = await page.locator(".charge-spin-map-svg").getAttribute("data-radius-model");
    checks.chargeSpinEffectiveRadiusDataInitial = await page.locator(".charge-spin-map-svg").getAttribute("data-effective-radius-model");
    if (checks.chargeSpinRadiusControls) {
      await chargeSpinRadius.selectOption("vdw");
      checks.chargeSpinRadiusAfterVdw = await page.locator(".charge-spin-map-svg").getAttribute("data-radius-model");
      checks.chargeSpinEffectiveRadiusAfterVdw = await page.locator(".charge-spin-map-svg").getAttribute("data-effective-radius-model");
      await chargeSpinRadius.selectOption("auto");
    }
    checks.chargeSpinAromaticRingCount = Number(await page.locator(".charge-spin-map-svg").getAttribute("data-aromatic-rings")) || 0;
    const chargeSpinRingToggle = page.locator(".charge-spin-map-panel label.inline-toggle").filter({ hasText: "Rings" }).locator("input");
    checks.chargeSpinRingControl = await chargeSpinRingToggle.count();
    if (checks.chargeSpinRingControl && checks.chargeSpinAromaticRingCount > 0) {
      await chargeSpinRingToggle.check();
      checks.chargeSpinRingOverlays = await page.locator(".charge-spin-map-svg .molecule-aromatic-ring-circle").count();
      await chargeSpinRingToggle.uncheck();
    } else {
      checks.chargeSpinRingOverlays = 0;
    }
    await page.getByLabel("Charge/spin projection").selectOption("xy");
    checks.chargeSpinReadout = await page.locator(".charge-spin-map-panel .plot-readout").innerText();
    const chargeSpinCsvDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export active rows", exact: true }).click();
    checks.chargeSpinCsvDownloadName = (await chargeSpinCsvDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.locator(".charge-spin-workspace").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-charges-spin.png"), fullPage: false });
  }

  if (checks.hasElectrostaticsPanel) {
    await page.locator(".domain-button").filter({ hasText: "Electrostatics" }).click();
    await page.locator(".electrostatics-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.electrostaticsToolFirstLayout = await captureToolFirstLayout(".electrostatics-workspace", ".electrostatics-vector-svg");
    await setModuleAuditDrawers(true);
    checks.electrostaticsVectorSvgs = await page.locator(".electrostatics-vector-svg").count();
    checks.electrostaticsDipoleArrows = await page.locator(".electrostatics-dipole-arrow").count();
    checks.electrostaticsDipoleHeads = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-head").count();
    checks.electrostaticsDipoleShafts = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-shaft").count();
    checks.electrostaticsDipoleTailCrosses = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-tail-cross").count();
    checks.electrostaticsDipoleShadows = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-shadow-line").count();
    checks.electrostaticsDipoleHighlights = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-highlight").count();
    checks.electrostaticsDipoleLabels = await page.locator(".electrostatics-dipole-arrow .molecule-dipole-label").count();
    checks.electrostaticsProtocolPanels = await page.locator(".electrostatics-protocol-panel").count();
    checks.electrostaticsProtocolCards = await page.locator(".electrostatics-protocol-card").count();
    checks.electrostaticsProtocolText = await page.locator(".electrostatics-protocol-panel").innerText();
    if (checks.electrostaticsProtocolPanels) {
      const electrostaticsProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export electrostatics protocol", exact: true }).click();
      checks.electrostaticsProtocolDownloadName = (await electrostaticsProtocolDownload).suggestedFilename();
    }
    checks.electrostaticsClaimPanels = await page.locator(".electrostatics-claim-panel").count();
    checks.electrostaticsClaimRows = await page.locator(".electrostatics-claim-row").count();
    checks.electrostaticsClaimText = await page.locator(".electrostatics-claim-panel").innerText();
    if (checks.electrostaticsClaimPanels) {
      const electrostaticsClaimDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export claim routes", exact: true }).click();
      checks.electrostaticsClaimDownloadName = (await electrostaticsClaimDownload).suggestedFilename();
    }
    checks.electrostaticsComponentCards = await page.locator(".electrostatics-component-card").count();
    checks.electrostaticsRotCards = await page.locator(".electrostatics-rot-card").count();
    checks.electrostaticsSolvationCards = await page.locator(".electrostatics-solvation-card").count();
    checks.electrostaticsReadinessCards = await page.locator(".electrostatics-readiness-card").count();
    checks.electrostaticsBlockRows = await page.locator(".electrostatics-block-row").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-electrostatics.png"), fullPage: false });
  }

  if (checks.hasSolvationPanel) {
    await page.locator(".domain-button").filter({ hasText: /^Solvation/ }).click();
    await page.locator(".solvation-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.solvationToolFirstLayout = await captureToolFirstLayout(".solvation-workspace", ".solvation-model-panel");
    await setModuleAuditDrawers(true);
    checks.solvationHeroPanels = await page.locator(".solvation-hero-panel").count();
    checks.solvationMetricCards = await page.locator(".solvation-metric-card").count();
    checks.solvationModelCards = await page.locator(".solvation-model-panel .solvation-card").count();
    checks.solvationDecisionPanels = await page.locator(".solvation-decision-panel").count();
    checks.solvationDecisionCards = await page.locator(".solvation-decision-card").count();
    checks.solvationTermRows = await page.locator(".solvation-term-row").count();
    checks.solvationDecisionText = await page.locator(".solvation-decision-panel").innerText();
    checks.solvationClaimMatrixPanels = await page.locator(".solvation-claim-matrix-panel").count();
    checks.solvationClaimRows = await page.locator(".solvation-claim-row").count();
    checks.solvationClaimMatrixText = checks.solvationClaimMatrixPanels
      ? await page.locator(".solvation-claim-matrix-panel").innerText()
      : "";
    if (checks.solvationClaimMatrixPanels) {
      const solvationClaimMatrixDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export claim matrix", exact: true }).click();
      checks.solvationClaimMatrixDownloadName = (await solvationClaimMatrixDownload).suggestedFilename();
    }
    checks.solvationComparabilityPanels = await page.locator(".solvation-comparability-panel").count();
    checks.solvationComparabilityRows = await page.locator(".solvation-comparability-row").count();
    checks.solvationComparabilityText = checks.solvationComparabilityPanels
      ? await page.locator(".solvation-comparability-panel").innerText()
      : "";
    if (checks.solvationComparabilityPanels) {
      const solvationComparabilityDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export comparability ledger", exact: true }).click();
      checks.solvationComparabilityDownloadName = (await solvationComparabilityDownload).suggestedFilename();
    }
    checks.solvationProtocolPanels = await page.locator(".solvation-protocol-panel").count();
    checks.solvationProtocolCards = await page.locator(".solvation-protocol-card").count();
    checks.solvationProtocolText = checks.solvationProtocolPanels
      ? await page.locator(".solvation-protocol-panel").innerText()
      : "";
    if (checks.solvationProtocolPanels) {
      const solvationProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export solvation protocol", exact: true }).click();
      checks.solvationProtocolDownloadName = (await solvationProtocolDownload).suggestedFilename();
    }
    checks.solvationCavityCards = await page.locator(".solvation-cavity-panel .solvation-card").count();
    checks.solvationEnergyRows = await page.locator(".solvation-energy-row").count();
    checks.solvationWorkflowCards = await page.locator(".solvation-workflow-card").count();
    checks.solvationHistoryRows = await page.locator(".solvation-history-row").count();
    checks.solvationChips = await page.locator(".solvation-chip").count();
    checks.solvationHeroText = await page.locator(".solvation-hero-panel").innerText();
    const solvationHistoryDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export history", exact: true }).click();
    checks.solvationHistoryDownloadName = (await solvationHistoryDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.locator(".analysis-stage").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-solvation.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Populations"))) {
    await page.locator(".domain-button").filter({ hasText: "Populations" }).click();
    await page.locator(".population-row").first().waitFor({ state: "visible", timeout: 10000 });
    checks.populationToolFirstLayout = await captureToolFirstLayout(".population-analysis-workspace", ".molecule-viewer-panel");
    checks.populationExplorerHero = await page.locator(".population-explorer-hero").count();
    checks.populationExplorerMetrics = await page.locator(".population-explorer-metric").count();
    checks.populationControlPanel = await page.locator(".population-control-panel").count();
    checks.populationBoundaryPanel = await page.locator(".population-boundary-panel").count();
    checks.populationBoundaryTextPresent = await page.locator("text=Population stays atom-centered").count();
    checks.populationMoleculePanel = await page.locator(".population-analysis-workspace .molecule-viewer-panel").count();
    const populationSharedSvg = page.locator(".population-analysis-workspace .molecule-viewer-panel .molecule-svg").first();
    checks.populationMoleculeMaps = await populationSharedSvg.count();
    checks.populationControlPlacement = await page.locator(".population-analysis-workspace").evaluate((workspace) => {
      const viewer = workspace.querySelector(".molecule-viewer-panel");
      const controls = workspace.querySelector(".population-control-panel");
      const fieldMap = workspace.querySelector(".population-field-map-panel");
      const follows = (first, second) => first && second
        ? Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)
        : false;
      const viewerRect = viewer?.getBoundingClientRect();
      const controlsRect = controls?.getBoundingClientRect();
      const fieldRect = fieldMap?.getBoundingClientRect();
      return {
        viewerBeforeControls: follows(viewer, controls),
        controlsBeforeFieldMap: follows(controls, fieldMap),
        controlsTopAfterViewerPx: viewerRect && controlsRect ? Math.round(controlsRect.top - viewerRect.bottom) : null,
        fieldTopAfterControlsPx: controlsRect && fieldRect ? Math.round(fieldRect.top - controlsRect.bottom) : null
      };
    });
    checks.populationSharedSceneSource = await page.locator(".population-analysis-workspace .molecule-viewer-panel").getAttribute("data-shared-molecule-source");
    checks.populationSharedSceneType = await page.locator(".population-analysis-workspace .molecule-viewer-panel").getAttribute("data-shared-molecule-scene");
    checks.populationMappedAtoms = await page.locator(".population-analysis-workspace .molecule-atom.property-mapped").count();
    checks.populationPropertyScale = await page.locator(".population-analysis-workspace .molecule-inline-property-scale").count();
    checks.populationBondOrdersInitial = await populationSharedSvg.getAttribute("data-show-bond-orders");
    checks.populationBondOrderLabelsInitial = await populationSharedSvg.getAttribute("data-show-bond-order-labels");
    await openMoleculeMenu("Properties");
    const populationAtomPropertySelect = page.locator(".population-analysis-workspace select[aria-label='Atom property']").first();
    checks.populationAtomPropertyInitial = await populationAtomPropertySelect.inputValue();
    if (checks.populationAtomPropertyInitial && checks.populationAtomPropertyInitial !== "element") {
      await populationAtomPropertySelect.selectOption("element");
      await page.waitForTimeout(240);
      checks.populationAtomPropertyAfterElement = await populationAtomPropertySelect.inputValue();
      checks.populationPropertyScaleAfterElement = await page.locator(".population-analysis-workspace .molecule-inline-property-scale").count();
      checks.populationMappedAtomsAfterElement = await page.locator(".population-analysis-workspace .molecule-atom.property-mapped").count();
      checks.populationPropertyLabelsAfterElement = await page.locator(".population-analysis-workspace .molecule-property-value-label").count();
      await populationAtomPropertySelect.selectOption(checks.populationAtomPropertyInitial);
      await page.waitForTimeout(120);
      checks.populationAtomPropertyAfterRestore = await populationAtomPropertySelect.inputValue();
      checks.populationPropertyScaleAfterRestore = await page.locator(".population-analysis-workspace .molecule-inline-property-scale").count();
    }
    checks.populationMoleculeLabelsInBounds = await populationSharedSvg.evaluate((svg) => {
      const viewBox = svg.viewBox?.baseVal;
      if (!viewBox) {
        return false;
      }
      const labels = Array.from(svg.querySelectorAll(".molecule-label, .molecule-property-value-label, .molecule-bond-order-label"));
      return labels.every((label) => {
        const box = label.getBBox();
        return (
          box.x >= -1 &&
          box.y >= -1 &&
          box.x + box.width <= viewBox.width + 1 &&
          box.y + box.height <= viewBox.height + 1
        );
      });
    });
    checks.populationFieldMapPanels = await page.locator(".population-field-map-panel").count();
    checks.populationFieldMapSvgs = await page.locator(".population-field-map-svg").count();
    checks.populationFieldMapModeInitial = await page.locator(".population-field-map-svg").getAttribute("data-map-mode");
    checks.populationFieldMapLayoutInitial = await page.locator(".population-field-map-svg").getAttribute("data-map-layout");
    checks.populationFieldMapPaletteInitial = await page.locator(".population-field-map-svg").getAttribute("data-map-palette");
    checks.populationFieldCells = await page.locator(".population-field-layer rect").count();
    checks.populationFieldAtoms = await page.locator(".population-field-atom").count();
    checks.populationFieldMapLabelModeInitial = await page.locator(".population-field-map-svg").getAttribute("data-label-mode");
    checks.populationFieldMapLabelCountInitial = Number(await page.locator(".population-field-map-svg").getAttribute("data-label-count")) || 0;
    const populationMapLayoutSelect = page.locator(".population-field-map-panel select[aria-label='Population map layout']").first();
    checks.populationMapLayoutControl = await populationMapLayoutSelect.count();
    const populationMapPaletteSelect = page.locator(".population-field-map-panel select[aria-label='Population map palette']").first();
    checks.populationMapPaletteControl = await populationMapPaletteSelect.count();
    const populationMapLabelSelect = page.locator(".population-field-map-panel select[aria-label='Population map labels']").first();
    const populationMapLabelCount = page.locator(".population-field-map-panel input[aria-label='Population map label count']").first();
    checks.populationMapLabelControl = await populationMapLabelSelect.count();
    checks.populationMapLabelCountControl = await populationMapLabelCount.count();
    if (checks.populationMapLabelControl && checks.populationMapLabelCountControl) {
      await populationMapLabelCount.fill("3");
      await page.waitForFunction(
        () => Number(document.querySelector(".population-field-map-svg")?.getAttribute("data-label-count") || "999") <= 3,
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLabelCountAfterLimit = Number(await page.locator(".population-field-map-svg").getAttribute("data-label-count")) || 0;
      await populationMapLabelSelect.selectOption("none");
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-label-mode") === "none" &&
          document.querySelector(".population-field-map-svg")?.getAttribute("data-label-count") === "0",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLabelModeAfterNone = await page.locator(".population-field-map-svg").getAttribute("data-label-mode");
      checks.populationFieldMapLabelCountAfterNone = Number(await page.locator(".population-field-map-svg").getAttribute("data-label-count")) || 0;
      await populationMapLabelSelect.selectOption("selected");
      await page.locator(".population-field-atom").first().click({ force: true });
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-label-mode") === "selected" &&
          document.querySelector(".population-field-map-svg")?.getAttribute("data-label-count") === "1",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLabelModeAfterSelected = await page.locator(".population-field-map-svg").getAttribute("data-label-mode");
      checks.populationFieldMapLabelCountAfterSelected = Number(await page.locator(".population-field-map-svg").getAttribute("data-label-count")) || 0;
      await page.getByRole("button", { name: "Pin", exact: true }).click();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-label-mode") === "pinned" &&
          document.querySelector(".population-field-map-svg")?.getAttribute("data-pinned-label-count") === "1",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLabelModeAfterPin = await page.locator(".population-field-map-svg").getAttribute("data-label-mode");
      checks.populationFieldMapPinnedLabelCountAfterPin = Number(await page.locator(".population-field-map-svg").getAttribute("data-pinned-label-count")) || 0;
      await page.getByRole("button", { name: "Clear", exact: true }).click();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-pinned-label-count") === "0",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapPinnedLabelCountAfterClear = Number(await page.locator(".population-field-map-svg").getAttribute("data-pinned-label-count")) || 0;
      await populationMapLabelSelect.selectOption("auto");
      await populationMapLabelCount.fill("8");
    }
    if (checks.populationMapPaletteControl) {
      checks.populationMapPaletteInitialValue = await populationMapPaletteSelect.inputValue();
      await populationMapPaletteSelect.selectOption("classic-esp");
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-map-palette") === "classic-esp",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapPaletteAfterClassicEsp = await page.locator(".population-field-map-svg").getAttribute("data-map-palette");
      checks.populationMapPaletteSwatchClassicEsp = await page.locator(".population-map-palette-swatch").evaluate((element) => getComputedStyle(element).backgroundImage);
    }
    if (checks.populationMapLayoutControl) {
      await populationMapLayoutSelect.selectOption("rdkit");
      await page.waitForFunction(
        () => {
          const status = document.querySelector(".population-map-layout-status");
          return status?.classList.contains("ready") || status?.classList.contains("fallback");
        },
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLayoutAfterRdkit = await page.locator(".population-field-map-svg").getAttribute("data-map-layout");
      checks.populationFieldMapPaletteAfterRdkit = await page.locator(".population-field-map-svg").getAttribute("data-map-palette");
      checks.populationMapLayoutStatusText = await page.locator(".population-map-layout-status").innerText();
      await populationMapLayoutSelect.selectOption("skeletal");
      await page.waitForFunction(
        () => {
          const status = document.querySelector(".population-map-layout-status");
          return status?.classList.contains("ready") || status?.classList.contains("fallback");
        },
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapLayoutAfterSkeletal = await page.locator(".population-field-map-svg").getAttribute("data-map-layout");
      checks.populationMapSkeletalStatusText = await page.locator(".population-map-layout-status").innerText();
      checks.populationSkeletalContourLayers = await page.locator(".population-skeletal-contour-layer").count();
      checks.populationSkeletalContourRings = await page.locator(".population-skeletal-field-contours circle").count();
      checks.populationSkeletalAtomSymbols = await page.locator(".population-skeletal-atom-symbol").count();
      checks.populationFieldLabelsInBounds = await page.locator(".population-field-map-svg").evaluate((svg) => {
        const viewBox = svg.viewBox?.baseVal;
        if (!viewBox) {
          return false;
        }
        const labels = Array.from(svg.querySelectorAll(".population-field-label"));
        return labels.every((label) => {
          const box = label.getBBox();
          return (
            box.x >= -1 &&
            box.y >= -1 &&
            box.x + box.width <= viewBox.width + 1 &&
            box.y + box.height <= viewBox.height + 1
          );
        });
      });
      await populationMapLayoutSelect.selectOption("viewer");
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-map-layout") === "viewer",
        null,
        { timeout: 10000 }
      );
    }
    const populationMapHideHydrogens = page.locator(".population-map-representation-controls input[aria-label='Hide population map hydrogens']").first();
    const populationMapHideCarbonHydrogens = page.locator(".population-map-representation-controls input[aria-label='Hide population map carbon-bound hydrogens']").first();
    checks.populationMapHideHydrogenControl = await populationMapHideHydrogens.count();
    checks.populationMapHideCarbonHydrogenControl = await populationMapHideCarbonHydrogens.count();
    if (checks.populationMapHideHydrogenControl) {
      await populationMapHideHydrogens.check();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-hidden-hydrogens") === "true",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapHideHydrogens = await page.locator(".population-field-map-svg").getAttribute("data-hidden-hydrogens");
      checks.populationFieldHiddenAtomsAfterHideH = Number(await page.locator(".population-field-map-svg").getAttribute("data-hidden-atom-count")) || 0;
      checks.populationFieldAtomsAfterHideH = await page.locator(".population-field-atom").count();
      await populationMapHideHydrogens.uncheck();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-hidden-hydrogens") === "false",
        null,
        { timeout: 10000 }
      );
    }
    if (checks.populationMapHideCarbonHydrogenControl) {
      await populationMapHideCarbonHydrogens.check();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-hidden-carbon-hydrogens") === "true",
        null,
        { timeout: 10000 }
      );
      checks.populationFieldMapHideCarbonHydrogens = await page.locator(".population-field-map-svg").getAttribute("data-hidden-carbon-hydrogens");
      checks.populationFieldHiddenAtomsAfterHideCH = Number(await page.locator(".population-field-map-svg").getAttribute("data-hidden-atom-count")) || 0;
      checks.populationFieldAtomsAfterHideCH = await page.locator(".population-field-atom").count();
      await populationMapHideCarbonHydrogens.uncheck();
      await page.waitForFunction(
        () => document.querySelector(".population-field-map-svg")?.getAttribute("data-hidden-carbon-hydrogens") === "false",
        null,
        { timeout: 10000 }
      );
    }
    const populationMapModeSelect = page.locator(".population-control-panel label").filter({ hasText: /Map quantity/i }).locator("select").first();
    checks.populationMapModeControl = await populationMapModeSelect.count();
    if (checks.populationMapModeControl) {
      await populationMapModeSelect.selectOption("spread");
      await page.waitForTimeout(120);
      checks.populationFieldMapModeAfterSpread = await page.locator(".population-field-map-svg").getAttribute("data-map-mode");
      checks.populationFieldCellsAfterSpread = await page.locator(".population-field-layer rect").count();
      await populationMapModeSelect.selectOption("delta");
      await page.waitForTimeout(120);
      checks.populationFieldMapModeAfterDelta = await page.locator(".population-field-map-svg").getAttribute("data-map-mode");
    }
    checks.populationAtomTablePanels = await page.locator(".population-atom-table-panel").count();
    checks.populationAtomTableRows = await page.locator(".population-atom-table tbody tr").count();
    if (checks.populationAtomTableRows) {
      await page.locator(".population-atom-table tbody tr").first().click();
      checks.populationSelectedFieldAtoms = await page.locator(".population-field-atom.selected").count();
      checks.populationSelectedAtomSummary = await page.locator(".population-selected-atom-summary").count();
    }
    checks.populationRows = await page.locator(".population-row").count();
    checks.populationHistogramPanels = await page.locator(".population-histogram-panel").count();
    checks.populationHistogramBars = await page.locator(".population-histogram-svg rect").count();
    checks.populationPairwisePanels = await page.locator(".population-pairwise-panel").count();
    checks.populationPairwiseRows = await page.locator(".population-pairwise-row").count();
    checks.populationScatterPanels = await page.locator(".population-scatter-panel").count();
    checks.populationScatterPoints = await page.locator(".population-scatter-svg circle").count();
    checks.populationHeatmapPanels = await page.locator(".population-heatmap-panel").count();
    checks.populationGroupPanels = await page.locator(".population-group-panel").count();
    checks.populationGroupRows = await page.locator(".population-group-row").count();
    checks.populationRelationshipPanels = await page.locator(".population-relationship-panel").count();
    checks.populationRelationshipRows = await page.locator(".population-relationship-row").count();
    checks.populationDescriptorPanels = await page.locator(".population-descriptor-panel").count();
    checks.populationExportPanels = await page.locator(".population-export-panel").count();
    const populationManifestDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export JSON manifest", exact: true }).click();
    checks.populationManifestDownloadName = (await populationManifestDownload).suggestedFilename();
    checks.populationRows = await page.locator(".population-row").count();
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-populations.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Densities"))) {
    await page.locator(".domain-button").filter({ hasText: "Densities" }).click();
    await page.locator(".density-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.densityToolFirstLayout = await captureToolFirstLayout(".density-workspace", ".density-surface-panel");
    await setModuleAuditDrawers(true);
    checks.densityPropertyCards = await page.locator(".property-card").count();
    checks.densityProtocolPanels = await page.locator(".density-protocol-panel").count();
    checks.densityProtocolCards = await page.locator(".density-protocol-card").count();
    checks.densityProtocolText = checks.densityProtocolPanels
      ? await page.locator(".density-protocol-panel").innerText()
      : "";
    if (checks.densityProtocolPanels) {
      const densityProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export density protocol", exact: true }).click();
      checks.densityProtocolDownloadName = (await densityProtocolDownload).suggestedFilename();
    }
    checks.densityRoutePanels = await page.locator(".density-route-panel").count();
    checks.densityRouteCards = await page.locator(".density-route-card").count();
    checks.densityRouteText = checks.densityRoutePanels
      ? await page.locator(".density-route-panel").innerText()
      : "";
    if (checks.densityRoutePanels) {
      const densityRouteDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export density route matrix", exact: true }).click();
      checks.densityRouteDownloadName = (await densityRouteDownload).suggestedFilename();
    }
    checks.densitySurfacePanels = await page.locator(".density-surface-panel").count();
    checks.densitySurfaceText = await page.locator(".density-surface-panel").innerText();
    const densitySourceSelect = page.getByRole("combobox", { name: "Density source file", exact: true });
    checks.densitySourceOptions = await densitySourceSelect.locator("option").count();
    if (checks.densitySourceOptions) {
      const sourceOptions = await densitySourceSelect.locator("option").evaluateAll((options) => options.map((option) => option.value));
      const lastSource = sourceOptions.at(-1);
      await densitySourceSelect.selectOption(lastSource);
      checks.densitySelectedSource = await densitySourceSelect.inputValue();
      checks.densityDisplayedSource = await page.locator(".density-surface-panel code").innerText();
      const linkedFilesDownload = originalWaitForEvent("download");
      await page.getByRole("button", { name: "Export linked files JSON", exact: true }).click();
      const linkedFiles = await linkedFilesDownload;
      checks.densityLinkedFilesDownloadName = linkedFiles.suggestedFilename();
      const linkedFilesRows = JSON.parse(await fs.readFile(await linkedFiles.path(), "utf8"));
      checks.densityLinkedFilesMatchSources = Array.isArray(linkedFilesRows)
        && linkedFilesRows.length === sourceOptions.length
        && linkedFilesRows.every((row) => sourceOptions.includes(row.file));
      // Keep the legacy filename observer aligned after this real-file download.
      observedDownloadCount = await page.evaluate(() => window.__workbenchSmokeDownloads.length);
    }
    checks.densityArtifactCards = await page.locator(".density-artifact-card").count();
    checks.densityReadyArtifactCards = await page.locator(".density-artifact-card.ready").count();
    checks.densityWarnArtifactCards = await page.locator(".density-artifact-card.warn").count();
    checks.densityVolumePreviews = await page.locator(".density-volume-preview").count();
    checks.densityAnalysisCards = await page.locator(".density-analysis-card").count();
    checks.densityDipoleCards = await page.locator(".density-dipole-card").count();
    checks.densityDipoleVectorSvgs = await page.locator(".density-dipole-vector-svg").count();
    checks.densityDipoleVectors = await page.locator(".density-dipole-vector").count();
    checks.densityPassRows = await page.locator(".density-pass-row").count();
    checks.densitySidecarCards = await page.locator(".density-sidecar-card").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-densities.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Optimization"))) {
    await page.locator(".domain-button").filter({ hasText: "Optimization" }).click();
    await page.locator(".optimization-workspace").waitFor({ state: "visible", timeout: 10000 });
    if (checks.isOptimizationSample) {
      await page.locator(".optimization-chart .trajectory-svg").waitFor({ state: "visible", timeout: 10000 });
    }
    checks.optimizationToolFirstLayout = await captureToolFirstLayout(".optimization-workspace", ".optimization-control-panel");
    await setModuleAuditDrawers(true);
    checks.optimizationHeroPanels = await page.locator(".optimization-hero-panel").count();
    checks.optimizationControlPanels = await page.locator(".optimization-control-panel").count();
    checks.optimizationMetricCards = await page.locator(".optimization-workspace .metric-card").count();
    checks.optimizationCharts = await page.locator(".optimization-chart .trajectory-svg").count();
    checks.optimizationTrajectoryPoints = await page.locator(".optimization-chart .trajectory-point").count();
    checks.optimizationSelectedPoints = await page.locator(".optimization-chart .trajectory-point.selected").count();
    checks.optimizationRatioBars = await page.locator(".optimization-ratio-bar").count();
    checks.optimizationGatePanels = await page.locator(".optimization-gate-panel").count();
    checks.optimizationGateCards = await page.locator(".optimization-gate-card").count();
    checks.optimizationGateEvidenceRows = await page.locator(".optimization-gate-evidence-row").count();
    checks.optimizationGateReportRows = await page.locator(".optimization-gate-report-row").count();
    checks.optimizationGateText = checks.optimizationGatePanels
      ? await page.locator(".optimization-gate-panel").first().innerText()
      : "";
    checks.optimizationStationaryPanels = await page.locator(".optimization-stationary-panel").count();
    checks.optimizationStationaryCards = await page.locator(".optimization-stationary-card").count();
    checks.optimizationStationaryText = checks.optimizationStationaryPanels
      ? await page.locator(".optimization-stationary-panel").first().innerText()
      : "";
    checks.optimizationRoutePanels = await page.locator(".optimization-route-panel").count();
    checks.optimizationRouteRows = await page.locator(".optimization-route-row").count();
    checks.optimizationRouteText = checks.optimizationRoutePanels
      ? await page.locator(".optimization-route-panel").first().innerText()
      : "";
    if (checks.optimizationRoutePanels) {
      const optimizationRouteDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export claim routes", exact: true }).click();
      checks.optimizationRouteDownloadName = (await optimizationRouteDownload).suggestedFilename();
    }
    checks.optimizationProtocolPanels = await page.locator(".optimization-protocol-panel").count();
    checks.optimizationProtocolCards = await page.locator(".optimization-protocol-card").count();
    checks.optimizationProtocolText = checks.optimizationProtocolPanels
      ? await page.locator(".optimization-protocol-panel").first().innerText()
      : "";
    if (checks.optimizationProtocolPanels) {
      const optimizationProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export optimization protocol", exact: true }).click();
      checks.optimizationProtocolDownloadName = (await optimizationProtocolDownload).suggestedFilename();
    }
    checks.optimizationCriterionCards = await page.locator(".optimization-criterion-card").count();
    checks.optimizationPlaybackPanels = await page.locator(".optimization-playback-panel").count();
    checks.optimizationPlaybackSliders = await page.locator(".optimization-playback-panel input[aria-label='Optimization animation frame']").count();
    checks.optimizationPlaybackCycleSelects = await page.locator(".optimization-playback-panel select[aria-label='Optimization playback selected cycle']").count();
    checks.optimizationPlaybackMoleculeSvg = await page.locator(".optimization-playback-panel .molecule-svg").count();
    checks.optimizationPlaybackMoleculeClass = checks.optimizationPlaybackMoleculeSvg
      ? await page.locator(".optimization-playback-panel .molecule-svg").first().getAttribute("class")
      : "";
    checks.optimizationPlaybackLabelsChecked = await page.locator(".optimization-playback-panel input[aria-label='Show optimization animation labels']").count()
      ? await page.locator(".optimization-playback-panel input[aria-label='Show optimization animation labels']").first().isChecked()
      : null;
    checks.optimizationPlaybackReadout = checks.optimizationPlaybackPanels
      ? await page.locator(".optimization-playback-panel .plot-readout, .optimization-playback-panel .empty-state").first().innerText()
      : "";
    if (checks.optimizationPlaybackPanels && checks.optimizationPlaybackSliders) {
      await page.locator(".optimization-playback-panel input[aria-label='Optimization animation frame']").first().evaluate((input) => {
        input.value = String(Math.min(Number(input.max || 0), 0.5));
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      checks.optimizationPlaybackFrameValue = await page.locator(".optimization-playback-panel input[aria-label='Optimization animation frame']").first().inputValue();
      await page.locator(".optimization-playback-panel").getByRole("button", { name: "Play", exact: true }).click();
      await page.waitForTimeout(180);
      checks.optimizationPlaybackState = await page.locator(".optimization-playback-panel").first().getAttribute("data-optimization-playback");
      await page.locator(".optimization-playback-panel").getByRole("button", { name: "Pause", exact: true }).click();
    }
    checks.optimizationStructurePanels = await page.locator(".optimization-structure-panel").count();
    checks.optimizationStructureMoleculeSvg = await page.locator(".optimization-structure-panel .molecule-svg").count();
    checks.optimizationComparisonPanels = await page.locator(".optimization-comparison-panel").count();
    checks.optimizationComparisonControls = await page.locator(".optimization-comparison-controls").count();
    checks.optimizationComparisonVisualControls = await page.locator(".optimization-comparison-visual-controls").count();
    checks.optimizationComparisonCycleSelects = await page.locator(".optimization-comparison-controls select[aria-label^='Comparison']").count();
    checks.optimizationComparisonColorInputs = await page.locator(".optimization-comparison-controls input[type='color']").count();
    checks.optimizationComparisonOpacityControls = await page.locator(".optimization-comparison-visual-controls input[aria-label='Comparison overlay opacity']").count();
    checks.optimizationComparisonProjectionControls = await page.locator(".optimization-comparison-panel select[aria-label='Projection']").count();
    checks.optimizationComparisonDragModeControls = await page.locator(".optimization-comparison-panel select[aria-label='Drag']").count();
    checks.optimizationComparisonZoomControls = await page.locator(".optimization-comparison-panel input[aria-label='Zoom']").count();
    checks.optimizationComparisonZoomButtons = await page.locator(".optimization-comparison-panel button[aria-label^='Zoom ']").count();
    checks.optimizationComparisonHydrogenControls =
      await page.locator(".optimization-comparison-panel input[aria-label='Hide H']").count() +
      await page.locator(".optimization-comparison-panel input[aria-label='Hide C-H']").count();
    checks.optimizationComparisonExportButtons = await page.locator(".optimization-comparison-visual-controls button[aria-label^='Export optimization comparison']").count();
    if (checks.optimizationComparisonColorInputs) {
      await page.locator(".optimization-comparison-controls input[type='color']").first().evaluate((input) => {
        input.value = "#9333ea";
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      checks.optimizationComparisonFirstColor = await page.locator(".optimization-comparison-controls input[type='color']").first().inputValue();
    }
    checks.optimizationComparisonSharedEngine = await page.locator(".optimization-comparison-panel section[data-shared-molecule-source='orca-workbench-molecule-viewer']").count();
    checks.optimizationComparisonSvg = await page.locator("#optimizationComparisonSvg").count();
    if (checks.optimizationComparisonSvg) {
      const comparisonSvg = page.locator("#optimizationComparisonSvg").first();
      const comparisonVisualControls = page.locator(".optimization-comparison-visual-controls").first();
      const svgBoxBeforeControls = await comparisonSvg.boundingBox();
      const controlsBox = checks.optimizationComparisonVisualControls ? await comparisonVisualControls.boundingBox() : null;
      checks.optimizationComparisonVisualControlsBelowSvg = Boolean(
        svgBoxBeforeControls &&
        controlsBox &&
        controlsBox.y >= svgBoxBeforeControls.y + svgBoxBeforeControls.height - 1
      );
      checks.optimizationComparisonZoomBefore = await comparisonSvg.getAttribute("data-scene-zoom");
      if (checks.optimizationComparisonZoomButtons) {
        await page.locator(".optimization-comparison-panel button[aria-label='Zoom in']").click();
        await page.waitForFunction(() => {
          const svg = document.querySelector("#optimizationComparisonSvg");
          return Number(svg?.getAttribute("data-scene-zoom") || "0") > 1;
        }, null, { timeout: 3000 }).catch(() => {});
      }
      checks.optimizationComparisonZoomAfterButton = await comparisonSvg.getAttribute("data-scene-zoom");
      checks.optimizationComparisonVisibleAtomsBeforeHide = Number(await comparisonSvg.getAttribute("data-visible-atom-count")) || 0;
      if (await page.locator(".optimization-comparison-panel input[aria-label='Hide H']").count()) {
        await page.locator(".optimization-comparison-panel input[aria-label='Hide H']").check();
        await page.waitForFunction(before => {
          const svg = document.querySelector("#optimizationComparisonSvg");
          return Number(svg?.getAttribute("data-visible-atom-count") || "0") < before;
        }, checks.optimizationComparisonVisibleAtomsBeforeHide, { timeout: 3000 }).catch(() => {});
      }
      checks.optimizationComparisonVisibleAtomsAfterHideH = Number(await comparisonSvg.getAttribute("data-visible-atom-count")) || 0;
      checks.optimizationComparisonHiddenAtomsAfterHideH = checks.optimizationComparisonVisibleAtomsBeforeHide - checks.optimizationComparisonVisibleAtomsAfterHideH;
      if (checks.optimizationComparisonExportButtons >= 3) {
        const comparisonSvgDownload = page.waitForEvent("download");
        await page.locator(".optimization-comparison-visual-controls button[aria-label='Export optimization comparison SVG']").click();
        checks.optimizationComparisonSvgDownloadName = (await comparisonSvgDownload).suggestedFilename();
        const comparisonCsvDownload = page.waitForEvent("download");
        await page.locator(".optimization-comparison-visual-controls button[aria-label='Export optimization comparison CSV']").click();
        checks.optimizationComparisonCsvDownloadName = (await comparisonCsvDownload).suggestedFilename();
        const comparisonPngDownload = page.waitForEvent("download");
        await page.locator(".optimization-comparison-visual-controls button[aria-label='Export optimization comparison PNG']").click();
        checks.optimizationComparisonPngDownloadName = (await comparisonPngDownload).suggestedFilename();
      }
      checks.optimizationComparisonRotationBeforeDrag = await comparisonSvg.evaluate(svg => [svg.dataset.rotationX, svg.dataset.rotationY, svg.dataset.rotationZ].join(","));
      await comparisonSvg.scrollIntoViewIfNeeded();
      const box = await comparisonSvg.boundingBox();
      if (box) {
        await page.mouse.move(box.x + box.width * 0.48, box.y + box.height * 0.50);
        await page.mouse.down();
        await page.mouse.move(box.x + box.width * 0.60, box.y + box.height * 0.42, { steps: 4 });
        await page.mouse.up();
      }
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      checks.optimizationComparisonRotationAfterDrag = await comparisonSvg.evaluate(svg => [svg.dataset.rotationX, svg.dataset.rotationY, svg.dataset.rotationZ].join(","));
      checks.optimizationComparisonProjectionAfterDrag = await comparisonSvg.getAttribute("data-projection");
      checks.optimizationComparisonRotationChanged =
        checks.optimizationComparisonRotationBeforeDrag !== checks.optimizationComparisonRotationAfterDrag;
    }
    checks.optimizationOverlayStates = await page.locator("#optimizationComparisonSvg [data-structure-key]").count();
    checks.optimizationComparisonReadout = checks.optimizationComparisonPanels
      ? await page.locator(".optimization-comparison-readout").first().innerText()
      : "";
    checks.optimizationReadout = checks.optimizationCharts > 0 ? await page.locator(".optimization-chart .plot-readout").first().innerText() : "";
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-optimization.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Vibrations"))) {
    await page.locator(".domain-button").filter({ hasText: "Vibrations" }).click();
    await page.locator(".vibration-workspace").waitFor({ state: "visible", timeout: 10000 });
    const vibrationWorkspace = page.locator(".vibration-workspace");
    checks.vibrationToolFirstLayout = await captureToolFirstLayout(".vibration-workspace", ".vibration-spectrum-svg");
    await setModuleAuditDrawers(false);
    checks.vibrationFrequencyScaleControls = await vibrationWorkspace.getByLabel("Frequency scale factor", { exact: true }).count();
    checks.vibrationAnimationSpeedControls = await vibrationWorkspace.getByLabel("Normal-mode animation speed", { exact: true }).count();
    checks.vibrationAxisControls = await vibrationWorkspace.getByLabel("Axis", { exact: true }).count();
    checks.vibrationReferencePeakControls = await vibrationWorkspace.getByLabel("Reference peak", { exact: true }).count();
    checks.vibrationNtoTransitionControls = await vibrationWorkspace.getByLabel("NTO transitions", { exact: true }).count();
    checks.vibrationCmoTransitionControls = await vibrationWorkspace.getByLabel("CMO/NBO transitions", { exact: true }).count();
    checks.vibrationAlignButtons = await vibrationWorkspace.getByRole("button", { name: "Align to reference", exact: true }).count();
    checks.vibrationLegacyDrawerPanels = await vibrationWorkspace.locator(".module-audit-details, .vibration-gate-panel, .vibration-protocol-panel, .vibration-claim-panel, .vibration-route-panel").count();
    if (checks.vibrationFrequencyScaleControls) {
      await vibrationWorkspace.getByLabel("Frequency scale factor", { exact: true }).fill("0.985");
    }
    if (checks.vibrationAnimationSpeedControls) {
      await vibrationWorkspace.getByLabel("Normal-mode animation speed", { exact: true }).evaluate((element) => {
        if (element instanceof HTMLInputElement) {
          element.value = "1.4";
          element.dispatchEvent(new Event("input", { bubbles: true }));
          element.dispatchEvent(new Event("change", { bubbles: true }));
        }
      });
    }
    const vibrationSpectrumControls = page.locator(".vibration-spectrum-controls");
    checks.vibrationMetricCards = await page.locator(".vibration-metric-card").count();
    checks.vibrationInstrumentPanels = await page.locator(".vibration-instrument-panel").count();
    checks.vibrationCaveatStrips = await page.locator(".vibration-caveat-strip").count();
    checks.vibrationModeInspectorPanels = await page.locator(".vibration-mode-inspector-panel").count();
    checks.vibrationModeInspectorRows = await page.locator(".vibration-mode-inspector-row").count();
    checks.vibrationModeContributionRows = await page.locator(".vibration-mode-contribution-row").count();
    checks.vibrationModeInspectorText = checks.vibrationModeInspectorPanels
      ? await page.locator(".vibration-mode-inspector-panel").innerText()
      : "";
    checks.vibrationDisplacementTables = await page.locator(".vibration-displacement-table").count();
    checks.vibrationDisplacementTableRows = await page.locator(".vibration-displacement-table tbody tr").count();
    if (checks.vibrationModeInspectorPanels) {
      const selectedModeJsonDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export selected JSON", exact: true }).click();
      checks.vibrationSelectedModeJsonDownloadName = (await selectedModeJsonDownload).suggestedFilename();
      const selectedModeCsvDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export selected CSV", exact: true }).click();
      checks.vibrationSelectedModeCsvDownloadName = (await selectedModeCsvDownload).suggestedFilename();
      const displacementCsvDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export displacement CSV", exact: true }).click();
      checks.vibrationDisplacementCsvDownloadName = (await displacementCsvDownload).suggestedFilename();
      const allModesCsvDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export all modes CSV", exact: true }).click();
      checks.vibrationAllModesCsvDownloadName = (await allModesCsvDownload).suggestedFilename();
    }
    checks.vibrationSpectrumSvg = await page.locator(".vibration-spectrum-svg").count();
    checks.vibrationSpectrumControls = await vibrationSpectrumControls.count();
    checks.vibrationSpectrumControlButtons = await vibrationSpectrumControls.locator("button").count();
    checks.vibrationSpectrumSignalControls = await vibrationSpectrumControls.getByLabel("Signal", { exact: true }).count();
    checks.vibrationSpectrumHasRamanOption = checks.vibrationSpectrumSignalControls
      ? await vibrationSpectrumControls.getByLabel("Signal", { exact: true }).evaluate((select) =>
        Array.from(select instanceof HTMLSelectElement ? select.options : []).some((option) => option.value === "raman")
      )
      : false;
    checks.vibrationSpectrumConvolutionControls = await vibrationSpectrumControls.getByLabel("Convolution mode").count();
    checks.vibrationSpectrumFwhmControls = await vibrationSpectrumControls.getByLabel("Vibrational FWHM").count();
    checks.vibrationSpectrumShiftControls = await vibrationSpectrumControls.getByLabel("Frequency shift").count();
    checks.vibrationSpectrumYAxisControls = await vibrationSpectrumControls.getByLabel("Vibrational y-axis representation").count();
    checks.vibrationSpectrumRangeControls = await vibrationSpectrumControls.getByLabel("From").count() + await vibrationSpectrumControls.getByLabel("To").count();
    checks.vibrationSpectrumSticksShown = checks.vibrationSpectrumControls
      ? await vibrationSpectrumControls.getByLabel("Show vertical sticks").isChecked()
      : false;
    checks.vibrationSpectrumEnvelopeShown = checks.vibrationSpectrumControls
      ? await vibrationSpectrumControls.getByLabel("Show envelope").isChecked()
      : false;
    if (checks.vibrationSpectrumControls) {
      await vibrationSpectrumControls.getByLabel("Convolution mode").selectOption("lorentzian");
      await vibrationSpectrumControls.getByLabel("Vibrational y-axis representation").selectOption("normalized");
      await vibrationSpectrumControls.getByLabel("Vibrational FWHM").fill("22");
      await vibrationSpectrumControls.getByLabel("Frequency shift").fill("12");
      await vibrationSpectrumControls.getByRole("button", { name: "Zoom in", exact: true }).click();
      await vibrationSpectrumControls.getByRole("button", { name: "Zoom out", exact: true }).click();
      await vibrationSpectrumControls.getByRole("button", { name: "Pan lower", exact: true }).click();
      await vibrationSpectrumControls.getByRole("button", { name: "Pan higher", exact: true }).click();
      await vibrationSpectrumControls.getByRole("button", { name: "Full range", exact: true }).click();
      await vibrationSpectrumControls.getByLabel("Show vertical sticks").uncheck();
      checks.vibrationSticksAfterHide = await page.locator(".vibration-stick").count();
      await vibrationSpectrumControls.getByLabel("Show vertical sticks").check();
      await vibrationSpectrumControls.getByLabel("Show envelope").uncheck();
      checks.vibrationEnvelopeHidden = await page.locator(".vibration-envelope").count() === 0;
      await vibrationSpectrumControls.getByLabel("Show envelope").check();
      const vibrationSpectrumSvgDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export SVG", exact: true }).click();
      checks.vibrationSpectrumSvgDownloadName = (await vibrationSpectrumSvgDownload).suggestedFilename();
      const vibrationSpectrumPngDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export PNG", exact: true }).click();
      checks.vibrationSpectrumPngDownloadName = (await vibrationSpectrumPngDownload).suggestedFilename();
      const vibrationSpectrumPrintDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export print PNG", exact: true }).click();
      checks.vibrationSpectrumPrintDownloadName = (await vibrationSpectrumPrintDownload).suggestedFilename();
      const vibrationSpectrumCsvDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export plot CSV", exact: true }).click();
      checks.vibrationSpectrumCsvDownloadName = (await vibrationSpectrumCsvDownload).suggestedFilename();
      const vibrationSpectrumJsonDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export figure JSON", exact: true }).click();
      checks.vibrationSpectrumJsonDownloadName = (await vibrationSpectrumJsonDownload).suggestedFilename();
      const vibrationInspectorJsonDownload = page.waitForEvent("download");
      await vibrationSpectrumControls.getByRole("button", { name: "Export inspector JSON", exact: true }).click();
      checks.vibrationInspectorJsonDownloadName = (await vibrationInspectorJsonDownload).suggestedFilename();
    }
    checks.vibrationEnvelopeHitTargets = await page.locator(".vibration-envelope-hit").count();
    checks.vibrationBandRows = await page.locator(".vibration-band-summary-row").count();
    checks.vibrationSticks = await page.locator(".vibration-stick").count();
    if (checks.vibrationSticks > 1) {
      await page.locator(".vibration-stick").nth(checks.vibrationSticks - 1).click({ force: true });
      await page.waitForFunction(() =>
        document.querySelector(".vibration-spectrum-svg")?.getAttribute("data-active-mode") ===
        document.querySelector(".vibration-molecule-mode-panel")?.getAttribute("data-active-mode"),
        null,
        { timeout: 3000 }
      ).catch(() => undefined);
    }
    checks.vibrationModeSvg = await page.locator(".vibration-molecule-mode-panel .molecule-svg").count();
    checks.vibrationModeAnimationControls = await page.locator(".vibration-molecule-animation-controls").count();
    checks.vibrationModeFullViewerControls = await page.locator(".vibration-molecule-mode-panel .molecule-command-dock").count();
    checks.vibrationModeSvgHeight = await page.locator(".vibration-molecule-mode-panel .molecule-svg").evaluate((svg) =>
      Math.round(svg.getBoundingClientRect().height)
    );
    checks.vibrationModeAmplitudeInitial = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByLabel("Normal-mode animation amplitude", { exact: true }).inputValue()
      : "";
    const vibrationVectorScaleInput = page.locator(".vibration-molecule-animation-controls").getByLabel("Normal-mode vector scale", { exact: true });
    checks.vibrationModeVectorScaleControls = checks.vibrationModeAnimationControls
      ? await vibrationVectorScaleInput.count()
      : 0;
    checks.vibrationModeVectorScaleInitial = checks.vibrationModeVectorScaleControls
      ? await vibrationVectorScaleInput.inputValue()
      : "";
    if (checks.vibrationModeVectorScaleControls) {
      await vibrationVectorScaleInput.fill("4");
      checks.vibrationModeVectorScaleAfterInput = await vibrationVectorScaleInput.inputValue();
    }
    checks.vibrationModeVectorsCheckedInitial = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByLabel("Show normal-mode vectors", { exact: true }).isChecked()
      : null;
    checks.vibrationModeLabelsCheckedInitial = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByLabel("Show vibrational molecule labels", { exact: true }).isChecked()
      : null;
    checks.vibrationModeBondAnimationCheckedInitial = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByLabel("Animate bond endpoints", { exact: true }).isChecked()
      : null;
    checks.vibrationModeFitButtons = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByRole("button", { name: "Fit molecule", exact: true }).count()
      : 0;
    checks.vibrationModeResetButtons = checks.vibrationModeAnimationControls
      ? await page.locator(".vibration-molecule-animation-controls").getByRole("button", { name: "Reset view", exact: true }).count()
      : 0;
    if (checks.vibrationModeFitButtons) {
      await page.locator(".vibration-molecule-animation-controls").getByRole("button", { name: "Fit molecule", exact: true }).click();
    }
    if (checks.vibrationModeResetButtons) {
      await page.locator(".vibration-molecule-animation-controls").getByRole("button", { name: "Reset view", exact: true }).click();
    }
    checks.vibrationModeControlsBelowSvg = await page.locator(".vibration-molecule-mode-panel").evaluate((panel) => {
      const svg = panel.querySelector(".molecule-svg")?.getBoundingClientRect();
      const controls = panel.querySelector(".vibration-molecule-animation-controls")?.getBoundingClientRect();
      if (!svg || !controls) {
        return null;
      }
      return Math.round(controls.top - svg.bottom);
    });
    checks.vibrationModeVectors = await page.locator(".vibration-molecule-mode-panel .molecule-mode-vector").count();
    checks.vibrationModeAtomAnimateTransforms = await page.locator(".vibration-molecule-mode-panel animateTransform").count();
    checks.vibrationModeBondEndpointAnimations = await page.locator(".vibration-molecule-mode-panel .molecule-bond animate").count();
    checks.vibrationModeAnimationState = await page.locator(".vibration-molecule-mode-panel .molecule-svg").getAttribute("data-mode-animation");
    checks.vibrationModeBondAnimationState = await page.locator(".vibration-molecule-mode-panel .molecule-svg").getAttribute("data-mode-bond-animation");
    checks.vibrationModeAnimationVectorCount = Number(await page.locator(".vibration-molecule-mode-panel .molecule-svg").getAttribute("data-mode-animation-vector-count"));
    checks.vibrationAnimatedAtoms = await page.locator(".vibration-molecule-mode-panel .molecule-mode-animated-atom").count();
    checks.vibrationModeAutoLabels = await page.locator(".vibration-molecule-mode-panel .molecule-label").count();
    checks.vibrationModeOverlayState = await page.locator(".vibration-molecule-mode-panel .molecule-svg").getAttribute("data-mode-overlay");
    checks.vibrationThermoCards = await page.locator(".vibration-thermo-card").count();
    checks.vibrationThermoTables = await page.locator(".vibration-thermo-table").count();
    checks.vibrationThermoTableRows = await page.locator(".vibration-thermo-table tbody tr").count();
    if (checks.vibrationThermoTables) {
      const thermoCsvDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export thermo CSV", exact: true }).click();
      checks.vibrationThermoCsvDownloadName = (await thermoCsvDownload).suggestedFilename();
      const thermoJsonDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export thermo JSON", exact: true }).click();
      checks.vibrationThermoJsonDownloadName = (await thermoJsonDownload).suggestedFilename();
    }
    checks.vibrationReadout = await page.locator(".vibration-spectrum-panel .plot-readout").innerText();
    checks.vibrationSpectrumActiveMode = await page.locator(".vibration-spectrum-svg").getAttribute("data-active-mode");
    checks.vibrationModeViewerActiveMode = await page.locator(".vibration-molecule-mode-panel").getAttribute("data-active-mode");
    checks.vibrationModeViewerText = await page.locator(".vibration-molecule-mode-panel").innerText();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-vibrations.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Excited states"))) {
    await page.locator(".domain-button").filter({ hasText: "Excited states" }).click();
    await page.waitForFunction(
      () => document.querySelector(".state-svg") || document.querySelector(".domain-empty"),
      null,
      { timeout: 10000 }
    );
    checks.excitedToolFirstLayout = await captureToolFirstLayout(".excited-workspace", ".excited-control-panel");
    await setModuleAuditDrawers(true);
    checks.excitedHeroPanels = await page.locator(".excited-hero-panel").count();
    checks.excitedGatePanels = await page.locator(".excited-gate-panel").count();
    checks.excitedGateCards = await page.locator(".excited-gate-card").count();
    checks.excitedEvidenceRows = await page.locator(".excited-evidence-row").count();
    checks.excitedReportRows = await page.locator(".excited-report-row").count();
    checks.excitedGateText = await page.locator(".excited-gate-panel").count()
      ? await page.locator(".excited-gate-panel").innerText()
      : "";
    checks.excitedProtocolPanels = await page.locator(".excited-protocol-panel").count();
    checks.excitedProtocolCards = await page.locator(".excited-protocol-card").count();
    checks.excitedProtocolText = checks.excitedProtocolPanels
      ? await page.locator(".excited-protocol-panel").innerText()
      : "";
    if (checks.excitedProtocolPanels) {
      const excitedProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export report protocol", exact: true }).click();
      checks.excitedProtocolDownloadName = (await excitedProtocolDownload).suggestedFilename();
    }
    checks.excitedControlPanels = await page.locator(".excited-control-panel").count();
    checks.excitedReadoutCards = await page.locator(".excited-state-readout article").count();
    checks.excitedStateMarks = await page.locator(".excited-state-mark").count();
    checks.excitedSelectedMarks = await page.locator(".excited-state-mark.selected").count();
    checks.excitedBrightMarks = await page.locator(".excited-state-mark.bright").count();
    checks.excitedTransitionRows = await page.locator(".excited-transition-row").count();
    checks.excitedNtoRows = await page.locator(".excited-nto-row").count();
    checks.excitedTrajectoryPanels = await page.locator(".excited-trajectory-panel").count();
    checks.stateCharts = await page.locator(".state-svg").count();
    checks.stateDots = await page.locator(".state-dot").count();
    checks.stateFallbacks = await page.locator(".domain-empty").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-excited.png"), fullPage: false });
  }

  if (checks.hasTransitionOrbitalPanel) {
    await page.locator(".domain-button").filter({ hasText: "Transition orbitals" }).click();
    await page.locator(".nto-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.ntoToolFirstLayout = await captureToolFirstLayout(".nto-workspace", ".nto-state-svg");
    await setModuleAuditDrawers(true);
    checks.ntoHeroPanels = await page.locator(".nto-hero-panel").count();
    checks.ntoMetricCards = await page.locator(".nto-metric-card").count();
    checks.ntoProtocolPanels = await page.locator(".nto-protocol-panel").count();
    checks.ntoProtocolCards = await page.locator(".nto-protocol-card").count();
    checks.ntoProtocolText = checks.ntoProtocolPanels
      ? await page.locator(".nto-protocol-panel").innerText()
      : "";
    if (checks.ntoProtocolPanels) {
      const ntoProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export NTO protocol", exact: true }).click();
      checks.ntoProtocolDownloadName = (await ntoProtocolDownload).suggestedFilename();
    } else {
      checks.ntoProtocolDownloadName = "";
    }
    checks.ntoStateSvg = await page.locator(".nto-state-svg").count();
    checks.ntoStateMarks = await page.locator(".nto-state-mark").count();
    checks.ntoSelectedMarks = await page.locator(".nto-state-mark.selected").count();
    checks.ntoStateRows = await page.locator(".nto-state-row").count();
    checks.ntoPairRows = await page.locator(".nto-pair-row").count();
    checks.ntoReadinessCards = await page.locator(".nto-readiness-card").count();
    checks.ntoLegendItems = await page.locator(".nto-legend span").count();
    checks.ntoPlotText = await page.locator(".nto-readiness-panel").innerText();
    await page.getByLabel("Axis").selectOption("nm");
    checks.ntoReadout = await page.locator(".nto-state-chart .plot-readout").innerText();
    const ntoCsvDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export NTO CSV", exact: true }).click();
    checks.ntoCsvDownloadName = (await ntoCsvDownload).suggestedFilename();
    await setModuleAuditDrawers(false);
    await page.locator(".analysis-stage").evaluate((element) => { element.scrollTop = 0; });
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-transition-orbitals.png"), fullPage: false });
  }

  if (checks.hasCasscfPanel) {
    await page.locator(".domain-button").filter({ hasText: "CASSCF / NEVPT2" }).click();
    await page.getByRole("tab", { name: "States", exact: true }).click();
    checks.casscfStateOptions = await page.getByLabel("Inspect CASSCF electronic state", { exact: true }).locator("option").count();
    checks.casscfStateDetailRows = await page.locator(".casscf-states-workspace .table-preview tbody tr").count();
    await page.locator(".scientific-context > summary").filter({ hasText: "Compare CASSCF and NEVPT2 excitation energies" }).click();
    checks.casscfNevpt2Panels = await page.locator(".casscf-nevpt2-panel").count();
    checks.casscfNevpt2Dots = await page.locator(".casscf-dot").count();
    await page.getByRole("tab", { name: "Active space", exact: true }).click();
    await page.locator(".casscf-active-space").waitFor({ state: "visible", timeout: 10000 });
    checks.casscfToolFirstLayout = await captureToolFirstLayout(".multireference-workspace", ".casscf-active-svg");
    await setModuleAuditDrawers(true);
    checks.casscfActiveCards = await page.locator(".casscf-active-space .metric-card").count();
    checks.casscfActiveRows = await page.locator(".casscf-active-row").count();
    checks.casscfActiveSvg = await page.locator(".casscf-active-svg").count();
    checks.casscfNoonPoints = await page.locator(".casscf-noon-point").count();
    checks.casscfQualityChips = await page.locator(".casscf-quality-chip").count();
    checks.casscfCompositionCells = await page.locator(".casscf-composition-cell").count();
    await page.screenshot({ path: path.join(screenshotDir, "workbench-casscf-active-space.png"), fullPage: false });
    await page.getByRole("tab", { name: "Convergence", exact: true }).click();
    checks.casscfConvergenceSvg = await page.locator(".casscf-convergence-svg").count();
    await page.getByRole("tab", { name: "Populations", exact: true }).click();
    checks.casscfPopulationPassPanels = await page.locator(".casscf-population-pass-panel").count();
    checks.casscfPassOptions = await page.getByLabel("CASSCF density pass", { exact: true }).locator("option").count();
    if (await page.getByRole("tab", { name: "Spin-orbit", exact: true }).count()) {
      await page.getByRole("tab", { name: "Spin-orbit", exact: true }).click();
    }
    checks.casscfRelativisticPanels = await page.locator(".casscf-relativistic-panel").count();
    checks.casscfLevelSvg = await page.locator(".casscf-level-svg").count();
    checks.casscfGatePanels = await page.locator(".casscf-gate-panel").count();
    checks.casscfGateCards = await page.locator(".casscf-gate-card").count();
    checks.casscfGateEvidenceRows = await page.locator(".casscf-gate-evidence-row").count();
    checks.casscfGateReportRows = await page.locator(".casscf-gate-report-row").count();
    checks.casscfGateText = checks.casscfGatePanels
      ? await page.locator(".casscf-gate-panel").first().textContent()
      : "";
    checks.casscfRoutePanels = await page.locator(".casscf-route-panel").count();
    checks.casscfRouteRows = await page.locator(".casscf-route-row").count();
    checks.casscfRouteText = checks.casscfRoutePanels
      ? await page.locator(".casscf-route-panel").first().innerText()
      : "";
    if (checks.casscfRoutePanels) {
      const casscfRouteDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export CASSCF claim routes", exact: true }).click();
      checks.casscfRouteDownloadName = (await casscfRouteDownload).suggestedFilename();
    } else {
      checks.casscfRouteDownloadName = "";
    }
    checks.casscfProtocolPanels = await page.locator(".casscf-protocol-panel").count();
    checks.casscfProtocolCards = await page.locator(".casscf-protocol-card").count();
    checks.casscfProtocolText = checks.casscfProtocolPanels
      ? await page.locator(".casscf-protocol-panel").first().innerText()
      : "";
    if (checks.casscfProtocolPanels) {
      const casscfProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export CASSCF protocol", exact: true }).click();
      checks.casscfProtocolDownloadName = (await casscfProtocolDownload).suggestedFilename();
    } else {
      checks.casscfProtocolDownloadName = "";
    }
    await setModuleAuditDrawers(false);
    await page.getByRole("tab", { name: "States", exact: true }).click();
    await page.locator(".scientific-context > summary").filter({ hasText: "Compare CASSCF and NEVPT2 excitation energies" }).click();
    await page.locator(".casscf-nevpt2-panel").scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(screenshotDir, "workbench-casscf-nevpt2-panel.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("EPR"))) {
    await page.locator(".domain-button").filter({ has: page.locator("strong", { hasText: /^EPR$/ }) }).click();
    await page.locator(".epr-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.eprToolFirstLayout = await captureToolFirstLayout(".epr-workspace", ".epr-spin-panel");
    await setModuleAuditDrawers(true);
    checks.eprMetricCards = await page.locator(".epr-metric-grid .metric-card").count();
    checks.eprPanels = await page.locator(".epr-panel").count();
    checks.eprMatrixCells = await page.locator(".epr-matrix span, .epr-matrix strong").count();
    checks.eprCards = await page.locator(".epr-card").count();
    checks.eprSpinPanels = await page.locator(".epr-spin-panel").count();
    checks.eprTermChips = await page.locator(".epr-term-chip").count();
    checks.eprEasySpinBoxes = await page.locator(".epr-easyspin-box").count();
    checks.eprEasySpinText = checks.eprEasySpinBoxes
      ? await page.locator(".epr-easyspin-box").first().textContent()
      : "";
    checks.eprGShiftRows = await page.locator(".epr-g-shift-row").count();
    checks.eprHyperfineRows = await page.locator(".epr-hyperfine-row").count();
    checks.eprFieldWindowPanels = await page.locator(".epr-field-window-panel").count();
    checks.eprFieldWindowSvgs = await page.locator(".epr-field-window-svg").count();
    checks.eprFieldWindowMarkers = await page.locator(".epr-field-marker").count();
    checks.eprFieldWindowCards = await page.locator(".epr-field-window-card").count();
    checks.eprFieldWindowRows = await page.locator(".epr-field-window-row").count();
    checks.eprFieldWindowText = checks.eprFieldWindowPanels
      ? await page.locator(".epr-field-window-panel").first().textContent()
      : "";
    if (checks.eprFieldWindowPanels) {
      const eprFieldWindowDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export field window", exact: true }).click();
      checks.eprFieldWindowDownloadName = (await eprFieldWindowDownload).suggestedFilename();
    } else {
      checks.eprFieldWindowDownloadName = "";
    }
    checks.eprProtocolPanels = await page.locator(".epr-protocol-panel").count();
    checks.eprProtocolRows = await page.locator(".epr-protocol-row").count();
    checks.eprProtocolText = checks.eprProtocolPanels
      ? await page.locator(".epr-protocol-panel").first().textContent()
      : "";
    if (checks.eprProtocolPanels) {
      const eprProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export EPR protocol", exact: true }).click();
      checks.eprProtocolDownloadName = (await eprProtocolDownload).suggestedFilename();
    } else {
      checks.eprProtocolDownloadName = "";
    }
    checks.eprRoutePanels = await page.locator(".epr-route-panel").count();
    checks.eprRouteRows = await page.locator(".epr-route-row").count();
    checks.eprRouteText = checks.eprRoutePanels
      ? await page.locator(".epr-route-panel").first().textContent()
      : "";
    if (checks.eprRoutePanels) {
      const eprRouteDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export EPR claim routes", exact: true }).click();
      checks.eprRouteDownloadName = (await eprRouteDownload).suggestedFilename();
    } else {
      checks.eprRouteDownloadName = "";
    }
    checks.eprGatePanels = await page.locator(".epr-gate-panel").count();
    checks.eprGateCards = await page.locator(".epr-gate-card").count();
    checks.eprEvidenceRows = await page.locator(".epr-evidence-row").count();
    checks.eprReportRows = await page.locator(".epr-report-row").count();
    checks.eprGateText = checks.eprGatePanels
      ? await page.locator(".epr-gate-panel").first().textContent()
      : "";
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-epr.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Conformers"))) {
    await page.locator(".domain-button").filter({ hasText: "Conformers" }).click();
    await page.locator(".conformer-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.conformerToolFirstLayout = await captureToolFirstLayout(".conformer-workspace", ".conformer-control-panel");
    await setModuleAuditDrawers(true);
    checks.conformerMetricCards = await page.locator(".conformer-workspace .metric-card").count();
    checks.conformerCharts = await page.locator(".goat-svg").count();
    checks.conformerControlPanels = await page.locator(".conformer-control-panel").count();
    checks.conformerGatePanels = await page.locator(".conformer-gate-panel").count();
    checks.conformerGateCards = await page.locator(".conformer-gate-card").count();
    checks.conformerGateEvidenceRows = await page.locator(".conformer-gate-evidence-row").count();
    checks.conformerGateReportRows = await page.locator(".conformer-gate-report-row").count();
    checks.conformerGateText = checks.conformerGatePanels
      ? await page.locator(".conformer-gate-panel").first().innerText()
      : "";
    checks.conformerProtocolPanels = await page.locator(".conformer-protocol-panel").count();
    checks.conformerProtocolCards = await page.locator(".conformer-protocol-card").count();
    checks.conformerProtocolText = checks.conformerProtocolPanels
      ? await page.locator(".conformer-protocol-panel").first().innerText()
      : "";
    if (checks.conformerProtocolPanels) {
      const conformerProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export conformer protocol", exact: true }).click();
      checks.conformerProtocolDownloadName = (await conformerProtocolDownload).suggestedFilename();
    }
    checks.conformerDecisionCards = await page.locator(".conformer-decision-card").count();
    checks.conformerCoverageRows = await page.locator(".conformer-coverage-row").count();
    checks.conformerAuditRows = await page.locator(".conformer-audit-row").count();
    checks.conformerStructureChips = await page.locator(".conformer-structure-chip").count();
    checks.conformerRankedRows = await page.locator(".conformer-ranked-row").count();
    checks.conformerSelectedRows = await page.locator(".conformer-ranked-row.selected").count();
    checks.conformerRetainedSticks = await page.locator(".goat-population-stick.retained").count();
    checks.conformerExcludedSticks = await page.locator(".goat-population-stick.excluded").count();
    checks.conformerRows = await page.locator(".mini-table tbody tr").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-conformers.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Surface scans"))) {
    await page.locator(".domain-button").filter({ hasText: "Surface scans" }).click();
    await page.locator(".scan-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.scanToolFirstLayout = await captureToolFirstLayout(".scan-workspace", ".scan-control-panel");
    await setModuleAuditDrawers(true);
    checks.scanMetricCards = await page.locator(".scan-workspace .metric-card").count();
    checks.scanCharts = await page.locator(".scan-svg").count();
    checks.scanControlPanels = await page.locator(".scan-control-panel").count();
    checks.scanGatePanels = await page.locator(".scan-gate-panel").count();
    checks.scanGateCards = await page.locator(".scan-gate-card").count();
    checks.scanGateEvidenceRows = await page.locator(".scan-gate-evidence-row").count();
    checks.scanGateReportRows = await page.locator(".scan-gate-report-row").count();
    checks.scanGateText = checks.scanGatePanels
      ? await page.locator(".scan-gate-panel").first().innerText()
      : "";
    checks.scanProtocolPanels = await page.locator(".scan-protocol-panel").count();
    checks.scanProtocolCards = await page.locator(".scan-protocol-card").count();
    checks.scanProtocolText = checks.scanProtocolPanels
      ? await page.locator(".scan-protocol-panel").first().innerText()
      : "";
    if (checks.scanProtocolPanels) {
      const scanProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export scan protocol", exact: true }).click();
      checks.scanProtocolDownloadName = (await scanProtocolDownload).suggestedFilename();
    }
    checks.scanCoordinateCards = await page.locator(".scan-coordinate-card").count();
    checks.scanDecisionCards = await page.locator(".scan-decision-card").count();
    checks.scanStructurePanels = await page.locator(".scan-structure-panel").count();
    checks.scanStructureMoleculeSvg = await page.locator(".scan-structure-panel .molecule-svg").count();
    checks.scanSidecars = await page.locator(".scan-sidecar-card").count();
    checks.scanStepRows = await page.locator(".scan-step-row").count();
    checks.scanSelectedPoints = await page.locator(".scan-point.selected").count();
    checks.scanExtremaPoints = await page.locator(".scan-extrema-point").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-scan.png"), fullPage: false });
  }

  if (checks.domainTexts.some((text) => text.includes("Coupled cluster"))) {
    await page.locator(".domain-button").filter({ hasText: "Coupled cluster" }).click();
    await page.locator(".coupled-workspace").waitFor({ state: "visible", timeout: 10000 });
    checks.ccToolFirstLayout = await captureToolFirstLayout(".coupled-workspace", ".eom-steom-panel");
    await setModuleAuditDrawers(true);
    checks.ccMetricCards = await page.locator(".coupled-workspace .metric-card").count();
    checks.ccGatePanels = await page.locator(".cc-gate-panel").count();
    checks.ccGateCards = await page.locator(".cc-gate-card").count();
    checks.ccGateEvidenceRows = await page.locator(".cc-gate-evidence-row").count();
    checks.ccGateReportRows = await page.locator(".cc-gate-report-row").count();
    checks.ccGateText = checks.ccGatePanels
      ? await page.locator(".cc-gate-panel").first().textContent()
      : "";
    checks.ccProtocolPanels = await page.locator(".cc-protocol-panel").count();
    checks.ccProtocolCards = await page.locator(".cc-protocol-card").count();
    checks.ccProtocolText = checks.ccProtocolPanels
      ? await page.locator(".cc-protocol-panel").first().textContent()
      : "";
    if (checks.ccProtocolPanels) {
      const ccProtocolDownload = page.waitForEvent("download");
      await page.getByRole("button", { name: "Export CC protocol", exact: true }).click();
      checks.ccProtocolDownloadName = (await ccProtocolDownload).suggestedFilename();
    }
    checks.ccCharts = await page.locator(".cc-svg").count();
    checks.ccAmplitudeRows = await page.locator(".cc-amplitude-row").count();
    checks.ccEomPanels = await page.locator(".eom-steom-panel").count();
    checks.ccEomRootCharts = await page.locator(".eom-root-svg").count();
    checks.ccEomRootPoints = await page.locator(".eom-root-point").count();
    checks.ccEomSelectedRootPoints = await page.locator(".eom-root-point.selected").count();
    checks.ccEomActiveCards = await page.locator(".eom-active-card").count();
    checks.ccEomRootRows = await page.locator(".eom-root-row").count();
    checks.ccEomNtoRows = await page.locator(".eom-nto-row").count();
    checks.ccEomBlockCards = await page.locator(".eom-block-card").count();
    await setModuleAuditDrawers(false);
    await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-coupled.png"), fullPage: false });
  }

  await page.locator(".domain-button").filter({ hasText: "Tables" }).click();
  await page.locator(".tables-workspace").waitFor({ state: "visible", timeout: 10000 });
  checks.tablesPageFlow = await page.evaluate(() => {
    const workspace = document.querySelector(".tables-workspace");
    const datasetList = document.querySelector(".dataset-list");
    const tableCanvas = document.querySelector(".table-canvas");
    const workspaceStyle = workspace ? getComputedStyle(workspace) : null;
    const datasetStyle = datasetList ? getComputedStyle(datasetList) : null;
    const tableCanvasStyle = tableCanvas ? getComputedStyle(tableCanvas) : null;
    return {
      selectorTag: datasetList?.tagName ?? "",
      workspaceColumns: workspaceStyle?.gridTemplateColumns ?? "",
      selectorOverflowY: datasetStyle?.overflowY ?? "",
      canvasOverflowY: tableCanvasStyle?.overflowY ?? "",
      selectorHasVerticalScroller: datasetList ? datasetList.scrollHeight > datasetList.clientHeight && ["auto", "scroll"].includes(datasetStyle?.overflowY ?? "") : true,
      canvasHasVerticalScroller: tableCanvas ? tableCanvas.scrollHeight > tableCanvas.clientHeight && ["auto", "scroll"].includes(tableCanvasStyle?.overflowY ?? "") : true
    };
  });
  checks.tableDatasetCount = await page.locator(".dataset-card").count();
  checks.tableHeroPanels = await page.locator(".table-hero-panel").count();
  checks.tableMetricCards = await page.locator(".table-metric-card").count();
  checks.tableFamilyCards = await page.locator(".table-family-card").count();
  checks.tableQualityCards = await page.locator(".table-quality-card").count();
  checks.tableColumnCards = await page.locator(".table-column-card").count();
  checks.tableHeroText = await page.locator(".table-hero-panel").innerText();
  checks.tableQualityText = await page.locator(".table-quality-panel").innerText();
  checks.richTableRows = await page.locator(".rich-table tbody tr").count();
  if (checks.tableDatasetCount > 1) {
    await page.locator(".dataset-card").nth(1).click();
    checks.secondDatasetTitle = await page.locator(".table-hero-panel h3").innerText();
  }
  checks.tableProtocolPanels = await page.locator(".table-protocol-panel").count();
  checks.tableProtocolCards = await page.locator(".table-protocol-card").count();
  checks.tableProtocolText = checks.tableProtocolPanels
    ? await page.locator(".table-protocol-panel").first().innerText()
    : "";
  if (checks.tableProtocolPanels) {
    const tableProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export table protocol", exact: true }).click();
    checks.tableProtocolDownloadName = (await tableProtocolDownload).suggestedFilename();
  } else {
    checks.tableProtocolDownloadName = "";
  }
  const firstCellText = await page.locator(".rich-table tbody tr td").first().innerText();
  const filterToken = firstCellText.trim().split(/\s+/)[0]?.slice(0, 3) || firstCellText.trim().slice(0, 3);
  await page.getByPlaceholder("Filter rows").fill(filterToken);
  checks.filteredTableRows = await page.locator(".rich-table tbody tr").count();
  await page.getByPlaceholder("Filter rows").fill("");
  const tableDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export visible rows", exact: true }).click();
  checks.tableDownloadName = (await tableDownload).suggestedFilename();
  await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-tables.png"), fullPage: false });

  await page.locator(".domain-button").filter({ hasText: "Raw data" }).click();
  await page.locator(".raw-data-panel").first().waitFor({ state: "visible", timeout: 10000 });
  checks.rawHeroPanels = await page.locator(".raw-hero-panel").count();
  checks.rawMetricCards = await page.locator(".raw-metric-card").count();
  checks.rawReadinessCards = await page.locator(".raw-readiness-card").count();
  checks.rawProtocolPanels = await page.locator(".raw-protocol-panel").count();
  checks.rawProtocolCards = await page.locator(".raw-protocol-card").count();
  checks.rawSectionCards = await page.locator(".raw-section-card").count();
  checks.rawPathCards = await page.locator(".raw-path-card").count();
  checks.rawHeroText = await page.locator(".raw-hero-panel").innerText();
  checks.rawReadinessText = await page.locator(".raw-readiness-panel").innerText();
  checks.rawProtocolText = checks.rawProtocolPanels
    ? await page.locator(".raw-protocol-panel").first().innerText()
    : "";
  checks.rawChars = (await page.locator(".raw-data-panel").first().innerText()).length;
  checks.rawPreviewNotes = await page.locator(".json-preview-note").count();
  if (checks.rawProtocolPanels) {
    const rawProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export raw protocol", exact: true }).click();
    checks.rawProtocolDownloadName = (await rawProtocolDownload).suggestedFilename();
  } else {
    checks.rawProtocolDownloadName = "";
  }
  await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-raw.png"), fullPage: false });
  const jsonDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export JSON", exact: true }).click();
  checks.jsonDownloadName = (await jsonDownload).suggestedFilename();

  await page.locator(".domain-button").filter({ hasText: "Provenance" }).click();
  await page.locator(".provenance-workspace").waitFor({ state: "visible", timeout: 10000 });
  checks.provenanceHeroPanels = await page.locator(".provenance-hero-panel").count();
  checks.provenanceHealthCards = await page.locator(".provenance-health-card").count();
  checks.provenanceLineageSteps = await page.locator(".provenance-step").count();
  checks.provenanceRecordCards = await page.locator(".provenance-record-card").count();
  checks.provenanceReadinessCards = await page.locator(".provenance-readiness-card").count();
  checks.provenanceWarningRows = await page.locator(".provenance-warning-row").count();
  checks.provenanceStatusText = await page.locator(".provenance-status-chip").innerText();
  checks.provenanceHeroText = await page.locator(".provenance-hero-panel").innerText();
  checks.provenanceRecordText = await page.locator(".provenance-record-panel").innerText();
  checks.provenanceProtocolPanels = await page.locator(".provenance-protocol-panel").count();
  checks.provenanceProtocolCards = await page.locator(".provenance-protocol-card").count();
  checks.provenanceProtocolText = checks.provenanceProtocolPanels
    ? await page.locator(".provenance-protocol-panel").first().innerText()
    : "";
  if (checks.provenanceProtocolPanels) {
    const provenanceProtocolDownload = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export provenance protocol", exact: true }).click();
    checks.provenanceProtocolDownloadName = (await provenanceProtocolDownload).suggestedFilename();
  } else {
    checks.provenanceProtocolDownloadName = "";
  }
  await page.locator(".provenance-text-panel").waitFor({ state: "visible", timeout: 10000 });
  checks.provenanceChars = (await page.locator(".provenance-text-panel").innerText()).length;
  await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-provenance.png"), fullPage: false });

  await page.locator(".domain-button").filter({ hasText: "Exports" }).click();
  await page.locator(".exports-workspace").waitFor({ state: "visible", timeout: 10000 });
  await page.locator(".exports-workspace").evaluate((element) => { element.scrollTop = 0; });
  checks.exportHeroPanels = await page.locator(".export-hero-panel").count();
  checks.exportMetricCards = await page.locator(".export-metric-card").count();
  checks.exportReadinessCards = await page.locator(".export-readiness-card").count();
  checks.exportAssetCards = await page.locator(".export-asset-card").count();
  checks.exportWriterCards = await page.locator(".export-writer-card").count();
  checks.exportTableRows = await page.locator(".export-table-row").count();
  checks.exportHeroText = await page.locator(".export-hero-panel").innerText();
  checks.exportReadinessText = await page.locator(".export-readiness-panel").innerText();
  checks.exportWriterText = await page.locator(".export-writer-panel").innerText();
  const exportJsonDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download selected JSON", exact: true }).click();
  checks.exportJsonDownloadName = (await exportJsonDownload).suggestedFilename();
  const exportTablesDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download tables CSV", exact: true }).click();
  checks.exportTablesDownloadName = (await exportTablesDownload).suggestedFilename();
  const manifestDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download reuse manifest", exact: true }).click();
  checks.exportManifestDownloadName = (await manifestDownload).suggestedFilename();
  const readmeDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download README", exact: true }).click();
  checks.exportReadmeDownloadName = (await readmeDownload).suggestedFilename();
  const provenanceDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download provenance TXT", exact: true }).click();
  checks.exportProvenanceDownloadName = (await provenanceDownload).suggestedFilename();
  await page.locator(".exports-workspace").evaluate((element) => { element.scrollTop = 0; });
  await page.screenshot({ path: path.join(screenshotDir, "workbench-redesign-exports.png"), fullPage: false });

  await page.locator(".inspector-toggle").click();
  await page.locator(".inspector-panel").waitFor({ state: "visible", timeout: 10000 });
  checks.inspectorPageFlow = await page.evaluate(() => {
    const panel = document.querySelector(".inspector-panel");
    const list = document.querySelector(".property-toggle-list");
    const panelStyle = panel ? window.getComputedStyle(panel) : null;
    const listStyle = list ? window.getComputedStyle(list) : null;
    return {
      panelOverflowY: panelStyle?.overflowY ?? "",
      panelHasVerticalScroller: panel ? panel.scrollHeight > panel.clientHeight + 3 && ["auto", "scroll"].includes(panelStyle?.overflowY ?? "") : true,
      propertyListOverflowY: listStyle?.overflowY ?? "",
      propertyListHasVerticalScroller: list ? list.scrollHeight > list.clientHeight + 3 && ["auto", "scroll"].includes(listStyle?.overflowY ?? "") : true
    };
  });
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  await page.waitForFunction(
    () => document.querySelector(".inspector-panel .section-head span")?.textContent?.trim().startsWith("0/"),
    null,
    { timeout: 10000 }
  );
  checks.activeAfterClear = await page.locator(".domain-button.active strong").innerText();
  checks.counterAfterClear = await page.locator(".inspector-panel .section-head span").innerText();
  await page.getByRole("button", { name: "Select all", exact: true }).click();
  await page.waitForFunction(
    () => document.querySelector(".inspector-panel .section-head span")?.textContent?.trim().match(/^[1-9][0-9]*\/[1-9][0-9]*/),
    null,
    { timeout: 10000 }
  );
  checks.counterAfterSelectAll = await page.locator(".inspector-panel .section-head span").innerText();
  await page.getByRole("button", { name: "Close inspector", exact: true }).click();
  await page.locator(".domain-button").filter({ hasText: "Provenance" }).click();
  checks.visibleVerticalScrollContainers = await captureVisibleVerticalScrollContainers();
  checks.moduleScrollSweep = [];
  const moduleButtonCount = await page.locator(".domain-button").count();
  for (let index = 0; index < moduleButtonCount; index += 1) {
    const moduleButton = page.locator(".domain-button").nth(index);
    const label = await moduleButton.locator("strong").innerText();
    await moduleButton.click();
    await page.waitForTimeout(40);
    checks.moduleScrollSweep.push({
      label,
      verticalScrollContainers: await captureVisibleVerticalScrollContainers()
    });
  }
  checks.moduleScrollFailures = checks.moduleScrollSweep.filter((entry) => entry.verticalScrollContainers.some(container => !container.intentional));
  await page.locator(".domain-button").filter({ hasText: "Provenance" }).click();
  checks.sidePanelExpanded = await captureSidePanelContract();
  await page.getByRole("button", { name: "Collapse left panel", exact: true }).click();
  await page.waitForFunction(
    () => document.querySelector(".workbench-side-panel")?.getAttribute("data-collapsed") === "true",
    null,
    { timeout: 10000 }
  );
  checks.sidePanelCollapsed = await captureSidePanelContract();
  await page.getByRole("button", { name: "Expand left panel", exact: true }).click();
  await page.waitForFunction(
    () => document.querySelector(".workbench-side-panel")?.getAttribute("data-collapsed") === "false",
    null,
    { timeout: 10000 }
  );
  checks.sidePanelReexpanded = await captureSidePanelContract();
  await page.locator(".domain-button").filter({ hasText: "Provenance" }).click();

  const finalState = await page.evaluate(() => ({
    message: document.querySelector(".message-bar")?.textContent?.trim() ?? "",
    selectedCounter: document.querySelector(".inspector-toggle")?.textContent?.trim() ?? "",
    activeDomain: document.querySelector(".domain-button.active strong")?.textContent?.trim() ?? "",
    layoutColumns: getComputedStyle(document.querySelector(".workbench-layout")).gridTemplateColumns,
    stageHeight: document.querySelector(".analysis-stage")?.getBoundingClientRect().height ?? 0,
    pageScrollContract: (() => {
      const bodyStyle = getComputedStyle(document.body);
      const root = document.querySelector("#root");
      const shell = document.querySelector(".workbench-shell");
      const layout = document.querySelector(".workbench-layout");
      const sidePanel = document.querySelector(".workbench-side-panel");
      const stage = document.querySelector(".analysis-stage");
      const shellStyle = shell ? getComputedStyle(shell) : null;
      const sidePanelStyle = sidePanel ? getComputedStyle(sidePanel) : null;
      const stageStyle = stage ? getComputedStyle(stage) : null;
      const sidePanelRect = sidePanel?.getBoundingClientRect();
      const stageRect = stage?.getBoundingClientRect();
      return {
        bodyOverflowY: bodyStyle.overflowY,
        rootHeight: root ? getComputedStyle(root).height : "",
        shellHeight: shellStyle?.height ?? "",
        shellMinHeight: shellStyle?.minHeight ?? "",
        shellGridRows: shellStyle?.gridTemplateRows ?? "",
        layoutColumns: layout ? getComputedStyle(layout).gridTemplateColumns : "",
        layoutHeight: layout?.getBoundingClientRect().height ?? 0,
        sidePanelCollapsed: sidePanel?.getAttribute("data-collapsed") === "true",
        sidePanelOverflowY: sidePanelStyle?.overflowY ?? "",
        sidePanelHasOwnVerticalScroller: sidePanel ? sidePanel.scrollHeight > sidePanel.clientHeight && ["auto", "scroll"].includes(sidePanelStyle?.overflowY ?? "") : true,
        sidePanelLeftOfStage: sidePanelRect && stageRect ? sidePanelRect.right <= stageRect.left + 2 : false,
        sidePanelAboveStage: sidePanelRect && stageRect ? sidePanelRect.bottom <= stageRect.top + 1 : false,
        sidePanelWidth: sidePanelRect?.width ?? 0,
        legacyRailSelectorCount: document.querySelectorAll(".project-rail, .rail-section, .rail-actions, .molecule-inspection-rail, .workbench-control-band, .control-band-section, .control-band-actions").length,
        stageOverflowY: stageStyle?.overflowY ?? "",
        stageHasOwnVerticalScroller: stage ? stage.scrollHeight > stage.clientHeight && ["auto", "scroll"].includes(stageStyle?.overflowY ?? "") : true,
        stageWidth: stageRect?.width ?? 0,
        documentScrollHeight: document.documentElement.scrollHeight,
        viewportHeight: window.innerHeight
      };
    })()
  }));
  await browser.close();

  const result = { checks, finalState, consoleErrors, pageErrors };
  await fs.writeFile(path.join(screenshotDir, "workbench-ui-smoke-results.json"), JSON.stringify(result, null, 2), "utf8");
  console.log(JSON.stringify(result, null, 2));
  if (consoleErrors.length || pageErrors.length) {
    process.exit(2);
  }
  if (!finalState.message.includes("Parsed 1 of 1")) {
    process.exit(3);
  }
  if (checks.visibleDomainCount < 5 || !checks.hasTablesPanel || !checks.hasRawPanel) {
    process.exit(4);
  }
  if (
    checks.atomicPropertiesSchema !== "orca-workbench/atomic-properties.v1" ||
    checks.atomicPropertiesElementCount !== 118 ||
    checks.atomicPropertiesCovalentPriority?.[0] !== "covalentCorderoPm" ||
    checks.atomicPropertiesVdwPriority?.[0] !== "vanDerWaalsAlvarezPm" ||
    checks.atomicPropertiesVdwFallbackPriority?.[0] !== "atomicRahmPm" ||
    checks.atomicPropertiesAuCorderoPm !== 136 ||
    checks.atomicPropertiesAuAlvarezPm !== 232 ||
    checks.atomicPropertiesHydrogenCorderoPm !== 31 ||
    checks.atomicPropertiesOganessonPyykkoPm !== 157 ||
    !checks.atomicPropertiesMetadataHasSources
  ) {
    process.exit(86);
  }
  if (
    checks.hasSetupPanel &&
    (
      checks.setupHeroPanels < 1 ||
      checks.setupMetricCards < 6 ||
      checks.setupTokenChips < (checks.setupBasislessModel ? 3 : 5) ||
      checks.setupMethodTokens < 1 ||
      (!checks.setupBasislessModel && checks.setupBasisTokens < 1) ||
      checks.setupProtocolPanels < 1 ||
      checks.setupProtocolCards < 8 ||
      checks.setupProtocolDownloadName !== "orca-calculation-setup-protocol.json" ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("calculation setup protocol") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("model chemistry") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("molecular state") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("coordinate source") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("simple-input tokens") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("named input blocks") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("basis slots") ||
      !String(checks.setupProtocolText ?? "").toLowerCase().includes("source provenance") ||
      checks.setupBlockCards < 1 ||
      checks.setupBasisCards < 5 ||
      checks.setupElementRows < 1 ||
      checks.setupRecordCards < 5 ||
      (checks.isDefaultSample && !checks.setupHeroText?.includes("SOS-wPBEPP86")) ||
      (checks.isDefaultSample && !checks.setupBasisText?.includes("Def2-TZVP"))
    )
  ) {
    process.exit(43);
  }
  if (
    checks.hasScfPanel &&
    (
      checks.scfHeroPanels < 1 ||
      checks.scfStoryPanels < 1 ||
      checks.scfAlgorithmSegments < 1 ||
      checks.scfSvgDownloadName !== "orca-scf-convergence.svg" ||
      checks.scfPointsDownloadName !== "orca-scf-convergence-points.csv" ||
      checks.scfQualityPanels < 1 ||
      checks.scfQualityCards < 4 ||
      checks.scfQualityEvidenceRows < 7 ||
      checks.scfProtocolPanels < 1 ||
      checks.scfProtocolCards < 8 ||
      checks.scfProtocolDownloadName !== "orca-scf-wavefunction-protocol.json" ||
      !checks.scfQualityText?.toLowerCase().includes("scf publication gate") ||
      !checks.scfQualityText?.toLowerCase().includes("stability analysis") ||
      !checks.scfQualityText?.toLowerCase().includes("spin contamination") ||
      !checks.scfQualityText?.includes("DIIS") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("scf wavefunction-quality protocol") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("convergence signal") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("threshold ratios") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("algorithm regime") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("spin contamination") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("energy bookkeeping") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("stability/minimum check") ||
      !String(checks.scfProtocolText ?? "").toLowerCase().includes("downstream property gate") ||
      checks.scfHandoffPanels < 1 ||
      checks.scfHandoffRows < 6 ||
      checks.scfHandoffDownloadName !== "orca-scf-downstream-handoff.json" ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("scf downstream handoff matrix") ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("which scientific claims can inherit this wavefunction") ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("charges, spin, nbo") ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("density, spin-density, and orbital surfaces") ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("tddft/cis spectra") ||
      !String(checks.scfHandoffText ?? "").toLowerCase().includes("correlated/multireference") ||
      checks.scfEventChips < 1 ||
      checks.scfEnergyRows < 1 ||
      (
        !checks.isCasscfSample &&
        !checks.isGoatSample &&
        (
          checks.scfQualityResidualRows < 4 ||
          checks.scfConvergenceSvgs < 1 ||
          checks.scfTracePoints < 3 ||
          checks.scfFocusableTracePoints < checks.scfTracePoints ||
          checks.scfAxisTicks < 4 ||
          !String(checks.scfAxisTitleText ?? "").toLowerCase().includes("scf iteration") ||
          !String(checks.scfAxisTitleText ?? "").toLowerCase().includes("absolute residual") ||
          !String(checks.scfPointReadoutHover ?? "").toLowerCase().includes("iter") ||
          !String(checks.scfPointReadoutHover ?? "").toLowerCase().includes("algorithm") ||
          !String(checks.scfPointReadoutFocus ?? "").toLowerCase().includes("iter") ||
          checks.scfRatioSparks < 4 ||
          checks.scfEnergyMiniRows < 2 ||
          checks.scfThresholdCards < 4 ||
          checks.scfEnergyRows < 5
        )
      )
    )
  ) {
    process.exit(44);
  }
  if (
    checks.hasElectrostaticsPanel &&
    (
      checks.electrostaticsVectorSvgs < 1 ||
      checks.electrostaticsDipoleArrows < 1 ||
      checks.electrostaticsDipoleHeads < 1 ||
      checks.electrostaticsDipoleShafts < 1 ||
      checks.electrostaticsDipoleTailCrosses < 1 ||
      checks.electrostaticsDipoleShadows < 1 ||
      checks.electrostaticsDipoleHighlights < 1 ||
      checks.electrostaticsDipoleLabels < 1 ||
      checks.electrostaticsProtocolPanels < 1 ||
      checks.electrostaticsProtocolCards < 8 ||
      checks.electrostaticsProtocolDownloadName !== "orca-electrostatics-report-protocol.json" ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("electrostatic interpretation protocol") ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("minimum report") ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("origin/frame") ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("esp surface readiness") ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("density") ||
      !checks.electrostaticsProtocolText?.toLowerCase().includes("electrostatic-potential cube") ||
      checks.electrostaticsClaimPanels < 1 ||
      checks.electrostaticsClaimRows < 6 ||
      checks.electrostaticsClaimDownloadName !== "orca-electrostatics-claim-routes.json" ||
      !checks.electrostaticsClaimText?.toLowerCase().includes("electrostatic claim route matrix") ||
      !checks.electrostaticsClaimText?.toLowerCase().includes("global dipole moment") ||
      !checks.electrostaticsClaimText?.toLowerCase().includes("mep/esp surface") ||
      !checks.electrostaticsClaimText?.toLowerCase().includes("esp-fit charge model") ||
      !checks.electrostaticsClaimText?.toLowerCase().includes("solvent electrostatic context") ||
      (!checks.isGoatSample && checks.electrostaticsComponentCards < 3) ||
      (!checks.isGoatSample && checks.electrostaticsRotCards < 2) ||
      (checks.hasSolvationPanel && checks.electrostaticsSolvationCards < 4) ||
      checks.electrostaticsReadinessCards < 4
    )
  ) {
    process.exit(45);
  }
  if (
    checks.hasSolvationPanel &&
    (
      checks.solvationHeroPanels < 1 ||
      checks.solvationMetricCards < 5 ||
      checks.solvationDecisionPanels < 1 ||
      checks.solvationDecisionCards < 6 ||
      checks.solvationTermRows < 4 ||
      checks.solvationClaimMatrixPanels < 1 ||
      checks.solvationClaimRows < 6 ||
      checks.solvationClaimMatrixDownloadName !== "orca-solvation-claim-matrix.json" ||
      checks.solvationComparabilityPanels < 1 ||
      checks.solvationComparabilityRows < 6 ||
      checks.solvationComparabilityDownloadName !== "orca-solvation-comparability-ledger.json" ||
      checks.solvationProtocolPanels < 1 ||
      checks.solvationProtocolCards < 8 ||
      checks.solvationProtocolDownloadName !== "orca-solvation-claim-protocol.json" ||
      !checks.solvationDecisionText?.toLowerCase().includes("solvation claim gate") ||
      !(
        checks.solvationDecisionText?.toLowerCase().includes("cpcm electrostatic reaction-field claim") ||
        checks.solvationDecisionText?.toLowerCase().includes("alpb/xtb free-energy-shift claim") ||
        checks.solvationDecisionText?.toLowerCase().includes("cosmo-rs")
      ) ||
      !checks.solvationDecisionText?.toLowerCase().includes("electrostatic reaction field") ||
      !checks.solvationDecisionText?.toLowerCase().includes("cds") ||
      !checks.solvationDecisionText?.toLowerCase().includes("not interchangeable") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("solvation claim matrix") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("cpcm electrostatic polarization") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("smd enp + cds") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("cosmo-rs thermodynamic") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("alpb/xtb") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("optical/response") ||
      !checks.solvationClaimMatrixText?.toLowerCase().includes("not interchangeable") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("solvation comparability ledger") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("like-with-like model route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("thermodynamic-object route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("standard-state and concentration route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("cavity/surface reproducibility route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("optical/response route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("parser provenance route") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("not interchangeable") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("refractive-index") ||
      !checks.solvationComparabilityText?.toLowerCase().includes("orca parser remains the authority") ||
      !checks.solvationProtocolText?.toLowerCase().includes("solvation claim protocol") ||
      !checks.solvationProtocolText?.toLowerCase().includes("cpcm electrostatic reaction field") ||
      !checks.solvationProtocolText?.toLowerCase().includes("smd cds") ||
      !checks.solvationProtocolText?.toLowerCase().includes("alpb/xtb") ||
      !checks.solvationProtocolText?.toLowerCase().includes("cosmo-rs") ||
      !checks.solvationProtocolText?.toLowerCase().includes("dielectric") ||
      !checks.solvationProtocolText?.toLowerCase().includes("cavity/surface") ||
      !checks.solvationProtocolText?.toLowerCase().includes("parser history") ||
      checks.solvationModelCards < 4 ||
      (!checks.solvationDecisionText?.toLowerCase().includes("alpb/xtb") && checks.solvationCavityCards < 6) ||
      checks.solvationEnergyRows < 1 ||
      checks.solvationWorkflowCards < 4 ||
      checks.solvationHistoryRows < 2 ||
      checks.solvationChips < 3 ||
      !/CPCM|SMD|ALPB|COSMO/.test(checks.solvationHeroText || "") ||
      !checks.solvationHistoryDownloadName.endsWith(".csv")
    )
  ) {
    process.exit(75);
  }
  if (
    checks.hasTransitionOrbitalPanel &&
    (
      checks.ntoHeroPanels < 1 ||
      checks.ntoMetricCards < 5 ||
      checks.ntoProtocolPanels < 1 ||
      checks.ntoProtocolCards < 8 ||
      checks.ntoProtocolDownloadName !== "orca-transition-orbital-report-protocol.json" ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("nto report protocol") ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("1tdm") ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("singular value decomposition") ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("participation ratio") ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("ntothresh") ||
      !String(checks.ntoProtocolText ?? "").toLowerCase().includes("orca_plot") ||
      checks.ntoStateSvg < 1 ||
      checks.ntoStateMarks < 1 ||
      checks.ntoSelectedMarks < 1 ||
      checks.ntoStateRows < 1 ||
      checks.ntoPairRows < 1 ||
      checks.ntoReadinessCards < 5 ||
      checks.ntoLegendItems < 3 ||
      !checks.ntoPlotText?.includes("orca_plot") ||
      !checks.ntoReadout?.includes("lead") ||
      checks.ntoCsvDownloadName !== "orca-transition-orbitals.csv"
    )
  ) {
    process.exit(76);
  }
  if (checks.hasCasscfPanel && (checks.casscfActiveCards < 5 || checks.casscfActiveRows < 1 || checks.casscfStateOptions < 1 || checks.casscfStateDetailRows < 1 || checks.casscfActiveSvg < 1)) {
    process.exit(5);
  }
  if (
    checks.hasCasscfPanel &&
    (
      checks.casscfGatePanels < 1 ||
      checks.casscfGateCards < 3 ||
      checks.casscfGateEvidenceRows < 8 ||
      checks.casscfGateReportRows < 5 ||
      checks.casscfRoutePanels < 1 ||
      checks.casscfRouteRows < 9 ||
      checks.casscfRouteDownloadName !== "orca-casscf-claim-route-matrix.json" ||
      checks.casscfProtocolPanels < 1 ||
      checks.casscfProtocolCards < 8 ||
      checks.casscfProtocolDownloadName !== "orca-casscf-report-protocol.json" ||
      !checks.casscfGateText?.toLowerCase().includes("multireference interpretation gate") ||
      !checks.casscfGateText?.toLowerCase().includes("active-space") ||
      !checks.casscfGateText?.toLowerCase().includes("noon") ||
      !checks.casscfGateText?.toLowerCase().includes("nevpt2") ||
      !checks.casscfGateText?.toLowerCase().includes("qdpt") ||
      !checks.casscfGateText?.toLowerCase().includes("convergence") ||
      !checks.casscfGateText?.toLowerCase().includes("natural orbital") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("casscf claim-route matrix") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("active-space definition route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("noon balance route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("orbital-character selection route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("convergence and local-minimum route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("state-averaging and root route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("root-character and mixing route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("nevpt2 dynamic-correlation route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("qd-nevpt2 reference-relaxation route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("qdpt/soc magnetic-property route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("density and natural-orbital provenance route") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("forbidden") ||
      !String(checks.casscfRouteText ?? "").toLowerCase().includes("orca parser remains the authority") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("casscf report protocol") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("active-space hypothesis") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("noon") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("nevpt2") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("qdpt") ||
      !String(checks.casscfProtocolText ?? "").toLowerCase().includes("local minimum")
    )
  ) {
    process.exit(54);
  }
  if (
    checks.orbitalCharts > 0 &&
    (
      checks.orbitalScientificPanels < 1 ||
      checks.orbitalGatePanels < 1 ||
      checks.orbitalGateCards < 6 ||
      checks.orbitalProtocolRows < 6 ||
      checks.orbitalProtocolDownloadName !== "orca-orbital-figure-protocol.json" ||
      checks.orbitalRecipeDownloadName !== "orca-orbital-plot-recipe.txt" ||
      checks.orbitalAuditDrawersClosed !== 0 ||
      !String(checks.orbitalScientificText ?? "").toLowerCase().includes("orbital exports") ||
      !checks.orbitalGateText?.toLowerCase().includes("orbital interpretation gate") ||
      (
        !checks.orbitalGateText?.toLowerCase().includes("frontier claim") &&
        !checks.orbitalGateText?.toLowerCase().includes("active/natural-orbital claim")
      ) ||
      !checks.orbitalGateText?.toLowerCase().includes("plot type") ||
      !checks.orbitalGateText?.toLowerCase().includes("operator") ||
      !checks.orbitalGateText?.toLowerCase().includes("gaussian cube") ||
      !checks.orbitalGateText?.toLowerCase().includes("isovalue") ||
      !checks.orbitalGateText?.toLowerCase().includes("grid") ||
      !checks.orbitalGateText?.toLowerCase().includes("not a vertical excitation energy") ||
      checks.orbitalClaimPanels < 1 ||
      checks.orbitalClaimCards < 7 ||
      checks.orbitalClaimDownloadName !== "orca-orbital-claim-language-ledger.json" ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("claim-language ledger") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("safe wording") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("forbidden wording") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("vertical excitation energy") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("source file") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("orca operator") ||
      !String(checks.orbitalClaimText ?? "").toLowerCase().includes("quality/recalculation") ||
      checks.orbitalTargetMatrixPanels < 1 ||
      checks.orbitalTargetRows < 2 ||
      checks.orbitalTargetDownloadName !== "orca-orbital-target-matrix.json" ||
      !String(checks.orbitalTargetMatrixText ?? "").toLowerCase().includes("orbital figure target matrix") ||
      !String(checks.orbitalTargetMatrixText ?? "").toLowerCase().includes("which surfaces should be generated first") ||
      !String(checks.orbitalTargetMatrixText ?? "").toLowerCase().includes("mo") ||
      !String(checks.orbitalTargetMatrixText ?? "").toLowerCase().includes("operator") ||
      !String(checks.orbitalTargetMatrixText ?? "").toLowerCase().includes("isovalue") ||
      checks.orbitalSurfaceHandoffPanels < 1 ||
      checks.orbitalSurfaceHandoffCards < 6 ||
      checks.orbitalSurfaceHandoffDownloadName !== "orca-orbital-viewer-handoff.json" ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("orbital surface viewer handoff") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("orca_plot route") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("mo/natural-orbital cube route") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("phase/isovalue/grid") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("webgl viewer route") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("publication figure route") ||
      !String(checks.orbitalSurfaceHandoffText ?? "").toLowerCase().includes("not a surface") ||
      checks.orbitalDiagnosticCards < 5 ||
      checks.orbitalChannelRows < 1 ||
      checks.orbitalSurfaceChips < 3 ||
      checks.orbitalRecipeBoxes < 1
    )
  ) {
    process.exit(6);
  }
  if (
    checks.vibrationMetricCards !== undefined &&
    (
      checks.vibrationMetricCards < 5 ||
      checks.vibrationInstrumentPanels < 1 ||
      checks.vibrationLegacyDrawerPanels !== 0 ||
      checks.vibrationModeInspectorPanels < 1 ||
      checks.vibrationModeInspectorRows < 8 ||
      checks.vibrationModeContributionRows < 3 ||
      checks.vibrationDisplacementTables < 1 ||
      checks.vibrationDisplacementTableRows < 3 ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("mode inspector") ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("frequency") ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("ir intensity") ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("raman channel") ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("displacement norm") ||
      !String(checks.vibrationModeInspectorText ?? "").toLowerCase().includes("strongest atoms") ||
      !String(checks.vibrationSelectedModeJsonDownloadName ?? "").startsWith("orca-vibration-mode-") ||
      !String(checks.vibrationSelectedModeJsonDownloadName ?? "").endsWith(".json") ||
      !String(checks.vibrationSelectedModeCsvDownloadName ?? "").startsWith("orca-vibration-mode-") ||
      !String(checks.vibrationSelectedModeCsvDownloadName ?? "").endsWith(".csv") ||
      !String(checks.vibrationDisplacementCsvDownloadName ?? "").endsWith("-displacements.csv") ||
      checks.vibrationAllModesCsvDownloadName !== "orca-vibration-all-modes.csv" ||
      checks.vibrationFrequencyScaleControls < 1 ||
      checks.vibrationAnimationSpeedControls < 1 ||
      checks.vibrationAxisControls !== 0 ||
      checks.vibrationReferencePeakControls !== 0 ||
      checks.vibrationNtoTransitionControls !== 0 ||
      checks.vibrationCmoTransitionControls !== 0 ||
      checks.vibrationAlignButtons !== 0 ||
      checks.vibrationSpectrumSvg < 1 ||
      checks.vibrationSpectrumControls < 1 ||
      checks.vibrationSpectrumSignalControls < 1 ||
      !checks.vibrationSpectrumHasRamanOption ||
      checks.vibrationSpectrumControlButtons < 11 ||
      checks.vibrationSpectrumConvolutionControls < 1 ||
      checks.vibrationSpectrumFwhmControls < 1 ||
      checks.vibrationSpectrumShiftControls < 1 ||
      checks.vibrationSpectrumYAxisControls < 1 ||
      checks.vibrationSpectrumRangeControls < 2 ||
      checks.vibrationSpectrumSticksShown !== true ||
      checks.vibrationSpectrumEnvelopeShown !== true ||
      checks.vibrationSticksAfterHide !== 0 ||
      checks.vibrationEnvelopeHidden !== true ||
      checks.vibrationSpectrumSvgDownloadName !== "orca-vibration-ir-spectrum.svg" ||
      checks.vibrationSpectrumPngDownloadName !== "orca-vibration-ir-spectrum.png" ||
      checks.vibrationSpectrumPrintDownloadName !== "orca-vibration-ir-spectrum-publication.png" ||
      checks.vibrationSpectrumCsvDownloadName !== "orca-vibration-ir-spectrum-data.csv" ||
      checks.vibrationSpectrumJsonDownloadName !== "orca-vibration-ir-spectrum-figure-package.json" ||
      checks.vibrationInspectorJsonDownloadName !== "orca-vibrational-inspector-package.json" ||
      checks.vibrationEnvelopeHitTargets < 1 ||
      checks.vibrationBandRows < 1 ||
      checks.vibrationModeSvg < 1 ||
      checks.vibrationSticks < 10 ||
      checks.vibrationModeAnimationControls < 1 ||
      checks.vibrationModeFullViewerControls !== 0 ||
      checks.vibrationModeSvgHeight > 520 ||
      checks.vibrationModeAmplitudeInitial !== "0.4" ||
      checks.vibrationModeVectorScaleControls < 1 ||
      checks.vibrationModeVectorScaleInitial !== "3" ||
      checks.vibrationModeVectorScaleAfterInput !== "4" ||
      checks.vibrationModeVectorsCheckedInitial !== true ||
      checks.vibrationModeLabelsCheckedInitial !== false ||
      checks.vibrationModeBondAnimationCheckedInitial !== true ||
      checks.vibrationModeFitButtons < 1 ||
      checks.vibrationModeResetButtons < 1 ||
      checks.vibrationModeControlsBelowSvg === null ||
      checks.vibrationModeControlsBelowSvg < 0 ||
      checks.vibrationModeControlsBelowSvg > 80 ||
      checks.vibrationModeVectors < 3 ||
      checks.vibrationModeAtomAnimateTransforms < 3 ||
      checks.vibrationModeBondEndpointAnimations < 1 ||
      checks.vibrationModeAnimationState !== "running" ||
      checks.vibrationModeBondAnimationState !== "running" ||
      checks.vibrationModeAnimationVectorCount < 3 ||
      checks.vibrationAnimatedAtoms < 3 ||
      checks.vibrationModeAutoLabels !== 0 ||
      checks.vibrationModeOverlayState !== "shown" ||
      checks.vibrationThermoCards < 3 ||
      checks.vibrationThermoTables < 1 ||
      checks.vibrationThermoTableRows < 3 ||
      checks.vibrationThermoCsvDownloadName !== "orca-vibration-thermochemistry.csv" ||
      checks.vibrationThermoJsonDownloadName !== "orca-vibration-thermochemistry.json" ||
      !checks.vibrationReadout?.includes("Mode") ||
      !checks.vibrationReadout?.toLowerCase().includes("linked to the molecule normal-mode animation") ||
      checks.vibrationSpectrumActiveMode !== checks.vibrationModeViewerActiveMode ||
      !String(checks.vibrationModeViewerText ?? "").toLowerCase().includes("linked from selected spectrum stick") ||
      !checks.vibrationalRamanDerivationImplemented
    )
  ) {
    process.exit(7);
  }
  if (
    checks.isCasscfSample &&
    (
      checks.casscfConvergenceSvg < 1 ||
      checks.casscfNoonPoints < 3 ||
      checks.casscfQualityChips < 4 ||
      checks.casscfCompositionCells < 6 ||
      checks.casscfNevpt2Panels < 1 ||
      checks.casscfNevpt2Dots < 6 ||
      checks.casscfRelativisticPanels < 1 ||
      checks.casscfLevelSvg < 1 ||
      checks.casscfPopulationPassPanels < 1 ||
      checks.casscfPassOptions < 3 ||
      checks.casscfGatePanels < 1 ||
      checks.casscfGateEvidenceRows < 8 ||
      checks.casscfGateReportRows < 5 ||
      checks.casscfRoutePanels < 1 ||
      checks.casscfRouteRows < 9 ||
      checks.casscfRouteDownloadName !== "orca-casscf-claim-route-matrix.json" ||
      checks.casscfProtocolPanels < 1 ||
      checks.casscfProtocolCards < 8 ||
      checks.casscfProtocolDownloadName !== "orca-casscf-report-protocol.json"
    )
  ) {
    process.exit(55);
  }
  if (
    checks.isCasscfSample &&
    checks.eprMetricCards !== undefined &&
    (checks.eprMetricCards < 4 || checks.eprPanels < 3 || checks.eprMatrixCells < 8 || checks.eprGShiftRows < 3)
  ) {
    process.exit(56);
  }
  if (
    checks.eprMetricCards !== undefined &&
    (checks.eprSpinPanels < 1 || checks.eprTermChips < 4 || checks.eprEasySpinBoxes < 1)
  ) {
    process.exit(57);
  }
  if (
    checks.eprMetricCards !== undefined &&
    (
      checks.eprGatePanels < 1 ||
      checks.eprGateCards < 3 ||
      checks.eprEvidenceRows < 7 ||
      checks.eprReportRows < 4 ||
      checks.eprFieldWindowPanels < 1 ||
      checks.eprFieldWindowSvgs < 1 ||
      checks.eprFieldWindowMarkers < 3 ||
      checks.eprFieldWindowCards < 4 ||
      checks.eprFieldWindowRows < 3 ||
      checks.eprFieldWindowDownloadName !== "orca-epr-field-window.json" ||
      !checks.eprFieldWindowText?.toLowerCase().includes("resonance-field window") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("g-only field-axis preview") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("easyspin") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("resfields") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("pepper") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("exp.range") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("centersweep") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("hyperfine") ||
      !checks.eprFieldWindowText?.toLowerCase().includes("zfs") ||
      checks.eprProtocolPanels < 1 ||
      checks.eprProtocolRows < 7 ||
      checks.eprProtocolDownloadName !== "orca-epr-simulation-protocol.json" ||
      checks.eprRoutePanels < 1 ||
      checks.eprRouteRows < 9 ||
      checks.eprRouteDownloadName !== "orca-epr-claim-routes.json" ||
      !checks.eprGateText?.toLowerCase().includes("epr interpretation gate") ||
      !checks.eprGateText?.toLowerCase().includes("spin-hamiltonian") ||
      !checks.eprGateText?.toLowerCase().includes("gauge") ||
      !checks.eprGateText?.toLowerCase().includes("frame") ||
      !checks.eprGateText?.toLowerCase().includes("mhz") ||
      !checks.eprGateText?.toLowerCase().includes("easyspin") ||
      !checks.eprProtocolText?.toLowerCase().includes("epr simulation protocol") ||
      !checks.eprProtocolText?.toLowerCase().includes("spin quantum number") ||
      !checks.eprProtocolText?.toLowerCase().includes("cm-1 -> mhz") ||
      !checks.eprProtocolText?.toLowerCase().includes("x-band field window") ||
      !checks.eprProtocolText?.toLowerCase().includes("g-only centersweep") ||
      !checks.eprProtocolText?.toLowerCase().includes("microwave frequency") ||
      !checks.eprProtocolText?.toLowerCase().includes("field range") ||
      !checks.eprProtocolText?.toLowerCase().includes("line broadening") ||
      !checks.eprProtocolText?.toLowerCase().includes("sample/orientation") ||
      !checks.eprProtocolText?.toLowerCase().includes("export epr protocol") ||
      !checks.eprRouteText?.toLowerCase().includes("epr claim-route matrix") ||
      !checks.eprRouteText?.toLowerCase().includes("spin-hamiltonian parameter route") ||
      !checks.eprRouteText?.toLowerCase().includes("g-shift and gauge route") ||
      !checks.eprRouteText?.toLowerCase().includes("zfs anisotropy route") ||
      !checks.eprRouteText?.toLowerCase().includes("hyperfine isotope route") ||
      !checks.eprRouteText?.toLowerCase().includes("efg/q quadrupole route") ||
      !checks.eprRouteText?.toLowerCase().includes("tensor-frame route") ||
      !checks.eprRouteText?.toLowerCase().includes("resonance-field window route") ||
      !checks.eprRouteText?.toLowerCase().includes("cw spectrum simulation route") ||
      !checks.eprRouteText?.toLowerCase().includes("parser provenance route") ||
      !checks.eprRouteText?.toLowerCase().includes("forbidden") ||
      !checks.eprRouteText?.toLowerCase().includes("orca parser remains the authority") ||
      !checks.eprEasySpinText?.includes("Exp.mwFreq = 9.5") ||
      !checks.eprEasySpinText?.includes("Exp.CenterSweep")
    )
  ) {
    process.exit(58);
  }
  if (
    checks.hasSpectraPanel &&
    !checks.isFrequencySample &&
    (
      checks.spectrumCharts < 1 ||
      checks.electronicSpectraViewerKind !== "master" ||
      checks.spectraActiveSpectralFamily !== "electronic" ||
      checks.spectralDatasetCount < 1 ||
      checks.spectralDatasetInventoryPanels < 1 ||
      checks.spectralDatasetInventoryCompact < 1 ||
      !checks.spectralDatasetInventoryText?.toLowerCase().includes("shared spectral dataset contract") ||
      !checks.spectralDatasetInventoryText?.toLowerCase().includes("parser-backed spectral dataset") ||
      checks.spectraMasterWorkbenchPanels < 1 ||
      checks.spectraMasterInstrumentShell < 1 ||
      checks.spectraMasterCommandBar < 1 ||
      checks.spectraMasterToolbarGeometry?.groupCount !== 6 ||
      checks.spectraMasterToolbarGeometry?.rowCount !== 2 ||
      checks.spectraMasterToolbarGeometry?.hasOverflow ||
      checks.spectraMasterSvg < 1 ||
      checks.spectraMasterMoleculeViews !== 0 ||
      checks.spectraMasterSourceRail < 1 ||
      checks.spectraMasterInspector < 1 ||
      checks.spectraMasterBottomPanels < 1 ||
      checks.spectraMasterTabs < 4 ||
      checks.spectraMasterImportControls < 1 ||
      checks.spectraMasterStyleControls < 10 ||
      !checks.spectraMasterStyleTargets?.includes("Active envelope/sticks") ||
      !checks.spectraMasterStyleTargets?.includes("Comparison envelope/sticks") ||
      !checks.spectraMasterStyleTargets?.includes("Residual curve") ||
      checks.spectraMasterLabelControls < 8 ||
      checks.spectraMasterAnnotationControls < 2 ||
      checks.spectraMasterProcessingControls < 3 ||
      checks.spectraMasterSelectionControls < 1 ||
      checks.spectraMasterExportMenu < 1 ||
      checks.spectraMasterExportGroups < 3 ||
      checks.spectraMasterExportButtons < 16 ||
      !checks.spectraMasterAlertText?.toLowerCase().includes("broadening") ||
      !checks.spectraMasterAxisOptions?.includes("eV") ||
      checks.spectraMasterStickToggle < 1 ||
      checks.spectraMasterStickMarksBefore < 1 ||
      checks.spectraMasterStickMarksAfterHide !== 0 ||
      checks.spectraMasterImportButton < 1 ||
      checks.spectraMasterReportExport < 1 ||
      checks.spectraLegacyDetails < 1 ||
      checks.spectraLegacyDetailsOpenInitial !== 0 ||
      checks.electronicSpectraFrequencyScaleControls !== 0 ||
      checks.electronicSpectraAnimationSpeedControls !== 0 ||
      checks.spectrumControls < 9 ||
      checks.spectrumCurves < 1 ||
      checks.spectrumSensitivityToggle < 1 ||
      checks.spectrumSensitivityCurves < 2 ||
      checks.spectrumBandMarkers < 1 ||
      checks.spectrumBandLabels < 1 ||
      checks.spectrumTransitionRows < 3 ||
      checks.spectrumPeakRows < 1 ||
      checks.spectrumBandRows < 1 ||
      checks.spectrumBandContributorRows < 1 ||
      checks.spectrumTransitionLabels < 1 ||
      !checks.spectrumTransitionLabelText?.toLowerCase().includes("state") ||
      checks.spectrumAssignmentCutoffControls < 2 ||
      checks.spectrumTransitionSortButtons < 7 ||
      !checks.spectrumTransitionHeaderText?.toLowerCase().includes("canonical assignment") ||
      !checks.spectrumTransitionHeaderText?.toLowerCase().includes("nto assignment") ||
      !checks.spectrumTransitionHeaderText?.toLowerCase().includes("cmo/nbo assignment") ||
      !checks.spectrumTransitionSortActive?.toLowerCase().includes("cmo/nbo") ||
      checks.spectrumSensitivityPanels < 1 ||
      checks.spectrumSensitivityRows < 5 ||
      !checks.spectrumSensitivityText?.toLowerCase().includes("broadening sensitivity") ||
      !checks.spectrumSensitivityText?.toLowerCase().includes("current model") ||
      !checks.spectrumSensitivityText?.toLowerCase().includes("narrower fwhm") ||
      !checks.spectrumSensitivityText?.toLowerCase().includes("lorentzian") ||
      checks.spectrumBandAuditPanels < 1 ||
      checks.spectrumBandAuditRows < 1 ||
      !checks.spectrumBandAuditText?.toLowerCase().includes("band audit") ||
      !checks.spectrumBandAuditText?.toLowerCase().includes("apparent fwhm") ||
      !checks.spectrumBandAuditText?.toLowerCase().includes("integrated area") ||
      !checks.spectrumBandAuditText?.toLowerCase().includes("leading contributor") ||
      checks.spectrumPlotTextHasEllipsis ||
      checks.spectrumBandPanelHasEllipsis ||
      checks.spectrumSelectedBandCards < 1 ||
      !checks.spectrumSelectedBandText?.toLowerCase().includes("band") ||
      !checks.spectrumSelectedBandText?.toLowerCase().includes("state") ||
      (checks.spectrumBandLabels > 0 && !checks.spectrumBandClickReadout?.toLowerCase().includes("contributors")) ||
      checks.spectrumTablePreviewPanels < 1 ||
      checks.spectrumTablePreviewDefaultRows !== 25 ||
      !checks.spectrumTablePreviewRowOptions?.some((option) => option.toLowerCase().includes("all")) ||
      checks.spectrumTablePreviewAllRows <= checks.spectrumTablePreviewDefaultRows ||
      !checks.spectrumTablePreviewNote?.includes(`Showing ${checks.spectrumTablePreviewAllRows} of`) ||
      checks.spectrumAlignButton < 1 ||
      checks.spectrumDiagnosticsPanels < 1 ||
      !checks.spectrumDiagnosticsBelowPlot ||
      checks.spectrumWheelScroll?.controls?.moved !== true ||
      checks.spectrumWheelScroll?.chart?.moved !== true ||
      checks.spectrumWheelScroll?.diagnostics?.moved !== true ||
      !(
        checks.spectraContractText?.toLowerCase().includes("vertical electronic transitions") ||
        checks.spectraContractText?.toLowerCase().includes("vertical transitions")
      ) ||
      !checks.spectraContractText?.toLowerCase().includes("fwhm") ||
      !checks.spectraContractText?.toLowerCase().includes("envelope") ||
      !checks.spectraContractText?.toLowerCase().includes("not an experimental spectrum") ||
      checks.spectraContextReferences < 1 ||
      (!checks.isFrequencySample && checks.spectrumFirstAssignment === "no assignment") ||
      !checks.spectrumReadout?.includes("assignment cutoff") ||
      checks.spectrumBandCsvDownloadName !== "orca-spectrum-band-audit.csv" ||
      checks.spectrumSvgDownloadName !== "orca-spectrum-workbench.svg" ||
      checks.spectrumPngDownloadName !== "orca-spectrum-workbench.png" ||
      checks.spectrumPrintPngDownloadName !== "orca-spectrum-workbench-publication.png" ||
      checks.spectrumPlotCsvDownloadName !== "orca-spectrum-plot-data.csv" ||
      checks.spectrumFigureJsonDownloadName !== "orca-spectrum-figure-package.json" ||
      checks.spectrumZoomControls < 3 ||
      checks.spectrumResponsive.controlOverflow > 2 ||
      checks.spectrumResponsive.toggleOverflow > 2 ||
      checks.spectrumResponsive.svgOverflow > 2 ||
      checks.spectrumResponsive.contractOverflow > 2 ||
      checks.spectrumResponsive.workspaceOverflow > 2 ||
      checks.spectrumResponsive.workbenchOverflow > 2 ||
      checks.spectrumResponsive.chartHeight < 520
    )
  ) {
    process.exit(6);
  }
  if (
    checks.orbitalWindowReadout !== undefined &&
    (
      checks.orbitalWindowDefault !== "7" ||
      checks.orbitalWindowMin !== "1" ||
      checks.orbitalWindowValue !== "1" ||
      !checks.orbitalWindowReadout.match(/(frontier|active-space) orbital/)
    )
  ) {
    process.exit(60);
  }
  if (
    checks.orbitalCharts > 0 &&
    (
      !checks.orbitalMinimalReadout.match(/Showing [0-9]+ (frontier|active-space) orbital/) ||
      checks.orbitalDenseLabelMinGap < 18 ||
      checks.orbitalMetricCards < 4 ||
      !checks.orbitalSvgDownloadName?.endsWith("orca-frontier-orbitals.svg") ||
      checks.orbitalOccupationDots !== 0 ||
      checks.orbitalNoFractionalText !== 0 ||
      checks.orbitalLegendMaxHeight > 90
    )
  ) {
    process.exit(60);
  }
  if (
    checks.orbitalCharts === 0 &&
    (
      checks.orbitalEmptyStates < 1 ||
      !checks.orbitalWindowReadout.match(/Showing 0 (frontier|active-space) orbital/)
    )
  ) {
    process.exit(60);
  }
  if (
    checks.hasNboPanel &&
    checks.nboRichWorkspace > 0 &&
    (
      checks.nboHeroPanels < 1 ||
      checks.nboGatePanels < 1 ||
      checks.nboGateCards < 3 ||
      checks.nboEvidenceRows < 6 ||
      checks.nboReportRows < 4 ||
      checks.nboClaimPanels < 1 ||
      checks.nboClaimCards < 8 ||
      checks.nboClaimDownloadName !== "orca-nbo-claim-language-ledger.json" ||
      checks.nboRoutePanels < 1 ||
      checks.nboRouteRows < 6 ||
      checks.nboRouteDownloadName !== "orca-nbo-claim-route-matrix.json" ||
      checks.nboProtocolPanels < 1 ||
      checks.nboProtocolCards < 8 ||
      checks.nboProtocolDownloadName !== "orca-nbo-report-protocol.json" ||
      !String(checks.nboGateText ?? "").toLowerCase().includes("nbo interpretation gate") ||
      !String(checks.nboGateText ?? "").toLowerCase().includes("localized wavefunction model") ||
      !String(checks.nboGateText ?? "").toLowerCase().includes("npa") ||
      !String(checks.nboGateText ?? "").toLowerCase().includes("e(2)") ||
      !String(checks.nboGateText ?? "").toLowerCase().includes("not an observable") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("claim-language ledger") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("safe wording") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("forbidden wording") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("localized lewis model") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("not a bond energy") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("npa charge") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("e(2)") ||
      !String(checks.nboClaimText ?? "").toLowerCase().includes("surface/archive handoff") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("nbo claim-route matrix") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("npa natural charge route") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("lewis/localized bonding route") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("donor-acceptor e(2) route") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("cmo/nbo frontier bridge route") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("surface/archive figure route") ||
      !String(checks.nboRouteText ?? "").toLowerCase().includes("selected density/block route") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("nbo report protocol") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("selected nbo block") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("localized bonding model") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("lewis / non-lewis occupancy") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("npa charge context") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("donor-acceptor e(2)") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("cmo/nbo bridge") ||
      !String(checks.nboProtocolText ?? "").toLowerCase().includes("surface/archive handoff") ||
      checks.nboMetricCards < 5 ||
      checks.nboMapSvgs < 1 ||
      checks.nboClassCards < 3 ||
      checks.nboChargeRows < 3 ||
      checks.nboInteractionPanels < 1 ||
      (
        checks.nboCmoRows < 3 &&
        !String(checks.nboCmoText ?? "").toLowerCase().includes("cmo/nbo projection not printed")
      ) ||
      (
        checks.nboCmoRows >= 3 &&
        (!checks.nboCmoUsesGreekOrbitalLabels || checks.nboCmoUsesRawAsciiOrbitalLabels)
      ) ||
      checks.nboReadinessCards < 5 ||
      checks.nboRecipeBoxes < 1 ||
      checks.nboTablePreviews < 1 ||
      !checks.nboProjectionOptions.includes("xy") ||
      !checks.nboMapReadout?.includes("localized NBO")
    )
  ) {
    process.exit(72);
  }
  if (
    checks.bondRows !== undefined &&
    (
      checks.geometrySummaryCards < 4 ||
      checks.moleculePrimaryLayout < 1 ||
      checks.moleculeScienceDetails !== 0 ||
      checks.moleculeScienceDetailsOpen !== 0 ||
      checks.moleculeLayerReadoutCount !== 0 ||
      checks.moleculeLayerReadoutCountAfterRender !== 0 ||
      checks.moleculePostCanvasReadoutCount !== 0 ||
      !checks.moleculeLayout?.commandDockBeforeSvg ||
      !checks.moleculeLayout?.shellContainsControls ||
      !checks.moleculeLayout?.shellContainsQuickActions ||
      !checks.moleculeLayout?.shellContainsInspector ||
      !checks.moleculeLayout?.inspectorInsideControls ||
      !checks.moleculeLayout?.controlsBeforeSvg ||
      !checks.moleculeLayout?.postCanvasReadoutsRemoved ||
      !checks.moleculeLayout?.viewerBeforeGeometryLedger ||
      !checks.moleculeLayout?.commandDockOutsideSvg ||
      checks.moleculeLayout?.commandDockSvgOverlapArea > 1 ||
      !checks.moleculeLayout?.atomCirclesBelowCommandDock ||
      !checks.moleculeLayout?.triadBelowCommandDock ||
      !checks.moleculeLayout?.triadInsideCanvas ||
      checks.moleculeLayout?.commandDockToSvgPx === null ||
      checks.moleculeLayout?.commandDockToSvgPx < 4 ||
      checks.moleculeLayout?.commandDockToSvgPx > 80 ||
      checks.moleculeLayout?.controlsToSvgPx === null ||
      checks.moleculeLayout?.controlsToSvgPx < 4 ||
      checks.moleculeLayout?.controlsToSvgPx > 160 ||
      checks.moleculeLayout?.svgTopDeltaFromPanelPx === null ||
      checks.moleculeLayout?.svgTopDeltaFromPanelPx > 240 ||
      JSON.stringify(checks.moleculeControlMenus) !== JSON.stringify(["View", "Appearance", "Properties", "Labels", "Bonds", "Measure", "Inspect", "Export"]) ||
      checks.moleculeMenuControlPlacement?.representation !== true ||
      checks.moleculeMenuControlPlacement?.atomicRadius !== true ||
      checks.moleculeMenuControlPlacement?.labels !== true ||
      checks.moleculeMenuControlPlacement?.quickSelectCount !== 0 ||
      checks.moleculeInitialInspectedAtoms !== 0 ||
      !checks.moleculeInitialInspectorText?.toLowerCase().includes("no atom is selected") ||
      JSON.stringify(checks.moleculeQuickActions) !== JSON.stringify(["Rotate", "Pan", "Fit"]) ||
      checks.moleculeFactStripItems < 7 ||
      !checks.moleculeFactStripText?.includes("Formula") ||
      !checks.moleculeFactStripText?.includes("Atoms") ||
      !checks.moleculeFactStripText?.includes("Bonds") ||
      !checks.moleculeFactStripText?.includes("e-") ||
      !checks.moleculeFactStripText?.includes("Mult") ||
      checks.moleculeAxesInitial !== "true" ||
      checks.moleculeAxesToggle < 1 ||
      checks.moleculeAxesAfterToggleOff !== "false" ||
      checks.moleculeAxesAfterToggleOn !== "true" ||
      checks.moleculeRingsToggle < 1 ||
      (checks.moleculeAromaticRingCount > 0 && checks.moleculeRingsToggleEnabled !== true) ||
      (checks.moleculeAromaticRingCount > 0 && checks.moleculeAromaticRingCirclesInitial !== 0) ||
      (checks.moleculeAromaticRingCount > 0 && checks.moleculeAromaticRingCirclesAfterToggle < 1) ||
      (checks.moleculeAromaticRingCount > 0 && checks.moleculeAromaticRingsDataAfterToggle !== "true") ||
      (checks.moleculeAromaticRingCount > 0 && !String(checks.moleculeAromaticRingTransformAfterToggle ?? "").startsWith("rotate(")) ||
      checks.moleculeBackgroundInitial !== "light" ||
      checks.moleculeBackgroundControl < 1 ||
      checks.moleculeBackgroundAfterDark !== "dark" ||
      checks.moleculeBackgroundAfterTransparent !== "transparent" ||
      checks.moleculeBackgroundAfterRestore !== "light" ||
      (
        checks.moleculeDipoleDarkOverlay > 0 &&
        (
          Number.parseFloat(checks.moleculeDipoleDarkStyle?.halo?.opacity ?? "1") > 0.5 ||
          !/rgb\(\s*252,\s*231,\s*243\s*\)|#fce7f3/i.test(checks.moleculeDipoleDarkStyle?.label?.fill ?? "") ||
          !/rgb\(\s*15,\s*23,\s*42\s*\)|#0f172a/i.test(checks.moleculeDipoleDarkStyle?.label?.stroke ?? "")
        )
      ) ||
      checks.moleculeControlHorizontalOverflow > 0 ||
      checks.moleculeQuickActionHorizontalOverflow > 0 ||
      checks.moleculeBondMenuLayout?.panelWithinDockX !== true ||
      checks.moleculeBondMenuLayout?.panelWithinShellX !== true ||
      checks.moleculeBondMenuLayout?.panelWithinViewportX !== true ||
      checks.moleculeBondMenuLayout?.panelWithinViewportY !== true ||
      checks.moleculeBondMenuLayout?.panelUsesNoSideShift !== true ||
      checks.moleculeBondMenuLayout?.panelPosition !== "absolute" ||
      !["auto", "scroll"].includes(checks.moleculeBondMenuLayout?.panelOverflowY) ||
      checks.moleculeBondMenuLayout?.panelWidth <= 0 ||
      checks.moleculeBondMenuLayout?.panelWidth > 391 ||
      checks.moleculeBondMenuLayout?.panelHeight > 561 ||
      checks.moleculeBondMenuLayout?.panelOverflowX > 1 ||
      checks.moleculeBondMenuLayout?.quickActionsOverflowX > 0 ||
      checks.moleculeBondMenuLayout?.documentOverflowX > 0 ||
      Math.abs((checks.moleculeBondMenuLayout?.dockHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.dockHeight ?? 0)) > 1 ||
      Math.abs((checks.moleculeBondMenuLayout?.svgTop ?? 9999) - (checks.moleculeCanvasBeforeMenus?.svgTop ?? 0)) > 1 ||
      Math.abs((checks.moleculeBondMenuLayout?.svgHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.svgHeight ?? 0)) > 1 ||
      Math.abs((checks.moleculeBondMenuLayout?.shellHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.shellHeight ?? 0)) > 1 ||
      checks.moleculeInspectMenuLayout?.inspectorPresent !== true ||
      checks.moleculeInspectMenuLayout?.legendPresent !== true ||
      checks.moleculeInspectMenuLayout?.panelWithinDockX !== true ||
      checks.moleculeInspectMenuLayout?.panelWithinShellX !== true ||
      checks.moleculeInspectMenuLayout?.panelWithinViewportX !== true ||
      checks.moleculeInspectMenuLayout?.panelWithinViewportY !== true ||
      checks.moleculeInspectMenuLayout?.panelPosition !== "absolute" ||
      !["auto", "scroll"].includes(checks.moleculeInspectMenuLayout?.panelOverflowY) ||
      checks.moleculeInspectMenuLayout?.panelWidth <= 0 ||
      checks.moleculeInspectMenuLayout?.panelWidth > 481 ||
      checks.moleculeInspectMenuLayout?.panelHeight > 561 ||
      checks.moleculeInspectMenuLayout?.panelOverflowX > 1 ||
      checks.moleculeInspectMenuLayout?.documentOverflowX > 0 ||
      Math.abs((checks.moleculeInspectMenuLayout?.dockHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.dockHeight ?? 0)) > 1 ||
      Math.abs((checks.moleculeInspectMenuLayout?.svgTop ?? 9999) - (checks.moleculeCanvasBeforeMenus?.svgTop ?? 0)) > 1 ||
      Math.abs((checks.moleculeInspectMenuLayout?.svgHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.svgHeight ?? 0)) > 1 ||
      Math.abs((checks.moleculeInspectMenuLayout?.shellHeight ?? 9999) - (checks.moleculeCanvasBeforeMenus?.shellHeight ?? 0)) > 1 ||
      checks.moleculeSvg < 1 ||
      checks.moleculeAtoms < 3 ||
      checks.moleculeBonds < 1 ||
      checks.moleculeBondGroups < 1 ||
      checks.moleculeGeometryDepthSort !== "atoms-bonds" ||
      checks.moleculeGeometryDepthOrder?.itemCount !== checks.moleculeAtoms + checks.moleculeBondGroups ||
      checks.moleculeGeometryDepthOrder?.hasBondAfterAtom !== true ||
      checks.moleculeGeometryDepthOrder?.allDepthsFinite !== true ||
      checks.moleculeGeometryDepthOrder?.sortedAscending !== true ||
      checks.moleculeAtomCores !== checks.moleculeAtoms ||
      checks.moleculeAtomOcclusions !== checks.moleculeAtoms ||
      checks.moleculeAtomCoreOpacityValues?.some((value) =>
        value.attrOpacity !== "1" ||
        value.cssOpacity !== "1" ||
        value.cssFillOpacity !== "1"
      ) ||
      checks.moleculeAtomOcclusionOpacityValues?.some((value) =>
        value.attrOpacity !== "1" ||
        value.attrFillOpacity !== "1" ||
        value.cssOpacity !== "1" ||
        value.cssFillOpacity !== "1" ||
        !["none", "rgba(0, 0, 0, 0)"].includes(value.stroke)
      ) ||
      checks.moleculeAtomHighlights !== checks.moleculeAtoms ||
      checks.moleculeAtomDepthShadows !== checks.moleculeAtoms ||
      checks.moleculeAtomRimShades !== checks.moleculeAtoms ||
      checks.moleculeAtomCoreMaxStrokeWidth === null ||
      checks.moleculeAtomCoreMaxStrokeWidth > 2.05 ||
      checks.moleculeBondHalos < checks.moleculeBonds ||
      checks.moleculeBondHighlights < checks.moleculeBonds ||
      checks.moleculeBondDepthShadows < checks.moleculeBonds ||
      checks.moleculeOrientationAxes < 3 ||
      checks.moleculeOrientationShafts < 3 ||
      checks.moleculeOrientationHeads < 3 ||
      checks.moleculeOrientationHighlights < 3 ||
      checks.moleculeOrientationOrigin < 1 ||
      !["X", "Y", "Z"].every((axis) => checks.moleculeOrientationLabels?.includes(axis)) ||
      checks.moleculeOrientationReadout < 1 ||
      !checks.moleculeOrientationReadoutText?.toLowerCase().includes("right / up / toward-viewer") ||
      !checks.moleculeOrientationReadoutText?.includes("X") ||
      !checks.moleculeOrientationReadoutText?.includes("Y") ||
      !checks.moleculeOrientationReadoutText?.includes("Z") ||
      checks.moleculeDipoleOverlay < 1 ||
      checks.moleculeDipoleHead < 1 ||
      checks.moleculeDipoleShadow < 1 ||
      checks.moleculeDipoleShaft < 1 ||
      checks.moleculeDipoleTailCross < 1 ||
      !checks.moleculeDipoleLabel?.includes("\u03bc") ||
      checks.moleculeDepthCueControl < 1 ||
      checks.moleculeDepthCueValue !== "balanced" ||
      !["soft", "balanced", "strong"].every((value) => checks.moleculeDepthCueOptions?.includes(value)) ||
      checks.moleculeDipoleScaleControl < 1 ||
      checks.moleculeDipoleScaleEnabled !== true ||
      checks.moleculeDipoleScaleInitial !== "0.55" ||
      checks.moleculeDipoleScaleAfter !== "1.4" ||
      checks.moleculeDipoleScaleChanged !== true ||
      checks.moleculeLabelsButton < 1 ||
      checks.moleculeLabelsButtonPressedAfter !== "true" ||
      checks.moleculeMenuLabelsToggle < 1 ||
      checks.moleculeMenuLabelsTogglePressedInitial !== "true" ||
      checks.moleculeMenuLabelsTogglePressedAfterOff !== "false" ||
      checks.moleculeLabelsStateAfterMenuOff !== "false" ||
      checks.moleculeMenuLabelsTogglePressedAfterOn !== "true" ||
      checks.moleculeLabelsStateAfterMenuOn !== "true" ||
      checks.moleculeLabelAmountControl < 1 ||
      checks.moleculeLabelAmountInitial !== "1" ||
      checks.moleculeSmartPositionButton < 1 ||
      checks.moleculeLabelAmountAfterSmart !== "1" ||
      checks.moleculeLabelAmountAfter !== "1.6" ||
      checks.moleculeLabelSizeControl < 1 ||
      checks.moleculeLabelSizeInitial !== "1" ||
      checks.moleculeLabelSizeAfter !== "1.25" ||
      checks.moleculeLabelColorModeControl < 1 ||
      checks.moleculeLabelColorModeAfter !== "light" ||
      checks.moleculePropertyLabelsControl < 1 ||
      checks.moleculeLabelPropertyControl < 1 ||
      !checks.moleculeLabelPropertyOptions?.some((option) => option.toLowerCase().includes("active atom color property")) ||
      (
        (checks.moleculeLabelPropertyOptions?.length ?? 0) > 1 &&
        checks.moleculeLabelPropertyAfterSelect === checks.moleculeLabelPropertyInitial
      ) ||
      checks.moleculeHidePropertyLabelsButton < 1 ||
      checks.moleculePropertyLabelsTogglePressedInitial !== "true" ||
      checks.moleculePropertyLabelsModeAfterHide !== "none" ||
      checks.moleculeShowPropertyLabelsButton < 1 ||
      checks.moleculePropertyLabelsModeAfterShow !== "active" ||
      checks.moleculePropertyLabelsModeAfter !== "selected" ||
      checks.moleculePropertyLabelsSelectedAtomMode !== "selected-atom" ||
      checks.moleculeSelectedAfterClick !== 1 ||
      checks.moleculeSelectedAtomOnlyPropertyLabels !== 1 ||
      checks.moleculeSelectedAfterSecondClick !== 0 ||
      checks.moleculeLabelCssVars?.scale !== "1.25" ||
      checks.moleculeLabelCssVars?.fill !== "#f8fafc" ||
      checks.moleculeLabelCssVars?.stroke !== "#101827" ||
      (
        checks.moleculeLabelPropertyRows > 1 &&
        (checks.moleculeLabelPropertyChecked < 2 || checks.moleculePropertyStackedLabelCount < 1)
      ) ||
      !(
        checks.moleculeDipoleText?.includes("positive tail") ||
        checks.moleculeDipoleText?.includes("μ")
      ) ||
      checks.moleculeSvgDownloadName !== "orca-molecule-structure.svg" ||
      checks.moleculePngDownloadName !== "orca-molecule-structure.png" ||
      !checks.moleculePngScaleOptions?.includes("8") ||
      checks.moleculePngScaleValue !== "6" ||
      !checks.moleculePngBackgroundOptions?.includes("transparent") ||
      checks.moleculePngBackgroundValue !== "white" ||
      checks.moleculePngScaleAfterSelect !== "8" ||
      checks.moleculePngBackgroundAfterSelect !== "transparent" ||
      checks.moleculePublicationPngDownloadName !== "orca-molecule-publication-8x-transparent.png" ||
      checks.moleculeStandaloneDownloadName !== "orca-molecule-viewer.html" ||
      checks.moleculeStandaloneHtmlHasEmbeddedSvg !== true ||
      checks.moleculeStandaloneInteractiveHtml !== true ||
      checks.moleculeRemovedProtocolPanels !== 0 ||
      checks.moleculeRepresentationInitial !== "ball-stick" ||
      checks.moleculeQuickRepresentationControls < 1 ||
      checks.moleculeQuickRepresentationValue !== "ball-stick" ||
      !["ball-stick", "licorice", "spacefill"].every((value) => checks.moleculeRepresentationOptions?.includes(value)) ||
      checks.moleculeQuickRadiusControls < 1 ||
      checks.moleculeQuickRadiusValue !== "auto" ||
      !["auto", "covalent", "vdw"].every((value) => checks.moleculeRadiusOptions?.includes(value)) ||
      checks.moleculeRadiusInitial !== "auto" ||
      checks.moleculeRadiusDataInitial !== "auto" ||
      checks.moleculeEffectiveRadiusDataInitial !== "covalent" ||
      checks.moleculeRadiusAfterVdw !== "vdw" ||
      checks.moleculeRadiusDataAfterVdw !== "vdw" ||
      checks.moleculeEffectiveRadiusDataAfterVdw !== "vdw" ||
      !checks.moleculeVdwRadii?.some((radius, index) => radius > checks.moleculeBallStickRadii?.[index]) ||
      checks.moleculeRadiusAfterQuickCovalent !== "covalent" ||
      !checks.moleculeCovalentRadii?.every((radius, index) => Math.abs(radius - checks.moleculeBallStickRadii?.[index]) < 0.01) ||
      checks.moleculeRadiusAfterQuickAuto !== "auto" ||
      !checks.moleculeLicoriceRadii?.some((radius, index) => radius < checks.moleculeBallStickRadii?.[index]) ||
      !checks.moleculeSpacefillRadii?.some((radius, index) => radius > checks.moleculeBallStickRadii?.[index]) ||
      checks.moleculeAtomFills.includes("#8b5cf6") ||
      !["cpk", "classic-cpk", "jmol", "pubchem"].every((value) => checks.moleculeElementColorOptions?.includes(value)) ||
      checks.moleculeElementColorValue !== "cpk" ||
      checks.moleculeElementLegend < 1 ||
      !checks.moleculeElementLegendText?.toLowerCase().includes("element palette") ||
      !checks.moleculeElementLegendText?.includes("CPK") ||
      !checks.moleculePubChemAtomFills?.includes("#2f3338") ||
      checks.moleculePropertyOptions?.length < 1 ||
      checks.moleculeBondOrderSourceOptions?.length < 1 ||
      !checks.moleculeBondOrderSourceValue ||
      checks.moleculeBondOrderCutoffValue !== "0.05" ||
      checks.moleculeBondOrderCutoffEnabled !== true ||
      !["clean", "multiplicity"].every((value) => checks.moleculeBondDrawingOptions?.includes(value)) ||
      checks.moleculeBondDrawingInitial !== "multiplicity" ||
      checks.moleculeBondDrawingDataInitial !== "multiplicity" ||
      checks.moleculeBondSegmentsInitial < checks.moleculeBondSegmentsClean ||
      (checks.moleculeHasSchematicBondClass && checks.moleculeBondSegmentsInitial <= checks.moleculeBondSegmentsClean) ||
      (checks.moleculeHasAromaticBondClass && checks.moleculeAromaticOffsetsInitial < 1) ||
      checks.moleculeBondDrawingAfterClean !== "clean" ||
      checks.moleculeBondDrawingDataAfterClean !== "clean" ||
      checks.moleculeAromaticOffsetsClean !== 0 ||
      checks.moleculeBondDrawingAfterSelect !== "multiplicity" ||
      checks.moleculeBondDrawingDataAfterSelect !== "multiplicity" ||
      checks.moleculeBondSegmentsMultiplicity < checks.moleculeBondSegmentsClean ||
      (checks.moleculeHasSchematicBondClass && checks.moleculeBondSegmentsMultiplicity <= checks.moleculeBondSegmentsClean) ||
      (checks.moleculeHasAromaticBondClass && checks.moleculeAromaticOffsetsMultiplicity < 1) ||
      checks.moleculeBondDrawingAfterReset !== "multiplicity" ||
      checks.moleculeZoomValue !== "1" ||
      checks.moleculeZoomAfterInput !== "1.25" ||
      Math.abs(Number(checks.moleculeZoomDataAfterInput) - 1.25) > 0.001 ||
      checks.moleculeFocusButton < 1 ||
      checks.moleculeFocusMode < 1 ||
      !checks.moleculeFocusedViewBox?.includes("1360") ||
      (
        checks.moleculePropertyOptions?.length >= 2 &&
        checks.moleculePropertyValue === "element"
      ) ||
      (
        checks.moleculePropertyOptions?.length >= 2 &&
        (
          checks.moleculePropertyLegend < 1 ||
          checks.moleculeInlinePropertyScale < 1 ||
          !checks.moleculeInlinePropertyScaleText?.toLowerCase().includes("atoms") ||
          checks.moleculeScaleToggle < 1 ||
          checks.moleculeScaleToggleEnabled !== true ||
          checks.moleculePropertyScaleAfterToggleOff !== "hidden" ||
          checks.moleculePropertyScaleAfterToggleOn !== "shown" ||
          checks.moleculePropertyLabels < 1 ||
          checks.moleculePropertyLabelLeaders < 1 ||
          checks.moleculeLabelLayout?.dockOverlaps > 0 ||
          checks.moleculeLabelLayout?.triadOverlaps > 0 ||
          checks.moleculeLabelLayout?.atomOverlaps > 0 ||
          !checks.moleculePropertyReadout?.toLowerCase().includes("atom") ||
          !checks.moleculePropertyPaletteOptions?.includes("blue-orange") ||
          !checks.moleculePropertyPaletteOptions?.includes("rgb-classic") ||
          !checks.moleculePropertyPaletteOptionLabels?.includes("classic RGB") ||
          !checks.moleculePropertyPaletteOptionLabels?.includes("absolute red heat") ||
          checks.moleculePropertyPaletteDisabledInitial !== true ||
          checks.moleculePropertyPaletteDisabledAfterProperty !== false ||
          checks.moleculeRgbPaletteValue !== "rgb-classic" ||
          !checks.moleculeRgbPaletteGradient?.includes("22, 163, 74") ||
          checks.moleculePropertyPaletteValue !== "blue-orange" ||
          !checks.moleculePropertyReadout?.toLowerCase().includes("blue-orange") ||
          !checks.moleculePropertyPaletteScaleBackground?.includes("234, 88, 12") ||
          Number(checks.moleculeWheelZoom) <= 1 ||
          Number(checks.moleculeWheelZoomDataAfter) <= 1 ||
          checks.moleculePanMode !== "pan" ||
          !checks.moleculePanAfterDrag ||
          checks.moleculePanAfterDrag === checks.moleculePanBeforeDrag ||
          checks.moleculePanAfterDrag === "0.0,0.0" ||
          checks.moleculeRightButtonPanEnabled !== "true" ||
          checks.moleculeRightButtonPanStart !== "capture" ||
          !checks.moleculeRightPanAfterFirstMove ||
          checks.moleculeRightPanAfterFirstMove === checks.moleculeRightPanBeforeDrag ||
          !checks.moleculeRightPanAfterDrag ||
          checks.moleculeRightPanAfterDrag === checks.moleculeRightPanBeforeDrag ||
          Math.abs((checks.moleculeRotationYAfterRightPan ?? 0) - (checks.moleculeRotationYBeforeRightPan ?? 0)) > 0.00001 ||
          checks.moleculePropertyStandaloneDownloadName !== "orca-molecule-viewer.html" ||
          !checks.moleculePropertyStandaloneHtmlHasGradientLegend ||
          !checks.moleculePropertyStandaloneHtmlHasPalette
        )
      ) ||
      checks.moleculeAtomInspectorPanels < 1 ||
      checks.moleculeAtomInspectorCards < 4 ||
      checks.moleculeAtomNeighborRows < 2 ||
      checks.moleculeInspectedAtoms < 1 ||
      checks.moleculeLocalEnvPanels < 1 ||
      checks.moleculeLocalEnvCards < 4 ||
      checks.moleculeLocalEnvRows < 2 ||
      checks.moleculeLocalEnvRings < 2 ||
      !checks.moleculeAtomInspectorText?.toLowerCase().includes("selected atom inspector") ||
      !checks.moleculeAtomInspectorText?.toLowerCase().includes("active property") ||
      !checks.moleculeAtomInspectorText?.toLowerCase().includes("bond-order neighborhood") ||
      !checks.moleculeAtomInspectorText?.toLowerCase().includes("parser row") ||
      !checks.moleculeLocalEnvText?.toLowerCase().includes("local environment audit") ||
      !checks.moleculeLocalEnvText?.toLowerCase().includes("coordination shell") ||
      !checks.moleculeLocalEnvText?.toLowerCase().includes("property contrast") ||
      !checks.moleculeLocalEnvText?.toLowerCase().includes("scheme-qualified use") ||
      (
        checks.moleculePropertyOptions?.length >= 2 &&
        checks.moleculeAtomFillsWithProperty?.length < 2
      ) ||
      !checks.moleculeProjectionOptions.includes("free") ||
      checks.moleculeRotateButtonActivatesFree !== "free" ||
      checks.moleculeProjectionValue !== "free" ||
      checks.moleculeAtomsAfterFreeRotation !== checks.moleculeAtoms ||
      checks.moleculeRotationModeAfterDrag !== "free" ||
      !(checks.moleculeRotationYAfterRightDrag > checks.moleculeRotationYBeforeDrag) ||
      (
        checks.moleculeAromaticRingCount > 0 &&
        (
          !String(checks.moleculeAromaticRingTransformAfterFreeRotation ?? "").startsWith("rotate(") ||
          checks.moleculeAromaticRingTransformAfterFreeRotation === checks.moleculeAromaticRingTransformAfterToggle
        )
      ) ||
      checks.moleculeCameraZoomScaleCoherent !== true ||
      checks.moleculeViewPresetButtons < 6 ||
      checks.moleculeAtomsAfterViewPreset !== checks.moleculeAtoms ||
      checks.moleculeAtomsAfterRoll !== checks.moleculeAtoms ||
      checks.moleculeMeasureInitiallyChecked !== false ||
      checks.moleculeMeasureSelectInitiallyEnabled !== false ||
      checks.moleculeClearPicksInitiallyEnabled !== false ||
      checks.moleculeClearMeasurementsInitiallyEnabled !== false ||
      checks.moleculeMeasurementLabelsButtonBeforeUse < 1 ||
      checks.moleculeMeasurementLabelsPressedForUse !== "false" ||
      checks.moleculeMeasureEnabledBeforeUse !== false ||
      checks.moleculeMeasurementValuesToggle < 1 ||
      checks.moleculeMeasurementValueColorControl < 1 ||
      (
        checks.moleculeAtoms >= 4 &&
        (
          checks.moleculeDistanceOverlay < 1 ||
          !checks.moleculeDistanceLabel?.includes("Å") ||
          checks.moleculeAngleOverlay < 1 ||
          checks.moleculeDistanceOverlayAfterAngle < 1 ||
          checks.moleculeDistanceOverlayAfterDuplicatePick !== checks.moleculeDistanceOverlay ||
          new Set(checks.moleculeDistanceMeasurementKeysAfterDuplicatePick ?? []).size !== (checks.moleculeDistanceMeasurementKeysAfterDuplicatePick ?? []).length ||
          !checks.moleculeAngleLabel?.includes("°") ||
          !/(?:rgb\(\s*190,\s*18,\s*60\s*\)|#be123c)/i.test(checks.moleculeAngleLabelStyle?.fill ?? "") ||
          Number.parseFloat(checks.moleculeAngleLabelStyle?.fontSize ?? "0") < 14 ||
          Number.parseFloat(checks.moleculeAngleLabelStyle?.fontSize ?? "0") > 15 ||
          checks.moleculeAngleLabelAtomOverlapPx2 === null ||
          checks.moleculeAngleLabelAtomOverlapPx2 > 1 ||
          checks.moleculeMeasurementLabelsAfterLowDensity !== 1 ||
          checks.moleculeMeasurementLabelsAfterRestoredDensity < 2 ||
          checks.moleculeMeasurementLabelsAfterLabelsOff < 2 ||
          checks.moleculeMeasurementOverlaysAfterLabelsOff < 2 ||
          checks.moleculeMeasurementLabelsAfterLabelsOn < 2 ||
          checks.moleculeMeasurementValuesToggleCheckedBeforeOff !== true ||
          checks.moleculeMeasurementLabelsAfterValuesOff !== 0 ||
          checks.moleculeMeasurementOverlaysAfterValuesOff < 2 ||
          checks.moleculeMeasurementLabelsAfterValuesOn < 2 ||
          checks.moleculeDihedralOverlay < 1 ||
          checks.moleculeMeasurementCountBeforeClear < 3 ||
          !checks.moleculeDihedralLabel?.includes("°") ||
          checks.moleculeClearPicksEnabledAfterComplete !== false ||
          checks.moleculeMeasurementAfterClear !== 0
        )
      ) ||
      checks.moleculeBondOrderToggle < 1 ||
      checks.moleculeBondOrderValueToggle < 1 ||
      checks.moleculeBondOrderValueColorControl < 1 ||
      checks.moleculeBondThicknessControl < 1 ||
      checks.moleculeBondOrderLabelsInitial !== 0 ||
      checks.moleculeBondOrderLabelsBeforeValueToggle !== 0 ||
      checks.moleculeBondOrderValueToggleCheckedInitial !== false ||
      checks.moleculeBondOrderValueColorEnabledInitial !== false ||
      checks.moleculeBondThicknessInitial !== "1" ||
      checks.moleculeBondThicknessChanged !== true ||
      checks.moleculeBondClassControls < 1 ||
      !["single", "double", "triple", "weak", "aromatic", "metal", "inferred", "intermol"].every((label) =>
        checks.moleculeBondClassLabels?.some((item) => item.toLowerCase().includes(label))
      ) ||
      checks.moleculeBondClassGlyphs?.length < 1 ||
      checks.moleculeBondOpacityRange?.min === null ||
      checks.moleculeBondOpacityRange?.min < 0.6 ||
      (
        checks.moleculeHasAromaticBondClass &&
        checks.moleculeBondStrokeByClass?.["molecule-bond-order-aromatic"] !== checks.moleculeBondStrokeByClass?.["molecule-bond-order-single"]
      ) ||
      checks.moleculeInteractionToggle < 1 ||
      checks.moleculeDipoleToggle < 1 ||
      checks.moleculeDipoleToggleEnabled !== true ||
      checks.moleculeDipoleAfterToggleOff !== 0 ||
      checks.moleculeDipoleAfterToggleOn < 1 ||
      (
        checks.moleculeBondWidthsWithOrders?.length > 1 &&
        (
          checks.moleculeBondOrderLabels < 1 ||
          checks.moleculeBondOrderLabels > 140 ||
          !/^\s*\d+\.\d{3}\s*$/.test(checks.moleculeBondOrderLabelText ?? "") ||
          checks.moleculeBondOrderLabelTextsSample?.some((text) => /[A-Za-z]/.test(text)) ||
          !/(?:rgb\(\s*15,\s*118,\s*110\s*\)|#0f766e)/i.test(checks.moleculeBondOrderLabelStyle?.fill ?? "") ||
          checks.moleculeBondOrderLabelsAfterBondOrdersOff !== 0 ||
          checks.moleculeBondOrderLabelsAfterValueOff !== 0 ||
          checks.moleculeBondOrderLabelsAfterValueOn < 1
        )
      ) ||
      (
        checks.moleculeBondOrderLabels > 1 &&
        checks.moleculeBondLabelLeaders < 1
      ) ||
      (
        checks.moleculeBondWidthsWithOrders?.length > 1 &&
        checks.moleculeBondWidthsWithoutOrders?.length < 2
      ) ||
      checks.moleculeInteractionsAfterToggleOff !== 0 ||
      checks.moleculeInteractionsAfterToggleOn !== checks.moleculeInteractionsBeforeToggle ||
      checks.hideHydrogenToggle < 1 ||
      checks.hideCarbonHydrogenToggle < 1 ||
      checks.publicationRenderPanel < 1 ||
      checks.publicationBondOrdersToggle < 1 ||
      checks.publicationInteractionsToggle < 1 ||
      checks.moleculeAtomsAfterHideH > checks.moleculeAtoms ||
      checks.moleculeAtomsAfterHideCH > checks.moleculeAtoms
    )
  ) {
    process.exit(61);
  }
  if (
    checks.hasBondingPanel &&
    (
      checks.bondingHeroPanels < 1 ||
      checks.bondingMetricCards < 5 ||
      checks.bondingGatePanels < 1 ||
      checks.bondingGateCards < 3 ||
      checks.bondingGateEvidenceRows < 8 ||
      checks.bondingGateReportRows < 5 ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("bond-order interpretation gate") ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("source definition") ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("threshold contract") ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("geometry/distance context") ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("cross-source spread") ||
      !String(checks.bondingGateText ?? "").toLowerCase().includes("not observables") ||
      checks.bondingProtocolPanels < 1 ||
      checks.bondingProtocolCards < 8 ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("bond-order report protocol") ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("source-qualified bonding report") ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("threshold/cutoff") ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("geometry/distance context") ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("network/matrix scope") ||
      !String(checks.bondingProtocolText ?? "").toLowerCase().includes("cross-source spread") ||
      checks.bondingNetworkSvgs < 1 ||
      checks.bondingSharedSceneSource !== "orca-workbench-molecule-viewer" ||
      checks.bondingSharedSceneType !== "bond-order-map" ||
      checks.bondingSharedSceneBonds < 5 ||
      checks.bondingSharedSceneParserBonds < 5 ||
      checks.bondingBondSegments < 5 ||
      checks.bondingAtoms < 5 ||
      checks.bondingBondValueLabels < 1 ||
      checks.bondingLegacyEdges !== 0 ||
      checks.bondingRepresentationControls < 1 ||
      checks.bondingRepresentationInitial !== "ball-stick" ||
      !["ball-stick", "licorice", "spacefill"].every((value) => checks.bondingRepresentationOptions?.includes(value)) ||
      checks.bondingRadiusControls < 1 ||
      checks.bondingRadiusInitial !== "auto" ||
      !["auto", "covalent", "vdw"].every((value) => checks.bondingRadiusOptions?.includes(value)) ||
      checks.bondingRadiusDataInitial !== "auto" ||
      checks.bondingEffectiveRadiusDataInitial !== "covalent" ||
      checks.bondingRadiusAfterVdw !== "vdw" ||
      checks.bondingEffectiveRadiusAfterVdw !== "vdw" ||
      checks.bondingRingControl < 1 ||
      (checks.bondingAromaticRingCount > 0 && checks.bondingRingOverlays < 1) ||
      checks.bondingValueControl < 1 ||
      checks.bondingValuesDataInitial !== "true" ||
      checks.bondingValuesDataAfterOff !== "false" ||
      checks.bondingBondValueLabelsAfterOff !== 0 ||
      checks.bondingSourceCards < 1 ||
      checks.bondingMatrixCells < 25 ||
      checks.bondingValenceRows < 3 ||
      checks.bondingSensitivityPanels < 1 ||
      checks.bondingSensitivityCards < 3 ||
      !String(checks.bondingSensitivityText ?? "").toLowerCase().includes("definition sensitivity ledger") ||
      !String(checks.bondingSensitivityText ?? "").toLowerCase().includes("overlap") ||
      !String(checks.bondingSensitivityText ?? "").toLowerCase().includes("correlation") ||
      !String(checks.bondingSensitivityText ?? "").toLowerCase().includes("rms") ||
      !String(checks.bondingSensitivityText ?? "").toLowerCase().includes("threshold flips") ||
      checks.bondingPreviewRows < 5 ||
      !checks.bondingProjectionOptions.includes("xy") ||
      !checks.bondingReadout?.includes("bond-order pair") ||
      checks.bondingProtocolDownloadName !== "orca-bond-order-report-protocol.json" ||
      checks.bondingSensitivityDownloadName !== "orca-bond-order-definition-sensitivity.json" ||
      !checks.bondingCsvDownloadName.endsWith(".csv")
    )
  ) {
    process.exit(73);
  }
  if (
    checks.hasChargesPanel &&
    (
      checks.chargeSpinHeroPanels < 1 ||
      checks.chargeSpinMetricCards < 5 ||
      checks.chargeSpinMapSvgs < 1 ||
      checks.chargeSpinAtoms < 5 ||
      checks.chargeSpinSourceCards < Math.min(3, checks.chargeSpinSchemeOptions?.length || 3) ||
      checks.chargeSpinDecisionPanels < 1 ||
      checks.chargeSpinDecisionCards < 6 ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("scheme decision matrix") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("chemical charge") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("electrostatic-potential") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("density/stockholder") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("ao population") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("local spin") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("not observables") ||
      !checks.chargeSpinDecisionText?.toLowerCase().includes("spin-density surface") ||
      checks.chargeSpinGuardrailPanels < 1 ||
      checks.chargeSpinGuardrailCards < 4 ||
      !checks.chargeSpinGuardrailText?.toLowerCase().includes("scheme-qualified report") ||
      !checks.chargeSpinGuardrailText?.toLowerCase().includes("balance check") ||
      checks.chargeSpinClaimLedgerPanels < 1 ||
      checks.chargeSpinClaimLedgerCards < 6 ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("claim ledger") ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("scheme family") ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("non-observable status") ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("balance check") ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("cross-scheme evidence") ||
      !checks.chargeSpinClaimLedgerText?.toLowerCase().includes("surface handoff") ||
      checks.chargeSpinSurfaceBridgePanels < 1 ||
      checks.chargeSpinSurfaceBridgeCards < 6 ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("surface/density bridge") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("atom overlay route") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("esp surface route") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("spin-density surface route") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("density/stockholder route") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("npa/nbo orbital route") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("formal oxidation-state boundary") ||
      !checks.chargeSpinSurfaceBridgeText?.toLowerCase().includes("not an esp surface") ||
      checks.chargeSpinSurfaceBridgeDownloadName !== "orca-charge-spin-surface-bridge.json" ||
      checks.chargeSpinProtocolPanels < 1 ||
      checks.chargeSpinProtocolCards < 8 ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("scheme-qualified population report") ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("scheme family") ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("not observables") ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("cross-scheme disagreement") ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("fragment/group accounting") ||
      !checks.chargeSpinProtocolText?.toLowerCase().includes("local spin caveat") ||
      checks.chargeSpinPartitionPanels < 1 ||
      checks.chargeSpinPartitionCards < 4 ||
      checks.chargeSpinPartitionRows < 2 ||
      !checks.chargeSpinPartitionText?.toLowerCase().includes("fragment/group partition audit") ||
      !checks.chargeSpinPartitionText?.toLowerCase().includes("element groups") ||
      !checks.chargeSpinPartitionText?.toLowerCase().includes("connectivity components") ||
      !checks.chargeSpinPartitionText?.toLowerCase().includes("net closure") ||
      !checks.chargeSpinPartitionText?.toLowerCase().includes("not an explicit orca fragment") ||
      checks.chargeSpinGroupCsvDownloadName !== "orca-charge-spin-group-partition.csv" ||
      checks.chargeSpinDecisionDownloadName !== "orca-charge-spin-scheme-decision-matrix.json" ||
      checks.chargeSpinProtocolDownloadName !== "orca-charge-spin-report-protocol.json" ||
      checks.chargeSpinConsensusRows < 3 ||
      checks.chargeSpinUncertaintyPanels < 1 ||
      checks.chargeSpinUncertaintyRows < 3 ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("scheme uncertainty ledger") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("pairwise") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("correlations") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("rank stability") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("rms") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("mean absolute") ||
      !checks.chargeSpinUncertaintyText?.toLowerCase().includes("sign flips") ||
      checks.chargeSpinUncertaintyDownloadName !== "orca-charge-spin-uncertainty-ledger.json" ||
      checks.chargeSpinLocalPanels < 1 ||
      checks.chargeSpinPreviewRows < 5 ||
      !checks.chargeSpinPropertyOptions.includes("charge") ||
      !checks.chargeSpinSchemeOptions.some((text) => /NPA|Mulliken|Loewdin|CHELPG/.test(text)) ||
      checks.chargeSpinRepresentationControls < 1 ||
      checks.chargeSpinRepresentationInitial !== "ball-stick" ||
      !["ball-stick", "licorice", "spacefill"].every((value) => checks.chargeSpinRepresentationOptions?.includes(value)) ||
      checks.chargeSpinRadiusControls < 1 ||
      checks.chargeSpinRadiusInitial !== "auto" ||
      !["auto", "covalent", "vdw"].every((value) => checks.chargeSpinRadiusOptions?.includes(value)) ||
      checks.chargeSpinSharedSceneSource !== "orca-workbench-molecule-viewer" ||
      checks.chargeSpinRadiusDataInitial !== "auto" ||
      checks.chargeSpinEffectiveRadiusDataInitial !== "covalent" ||
      checks.chargeSpinRadiusAfterVdw !== "vdw" ||
      checks.chargeSpinEffectiveRadiusAfterVdw !== "vdw" ||
      checks.chargeSpinRingControl < 1 ||
      (checks.chargeSpinAromaticRingCount > 0 && checks.chargeSpinRingOverlays < 1) ||
      !checks.chargeSpinReadout?.includes("net") ||
      !checks.chargeSpinCsvDownloadName.endsWith(".csv")
    )
  ) {
    process.exit(74);
  }
  if (
    checks.populationRows !== undefined &&
    (
      checks.populationRows < 3 ||
      checks.populationExplorerHero < 1 ||
      checks.populationExplorerMetrics < 6 ||
      checks.populationControlPanel < 1 ||
      checks.populationControlPlacement?.viewerBeforeControls !== true ||
      checks.populationControlPlacement?.controlsBeforeFieldMap !== true ||
      Math.abs(checks.populationControlPlacement?.fieldTopAfterControlsPx ?? 999) > 40 ||
      checks.populationMoleculePanel < 1 ||
      checks.populationMoleculeMaps < 1 ||
      checks.populationSharedSceneSource !== "orca-workbench-molecule-viewer" ||
      checks.populationSharedSceneType !== "full-molecule-viewer" ||
      checks.populationMappedAtoms < 3 ||
      checks.populationPropertyScale < 1 ||
      checks.populationBondOrdersInitial !== "false" ||
      checks.populationBondOrderLabelsInitial !== "false" ||
      checks.populationAtomPropertyInitial === "element" ||
      checks.populationAtomPropertyAfterElement !== "element" ||
      checks.populationPropertyScaleAfterElement !== 0 ||
      checks.populationMappedAtomsAfterElement !== 0 ||
      checks.populationPropertyLabelsAfterElement !== 0 ||
      checks.populationAtomPropertyAfterRestore !== checks.populationAtomPropertyInitial ||
      checks.populationPropertyScaleAfterRestore < 1 ||
      checks.populationMoleculeLabelsInBounds !== true ||
      checks.populationBoundaryPanel !== 0 ||
      checks.populationBoundaryTextPresent !== 0 ||
      checks.populationFieldMapPanels < 1 ||
      checks.populationFieldMapSvgs < 1 ||
      checks.populationFieldMapModeInitial !== "value" ||
      checks.populationFieldMapLayoutInitial !== "viewer" ||
      checks.populationFieldMapPaletteInitial !== "charge" ||
      checks.populationFieldCells < 20 ||
      checks.populationFieldAtoms < 3 ||
      checks.populationFieldMapLabelModeInitial !== "auto" ||
      checks.populationFieldMapLabelCountInitial < 1 ||
      checks.populationMapLayoutControl < 1 ||
      checks.populationMapPaletteControl < 1 ||
      checks.populationMapLabelControl < 1 ||
      checks.populationMapLabelCountControl < 1 ||
      checks.populationFieldMapLabelCountAfterLimit > 3 ||
      checks.populationFieldMapLabelModeAfterNone !== "none" ||
      checks.populationFieldMapLabelCountAfterNone !== 0 ||
      checks.populationFieldMapLabelModeAfterSelected !== "selected" ||
      checks.populationFieldMapLabelCountAfterSelected !== 1 ||
      checks.populationFieldMapLabelModeAfterPin !== "pinned" ||
      checks.populationFieldMapPinnedLabelCountAfterPin !== 1 ||
      checks.populationFieldMapPinnedLabelCountAfterClear !== 0 ||
      checks.populationMapPaletteInitialValue !== "auto" ||
      checks.populationFieldMapPaletteAfterClassicEsp !== "classic-esp" ||
      !String(checks.populationMapPaletteSwatchClassicEsp ?? "").includes("rgb") ||
      !["rdkit", "viewer"].includes(checks.populationFieldMapLayoutAfterRdkit) ||
      checks.populationFieldMapPaletteAfterRdkit !== "classic-esp" ||
      !checks.populationMapLayoutStatusText ||
      !["skeletal", "viewer"].includes(checks.populationFieldMapLayoutAfterSkeletal) ||
      !checks.populationMapSkeletalStatusText ||
      (checks.populationFieldMapLayoutAfterSkeletal === "skeletal" && checks.populationSkeletalContourLayers < 1) ||
      (checks.populationFieldMapLayoutAfterSkeletal === "skeletal" && checks.populationSkeletalContourRings < 8) ||
      (checks.populationFieldMapLayoutAfterSkeletal === "skeletal" && checks.populationSkeletalAtomSymbols < 1) ||
      checks.populationFieldLabelsInBounds !== true ||
      checks.populationMapHideHydrogenControl < 1 ||
      checks.populationMapHideCarbonHydrogenControl < 1 ||
      checks.populationFieldMapHideHydrogens !== "true" ||
      checks.populationFieldHiddenAtomsAfterHideH < 1 ||
      checks.populationFieldAtomsAfterHideH >= checks.populationFieldAtoms ||
      checks.populationFieldMapHideCarbonHydrogens !== "true" ||
      checks.populationFieldHiddenAtomsAfterHideCH < 1 ||
      checks.populationFieldAtomsAfterHideCH >= checks.populationFieldAtoms ||
      checks.populationMapModeControl < 1 ||
      checks.populationFieldMapModeAfterSpread !== "spread" ||
      checks.populationFieldCellsAfterSpread < 20 ||
      checks.populationFieldMapModeAfterDelta !== "delta" ||
      checks.populationAtomTablePanels < 1 ||
      checks.populationAtomTableRows < 3 ||
      checks.populationSelectedFieldAtoms < 1 ||
      checks.populationSelectedAtomSummary < 1 ||
      checks.populationHistogramPanels < 1 ||
      checks.populationHistogramBars < 5 ||
      checks.populationPairwisePanels < 1 ||
      checks.populationPairwiseRows < 1 ||
      checks.populationScatterPanels < 1 ||
      checks.populationScatterPoints < 3 ||
      checks.populationHeatmapPanels < 1 ||
      checks.populationGroupPanels < 1 ||
      checks.populationGroupRows < 1 ||
      checks.populationRelationshipPanels < 1 ||
      checks.populationExportPanels < 1 ||
      checks.populationManifestDownloadName !== "orca-population-analysis-workbench.json"
    )
  ) {
    process.exit(62);
  }
  if (
    checks.densityAnalysisCards !== undefined &&
    (
      checks.densityAnalysisCards < 4 ||
      checks.densityProtocolPanels < 1 ||
      checks.densityProtocolCards < 8 ||
      checks.densityProtocolDownloadName !== "orca-density-visualization-protocol.json" ||
      !checks.densityProtocolText?.toLowerCase().includes("density visualization protocol") ||
      !checks.densityProtocolText?.toLowerCase().includes("density provenance") ||
      !checks.densityProtocolText?.toLowerCase().includes("cube/grid readiness") ||
      !checks.densityProtocolText?.toLowerCase().includes("electron-density surface") ||
      !checks.densityProtocolText?.toLowerCase().includes("spin-density surface") ||
      !checks.densityProtocolText?.toLowerCase().includes("esp mapped surface") ||
      !checks.densityProtocolText?.toLowerCase().includes("dipole/vector linkage") ||
      !checks.densityProtocolText?.toLowerCase().includes("population pass linkage") ||
      !checks.densityProtocolText?.toLowerCase().includes("plot recipe") ||
      checks.densityRoutePanels < 1 ||
      checks.densityRouteCards < 6 ||
      checks.densityRouteDownloadName !== "orca-density-claim-route-matrix.json" ||
      !checks.densityRouteText?.toLowerCase().includes("density claim-route matrix") ||
      !checks.densityRouteText?.toLowerCase().includes("electron-density surface route") ||
      !checks.densityRouteText?.toLowerCase().includes("spin-density surface route") ||
      !checks.densityRouteText?.toLowerCase().includes("esp mapped surface route") ||
      !checks.densityRouteText?.toLowerCase().includes("density-difference route") ||
      !checks.densityRouteText?.toLowerCase().includes("method-qualified density route") ||
      !checks.densityRouteText?.toLowerCase().includes("population-link route") ||
      !checks.densityRouteText?.toLowerCase().includes("atom-color map is not a density") ||
      !checks.densityRouteText?.toLowerCase().includes("compatible grid") ||
      checks.densitySurfacePanels < 1 ||
      !checks.densitySurfaceText?.includes("Spatial density rendering is not available in this panel") ||
      checks.densitySourceOptions < 1 ||
      checks.densitySelectedSource !== checks.densityDisplayedSource ||
      checks.densityLinkedFilesDownloadName !== "orca-density-linked-files.json" ||
      !checks.densityLinkedFilesMatchSources ||
      checks.densityArtifactCards < 5 ||
      checks.densityVolumePreviews !== 0 ||
      (checks.densityReadyArtifactCards ?? 0) < 1 ||
      (checks.densityWarnArtifactCards ?? 0) < 1 ||
      (checks.densityDipoleCards ?? 0) + (checks.densityPassRows ?? 0) + (checks.densitySidecarCards ?? 0) < 1 ||
      ((checks.densityDipoleCards ?? 0) > 0 && ((checks.densityDipoleVectorSvgs ?? 0) < 1 || (checks.densityDipoleVectors ?? 0) < 1))
    )
  ) {
    process.exit(64);
  }
  const optimizationHasAnimatedTrajectory =
    checks.optimizationPlaybackSliders > 0 &&
    checks.optimizationPlaybackCycleSelects > 0 &&
    checks.optimizationPlaybackMoleculeSvg > 0;
  const optimizationHasPlaybackEmptyState = String(checks.optimizationPlaybackReadout ?? "")
    .toLowerCase()
    .includes("animation needs at least two parsed optimization geometries");
  if (
    checks.isOptimizationSample &&
    (
      checks.optimizationHeroPanels < 1 ||
      checks.optimizationControlPanels < 1 ||
      checks.optimizationMetricCards < 6 ||
      checks.optimizationCharts < 1 ||
      checks.optimizationTrajectoryPoints < 2 ||
      checks.optimizationSelectedPoints < 1 ||
      checks.optimizationRatioBars < 2 ||
      checks.optimizationPlaybackPanels < 1 ||
      (!optimizationHasAnimatedTrajectory && !optimizationHasPlaybackEmptyState) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationPlaybackState !== "running") ||
      (optimizationHasAnimatedTrajectory && !String(checks.optimizationPlaybackMoleculeClass ?? "").includes("molecule-representation-licorice")) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationPlaybackLabelsChecked !== false) ||
      (optimizationHasAnimatedTrajectory && !String(checks.optimizationPlaybackReadout ?? "").toLowerCase().includes("interpolated coordinates")) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationStructureMoleculeSvg > 0) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonPanels < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonVisualControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonCycleSelects < 3) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonColorInputs < 3) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonOpacityControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonProjectionControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonDragModeControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonZoomControls < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonZoomButtons < 2) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonHydrogenControls < 2) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonExportButtons < 3) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonVisualControlsBelowSvg !== true) ||
      (optimizationHasAnimatedTrajectory && String(checks.optimizationComparisonFirstColor ?? "").toLowerCase() !== "#9333ea") ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonSharedEngine !== 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonSvg < 1) ||
      (optimizationHasAnimatedTrajectory && Number(checks.optimizationComparisonZoomAfterButton ?? 0) <= Number(checks.optimizationComparisonZoomBefore ?? 0)) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonHiddenAtomsAfterHideH < 1) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonVisibleAtomsAfterHideH >= checks.optimizationComparisonVisibleAtomsBeforeHide) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonSvgDownloadName !== "orca-optimization-comparison.svg") ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonCsvDownloadName !== "orca-optimization-comparison.csv") ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonPngDownloadName !== "orca-optimization-comparison.png") ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonRotationChanged !== true) ||
      (optimizationHasAnimatedTrajectory && checks.optimizationComparisonProjectionAfterDrag !== "free") ||
      (optimizationHasAnimatedTrajectory && checks.optimizationOverlayStates < 3) ||
      (optimizationHasAnimatedTrajectory && !String(checks.optimizationComparisonReadout ?? "").toLowerCase().includes("energy drop")) ||
      (optimizationHasAnimatedTrajectory && !String(checks.optimizationComparisonReadout ?? "").toLowerCase().includes("largest bond-distance changes")) ||
      checks.optimizationGatePanels < 1 ||
      checks.optimizationGateCards < 3 ||
      checks.optimizationGateEvidenceRows < 8 ||
      checks.optimizationGateReportRows < 5 ||
      checks.optimizationStationaryPanels < 1 ||
      checks.optimizationStationaryCards < 6 ||
      checks.optimizationRoutePanels < 1 ||
      checks.optimizationRouteRows < 6 ||
      checks.optimizationRouteDownloadName !== "orca-optimization-claim-routes.json" ||
      checks.optimizationProtocolPanels < 1 ||
      checks.optimizationProtocolCards < 8 ||
      checks.optimizationProtocolDownloadName !== "orca-geometry-optimization-protocol.json" ||
      !checks.optimizationGateText?.toLowerCase().includes("optimization interpretation gate") ||
      !checks.optimizationGateText?.toLowerCase().includes("convergence criteria") ||
      !checks.optimizationGateText?.toLowerCase().includes("criterion contract") ||
      !checks.optimizationGateText?.toLowerCase().includes("worst residual") ||
      !checks.optimizationGateText?.toLowerCase().includes("optimizer protocol") ||
      !checks.optimizationGateText?.toLowerCase().includes("frequency follow-up") ||
      !checks.optimizationGateText?.toLowerCase().includes("hessian/frequency") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("stationary-point claim ledger") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("convergence boundary") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("criterion residuals") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("hessian/frequency classification") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("ts mode relevance") ||
      !checks.optimizationStationaryText?.toLowerCase().includes("downstream reuse") ||
      !checks.optimizationRouteText?.toLowerCase().includes("optimization claim-route matrix") ||
      !checks.optimizationRouteText?.toLowerCase().includes("converged-geometry route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("criterion-contract route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("minimum-classification route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("transition-state route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("optimizer/hessian provenance route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("downstream-reuse route") ||
      !checks.optimizationRouteText?.toLowerCase().includes("forbidden") ||
      !checks.optimizationRouteText?.toLowerCase().includes("orca parser remains the authority") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("optimization protocol") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("convergence criteria") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("criterion contract") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("worst residual") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("optimizer protocol") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("selected-cycle geometry") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("trajectory handoff") ||
      !checks.optimizationProtocolText?.toLowerCase().includes("frequency/hessian follow-up") ||
      checks.optimizationCriterionCards < 4 ||
      checks.optimizationStructurePanels < 1 ||
      !checks.optimizationReadout?.includes("optimization cycle")
    )
  ) {
    process.exit(68);
  }
  if (
    checks.conformerMetricCards !== undefined &&
    (
      checks.conformerMetricCards < 4 ||
      checks.conformerCharts < 1 ||
      checks.conformerControlPanels < 1 ||
      checks.conformerGatePanels < 1 ||
      checks.conformerGateCards < 3 ||
      checks.conformerGateEvidenceRows < 8 ||
      checks.conformerGateReportRows < 5 ||
      checks.conformerProtocolPanels < 1 ||
      checks.conformerProtocolCards < 8 ||
      checks.conformerProtocolDownloadName !== "orca-goat-ensemble-protocol.json" ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("conformer interpretation gate") ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("boltzmann") ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("global minimum") ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("coverage") ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("sidecar") ||
      !String(checks.conformerGateText ?? "").toLowerCase().includes("refinement") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("goat ensemble protocol") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("global-minimum signal") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("energy window") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("degeneracy") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("boltzmann weighting") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("cumulative coverage") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("retained/excluded subset") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("sconf/gconf") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("sidecar structures") ||
      !String(checks.conformerProtocolText ?? "").toLowerCase().includes("target-level refinement") ||
      checks.conformerDecisionCards < 4 ||
      checks.conformerCoverageRows < 3 ||
      checks.conformerAuditRows < 1 ||
      checks.conformerStructureChips < 1 ||
      checks.conformerRankedRows < 3 ||
      checks.conformerSelectedRows < 1 ||
      checks.conformerRetainedSticks < 1 ||
      checks.conformerExcludedSticks < 1
    )
  ) {
    process.exit(65);
  }
  if (
    checks.scanMetricCards !== undefined &&
    (
      checks.scanMetricCards < 4 ||
      checks.scanCharts < 1 ||
      checks.scanControlPanels < 1 ||
      checks.scanGatePanels < 1 ||
      checks.scanGateCards < 3 ||
      checks.scanGateEvidenceRows < 8 ||
      checks.scanGateReportRows < 5 ||
      checks.scanProtocolPanels < 1 ||
      checks.scanProtocolCards < 8 ||
      checks.scanProtocolDownloadName !== "orca-surface-scan-protocol.json" ||
      !String(checks.scanGateText ?? "").toLowerCase().includes("surface-scan interpretation gate") ||
      !String(checks.scanGateText ?? "").toLowerCase().includes("coordinate definition") ||
      !String(checks.scanGateText ?? "").toLowerCase().includes("actual energy") ||
      !String(checks.scanGateText ?? "").toLowerCase().includes("transition-state") ||
      !String(checks.scanGateText ?? "").toLowerCase().includes("sidecar") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("surface-scan protocol") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("relaxed-scan contract") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("coordinate definition") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("actual energy profile") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("scf diagnostic surface") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("endpoint/interior extrema") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("direction/order risk") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("sidecar provenance") ||
      !String(checks.scanProtocolText ?? "").toLowerCase().includes("ts/frequency follow-up") ||
      checks.scanCoordinateCards < 1 ||
      checks.scanDecisionCards < 4 ||
      checks.scanStructurePanels < 1 ||
      checks.scanStructureMoleculeSvg < 1 ||
      checks.scanSidecars < 3 ||
      checks.scanStepRows < 3 ||
      checks.scanSelectedPoints < 1 ||
      checks.scanExtremaPoints < 2
    )
  ) {
    process.exit(66);
  }
  if (
    checks.ccMetricCards !== undefined &&
    (
      checks.ccMetricCards < 4 ||
      checks.ccGatePanels < 1 ||
      checks.ccGateCards < 3 ||
      checks.ccGateEvidenceRows < 8 ||
      checks.ccGateReportRows < 5 ||
      checks.ccProtocolPanels < 1 ||
      checks.ccProtocolCards < 9 ||
      checks.ccProtocolDownloadName !== "orca-coupled-cluster-report-protocol.json" ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("coupled-cluster interpretation gate") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("reference") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("t1") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("triples") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("dlpno") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("eom/steom") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("root") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("active-character threshold") ||
      !String(checks.ccGateText ?? "").toLowerCase().includes("transition") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("coupled-cluster report protocol") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("reference determinant") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("basis") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("t1") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("s diagnostic") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("triples") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("dlpno") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("eom/steom") ||
      !String(checks.ccProtocolText ?? "").toLowerCase().includes("transition evidence") ||
      checks.ccCharts < 1 ||
      checks.ccAmplitudeRows < 1
    )
  ) {
    process.exit(67);
  }
  if (
    (checks.isEomSample || checks.isSteomSample) &&
    (
      checks.ccEomPanels < 1 ||
      checks.ccEomRootCharts < 1 ||
      checks.ccEomRootPoints < 1 ||
      checks.ccEomSelectedRootPoints < 1 ||
      checks.ccEomActiveCards < 3 ||
      checks.ccEomRootRows < 1 ||
      checks.ccEomBlockCards < 1 ||
      !String(checks.ccGateText ?? "").toLowerCase().includes(checks.isSteomSample ? "steom" : "eom/steom") ||
      (checks.isSteomSample && !String(checks.ccGateText ?? "").toLowerCase().match(/(98% standard steom|96% dlpno-steom)/)) ||
      (checks.isSteomSample && checks.ccEomNtoRows < 1)
    )
  ) {
    process.exit(70);
  }
  if (checks.stateCharts !== undefined && checks.stateCharts < 1 && checks.stateFallbacks < 1) {
    process.exit(63);
  }
  if (checks.stateCharts > 0 && checks.stateDots < 1) {
    process.exit(63);
  }
  const brokenToolFirstLayouts = Object.entries(checks)
    .filter(([key, value]) =>
      key.endsWith("ToolFirstLayout") &&
      value &&
      (!value.drawerClosed || !value.toolBeforeDrawer)
    )
    .map(([key, value]) => ({ key, value }));
  if (brokenToolFirstLayouts.length) {
    console.error(JSON.stringify({ brokenToolFirstLayouts }, null, 2));
    process.exit(82);
  }
  if (
    checks.isTddftSample &&
    (
      checks.excitedHeroPanels < 1 ||
      checks.excitedGatePanels < 1 ||
      checks.excitedGateCards < 3 ||
      checks.excitedEvidenceRows < 7 ||
      checks.excitedReportRows < 4 ||
      checks.excitedProtocolPanels < 1 ||
      checks.excitedProtocolCards < 8 ||
      checks.excitedProtocolDownloadName !== "orca-excited-state-report-protocol.json" ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("excited-state interpretation gate") ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("vertical") ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("oscillator") ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("transition-moment") ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("nto") ||
      !String(checks.excitedGateText ?? "").toLowerCase().includes("not fluorescence yield") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("excited-state report protocol") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("selected root") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("oscillator / transition moment") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("dominant transitions") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("nto compactness") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("root-order risk") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("spectrum linkage") ||
      !String(checks.excitedProtocolText ?? "").toLowerCase().includes("photophysics boundary") ||
      checks.excitedControlPanels < 1 ||
      checks.excitedReadoutCards < 4 ||
      checks.excitedStateMarks < 5 ||
      checks.excitedSelectedMarks < 1 ||
      checks.excitedBrightMarks < 1 ||
      checks.excitedTransitionRows < 1 ||
      checks.excitedNtoRows < 1 ||
      checks.excitedTrajectoryPanels < 1
    )
  ) {
    process.exit(69);
  }
  if (checks.summaryFields < 1 || checks.tableDatasetCount < 1 || checks.richTableRows < 1 || checks.rawChars < 100 || checks.rawChars > 300000 || checks.rawPreviewNotes < 1) {
    process.exit(7);
  }
  if (
    checks.manifestModuleCount < 26 ||
    checks.manifestContractCount !== checks.manifestModuleCount ||
    checks.manifestPriorityCount !== checks.manifestModuleCount ||
    checks.manifestSourceCount !== checks.manifestModuleCount ||
    checks.presentationProfileCount !== checks.manifestModuleCount ||
    checks.presentationQuestionCount !== checks.manifestModuleCount ||
    checks.presentationViewCount !== checks.manifestModuleCount ||
    checks.presentationAuditCount !== checks.manifestModuleCount ||
    checks.presentationCautionCount !== checks.manifestModuleCount ||
    checks.presentationEvidenceCount !== checks.manifestModuleCount ||
    !checks.spectroscopyFamilyArchitectureDocumented ||
    !checks.electronicSpectraManifestIsSpecialized ||
    !checks.vibrationalSpectraManifestIsSpecialized ||
    !checks.spectralDatasetContractImplemented ||
    checks.registryModuleCount !== checks.manifestModuleCount ||
    !checks.registryManifestAligned ||
    !checks.presentationManifestAligned ||
    !checks.registryUsesManifestFactory ||
    checks.activeContractPanels !== 1 ||
    checks.activeContractDetailsOpen !== false ||
    checks.activeContractHeight > 64 ||
    checks.activeContractSummaryText !== "Method context and references" ||
    checks.activeContractText?.length < 80 ||
    checks.activeContextReferences < 1 ||
    checks.overviewJobContexts !== 1 ||
    checks.overviewAnalysisLinks < 1 ||
    checks.overviewAnalysisLinks + checks.overviewDataLinks !== checks.visibleDomainCount - 1 ||
    checks.overviewDeveloperClosed !== true ||
    checks.overviewRouteDestination !== checks.overviewRouteLabel ||
    !checks.overviewHeroText?.includes("parsed sections") ||
    !checks.overviewScopeNote?.includes("Inspect convergence") ||
    checks.overviewArchitecturePanels < 1 ||
    checks.overviewArchitectureSummaryCards < 4 ||
    checks.overviewArchitectureRows !== checks.manifestModuleCount ||
    checks.overviewArchitectureDownloadName !== "orca-workbench-plugin-architecture-audit.json" ||
    !checks.overviewArchitectureText?.toLowerCase().includes("plugin architecture audit") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("runtime registry") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("scientific contracts") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("parser boundary") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("orca parser remains the authoritative extraction layer") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("runtime modules") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("exportable contracts") ||
    !checks.overviewArchitectureText?.toLowerCase().includes("research source")
  ) {
    process.exit(81);
  }
  if (
    checks.rawHeroPanels < 1 ||
    checks.rawMetricCards < 5 ||
    checks.rawReadinessCards < 6 ||
    checks.rawProtocolPanels < 1 ||
    checks.rawProtocolCards < 4 ||
    checks.rawProtocolDownloadName !== "orca-raw-payload-protocol.json" ||
    checks.rawSectionCards < 6 ||
    checks.rawPathCards < 4 ||
    !checks.rawHeroText?.toLowerCase().includes("scientific payload ledger") ||
    !checks.rawReadinessText?.toLowerCase().includes("schema") ||
    !checks.rawProtocolText?.toLowerCase().includes("raw payload protocol") ||
    !checks.rawProtocolText?.toLowerCase().includes("selected json scope") ||
    !checks.rawProtocolText?.toLowerCase().includes("qcschema") ||
    !checks.rawProtocolText?.toLowerCase().includes("ro-crate")
  ) {
    process.exit(80);
  }
  if (
    checks.tableHeroPanels < 1 ||
    checks.tableMetricCards < 5 ||
    checks.tableFamilyCards < 3 ||
    checks.tableQualityCards < 4 ||
    checks.tableColumnCards < 3 ||
    checks.tableProtocolPanels < 1 ||
    checks.tableProtocolCards < 4 ||
    !checks.tableHeroText?.toLowerCase().includes("scientific table explorer") ||
    !checks.tableQualityText?.toLowerCase().includes("completeness") ||
    !checks.tableProtocolText?.toLowerCase().includes("table reuse protocol") ||
    !checks.tableProtocolText?.toLowerCase().includes("schema") ||
    !checks.tableProtocolText?.toLowerCase().includes("csv") ||
    !checks.tableProtocolText?.toLowerCase().includes("parser provenance")
  ) {
    process.exit(79);
  }
  if (
    checks.tablesPageFlow?.selectorTag !== "NAV" ||
    checks.tablesPageFlow?.workspaceColumns?.trim().split(/\s+/).length !== 1 ||
    checks.tablesPageFlow?.selectorHasVerticalScroller ||
    checks.tablesPageFlow?.canvasHasVerticalScroller ||
    ["auto", "scroll"].includes(checks.tablesPageFlow?.selectorOverflowY ?? "") ||
    ["auto", "scroll"].includes(checks.tablesPageFlow?.canvasOverflowY ?? "")
  ) {
    process.exit(83);
  }
  if (
    !checks.secondDatasetTitle ||
    checks.filteredTableRows < 1 ||
    !checks.counterAfterClear?.startsWith("0/") ||
    !checks.counterAfterSelectAll?.match(/^([1-9][0-9]*)\/\1$/)
  ) {
    process.exit(71);
  }
  if (
    !["auto", "scroll"].includes(checks.inspectorPageFlow?.panelOverflowY ?? "") ||
    (checks.visibleVerticalScrollContainers ?? []).some(container => !container.intentional) ||
    (checks.moduleScrollFailures?.length ?? 1) > 0
  ) {
    process.exit(84);
  }
  if (
    checks.sidePanelExpanded?.tagName !== "ASIDE" ||
    checks.sidePanelExpanded?.collapsed ||
    checks.sidePanelExpanded?.columnCount !== 2 ||
    !["auto", "scroll"].includes(checks.sidePanelExpanded?.overflowY ?? "") ||
    !checks.sidePanelExpanded?.panelLeftOfStage ||
    checks.sidePanelExpanded?.panelAboveStage ||
    !checks.sidePanelExpanded?.fullNavVisible ||
    checks.sidePanelCollapsed?.tagName !== "ASIDE" ||
    !checks.sidePanelCollapsed?.collapsed ||
    checks.sidePanelCollapsed?.columnCount !== 2 ||
    !["auto", "scroll"].includes(checks.sidePanelCollapsed?.overflowY ?? "") ||
    !checks.sidePanelCollapsed?.panelLeftOfStage ||
    checks.sidePanelCollapsed?.panelAboveStage ||
    checks.sidePanelCollapsed?.width > 90 ||
    checks.sidePanelCollapsed?.miniButtonCount < 5 ||
    !checks.sidePanelCollapsed?.miniNavVisible ||
    checks.sidePanelReexpanded?.collapsed ||
    checks.sidePanelReexpanded?.columnCount !== 2 ||
    !checks.sidePanelReexpanded?.fullNavVisible
  ) {
    process.exit(85);
  }
  if (
    !checks.tableDownloadName.endsWith(".csv") ||
    checks.tableProtocolDownloadName !== "orca-table-reuse-protocol.json" ||
    checks.jsonDownloadName !== "orca-workbench-selected-properties.json"
  ) {
    process.exit(8);
  }
  if (
    finalState.pageScrollContract?.bodyOverflowY !== "hidden" ||
    finalState.pageScrollContract?.rootHeight !== `${finalState.pageScrollContract?.viewportHeight}px` ||
    String(finalState.pageScrollContract?.layoutColumns ?? "").trim().split(/\s+/).length !== 2 ||
    finalState.pageScrollContract?.sidePanelCollapsed ||
    !["auto", "scroll"].includes(finalState.pageScrollContract?.sidePanelOverflowY ?? "") ||
    !finalState.pageScrollContract?.sidePanelLeftOfStage ||
    finalState.pageScrollContract?.sidePanelAboveStage ||
    finalState.pageScrollContract?.legacyRailSelectorCount !== 0 ||
    !["auto", "scroll"].includes(finalState.pageScrollContract?.stageOverflowY ?? "") ||
    !finalState.pageScrollContract?.stageHasOwnVerticalScroller
  ) {
    process.exit(10);
  }
  if (checks.provenanceChars < 20 || finalState.stageHeight < 700) {
    process.exit(9);
  }
  if (
    checks.hasProvenancePanel &&
    (
      checks.provenanceHeroPanels < 1 ||
      checks.provenanceHealthCards < 6 ||
      checks.provenanceLineageSteps < 6 ||
      checks.provenanceRecordCards < 8 ||
      checks.provenanceReadinessCards < 6 ||
      checks.provenanceProtocolPanels < 1 ||
      checks.provenanceProtocolCards < 4 ||
      checks.provenanceProtocolDownloadName !== "orca-provenance-audit-protocol.json" ||
      (checks.provenanceWarningRows < 1 && !checks.provenanceStatusText?.toLowerCase().includes("no parser notes")) ||
      !checks.provenanceStatusText?.toLowerCase().includes("parser") ||
      !checks.provenanceHeroText?.includes("ORCA") ||
      !checks.provenanceRecordText?.toLowerCase().includes("model chemistry") ||
      !checks.provenanceProtocolText?.toLowerCase().includes("provenance audit protocol") ||
      !checks.provenanceProtocolText?.toLowerCase().includes("prov") ||
      !checks.provenanceProtocolText?.toLowerCase().includes("ro-crate") ||
      !checks.provenanceProtocolText?.toLowerCase().includes("fair") ||
      !checks.provenanceProtocolText?.toLowerCase().includes("qc schema")
    )
  ) {
    process.exit(77);
  }
  if (
    checks.hasExportsPanel &&
    (
      checks.exportHeroPanels < 1 ||
      checks.exportMetricCards < 5 ||
      checks.exportReadinessCards < 6 ||
      checks.exportAssetCards < 5 ||
      checks.exportWriterCards < 5 ||
      checks.exportTableRows < 6 ||
      !checks.exportHeroText?.toLowerCase().includes("scientific reuse package") ||
      !checks.exportReadinessText?.toLowerCase().includes("model metadata") ||
      !checks.exportWriterText?.toLowerCase().includes("hdf5") ||
      checks.exportJsonDownloadName !== "orca-workbench-selected-properties.json" ||
      checks.exportTablesDownloadName !== "orca-workbench-selected-tables.csv" ||
      checks.exportManifestDownloadName !== "orca-workbench-reuse-manifest.json" ||
      checks.exportReadmeDownloadName !== "orca-workbench-reuse-readme.md" ||
      checks.exportProvenanceDownloadName !== "orca-workbench-provenance.txt"
    )
  ) {
    process.exit(78);
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
