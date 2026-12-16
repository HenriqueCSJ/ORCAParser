import { Fragment, ReactNode, CSSProperties, MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, SyntheticEvent as ReactSyntheticEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { markWorkbenchSnapshot } from "./workbenchModules/snapshotMemo";
import { lazySpecialist } from "./workbenchModules/specialistWorkspace";
import {
  DiscoveredFile,
  ExportOptions,
  PluginOption,
  PropertiesResponse,
  ProvenanceResponse,
  SnapshotResponse,
  WorkbenchBatch,
  WorkbenchJob,
  WorkbenchSummary,
  discoverFiles,
  getBatch,
  getHealth,
  getPluginOptions,
  getPropertyCatalog,
  WorkbenchHttpError,
  getProvenance,
  getSampleFiles,
  getSnapshots,
  openFilesDialog,
  openFolderDialog,
  startBatch
} from "./api";
import { GeometryPublicationRenderer } from "./GeometryPublicationRenderer";
import { GeometryWorkspace, MoleculeViewer } from "./modules/GeometryWorkspace";
import { densityHasAnySidecarRole, densityHasSidecarRole, densitySidecarFile } from "./modules/DensitySidecars";
import { buildPopulationPoints, populationKindLabel, populationSchemeLabel, populationValueSign } from "./modules/PopulationShared";
import { BondingWorkspace, buildBondOrderSources, countBondingWorkbenchPanels } from "./modules/BondingWorkspace";
import { ChargeSpinWorkspace, MoleculeInlinePropertyScale, MoleculePropertyLegend, buildChargeSpinSchemes, chargeSpinColor, countChargeSpinWorkbenchPanels, moleculePropertyPaletteExport } from "./modules/ChargeSpinWorkspace";
import { OverviewWorkspace } from "./modules/OverviewWorkspace";
import { ExcitedStatesWorkspace, TransitionOrbitalsWorkspace, countTransitionOrbitalWorkbenchPanels } from "./modules/ExcitedStatesWorkspace";
import { countCasscfWorkbenchPanels } from "./modules/casscfActiveOrbitals";
import { DomainWorkspace, ExportsWorkspace, ProvenanceWorkspace, RawWorkspace, TablesWorkspace } from "./modules/DataWorkspaces";
import { DomainEmpty, Metric, ModuleAuditDrawer, PropertyDataPane, SummaryField, TablePreview } from "./modules/ModulePanels";
import { InspectorPanel, StageHeader, WorkbenchSidePanel, WorkspaceContent } from "./modules/WorkbenchShell";
import { WorkbenchHome } from "./modules/WorkbenchHome";
import { OpeningActivity, OpeningProgress } from "./modules/OpeningProgress";
import { extractGeometryAtoms, geometryUnitLabel, isGeometryTable } from "./modules/geometryTables";
import { formatEnergyValue, toDisplayEnergy } from "./modules/workbenchEnergy";
import {
  isElectronDensitySurfaceArtifact,
  isEspSurfaceArtifact,
  isMoleculeSurfaceArtifact,
  isOrbitalSurfaceArtifact,
  isSpinDensitySurfaceArtifact
} from "./modules/moleculeSurfaceArtifacts";
import {
  compactPathLabel,
  compactTableTitle,
  downloadFile,
  downloadCsv,
  downloadJson,
  downloadTablesCsv,
  firstNumber,
  clamp,
  finiteOr,
  formatPropertyTitle,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  interpolateRgb,
  isPlainObject,
  joinLimitedFileNames,
  orbitalFileName,
  parseFiniteNumberInput,
  populationDivergingColor,
  safeFileName,
  shortValue,
  stringOrNull,
  summarizeStringList,
  truncateText,
  toNumber
} from "./modules/workbenchShared";
import {
  MOLECULE_ELEMENT_COLOR_SCHEME_INFO,
  MOLECULE_ELEMENT_COLOR_SCHEME_ORDER,
  elementColor,
  elementColorSchemeInfo,
  elementLegendRows,
  elementStroke,
  moleculeElementColorPalette,
  normalizeElementSymbol
} from "./modules/moleculeElementPalettes";
import type {
  MoleculeElementColorScheme,
  MoleculeElementLegendRow
} from "./modules/moleculeElementPalettes";
import {
  atomPairKey,
  buildCovalentComponentBonds,
  buildIntermolecularInteractions,
  distanceBetweenAtoms,
  inferDisplayGeometryBonds,
  molecularComponents
} from "./modules/moleculeConnectivity";
import {
  atomFromParsedBondIndex,
  bondAtomIndex,
  bondAtomSymbol,
  buildBondOrderIndexResolver,
  fallbackBondIndexOffset,
  inferParserBondIndexBase
} from "./modules/moleculeAtomIndexing";
import type {
  BondIndexPairObservation
} from "./modules/moleculeAtomIndexing";
import {
  buildMoleculeLabelPlacements,
  buildSharedMoleculePropertyLabelPlacements,
  distancePointToSegment,
  moleculeDipoleArrowLabelReservations,
  moleculeLabelLeader,
  selectMoleculeAtomLabelRows,
  selectMoleculePropertyLabelRows,
  selectSharedMoleculePropertyLabelRows
} from "./modules/moleculeLabelLayout";
import {
  clampMoleculeScenePan,
  hiddenHydrogenRows,
  projectMoleculeAtoms
} from "./modules/moleculeSceneProjection";
import {
  buildMoleculeMeasurement,
  formatAngleDegrees,
  measurementModeLabel,
  moleculeMeasurementAtomCount
} from "./modules/moleculeMeasurement";
import {
  bondLabel,
  bondReadout,
  bondSourceCardText,
  bondSourceCardTitle,
  bondValueLabel,
  buildMoleculeFactStrip,
  coordinateRanges,
  inferMolecularCharge,
  inferMolecularMultiplicity,
  interactionReadout,
  selectBondOrderLabelBonds,
  shortInteractionLabel,
  summarizeBondSources,
  summarizeComposition
} from "./modules/moleculeReadouts";
import {
  MoleculeAtomSurface,
  MoleculeBondClassGlyph,
  buildAromaticRingOverlays,
  moleculeDepthRange,
  moleculeInteractionWidth,
  renderMoleculeBondSegments
} from "./modules/moleculeRenderPrimitives";
import { buildGeometryBonds } from "./modules/MoleculeGeometryBonds";
import {
  DEFAULT_MOLECULE_BOND_CLASS_VISIBILITY,
  MOLECULE_BACKGROUND_LABELS,
  MOLECULE_BACKGROUND_ORDER,
  MOLECULE_BOND_CLASS_DESCRIPTIONS,
  MOLECULE_BOND_CLASS_LABELS,
  MOLECULE_BOND_CLASS_SHORT_LABELS,
  MOLECULE_BOND_DRAWING_DESCRIPTIONS,
  MOLECULE_BOND_DRAWING_LABELS,
  MOLECULE_DEPTH_CUE_OPTIONS,
  MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE,
  MOLECULE_PRIMARY_SCENE_FIT_INSET,
  MOLECULE_PROPERTY_PALETTES,
  MOLECULE_PROPERTY_PALETTE_ORDER,
  MOLECULE_RADIUS_MODEL_DESCRIPTIONS,
  MOLECULE_RADIUS_MODEL_LABELS,
  MOLECULE_ROTATION_PRESETS,
  covalentRadiusAngstrom,
  effectiveMoleculeRadiusModel,
  elementRadius,
  hiddenMoleculeBondClassLabels,
  inferredBondCutoff,
  isMetalAtom,
  moleculeAtomBaseRadiusAngstrom,
  moleculeAtomDisplayRadiusPx,
  moleculeAtomRadius,
  moleculeBondClass,
  moleculeBondClassCountRecord,
  moleculeBondClassKeys,
  moleculeBondClassVisibilityRecord,
  moleculeBondWidth,
  moleculeRadiusModelDescription,
  summarizeMoleculeBondClasses,
  vdwRadiusAngstrom,
  visibleMoleculeBondClassLabels
} from "./modules/moleculeViewerModel";
import type {
  MoleculeBackgroundMode,
  MoleculeBondClass,
  MoleculeBondClassVisibility,
  MoleculeCanvasDragMode,
  MoleculeDepthCueMode,
  MoleculeLabelBox,
  MoleculeLabelPlacement,
  MoleculeLabelPlacementMaps,
  MoleculeLabelReservedGeometry,
  MoleculeLabelSegment,
  MoleculePngBackground,
  MoleculePropertyPaletteKey,
  MoleculeRotationPreset
} from "./modules/moleculeViewerModel";
import {
  formatOrientationSignedNumber,
  applyMoleculeScreenRotation,
  moleculeOrientationExport,
  moleculeOrientationState,
  orientationAxisText,
  projectMoleculePoint
} from "./modules/moleculeViewerMath";
import type {
  MoleculeOrientationState
} from "./modules/moleculeViewerMath";
import { downloadSvgElement, downloadSvgElementAsPng } from "./modules/workbenchSvgExport";
import { downloadStandaloneSvgViewer } from "./modules/MoleculeStandaloneExport";
import {
  MoleculeDipoleArrowDefs,
  MoleculeDipoleArrowOverlay,
  dipoleVectorDebye,
  formatVectorComponents,
  hasDrawableVectorMagnitude,
  projectMoleculeDipoleArrow,
  vectorMagnitudeNullable,
  vectorObject
} from "./modules/MoleculeDipoleVector";
import { pearsonCorrelation, rankValues } from "./modules/workbenchStats";
import { createWorkbenchModuleRegistry } from "./workbenchModules/registry";
import { loadWorkbenchExtensions } from "./workbenchModules/pluginDiscovery";
import {
  buildDomainItems,
  collectTableDatasets,
  countVisibleKeyMatches,
  getCoupledObject,
  getDensityObject,
  getDipoleObject,
  getEprObject,
  getNboObject,
  getScfObject,
  getSolvationObject,
  getVibrationsObject,
  isBondOrderTable,
  isExcitedStateTable,
  isPopulationTable,
  keyMatchesView,
  normalizeColumn,
  selectedPropertyObject,
  getPopulationColumns
} from "./workbenchModules/moduleSelectors";
import type { TableDataset } from "./workbenchModules/types";
import { PropertySession } from "./workbenchModules/propertySession";
import { withTableErrors } from "./workbenchModules/tableQuerySource";
import { moduleDataState } from "./workbenchModules/moduleLoading";
import {
  defaultExportOptions,
  FREE_ELECTRON_G,
  CM1_TO_MHZ,
  EPR_MAX_RHOMBICITY,
  EPR_DEFAULT_MW_FREQ_GHZ,
  EPR_FIELD_MT_PER_GHZ_OVER_G,
  GAS_CONSTANT_KCAL_MOL_K,
  DEFAULT_MOLECULE_ROTATION,
  MOLECULE_ROTATION_SENSITIVITY,
  MOLECULE_ROTATION_MOMENTUM_DECAY,
  MOLECULE_ROTATION_MOMENTUM_MIN_STEP,
  MOLECULE_ROTATION_MOMENTUM_MAX_STEP,
  MOLECULE_FULL_LABEL_LIMIT,
  MOLECULE_SVG_COMFORT_NODE_LIMIT,
  MOLECULE_SVG_WARN_NODE_LIMIT,
  MOLECULE_WEBGL_ATOM_HINT,
  MOLECULE_WEBGL_NODE_HINT,
  HARTREE_TO_KCAL_MOL,
  BOHR_TO_ANGSTROM,
  EV_TO_CM1,
  EV_NM_PRODUCT,
  BRIGHT_OSCILLATOR_CUTOFF,
  ENERGY_UNITS,
  getMetadataObject,
  getJobSnapshotObject,
  getContextObject,
  getBasisSetObject
} from "./workbenchDomain";
import type {
  WorkspaceView,
  TableColumnRole,
  TableColumnProfile,
  TableFamilySummary,
  TableReuseProtocolManifest,
  RawShapeSummary,
  RawSectionSummary,
  RawPathHighlight,
  RawPayloadProtocolManifest,
  ProvenanceAuditStatus,
  ProvenanceAuditStep,
  ProvenanceRecordRow,
  ProvenanceAuditProtocolManifest,
  ExportAssetRow,
  DensityVisualizationProtocolRow,
  DensityProtocolSurface,
  DensityClaimRouteRow,
  DensityClaimRouteMatrixManifest,
  DensityVisualizationProtocolManifest,
  EprTermChip,
  EprGateTone,
  EprGateRow,
  EprInterpretationGate,
  EprClaimRouteRow,
  EprSimulationProtocolManifest,
  CoupledGateTone,
  CoupledGateRow,
  CoupledInterpretationGate,
  CoupledProtocolRow,
  CoupledReportProtocolManifest,
  EprHyperfineSummaryRow,
  EprFieldWindowRow,
  EprFieldWindowPreview,
  EnergyUnit,
  ElectrostaticsProtocolRow,
  ElectrostaticsClaimRouteRow,
  ElectrostaticsClaimRouteManifest,
  ElectrostaticsProtocolManifest,
  GeometryAtom,
  GeometryBond,
  BondOrderSourceKind,
  BondOrderPoint,
  BondOrderSource,
  BondOrderDefinitionSensitivityRow,
  BondOrderDefinitionSensitivityManifest,
  BondingGateTone,
  BondingGateRow,
  BondingInterpretationGate,
  BondingReportProtocolManifest,
  GeometryInteraction,
  MoleculeProjection,
  MoleculeRepresentationMode,
  MoleculeRadiusModel,
  MoleculeMeasurementMode,
  MoleculeBondDrawingMode,
  MoleculeRotation,
  MoleculeFitInset,
  MoleculeProjectedAtom,
  MoleculeMeasurement,
  MoleculeViewerGateRow,
  MoleculeViewerGate,
  MoleculeViewerDiagnostic,
  MoleculeSurfaceReadinessRow,
  MoleculeViewerCapabilityRow,
  MoleculeViewerCapabilityManifest,
  MoleculeViewerHandoffRow,
  MoleculeViewerHandoffManifest,
  MoleculeRenderBudgetRow,
  MoleculeRenderBudgetManifest,
  MoleculeSurfaceReadinessManifest,
  MoleculeAtomNeighbor,
  MoleculeAtomEnvironmentRow,
  MoleculeAtomEnvironmentAudit,
  MoleculeViewProtocolManifest,
  MoleculeViewProtocolInput,
  PopulationPoint,
  PopulationGateRow,
  PopulationClaimLanguageRow,
  PopulationClaimRouteRow,
  PopulationClaimRouteMatrixManifest,
  PopulationInterpretationGate,
  PopulationReportProtocolManifest,
  ChargeSpinKind,
  ChargeSpinAtomValue,
  ChargeSpinScheme,
  ChargeSpinComparison,
  ChargeSpinUncertaintyRow,
  ChargeSpinUncertaintyManifest,
  ChargeSpinPartitionRow,
  ChargeSpinSchemeInsight,
  ChargeSpinProtocolRow,
  ChargeSpinClaimLedgerRow,
  ChargeSpinDecisionRow,
  ChargeSpinSurfaceBridgeRow,
  ChargeSpinSurfaceBridgeManifest,
  ChargeSpinReportProtocolManifest,
  MoleculePropertySchemeId,
  CoupledIterationPoint,
  EomSteomRootPoint
} from "./workbenchDomain";


const specialistWorkspaces = {
  electrostatics: lazySpecialist(() => import("./modules/ElectrostaticsWorkspace").then(module => module.ElectrostaticsWorkspace)),
  populations: lazySpecialist(() => import("./modules/PopulationWorkspace").then(module => module.PopulationWorkspace)),
  spectra: lazySpecialist(() => import("./modules/SpectraWorkspace").then(module => module.SpectraWorkspace)),
  scf: lazySpecialist(() => import("./modules/ScfWorkspace").then(module => module.ScfWorkspace)),
  setup: lazySpecialist(() => import("./modules/SetupWorkspace").then(module => module.CalculationSetupWorkspace)),
  conformers: lazySpecialist(() => import("./modules/ConformerWorkspace").then(module => module.ConformerWorkspace)),
  nbo: lazySpecialist(() => import("./modules/NboWorkspace").then(module => module.NboWorkspace)),
  orbitals: lazySpecialist(() => import("./modules/OrbitalsWorkspace").then(module => module.OrbitalsWorkspace)),
  epr: lazySpecialist(() => import("./modules/EprWorkspace").then(module => module.EprWorkspace)),
  coupled: lazySpecialist(() => import("./modules/CoupledClusterWorkspace").then(module => module.CoupledClusterWorkspace)),
  solvation: lazySpecialist(() => import("./modules/SolvationWorkspace").then(module => module.SolvationWorkspace)),
  multireference: lazySpecialist(() => import("./modules/MultiReferenceWorkspace").then(module => module.MultiReferenceWorkspace)),
  scan: lazySpecialist(() => import("./modules/SurfaceScanWorkspace").then(module => module.SurfaceScanWorkspace)),
  vibrations: lazySpecialist(() => import("./modules/VibrationsWorkspace").then(module => module.VibrationsWorkspace)),
  optimization: lazySpecialist(() => import("./modules/OptimizationWorkspace").then(module => module.OptimizationWorkspace)),
  density: lazySpecialist(() => import("./modules/DensityWorkspace").then(module => module.DensityWorkspace)),
};
const specialistPreloads: Partial<Record<WorkspaceView, { preload: () => void }>> = specialistWorkspaces;

const BUILTIN_WORKBENCH_MODULE_PLUGINS = createWorkbenchModuleRegistry({
  renderOverview: ({ job, properties, visibleKeys, tables, domains, plugins, onNavigate, ensureProperties }) => (
    <OverviewWorkspace
      job={job}
      properties={properties}
      visibleKeys={visibleKeys}
      tables={tables}
      domains={domains}
      onNavigate={onNavigate}
      plugins={plugins}
      ensureProperties={ensureProperties}
    />
  ),
  renderSetup: ({ job, properties, visibleKeys, tables }) => (
    <specialistWorkspaces.setup job={job} properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderScf: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.scf properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderSpectra: ({ tables, properties, visibleKeys, ensureProperties }) => (
    <specialistWorkspaces.spectra tables={tables} properties={properties} visibleKeys={visibleKeys} ensureProperties={ensureProperties} />
  ),
  renderOrbitals: ({ tables, properties, job }) => (
    <specialistWorkspaces.orbitals tables={tables} properties={properties} summary={job?.summary ?? null} job={job} />
  ),
  renderNbo: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.nbo properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderGeometry: ({ job, tables, properties, visibleKeys }) => (
    <GeometryWorkspace job={job as WorkbenchJob} tables={tables} properties={properties} visibleKeys={visibleKeys} />
  ),
  renderBonding: ({ properties, visibleKeys, tables }) => (
    <BondingWorkspace properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderCharges: ({ properties, visibleKeys, tables }) => (
    <ChargeSpinWorkspace properties={properties} visibleKeys={visibleKeys} tables={tables} buildMoleculeBonds={buildGeometryBonds} />
  ),
  renderElectrostatics: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.electrostatics properties={properties} visibleKeys={visibleKeys} tables={tables} buildMoleculeBonds={buildGeometryBonds} />
  ),
  renderSolvation: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.solvation properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderOptimization: ({ tables, properties, visibleKeys }) => (
    <specialistWorkspaces.optimization
      tables={tables}
      properties={properties}
      visibleKeys={visibleKeys}
      buildMoleculeBonds={buildGeometryBonds}
      renderMoleculeViewer={(viewerProps) => <MoleculeViewer {...viewerProps} />}
    />
  ),
  renderConformers: ({ properties, visibleKeys, tables, job }) => (
    <specialistWorkspaces.conformers properties={properties} visibleKeys={visibleKeys} tables={tables} job={job} />
  ),
  renderScan: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.scan
      properties={properties}
      visibleKeys={visibleKeys}
      tables={tables}
      renderMoleculeViewer={(viewerProps) => <MoleculeViewer {...viewerProps} />}
    />
  ),
  renderPopulations: ({ tables, properties, visibleKeys, job }) => (
    <specialistWorkspaces.populations job={job} tables={tables} properties={properties} visibleKeys={visibleKeys} buildMoleculeBonds={buildGeometryBonds} />
  ),
  renderDensity: ({ properties, visibleKeys, tables, job }) => (
    <specialistWorkspaces.density jobId={job?.status === "parsed" ? job.id : undefined} resultRevision={job?.result_revision} properties={properties} visibleKeys={visibleKeys} tables={tables} buildMoleculeBonds={buildGeometryBonds} />
  ),
  renderVibrations: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.vibrations
      properties={properties}
      visibleKeys={visibleKeys}
      tables={tables}
      buildMoleculeBonds={buildGeometryBonds}
    />
  ),
  renderExcited: ({ tables, properties, visibleKeys }) => (
    <ExcitedStatesWorkspace tables={tables} properties={properties} visibleKeys={visibleKeys} />
  ),
  renderTransitionOrbitals: ({ properties, visibleKeys, tables }) => (
    <TransitionOrbitalsWorkspace properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderMultireference: ({ tables, properties, visibleKeys }) => (
    <specialistWorkspaces.multireference tables={tables} properties={properties} visibleKeys={visibleKeys} />
  ),
  renderCoupled: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.coupled properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderEpr: ({ properties, visibleKeys, tables }) => (
    <specialistWorkspaces.epr properties={properties} visibleKeys={visibleKeys} tables={tables} />
  ),
  renderTables: ({ tables, properties, visibleKeys, tableSource }) => <TablesWorkspace tables={tables}
    catalog={properties?.catalog} visibleKeys={visibleKeys} source={tableSource} />,
  renderProvenance: ({ job, properties, visibleKeys, tables, provenance, snapshots }) => (
    <ProvenanceWorkspace
      job={job as WorkbenchJob}
      properties={properties}
      visibleKeys={visibleKeys}
      tables={tables}
      provenance={provenance}
      snapshots={snapshots}
    />
  ),
  renderRaw: ({ job, properties, visibleKeys, snapshots, tables }) => (
    <RawWorkspace job={job} properties={properties} selectedKeys={visibleKeys} snapshots={snapshots} tables={tables} />
  ),
  renderExports: ({ job, comparisonPath, tables, properties, visibleKeys, provenance, snapshots, exportOptions }) => (
    <ExportsWorkspace
      job={job as WorkbenchJob}
      comparisonPath={comparisonPath}
      tables={tables}
      properties={properties}
      visibleKeys={visibleKeys}
      provenance={provenance}
      snapshots={snapshots}
      exportOptions={exportOptions}
    />
  ),
  countBondingPanels: countBondingWorkbenchPanels,
  countChargeSpinPanels: countChargeSpinWorkbenchPanels,
  countTransitionOrbitalPanels: countTransitionOrbitalWorkbenchPanels,
  countCasscfPanels: countCasscfWorkbenchPanels
});

const WORKBENCH_EXTENSIONS = loadWorkbenchExtensions(
  import.meta.glob("./workbenchModules/plugins/**/*.plugin.{ts,tsx}", { eager: true }),
  BUILTIN_WORKBENCH_MODULE_PLUGINS
);
const WORKBENCH_MODULE_PLUGINS = [...BUILTIN_WORKBENCH_MODULE_PLUGINS, ...WORKBENCH_EXTENSIONS.plugins];

function App() {
  const [homeOpen, setHomeOpen] = useState(true);
  const [workspaceOpened, setWorkspaceOpened] = useState(false);
  const [intakeBusy, setIntakeBusy] = useState(false);
  const [intakeActivity, setIntakeActivity] = useState<OpeningActivity | null>(null);
  const [pollErrorBatchId, setPollErrorBatchId] = useState("");
  const [detailError, setDetailError] = useState<{ jobId: string; message: string } | null>(null);
  const [detailRetry, setDetailRetry] = useState(0);
  const [detailStartedAt, setDetailStartedAt] = useState(Date.now);
  const intakePending = useRef(false);
  const [health, setHealth] = useState("Starting");
  const [pathText, setPathText] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [pluginOptions, setPluginOptions] = useState<PluginOption[]>([]);
  const [pluginValues, setPluginValues] = useState<Record<string, string | number | boolean | null>>({});
  const [files, setFiles] = useState<DiscoveredFile[]>([]);
  const [batch, setBatch] = useState<WorkbenchBatch | null>(null);
  const [selectedJobId, setSelectedJobId] = useState("");
  const [jobDetails, setJobDetails] = useState<{
    jobId: string;
    requestRevision?: number;
    attempt: number;
    session: PropertySession;
    properties: PropertiesResponse;
  } | null>(null);
  const [supportingDetails, setSupportingDetails] = useState<{
    session: PropertySession; jobId: string; provenance: ProvenanceResponse; snapshots: SnapshotResponse;
  } | null>(null);
  const [supportingError, setSupportingError] = useState<{ session: PropertySession; message: string } | null>(null);
  const [supportingRetry, setSupportingRetry] = useState(0);
  const [selectedPropertyKeys, setSelectedProperties] = useState<string[]>([]);
  const [focusedPropertyKey, setFocusedProperty] = useState("");
  const [activeView, setActiveView] = useState<WorkspaceView>("overview");
  const [exports, setExports] = useState<ExportOptions>(defaultExportOptions);
  const [message, setMessage] = useState("");
  const [openingDialog, setOpeningDialog] = useState<"files" | "folder" | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [sidePanelCollapsed, setSidePanelCollapsed] = useState(() => window.innerWidth < 1000);
  const automaticRefreshUsed = useRef(false);
  const [scopeRetry, setScopeRetry] = useState(0);
  const [scopeError, setScopeError] = useState<{session: PropertySession; request: string; message: string} | null>(null);
  const [exportBusy, setExportBusy] = useState(false);
  const exportAttempt = useRef(0);
  useEffect(() => {
    const target = homeOpen ? ".home-introduction h2" : ".analysis-stage";
    document.querySelector<HTMLElement>(target)?.focus({ preventScroll: true });
  }, [homeOpen]);
  useEffect(() => {
    document.querySelector(".analysis-stage")?.scrollTo({ top: 0 });
  }, [activeView, selectedJobId]);
  useEffect(() => {
    const narrow = window.matchMedia("(max-width: 999px)");
    const handle = () => { if (narrow.matches) setSidePanelCollapsed(true); };
    narrow.addEventListener("change", handle);
    return () => narrow.removeEventListener("change", handle);
  }, []);

  useEffect(() => {
    async function loadMetadata() {
      try {
        const [healthResponse, optionResponse] = await Promise.all([
          getHealth(),
          getPluginOptions()
        ]);
        setHealth(`${healthResponse.name} ${healthResponse.version}`);
        setPluginOptions(optionResponse.options);
        const values: Record<string, string | number | boolean | null> = {};
        for (const option of optionResponse.options) {
          values[option.dest] = option.default;
        }
        setPluginValues(values);
      } catch (error) {
        setHealth("Backend unavailable");
        setMessage(error instanceof Error ? error.message : String(error));
      }
    }
    loadMetadata();
  }, []);

  const batchId = batch?.id;
  const batchRunning = Boolean(batch && batch.status !== "finished");
  useEffect(() => {
    if (!batchId || !batchRunning) return;
    let cancelled = false;
    let timer: number;
    let controller: AbortController;
    setPollErrorBatchId("");
    async function poll() {
      controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 10000);
      try {
        const refreshed = await getBatch(batchId!, controller.signal);
        if (cancelled) return;
        setPollErrorBatchId("");
        setBatch((current) => current?.id === batchId ? refreshed : current);
        if (refreshed.status === "finished") {
          setMessage(batchCompletionMessage(refreshed));
          return;
        }
      } catch {
        if (!cancelled) setPollErrorBatchId(batchId!);
      } finally {
        window.clearTimeout(timeout);
      }
      if (!cancelled) timer = window.setTimeout(poll, 1200);
    }
    timer = window.setTimeout(poll, 500);
    return () => { cancelled = true; window.clearTimeout(timer); controller?.abort(); };
  }, [batchId, batchRunning]);

  const selectedJob = useMemo(() => {
    const job = batch?.jobs.find((job) => job.id === selectedJobId) ?? batch?.jobs[0] ?? null;
    return job ? markWorkbenchSnapshot(job) : null;
  }, [batch, selectedJobId]);

  // Hide a previous job's details in the same render that selects a new job.
  const detailsMatchSelection = selectedJob?.status === "parsed" && jobDetails?.jobId === selectedJob.id
    && jobDetails.requestRevision === selectedJob.result_revision && jobDetails.attempt === detailRetry;
  const session = detailsMatchSelection ? jobDetails.session : null;
  const supportingMatchSelection = Boolean(session && supportingDetails?.session === session);
  const provenance = supportingMatchSelection ? supportingDetails!.provenance : null;
  const snapshots = supportingMatchSelection ? supportingDetails!.snapshots : null;
  const properties = detailsMatchSelection ? jobDetails.properties : null;
  const selectedProperties = detailsMatchSelection ? selectedPropertyKeys : [];
  const focusedProperty = detailsMatchSelection ? focusedPropertyKey : "";
  const detailJobId = selectedJob?.id;
  const detailJobStatus = selectedJob?.status;
  const detailJobRevision = selectedJob?.result_revision;
  const viewJob = properties?.catalog?.job ?? selectedJob;
  const selectedDetailError = detailError && detailError.jobId === detailJobId ? detailError.message : null;
  const loadingDetails = detailJobStatus === "parsed" && !detailsMatchSelection && !selectedDetailError;

  useEffect(() => { automaticRefreshUsed.current = false; }, [detailJobId, detailJobStatus, detailJobRevision]);

  useEffect(() => {
    let cancelled = false;
    setJobDetails(null);
    setSelectedProperties([]);
    setFocusedProperty("");
    setDetailError(null);
    setDetailStartedAt(Date.now());
    setScopeError(null);
    exportAttempt.current += 1;
    setExportBusy(false);
    if (!detailJobId || detailJobStatus !== "parsed") {
      return;
    }
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 120000);
    async function loadJobDetails(jobId: string) {
      try {
        const initial = await getPropertyCatalog(jobId, controller.signal);
        if (cancelled) {
          return;
        }
        const loaded = new PropertySession(jobId, initial, controller.signal, snapshot => {
          if (!cancelled) setJobDetails(current => current?.session === loaded ? {...current, properties: snapshot} : current);
        });
        setJobDetails({jobId, requestRevision: detailJobRevision, attempt: detailRetry, session: loaded, properties: loaded.snapshot});
        setSelectedProperties(loaded.snapshot.property_keys);
        setFocusedProperty(loaded.snapshot.property_keys[0] ?? "");
      } catch (error) {
        if (!cancelled) {
          const errorMessage = controller.signal.aborted ? "Loading results timed out. Try loading them again." : error instanceof Error ? error.message : String(error);
          setDetailError({ jobId, message: errorMessage });
          setMessage(errorMessage);
        }
        controller.abort();
      } finally {
        window.clearTimeout(timeout);
      }
    }
    void loadJobDetails(detailJobId);
    return () => { cancelled = true; window.clearTimeout(timeout); controller.abort(); };
  }, [detailJobId, detailJobStatus, detailJobRevision, detailRetry]);

  const refreshChangedResult = useCallback((error: unknown, owner: PropertySession) => {
    if (error instanceof WorkbenchHttpError && error.status === 409 && !owner.signal.aborted && !automaticRefreshUsed.current) {
      automaticRefreshUsed.current = true;
      setDetailRetry(value => value + 1);
      return true;
    }
    return false;
  }, []);

  // Supporting information never gates the scientific workspace. Its requests
  // have independent cancellation/retry ownership, including stale failures.
  useEffect(() => {
    let cancelled = false;
    setSupportingDetails(null);
    setSupportingError(null);
    if (!session) return;
    const jobId = session.jobId;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 120000);
    void Promise.all([getProvenance(jobId, controller.signal, session.catalog?.revision), getSnapshots(jobId, controller.signal, session.catalog?.revision)])
      .then(([provenance, snapshots]) => {
        if (!cancelled) setSupportingDetails({ session, jobId, provenance, snapshots });
      })
      .catch(error => {
        if (!cancelled && !refreshChangedResult(error, session)) setSupportingError({ session, message: controller.signal.aborted
          ? "Supporting details timed out." : error instanceof Error ? error.message : String(error) });
        controller.abort();
      })
      .finally(() => window.clearTimeout(timeout));
    return () => { cancelled = true; window.clearTimeout(timeout); controller.abort(); };
  }, [session, supportingRetry, refreshChangedResult]);

  useEffect(() => {
    if (!properties) {
      if (focusedProperty) {
        setFocusedProperty("");
      }
      return;
    }
    const visibleKeys = properties.property_keys.filter((key) => selectedProperties.includes(key));
    if (visibleKeys.length === 0 && focusedProperty) {
      setFocusedProperty("");
    } else if (visibleKeys.length > 0 && !visibleKeys.includes(focusedProperty)) {
      setFocusedProperty(visibleKeys[0]);
    }
  }, [focusedProperty, properties, selectedProperties]);

  const visibleKeys = useMemo(
    () => markWorkbenchSnapshot(properties?.property_keys.filter((key) => selectedProperties.includes(key)) ?? []),
    [properties?.property_keys, selectedProperties]
  );
  const tables = useMemo(
    () => (properties ? collectTableDatasets(properties, visibleKeys) : []),
    [properties, visibleKeys]
  );
  const domains = useMemo(
    () => buildDomainItems(WORKBENCH_MODULE_PLUGINS, viewJob, properties, visibleKeys, tables),
    [viewJob, properties, visibleKeys, tables]
  );
  const activeDomain = domains.find((domain) => domain.id === activeView) ?? domains[0];
  const activePlugin = WORKBENCH_MODULE_PLUGINS.find(plugin => plugin.id === activeView);
  useEffect(() => {
    if (activeView === "density" || viewJob?.status === "parsed") {
      specialistPreloads[activeView]?.preload?.();
    }
  }, [activeView, viewJob?.status]);
  const dataState = activePlugin ? moduleDataState(activePlugin, {job: viewJob, properties, visibleKeys, tables})
    : {keys: properties?.property_keys ?? [], fields: undefined, ready: !session || session.has(properties?.property_keys ?? [])};
  const scopeRequest = JSON.stringify([activeView, dataState.keys, dataState.fields]);
  const selectedScopeError = scopeError?.session === session && scopeError?.request === scopeRequest ? scopeError.message : null;
  useEffect(() => {
    let cancelled = false;
    setScopeError(null);
    if (!session || dataState.ready) return;
    void session.ensureRequirements(dataState).catch(error => {
      if (!cancelled && !session.signal.aborted && !refreshChangedResult(error, session)) {
        setScopeError({session, request: scopeRequest, message: error instanceof Error ? error.message : String(error)});
      }
    });
    return () => { cancelled = true; };
  }, [session, scopeRequest, dataState.ready, scopeRetry, refreshChangedResult]);

  const ensureProperties = useCallback(async (keys: readonly string[]) => {
    if (!session) throw new Error("Select a parsed calculation first.");
    try { return await session.ensure(keys); }
    catch (error) { refreshChangedResult(error, session); throw error; }
  }, [session, refreshChangedResult]);
  const exportSelection = useRef({session, keys: visibleKeys});
  const tableSource = useMemo(() => session?.tableSource
    ? withTableErrors(session.tableSource, error => {refreshChangedResult(error, session);}, () => {
      if (!session.signal.aborted) {automaticRefreshUsed.current = false; setDetailRetry(value => value + 1);}
    }) : undefined,
    [session, refreshChangedResult]);
  exportSelection.current = {session, keys: visibleKeys};
  async function exportSelectionData(format: "json" | "csv") {
    if (!session) return;
    const owner = session, keys = visibleKeys, attempt = ++exportAttempt.current;
    setExportBusy(true);
    try {
      const complete = await owner.ensure(keys);
      if (owner.signal.aborted || exportSelection.current.session !== owner || exportSelection.current.keys !== keys) return;
      if (format === "json") downloadJson("orca-workbench-selected-properties.json", selectedPropertyObject(complete, keys));
      else downloadTablesCsv(collectTableDatasets(complete, keys));
    } catch (error) {
      if (!owner.signal.aborted && exportSelection.current.session === owner && exportSelection.current.keys === keys && !refreshChangedResult(error, owner)) {
        setMessage(error instanceof Error ? error.message : String(error));
      }
    } finally { if (attempt === exportAttempt.current) setExportBusy(false); }
  }
  function retryResultLoading() {
    setMessage(""); automaticRefreshUsed.current = false;
    if (selectedDetailError) { setDetailError(null); setDetailRetry(attempt => attempt + 1); }
    else { setScopeError(null); setScopeRetry(attempt => attempt + 1); }
  }

  useEffect(() => {
    if (properties && dataState.ready && domains.length && !domains.some((domain) => domain.id === activeView)) {
      setActiveView(domains[0].id);
    }
  }, [activeView, domains, properties, dataState.ready]);

  const parsedCount = batch?.jobs.filter((job) => job.status === "parsed").length ?? 0;
  const failedCount = batch?.jobs.filter((job) => job.status === "failed").length ?? 0;
  const warningCount = batch?.jobs.reduce((total, job) => total + (job.warnings?.length ?? 0), 0) ?? 0;

  function openWorkspace(jobId?: string) {
    if (jobId) {
      setSelectedJobId(jobId);
      setActiveView("overview");
    }
    setWorkspaceOpened(true);
    setHomeOpen(false);
  }

  async function runIntake(action: () => Promise<void>) {
    if (intakePending.current) return;
    intakePending.current = true;
    setIntakeBusy(true);
    setIntakeActivity({ message: "Preparing to open outputs…", startedAt: Date.now() });
    try { await action(); }
    finally { intakePending.current = false; setIntakeBusy(false); setIntakeActivity(null); }
  }

  async function handleDiscover() {
    setIntakeActivity({ message: "Looking for ORCA outputs…", startedAt: Date.now() });
    setMessage("");
    const paths = splitPaths(pathText);
    if (!paths.length) {
      setMessage("Paste at least one file or folder path.");
      return;
    }
    try {
      const response = await discoverFiles(paths);
      await applyDiscoveredFiles(response.files, "Discovered", true);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  async function handleLoadSamples() {
    setIntakeActivity({ message: "Finding sample outputs…", startedAt: Date.now() });
    setMessage("");
    try {
      const response = await getSampleFiles();
      await applyDiscoveredFiles(response.files, "Loaded", true);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  async function handleOpenFiles() {
    setIntakeActivity({ message: "Choose outputs in the file picker…", startedAt: Date.now() });
    const initialDir = preferredDialogDirectory(files, pathText);
    setOpeningDialog("files");
    setMessage("Opening the Windows file picker...");
    try {
      const response = await openFilesDialog(initialDir);
      if (response.files.length) await applyDiscoveredFiles(response.files, "Opened", true);
      else setMessage("No files selected.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    } finally {
      setOpeningDialog(null);
    }
  }

  async function handleOpenFolder() {
    setIntakeActivity({ message: "Choose a folder in the folder picker…", startedAt: Date.now() });
    const initialDir = preferredDialogDirectory(files, pathText);
    setOpeningDialog("folder");
    setMessage("Opening the Windows folder picker...");
    try {
      const response = await openFolderDialog(initialDir);
      if (response.files.length) await applyDiscoveredFiles(response.files, "Opened folder and discovered", true);
      else setMessage("No ORCA outputs selected or found.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    } finally {
      setOpeningDialog(null);
    }
  }

  async function applyDiscoveredFiles(discoveredFiles: DiscoveredFile[], verb: string, autoParse = false) {
    setFiles(discoveredFiles);
    setPathText(discoveredFiles.map((file) => file.path).join("\n"));
    setMessage(
      discoveredFiles.length
        ? `${verb} ${discoveredFiles.length} ORCA output file(s).`
        : "No ORCA .out/.log files were selected."
    );
    if (autoParse && discoveredFiles.length) {
      await startParseForFiles(discoveredFiles, `${verb} and parsing ${discoveredFiles.length} file(s)...`);
    }
  }

  async function handleParse() {
    setMessage("");
    const parsePaths = files.length ? files.map((file) => file.path) : splitPaths(pathText);
    if (!parsePaths.length) {
      setMessage("Discover or paste at least one ORCA output path first.");
      return;
    }
    await startParseForPaths(parsePaths, "Parsing all discovered properties...");
  }

  async function startParseForFiles(discoveredFiles: DiscoveredFile[], startMessage: string) {
    await startParseForPaths(discoveredFiles.map((file) => file.path), startMessage);
  }

  async function startParseForPaths(parsePaths: string[], startMessage: string) {
    if (!parsePaths.length) {
      setMessage("No ORCA output paths were found.");
      return;
    }
    setIntakeActivity({ message: "Starting output processing…", startedAt: Date.now() });
    try {
      const response = await startBatch({
        paths: parsePaths,
        sections: null,
        plugin_options: pluginValues,
        export_options: {
          ...exports,
          output_dir: outputDir.trim() || null
        }
      });
      setBatch(response);
      setSelectedJobId(response.jobs[0]?.id ?? "");
      setActiveView("overview");
      openWorkspace();
      setMessage(
        response.status === "finished"
          ? batchCompletionMessage(response)
          : startMessage || `Started batch with ${response.jobs.length} job(s).`
      );
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  function toggleProperty(key: string) {
    setSelectedProperties((current) => {
      if (current.includes(key)) {
        return current.filter((item) => item !== key);
      }
      return [...current, key];
    });
  }

  function selectAllProperties() {
    setSelectedProperties(properties?.property_keys ?? []);
  }

  function clearProperties() {
    setSelectedProperties([]);
  }

  return (
    <div className="workbench-shell">
      <header className="workbench-header">
        <div className="brand-cluster">
          <div className="brand-mark">OW</div>
          <div>
            <p className="eyebrow">Computational chemistry</p>
            <h1>ORCA Workbench</h1>
          </div>
          <span className="health-pill">{health}</span>
        </div>
        <div className="global-actions">
          <button type="button" aria-current={homeOpen ? "page" : undefined} onClick={() => { setInspectorOpen(false); setHomeOpen(true); }}>Home</button>
          {!homeOpen && <>
          <button type="button" onClick={() => void runIntake(handleOpenFiles)} disabled={intakeBusy}>
            {openingDialog === "files" ? "Opening..." : "Open files"}
          </button>
          <button type="button" onClick={() => void runIntake(handleOpenFolder)} disabled={intakeBusy}>
            {openingDialog === "folder" ? "Opening..." : "Open folder"}
          </button>
          <button type="button" onClick={() => void runIntake(handleLoadSamples)} disabled={intakeBusy}>Load samples</button>
          </>}
        </div>
        {!homeOpen && <div className="run-counters">
          <Metric label="Parsed" value={parsedCount} tone="ok" />
          <Metric label="Failed" value={failedCount} tone={failedCount ? "bad" : "neutral"} />
          <Metric label="Warnings" value={warningCount} tone={warningCount ? "warn" : "neutral"} />
        </div>}
      </header>

      {WORKBENCH_EXTENSIONS.error && <div className="message-bar plugin-load-error" role="alert">
        Extensions could not be loaded. Built-in analyses remain available. {WORKBENCH_EXTENSIONS.error}
      </div>}

      <OpeningProgress
        intake={intakeActivity}
        batch={batch}
        selectedJob={selectedJob}
        loadingDetails={loadingDetails}
        detailStartedAt={detailStartedAt}
        connectionLost={pollErrorBatchId === batch?.id}
      />
      {message && <div className="message-bar" role="status">{message}</div>}
      {supportingError && supportingError.session === session && <div className="message-bar" role="status">
        Supporting details could not be loaded: {supportingError.message}{" "}
        <button type="button" onClick={() => setSupportingRetry(attempt => attempt + 1)}>Retry supporting details</button>
      </div>}

      {homeOpen && <WorkbenchHome
        jobs={batch?.jobs ?? []}
        hasWorkspace={workspaceOpened}
        busy={intakeBusy}
        pathText={pathText}
        onPathText={setPathText}
        onOpenFiles={() => void runIntake(handleOpenFiles)}
        onOpenFolder={() => void runIntake(handleOpenFolder)}
        onLoadSamples={() => void runIntake(handleLoadSamples)}
        onDiscover={() => void runIntake(handleDiscover)}
        onOpenFields={() => { setActiveView("density"); openWorkspace(); }}
        onResume={openWorkspace}
      />}

      {workspaceOpened && <div hidden={homeOpen} className={`workbench-layout${sidePanelCollapsed ? " side-panel-collapsed" : ""}`}>
        <WorkbenchSidePanel
          files={files}
          jobs={batch?.jobs ?? filesToPendingJobs(files)}
          selectedJob={selectedJob}
          pathText={pathText}
          onPathText={setPathText}
          onDiscover={() => void runIntake(handleDiscover)}
          onParse={() => void runIntake(handleParse)}
          onSelectJob={setSelectedJobId}
          domains={domains}
          activeView={activeView}
          onActiveView={setActiveView}
          collapsed={sidePanelCollapsed}
          onToggleCollapsed={() => setSidePanelCollapsed((current) => !current)}
        />

        <main className="analysis-stage" tabIndex={-1}>
          <StageHeader
            domain={activeDomain}
            job={viewJob}
            selectedPropertyCount={selectedProperties.length}
            totalPropertyCount={properties?.property_keys.length ?? 0}
            canExportProperties={Boolean(properties) && !exportBusy}
            canExportTables={!exportBusy && (properties?.catalog ? properties.catalog.tables.some(table => visibleKeys.includes(table.propertyKey)) : Boolean(tables.length))}
            onOpenInspector={() => setInspectorOpen(true)}
            onExportViewJson={() => void exportSelectionData("json")}
            onExportTablesCsv={() => void exportSelectionData("csv")}
          />
          {activeView === "density" && selectedJob?.status === "parsed" && (!properties || !dataState.ready) &&
            <div className="message-bar" role="status">{selectedDetailError || selectedScopeError || "Loading calculation details. Local surface files can be opened meanwhile."}
              {(selectedDetailError || selectedScopeError) && <button type="button" onClick={retryResultLoading}>Retry loading results</button>}
            </div>}
          {selectedJob?.status === "parsed" && (!properties || !dataState.ready) && activeView !== "density" ? (
            <div className="opening-results-placeholder" aria-busy={loadingDetails || (!dataState.ready && !selectedScopeError)}>
              <h2>{selectedDetailError || selectedScopeError ? "Results could not be loaded" : "Preparing your results"}</h2>
              <p>{selectedDetailError || selectedScopeError || `Loading results for ${selectedJob.name}.`}</p>
              {(selectedDetailError || selectedScopeError) && <button type="button" onClick={retryResultLoading}>Retry loading results</button>}
            </div>
          ) : <WorkspaceContent
            key={`${viewJob?.id ?? "empty"}:${viewJob?.result_revision ?? properties?.catalog?.revision ?? "legacy"}`}
            onNavigate={setActiveView}
            activeView={activeView}
            job={viewJob}
            properties={activeView === "density" && !dataState.ready ? null : properties}
            visibleKeys={visibleKeys}
            focusedProperty={focusedProperty}
            onFocusProperty={setFocusedProperty}
            tables={activeView === "density" && !dataState.ready ? [] : tables}
            provenance={provenance}
            snapshots={snapshots}
            comparisonPath={batch?.comparison_path ?? null}
            exportOptions={exports}
            plugins={WORKBENCH_MODULE_PLUGINS}
            ensureProperties={ensureProperties}
            tableSource={tableSource}
          />}
        </main>

        {inspectorOpen && (
          <div className="inspector-backdrop" role="presentation" onMouseDown={() => setInspectorOpen(false)}>
            <InspectorPanel
              job={viewJob}
              properties={properties}
              selectedProperties={selectedProperties}
              focusedProperty={focusedProperty}
              onFocusProperty={setFocusedProperty}
              onToggleProperty={toggleProperty}
              onSelectAll={selectAllProperties}
              onClearProperties={clearProperties}
              exports={exports}
              onExports={setExports}
              outputDir={outputDir}
              onOutputDir={setOutputDir}
              pluginOptions={pluginOptions}
              pluginValues={pluginValues}
              onPluginValues={setPluginValues}
              onParse={() => void runIntake(handleParse)}
              onClose={() => setInspectorOpen(false)}
            />
          </div>
        )}
      </div>}
    </div>
  );
}

function splitPaths(text: string) {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function preferredDialogDirectory(files: DiscoveredFile[], pathText: string) {
  const candidate = files[0]?.parent || splitPaths(pathText)[0] || "";
  if (!candidate) {
    return null;
  }
  return candidate.replace(/[\\/][^\\/]*\.(out|log)$/i, "");
}

function filesToPendingJobs(files: DiscoveredFile[]): WorkbenchJob[] {
  return files.map((file) => ({
    id: file.path,
    batch_id: "",
    path: file.path,
    name: file.name,
    status: "discovered"
  }));
}

function batchCompletionMessage(batch: WorkbenchBatch) {
  const parsed = batch.jobs.filter((job) => job.status === "parsed").length;
  const failed = batch.jobs.filter((job) => job.status === "failed").length;
  const warnings = batch.jobs.reduce((total, job) => total + (job.warnings?.length ?? 0), 0);
  const parts = [`Parsed ${parsed} of ${batch.jobs.length} file(s).`];
  if (failed) {
    parts.push(`${failed} failed.`);
  }
  if (warnings) {
    parts.push(`${warnings} warning(s).`);
  }
  return parts.join(" ");
}

export default App;
