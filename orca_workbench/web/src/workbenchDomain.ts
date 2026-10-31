import type { ExportOptions, PropertiesResponse } from "./api";
import type { WorkbenchModuleId, WorkbenchModuleManifestEntry, WorkbenchModulePlugin } from "./workbenchModules/types";

export const defaultExportOptions: ExportOptions = {
  output_dir: null,
  write_json: false,
  write_csv: false,
  write_markdown: false,
  write_hdf5: false,
  compare_markdown: false,
  detail_scope: "auto"
};

export const FREE_ELECTRON_G = 2.00231930436256;
export const CM1_TO_MHZ = 29979.2458;
export const EPR_MAX_RHOMBICITY = 1 / 3;
export const EPR_DEFAULT_MW_FREQ_GHZ = 9.5;
export const EPR_FIELD_MT_PER_GHZ_OVER_G = 71.4477;
export const GAS_CONSTANT_KCAL_MOL_K = 0.00198720425864083;
export const DIPOLE_AU_TO_DEBYE = 2.541746473;
export const DEFAULT_ORBITAL_WINDOW = 7;
export const MIN_ORBITAL_WINDOW = 1;
export const MAX_ORBITAL_WINDOW = 80;
export const ORBITAL_LABEL_MIN_GAP = 22;

export type WorkspaceView = WorkbenchModuleId;

export type DomainItem = {
  id: WorkspaceView;
  label: string;
  hint: string;
  count: number;
  available: boolean;
  tone: WorkbenchModuleManifestEntry["tone"];
};

export type TableColumnRole = "index" | "atom" | "coordinate" | "energy" | "intensity" | "charge" | "spin" | "frequency" | "label" | "numeric" | "text";

export type TableColumnProfile = {
  name: string;
  role: TableColumnRole;
  numericCount: number;
  missingCount: number;
  uniqueCount: number;
  min: number | null;
  max: number | null;
  example: string;
};

export type TableFamilySummary = {
  family: string;
  count: number;
  rows: number;
  representative: string;
};

export type SpectrumCurvePoint = {
  x: number;
  y: number;
};

export type TableReuseProtocolManifest = {
  schema: string;
  createdBy: string;
  activeTable: {
    id: string;
    title: string;
    path: string;
    propertyKey: string;
    family: string;
    rows: number;
    columns: number;
  };
  tableSchema: {
    fields: Array<{
      name: string;
      title: string;
      type: string;
      format: string;
      role: TableColumnRole;
      unit: string | null;
      description: string;
      example: string;
      constraints: Record<string, unknown>;
    }>;
    missingValues: string[];
    primaryKey: string[];
  };
  quality: {
    numericColumns: number;
    missingCells: number;
    totalCells: number;
    completeness: number;
    filteredRows: number;
    activeFilter: string;
  };
  library: {
    tableCount: number;
    rowCount: number;
    columnCount: number;
    families: TableFamilySummary[];
  };
  exportContract: {
    csvFilename: string;
    csvDialect: Record<string, unknown>;
    scope: string;
    filteredExport: boolean;
  };
  reproducibility: {
    caveats: string[];
    researchAnchors: string[];
  };
};

export type RawShapeSummary = {
  scalarCount: number;
  numericCount: number;
  stringCount: number;
  booleanCount: number;
  nullCount: number;
  arrayCount: number;
  objectCount: number;
  rowArrayCount: number;
  rowCount: number;
  maxDepth: number;
  sampledNodes: number;
  byteLength: number;
  clipped: boolean;
};

export type RawSectionSummary = {
  key: string;
  title: string;
  category: string;
  shapeLabel: string;
  detail: string;
  shape: RawShapeSummary;
};

export type RawPathHighlight = {
  path: string;
  kind: string;
  count: number;
  detail: string;
};

export type RawPayloadProtocolManifest = {
  schema: string;
  createdBy: string;
  source: {
    sourcePath: string;
    sourceRelpath: string;
    jobName: string;
    selectedSectionCount: number;
    availableSectionCount: number;
  };
  selectedScope: {
    keys: string[];
    categories: Array<{ category: string; count: number }>;
    clippedPreview: boolean;
  };
  shape: {
    selected: RawShapeSummary;
    snapshots: RawShapeSummary;
  };
  sectionTaxonomy: RawSectionSummary[];
  pathHighlights: RawPathHighlight[];
  tableReuse: {
    tableCount: number;
    rowCount: number;
    families: TableFamilySummary[];
  };
  readiness: ProvenanceRecordRow[];
  reuseContract: {
    exports: string[];
    caveats: string[];
    researchAnchors: string[];
  };
};

export type OverviewModuleDigest = {
  id: WorkspaceView;
  label: string;
  category: WorkbenchModulePlugin["category"];
  tone: DomainItem["tone"];
  count: number;
  available: boolean;
  contract: string;
  priority: string;
  sources: number;
  presentationQuestion: string;
  presentationView: string;
  presentationCaution: string;
};

export type OverviewPluginArchitectureRow = {
  id: WorkspaceView;
  label: string;
  category: WorkbenchModulePlugin["category"];
  tone: DomainItem["tone"];
  status: ProvenanceAuditStatus;
  evidenceCount: number;
  available: boolean;
  readiness: {
    present: number;
    total: number;
    status: ModuleEvidenceReadiness["status"];
  };
  runtime: {
    registered: boolean;
    hasRenderer: boolean;
    hasAvailabilityGate: boolean;
    parserBoundary: string;
  };
  contract: {
    scientificContract: string;
    primaryQuestion: string;
    firstView: string;
    auditSignal: string;
    caution: string;
  };
  exports: string[];
  researchSources: string[];
  caveat: string;
};

export type OverviewPluginArchitectureManifest = {
  schema: string;
  createdBy: string;
  generatedAt: string;
  source: {
    jobName: string;
    sourcePath: string;
    selectedParserGroups: number;
    tableDatasets: number;
    tableRows: number;
  };
  summary: {
    moduleCount: number;
    scientificModuleCount: number;
    availableScientificModules: number;
    readyModules: number;
    warningModules: number;
    missingModules: number;
    runtimeRegisteredModules: number;
    modulesWithExports: number;
    modulesWithResearchSources: number;
  };
  architectureRows: OverviewPluginArchitectureRow[];
  researchAnchors: string[];
  caveats: string[];
};

export type ProvenanceAuditStatus = "ok" | "warn" | "missing";

export type ProvenanceAuditStep = {
  label: string;
  detail: string;
  evidence: string;
  status: ProvenanceAuditStatus;
};

export type ProvenanceRecordRow = {
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type ProvenanceAuditProtocolManifest = {
  schema: string;
  createdBy: string;
  source: {
    sourcePath: string;
    sourceRelpath: string;
    orcaVersion: string;
    host: string;
    startedAt: string;
    inputName: string;
    inputKeywords: string[];
    inputBlocks: string[];
  };
  provModel: {
    namespace: string;
    entities: Array<Record<string, unknown>>;
    activities: Array<Record<string, unknown>>;
    agents: Array<Record<string, unknown>>;
    relations: Array<Record<string, unknown>>;
  };
  roCrateDraft: {
    context: string;
    rootDataEntity: Record<string, unknown>;
    dataEntities: Array<Record<string, unknown>>;
    contextualEntities: Array<Record<string, unknown>>;
  };
  fairReadiness: {
    rows: ProvenanceRecordRow[];
    dimensions: Array<Record<string, unknown>>;
  };
  qcschemaMapping: {
    topology: string;
    model: string;
    basis: string;
    properties: string[];
    wavefunction: string[];
    tables: number;
    snapshots: string[];
  };
  parserPayload: {
    parsedSections: string[];
    visibleSections: string[];
    tableCount: number;
    tableRows: number;
    warningCount: number;
    warnings: string[];
    backendArtifacts: string[];
    rawAppendixChars: number;
  };
  reproducibility: {
    auditRows: ProvenanceRecordRow[];
    lineageSteps: ProvenanceAuditStep[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type ExportAssetRow = {
  id: string;
  label: string;
  kind: string;
  status: ProvenanceAuditStatus;
  detail: string;
  actionLabel?: string;
  filename?: string;
  onDownload?: () => void;
};

export type DensityVisualizationProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type DensityProtocolSurface = {
  key: string;
  label: string;
  command: string;
  format: string;
  isovalue: number;
  grid: string;
  palette: string;
  caveat: string;
};

export type DensityClaimRouteRow = {
  key: string;
  route: string;
  status: ProvenanceAuditStatus;
  claimTarget: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
};

export type DensityClaimRouteMatrixManifest = {
  schema: string;
  source: {
    stages: string;
    densityKinds: string;
    sourceDensity: string | null;
    sourceName: string;
    trustworthyTriples: boolean;
  };
  routeCount: number;
  readyRoutes: number;
  warningRoutes: number;
  missingRoutes: number;
  rows: DensityClaimRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type DensityVisualizationProtocolManifest = {
  schema: string;
  provenance: {
    stages: string;
    densityKinds: string;
    analysisCount: number;
    trustworthyTriples: boolean;
    sourceDensity: string | null;
    sourceName: string;
  };
  artifacts: {
    cards: Array<{
      key: string;
      label: string;
      ready: boolean;
      kind: string;
      detail: string;
      note: string;
    }>;
    readyCount: number;
    missingCount: number;
    sidecars: Array<{
      role: string;
      file: string;
      sizeBytes: number | null;
    }>;
  };
  plotting: {
    sourceName: string;
    defaultFormat: string;
    defaultGrid: string;
    defaultIsovalue: number;
    recommendedSurfaces: DensityProtocolSurface[];
  };
  claimRouteMatrix: DensityClaimRouteMatrixManifest;
  dipoles: {
    count: number;
    rows: Array<{
      label: string;
      magnitude: number | null;
      vector: { x: number | null; y: number | null; z: number | null };
      energy: number | null;
      stage: string;
      densityKind: string;
    }>;
  };
  populationPasses: {
    count: number;
    rows: Array<{
      stage: string;
      densityKind: string;
      method: string;
      level: string;
      inputElectronDensityFile: string;
      optimizationCycle: number | null;
      lines: string;
    }>;
  };
  reproducibility: {
    protocolRows: DensityVisualizationProtocolRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type ModuleEvidenceItemReadiness = {
  label: string;
  present: boolean;
  detail: string;
};

export type ModuleEvidenceReadiness = {
  present: number;
  total: number;
  ratio: number;
  status: "ready" | "partial" | "missing";
  items: ModuleEvidenceItemReadiness[];
};

export function getMetadataObject(properties: PropertiesResponse | null) {
  const metadata = properties?.properties.metadata;
  return isRecordObject(metadata) ? metadata : null;
}

export function getJobSnapshotObject(properties: PropertiesResponse | null) {
  const snapshot = properties?.properties.job_snapshot;
  return isRecordObject(snapshot) ? snapshot : null;
}

export function getContextObject(properties: PropertiesResponse | null) {
  const context = properties?.properties.context;
  return isRecordObject(context) ? context : null;
}

export function getBasisSetObject(properties: PropertiesResponse | null) {
  const basis = properties?.properties.basis_set;
  return isRecordObject(basis) ? basis : null;
}

function isRecordObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export type EprTermChip = {
  label: string;
  detail: string;
  tone: "good" | "warn" | "muted";
};

export type EprGateTone = "good" | "warn" | "muted";

export type EprGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: EprGateTone;
};

export type EprInterpretationGate = {
  tone: EprGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: EprGateRow[];
  reportRows: EprGateRow[];
};

export type EprClaimRouteRow = {
  key: string;
  route: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
  tone: EprGateTone;
};

export type EprSimulationProtocolManifest = {
  schema: string;
  createdBy: string;
  scientificScope: {
    model: string;
    reference: string;
    basis: string;
    charge: number | null;
    multiplicity: number | null;
    spinS: number | null;
    source: string;
  };
  interpretationGate: EprInterpretationGate;
  simulationProtocol: {
    rows: EprGateRow[];
    readiness: {
      spinSystemBlocksReady: number;
      requiredBlocks: string[];
      missingBlocks: string[];
    };
  };
  claimRouteMatrix: EprClaimRouteRow[];
  spinHamiltonian: {
    g: Record<string, unknown>;
    zfs: Record<string, unknown>;
    hyperfine: Record<string, unknown>;
    qdpt: Record<string, unknown>;
  };
  easySpin: {
    filename: string;
    text: string;
    assumptions: string[];
    xBandPreview: Record<string, unknown>;
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type CoupledGateTone = "good" | "warn" | "muted";

export type CoupledGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: CoupledGateTone;
};

export type CoupledInterpretationGate = {
  tone: CoupledGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: CoupledGateRow[];
  reportRows: CoupledGateRow[];
};

export type CoupledProtocolRow = CoupledGateRow & {
  status: CoupledGateTone;
};

export type CoupledReportProtocolManifest = {
  schema: string;
  createdBy: string;
  scientificScope: {
    method: string;
    reference: string;
    basis: string;
    molecularState: {
      charge: number | null;
      multiplicity: number | null;
    };
    source: string;
  };
  reportGate: {
    verdict: string;
    status: CoupledGateTone;
    caveatCount: number;
    evidence: CoupledProtocolRow[];
  };
  groundState: Record<string, unknown>;
  corrections: Record<string, unknown>;
  locality: Record<string, unknown>;
  excitedStates: Record<string, unknown>;
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type CasscfGateTone = "good" | "warn" | "muted";

export type CasscfGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: CasscfGateTone;
};

export type CasscfInterpretationGate = {
  tone: CasscfGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: CasscfGateRow[];
  reportRows: CasscfGateRow[];
};

export type CasscfProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type CasscfClaimRouteRow = {
  key: string;
  route: string;
  status: ProvenanceAuditStatus;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
};

export type CasscfClaimRouteMatrixManifest = {
  schema: string;
  activeSpace: {
    casLabel: string;
    activeElectrons: number | null;
    activeOrbitals: number | null;
    activeRange: string;
  };
  routeCount: number;
  readyRoutes: number;
  warningRoutes: number;
  missingRoutes: number;
  rows: CasscfClaimRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type CasscfReportProtocolManifest = {
  schema: string;
  interpretationGate: {
    verdict: string;
    claim: string;
    recommendation: string;
    caveat: string;
    evidence: CasscfGateRow[];
    reportRows: CasscfGateRow[];
  };
  activeSpace: {
    casLabel: string;
    activeElectrons: number | null;
    activeOrbitals: number | null;
    activeRange: string;
    activeOrbitalCount: number;
    noonRows: Array<{
      index: number;
      label: string;
      occupation: number | null;
      energyEv: number | null;
      active: boolean;
      quality: string;
      leadingCharacter: string;
    }>;
    activeSpaceCaveat: string;
  };
  stateModel: {
    multiplicities: string[];
    stateBlockCount: number;
    stateAssignmentCount: number;
    stateTableCount: number;
    dominantConfigurations: Array<Record<string, unknown>>;
  };
  convergence: {
    converged: boolean | null;
    macroIterationCount: number;
    finalGradientNorm: number | null;
    finalMaxGradient: number | null;
    gapExternalActiveEh: number | null;
    gapActiveInternalEh: number | null;
    activeSpaceChangedRisk: boolean;
    localMinimumCaveat: string;
  };
  dynamicCorrelation: {
    nevpt2Present: boolean;
    qdNevpt2Present: boolean;
    pt2Method: string;
    comparedStateCount: number;
    maxCorrectionEv: number | null;
    qdShiftedStateCount: number;
    pt2Orbitals: string;
  };
  qdptSoc: {
    qdptBlockCount: number;
    levelCount: number;
    gMatrixCount: number;
    dTensorCount: number;
    modes: string[];
    caveat: string;
  };
  densityHandoff: {
    populationPassCount: number;
    qdPopulationAnalysis: string;
    qdNaturalOrbitals: string;
      actConstraints: string;
  };
  claimRouteMatrix: CasscfClaimRouteMatrixManifest;
  reproducibility: {
    protocolRows: CasscfProtocolRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type EprHyperfineSummaryRow = {
  label: string;
  easySpinNucleus: string;
  principalMHz: Array<number | null>;
  isoMHz: number | null;
  magnitude: number;
  hasEfg: boolean;
};

export type EprFieldWindowRow = {
  label: string;
  g: number;
  fieldMt: number;
  deltaG: number;
  rank: number;
};

export type EprFieldWindowPreview = {
  frequencyGHz: number;
  rows: EprFieldWindowRow[];
  minMt: number | null;
  maxMt: number | null;
  centerMt: number | null;
  sweepMt: number | null;
};

export type NumericPoint = {
  label: string;
  path: string;
  value: number;
};

export type EnergyUnit = "eV" | "hartree" | "kcal/mol" | "kj/mol";

export type ElectrostaticsProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type ElectrostaticsClaimRouteRow = {
  key: string;
  label: string;
  status: ProvenanceAuditStatus;
  claim: string;
  evidence: string;
  requiredEvidence: string;
  handoff: string;
  caveat: string;
};

export type ElectrostaticsClaimRouteManifest = {
  schema: string;
  routeCount: number;
  readyRoutes: number;
  warningRoutes: number;
  missingRoutes: number;
  rows: ElectrostaticsClaimRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type ElectrostaticsProtocolManifest = {
  schema: string;
  reportGate: {
    status: ProvenanceAuditStatus;
    caveatCount: number;
    rows: ElectrostaticsProtocolRow[];
  };
  dipole: {
    magnitudeDebye: number | null;
    vectorDebye: { x: number | null; y: number | null; z: number | null };
    method: string;
    densityType: string;
    level: string;
    blockCount: number;
    components: Array<Record<string, unknown>>;
    rotationalAxesDebyeOrAu: { x: number | null; y: number | null; z: number | null };
    rotationalConstantsCm1: number[];
    rotationalConstantsMHz: number[];
  };
  frameAndGeometry: {
    atomCount: number;
    bondCount: number;
    visualAnchor: string;
    caveat: string;
  };
  environment: {
    model: string;
    solvent: string;
    epsilon: number | null;
    refractiveIndex: number | null;
    surfaceType: string;
  };
  espSurface: {
    densityCubeReady: boolean;
    espCubeReady: boolean;
    recommendedCarrier: string;
    isovalueAu: number;
    colorScale: string;
    caveat: string;
  };
  claimRoutes: {
    routeCount: number;
    readyRoutes: number;
    warningRoutes: number;
    missingRoutes: number;
    rows: ElectrostaticsClaimRouteRow[];
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type SetupProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type SetupProtocolManifest = {
  schema: string;
  reportGate: {
    status: ProvenanceAuditStatus;
    caveatCount: number;
    rows: SetupProtocolRow[];
  };
  modelContract: {
    method: string;
    levelOfTheory: string;
    calculationType: string;
    calculationFamily: string;
    referenceType: string;
    isUnrestricted: boolean;
  };
  molecularState: {
    charge: number | null;
    multiplicity: number | null;
    nElectrons: number | null;
    atomCount: number | null;
    composition: Array<{ symbol: string; count: number; basisGroups: string[] }>;
    symmetry: Record<string, unknown>;
  };
  inputContract: {
    inputName: string;
    structureType: string;
    structureSource: string;
    tokens: Array<Record<string, unknown>>;
    blocks: Array<Record<string, unknown>>;
  };
  basisContract: {
    basislessModel: boolean;
    slots: Array<Record<string, unknown>>;
    nBasisFunctions: number | null;
    nShells: number | null;
    maxAngularMomentum: string;
    ecpPresent: boolean;
  };
  provenance: {
    sourcePath: string;
    sourceRelpath: string;
    orcaVersion: string;
    host: string;
    startTime: string;
    parserWarnings: string[];
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type SpinChannel = "restricted" | "alpha" | "beta";

export type OrbitalPoint = {
  index: number;
  label: string;
  energy: number;
  energyEh: number | null;
  occupation: number | null;
  spin: SpinChannel;
  irrep: string | null;
};

export type OrbitalGroup = {
  orbitals: OrbitalPoint[];
  meanEnergyEv: number;
  meanOccupation: number | null;
  occupied: boolean;
  occupationClass: "doubly-occupied" | "singly-occupied" | "fractional" | "empty" | "unknown";
  labels: string[];
  irreps: string[];
};

export type OrbitalSetAnalysis = {
  spin: SpinChannel | "combined";
  orbitals: OrbitalPoint[];
  frontier: OrbitalPoint[];
  groups: OrbitalGroup[];
  homo: OrbitalPoint | null;
  lumo: OrbitalPoint | null;
  gapEv: number | null;
  fractionalCount: number;
  occupationRange: { min: number; max: number } | null;
};

export type OrbitalDiagnosticTone = "good" | "warn" | "muted";

export type OrbitalGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: OrbitalDiagnosticTone;
};

export type OrbitalClaimLanguageRow = {
  key: string;
  label: string;
  verdict: "safe" | "qualified" | "forbidden";
  phrase: string;
  replacement: string;
  evidence: string;
  tone: OrbitalDiagnosticTone;
};

export type OrbitalFigureTargetRow = {
  key: string;
  priority: number;
  target: string;
  spin: SpinChannel | "combined";
  orbitalIndex: number | null;
  operator: number | "none";
  plotType: "MO" | "UNO" | "density" | "spin-density";
  status: "ready" | "generate" | "blocked";
  reason: string;
  evidence: string;
  sourceRoute: string;
  figureProtocol: string;
  caveat: string;
  tone: OrbitalDiagnosticTone;
};

export type OrbitalFigureTargetMatrixManifest = {
  schema: string;
  sourceName: string;
  generatedAt: string;
  counts: {
    total: number;
    ready: number;
    generate: number;
    blocked: number;
  };
  rows: OrbitalFigureTargetRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type OrbitalSurfaceHandoffStatus = "ready" | "generate" | "blocked";

export type OrbitalSurfaceHandoffRow = {
  key: string;
  route: string;
  status: OrbitalSurfaceHandoffStatus;
  viewerTarget: string;
  source: string;
  action: string;
  evidence: string;
  reportingRule: string;
  exportArtifact: string;
  tone: OrbitalDiagnosticTone;
};

export type OrbitalSurfaceHandoffManifest = {
  schema: string;
  sourceName: string;
  generatedAt: string;
  counts: {
    total: number;
    ready: number;
    generate: number;
    blocked: number;
  };
  sourceFiles: {
    outputFileCount: number;
    surfaceFiles: string[];
    orbitalSurfaceFiles: string[];
    wavefunctionFiles: string[];
    moldenFiles: string[];
  };
  selectedTargets: OrbitalFigureTargetRow[];
  rows: OrbitalSurfaceHandoffRow[];
  plotDefaults: {
    format: string;
    grid: string;
    isovalueAu: number;
    phaseColors: string;
    operatorConvention: string;
  };
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type OrbitalInterpretationGate = {
  tone: OrbitalDiagnosticTone;
  verdict: string;
  claimMode: string;
  recommendation: string;
  caveat: string;
  evidence: OrbitalGateRow[];
  protocol: OrbitalGateRow[];
};

export type OrbitalFigureProtocolManifest = {
  schema: string;
  interpretationGate: {
    verdict: string;
    claimMode: string;
    recommendation: string;
    caveat: string;
    evidence: OrbitalGateRow[];
    protocol: OrbitalGateRow[];
  };
  claimLedger: OrbitalClaimLanguageRow[];
  targetMatrix: OrbitalFigureTargetMatrixManifest;
  surfaceHandoff: OrbitalSurfaceHandoffManifest;
  orbitalWindow: {
    unit: EnergyUnit;
    windowSize: number;
    occupationCutoff: number;
    degeneracyToleranceEv: number;
    spinResolved: boolean;
    channelCount: number;
    visibleOrbitalCount: number;
    fractionalOrbitalCount: number;
    combinedGapEv: number | null;
  };
  channelContracts: Array<{
    spin: SpinChannel | "combined";
    orbitalCount: number;
    frontierA: string;
    frontierB: string;
    gapEv: number | null;
    occupationInventory: Record<string, unknown>;
    plotOperator: number;
  }>;
  sourceFiles: {
    sourceName: string;
    sourcePath: string;
    outputFileCount: number;
    surfaceFiles: string[];
    wavefunctionFiles: string[];
    moldenFiles: string[];
  };
  surfaceProtocol: {
    plotTypes: string[];
    operatorConvention: string;
    defaultFormat: string;
    defaultGrid: string;
    defaultIsovalueAu: number;
    defaultPaddingBohr: number;
    recommendedTargets: Array<Record<string, unknown>>;
    commands: string[];
    sidecarStatus: Array<Record<string, unknown>>;
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type GeometryAtom = {
  row: number;
  label: string;
  symbol: string;
  x: number;
  y: number;
  z: number;
  xAng: number;
  yAng: number;
  zAng: number;
};

export type GeometryBond = {
  from: GeometryAtom;
  to: GeometryAtom;
  distanceAng: number;
  bondOrder: number | null;
  source: "parser" | "inferred";
  inferredKind?: "covalent" | "metal-metal";
  orderSourceKey?: string;
  orderSourceLabel?: string;
  orderSourceShortLabel?: string;
  orderSourceKind?: BondOrderSourceKind;
  orderSourceProvenance?: string;
  isIntermolecular?: boolean;
};

export type BondOrderSourceKind = "mayer" | "nbo-mayer" | "wiberg" | "nbi" | "lmo";

export type BondOrderPoint = {
  atomIOrcaIndex?: number;
  atomJOrcaIndex?: number;
  atomISymbol?: string | null;
  atomJSymbol?: string | null;
  key: string;
  sourceKind: BondOrderSourceKind;
  sourceLabel: string;
  atomIRow: number;
  atomJRow: number;
  atomILabel: string;
  atomJLabel: string;
  value: number;
  distanceAng: number | null;
  detail: string;
  provenance: string;
};

export type BondOrderSource = {
  key: string;
  kind: BondOrderSourceKind;
  label: string;
  shortLabel: string;
  provenance: string;
  rows: BondOrderPoint[];
};

export type BondOrderDefinitionSensitivityRow = {
  key: string;
  leftSource: string;
  rightSource: string;
  overlapPairs: number;
  pearson: number | null;
  spearman: number | null;
  meanAbsDelta: number | null;
  rmsDelta: number | null;
  maxAbsDelta: number | null;
  maxDeltaPair: string;
  thresholdFlipCount: number;
  signFlipCount: number;
  detail: string;
  tone: BondingGateTone;
};

export type BondOrderDefinitionSensitivityManifest = {
  schema: string;
  activeSource: string | null;
  threshold: number;
  sourceCount: number;
  comparableSourcePairCount: number;
  rows: BondOrderDefinitionSensitivityRow[];
  summary: {
    worstPair: string | null;
    worstPairRmsDelta: number | null;
    thresholdFlipPairCount: number;
    signFlipPairCount: number;
    lowCorrelationPairCount: number;
  };
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type BondingGateTone = "good" | "warn" | "muted";

export type BondingGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: BondingGateTone;
};

export type BondingInterpretationGate = {
  tone: BondingGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: BondingGateRow[];
  reportRows: BondingGateRow[];
};

export type BondingReportProtocolManifest = {
  schema: string;
  activeSource: {
    key: string;
    kind: BondOrderSourceKind;
    label: string;
    shortLabel: string;
    provenance: string;
    totalRows: number;
    thresholdedRows: number;
  };
  controls: {
    threshold: number;
    hiddenBelowThreshold: number;
    rowLimit: number;
  };
  geometry: {
    atomCount: number;
    thresholdedAtomCount: number;
    rowsWithDistance: number;
    distanceCaveat: string;
  };
  strongestPairs: Array<{
    pair: string;
    value: number;
    distanceAng: number | null;
    detail: string;
  }>;
  valence: {
    rowCount: number;
    strongestFreeValence: {
      label: string;
      source: string;
      totalValence: number | null;
      bondedValence: number | null;
      freeValence: number | null;
    } | null;
  };
  comparisons: {
    sourceCount: number;
    comparablePairCount: number;
    largestSpread: {
      pair: string;
      spread: number;
      values: Array<{ source: string; value: number }>;
    } | null;
  };
  definitionSensitivity: {
    comparableSourcePairCount: number;
    thresholdFlipPairCount: number;
    signFlipPairCount: number;
    lowCorrelationPairCount: number;
    worstPair: string | null;
    worstPairRmsDelta: number | null;
  };
  cautions: string[];
  protocolRows: BondingGateRow[];
  exports: string[];
};

export type GeometryInteractionKind = "hydrogen-bond" | "halogen-contact" | "vdw-contact" | "bond-order-contact";

export type GeometryInteraction = {
  from: GeometryAtom;
  to: GeometryAtom;
  distanceAng: number;
  kind: GeometryInteractionKind;
  strength: number;
  source: "distance" | "bond-order";
  bondOrder: number | null;
};

export type MoleculeProjection = "iso" | "xy" | "xz" | "yz" | "free";

export type MoleculeRepresentationMode = "ball-stick" | "licorice" | "spacefill" | "schematic";

export type MoleculeRadiusModel = "auto" | "covalent" | "vdw";

export type MoleculeMeasurementMode = "distance" | "angle" | "dihedral";

export type MoleculeBondDrawingMode = "clean" | "multiplicity";

export type MoleculeRotation = {
  x: number;
  y: number;
  z: number;
};

export type MoleculeProjectedAtom = {
  atom: GeometryAtom;
  x: number;
  y: number;
  depth: number;
  radius: number;
  /** Molecular scaffold size relative to the shared 50 px/angstrom style. */
  displayScale?: number;
};

export type MoleculeMeasurement = {
  kind: MoleculeMeasurementMode;
  label: string;
  atoms: GeometryAtom[];
  value: number;
  valueLabel: string;
};

export type MoleculeMeasurementRecord = MoleculeMeasurement & {
  id: string;
  sequence: number;
};

export type MoleculeViewerGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeViewerGate = {
  status: ProvenanceAuditStatus;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: MoleculeViewerGateRow[];
  reportRows: MoleculeViewerGateRow[];
};

export type MoleculeViewerDiagnostic = {
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeSurfaceReadinessRow = {
  key: string;
  target: string;
  requirement: string;
  currentEvidence: string;
  viewerAction: string;
  reportingRule: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeViewerCapabilityRow = {
  key: string;
  label: string;
  bestPractice: string;
  currentEvidence: string;
  workbenchRole: string;
  handoff: string;
  source: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeViewerCapabilityManifest = {
  schema: string;
  source: {
    name: string;
    path: string;
  };
  renderer: {
    engine: string;
    role: string;
    atomsVisible: number;
    bondsVisible: number;
    contactsVisible: number;
    projection: MoleculeProjection;
    representation: MoleculeRepresentationMode;
    radiusModel?: MoleculeRadiusModel;
    effectiveRadiusModel?: Exclude<MoleculeRadiusModel, "auto">;
    labels: boolean;
    propertyOverlay: string;
    dipoleVector: boolean;
  };
  capabilityRows: MoleculeViewerCapabilityRow[];
  researchAnchors: string[];
  exports: string[];
};

export type MoleculeViewerHandoffRow = {
  key: string;
  target: string;
  useCase: string;
  recipe: string;
  evidence: string;
  reportingRule: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeViewerHandoffManifest = {
  schema: string;
  source: {
    name: string;
    path: string;
  };
  coordinatePackage: {
    format: "xyz";
    atomCount: number;
    visibleAtomCount: number;
    hiddenAtomCount: number;
    file: string;
    unit: "angstrom";
  };
  sceneState: {
    projection: MoleculeProjection;
    representation: MoleculeRepresentationMode;
    radiusModel?: MoleculeRadiusModel;
    effectiveRadiusModel?: Exclude<MoleculeRadiusModel, "auto">;
    labels: boolean;
    propertyOverlay: string;
    dipoleVector: boolean;
    measurement: string;
  };
  rows: MoleculeViewerHandoffRow[];
  xyzPreview: string;
  researchAnchors: string[];
  exports: string[];
};

export type MoleculeRenderBudgetRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  action: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeRenderBudgetManifest = {
  schema: string;
  renderer: {
    engine: string;
    representation: MoleculeRepresentationMode;
    radiusModel?: MoleculeRadiusModel;
    effectiveRadiusModel?: Exclude<MoleculeRadiusModel, "auto">;
    projection: MoleculeProjection;
    width: number;
    height: number;
  };
  scene: {
    atomsVisible: number;
    bondsVisible: number;
    contactsVisible: number;
    atomLabelsDisplayed: number;
    propertyLabelsDisplayed: number;
    measurementPicks: number;
    estimatedSvgElements: number;
    complexityScore: number;
  };
  policy: {
    atomLabelPolicy: string;
    webglHandoff: boolean;
    thresholds: Record<string, number>;
  };
  rows: MoleculeRenderBudgetRow[];
  researchAnchors: string[];
  exports: string[];
};

export type MoleculeSurfaceReadinessManifest = {
  schema: string;
  source: {
    name: string;
    path: string;
    outputFileCount: number;
  };
  coordinateEvidence: {
    parsedAtomCount: number;
    xyzArtifacts: string[];
  };
  volumetricArtifacts: {
    surfaceFiles: string[];
    electronDensityFiles: string[];
    spinDensityFiles: string[];
    espFiles: string[];
    orbitalSurfaceFiles: string[];
    wavefunctionFiles: string[];
    densityContainerFiles: string[];
  };
  activeAtomOverlay: {
    label: string;
    kind: string;
    caveat: string;
  };
  readinessRows: MoleculeSurfaceReadinessRow[];
  recipeLines: string[];
  researchAnchors: string[];
  exports: string[];
};

export type MoleculeAtomNeighbor = {
  key: string;
  atom: GeometryAtom;
  label: string;
  distanceAng: number;
  detail: string;
  tone: "bond" | "contact" | "near";
};

export type MoleculeAtomEnvironmentRow = {
  key: string;
  label: string;
  relation: string;
  distanceAng: number;
  valueLabel: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type MoleculeAtomEnvironmentAudit = {
  status: ProvenanceAuditStatus;
  cards: MoleculeViewerGateRow[];
  rows: MoleculeAtomEnvironmentRow[];
};

export type MoleculeViewProtocolManifest = {
  schema: string;
  coordinate_unit: string;
  geometry_source?: { table_id: string; path: string; association: "explicit" | "unverified" } | null;
  camera: {
    projection: MoleculeProjection;
    view_box: string;
    fit_inset?: MoleculeFitInset;
    free_rotation_rad: MoleculeRotation | null;
    zoom: number;
    pan: { x: number; y: number };
    focused_view: boolean;
    inertial_rotation: boolean;
    motion_state: string;
    orientation_convention?: string;
    orientation_matrix?: number[][];
    orientation_axes?: Array<{
      key: string;
      label: string;
      screen_right: number;
      screen_up: number;
      toward_viewer: number;
      facing: string;
    }>;
  };
  scene: {
    representation: string;
    atoms_total: number;
    atoms_visible: number;
    hidden_atoms: number;
    hide_all_hydrogen: boolean;
    hide_carbon_hydrogen: boolean;
    labels: boolean;
    orientation_triad: boolean;
    depth_cueing: string;
    depth_cue_mode?: string;
    depth_cue_strength?: number;
    selection_model: string;
    render_budget: string;
    element_color_scheme?: string;
    radius_model?: MoleculeRadiusModel;
    effective_radius_model?: Exclude<MoleculeRadiusModel, "auto">;
    element_color_palette?: {
      key: string;
      label: string;
      short_label: string;
      provenance: string;
      description: string;
      elements: Array<{
        symbol: string;
        count: number;
        color: string;
        stroke: string;
      }>;
    };
  };
  connectivity: {
    bonds_total: number;
    bonds_visible: number;
    parser_bonds: number;
    inferred_display_bonds: number;
    parser_bond_order_values: number;
    bond_order_widths: boolean;
    bond_order_value_labels?: boolean;
    bond_order_value_label_color?: string;
    bond_drawing_mode?: MoleculeBondDrawingMode;
    visible_bond_classes?: string[];
    hidden_bond_classes?: string[];
    bond_class_counts?: Record<string, number>;
    selected_bond_order_source: {
      key: string;
      kind: BondOrderSourceKind;
      label: string;
      short_label: string;
      rows_total: number;
      cutoff_abs_bo: number;
      provenance: string;
    } | null;
  };
  contacts: {
    contacts_total: number;
    contacts_visible: number;
    interfragment_layer: boolean;
  };
  property_overlay: {
    id: string;
    label: string;
    kind: string;
    mapped_atoms: number;
    min: number | null;
    max: number | null;
    net: number | null;
    palette?: {
      key: string;
      label: string;
      short_label: string;
      negative: string;
      zero: string;
      positive: string;
      gradient_stops: Array<{ offset: string; color: string }>;
      provenance: string;
    };
    provenance: string;
    caveat: string;
  };
  global_vector_overlay: {
    dipole: {
      available: boolean;
      visible: boolean;
      visual_scale: number;
      magnitude_Debye: number | null;
      vector_Debye: { x: number | null; y: number | null; z: number | null };
      method: string;
      density_type: string;
      caveat: string;
    };
  };
  selected_atom: {
    row: number;
    symbol: string;
    coordinates_A: [number, number, number];
  } | null;
  measurement: {
    mode: MoleculeMeasurementMode;
    value: number | null;
    value_label: string | null;
    labels_visible?: boolean;
    value_color?: string;
    atom_order: string[];
    selected_rows: number[];
  };
  measurements: {
    id: string;
    sequence: number;
    mode: MoleculeMeasurementMode;
    value: number;
    unit: "angstrom" | "degree";
    value_label: string;
    atom_rows: number[];
    atom_order: string[];
    coordinates_A: [number, number, number][];
  }[];
  standalone_scene?: {
    schema: string;
    width: number;
    height: number;
    fit_inset?: MoleculeFitInset;
    projection: MoleculeProjection;
    rotation_rad: MoleculeRotation;
    zoom?: number;
    pan?: { x: number; y: number };
    orientation_convention?: string;
    orientation_matrix?: number[][];
    orientation_axes?: Array<{
      key: string;
      label: string;
      color: string;
      screen_right: number;
      screen_up: number;
      toward_viewer: number;
      facing: string;
    }>;
    representation: MoleculeRepresentationMode;
    radius_model?: MoleculeRadiusModel;
    effective_radius_model?: Exclude<MoleculeRadiusModel, "auto">;
    bond_drawing_mode?: MoleculeBondDrawingMode;
    depth_cue_mode?: string;
    depth_cue_strength?: number;
    element_color_scheme: string;
    element_color_palette?: {
      key: string;
      label: string;
      short_label: string;
      provenance: string;
      description: string;
      elements: Array<{
        symbol: string;
        count: number;
        color: string;
        stroke: string;
      }>;
    };
    property_overlay: {
      id: string;
      label: string;
      kind: string;
      max_abs: number | null;
      palette?: {
        key: string;
        label: string;
        short_label: string;
        negative: string;
        zero: string;
        positive: string;
        gradient_stops: Array<{ offset: string; color: string }>;
        provenance: string;
      };
      provenance: string;
    };
    atoms: Array<{
      row: number;
      label: string;
      symbol: string;
      x: number;
      y: number;
      z: number;
      fill: string;
      covalent_radius_A?: number;
      vdw_radius_A?: number;
      display_radius_px?: number;
      property_value: number | null;
      property_label: string | null;
    }>;
    bonds: Array<{
      from: number;
      to: number;
      bond_order: number | null;
      source: string;
      class: string;
      is_intermolecular: boolean;
    }>;
    bond_class_visibility?: Record<string, boolean>;
    bond_class_counts?: Record<string, number>;
    dipole: {
      available: boolean;
      visible: boolean;
      visual_scale: number;
      magnitude_Debye: number | null;
      vector_Debye: { x: number | null; y: number | null; z: number | null };
    };
  };
  protocol_rows: MoleculeViewerGateRow[];
};

export type MoleculeFitInset = {
  left: number;
  right: number;
  top: number;
  bottom: number;
};

export type MoleculeViewProtocolInput = {
  geometrySource?: MoleculeViewProtocolManifest["geometry_source"];
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  bonds?: GeometryBond[];
  interactions: GeometryInteraction[];
  visibleInteractions: GeometryInteraction[];
  activePropertyScheme: ChargeSpinScheme | null;
  propertyPaletteKey: string;
  mappedPropertyAtoms: number;
  elementColorScheme: string;
  projection: MoleculeProjection;
  rotation: MoleculeRotation;
  representationMode: MoleculeRepresentationMode;
  radiusModel: MoleculeRadiusModel;
  hideHydrogens: boolean;
  hideCarbonHydrogens: boolean;
  hiddenHydrogenCount: number;
  showLabels: boolean;
  showBondOrders: boolean;
  showBondOrderLabels: boolean;
  bondOrderLabelColor: string;
  bondDrawingMode: MoleculeBondDrawingMode;
  depthCueMode: string;
  depthCueStrength: number;
  showIntermolecularInteractions: boolean;
  visibleBondClasses: Record<string, boolean>;
  activeBondOrderSource: BondOrderSource | null;
  bondOrderCutoff: number;
  dipole: Record<string, unknown> | null;
  showDipoleVector: boolean;
  dipoleVectorScale: number;
  parserBondOrderCount: number;
  measurementMode: MoleculeMeasurementMode;
  measurementRows: number[];
  measurement: MoleculeMeasurement | null;
  measurementRecords?: MoleculeMeasurementRecord[];
  showMeasurementLabels: boolean;
  measurementColor: string;
  selectedAtom: GeometryAtom | null;
  width: number;
  height: number;
  sceneFitInset: MoleculeFitInset;
  sceneZoom: number;
  scenePan: { x: number; y: number };
  focusMode: boolean;
  inertialRotation: boolean;
  rotationMotion: string;
};

export const DEFAULT_MOLECULE_ROTATION: MoleculeRotation = {
  x: Math.PI / 7,
  y: -Math.PI / 5,
  z: 0
};
export const MOLECULE_ROTATION_SENSITIVITY = 0.0032;
export const MOLECULE_ROTATION_MOMENTUM_DECAY = 0.92;
export const MOLECULE_ROTATION_MOMENTUM_MIN_STEP = 0.0008;
export const MOLECULE_ROTATION_MOMENTUM_MAX_STEP = 0.075;
export const MOLECULE_FULL_LABEL_LIMIT = 32;
export const MOLECULE_SVG_COMFORT_NODE_LIMIT = 700;
export const MOLECULE_SVG_WARN_NODE_LIMIT = 1200;
export const MOLECULE_WEBGL_ATOM_HINT = 250;
export const MOLECULE_WEBGL_NODE_HINT = 1000;

export type PopulationPoint = {
  label: string;
  value: number;
  row: number;
  atomIndex: number | null;
  sourceRow: Record<string, unknown>;
};

export type PopulationGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type PopulationClaimLanguageRow = {
  key: string;
  label: string;
  verdict: "safe" | "qualified" | "forbidden";
  phrase: string;
  replacement: string;
  evidence: string;
  status: ProvenanceAuditStatus;
};

export type PopulationClaimRouteRow = {
  key: string;
  route: string;
  status: ProvenanceAuditStatus;
  claimTarget: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
};

export type PopulationClaimRouteMatrixManifest = {
  schema: string;
  activeScheme: {
    label: string;
    kind: string;
    family: string;
  };
  routeCount: number;
  readyRoutes: number;
  warningRoutes: number;
  missingRoutes: number;
  rows: PopulationClaimRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type PopulationInterpretationGate = {
  status: ProvenanceAuditStatus;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: PopulationGateRow[];
  reportRows: PopulationGateRow[];
};

export type PopulationReportProtocolManifest = {
  schema: string;
  activeTable: {
    title: string;
    propertyKey: string;
    path: string;
    valueColumn: string | null;
    labelColumn: string | null;
    rowCount: number;
    numericRows: number;
  };
  selectedScheme: {
    label: string;
    kind: string;
    family: string;
    familyDetail: string;
    physicalStatus: string;
  };
  diagnostics: {
    net: number | null;
    absSum: number | null;
    balance: PopulationGateRow;
    mappedAtoms: number;
    atomCount: number;
    positiveRows: number;
    negativeRows: number;
    extrema: {
      positive: { label: string; value: number } | null;
      negative: { label: string; value: number } | null;
    };
  };
  crossScheme: {
    schemeCount: number;
    signFlips: number;
    largeSpreads: number;
    largestSpread: {
      label: string;
      spread: number;
      values: Array<{ scheme: string; value: number }>;
    } | null;
    rows: Array<{
      label: string;
      spread: number;
      signClass: string;
      values: Array<{ scheme: string; value: number }>;
    }>;
  };
  reportLanguage: {
    claim: string;
    claimLanguage: string;
    recommendation: string;
    caveat: string;
  };
  claimLedger: PopulationClaimLanguageRow[];
  claimRouteMatrix: PopulationClaimRouteMatrixManifest;
  reproducibility: {
    protocolRows: PopulationGateRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type ChargeSpinKind = "charge" | "spin";

export type ChargeSpinAtomValue = {
  key: string;
  kind: ChargeSpinKind;
  schemeId: string;
  schemeLabel: string;
  atomRow: number;
  atomIndex: number | null;
  symbol: string;
  label: string;
  value: number;
  provenance: string;
  sourceRow: Record<string, unknown>;
};

export type ChargeSpinScheme = {
  id: string;
  label: string;
  kind: ChargeSpinKind;
  provenance: string;
  rows: ChargeSpinAtomValue[];
  net: number;
  min: number;
  max: number;
  maxAbs: number;
  sourcePriority: number;
};

export type ChargeSpinComparison = {
  atomRow: number;
  label: string;
  values: ChargeSpinAtomValue[];
  mean: number;
  spread: number;
  signClass: "consistent" | "sign-flip" | "near-zero";
};

export type ChargeSpinUncertaintyRow = {
  key: string;
  leftScheme: string;
  rightScheme: string;
  sharedAtoms: number;
  pearson: number | null;
  spearman: number | null;
  meanAbsDelta: number | null;
  rmsDelta: number | null;
  maxAbsDelta: number | null;
  maxDeltaAtom: string;
  signFlipCount: number;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinUncertaintyManifest = {
  schema: string;
  kind: ChargeSpinKind;
  activeScheme: string | null;
  schemeCount: number;
  comparablePairCount: number;
  rows: ChargeSpinUncertaintyRow[];
  summary: {
    worstPair: string | null;
    worstPairRmsDelta: number | null;
    signFlipPairCount: number;
    lowCorrelationPairCount: number;
  };
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type ChargeSpinPartitionRow = {
  key: string;
  label: string;
  groupKind: "element" | "component";
  atomCount: number;
  mappedCount: number;
  sum: number;
  absSum: number;
  share: number;
  positiveCount: number;
  negativeCount: number;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinSchemeInsight = {
  family: string;
  confidence: string;
  bestUse: string;
  caution: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinClaimLedgerRow = ChargeSpinProtocolRow;

export type ChargeSpinDecisionRow = {
  key: string;
  claimRoute: string;
  preferredEvidence: string;
  activeEvidence: string;
  useWhen: string;
  failureMode: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinSurfaceBridgeRow = {
  key: string;
  route: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedClaim: string;
  forbiddenClaim: string;
  nextAction: string;
  status: ProvenanceAuditStatus;
};

export type ChargeSpinSurfaceBridgeManifest = {
  schema: string;
  activeScheme: {
    id: string;
    label: string;
    kind: ChargeSpinKind;
    provenance: string;
    rowCount: number;
    net: number;
  };
  surfaceReadiness: {
    densityContainer: boolean;
    electronDensityCube: boolean;
    electrostaticPotentialCube: boolean;
    spinDensityCube: boolean;
    densitySource: string;
    espSource: string;
    spinDensitySource: string;
  };
  rows: ChargeSpinSurfaceBridgeRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type ChargeSpinReportProtocolManifest = {
  schema: string;
  activeScheme: {
    id: string;
    label: string;
    kind: ChargeSpinKind;
    provenance: string;
    rowCount: number;
    mappedAtomCount: number;
    net: number;
    min: number;
    max: number;
    maxAbs: number;
  };
  schemeUniverse: {
    chargeSchemes: string[];
    spinSchemes: string[];
    activeKindSchemeCount: number;
  };
  method: {
    family: string;
    confidence: string;
    bestUse: string;
    caution: string;
    recommendedRoute: string;
    routeDetail: string;
  };
  checks: {
    balance: { value: string; detail: string; status: ProvenanceAuditStatus };
    agreement: { value: string; detail: string; status: ProvenanceAuditStatus };
    signFlipCount: number;
    comparableAtomCount: number;
  };
  claimLedger: ChargeSpinClaimLedgerRow[];
  schemeDecisionMatrix: ChargeSpinDecisionRow[];
  atomExtrema: Array<{ atom: string; value: number; provenance: string }>;
  partitions: Array<{
    label: string;
    groupKind: ChargeSpinPartitionRow["groupKind"];
    atomCount: number;
    mappedCount: number;
    sum: number;
    absoluteShare: number;
    status: ProvenanceAuditStatus;
    detail: string;
  }>;
  localSpin: {
    schemeCount: number;
    rowCount: number;
    strongestRows: Array<{ atom: string; scheme: string; value: number; provenance: string }>;
    caveat: string;
  };
  report: {
    headline: string;
    text: string;
    protocolRows: ChargeSpinProtocolRow[];
    exports: string[];
    caveats: string[];
  };
};

export type MoleculePropertySchemeId = "element" | string;

export type NboLocalizedOrbital = {
  index: number;
  label: string;
  classKey: string;
  classLabel: string;
  occupancy: number | null;
  energyEh: number | null;
  atomRows: number[];
  atomLabel: string;
  sourceRow: Record<string, unknown>;
};

export type NboInteractionPoint = {
  index: number;
  donor: string;
  acceptor: string;
  e2: number | null;
  gap: number | null;
  fock: number | null;
};

export type NboCmoPoint = {
  moIndex: number;
  type: string;
  energyEh: number | null;
  dominant: string;
  dominantPercent: number | null;
  contributions: { label: string; percent: number | null }[];
};

export type NboGateTone = "good" | "warn" | "muted";

export type NboGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: NboGateTone;
};

export type NboClaimLanguageRow = {
  key: string;
  label: string;
  verdict: "safe" | "qualified" | "forbidden";
  phrase: string;
  replacement: string;
  evidence: string;
  tone: NboGateTone;
};

export type NboInterpretationGate = {
  tone: NboGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: NboGateRow[];
  reportRows: NboGateRow[];
};

export type NboClaimRouteStatus = "ready" | "qualify" | "missing";

export type NboClaimRouteRow = {
  key: string;
  label: string;
  status: NboClaimRouteStatus;
  claim: string;
  currentEvidence: string;
  requiredEvidence: string;
  handoff: string;
  caveat: string;
  tone: NboGateTone;
};

export type NboClaimRouteManifest = {
  schema: string;
  generatedAt: string;
  densityLabel: string;
  rows: NboClaimRouteRow[];
  counts: Record<NboClaimRouteStatus, number>;
  researchAnchors: string[];
  caveats: string[];
  exports: string[];
};

export type NboReportProtocolManifest = {
  schema: string;
  provenance: {
    densityLabel: string;
    blockIndex: number | null;
    blockCount: number | null;
    lineStart: number | null;
    stage: string;
    densityKind: string;
    root: string;
    finalSelection: boolean;
    warnings: string[];
  };
  localizedModel: {
    orbitalCount: number;
    classRows: Array<{
      key: string;
      label: string;
      count: number;
      meanOccupancy: number | null;
      minOccupancy: number | null;
      maxOccupancy: number | null;
    }>;
    lewis: {
      totalLewisOccupancy: number | null;
      totalNonLewisOccupancy: number | null;
      nonLewisPercent: number | null;
      caveat: string;
    };
  };
  naturalPopulation: {
    atomCount: number;
    netCharge: number | null;
    extrema: {
      positive: { label: string; charge: number } | null;
      negative: { label: string; charge: number } | null;
    };
    chargeRows: Array<{ label: string; charge: number; configuration: string }>;
    caveat: string;
  };
  donorAcceptor: {
    rowCount: number;
    topRows: Array<{
      donor: string;
      acceptor: string;
      e2KcalMol: number | null;
      gapAu: number | null;
      fockAu: number | null;
    }>;
    caveat: string;
  };
  canonicalBridge: {
    rowCount: number;
    rows: Array<{
      moIndex: number;
      type: string;
      energyEh: number | null;
      dominant: string;
      dominantPercent: number | null;
    }>;
  };
  visualization: {
    atomCount: number;
    archive: string | null;
    surfaceRecipe: string;
    readiness: Array<{ key: string; label: string; ready: boolean; detail: string; note: string }>;
  };
  claimLedger: NboClaimLanguageRow[];
  claimRouteMatrix: NboClaimRouteManifest;
  reproducibility: {
    protocolRows: NboGateRow[];
    caveats: string[];
    exports: string[];
  };
};

export type VibrationGateTone = "good" | "warn" | "muted";

export type VibrationGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: VibrationGateTone;
};

export type VibrationClaimLanguageRow = {
  key: string;
  label: string;
  verdict: "safe" | "qualified" | "forbidden";
  phrase: string;
  replacement: string;
  evidence: string;
  tone: VibrationGateTone;
};

export type VibrationClaimRouteRow = {
  key: string;
  route: string;
  tone: VibrationGateTone;
  claimTarget: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
};

export type VibrationClaimRouteMatrixManifest = {
  schema: string;
  routeCount: number;
  readyRoutes: number;
  warningRoutes: number;
  mutedRoutes: number;
  selectedMode: {
    mode: number | null;
    frequencyCm1: number | null;
    irIntensityKmMol: number | null;
  };
  stationaryPoint: {
    imaginaryCount: number;
    nearZeroCount: number;
    modeCountContract: Record<string, unknown>;
  };
  rows: VibrationClaimRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

export type VibrationInterpretationGate = {
  tone: VibrationGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: VibrationGateRow[];
  reportRows: VibrationGateRow[];
};

export type VibrationFrequencyProtocolManifest = {
  schema: string;
  stationaryPoint: {
    verdict: string;
    claim: string;
    recommendation: string;
    caveat: string;
    imaginaryCount: number;
    nearZeroCount: number;
    modeCountContract: Record<string, unknown>;
  };
  claimLedger: VibrationClaimLanguageRow[];
  claimRouteMatrix: VibrationClaimRouteMatrixManifest;
  selectedMode: {
    mode: number | null;
    frequencyCm1: number | null;
    scaledFrequencyCm1: number | null;
    irIntensityKmMol: number | null;
    classification: string;
    displacementVectors: number;
    maxDisplacement: number | null;
    topContributions: VibrationModeContribution[];
  };
  spectrum: {
    modeCount: number;
    vibrationCount: number;
    irActiveCount: number;
    lineShape: string;
    fwhmCm1: number;
    scalingFactor: number | null;
    parsedScalingFactor?: number | null;
    strongestMode: {
      mode: number | null;
      frequencyCm1: number | null;
      irIntensityKmMol: number | null;
    } | null;
  };
  thermochemistry: {
    temperatureK: number | null;
    pressure: number | null;
    quasiRrho: boolean;
    cutoffFrequencyCm1: number | null;
    qrrhoReferenceFrequencyCm1: number | null;
    zeroPointEnergyKcalMol: number | null;
    finalGibbsFreeEnergyEh: number | null;
  };
  visualState: {
    amplitude: number;
    animationSpeed?: number;
    showVectors: boolean;
  };
  reproducibility: {
    protocolRows: VibrationGateRow[];
    gateEvidence: VibrationGateRow[];
    reportRows: VibrationGateRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type VibrationModeContribution = {
  key: string;
  atomLabel: string;
  share: number;
  magnitude: number;
  vector: string;
};

export type StatePoint = {
  label: string;
  energy: number;
  oscillator: number | null;
  row: number;
};

export type ExcitedTransitionPoint = {
  from: string;
  to: string;
  weight: number | null;
  coefficient: number | null;
  reported: boolean;
};

export type ExcitedNtoPairPoint = {
  from: string;
  to: string;
  occupation: number | null;
  reported: boolean;
};

export type ExcitedStatePoint = {
  state: number;
  label: string;
  method: string;
  manifold: string;
  multiplicity: number | null;
  energyEv: number;
  energyCm1: number | null;
  wavelengthNm: number | null;
  oscillator: number | null;
  energyRank: number | null;
  sSquared: number | null;
  transitions: ExcitedTransitionPoint[];
  transitionWeight: number | null;
  significantTransitionCount: number;
  ntoPairs: ExcitedNtoPairPoint[];
  ntoOccupation: number | null;
  significantNtoPairCount: number;
  ntoOutputFile: string | null;
  ntoConsistent: boolean | null;
};

export type ExcitedGateTone = "good" | "warn" | "muted";

export type ExcitedGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: ExcitedGateTone;
};

export type ExcitedInterpretationGate = {
  tone: ExcitedGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: ExcitedGateRow[];
  reportRows: ExcitedGateRow[];
};

export type ExcitedReportProtocolManifest = {
  schema: string;
  source: {
    method: string;
    manifold: string;
    requestedRoots: string;
    stateCount: number;
    oscillatorRowCount: number;
    transitionCoverage: number;
    ntoCoverage: number;
    rootOrder: string;
  };
  selectedRoot: {
    label: string;
    state: number;
    method: string;
    manifold: string;
    multiplicity: number | null;
    energyEv: number;
    energyCm1: number | null;
    wavelengthNm: number | null;
    oscillator: number | null;
    brightness: string;
    sSquared: number | null;
    leadTransition: {
      from: string;
      to: string;
      weight: number | null;
      coefficient: number | null;
    } | null;
    leadNto: {
      from: string;
      to: string;
      occupation: number | null;
      compactness: string;
      outputFile: string | null;
    } | null;
  } | null;
  transitionEvidence: {
    brightStateCount: number;
    firstBright: { label: string; energyEv: number; oscillator: number | null } | null;
    brightest: { label: string; energyEv: number; oscillator: number | null } | null;
    dominantTransitionRows: number;
    printThresholdCaveat: string;
  };
  ntoEvidence: {
    plotReadyCount: number;
    selectedCompactness: string;
    selectedPairCount: number;
    transitionDensityCaveat: string;
  };
  spectrumLinkage: {
    absorptionRowCount: number;
    broadeningCaveat: string;
  };
  trajectoryRisk: {
    rootOrder: string;
    ntoAlignmentConsistent: boolean | null;
    rootFlipCount: number;
    brightStateChangeCount: number;
    nearDegenerateStepCount: number | null;
    s2s1GapEv: number | null;
  };
  reproducibility: {
    protocolRows: ExcitedGateRow[];
    caveats: string[];
    exports: string[];
  };
};

export type TransitionOrbitalPairPoint = {
  from: string;
  to: string;
  fromIndex: number | null;
  toIndex: number | null;
  fromSpin: string | null;
  toSpin: string | null;
  occupation: number | null;
  normalizedOccupation: number;
  cumulativeOccupation: number;
  reported: boolean;
};

export type TransitionOrbitalStatePoint = {
  id: string;
  source: string;
  sourceKey: string;
  label: string;
  method: string;
  manifold: string;
  state: number | null;
  matchedState: number | null;
  energyEv: number | null;
  energyCm1: number | null;
  wavelengthNm: number | null;
  oscillator: number | null;
  outputFile: string | null;
  printThreshold: number | null;
  pairCount: number;
  significantPairCount: number;
  pairs: TransitionOrbitalPairPoint[];
  leadingOccupation: number | null;
  leadingPairLabel: string;
  totalOccupation: number;
  participationRatio: number | null;
  entropyPairCount: number | null;
  tailOccupation: number | null;
  energyConsistent: boolean | null;
};

export type TransitionOrbitalProtocolRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

export type TransitionOrbitalReportProtocolManifest = {
  schema: string;
  selectedState: {
    label: string;
    source: string;
    method: string;
    state: number | null;
    energyEv: number | null;
    wavelengthNm: number | null;
    oscillator: number | null;
    outputFile: string | null;
  };
  transitionDensity: {
    model: string;
    pairCount: number;
    significantPairCount: number;
    leadingPair: string;
    leadingOccupation: number | null;
    totalOccupation: number;
    participationRatio: number | null;
    entropyPairCount: number | null;
    tailOccupation: number | null;
    compactnessClass: string;
    pairs: Array<Record<string, unknown>>;
  };
  coverage: {
    stateCount: number;
    plotReadyCount: number;
    fragmentedCount: number;
    mixedCount: number;
    compactCount: number;
    energyAlignedCount: number;
  };
  plotting: {
    command: string;
    requestKeyword: string;
    statesKeyword: string;
    thresholdKeyword: string;
    defaultFormat: string;
    defaultIsovalueAu: number;
    caveat: string;
  };
  reproducibility: {
    protocolRows: TransitionOrbitalProtocolRow[];
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type ConformerPoint = {
  conformer: number;
  energy: number;
  degeneracy: number | null;
  printedPercent: number | null;
  percent: number;
  cumulative: number | null;
  boltzmannPercent: number | null;
  boltzmannCumulative: number | null;
  populationDelta: number | null;
};

export type ConformerParsedPoint = Omit<ConformerPoint, "percent">;

export type ConformerGateTone = "good" | "warn" | "muted";

export type ConformerGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: ConformerGateTone;
};

export type ConformerInterpretationGate = {
  tone: ConformerGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: ConformerGateRow[];
  reportRows: ConformerGateRow[];
};

export type ConformerProtocolManifest = {
  schema: string;
  interpretationGate: {
    verdict: string;
    claim: string;
    recommendation: string;
    caveat: string;
    evidence: ConformerGateRow[];
    reportRows: ConformerGateRow[];
  };
  ensemble: {
    conformerCount: number;
    parsedRows: number;
    globalMinimumFound: boolean;
    globalMinimumConformer: number | null;
    dominantConformer: number | null;
    energyWindowKcalMol: number | null;
    maxRelativeEnergyKcalMol: number | null;
    conformersBelowWindow: number | null;
    finalCumulativePercent: number | null;
    effectiveConformerCount: number | null;
    coverageCounts: {
      p90: number | null;
      p95: number | null;
      p99: number | null;
    };
  };
  curation: {
    energyCutoffKcalMol: number;
    populationCutoffPercent: number;
    retainedCount: number;
    retainedPopulationPercent: number;
    excludedCount: number;
    retainedConformers: Array<Record<string, unknown>>;
  };
  weighting: {
    temperatureK: number;
    printedTemperatureK: number | null;
    maxPopulationDeltaPercent: number | null;
    degeneracyAdjustedRows: number;
    allConformers: Array<Record<string, unknown>>;
  };
  thermochemistry: {
    sconfCalMolK: number | null;
    gconfKcalMol: number | null;
    lowestEnergyConformerEh: number | null;
  };
  sidecars: {
    finalEnsembleFile: string | null;
    finalEnsembleResolvedPath: string | null;
    globalMinimumFile: string | null;
    globalMinimumResolvedPath: string | null;
  };
  selectedConformer: {
    conformer: number | null;
    relativeEnergyKcalMol: number | null;
    percentTotal: number | null;
    cumulativePercent: number | null;
    degeneracy: number | null;
    retained: boolean;
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type SurfaceScanPoint = {
  step: number;
  coord: number;
  coordinateValues: number[];
  coordinateLabels: string[];
  actualEnergy: number | null;
  scfEnergy: number | null;
  actualEnergyEh: number | null;
  scfEnergyEh: number | null;
  energy: number;
  optimizedXyzFile: string | null;
  structureFrame: number | null;
};

export type SurfaceScanStructureFrame = {
  frame: number;
  step: number | null;
  comment: string;
  atomCount: number;
  energyEh: number | null;
  atoms: GeometryAtom[];
};

export type SurfaceScanGateTone = "good" | "warn" | "muted";

export type SurfaceScanGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: SurfaceScanGateTone;
};

export type SurfaceScanInterpretationGate = {
  tone: SurfaceScanGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: SurfaceScanGateRow[];
  reportRows: SurfaceScanGateRow[];
};

export type SurfaceScanProtocolManifest = {
  schema: string;
  interpretationGate: {
    verdict: string;
    claim: string;
    recommendation: string;
    caveat: string;
    evidence: SurfaceScanGateRow[];
    reportRows: SurfaceScanGateRow[];
  };
  coordinateContract: {
    mode: string;
    parameterCount: number;
    constrainedOptimizationCount: number;
    simultaneousScan: boolean;
    hasPeriodicTorsion: boolean;
    summaries: string[];
    parameters: Array<{
      label: string;
      kind: string;
      atoms: string;
      unit: string;
      start: number | null;
      end: number | null;
      steps: number | null;
      values: number[];
    }>;
  };
  energyProfile: {
    pointCount: number;
    actualEnergyCount: number;
    scfEnergyCount: number;
    actualEnergySpanKcalMol: number | null;
    scfEnergySpanKcalMol: number | null;
    maxActualScfDeltaKcalMol: number | null;
    viewMode: "actual" | "scf" | "both";
    points: Array<{
      step: number;
      coordinate: number;
      coordinateValues: number[];
      coordinateLabels: string[];
      actualEnergyKcalMol: number | null;
      scfEnergyKcalMol: number | null;
      actualEnergyEh: number | null;
      scfEnergyEh: number | null;
      optimizedXyzFile: string | null;
      structureFrame: number | null;
    }>;
  };
  extrema: {
    minimumStep: number | null;
    maximumStep: number | null;
    interiorMaximum: boolean;
    endpointMaximum: boolean;
    localMaxima: Array<{ step: number; coordinate: number; energyKcalMol: number }>;
    localMinima: Array<{ step: number; coordinate: number; energyKcalMol: number }>;
    transitionStateSeed: string;
  };
  structures: {
    frameCount: number;
    frameCoverage: number;
    selectedStep: number | null;
    selectedFrame: number | null;
    selectedAtomCount: number;
    sidecars: Record<string, string>;
  };
  selectedStep: {
    step: number | null;
    coordinate: number | null;
    actualEnergyKcalMol: number | null;
    scfEnergyKcalMol: number | null;
    optimizedXyzFile: string | null;
    atoms: Array<{
      index: number;
      element: string;
      label: string;
      xAng: number;
      yAng: number;
      zAng: number;
    }>;
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export type CoupledIterationPoint = {
  iteration: number;
  energy: number;
  residual: number | null;
};

export type EomSteomRootPoint = {
  root: number;
  label: string;
  energyEv: number;
  energyCm1: number | null;
  wavelengthNm: number | null;
  eomType: string;
  calculationKind: string;
  blockIndex: number;
  dominantAmplitude: number | null;
  dominantExcitation: string | null;
  activeCharacterPercent: number | null;
  singlesCharacterPercent: number | null;
  oscillator: number | null;
  ntoOccupation: number | null;
  ntoFile: string | null;
  warnings: string[];
  amplitudes: Record<string, unknown>[];
  ntoPairs: Record<string, unknown>[];
};

export type OptimizationPoint = {
  x: number;
  y: number;
  row: number;
};

export type OptimizationCriterionPoint = {
  key: string;
  label: string;
  value: number | null;
  tolerance: number | null;
  ratio: number | null;
  converged: boolean | null;
};

export type OptimizationCyclePoint = {
  cycle: number;
  row: number;
  energyEh: number | null;
  relativeEnergyKcal: number | null;
  energyChangeEh: number | null;
  trustRadiusBohr: number | null;
  rmsdToInitialAng: number | null;
  rmsdToPreviousAng: number | null;
  geometryAtoms: GeometryAtom[];
  criteria: OptimizationCriterionPoint[];
  internalMaxima: Record<string, unknown>;
  orcaConverged: boolean;
};

export type OptimizationGateTone = "good" | "warn" | "muted";

export type OptimizationGateRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  tone: OptimizationGateTone;
};

export type OptimizationStationaryClaimRow = OptimizationGateRow;

export type OptimizationClaimRouteRow = {
  key: string;
  route: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedLanguage: string;
  forbiddenLanguage: string;
  handoff: string;
  tone: OptimizationGateTone;
};

export type OptimizationInterpretationGate = {
  tone: OptimizationGateTone;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: OptimizationGateRow[];
  reportRows: OptimizationGateRow[];
};

export type OptimizationProtocolManifest = {
  schema: string;
  interpretationGate: {
    verdict: string;
    claim: string;
    recommendation: string;
    caveat: string;
    evidence: OptimizationGateRow[];
    reportRows: OptimizationGateRow[];
  };
  stationaryPointLedger: OptimizationStationaryClaimRow[];
  claimRouteMatrix: OptimizationClaimRouteRow[];
  trajectory: {
    cycleCount: number;
    orcaConverged: boolean;
    finalCycle: number | null;
    selectedCycle: number | null;
    lowestCycle: number | null;
    finalIsLowest: boolean | null;
    totalEnergyDropKcalMol: number | null;
    uphillStepCount: number;
    points: Array<{
      cycle: number;
      energyEh: number | null;
      relativeEnergyKcalMol: number | null;
      energyChangeEh: number | null;
      trustRadiusBohr: number | null;
      rmsdToInitialAng: number | null;
      rmsdToPreviousAng: number | null;
      passedCriteria: number;
      totalCriteria: number;
      geometryAtomCount: number;
    }>;
  };
  convergence: {
    finalCriteria: OptimizationCriterionPoint[];
    passedCriteria: number;
    openCriteria: OptimizationCriterionPoint[];
    worstResidual: OptimizationCriterionPoint | null;
    criterionContract: string;
  };
  optimizer: {
    optKeyword: string;
    coordinateSystem: string;
    updateMethod: string;
    initialHessian: string;
    maxIter: number | null;
    trustRadiusBohr: number | null;
    maxStepOrDisplacementTolerance: number | null;
    settings: Record<string, unknown>;
    tolerances: Record<string, unknown>;
  };
  selectedGeometry: {
    selectedCycle: number | null;
    atomCount: number;
    finalAtomCount: number;
    rmsdInitialToFinalAng: number | null;
    selectedRmsdToInitialAng: number | null;
    selectedRmsdToPreviousAng: number | null;
    atoms: Array<{
      index: number;
      element: string;
      label: string;
      xAng: number;
      yAng: number;
      zAng: number;
    }>;
  };
  frequencyFollowup: {
    present: boolean;
    imaginaryModeCount: number | null;
    modeCount: number;
    status: string;
    minimumClaimAllowed: boolean;
    transitionStateClaimAllowed: boolean;
    caveat: string;
  };
  reproducibility: {
    caveats: string[];
    exports: string[];
    researchAnchors: string[];
  };
};

export const HARTREE_TO_EV = 27.211386245988;
export const HARTREE_TO_KCAL_MOL = 627.5094740631;
export const BOHR_TO_ANGSTROM = 0.529177210903;
export const EV_TO_CM1 = 8065.544005;
export const EV_NM_PRODUCT = 1239.841984;
export const BRIGHT_OSCILLATOR_CUTOFF = 1e-4;
export const ENERGY_UNITS: Record<EnergyUnit, { label: string; factor: number; decimals: number }> = {
  eV: { label: "eV", factor: 1, decimals: 4 },
  hartree: { label: "Eh", factor: 1 / HARTREE_TO_EV, decimals: 6 },
  "kcal/mol": { label: "kcal/mol", factor: 23.06054, decimals: 2 },
  "kj/mol": { label: "kJ/mol", factor: 96.4853, decimals: 2 }
};
