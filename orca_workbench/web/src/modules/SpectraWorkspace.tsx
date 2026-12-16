import { DomainEmpty, TablePreview } from "./ModulePanels";
import { ReactNode, useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import { buildNboCmoLookup, formatTransitionCmo, pairTransitionCmo, type NboCmoLookup as SpectrumCmoLookup } from "./nboCmoModel";
import {
  buildWorkbenchSpectralDatasets,
  isElectronicSpectraTable,
  summarizeSpectralDatasets
} from "../workbenchModules/spectralDatasets";
import type {
  SpectralDataset,
  SpectralDatasetSummary
} from "../workbenchModules/spectralDatasets";
import type { TableDataset } from "../workbenchModules/types";
import { SpectraMasterWorkbench } from "./SpectraMasterWorkbench";
import {
  buildSpectralEnvelopeCurve,
  estimateSpectralPeaks,
  integrateAbsSpectralCurve,
  interpolateSpectralCurveY,
  normalizeSpectralIntensities,
  spectralCurvePath,
  spectralDomain
} from "./spectralKernels";
import type {
  SpectralCurvePoint,
  SpectralLineShape,
  SpectralPeak,
  SpectralPeakContributor
} from "./spectralKernels";

type SpectrumAxisUnit = "eV" | "nm" | "cm-1";

const DEFAULT_ORBITAL_WINDOW = 7;
const MIN_ORBITAL_WINDOW = 1;
const MAX_ORBITAL_WINDOW = 80;
const ORBITAL_LABEL_MIN_GAP = 22;

type SpectrumLineShape = SpectralLineShape;

type SpectrumNormalization = "raw" | "max" | "sum";

type SpectrumTransitionSortKey = "state" | "axis" | "oscillator" | "shift" | "canonical" | "nto" | "cmo";

type SpectrumTransitionSort = {
  key: SpectrumTransitionSortKey;
  direction: "asc" | "desc";
};

type SpectrumAssignmentTerm = {
  label: string;
  score: number | null;
  scoreLabel?: string;
};

type SpectrumTransition = {
  key: string;
  row: number;
  label: string;
  root: number | null;
  energyEv: number;
  wavelengthNm: number;
  intensity: number;
  canonical: string;
  nto: string;
  cmo: string;
  canonicalTerms: SpectrumAssignmentTerm[];
  ntoTerms: SpectrumAssignmentTerm[];
  cmoTerms: SpectrumAssignmentTerm[];
  dipole: { x: number | null; y: number | null; z: number | null; strength: number | null };
  rotatoryStrength: number | null;
  assignmentSource: string;
};

type SpectrumPoint = SpectrumTransition & {
  shiftedEnergyEv: number;
  x: number;
  scaledIntensity: number;
};

const EMPTY_SPECTRUM_CMO_LOOKUP = buildNboCmoLookup(null);

type SpectrumCurvePoint = SpectralCurvePoint;
type SpectrumPeakContributor = SpectralPeakContributor<SpectrumPoint>;
type SpectrumPeak = SpectralPeak<SpectrumPoint>;

type SpectrumBandSummary = {
  key: string;
  label: string;
  center: number;
  height: number;
  apparentFwhm: number | null;
  area: number;
  assignment: string;
  contributors: string;
  leadContributor: string;
  leadFraction: number | null;
  status: ProvenanceAuditStatus;
};

type SpectrumSensitivityRow = {
  key: string;
  label: string;
  shape: SpectrumLineShape;
  fwhm: number;
  peakCount: number;
  primaryPeak: SpectrumPeak | null;
  area: number;
  shiftFromCurrent: number | null;
  status: ProvenanceAuditStatus;
};

type SpectrumSensitivityCurve = {
  key: string;
  label: string;
  curve: SpectrumCurvePoint[];
};

type SpectrumMethodAuditRow = {
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

type SpectrumCalibrationRow = {
  key: string;
  label: string;
  value: string;
  detail: string;
  status: ProvenanceAuditStatus;
};

type SpectrumCalibrationManifest = {
  schema: string;
  source: {
    tableTitle: string;
    comparisonTitle: string | null;
    axisUnit: SpectrumAxisUnit;
    referencePeak: number | null;
    referencePeakEv: number | null;
  };
  calculatedBand: {
    center: number | null;
    centerEv: number | null;
    label: string | null;
    assignment: string | null;
  };
  calibration: {
    suggestedShiftEv: number | null;
    activeGlobalShiftEv: number;
    localShiftCount: number;
    matchedResidualCount: number;
    meanAbsResidualEv: number | null;
    rmsResidualEv: number | null;
    curveSimilarity: number | null;
  };
  rows: SpectrumCalibrationRow[];
  researchAnchors: string[];
  caveats: string[];
  exports: string[];
};

type SpectrumInterpretationGate = {
  status: ProvenanceAuditStatus;
  verdict: string;
  claim: string;
  recommendation: string;
  caveat: string;
  evidence: SpectrumMethodAuditRow[];
  reportRows: SpectrumMethodAuditRow[];
};

type SpectrumSimulationProtocolBand = {
  label: string;
  center: number;
  unit: string;
  height: number;
  apparentFwhm: number | null;
  area: number;
  assignment: string;
  contributors: string;
  status: ProvenanceAuditStatus;
};

type SpectrumSimulationProtocolManifest = {
  schema: string;
  source: {
    tableTitle: string;
    propertyKey: string;
    path: string;
    xColumn: string;
    intensityColumn: string;
    energyColumn: string | null;
    transitionCount: number;
    plottedTransitionCount: number;
    comparisonTitle: string | null;
    comparisonTransitionCount: number;
  };
  controls: {
    axisUnit: SpectrumAxisUnit;
    axisLabel: string;
    xMin: number;
    xMax: number;
    lineShape: SpectrumLineShape;
    fwhm: number;
    normalization: SpectrumNormalization;
    globalShiftEv: number;
    shiftedTransitionCount: number;
    envelopeEnabled: boolean;
    envelopePoints: number;
    peakCutoffFraction: number;
  };
  assignments: {
    assignedCount: number;
    canonicalCount: number;
    ntoCount: number;
    transitionMomentCount: number;
    rotatoryStrengthCount: number;
  };
  bands: {
    count: number;
    rows: SpectrumSimulationProtocolBand[];
  };
  sensitivity: {
    scenarioCount: number;
    flaggedScenarioCount: number;
    rows: Array<{
      label: string;
      shape: SpectrumLineShape;
      fwhm: number;
      peakCount: number;
      primaryPeak: number | null;
      shiftFromCurrent: number | null;
      status: ProvenanceAuditStatus;
    }>;
  };
  assumptions: {
    rows: SpectrumMethodAuditRow[];
    mapspcParity: {
      axisUnit: SpectrumAxisUnit;
      range: [number, number];
      lineShape: SpectrumLineShape;
      fwhm: number;
      sampleCount: number;
      variableWidthBroadening: boolean;
    };
    researchAnchors: string[];
  };
  reproducibility: {
    protocolRows: SpectrumMethodAuditRow[];
    caveats: string[];
    exports: string[];
  };
};

type SpectrumMapspcProfileContext = {
  table: TableDataset;
  columns: NonNullable<ReturnType<typeof getSpectraColumns>>;
  transitions: SpectrumTransition[];
  primaryVisible: SpectrumPoint[];
  compareVisible: SpectrumPoint[];
  curve: SpectrumCurvePoint[];
  axisUnit: SpectrumAxisUnit;
  lineShape: SpectrumLineShape;
  fwhm: number;
  normalization: SpectrumNormalization;
  globalShiftEv: number;
  transitionShifts: Record<string, number>;
  xMin: number;
  xMax: number;
  showEnvelope: boolean;
  compareTable: TableDataset | null;
  peakThresholdFraction: number;
};

type SpectrumMapspcSettings = {
  spectrumKeyword: string;
  spectrumReason: string;
  axisOption: "-eV" | "-cm";
  commandUnit: string;
  commandX0: number;
  commandX1: number;
  commandWidth: number;
  commandWidthUnit: string;
  lineShapeOption: string;
  pointCount: number;
  activeRangeLabel: string;
  commandRangeLabel: string;
  widthLabel: string;
  command: string;
  arguments: string[];
  expectedOutputs: string[];
  warnings: string[];
  unsupportedWorkbenchFeatures: string[];
};

type SpectrumMapspcProfileManifest = {
  schema: string;
  source: {
    tableTitle: string;
    propertyKey: string;
    path: string;
    xColumn: string;
    intensityColumn: string;
    energyColumn: string | null;
    spectrumKeyword: string;
    spectrumInference: string;
    transitionCount: number;
    plottedTransitionCount: number;
  };
  controls: {
    activeAxisUnit: SpectrumAxisUnit;
    activeRange: [number, number];
    mapspcAxisOption: "-eV" | "-cm";
    mapspcRange: [number, number];
    mapspcRangeUnit: string;
    lineShape: SpectrumLineShape;
    mapspcLineShapeOption: string;
    activeFwhm: number;
    mapspcFwhm: number;
    mapspcFwhmUnit: string;
    pointCount: number;
    normalization: SpectrumNormalization;
    globalShiftEv: number;
    shiftedTransitionCount: number;
    peakCutoffFraction: number;
    envelopeEnabled: boolean;
    comparisonTitle: string | null;
    comparisonTransitionCount: number;
  };
  commandSeed: {
    command: string;
    arguments: string[];
    verifyAgainstLocalOrcaMapspc: boolean;
  };
  expectedOutputs: string[];
  compatibility: {
    ready: boolean;
    warnings: string[];
    unsupportedWorkbenchFeatures: string[];
  };
  rows: SpectrumMethodAuditRow[];
  researchAnchors: string[];
};

type SpectrumExchangeManifest = {
  schema: string;
  source: {
    tableTitle: string;
    propertyKey: string;
    path: string;
    xColumn: string;
    intensityColumn: string;
    energyColumn: string | null;
  };
  activeView: {
    axisUnit: SpectrumAxisUnit;
    axisLabel: string;
    xMin: number;
    xMax: number;
    lineShape: SpectrumLineShape;
    fwhm: number;
    normalization: SpectrumNormalization;
    globalShiftEv: number;
    envelopeEnabled: boolean;
    stickCount: number;
    envelopePointCount: number;
  };
  exports: Array<{
    filename: string;
    format: string;
    records: number;
    role: string;
    caveat: string;
  }>;
  rows: SpectrumMethodAuditRow[];
  researchAnchors: string[];
  caveats: string[];
};

type SpectrumBandshapeRouteRow = {
  key: string;
  route: string;
  currentEvidence: string;
  requiredEvidence: string;
  allowedClaim: string;
  forbiddenClaim: string;
  nextAction: string;
  status: ProvenanceAuditStatus;
};

type SpectrumBandshapeRouteManifest = {
  schema: string;
  source: {
    tableTitle: string;
    propertyKey: string;
    path: string;
    transitionCount: number;
    plottedTransitionCount: number;
    comparisonTitle: string | null;
  };
  routeStatus: {
    verticalSticks: boolean;
    mapspcEnvelope: boolean;
    specdisComparison: boolean;
    ensembleWeighting: boolean;
    vibronicBandshape: boolean;
    exchangePackage: boolean;
  };
  rows: SpectrumBandshapeRouteRow[];
  caveats: string[];
  researchAnchors: string[];
  exports: string[];
};

type ElectronicSpectraModel = {
  family: "electronic";
  title: string;
  tableCount: number;
  activeTable: TableDataset;
  caveats: string[];
  sharedKernel: string[];
};

type ProvenanceAuditStatus = "ok" | "warn" | "missing";
const HARTREE_TO_EV = 27.211386245988;
const EV_TO_CM1 = 8065.544005;
const EV_NM_PRODUCT = 1239.841984;
const BRIGHT_OSCILLATOR_CUTOFF = 1e-4;
const SPECTRUM_UNITS: Record<SpectrumAxisUnit, { label: string; decimals: number; defaultFwhm: number }> = {
  eV: { label: "eV", decimals: 3, defaultFwhm: 0.18 },
  nm: { label: "nm", decimals: 1, defaultFwhm: 14 },
  "cm-1": { label: "cm-1", decimals: 0, defaultFwhm: 1500 }
};

function isSpectraTable(table: TableDataset) {
  const context = `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
  const hasSpectrumContext = /spectr|absorption|cd|transition/.test(context);
  return hasSpectrumContext && Boolean(getSpectraColumns(table));
}

function getSpectraColumns(table: TableDataset) {
  const wavelength = findColumn(table.columns, ["wavelength", "lambda", "nm"]);
  const x = wavelength ?? findColumn(table.columns, ["energy_ev", "energyev", "energy_cm", "wavenumber", "cm-1"]);
  const y = findColumn(table.columns, ["fosc", "oscillator", "intensity", "rotatory"]) ?? findExactColumn(table.columns, ["r"]);
  if (!x || !y) {
    return null;
  }
  return {
    x,
    y,
    wavelength,
    energy: findColumn(table.columns, ["energy_ev", "energyev", "excitation_energy_ev", "de_ev", "energy_cm", "wavenumber", "cm-1", "energy"])
  };
}

function getNboObject(properties: PropertiesResponse | null) {
  const nbo = properties?.properties.nbo;
  return isPlainObject(nbo) ? nbo : null;
}

function getRecord(value: unknown): Record<string, unknown> {
  return isPlainObject(value) ? value : {};
}

function getArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function findColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map((needle) => normalizeColumn(needle));
  return columns.find((column) => {
    const normalized = normalizeColumn(column);
    return normalizedNeedles.some((needle) => normalized.includes(needle));
  });
}

function findExactColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map((needle) => normalizeColumn(needle));
  return columns.find((column) => normalizedNeedles.includes(normalizeColumn(column)));
}

function normalizeColumn(column: string) {
  return column.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function compactTableTitle(title: string) {
  const pieces = title.split(" / ").map((piece) => piece.trim()).filter(Boolean);
  if (pieces.length <= 2) {
    return truncateText(title, 56);
  }
  const compact = pieces.slice(-2).join(" / ");
  return truncateText(compact, 56);
}

function truncateText(text: string, maxLength: number) {
  return text.length > maxLength ? `${text.slice(0, Math.max(0, maxLength - 1))}...` : text;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function finiteOr(value: number | null | undefined, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function parseOptionalNumberInput(value: string) {
  if (value.trim() === "") {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function parseFiniteNumberInput(value: string, fallback: number) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function toNumber(value: unknown) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function firstNumber(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = toNumber(value);
    if (numeric !== null) {
      return numeric;
    }
  }
  return null;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function shortValue(value: unknown) {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toPrecision(7);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "string") {
    return value.length > 110 ? `${value.slice(0, 107)}...` : value;
  }
  if (Array.isArray(value)) {
    return `${value.length} row${value.length === 1 ? "" : "s"}`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    return `${keys.length} field${keys.length === 1 ? "" : "s"}`;
  }
  return String(value);
}

function formatNumber(value: unknown, digits: number, suffix: string) {
  if (typeof value === "number") {
    return `${value.toFixed(digits)}${suffix}`;
  }
  if (value === null || value === undefined || value === "") {
    return "";
  }
  return `${value}${suffix}`;
}

function formatNullableNumber(value: unknown, digits: number) {
  const numeric = toNumber(value);
  return numeric === null ? "N/A" : numeric.toFixed(digits);
}

function downloadCsv(filename: string, rows: Record<string, unknown>[], columns: string[]) {
  downloadFile(filename, "text/csv", rowsToCsv(rows, columns));
}

function rowsToCsv(rows: Record<string, unknown>[], columns: string[]) {
  const header = columns.map(csvEscape).join(",");
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(","));
  return [header, ...body].join("\n");
}

function csvEscape(value: unknown) {
  const text = csvCellText(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function csvCellText(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (Array.isArray(value) || isPlainObject(value)) {
    return JSON.stringify(value);
  }
  return String(value);
}

function safeFileName(name: string) {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80) || "orca-workbench-table";
}

function downloadFile(filename: string, mimeType: string, content: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function downloadSvgElement(elementId: string, filename: string) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvgElementForExport(svg);
  const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function downloadSvgElementAsPng(elementId: string, filename: string, scale = 2) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvgElementForExport(svg);
  const svgBlob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);
  const image = new Image();
  image.onload = () => {
    const viewBox = svg.getAttribute("viewBox")?.split(/\s+/).map(Number);
    const width = viewBox && viewBox.length === 4 ? viewBox[2] : svg.clientWidth || 1200;
    const height = viewBox && viewBox.length === 4 ? viewBox[3] : svg.clientHeight || 700;
    const safeScale = clamp(scale, 1, 8);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * safeScale));
    canvas.height = Math.max(1, Math.round(height * safeScale));
    const context = canvas.getContext("2d");
    if (!context) {
      URL.revokeObjectURL(url);
      return;
    }
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    const pngUrl = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = pngUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };
  image.onerror = () => URL.revokeObjectURL(url);
  image.src = url;
}

function serializeSvgElementForExport(svg: SVGElement) {
  const clone = svg.cloneNode(true) as SVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  inlineSvgExportStyles(svg, clone);
  const viewBox = clone.getAttribute("viewBox")?.split(/\s+/).map(Number);
  if (viewBox && viewBox.length === 4) {
    clone.setAttribute("width", String(viewBox[2]));
    clone.setAttribute("height", String(viewBox[3]));
  }
  const source = new XMLSerializer().serializeToString(clone);
  return `<?xml version="1.0" encoding="utf-8"?>\n${source}`;
}

function inlineSvgExportStyles(sourceRoot: SVGElement, targetRoot: SVGElement) {
  const sourceElements = [sourceRoot, ...Array.from(sourceRoot.querySelectorAll("*"))];
  const targetElements = [targetRoot, ...Array.from(targetRoot.querySelectorAll("*"))];
  sourceElements.forEach((sourceElement, index) => {
    const targetElement = targetElements[index] as SVGElement | undefined;
    if (!targetElement) {
      return;
    }
    const computed = window.getComputedStyle(sourceElement);
    const style = SVG_EXPORT_STYLE_PROPERTIES
      .map((property) => `${property}: ${computed.getPropertyValue(property)}`)
      .join("; ");
    targetElement.setAttribute("style", style);
  });
}

const SVG_EXPORT_STYLE_PROPERTIES = [
  "fill",
  "stroke",
  "stroke-width",
  "stroke-dasharray",
  "stroke-linecap",
  "stroke-linejoin",
  "opacity",
  "font-family",
  "font-size",
  "font-style",
  "font-weight",
  "letter-spacing",
  "paint-order",
  "text-anchor"
];

export function SpectraWorkspace({
  tables,
  properties,
  visibleKeys,
  ensureProperties
}: {
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  ensureProperties?: (keys: readonly string[]) => Promise<PropertiesResponse>;
}) {
  const spectraTables = tables.filter(isElectronicSpectraTable);
  const spectralDatasets = useMemo(() => buildWorkbenchSpectralDatasets(properties, tables), [properties, tables]);
  const spectralSummary = useMemo(() => summarizeSpectralDatasets(spectralDatasets), [spectralDatasets]);
  const masterFamily = spectralDatasets[0]?.family ?? "none";
  const [activeId, setActiveId] = useState("");
  const [legacyAuditOpen, setLegacyAuditOpen] = useState(false);
  const [legacyAuditError, setLegacyAuditError] = useState("");
  const [legacyAuditRetry, setLegacyAuditRetry] = useState(0);
  const legacyAuditKeys = [...new Set([...spectraTables.map(table => table.propertyKey), "nbo"])]
    .filter(key => properties?.catalog?.property_keys.includes(key));
  const legacyAuditRequest = JSON.stringify(legacyAuditKeys);
  const legacyAuditReady = legacyAuditKeys.every(key => Object.prototype.hasOwnProperty.call(properties!.properties, key));
  const activeTable = spectraTables.find((table) => table.id === activeId) ?? spectraTables[0] ?? null;

  useEffect(() => {
    if (spectraTables.length && !spectraTables.some((table) => table.id === activeId)) {
      setActiveId(spectraTables[0].id);
    }
  }, [activeId, spectraTables]);
  useEffect(() => {
    let cancelled = false;
    setLegacyAuditError("");
    if (legacyAuditOpen && !legacyAuditReady && ensureProperties) {
      void ensureProperties(legacyAuditKeys).catch(error => { if (!cancelled) setLegacyAuditError(error instanceof Error ? error.message : String(error)); });
    }
    return () => { cancelled = true; };
  }, [legacyAuditOpen, legacyAuditReady, legacyAuditRequest, ensureProperties, legacyAuditRetry]);

  if (!activeTable) {
    if (spectralDatasets.length) {
      return (
        <div
          className="plot-workspace spectra-workspace-shell"
          data-spectroscopy-viewer="master"
          data-active-spectral-family={masterFamily}
          data-spectral-dataset-count={spectralSummary.datasetCount}
        >
          <SpectralDatasetInventoryPanel datasets={spectralDatasets} summary={spectralSummary} compact />
          <SpectraMasterWorkbench datasets={spectralDatasets} summary={spectralSummary} />
        </div>
      );
    }
    return (
      <DomainEmpty
        title="No spectrum table was detected"
        body="The Workbench could not find parser-backed spectral sticks in the selected properties."
        fallback={<SpectralDatasetInventoryPanel datasets={spectralDatasets} summary={spectralSummary} />}
      />
    );
  }

  const electronicModel = buildElectronicSpectraModel(activeTable, spectraTables);

  return (
    <div
      className="plot-workspace spectra-workspace-shell"
      data-spectroscopy-viewer="master"
      data-active-spectral-family={electronicModel.family}
      data-spectral-dataset-count={spectralSummary.datasetCount}
    >
      <SpectralDatasetInventoryPanel datasets={spectralDatasets} summary={spectralSummary} compact />
      <SpectraMasterWorkbench datasets={spectralDatasets} summary={spectralSummary} />
      <details className="spectra-legacy-details" onToggle={event => setLegacyAuditOpen(event.currentTarget.open)}>
        <summary>
          <span>Legacy electronic plot audit</span>
          <small>Kept collapsed while the shared Spectra engine absorbs the remaining UV/Vis/ECD validation paths.</small>
        </summary>
        <div className="canvas-toolbar spectra-legacy-toolbar">
          <div>
            <p className="eyebrow">Migration audit</p>
            <h3>{electronicModel.title}</h3>
            <span className="quiet-text">Original electronic spectrum plotter for comparison during the master-workbench transition.</span>
          </div>
          <select value={activeTable.id} title={activeTable.title} onChange={(event) => setActiveId(event.target.value)}>
            {spectraTables.map((table) => <option key={table.id} value={table.id}>{compactTableTitle(table.title)}</option>)}
          </select>
        </div>
        {legacyAuditOpen && !legacyAuditReady && <div aria-busy={!legacyAuditError}>
          <p>{legacyAuditError || "Loading orbital-character details for the electronic audit…"}</p>
          {legacyAuditError && <button type="button" onClick={() => setLegacyAuditRetry(value => value + 1)}>Retry electronic audit</button>}
        </div>}
        {legacyAuditOpen && legacyAuditReady && <>
          <SpectrumWorkbenchPlot table={activeTable} spectrumTables={spectraTables} properties={properties} />
          <TablePreview table={activeTable} maxRows={25} />
        </>}
      </details>
    </div>
  );
}

function buildElectronicSpectraModel(activeTable: TableDataset, spectraTables: TableDataset[]): ElectronicSpectraModel {
  return {
    family: "electronic",
    title: activeTable.title,
    tableCount: spectraTables.length,
    activeTable,
    caveats: [
      "Vertical electronic transitions remain parser evidence; broadened envelopes are post-processing models.",
      "Reference alignment and local shifts are visualization/calibration choices, not experimental proof."
    ],
    sharedKernel: [
      "sticks",
      "axis scaling",
      "line broadening",
      "peak detection",
      "export packaging"
    ]
  };
}

function SpectralDatasetInventoryPanel({
  datasets,
  summary,
  compact = false
}: {
  datasets: SpectralDataset[];
  summary: SpectralDatasetSummary;
  compact?: boolean;
}) {
  const familyText = Object.entries(summary.familyCounts)
    .map(([family, count]) => `${family} ${count}`)
    .join(", ") || "none";
  const rows = datasets.map((dataset) => ({
    family: dataset.family,
    kind: dataset.kind,
    title: dataset.title,
    sticks: dataset.sticks.length,
    axis: `${dataset.primaryAxis.label}`,
    signal: dataset.primarySignal.label,
    source: dataset.source.tableTitle
  }));
  return (
    <section
      className={`table-preview spectrum-dataset-inventory${compact ? " compact" : ""}`}
      aria-label="Spectral dataset inventory"
      data-spectral-dataset-count={summary.datasetCount}
      data-parser-backed-count={summary.parserBackedCount}
    >
      <div className="canvas-toolbar">
        <div>
          <p className="eyebrow">Shared spectral dataset contract</p>
          <h3>{summary.datasetCount} dataset(s), {summary.stickCount} stick(s)</h3>
          <span className="quiet-text">{familyText}. {summary.parserBoundary}</span>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-spectral-dataset-inventory.json", "application/json", JSON.stringify({ ...summary, datasets }, null, 2))}
        >
          Export inventory JSON
        </button>
      </div>
      {!compact && !datasets.length && (
        <p className="quiet-text table-note">No parser-backed spectral datasets were found in the selected properties.</p>
      )}
      {!compact && rows.length > 0 && (
        <div className="mini-table-wrap">
          <table className="mini-table">
            <thead>
              <tr>
                {["family", "kind", "title", "sticks", "axis", "signal", "source"].map((column) => <th key={column}>{column}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => (
                <tr key={`${row.family}-${row.kind}-${index}`}>
                  <td>{row.family}</td>
                  <td>{row.kind}</td>
                  <td>{row.title}</td>
                  <td>{row.sticks}</td>
                  <td>{row.axis}</td>
                  <td>{row.signal}</td>
                  <td>{row.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function SpectrumWorkbenchPlot({
  table,
  spectrumTables,
  properties
}: {
  table: TableDataset;
  spectrumTables: TableDataset[];
  properties: PropertiesResponse | null;
}) {
  const columns = getSpectraColumns(table);
  const [hovered, setHovered] = useState<SpectrumPoint | null>(null);
  const [axisUnit, setAxisUnit] = useState<SpectrumAxisUnit>("eV");
  const [normalization, setNormalization] = useState<SpectrumNormalization>("raw");
  const [lineShape, setLineShape] = useState<SpectrumLineShape>("gaussian");
  const [fwhm, setFwhm] = useState(SPECTRUM_UNITS.eV.defaultFwhm);
  const [globalShiftEv, setGlobalShiftEv] = useState(0);
  const [rangeMin, setRangeMin] = useState<number | null>(null);
  const [rangeMax, setRangeMax] = useState<number | null>(null);
  const [showSticks, setShowSticks] = useState(true);
  const [showEnvelope, setShowEnvelope] = useState(true);
  const [showCanonical, setShowCanonical] = useState(true);
  const [showNto, setShowNto] = useState(false);
  const [showCmo, setShowCmo] = useState(false);
  const [showBandLabels, setShowBandLabels] = useState(true);
  const [showSensitivityFan, setShowSensitivityFan] = useState(true);
  const [peakThresholdPercent, setPeakThresholdPercent] = useState(5);
  const [assignmentCutoffPercent, setAssignmentCutoffPercent] = useState(10);
  const [compareId, setCompareId] = useState("");
  const [transitionSort, setTransitionSort] = useState<SpectrumTransitionSort>({ key: "oscillator", direction: "desc" });
  const [transitionShifts, setTransitionShifts] = useState<Record<string, number>>({});
  const [referencePeak, setReferencePeak] = useState<number | null>(null);
  const [hoveredBandKey, setHoveredBandKey] = useState<string | null>(null);
  const [selectedBandKey, setSelectedBandKey] = useState<string | null>(null);

  useEffect(() => {
    setTransitionShifts({});
    setCompareId("");
    setReferencePeak(null);
  }, [table.id]);

  useEffect(() => {
    setFwhm(SPECTRUM_UNITS[axisUnit].defaultFwhm);
  }, [axisUnit]);

  const cmoLookup = useMemo(() => buildSpectrumCmoLookup(properties), [properties]);
  const transitions = useMemo(
    () => buildSpectrumTransitions(table, cmoLookup),
    [cmoLookup, table]
  );
  const compareTable = spectrumTables.find((candidate) => candidate.id === compareId) ?? null;
  const compareTransitions = useMemo(
    () => compareTable ? buildSpectrumTransitions(compareTable, cmoLookup) : [],
    [cmoLookup, compareTable]
  );

  const shifted = useMemo(
    () => applySpectrumControls(transitions, axisUnit, normalization, globalShiftEv, transitionShifts),
    [axisUnit, globalShiftEv, normalization, transitionShifts, transitions]
  );
  const shiftedCompare = useMemo(
    () => applySpectrumControls(compareTransitions, axisUnit, normalization, globalShiftEv, {}),
    [axisUnit, compareTransitions, globalShiftEv, normalization]
  );
  const domain = useMemo(() => spectrumDomain([...shifted, ...shiftedCompare]), [shifted, shiftedCompare]);
  useEffect(() => {
    setRangeMin(roundSpectrumValue(domain.min, axisUnit));
    setRangeMax(roundSpectrumValue(domain.max, axisUnit));
  }, [axisUnit, domain.min, domain.max, table.id]);

  if (!columns) {
    return <div className="empty-state">This table does not contain spectrum axes.</div>;
  }

  if (!transitions.length) {
    return <div className="empty-state">No numeric spectrum rows are available.</div>;
  }

  const xMin = Math.min(finiteOr(rangeMin, domain.min), finiteOr(rangeMax, domain.max));
  const xMax = Math.max(finiteOr(rangeMin, domain.min), finiteOr(rangeMax, domain.max));
  const inRange = (point: SpectrumPoint) => point.x >= xMin && point.x <= xMax;
  const primaryVisible = shifted.filter(inRange);
  const compareVisible = shiftedCompare.filter(inRange);
  const safeFwhm = Math.max(finiteOr(fwhm, SPECTRUM_UNITS[axisUnit].defaultFwhm), 1e-6);
  const peakThresholdFraction = clamp(finiteOr(peakThresholdPercent, 5), 1, 50) / 100;
  const curve = showEnvelope ? buildConvolutedCurve(primaryVisible, xMin, xMax, safeFwhm, lineShape, 720) : [];
  const compareCurve = showEnvelope && compareVisible.length ? buildConvolutedCurve(compareVisible, xMin, xMax, safeFwhm, lineShape, 720) : [];
  const peaks = showEnvelope ? estimateSpectrumPeaks(curve, primaryVisible, safeFwhm, lineShape, peakThresholdFraction) : [];
  const bandSummaries = showEnvelope ? buildSpectrumBandSummaries(peaks, curve) : [];
  const spectrumCalibrationContext = buildSpectrumCalibrationContext({
    table,
    compareTable,
    primaryVisible,
    compareVisible,
    peaks,
    bandSummaries,
    curve,
    compareCurve,
    axisUnit,
    referencePeak,
    globalShiftEv,
    transitionShifts
  });
  const sensitivityRows = showEnvelope
    ? buildSpectrumSensitivityRows(primaryVisible, xMin, xMax, safeFwhm, lineShape, peakThresholdFraction)
    : [];
  const sensitivityCurves = showEnvelope && showSensitivityFan
    ? buildSpectrumSensitivityCurves(primaryVisible, xMin, xMax, safeFwhm, lineShape)
    : [];
  const diagnostics = buildSpectrumDiagnostics(primaryVisible, peaks);
  const safeAssignmentCutoffPercent = clamp(finiteOr(assignmentCutoffPercent, 10), 0, 100);
  const editorRows = sortSpectrumTransitionRows(
    primaryVisible,
    transitionSort,
    transitionShifts,
    safeAssignmentCutoffPercent
  );
  const setSort = (key: SpectrumTransitionSortKey) => {
    setTransitionSort((current) => ({
      key,
      direction: current.key === key && current.direction === "asc" ? "desc" : "asc"
    }));
  };
  const sortButton = (key: SpectrumTransitionSortKey, label: string, detail: string) => (
    <button
      type="button"
      className={transitionSort.key === key ? "active" : ""}
      onClick={() => setSort(key)}
      title={detail}
    >
      <span>{label}</span>
      <small>{transitionSort.key === key ? (transitionSort.direction === "asc" ? "asc" : "desc") : detail}</small>
    </button>
  );

  const width = 1040;
  const height = 520;
  const pad = { left: 74, right: 30, top: 38, bottom: 62 };
  const xSpan = xMax - xMin || 1;
  const plottedYValues = [
    ...primaryVisible.map((point) => point.scaledIntensity),
    ...compareVisible.map((point) => point.scaledIntensity),
    ...curve.map((point) => point.y),
    ...compareCurve.map((point) => point.y),
    0
  ];
  const yMin = Math.min(...plottedYValues);
  const yMax = Math.max(...plottedYValues);
  const ySpan = yMax - yMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const baseline = yScale(0);
  const axisLabel = SPECTRUM_UNITS[axisUnit].label;
  const displayDecimals = SPECTRUM_UNITS[axisUnit].decimals;
  const bandItems = peaks.map((peak, index) => ({ peak, index, key: spectrumBandKey(peak, index) }));
  const maxVisibleStick = Math.max(...primaryVisible.map((point) => Math.abs(point.scaledIntensity)), 0);
  const transitionLabelFloor = safeAssignmentCutoffPercent <= 0
    ? 0
    : maxVisibleStick * (safeAssignmentCutoffPercent / 100);
  const transitionLabels = pickSpectrumLabels(
    primaryVisible.filter((point) =>
      Math.abs(point.scaledIntensity) >= transitionLabelFloor &&
      spectrumPointHasVisibleAssignment(point, showCanonical, showNto, showCmo, safeAssignmentCutoffPercent)
    ),
    xSpan * 0.045,
    14
  );
  const bandLabels = showBandLabels
    ? peaks
        .map((peak, index) => ({ peak, index }))
        .sort((a, b) => Math.abs(b.peak.y) - Math.abs(a.peak.y))
        .slice(0, 5)
        .sort((a, b) => a.peak.x - b.peak.x)
        .map((item) => ({ ...item, key: spectrumBandKey(item.peak, item.index) }))
    : [];
  const selectedBand = bandItems.find((item) => item.key === selectedBandKey) ?? null;
  const activeBand =
    bandItems.find((item) => item.key === hoveredBandKey) ??
    selectedBand;
  const displayedBand = activeBand ?? bandItems[0] ?? null;
  const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const resetSpectrumRange = () => {
    setRangeMin(roundSpectrumValue(domain.min, axisUnit));
    setRangeMax(roundSpectrumValue(domain.max, axisUnit));
  };
  const zoomSpectrumRange = (factor: number) => {
    const domainSpan = Math.max(Math.abs(domain.max - domain.min), 1e-6);
    const currentSpan = Math.max(Math.abs(xMax - xMin), domainSpan * 0.01);
    const targetSpan = clamp(currentSpan * factor, domainSpan * 0.01, domainSpan * 8);
    const center = (xMin + xMax) / 2;
    setRangeMin(roundSpectrumValue(center - targetSpan / 2, axisUnit));
    setRangeMax(roundSpectrumValue(center + targetSpan / 2, axisUnit));
  };
  const spectrumFigureDataRows = buildSpectrumFigureDataRows({
    primaryVisible,
    compareVisible,
    curve,
    compareCurve,
    bandSummaries,
    axisUnit,
    tableTitle: table.title,
    compareTableTitle: compareTable?.title ?? "",
    transitionShifts,
    globalShiftEv,
    assignmentCutoffPercent: safeAssignmentCutoffPercent
  });
  const spectrumFigurePackage = {
    schema: "orca-workbench/spectrum-figure-package.v1",
    source: {
      tableTitle: table.title,
      comparisonTitle: compareTable?.title ?? null
    },
    controls: {
      axisUnit,
      rangeMin: xMin,
      rangeMax: xMax,
      normalization,
      lineShape,
      fwhm: safeFwhm,
      globalShiftEv,
      peakThresholdPercent,
      assignmentCutoffPercent: safeAssignmentCutoffPercent,
      showSticks,
      showEnvelope,
      showSensitivityFan,
      showCanonical,
      showNto,
      showCmo,
      showBandLabels
    },
    figure: {
      visibleTransitions: primaryVisible.length,
      comparisonTransitions: compareVisible.length,
      curvePoints: curve.length,
      comparisonCurvePoints: compareCurve.length,
      bands: bandSummaries
    },
    data: spectrumFigureDataRows
  };

  return (
    <div className="spectrum-workbench">
      <div className="spectrum-control-grid">
        <label>
          Axis
          <select value={axisUnit} onChange={(event) => setAxisUnit(event.target.value as SpectrumAxisUnit)}>
            <option value="eV">eV</option>
            <option value="nm">nm</option>
            <option value="cm-1">cm-1</option>
          </select>
        </label>
        <label>
          From
          <input type="number" value={rangeMin ?? ""} step="0.1" onChange={(event) => setRangeMin(parseOptionalNumberInput(event.target.value))} />
        </label>
        <label>
          To
          <input type="number" value={rangeMax ?? ""} step="0.1" onChange={(event) => setRangeMax(parseOptionalNumberInput(event.target.value))} />
        </label>
        <button type="button" onClick={() => zoomSpectrumRange(0.5)}>Zoom in</button>
        <button type="button" onClick={() => zoomSpectrumRange(2)}>Zoom out</button>
        <button type="button" onClick={resetSpectrumRange}>Full range</button>
        <label>
          Normalize
          <select value={normalization} onChange={(event) => setNormalization(event.target.value as SpectrumNormalization)}>
            <option value="raw">raw fosc/intensity</option>
            <option value="max">max = 1</option>
            <option value="sum">sum(abs) = 1</option>
          </select>
        </label>
        <label>
          Shift all
          <input type="number" value={globalShiftEv} step="0.01" onChange={(event) => setGlobalShiftEv(parseFiniteNumberInput(event.target.value, 0))} />
          <small>eV</small>
        </label>
        <label>
          Shape
          <select value={lineShape} onChange={(event) => setLineShape(event.target.value as SpectrumLineShape)}>
            <option value="gaussian">Gaussian</option>
            <option value="lorentzian">Lorentzian</option>
            <option value="pseudo-voigt">Pseudo-Voigt</option>
          </select>
        </label>
        <label>
          FWHM
          <input type="number" value={fwhm} min="0.0001" step={axisUnit === "eV" ? "0.01" : "1"} onChange={(event) => setFwhm(parseFiniteNumberInput(event.target.value, SPECTRUM_UNITS[axisUnit].defaultFwhm))} />
          <small>{axisLabel}</small>
        </label>
        <label>
          Peak cutoff
          <input aria-label="Peak cutoff" type="number" value={peakThresholdPercent} min="1" max="50" step="1" onChange={(event) => setPeakThresholdPercent(parseFiniteNumberInput(event.target.value, 5))} />
          <small>% of envelope max</small>
        </label>
        <label>
          Assignment cutoff
          <input
            aria-label="Assignment cutoff"
            type="number"
            value={assignmentCutoffPercent}
            min="0"
            max="100"
            step="1"
            onChange={(event) => setAssignmentCutoffPercent(parseFiniteNumberInput(event.target.value, 10))}
          />
          <small>% contribution or stick height</small>
        </label>
        <label>
          Reference peak
          <input aria-label="Reference peak" type="number" value={referencePeak ?? ""} step={axisUnit === "eV" ? "0.01" : "1"} onChange={(event) => setReferencePeak(parseOptionalNumberInput(event.target.value))} />
          <small>{axisLabel}; experimental/reference maximum</small>
        </label>
        <label>
          Compare
          <select value={compareId} onChange={(event) => setCompareId(event.target.value)}>
            <option value="">None</option>
            {spectrumTables.filter((candidate) => candidate.id !== table.id).map((candidate) => (
              <option key={candidate.id} value={candidate.id}>{candidate.title}</option>
            ))}
          </select>
        </label>
        <button type="button" onClick={resetSpectrumRange}>Reset range</button>
      </div>
      <div className="spectrum-toggle-row">
        <label><input type="checkbox" checked={showSticks} onChange={(event) => setShowSticks(event.target.checked)} /> Sticks</label>
        <label><input type="checkbox" checked={showEnvelope} onChange={(event) => setShowEnvelope(event.target.checked)} /> Convolution</label>
        <label><input type="checkbox" checked={showSensitivityFan} onChange={(event) => setShowSensitivityFan(event.target.checked)} /> Sensitivity fan</label>
        <label><input type="checkbox" checked={showCanonical} onChange={(event) => setShowCanonical(event.target.checked)} /> Canonical transitions</label>
        <label><input type="checkbox" checked={showNto} onChange={(event) => setShowNto(event.target.checked)} /> NTO transitions</label>
        <label><input type="checkbox" checked={showCmo} onChange={(event) => setShowCmo(event.target.checked)} /> CMO/NBO transitions</label>
        <label><input type="checkbox" checked={showBandLabels} onChange={(event) => setShowBandLabels(event.target.checked)} /> Band labels</label>
        <button type="button" onClick={() => downloadSvgElement("spectrumWorkbenchPlot", "orca-spectrum-workbench.svg")}>Export SVG</button>
        <button type="button" onClick={() => downloadSvgElementAsPng("spectrumWorkbenchPlot", "orca-spectrum-workbench.png")}>Export PNG</button>
        <button type="button" onClick={() => downloadSvgElementAsPng("spectrumWorkbenchPlot", "orca-spectrum-workbench-publication.png", 4)}>Export print PNG</button>
        <button type="button" onClick={() => downloadCsv("orca-spectrum-plot-data.csv", spectrumFigureDataRows, SPECTRUM_FIGURE_DATA_COLUMNS)}>Export plot CSV</button>
        <button type="button" onClick={() => downloadFile("orca-spectrum-figure-package.json", "application/json", JSON.stringify(spectrumFigurePackage, null, 2))}>Export figure JSON</button>
        <button
          type="button"
          disabled={spectrumCalibrationContext.suggestedShiftEv === null}
          title="Shift all transitions so the lead band aligns to the reference peak"
          onClick={() => {
            if (spectrumCalibrationContext.suggestedShiftEv !== null) {
              setGlobalShiftEv(Number(spectrumCalibrationContext.suggestedShiftEv.toFixed(4)));
            }
          }}
        >
          Align to reference
        </button>
      </div>
      <div className="primary-chart spectrum-chart">
        <svg id="spectrumWorkbenchPlot" className="spectrum-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Interactive spectrum plot">
          <title>{table.title}</title>
          <desc>Editable ORCA Workbench spectrum with sticks, convolution curve, comparison overlay, and transition annotations.</desc>
          <rect x="0" y="0" width={width} height={height} className="chart-bg" />
          {xTicks.map((tick) => {
            const x = pad.left + tick * (width - pad.left - pad.right);
            const value = xMin + tick * xSpan;
            return (
              <g key={tick}>
                <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} className="grid-line" />
                <line x1={x} y1={height - pad.bottom} x2={x} y2={height - pad.bottom + 6} className="axis-line" />
                <text x={x} y={height - 24} textAnchor="middle" className="axis-label">{value.toFixed(displayDecimals)}</text>
              </g>
            );
          })}
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
            const value = yMin + tick * ySpan;
            const y = yScale(value);
            return (
              <g key={`y-${tick}`}>
                <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
                <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{value.toFixed(normalization === "raw" ? 2 : 3)}</text>
              </g>
            );
          })}
          <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
          <line x1={pad.left} y1={baseline} x2={width - pad.right} y2={baseline} className="zero-spectrum-line" />
          {sensitivityCurves.map((item) => (
            <path key={item.key} d={curvePath(item.curve, xScale, yScale)} className={`spectrum-curve sensitivity ${item.key}`} />
          ))}
          {compareCurve.length > 1 && <path d={curvePath(compareCurve, xScale, yScale)} className="spectrum-curve compare" />}
          {curve.length > 1 && <path d={curvePath(curve, xScale, yScale)} className="spectrum-curve primary" />}
          {bandLabels.map(({ peak, index, key }, labelIndex) => {
            const x = xScale(peak.x);
            const y = yScale(peak.y);
            const labelY = clamp(peak.y >= 0 ? y - 14 - (labelIndex % 2) * 15 : y + 22 + (labelIndex % 2) * 15, pad.top + 16, height - pad.bottom - 14);
            const isActive = activeBand?.key === key;
            return (
              <g
                key={`band-${peak.x}-${index}`}
                className={`spectrum-band-label-group${isActive ? " active" : ""}`}
                role="button"
                tabIndex={0}
                onPointerEnter={() => setHoveredBandKey(key)}
                onPointerLeave={() => setHoveredBandKey(null)}
                onClick={() => setSelectedBandKey(key)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    setSelectedBandKey(key);
                  }
                }}
              >
                <line x1={x} y1={baseline} x2={x} y2={y} className="spectrum-band-marker" />
                <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} className="spectrum-band-hit-target" />
                <text x={clamp(x, pad.left + 22, width - pad.right - 22)} y={labelY} textAnchor="middle" className="spectrum-band-label">
                  {spectrumBandLabel(peak, index)}
                </text>
              </g>
            );
          })}
          {showSticks && primaryVisible.map((point) => (
            <line
              key={point.key}
              x1={xScale(point.x)}
              x2={xScale(point.x)}
              y1={baseline}
              y2={yScale(point.scaledIntensity)}
              className="spectrum-stick"
              onMouseEnter={() => setHovered(point)}
              onMouseLeave={() => setHovered(null)}
            />
          ))}
          {transitionLabels.map((point, index) => {
            const x = xScale(point.x);
            const stickY = yScale(point.scaledIntensity);
            const labelY = clamp(
              point.scaledIntensity >= 0 ? stickY - 18 - (index % 3) * 18 : stickY + 24 + (index % 3) * 18,
              pad.top + 20,
              height - pad.bottom - 24
            );
            const lines = spectrumTransitionLabelLines(
              point,
              showCanonical,
              showNto,
              showCmo,
              safeAssignmentCutoffPercent
            );
            return (
              <g
                key={`transition-label-${point.key}`}
                className={`spectrum-transition-label-group${hovered?.key === point.key ? " active" : ""}`}
                role="button"
                tabIndex={0}
                onPointerEnter={() => setHovered(point)}
                onPointerLeave={() => setHovered(null)}
                onFocus={() => setHovered(point)}
                onBlur={() => setHovered(null)}
              >
                <line x1={x} y1={baseline} x2={x} y2={stickY} className="spectrum-transition-marker" />
                <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} className="spectrum-transition-hit-target" />
                <text
                  x={clamp(x, pad.left + 58, width - pad.right - 58)}
                  y={labelY}
                  textAnchor="middle"
                  className="spectrum-transition-label"
                >
                  {lines.map((line, lineIndex) => (
                    <tspan key={`${point.key}-${lineIndex}`} x={clamp(x, pad.left + 58, width - pad.right - 58)} dy={lineIndex === 0 ? 0 : 13}>
                      {line}
                    </tspan>
                  ))}
                </text>
              </g>
            );
          })}
          {compareVisible.map((point) => (
            <circle key={`compare-${point.key}`} cx={xScale(point.x)} cy={yScale(point.scaledIntensity)} r="3.5" className="spectrum-compare-dot" />
          ))}
          <text x={width / 2} y={height - 8} textAnchor="middle" className="axis-title">{axisLabel}</text>
          <text x={18} y={24} className="axis-title">{normalization === "raw" ? columns.y : "normalized intensity"}</text>
        </svg>
        <div className="plot-readout">
          {hovered
            ? `${hovered.label}: ${axisLabel}=${hovered.x.toFixed(displayDecimals)}, f=${shortValue(hovered.intensity)}, shift=${((transitionShifts[hovered.key] ?? 0) + globalShiftEv).toFixed(3)} eV${spectrumPointAssignmentReadout(hovered, safeAssignmentCutoffPercent)}`
            : activeBand
              ? `${spectrumBandLabel(activeBand.peak, activeBand.index)}: ${activeBand.peak.x.toFixed(displayDecimals)} ${axisLabel}, height ${shortValue(activeBand.peak.y)}; ${spectrumPeakAssignment(activeBand.peak)}; contributors ${spectrumPeakContributors(activeBand.peak)}`
            : `Showing ${primaryVisible.length} of ${transitions.length} transition(s). Curve uses ${lineShape} broadening, FWHM ${fwhm} ${axisLabel}; assignment cutoff ${safeAssignmentCutoffPercent}%.`}
        </div>
        {displayedBand && (
          <div className="spectrum-selected-band-card" aria-live="polite">
            <strong>{spectrumBandLabel(displayedBand.peak, displayedBand.index)}</strong>
            <span>{displayedBand.peak.x.toFixed(displayDecimals)} {axisLabel}</span>
            <em>{spectrumPeakAssignment(displayedBand.peak)}</em>
            <small>{spectrumPeakContributors(displayedBand.peak)}</small>
          </div>
        )}
      </div>
      <SpectrumDiagnosticsPanel diagnostics={diagnostics} unit={axisUnit} />
      <div className="spectrum-analysis-grid">
        <SpectrumSensitivityPanel rows={sensitivityRows} unit={axisUnit} currentFwhm={safeFwhm} />
        <SpectrumBandAuditPanel
          bands={bandSummaries}
          unit={axisUnit}
          table={table}
          lineShape={lineShape}
          fwhm={safeFwhm}
          normalization={normalization}
          globalShiftEv={globalShiftEv}
        />
        <section className="spectrum-transition-editor">
          <div className="panel-headline">
            <div>
              <p className="eyebrow">Transition editor</p>
              <h3>Per-transition shifts and assignments</h3>
            </div>
            <div className="spectrum-transition-actions">
              <label>
                Assignment cutoff
                <input
                  aria-label="Per-transition assignment cutoff"
                  type="number"
                  value={assignmentCutoffPercent}
                  min="0"
                  max="100"
                  step="1"
                  onChange={(event) => setAssignmentCutoffPercent(parseFiniteNumberInput(event.target.value, 10))}
                />
                <small>%</small>
              </label>
              <button type="button" onClick={() => setTransitionShifts({})}>Reset shifts</button>
            </div>
          </div>
          <div className="spectrum-transition-sortbar" aria-label="Sort per-transition assignments">
            {sortButton("state", "State", "ORCA root or source row")}
            {sortButton("axis", axisLabel, `current ${axisLabel} axis value`)}
            {sortButton("oscillator", "Oscillator", "oscillator strength or parsed intensity")}
            {sortButton("shift", "Local shift", "manual per-transition shift in eV")}
            {sortButton("canonical", "Canonical", "CI orbital-pair assignment")}
            {sortButton("nto", "NTO", "natural transition orbital pair")}
            {sortButton("cmo", "CMO/NBO", "canonical MO character from NBO CMO projection")}
          </div>
          <div className="spectrum-transition-list">
            <div className="spectrum-transition-row spectrum-transition-header" role="row">
              <strong title="ORCA TDDFT root number when parsed; otherwise the source table row.">State</strong>
              <span title={`Transition coordinate in the active plot axis (${axisLabel}).`}>{axisLabel}</span>
              <span title="Oscillator strength or the active spectrum intensity column.">Oscillator</span>
              <span title="Manual per-transition shift in eV; added to the global shift.">Local shift</span>
              <em title="Canonical CI orbital-pair contributions at or above the cutoff.">Canonical assignment</em>
              <em title="Natural transition orbital pairs at or above the cutoff.">NTO assignment</em>
              <em title="NBO CMO projection paired to the TDDFT transition when parser data are present.">CMO/NBO assignment</em>
            </div>
            {editorRows.map((point) => (
              <div className="spectrum-transition-row" key={`editor-${point.key}`}>
                <strong>{point.label}</strong>
                <span>{point.x.toFixed(displayDecimals)} {axisLabel}</span>
                <span>{shortValue(point.intensity)}</span>
                <input
                  aria-label={`Shift ${point.label}`}
                  type="number"
                  step="0.01"
                  value={transitionShifts[point.key] ?? 0}
                  onChange={(event) => setTransitionShifts((current) => ({
                    ...current,
                    [point.key]: parseFiniteNumberInput(event.target.value, 0)
                  }))}
                />
                <em title={formatSpectrumAssignmentTerms(point.canonicalTerms, safeAssignmentCutoffPercent, "not assigned")}>
                  {formatSpectrumAssignmentTerms(point.canonicalTerms, safeAssignmentCutoffPercent, "not assigned")}
                </em>
                <em title={formatSpectrumAssignmentTerms(point.ntoTerms, safeAssignmentCutoffPercent, "not assigned")}>
                  {formatSpectrumAssignmentTerms(point.ntoTerms, safeAssignmentCutoffPercent, "not assigned")}
                </em>
                <em title={formatSpectrumAssignmentTerms(point.cmoTerms, safeAssignmentCutoffPercent, "CMO not linked")}>
                  {formatSpectrumAssignmentTerms(point.cmoTerms, safeAssignmentCutoffPercent, "CMO not linked")}
                </em>
              </div>
            ))}
          </div>
        </section>
        <section className="spectrum-peak-panel">
          <div className="panel-headline">
            <div>
              <p className="eyebrow">Envelope resolution</p>
              <h3>{peaks.length} band candidate(s)</h3>
            </div>
            <span className="quiet-text">Local maxima plus component shares from the current line shape; not a fitted spectrum model.</span>
          </div>
          <div className="peak-list">
            {peaks.map((peak, index) => (
              <div
                className={`peak-row spectrum-band-row${selectedBandKey === spectrumBandKey(peak, index) ? " active" : ""}`}
                key={`${peak.x}-${index}`}
                role="button"
                tabIndex={0}
                onPointerEnter={() => setHoveredBandKey(spectrumBandKey(peak, index))}
                onPointerLeave={() => setHoveredBandKey(null)}
                onClick={() => setSelectedBandKey(spectrumBandKey(peak, index))}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    setSelectedBandKey(spectrumBandKey(peak, index));
                  }
                }}
              >
                <strong>{spectrumBandLabel(peak, index)}</strong>
                <span>{peak.x.toFixed(displayDecimals)} {axisLabel}</span>
                <span>{shortValue(peak.y)}</span>
                <em>{spectrumPeakAssignment(peak)}</em>
                <small className="spectrum-band-contributors" title={spectrumPeakContributors(peak)}>
                  {spectrumPeakContributors(peak)}
                </small>
              </div>
            ))}
            {!peaks.length && <div className="empty-state small">No local envelope peak was detected in the selected range.</div>}
          </div>
        </section>
      </div>
    </div>
  );
}

const SPECTRUM_FIGURE_DATA_COLUMNS = [
  "series",
  "sample",
  "point_index",
  "state",
  "source_row",
  "axis_value",
  "axis_unit",
  "energy_eV",
  "wavelength_nm",
  "raw_intensity",
  "scaled_intensity",
  "total_shift_eV",
  "canonical_assignment",
  "nto_assignment",
  "cmo_nbo_assignment",
  "assignment_source",
  "band",
  "apparent_fwhm",
  "integrated_area",
  "contributors"
];

function buildSpectrumFigureDataRows({
  primaryVisible,
  compareVisible,
  curve,
  compareCurve,
  bandSummaries,
  axisUnit,
  tableTitle,
  compareTableTitle,
  transitionShifts,
  globalShiftEv,
  assignmentCutoffPercent
}: {
  primaryVisible: SpectrumPoint[];
  compareVisible: SpectrumPoint[];
  curve: SpectrumCurvePoint[];
  compareCurve: SpectrumCurvePoint[];
  bandSummaries: SpectrumBandSummary[];
  axisUnit: SpectrumAxisUnit;
  tableTitle: string;
  compareTableTitle: string;
  transitionShifts: Record<string, number>;
  globalShiftEv: number;
  assignmentCutoffPercent: number;
}): Record<string, unknown>[] {
  const rows: Record<string, unknown>[] = [];
  const stickRows = (points: SpectrumPoint[], series: string, sample: string) => {
    points.forEach((point, index) => {
      rows.push({
        series,
        sample,
        point_index: index + 1,
        state: point.label,
        source_row: point.row,
        axis_value: point.x,
        axis_unit: axisUnit,
        energy_eV: point.shiftedEnergyEv,
        wavelength_nm: EV_NM_PRODUCT / point.shiftedEnergyEv,
        raw_intensity: point.intensity,
        scaled_intensity: point.scaledIntensity,
        total_shift_eV: globalShiftEv + (transitionShifts[point.key] ?? 0),
        canonical_assignment: formatSpectrumAssignmentTerms(point.canonicalTerms, assignmentCutoffPercent, "not assigned"),
        nto_assignment: formatSpectrumAssignmentTerms(point.ntoTerms, assignmentCutoffPercent, "not assigned"),
        cmo_nbo_assignment: formatSpectrumAssignmentTerms(point.cmoTerms, assignmentCutoffPercent, "CMO not linked"),
        assignment_source: point.assignmentSource
      });
    });
  };
  stickRows(primaryVisible, "stick", tableTitle);
  stickRows(compareVisible, "comparison_stick", compareTableTitle);
  curve.forEach((point, index) => {
    rows.push({
      series: "envelope",
      sample: tableTitle,
      point_index: index + 1,
      axis_value: point.x,
      axis_unit: axisUnit,
      scaled_intensity: point.y
    });
  });
  compareCurve.forEach((point, index) => {
    rows.push({
      series: "comparison_envelope",
      sample: compareTableTitle,
      point_index: index + 1,
      axis_value: point.x,
      axis_unit: axisUnit,
      scaled_intensity: point.y
    });
  });
  bandSummaries.forEach((band, index) => {
    rows.push({
      series: "band",
      sample: tableTitle,
      point_index: index + 1,
      axis_value: band.center,
      axis_unit: axisUnit,
      scaled_intensity: band.height,
      band: band.label,
      apparent_fwhm: band.apparentFwhm,
      integrated_area: band.area,
      canonical_assignment: band.assignment,
      contributors: band.contributors
    });
  });
  return rows;
}

function SpectrumSensitivityPanel({
  rows,
  unit,
  currentFwhm
}: {
  rows: SpectrumSensitivityRow[];
  unit: SpectrumAxisUnit;
  currentFwhm: number;
}) {
  const axisLabel = SPECTRUM_UNITS[unit].label;
  const decimals = SPECTRUM_UNITS[unit].decimals;
  const current = rows.find((row) => row.key === "current") ?? null;
  const unstable = rows.filter((row) => row.status === "warn").length;
  return (
    <section className="spectrum-sensitivity-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Broadening sensitivity</p>
          <h3>{rows.length ? `${unstable} assumption-sensitive scenario(s)` : "Envelope disabled"}</h3>
        </div>
        <span className="quiet-text">
          FWHM and line shape can move apparent maxima; sticks remain the parser evidence.
        </span>
      </div>
      {rows.length ? (
        <div className="spectrum-sensitivity-list" aria-label="Spectrum broadening sensitivity scenarios">
          {rows.map((row) => (
            <div className={`spectrum-sensitivity-row ${row.status}`} key={row.key}>
              <strong>{row.label}</strong>
              <span>{row.shape}, {row.fwhm.toFixed(decimals)} {axisLabel}</span>
              <em>{row.primaryPeak ? `${row.primaryPeak.x.toFixed(decimals)} ${axisLabel}` : "no peak"}</em>
              <small>
                {row.primaryPeak
                  ? `${row.peakCount} maxima; area ${shortValue(row.area)}; ${row.shiftFromCurrent !== null ? `shift ${row.shiftFromCurrent.toFixed(decimals)} ${axisLabel}; ` : ""}${spectrumPeakContributors(row.primaryPeak)}`
                  : `no maximum above cutoff; current FWHM ${currentFwhm.toFixed(decimals)} ${axisLabel}`}
              </small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">Turn on convolution to audit how broadening assumptions affect apparent spectral bands.</div>
      )}
      {current?.primaryPeak && (
        <div className="spectrum-sensitivity-note">
          <strong>Current leading band</strong>
          <span>{spectrumBandLabel(current.primaryPeak, 0)} at {current.primaryPeak.x.toFixed(decimals)} {axisLabel}: {spectrumPeakContributors(current.primaryPeak)}</span>
        </div>
      )}
    </section>
  );
}

function SpectrumBandAuditPanel({
  bands,
  unit,
  table,
  lineShape,
  fwhm,
  normalization,
  globalShiftEv
}: {
  bands: SpectrumBandSummary[];
  unit: SpectrumAxisUnit;
  table: TableDataset;
  lineShape: SpectrumLineShape;
  fwhm: number;
  normalization: SpectrumNormalization;
  globalShiftEv: number;
}) {
  const axisLabel = SPECTRUM_UNITS[unit].label;
  const decimals = SPECTRUM_UNITS[unit].decimals;
  const exportColumns = [
    "band",
    "center",
    "axis_unit",
    "height",
    "apparent_fwhm",
    "integrated_area",
    "assignment",
    "leading_contributor",
    "leading_contributor_percent",
    "contributors",
    "line_shape",
    "input_fwhm",
    "normalization",
    "global_shift_eV",
    "source_table"
  ];
  const exportRows = spectrumBandExportRows(bands, table, unit, lineShape, fwhm, normalization, globalShiftEv);
  return (
    <section className="spectrum-band-audit-panel" aria-label="Spectrum band audit">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Band audit</p>
          <h3>{bands.length ? `${bands.length} model band(s)` : "No resolved model bands"}</h3>
        </div>
        <button type="button" disabled={!bands.length} onClick={() => downloadCsv("orca-spectrum-band-audit.csv", exportRows, exportColumns)}>
          Export band CSV
        </button>
      </div>
      <span className="quiet-text">
        Apparent FWHM, integrated area, and leading contributor are derived from the active convolution, not refitted experimental peaks.
      </span>
      <div className="spectrum-band-audit-list">
        {bands.map((band) => (
          <div className={`spectrum-band-audit-row ${band.status}`} key={band.key}>
            <strong>{band.label}</strong>
            <span>{band.center.toFixed(decimals)} {axisLabel}</span>
            <span>{band.apparentFwhm !== null ? band.apparentFwhm.toFixed(decimals) : "N/A"} {axisLabel}</span>
            <span>{shortValue(band.area)}</span>
            <em>{band.assignment}</em>
            <small>{band.contributors}</small>
          </div>
        ))}
        {!bands.length && <div className="empty-state small">No local maximum passed the current cutoff; adjust range, FWHM, or peak threshold before exporting a band table.</div>}
      </div>
    </section>
  );
}

function SpectrumDiagnosticsPanel({
  diagnostics,
  unit
}: {
  diagnostics: ReturnType<typeof buildSpectrumDiagnostics>;
  unit: SpectrumAxisUnit;
}) {
  const axisLabel = SPECTRUM_UNITS[unit].label;
  const decimals = SPECTRUM_UNITS[unit].decimals;
  return (
    <section className="spectrum-diagnostics-panel">
      <article>
        <span>Transitions in window</span>
        <strong>{diagnostics.count}</strong>
        <small>{diagnostics.assignedCount} with parser assignments</small>
      </article>
      <article>
        <span>Strongest stick</span>
        <strong>{diagnostics.strongest ? `${diagnostics.strongest.x.toFixed(decimals)} ${axisLabel}` : "N/A"}</strong>
        <small>{diagnostics.strongest ? `${diagnostics.strongest.label}, f=${shortValue(diagnostics.strongest.intensity)}` : "No transition"}</small>
      </article>
      <article>
        <span>Integrated intensity</span>
        <strong>{shortValue(diagnostics.integratedAbsIntensity)}</strong>
        <small>sum of absolute plotted sticks</small>
      </article>
      <article>
        <span>Dipole components</span>
        <strong>{diagnostics.strongestDipole}</strong>
        <small>for strongest assigned oscillator row</small>
      </article>
      <article>
        <span>Resolved maxima</span>
        <strong>{diagnostics.peakCount}</strong>
        <small>{diagnostics.primaryPeak ? `${diagnostics.primaryPeak.x.toFixed(decimals)} ${axisLabel}` : "No envelope peak"}</small>
      </article>
    </section>
  );
}

function buildSpectrumTransitions(
  table: TableDataset,
  cmoLookup: SpectrumCmoLookup = EMPTY_SPECTRUM_CMO_LOOKUP
): SpectrumTransition[] {
  const columns = getSpectraColumns(table);
  if (!columns) {
    return [];
  }
  return table.rows
    .map((row, index) => {
      const intensity = toNumber(row[columns.y]);
      const energyEv = spectrumEnergyEv(row, columns);
      if (intensity === null || energyEv === null || energyEv <= 0) {
        return null;
      }
      const root = spectrumRoot(row);
      const wavelengthNm = spectrumWavelengthNm(row, columns, energyEv);
      const label = root ? `State ${root}` : `Row ${index + 1}`;
      const canonicalTerms = buildCanonicalAssignmentTerms(row);
      const ntoTerms = buildNtoAssignmentTerms(row);
      const cmoTerms = buildCmoAssignmentTerms(row, cmoLookup);
      return {
        key: `${table.id}:${index + 1}`,
        row: index + 1,
        label,
        root,
        energyEv,
        wavelengthNm,
        intensity,
        canonical: formatSpectrumAssignmentTerms(canonicalTerms, 10, ""),
        nto: formatSpectrumAssignmentTerms(ntoTerms, 10, ""),
        cmo: formatSpectrumAssignmentTerms(cmoTerms, 10, ""),
        canonicalTerms,
        ntoTerms,
        cmoTerms,
        dipole: {
          x: firstNumber(row.dx_au, row.px_au),
          y: firstNumber(row.dy_au, row.py_au),
          z: firstNumber(row.dz_au, row.pz_au),
          strength: firstNumber(row.dipole_strength_au2, row.velocity_strength_au2)
        },
        rotatoryStrength: firstNumber(row.rotatory_strength_cgs),
        assignmentSource: String(row.assignment_source ?? row.nto_assignment_source ?? "")
      };
    })
    .filter((point): point is SpectrumTransition => point !== null)
    .slice(0, 600);
}

function spectrumEnergyEv(row: Record<string, unknown>, columns: NonNullable<ReturnType<typeof getSpectraColumns>>) {
  if (columns.energy) {
    const explicitEnergy = toNumber(row[columns.energy]);
    if (explicitEnergy !== null) {
      return spectrumColumnEnergyToEv(explicitEnergy, columns.energy);
    }
  }
  const x = toNumber(row[columns.x]);
  if (x === null || x <= 0) {
    return null;
  }
  return spectrumColumnEnergyToEv(x, columns.x);
}

function spectrumColumnEnergyToEv(value: number, column: string) {
  const normalized = normalizeColumn(column);
  if (/wavelength|lambda|nm/.test(normalized)) {
    return EV_NM_PRODUCT / value;
  }
  if (/cm1|wavenumber/.test(normalized)) {
    return value / EV_TO_CM1;
  }
  if (/hartree|eh|au/.test(normalized)) {
    return value * HARTREE_TO_EV;
  }
  return value;
}

function spectrumWavelengthNm(
  row: Record<string, unknown>,
  columns: NonNullable<ReturnType<typeof getSpectraColumns>>,
  energyEv: number
) {
  const wavelength = columns.wavelength ? toNumber(row[columns.wavelength]) : null;
  return wavelength !== null && wavelength > 0 ? wavelength : EV_NM_PRODUCT / energyEv;
}

function spectrumRoot(row: Record<string, unknown>) {
  return (
    toNumber(row.to_root) ??
    toNumber(row.state) ??
    toNumber(row.root) ??
    toNumber(row.energy_matched_state)
  );
}

function buildCanonicalAssignmentTerms(row: Record<string, unknown>): SpectrumAssignmentTerm[] {
  const transitions = arrayOfObjects(row.significant_transitions).length
    ? arrayOfObjects(row.significant_transitions)
    : arrayOfObjects(row.transitions);
  if (!transitions.length) {
    return directSpectrumAssignmentTerms(row, [
      "canonical_assignment",
      "canonical_transition",
      "significant_transitions",
      "transition_assignment"
    ]);
  }
  return transitions
    .map((transition) => {
      const from = spectrumAssignmentValue(transition.from_orbital ?? transition.from);
      const to = spectrumAssignmentValue(transition.to_orbital ?? transition.to);
      if (!from || !to) {
        return null;
      }
      const coefficient = toNumber(transition.coefficient);
      const weight = firstNumber(transition.weight, transition.percent, transition.weight_percent);
      const score = weight ?? (coefficient !== null ? coefficient * coefficient : null);
      const percent = spectrumTermPercent(score);
      return makeSpectrumAssignmentTerm(
        `${from}->${to}`,
        score,
        percent !== null ? `${formatSpectrumPercent(percent)}%` : undefined
      );
    })
    .filter((term): term is SpectrumAssignmentTerm => term !== null)
    .sort(compareSpectrumAssignmentTerms);
}

function buildNtoAssignmentTerms(row: Record<string, unknown>): SpectrumAssignmentTerm[] {
  const pairs = arrayOfObjects(row.significant_pairs).length
    ? arrayOfObjects(row.significant_pairs)
    : arrayOfObjects(row.pairs);
  if (!pairs.length) {
    return directSpectrumAssignmentTerms(row, [
      "nto_assignment",
      "nto_transition",
      "significant_pairs",
      "nto_pairs"
    ]);
  }
  return pairs
    .map((pair) => {
      const from = spectrumAssignmentValue(pair.from_orbital ?? pair.from);
      const to = spectrumAssignmentValue(pair.to_orbital ?? pair.to);
      if (!from || !to) {
        return null;
      }
      const occupation = firstNumber(pair.occupation, pair.weight, pair.percent);
      return makeSpectrumAssignmentTerm(
        `${from}->${to}`,
        occupation,
        occupation !== null ? `n=${occupation.toFixed(2)}` : undefined
      );
    })
    .filter((term): term is SpectrumAssignmentTerm => term !== null)
    .sort(compareSpectrumAssignmentTerms);
}

function buildCmoAssignmentTerms(
  row: Record<string, unknown>,
  cmoLookup: SpectrumCmoLookup
): SpectrumAssignmentTerm[] {
  const direct = directSpectrumAssignmentTerms(row, [
    "cmo_assignment",
    "cmo_nbo_assignment",
    "cmo_character",
    "nbo_cmo_character",
    "cmo_nbo_character",
    "cmo_nbo_projection",
    "dominant_cmo",
    "dominant_nbo"
  ]);
  if (direct.length) {
    return direct;
  }
  const structured = arrayOfObjects(row.cmo_transitions).length
    ? arrayOfObjects(row.cmo_transitions)
    : arrayOfObjects(row.cmo_contributions);
  if (structured.length) {
    return structured
      .map((entry) => {
        const label = spectrumAssignmentValue(entry.character_label ?? entry.nbo_desc ?? entry.label ?? entry.raw);
        if (!label) {
          return null;
        }
        const score = firstNumber(entry.approx_percent, entry.percent, entry.weight, entry.coefficient);
        const percent = spectrumTermPercent(score);
        return makeSpectrumAssignmentTerm(
          label,
          score,
          percent !== null ? `${formatSpectrumPercent(percent)}%` : undefined
        );
      })
      .filter((term): term is SpectrumAssignmentTerm => term !== null)
      .sort(compareSpectrumAssignmentTerms);
  }
  const transitions = arrayOfObjects(row.significant_transitions).length
    ? arrayOfObjects(row.significant_transitions)
    : arrayOfObjects(row.transitions);
  return transitions
    .map((transition) => {
      const label = formatSpectrumTransitionCmoCharacter(transition, cmoLookup);
      if (!label) {
        return null;
      }
      const coefficient = toNumber(transition.coefficient);
      const score = firstNumber(transition.weight, transition.percent, transition.weight_percent) ??
        (coefficient !== null ? coefficient * coefficient : null);
      const percent = spectrumTermPercent(score);
      return makeSpectrumAssignmentTerm(
        label,
        score,
        percent !== null ? `${formatSpectrumPercent(percent)}%` : undefined
      );
    })
    .filter((term): term is SpectrumAssignmentTerm => term !== null)
    .sort(compareSpectrumAssignmentTerms);
}

function makeSpectrumAssignmentTerm(
  label: string,
  score: number | null,
  scoreLabel?: string
): SpectrumAssignmentTerm {
  const term: SpectrumAssignmentTerm = { label, score };
  if (scoreLabel) {
    term.scoreLabel = scoreLabel;
  }
  return term;
}

function directSpectrumAssignmentTerms(
  row: Record<string, unknown>,
  keys: string[]
): SpectrumAssignmentTerm[] {
  for (const key of keys) {
    const value = row[key];
    if (typeof value === "string") {
      const normalized = value.trim();
      if (normalized && normalized !== "N/A" && normalized !== "—") {
        return normalized
          .split(/\s*;\s*/)
          .map((part) => part.trim())
          .filter(Boolean)
          .map((label) => ({ label, score: null }));
      }
    }
    if (Array.isArray(value) && value.every((item) => typeof item === "string")) {
      return value
        .map((item) => item.trim())
        .filter(Boolean)
        .map((label) => ({ label, score: null }));
    }
  }
  return [];
}

function spectrumAssignmentValue(value: unknown) {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    return trimmed && trimmed !== "N/A" ? prettifyOrbitalCharacterLabel(trimmed) : "";
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return "";
}

function prettifyOrbitalCharacterLabel(value: string) {
  return value
    .replace(/\bsigma[-_ ]?star\b/gi, "σ*")
    .replace(/\bsigma\s*\*/gi, "σ*")
    .replace(/\bsigma\b/gi, "σ")
    .replace(/\bpi[-_ ]?star\b/gi, "π*")
    .replace(/\bpi\s*\*/gi, "π*")
    .replace(/\bpi\b/gi, "π");
}

function compareSpectrumAssignmentTerms(left: SpectrumAssignmentTerm, right: SpectrumAssignmentTerm) {
  const leftScore = spectrumTermPercent(left.score);
  const rightScore = spectrumTermPercent(right.score);
  if (leftScore !== null || rightScore !== null) {
    return (rightScore ?? -Infinity) - (leftScore ?? -Infinity);
  }
  return left.label.localeCompare(right.label);
}

function spectrumTermPercent(score: number | null | undefined) {
  if (score === null || score === undefined || !Number.isFinite(score)) {
    return null;
  }
  const absolute = Math.abs(score);
  return absolute <= 1 ? absolute * 100 : absolute;
}

function formatSpectrumPercent(percent: number) {
  return percent >= 10 ? percent.toFixed(0) : percent >= 1 ? percent.toFixed(1) : percent.toFixed(2);
}

function arrayOfObjects(value: unknown) {
  return Array.isArray(value)
    ? (value.filter((item) => isPlainObject(item)) as Record<string, unknown>[])
    : [];
}

function buildSpectrumCmoLookup(properties: PropertiesResponse | null): SpectrumCmoLookup {
  return buildNboCmoLookup(getNboObject(properties));
}

function formatSpectrumTransitionCmoCharacter(
  transition: Record<string, unknown>,
  cmoLookup: SpectrumCmoLookup
) {
  return formatTransitionCmo(pairTransitionCmo(transition, cmoLookup));
}

function applySpectrumControls(
  transitions: SpectrumTransition[],
  unit: SpectrumAxisUnit,
  normalization: SpectrumNormalization,
  globalShiftEv: number,
  transitionShifts: Record<string, number>
): SpectrumPoint[] {
  const shifted = transitions.map((transition) => {
    const shiftedEnergyEv = Math.max(1e-6, transition.energyEv + globalShiftEv + (transitionShifts[transition.key] ?? 0));
    return {
      ...transition,
      shiftedEnergyEv,
      x: spectrumAxisValue(shiftedEnergyEv, unit),
      scaledIntensity: transition.intensity
    };
  });
  return normalizeSpectralIntensities(shifted, normalization);
}

function spectrumAxisValue(energyEv: number, unit: SpectrumAxisUnit) {
  if (unit === "nm") {
    return EV_NM_PRODUCT / energyEv;
  }
  if (unit === "cm-1") {
    return energyEv * EV_TO_CM1;
  }
  return energyEv;
}

function spectrumDomain(points: SpectrumPoint[]) {
  return spectralDomain(points);
}

function roundSpectrumValue(value: number, unit: SpectrumAxisUnit) {
  const decimals = SPECTRUM_UNITS[unit].decimals;
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function buildConvolutedCurve(
  points: SpectrumPoint[],
  min: number,
  max: number,
  fwhm: number,
  lineShape: SpectrumLineShape,
  samples: number
): SpectrumCurvePoint[] {
  return buildSpectralEnvelopeCurve(points, min, max, fwhm, lineShape, samples);
}

function estimateSpectrumPeaks(
  curve: SpectrumCurvePoint[],
  transitions: SpectrumPoint[],
  fwhm: number,
  lineShape: SpectrumLineShape,
  thresholdFraction: number
): SpectrumPeak[] {
  return estimateSpectralPeaks(curve, transitions, fwhm, lineShape, thresholdFraction);
}

function buildSpectrumSensitivityRows(
  transitions: SpectrumPoint[],
  xMin: number,
  xMax: number,
  fwhm: number,
  lineShape: SpectrumLineShape,
  thresholdFraction: number
): SpectrumSensitivityRow[] {
  if (!transitions.length || xMax <= xMin) {
    return [];
  }
  const scenarios: Array<{ key: string; label: string; shape: SpectrumLineShape; fwhm: number }> = [
    { key: "current", label: "Current model", shape: lineShape, fwhm },
    { key: "narrow", label: "Narrower FWHM", shape: lineShape, fwhm: Math.max(fwhm * 0.5, 1e-6) },
    { key: "wide", label: "Wider FWHM", shape: lineShape, fwhm: Math.max(fwhm * 2, 1e-6) },
    { key: "gaussian", label: "Gaussian shape", shape: "gaussian", fwhm },
    { key: "lorentzian", label: "Lorentzian shape", shape: "lorentzian", fwhm },
    { key: "pseudo-voigt", label: "Pseudo-Voigt shape", shape: "pseudo-voigt", fwhm }
  ];
  const evaluated = scenarios.map((scenario) => {
    const curve = buildConvolutedCurve(transitions, xMin, xMax, scenario.fwhm, scenario.shape, 360);
    const peaks = estimateSpectrumPeaks(curve, transitions, scenario.fwhm, scenario.shape, thresholdFraction);
    const primaryPeak = strongestSpectrumPeak(peaks);
    return {
      ...scenario,
      curve,
      peaks,
      primaryPeak,
      area: integrateAbsSpectrumCurve(curve)
    };
  });
  const current = evaluated[0];
  const currentLead = current.primaryPeak ? spectrumPeakLeadLabel(current.primaryPeak) : "";
  return evaluated.map((scenario): SpectrumSensitivityRow => {
    const shiftFromCurrent = scenario.primaryPeak && current.primaryPeak ? scenario.primaryPeak.x - current.primaryPeak.x : null;
    const lead = scenario.primaryPeak ? spectrumPeakLeadLabel(scenario.primaryPeak) : "";
    const peakCountChanged = scenario.peaks.length !== current.peaks.length;
    const bandMoved = shiftFromCurrent !== null && Math.abs(shiftFromCurrent) > fwhm * 0.25;
    const leadChanged = Boolean(currentLead && lead && lead !== currentLead);
    return {
      key: scenario.key,
      label: scenario.label,
      shape: scenario.shape,
      fwhm: scenario.fwhm,
      peakCount: scenario.peaks.length,
      primaryPeak: scenario.primaryPeak,
      area: scenario.area,
      shiftFromCurrent,
      status: scenario.key === "current" ? "ok" : peakCountChanged || bandMoved || leadChanged ? "warn" : "ok"
    };
  });
}

function buildSpectrumSensitivityCurves(
  transitions: SpectrumPoint[],
  xMin: number,
  xMax: number,
  fwhm: number,
  lineShape: SpectrumLineShape
): SpectrumSensitivityCurve[] {
  if (!transitions.length || xMax <= xMin) {
    return [];
  }
  return [
    {
      key: "narrow",
      label: "narrower FWHM",
      curve: buildConvolutedCurve(transitions, xMin, xMax, Math.max(fwhm * 0.5, 1e-6), lineShape, 360)
    },
    {
      key: "wide",
      label: "wider FWHM",
      curve: buildConvolutedCurve(transitions, xMin, xMax, Math.max(fwhm * 2, 1e-6), lineShape, 360)
    }
  ];
}

function strongestSpectrumPeak(peaks: SpectrumPeak[]) {
  return peaks.slice().sort((a, b) => Math.abs(b.y) - Math.abs(a.y))[0] ?? null;
}

function spectrumPeakLeadLabel(peak: SpectrumPeak) {
  return peak.contributors[0]?.label ?? peak.nearest?.label ?? "";
}

function integrateAbsSpectrumCurve(curve: SpectrumCurvePoint[]) {
  return integrateAbsSpectralCurve(curve);
}

function buildSpectrumBandSummaries(peaks: SpectrumPeak[], curve: SpectrumCurvePoint[]): SpectrumBandSummary[] {
  return peaks.map((peak, index) => {
    const bounds = spectrumPeakHalfHeightBounds(peak, curve);
    const area = bounds ? integrateAbsSpectrumCurveWindow(curve, bounds.left, bounds.right) : 0;
    const lead = peak.contributors[0] ?? null;
    const leadFraction = lead?.fraction ?? null;
    const apparentFwhm = bounds ? bounds.right - bounds.left : null;
    return {
      key: `${peak.x}:${index}`,
      label: spectrumBandLabel(peak, index),
      center: peak.x,
      height: peak.y,
      apparentFwhm,
      area,
      assignment: spectrumPeakAssignment(peak),
      contributors: spectrumPeakContributors(peak),
      leadContributor: lead?.label ?? peak.nearest?.label ?? "unassigned",
      leadFraction,
      status: apparentFwhm === null ? "warn" : leadFraction !== null && leadFraction < 0.5 ? "warn" : "ok"
    };
  });
}

function spectrumPeakHalfHeightBounds(peak: SpectrumPeak, curve: SpectrumCurvePoint[]) {
  if (curve.length < 3 || Math.abs(peak.y) <= 0) {
    return null;
  }
  const peakIndex = curve.reduce((bestIndex, point, index) =>
    Math.abs(point.x - peak.x) < Math.abs(curve[bestIndex].x - peak.x) ? index : bestIndex
  , 0);
  const halfHeight = Math.abs(peak.y) / 2;
  const left = spectrumHalfHeightCrossing(curve, peakIndex, -1, halfHeight);
  const right = spectrumHalfHeightCrossing(curve, peakIndex, 1, halfHeight);
  if (left === null || right === null || right <= left) {
    return null;
  }
  return { left, right };
}

function spectrumHalfHeightCrossing(curve: SpectrumCurvePoint[], peakIndex: number, direction: -1 | 1, halfHeight: number) {
  let index = peakIndex;
  while (index + direction >= 0 && index + direction < curve.length) {
    const current = curve[index];
    const next = curve[index + direction];
    const currentAbs = Math.abs(current.y);
    const nextAbs = Math.abs(next.y);
    if (currentAbs >= halfHeight && nextAbs <= halfHeight) {
      const denominator = currentAbs - nextAbs || 1;
      const fraction = (currentAbs - halfHeight) / denominator;
      return current.x + (next.x - current.x) * fraction;
    }
    index += direction;
  }
  return null;
}

function integrateAbsSpectrumCurveWindow(curve: SpectrumCurvePoint[], left: number, right: number) {
  if (curve.length < 2 || right <= left) {
    return 0;
  }
  const points = [
    { x: left, y: interpolateSpectrumCurveY(curve, left) },
    ...curve.filter((point) => point.x > left && point.x < right),
    { x: right, y: interpolateSpectrumCurveY(curve, right) }
  ].sort((a, b) => a.x - b.x);
  return integrateAbsSpectrumCurve(points);
}

function interpolateSpectrumCurveY(curve: SpectrumCurvePoint[], x: number) {
  return interpolateSpectralCurveY(curve, x);
}

function spectrumBandExportRows(
  bands: SpectrumBandSummary[],
  table: TableDataset,
  unit: SpectrumAxisUnit,
  lineShape: SpectrumLineShape,
  fwhm: number,
  normalization: SpectrumNormalization,
  globalShiftEv: number
) {
  return bands.map((band) => ({
    band: band.label,
    center: band.center,
    axis_unit: SPECTRUM_UNITS[unit].label,
    height: band.height,
    apparent_fwhm: band.apparentFwhm ?? "",
    integrated_area: band.area,
    assignment: band.assignment,
    leading_contributor: band.leadContributor,
    leading_contributor_percent: band.leadFraction !== null ? band.leadFraction * 100 : "",
    contributors: band.contributors,
    line_shape: lineShape,
    input_fwhm: fwhm,
    normalization,
    global_shift_eV: globalShiftEv,
    source_table: table.title
  }));
}

function buildSpectrumDiagnostics(
  transitions: SpectrumPoint[],
  peaks: ReturnType<typeof estimateSpectrumPeaks>
) {
  const strongest = transitions
    .slice()
    .sort((a, b) => Math.abs(b.intensity) - Math.abs(a.intensity))[0] ?? null;
  const strongestDipole = strongest?.dipole
    ? [
        strongest.dipole.x !== null ? `x ${strongest.dipole.x.toFixed(3)}` : "",
        strongest.dipole.y !== null ? `y ${strongest.dipole.y.toFixed(3)}` : "",
        strongest.dipole.z !== null ? `z ${strongest.dipole.z.toFixed(3)}` : ""
      ].filter(Boolean).join(" / ") || "N/A"
    : "N/A";
  return {
    count: transitions.length,
    assignedCount: transitions.filter((point) =>
      point.canonicalTerms.length ||
      point.ntoTerms.length ||
      point.cmoTerms.length ||
      point.assignmentSource
    ).length,
    strongest,
    strongestDipole,
    integratedAbsIntensity: transitions.reduce((sum, point) => sum + Math.abs(point.intensity), 0),
    peakCount: peaks.length,
    primaryPeak: peaks.slice().sort((a, b) => Math.abs(b.y) - Math.abs(a.y))[0] ?? null
  };
}

function buildSpectrumCalibrationContext({
  table,
  compareTable,
  primaryVisible,
  compareVisible,
  peaks,
  bandSummaries,
  curve,
  compareCurve,
  axisUnit,
  referencePeak,
  globalShiftEv,
  transitionShifts
}: {
  table: TableDataset;
  compareTable: TableDataset | null;
  primaryVisible: SpectrumPoint[];
  compareVisible: SpectrumPoint[];
  peaks: SpectrumPeak[];
  bandSummaries: SpectrumBandSummary[];
  curve: SpectrumCurvePoint[];
  compareCurve: SpectrumCurvePoint[];
  axisUnit: SpectrumAxisUnit;
  referencePeak: number | null;
  globalShiftEv: number;
  transitionShifts: Record<string, number>;
}) {
  const decimals = SPECTRUM_UNITS[axisUnit].decimals;
  const axisLabel = SPECTRUM_UNITS[axisUnit].label;
  const leadPeak = strongestSpectrumPeak(peaks);
  const leadBand = leadPeak
    ? bandSummaries.find((band) => Math.abs(band.center - leadPeak.x) < 1e-9) ?? null
    : bandSummaries[0] ?? null;
  const leadCenter = leadBand?.center ?? leadPeak?.x ?? null;
  const leadCenterEv = leadCenter !== null ? spectrumAxisValueToEv(leadCenter, axisUnit) : null;
  const referencePeakEv = referencePeak !== null ? spectrumAxisValueToEv(referencePeak, axisUnit) : null;
  const suggestedShiftEv = referencePeakEv !== null && leadCenterEv !== null ? referencePeakEv - leadCenterEv : null;
  const shiftedRows = Object.values(transitionShifts).filter((value) => Math.abs(value) > 1e-9).length;
  const matches = matchSpectrumCalibrationPairs(primaryVisible, compareVisible);
  const residualsEv = matches.map((match) => match.residualEv);
  const meanAbsResidualEv = residualsEv.length
    ? residualsEv.reduce((sum, value) => sum + Math.abs(value), 0) / residualsEv.length
    : null;
  const rmsResidualEv = residualsEv.length
    ? Math.sqrt(residualsEv.reduce((sum, value) => sum + value * value, 0) / residualsEv.length)
    : null;
  const curveSimilarity = spectrumCurveCosineSimilarity(curve, compareCurve);
  const comparisonReady = compareVisible.length > 0 || referencePeak !== null;
  const leadAssignment = leadBand?.assignment ?? (leadPeak ? spectrumPeakAssignment(leadPeak) : null);
  const leadLabel = leadBand?.label ?? (leadPeak ? spectrumBandLabel(leadPeak, 0) : null);

  const rows: SpectrumCalibrationRow[] = [
    {
      key: "reference-peak",
      label: "Reference peak",
      value: referencePeak !== null ? `${referencePeak.toFixed(decimals)} ${axisLabel}` : "not loaded",
      detail: referencePeak !== null
        ? `Reference converts to ${formatNullableNumber(referencePeakEv, 4)} eV; compare against the calculated leading band before applying a UV shift.`
        : "Enter an experimental or reference maximum, or choose a comparison spectrum, before making calibrated-spectrum claims.",
      status: referencePeak !== null ? "warn" : "missing"
    },
    {
      key: "calculated-leading-band",
      label: "Calculated leading band",
      value: leadCenter !== null ? `${leadCenter.toFixed(decimals)} ${axisLabel}` : "no band",
      detail: leadCenterEv !== null
        ? `${leadLabel ?? "leading envelope band"} at ${formatNullableNumber(leadCenterEv, 4)} eV; assignment ${leadAssignment ?? "unassigned"}.`
        : "No modeled envelope band is available for reference alignment.",
      status: leadCenter !== null ? "ok" : "missing"
    },
    {
      key: "suggested-uv-shift",
      label: "Suggested UV shift",
      value: suggestedShiftEv !== null ? `${formatNullableNumber(suggestedShiftEv, 4)} eV` : "reference needed",
      detail: suggestedShiftEv !== null
        ? "Applying this moves the leading calculated band toward the reference peak; it is post-processing calibration, not a new TDDFT result."
        : `Active global shift is ${globalShiftEv.toFixed(4)} eV; local shifted rows ${shiftedRows}.`,
      status: suggestedShiftEv !== null ? "warn" : Math.abs(globalShiftEv) > 1e-9 || shiftedRows ? "warn" : "ok"
    },
    {
      key: "comparison-overlay",
      label: "Comparison overlay",
      value: compareTable ? compareTable.title : "none",
      detail: compareTable
        ? `${compareVisible.length} comparison transition(s); ${matches.length} matched residual pair(s) by root or nearest energy.`
        : "SpecDis-style experimental/calculated comparison needs a loaded reference curve or table; current view is simulation-only.",
      status: compareTable ? "warn" : "missing"
    },
    {
      key: "residual-metrics",
      label: "Residual metrics",
      value: rmsResidualEv !== null ? `RMS ${formatNullableNumber(rmsResidualEv, 4)} eV` : "not available",
      detail: meanAbsResidualEv !== null
        ? `Mean absolute residual ${formatNullableNumber(meanAbsResidualEv, 4)} eV over ${matches.length} matched point(s); report match rule and units.`
        : "Residuals are only meaningful after a reference or comparison spectrum is selected.",
      status: rmsResidualEv !== null ? "warn" : "missing"
    },
    {
      key: "curve-similarity",
      label: "Curve similarity",
      value: curveSimilarity !== null ? formatNullableNumber(curveSimilarity, 4) : "not available",
      detail: curveSimilarity !== null
        ? "Cosine-like similarity of current and comparison envelopes over the same plotted grid; not a substitute for experimental uncertainty."
        : "Similarity factor requires both active and comparison broadened curves.",
      status: curveSimilarity !== null ? "warn" : "missing"
    },
    {
      key: "axis-calibration-boundary",
      label: "Axis calibration boundary",
      value: axisUnit === "nm" ? "nonlinear wavelength axis" : `${axisLabel} axis`,
      detail: axisUnit === "nm"
        ? "A constant eV shift is nonlinear in nm; report whether alignment was made in energy or wavelength coordinates."
        : "Energy and wavenumber shifts are easier to report consistently; keep units and conversion explicit.",
      status: axisUnit === "nm" ? "warn" : "ok"
    },
    {
      key: "claim-boundary",
      label: "Claim boundary",
      value: comparisonReady ? "calibration is explicit" : "simulation only",
      detail: "A broadened curve with shifts is still a simulated spectrum; do not call it experimental without imported experimental data and residual or similarity reporting.",
      status: comparisonReady ? "warn" : "ok"
    }
  ];

  const manifest: SpectrumCalibrationManifest = {
    schema: "orca-workbench-spectrum-calibration-ledger/v1",
    source: {
      tableTitle: table.title,
      comparisonTitle: compareTable?.title ?? null,
      axisUnit,
      referencePeak,
      referencePeakEv
    },
    calculatedBand: {
      center: leadCenter,
      centerEv: leadCenterEv,
      label: leadLabel,
      assignment: leadAssignment
    },
    calibration: {
      suggestedShiftEv,
      activeGlobalShiftEv: globalShiftEv,
      localShiftCount: shiftedRows,
      matchedResidualCount: matches.length,
      meanAbsResidualEv,
      rmsResidualEv,
      curveSimilarity
    },
    rows,
    researchAnchors: [
      "ORCA orca_mapspc: calculated line spectra and convoluted continuous band shapes require declared axis, width, line shape, and point count.",
      "SpecDis: calculated/experimental ECD/UV and VCD/IR comparisons use shifts, curve generation, weighted sums, similarity factors, and exportable curves."
    ],
    caveats: [
      "Reference alignment is post-processing; it does not change the underlying vertical excitation energies.",
      "A constant eV shift is nonlinear on a wavelength axis.",
      "Residuals and similarity factors are meaningful only with an explicit reference spectrum and matching rule.",
      "The broadened envelope is simulated, not experimental."
    ],
    exports: [
      "orca-spectrum-calibration-ledger.json",
      "orca-spectrum-simulation-protocol.json",
      "orca-spectrum-mapspc-profile.json",
      "orca-spectrum-band-audit.csv",
      "orca-spectrum-workbench.svg",
      "orca-spectrum-workbench.png"
    ]
  };

  return { rows, manifest, suggestedShiftEv };
}

function spectrumAxisValueToEv(value: number, unit: SpectrumAxisUnit) {
  if (unit === "nm") {
    return value > 0 ? EV_NM_PRODUCT / value : null;
  }
  if (unit === "cm-1") {
    return value / EV_TO_CM1;
  }
  return value;
}

function matchSpectrumCalibrationPairs(primary: SpectrumPoint[], comparison: SpectrumPoint[]) {
  if (!primary.length || !comparison.length) {
    return [];
  }
  const used = new Set<string>();
  const primaryRanked = primary
    .slice()
    .sort((a, b) => Math.abs(b.scaledIntensity) - Math.abs(a.scaledIntensity))
    .slice(0, 30);
  const matches: Array<{ primary: SpectrumPoint; comparison: SpectrumPoint; residualEv: number }> = [];
  for (const point of primaryRanked) {
    const sameRoot = point.root !== null
      ? comparison.filter((candidate) => candidate.root === point.root && !used.has(candidate.key))
      : [];
    const pool = sameRoot.length ? sameRoot : comparison.filter((candidate) => !used.has(candidate.key));
    const best = pool
      .slice()
      .sort((left, right) => Math.abs(left.shiftedEnergyEv - point.shiftedEnergyEv) - Math.abs(right.shiftedEnergyEv - point.shiftedEnergyEv))[0] ?? null;
    if (!best) {
      continue;
    }
    used.add(best.key);
    matches.push({
      primary: point,
      comparison: best,
      residualEv: point.shiftedEnergyEv - best.shiftedEnergyEv
    });
  }
  return matches;
}

function spectrumCurveCosineSimilarity(curve: SpectrumCurvePoint[], comparison: SpectrumCurvePoint[]) {
  if (!curve.length || !comparison.length) {
    return null;
  }
  const count = Math.min(curve.length, comparison.length);
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < count; index += 1) {
    const left = curve[index].y;
    const right = comparison[index].y;
    dot += left * right;
    leftNorm += left * left;
    rightNorm += right * right;
  }
  if (!leftNorm || !rightNorm) {
    return null;
  }
  return dot / Math.sqrt(leftNorm * rightNorm);
}

function spectrumBandLabel(_peak: SpectrumPeak, index: number) {
  return `Band ${index + 1}`;
}

function spectrumBandKey(peak: SpectrumPeak, index: number) {
  return `${index}:${peak.x.toFixed(8)}:${peak.y.toFixed(8)}`;
}

function spectrumPeakAssignment(peak: SpectrumPeak) {
  const primary = peak.contributors[0]?.point ?? peak.nearest;
  if (!primary) {
    return "unassigned";
  }
  const assignment = transitionAssignmentText(primary);
  return assignment === "no assignment" ? primary.label : assignment;
}

function spectrumPeakContributors(peak: SpectrumPeak) {
  if (!peak.contributors.length) {
    return peak.nearest?.label ?? "unassigned";
  }
  return peak.contributors
    .map((item) => `${item.label} ${Math.round(item.fraction * 100)}%`)
    .join("; ");
}

function transitionAssignmentText(point: SpectrumPoint) {
  const canonical = formatSpectrumAssignmentTerms(point.canonicalTerms, 10, "");
  const nto = formatSpectrumAssignmentTerms(point.ntoTerms, 10, "");
  const cmo = formatSpectrumAssignmentTerms(point.cmoTerms, 10, "");
  const pieces = [
    canonical ? `Canonical ${canonical}` : "",
    nto ? `NTO ${nto}` : "",
    cmo ? `CMO/NBO ${cmo}` : ""
  ].filter(Boolean);
  if (pieces.length) {
    return pieces.join("; ");
  }
  return "no assignment";
}

function spectrumPointAssignmentReadout(point: SpectrumPoint, cutoffPercent: number) {
  const canonical = formatSpectrumAssignmentTerms(point.canonicalTerms, cutoffPercent, "");
  const nto = formatSpectrumAssignmentTerms(point.ntoTerms, cutoffPercent, "");
  const cmo = formatSpectrumAssignmentTerms(point.cmoTerms, cutoffPercent, "");
  const pieces = [
    canonical ? `canonical ${canonical}` : "",
    nto ? `NTO ${nto}` : "",
    cmo ? `CMO/NBO ${cmo}` : ""
  ].filter(Boolean);
  return pieces.length ? `, ${pieces.join(", ")}` : "";
}

function spectrumPointHasVisibleAssignment(
  point: SpectrumPoint,
  showCanonical: boolean,
  showNto: boolean,
  showCmo: boolean,
  cutoffPercent: number
) {
  return Boolean(
    (showCanonical && spectrumAssignmentTermsAtCutoff(point.canonicalTerms, cutoffPercent).length) ||
    (showNto && spectrumAssignmentTermsAtCutoff(point.ntoTerms, cutoffPercent).length) ||
    (showCmo && spectrumAssignmentTermsAtCutoff(point.cmoTerms, cutoffPercent).length)
  );
}

function spectrumTransitionLabelLines(
  point: SpectrumPoint,
  showCanonical: boolean,
  showNto: boolean,
  showCmo: boolean,
  cutoffPercent: number
) {
  const lines = [point.label];
  if (showCanonical) {
    const canonical = firstSpectrumAssignmentLabel(point.canonicalTerms, cutoffPercent);
    if (canonical) {
      lines.push(`CI ${canonical}`);
    }
  }
  if (showNto) {
    const nto = firstSpectrumAssignmentLabel(point.ntoTerms, cutoffPercent);
    if (nto) {
      lines.push(`NTO ${nto}`);
    }
  }
  if (showCmo) {
    const cmo = firstSpectrumAssignmentLabel(point.cmoTerms, cutoffPercent);
    if (cmo) {
      lines.push(`CMO ${cmo}`);
    }
  }
  return lines.slice(0, 4);
}

function firstSpectrumAssignmentLabel(terms: SpectrumAssignmentTerm[], cutoffPercent: number) {
  const term = spectrumAssignmentTermsAtCutoff(terms, cutoffPercent)[0] ?? null;
  if (!term) {
    return "";
  }
  return term.scoreLabel ? `${term.label} ${term.scoreLabel}` : term.label;
}

function formatSpectrumAssignmentTerms(
  terms: SpectrumAssignmentTerm[],
  cutoffPercent: number,
  emptyText: string
) {
  const visible = spectrumAssignmentTermsAtCutoff(terms, cutoffPercent);
  if (!visible.length) {
    return emptyText;
  }
  return visible
    .map((term) => term.scoreLabel ? `${term.label} ${term.scoreLabel}` : term.label)
    .join("; ");
}

function spectrumAssignmentTermsAtCutoff(terms: SpectrumAssignmentTerm[], cutoffPercent: number) {
  const cutoff = clamp(finiteOr(cutoffPercent, 10), 0, 100);
  return terms.filter((term) => {
    const percent = spectrumTermPercent(term.score);
    return percent === null || percent >= cutoff;
  });
}

function sortSpectrumTransitionRows(
  rows: SpectrumPoint[],
  sort: SpectrumTransitionSort,
  transitionShifts: Record<string, number>,
  cutoffPercent: number
) {
  return rows.slice().sort((left, right) => {
    const leftValue = spectrumTransitionSortValue(left, sort.key, transitionShifts, cutoffPercent);
    const rightValue = spectrumTransitionSortValue(right, sort.key, transitionShifts, cutoffPercent);
    let comparison = 0;
    if (typeof leftValue === "number" && typeof rightValue === "number") {
      comparison = leftValue - rightValue;
    } else {
      comparison = String(leftValue).localeCompare(String(rightValue), undefined, { numeric: true, sensitivity: "base" });
    }
    return sort.direction === "asc" ? comparison : -comparison;
  });
}

function spectrumTransitionSortValue(
  point: SpectrumPoint,
  key: SpectrumTransitionSortKey,
  transitionShifts: Record<string, number>,
  cutoffPercent: number
) {
  if (key === "state") {
    return point.root ?? point.row;
  }
  if (key === "axis") {
    return point.x;
  }
  if (key === "oscillator") {
    return Math.abs(point.intensity);
  }
  if (key === "shift") {
    return transitionShifts[point.key] ?? 0;
  }
  if (key === "canonical") {
    return formatSpectrumAssignmentTerms(point.canonicalTerms, cutoffPercent, "");
  }
  if (key === "nto") {
    return formatSpectrumAssignmentTerms(point.ntoTerms, cutoffPercent, "");
  }
  return formatSpectrumAssignmentTerms(point.cmoTerms, cutoffPercent, "");
}

function pickSpectrumLabels(points: SpectrumPoint[], minSpacing: number, limit: number) {
  const chosen: SpectrumPoint[] = [];
  for (const point of points.slice().sort((a, b) => Math.abs(b.scaledIntensity) - Math.abs(a.scaledIntensity))) {
    if (chosen.length >= limit) {
      break;
    }
    if (chosen.every((existing) => Math.abs(existing.x - point.x) >= minSpacing)) {
      chosen.push(point);
    }
  }
  return chosen.sort((a, b) => a.x - b.x);
}

function curvePath(points: SpectrumCurvePoint[], xScale: (value: number) => number, yScale: (value: number) => number) {
  return spectralCurvePath(points, xScale, yScale);
}
