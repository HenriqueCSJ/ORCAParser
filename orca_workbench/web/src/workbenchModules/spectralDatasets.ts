import type { PropertiesResponse, PropertyTableBlock } from "../api";
import {
  getSpectraColumns,
  getVibrationsObject,
  isSpectraTable
} from "./moduleSelectors";
import type { TableDataset } from "./types";
import { isWorkbenchSnapshot, markWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";
import { collectColumns } from "../modules/workbenchShared";

export const SPECTRAL_DATASET_SCHEMA = "orca-workbench/spectral-dataset.v1" as const;
export const SPECTRAL_DATASET_INVENTORY_SCHEMA = "orca-workbench/spectral-dataset-inventory.v1" as const;

export type SpectralDatasetFamily =
  | "electronic"
  | "vibrational"
  | "emission"
  | "xray"
  | "epr"
  | "nmr"
  | "generic";

export type SpectralDatasetKind =
  | "uv-vis-absorption"
  | "electronic-cd"
  | "vibrational-ir"
  | "vibrational-raman"
  | "emission-bandshape"
  | "xray-absorption"
  | "epr-field-sweep"
  | "nmr-shift"
  | "generic-spectrum";

export type SpectralAxisUnit = "eV" | "nm" | "cm-1" | "mT" | "GHz" | "ppm" | "a.u.";

export type SpectralSignalKind =
  | "oscillator-strength"
  | "rotatory-strength"
  | "ir-intensity"
  | "raman-activity"
  | "relative-raman-stokes"
  | "generic-intensity";

export type SpectralSeriesRole =
  | "sticks"
  | "envelope"
  | "imported-curve"
  | "comparison"
  | "residual"
  | "selection";

export type SpectralLabelMode = "none" | "peaks" | "selected" | "threshold" | "manual";
export type SpectralAnnotationMode = "none" | "state" | "mode" | "axis" | "intensity" | "assignment" | "custom";
export type SpectralMarkerShape = "circle" | "square" | "diamond" | "tick";

export type SpectralSeriesStyle = {
  color: string;
  lineWidth: number;
  dash: "solid" | "dashed" | "dotted";
  opacity: number;
  markerShape: SpectralMarkerShape;
  markerSize: number;
  stickWidth: number;
  stickScale: number;
  envelopeFill: boolean;
  fillOpacity: number;
  labelMode: SpectralLabelMode;
  annotationMode: SpectralAnnotationMode;
  legendVisible: boolean;
};

export type SpectralCurvePointRecord = {
  x: number;
  y: number;
  xUnit: SpectralAxisUnit;
  metadata?: Record<string, unknown>;
};

export type SpectralDatasetSeries = {
  key: string;
  role: SpectralSeriesRole;
  label: string;
  style: SpectralSeriesStyle;
  pointCount: number;
};

export type SpectralSelectionSet = {
  id: string;
  label: string;
  datasetId: string;
  stickIds: string[];
  range: [number, number] | null;
  createdAt: string;
};

export type SpectralDatasetSource = {
  block?: PropertyTableBlock;
  group?: {kind: unknown; table: unknown; soc: unknown};
  propertyKey: string;
  path: string;
  tableId: string | null;
  tableTitle: string;
  parserBacked: boolean;
  adapter: "electronic-table" | "vibrational-spectra" | "vibrational-modes" | "imported-xy";
  filename?: string | null;
};

export type SpectralDatasetAxis = {
  quantity: "energy" | "wavelength" | "wavenumber" | "field" | "frequency" | "shift";
  unit: SpectralAxisUnit;
  label: string;
  transformableUnits: SpectralAxisUnit[];
  direction: "ascending" | "descending";
};

export type SpectralDatasetSignal = {
  kind: SpectralSignalKind;
  unit: string;
  label: string;
  signed: boolean;
};

export type SpectralDatasetStick = {
  id: string;
  label: string;
  sourceRowIndex: number;
  x: number;
  xUnit: SpectralAxisUnit;
  value: number;
  signalKind: SpectralSignalKind;
  metadata: Record<string, unknown>;
};

export type SpectralDatasetControls = {
  lineShapes: Array<"gaussian" | "lorentzian" | "pseudo-voigt">;
  defaultFwhm: number;
  defaultFwhmUnit: SpectralAxisUnit;
  defaultFwhmReason: string;
  supportsShift: boolean;
  supportsScale: boolean;
  supportsNormalization: boolean;
  supportsComparison: boolean;
  supportsStyleEditing: boolean;
  supportsPeakPicking: boolean;
  exportTargets: string[];
};

export type SpectralDatasetDiagnostics = {
  imaginaryModeCount: number;
  imaginaryModeFrequenciesCm1: number[];
  nearZeroModeCount: number;
  lowFrequencyModeCount: number;
  firstVibrationMode: number | null;
};

export type SpectralDataset = {
  schema: typeof SPECTRAL_DATASET_SCHEMA;
  id: string;
  title: string;
  family: SpectralDatasetFamily;
  kind: SpectralDatasetKind;
  source: SpectralDatasetSource;
  primaryAxis: SpectralDatasetAxis;
  primarySignal: SpectralDatasetSignal;
  sticks: SpectralDatasetStick[];
  importedCurve?: SpectralCurvePointRecord[];
  series: SpectralDatasetSeries[];
  defaultStyle: SpectralSeriesStyle;
  controls: SpectralDatasetControls;
  diagnostics?: SpectralDatasetDiagnostics;
  insightHints: string[];
  caveats: string[];
};

export type SpectralDatasetSummary = {
  schema: typeof SPECTRAL_DATASET_INVENTORY_SCHEMA;
  datasetCount: number;
  stickCount: number;
  parserBackedCount: number;
  familyCounts: Record<string, number>;
  kindCounts: Record<string, number>;
  exportTargets: string[];
  parserBoundary: string;
};

const HARTREE_TO_EV = 27.211386245988;
const EV_TO_CM1 = 8065.544005;
const EV_NM_PRODUCT = 1239.841984;

type FwhmGuessConfig = {
  fallback: number;
  min: number;
  max: number;
  spacingMultiplier: number;
  spanDivisor: number;
  precision: number;
};

const FWHM_GUESS_CONFIG: Record<Extract<SpectralAxisUnit, "eV" | "nm" | "cm-1">, FwhmGuessConfig> = {
  eV: { fallback: 0.18, min: 0.08, max: 0.35, spacingMultiplier: 4, spanDivisor: 30, precision: 3 },
  nm: { fallback: 14, min: 4, max: 30, spacingMultiplier: 3, spanDivisor: 60, precision: 1 },
  "cm-1": { fallback: 18, min: 10, max: 35, spacingMultiplier: 1.2, spanDivisor: 140, precision: 1 }
};

export const DEFAULT_SPECTRAL_SERIES_STYLE: SpectralSeriesStyle = {
  color: "#2563eb",
  lineWidth: 2.4,
  dash: "solid",
  opacity: 1,
  markerShape: "circle",
  markerSize: 4,
  stickWidth: 2,
  stickScale: 1,
  envelopeFill: false,
  fillOpacity: 0.16,
  labelMode: "peaks",
  annotationMode: "axis",
  legendVisible: true
};

export function guessSpectralDefaultFwhm(
  sticks: Array<Pick<SpectralDatasetStick, "x">>,
  unit: SpectralAxisUnit
) {
  const config = unit === "eV" || unit === "nm" || unit === "cm-1" ? FWHM_GUESS_CONFIG[unit] : null;
  if (!config) {
    return 1;
  }
  const xValues = sticks
    .map((stick) => stick.x)
    .filter((value) => Number.isFinite(value))
    .sort((left, right) => left - right);
  const uniqueX = xValues.filter((value, index) => index === 0 || Math.abs(value - xValues[index - 1]) > 1e-9);
  if (uniqueX.length < 2) {
    return config.fallback;
  }
  const spacings = uniqueX
    .slice(1)
    .map((value, index) => value - uniqueX[index])
    .filter((value) => value > 1e-9 && Number.isFinite(value));
  const medianSpacing = medianNumber(spacings);
  const span = uniqueX[uniqueX.length - 1] - uniqueX[0];
  const spacingGuess = medianSpacing === null ? 0 : medianSpacing * config.spacingMultiplier;
  const spanGuess = span > 0 ? span / config.spanDivisor : 0;
  const guessed = Math.max(spacingGuess, spanGuess, config.fallback * 0.5);
  return roundTo(clampNumber(guessed, config.min, config.max), config.precision);
}

function defaultFwhmReason(stickCount: number, unit: SpectralAxisUnit) {
  return `Auto-estimated from ${stickCount} structured x position(s) in ${unit}; adjust before publication or experimental alignment.`;
}

// Parser responses and extracted table arrays are immutable snapshots. Share the
// same projection with navigation/counts and every instrument using that revision.
const spectralSnapshotCache = new WeakMap<object, WeakMap<TableDataset[], SpectralDataset[]>>();
const noPropertiesSnapshot = {};
const spectralTableSequence = memoizeSnapshot((...tables: TableDataset[]) => markWorkbenchSnapshot(tables));
const sharedSpectralSources = memoizeSnapshot((vibrations: Record<string, unknown> | null, tables: TableDataset[]) => [
  ...buildElectronicSpectralDatasets(tables), ...buildVibrationalSpectralDatasets(vibrations)
]);

export function buildWorkbenchSpectralDatasets(properties: PropertiesResponse | null, tables: TableDataset[]) {
  if (isWorkbenchSnapshot(properties) && isWorkbenchSnapshot(tables)) {
    return sharedSpectralSources(getVibrationsObject(properties), spectralTableSequence(...tables.filter(isElectronicSpectraTable)));
  }
  const key = properties ?? noPropertiesSnapshot;
  let tablesCache = spectralSnapshotCache.get(key);
  if (!tablesCache) {
    tablesCache = new WeakMap();
    spectralSnapshotCache.set(key, tablesCache);
  }
  const cached = tablesCache.get(tables);
  if (cached) return cached;
  const datasets = [
    ...buildElectronicSpectralDatasets(tables),
    ...buildVibrationalSpectralDatasets(getVibrationsObject(properties))
  ];
  tablesCache.set(tables, datasets);
  return datasets;
}

export function countWorkbenchSpectralDatasets(properties: PropertiesResponse | null, tables: TableDataset[]) {
  return buildWorkbenchSpectralDatasets(properties, tables).length;
}

export function summarizeSpectralDatasets(datasets: SpectralDataset[]): SpectralDatasetSummary {
  const familyCounts: Record<string, number> = {};
  const kindCounts: Record<string, number> = {};
  const exportTargets = new Set<string>();
  datasets.forEach((dataset) => {
    familyCounts[dataset.family] = (familyCounts[dataset.family] ?? 0) + 1;
    kindCounts[dataset.kind] = (kindCounts[dataset.kind] ?? 0) + 1;
    dataset.controls.exportTargets.forEach((target) => exportTargets.add(target));
  });
  return {
    schema: SPECTRAL_DATASET_INVENTORY_SCHEMA,
    datasetCount: datasets.length,
    stickCount: datasets.reduce((sum, dataset) => sum + dataset.sticks.length, 0),
    parserBackedCount: datasets.filter((dataset) => dataset.source.parserBacked).length,
    familyCounts,
    kindCounts,
    exportTargets: Array.from(exportTargets).sort(),
    parserBoundary: "Shared parser-backed spectral datasets are adapted from structured ORCA Parser payloads; React may transform units, style, select, compare, and export, but it must not scrape ORCA text."
  };
}

export function buildElectronicSpectralDatasets(tables: TableDataset[]): SpectralDataset[] {
  return tables
    .filter(isElectronicSpectraTable)
    .flatMap(electronicTableViews)
    .map((view, datasetIndex): SpectralDataset | null => {
      const table = view.table;
      const columns = getSpectraColumns({...table, columns: view.columns});
      if (!columns) {
        return null;
      }
      const context = tableContext(table);
      const signal = electronicSignalForTable(table, columns.y);
      const sticks = view.rows
        .map((row, rowIndex): SpectralDatasetStick | null => {
          const sourceRowIndex = view.sourceRows?.[rowIndex] ?? rowIndex;
          const energyEv = electronicEnergyEv(row, columns);
          const value = toNumber(row[columns.y]);
          if (energyEv === null || value === null) {
            return null;
          }
          return {
            id: `${table.id}:stick:${sourceRowIndex}`,
            label: electronicStickLabel(row, sourceRowIndex),
            sourceRowIndex,
            x: energyEv,
            xUnit: "eV" as SpectralAxisUnit,
            value,
            signalKind: signal.kind,
            metadata: {
              row: sourceRowIndex + 1,
              wavelengthNm: (table.block ? firstNumber(row.wavelength_nm, row.wavelength) : null)
                ?? (energyEv > 0 ? EV_NM_PRODUCT / energyEv : null),
              wavenumberCm1: (table.block ? firstNumber(row["energy_cm-1"], row.energy_cm1) : null)
                ?? energyEv * EV_TO_CM1,
              xColumn: columns.x,
              signalColumn: columns.y,
              energyColumn: columns.energy ?? null,
              tableContext: context,
              ...(table.block ? {
                sourceRow: row,
                blockKey: table.block.key,
                blockTitle: table.block.title,
                printedWavelengthNm: firstNumber(row.wavelength_nm, row.wavelength),
                printedWavenumberCm1: firstNumber(row["energy_cm-1"], row.energy_cm1),
                spectrumKind: row.spectrum_kind ?? null,
                socCorrected: row.soc_corrected ?? null
              } : {})
            }
          };
        })
        .filter((stick): stick is SpectralDatasetStick => stick !== null);
      if (!sticks.length) {
        return null;
      }
      const defaultFwhm = guessSpectralDefaultFwhm(sticks, "eV");
      return {
        schema: SPECTRAL_DATASET_SCHEMA,
        id: safeDatasetId(table.block ? `electronic-${table.id}${view.suffix}` : `electronic-${datasetIndex}-${table.id}`),
        title: view.title,
        family: "electronic",
        kind: signal.kind === "rotatory-strength" ? "electronic-cd" : "uv-vis-absorption",
        source: {
          propertyKey: table.propertyKey,
          path: table.path,
          tableId: table.id,
          tableTitle: table.title,
          parserBacked: true,
          adapter: "electronic-table",
          ...(table.block ? {block: table.block} : {}),
          ...(view.group ? {group: view.group} : {})
        },
        primaryAxis: {
          quantity: "energy",
          unit: "eV",
          label: "transition energy / eV",
          transformableUnits: ["eV", "nm", "cm-1"],
          direction: "ascending"
        },
        primarySignal: signal,
        sticks,
        series: [
          {
            key: "electronic-sticks",
            role: "sticks",
            label: signal.kind === "rotatory-strength" ? "CD/ECD sticks" : "Electronic transition sticks",
            style: { ...DEFAULT_SPECTRAL_SERIES_STYLE },
            pointCount: sticks.length
          },
          {
            key: "electronic-envelope",
            role: "envelope",
            label: "Broadened electronic envelope",
            style: { ...DEFAULT_SPECTRAL_SERIES_STYLE, lineWidth: 2.8 },
            pointCount: 0
          }
        ],
        defaultStyle: { ...DEFAULT_SPECTRAL_SERIES_STYLE },
        controls: {
          lineShapes: ["gaussian", "lorentzian", "pseudo-voigt"],
          defaultFwhm,
          defaultFwhmUnit: "eV",
          defaultFwhmReason: defaultFwhmReason(sticks.length, "eV"),
          supportsShift: true,
          supportsScale: false,
          supportsNormalization: true,
          supportsComparison: true,
          supportsStyleEditing: true,
          supportsPeakPicking: true,
          exportTargets: ["svg", "png", "print-png", "plot-csv", "sticks-csv", "bands-csv", "style-json", "figure-json"]
        },
        insightHints: [
          "bright and dark transitions",
          "band contributors",
          "dipole or rotatory evidence",
          "reference alignment residuals",
          "assignment coverage"
        ],
        caveats: [
          "Vertical sticks plus broadening are a simulated spectrum, not experimental proof.",
          "Energy shifts are post-processing alignment choices and must be exported with the figure."
        ]
      };
    })
    .filter((dataset): dataset is SpectralDataset => dataset !== null);
}

function electronicTableViews(table: TableDataset) {
  type View = {table: TableDataset; title: string; rows: Record<string, unknown>[]; columns: string[];
    sourceRows?: number[]; suffix: string; group?: SpectralDatasetSource["group"]};
  const whole: View = {table, title: table.title, rows: table.rows, columns: table.columns, sourceRows: table.sourceRows, suffix: ""};
  if (!table.block) return [whole];
  const groups = new Map<string, View>();
  table.rows.forEach((row, index) => {
    const group = {kind: row.spectrum_kind ?? null, table: row.source_table ?? null, soc: row.soc_corrected ?? null};
    const key = JSON.stringify(group);
    const sourceRow = table.sourceRows?.[index] ?? index;
    if (!groups.has(key)) groups.set(key, {table, group, title: table.title,
      rows: [], columns: [], sourceRows: [], suffix: `-source-${sourceRow}`});
    const view = groups.get(key)!;
    view.rows.push(row);
    view.sourceRows!.push(sourceRow);
  });
  if (groups.size <= 1) return [whole];
  return [...groups.values()].map(view => ({...view, columns: collectColumns(view.rows),
    title: `${table.title} / ${String(view.group!.kind ?? view.group!.table ?? "Unreported source")}${view.group!.soc === true ? " (SOC)" : ""}`}));
}

export function isElectronicSpectraTable(table: TableDataset) {
  const context = tableContext(table);
  if (/vibrat|raman|ir[_\s-]*spectrum|normal[_\s-]*mode|thermochem|frequenc/.test(context)) {
    return false;
  }
  return isSpectraTable(table);
}

export function buildVibrationalSpectralDatasets(vibrations: Record<string, unknown> | null): SpectralDataset[] {
  if (!vibrations) {
    return [];
  }
  const modes = getArray(vibrations.modes).filter(isPlainObject);
  const spectra = isPlainObject(vibrations.spectra) ? vibrations.spectra : null;
  const diagnostics = buildVibrationalDiagnostics(vibrations, modes);
  const datasets: Array<SpectralDataset | null> = [
    buildVibrationalSpectraPayloadDataset(spectra, "ir", diagnostics) ?? buildVibrationalDataset(modes, "ir", diagnostics),
    buildVibrationalSpectraPayloadDataset(spectra, "raman", diagnostics) ?? buildVibrationalDataset(modes, "raman", diagnostics)
  ];
  return datasets.filter((dataset): dataset is SpectralDataset => dataset !== null);
}

function buildVibrationalSpectraPayloadDataset(
  spectra: Record<string, unknown> | null,
  kind: "ir" | "raman",
  diagnostics: SpectralDatasetDiagnostics
): SpectralDataset | null {
  if (!spectra) {
    return null;
  }
  const spectraKey = kind === "raman" ? "raman_activity" : "ir";
  const section = isPlainObject(spectra[spectraKey])
    ? spectra[spectraKey] as Record<string, unknown>
    : kind === "raman" && isPlainObject(spectra.raman)
      ? spectra.raman as Record<string, unknown>
      : null;
  if (!section) {
    return null;
  }
  const peaks = getArray(section.peaks).filter(isPlainObject);
  const defaultYField = typeof section.default_y_field === "string"
    ? section.default_y_field
    : kind === "raman" ? "raman_activity_A4_amu" : "epsilon_L_mol_cm";
  const xField = typeof section.x_field === "string" ? section.x_field : "frequency_cm_1";
  const xUnit = normalizeSpectralAxisUnit(section.x_unit) ?? "cm-1";
  const signalKind: SpectralSignalKind = kind === "raman" ? "raman-activity" : "ir-intensity";
  const sticks = peaks
    .map((peak, rowIndex): SpectralDatasetStick | null => {
      const frequency = firstNumber(peak[xField], peak.frequency_cm_1, peak["frequency_cm-1"], peak.frequency);
      const value = kind === "raman"
        ? firstNumber(peak[defaultYField], peak.raman_activity_A4_amu, peak.raman_activity, peak.raman_intensity)
        : firstNumber(peak[defaultYField], peak.epsilon_L_mol_cm, peak.ir_intensity_km_mol, peak.ir_intensity);
      if (frequency === null || value === null) {
        return null;
      }
      const modeNumber = firstNumber(peak.mode, peak.index) ?? rowIndex + 1;
      return {
        id: `vibrational-${kind}:spectra:${rowIndex}`,
        label: typeof peak.mode_label === "string" && peak.mode_label ? `Mode ${peak.mode_label}` : `Mode ${modeNumber}`,
        sourceRowIndex: rowIndex,
        x: frequency,
        xUnit,
        value,
        signalKind,
        metadata: {
          ...peak,
          parserSpectraKey: spectraKey,
          xField,
          defaultYField,
          defaultYUnit: typeof section.default_y_unit === "string" ? section.default_y_unit : null,
          alternateYFields: isPlainObject(section.alternate_y_fields) ? section.alternate_y_fields : null,
          plotNote: typeof section.plot_note === "string" ? section.plot_note : null
        }
      };
    })
    .filter((stick): stick is SpectralDatasetStick => stick !== null);
  if (!sticks.length) {
    return null;
  }
  return createVibrationalSpectralDataset({
    kind,
    sticks,
    adapter: "vibrational-spectra",
    path: `vibrations.spectra.${spectraKey}.peaks`,
    tableTitle: typeof section.source === "string" ? section.source : kind === "raman" ? "RAMAN SPECTRUM" : "IR SPECTRUM",
    title: kind === "raman" ? "Raman parser spectrum" : "IR parser spectrum",
    signalUnit: typeof section.default_y_unit === "string" ? section.default_y_unit : kind === "raman" ? "A4 amu-1" : "L mol-1 cm-1",
    signalLabel: kind === "raman" ? "Raman activity" : defaultYField === "epsilon_L_mol_cm" ? "IR molar absorptivity" : "IR intensity",
    diagnostics,
    extraCaveats: [
      typeof section.plot_note === "string" ? section.plot_note : "",
      kind === "raman" && typeof section.relative_intensity_formula === "string"
        ? "Parser provides Raman activity; relative Stokes intensity requires laser and temperature assumptions."
        : ""
    ].filter((value): value is string => Boolean(value))
  });
}

function buildVibrationalDataset(
  modes: Record<string, unknown>[],
  kind: "ir" | "raman",
  diagnostics: SpectralDatasetDiagnostics
): SpectralDataset | null {
  const signalKind: SpectralSignalKind = kind === "raman" ? "raman-activity" : "ir-intensity";
  const sticks = modes
    .map((mode, rowIndex): SpectralDatasetStick | null => {
      const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
      const value = kind === "raman"
        ? firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu)
        : firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol, mode.ir_intensity, mode.intensity);
      if (frequency === null || value === null) {
        return null;
      }
      const modeNumber = firstNumber(mode.mode, mode.index) ?? rowIndex + 1;
      return {
        id: `vibrational-${kind}:stick:${rowIndex}`,
        label: `Mode ${modeNumber}`,
        sourceRowIndex: rowIndex,
        x: frequency,
        xUnit: "cm-1" as SpectralAxisUnit,
        value,
        signalKind,
        metadata: {
          mode: modeNumber,
          classification: typeof mode.classification === "string" ? mode.classification : null,
          reducedMassAmu: firstNumber(mode.reduced_mass_amu, mode.reduced_mass),
          forceConstant: firstNumber(mode.force_constant, mode.force_constant_mdyne_angstrom),
          displacementCount: firstNumber(mode.displacement_count, mode.displacementCount)
        }
      };
    })
    .filter((stick): stick is SpectralDatasetStick => stick !== null);
  if (!sticks.length) {
    return null;
  }
  return createVibrationalSpectralDataset({
    kind,
    sticks,
    adapter: "vibrational-modes",
    path: "vibrations.modes",
    tableTitle: "Vibrational modes",
    title: kind === "raman" ? "Raman mode spectrum" : "IR mode spectrum",
    signalUnit: kind === "raman" ? "A4 amu-1" : "km mol-1",
    signalLabel: kind === "raman" ? "Raman activity" : "IR intensity",
    diagnostics,
    extraCaveats: []
  });
}

function createVibrationalSpectralDataset({
  kind,
  sticks,
  adapter,
  path,
  tableTitle,
  title,
  signalUnit,
  signalLabel,
  diagnostics,
  extraCaveats
}: {
  kind: "ir" | "raman";
  sticks: SpectralDatasetStick[];
  adapter: "vibrational-spectra" | "vibrational-modes";
  path: string;
  tableTitle: string;
  title: string;
  signalUnit: string;
  signalLabel: string;
  diagnostics: SpectralDatasetDiagnostics;
  extraCaveats: string[];
}): SpectralDataset {
  const signalKind: SpectralSignalKind = kind === "raman" ? "raman-activity" : "ir-intensity";
  const defaultFwhm = guessSpectralDefaultFwhm(sticks, "cm-1");
  return {
    schema: SPECTRAL_DATASET_SCHEMA,
    id: `vibrational-${kind}`,
    title,
    family: "vibrational",
    kind: kind === "raman" ? "vibrational-raman" : "vibrational-ir",
    source: {
      propertyKey: "vibrations",
      path,
      tableId: null,
      tableTitle,
      parserBacked: true,
      adapter
    },
    primaryAxis: {
      quantity: "wavenumber",
      unit: "cm-1",
      label: "frequency / cm-1",
      transformableUnits: ["cm-1"],
      direction: "ascending"
    },
    primarySignal: {
      kind: signalKind,
      unit: signalUnit,
      label: signalLabel,
      signed: false
    },
    sticks,
    series: [
      {
        key: `vibrational-${kind}-sticks`,
        role: "sticks",
        label: kind === "raman" ? "Raman mode sticks" : "IR mode sticks",
        style: { ...DEFAULT_SPECTRAL_SERIES_STYLE, color: kind === "raman" ? "#7c3aed" : "#0f766e" },
        pointCount: sticks.length
      },
      {
        key: `vibrational-${kind}-envelope`,
        role: "envelope",
        label: "Broadened harmonic envelope",
        style: { ...DEFAULT_SPECTRAL_SERIES_STYLE, color: kind === "raman" ? "#7c3aed" : "#0f766e", lineWidth: 2.8 },
        pointCount: 0
      }
    ],
    defaultStyle: {
      ...DEFAULT_SPECTRAL_SERIES_STYLE,
      color: kind === "raman" ? "#7c3aed" : "#0f766e"
    },
    controls: {
      lineShapes: ["gaussian", "lorentzian", "pseudo-voigt"],
      defaultFwhm,
      defaultFwhmUnit: "cm-1",
      defaultFwhmReason: defaultFwhmReason(sticks.length, "cm-1"),
      supportsShift: true,
      supportsScale: true,
      supportsNormalization: true,
      supportsComparison: true,
      supportsStyleEditing: true,
      supportsPeakPicking: true,
      exportTargets: ["svg", "png", "print-png", "plot-csv", "sticks-csv", "peaks-csv", "style-json", "figure-json"]
    },
    diagnostics,
    insightHints: kind === "raman"
      ? ["Raman activity", "relative Stokes estimate", "laser wavelength assumptions", "mode-region assignment"]
      : ["IR active modes", "low-frequency flags", "scale-factor sensitivity", "mode-region assignment"],
    caveats: [
      "Harmonic sticks plus broadening are simulated spectra, not experimental proof.",
      "Frequency scale, shift, and Raman laser assumptions must travel with exports.",
      ...extraCaveats
    ]
  };
}

function buildVibrationalDiagnostics(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[]
): SpectralDatasetDiagnostics {
  const parserImaginaryModes = getArray(vibrations.imaginary_modes).filter(isPlainObject);
  const imaginaryModes = parserImaginaryModes.length
    ? parserImaginaryModes
    : modes.filter((mode) => {
        const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
        return frequency !== null && frequency < 0;
      });
  const nearZeroModes = getArray(vibrations.near_zero_modes).filter(isPlainObject);
  const lowFrequencyModeCount = modes.filter((mode) => {
    const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
    return frequency !== null && frequency > 0 && frequency < 100;
  }).length;
  return {
    imaginaryModeCount: imaginaryModes.length,
    imaginaryModeFrequenciesCm1: imaginaryModes
      .map((mode) => firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency))
      .filter((frequency): frequency is number => frequency !== null)
      .slice(0, 8),
    nearZeroModeCount: nearZeroModes.length,
    lowFrequencyModeCount,
    firstVibrationMode: firstNumber(vibrations.first_vibration_mode)
  };
}

export type ImportedSpectralDatasetInput = {
  id?: string;
  title: string;
  filename?: string | null;
  text: string;
  axisUnit: SpectralAxisUnit;
  signalKind: SpectralSignalKind;
  delimiter?: "auto" | "comma" | "semicolon" | "tab" | "space";
};

export type ImportedSpectralDatasetResult = {
  dataset: SpectralDataset | null;
  errors: string[];
};

export function buildImportedSpectralDataset(input: ImportedSpectralDatasetInput): ImportedSpectralDatasetResult {
  const rows = parseImportedRows(input.text, input.delimiter ?? "auto");
  if (rows.errors.length) {
    return { dataset: null, errors: rows.errors };
  }
  const curve = rows.points.map((point, index) => ({
    x: point.x,
    y: point.y,
    xUnit: input.axisUnit,
    metadata: { importedRow: index + 1 }
  }));
  const sticks = curve.map((point, index) => ({
    id: `${input.id ?? "imported"}:point:${index}`,
    label: `Imported ${index + 1}`,
    sourceRowIndex: index,
    x: point.x,
    xUnit: input.axisUnit,
    value: point.y,
    signalKind: input.signalKind,
    metadata: point.metadata ?? {}
  }));
  const title = input.title.trim() || input.filename || "Imported spectrum";
  const id = safeDatasetId(input.id ?? `imported-${title}-${Date.now()}`);
  return {
    dataset: {
      schema: SPECTRAL_DATASET_SCHEMA,
      id,
      title,
      family: "generic",
      kind: "generic-spectrum",
      source: {
        propertyKey: "imported",
        path: "imported.xy",
        tableId: null,
        tableTitle: title,
        parserBacked: false,
        adapter: "imported-xy",
        filename: input.filename ?? null
      },
      primaryAxis: {
        quantity: axisQuantityForUnit(input.axisUnit),
        unit: input.axisUnit,
        label: `imported axis / ${input.axisUnit}`,
        transformableUnits: ["eV", "nm", "cm-1"].includes(input.axisUnit) ? ["eV", "nm", "cm-1"] : [input.axisUnit],
        direction: input.axisUnit === "nm" ? "descending" : "ascending"
      },
      primarySignal: {
        kind: input.signalKind,
        unit: "imported units",
        label: signalLabel(input.signalKind),
        signed: input.signalKind === "rotatory-strength"
      },
      sticks,
      importedCurve: curve,
      series: [
        {
          key: "imported-curve",
          role: "imported-curve",
          label: "Imported continuous curve",
          style: { ...DEFAULT_SPECTRAL_SERIES_STYLE, color: "#be123c", markerShape: "diamond", envelopeFill: false },
          pointCount: curve.length
        }
      ],
      defaultStyle: { ...DEFAULT_SPECTRAL_SERIES_STYLE, color: "#be123c", markerShape: "diamond" },
      controls: {
        lineShapes: ["gaussian", "lorentzian", "pseudo-voigt"],
        defaultFwhm: guessSpectralDefaultFwhm(sticks, input.axisUnit),
        defaultFwhmUnit: input.axisUnit,
        defaultFwhmReason: defaultFwhmReason(sticks.length, input.axisUnit),
        supportsShift: true,
        supportsScale: true,
        supportsNormalization: true,
        supportsComparison: true,
        supportsStyleEditing: true,
        supportsPeakPicking: true,
        exportTargets: ["svg", "png", "print-png", "plot-csv", "sticks-csv", "peaks-csv", "style-json", "figure-json", "imported-csv"]
      },
      insightHints: ["imported reference curve", "declared axis unit", "comparison residuals", "peak matching"],
      caveats: ["Imported spectra require declared units; the Workbench does not infer experimental metadata from free text."]
    },
    errors: []
  };
}

function electronicSignalForTable(table: TableDataset, signalColumn: string): SpectralDatasetSignal {
  const column = normalizeText(signalColumn);
  const signalContext = normalizeText(`${tableContext(table)} ${signalColumn}`);
  // A bundle title may mention both UV and CD. The actual selected signal
  // column is authoritative; absorption must not inherit CD from that title.
  if (column.includes("rotatory") || (!/oscillator|fosc/.test(column) && /\bcd\b/.test(signalContext))) {
    return {
      kind: "rotatory-strength",
      unit: /1e40[_\s-]*cgs/.test(column) ? "10^-40 cgs" : "cgs",
      label: "rotatory strength",
      signed: true
    };
  }
  return {
    kind: "oscillator-strength",
    unit: "dimensionless",
    label: "oscillator strength",
    signed: false
  };
}

function parseImportedRows(text: string, delimiter: NonNullable<ImportedSpectralDatasetInput["delimiter"]>) {
  const errors: string[] = [];
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("#") && !line.startsWith("//"));
  if (lines.length < 2) {
    return { points: [] as Array<{ x: number; y: number }>, errors: ["Paste at least two XY rows."] };
  }
  const points: Array<{ x: number; y: number }> = [];
  for (const line of lines) {
    const columns = splitImportedLine(line, delimiter);
    const numeric = columns.map((column) => Number(column.replace(",", "."))).filter(Number.isFinite);
    if (numeric.length >= 2) {
      points.push({ x: numeric[0], y: numeric[1] });
    }
  }
  if (points.length < 2) {
    errors.push("No numeric XY columns were found. Use two numeric columns: x,y.");
  }
  const ordered = points.slice().sort((left, right) => left.x - right.x);
  return { points: ordered, errors };
}

function splitImportedLine(line: string, delimiter: NonNullable<ImportedSpectralDatasetInput["delimiter"]>) {
  if (delimiter === "comma") {
    return line.split(",").map((item) => item.trim());
  }
  if (delimiter === "semicolon") {
    return line.split(";").map((item) => item.trim());
  }
  if (delimiter === "tab") {
    return line.split(/\t+/).map((item) => item.trim());
  }
  if (delimiter === "space") {
    return line.split(/\s+/).map((item) => item.trim());
  }
  if (line.includes(";")) {
    return line.split(";").map((item) => item.trim());
  }
  if (line.includes(",")) {
    return line.split(",").map((item) => item.trim());
  }
  return line.split(/\s+/).map((item) => item.trim());
}

function axisQuantityForUnit(unit: SpectralAxisUnit): SpectralDatasetAxis["quantity"] {
  if (unit === "nm") {
    return "wavelength";
  }
  if (unit === "cm-1") {
    return "wavenumber";
  }
  if (unit === "mT") {
    return "field";
  }
  if (unit === "GHz") {
    return "frequency";
  }
  if (unit === "ppm") {
    return "shift";
  }
  return "energy";
}

function signalLabel(kind: SpectralSignalKind) {
  if (kind === "oscillator-strength") {
    return "oscillator strength";
  }
  if (kind === "rotatory-strength") {
    return "rotatory strength";
  }
  if (kind === "ir-intensity") {
    return "IR intensity";
  }
  if (kind === "raman-activity") {
    return "Raman activity";
  }
  if (kind === "relative-raman-stokes") {
    return "relative Raman Stokes intensity";
  }
  return "intensity";
}

function electronicEnergyEv(
  row: Record<string, unknown>,
  columns: NonNullable<ReturnType<typeof getSpectraColumns>>
) {
  const explicitEv = firstNumber(row.energy_ev, row.energy_eV, row.excitation_energy_ev, row.de_ev, row.de_eV);
  if (explicitEv !== null) {
    return explicitEv;
  }
  if (columns.energy) {
    const energyValue = toNumber(row[columns.energy]);
    if (energyValue !== null) {
      const column = normalizeText(columns.energy);
      if (column.includes("cm") || column.includes("wavenumber")) {
        return energyValue / EV_TO_CM1;
      }
      if (column.includes("hartree") || column.includes("eh")) {
        return energyValue * HARTREE_TO_EV;
      }
      if (column.includes("nm") || column.includes("wavelength") || column.includes("lambda")) {
        return energyValue > 0 ? EV_NM_PRODUCT / energyValue : null;
      }
      return energyValue;
    }
  }
  if (columns.wavelength) {
    const wavelengthNm = toNumber(row[columns.wavelength]);
    return wavelengthNm !== null && wavelengthNm > 0 ? EV_NM_PRODUCT / wavelengthNm : null;
  }
  const xValue = toNumber(row[columns.x]);
  if (xValue === null) {
    return null;
  }
  const xColumn = normalizeText(columns.x);
  if (xColumn.includes("cm") || xColumn.includes("wavenumber")) {
    return xValue / EV_TO_CM1;
  }
  if (xColumn.includes("nm") || xColumn.includes("wavelength") || xColumn.includes("lambda")) {
    return xValue > 0 ? EV_NM_PRODUCT / xValue : null;
  }
  if (xColumn.includes("hartree") || xColumn.includes("eh")) {
    return xValue * HARTREE_TO_EV;
  }
  return xValue;
}

function electronicStickLabel(row: Record<string, unknown>, rowIndex: number) {
  const nativeLabel = (...values: unknown[]) => values.find(value =>
    (typeof value === "string" && value.trim()) || (typeof value === "number" && Number.isFinite(value)));
  const from = nativeLabel(row.from_label, row.from_state_label, row.from);
  const to = nativeLabel(row.to_label, row.to_state_label, row.to);
  if (from !== undefined && to !== undefined) return `${from} → ${to}`;
  const state = firstNumber(row.state, row.state_index, row.root, row.root_index, row.transition);
  return state !== null ? `State ${state}` : `Transition ${rowIndex + 1}`;
}

function getArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function firstNumber(...values: unknown[]) {
  for (const value of values) {
    const numeric = toNumber(value);
    if (numeric !== null) {
      return numeric;
    }
  }
  return null;
}

function normalizeSpectralAxisUnit(value: unknown): SpectralAxisUnit | null {
  if (typeof value !== "string") {
    return null;
  }
  const normalized = value.toLowerCase().replace(/\s+/g, "");
  if (normalized === "ev") {
    return "eV";
  }
  if (normalized === "nm") {
    return "nm";
  }
  if (normalized === "cm-1" || normalized === "cm^-1" || normalized === "wavenumber") {
    return "cm-1";
  }
  if (normalized === "mt") {
    return "mT";
  }
  if (normalized === "ghz") {
    return "GHz";
  }
  if (normalized === "ppm") {
    return "ppm";
  }
  if (normalized === "a.u." || normalized === "au") {
    return "a.u.";
  }
  return null;
}

function medianNumber(values: number[]) {
  const sorted = values.filter(Number.isFinite).sort((left, right) => left - right);
  if (!sorted.length) {
    return null;
  }
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function clampNumber(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function roundTo(value: number, precision: number) {
  const scale = 10 ** precision;
  return Math.round(value * scale) / scale;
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

function tableContext(table: TableDataset) {
  return `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
}

function normalizeText(text: string) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, " ");
}

function safeDatasetId(value: string) {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9._:-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "");
}
