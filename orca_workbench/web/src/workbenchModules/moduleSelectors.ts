import type { PropertiesResponse, WorkbenchJob } from "../api";
import {
  collectColumns,
  formatPropertyTitle,
  getArray,
  isPlainObject
} from "../modules/workbenchShared";
import {
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type { DomainItem, WorkspaceView } from "../workbenchDomain";
import type { TableDataset, WorkbenchModulePlugin } from "./types";
import { evaluateWorkbenchModule } from "./moduleCapabilities";
import { isWorkbenchSnapshot, markWorkbenchSnapshot, memoizeSnapshot } from "./snapshotMemo";
import { appendNamedBlockTables, isNamedTableBlock, tableBlockTitle } from "./tableBlocks";
import type { NamedBlockRoot } from "./tableBlocks";
import { resolvePropertyTable } from "./propertyFields";

// Shared selector helpers keep parser-shape knowledge out of the Workbench host
// and out of individual plugin registration records.
export function getScfObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "scf");
}

export function getDipoleObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "dipole");
}

export function getSolvationObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "solvation");
}

export function getCasscfObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "casscf");
}

export function getTddftObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "tddft");
}

export function getNboNpaRows(nbo: Record<string, unknown>) {
  const overall = getArray(nbo.overall_npa_summary).filter(isPlainObject);
  return overall.length ? overall : getArray(nbo.npa_summary).filter(isPlainObject);
}

export function getNboObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "nbo");
}

export function getDensityObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "density_analysis");
}

export function getVibrationsObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "vibrations");
}

export function getEprObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "epr");
}

export function getGoatObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "goat");
}

export function getGeomOptObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "geom_opt");
}

export function getSurfaceScanObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "surface_scan");
}

export function getCoupledObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "coupled_cluster");
}

export function getEomSteomObject(properties: PropertiesResponse | null) {
  return getPropertyObject(properties, "eom_steom");
}

export function buildDomainItems(
  plugins: WorkbenchModulePlugin[],
  job: WorkbenchJob | null,
  properties: PropertiesResponse | null,
  visibleKeys: string[],
  tables: TableDataset[]
): DomainItem[] {
  const context = { job, properties, visibleKeys, tables };
  return plugins
    .map((plugin) => {
      const { count, available } = evaluateWorkbenchModule(plugin, context);
      return {
        id: plugin.id,
        label: plugin.label,
        hint: plugin.id === "overview" ? job?.summary?.method || plugin.hint : plugin.hint,
        count,
        available,
        tone: plugin.tone
      };
    })
    .filter((domain) => domain.available);
}

export function countVisibleKeyMatches(visibleKeys: string[], patterns: string[]) {
  const loweredPatterns = patterns.map((pattern) => pattern.toLowerCase());
  return visibleKeys
    .map((key) => key.toLowerCase())
    .filter((key) => loweredPatterns.some((pattern) => key === pattern || key.startsWith(`${pattern}_`) || key.endsWith(`_${pattern}`) || key.split(/[./]/).includes(pattern)))
    .length;
}

export function countSetupWorkbenchPanels(properties: PropertiesResponse | null, visibleKeys: string[], job: WorkbenchJob | null) {
  const setupKeys = ["metadata", "context", "basis_set", "job_snapshot", "source_file"];
  const parsedCount = setupKeys.filter((key) => properties?.properties[key] !== undefined).length;
  return parsedCount + countVisibleKeyMatches(visibleKeys, setupKeys) + Number(Boolean(job));
}

export function countProvenanceAuditPanels(
  job: WorkbenchJob | null,
  properties: PropertiesResponse | null,
  visibleKeys: string[],
  tables: TableDataset[]
) {
  if (!job) {
    return 0;
  }
  return (
    1 +
    (job.warnings?.length ?? 0) +
    Number(Boolean(getMetadataObject(properties))) +
    Number(Boolean(getJobSnapshotObject(properties))) +
    Number(Boolean(properties?.properties.final_snapshot)) +
    Number(Boolean(getDensityObject(properties))) +
    Number(Boolean(tables.length)) +
    countVisibleKeyMatches(visibleKeys, ["metadata", "job_snapshot", "final_snapshot", "density_analysis", "basis_set"])
  );
}

export function countExportPackagePanels(
  job: WorkbenchJob | null,
  properties: PropertiesResponse | null,
  tables: TableDataset[],
  visibleKeys: string[]
) {
  if (!job) {
    return 0;
  }
  return (
    1 +
    (job.output_paths?.length ?? 0) +
    Number(Boolean(properties)) +
    Number(Boolean(tables.length)) +
    Number(Boolean(visibleKeys.length)) +
    Number(Boolean(job.warnings?.length)) +
    tables.length
  );
}

export function keyMatchesView(key: string, view: WorkspaceView) {
  const lower = key.toLowerCase();
  const patterns: Record<WorkspaceView, string[]> = {
    overview: [],
    setup: ["metadata", "context", "basis_set", "job_snapshot", "source_file", "input", "method", "basis"],
    scf: ["scf"],
    spectra: ["spectra", "spectrum", "absorption", "cd"],
    orbitals: ["orbital", "mo", "frontier"],
    nbo: ["nbo", "npa", "natural", "wiberg", "nbi", "nlmo", "nho", "cmo"],
    geometry: ["geometry", "final_snapshot", "coordinates"],
    bonding: ["mayer", "bond_order", "bond orders", "wiberg", "nbi", "natural_binding", "lmo_bond", "nlmo_bond"],
    charges: ["mulliken", "loewdin", "hirshfeld", "mbis", "chelpg", "npa", "charge", "spin_population", "spin density"],
    electrostatics: ["dipole", "solvation", "cpcm", "smd", "alpb", "cosmors"],
    solvation: ["solvation", "cpcm", "smd", "alpb", "cosmors", "solvent"],
    optimization: ["geom_opt", "optimization", "trajectory", "job_series"],
    conformers: ["goat"],
    scan: ["surface_scan"],
    populations: ["population", "mulliken", "loewdin", "mayer", "hirshfeld", "mbis", "chelpg", "nbo", "npa", "charge", "spin", "bond"],
    density: ["density_analysis"],
    vibrations: ["vibrations", "frequency", "frequencies", "ir_spectrum", "normal_mode"],
    excited: ["tddft", "cis", "excited", "eom", "steom", "rocis", "states"],
    transition_orbitals: ["tddft", "eom_steom", "nto", "natural_transition", "transition_orbital"],
    multireference: ["casscf", "nevpt2", "qd", "soc"],
    coupled: ["coupled_cluster", "eom_steom"],
    epr: ["epr"],
    tables: [],
    provenance: [],
    raw: [],
    exports: []
  };
  return (patterns[view] ?? []).some((pattern) => lower.includes(pattern));
}

export function selectedPropertyObject(properties: PropertiesResponse, visibleKeys: string[]) {
  return Object.fromEntries(
    visibleKeys
      .filter((key) => key in properties.properties)
      .map((key) => [key, properties.properties[key]])
  );
}

function snapshotTables(properties: PropertiesResponse, visibleKeys: string[]) {
  const tables = collectTableDatasetsUncached(properties, visibleKeys);
  for (const table of tables) {
    markWorkbenchSnapshot(table);
    markWorkbenchSnapshot(table.rows);
    markWorkbenchSnapshot(table.columns);
  }
  return markWorkbenchSnapshot(tables);
}
const sharedTables = memoizeSnapshot(snapshotTables);

export function collectTableDatasets(properties: PropertiesResponse, visibleKeys: string[]) {
  if (!isWorkbenchSnapshot(properties)) return collectTableDatasetsUncached(properties, visibleKeys);
  return isWorkbenchSnapshot(visibleKeys) ? sharedTables(properties, visibleKeys) : snapshotTables(properties, visibleKeys);
}

function collectTableDatasetsUncached(properties: PropertiesResponse, visibleKeys: string[]) {
  if (properties.catalog && isWorkbenchSnapshot(properties)) return catalogTables(properties, visibleKeys);
  const tables: TableDataset[] = [];
  const namedRoots: NamedBlockRoot[] = [];
  for (const key of visibleKeys) {
    collectTableDatasetsFromValue(properties.properties[key], key, formatPropertyTitle(key), key, tables, new Set(), [], namedRoots);
  }
  appendNamedBlockTables(namedRoots, tables);
  return tables;
}

function buildCatalogTable(descriptor: NonNullable<PropertiesResponse["catalog"]>["tables"][number], value: unknown[]) {
  const rows = markWorkbenchSnapshot((value as unknown[]).filter(isPlainObject));
  return markWorkbenchSnapshot({id: descriptor.id, propertyKey: descriptor.propertyKey, path: descriptor.path,
    title: tableBlockTitle(descriptor.propertyKey, descriptor.segments, descriptor.block),
    ...(descriptor.block ? {block: descriptor.block,
      sourceRows: markWorkbenchSnapshot((value as unknown[]).flatMap((row, index) => isPlainObject(row) ? [index] : []))} : {}),
    columns: markWorkbenchSnapshot(descriptor.columns), rows});
}
const materializeCatalogTable = memoizeSnapshot(buildCatalogTable);
const sharedTableSequence = memoizeSnapshot((...tables: TableDataset[]) => markWorkbenchSnapshot(tables));

function catalogTables(properties: PropertiesResponse, visibleKeys: string[]) {
  const shared = isWorkbenchSnapshot(properties);
  const tables = properties.catalog!.tables.filter(table => visibleKeys.includes(table.propertyKey)).flatMap(descriptor => {
    const value = resolvePropertyTable(properties, descriptor);
    return value ? [(shared ? materializeCatalogTable : buildCatalogTable)(descriptor, value)] : [];
  });
  return shared ? sharedTableSequence(...tables) : tables;
}

export function isPopulationTable(table: TableDataset) {
  const context = tableContext(table);
  const hasPopulationContext = /population|mulliken|loewdin|nbo|npa|mayer|hirshfeld|mbis|chelpg|charge|bond/.test(context);
  return hasPopulationContext && Boolean(getPopulationColumns(table));
}

export function isNboTable(table: TableDataset) {
  return /nbo|npa|natural|wiberg|nbi|nlmo|nho|cmo|lewis|e2|perturb/.test(tableContext(table));
}

export function isBondOrderTable(table: TableDataset) {
  return /mayer|bond[_\s-]*order|wiberg|natural[_\s-]*binding|nbi|lmo[_\s-]*bond|nlmo[_\s-]*bond/.test(tableContext(table));
}

export function getPopulationColumns(table: TableDataset) {
  const value =
    findExactColumn(table.columns, ["natural_charge", "atomic_charge", "net_charge", "charge", "qa", "q", "spin_population", "spin_density", "spin", "population", "bond_order", "order"]) ??
    findColumn(table.columns, ["charge", "spinpopulation", "spindensity", "population", "bondorder"]);
  if (!value) {
    return null;
  }
  return {
    label: findExactColumn(table.columns, ["label", "atom", "symbol", "element", "atom_label", "bond"]),
    index: findExactColumn(table.columns, ["atom_index", "atom_id", "atom_number", "center", "index", "idx", "n"]),
    value
  };
}

export function isExcitedStateTable(table: TableDataset) {
  const hasStateContext = /state|root|tddft|cis|excited|eom|steom|rocis|nevpt2|transition/.test(tableContext(table));
  return hasStateContext && Boolean(getStateColumns(table));
}

export function getStateColumns(table: TableDataset) {
  const energy = findExactColumn(table.columns, ["energy_ev", "de_ev", "de_ev_", "excitation_energy_ev", "energy"]) ?? findColumn(table.columns, ["energyev", "deev"]);
  const state = findExactColumn(table.columns, ["state", "state_index", "energy_rank", "order_index"]);
  const root = findExactColumn(table.columns, ["root", "orca_root", "root_index"]);
  if (!energy) {
    return null;
  }
  if (!state && !root) {
    return null;
  }
  return {
    state,
    root,
    energy,
    oscillator: findColumn(table.columns, ["fosc", "oscillator", "intensity"])
  };
}

export function isOptimizationTable(table: TableDataset) {
  const hasSeriesContext = /optimization|trajectory|convergence|cycle|iteration|geom_opt|job_series/.test(tableContext(table));
  return hasSeriesContext && Boolean(getOptimizationColumns(table));
}

export function getOptimizationColumns(table: TableDataset) {
  const x = findExactColumn(table.columns, ["cycle", "iteration", "step", "macro_iteration", "row"]);
  const y =
    findExactColumn(table.columns, ["energy", "energy_eh", "delta_e", "de", "gradient", "rms_gradient", "max_gradient", "residual"]) ??
    findColumn(table.columns, ["energy", "gradient", "residual", "delta"]);
  if (!y) {
    return null;
  }
  return { x, y };
}

export function isMultiReferenceTable(table: TableDataset) {
  return /casscf|nevpt2|qd|soc|multireference/.test(tableContext(table));
}

export function isSpectraTable(table: TableDataset) {
  const hasSpectrumContext = /spectr|absorption|cd|transition/.test(tableContext(table));
  return hasSpectrumContext && Boolean(getSpectraColumns(table));
}

export function getSpectraColumns(table: TableDataset) {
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

export function isOrbitalTable(table: TableDataset) {
  return table.title.toLowerCase().includes("orbital") || Boolean(getOrbitalColumns(table));
}

export function getOrbitalColumns(table: TableDataset) {
  const energyEv = findColumn(table.columns, ["energy_ev", "e(ev)", "e_ev", "energyev"]);
  const energyEh = findColumn(table.columns, ["energy_eh", "e(eh)", "e_eh", "energyeh", "hartree"]);
  const energy = energyEv ?? energyEh ?? findColumn(table.columns, ["energy"]);
  const occupation = findColumn(table.columns, ["occ", "occupation"]);
  if (!energy) {
    return null;
  }
  return {
    energy,
    energyEv,
    energyEh,
    occupation,
    index: findColumn(table.columns, ["no", "index", "orbital", "mo"]),
    spin: findExactColumn(table.columns, ["spin", "spin_channel"]),
    irrep: findExactColumn(table.columns, ["irrep", "symmetry"])
  };
}

export function findColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map((needle) => normalizeColumn(needle));
  return columns.find((column) => {
    const normalized = normalizeColumn(column);
    return normalizedNeedles.some((needle) => normalized.includes(needle));
  });
}

export function findExactColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map((needle) => normalizeColumn(needle));
  return columns.find((column) => normalizedNeedles.includes(normalizeColumn(column)));
}

export function normalizeColumn(column: string) {
  return column.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function getPropertyObject(properties: PropertiesResponse | null, key: string) {
  const value = properties?.properties[key];
  return isPlainObject(value) ? value : null;
}

function collectTableDatasetsFromValue(
  value: unknown,
  propertyKey: string,
  title: string,
  path: string,
  tables: TableDataset[],
  ancestors: Set<object>,
  segments: string[],
  namedRoots: NamedBlockRoot[]
) {
  if (Array.isArray(value)) {
    const rows = value.filter((item, index) => {
      if (!isPlainObject(item)) return false;
      if (isNamedTableBlock(item)) namedRoots.push({value: item, propertyKey, segments: [...segments, String(index)],
        ancestors: new Set(ancestors).add(value)});
      return true;
    }) as Record<string, unknown>[];
    if (rows.length > 0) {
      const columns = collectColumns(rows);
      if (columns.length > 0) {
        tables.push({
          id: `${propertyKey}:${path}:${tables.length}`,
          title,
          propertyKey,
          path,
          rows,
          columns
        });
      }
    }
    return;
  }
  if (!isPlainObject(value)) {
    return;
  }
  if (ancestors.has(value)) return;
  ancestors.add(value);
  for (const [key, nested] of Object.entries(value)) {
    if (Array.isArray(nested) || isPlainObject(nested)) {
      collectTableDatasetsFromValue(
        nested,
        propertyKey,
        `${title} / ${formatPropertyTitle(key)}`,
        `${path}.${key}`,
        tables,
        ancestors,
        [...segments, key],
        namedRoots
      );
    }
  }
  ancestors.delete(value);
}

function tableContext(table: TableDataset) {
  return `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
}
