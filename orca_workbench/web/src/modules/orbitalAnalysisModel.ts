import { isOrbitalSourceCandidate } from "./fieldSourceGuidance";
import type { OrbitalPoint, SpinChannel } from "../workbenchDomain";
import { HARTREE_TO_EV } from "../workbenchDomain";
import type { TableDataset } from "../workbenchModules/types";
import { getOrbitalColumns } from "../workbenchModules/moduleSelectors";
import { collectColumns, isPlainObject, toNumber } from "./workbenchShared";
import { isOrbitalSurfaceArtifact } from "./moleculeSurfaceArtifacts";

export type SourceOrbitalPoint = OrbitalPoint & {
  id: string;
  sourceId: string;
  sourceTableId: string;
  sourceProperty: string;
  sourcePath: string;
  sourceRowIndex: number;
  printedIndex: number | null;
  sourceRow: Record<string, unknown>;
  sourceContext: Record<string, unknown>;
};

export type OrbitalSource = {
  id: string;
  label: string;
  table: TableDataset;
  orbitals: SourceOrbitalPoint[];
  rows: Record<string, unknown>[];
  context: Record<string, unknown>;
};

type ContextualOrbitalTable = TableDataset & { orbitalContext?: Record<string, unknown> };
function nestedOrbitalTables(tables: TableDataset[]) {
  const expanded: ContextualOrbitalTable[] = [];
  const identityKeys = new Set(["method", "method_stage", "method_occurrence", "block", "block_index", "block_occurrence", "calculation_occurrence", "root", "state", "multiplicity", "iteration", "step", "label"]);
  const visit = (value: unknown, table: ContextualOrbitalTable, sourcePath: string, context: Record<string, unknown>) => {
    if (Array.isArray(value)) {
      const rows = value.filter(isPlainObject);
      if (rows.length) {
        expanded.push({ ...table, id: `${table.id}:${sourcePath}`, title: sourcePath, path: sourcePath, rows, columns: collectColumns(rows), orbitalContext: context });
        rows.forEach((row, index) => visit(row, table, `${sourcePath}[${index}]`, context));
      }
    } else if (isPlainObject(value)) {
      const nestedContext = { ...context, ...Object.fromEntries(Object.entries(value).filter(([key, item]) => identityKeys.has(key) && item !== null && typeof item !== "object")) };
      Object.entries(value).forEach(([key, nested]) => {
        if (nested !== null && typeof nested === "object") visit(nested, table, `${sourcePath}.${key}`, nestedContext);
      });
    }
  };
  for (const table of tables) {
    expanded.push(table);
    table.rows.forEach((row, index) => visit(row, table, `${table.path}[${index}]`, {}));
  }
  return expanded;
}

// A table path is a source occurrence, not permission to merge similarly named tables.
export function buildOrbitalSources(tables: TableDataset[]): OrbitalSource[] {
  const eligible = nestedOrbitalTables(tables).filter(table => {
    const context = `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
    return Boolean(getOrbitalColumns(table)) && /orbital|\bqro\b|natural.*occup/.test(context)
      && !/transition|\bnto\b|\bnbo\b|\bnao\b/.test(context);
  });
  const occurrences = new Map<string, number>();
  return eligible.map(table => {
    const baseId = JSON.stringify([table.propertyKey, table.path, table.id]);
    const occurrence = occurrences.get(baseId) ?? 0;
    occurrences.set(baseId, occurrence + 1);
    const id = `${baseId}:${occurrence}`;
    const context = table.orbitalContext ?? {};
    const columns = getOrbitalColumns(table)!;
    const spinContext = `${table.title} ${table.path} ${table.propertyKey}`;
    const orbitals: SourceOrbitalPoint[] = [];
    const rows = table.rows.map((sourceRow, rowIndex) => {
      const rawEnergy = toNumber(sourceRow[columns.energy]);
      const energyEv = rawEnergy === null ? null : columns.energy === columns.energyEh && columns.energyEv !== columns.energyEh
        ? rawEnergy * HARTREE_TO_EV : rawEnergy;
      const energyEh = columns.energyEh ? toNumber(sourceRow[columns.energyEh]) : energyEv === null ? null : energyEv / HARTREE_TO_EV;
      const printedIndex = columns.index ? toNumber(sourceRow[columns.index]) : null;
      const spin = inferOrbitalSpin(spinContext, columns.spin ? sourceRow[columns.spin] : null);
      const occupation = columns.occupation ? toNumber(sourceRow[columns.occupation]) : null;
      const rowId = `${id}:row:${rowIndex}`;
      if (energyEv !== null) {
        orbitals.push({
          id: rowId, sourceId: id, sourceTableId: table.id, sourceProperty: table.propertyKey,
          sourcePath: table.path, sourceRowIndex: rowIndex, printedIndex, sourceRow, sourceContext: context,
          index: printedIndex ?? rowIndex + 1,
          label: printedIndex === null ? `row ${rowIndex + 1} (index not reported)` : String(sourceRow[columns.index!]),
          energy: energyEv, energyEh, occupation, spin,
          irrep: columns.irrep && sourceRow[columns.irrep] !== undefined ? String(sourceRow[columns.irrep]) : null
        });
      }
      return {
        ...sourceRow,
        orbital_id: rowId, source_table_id: table.id, source_property: table.propertyKey,
        source_path: table.path, source_row: rowIndex + 1, printed_orbital_index: printedIndex,
        source_context: context,
        spin_channel: spin, energy_eV: energyEv, energy_Eh: energyEh, occupation,
        occupation_status: occupation === null ? "not reported" : "reported",
        ladder_status: energyEv === null ? "energy not reported" : "available"
      };
    });
    const contextLabel = Object.entries(context).map(([key, value]) => `${key}=${value}`).join(", ");
    return { id, label: `${table.title} · ${table.path || table.propertyKey}${contextLabel ? ` · ${contextLabel}` : ""}${occurrence ? ` · occurrence ${occurrence + 1}` : ""}`, table, orbitals, rows, context };
  });
}

export function inferOrbitalSpin(context: string, value: unknown): SpinChannel {
  const explicit = String(value ?? "").toLowerCase();
  if (/^(alpha|a|spin up|up|α)$/.test(explicit)) return "alpha";
  if (/^(beta|b|spin down|down|β)$/.test(explicit)) return "beta";
  if (/alpha|spin.up/i.test(context)) return "alpha";
  if (/beta|spin.down/i.test(context)) return "beta";
  return "restricted";
}

export function orbitalOccupationStatus(orbital: Pick<OrbitalPoint, "occupation">, cutoff: number): "occupied" | "unoccupied" | "unknown" {
  return orbital.occupation === null ? "unknown" : orbital.occupation > cutoff ? "occupied" : "unoccupied";
}

export function orbitalChannelGroups(orbitals: OrbitalPoint[]) {
  return (["restricted", "alpha", "beta"] as SpinChannel[])
    .map(spin => ({ spin, orbitals: orbitals.filter(orbital => orbital.spin === spin) }))
    .filter(channel => channel.orbitals.length > 0);
}

export function orbitalFrontierPositions(orbitals: OrbitalPoint[], cutoff: number) {
  // An unreported occupation can change either frontier; do not turn partial evidence into a gap.
  if (orbitals.some(orbital => orbitalOccupationStatus(orbital, cutoff) === "unknown")) {
    return { homoPosition: null, lumoPosition: -1, occupationComplete: false };
  }
  const homoPosition = orbitals.reduce<number | null>((last, orbital, index) =>
    orbitalOccupationStatus(orbital, cutoff) === "occupied" ? index : last, null);
  const lumoPosition = orbitals.findIndex((orbital, index) =>
    (homoPosition === null || index > homoPosition) && orbitalOccupationStatus(orbital, cutoff) === "unoccupied");
  return { homoPosition, lumoPosition, occupationComplete: true };
}

export function orbitalPointIdentity(orbital: OrbitalPoint) {
  return (orbital as Partial<SourceOrbitalPoint>).id ?? `${orbital.spin}:${orbital.index}:${orbital.energy}:${orbital.occupation ?? "unknown"}`;
}

export function orbitalExportRow(orbital: OrbitalPoint) {
  const source = orbital as Partial<SourceOrbitalPoint>;
  return {
    ...source.sourceRow,
    orbital_id: orbitalPointIdentity(orbital), source_table_id: source.sourceTableId ?? null,
    source_property: source.sourceProperty ?? null, source_path: source.sourcePath ?? null,
    source_context: source.sourceContext ?? {},
    source_row: source.sourceRowIndex === undefined ? null : source.sourceRowIndex + 1,
    printed_orbital_index: source.printedIndex ?? null,
    spin_channel: orbital.spin, energy_eV: orbital.energy, energy_Eh: orbital.energyEh,
    occupation: orbital.occupation, occupation_status: orbital.occupation === null ? "not reported" : "reported", irrep: orbital.irrep
  };
}

export function orbitalSurfaceEvidence(paths: string[]) {
  const volumes = paths.filter(path => /\.(cube|cub|plt)$/i.test(path));
  const candidates = volumes.filter(isOrbitalSurfaceArtifact);
  const wavefunctions = paths.filter(isOrbitalSourceCandidate);
  return {
    volumes, candidates, wavefunctions,
    unrelatedVolumes: volumes.filter(path => !candidates.includes(path)),
    // output_paths contains filenames, not an orbital + geometry association manifest.
    selectedOrbitalVerified: false,
    status: (candidates.length || wavefunctions.length ? "generate" : "blocked") as "generate" | "blocked",
    explanation: candidates.length
      ? "Check the orbital index, spin channel, source block and geometry before importing a candidate orbital CUBE in Densities."
      : volumes.length
        ? "Listed volume files are not identified as this orbital. A density or ESP cube does not establish orbital availability."
        : "No orbital volume is linked to this selection. Check the matching wavefunction and geometry in Densities."
  };
}

export type OrbitalSelectionState = { sourceId: string; selectedBySource: Record<string, string> };
export function validOrbitalSelection(state: OrbitalSelectionState, sources: OrbitalSource[]) {
  const source = sources.find(item => item.id === state.sourceId) ?? sources[0] ?? null;
  const selectedId = source ? state.selectedBySource[source.id] : undefined;
  const selected = source?.orbitals.find(orbital => orbital.id === selectedId) ?? null;
  const selectedRow = source?.rows.find(row => row.orbital_id === selectedId) ?? null;
  return { source, selected, selectedRow };
}
