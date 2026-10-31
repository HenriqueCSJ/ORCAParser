import type { GeometryAtom, NboLocalizedOrbital as BaseNboLocalizedOrbital } from "../workbenchDomain";
import { firstNumber, getArray, isPlainObject, shortValue } from "./workbenchShared";

export type NboLocalizedSource = "nbo_summary" | "nbo_orbitals";
export type NboLocalizedOrbital = BaseNboLocalizedOrbital & {
  id: string;
  printedIndex: number | null;
  sourceKey: NboLocalizedSource;
  sourceRowNumber: number;
  sourceContext: Record<string, unknown>;
  requiredCenters: number;
};

export function nboLocalizedSources(nbo: Record<string, unknown>): NboLocalizedSource[] {
  return (["nbo_summary", "nbo_orbitals"] as NboLocalizedSource[]).filter(key => getArray(nbo[key]).some(isPlainObject));
}

const nboContextKeys = ["nbo_block_index", "nbo_block_count", "stage", "density_context", "density_kind", "root", "multiplicity", "optimization_cycle", "line_start", "line_end", "is_final_cycle", "is_after_final_stationary"];

export function buildNboLocalizedOrbitals(nbo: Record<string, unknown>, requestedSource?: NboLocalizedSource): NboLocalizedOrbital[] {
  const sourceKey = requestedSource ?? nboLocalizedSources(nbo)[0] ?? "nbo_summary";
  const orbitals = getArray(nbo[sourceKey]).filter(isPlainObject);
  const sourceContext = Object.fromEntries(nboContextKeys.map(key => [key, nbo[key] ?? null]));
  const sourceIdentity = JSON.stringify([sourceKey, sourceContext]);
  return orbitals
    .map((row, index) => {
      const printedIndex = firstNumber(row.nbo_index, row.index);
      const nboIndex = printedIndex ?? index + 1;
      const classKey = normalizeNboClass(row.character_class ?? row.type ?? row.nbo_type);
      const atomPrefixes = Array.from(new Set(Object.keys(row).filter(key => row[key] !== null && row[key] !== undefined && row[key] !== "").map(key => key.match(/^(atom\d+)_/i)?.[1]).filter((prefix): prefix is string => Boolean(prefix))));
      const atomRows = uniqueNumbers(atomPrefixes.map(prefix => nboAtomRow(row, prefix)));
      const declaredCenters = Math.max(0, ...atomPrefixes.map(prefix => Number(prefix.slice(4))));
      const requiredCenters = Math.max(declaredCenters, /^(sigma|pi)/.test(classKey) ? 2 : 1);
      const label = nboOrbitalLabel(row, nboIndex, classKey);
      return {
        id: `${sourceIdentity}:row:${index}`,
        printedIndex,
        sourceKey,
        sourceRowNumber: index + 1,
        sourceContext,
        requiredCenters,
        index: Math.round(nboIndex),
        label: printedIndex === null && !row.character_label ? `${label} (printed index unavailable; source row ${index + 1})` : label,
        classKey,
        classLabel: nboClassLabel(classKey),
        occupancy: firstNumber(row.occupancy, row.occ),
        energyEh: firstNumber(row.energy_Eh, row.energy_eh, row.energy_au),
        atomRows,
        atomLabel: nboAtomLabel(row, atomRows),
        sourceRow: row
      };
    });
}

function nboAtomRow(row: Record<string, unknown>, prefix: string) {
  const orcaIndex = firstNumber(row[`${prefix}_orca_index`]);
  if (orcaIndex !== null) {
    return Number.isInteger(orcaIndex) && orcaIndex >= 0 ? orcaIndex + 1 : null;
  }
  const printedIndex = firstNumber(row[`${prefix}_nbo_index`], row[`${prefix}_index`]);
  return printedIndex !== null && Number.isInteger(printedIndex) && printedIndex >= 1 ? printedIndex : null;
}

function nboAtomLabel(row: Record<string, unknown>, atomRows: number[]) {
  const atom1 = `${shortValue(row.atom1_symbol)}${shortValue(row.atom1_nbo_index ?? row.atom1_index)}`.replace(/^N\/A/, "");
  const atom2 = `${shortValue(row.atom2_symbol)}${shortValue(row.atom2_nbo_index ?? row.atom2_index)}`.replace(/^N\/A/, "");
  const atoms = [atom1, atom2].filter((label) => label && !label.includes("N/A"));
  return atoms.length ? atoms.join("-") : atomRows.map((rowNumber) => `Atom ${rowNumber}`).join("-");
}

export function prettifyOrbitalCharacterLabel(value: string) {
  return value
    .replace(/\bsigma[-_ ]?star\b/gi, "\u03c3*")
    .replace(/\bsigma\s*\*/gi, "\u03c3*")
    .replace(/\bsigma\b/gi, "\u03c3")
    .replace(/\bpi[-_ ]?star\b/gi, "\u03c0*")
    .replace(/\bpi\s*\*/gi, "\u03c0*")
    .replace(/\bpi\b/gi, "\u03c0");
}

function nboOrbitalLabel(row: Record<string, unknown>, nboIndex: number, classKey: string) {
  const direct = shortValue(row.character_label);
  if (direct !== "N/A") {
    return prettifyOrbitalCharacterLabel(direct);
  }
  const atomLabel = nboAtomLabel(row, [
    nboAtomRow(row, "atom1"),
    nboAtomRow(row, "atom2")
  ].filter((value): value is number => value !== null));
  return `${nboClassLabel(classKey)} ${Math.round(nboIndex)}${atomLabel ? ` (${atomLabel})` : ""}`;
}

function uniqueNumbers(values: Array<number | null>) {
  const result: number[] = [];
  for (const value of values) {
    if (value !== null && Number.isFinite(value) && !result.includes(value)) {
      result.push(value);
    }
  }
  return result;
}

function normalizeNboClass(value: unknown) {
  const clean = String(value ?? "").trim().toLowerCase().replace(/\s+/g, "");
  if (!clean) {
    return "unknown";
  }
  if (clean === "cr" || clean.includes("core")) {
    return "core";
  }
  if (clean === "lp" || clean === "n" || clean.includes("lone")) {
    return "n";
  }
  if (clean === "lp*" || clean === "n*") {
    return "n*";
  }
  if (clean === "bd" || clean === "sigma") {
    return "sigma";
  }
  if (clean === "bd*" || clean === "sigma*" || clean === "sigmastar" || clean === "sigma-star") {
    return "sigma*";
  }
  if (clean === "pi" || clean === "bd2") {
    return "pi";
  }
  if (clean === "pi*" || clean === "pistar" || clean === "pi-star") {
    return "pi*";
  }
  if (clean === "ry" || clean.includes("rydberg")) {
    return "rydberg";
  }
  return clean;
}

export function nboClassLabel(classKey: string) {
  const labels: Record<string, string> = {
    core: "core",
    n: "lone pair",
    "n*": "lone-pair acceptor",
    sigma: "\u03c3",
    pi: "\u03c0",
    "sigma*": "\u03c3*",
    "pi*": "\u03c0*",
    rydberg: "Rydberg"
  };
  return labels[classKey] ?? classKey;
}

export function nboOrbitalMappingStatus(orbital: NboLocalizedOrbital, atoms: GeometryAtom[]) {
  if (!orbital.atomRows.length) return "atom indices not reported";
  if (orbital.requiredCenters > 2) return "more than two centers (table only)";
  if (orbital.atomRows.length < orbital.requiredCenters) return "partial atom indices";
  if (!atoms.length) return "geometry unavailable";
  const byRow = new Map(atoms.map(atom => [atom.row, atom]));
  if (orbital.atomRows.some(row => !byRow.has(row))) return "atom index absent from geometry";
  for (let index = 1; index <= orbital.requiredCenters; index += 1) {
    const row = nboAtomRow(orbital.sourceRow, `atom${index}`);
    const symbol = orbital.sourceRow[`atom${index}_symbol`];
    if (row !== null && typeof symbol === "string" && symbol.trim()
      && symbol.trim().toLowerCase() !== byRow.get(row)?.symbol.toLowerCase()) return "atom symbol mismatch";
  }
  return "mapped";
}

export function nboLocalizedExportRow(orbital: NboLocalizedOrbital, atoms: GeometryAtom[]) {
  return {
    ...orbital.sourceRow,
    orbital_id: orbital.id,
    printed_nbo_index: orbital.printedIndex,
    orbital_label: orbital.label,
    orbital_class: orbital.classLabel,
    occupancy: orbital.occupancy,
    energy_Eh: orbital.energyEh,
    reported_atom_rows: orbital.atomRows,
    required_atom_centers: orbital.requiredCenters,
    geometry_mapping: nboOrbitalMappingStatus(orbital, atoms),
    source_table: `nbo.${orbital.sourceKey}`,
    source_row: orbital.sourceRowNumber,
    source_block_index: orbital.sourceContext.nbo_block_index,
    source_stage: orbital.sourceContext.stage,
    source_density_context: orbital.sourceContext.density_context,
    source_density_kind: orbital.sourceContext.density_kind,
    source_root: orbital.sourceContext.root,
    source_line_start: orbital.sourceContext.line_start,
    source_context: orbital.sourceContext
  };
}
