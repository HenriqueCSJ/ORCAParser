import type { PropertiesResponse } from "../api";
import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import type { BondOrderPoint, BondOrderSource, BondOrderSourceKind, GeometryAtom } from "../workbenchDomain";
import { normalizeBondOrderSymbol } from "./moleculeAtomIndexing";
import { distanceBetweenAtoms } from "./moleculeConnectivity";
import { firstNumber, formatNullableNumber, getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";
import { getNboObject } from "../workbenchModules/moduleSelectors";
import { sourceSnapshotSelector } from "../workbenchModules/sourceSnapshot";

const noBondCoordinates: GeometryAtom[] = [];
const bondSourceSnapshot = sourceSnapshotSelector(["mayer", "final_snapshot", "nbo"]);
const sharedBondSources = memoizeSnapshot((properties: PropertiesResponse) => buildBondOrderSourcesUncached(properties, noBondCoordinates));
const sharedCoordinateProjection = memoizeSnapshot((sources: BondOrderSource[], atoms: GeometryAtom[]) => projectBondCoordinates(sources, atoms));

export function buildBondOrderSources(properties: PropertiesResponse | null, atoms: GeometryAtom[]) {
  if (!isWorkbenchSnapshot(properties)) return buildBondOrderSourcesUncached(properties, atoms);
  const sources = sharedBondSources(bondSourceSnapshot(properties));
  if (!atoms.length) return sources;
  return isWorkbenchSnapshot(atoms) ? sharedCoordinateProjection(sources, atoms) : projectBondCoordinates(sources, atoms);
}

function projectBondCoordinates(sources: BondOrderSource[], atoms: GeometryAtom[]): BondOrderSource[] {
  // Geometry supplies distances only. The printed source owns atom identities,
  // labels and values. A different frame never repairs an unresolved identity.
  const indexed = new Map<string, GeometryAtom>();
  for (const atom of atoms) {
    if (typeof atom.row !== "number") continue;
    const key = `${atom.row}:${normalizeBondOrderSymbol(atom.symbol)}`;
    if (!indexed.has(key)) indexed.set(key, atom); // Preserve first-match semantics.
  }
  const distances = new Map<string, number | null>();
  return sources.map(source => ({ ...source, rows: source.rows.map(row => {
    const left = `${row.atomIRow}:${row.atomISymbol ?? ""}`;
    const right = `${row.atomJRow}:${row.atomJSymbol ?? ""}`;
    const key = row.atomIRow < row.atomJRow ? `${left}|${right}` : `${right}|${left}`;
    if (!distances.has(key)) {
      const atomI = row.atomISymbol ? indexed.get(left) : undefined;
      const atomJ = row.atomJSymbol ? indexed.get(right) : undefined;
      distances.set(key, atomI && atomJ ? distanceBetweenAtoms(atomI, atomJ) : null);
    }
    return { ...row, distanceAng: distances.get(key) ?? null };
  }) }));
}

function buildBondOrderSourcesUncached(properties: PropertiesResponse | null, atoms: GeometryAtom[]) {
  const sources: BondOrderSource[] = [];
  const allProperties = properties?.properties ?? {};
  const mayer = getRecord(allProperties.mayer);
  const finalMayer = getRecord(getRecord(allProperties.final_snapshot).mayer);
  const mayerRows = getArray(mayer.bond_orders).filter(isPlainObject);
  const finalMayerRows = getArray(finalMayer.bond_orders).filter(isPlainObject);
  const mayerSymbols = buildOrcaAtomSymbols(mayer);
  const finalMayerSymbols = buildOrcaAtomSymbols(finalMayer);
  if (mayerRows.length) {
    sources.push({
      key: "mayer",
      kind: "mayer",
      label: "Mayer bond orders",
      shortLabel: "Mayer",
      provenance: "mayer.bond_orders: ORCA Mayer population analysis",
      rows: buildDirectBondOrderRows(mayerRows, "mayer", "Mayer", atoms, "mayer.bond_orders", mayerSymbols)
    });
  }
  if (finalMayerRows.length) {
    sources.push({
      key: "mayer-final-snapshot",
      kind: "mayer",
      label: "Mayer bond orders — final snapshot",
      shortLabel: "Mayer final snapshot",
      provenance: "final_snapshot.mayer.bond_orders: parser final snapshot selection",
      rows: buildDirectBondOrderRows(finalMayerRows, "mayer", "Mayer final snapshot", atoms, "final_snapshot.mayer.bond_orders", finalMayerSymbols)
    });
  }

  const nbo = getNboObject(properties);
  if (nbo) {
    const nboSymbols = buildNboAtomSymbols(nbo);
    const nboMayer = getArray(nbo.nbo_mayer_mulliken_bond_orders).filter(isPlainObject);
    const wiberg = getArray(getRecord(nbo.wiberg_bond_indices).matrix).filter(isPlainObject);
    const nbi = getArray(nbo.natural_binding_index).filter(isPlainObject);
    const lmo = getArray(nbo.lmo_bond_orders).filter(isPlainObject);
    const nlmoMatrix = getArray(getRecord(nbo.nlmo_bond_orders).nlmo_bond_order_matrix).filter(isPlainObject);
    if (nboMayer.length) {
      sources.push({
        key: "nbo-mayer",
        kind: "nbo-mayer",
        label: "NBO Mayer-Mulliken matrix",
        shortLabel: "NBO Mayer",
        provenance: "NBO section Mayer-Mulliken bond-order matrix",
        rows: buildMatrixBondOrderRows(nboMayer, "nbo-mayer", "NBO Mayer", atoms, "NBO Mayer-Mulliken matrix", nboSymbols)
      });
    }
    if (wiberg.length) {
      sources.push({
        key: "wiberg",
        kind: "wiberg",
        label: "Wiberg bond indices",
        shortLabel: "Wiberg",
        provenance: "NBO NAO-basis Wiberg bond-index matrix",
        rows: buildMatrixBondOrderRows(wiberg, "wiberg", "Wiberg", atoms, "NBO Wiberg matrix", nboSymbols)
      });
    }
    if (nbi.length) {
      sources.push({
        key: "nbi",
        kind: "nbi",
        label: "Natural binding index",
        shortLabel: "NBI",
        provenance: "NBO natural binding index matrix",
        rows: buildMatrixBondOrderRows(nbi, "nbi", "NBI", atoms, "NBO natural binding index", nboSymbols)
      });
    }
    if (lmo.length) {
      sources.push({
        key: "lmo",
        kind: "lmo",
        label: "LMO bond-order contributions",
        shortLabel: "LMO",
        provenance: "NBO/NLMO individual LMO bond-order contributions, summed by atom pair",
        rows: buildLmoBondOrderRows(lmo, atoms, nboSymbols)
      });
    }
    if (nlmoMatrix.length) {
      sources.push({
        key: "nlmo",
        kind: "lmo",
        label: "NLMO bond-order matrix",
        shortLabel: "NLMO",
        provenance: "NBO NLMO bond-order matrix",
        rows: buildMatrixBondOrderRows(nlmoMatrix, "lmo", "NLMO", atoms, "NLMO bond-order matrix", nboSymbols)
      });
    }
    const nboSections: Record<string, string> = {
      "nbo-mayer": "nbo_mayer_mulliken_bond_orders",
      wiberg: "wiberg_bond_indices",
      nbi: "natural_binding_index",
      lmo: "lmo_bond_orders",
      nlmo: "nlmo_bond_orders"
    };
    for (const source of sources) {
      const section = nboSections[source.key];
      if (!section) continue;
      const blockProvenance = nboSectionBlockProvenance(nbo, section);
      if (!blockProvenance) continue;
      source.provenance = `${source.provenance}; ${blockProvenance}`;
      source.rows = source.rows.map((row) => ({
        ...row,
        provenance: `${row.provenance}; ${blockProvenance}`
      }));
    }
  }

  return sources
    .map((source) => ({
      ...source,
      rows: source.rows
        .filter((row) => Number.isFinite(row.value) && row.atomIRow !== row.atomJRow)
        .sort((left, right) => Math.abs(right.value) - Math.abs(left.value))
    }))
    .filter((source) => source.rows.length);
}

// Bond source conventions are known: ORCA Mayer uses zero-based indices, NBO
// uses one-based indices. Geometry coordinates never choose or shift identity.
function buildDirectBondOrderRows(
  rows: Record<string, unknown>[],
  sourceKind: BondOrderSourceKind,
  sourceLabel: string,
  atoms: GeometryAtom[],
  provenance: string,
  symbols: Map<number, string>
): BondOrderPoint[] {
  return rows
    .map((row, index) => {
      const orcaI = atomIndex(firstNumber(row.atom_i_orca_index, row.atom_i, row.i, row.atom1));
      const orcaJ = atomIndex(firstNumber(row.atom_j_orca_index, row.atom_j, row.j, row.atom2));
      const value = firstNumber(row.bond_order, row.bondOrder, row.mayer_bond_order, row.order);
      if (orcaI === null || orcaJ === null || value === null) {
        return null;
      }
      return makeBondOrderPoint({
        sourceKind,
        sourceLabel,
        orcaI,
        orcaJ,
        symbolI: normalizeBondOrderSymbol(row.symbol_i ?? row.element_i ?? row.atom_i_symbol ?? row.atom1_symbol) || symbols.get(orcaI),
        symbolJ: normalizeBondOrderSymbol(row.symbol_j ?? row.element_j ?? row.atom_j_symbol ?? row.atom2_symbol) || symbols.get(orcaJ),
        value,
        atoms,
        detail: `row ${index + 1}`,
        provenance
      });
    })
    .filter((row): row is BondOrderPoint => row !== null);
}

function buildMatrixBondOrderRows(
  matrixRows: Record<string, unknown>[],
  sourceKind: BondOrderSourceKind,
  sourceLabel: string,
  atoms: GeometryAtom[],
  provenance: string,
  symbols: Map<number, string>
): BondOrderPoint[] {
  const pairs = new Map<string, BondOrderPoint[]>();
  const matrixSymbols = new Map(symbols);
  // Row-array order is not an atom identity: use the printed/annotated index.
  for (const row of matrixRows) {
    const orcaIndex = nboAtomIndex(row);
    const symbol = normalizeBondOrderSymbol(row.symbol ?? row.element);
    if (orcaIndex !== null && symbol) matrixSymbols.set(orcaIndex, symbol);
  }
  for (const row of matrixRows) {
    const orcaI = nboAtomIndex(row);
    if (orcaI === null) continue;
    const addValue = (value: number | null, orcaJ: number, conflictIndex?: number) => {
      // The parser's dense values array follows printed NBO columns 1..N.
      // Keep measured zeros and weak values; null/missing is not zero.
      if (value === null || orcaJ === orcaI) return;
      const left = Math.min(orcaI, orcaJ);
      const right = Math.max(orcaI, orcaJ);
      const key = `${left}:${right}`;
      // A partial printed column block still contains useful lower-triangle
      // values. Equal symmetric copies are one pair; conflicting reported
      // values remain separate evidence for the comparison model to flag.
      const existing = pairs.get(key) ?? [];
      if (existing.some((pair) => pair.value === value)) return;
      existing.push(makeBondOrderPoint({
        sourceKind,
        sourceLabel,
        orcaI: left,
        orcaJ: right,
        symbolI: matrixSymbols.get(left),
        symbolJ: matrixSymbols.get(right),
        value,
        atoms,
        detail: `NBO matrix row ${orcaI + 1}, column ${orcaJ + 1}${conflictIndex !== undefined ? `, conflicting printed value ${conflictIndex + 1}` : ""}`,
        provenance
      }));
      pairs.set(key, existing);
    };
    getArray(row.values).map(toNumber).forEach((value, orcaJ) => addValue(value, orcaJ));
    for (const conflict of getArray(row.value_conflicts).filter(isPlainObject)) {
      const annotated = firstNumber(conflict.column_orca_index);
      const printed = firstNumber(conflict.column_nbo_index);
      const orcaJ = atomIndex(annotated ?? (printed === null ? null : printed - 1));
      if (orcaJ === null) continue;
      getArray(conflict.values).map(toNumber).forEach((value, index) => addValue(value, orcaJ, index));
    }
  }
  return Array.from(pairs.values()).flat();
}

function buildLmoBondOrderRows(rows: Record<string, unknown>[], atoms: GeometryAtom[], symbols: Map<number, string>): BondOrderPoint[] {
  const grouped = new Map<string, {
    orcaI: number;
    orcaJ: number;
    symbolI?: string;
    symbolJ?: string;
    signedSum: number;
    absSum: number;
    maxOverlap: number | null;
    count: number;
  }>();
  for (const row of rows) {
    const orcaI = nboPairAtomIndex(row, "i");
    const orcaJ = nboPairAtomIndex(row, "j");
    const value = firstNumber(row.bond_order, row.bondOrder);
    if (orcaI === null || orcaJ === null || value === null) continue;
    const [left, right] = orcaI < orcaJ ? [orcaI, orcaJ] : [orcaJ, orcaI];
    const symbolI = normalizeBondOrderSymbol(row.symbol_i ?? row.element_i) || symbols.get(orcaI);
    const symbolJ = normalizeBondOrderSymbol(row.symbol_j ?? row.element_j) || symbols.get(orcaJ);
    const key = `${left}:${right}`;
    const current = grouped.get(key) ?? {
      orcaI: left,
      orcaJ: right,
      symbolI: orcaI === left ? symbolI : symbolJ,
      symbolJ: orcaI === left ? symbolJ : symbolI,
      signedSum: 0,
      absSum: 0,
      maxOverlap: null,
      count: 0
    };
    current.signedSum += value;
    current.absSum += Math.abs(value);
    current.count += 1;
    const overlap = firstNumber(row.hybrid_overlap, row.overlap);
    current.maxOverlap = overlap !== null ? Math.max(Math.abs(overlap), current.maxOverlap ?? 0) : current.maxOverlap;
    grouped.set(key, current);
  }
  return Array.from(grouped.values()).map((group) => makeBondOrderPoint({
    sourceKind: "lmo",
    sourceLabel: "LMO",
    orcaI: group.orcaI,
    orcaJ: group.orcaJ,
    symbolI: group.symbolI,
    symbolJ: group.symbolJ,
    value: group.signedSum,
    atoms,
    detail: `${group.count} LMO term(s), sum |BO| ${formatNullableNumber(group.absSum, 4)}${group.maxOverlap !== null ? `, max overlap ${formatNullableNumber(group.maxOverlap, 4)}` : ""}`,
    provenance: "NBO/NLMO individual LMO bond-order contributions"
  }));
}

function makeBondOrderPoint({
  sourceKind, sourceLabel, orcaI, orcaJ, symbolI, symbolJ, value, atoms, detail, provenance
}: {
  sourceKind: BondOrderSourceKind;
  sourceLabel: string;
  orcaI: number;
  orcaJ: number;
  symbolI?: string;
  symbolJ?: string;
  value: number;
  atoms: GeometryAtom[];
  detail: string;
  provenance: string;
}): BondOrderPoint {
  // Viewer rows remain one-based internal keys; displayed/exported identity is
  // the native ORCA index. Only matching source elements may supply distance.
  const atomIRow = orcaI + 1;
  const atomJRow = orcaJ + 1;
  const left = Math.min(atomIRow, atomJRow);
  const right = Math.max(atomIRow, atomJRow);
  const atomI = atoms.find((atom) => atom.row === atomIRow && symbolI && normalizeBondOrderSymbol(atom.symbol) === symbolI);
  const atomJ = atoms.find((atom) => atom.row === atomJRow && symbolJ && normalizeBondOrderSymbol(atom.symbol) === symbolJ);
  return {
    key: `${sourceKind}:${left}:${right}:${detail}`,
    sourceKind,
    sourceLabel,
    atomIRow,
    atomJRow,
    atomIOrcaIndex: orcaI,
    atomJOrcaIndex: orcaJ,
    atomISymbol: symbolI,
    atomJSymbol: symbolJ,
    atomILabel: bondOrderAtomLabel(orcaI, symbolI),
    atomJLabel: bondOrderAtomLabel(orcaJ, symbolJ),
    value,
    distanceAng: atomI && atomJ ? distanceBetweenAtoms(atomI, atomJ) : null,
    detail,
    provenance
  };
}

function bondOrderAtomLabel(orcaIndex: number, symbol?: string) {
  return symbol ? `${orcaIndex}-${symbol}` : `ORCA ${orcaIndex}`;
}

function atomIndex(value: number | null): number | null {
  return value !== null && Number.isInteger(value) && value >= 0 ? value : null;
}

function nboAtomIndex(row: Record<string, unknown>) {
  const orcaIndex = firstNumber(row.atom_orca_index);
  if (orcaIndex !== null) return atomIndex(orcaIndex);
  const nboIndex = firstNumber(row.atom_nbo_index, row.atom, row.index, row.atom_no);
  return nboIndex === null ? null : atomIndex(nboIndex - 1);
}

function nboPairAtomIndex(row: Record<string, unknown>, side: "i" | "j") {
  const orcaIndex = firstNumber(row[`atom_${side}_orca_index`]);
  if (orcaIndex !== null) return atomIndex(orcaIndex);
  const nboIndex = firstNumber(row[`atom_${side}_nbo_index`], row[`atom_${side}`], row[side]);
  return nboIndex === null ? null : atomIndex(nboIndex - 1);
}

function buildOrcaAtomSymbols(mayer: Record<string, unknown>) {
  const symbols = new Map<number, string>();
  for (const row of getArray(mayer.atomic_data).filter(isPlainObject)) {
    const orcaIndex = atomIndex(firstNumber(row.atom_orca_index, row.index, row.atom_index));
    const symbol = normalizeBondOrderSymbol(row.symbol ?? row.element);
    if (orcaIndex !== null && symbol) symbols.set(orcaIndex, symbol);
  }
  return symbols;
}

function buildNboAtomSymbols(nbo: Record<string, unknown>) {
  const symbols = new Map<number, string>();
  const rows = [
    ...getArray(nbo.npa_summary),
    ...getArray(nbo.electron_configurations),
    ...getArray(nbo.nbo_mayer_mulliken_bond_orders),
    ...getArray(getRecord(nbo.wiberg_bond_indices).matrix),
    ...getArray(nbo.natural_binding_index),
    ...getArray(getRecord(nbo.nlmo_bond_orders).nlmo_bond_order_matrix)
  ].filter(isPlainObject);
  for (const row of rows) {
    const orcaIndex = nboAtomIndex(row);
    const symbol = normalizeBondOrderSymbol(row.symbol ?? row.element);
    if (orcaIndex !== null && symbol) symbols.set(orcaIndex, symbol);
  }
  return symbols;
}

function nboSectionBlockProvenance(nbo: Record<string, unknown>, section: string) {
  const supplemental = getArray(nbo.supplemental_nbo_blocks).filter(isPlainObject)
    .find((block) => getArray(block.provided_sections).includes(section));
  const selected = getRecord(nbo.selected_nbo_block);
  const block = supplemental ?? (Object.keys(selected).length ? selected : nbo);
  const index = firstNumber(block.nbo_block_index);
  const count = firstNumber(block.nbo_block_count, nbo.nbo_block_count);
  const lineStart = firstNumber(block.line_start);
  const lineEnd = firstNumber(block.line_end);
  const densityContext = typeof block.density_context === "string" ? block.density_context : "";
  const densityKind = typeof block.density_kind === "string" ? block.density_kind : "";
  if (index === null && lineStart === null && !densityContext && !densityKind) return "";
  return [
    index === null ? "NBO block unreported" : `NBO block ${index}${count === null ? "" : ` of ${count}`}`,
    lineStart === null ? "source lines unreported" : `source lines ${lineStart}${lineEnd === null ? "" : `–${lineEnd}`}`,
    `density context ${densityContext || "unreported"}${densityKind ? ` (${densityKind})` : ""}`,
    supplemental ? `supplemental section ${section}` : `selected section ${section}`
  ].join("; ");
}
