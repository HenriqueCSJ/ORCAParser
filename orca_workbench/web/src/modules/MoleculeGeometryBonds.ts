import type { PropertiesResponse } from "../api";
import type {
  BondOrderPoint,
  BondOrderSource,
  GeometryAtom,
  GeometryBond
} from "../workbenchDomain";
import { buildBondOrderSources } from "./bondOrderSources";
import {
  atomPairKey,
  distanceBetweenAtoms,
  inferDisplayGeometryBonds
} from "./moleculeConnectivity";
import {
  bondAtomIndex,
  bondAtomSymbol,
  buildBondOrderIndexResolver
} from "./moleculeAtomIndexing";
import {
  firstNumber,
  getRecord,
  isPlainObject
} from "./workbenchShared";
export function buildGeometryBonds(
  atoms: GeometryAtom[],
  properties: PropertiesResponse | null,
  activeSource: BondOrderSource | null = null,
  bondOrderCutoff = 0.05
): GeometryBond[] {
  const inferredScaffold = inferDisplayGeometryBonds(atoms);
  const source = activeSource ?? buildBondOrderSources(properties, atoms)[0] ?? null;
  if (source) {
    return buildGeometryBondsFromBondOrderSource(atoms, inferredScaffold, source, bondOrderCutoff);
  }
  const parserBonds = buildParserGeometryBonds(atoms, properties);
  if (inferredScaffold.length && parserBonds.length) {
    return annotateDisplayScaffoldFromParserBonds(inferredScaffold, parserBonds, bondOrderCutoff);
  }
  return parserBonds.length ? parserBonds : inferredScaffold;
}

function annotateDisplayScaffoldFromParserBonds(
  scaffoldBonds: GeometryBond[],
  parserBonds: GeometryBond[],
  cutoff: number
): GeometryBond[] {
  const parserByPair = new Map<string, GeometryBond>();
  for (const bond of parserBonds) {
    if (bond.bondOrder === null || Math.abs(bond.bondOrder) < cutoff) {
      continue;
    }
    const key = atomPairKey(bond.from, bond.to);
    const current = parserByPair.get(key);
    if (!current || Math.abs(bond.bondOrder) > Math.abs(current.bondOrder ?? 0)) {
      parserByPair.set(key, bond);
    }
  }
  return scaffoldBonds.map((bond) => {
    const parserBond = parserByPair.get(atomPairKey(bond.from, bond.to));
    if (!parserBond) {
      return bond;
    }
    return {
      ...bond,
      distanceAng: parserBond.distanceAng,
      bondOrder: parserBond.bondOrder,
      source: "parser"
    };
  });
}

export function buildGeometryBondsFromBondOrderSource(
  atoms: GeometryAtom[],
  scaffoldBonds: GeometryBond[],
  source: BondOrderSource,
  cutoff: number
): GeometryBond[] {
  if (!atoms.length) {
    return [];
  }
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const rowsByPair = new Map<string, BondOrderPoint>();
  for (const row of source.rows) {
    if (Math.abs(row.value) < cutoff) {
      continue;
    }
    const from = atomByRow.get(row.atomIRow);
    const to = atomByRow.get(row.atomJRow);
    if (!from || !to || from.row === to.row) {
      continue;
    }
    const key = atomPairKey(from, to);
    const current = rowsByPair.get(key);
    if (!current || Math.abs(row.value) > Math.abs(current.value)) {
      rowsByPair.set(key, row);
    }
  }
  const structuralBonds = scaffoldBonds.length ? scaffoldBonds : inferDisplayGeometryBonds(atoms);
  const bonds = structuralBonds.map((bond): GeometryBond => {
    const row = rowsByPair.get(atomPairKey(bond.from, bond.to));
    if (!row) {
      return {
        ...bond,
        bondOrder: null,
        source: "inferred"
      };
    }
    return {
      from: bond.from,
      to: bond.to,
      distanceAng: row.distanceAng ?? bond.distanceAng,
      bondOrder: row.value,
      source: "parser",
      orderSourceKey: source.key,
      orderSourceLabel: source.label,
      orderSourceShortLabel: source.shortLabel,
      orderSourceKind: source.kind,
      orderSourceProvenance: source.provenance
    };
  });
  return bonds.sort((a, b) => a.from.row - b.from.row || a.to.row - b.to.row);
}

function buildParserGeometryBonds(atoms: GeometryAtom[], properties: PropertiesResponse | null): GeometryBond[] {
  const rows = parserBondOrderRows(properties);
  const indexedRows = rows
    .map((row) => ({
      row,
      fromIndex: bondAtomIndex(row, "from"),
      toIndex: bondAtomIndex(row, "to")
    }))
    .filter((item): item is { row: Record<string, unknown>; fromIndex: number; toIndex: number } =>
      item.fromIndex !== null && item.toIndex !== null
    );
  const resolveAtom = buildBondOrderIndexResolver(
    atoms,
    indexedRows.flatMap((item) => [
      { rawIndex: item.fromIndex, symbol: bondAtomSymbol(item.row, "from") },
      { rawIndex: item.toIndex, symbol: bondAtomSymbol(item.row, "to") }
    ]),
    indexedRows.map((item) => ({
      rawIndex: item.fromIndex,
      symbol: bondAtomSymbol(item.row, "from"),
      partnerRawIndex: item.toIndex,
      partnerSymbol: bondAtomSymbol(item.row, "to")
    }))
  );
  const bonds: GeometryBond[] = [];
  const seen = new Set<string>();
  for (const item of indexedRows) {
    const from = resolveAtom(item.fromIndex, bondAtomSymbol(item.row, "from"));
    const to = resolveAtom(item.toIndex, bondAtomSymbol(item.row, "to"));
    if (!from || !to || from.row === to.row) {
      continue;
    }
    const key = [from.row, to.row].sort((a, b) => a - b).join(":");
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    bonds.push({
      from: from.row < to.row ? from : to,
      to: from.row < to.row ? to : from,
      distanceAng: firstNumber(
        item.row.distance_A,
        item.row.distance_angstrom,
        item.row.distance_ang,
        item.row.distance
      ) ?? distanceBetweenAtoms(from, to),
      bondOrder: firstNumber(item.row.bond_order, item.row.bondOrder, item.row.mayer_bond_order, item.row.order),
      source: "parser"
    });
  }
  return bonds.sort((a, b) => a.from.row - b.from.row || a.to.row - b.to.row);
}

function parserBondOrderRows(properties: PropertiesResponse | null) {
  const allProperties = properties?.properties ?? {};
  const finalSnapshot = getRecord(allProperties.final_snapshot);
  const finalMayer = getRecord(finalSnapshot.mayer);
  const mayer = getRecord(allProperties.mayer);
  const candidates = [
    finalMayer.bond_orders,
    finalMayer.bonds,
    mayer.bond_orders,
    mayer.bonds
  ];
  for (const candidate of candidates) {
    const rows = parserRowsFromCandidate(candidate);
    if (rows.length) {
      return rows;
    }
  }
  return [];
}

function arrayOfObjects(value: unknown) {
  return Array.isArray(value)
    ? (value.filter((item) => isPlainObject(item)) as Record<string, unknown>[])
    : [];
}

function parserRowsFromCandidate(value: unknown) {
  const directRows = arrayOfObjects(value);
  if (directRows.length) {
    return directRows;
  }
  return arrayOfObjects(getRecord(value).rows);
}
