import type { BondOrderPoint, BondOrderSource } from "../workbenchDomain";
import { matrixPairKey, type PropertyMatrixAxis, type PropertyMatrixCell } from "./propertyMatrixModel";

export function bondMatrixAxes(sources: BondOrderSource[]): PropertyMatrixAxis[] {
  const labels = new Map<number, Set<string>>();
  for (const source of sources) for (const point of source.rows) {
    for (const [id, label] of [[point.atomIRow, point.atomILabel], [point.atomJRow, point.atomJLabel]] as const) {
      const set = labels.get(id) ?? new Set<string>();
      if (/^\d+-[A-Z][a-z]?$/.test(label)) set.add(label);
      labels.set(id, set);
    }
  }
  return Array.from(labels, ([id, values]) => ({ id, label: values.size === 1 ? Array.from(values)[0] : `${id - 1}-?` })).sort((a, b) => a.id - b.id);
}

export function bondMatrixCells(rows: BondOrderPoint[]) {
  const cells = new Map<string, PropertyMatrixCell>();
  for (const row of rows) {
    const key = matrixPairKey(row.atomIRow, row.atomJRow);
    const previous = cells.get(key);
    cells.set(key, previous && (previous.status === "conflict" || previous.value !== row.value)
      ? { value: null, status: "conflict" } : { value: row.value, status: "reported" });
  }
  return (from: number, to: number): PropertyMatrixCell => from === to ? { value: null, status: "diagonal" }
    : cells.get(matrixPairKey(from, to)) ?? { value: null, status: "missing" };
}

export function bondMatrixExport(source: BondOrderSource, _axes: PropertyMatrixAxis[], cutoff: number) {
  return source.rows.map(row => ({
    source: source.label, atom_i: row.atomILabel, atom_j: row.atomJLabel,
    orca_index_i: row.atomIOrcaIndex ?? row.atomIRow - 1, orca_index_j: row.atomJOrcaIndex ?? row.atomJRow - 1,
    bond_order: row.value, above_cutoff: Math.abs(row.value) >= cutoff, provenance: row.provenance
  }));
}
