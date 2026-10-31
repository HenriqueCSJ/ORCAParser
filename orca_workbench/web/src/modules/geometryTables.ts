import type { TableDataset } from "../workbenchModules/types";
import { isWorkbenchSnapshot, markWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import {
  BOHR_TO_ANGSTROM
} from "../workbenchDomain";
import type {
  GeometryAtom
} from "../workbenchDomain";
import { normalizeElementSymbol } from "./moleculeElementPalettes";
import { toNumber } from "./workbenchShared";
import { ANGSTROM } from "./workbenchUnits";

export function isGeometryTable(table: TableDataset) {
  const context = `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
  return /geometry|coordinate|cartesian/.test(context) && Boolean(getGeometryColumns(table));
}

const sharedGeometryAtoms = memoizeSnapshot((table: TableDataset) => markWorkbenchSnapshot(extractGeometryAtomsUncached(table)));

export function extractGeometryAtoms(table: TableDataset): GeometryAtom[] {
  return isWorkbenchSnapshot(table) ? sharedGeometryAtoms(table) : extractGeometryAtomsUncached(table);
}

function extractGeometryAtomsUncached(table: TableDataset): GeometryAtom[] {
  const columns = getGeometryColumns(table);
  if (!columns) {
    return [];
  }
  const factor = geometryDistanceFactor(table, columns);
  return table.rows
    .map((row, index) => {
      const x = toNumber(row[columns.x]);
      const y = toNumber(row[columns.y]);
      const z = columns.z ? toNumber(row[columns.z]) : 0;
      if (x === null || y === null || z === null) {
        return null;
      }
      const rawSymbol = columns.symbol ? String(row[columns.symbol] ?? "") : "";
      const symbol = normalizeElementSymbol(rawSymbol || String(row.atom ?? row.element ?? row.symbol ?? ""));
      const label = symbol ? `${index + 1} ${symbol}` : `Atom ${index + 1}`;
      return {
        row: index + 1,
        label,
        symbol: symbol || "X",
        x,
        y,
        z,
        xAng: x * factor,
        yAng: y * factor,
        zAng: z * factor
      };
    })
    .filter((atom): atom is GeometryAtom => atom !== null);
}

export function geometryUnitLabel(table: TableDataset) {
  const columns = getGeometryColumns(table);
  return geometryDistanceFactor(table, columns) === BOHR_TO_ANGSTROM ? "Bohr / a.u." : ANGSTROM;
}

function getGeometryColumns(table: TableDataset) {
  const x = findExactColumn(table.columns, ["x_ang", "x_au", "x", "x_coord", "x_coordinate"]);
  const y = findExactColumn(table.columns, ["y_ang", "y_au", "y", "y_coord", "y_coordinate"]);
  if (!x || !y) {
    return null;
  }
  return {
    symbol: findExactColumn(table.columns, ["symbol", "element", "atom", "atom_symbol"]),
    x,
    y,
    z: findExactColumn(table.columns, ["z_ang", "z_au", "z", "z_coord", "z_coordinate"])
  };
}

function geometryDistanceFactor(table: TableDataset, columns: ReturnType<typeof getGeometryColumns>) {
  const context = `${table.title} ${table.path} ${table.propertyKey} ${columns?.x ?? ""} ${columns?.y ?? ""} ${columns?.z ?? ""}`.toLowerCase();
  return /_au|cartesian au|bohr|a\.u\./.test(context) ? BOHR_TO_ANGSTROM : 1;
}

function findExactColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map(normalizeColumn);
  return columns.find((column) => normalizedNeedles.includes(normalizeColumn(column)));
}

function normalizeColumn(column: string) {
  return column.toLowerCase().replace(/[^a-z0-9]+/g, "");
}
