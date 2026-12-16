import type { PopulationPoint } from "../workbenchDomain";
import { getPopulationColumns, normalizeColumn } from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import { compactTableTitle, toNumber } from "./workbenchShared";

export function buildPopulationPoints(table: TableDataset) {
  const columns = getPopulationColumns(table);
  if (!columns) {
    return { columns: null, points: [] as PopulationPoint[] };
  }
  const points = table.rows
    .map((row, index) => {
      const value = toNumber(row[columns.value]);
      if (value === null) {
        return null;
      }
      const rawLabel = columns.label ? String(row[columns.label] ?? `Row ${index + 1}`) : `Row ${index + 1}`;
      const label = atomLikeLabel(rawLabel)
        ? `${index + 1} ${rawLabel}`
        : rawLabel;
      return {
        label,
        value,
        row: index + 1,
        atomIndex: populationAtomIndex(row, columns.index, columns.label),
        sourceRow: row
      };
    })
    .filter((point): point is PopulationPoint => point !== null);
  return { columns, points };
}

export function populationValueSign(value: number) {
  if (Math.abs(value) < 1e-5) {
    return 0;
  }
  return value > 0 ? 1 : -1;
}

function populationAtomIndex(row: Record<string, unknown>, indexColumn: string | null | undefined, labelColumn: string | null | undefined) {
  const direct = indexColumn ? toNumber(row[indexColumn]) : null;
  if (direct !== null) {
    return direct;
  }
  const label = labelColumn ? String(row[labelColumn] ?? "") : "";
  const match = label.match(/(?:^|\s)(\d+)(?:\s|$)|([A-Z][a-z]?)(\d+)$/);
  if (!match) {
    return null;
  }
  const parsed = Number(match[1] ?? match[3]);
  return Number.isFinite(parsed) ? parsed : null;
}

export function populationKindLabel(table: TableDataset, column: string) {
  const context = `${table.title} ${table.path} ${table.propertyKey} ${column}`.toLowerCase();
  const normalizedColumn = normalizeColumn(column);
  if (/spin/.test(context) || normalizedColumn === "spin" || normalizedColumn === "spindensity" || normalizedColumn === "spinpopulation") {
    return "Spin population";
  }
  if (
    normalizedColumn === "bondorder" ||
    normalizedColumn === "order" ||
    /bond[_\s-]*order/.test(context)
  ) {
    return "Bond order";
  }
  if (/charge|hirshfeld|mbis|chelpg|mulliken|loewdin|lowdin|npa|natural|mayer/.test(context) || normalizedColumn === "qa" || normalizedColumn === "q") {
    return "Atomic charge";
  }
  return "Population value";
}

export function populationSchemeLabel(table: TableDataset) {
  const context = `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
  if (/chelpg/.test(context)) {
    return "CHELPG";
  }
  if (/resp/.test(context)) {
    return "RESP";
  }
  if (/loewdin|lowdin/.test(context)) {
    return "Loewdin";
  }
  if (/mulliken/.test(context)) {
    return "Mulliken";
  }
  if (/hirshfeld/.test(context)) {
    return "Hirshfeld";
  }
  if (/mbis/.test(context)) {
    return "MBIS";
  }
  if (/mayer/.test(context)) {
    return "Mayer";
  }
  if (/nbo|npa|natural/.test(context)) {
    return "NBO/NPA";
  }
  return compactTableTitle(table.title);
}

function atomLikeLabel(label: string) {
  return /^[A-Z][a-z]?$/.test(label.trim());
}
