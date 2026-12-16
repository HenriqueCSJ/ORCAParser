import type { TableQuery } from "../api";

export const emptyTableQuery: TableQuery = {text: "", sort: null, descending: false};
export const normalizeTableQuery = (query: TableQuery): TableQuery => ({
  text: query.text.trim().toLowerCase(), sort: query.sort, descending: query.descending
});
export function tableCellSearchText(value: unknown): string {
  return value === null || value === undefined ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
}
function labelText(value: unknown): string {
  if (Array.isArray(value)) return value.map(item => item == null ? "" : labelText(item)).join(",");
  return value !== null && typeof value === "object" ? "[object Object]" : String(value);
}
/** Portable table-query.v1 ordering, independent of the operating-system locale.
 * Numbers precede labels; labels use case-insensitive natural order; missing
 * fields stay last. Stable ties retain original source order in either direction.
 */
export function compareTableCells(a: unknown, b: unknown) {
  if (a === null || a === undefined) return b === null || b === undefined ? 0 : 1;
  if (b === null || b === undefined) return -1;
  if (typeof a === "number" && typeof b === "number") return a < b ? -1 : a > b ? 1 : 0;
  if ((typeof a === "number") !== (typeof b === "number")) return typeof a === "number" ? -1 : 1;
  const left = labelText(a).toLowerCase().split(/([0-9]+)/), right = labelText(b).toLowerCase().split(/([0-9]+)/);
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    let x = left[i], y = right[i];
    if (/^[0-9]+$/.test(x) && /^[0-9]+$/.test(y)) {
      x = x.replace(/^0+/, "") || "0"; y = y.replace(/^0+/, "") || "0";
      if (x.length !== y.length) return x.length < y.length ? -1 : 1;
    }
    if (x !== y) return x < y ? -1 : 1;
  }
  return left.length < right.length ? -1 : left.length > right.length ? 1 : 0;
}
export function queryTableItems<T>(items: T[], columns: string[], query: TableQuery, rowOf: (item: T) => Record<string, unknown>) {
  const spec = normalizeTableQuery(query);
  const filtered = spec.text ? items.filter(item => columns.some(column => tableCellSearchText(rowOf(item)[column]).toLowerCase().includes(spec.text))) : items;
  if (spec.sort === null) return filtered;
  return filtered.slice().sort((left, right) => {
    const a = rowOf(left)[spec.sort!], b = rowOf(right)[spec.sort!], order = compareTableCells(a, b);
    return spec.descending && a != null && b != null ? -order : order;
  });
}
export function queryTableRows(rows: Record<string, unknown>[], columns: string[], query: TableQuery) {
  return queryTableItems(rows, columns, query, row => row);
}
