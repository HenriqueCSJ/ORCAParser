import { getPropertyTableQuery } from "../api";
import type { PropertyCatalog, PropertyTableDescriptor, PropertyTableQueryPage, TableQuery } from "../api";
import { normalizeTableQuery, emptyTableQuery, queryTableItems } from "./tableGridModel";
import { markWorkbenchSnapshot } from "./snapshotMemo";

export type TablePageSource = Pick<TableQuerySource, "catalog" | "signal" | "page" | "complete"> & {refresh?: () => void};
export type CompleteTableData = Pick<PropertyTableQueryPage,
  "revision" | "table" | "query" | "total_rows" | "matched_rows" | "rows" | "source_rows">;
const active = (signal: AbortSignal) => {if (signal.aborted) throw new DOMException("Table loading was cancelled.", "AbortError");};
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
export function sameTableDescriptor(a: PropertyTableDescriptor, b: PropertyTableDescriptor) {
  return a && b && a.id === b.id && a.propertyKey === b.propertyKey && a.path === b.path
    && a.row_count === b.row_count && a.all_rows_are_objects === b.all_rows_are_objects
    && same(a.columns, b.columns) && same(a.segments, b.segments)
    && a.block?.key === b.block?.key && a.block?.title === b.block?.title && same(a.block?.segments, b.block?.segments);
}

/** One job activation owns pending requests and a small page cache. Page data
 * never enters partial scientific property sections. Full tables load only for
 * explicit All/profile/export actions. No cross-job cache is retained here.
 */
export class TableQuerySource {
  private pending = new Map<string, Promise<PropertyTableQueryPage>>();
  private cache = new Map<string, PropertyTableQueryPage>();
  private records = 0;
  private localQueries = new Map<string, {array: unknown[]; entries: Array<{row: Record<string, unknown>; position: number}>}>();
  private localPositions = 0;
  constructor(readonly catalog: PropertyCatalog, readonly signal: AbortSignal, private load = getPropertyTableQuery,
    private loadedProperties?: () => Record<string, unknown>, private loadedTable?: (table: PropertyTableDescriptor) => unknown[] | undefined) {
    signal.addEventListener("abort", () => {
      this.cache.clear(); this.localQueries.clear(); this.records = 0; this.localPositions = 0;
      this.loadedProperties = undefined;
      this.loadedTable = undefined;
    }, {once: true});
  }

  private localPage(descriptor: PropertyTableDescriptor, spec: TableQuery, offset: number, limit: number) {
    const properties = this.loadedProperties?.();
    let array: unknown = this.loadedTable?.(descriptor);
    if (array === undefined) {
      if (!properties || !Object.prototype.hasOwnProperty.call(properties, descriptor.propertyKey)) return undefined;
      array = properties[descriptor.propertyKey];
      for (const segment of descriptor.segments) array = (array as Record<string, unknown>)?.[segment];
    }
    if (!Array.isArray(array)) throw new Error("The complete section does not match its table catalog.");
    const raw = array;
    const objectRow = (row: unknown): row is Record<string, unknown> => row !== null && typeof row === "object" && !Array.isArray(row);
    let rows: Record<string, unknown>[], positions: number[], matched: number;
    if (!spec.text && spec.sort === null && descriptor.all_rows_are_objects) {
      if (raw.length !== descriptor.row_count) throw new Error("The complete section does not match its table catalog.");
      rows = raw.slice(offset, offset + limit) as Record<string, unknown>[];
      if (!rows.every(objectRow)) throw new Error("The complete section contains invalid table records.");
      positions = rows.map((_, index) => offset + index); matched = descriptor.row_count;
    } else {
      const key = JSON.stringify([descriptor.id, spec]);
      let cached = this.localQueries.get(key);
      if (cached && cached.array !== raw) {
        this.localPositions -= cached.entries.length; this.localQueries.delete(key); cached = undefined;
      }
      if (!cached) {
        const entries = raw.flatMap((row, position) => objectRow(row) ? [{row, position}] : []);
        if (entries.length !== descriptor.row_count) throw new Error("The complete section does not match its table catalog.");
        cached = {array: raw, entries: queryTableItems(entries, descriptor.columns, spec, item => item.row)};
        if (cached.entries.length <= 250000) {
          while (this.localQueries.size && (this.localQueries.size >= 8 || this.localPositions + cached.entries.length > 250000)) {
            const first = this.localQueries.keys().next().value!;
            this.localPositions -= this.localQueries.get(first)!.entries.length; this.localQueries.delete(first);
          }
          this.localQueries.set(key, cached); this.localPositions += cached.entries.length;
        }
      } else {this.localQueries.delete(key); this.localQueries.set(key, cached);}
      matched = cached.entries.length;
      const selected = cached.entries.slice(offset, offset + limit);
      rows = selected.map(entry => entry.row); positions = selected.map(entry => entry.position);
    }
    return {schema: "orca-workbench/property-table-query.v1" as const, revision: this.catalog.revision,
      table: descriptor, query: {schema: "orca-workbench/table-query.v1" as const, ...spec}, offset, limit,
      total_rows: descriptor.row_count, matched_rows: matched, rows, source_rows: positions};
  }

  async page(tableId: string, query: TableQuery = emptyTableQuery, offset = 0, limit = 50) {
    active(this.signal);
    const descriptor = this.catalog.tables.find(table => table.id === tableId), spec = normalizeTableQuery(query);
    if (!descriptor || !Number.isInteger(offset) || offset < 0 || !Number.isInteger(limit) || limit < 1 || limit > 10000
      || spec.text.length > 1000 || (spec.sort !== null && !descriptor.columns.includes(spec.sort)) || (spec.descending && spec.sort === null)) {
      throw new Error("Invalid table query.");
    }
    // A previously opened scientific view already owns the complete section.
    // Reuse those exact records instead of downloading/decoding them again.
    const local = this.localPage(descriptor, spec, offset, limit);
    if (local) return local;
    const key = JSON.stringify([tableId, spec.text, spec.sort, spec.descending, offset, limit]);
    const cached = this.cache.get(key);
    if (cached) {this.cache.delete(key); this.cache.set(key, cached); return cached;}
    let pending = this.pending.get(key);
    if (!pending) {
      const controller = new AbortController(), abort = () => controller.abort();
      this.signal.addEventListener("abort", abort, {once: true});
      const timeout = setTimeout(abort, 120000);
      pending = Promise.resolve().then(() => {active(this.signal); return this.load(this.catalog.job.id, this.catalog.revision,
        tableId, spec, offset, limit, controller.signal);}).then(page => {
        active(this.signal);
        if (controller.signal.aborted) throw new Error("Loading table data timed out. Try again.");
        if (page.schema !== "orca-workbench/property-table-query.v1" || page.revision !== this.catalog.revision
          || !sameTableDescriptor(page.table, descriptor) || page.query?.schema !== "orca-workbench/table-query.v1"
          || page.query.text !== spec.text || page.query.sort !== spec.sort || page.query.descending !== spec.descending
          || page.offset !== offset || page.limit !== limit || page.total_rows !== descriptor.row_count
          || !Number.isInteger(page.matched_rows) || page.matched_rows < 0 || page.matched_rows > descriptor.row_count
          || !Array.isArray(page.rows) || page.rows.length !== Math.max(0, Math.min(limit, page.matched_rows - offset))
          || !Array.isArray(page.source_rows) || page.source_rows.length !== page.rows.length
          || page.rows.some(row => row === null || typeof row !== "object" || Array.isArray(row))
          || page.source_rows.some(position => !Number.isInteger(position) || position < 0)
          || (descriptor.all_rows_are_objects && page.source_rows.some(position => position >= descriptor.row_count))
          || new Set(page.source_rows).size !== page.source_rows.length) throw new Error("Table data does not match the selected result and query.");
        markWorkbenchSnapshot(page); markWorkbenchSnapshot(page.rows);
        if (limit <= 500) {
          while (this.cache.size && (this.cache.size >= 4 || this.records + page.rows.length > 2000)) {
            const first = this.cache.keys().next().value!;
            this.records -= this.cache.get(first)!.rows.length; this.cache.delete(first);
          }
          this.cache.set(key, page); this.records += page.rows.length;
        }
        return page;
      }).catch(error => {
        if (controller.signal.aborted && !this.signal.aborted) throw new Error("Loading table data timed out. Try again.");
        throw error;
      }).finally(() => {
        clearTimeout(timeout); this.signal.removeEventListener("abort", abort); this.pending.delete(key);
      });
      this.pending.set(key, pending);
    }
    return pending;
  }

  async complete(tableId: string, query: TableQuery = emptyTableQuery, observer?: AbortSignal): Promise<CompleteTableData> {
    if (observer) active(observer);
    const first = await this.page(tableId, query, 0, 2000);
    const rows = [...first.rows], sourceRows = [...first.source_rows], seen = new Set(sourceRows);
    for (let offset = rows.length; offset < first.matched_rows;) {
      active(this.signal);
      if (observer) active(observer);
      const next = await this.page(tableId, query, offset, 2000);
      if (next.matched_rows !== first.matched_rows || next.source_rows.some(position => seen.has(position))) {
        throw new Error("Table pages do not belong to one complete result.");
      }
      next.source_rows.forEach(position => seen.add(position)); rows.push(...next.rows); sourceRows.push(...next.source_rows);
      offset += next.rows.length;
    }
    active(this.signal);
    if (observer) active(observer);
    // An assembled result is not a transport page with a misleading limit.
    return {revision: first.revision, table: first.table, query: first.query,
      total_rows: first.total_rows, matched_rows: first.matched_rows, rows, source_rows: sourceRows};
  }
}

export function withTableErrors(source: TableQuerySource, onError: (error: unknown) => void, refresh?: () => void): TablePageSource {
  const guard = <T,>(pending: Promise<T>) => pending.catch(error => {onError(error); throw error;});
  return {catalog: source.catalog, signal: source.signal, refresh,
    page: (...args) => guard(source.page(...args)), complete: (...args) => guard(source.complete(...args))};
}
