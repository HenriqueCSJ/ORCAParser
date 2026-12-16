import type { PropertyTableBlock } from "../api";
import type { TableDataset } from "./types";
import { collectColumns, formatPropertyTitle, isPlainObject } from "../modules/workbenchShared";

export type NamedBlockRoot = {value: Record<string, unknown> & {key: string; title: string};
  propertyKey: string; segments: string[]; ancestors: Set<object>};

export function isNamedTableBlock(value: Record<string, unknown>): value is NamedBlockRoot["value"] {
  return typeof value.key === "string" && Boolean(value.key.trim())
    && typeof value.title === "string" && Boolean(value.title.trim());
}

export function tableBlockTitle(propertyKey: string, segments: string[], block?: PropertyTableBlock) {
  return block
    ? [formatPropertyTitle(propertyKey), block.title, ...segments.slice(block.segments.length).map(formatPropertyTitle)].join(" / ")
    : [propertyKey, ...segments].map(formatPropertyTitle).join(" / ");
}

/** Generic {key,title,...tables} bundles; append after legacy tables so their
 * IDs stay stable. A row's scalar/vector metadata is not another data table.
 */
export function appendNamedBlockTables(roots: NamedBlockRoot[], tables: TableDataset[]) {
  function walk(value: unknown, propertyKey: string, segments: string[], ancestors: Set<object>, block?: PropertyTableBlock) {
    if (!(Array.isArray(value) || isPlainObject(value)) || ancestors.has(value)) return;
    const nextAncestors = new Set(ancestors).add(value);
    if (Array.isArray(value)) {
      const rows: Record<string, unknown>[] = [], sourceRows: number[] = [], children: NamedBlockRoot[] = [];
      value.forEach((row, index) => {
        if (!isPlainObject(row)) return;
        rows.push(row); sourceRows.push(index);
        if (isNamedTableBlock(row)) children.push({value: row, propertyKey, segments: [...segments, String(index)], ancestors: nextAncestors});
      });
      if (block) {
        const columns = collectColumns(rows);
        if (rows.length && columns.length) {
          const path = [propertyKey, ...segments].join(".");
          tables.push({id: `${propertyKey}:${path}:${tables.length}`, propertyKey, path, block,
            title: tableBlockTitle(propertyKey, segments, block), rows, columns,
            sourceRows});
        }
      }
      children.forEach(child => visit(child));
      return;
    }
    for (const [key, nested] of Object.entries(value)) walk(nested, propertyKey, [...segments, key], nextAncestors, block);
  }
  function visit(root: NamedBlockRoot) {
    walk(root.value, root.propertyKey, root.segments, root.ancestors,
      {key: root.value.key, title: root.value.title, segments: root.segments});
  }
  roots.forEach(visit);
}
