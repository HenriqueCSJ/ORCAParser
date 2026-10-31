import { useEffect, useMemo, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { WorkbenchPanel } from "./WorkbenchUi";
import { buildModuleEvidenceReadiness } from "../workbenchModules/pluginArchitecture";
import type { TableDataset, WorkbenchModuleContext, WorkbenchModulePlugin } from "../workbenchModules/types";
import {
  buildJsonPreview,
  collectColumns,
  downloadCsv,
  formatPropertyTitle,
  isPlainObject,
  safeFileName,
  shortValue
} from "./workbenchShared";

export function ModuleAuditDrawer({
  title,
  summary,
  children
}: {
  title: string;
  summary: string;
  children: ReactNode;
}) {
  return (
    <details className="module-audit-details">
      <summary className="module-audit-summary" title={summary}>
        <span>
          <strong>{title}</strong>
        </span>
        <em>open</em>
      </summary>
      <div className="module-audit-stack">
        {children}
      </div>
    </details>
  );
}

export function DomainEmpty({ title, body, fallback }: { title: string; body: string; fallback?: ReactNode }) {
  return (
    <div className="domain-empty">
      <div>
        <p className="eyebrow">No dedicated view</p>
        <h3>{title}</h3>
        <p>{body}</p>
      </div>
      {fallback}
    </div>
  );
}

export function TablePreview({ table, maxRows, defaultColumns, onRowSelect, isRowSelected, selectionLabel = "Select", rowKey, renderCell, columnLabels = {} }: {
  table: TableDataset;
  maxRows: number;
  defaultColumns?: string[];
  onRowSelect?: (row: Record<string, unknown>) => void;
  isRowSelected?: (row: Record<string, unknown>) => boolean;
  selectionLabel?: string;
  rowKey?: (row: Record<string, unknown>, index: number) => string;
  renderCell?: (value: unknown, column: string, row: Record<string, unknown>) => ReactNode;
  columnLabels?: Record<string, string>;
}) {
  const [rowLimit, setRowLimit] = useState<number | "all">(maxRows);
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState<{ column: string; descending: boolean } | null>(null);
  const initialColumns = () => defaultColumns ? table.columns.filter(column => defaultColumns.includes(column)) : table.columns;
  const [columns, setColumns] = useState<string[]>(initialColumns);
  useEffect(() => { setRowLimit(maxRows); setQuery(""); setPage(0); setSort(null); setColumns(initialColumns()); }, [maxRows, table.id]);
  const heading = (column: string) => columnLabels[column] ?? column.replace(/_/g, " ").replace(/^./, char => char.toUpperCase());
  const selectedColumns = table.columns.filter(column => columns.includes(column));
  const filtered = useMemo(() => {
    const term = query.trim().toLowerCase();
    return term ? table.rows.filter(row => table.columns.some(key => {
      const value = row[key];
      return (value !== null && typeof value === "object" ? JSON.stringify(value) : String(value ?? "")).toLowerCase().includes(term);
    })) : table.rows;
  }, [table.rows, table.columns, query]);
  const sorted = useMemo(() => sort ? filtered.slice().sort((left, right) => {
    const a = left[sort.column], b = right[sort.column];
    if (a === null || a === undefined) return b === null || b === undefined ? 0 : 1;
    if (b === null || b === undefined) return -1;
    const comparison = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b), undefined, { numeric: true });
    return sort.descending ? -comparison : comparison;
  }) : filtered, [filtered, sort]);
  const limit = rowLimit === "all" ? Math.max(sorted.length, 1) : Math.max(rowLimit, 1);
  const pageCount = Math.max(1, Math.ceil(sorted.length / limit));
  const currentPage = Math.min(page, pageCount - 1);
  const visibleRows = sorted.slice(currentPage * limit, (currentPage + 1) * limit);
  const choices = Array.from(new Set([maxRows, 25, 50, 100, 250, 500])).filter(n => n > 0).sort((a,b) => a-b);
  return <WorkbenchPanel className="table-preview">
    <div className="canvas-toolbar"><h3>{table.title}</h3><div className="table-preview-actions">
      <label>Search <input value={query} onChange={e => { setQuery(e.target.value); setPage(0); }} aria-label={`Search ${table.title}`} placeholder="Find a value" /></label>
      <label>Rows <select aria-label={`Rows shown for ${table.title}`} value={rowLimit} onChange={e => { setRowLimit(e.target.value === "all" ? "all" : Number(e.target.value)); setPage(0); }}>
        {choices.map(n => <option key={n} value={n}>{n}</option>)}<option value="all">All {filtered.length}</option>
      </select></label>
      <details className="table-column-picker"><summary>Columns {selectedColumns.length}/{table.columns.length}</summary><div>
        <button type="button" onClick={() => setColumns(table.columns)}>Show all columns</button>
        {table.columns.map(column => <label key={column} title={column}><input type="checkbox" checked={columns.includes(column)} onChange={e => setColumns(current => e.target.checked ? [...current,column] : current.filter(c => c !== column))} />{heading(column)}</label>)}
      </div></details>
      <button type="button" onClick={() => downloadCsv(`${safeFileName(table.title)}.csv`, table.rows, table.columns)}>Export table</button>
      {(query || sort || selectedColumns.length !== table.columns.length) && <button type="button" disabled={!selectedColumns.length} onClick={() => downloadCsv(`${safeFileName(table.title)}-filtered.csv`, sorted, selectedColumns)}>Export filtered CSV</button>}
    </div></div>
    {!selectedColumns.length && <p className="quiet-text">Select at least one column to inspect or export this filtered view.</p>}
    <div className="mini-table-wrap" tabIndex={0} role="region" aria-label={`${table.title} data`}>
      <table className="mini-table"><caption className="sr-only">{table.title}</caption><thead><tr>{onRowSelect && <th scope="col">Selection</th>}{selectedColumns.map(column => <th scope="col" key={column} title={column} aria-sort={sort?.column === column ? sort.descending ? "descending" : "ascending" : "none"}><button type="button" className="table-sort-button" onClick={() => { setSort(current => current?.column === column ? current.descending ? null : { column, descending: true } : { column, descending: false }); setPage(0); }} aria-label={`Sort ${table.title} by ${heading(column)}`}>{heading(column)}{sort?.column === column ? sort.descending ? " ↓" : " ↑" : ""}</button></th>)}</tr></thead>
        <tbody>{visibleRows.map((row,index) => <tr key={rowKey?.(row, currentPage * limit + index) ?? `${table.id}-${currentPage * limit + index}`} data-selected={isRowSelected?.(row) ? "true" : undefined}>{onRowSelect && <td><button type="button" aria-pressed={isRowSelected?.(row) ?? false} onClick={() => onRowSelect(row)}>{selectionLabel}</button></td>}{selectedColumns.map(column => {
          const value = row[column];
          const full = value === null || value === undefined ? "Not reported" : typeof value === "object" ? JSON.stringify(value) : String(value);
          return <td key={column} title={full} className={typeof value === "number" ? "numeric-cell" : undefined}>{renderCell ? renderCell(value, column, row) : typeof value === "object" && value !== null ? <details><summary>{shortValue(value)}</summary><pre>{full}</pre></details> : full}</td>;
        })}</tr>)}</tbody>
      </table>
    </div>
    <p className="quiet-text table-note">Showing {visibleRows.length} of {filtered.length} matching rows ({table.rows.length} total), {selectedColumns.length} of {table.columns.length} columns. Export table includes all rows and columns.</p>
    {pageCount > 1 && <div className="table-preview-actions" role="group" aria-label={`Pages for ${table.title}`}><button type="button" disabled={currentPage === 0} onClick={() => setPage(0)}>First page</button><button type="button" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}>Previous page</button><span>Page {currentPage + 1} of {pageCount}</span><button type="button" disabled={currentPage === pageCount - 1} onClick={() => setPage(currentPage + 1)}>Next page</button><button type="button" disabled={currentPage === pageCount - 1} onClick={() => setPage(pageCount - 1)}>Last page</button></div>}
  </WorkbenchPanel>;
}

export function Metric({ label, value, tone = "neutral" }: { label: string; value: number; tone?: "neutral" | "ok" | "warn" | "bad" }) {
  return (
    <div className={`metric ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export function StatusPill({ status }: { status: string }) {
  return <span className={`status-pill ${status}`}>{status}</span>;
}

export function SummaryField({ label, value }: { label: string; value: string | number | boolean | null | undefined }) {
  return (
    <div className="summary-field">
      <span>{label}</span>
      <strong>{value === null || value === undefined || value === "" ? "N/A" : String(value)}</strong>
    </div>
  );
}

export function ActiveModuleContractPanel({ plugin }: { plugin: WorkbenchModulePlugin; context: WorkbenchModuleContext }) {
  return <details className="module-context-details">
    <summary>Method context and references</summary>
    <p>{plugin.presentation.scientistCaution}</p>
    <p>{plugin.scientificContract}</p>
    <ul>{plugin.researchSources.map(source => <li key={source}>{/^https?:/.test(source) ? <a href={source} target="_blank" rel="noreferrer">{source}</a> : source}</li>)}</ul>
  </details>;
}

export function PropertyDataPane({ title, value }: { title: string; value: unknown }) {
  return (
    <section className="property-pane">
      <div className="canvas-toolbar">
        <div>
          <p className="eyebrow">Parsed block</p>
          <h3>{title}</h3>
        </div>
        <span>{describeValue(value)}</span>
      </div>
      {renderValueSummary(value)}
      <details className="json-details">
        <summary>Show structured JSON</summary>
        <JsonPreviewBlock value={value} className="text-panel compact-json" maxChars={120000} />
      </details>
    </section>
  );
}

export function JsonPreviewBlock({
  value,
  className,
  maxChars = 250000
}: {
  value: unknown;
  className: string;
  maxChars?: number;
}) {
  const preview = useMemo(() => buildJsonPreview(value, maxChars), [maxChars, value]);
  return (
    <>
      {preview.truncated && (
        <p className="quiet-text json-preview-note">
          Preview clipped to {preview.text.length.toLocaleString()} of {preview.fullLength.toLocaleString()} characters. Use JSON export for the complete payload.
        </p>
      )}
      <pre className={className}>{preview.text}</pre>
    </>
  );
}

function renderValueSummary(value: unknown) {
  if (Array.isArray(value)) {
    return renderArraySummary(value);
  }
  if (isPlainObject(value)) {
    return renderObjectSummary(value);
  }
  return (
    <div className="property-summary-grid">
      <SummaryField label="Value" value={shortValue(value)} />
    </div>
  );
}

function renderObjectSummary(value: Record<string, unknown>) {
  const entries = Object.entries(value);
  const tableBlocks = entries
    .filter(([, nested]) => Array.isArray(nested) && nested.some((row) => isPlainObject(row)))
    .slice(0, 3);
  return (
    <div className="property-summary-stack">
      <div className="property-summary-grid">
        {entries.slice(0, 18).map(([key, nested]) => (
          <SummaryField key={key} label={key} value={shortValue(nested)} />
        ))}
      </div>
      {tableBlocks.map(([key, nested]) => (
        <section className="nested-table-section" key={key}>
          <h4>{formatPropertyTitle(key)}</h4>
          {renderArraySummary(nested as unknown[])}
        </section>
      ))}
    </div>
  );
}

function renderArraySummary(value: unknown[]) {
  if (value.length === 0) {
    return <div className="empty-state small">Empty array.</div>;
  }
  const objectRows = value.filter((item) => isPlainObject(item)) as Record<string, unknown>[];
  if (objectRows.length > 0) {
    const columns = collectColumns(objectRows).slice(0, 8);
    return (
      <div className="mini-table-wrap">
        <table className="mini-table">
          <thead>
            <tr>
              {columns.map((column) => <th key={column}>{column}</th>)}
            </tr>
          </thead>
          <tbody>
            {objectRows.slice(0, 14).map((row, index) => (
              <tr key={`${index}-${columns.join("-")}`}>
                {columns.map((column) => <td key={column}>{shortValue(row[column])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
        {value.length > 14 && <p className="quiet-text">Showing 14 of {value.length} rows.</p>}
      </div>
    );
  }
  return (
    <div className="property-summary-grid">
      {value.slice(0, 18).map((item, index) => (
        <SummaryField key={index} label={`Item ${index + 1}`} value={shortValue(item)} />
      ))}
    </div>
  );
}

function describeValue(value: unknown) {
  if (Array.isArray(value)) {
    return `${value.length} row${value.length === 1 ? "" : "s"}`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    return `${keys.length} field${keys.length === 1 ? "" : "s"}`;
  }
  if (value === null || value === undefined || value === "") {
    return "empty";
  }
  return typeof value;
}
