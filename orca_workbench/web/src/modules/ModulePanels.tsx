import { useEffect, useMemo, useRef, useState } from "react";
import type { TablePageSource } from "../workbenchModules/tableQuerySource";
import { emptyTableQuery, normalizeTableQuery, queryTableRows } from "../workbenchModules/tableGridModel";
import { useTablePage } from "../workbenchModules/useTablePage";
import { WorkbenchHttpError } from "../api";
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
  defer = false,
  children
}: {
  title: string;
  summary: string;
  defer?: boolean;
  children: ReactNode;
}) {
  return (
    <DeferredDetails className="module-audit-details" defer={defer} summary={
      <summary className="module-audit-summary" title={summary}>
        <span>
          <strong>{title}</strong>
        </span>
        <em>open</em>
      </summary>
    }>
      <div className="module-audit-stack">
        {children}
      </div>
    </DeferredDetails>
  );
}

export function DeferredDetails({ className, summary, open = false, defer = true, children }: {
  className: string;
  summary: ReactNode;
  open?: boolean;
  defer?: boolean;
  children: ReactNode;
}) {
  const [hasOpened, setHasOpened] = useState(open);
  return (
    <details className={className} open={open} onToggle={defer && !hasOpened ? event => {
      if (event.target === event.currentTarget && event.currentTarget.open) setHasOpened(true);
    } : undefined}>
      {summary}
      {(!defer || open || hasOpened) && children}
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

export function TablePreview({ table, maxRows, defaultColumns, onRowSelect, isRowSelected, selectionLabel = "Select", rowKey, renderCell, columnLabels = {}, source }: {
  table: TableDataset;
  source?: TablePageSource;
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
  const spec = normalizeTableQuery({text: query, sort: sort?.column ?? null, descending: sort?.descending ?? false});
  const requestLimit = rowLimit === "all" ? 10000 : Math.max(rowLimit, 1);
  const remote = useTablePage(source, table.id, spec, page * requestLimit, requestLimit, rowLimit === "all");
  const sorted = useMemo(() => source ? [] : queryTableRows(table.rows, table.columns, spec),
    [source, table.rows, table.columns, spec.text, spec.sort, spec.descending]);
  const matchingRows = source ? remote.data?.matched_rows ?? 0 : sorted.length;
  const totalRows = source ? source.catalog.tables.find(item => item.id === table.id)?.row_count ?? 0 : table.rows.length;
  const limit = rowLimit === "all" ? Math.max(matchingRows, 1) : requestLimit;
  const pageCount = Math.max(1, Math.ceil(matchingRows / limit));
  const currentPage = Math.min(page, pageCount - 1);
  const visibleRows = source ? remote.data?.rows ?? [] : sorted.slice(currentPage * limit, (currentPage + 1) * limit);
  const exportKey = JSON.stringify([table.id, spec, selectedColumns]);
  const exportOwner = useMemo(() => ({controller: null as AbortController | null}), [source, exportKey]);
  const currentExportOwner = useRef(exportOwner); currentExportOwner.current = exportOwner;
  const [exportState, setExportState] = useState<{owner: typeof exportOwner; busy: boolean; error?: string; conflict?: boolean} | null>(null);
  useEffect(() => () => exportOwner.controller?.abort(), [exportOwner]);
  const exporting = exportState?.owner === exportOwner && exportState.busy;
  const exportError = exportState?.owner === exportOwner ? exportState.error : undefined;
  async function exportRows(filtered: boolean) {
    const filename = `${safeFileName(table.title)}${filtered ? "-filtered" : ""}.csv`;
    const wantedColumns = filtered ? selectedColumns : table.columns;
    if (!source) {downloadCsv(filename, filtered ? sorted : table.rows, wantedColumns); return;}
    exportOwner.controller?.abort();
    const controller = new AbortController(); exportOwner.controller = controller;
    const ownsExport = () => currentExportOwner.current === exportOwner && exportOwner.controller === controller
      && !source.signal.aborted && !controller.signal.aborted;
    setExportState({owner: exportOwner, busy: true});
    try {
      const complete = await source.complete(table.id, filtered ? spec : emptyTableQuery, controller.signal);
      if (ownsExport()) {downloadCsv(filename, complete.rows, wantedColumns); setExportState({owner: exportOwner, busy: false});}
    } catch (error) {
      if (ownsExport()) setExportState({owner: exportOwner, busy: false, error: error instanceof Error ? error.message : String(error),
        conflict: error instanceof WorkbenchHttpError && error.status === 409});
    }
  }
  const choices = Array.from(new Set([maxRows, 25, 50, 100, 250, 500])).filter(n => n > 0).sort((a,b) => a-b);
  return <WorkbenchPanel className="table-preview" data-table-id={table.id} data-state={remote.error ? "error" : remote.busy ? "loading" : "ready"} aria-busy={remote.busy}>
    <div className="canvas-toolbar"><h3>{table.title}</h3><div className="table-preview-actions">
      <label>Search <input value={query} onChange={e => { setQuery(e.target.value); setPage(0); }} aria-label={`Search ${table.title}`} placeholder="Find a value" /></label>
      <label>Rows <select aria-label={`Rows shown for ${table.title}`} value={rowLimit} onChange={e => { setRowLimit(e.target.value === "all" ? "all" : Number(e.target.value)); setPage(0); }}>
        {choices.map(n => <option key={n} value={n}>{n}</option>)}<option value="all">All {matchingRows}</option>
      </select></label>
      <details className="table-column-picker"><summary>Columns {selectedColumns.length}/{table.columns.length}</summary><div>
        <button type="button" onClick={() => setColumns(table.columns)}>Show all columns</button>
        {table.columns.map(column => <label key={column} title={column}><input type="checkbox" checked={columns.includes(column)} onChange={e => setColumns(current => e.target.checked ? [...current,column] : current.filter(c => c !== column))} />{heading(column)}</label>)}
      </div></details>
      <button type="button" disabled={exporting || remote.busy || Boolean(remote.error)} onClick={() => void exportRows(false)}>Export table</button>
      {(query || sort || selectedColumns.length !== table.columns.length) && <button type="button" disabled={!selectedColumns.length || exporting || remote.busy || Boolean(remote.error)} onClick={() => void exportRows(true)}>Export filtered CSV</button>}
    </div></div>
    {remote.busy && <p role="status">Loading table data…</p>}
    {remote.error && <div><p role="alert">{remote.error}</p><button type="button" onClick={remote.retry}>Retry table data</button></div>}
    {exporting && <p role="status">Preparing the complete table export…</p>}
    {exportError && <div><p role="alert">{exportError}</p>{exportState?.conflict && source?.refresh
      && <button type="button" onClick={source.refresh}>Reload results</button>}</div>}
    {!selectedColumns.length && <p className="quiet-text">Select at least one column to inspect or export this filtered view.</p>}
    <div className="mini-table-wrap" tabIndex={0} role="region" aria-label={`${table.title} data`}>
      <table className="mini-table"><caption className="sr-only">{table.title}</caption><thead><tr>{onRowSelect && <th scope="col">Selection</th>}{selectedColumns.map(column => <th scope="col" key={column} title={column} aria-sort={sort?.column === column ? sort.descending ? "descending" : "ascending" : "none"}><button type="button" className="table-sort-button" onClick={() => { setSort(current => current?.column === column ? current.descending ? null : { column, descending: true } : { column, descending: false }); setPage(0); }} aria-label={`Sort ${table.title} by ${heading(column)}`}>{heading(column)}{sort?.column === column ? sort.descending ? " ↓" : " ↑" : ""}</button></th>)}</tr></thead>
        <tbody>{visibleRows.map((row,index) => <tr key={rowKey?.(row, currentPage * limit + index) ?? `${table.id}-${currentPage * limit + index}`} data-source-row={remote.data?.source_rows[index]} data-selected={isRowSelected?.(row) ? "true" : undefined}>{onRowSelect && <td><button type="button" aria-pressed={isRowSelected?.(row) ?? false} onClick={() => onRowSelect(row)}>{selectionLabel}</button></td>}{selectedColumns.map(column => {
          const value = row[column];
          const full = value === null || value === undefined ? "Not reported" : typeof value === "object" ? JSON.stringify(value) : String(value);
          return <td key={column} title={full} className={typeof value === "number" ? "numeric-cell" : undefined}>{renderCell ? renderCell(value, column, row) : typeof value === "object" && value !== null ? <details><summary>{shortValue(value)}</summary><pre>{full}</pre></details> : full}</td>;
        })}</tr>)}</tbody>
      </table>
    </div>
    <p className="quiet-text table-note">Showing {visibleRows.length} of {matchingRows} matching rows ({totalRows} total), {selectedColumns.length} of {table.columns.length} columns. Export table includes all rows and columns.</p>
    {pageCount > 1 && <div className="table-preview-actions" role="group" aria-label={`Pages for ${table.title}`}><button type="button" disabled={remote.busy || currentPage === 0} onClick={() => setPage(0)}>First page</button><button type="button" disabled={remote.busy || currentPage === 0} onClick={() => setPage(currentPage - 1)}>Previous page</button><span>Page {currentPage + 1} of {pageCount}</span><button type="button" disabled={remote.busy || currentPage === pageCount - 1} onClick={() => setPage(currentPage + 1)}>Next page</button><button type="button" disabled={remote.busy || currentPage === pageCount - 1} onClick={() => setPage(pageCount - 1)}>Last page</button></div>}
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
