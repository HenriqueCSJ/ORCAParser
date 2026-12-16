import { DomainEmpty } from "./ModulePanels";
import { BinaryInspector } from "./BinaryInspector";
import type { PropertyCatalog } from "../api";
import type { TablePageSource } from "../workbenchModules/tableQuerySource";
import { tableBlockTitle } from "../workbenchModules/tableBlocks";
import { emptyTableQuery } from "../workbenchModules/tableGridModel";
import { useTablePage } from "../workbenchModules/useTablePage";
import { TablePreview } from "./ModulePanels";
import { ReactNode, useEffect, useMemo, useState } from "react";
import type { ExportOptions, PropertiesResponse, ProvenanceResponse, SnapshotResponse, WorkbenchJob } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import type {
  ExportAssetRow,
  ProvenanceAuditProtocolManifest,
  ProvenanceAuditStatus,
  ProvenanceAuditStep,
  ProvenanceRecordRow,
  RawPathHighlight,
  RawPayloadProtocolManifest,
  RawSectionSummary,
  RawShapeSummary,
  TableColumnProfile,
  TableColumnRole,
  TableFamilySummary,
  TableReuseProtocolManifest,
  WorkspaceView
} from "../workbenchDomain";
import { ANGSTROM } from "./workbenchUnits";

export function DomainWorkspace({
  view,
  properties,
  visibleKeys,
  focusedProperty,
  onFocusProperty,
  tables
}: {
  view: WorkspaceView;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  focusedProperty: string;
  onFocusProperty: (key: string) => void;
  tables: TableDataset[];
}) {
  const matchingKeys = visibleKeys.filter((key) => keyMatchesView(key, view));
  const keys = matchingKeys.length ? matchingKeys : visibleKeys;
  const activeKey = keys.includes(focusedProperty) ? focusedProperty : keys[0] ?? "";
  const activeValue = properties && activeKey ? properties.properties[activeKey] : null;
  const domainTables = tables.filter((table) => keyMatchesView(table.propertyKey, view));
  return (
    <div className="domain-workspace">
      <nav className="domain-property-list" aria-label={`${formatPropertyTitle(view)} parsed properties`}>
        {keys.map((key) => (
          <button
            type="button"
            key={key}
            className={key === activeKey ? "property-card active" : "property-card"}
            onClick={() => onFocusProperty(key)}
          >
            <strong>{formatPropertyTitle(key)}</strong>
            <span>{properties ? describeValue(properties.properties[key]) : ""}</span>
            <small>{properties ? previewValue(properties.properties[key]) : ""}</small>
          </button>
        ))}
      </nav>
      <section className="domain-main">
        {activeKey && activeValue !== null ? (
          <PropertyDataPane title={formatPropertyTitle(activeKey)} value={activeValue} />
        ) : (
          <DomainEmpty title="No selected data" body="Select one or more parsed properties in the right inspector." />
        )}
        {domainTables.length > 0 && <TablePreview table={domainTables[0]} maxRows={10} />}
      </section>
    </div>
  );
}

type LibraryTable = TableDataset & {rowCount?: number};
const tableRowCount = (table: LibraryTable) => table.rowCount ?? table.rows.length;

export function TablesWorkspace({tables, catalog, visibleKeys = [], source}: {
  tables: TableDataset[]; catalog?: PropertyCatalog; visibleKeys?: string[]; source?: TablePageSource;
}) {
  const library = useMemo<LibraryTable[]>(() => source && catalog
    ? catalog.tables.filter(table => visibleKeys.includes(table.propertyKey)).map(table => ({
      id: table.id, propertyKey: table.propertyKey, path: table.path, columns: table.columns, rows: [],
      title: tableBlockTitle(table.propertyKey, table.segments, table.block), block: table.block, rowCount: table.row_count
    })) : tables, [tables, catalog, visibleKeys, source]);
  const [activeTableId, setActiveTableId] = useState("");
  const activeTable = library.find(table => table.id === activeTableId) ?? library[0] ?? null;
  if (!activeTable) return <DomainEmpty title="No table-like parsed data" body="Select properties that contain row data, such as geometries, populations, spectra, states, or orbital tables." />;
  return <div className="tables-workspace" data-source-mode={source ? "paged" : "complete"}>
    <nav className="dataset-list" aria-label="Available parsed tables">
      {library.map(table => <button type="button" key={table.id}
        className={table.id === activeTable.id ? "dataset-card active" : "dataset-card"} onClick={() => setActiveTableId(table.id)}>
        <strong>{table.title}</strong><span>{tableRowCount(table)} row(s), {table.columns.length} column(s)</span>
        <small>{classifyTableFamily(table)} / {table.path}</small>
      </button>)}
    </nav>
    <section className="table-canvas">
      <TablePreview key={activeTable.id} table={activeTable} maxRows={50} source={source} />
      <TableDetails key={`${activeTable.id}-details`} activeTable={activeTable} tables={library} source={source} onSelect={setActiveTableId} />
    </section>
  </div>;
}

function TableDetails({activeTable, tables, source, onSelect}: {
  activeTable: TableDataset; tables: LibraryTable[]; source?: TablePageSource; onSelect: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  return <details className="module-context-details" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Table structure and source details</summary>
    {open && <CompleteTableDetails activeTable={activeTable} tables={tables} source={source} onSelect={onSelect} />}
  </details>;
}
function CompleteTableDetails({activeTable: metadata, tables, source, onSelect}: {
  activeTable: TableDataset; tables: LibraryTable[]; source?: TablePageSource; onSelect: (id: string) => void;
}) {
  const loaded = useTablePage(source, metadata.id, emptyTableQuery, 0, 2000, true);
  if (source && !loaded.data) return <div data-table-details={loaded.error ? "error" : "loading"} aria-busy={loaded.busy}>
    {loaded.error ? <><p role="alert">{loaded.error}</p><button type="button" onClick={loaded.retry}>Retry table details</button></>
      : <p>Loading the complete table for its source details…</p>}
  </div>;
  const activeTable = loaded.data ? {...metadata, rows: loaded.data.rows, sourceRows: loaded.data.source_rows} : metadata;
  return <TableStructureDetails activeTable={activeTable} tables={tables} setActiveTableId={onSelect} />;
}
function TableStructureDetails({activeTable, tables, setActiveTableId}: {
  activeTable: TableDataset; tables: LibraryTable[]; setActiveTableId: (id: string) => void;
}) {
  const familySummaries = useMemo(() => buildTableFamilySummaries(tables), [tables]);
  const filter = "";
  const rows = activeTable.rows;
  const columnProfiles = buildTableColumnProfiles(activeTable);
  const activeFamily = classifyTableFamily(activeTable);
  const numericColumns = columnProfiles.filter((column) => column.numericCount > 0);
  const missingCells = columnProfiles.reduce((sum, column) => sum + column.missingCount, 0);
  const totalCells = Math.max(1, activeTable.rows.length * Math.max(1, activeTable.columns.length));
  const rowCount = tables.reduce((sum, table) => sum + tableRowCount(table), 0);
  const totalColumns = tables.reduce((sum, table) => sum + table.columns.length, 0);
  const exportFilename = `${safeFileName(activeTable.title)}.csv`;
  const tableProtocolManifest = buildTableReuseProtocolManifest({
    activeTable,
    tables,
    rows,
    columnProfiles,
    familySummaries,
    activeFamily,
    filter,
    exportFilename,
    numericColumns,
    missingCells,
    totalCells,
    rowCount,
    totalColumns
  });
  const tableProtocolText = JSON.stringify(tableProtocolManifest, null, 2);
  return <div data-table-details="ready">
        <div className="table-hero-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Scientific table explorer</p>
              <h3>{activeTable.title}</h3>
              <span className="quiet-text">{activeTable.path}</span>
            </div>
            <span className="table-family-chip">{activeFamily}</span>
          </div>
          <div className="table-metric-grid">
            <article className="table-metric-card">
              <span>Table library</span>
              <strong>{tables.length}</strong>
              <small>{rowCount} total row(s)</small>
            </article>
            <article className="table-metric-card">
              <span>Active rows</span>
              <strong>{rows.length}</strong>
              <small>{activeTable.rows.length} before filter</small>
            </article>
            <article className="table-metric-card">
              <span>Columns</span>
              <strong>{activeTable.columns.length}</strong>
              <small>{numericColumns.length} numeric column(s)</small>
            </article>
            <article className="table-metric-card">
              <span>Missing cells</span>
              <strong>{missingCells}</strong>
              <small>{((missingCells / totalCells) * 100).toFixed(1)}% of active table</small>
            </article>
            <article className="table-metric-card">
              <span>Export scope</span>
              <strong>{shortValue(exportFilename)}</strong>
              <small>complete source table; filtered CSV is available in the grid</small>
            </article>
          </div>
        </div>

        <div className="table-family-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Dataset families</p>
              <h3>What kind of scientific rows are present</h3>
            </div>
          </div>
          <div className="table-family-grid">
            {familySummaries.map((family) => (
              <button
                type="button"
                key={family.family}
                className={family.family === activeFamily ? "table-family-card active" : "table-family-card"}
                onClick={() => {
                  const match = tables.find((table) => classifyTableFamily(table) === family.family);
                  if (match) {
                    setActiveTableId(match.id);
                  }
                }}
              >
                <span>{family.family}</span>
                <strong>{family.count}</strong>
                <small>{family.rows} row(s); e.g. {family.representative}</small>
              </button>
            ))}
          </div>
        </div>

        <div className="table-quality-panel">
          <div className="table-quality-card">
            <span>Shape</span>
            <strong>{activeTable.rows.length} x {activeTable.columns.length}</strong>
            <small>observations by variables, with parser path preserved</small>
          </div>
          <div className={missingCells ? "table-quality-card warn" : "table-quality-card"}>
            <span>Completeness</span>
            <strong>{missingCells ? `${missingCells} missing` : "complete"}</strong>
            <small>empty/null cells are visible before CSV export</small>
          </div>
          <div className="table-quality-card">
            <span>Column roles</span>
            <strong>{new Set(columnProfiles.map((column) => column.role)).size}</strong>
            <small>{columnProfiles.map((column) => tableColumnRoleLabel(column.role)).slice(0, 4).join(", ")}</small>
          </div>
          <div className="table-quality-card">
            <span>Library scale</span>
            <strong>{totalColumns}</strong>
            <small>total exposed columns across selected tables</small>
          </div>
        </div>

        <div className="table-protocol-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Table reuse protocol</p>
              <h3>Schema, provenance, and export contract</h3>
              <span className="quiet-text">Fields, roles, units inferred from labels, missingness, and parser path travel with the active CSV.</span>
            </div>
            <button
              type="button"
              onClick={() => downloadFile("orca-table-reuse-protocol.json", "application/json", tableProtocolText)}
            >
              Export table protocol
            </button>
          </div>
          <div className="table-protocol-grid">
            <article className="table-protocol-card">
              <span>Schema fields</span>
              <strong>{columnProfiles.length}</strong>
              <small>Frictionless-style field descriptors with type, format, role, unit, example, and constraints.</small>
            </article>
            <article className="table-protocol-card">
              <span>Parser provenance</span>
              <strong>{activeFamily}</strong>
              <small>{activeTable.path}</small>
            </article>
            <article className={filter ? "table-protocol-card warn" : "table-protocol-card"}>
              <span>Export contract</span>
              <strong>{filter ? `${rows.length} filtered row(s)` : "all active rows"}</strong>
              <small>CSV header and record shape stay paired with the active table schema.</small>
            </article>
            <article className={missingCells ? "table-protocol-card warn" : "table-protocol-card"}>
              <span>Reuse caveat</span>
              <strong>{missingCells ? "missing values declared" : "complete active table"}</strong>
              <small>Column labels can imply units, but parser path and module context remain the authority.</small>
            </article>
          </div>
        </div>

        <div className="table-column-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Column profile</p>
              <h3>Roles, ranges, and missingness</h3>
            </div>
          </div>
          <div className="table-column-grid">
            {columnProfiles.map((column) => (
              <article key={column.name} className={`table-column-card ${column.role}`}>
                <span>{tableColumnRoleLabel(column.role)}</span>
                <strong>{column.name}</strong>
                <small>
                  {column.numericCount ? `${column.numericCount} numeric; ${formatNullableNumber(column.min, 4)} to ${formatNullableNumber(column.max, 4)}` : `${column.uniqueCount} unique value(s)`}
                </small>
                <em>{column.missingCount} missing; example {column.example}</em>
              </article>
            ))}
          </div>
        </div>

  </div>;
}

function buildTableFamilySummaries(tables: TableDataset[]): TableFamilySummary[] {
  const summaries = new Map<string, TableFamilySummary>();
  for (const table of tables) {
    const family = classifyTableFamily(table);
    const current = summaries.get(family);
    if (current) {
      current.count += 1;
      current.rows += tableRowCount(table);
    } else {
      summaries.set(family, {
        family,
        count: 1,
        rows: tableRowCount(table),
        representative: compactTableTitle(table.title)
      });
    }
  }
  return Array.from(summaries.values())
    .sort((left, right) => right.rows - left.rows || right.count - left.count || left.family.localeCompare(right.family));
}

function classifyTableFamily(table: TableDataset) {
  const text = `${table.propertyKey} ${table.title} ${table.path}`.toLowerCase();
  if (/geometry|coordinate|cartesian|internal/.test(text)) {
    return "Structure";
  }
  if (/orbital|mo|homo|lumo|frontier/.test(text)) {
    return "Orbitals";
  }
  if (/spectrum|spectra|transition|tddft|excited|oscillator|nto|root/.test(text)) {
    return "Excited states";
  }
  if (/mulliken|loewdin|chelpg|hirshfeld|mbis|population|charge|spin|npa/.test(text)) {
    return "Population analysis";
  }
  if (/mayer|wiberg|bond|nbi|nlmo|lmo/.test(text)) {
    return "Bonding";
  }
  if (/density|dipole|electrostatic|potential|cube|sidecar/.test(text)) {
    return "Density and properties";
  }
  if (/solvation|cpcm|smd|alpb|cosmo|solvent/.test(text)) {
    return "Solvation";
  }
  if (/frequency|vibration|normal_mode|thermo|ir|raman/.test(text)) {
    return "Vibrations";
  }
  if (/scan|surface/.test(text)) {
    return "Scan";
  }
  if (/goat|conformer|ensemble/.test(text)) {
    return "Conformers";
  }
  if (/scf|convergence|iteration|energy/.test(text)) {
    return "SCF and energy";
  }
  if (/epr|hyperfine|tensor|zfs|efg/.test(text)) {
    return "Magnetic properties";
  }
  return "General parser data";
}

function buildTableColumnProfiles(table: TableDataset): TableColumnProfile[] {
  return table.columns.map((name) => {
    const values = table.rows.map((row) => row[name]);
    const missingCount = values.filter((value) => value === null || value === undefined || value === "").length;
    const numericValues = values
      .map(toNumber)
      .filter((value): value is number => value !== null && Number.isFinite(value));
    const uniqueValues = new Set(values.map((value) => shortValue(value)));
    const firstExample = values.find((value) => value !== null && value !== undefined && value !== "");
    return {
      name,
      role: inferTableColumnRole(name, table),
      numericCount: numericValues.length,
      missingCount,
      uniqueCount: uniqueValues.size,
      min: numericValues.length ? Math.min(...numericValues) : null,
      max: numericValues.length ? Math.max(...numericValues) : null,
      example: shortValue(firstExample)
    };
  });
}

function buildTableReuseProtocolManifest({
  activeTable,
  tables,
  rows,
  columnProfiles,
  familySummaries,
  activeFamily,
  filter,
  exportFilename,
  numericColumns,
  missingCells,
  totalCells,
  rowCount,
  totalColumns
}: {
  activeTable: TableDataset;
  tables: TableDataset[];
  rows: Record<string, unknown>[];
  columnProfiles: TableColumnProfile[];
  familySummaries: TableFamilySummary[];
  activeFamily: string;
  filter: string;
  exportFilename: string;
  numericColumns: TableColumnProfile[];
  missingCells: number;
  totalCells: number;
  rowCount: number;
  totalColumns: number;
}): TableReuseProtocolManifest {
  const primaryKey = columnProfiles
    .filter((profile) => profile.missingCount === 0 && profile.uniqueCount === activeTable.rows.length && ["index", "atom", "label"].includes(profile.role))
    .map((profile) => profile.name)
    .slice(0, 2);
  return {
    schema: "orca-workbench/table-reuse-protocol/v1",
    createdBy: "ORCA Workbench Tables plugin",
    activeTable: {
      id: activeTable.id,
      title: activeTable.title,
      path: activeTable.path,
      propertyKey: activeTable.propertyKey,
      family: activeFamily,
      rows: activeTable.rows.length,
      columns: activeTable.columns.length
    },
    tableSchema: {
      fields: columnProfiles.map((profile) => {
        const constraints: Record<string, unknown> = {
          required: profile.missingCount === 0
        };
        if (profile.uniqueCount === activeTable.rows.length) {
          constraints.unique = true;
        }
        if (profile.min !== null) {
          constraints.minimum = profile.min;
        }
        if (profile.max !== null) {
          constraints.maximum = profile.max;
        }
        return {
          name: profile.name,
          title: profile.name,
          type: tableColumnSchemaType(activeTable, profile),
          format: "default",
          role: profile.role,
          unit: inferTableColumnUnit(profile.name, activeTable, profile.role),
          description: tableColumnDescription(profile, activeTable, activeFamily),
          example: profile.example,
          constraints
        };
      }),
      missingValues: ["", "null", "NaN", "N/A"],
      primaryKey
    },
    quality: {
      numericColumns: numericColumns.length,
      missingCells,
      totalCells,
      completeness: totalCells ? 1 - missingCells / totalCells : 1,
      filteredRows: rows.length,
      activeFilter: filter
    },
    library: {
      tableCount: tables.length,
      rowCount,
      columnCount: totalColumns,
      families: familySummaries
    },
    exportContract: {
      csvFilename: exportFilename,
      csvDialect: {
        delimiter: ",",
        quoteChar: "\"",
        doubleQuote: true,
        header: true,
        lineTerminator: "CRLF or LF",
        recordShape: "each record keeps the same field count as the header"
      },
      scope: filter ? "filtered active table rows" : "all active table rows",
      filteredExport: Boolean(filter)
    },
    reproducibility: {
      caveats: [
        "CSV exports are reusable only when the parser path, table family, column roles, missing values, and units travel with the file.",
        "Units are inferred from parser labels and paths where obvious; the originating module remains authoritative for scientific interpretation.",
        "Numeric ranges and completeness are profile diagnostics, not physical validation of the underlying quantum-chemical result."
      ],
      researchAnchors: [
        "https://specs.frictionlessdata.io/table-schema/",
        "https://www.w3.org/TR/tabular-data-model/",
        "https://datatracker.ietf.org/doc/html/rfc4180",
        "https://molssi-qc-schema.readthedocs.io/en/latest/"
      ]
    }
  };
}

function tableColumnSchemaType(table: TableDataset, profile: TableColumnProfile) {
  const values = table.rows
    .map((row) => row[profile.name])
    .filter((value) => value !== null && value !== undefined && value !== "");
  if (!values.length) {
    return "string";
  }
  const numericValues = values.map(toNumber).filter((value): value is number => value !== null && Number.isFinite(value));
  if (numericValues.length === values.length) {
    return numericValues.every((value) => Number.isInteger(value)) ? "integer" : "number";
  }
  const booleanValues = values.filter((value) => typeof value === "boolean" || /^(true|false|0|1)$/i.test(String(value).trim()));
  if (booleanValues.length === values.length) {
    return "boolean";
  }
  return "string";
}

function inferTableColumnUnit(column: string, table: TableDataset, role: TableColumnRole) {
  const text = `${column} ${table.title} ${table.path}`.toLowerCase();
  if (/cm-?1|cm\^-?1|wavenumber/.test(text)) {
    return "cm-1";
  }
  if (/\bev\b|electronvolt/.test(text)) {
    return "eV";
  }
  if (/\beh\b|hartree/.test(text)) {
    return "Eh";
  }
  if (/kcal/.test(text)) {
    return "kcal/mol";
  }
  if (/kj/.test(text)) {
    return "kJ/mol";
  }
  if (/angstrom|ang\b/.test(text) || role === "coordinate" && /cartesian/.test(text) && !/ au\b|_au| bohr/.test(text)) {
    return ANGSTROM;
  }
  if (/\bau\b|a\.u\.|_au|bohr/.test(text)) {
    return role === "coordinate" ? "bohr" : "a.u.";
  }
  if (/\bnm\b|wavelength/.test(text)) {
    return "nm";
  }
  if (/debye/.test(text)) {
    return "D";
  }
  if (/mhz/.test(text)) {
    return "MHz";
  }
  if (/\bmt\b|millitesla/.test(text)) {
    return "mT";
  }
  if (/charge|population|oscillator|weight|coefficient|index|state|root|mode/.test(text)) {
    return null;
  }
  return null;
}

function tableColumnDescription(profile: TableColumnProfile, table: TableDataset, family: string) {
  const role = tableColumnRoleLabel(profile.role);
  const unit = inferTableColumnUnit(profile.name, table, profile.role);
  const range = profile.numericCount
    ? ` numeric range ${formatNullableNumber(profile.min, 5)} to ${formatNullableNumber(profile.max, 5)}${unit ? ` ${unit}` : ""}`
    : ` ${profile.uniqueCount} distinct text value(s)`;
  return `${role} column in the ${family} table at ${table.path};${range}; ${profile.missingCount} missing cell(s).`;
}

function inferTableColumnRole(column: string, table: TableDataset): TableColumnRole {
  const columnText = column.toLowerCase();
  const tableText = `${table.propertyKey} ${table.title} ${table.path}`.toLowerCase();
  if (/^(i|j|n|idx|index|row|atom_index|atom_orca_index|mode|root|state)$/.test(columnText) || /(^|_)index$/.test(columnText)) {
    return "index";
  }
  if (/atom|symbol|element|nucleus|nuclear_charge|atomic_number|mass_amu|center|fragment/.test(columnText)) {
    return "atom";
  }
  if (/(^|_|\b)(x|y|z)(_|\b)|coordinate|cartesian|distance|angle|dihedral/.test(columnText)) {
    return "coordinate";
  }
  if (/energy|eh|ev|kcal|kj|hartree|relative/.test(columnText)) {
    return "energy";
  }
  if (/oscillator|intensity|strength|fosc|rotatory|dipole_strength|absorbance/.test(columnText)) {
    return "intensity";
  }
  if (/charge|chelpg|mulliken|loewdin|npa|hirshfeld|mbis/.test(columnText) || (/population|charge/.test(tableText) && /value|total|sum/.test(columnText))) {
    return "charge";
  }
  if (/spin|s2|multiplicity/.test(columnText) || (/spin/.test(tableText) && /value|density|total|sum/.test(columnText))) {
    return "spin";
  }
  if (/frequency|freq|cm-1|wavenumber|ir|raman|mode/.test(columnText)) {
    return "frequency";
  }
  const sampleValues = table.rows.slice(0, 8).map((row) => row[column]);
  if (sampleValues.some((value) => typeof value === "string" && value.trim())) {
    return "label";
  }
  if (sampleValues.some((value) => toNumber(value) !== null)) {
    return "numeric";
  }
  return "text";
}

function tableColumnRoleLabel(role: TableColumnRole) {
  const labels: Record<TableColumnRole, string> = {
    index: "index",
    atom: "atom/entity",
    coordinate: "coordinate",
    energy: "energy",
    intensity: "intensity",
    charge: "charge",
    spin: "spin",
    frequency: "frequency",
    label: "label",
    numeric: "numeric",
    text: "text"
  };
  return labels[role];
}

export function ProvenanceWorkspace({
  job,
  properties,
  visibleKeys,
  tables,
  provenance,
  snapshots
}: {
  job: WorkbenchJob;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
}) {
  const metadata = getMetadataObject(properties) ?? {};
  const jobSnapshot = getJobSnapshotObject(properties) ?? {};
  const finalSnapshot = getRecord(properties?.properties.final_snapshot);
  const density = getDensityObject(properties) ?? {};
  const basis = getBasisSetObject(properties) ?? {};
  const warnings = uniqueStrings([...(job.warnings ?? []), ...(provenance?.warnings ?? [])]);
  const inputKeywords = toStringArray(metadata.input_keywords);
  const inputBlocks = toStringArray(metadata.input_blocks);
  const parsedSections = job.summary?.parsed_sections?.length
    ? job.summary.parsed_sections
    : properties?.property_keys ?? [];
  const snapshotKeys = Object.keys(snapshots?.snapshots ?? {});
  const lineageSteps = buildProvenanceAuditSteps({
    job,
    metadata,
    jobSnapshot,
    finalSnapshot,
    density,
    properties,
    tables,
    warnings,
    snapshotKeys
  });
  const recordRows = buildProvenanceRecordRows({
    job,
    metadata,
    jobSnapshot,
    finalSnapshot,
    density,
    basis,
    properties,
    tables,
    visibleKeys,
    parsedSections,
    inputKeywords,
    inputBlocks
  });
  const readinessRows = buildProvenanceReadinessRows({
    job,
    metadata,
    jobSnapshot,
    finalSnapshot,
    properties,
    tables,
    snapshotKeys,
    warnings
  });
  const rawText = provenance?.text?.trim() || "Provenance text is still loading.";
  const status = warnings.length ? "warn" : "ok";
  const warningLabel = warnings.length ? `${warnings.length} parser note${warnings.length === 1 ? "" : "s"}` : "no parser notes";
  const sourceLabel = shortValue(job.summary?.source_file || job.path);
  const methodLabel = shortValue(jobSnapshot.level_of_theory ?? metadata.level_of_theory ?? job.summary?.method);
  const modelDetail = [
    jobSnapshot.reference_type ?? metadata.reference_type ?? job.summary?.reference,
    metadata.solvent_model,
    metadata.aux_basis_set
  ].map(shortValue).filter((value) => value !== "N/A").join(" / ");
  const auditProtocol = buildProvenanceAuditProtocolManifest({
    job,
    properties,
    visibleKeys,
    tables,
    provenance,
    snapshots,
    metadata,
    jobSnapshot,
    finalSnapshot,
    density,
    basis,
    warnings,
    inputKeywords,
    inputBlocks,
    parsedSections,
    snapshotKeys,
    lineageSteps,
    recordRows,
    readinessRows,
    rawText
  });
  const auditProtocolText = JSON.stringify(auditProtocol, null, 2);

  return (
    <div className="provenance-workspace">
      <section className="provenance-hero-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Scientific provenance audit</p>
            <h3>{methodLabel}</h3>
            <span className="quiet-text">{sourceLabel}</span>
          </div>
          <span className={`provenance-status-chip ${status}`}>{warningLabel}</span>
        </div>
        <div className="provenance-health-grid">
          <article className="provenance-health-card">
            <span>Calculation record</span>
            <strong>{shortValue(jobSnapshot.calculation_type ?? metadata.calculation_type ?? job.summary?.calculation_type)}</strong>
            <small>{modelDetail || "model context not printed"}</small>
          </article>
          <article className="provenance-health-card">
            <span>ORCA creator</span>
            <strong>{metadata.orca_version ? `ORCA ${shortValue(metadata.orca_version)}` : "N/A"}</strong>
            <small>{shortValue(metadata.host ?? metadata.working_dir)}</small>
          </article>
          <article className="provenance-health-card">
            <span>Input contract</span>
            <strong>{inputKeywords.length} keyword{inputKeywords.length === 1 ? "" : "s"}</strong>
            <small>{inputBlocks.length} block{inputBlocks.length === 1 ? "" : "s"}; {shortValue(metadata.input_structure_source ?? metadata.input_structure_type)}</small>
          </article>
          <article className="provenance-health-card">
            <span>Parser surface</span>
            <strong>{properties?.property_keys.length ?? 0}</strong>
            <small>{tables.length} table dataset{tables.length === 1 ? "" : "s"}; {visibleKeys.length} visible</small>
          </article>
          <article className="provenance-health-card">
            <span>Final selection</span>
            <strong>{shortValue(finalSnapshot.selection ?? finalSnapshot.snapshot_selection ?? "N/A")}</strong>
            <small>{toStringArray(finalSnapshot.charge_schemes).join(", ") || "charge schemes not summarized"}</small>
          </article>
          <article className="provenance-health-card">
            <span>Reusable payload</span>
            <strong>{snapshotKeys.length} view{snapshotKeys.length === 1 ? "" : "s"}</strong>
            <small>{(job.output_paths ?? []).length} backend artifact{(job.output_paths ?? []).length === 1 ? "" : "s"}</small>
          </article>
        </div>
      </section>

      <section className="provenance-protocol-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Provenance audit protocol</p>
            <h3>PROV, RO-Crate, FAIR, and quantum-chemistry reuse map</h3>
            <span className="quiet-text">The audit record exports source, activity, agents, generated entities, FAIR checks, and parser payload scope.</span>
          </div>
          <button
            type="button"
            onClick={() => downloadFile("orca-provenance-audit-protocol.json", "application/json", auditProtocolText)}
          >
            Export provenance protocol
          </button>
        </div>
        <div className="provenance-protocol-grid">
          <article className="provenance-protocol-card">
            <span>PROV chain</span>
            <strong>{auditProtocol.provModel.entities.length} entities</strong>
            <small>{auditProtocol.provModel.activities.length} activity, {auditProtocol.provModel.agents.length} agent(s), {auditProtocol.provModel.relations.length} relation(s).</small>
          </article>
          <article className="provenance-protocol-card">
            <span>RO-Crate draft</span>
            <strong>{auditProtocol.roCrateDraft.dataEntities.length} data entities</strong>
            <small>Root dataset, raw ORCA output, parser JSON, tables, snapshots, and provenance appendix.</small>
          </article>
          <article className={warnings.length ? "provenance-protocol-card warn" : "provenance-protocol-card"}>
            <span>FAIR reuse</span>
            <strong>{auditProtocol.fairReadiness.dimensions.filter((row) => row.status === "ok").length}/4 dimensions ready</strong>
            <small>Findable, Accessible, Interoperable, and Reusable checks stay with warnings and caveats.</small>
          </article>
          <article className="provenance-protocol-card">
            <span>QC schema map</span>
            <strong>{auditProtocol.qcschemaMapping.properties.length} property section(s)</strong>
            <small>{auditProtocol.qcschemaMapping.topology}; {auditProtocol.qcschemaMapping.basis}; {auditProtocol.parserPayload.tableRows} table row(s).</small>
          </article>
        </div>
      </section>

      <section className="provenance-lineage-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Lineage</p>
            <h3>Input to interpreted result</h3>
          </div>
        </div>
        <div className="provenance-lineage">
          {lineageSteps.map((step, index) => (
            <article key={`${step.label}-${index}`} className={`provenance-step ${step.status}`}>
              <span>{String(index + 1).padStart(2, "0")}</span>
              <div>
                <strong>{step.label}</strong>
                <p>{step.detail}</p>
                <small>{step.evidence}</small>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="provenance-record-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Reproducibility record</p>
            <h3>What another scientist needs to rerun or reuse this job</h3>
          </div>
        </div>
        <div className="provenance-record-grid">
          {recordRows.map((row) => (
            <article key={row.label} className={`provenance-record-card ${row.status}`}>
              <span>{row.label}</span>
              <strong>{row.value}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
      </section>

      <section className="provenance-readiness-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">FAIR and schema readiness</p>
            <h3>Machine-readable audit cues</h3>
          </div>
        </div>
        <div className="provenance-readiness-grid">
          {readinessRows.map((row) => (
            <article key={row.label} className={`provenance-readiness-card ${row.status}`}>
              <span>{provenanceStatusLabel(row.status)}</span>
              <strong>{row.label}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
      </section>

      <section className="provenance-warning-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Parser notes</p>
            <h3>Warnings that affect interpretation</h3>
          </div>
        </div>
        {warnings.length ? (
          <div className="provenance-warning-list">
            {warnings.map((warning, index) => (
              <p key={`${warning}-${index}`} className="provenance-warning-row">{warning}</p>
            ))}
          </div>
        ) : (
          <p className="quiet-text">No parser warnings were reported for this file.</p>
        )}
      </section>

      <section className="provenance-appendix-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Raw appendix</p>
            <h3>Parser provenance text</h3>
          </div>
        </div>
        <pre className="text-panel provenance-text-panel">{rawText}</pre>
      </section>
    </div>
  );
}

const RAW_INSPECT_NODE_LIMIT = 12000;

function emptyRawShape(): RawShapeSummary {
  return {
    scalarCount: 0,
    numericCount: 0,
    stringCount: 0,
    booleanCount: 0,
    nullCount: 0,
    arrayCount: 0,
    objectCount: 0,
    rowArrayCount: 0,
    rowCount: 0,
    maxDepth: 0,
    sampledNodes: 0,
    byteLength: 0,
    clipped: false
  };
}

function inspectRawShape(value: unknown, maxDepth = 7): RawShapeSummary {
  const summary = emptyRawShape();
  try {
    summary.byteLength = JSON.stringify(value).length;
  } catch {
    summary.byteLength = 0;
  }

  const visit = (item: unknown, depth: number) => {
    if (summary.sampledNodes >= RAW_INSPECT_NODE_LIMIT) {
      summary.clipped = true;
      return;
    }
    summary.sampledNodes += 1;
    summary.maxDepth = Math.max(summary.maxDepth, depth);
    if (depth > maxDepth) {
      summary.clipped = true;
      return;
    }
    if (Array.isArray(item)) {
      summary.arrayCount += 1;
      if (item.some(isPlainObject)) {
        summary.rowArrayCount += 1;
        summary.rowCount += item.filter(isPlainObject).length;
      }
      for (const nested of item.slice(0, 80)) {
        visit(nested, depth + 1);
      }
      if (item.length > 80) {
        summary.clipped = true;
      }
      return;
    }
    if (isPlainObject(item)) {
      summary.objectCount += 1;
      const entries = Object.entries(item);
      for (const [, nested] of entries.slice(0, 80)) {
        visit(nested, depth + 1);
      }
      if (entries.length > 80) {
        summary.clipped = true;
      }
      return;
    }
    summary.scalarCount += 1;
    if (typeof item === "number" && Number.isFinite(item)) {
      summary.numericCount += 1;
    } else if (typeof item === "string") {
      summary.stringCount += 1;
    } else if (typeof item === "boolean") {
      summary.booleanCount += 1;
    } else if (item === null || item === undefined || item === "") {
      summary.nullCount += 1;
    }
  };

  visit(value, 0);
  return summary;
}

function buildRawSectionSummaries(data: Record<string, unknown>): RawSectionSummary[] {
  return Object.entries(data).map(([key, value]) => {
    const shape = inspectRawShape(value, 5);
    return {
      key,
      title: formatPropertyTitle(key),
      category: classifyRawSection(key),
      shapeLabel: rawShapeLabel(value, shape),
      detail: previewValue(value),
      shape
    };
  });
}

function classifyRawSection(key: string) {
  const text = key.toLowerCase();
  if (/metadata|job|basis|input|snapshot|provenance/.test(text)) {
    return "record";
  }
  if (/geometry|coordinate|structure/.test(text)) {
    return "system";
  }
  if (/scf|energy|optimization|scan|goat|conformer/.test(text)) {
    return "calculation";
  }
  if (/orbital|density|dipole|electrostatic|wavefunction/.test(text)) {
    return "electronic structure";
  }
  if (/charge|spin|population|mulliken|loewdin|hirshfeld|chelpg|nbo|mayer|wiberg|bond/.test(text)) {
    return "analysis";
  }
  if (/spectrum|spectra|tddft|excited|transition|eom|steom|nto|vibration|frequency/.test(text)) {
    return "response";
  }
  if (/solvation|cpcm|smd|cosmo|alpb/.test(text)) {
    return "environment";
  }
  return "parser data";
}

function rawShapeLabel(value: unknown, shape: RawShapeSummary) {
  if (Array.isArray(value)) {
    return `${value.length} item array`;
  }
  if (isPlainObject(value)) {
    return `${Object.keys(value).length} field object`;
  }
  if (shape.numericCount) {
    return "numeric scalar";
  }
  return describeValue(value);
}

function buildRawPathHighlights(data: Record<string, unknown>, snapshotData: Record<string, unknown>): RawPathHighlight[] {
  const highlights: RawPathHighlight[] = [];
  const visit = (value: unknown, path: string, depth: number) => {
    if (highlights.length >= 14 || depth > 4) {
      return;
    }
    if (Array.isArray(value)) {
      const objectRows = value.filter(isPlainObject).length;
      if (value.length >= 2 || objectRows > 0) {
        highlights.push({
          path,
          kind: objectRows ? "row array" : "array",
          count: value.length,
          detail: objectRows ? `${objectRows} object record(s)` : previewValue(value[0])
        });
      }
      value.slice(0, 3).forEach((item, index) => visit(item, `${path}[${index}]`, depth + 1));
      return;
    }
    if (isPlainObject(value)) {
      const entries = Object.entries(value);
      if (entries.length >= 4 && path !== "selected") {
        highlights.push({
          path,
          kind: "object",
          count: entries.length,
          detail: entries.slice(0, 4).map(([key]) => key).join(", ")
        });
      }
      for (const [key, nested] of entries.slice(0, 8)) {
        visit(nested, `${path}.${key}`, depth + 1);
      }
    }
  };
  visit(data, "selected", 0);
  visit(snapshotData, "snapshots", 0);
  return highlights.length ? highlights : [{
    path: "selected",
    kind: "empty",
    count: 0,
    detail: "select parser groups to inspect raw payload structure"
  }];
}

function buildRawReadinessRows({
  job,
  properties,
  selectedKeys,
  snapshotData,
  tables,
  selectedShape
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  selectedKeys: string[];
  snapshotData: Record<string, unknown>;
  tables: TableDataset[];
  selectedShape: RawShapeSummary;
}): ProvenanceRecordRow[] {
  const selectedSet = new Set(selectedKeys);
  return [
    {
      label: "Source anchored",
      value: job ? "ready" : "missing",
      detail: job ? shortValue(job.summary?.source_file || job.path) : "no parsed source file is active",
      status: job ? "ok" : "missing"
    },
    {
      label: "Machine JSON",
      value: properties ? "ready" : "missing",
      detail: properties ? `${properties.property_keys.length} parser group(s) exposed as structured JSON` : "properties endpoint has no payload",
      status: properties ? "ok" : "missing"
    },
    {
      label: "Selected scope",
      value: selectedKeys.length ? "ready" : "missing",
      detail: selectedKeys.length ? `${selectedKeys.length} selected group(s) will be exported` : "select at least one parser group before export",
      status: selectedKeys.length ? "ok" : "warn"
    },
    {
      label: "Computational sections",
      value: "checked",
      detail: [
        selectedSet.has("metadata") || selectedSet.has("job_snapshot") ? "record" : "",
        selectedSet.has("geometry") || selectedSet.has("final_snapshot") ? "system" : "",
        selectedSet.has("scf") || selectedSet.has("orbital_energies") ? "calculation" : ""
      ].filter(Boolean).join(", ") || "section coverage depends on selected parser groups",
      status: selectedKeys.length ? "ok" : "warn"
    },
    {
      label: "Row-level reuse",
      value: tables.length ? "ready" : "missing",
      detail: tables.length ? `${tables.length} row table(s), ${tables.reduce((sum, table) => sum + table.rows.length, 0)} row(s)` : "no row arrays were extracted for CSV/table modules",
      status: tables.length ? "ok" : "warn"
    },
    {
      label: "Normalized snapshots",
      value: Object.keys(snapshotData).length ? "ready" : "missing",
      detail: Object.keys(snapshotData).length ? `${Object.keys(snapshotData).length} snapshot view(s) available` : "no normalized snapshot views returned",
      status: Object.keys(snapshotData).length ? "ok" : "warn"
    },
    {
      label: "Preview completeness",
      value: selectedShape.clipped ? "sampled" : "complete",
      detail: selectedShape.clipped ? `${selectedShape.sampledNodes} node(s) sampled for browser safety; JSON export remains complete` : `${selectedShape.sampledNodes} node(s) inspected`,
      status: selectedShape.clipped ? "warn" : "ok"
    },
    {
      label: "Schema alignment",
      value: "mapped",
      detail: "organized as record/system/calculation/analysis/response cues for QCSchema, RO-Crate, and computational archive reuse",
      status: selectedKeys.length ? "ok" : "warn"
    }
  ];
}

function buildRawPayloadProtocolManifest({
  job,
  properties,
  selectedKeys,
  selectedShape,
  snapshotShape,
  sectionSummaries,
  pathHighlights,
  readinessRows,
  tables
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  selectedKeys: string[];
  selectedShape: RawShapeSummary;
  snapshotShape: RawShapeSummary;
  sectionSummaries: RawSectionSummary[];
  pathHighlights: RawPathHighlight[];
  readinessRows: ProvenanceRecordRow[];
  tables: TableDataset[];
}): RawPayloadProtocolManifest {
  const categoryCounts = new Map<string, number>();
  for (const section of sectionSummaries) {
    categoryCounts.set(section.category, (categoryCounts.get(section.category) ?? 0) + 1);
  }
  const summaryRecord = getRecord(job?.summary);
  const metadataRecord = getRecord(properties?.properties.metadata);
  return {
    schema: "orca-workbench/raw-payload-protocol/v1",
    createdBy: "ORCA Workbench Raw Data plugin",
    source: {
      sourcePath: shortValue(summaryRecord.source_file ?? job?.path),
      sourceRelpath: shortValue(summaryRecord.source_relpath ?? metadataRecord.source_relpath),
      jobName: shortValue(summaryRecord.job_name ?? job?.name),
      selectedSectionCount: selectedKeys.length,
      availableSectionCount: properties?.property_keys.length ?? 0
    },
    selectedScope: {
      keys: selectedKeys,
      categories: Array.from(categoryCounts.entries())
        .map(([category, count]) => ({ category, count }))
        .sort((left, right) => right.count - left.count || left.category.localeCompare(right.category)),
      clippedPreview: selectedShape.clipped
    },
    shape: {
      selected: selectedShape,
      snapshots: snapshotShape
    },
    sectionTaxonomy: sectionSummaries,
    pathHighlights,
    tableReuse: {
      tableCount: tables.length,
      rowCount: tables.reduce((sum, table) => sum + table.rows.length, 0),
      families: buildTableFamilySummaries(tables)
    },
    readiness: readinessRows,
    reuseContract: {
      exports: [
        "orca-raw-payload-protocol.json",
        "orca-workbench-selected-properties.json",
        "orca-workbench-selected-tables.csv",
        "orca-provenance-audit-protocol.json"
      ],
      caveats: [
        "Raw JSON is the parser-normalized payload; use scientific modules for interpretation and this protocol for audit/reuse scope.",
        "Browser previews may be sampled for performance, but the selected JSON export remains complete.",
        "Parser paths, section categories, snapshots, table extraction, and provenance protocol should travel with deposited or shared payloads."
      ],
      researchAnchors: [
        "https://www.go-fair.org/fair-principles/",
        "https://molssi-qc-schema.readthedocs.io/en/latest/",
        "https://www.researchobject.org/ro-crate/specification/1.2/",
        "https://nomad-lab.eu/prod/v1/docs/explanation/basics.html"
      ]
    }
  };
}

export function RawWorkspace({
  job,
  properties,
  selectedKeys,
  snapshots,
  tables
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  selectedKeys: string[];
  snapshots: SnapshotResponse | null;
  tables: TableDataset[];
}) {
  const selectedData = useMemo(
    () => properties ? selectedPropertyObject(properties, selectedKeys) : {},
    [properties, selectedKeys]
  );
  const snapshotData = snapshots?.snapshots ?? {};
  const selectedShape = useMemo(() => inspectRawShape(selectedData), [selectedData]);
  const snapshotShape = useMemo(() => inspectRawShape(snapshotData), [snapshotData]);
  const sectionSummaries = useMemo(() => buildRawSectionSummaries(selectedData), [selectedData]);
  const pathHighlights = useMemo(() => buildRawPathHighlights(selectedData, snapshotData), [selectedData, snapshotData]);
  const readinessRows = useMemo(
    () => buildRawReadinessRows({ job, properties, selectedKeys, snapshotData, tables, selectedShape }),
    [job, properties, selectedKeys, selectedShape, snapshotData, tables]
  );
  const rawProtocol = useMemo(
    () => buildRawPayloadProtocolManifest({
      job,
      properties,
      selectedKeys,
      selectedShape,
      snapshotShape,
      sectionSummaries,
      pathHighlights,
      readinessRows,
      tables
    }),
    [job, pathHighlights, properties, readinessRows, sectionSummaries, selectedKeys, selectedShape, snapshotShape, tables]
  );
  const rawProtocolText = JSON.stringify(rawProtocol, null, 2);
  const rawStatus = selectedShape.clipped ? "sampled" : "complete";
  return (
    <div className="raw-workspace">
      <section className="raw-hero-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Scientific payload ledger</p>
            <h3>{selectedKeys.length} selected parser group{selectedKeys.length === 1 ? "" : "s"}</h3>
            <span className="quiet-text">{shortValue(job?.summary?.source_file || job?.path || "No source file loaded")}</span>
          </div>
          <span className={`raw-status-chip ${rawStatus}`}>{rawStatus} inspection</span>
        </div>
        <div className="raw-metric-grid">
          <article className="raw-metric-card">
            <span>Selected sections</span>
            <strong>{selectedKeys.length}</strong>
            <small>{properties?.property_keys.length ?? 0} parser group(s) available</small>
          </article>
          <article className="raw-metric-card">
            <span>Payload shape</span>
            <strong>{selectedShape.objectCount} object(s)</strong>
            <small>{selectedShape.arrayCount} array(s), {selectedShape.scalarCount} scalar value(s)</small>
          </article>
          <article className="raw-metric-card">
            <span>Row arrays</span>
            <strong>{selectedShape.rowArrayCount}</strong>
            <small>{selectedShape.rowCount} row-like record(s); {tables.length} extracted table(s)</small>
          </article>
          <article className="raw-metric-card">
            <span>Snapshots</span>
            <strong>{Object.keys(snapshotData).length}</strong>
            <small>{snapshotShape.objectCount} object(s), {snapshotShape.arrayCount} array(s)</small>
          </article>
          <article className="raw-metric-card">
            <span>JSON size</span>
            <strong>{selectedShape.byteLength.toLocaleString()}</strong>
            <small>characters in selected export payload</small>
          </article>
        </div>
      </section>

      {job?.status === "parsed" && (
        <BinaryInspector key={`${job.id}:${job.result_revision ?? properties?.catalog?.revision ?? "legacy"}`}
          jobId={job.id} revision={job.result_revision ?? properties?.catalog?.revision} />
      )}

      <section className="raw-readiness-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Schema and FAIR cues</p>
            <h3>Can this payload travel as scientific data?</h3>
          </div>
        </div>
        <div className="raw-readiness-grid">
          {readinessRows.map((row) => (
            <article key={row.label} className={`raw-readiness-card ${row.status}`}>
              <span>{provenanceStatusLabel(row.status)}</span>
              <strong>{row.label}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
      </section>

      <section className="raw-protocol-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Raw payload protocol</p>
            <h3>Selected JSON scope, shape, and reuse contract</h3>
            <span className="quiet-text">This export records the payload map without duplicating the complete selected JSON.</span>
          </div>
          <button
            type="button"
            onClick={() => downloadFile("orca-raw-payload-protocol.json", "application/json", rawProtocolText)}
          >
            Export raw protocol
          </button>
        </div>
        <div className="raw-protocol-grid">
          <article className="raw-protocol-card">
            <span>Selected scope</span>
            <strong>{selectedKeys.length} group(s)</strong>
            <small>{rawProtocol.selectedScope.categories.map((row) => `${row.category} ${row.count}`).slice(0, 4).join("; ") || "no categories selected"}</small>
          </article>
          <article className={selectedShape.clipped ? "raw-protocol-card warn" : "raw-protocol-card"}>
            <span>Preview status</span>
            <strong>{selectedShape.clipped ? "sampled" : "complete"}</strong>
            <small>{selectedShape.sampledNodes} inspected node(s); JSON export remains complete even when preview is clipped.</small>
          </article>
          <article className="raw-protocol-card">
            <span>Table reuse</span>
            <strong>{rawProtocol.tableReuse.tableCount} table(s)</strong>
            <small>{rawProtocol.tableReuse.rowCount} row(s) across extracted parser row arrays.</small>
          </article>
          <article className="raw-protocol-card">
            <span>Schema cues</span>
            <strong>QCSchema / RO-Crate</strong>
            <small>Sections are grouped as record, system, calculation, electronic structure, analysis, response, and environment.</small>
          </article>
        </div>
      </section>

      <section className="raw-section-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Section taxonomy</p>
            <h3>Parser groups as computational data sections</h3>
          </div>
        </div>
        <div className="raw-section-grid">
          {sectionSummaries.slice(0, 18).map((section) => (
            <article key={section.key} className="raw-section-card">
              <span>{section.category}</span>
              <strong>{section.title}</strong>
              <small>{section.shapeLabel}; {section.detail}</small>
              <em>{section.shape.arrayCount} array(s), {section.shape.objectCount} object(s), depth {section.shape.maxDepth}</em>
            </article>
          ))}
        </div>
        {sectionSummaries.length > 18 && <p className="quiet-text">Showing 18 of {sectionSummaries.length} selected parser section(s); JSON export includes all selected sections.</p>}
      </section>

      <section className="raw-path-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Payload map</p>
            <h3>High-value nested records and arrays</h3>
          </div>
        </div>
        <div className="raw-path-grid">
          {pathHighlights.map((item) => (
            <article key={`${item.path}-${item.kind}`} className="raw-path-card">
              <span>{item.kind}</span>
              <strong>{item.path}</strong>
              <small>{item.count.toLocaleString()} item(s); {item.detail}</small>
            </article>
          ))}
        </div>
      </section>

      <div className="raw-json-grid">
        <section className="raw-json-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Structured payload</p>
              <h3>Selected parsed properties</h3>
            </div>
            <button type="button" onClick={() => downloadJson("orca-workbench-selected-properties.json", selectedData)}>Export JSON</button>
          </div>
          <JsonPreviewBlock value={selectedData} className="text-panel raw-data-panel" />
        </section>
        <section className="raw-json-panel">
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Normalized views</p>
              <h3>Snapshots</h3>
            </div>
          </div>
          <JsonPreviewBlock value={snapshotData} className="text-panel raw-data-panel" />
        </section>
      </div>
      <p className="quiet-text raw-research-note">
        Raw JSON is treated as an audit appendix. Interpretive modules remain preferred for chemistry; this view checks whether the selected machine payload has enough structure, snapshots, row arrays, and provenance to be reused.
      </p>
    </div>
  );
}

export function ExportsWorkspace({
  job,
  comparisonPath,
  tables,
  properties,
  visibleKeys,
  provenance,
  snapshots,
  exportOptions
}: {
  job: WorkbenchJob;
  comparisonPath: string | null;
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  exportOptions: ExportOptions;
}) {
  const selectedData = properties ? selectedPropertyObject(properties, visibleKeys) : {};
  const metadata = getMetadataObject(properties) ?? {};
  const jobSnapshot = getJobSnapshotObject(properties) ?? {};
  const finalSnapshot = getRecord(properties?.properties.final_snapshot);
  const warnings = uniqueStrings([...(job.warnings ?? []), ...(provenance?.warnings ?? [])]);
  const snapshotKeys = Object.keys(snapshots?.snapshots ?? {});
  const manifest = buildExportReuseManifest({ job, properties, visibleKeys, tables, provenance, snapshots, metadata, jobSnapshot, finalSnapshot, warnings });
  const readme = buildExportReadme({ job, properties, visibleKeys, tables, provenance, snapshots, metadata, jobSnapshot, finalSnapshot, warnings, comparisonPath, exportOptions });
  const tableRows = tables.reduce((sum, table) => sum + table.rows.length, 0);
  const outputPaths = job.output_paths ?? [];
  const assetRows: ExportAssetRow[] = [
    {
      id: "selected-json",
      label: "Selected parser JSON",
      kind: "machine-readable",
      status: properties && visibleKeys.length ? "ok" : "missing",
      detail: `${visibleKeys.length} selected property group(s); preserves parser-normalized structure`,
      actionLabel: "Download selected JSON",
      filename: "orca-workbench-selected-properties.json",
      onDownload: properties ? () => downloadJson("orca-workbench-selected-properties.json", selectedData) : undefined
    },
    {
      id: "tables-csv",
      label: "Visible tables CSV",
      kind: "row-level analysis",
      status: tables.length ? "ok" : "missing",
      detail: `${tables.length} table dataset(s), ${tableRows} row(s); suitable for spreadsheet/statistical review`,
      actionLabel: "Download tables CSV",
      filename: "orca-workbench-selected-tables.csv",
      onDownload: tables.length ? () => downloadTablesCsv(tables) : undefined
    },
    {
      id: "reuse-manifest",
      label: "Reuse manifest",
      kind: "package metadata",
      status: properties ? "ok" : "missing",
      detail: "RO-Crate/QCSchema-inspired inventory with model chemistry, warnings, selected keys, and table assets",
      actionLabel: "Download reuse manifest",
      filename: "orca-workbench-reuse-manifest.json",
      onDownload: properties ? () => downloadJson("orca-workbench-reuse-manifest.json", manifest) : undefined
    },
    {
      id: "readme",
      label: "Package README",
      kind: "human-readable",
      status: properties ? "ok" : "missing",
      detail: "A compact methods-and-caveats note for repository upload, collaborator handoff, or lab notebook capture",
      actionLabel: "Download README",
      filename: "orca-workbench-reuse-readme.md",
      onDownload: properties ? () => downloadFile("orca-workbench-reuse-readme.md", "text/markdown", readme) : undefined
    },
    {
      id: "provenance",
      label: "Provenance appendix",
      kind: "audit text",
      status: provenance?.text ? "ok" : "warn",
      detail: warnings.length ? `${warnings.length} parser note(s) included with provenance` : "parser provenance text without warnings",
      actionLabel: "Download provenance TXT",
      filename: "orca-workbench-provenance.txt",
      onDownload: provenance?.text ? () => downloadFile("orca-workbench-provenance.txt", "text/plain", provenance.text) : undefined
    }
  ];
  const writerRows = buildExportWriterRows(exportOptions, outputPaths, comparisonPath);
  const readinessRows = buildExportReadinessRows({ job, properties, visibleKeys, tables, provenance, snapshots, warnings, metadata, jobSnapshot });
  const methodLabel = shortValue(jobSnapshot.level_of_theory ?? metadata.level_of_theory ?? job.summary?.method);
  return (
    <div className="exports-workspace">
      <section className="export-hero-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Scientific reuse package</p>
            <h3>{methodLabel}</h3>
            <span className="quiet-text">{shortValue(job.summary?.source_file || job.path)}</span>
          </div>
          <span className={warnings.length ? "export-status-chip warn" : "export-status-chip ok"}>
            {warnings.length ? `${warnings.length} caveat${warnings.length === 1 ? "" : "s"}` : "clean warning channel"}
          </span>
        </div>
        <div className="export-metric-grid">
          <article className="export-metric-card">
            <span>Selected payload</span>
            <strong>{visibleKeys.length}</strong>
            <small>{properties?.property_keys.length ?? 0} parsed group(s) available</small>
          </article>
          <article className="export-metric-card">
            <span>Table inventory</span>
            <strong>{tables.length}</strong>
            <small>{tableRows} row(s) across selected properties</small>
          </article>
          <article className="export-metric-card">
            <span>Snapshots</span>
            <strong>{snapshotKeys.length}</strong>
            <small>normalized preview view(s)</small>
          </article>
          <article className="export-metric-card">
            <span>Backend artifacts</span>
            <strong>{outputPaths.length}</strong>
            <small>{comparisonPath ? "comparison report available" : "no comparison report"}</small>
          </article>
          <article className="export-metric-card">
            <span>Warnings</span>
            <strong>{warnings.length}</strong>
            <small>parser notes travel with package metadata</small>
          </article>
        </div>
      </section>

      <section className="export-readiness-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Package readiness</p>
            <h3>Before this leaves the Workbench</h3>
          </div>
        </div>
        <div className="export-readiness-grid">
          {readinessRows.map((row) => (
            <article key={row.label} className={`export-readiness-card ${row.status}`}>
              <span>{provenanceStatusLabel(row.status)}</span>
              <strong>{row.label}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
      </section>

      <section className="export-assets-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Portable assets</p>
            <h3>Client-side package files</h3>
          </div>
        </div>
        <div className="export-asset-grid">
          {assetRows.map((asset) => (
            <article key={asset.id} className={`export-asset-card ${asset.status}`}>
              <span>{asset.kind}</span>
              <strong>{asset.label}</strong>
              <small>{asset.detail}</small>
              <code>{asset.filename ?? "not available"}</code>
              <button type="button" disabled={!asset.onDownload} onClick={asset.onDownload}>
                {asset.actionLabel ?? "Download"}
              </button>
            </article>
          ))}
        </div>
      </section>

      <section className="export-writer-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Backend writer contract</p>
            <h3>Parser-produced artifacts</h3>
          </div>
        </div>
        <div className="export-writer-grid">
          {writerRows.map((row) => (
            <article key={row.label} className={`export-writer-card ${row.status}`}>
              <span>{provenanceStatusLabel(row.status)}</span>
              <strong>{row.label}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
        {outputPaths.length ? (
          <div className="outputs-list export-output-list">
            {outputPaths.map((path) => <code key={path}>{path}</code>)}
          </div>
        ) : <p className="quiet-text">No backend artifacts were written in this parse run; enable JSON/CSV/Markdown/HDF5 in the inspector before parsing to create file-system outputs.</p>}
        {comparisonPath && <code>{comparisonPath}</code>}
      </section>

      <section className="export-table-panel wb-panel">
        <div className="canvas-toolbar">
          <div>
            <p className="eyebrow">Table manifest</p>
            <h3>Row-level data included in CSV export</h3>
          </div>
        </div>
        <div className="export-table-list">
          {tables.slice(0, 12).map((table) => (
            <div key={table.id} className="export-table-row">
              <strong>{compactTableTitle(table.title)}</strong>
              <span>{table.rows.length} row(s)</span>
              <small>{table.columns.slice(0, 5).join(", ")}</small>
            </div>
          ))}
        </div>
        {tables.length > 12 && <p className="quiet-text">Showing 12 of {tables.length} table dataset(s); the CSV export includes every visible table.</p>}
      </section>
    </div>
  );
}


function PropertyDataPane({ title, value }: { title: string; value: unknown }) {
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

function JsonPreviewBlock({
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

function SummaryField({ label, value }: { label: string; value: string | number | boolean | null | undefined }) {
  return (
    <div className="summary-field">
      <span>{label}</span>
      <strong>{value === null || value === undefined || value === "" ? "N/A" : String(value)}</strong>
    </div>
  );
}

function getMetadataObject(properties: PropertiesResponse | null) {
  const metadata = properties?.properties.metadata;
  return isPlainObject(metadata) ? metadata : null;
}

function getBasisSetObject(properties: PropertiesResponse | null) {
  const basis = properties?.properties.basis_set;
  return isPlainObject(basis) ? basis : null;
}

function getJobSnapshotObject(properties: PropertiesResponse | null) {
  const snapshot = properties?.properties.job_snapshot;
  return isPlainObject(snapshot) ? snapshot : null;
}

function getDensityObject(properties: PropertiesResponse | null) {
  const density = properties?.properties.density_analysis;
  return isPlainObject(density) ? density : null;
}

function getRecord(value: unknown): Record<string, unknown> {
  return isPlainObject(value) ? value : {};
}

function getArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function firstNumber(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = toNumber(value);
    if (numeric !== null) {
      return numeric;
    }
  }
  return null;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isComplexValue(value: unknown) {
  return Array.isArray(value) || isPlainObject(value);
}

function toNumber(value: unknown) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function shortValue(value: unknown) {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toPrecision(7);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "string") {
    return value.length > 110 ? `${value.slice(0, 107)}...` : value;
  }
  if (Array.isArray(value)) {
    return `${value.length} row${value.length === 1 ? "" : "s"}`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    return `${keys.length} field${keys.length === 1 ? "" : "s"}`;
  }
  return String(value);
}

function formatNumber(value: unknown, digits: number, suffix: string) {
  if (typeof value === "number") {
    return `${value.toFixed(digits)}${suffix}`;
  }
  if (value === null || value === undefined || value === "") {
    return "";
  }
  return `${value}${suffix}`;
}

function formatNullableNumber(value: unknown, digits: number) {
  const numeric = toNumber(value);
  return numeric === null ? "N/A" : numeric.toFixed(digits);
}

function formatPropertyTitle(key: string) {
  return normalizeDisplayUnits(key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase()));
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

function previewValue(value: unknown) {
  if (Array.isArray(value)) {
    return value.length ? shortValue(value[0]) : "No rows";
  }
  if (isPlainObject(value)) {
    const parts = Object.entries(value)
      .filter(([, nested]) => !isComplexValue(nested))
      .slice(0, 4)
      .map(([key, nested]) => `${key}: ${shortValue(nested)}`);
    return parts.length ? parts.join(" | ") : "Nested parsed data";
  }
  return shortValue(value);
}

function compactTableTitle(title: string) {
  const pieces = title.split(" / ").map((piece) => piece.trim()).filter(Boolean);
  if (pieces.length <= 2) {
    return truncateText(normalizeDisplayUnits(title), 56);
  }
  const compact = pieces.slice(-2).join(" / ");
  return truncateText(normalizeDisplayUnits(compact), 56);
}

function normalizeDisplayUnits(text: string) {
  return text.replace(/\bAngstrom\b/g, ANGSTROM);
}

function keyMatchesView(key: string, view: WorkspaceView) {
  const lower = key.toLowerCase();
  const patterns: Record<WorkspaceView, string[]> = {
    overview: [],
    setup: ["metadata", "context", "basis_set", "job_snapshot", "source_file", "input", "method", "basis"],
    scf: ["scf"],
    spectra: ["spectra", "spectrum", "absorption", "cd"],
    orbitals: ["orbital", "mo", "frontier"],
    nbo: ["nbo", "npa", "natural", "wiberg", "nbi", "nlmo", "nho", "cmo"],
    geometry: ["geometry", "final_snapshot", "coordinates"],
    bonding: ["mayer", "bond_order", "bond orders", "wiberg", "nbi", "natural_binding", "lmo_bond", "nlmo_bond"],
    charges: ["mulliken", "loewdin", "hirshfeld", "mbis", "chelpg", "npa", "charge", "spin_population", "spin density"],
    electrostatics: ["dipole", "solvation", "cpcm", "smd", "alpb", "cosmors"],
    solvation: ["solvation", "cpcm", "smd", "alpb", "cosmors", "solvent"],
    optimization: ["geom_opt", "optimization", "trajectory", "job_series"],
    conformers: ["goat"],
    scan: ["surface_scan"],
    populations: ["population", "mulliken", "loewdin", "mayer", "hirshfeld", "mbis", "chelpg", "nbo", "npa", "charge", "spin", "bond"],
    density: ["density_analysis"],
    vibrations: ["vibrations", "frequency", "frequencies", "ir_spectrum", "normal_mode"],
    excited: ["tddft", "cis", "excited", "eom", "steom", "rocis", "states"],
    transition_orbitals: ["tddft", "eom_steom", "nto", "natural_transition", "transition_orbital"],
    multireference: ["casscf", "nevpt2", "qd", "soc"],
    coupled: ["coupled_cluster", "eom_steom"],
    epr: ["epr"],
    tables: [],
    provenance: [],
    raw: [],
    exports: []
  };
  return (patterns[view] ?? []).some((pattern) => lower.includes(pattern));
}

function isGeometryTable(table: TableDataset) {
  const context = `${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
  return /geometry|coordinate|cartesian/.test(context) && Boolean(getGeometryColumns(table));
}

function collectColumns(rows: Record<string, unknown>[]) {
  const columns: string[] = [];
  for (const row of rows.slice(0, 12)) {
    for (const [key, value] of Object.entries(row)) {
      if (!columns.includes(key) && !isComplexValue(value)) {
        columns.push(key);
      }
    }
  }
  return columns.length ? columns : Object.keys(rows[0] ?? {}).slice(0, 8);
}

function selectedPropertyObject(properties: PropertiesResponse, visibleKeys: string[]) {
  return Object.fromEntries(
    visibleKeys
      .filter((key) => key in properties.properties)
      .map((key) => [key, properties.properties[key]])
  );
}

function downloadFile(filename: string, mimeType: string, content: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function downloadCsv(filename: string, rows: Record<string, unknown>[], columns: string[]) {
  downloadFile(filename, "text/csv", rowsToCsv(rows, columns));
}

function rowsToCsv(rows: Record<string, unknown>[], columns: string[]) {
  const header = columns.map(csvEscape).join(",");
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(","));
  return [header, ...body].join("\n");
}

function csvEscape(value: unknown) {
  const text = csvCellText(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function csvCellText(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (Array.isArray(value) || isPlainObject(value)) {
    return JSON.stringify(value);
  }
  return String(value);
}

function downloadJson(filename: string, value: unknown) {
  downloadFile(filename, "application/json", JSON.stringify(value, null, 2));
}

function downloadTablesCsv(tables: TableDataset[]) {
  if (tables.length === 0) {
    return;
  }
  const content = tables
    .map((table) => [
      `# ${table.title}`,
      rowsToCsv(table.rows, table.columns)
    ].join("\n"))
    .join("\n\n");
  downloadFile("orca-workbench-selected-tables.csv", "text/csv", content);
}

function safeFileName(name: string) {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80) || "orca-workbench-table";
}

function buildJsonPreview(value: unknown, maxChars: number) {
  const text = JSON.stringify(value, null, 2);
  if (text.length <= maxChars) {
    return { text, truncated: false, fullLength: text.length };
  }
  return {
    text: `${text.slice(0, maxChars)}\n\n... truncated preview ...`,
    truncated: true,
    fullLength: text.length
  };
}

function buildExportReuseManifest({
  job,
  properties,
  visibleKeys,
  tables,
  provenance,
  snapshots,
  metadata,
  jobSnapshot,
  finalSnapshot,
  warnings
}: {
  job: WorkbenchJob;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  warnings: string[];
}) {
  const sourceFile = job.summary?.source_file || job.path;
  return {
    "@context": [
      "https://w3id.org/ro/crate/1.1/context",
      "https://molssi.org/qcschema"
    ],
    "@type": "Dataset",
    name: `ORCA Workbench reuse package: ${job.name}`,
    description: "Client-side manifest generated by ORCA Workbench from ORCA Parser structured output.",
    generated_at: new Date().toISOString(),
    generator: {
      name: "ORCA Workbench",
      role: "parser-backed scientific visualization and export surface"
    },
    source: {
      file: sourceFile,
      job_id: job.id,
      input_name: metadata.input_name ?? null,
      source_relpath: metadata.source_relpath ?? null
    },
    molecule: {
      charge: jobSnapshot.charge ?? metadata.charge ?? job.summary?.charge ?? null,
      multiplicity: jobSnapshot.multiplicity ?? metadata.multiplicity ?? job.summary?.multiplicity ?? null,
      electrons: metadata.n_electrons ?? null,
      coordinate_source: metadata.input_structure_source ?? metadata.input_structure_type ?? null
    },
    model: {
      method: jobSnapshot.method ?? metadata.method ?? job.summary?.method ?? null,
      basis: jobSnapshot.basis_set ?? metadata.basis_set ?? job.summary?.basis_set ?? null,
      auxiliary_basis: metadata.aux_basis_set ?? null,
      reference: jobSnapshot.reference_type ?? metadata.reference_type ?? job.summary?.reference ?? null,
      solvent_model: metadata.solvent_model ?? null,
      orca_version: metadata.orca_version ?? null
    },
    parser_payload: {
      selected_property_keys: visibleKeys,
      available_property_keys: properties?.property_keys ?? [],
      snapshot_views: Object.keys(snapshots?.snapshots ?? {}),
      final_snapshot_selection: finalSnapshot.selection ?? finalSnapshot.snapshot_selection ?? null,
      provenance_text_available: Boolean(provenance?.text)
    },
    assets: [
      {
        file: "orca-workbench-selected-properties.json",
        type: "application/json",
        description: "Selected ORCA Parser property groups."
      },
      {
        file: "orca-workbench-selected-tables.csv",
        type: "text/csv",
        description: "All visible row-level table datasets concatenated with dataset headings."
      },
      {
        file: "orca-workbench-reuse-readme.md",
        type: "text/markdown",
        description: "Human-readable package summary and caveats."
      },
      {
        file: "orca-workbench-provenance.txt",
        type: "text/plain",
        description: "Parser provenance appendix."
      }
    ],
    tables: tables.map((table) => ({
      id: table.id,
      title: table.title,
      property_key: table.propertyKey,
      path: table.path,
      rows: table.rows.length,
      columns: table.columns
    })),
    backend_artifacts: job.output_paths ?? [],
    warnings
  };
}

function buildProvenanceAuditProtocolManifest({
  job,
  properties,
  visibleKeys,
  tables,
  provenance,
  snapshots,
  metadata,
  jobSnapshot,
  finalSnapshot,
  basis,
  warnings,
  inputKeywords,
  inputBlocks,
  parsedSections,
  snapshotKeys,
  lineageSteps,
  recordRows,
  readinessRows,
  rawText
}: {
  job: WorkbenchJob;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  density: Record<string, unknown>;
  basis: Record<string, unknown>;
  warnings: string[];
  inputKeywords: string[];
  inputBlocks: string[];
  parsedSections: string[];
  snapshotKeys: string[];
  lineageSteps: ProvenanceAuditStep[];
  recordRows: ProvenanceRecordRow[];
  readinessRows: ProvenanceRecordRow[];
  rawText: string;
}): ProvenanceAuditProtocolManifest {
  const summaryRecord = getRecord(job.summary);
  const sourcePath = String(job.summary?.source_file || job.path || "");
  const sourceRelpath = shortValue(summaryRecord.source_relpath ?? metadata.source_relpath ?? metadata.source_file);
  const parserSections = parsedSections.length ? parsedSections : properties?.property_keys ?? [];
  const tableRows = tables.reduce((sum, table) => sum + table.rows.length, 0);
  const method = shortValue(jobSnapshot.level_of_theory ?? metadata.level_of_theory ?? job.summary?.method);
  const basisLabel = shortValue(metadata.basis_set ?? jobSnapshot.basis_set ?? getRecord(basis.summary).basis_set ?? job.summary?.basis_set);
  const sourceId = `orca-output:${safeFileName(sourceRelpath !== "N/A" ? sourceRelpath : sourcePath || job.name)}`;
  const parserJsonId = "orca-workbench-selected-properties.json";
  const tablePackageId = "orca-workbench-selected-tables.csv";
  const provenanceTextId = "orca-workbench-provenance.txt";
  const snapshotId = "orca-workbench-normalized-snapshots";
  const snapshotViewKeys = snapshotKeys.length ? snapshotKeys : Object.keys(snapshots?.snapshots ?? {});
  const parseActivityId = `parse:${safeFileName(job.id || job.name || "orca-job")}`;
  const workbenchActivityId = `workbench-audit:${safeFileName(job.id || job.name || "orca-job")}`;
  const backendArtifacts = job.output_paths ?? [];
  const hasPersistentIdentifier = Boolean(metadata.doi || metadata.identifier || metadata.inchi_key || metadata.canonical_smiles);
  const hasMachineReadable = Boolean(properties && properties.property_keys.length);
  const hasCommunitySchema = Boolean(parserSections.length || snapshotViewKeys.length || tables.length);
  const hasDetailedProvenance = recordRows.some((row) => /source|creator|input|model/i.test(row.label)) && rawText.length > 20;
  const fairDimensions = [
    {
      dimension: "Findable",
      status: hasPersistentIdentifier ? "ok" : "warn",
      detail: hasPersistentIdentifier
        ? "A persistent molecular/job identifier is present in metadata."
        : "Workbench has a source path, but DOI/hash-level persistent identifiers should be added for deposited datasets."
    },
    {
      dimension: "Accessible",
      status: hasMachineReadable ? "ok" : "warn",
      detail: hasMachineReadable
        ? "Selected JSON, tables, provenance text, and manifest downloads are available from the Workbench."
        : "Machine-readable parser payload has not been loaded."
    },
    {
      dimension: "Interoperable",
      status: hasCommunitySchema ? "ok" : "warn",
      detail: "Payload is mapped to parser sections, tables, snapshots, QCSchema-style cues, PROV relations, and RO-Crate-like entities."
    },
    {
      dimension: "Reusable",
      status: hasDetailedProvenance && !warnings.length ? "ok" : hasDetailedProvenance ? "warn" : "missing",
      detail: warnings.length
        ? `${warnings.length} parser warning(s) must travel with any exported dataset.`
        : "Method, input, source, parser surface, snapshots, warnings, and provenance appendix are attached."
    }
  ];
  const propertySections = parserSections.filter((key) => !/metadata|snapshot|geometry|basis|scf/i.test(key));
  const wavefunctionSections = parserSections.filter((key) => /scf|orbital|density|nbo|casscf|coupled|eom|steom/i.test(key));
  const geometryState = tables.some(isGeometryTable) || Object.keys(finalSnapshot).length ? "topology/geometry evidence present" : "topology not resolved";
  const roCrateDataEntities: Array<Record<string, unknown>> = [
    { "@id": sourceId, "@type": "File", name: job.name, encodingFormat: "text/plain", description: "Raw ORCA output used as the primary source." },
    { "@id": parserJsonId, "@type": "File", name: "Selected ORCA Parser JSON", encodingFormat: "application/json", about: parserSections },
    { "@id": tablePackageId, "@type": "File", name: "Selected Workbench tables", encodingFormat: "text/csv", rows: tableRows, tableCount: tables.length },
    { "@id": provenanceTextId, "@type": "File", name: "Parser provenance appendix", encodingFormat: "text/plain", chars: rawText.length }
  ];
  if (snapshotViewKeys.length) {
    roCrateDataEntities.push({ "@id": snapshotId, "@type": "Dataset", name: "Normalized snapshot views", hasPart: snapshotViewKeys });
  }
  for (const path of backendArtifacts.slice(0, 12)) {
    roCrateDataEntities.push({ "@id": String(path), "@type": "File", name: shortValue(path), description: "Backend writer artifact produced by ORCA Workbench." });
  }

  return {
    schema: "orca-workbench/provenance-audit-protocol/v1",
    createdBy: "ORCA Workbench Provenance plugin",
    source: {
      sourcePath,
      sourceRelpath,
      orcaVersion: shortValue(metadata.orca_version),
      host: shortValue(metadata.host ?? metadata.working_dir),
      startedAt: shortValue(metadata.start_time ?? summaryRecord.started_at ?? summaryRecord.start_time),
      inputName: shortValue(metadata.input_name ?? metadata.input_file),
      inputKeywords,
      inputBlocks
    },
    provModel: {
      namespace: "http://www.w3.org/ns/prov#",
      entities: [
        { id: sourceId, type: "prov:Entity", label: "Raw ORCA output", location: sourcePath, primarySource: true },
        { id: parserJsonId, type: "prov:Entity", label: "Parser-normalized JSON", sections: parserSections },
        { id: tablePackageId, type: "prov:Collection", label: "Extracted row tables", tableCount: tables.length, rowCount: tableRows },
        { id: snapshotId, type: "prov:Collection", label: "Normalized snapshots", members: snapshotViewKeys },
        { id: provenanceTextId, type: "prov:Entity", label: "Provenance appendix", chars: rawText.length }
      ],
      activities: [
        { id: parseActivityId, type: "prov:Activity", label: "ORCA Parser normalization", used: sourceId, generated: [parserJsonId, tablePackageId, snapshotId] },
        { id: workbenchActivityId, type: "prov:Activity", label: "ORCA Workbench scientific audit", used: [parserJsonId, tablePackageId, snapshotId], generated: "orca-provenance-audit-protocol.json" }
      ],
      agents: [
        { id: "software:orca", type: "prov:SoftwareAgent", label: shortValue(metadata.orca_version ? `ORCA ${metadata.orca_version}` : "ORCA") },
        { id: "software:orca-parser", type: "prov:SoftwareAgent", label: "ORCA Parser" },
        { id: "software:orca-workbench", type: "prov:SoftwareAgent", label: "ORCA Workbench" }
      ],
      relations: [
        { predicate: "prov:used", subject: parseActivityId, object: sourceId },
        { predicate: "prov:wasGeneratedBy", subject: parserJsonId, object: parseActivityId },
        { predicate: "prov:wasDerivedFrom", subject: parserJsonId, object: sourceId },
        { predicate: "prov:wasGeneratedBy", subject: tablePackageId, object: parseActivityId },
        { predicate: "prov:wasAssociatedWith", subject: parseActivityId, object: "software:orca-parser" },
        { predicate: "prov:wasAssociatedWith", subject: workbenchActivityId, object: "software:orca-workbench" }
      ]
    },
    roCrateDraft: {
      context: "https://w3id.org/ro/crate/1.2/context",
      rootDataEntity: {
        "@id": "./",
        "@type": "Dataset",
        name: `ORCA Workbench reuse package for ${job.name}`,
        hasPart: roCrateDataEntities.map((entity) => entity["@id"]),
        about: method,
        conformsTo: ["RO-Crate 1.2", "PROV-O", "QCSchema-inspired Workbench payload"]
      },
      dataEntities: roCrateDataEntities,
      contextualEntities: [
        { "@id": "software:orca", "@type": "SoftwareApplication", name: shortValue(metadata.orca_version ? `ORCA ${metadata.orca_version}` : "ORCA") },
        { "@id": "software:orca-parser", "@type": "SoftwareApplication", name: "ORCA Parser" },
        { "@id": "software:orca-workbench", "@type": "SoftwareApplication", name: "ORCA Workbench" }
      ]
    },
    fairReadiness: {
      rows: readinessRows,
      dimensions: fairDimensions
    },
    qcschemaMapping: {
      topology: geometryState,
      model: method,
      basis: basisLabel,
      properties: propertySections,
      wavefunction: wavefunctionSections,
      tables: tables.length,
      snapshots: snapshotViewKeys
    },
    parserPayload: {
      parsedSections: parserSections,
      visibleSections: visibleKeys,
      tableCount: tables.length,
      tableRows,
      warningCount: warnings.length,
      warnings,
      backendArtifacts,
      rawAppendixChars: provenance?.text?.length ?? rawText.length
    },
    reproducibility: {
      auditRows: recordRows,
      lineageSteps,
      caveats: [
        "This protocol records parser-normalized provenance; it does not replace the original ORCA output or input file.",
        "Source paths are local identifiers unless paired with a DOI, content hash, repository accession, or archive metadata.",
        "Parser warnings, final-snapshot selection, visible-section scope, and backend artifact inventory must travel with exported figures and tables."
      ],
      exports: [
        "orca-provenance-audit-protocol.json",
        "orca-workbench-selected-properties.json",
        "orca-workbench-selected-tables.csv",
        "orca-workbench-reuse-manifest.json",
        "orca-workbench-provenance.txt"
      ],
      researchAnchors: [
        "https://www.w3.org/TR/prov-o/",
        "https://www.researchobject.org/ro-crate/specification/1.2/",
        "https://www.go-fair.org/fair-principles/",
        "https://molssi-qc-schema.readthedocs.io/en/latest/",
        "https://nomad-lab.eu/prod/v1/docs/explanation/basics.html"
      ]
    }
  };
}

function buildExportReadme({
  job,
  properties,
  visibleKeys,
  tables,
  provenance,
  snapshots,
  metadata,
  jobSnapshot,
  finalSnapshot,
  warnings,
  comparisonPath,
  exportOptions
}: {
  job: WorkbenchJob;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  warnings: string[];
  comparisonPath: string | null;
  exportOptions: ExportOptions;
}) {
  const tableRows = tables.reduce((sum, table) => sum + table.rows.length, 0);
  const lines = [
    `# ORCA Workbench Reuse Package`,
    "",
    `Source: ${job.summary?.source_file || job.path}`,
    `Job: ${job.summary?.job_name || job.name}`,
    `Generated: ${new Date().toISOString()}`,
    "",
    "## Calculation",
    "",
    `- Method/basis: ${shortValue(jobSnapshot.level_of_theory ?? metadata.level_of_theory ?? job.summary?.method)}`,
    `- Reference: ${shortValue(jobSnapshot.reference_type ?? metadata.reference_type ?? job.summary?.reference)}`,
    `- Charge/multiplicity: ${shortValue(jobSnapshot.charge ?? metadata.charge ?? job.summary?.charge)} / ${shortValue(jobSnapshot.multiplicity ?? metadata.multiplicity ?? job.summary?.multiplicity)}`,
    `- ORCA version: ${shortValue(metadata.orca_version)}`,
    `- Coordinate source: ${shortValue(metadata.input_structure_source ?? metadata.input_structure_type)}`,
    `- Final snapshot: ${shortValue(finalSnapshot.selection ?? finalSnapshot.snapshot_selection)}`,
    "",
    "## Included Client-Side Files",
    "",
    "- `orca-workbench-selected-properties.json`: selected parser-normalized property groups.",
    "- `orca-workbench-selected-tables.csv`: visible row-level table datasets.",
    "- `orca-workbench-reuse-manifest.json`: package inventory and metadata.",
    "- `orca-workbench-provenance.txt`: raw parser provenance appendix.",
    "",
    "## Payload Inventory",
    "",
    `- Selected property groups: ${visibleKeys.length} of ${properties?.property_keys.length ?? 0}`,
    `- Table datasets: ${tables.length}`,
    `- Table rows: ${tableRows}`,
    `- Snapshot views: ${Object.keys(snapshots?.snapshots ?? {}).length}`,
    `- Parser provenance text: ${provenance?.text ? "available" : "not available"}`,
    "",
    "## Backend Writer Settings From This Session",
    "",
    `- JSON: ${exportOptions.write_json ? "requested" : "not requested"}`,
    `- CSV: ${exportOptions.write_csv ? "requested" : "not requested"}`,
    `- Markdown: ${exportOptions.write_markdown ? "requested" : "not requested"}`,
    `- HDF5: ${exportOptions.write_hdf5 ? "requested" : "not requested"}`,
    `- comparison.md: ${exportOptions.compare_markdown ? "requested" : "not requested"}`,
    `- Detail scope: ${exportOptions.detail_scope}`,
    "",
    "## Backend Artifacts",
    "",
    ...(job.output_paths?.length ? job.output_paths.map((path) => `- ${path}`) : ["- No backend artifacts were written in this parse run."]),
    ...(comparisonPath ? ["", `Comparison report: ${comparisonPath}`] : []),
    "",
    "## Warnings And Caveats",
    "",
    ...(warnings.length ? warnings.map((warning) => `- ${warning}`) : ["- No parser warnings were reported."]),
    "",
    "## Table Manifest",
    "",
    ...(tables.length ? tables.slice(0, 20).map((table) => `- ${table.title}: ${table.rows.length} row(s), columns ${table.columns.slice(0, 8).join(", ")}`) : ["- No visible table datasets were selected."])
  ];
  return lines.join("\n");
}

function buildExportWriterRows(exportOptions: ExportOptions, outputPaths: string[], comparisonPath: string | null): ProvenanceRecordRow[] {
  const hasOutput = (extensions: string[]) => outputPaths.some((path) => extensions.some((extension) => path.toLowerCase().endsWith(extension)));
  const writer = (label: string, requested: boolean, written: boolean, detail: string): ProvenanceRecordRow => ({
    label,
    value: "",
    detail: requested
      ? written
        ? `${detail}; artifact written by backend`
        : `${detail}; requested, but no matching artifact path was returned`
      : `${detail}; not requested for this parse run`,
    status: written ? "ok" : requested ? "warn" : "warn"
  });
  return [
    writer("JSON writer", exportOptions.write_json, hasOutput([".json", ".json.gz"]), "full structured parser payload"),
    writer("CSV writer", exportOptions.write_csv, hasOutput([".csv"]), "row-level table export"),
    writer("Markdown writer", exportOptions.write_markdown, hasOutput([".md", ".markdown"]), "human-readable parser report"),
    writer("HDF5 writer", exportOptions.write_hdf5, hasOutput([".h5", ".hdf5"]), "hierarchical scientific data container"),
    writer("Comparison report", exportOptions.compare_markdown, Boolean(comparisonPath), "cross-file Markdown comparison")
  ];
}

function buildExportReadinessRows({
  job,
  properties,
  visibleKeys,
  tables,
  provenance,
  snapshots,
  warnings,
  metadata,
  jobSnapshot
}: {
  job: WorkbenchJob;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  warnings: string[];
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
}): ProvenanceRecordRow[] {
  const hasModel = Boolean(metadata.method ?? jobSnapshot.method) && Boolean(metadata.basis_set ?? jobSnapshot.basis_set);
  const hasMolecule = metadata.charge !== undefined || jobSnapshot.charge !== undefined;
  return [
    {
      label: "Source anchored",
      value: "",
      detail: job.path ? truncateText(job.path, 120) : "source path missing",
      status: job.path ? "ok" : "missing"
    },
    {
      label: "Model metadata",
      value: "",
      detail: hasModel ? `${shortValue(metadata.method ?? jobSnapshot.method)}/${shortValue(metadata.basis_set ?? jobSnapshot.basis_set)}` : "method or basis missing",
      status: hasModel ? "ok" : "missing"
    },
    {
      label: "Molecule metadata",
      value: "",
      detail: hasMolecule ? `charge ${shortValue(metadata.charge ?? jobSnapshot.charge)}, mult ${shortValue(metadata.multiplicity ?? jobSnapshot.multiplicity)}` : "charge/multiplicity missing",
      status: hasMolecule ? "ok" : "missing"
    },
    {
      label: "Selected data",
      value: "",
      detail: `${visibleKeys.length} property group(s) selected for export`,
      status: visibleKeys.length ? "ok" : "missing"
    },
    {
      label: "Row tables",
      value: "",
      detail: tables.length ? `${tables.length} table dataset(s) ready for CSV` : "no visible table rows selected",
      status: tables.length ? "ok" : "warn"
    },
    {
      label: "Provenance attached",
      value: "",
      detail: provenance?.text ? "parser provenance appendix available" : "provenance text not loaded",
      status: provenance?.text ? "ok" : "warn"
    },
    {
      label: "Snapshot context",
      value: "",
      detail: `${Object.keys(snapshots?.snapshots ?? {}).length} normalized snapshot view(s) available`,
      status: Object.keys(snapshots?.snapshots ?? {}).length ? "ok" : "warn"
    },
    {
      label: "Caveats carried",
      value: "",
      detail: warnings.length ? `${warnings.length} parser warning(s) included in manifest and README` : "no parser warnings reported",
      status: warnings.length ? "warn" : "ok"
    }
  ];
}

function buildProvenanceAuditSteps({
  job,
  metadata,
  jobSnapshot,
  finalSnapshot,
  density,
  properties,
  tables,
  warnings,
  snapshotKeys
}: {
  job: WorkbenchJob;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  density: Record<string, unknown>;
  properties: PropertiesResponse | null;
  tables: TableDataset[];
  warnings: string[];
  snapshotKeys: string[];
}): ProvenanceAuditStep[] {
  const inputKeywords = toStringArray(metadata.input_keywords);
  const inputBlocks = toStringArray(metadata.input_blocks);
  const method = jobSnapshot.method ?? metadata.method ?? job.summary?.method;
  const basis = jobSnapshot.basis_set ?? metadata.basis_set ?? job.summary?.basis_set;
  const source = job.summary?.source_file || job.path || metadata.source_relpath;
  const sourceDisplay = metadata.source_relpath || job.name || source;
  const charge = jobSnapshot.charge ?? metadata.charge ?? job.summary?.charge;
  const multiplicity = jobSnapshot.multiplicity ?? metadata.multiplicity ?? job.summary?.multiplicity;
  const densitySummary = getDensitySummaryRecord(density);
  const densityKinds = toStringArray(densitySummary.density_kinds);
  const sidecarRoles = toStringArray(densitySummary.sidecar_roles);
  return [
    {
      label: "Source located",
      detail: sourceDisplay ? truncateText(String(sourceDisplay), 92) : "No source path exposed by the backend.",
      evidence: source ? "Full source path available in reproducibility record" : "Findable audit anchor missing",
      status: source ? "ok" : "missing"
    },
    {
      label: "Input contract parsed",
      detail: `${inputKeywords.length} keyword(s), ${inputBlocks.length} block(s), charge/multiplicity ${shortValue(charge)} / ${shortValue(multiplicity)}`,
      evidence: shortValue(metadata.input_name ?? metadata.input_structure_source ?? metadata.input_structure_type),
      status: inputKeywords.length && charge !== undefined && multiplicity !== undefined ? "ok" : "warn"
    },
    {
      label: "Model chemistry normalized",
      detail: `${shortValue(method)}/${shortValue(basis)}; ${shortValue(jobSnapshot.reference_type ?? metadata.reference_type ?? job.summary?.reference)}`,
      evidence: shortValue(metadata.aux_basis_set ?? metadata.solvent_model ?? metadata.reported_basis_set),
      status: method && basis ? "ok" : "missing"
    },
    {
      label: "Parser sections materialized",
      detail: `${properties?.property_keys.length ?? 0} property group(s), ${tables.length} table dataset(s)`,
      evidence: (properties?.property_keys ?? []).slice(0, 6).map(formatPropertyTitle).join(", ") || "No properties loaded",
      status: properties?.property_keys.length ? "ok" : "missing"
    },
    {
      label: "Final scientific snapshot selected",
      detail: shortValue(finalSnapshot.selection ?? finalSnapshot.snapshot_selection ?? jobSnapshot.calculation_family),
      evidence: toStringArray(finalSnapshot.charge_schemes).join(", ") || "snapshot metadata only",
      status: Object.keys(finalSnapshot).length ? "ok" : "warn"
    },
    {
      label: "Density and sidecar context checked",
      detail: densityKinds.length ? `${densityKinds.join(", ")} density context` : "No density-analysis summary exposed.",
      evidence: sidecarRoles.length ? sidecarRoles.join(", ") : shortValue(densitySummary.sidecar_file_count),
      status: densityKinds.length || sidecarRoles.length ? "ok" : "warn"
    },
    {
      label: "Reusable payload available",
      detail: `${snapshotKeys.length} snapshot view(s), ${(job.output_paths ?? []).length} backend artifact(s)`,
      evidence: "Raw JSON and table exports remain available from Workbench",
      status: snapshotKeys.length || tables.length || (job.output_paths ?? []).length ? "ok" : "warn"
    },
    {
      label: "Warnings surfaced",
      detail: warnings.length ? `${warnings.length} parser note(s) require interpretation` : "No parser warnings reported.",
      evidence: warnings[0] ? truncateText(warnings[0], 130) : "clear parser warning channel",
      status: warnings.length ? "warn" : "ok"
    }
  ];
}

function buildProvenanceRecordRows({
  job,
  metadata,
  jobSnapshot,
  finalSnapshot,
  density,
  basis,
  properties,
  tables,
  visibleKeys,
  parsedSections,
  inputKeywords,
  inputBlocks
}: {
  job: WorkbenchJob;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  density: Record<string, unknown>;
  basis: Record<string, unknown>;
  properties: PropertiesResponse | null;
  tables: TableDataset[];
  visibleKeys: string[];
  parsedSections: string[];
  inputKeywords: string[];
  inputBlocks: string[];
}): ProvenanceRecordRow[] {
  const outputPaths = job.output_paths ?? [];
  const basisFunctions = basis.n_basis_functions ?? metadata.n_basis_functions;
  const densitySummary = getDensitySummaryRecord(density);
  const rows: ProvenanceRecordRow[] = [
    {
      label: "Source file",
      value: shortValue(job.summary?.source_file || job.path),
      detail: shortValue(metadata.source_relpath ?? metadata.job_id ?? job.id),
      status: job.path ? "ok" : "missing"
    },
    {
      label: "Creator / version",
      value: metadata.orca_version ? `ORCA ${shortValue(metadata.orca_version)}` : "ORCA version missing",
      detail: `host ${shortValue(metadata.host)}; started ${shortValue(metadata.start_time)}`,
      status: metadata.orca_version ? "ok" : "warn"
    },
    {
      label: "Input and coordinates",
      value: shortValue(metadata.input_name ?? metadata.input_structure_source ?? metadata.input_structure_type),
      detail: `${inputKeywords.length} keyword(s), ${inputBlocks.length} named block(s)`,
      status: inputKeywords.length || metadata.input_structure_source ? "ok" : "warn"
    },
    {
      label: "Molecule state",
      value: `charge ${shortValue(jobSnapshot.charge ?? metadata.charge ?? job.summary?.charge)}, mult ${shortValue(jobSnapshot.multiplicity ?? metadata.multiplicity ?? job.summary?.multiplicity)}`,
      detail: `${shortValue(metadata.n_electrons)} electron(s); symmetry ${shortValue(getRecord(metadata.symmetry).use_sym_label ?? job.summary?.symmetry)}`,
      status: metadata.charge !== undefined || jobSnapshot.charge !== undefined ? "ok" : "missing"
    },
    {
      label: "Model chemistry",
      value: shortValue(jobSnapshot.level_of_theory ?? metadata.level_of_theory ?? job.summary?.method),
      detail: `${shortValue(jobSnapshot.reference_type ?? metadata.reference_type ?? job.summary?.reference)}; ${shortValue(metadata.solvent_model)}`,
      status: metadata.method || jobSnapshot.method ? "ok" : "missing"
    },
    {
      label: "Basis inventory",
      value: `${shortValue(metadata.basis_set ?? jobSnapshot.basis_set)} / ${shortValue(metadata.aux_basis_set)}`,
      detail: `${shortValue(basisFunctions)} functions; ${shortValue(basis.n_shells)} shells; ${shortValue(basis.max_angular_momentum)} angular ceiling`,
      status: metadata.basis_set || jobSnapshot.basis_set ? "ok" : "warn"
    },
    {
      label: "Parser groups",
      value: `${properties?.property_keys.length ?? 0} normalized groups`,
      detail: parsedSections.slice(0, 10).join(", ") || "section list not exposed",
      status: properties?.property_keys.length ? "ok" : "missing"
    },
    {
      label: "Visible audit subset",
      value: `${visibleKeys.length} selected group(s)`,
      detail: visibleKeys.slice(0, 8).map(formatPropertyTitle).join(", ") || "inspector selection is empty",
      status: visibleKeys.length ? "ok" : "warn"
    },
    {
      label: "Final snapshot",
      value: shortValue(finalSnapshot.selection ?? finalSnapshot.snapshot_selection ?? finalSnapshot.state_label),
      detail: toStringArray(finalSnapshot.charge_schemes).join(", ") || "selection details not summarized",
      status: Object.keys(finalSnapshot).length ? "ok" : "warn"
    },
    {
      label: "Density context",
      value: toStringArray(densitySummary.density_kinds).join(", ") || "density context missing",
      detail: `${shortValue(densitySummary.analysis_count)} analysis pass(es); sidecars ${shortValue(densitySummary.sidecar_file_count)}`,
      status: Object.keys(densitySummary).length ? "ok" : "warn"
    },
    {
      label: "Table outputs",
      value: `${tables.length} table dataset(s)`,
      detail: tables.slice(0, 6).map((table) => compactTableTitle(table.title)).join(", ") || "no table rows selected",
      status: tables.length ? "ok" : "warn"
    },
    {
      label: "Backend artifacts",
      value: `${outputPaths.length} written file(s)`,
      detail: outputPaths[0] ? truncateText(outputPaths[0], 120) : "exports can be generated from the Workbench export actions",
      status: outputPaths.length ? "ok" : "warn"
    }
  ];
  return rows;
}

function buildProvenanceReadinessRows({
  job,
  metadata,
  jobSnapshot,
  finalSnapshot,
  properties,
  tables,
  snapshotKeys,
  warnings
}: {
  job: WorkbenchJob;
  metadata: Record<string, unknown>;
  jobSnapshot: Record<string, unknown>;
  finalSnapshot: Record<string, unknown>;
  properties: PropertiesResponse | null;
  tables: TableDataset[];
  snapshotKeys: string[];
  warnings: string[];
}): ProvenanceRecordRow[] {
  const hasMolecule = (metadata.charge !== undefined || jobSnapshot.charge !== undefined) && Boolean(metadata.input_structure_source ?? metadata.input_structure_type);
  const hasModel = Boolean(metadata.method ?? jobSnapshot.method) && Boolean(metadata.basis_set ?? jobSnapshot.basis_set);
  const hasProvenance = Boolean(metadata.orca_version) && Boolean(job.path);
  return [
    {
      label: "Findable",
      value: "",
      detail: job.path ? `source/job id present: ${truncateText(job.path, 110)}` : "source path missing",
      status: job.path ? "ok" : "missing"
    },
    {
      label: "Accessible",
      value: "",
      detail: properties?.property_keys.length ? "structured JSON and selected-property export are available" : "no structured property payload loaded",
      status: properties?.property_keys.length ? "ok" : "missing"
    },
    {
      label: "Interoperable",
      value: "",
      detail: hasMolecule && hasModel ? "molecule, model, keywords, and result groups can be mapped to QCSchema-like fields" : "molecule/model fields are incomplete",
      status: hasMolecule && hasModel ? "ok" : "warn"
    },
    {
      label: "Reusable",
      value: "",
      detail: metadata.input_line && Object.keys(finalSnapshot).length ? "input line and final snapshot selection are visible" : "input line or final snapshot selection is incomplete",
      status: metadata.input_line && Object.keys(finalSnapshot).length ? "ok" : "warn"
    },
    {
      label: "Creator provenance",
      value: "",
      detail: hasProvenance ? `creator/version/source present; ${shortValue(metadata.host)} host context` : "ORCA version or source path missing",
      status: hasProvenance ? "ok" : "warn"
    },
    {
      label: "Row-level reuse",
      value: "",
      detail: tables.length ? `${tables.length} table dataset(s) ready for CSV export` : "no table data selected for row-level export",
      status: tables.length ? "ok" : "warn"
    },
    {
      label: "Normalized snapshots",
      value: "",
      detail: snapshotKeys.length ? `${snapshotKeys.length} preview snapshot(s) available` : "snapshot preview payload not available",
      status: snapshotKeys.length ? "ok" : "warn"
    },
    {
      label: "Interpretation caveats",
      value: "",
      detail: warnings.length ? `${warnings.length} parser note(s) must travel with exported data` : "no parser warnings reported",
      status: warnings.length ? "warn" : "ok"
    }
  ];
}

function provenanceStatusLabel(status: ProvenanceAuditStatus) {
  if (status === "ok") {
    return "ready";
  }
  if (status === "missing") {
    return "missing";
  }
  return "check";
}

function toStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value
    .map((item) => {
      if (typeof item === "string") {
        return item;
      }
      if (typeof item === "number" || typeof item === "boolean") {
        return String(item);
      }
      return "";
    })
    .filter(Boolean);
}

function uniqueStrings(values: string[]) {
  return Array.from(new Set(values.filter(Boolean)));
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

function findExactColumn(columns: string[], needles: string[]) {
  const normalizedNeedles = needles.map((needle) => normalizeColumn(needle));
  return columns.find((column) => normalizedNeedles.includes(normalizeColumn(column)));
}

function normalizeColumn(column: string) {
  return column.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function truncateText(text: string, maxLength: number) {
  return text.length > maxLength ? `${text.slice(0, Math.max(0, maxLength - 1))}...` : text;
}

function getDensitySummaryRecord(density: Record<string, unknown>) {
  const nestedSummary = getRecord(density.summary);
  return Object.keys(nestedSummary).length ? nestedSummary : density;
}
