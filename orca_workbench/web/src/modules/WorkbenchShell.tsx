import { useEffect, useState } from "react";
import type {
  DiscoveredFile,
  ExportOptions,
  PluginOption,
  PropertiesResponse,
  ProvenanceResponse,
  SnapshotResponse,
  WorkbenchJob
} from "../api";
import type { DomainItem, WorkspaceView } from "../workbenchDomain";
import { getWorkbenchModulePlugin } from "../workbenchModules/pluginArchitecture";
import type { TableDataset, WorkbenchModuleContext, WorkbenchModulePlugin } from "../workbenchModules/types";
import { WORKBENCH_INTERFACE_CONTRACT } from "../workbenchModules/types";
import { DomainWorkspace } from "./DataWorkspaces";
import type { TablePageSource } from "../workbenchModules/tableQuerySource";
import { ActiveModuleContractPanel, StatusPill } from "./ModulePanels";
import { formatPropertyTitle } from "./workbenchShared";

// Shell panels own Workbench navigation and parser controls; scientific module
// renderers stay registered through the plugin layer.
export function WorkbenchSidePanel({
  files,
  jobs,
  selectedJob,
  pathText,
  onPathText,
  onDiscover,
  onParse,
  onSelectJob,
  domains,
  activeView,
  onActiveView,
  collapsed,
  onToggleCollapsed
}: {
  files: DiscoveredFile[];
  jobs: WorkbenchJob[];
  selectedJob: WorkbenchJob | null;
  pathText: string;
  onPathText: (value: string) => void;
  onDiscover: () => void;
  onParse: () => void;
  onSelectJob: (jobId: string) => void;
  domains: DomainItem[];
  activeView: WorkspaceView;
  onActiveView: (view: WorkspaceView) => void;
  collapsed: boolean;
  onToggleCollapsed: () => void;
}) {
  const [moduleFilter, setModuleFilter] = useState("");
  const [intakeOpen, setIntakeOpen] = useState(true);
  const hasParsedJobs = jobs.some(job => job.status === "parsed");
  useEffect(() => { if (hasParsedJobs) setIntakeOpen(false); }, [hasParsedJobs]);
  const groups: { label: string; ids: string[] }[] = [
    { label: "Calculation & structure", ids: ["overview", "setup", "scf", "geometry", "optimization", "conformers", "scan"] },
    { label: "Electronic structure", ids: ["orbitals", "nbo", "bonding", "charges", "populations", "density", "electrostatics", "solvation"] },
    { label: "States & spectroscopy", ids: ["multireference", "excited", "transition_orbitals", "coupled", "spectra", "vibrations", "epr"] },
    { label: "Data & exports", ids: ["tables", "provenance", "raw", "exports"] }
  ];
  const groupedIds = new Set(groups.flatMap(group => group.ids));
  const extensionIds = domains.filter(domain => !groupedIds.has(domain.id)).map(domain => domain.id);
  if (extensionIds.length) groups.push({ label: "Extensions", ids: extensionIds });
  const openView = (view: WorkspaceView) => {
    onActiveView(view);
    document.querySelector(".analysis-stage")?.scrollTo({ top: 0 });
    window.scrollTo({ top: 0 });
  };
  const compactLabel = (label: string) => {
    const words = label.replace(/&/g, " ").split(/\s+/).filter(Boolean);
    return (words.length > 1 ? words.map((word) => word[0]).join("") : label.slice(0, 2)).slice(0, 3).toUpperCase();
  };

  return (
    <aside className={`workbench-side-panel${collapsed ? " collapsed" : ""}`} data-collapsed={collapsed ? "true" : "false"} aria-label="Workbench intake and module navigation">
      <div className="side-panel-header">
        {!collapsed && (
          <div>
            <h2>Workspace</h2>
          </div>
        )}
        <button
          type="button"
          className="side-panel-collapse-toggle"
          aria-label={collapsed ? "Expand left panel" : "Collapse left panel"}
          aria-expanded={!collapsed}
          onClick={onToggleCollapsed}
        >
          {collapsed ? ">" : "<"}
        </button>
      </div>

      {collapsed ? (
        <nav className="side-panel-mini-nav" aria-label="Collapsed workbench views">
          {domains.map((domain) => (
            <button
              type="button"
              key={domain.id}
              className={[
                "side-panel-mini-button",
                domain.tone,
                activeView === domain.id ? "active" : "",
                domain.available ? "" : "muted"
              ].join(" ")}
              title={`${domain.label}: ${domain.hint}`}
              aria-label={`Open ${domain.label}`}
              aria-current={activeView === domain.id ? "page" : undefined}
              onClick={() => openView(domain.id)}
            >
              <strong>{compactLabel(domain.label)}</strong>
            </button>
          ))}
        </nav>
      ) : (
        <>
          <details className="side-panel-section intake-section" open={intakeOpen} onToggle={event => setIntakeOpen(event.currentTarget.open)}>
            <summary>Add outputs</summary>
            <div className="section-head">
              <div>
                <p className="eyebrow">Input</p>
                <h2>Files and folders</h2>
              </div>
              <span>{files.length || jobs.length}</span>
            </div>
            <textarea
              value={pathText}
              onChange={(event) => onPathText(event.target.value)}
              aria-label="ORCA output paths"
              placeholder="Paste output files or folders, one per line"
            />
            <div className="side-panel-actions">
              <button type="button" onClick={onDiscover}>Discover pasted paths</button>
              <button type="button" onClick={onParse}>Parse queue</button>
            </div>
          </details>

          <section className="side-panel-section queue-section">
            <div className="section-head">
              <div>
                <h2>Calculations</h2>
              </div>
            </div>
            <div className="job-list">
              {jobs.length ? jobs.map((job) => (
                <button
                  type="button"
                  key={job.id}
                  className={job.id === selectedJob?.id ? "job-row active" : "job-row"}
                  onClick={() => onSelectJob(job.id)}
                >
                  <span className="job-name">{job.name}</span>
                  <span className="job-path" title={job.path}>{job.path}</span>
                  <StatusPill status={job.status} />
                </button>
              )) : <p className="quiet-text">Open outputs and parsing starts automatically.</p>}
            </div>
          </section>

          <section className="side-panel-section domains-section">
            <input className="module-search" aria-label="Find analysis" placeholder="Find analysis" value={moduleFilter} onChange={event => setModuleFilter(event.target.value)} />
            <nav className="domain-nav" aria-label="Workbench views">
              {groups.map(group => {
                const members = group.ids.map(id => domains.find(domain => domain.id === id)).filter((domain): domain is DomainItem => Boolean(domain)).filter(domain => `${domain.label} ${domain.hint}`.toLowerCase().includes(moduleFilter.toLowerCase()));
                return members.length ? <section className="navigation-group" key={group.label}>
                  <h3>{group.label}</h3>
                  {members.map(domain => <button type="button" key={domain.id} title={domain.hint} aria-current={activeView === domain.id ? "page" : undefined} className={`domain-button ${domain.tone} ${activeView === domain.id ? "active" : ""}`} onClick={() => openView(domain.id)}><strong>{domain.label}</strong></button>)}
                </section> : null;
              })}
              {moduleFilter && !domains.some(domain => `${domain.label} ${domain.hint}`.toLowerCase().includes(moduleFilter.toLowerCase())) && <p className="quiet-text">No matching analysis in this calculation.</p>}
            </nav>
          </section>
        </>
      )}
    </aside>
  );
}

export function StageHeader({
  domain,
  job,
  selectedPropertyCount,
  totalPropertyCount,
  canExportProperties,
  canExportTables,
  onOpenInspector,
  onExportViewJson,
  onExportTablesCsv
}: {
  domain: DomainItem | undefined;
  job: WorkbenchJob | null;
  selectedPropertyCount: number;
  totalPropertyCount: number;
  canExportProperties: boolean;
  canExportTables: boolean;
  onOpenInspector: () => void;
  onExportViewJson: () => void;
  onExportTablesCsv: () => void;
}) {
  return (
    <section className="stage-header" data-job-name={job?.name ?? ""}>
      <div>
        <p className="eyebrow">{job?.summary?.calculation_type || "Workbench"}</p>
        <h2>{domain?.label ?? "Overview"}</h2>
        <span>{job?.name ?? "No ORCA output selected"}</span>
      </div>
      <div className="stage-actions">
        <button type="button" className="inspector-toggle" onClick={onOpenInspector}>
          Inspector {selectedPropertyCount}/{totalPropertyCount}
        </button>
        <button type="button" disabled={!canExportProperties} onClick={onExportViewJson}>
          Export view JSON
        </button>
        <button type="button" disabled={!canExportTables} onClick={onExportTablesCsv}>
          Export tables CSV
        </button>
      </div>
    </section>
  );
}

export function WorkspaceContent({
  activeView,
  job,
  properties,
  visibleKeys,
  focusedProperty,
  onFocusProperty,
  tables,
  provenance,
  snapshots,
  comparisonPath,
  exportOptions,
  plugins,
  onNavigate,
  ensureProperties,
  tableSource
}: {
  activeView: WorkspaceView;
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  focusedProperty: string;
  onFocusProperty: (key: string) => void;
  tables: TableDataset[];
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  comparisonPath: string | null;
  exportOptions: ExportOptions;
  plugins: WorkbenchModulePlugin[];
  onNavigate?: (view: WorkspaceView) => void;
  ensureProperties?: (keys: readonly string[]) => Promise<PropertiesResponse>;
  tableSource?: TablePageSource;
}) {
  if (!job && activeView !== "density") {
    return <WelcomeCanvas />;
  }
  if (job?.status === "failed" && activeView !== "density") {
    return <pre className="text-panel">{job.error || "Parse failed."}</pre>;
  }
  if (job && job.status !== "parsed" && activeView !== "density") {
    return <div className="empty-state">This job is {job.status}.</div>;
  }

  const modulePlugin = getWorkbenchModulePlugin(plugins, activeView);
  if (modulePlugin) {
    const moduleContext: WorkbenchModuleContext = { job, properties, visibleKeys, tables };
    return (
      <div className="module-workspace-frame wb-module" data-workbench-interface={WORKBENCH_INTERFACE_CONTRACT} data-module-id={modulePlugin.id}>
        <div className="module-workspace-body">
          {modulePlugin.render({
            onNavigate,
            ensureProperties,
            tableSource,
            job,
            properties,
            visibleKeys,
            focusedProperty,
            onFocusProperty,
            tables,
            provenance,
            snapshots,
            comparisonPath,
            exportOptions
          })}
        </div>
        <ActiveModuleContractPanel plugin={modulePlugin} context={moduleContext} />
      </div>
    );
  }
  return (
    <DomainWorkspace
      view={activeView}
      properties={properties}
      visibleKeys={visibleKeys}
      focusedProperty={focusedProperty}
      onFocusProperty={onFocusProperty}
      tables={tables}
    />
  );
}

export function InspectorPanel({
  job,
  properties,
  selectedProperties,
  focusedProperty,
  onFocusProperty,
  onToggleProperty,
  onSelectAll,
  onClearProperties,
  exports,
  onExports,
  outputDir,
  onOutputDir,
  pluginOptions,
  pluginValues,
  onPluginValues,
  onParse,
  onClose
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  selectedProperties: string[];
  focusedProperty: string;
  onFocusProperty: (key: string) => void;
  onToggleProperty: (key: string) => void;
  onSelectAll: () => void;
  onClearProperties: () => void;
  exports: ExportOptions;
  onExports: (value: ExportOptions) => void;
  outputDir: string;
  onOutputDir: (value: string) => void;
  pluginOptions: PluginOption[];
  pluginValues: Record<string, string | number | boolean | null>;
  onPluginValues: (value: Record<string, string | number | boolean | null>) => void;
  onParse: () => void;
  onClose: () => void;
}) {
  const [propertyFilter, setPropertyFilter] = useState("");
  const filteredProperties = (properties?.property_keys ?? []).filter((key) =>
    key.toLowerCase().includes(propertyFilter.trim().toLowerCase())
  );
  return (
    <aside className="inspector-panel" onMouseDown={(event) => event.stopPropagation()}>
      <section className="inspector-section result-section">
        <div className="section-head">
          <div>
            <p className="eyebrow">Selection</p>
            <h2>{job?.name ?? "No file"}</h2>
          </div>
          <button type="button" className="icon-action" aria-label="Close inspector" onClick={onClose}>x</button>
        </div>
        {job && <StatusPill status={job.status} />}
        {job?.warnings?.length ? (
          <div className="warning-list">
            {job.warnings.slice(0, 4).map((warning, index) => <p key={`${warning}-${index}`}>{warning}</p>)}
          </div>
        ) : <p className="quiet-text">Warnings and provenance appear here when available.</p>}
      </section>

      <section className="inspector-section">
        <div className="section-head">
          <div>
            <p className="eyebrow">Visibility</p>
            <h2>Parsed properties</h2>
          </div>
          <span>{selectedProperties.length}/{properties?.property_keys.length ?? 0}</span>
        </div>
        <input
          className="compact-input"
          value={propertyFilter}
          onChange={(event) => setPropertyFilter(event.target.value)}
          placeholder="Filter properties"
        />
        <div className="toggle-actions">
          <button type="button" onClick={onSelectAll}>Select all</button>
          <button type="button" onClick={onClearProperties}>Clear</button>
        </div>
        <div className="property-toggle-list">
          {filteredProperties.map((key) => (
            <label key={key} className={focusedProperty === key ? "property-toggle focused" : "property-toggle"}>
              <input
                type="checkbox"
                checked={selectedProperties.includes(key)}
                onChange={() => onToggleProperty(key)}
              />
              <button type="button" title={key} onClick={() => onFocusProperty(key)}>{formatPropertyTitle(key)}</button>
            </label>
          ))}
          {!properties && <p className="quiet-text">All discovered parser sections are selected automatically after parsing.</p>}
        </div>
      </section>

      <section className="inspector-section">
        <p className="eyebrow">Artifacts</p>
        <h2>Export package</h2>
        <div className="toggle-grid">
          <label><input type="checkbox" checked={exports.write_json} onChange={(event) => onExports({ ...exports, write_json: event.target.checked })} /> JSON</label>
          <label><input type="checkbox" checked={exports.write_csv} onChange={(event) => onExports({ ...exports, write_csv: event.target.checked })} /> CSV</label>
          <label><input type="checkbox" checked={exports.write_markdown} onChange={(event) => onExports({ ...exports, write_markdown: event.target.checked })} /> Markdown</label>
          <label><input type="checkbox" checked={exports.write_hdf5} onChange={(event) => onExports({ ...exports, write_hdf5: event.target.checked })} /> HDF5</label>
          <label className="wide-toggle"><input type="checkbox" checked={exports.compare_markdown} onChange={(event) => onExports({ ...exports, compare_markdown: event.target.checked })} /> comparison.md</label>
        </div>
        <div className="inline-control">
          <span>Detail</span>
          <select
            value={exports.detail_scope}
            onChange={(event) => onExports({ ...exports, detail_scope: event.target.value as ExportOptions["detail_scope"] })}
          >
            <option value="auto">auto</option>
            <option value="full">full</option>
            <option value="compact">compact</option>
          </select>
        </div>
        <input
          className="compact-input"
          value={outputDir}
          onChange={(event) => onOutputDir(event.target.value)}
          placeholder="Optional output folder"
        />
        <button className="primary-action" type="button" onClick={onParse}>Reparse / export queue</button>
      </section>

      <section className="inspector-section">
        <p className="eyebrow">Advanced</p>
        <h2>Parser options</h2>
        {pluginOptions.length === 0 ? (
          <p className="quiet-text">No plugin options registered.</p>
        ) : (
          <div className="option-stack">
            {pluginOptions.map((option) => (
              <label key={option.dest}>
                <span>{option.flags.join(" / ")}</span>
                <input
                  value={String(pluginValues[option.dest] ?? "")}
                  onChange={(event) =>
                    onPluginValues({
                      ...pluginValues,
                      [option.dest]: coerceOptionValue(event.target.value, option.default)
                    })
                  }
                />
              </label>
            ))}
          </div>
        )}
      </section>
    </aside>
  );
}

export function WelcomeCanvas() {
  return (
    <div className="welcome-canvas">
      <div>
        <p className="eyebrow">Start</p>
        <h2>Inspect an ORCA calculation.</h2>
        <p>
          Open an output file or folder. Choose an analysis to inspect states, structures,
          convergence, and properties, then export figures and data.
        </p>
      </div>
      <div className="welcome-grid">
        <Feature title="Spectra" body="Oscillator strengths, wavelengths, CD tables, and overlays." />
        <Feature title="Orbitals" body="Frontier windows, gaps, occupation, and orbital ladders." />
        <Feature title="Populations" body="Charges, spin populations, Mayer/NBO tables, and provenance." />
        <Feature title="Excited states" body="Root tracking, state rankings, CASSCF, NEVPT2, EOM, and STEOM." />
      </div>
    </div>
  );
}

function Feature({ title, body }: { title: string; body: string }) {
  return (
    <div className="feature-row">
      <strong>{title}</strong>
      <span>{body}</span>
    </div>
  );
}

function coerceOptionValue(value: string, defaultValue: string | number | boolean | null) {
  if (typeof defaultValue === "number") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : value;
  }
  if (typeof defaultValue === "boolean") {
    return value.toLowerCase() === "true";
  }
  return value;
}
