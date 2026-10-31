import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse, WorkbenchJob } from "../api";
import { evaluateWorkbenchModule } from "../workbenchModules/moduleCapabilities";
import {
  buildOverviewPluginArchitectureManifest
} from "../workbenchModules/pluginArchitecture";
import type {
  TableDataset,
  WorkbenchModuleContext,
  WorkbenchModulePlugin
} from "../workbenchModules/types";
import {
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type {
  DomainItem,
  OverviewModuleDigest,
  OverviewPluginArchitectureManifest,
  ProvenanceAuditStatus,
  ProvenanceRecordRow
} from "../workbenchDomain";
import { isGeometryTable } from "./geometryTables";
import { SummaryField } from "./ModulePanels";
import {
  compactTableTitle,
  downloadFile,
  formatNumber,
  formatPropertyTitle,
  shortValue
} from "./workbenchShared";

export function OverviewWorkspace({ job, properties, visibleKeys, tables, domains, plugins, onNavigate, ensureProperties }: {
  job: WorkbenchJob; properties: PropertiesResponse | null; visibleKeys: string[];
  tables: TableDataset[]; domains: DomainItem[]; plugins: WorkbenchModulePlugin[];
  onNavigate?: (view: DomainItem["id"]) => void;
  ensureProperties?: (keys: readonly string[]) => Promise<PropertiesResponse>;
}) {
  const [developerOpen, setDeveloperOpen] = useState(false);
  const [auditError, setAuditError] = useState("");
  const [auditRetry, setAuditRetry] = useState(0);
  const auditReady = !properties?.catalog || properties.property_keys.every(key => Object.prototype.hasOwnProperty.call(properties.properties, key));
  useEffect(() => {
    let cancelled = false;
    setAuditError("");
    if (developerOpen && !auditReady && ensureProperties && properties) {
      void ensureProperties(properties.property_keys).catch(error => {
        if (!cancelled) setAuditError(error instanceof Error ? error.message : String(error));
      });
    }
    return () => { cancelled = true; };
  }, [developerOpen, auditReady, ensureProperties, auditRetry]);
  const summary = job.summary;
  const useful = domains.filter(domain => !["overview", "raw", "provenance", "exports", "tables"].includes(domain.id));
  return <div className="overview-workspace">
    <section className="overview-job-context">
      <h3>{summary?.method || "Method not reported"}{summary?.basis_set ? ` / ${summary.basis_set}` : ""}</h3>
      <p className="quiet-text">{summary?.calculation_type || "ORCA calculation"} · {properties?.property_keys.length ?? 0} parsed sections · {properties?.catalog?.tables.filter(table => visibleKeys.includes(table.propertyKey)).length ?? tables.length} data tables</p>
      <div className="summary-band">
        {summary?.energy_Eh != null && <SummaryField label="Total energy" value={formatNumber(summary.energy_Eh, 10, " Eh")} />}
        {summary?.homo_lumo_gap_eV != null && <SummaryField label="Orbital gap" value={formatNumber(summary.homo_lumo_gap_eV, 4, " eV")} />}
        {summary?.dipole_D != null && <SummaryField label="Dipole moment" value={formatNumber(summary.dipole_D, 4, " D")} />}
        {summary?.final_s1_wavelength_nm != null && <SummaryField label="Reported S1 transition" value={formatNumber(summary.final_s1_wavelength_nm, 1, " nm")} />}
      </div>
    </section>
    {!!job.warnings?.length && <section className="warning-list" aria-label="Parser warnings"><h3>Parser warnings</h3>{job.warnings.map((warning,index) => <p key={index}>{warning}</p>)}</section>}
    <section className="overview-analysis-links"><h3>Analyze this calculation</h3><div className="overview-analysis-grid">
      {useful.map(domain => <button type="button" key={domain.id} className="overview-analysis-link" onClick={() => onNavigate?.(domain.id)}>
        <strong>{domain.label}</strong><span>{domain.hint}</span>
      </button>)}
    </div></section>
    <section className="overview-data-links"><h3>Data and source</h3><div className="scientific-toolbar">
      {domains.filter(domain => ["tables", "provenance", "raw", "exports"].includes(domain.id)).map(domain => <button type="button" key={domain.id} onClick={() => onNavigate?.(domain.id)}>{domain.label}</button>)}
    </div><p className="quiet-text">Parsing status describes data extraction. Inspect convergence and method-specific diagnostics in the relevant analysis.</p></section>
    <details className="module-context-details"><summary>Source and parsed sections</summary><p>{job.path}</p><div className="property-chip-row">{visibleKeys.map(key => <span key={key}>{formatPropertyTitle(key)}</span>)}</div></details>
    <details className="module-context-details developer-details" onToggle={event => setDeveloperOpen(event.currentTarget.open)}>
      <summary>Developer information</summary>
      {developerOpen && (auditReady ? <OverviewArchitecture plugins={plugins} job={job} properties={properties} visibleKeys={visibleKeys} tables={tables} />
        : <div aria-busy={!auditError}><p>{auditError || "Preparing complete module audit…"}</p>{auditError && <button type="button" onClick={() => setAuditRetry(value => value + 1)}>Retry module audit</button>}</div>)}
    </details>
  </div>;
}

function buildOverviewModuleDigests(
  plugins: WorkbenchModulePlugin[],
  job: WorkbenchJob,
  properties: PropertiesResponse | null,
  visibleKeys: string[],
  tables: TableDataset[]
): OverviewModuleDigest[] {
  const context: WorkbenchModuleContext = { job, properties, visibleKeys, tables };
  return plugins
    .filter((plugin) => plugin.id !== "overview")
    .map((plugin) => {
      const { count, available } = evaluateWorkbenchModule(plugin, context);
      return {
        id: plugin.id,
        label: plugin.label,
        category: plugin.category,
        tone: plugin.tone,
        count,
        available,
        contract: plugin.scientificContract,
        priority: plugin.presentationPriority.slice(0, 3).join(" / "),
        sources: plugin.researchSources.length,
        presentationQuestion: plugin.presentation.primaryQuestion,
        presentationView: plugin.presentation.recommendedView,
        presentationCaution: plugin.presentation.scientistCaution
      };
    });
}

function OverviewArchitecture({ plugins, job, properties, visibleKeys, tables }: WorkbenchModuleContext & { plugins: WorkbenchModulePlugin[] }) {
  const manifest = useMemo(() => buildOverviewPluginArchitectureManifest(plugins, { job, properties, visibleKeys, tables }),
    [plugins, job, properties, visibleKeys, tables]);
  return <OverviewPluginArchitecturePanel manifest={manifest} />;
}

function OverviewPluginArchitecturePanel({ manifest }: { manifest: OverviewPluginArchitectureManifest }) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const rows = manifest.architectureRows;
  return (
    <section className="overview-architecture-panel" aria-label="Plugin architecture audit">
      <div className="canvas-toolbar">
        <div>
          <p className="eyebrow">Plugin architecture audit</p>
          <h3>Runtime registry, scientific contracts, parser boundary, and exports</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-workbench-plugin-architecture-audit.json", "application/json", manifestText)}>
          Export module audit
        </button>
      </div>
      <p className="quiet-text">
        ORCA Parser remains the authoritative extraction layer; every Workbench module declares how it turns parser evidence into scientific views, claim boundaries, and exportable protocols.
      </p>
      <div className="overview-architecture-summary">
        <article>
          <span>Runtime modules</span>
          <strong>{manifest.summary.runtimeRegisteredModules}/{manifest.summary.moduleCount}</strong>
          <small>manifest-backed plugins registered through defineWorkbenchModule</small>
        </article>
        <article>
          <span>Scientific modules</span>
          <strong>{manifest.summary.availableScientificModules}/{manifest.summary.scientificModuleCount}</strong>
          <small>available for this parsed ORCA job</small>
        </article>
        <article>
          <span>Evidence-ready</span>
          <strong>{manifest.summary.readyModules}</strong>
          <small>{manifest.summary.warningModules} partial / {manifest.summary.missingModules} missing</small>
        </article>
        <article>
          <span>Exportable contracts</span>
          <strong>{manifest.summary.modulesWithExports}</strong>
          <small>modules with protocol, ledger, matrix, or package routes</small>
        </article>
      </div>
      <div className="overview-architecture-grid">
        {rows.map((row) => (
          <article className={`overview-architecture-row ${row.status} ${row.tone}`} key={row.id}>
            <span>{row.category} / {row.status}</span>
            <strong>{row.label}</strong>
            <b>{row.evidenceCount}</b>
            <small>{row.runtime.parserBoundary}</small>
            <em>{row.readiness.present}/{row.readiness.total} evidence cues; {row.researchSources.length} research source(s)</em>
            <i>{row.exports.slice(0, 4).join(" / ") || "no explicit export route in manifest priority"}</i>
          </article>
        ))}
      </div>
    </section>
  );
}

function buildOverviewReadinessRows(
  plugins: WorkbenchModulePlugin[],
  job: WorkbenchJob,
  properties: PropertiesResponse | null,
  visibleKeys: string[],
  tables: TableDataset[]
): ProvenanceRecordRow[] {
  const metadata = getMetadataObject(properties) ?? {};
  const jobSnapshot = getJobSnapshotObject(properties) ?? {};
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const moduleDigests = buildOverviewModuleDigests(plugins, job, properties, visibleKeys, tables);
  const scientificModules = moduleDigests.filter((module) => module.category === "scientific");
  const availableScientificModules = scientificModules.filter((module) => module.available);
  const tableRows = tables.reduce((sum, table) => sum + table.rows.length, 0);
  const method = job.summary?.method ?? metadata.method ?? jobSnapshot.method;
  const basis = job.summary?.basis_set ?? metadata.basis_set ?? jobSnapshot.basis_set;
  const charge = job.summary?.charge ?? metadata.charge ?? jobSnapshot.charge;
  const multiplicity = job.summary?.multiplicity ?? metadata.multiplicity ?? jobSnapshot.multiplicity;
  const hasSystem = Boolean(geometryTable) || charge !== undefined || multiplicity !== undefined;
  const hasResult = job.summary?.energy_Eh !== undefined || visibleKeys.some((key) => /scf|energy|spectrum|orbital|dipole|tddft|excited/i.test(key));
  return [
    {
      label: "Record",
      value: "",
      detail: job.path ? `source anchored; ${shortValue(metadata.orca_version ? `ORCA ${metadata.orca_version}` : job.name)}` : "source path missing",
      status: job.path ? "ok" : "missing"
    },
    {
      label: "Model chemistry",
      value: "",
      detail: method && basis ? `${shortValue(method)} / ${shortValue(basis)}` : "method or basis not normalized",
      status: method && basis ? "ok" : "missing"
    },
    {
      label: "Molecular system",
      value: "",
      detail: hasSystem ? `charge ${shortValue(charge)}, mult ${shortValue(multiplicity)}; ${geometryTable ? compactTableTitle(geometryTable.title) : "geometry metadata only"}` : "molecular state incomplete",
      status: hasSystem ? "ok" : "warn"
    },
    {
      label: "Calculation outputs",
      value: "",
      detail: hasResult ? `${availableScientificModules.length} scientific module(s) available for interpretation` : "no result-facing module is active",
      status: hasResult ? "ok" : "warn"
    },
    {
      label: "Row-level data",
      value: "",
      detail: tables.length ? `${tables.length} table dataset(s), ${tableRows} row(s)` : "no row datasets extracted",
      status: tables.length ? "ok" : "warn"
    },
    {
      label: "Reuse path",
      value: "",
      detail: properties?.property_keys.length ? "structured JSON, tables, provenance, and export modules are available" : "structured payload not loaded",
      status: properties?.property_keys.length ? "ok" : "missing"
    },
    {
      label: "Parser notes",
      value: "",
      detail: job.warnings?.length ? `${job.warnings.length} warning(s) surfaced before interpretation` : "no parser warnings reported",
      status: job.warnings?.length ? "warn" : "ok"
    }
  ];
}

function provenanceStatusLabel(status: ProvenanceAuditStatus) {
  if (status === "ok") {
    return "ready";
  }
  if (status === "warn") {
    return "check";
  }
  return "missing";
}
