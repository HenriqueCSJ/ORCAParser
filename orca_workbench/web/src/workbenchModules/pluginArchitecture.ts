import {
  getJobSnapshotObject,
  getMetadataObject
} from "../workbenchDomain";
import type {
  ModuleEvidenceReadiness,
  OverviewPluginArchitectureManifest,
  OverviewPluginArchitectureRow,
  ProvenanceAuditStatus,
  WorkspaceView
} from "../workbenchDomain";
import type {
  WorkbenchModuleContext,
  WorkbenchModulePlugin
} from "./types";
import { evaluateWorkbenchModule } from "./moduleCapabilities";

// Registry-level helpers stay data-only so module renderers can evolve without
// owning architecture, evidence, or export-contract bookkeeping.
export function getWorkbenchModulePlugin(plugins: WorkbenchModulePlugin[], view: WorkspaceView) {
  return plugins.find((plugin) => plugin.id === view) ?? null;
}

export function buildModuleEvidenceReadiness(
  plugin: WorkbenchModulePlugin,
  context: WorkbenchModuleContext
): ModuleEvidenceReadiness {
  return evidenceReadiness(plugin, context, buildModuleEvidenceCorpus(context));
}

function evidenceReadiness(plugin: WorkbenchModulePlugin, context: WorkbenchModuleContext, corpus: string): ModuleEvidenceReadiness {
  const items = plugin.presentation.evidenceChecklist.map((label) => {
    const special = moduleEvidenceSpecialMatch(label, context, corpus);
    if (special) {
      return { label, present: true, detail: special };
    }
    const tokens = evidenceTokens(label);
    const matched = tokens.filter((token) => corpus.includes(token));
    const required = tokens.length <= 1 ? tokens.length : Math.min(2, Math.ceil(tokens.length * 0.45));
    const present = tokens.length > 0 && matched.length >= required;
    return {
      label,
      present,
      detail: present
        ? `matched ${matched.join(", ")}`
        : `missing ${tokens.filter((token) => !matched.includes(token)).slice(0, 3).join(", ")}`
    };
  });
  const present = items.filter((item) => item.present).length;
  const total = Math.max(1, items.length);
  const ratio = present / total;
  return {
    present,
    total: items.length,
    ratio,
    status: ratio >= 0.8 ? "ready" : ratio >= 0.4 ? "partial" : "missing",
    items
  };
}

export function buildOverviewPluginArchitectureManifest(
  plugins: WorkbenchModulePlugin[],
  context: WorkbenchModuleContext
): OverviewPluginArchitectureManifest {
  const job = context.job;
  const tableRows = context.tables.reduce((sum, table) => sum + table.rows.length, 0);
  const corpus = buildModuleEvidenceCorpus(context);
  const architectureRows = plugins.map((plugin) => buildOverviewPluginArchitectureRow(plugin, plugins, context, corpus));
  const scientificRows = architectureRows.filter((row) => row.category === "scientific");
  const readyModules = architectureRows.filter((row) => row.status === "ok").length;
  const warningModules = architectureRows.filter((row) => row.status === "warn").length;
  const missingModules = architectureRows.filter((row) => row.status === "missing").length;
  return {
    schema: "orca-workbench/plugin-architecture-audit.v1",
    createdBy: "ORCA Workbench module registry",
    generatedAt: new Date().toISOString(),
    source: {
      jobName: job?.name ?? "No active job",
      sourcePath: job?.path ?? "",
      selectedParserGroups: context.visibleKeys.length,
      tableDatasets: context.tables.length,
      tableRows
    },
    summary: {
      moduleCount: architectureRows.length,
      scientificModuleCount: scientificRows.length,
      availableScientificModules: scientificRows.filter((row) => row.available).length,
      readyModules,
      warningModules,
      missingModules,
      runtimeRegisteredModules: architectureRows.filter((row) => row.runtime.registered && row.runtime.hasRenderer).length,
      modulesWithExports: architectureRows.filter((row) => row.exports.length).length,
      modulesWithResearchSources: architectureRows.filter((row) => row.researchSources.length).length
    },
    architectureRows,
    researchAnchors: [
      "QCSchema-style records keep quantum-chemistry data structured enough for visualization, workflow transfer, and audit.",
      "RO-Crate-style packages keep research data, metadata, inputs, outputs, code, and provenance together.",
      "NOMAD-style parser/schema/app separation keeps raw files, normalized processed data, and domain-specific dashboards distinct.",
      "ORCA Parser is the de facto parser; ORCA Workbench modules consume parser-normalized properties, tables, provenance, and snapshots."
    ],
    caveats: [
      "Architecture readiness is a registry and contract audit; each scientific module still needs its own parser-backed presentation tests.",
      "Physical source-file extraction of very large module components should preserve this manifest/runtime/presentation boundary.",
      "A module with no evidence for the active job can still be fully registered; availability is job-specific."
    ]
  };
}

function buildOverviewPluginArchitectureRow(
  plugin: WorkbenchModulePlugin,
  plugins: WorkbenchModulePlugin[],
  context: WorkbenchModuleContext,
  corpus: string
): OverviewPluginArchitectureRow {
  const { count: evidenceCount, available } = evaluateWorkbenchModule(plugin, context);
  const readiness = evidenceReadiness(plugin, context, corpus);
  const status: ProvenanceAuditStatus = !available
    ? "missing"
    : readiness.status === "ready"
      ? "ok"
      : readiness.status === "partial" ? "warn" : "missing";
  const exports = modulePluginExportRoutes(plugin);
  return {
    id: plugin.id,
    label: plugin.label,
    category: plugin.category,
    tone: plugin.tone,
    status,
    evidenceCount,
    available,
    readiness: {
      present: readiness.present,
      total: readiness.total,
      status: readiness.status
    },
    runtime: {
      registered: plugins.some((candidate) => candidate.id === plugin.id),
      hasRenderer: typeof plugin.render === "function",
      hasAvailabilityGate: typeof plugin.isAvailable === "function",
      parserBoundary: plugin.category === "utility"
        ? "Consumes parser payloads for audit, table, or reuse operations; does not reinterpret chemistry without module context."
        : "ORCA Parser extracts and normalizes evidence; this module owns scientific presentation, claim routing, caveats, and export protocol."
    },
    contract: {
      scientificContract: plugin.scientificContract,
      primaryQuestion: plugin.presentation.primaryQuestion,
      firstView: plugin.presentation.recommendedView,
      auditSignal: plugin.presentation.auditSignal,
      caution: plugin.presentation.scientistCaution
    },
    exports,
    researchSources: plugin.researchSources,
    caveat: plugin.presentation.scientistCaution
  };
}

function modulePluginExportRoutes(plugin: WorkbenchModulePlugin) {
  const candidates = [
    ...plugin.presentationPriority,
    ...plugin.presentation.evidenceChecklist
  ];
  return Array.from(new Set(candidates.filter((item) => /export|protocol|ledger|matrix|package|manifest|csv|jcamp|json/i.test(item)))).slice(0, 12);
}

function buildModuleEvidenceCorpus(context: WorkbenchModuleContext) {
  const metadata = getMetadataObject(context.properties);
  const snapshot = getJobSnapshotObject(context.properties);
  const pieces: string[] = [
    context.job?.name,
    context.job?.path,
    context.job?.status,
    ...(context.job?.warnings ?? []),
    ...Object.entries(context.job?.summary ?? {}).flatMap(([key, value]) => [key, String(value ?? "")]),
    ...context.visibleKeys,
    ...(context.properties?.property_keys ?? []),
    ...Object.entries(metadata ?? {}).flatMap(([key, value]) => [key, String(value ?? "")]),
    ...Object.entries(snapshot ?? {}).flatMap(([key, value]) => [key, String(value ?? "")])
  ].filter((piece): piece is string => Boolean(piece));
  for (const table of context.tables) {
    pieces.push(table.propertyKey, table.title, table.path, ...table.columns);
  }
  return normalizeEvidenceText(pieces.join(" "));
}

function moduleEvidenceSpecialMatch(label: string, context: WorkbenchModuleContext, corpus: string) {
  const text = normalizeEvidenceText(label);
  const metadata = getMetadataObject(context.properties);
  const snapshot = getJobSnapshotObject(context.properties);
  const summary = context.job?.summary;
  const hasAnyKey = (patterns: string[]) => context.visibleKeys.some((key) => patterns.some((pattern) => key.toLowerCase().includes(pattern)));
  const hasAnyTable = (patterns: string[]) =>
    context.tables.some((table) => patterns.some((pattern) => `${table.path} ${table.title} ${table.columns.join(" ")}`.toLowerCase().includes(pattern)));

  if (text.includes("source path") && context.job?.path) {
    return "job source path";
  }
  if (text.includes("orca version") && (metadata?.orca_version || corpus.includes("orca"))) {
    return "ORCA version or metadata";
  }
  if (text.includes("model chemistry") && (summary?.method || summary?.basis_set || metadata?.method || metadata?.basis_set || snapshot?.method)) {
    return "method/basis metadata";
  }
  if (text.includes("molecular state") && (summary?.charge !== undefined || summary?.multiplicity !== undefined || metadata?.charge !== undefined || snapshot?.charge !== undefined)) {
    return "charge/multiplicity";
  }
  if (text.includes("parser warning") && (context.job?.warnings?.length ?? 0) >= 0) {
    return "parser warning channel";
  }
  if (text.includes("plugin architecture audit")) {
    return "manifest-backed plugin architecture audit";
  }
  if (text.includes("runtime registry")) {
    return "defineWorkbenchModule runtime registry";
  }
  if (text.includes("parser boundary")) {
    return "ORCA Parser to Workbench module boundary";
  }
  if (text.includes("available modules")) {
    return "registered Workbench modules";
  }
  if (text.includes("scientific contracts")) {
    return "module scientific contract manifest";
  }
  if (text.includes("research sources")) {
    return "module research-source registry";
  }
  if (text.includes("export routes")) {
    return "module protocol/export route registry";
  }
  if (text.includes("selected parser") && context.visibleKeys.length) {
    return "selected parser sections";
  }
  if (text.includes("row") && context.tables.length) {
    return "row table datasets";
  }
  if (text.includes("column") && context.tables.some((table) => table.columns.length)) {
    return "table columns";
  }
  if ((text.includes("geometry") || text.includes("coordinate")) && (hasAnyKey(["geometry", "final_snapshot"]) || hasAnyTable(["geometry", "cartesian"]))) {
    return "geometry coordinates";
  }
  if ((text.includes("oscillator") || text.includes("vertical excitation")) && (hasAnyKey(["tddft", "spectrum", "excited"]) || hasAnyTable(["oscillator", "transition", "excitation"]))) {
    return "excited-state transition data";
  }
  if (text.includes("nto") && (hasAnyKey(["nto", "transition_orbital"]) || hasAnyTable(["nto", "natural transition"]))) {
    return "NTO data";
  }
  if ((text.includes("dipole") || text.includes("solvation")) && hasAnyKey(["dipole", "solvation"])) {
    return "dipole/solvation parser block";
  }
  if ((text.includes("charge") || text.includes("spin") || text.includes("population")) && hasAnyKey(["mulliken", "loewdin", "hirshfeld", "npa", "chelpg", "population"])) {
    return "population analysis parser block";
  }
  return "";
}

function evidenceTokens(label: string) {
  const stopWords = new Set(["and", "the", "with", "from", "or", "of", "to", "a", "an", "data", "rows", "row", "table", "tables", "values"]);
  return Array.from(new Set(normalizeEvidenceText(label).split(/\s+/).filter((token) => token.length >= 3 && !stopWords.has(token))));
}

function normalizeEvidenceText(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}
