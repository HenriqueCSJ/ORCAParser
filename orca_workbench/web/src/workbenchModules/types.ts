import type { ReactNode } from "react";
import type { ExportOptions, PropertiesResponse, PropertyCatalog, PropertyTableBlock, ProvenanceResponse, SnapshotResponse, WorkbenchJob } from "../api";
import type { TablePageSource } from "./tableQuerySource";

export type BuiltinWorkbenchModuleId =
  | "overview"
  | "setup"
  | "scf"
  | "spectra"
  | "orbitals"
  | "nbo"
  | "geometry"
  | "bonding"
  | "charges"
  | "optimization"
  | "electrostatics"
  | "solvation"
  | "populations"
  | "density"
  | "vibrations"
  | "excited"
  | "transition_orbitals"
  | "multireference"
  | "coupled"
  | "epr"
  | "conformers"
  | "scan"
  | "tables"
  | "provenance"
  | "raw"
  | "exports";

// Extensions supply their own identity without editing the host's built-in list.
export type WorkbenchModuleId = BuiltinWorkbenchModuleId | (string & {});

export const WORKBENCH_INTERFACE_CONTRACT = "orca-workbench/interface.v1" as const;

export type WorkbenchModuleTone = "blue" | "violet" | "cyan" | "green" | "amber" | "rose" | "neutral";

export type WorkbenchModuleCategory = "summary" | "scientific" | "utility";

export type WorkbenchScientificPresentationProfile = {
  primaryQuestion: string;
  recommendedView: string;
  auditSignal: string;
  scientistCaution: string;
  evidenceChecklist: string[];
};

export type WorkbenchModuleManifestMetadata = {
  id: WorkbenchModuleId;
  label: string;
  hint: string;
  tone: WorkbenchModuleTone;
  category: WorkbenchModuleCategory;
  scientificContract: string;
  presentationPriority: string[];
  researchSources: string[];
};

export type WorkbenchModuleManifestEntry = WorkbenchModuleManifestMetadata & {
  presentation: WorkbenchScientificPresentationProfile;
};

export type TableDataset = {
  block?: PropertyTableBlock;
  sourceRows?: number[];
  id: string;
  title: string;
  propertyKey: string;
  path: string;
  rows: Record<string, unknown>[];
  columns: string[];
};

export type WorkbenchModuleContext = {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
};

// Plugin renderers receive the parser-backed context plus host callbacks. They
// should present tools and evidence, while ORCA Parser remains the extraction layer.
export type WorkbenchModuleRenderProps = WorkbenchModuleContext & {
  tableSource?: TablePageSource;
  ensureProperties?: (keys: readonly string[]) => Promise<PropertiesResponse>;
  onNavigate?: (view: WorkbenchModuleId) => void;
  focusedProperty: string;
  onFocusProperty: (key: string) => void;
  provenance: ProvenanceResponse | null;
  snapshots: SnapshotResponse | null;
  comparisonPath: string | null;
  exportOptions: ExportOptions;
};

// One plugin owns one scientist-facing workbench module: availability, evidence
// count, and the renderer that turns parser-normalized data into a useful tool.
export type WorkbenchModulePlugin = WorkbenchModuleManifestEntry & {
  // Missing declarations keep legacy extensions on complete-data behavior.
  dataScope?: (context: {catalog: PropertyCatalog; job: WorkbenchJob | null; visibleKeys: string[]}) => {
    keys: string[]; fields?: Record<string, string[]>; available: boolean
  };
  // Opt in only when count/availability depend solely on the immutable context.
  cacheCapabilities?: boolean;
  count: (context: WorkbenchModuleContext) => number;
  isAvailable?: (context: WorkbenchModuleContext, count: number) => boolean;
  render: (props: WorkbenchModuleRenderProps) => ReactNode;
};

export type WorkbenchModuleRuntimeDefinition = Omit<WorkbenchModulePlugin, keyof WorkbenchModuleManifestEntry>;
