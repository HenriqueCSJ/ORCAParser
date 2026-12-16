export type SectionChoice = {
  key: string;
  label: string;
  kind: "alias" | "section";
  expands_to: string[];
  always_include: boolean;
};

export type PluginOption = {
  dest: string;
  flags: string[];
  help: string;
  default: string | number | boolean | null;
  action: string | null;
  choices: string[];
  metavar: string | null;
  scope: string;
};

export type DiscoveredFile = {
  path: string;
  name: string;
  parent: string;
};

export type ExportOptions = {
  output_dir: string | null;
  write_json: boolean;
  write_csv: boolean;
  write_markdown: boolean;
  write_hdf5: boolean;
  compare_markdown: boolean;
  detail_scope: "auto" | "full" | "compact";
};

export type WorkbenchSummary = {
  source_file: string;
  file_name: string;
  job_name: string;
  calculation_type: string;
  electronic_state: string;
  method: string;
  basis_set: string;
  charge: string | number | null;
  multiplicity: string | number | null;
  symmetry: string;
  reference: string;
  energy_Eh: number | string | null;
  homo_lumo_gap_eV: number | string | null;
  dipole_D: number | string | null;
  opt_cycles: number | string | null;
  opt_converged: boolean | null;
  tddft_trajectory_class: string;
  final_s1_wavelength_nm: number | string | null;
  final_s1_oscillator_strength: number | string | null;
  parsed_sections: string[];
  warning_count: number;
};

export type WorkbenchJob = {
  result_revision?: number;
  progress?: { stage: string; message: string; elapsed_seconds: number };
  id: string;
  batch_id: string;
  path: string;
  name: string;
  status: string;
  summary?: WorkbenchSummary | null;
  warnings?: string[];
  error?: string;
  output_paths?: string[];
};

export type WorkbenchBatch = {
  id: string;
  status: string;
  comparison_path: string | null;
  warning: string;
  jobs: WorkbenchJob[];
};

export type ProvenanceResponse = {
  text: string;
  warnings: string[];
};

export type SnapshotResponse = {
  snapshots: Record<string, unknown>;
};

export type PropertiesResponse = {
  property_keys: string[];
  properties: Record<string, unknown>;
  retained_backend_sections?: string[];
  retained_backend_note?: string;
  // Inventory is complete; properties contains only sections already loaded.
  catalog?: PropertyCatalog;
  // Complete object members live separately until their entire section is loaded.
  field_scopes?: Record<string, Record<string, {value: unknown}>>;
};

export type PropertyTableBlock = {key: string; title: string; segments: string[]};
export type PropertyTableDescriptor = {
  id: string; propertyKey: string; path: string; segments: string[];
  columns: string[]; row_count: number; all_rows_are_objects: boolean;
  block?: PropertyTableBlock;
};
export type PropertyCatalog = {
  schema: "orca-workbench/property-catalog.v1";
  revision: number;
  job: WorkbenchJob;
  property_keys: string[];
  sections: Array<{key: string; kind: "object" | "array" | "scalar"; fields: string[]}>;
  tables: PropertyTableDescriptor[];
  table_queries?: {schema: "orca-workbench/table-query.v1"; max_page_size: number};
  property_fields?: {schema: "orca-workbench/property-fields.v1"};
  retained_backend_sections?: string[];
  retained_backend_note?: string;
};
export type PropertyScope = PropertiesResponse & {
  schema: "orca-workbench/property-scope.v1";
  revision: number;
};
export type PropertyTablePage = {
  schema: "orca-workbench/property-table.v1"; revision: number;
  table: PropertyTableDescriptor; offset: number; limit: number; total_rows: number;
  source_rows: number[]; rows: Record<string, unknown>[];
};
export type PropertyFields = {
  schema: "orca-workbench/property-fields.v1"; revision: number; property_key: string;
  field_names: string[]; fields: Record<string, unknown>;
};
export type TableQuery = {text: string; sort: string | null; descending: boolean};
export type PropertyTableQueryPage = Omit<PropertyTablePage, "schema"> & {
  schema: "orca-workbench/property-table-query.v1"; matched_rows: number;
  query: TableQuery & {schema: "orca-workbench/table-query.v1"};
};

export type GeometryRendererStatus = {
  renderers: Array<{
    id: string;
    available: boolean;
    version: string | null;
    presets: string[];
    install_hint: string;
  }>;
};

export type GeometryRenderOptions = {
  renderer: "xyzrender";
  preset: string;
  hydrogen_mode: "auto" | "all" | "none";
  bond_orders: boolean;
  interactions: boolean;
  show_indices: boolean;
  transparent: boolean;
};

export type GeometryRenderResponse = {
  available: boolean;
  renderer: string;
  version: string | null;
  svg: string;
  atom_count: number;
  preset: string;
  bond_orders: boolean;
  interactions: boolean;
  hydrogen_mode: string;
  warnings: string[];
  provenance: string;
  error?: string;
  install_hint?: string;
};

export type Rdkit2dLayoutRequest = {
  atoms: Array<{
    row: number;
    symbol: string;
  }>;
  bonds: Array<{
    from_row: number;
    to_row: number;
    bond_order?: number | null;
  }>;
};

export type Rdkit2dLayoutResponse = {
  available: boolean;
  engine: "rdkit";
  version: string | null;
  atom_count: number;
  bond_count: number;
  coordinates: Array<{
    atom_row: number;
    x: number;
    y: number;
  }>;
  warnings: string[];
  provenance: string;
  error?: string;
};

export type MoleculeGraphRequest = {
  atoms: Array<{
    row: number;
    symbol: string;
    x: number | null;
    y: number | null;
    z: number | null;
  }>;
  bonds: Array<{
    from_row: number;
    to_row: number;
    bond_order?: number | null;
  }>;
  charge?: number | null;
  multiplicity?: number | null;
  prefer_parser?: boolean;
  include_mol_block?: boolean;
  include_smiles?: boolean;
  use_hueckel?: boolean;
  use_vdw?: boolean;
  cov_factor?: number;
};

export type MoleculeGraphResponse = {
  available: boolean;
  engine: "rdkit";
  atom_count: number;
  bond_count: number;
  rdkit_available: boolean;
  rdkit_version: string | null;
  rdkit_bond_count: number;
  parser_bond_count: number;
  selected_source: string;
  bond_order_mode: string | null;
  charge_used: number | null;
  multiplicity: number | null;
  bonds: Array<{
    from_row: number;
    to_row: number;
    source: string;
    bond_order: number | null;
    parser_bond_order: number | null;
    rdkit_bond_order: number | null;
    rdkit_bond_type: string | null;
    is_aromatic: boolean;
    agreement: string;
    confidence: number;
  }>;
  rdkit_bonds: Array<{
    from_row: number;
    to_row: number;
    source: "rdkit_xyz";
    bond_order: number;
    bond_type: string;
    is_aromatic: boolean;
    confidence: number;
  }>;
  coordinates: Array<{
    atom_row: number;
    x: number;
    y: number;
  }>;
  agreement: {
    shared: number;
    parser_only: number;
    rdkit_only: number;
    union: number;
    jaccard: number | null;
    parser_only_pairs: Array<{ from_row: number; to_row: number }>;
    rdkit_only_pairs: Array<{ from_row: number; to_row: number }>;
  };
  mol_block: string | null;
  smiles: string | null;
  export_ready: boolean;
  warnings: string[];
  provenance: string;
  error?: string | null;
};

export class WorkbenchHttpError extends Error {
  constructor(public readonly status: number, message: string) { super(message); }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {})
    }
  });
  if (!response.ok) {
    const text = await response.text();
    throw new WorkbenchHttpError(response.status, text || response.statusText);
  }
  return (await response.json()) as T;
}

export function getHealth() {
  return request<{ ok: boolean; name: string; version: string }>("/api/health");
}

export function getSections() {
  return request<{ sections: SectionChoice[] }>("/api/sections");
}

export function getPluginOptions() {
  return request<{ options: PluginOption[] }>("/api/plugin-options");
}

export function getGeometryRenderers() {
  return request<GeometryRendererStatus>("/api/renderers/geometry");
}

export function discoverFiles(paths: string[]) {
  return request<{ files: DiscoveredFile[] }>("/api/discover", {
    method: "POST",
    body: JSON.stringify({ paths })
  });
}

export function getSampleFiles(limit = 12) {
  return request<{ files: DiscoveredFile[] }>(`/api/sample-files?limit=${limit}`);
}

export function openFilesDialog(initialDir?: string | null) {
  const query = initialDir ? `?initial_dir=${encodeURIComponent(initialDir)}` : "";
  return request<{ files: DiscoveredFile[] }>(`/api/dialog/open-files${query}`);
}

export function openFolderDialog(initialDir?: string | null) {
  const query = initialDir ? `?initial_dir=${encodeURIComponent(initialDir)}` : "";
  return request<{ files: DiscoveredFile[] }>(`/api/dialog/open-folder${query}`);
}

export function startBatch(payload: {
  paths: string[];
  sections: string[] | null;
  plugin_options: Record<string, string | number | boolean | null>;
  export_options: ExportOptions;
}) {
  return request<WorkbenchBatch>("/api/batches", {
    method: "POST",
    body: JSON.stringify(payload)
  });
}

export function getBatch(batchId: string, signal?: AbortSignal) {
  return request<WorkbenchBatch>(`/api/batches/${batchId}`, { signal });
}

export function getProvenance(jobId: string, signal?: AbortSignal, revision?: number) {
  return request<ProvenanceResponse>(`/api/jobs/${jobId}/provenance${revision === undefined ? "" : `?revision=${revision}`}`, { signal });
}

export function getSnapshots(jobId: string, signal?: AbortSignal, revision?: number) {
  return request<SnapshotResponse>(`/api/jobs/${jobId}/snapshots${revision === undefined ? "" : `?revision=${revision}`}`, { signal });
}

export type BinaryInspection =
  | { action: "list" }
  | { action: "summary"; file: string }
  | { action: "state"; file: string; source_version: string; mult: number; root: number; first?: number; last?: number }
  | { action: "matrix"; file: string; source_version: string; name: string };

export function inspectBinary(jobId: string, query: BinaryInspection, signal: AbortSignal, revision?: number) {
  return request<unknown>(`/api/jobs/${encodeURIComponent(jobId)}/binary`, {
    method: "POST", signal, body: JSON.stringify({ ...query, result_revision: revision })
  });
}

export function getProperties(jobId: string, signal?: AbortSignal) {
  return request<PropertiesResponse>(`/api/jobs/${jobId}/properties`, { signal });
}

export function getPropertyCatalog(jobId: string, signal?: AbortSignal) {
  return request<PropertyCatalog | PropertiesResponse>(`/api/jobs/${jobId}/properties`, {
    signal, headers: { "X-Workbench-View": "catalog" }
  });
}
export function getPropertyScope(jobId: string, revision: number, keys: string[], signal?: AbortSignal) {
  const query = new URLSearchParams({view: "scope", revision: String(revision)});
  keys.forEach(key => query.append("keys", key));
  return request<PropertyScope>(`/api/jobs/${jobId}/properties?${query}`, {signal});
}
export function getPropertyTable(jobId: string, revision: number, table: string, offset = 0, limit = 200, signal?: AbortSignal) {
  const query = new URLSearchParams({table, revision: String(revision), offset: String(offset), limit: String(limit)});
  return request<PropertyTablePage>(`/api/jobs/${jobId}/properties?${query}`, {signal});
}
export function getPropertyFields(jobId: string, revision: number, propertyKey: string, fields: string[], signal?: AbortSignal) {
  return request<PropertyFields>(`/api/jobs/${jobId}/property-fields`, {
    method: "POST", signal, body: JSON.stringify({revision, property_key: propertyKey, fields})
  });
}
export function getPropertyTableQuery(jobId: string, revision: number, table: string, spec: TableQuery,
  offset = 0, limit = 50, signal?: AbortSignal) {
  const query = new URLSearchParams({view: "table-query", table, revision: String(revision),
    offset: String(offset), limit: String(limit), q: spec.text, descending: String(spec.descending)});
  if (spec.sort !== null) query.set("sort", spec.sort);
  return request<PropertyTableQueryPage>(`/api/jobs/${jobId}/properties?${query}`, {signal});
}

export function renderGeometry(jobId: string, options: GeometryRenderOptions) {
  return request<GeometryRenderResponse>(`/api/jobs/${jobId}/render/geometry`, {
    method: "POST",
    body: JSON.stringify(options)
  });
}

export function getRdkit2dLayout(payload: Rdkit2dLayoutRequest) {
  return request<Rdkit2dLayoutResponse>("/api/depictions/rdkit-2d", {
    method: "POST",
    body: JSON.stringify(payload)
  });
}

export function resolveMoleculeGraph(payload: MoleculeGraphRequest) {
  return request<MoleculeGraphResponse>("/api/molecules/rdkit-graph", {
    method: "POST",
    body: JSON.stringify(payload)
  });
}

export function resolveJobMoleculeGraph(jobId: string, options: Omit<Partial<MoleculeGraphRequest>, "atoms" | "bonds" | "charge" | "multiplicity"> = {}) {
  return request<MoleculeGraphResponse>(`/api/jobs/${jobId}/molecule/graph`, {
    method: "POST",
    body: JSON.stringify(options)
  });
}
