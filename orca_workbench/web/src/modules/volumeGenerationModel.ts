import type { VolumeMetadata } from "./volumeModel";

export type GeneratedFieldKind = "electron-density" | "spin-density" | "orbital";
export type WavefunctionSourceRoute = "printed" | "saved";
export type NativeWavefunctionTool = { id: string; label: string; version: string | null; transport: string };
export type NativeWavefunctionTools = { tools: NativeWavefunctionTool[]; diagnostics: string[] };
export type PrintedWavefunctionChannel = {
  id: string; spin: string; mo_indices: number[]; occupations: Array<number | null>;
  status?: string; ao_count?: number | null; orbital_count?: number;
  missing_coefficient_count?: number | null; diagnostics?: string[];
};
export type PrintedWavefunctionSource = {
  mo_block_id: string; reference_type: string; source_line: number;
  channels: PrintedWavefunctionChannel[]; status: string; diagnostics: string[]; available_kinds: GeneratedFieldKind[];
  representation_note?: string | null;
  source_route?: WavefunctionSourceRoute; orbital_file?: string; density_name?: string | null; native_source_id?: string;
  density_context?: { method: string; scope: string; label: string;
    active_electrons?: number; active_orbitals?: number; states?: Array<{ block: number; root: number; multiplicity: number; weight: number }>;
    spin_source?: string | null } | null;
};
export type PrintedWavefunctions = { job_id: string; sources: PrintedWavefunctionSource[]; diagnostics: string[]; source_route?: WavefunctionSourceRoute; toolchain_id?: string };
export type FieldGenerationRequest = {
  job_id: string; mo_block_id: string; kind: GeneratedFieldKind; result_revision?: number;
  shape: [number, number, number]; padding_angstrom: number; workers: number;
  channel?: string; orbital_index?: number;
  source_route?: WavefunctionSourceRoute; native_source_id?: string; toolchain_id?: string;
};
export type OrbitalSelection = { channel: string; orbital_index: number };
export type GeneratedOrbitalSelection = OrbitalSelection & {
  spin: string; occupation: number | null; mo_block_id: string; source_route: WavefunctionSourceRoute;
};
export function generatedOrbitalSelection(request: FieldGenerationRequest, source: PrintedWavefunctionSource | undefined): GeneratedOrbitalSelection | null {
  if (request.kind !== "orbital" || !source || source.mo_block_id !== request.mo_block_id) return null;
  const channel = source.channels.find(item => item.id === request.channel);
  const row = channel?.mo_indices.indexOf(request.orbital_index!) ?? -1;
  if (!channel || row < 0) return null;
  const occupation = channel.occupations[row];
  return { channel: channel.id, spin: channel.spin, orbital_index: request.orbital_index!,
    occupation: occupation != null && Number.isFinite(occupation) ? occupation : null,
    mo_block_id: source.mo_block_id, source_route: request.source_route ?? "printed" };
}
/** Channel IDs are source-owned identifiers; equal indices never imply a spin pair. */
export function orbitalSelectionKey(item: OrbitalSelection): string {
  return JSON.stringify([item.channel, item.orbital_index]);
}
export function generationRequests(request: FieldGenerationRequest, orbitals: OrbitalSelection[]): FieldGenerationRequest[] {
  if (request.kind !== "orbital") return [request];
  const seen = new Set<string>();
  return orbitals.filter(item => {
    const key = orbitalSelectionKey(item);
    if (seen.has(key)) return false;
    seen.add(key); return true;
  }).map(item => ({ ...request, channel: item.channel, orbital_index: item.orbital_index }));
}
export function orbitalChannelLabel(channel: PrintedWavefunctionChannel): string {
  return channel.spin === "alpha" ? "Alpha (α)" : channel.spin === "beta" ? "Beta (β)" : channel.spin === "restricted" ? "Spatial" : channel.spin || channel.id;
}
export type FieldGenerationTask = {
  id: string; status: "queued" | "running" | "complete" | "failed" | "cancelled";
  progress: number; message: string; volume: VolumeMetadata | null; error: string | null;
};
export type VolumeGenerationActivity = {
  jobId: string | null;
  resultRevision?: number;
  status: FieldGenerationTask["status"] | "submitting" | "cancelling";
  progress: number | null;
  message: string;
  description: string;
  startedAt: number;
  finishedAt: number | null;
  error: string;
  cancel: () => void;
};
export const generationKinds: Array<[GeneratedFieldKind, string]> = [
  ["electron-density", "Electron density"], ["spin-density", "Spin density · α − β"], ["orbital", "Orbital amplitude"]
];
export const generationPresets = [
  { name: "Preview", points: 48 }, { name: "Standard", points: 80 }, { name: "Fine", points: 128 }
];
export function generationSourceLabel(source: PrintedWavefunctionSource): string {
  if (source.source_route === "saved" || source.native_source_id) {
    return [...new Set([source.orbital_file, source.density_name || source.density_context?.label || "Saved orbitals"].filter(Boolean))].join(" · ");
  }
  return `${source.mo_block_id.replace("mo-block-", "Block ")} · ${source.reference_type} · line ${source.source_line}`;
}
export function sourceAvailabilityMessage(source: PrintedWavefunctionSource): string {
  if (source.source_route === "saved" || source.native_source_id) return "This saved source could not be validated for field generation. Check its source details or select another saved density or orbital set.";
  const incomplete = source.channels.filter(item => item.status && item.status !== "complete");
  if (incomplete.length) {
    const names = incomplete.map(item => item.spin === "alpha" ? "alpha" : item.spin === "beta" ? "beta" : "spatial").join(" and ");
    return `The ${names} orbital table${incomplete.length > 1 ? "s" : ""} could not be read completely. A complete coefficient set is required for generation.`;
  }
  return source.reference_type === "CASSCF"
    ? "This CAS source needs complete orbital coefficients and density matrices matched to the same orbital basis and selected state or ensemble."
    : "This block does not yet provide a complete, compatible set of orbitals, basis functions and coordinates.";
}
export function generationIsActive(task: FieldGenerationTask | null): boolean {
  return task?.status === "queued" || task?.status === "running";
}

/** UI bounds mirror the generation API; the server independently validates every request. */
export function generationValidation(request: FieldGenerationRequest, source: PrintedWavefunctionSource | undefined): string | null {
  if (!request.job_id) return "Select a parsed calculation first.";
  if (!source || request.mo_block_id !== source.mo_block_id) return request.source_route === "saved" ? "Choose the saved density or orbital source." : "Choose the printed MO block to reconstruct.";
  const saved = source.source_route === "saved" || Boolean(source.native_source_id);
  if (saved !== (request.source_route === "saved")) return "The source route changed. Select the matching wavefunction source again.";
  if (saved && (!source.native_source_id || request.native_source_id !== source.native_source_id)) return "Choose a validated saved density or orbital source.";
  if (!source.available_kinds.includes(request.kind)) return "This property is unavailable for the selected source. See its diagnostics.";
  if (request.shape.length !== 3 || request.shape.some(n => !Number.isInteger(n) || n < 8 || n > 192)) return "Use 8–192 whole grid points on each axis.";
  if (request.shape.reduce((total, n) => total * n, 1) > 4_000_000) return "Use at most 4,000,000 grid points in total.";
  if (!Number.isFinite(request.padding_angstrom) || request.padding_angstrom < .1 || request.padding_angstrom > 20) return "Padding must be between 0.1 and 20 Å on each side.";
  if (!Number.isInteger(request.workers) || request.workers < 1 || request.workers > 8) return "Choose between 1 and 8 CPU workers.";
  if (request.kind === "orbital") {
    const channel = source.channels.find(item => item.id === request.channel);
    if (!channel) return "Choose the orbital spin channel.";
    if (!Number.isInteger(request.orbital_index) || !channel.mo_indices.includes(request.orbital_index!)) return "Choose an available zero-based ORCA orbital index.";
  }
  return null;
}

export async function generationRequest<T>(path: string, options: { method?: "GET" | "POST" | "DELETE"; body?: unknown; signal?: AbortSignal } = {}): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: options.method ?? "GET", signal: options.signal,
    ...(options.body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.body) })
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map(item => item.msg ?? JSON.stringify(item)).join("; ") : `Request failed (${response.status}).`);
  }
  return payload as T;
}
