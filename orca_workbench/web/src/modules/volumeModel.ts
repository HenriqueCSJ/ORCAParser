import atomicProperties from "../data/atomicProperties.json";
import type { GeometryAtom } from "../workbenchDomain";
import type { VolumeMeshSurface } from "./MoleculeVolumeLayer";

export type VolumeMetadata = {
  id: string; label: string; kind: string; units: string; shape: [number, number, number];
  origin_angstrom: number[]; axes_angstrom: number[][];
  atoms: { atomic_number: number; x: number; y: number; z: number }[];
  min: number; max: number; integral: number; integral_units?: string; voxel_volume: number;
  integral_trapezoid?: number | null; integral_trapezoid_method?: string;
  storage_precision?: string; sampling_assessment?: string; orbital_norm?: number | null; orbital_norm_units?: string; orbital_norm_method?: string;
  suggested_isovalue?: number; warnings: string[]; source: Record<string, any>; timings?: Record<string, number>;
};
export type VolumeMesh = { level: number; positions: string; normals: string; indices: string; values?: string };
export type VolumeMeshResult = { meshes: VolumeMesh[]; [key: string]: any };
export type VolumeSlice = { width: number; height: number; values: string; value_dtype?: "float32" | "float64"; corners_angstrom: number[][]; min: number | null; max: number | null; units: string; [key: string]: any };
export type VolumePalette = "balance" | "viridis" | "inferno" | "gray";
export type VolumeRangeMode = "field" | "section" | "manual";
export const VOLUME_SIGN_COLORS = { positive: "#dd8c50", negative: "#438fbd" };

export function volumeDisplayDefaults(field: { min: number; max: number }) {
  return {
    sign: field.min < 0 ? field.max > 0 ? "both" : "negative" : "positive",
    palette: (field.min < 0 ? "balance" : "viridis") as VolumePalette
  };
}

/** Field-wide limits remain fixed as the section moves; local contrast is explicit. */
export function volumeDisplayRange(field: { min: number; max: number } | null | undefined,
  section: { min: number | null; max: number | null } | null | undefined, mode: VolumeRangeMode,
  palette: VolumePalette, manualLow: string, manualHigh: string) {
  if (mode === "manual") return { low: Number(manualLow), high: Number(manualHigh) };
  const bounds = mode === "section" && section ? section : field;
  const minimum = bounds?.min ?? 0, maximum = bounds?.max ?? 1;
  const peak = Math.max(Math.abs(minimum), Math.abs(maximum));
  return palette === "balance" ? { low: -peak, high: peak } : { low: minimum, high: maximum };
}
export type SharedVolumeScene = {
  exportBlocked?: string;
  surfaces: VolumeMeshSurface[]; gridCorners?: [number, number, number][]; showGrid?: boolean;
  clipPlane?: { normal: [number, number, number]; constant: number };
  source: { label: string; units: string; isovalue: number; equation?: string;
    layers?: Array<{ field: VolumeMetadata; isovalue: number; positive: string; negative: string; opacity: number }> };
  legend?: { color: string; label: string }[];
  mappingLabel?: string;
};

export async function volumeRequest<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/volumes${path}`, {
    method: body === undefined ? "GET" : "POST", signal,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  }
  return response.json();
}

export function decodeVolumeFloat32(encoded: string) {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}
export function decodeVolumeSamples(encoded: string, dtype: "float32" | "float64" = "float32") {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  if (dtype === "float64") return new Float64Array(bytes.buffer);
  if (dtype === "float32") return new Float32Array(bytes.buffer);
  throw new Error("Unsupported section sample precision.");
}
export function decodeVolumeUint32(encoded: string) {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return new Uint32Array(bytes.buffer);
}

export function volumeAtoms(field: VolumeMetadata): GeometryAtom[] {
  const elements = new Map(atomicProperties.elements.map(element => [element.atomicNumber, element.symbol]));
  return field.atoms.map((atom, index) => ({ row: index + 1, label: `${index}-${elements.get(atom.atomic_number) ?? "X"}`, symbol: elements.get(atom.atomic_number) ?? "X", x: atom.x, y: atom.y, z: atom.z, xAng: atom.x, yAng: atom.y, zAng: atom.z }));
}

export function volumeGridCorners(field: VolumeMetadata): [number, number, number][] {
  return Array.from({ length: 8 }, (_, index) => [0, 1, 2].map(component => field.origin_angstrom[component] + field.axes_angstrom.reduce((sum, axis, dimension) => sum + axis[component] * (field.shape[dimension] - 1) * ((index >> dimension) & 1), 0)) as [number, number, number]);
}

const palettes: Record<VolumePalette, number[][]> = {
  balance: [[36, 72, 147], [73, 136, 190], [240, 240, 231], [225, 133, 82], [169, 39, 53]],
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  inferno: [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
  gray: [[248, 250, 252], [15, 23, 42]]
};
export function volumeColor(value: number, low: number, high: number, palette: VolumePalette): number[] {
  const stops = palettes[palette];
  const t = Math.max(0, Math.min(1, (value - low) / (high - low || 1))) * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(t)), part = t - index;
  return stops[index].map((channel, component) => Math.round(channel + part * (stops[index + 1][component] - channel)));
}
export function volumeColorGradient(palette: VolumePalette) { return `linear-gradient(to right, ${palettes[palette].map(color => `rgb(${color.join(",")})`).join(",")})`; }
export function volumeVertexColors(values: Float32Array, low: number, high: number, palette: VolumePalette) {
  const colors = new Float32Array(values.length * 3);
  values.forEach((value, index) => volumeColor(value, low, high, palette).forEach((channel, component) => {
    const srgb = channel / 255;
    colors[index * 3 + component] = srgb <= .04045 ? srgb / 12.92 : ((srgb + .055) / 1.055) ** 2.4;
  }));
  return colors;
}

export function volumeNumber(value: number | undefined) {
  if (value === undefined || !Number.isFinite(value)) return "—";
  if (value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 10000)) return value.toExponential(3);
  return Number(value.toPrecision(5)).toString();
}
