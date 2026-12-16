import type { VolumeMetadata } from "./volumeModel";

export type SectionPlacement = {
  mode: "grid" | "atoms" | "custom";
  atomIndices: [number, number, number]; offset: string; resolution: string;
  point: [string, string, string]; normal: [string, string, string]; rotation: string;
};
type Vec = [number, number, number];
const sub = (a: number[], b: number[]) => a.map((v, i) => v - b[i]) as Vec;
const add = (a: number[], b: number[]) => a.map((v, i) => v + b[i]) as Vec;
const scale = (a: number[], f: number) => a.map(v => v * f) as Vec;
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a: number[], b: number[]): Vec => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = (a: number[]) => scale(a, 1 / Math.hypot(...a));
const position = (a: VolumeMetadata["atoms"][number]): Vec => [a.x, a.y, a.z];
const finiteText = (s: string) => s.trim() !== "" && Number.isFinite(Number(s));
function corners(field: VolumeMetadata) {
  return Array.from({ length: 8 }, (_, index) => field.origin_angstrom.map((v, j) =>
    v + field.axes_angstrom.reduce((s, axis, i) => s + axis[j] * (field.shape[i] - 1) * ((index >> i) & 1), 0)) as Vec);
}

export function initialSectionPlacement(field?: VolumeMetadata): SectionPlacement {
  const atomIndices: [number, number, number] = [0, 1, 2];
  if (field && field.atoms.length >= 3) {
    const a = position(field.atoms[0]);
    atomIndices[1] = field.atoms.reduce((best, atom, i) => Math.hypot(...sub(position(atom), a)) > Math.hypot(...sub(position(field.atoms[best]), a)) ? i : best, 1);
    const u = sub(position(field.atoms[atomIndices[1]]), a);
    atomIndices[2] = field.atoms.reduce((best, atom, i) => Math.hypot(...cross(u, sub(position(atom), a))) > Math.hypot(...cross(u, sub(position(field.atoms[best]), a))) ? i : best, 2);
  }
  const center = field ? field.origin_angstrom.map((v, j) => v + field.axes_angstrom.reduce((s, a, i) => s + a[j] * (field.shape[i] - 1) / 2, 0)) : [0, 0, 0];
  return { mode: "grid", atomIndices, offset: "0", resolution: "160", point: center.map(v => String(Number(v.toPrecision(8)))) as SectionPlacement["point"], normal: ["0", "0", "1"], rotation: "0" };
}

export type SectionDefinition = { ok: false; error: string } | {
  ok: true; endpoint: "slice" | "section"; body: Record<string, unknown>;
  corners: Vec[]; normal: Vec; point: Vec; description: string; sampling: string;
};

/** One physical plane is shared by the sampler, section plot and 3D clipping. */
export function buildSectionDefinition(field: VolumeMetadata | null, axis: number, index: number, placement: SectionPlacement): SectionDefinition {
  if (!field) return { ok: false, error: "Load a field to define a section." };
  if (placement.mode === "grid") {
    if (![0,1,2].includes(axis) || !Number.isInteger(index) || index < 0 || index >= field.shape[axis]) return { ok: false, error: "Choose a grid plane within the retained field." };
    const remaining = [0,1,2].filter(i => i !== axis);
    const point = add(field.origin_angstrom, scale(field.axes_angstrom[axis], index));
    const u = scale(field.axes_angstrom[remaining[0]], field.shape[remaining[0]] - 1), v = scale(field.axes_angstrom[remaining[1]], field.shape[remaining[1]] - 1);
    const perpendicular = cross(field.axes_angstrom[remaining[0]], field.axes_angstrom[remaining[1]]);
    // Match the plot's right-handed U x V frame, including signed atom distances.
    const normal = unit(perpendicular);
    const cart = normal.findIndex(v => Math.abs(v) > 1 - 1e-10);
    const description = cart >= 0 ? `${["x","y","z"][cart]} = ${Number(point[cart].toPrecision(6))} Å` : `Grid plane ${index + 1} · n = (${normal.map(v => v.toFixed(3)).join(", ")})`;
    return { ok: true, endpoint: "slice", body: { axis, index }, normal, point, corners: [point, add(point,u),add(add(point,u),v),add(point,v)], description, sampling: "Retained grid samples; no resampling" };
  }
  if (!finiteText(placement.offset) || !finiteText(placement.rotation)) return { ok: false, error: "Plane offset and rotation must be finite numbers." };
  const resolution = Number(placement.resolution);
  if (!Number.isInteger(resolution) || resolution < 16 || resolution > 512) return { ok: false, error: "Choose 16–512 section samples along the longest side." };
  let point: Vec, normal: Vec, u: Vec;
  if (placement.mode === "atoms") {
    const ids = placement.atomIndices;
    if (new Set(ids).size !== 3 || ids.some(i => !Number.isInteger(i) || i < 0 || i >= field.atoms.length)) return { ok: false, error: "Choose three different atoms to define the plane." };
    const [a,b,c] = ids.map(i => position(field.atoms[i]));
    const ab = sub(b,a), ac = sub(c,a), perpendicular = cross(ab,ac);
    if (Math.hypot(...ab) < 1e-10 || Math.hypot(...ac) < 1e-10 || Math.hypot(...perpendicular) <= Math.hypot(...ab)*Math.hypot(...ac)*1e-6) return { ok: false, error: "These atoms are collinear or too nearly collinear. Choose another third atom." };
    normal = unit(perpendicular); u = unit(ab); point = a;
  } else {
    if (![...placement.point, ...placement.normal].every(finiteText)) return { ok: false, error: "The plane point and normal need three finite coordinates." };
    point = placement.point.map(Number) as Vec; const raw = placement.normal.map(Number);
    if (Math.hypot(...raw) < 1e-12) return { ok: false, error: "The plane normal must have a nonzero length." };
    normal = unit(raw);
    const reference = [0,0,0]; reference[normal.reduce((best,v,i) => Math.abs(v) < Math.abs(normal[best]) ? i : best, 0)] = 1;
    u = unit(sub(reference,scale(normal,dot(reference,normal))));
  }
  let v = cross(normal,u);
  const angle = Number(placement.rotation) * Math.PI / 180;
  u = add(scale(u,Math.cos(angle)),scale(v,Math.sin(angle))); v = cross(normal,u);
  point = add(point,scale(normal,Number(placement.offset)));
  const projected = corners(field).map(c => { const delta = sub(c,point); return [dot(delta,u),dot(delta,v)]; });
  const lo = [0,1].map(i => Math.min(...projected.map(p => p[i]))), hi = [0,1].map(i => Math.max(...projected.map(p => p[i])));
  const span = sub([...hi,0],[...lo,0]);
  if (![...point,...normal,...u,...v,...lo,...hi].every(Number.isFinite) || Math.min(span[0],span[1]) <= 1e-10) return { ok: false, error: "The plane extent is degenerate or outside the supported coordinate range." };
  const origin = add(add(point,scale(u,lo[0])),scale(v,lo[1]));
  const fullU = scale(u,span[0]), fullV = scale(v,span[1]);
  const [width,height] = span.slice(0,2).map(length => Math.max(2, Math.round((resolution-1)*length / Math.max(span[0],span[1]))+1));
  return { ok: true, endpoint: "section", body: { origin_angstrom: origin, u_angstrom: fullU, v_angstrom: fullV, width, height }, normal, point,
    corners: [origin,add(origin,fullU),add(add(origin,fullU),fullV),add(origin,fullV)],
    description: `${placement.mode === "atoms" ? `Atoms ${placement.atomIndices.join(" / ")}` : "Custom plane"} · offset ${Number(placement.offset)} Å`,
    sampling: `${width} × ${height} interpolated samples · outside the source grid is unavailable` };
}

/** Nearest actual grid plane, using the reciprocal axis for skew grids. */
export function sectionIndexAtAtom(field: VolumeMetadata, axis: number, atomIndex: number) {
  const remaining = [0,1,2].filter(i => i !== axis), perpendicular = cross(field.axes_angstrom[remaining[0]],field.axes_angstrom[remaining[1]]);
  const index = dot(sub(position(field.atoms[atomIndex]),field.origin_angstrom),perpendicular) / dot(field.axes_angstrom[axis],perpendicular);
  return Math.max(0,Math.min(field.shape[axis]-1,Math.round(index)));
}

export function parseSectionContours(text: string): { levels: number[]; error: string } {
  if (!text.trim()) return { levels: [], error: "Enter contour levels in field units, separated by commas." };
  const parts = text.trim().split(/[\s,;]+/), levels = parts.map(Number);
  if (levels.length > 16 || !levels.every(Number.isFinite)) return { levels: [], error: "Use up to 16 finite contour levels, separated by commas." };
  return { levels: Array.from(new Set(levels)).sort((a,b) => a-b), error: "" };
}
