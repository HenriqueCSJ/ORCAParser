import type { VolumeMetadata } from "./volumeModel";

/** An overlay shares Cartesian coordinates; never silently align two geometries. */
export function orbitalOverlayIssue(reference: VolumeMetadata, candidate: VolumeMetadata): string | null {
  if (reference.kind !== "orbital" || candidate.kind !== "orbital") return "Choose orbital amplitudes to show together.";
  if (!reference.units.trim() || reference.units === "unknown" || reference.units !== candidate.units) return "Known, matching orbital amplitude units are required.";
  if (!reference.atoms.length || reference.atoms.length !== candidate.atoms.length) return "Matching molecular coordinates are required.";
  for (let i = 0; i < reference.atoms.length; i++) {
    const a = reference.atoms[i], b = candidate.atoms[i];
    if (a.atomic_number !== b.atomic_number || ["x", "y", "z"].some(key => {
      const x = a[key as "x"], y = b[key as "x"];
      return !Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x - y) > 1e-6;
    })) return "The atom order or molecular coordinates differ.";
  }
  return null;
}

export const ORBITAL_PHASE_PAIRS = [
  { positive: "#9267bb", negative: "#66ad91" },
  { positive: "#c76186", negative: "#70a9c4" },
  { positive: "#b79843", negative: "#617bbe" },
  { positive: "#57917c", negative: "#b77354" },
  { positive: "#9d668a", negative: "#879653" }
];

export function orbitalPhasePair(index: number) {
  return ORBITAL_PHASE_PAIRS[((index % ORBITAL_PHASE_PAIRS.length) + ORBITAL_PHASE_PAIRS.length) % ORBITAL_PHASE_PAIRS.length];
}

export function orbitalColorIndex(fields: VolumeMetadata[], activeId: string, id: string) {
  return fields.filter(item => item.kind === "orbital" && item.id !== activeId).findIndex(item => item.id === id);
}

export function orbitalIdentityLabel(field: VolumeMetadata): string {
  const source = field.source;
  const selection = source.orbital_selection;
  const spin = selection?.spin ?? source.spin ?? source.spin_channel ?? source.channel;
  const index = selection?.orbital_index ?? source.orbital_index;
  const occupation = selection ? selection.occupation : source.occupation;
  const origin = source.workbench_source?.orbital_file ?? source.workbench_source?.mo_block_id ?? selection?.mo_block_id ?? source.mo_block_id;
  if (Number.isInteger(index)) return `${spin === "alpha" ? "α" : spin === "beta" ? "β" : spin || "Orbital"} MO ${index} · occ ${typeof occupation === "number" && Number.isFinite(occupation) ? occupation : "unknown"}${origin ? ` · ${origin}` : ""}`;
  return field.label;
}
