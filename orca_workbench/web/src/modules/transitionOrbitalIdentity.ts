// Matches the current TDDFT parser tolerance; not a method/state identity rule.
export const NTO_ENERGY_TOLERANCE_EV = 0.005;

export type NtoReferenceState = {
  state: number;
  energyEv: number;
  method?: string;
  manifold?: string;
  multiplicity?: number | null;
  blockIndex?: number | null;
};

export type NtoAssociation<T extends NtoReferenceState> = {
  matched: T | null;
  alignment: boolean | null;
  basis: "printed-root-and-energy" | "parser-energy-match" | null;
  reason: string;
};

function number(value: unknown): number | null {
  if (typeof value !== "number" && typeof value !== "string") return null;
  if (typeof value === "string" && !value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function firstNumber(...values: unknown[]) {
  for (const value of values) { const parsed = number(value); if (parsed !== null) return parsed; }
  return null;
}

function text(value: unknown) {
  return typeof value === "string" && value.trim() ? value.trim().toLowerCase() : null;
}

function manifold(value: unknown) {
  return text(value)?.replace(/s$/, "") ?? null;
}

/** Only compare fields that a source actually exposes. A known source context
 * cannot be matched to a reference that has lost that context. */
export function ntoIdentityCompatible(row: Record<string, unknown>, reference: NtoReferenceState) {
  const fields: Array<[unknown, unknown]> = [
    [firstNumber(row.block_index, row.excited_state_block_index, row.assignment_block_index), reference.blockIndex],
    [firstNumber(row.multiplicity, row.assignment_multiplicity), reference.multiplicity],
    [text(row.method ?? row.assignment_method), text(reference.method)],
    [manifold(row.manifold ?? row.assignment_manifold), manifold(reference.manifold)]
  ];
  return fields.every(([source, target]) => source === null || source === undefined || source === target);
}

export function resolveNtoAssociation<T extends NtoReferenceState>(
  row: Record<string, unknown>, references: T[], toleranceEv = NTO_ENERGY_TOLERANCE_EV
): NtoAssociation<T> {
  const unresolved = (alignment: boolean | null, reason: string): NtoAssociation<T> => ({ matched: null, alignment, basis: null, reason });
  const flags = [row.energy_match_consistent, row.root_energy_match_within_tolerance, row.energy_match_within_tolerance];
  // A parser-rejected nearest candidate is still present in energy_matched_state.
  // Do not rehabilitate it through a root-number or energy-only fallback.
  if (flags.some(flag => flag === false)) return unresolved(false, "Parser reports an NTO/root energy mismatch.");
  const printedRoot = number(row.state);
  const parserRoot = number(row.energy_matched_state);
  const sameRootConfirmed = row.energy_match_consistent === true || row.root_energy_match_within_tolerance === true;
  const parserMatchConfirmed = row.energy_match_within_tolerance === true;
  const useParserRoot = !sameRootConfirmed && parserMatchConfirmed && parserRoot !== null;
  const targetRoot = useParserRoot ? parserRoot : printedRoot;
  if (targetRoot === null) return unresolved(null, "No validated root identity is available.");

  const rootCandidates = references.filter(reference => reference.state === targetRoot);
  const candidates = rootCandidates.filter(reference => ntoIdentityCompatible(row, reference));
  if (candidates.length > 1) return unresolved(null, "Several reference states share this root; select a unique method, manifold and block.");
  if (!candidates.length) return unresolved(null, rootCandidates.length
    ? "The NTO and reference method, manifold or block do not match."
    : "The identified reference root is unavailable in this selection.");

  const candidate = candidates[0];
  const energy = firstNumber(row.energy_eV, row.energy_ev);
  if (energy === null || !Number.isFinite(candidate.energyEv)) return unresolved(null, "Energy evidence is missing for the identified root.");
  const tolerance = Number.isFinite(toleranceEv) && toleranceEv > 0 ? toleranceEv : NTO_ENERGY_TOLERANCE_EV;
  if (Math.abs(candidate.energyEv - energy) > tolerance + 1e-12) return unresolved(false, "NTO and reference energies differ beyond tolerance.");
  const reportedDelta = number(useParserRoot ? row.energy_matched_delta_eV : row.root_energy_delta_eV);
  if (reportedDelta !== null && Math.abs(reportedDelta) > tolerance + 1e-12) return unresolved(false, "Reported NTO/root energy difference exceeds tolerance.");

  // A unique printed-root/energy match can supply a pair attachment, including
  // EOM/STEOM payloads without TDDFT flags. It must not invent parser alignment.
  const alignment = sameRootConfirmed || (parserMatchConfirmed && parserRoot === printedRoot) ? true : null;
  return {
    matched: candidate,
    alignment,
    basis: useParserRoot ? "parser-energy-match" : "printed-root-and-energy",
    reason: alignment === true ? "Printed root and energy alignment verified."
      : useParserRoot ? "Parser energy association verified; printed-root alignment is not established."
      : "Printed root and energy match; parser alignment is not reported."
  };
}

export function findAssignedNtoRecord(
  rows: Record<string, unknown>[], stateNumber: number, energyEv: number,
  context: Omit<NtoReferenceState, "state" | "energyEv"> = {}, toleranceEv = NTO_ENERGY_TOLERANCE_EV
) {
  const reference = { ...context, state: stateNumber, energyEv };
  const candidates = rows.filter(row => resolveNtoAssociation(row, [reference], toleranceEv).matched !== null);
  return candidates.length === 1 ? candidates[0] : null;
}

export function ntoAlignmentLabel(alignment: boolean | null) {
  return alignment === true ? "consistent" : alignment === false ? "review" : "unknown";
}

export function ntoAlignmentCounts(states: Array<{ energyConsistent: boolean | null }>) {
  return {
    aligned: states.filter(state => state.energyConsistent === true).length,
    review: states.filter(state => state.energyConsistent === false).length,
    unknown: states.filter(state => state.energyConsistent !== true && state.energyConsistent !== false).length
  };
}
