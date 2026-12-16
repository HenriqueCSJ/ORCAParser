import { getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";

export type ScfEvidenceScope = {
  kind: "iteration-block" | "file-summary" | "unresolved-block";
  blockIndex: number | null;
  parserFinalBlockIndex: number | null;
  lineStart: number | null;
  lineEnd: number | null;
  finalFileSectionsAssociated: boolean;
};

// scf.py associates rows/events with each iteration block. Its global energy,
// SCF CONVERGENCE, DFT and spin values are independent last-section searches.
// A final_block_index on the algorithm summary does not associate those fields.
export function resolveScfBlockData(scf: Record<string, unknown>, blockIndex: number | null) {
  const blocks = getArray(scf.scf_iteration_blocks).filter(isPlainObject);
  const parserFinalBlockIndex = toNumber(getRecord(scf.scf_algorithm_summary).final_block_index);
  const scope: ScfEvidenceScope = {
    kind: blocks.length ? "unresolved-block" : "file-summary",
    blockIndex: null,
    parserFinalBlockIndex,
    lineStart: null,
    lineEnd: null,
    finalFileSectionsAssociated: false
  };
  if (!blocks.length) return { data: scf, scope };
  const block = blocks.find((candidate, index) => (toNumber(candidate.block_index) ?? index + 1) === blockIndex);
  if (!block) return { data: {} as Record<string, unknown>, scope };
  const rows = getArray(block.rows).filter(isPlainObject);
  const finalRow = getRecord(block.final_row);
  const lastIterationEnergy = toNumber(finalRow.energy_Eh) ?? toNumber(rows[rows.length - 1]?.energy_Eh);
  const events = getArray(block.events).filter(isPlainObject).map(event => ({ ...event, block_index: blockIndex }));
  const data: Record<string, unknown> = {
    ...block,
    scf_iterations: rows,
    scf_cycles: toNumber(block.cycles),
    last_iteration_energy_Eh: lastIterationEnergy,
    scf_algorithm_events: events,
    scf_algorithm_summary: {
      block_count: blocks.length,
      selected_block_index: blockIndex,
      final_block_index: parserFinalBlockIndex,
      algorithms: getArray(block.algorithms),
      convergence_signal: typeof block.convergence_signal === "string" && block.convergence_signal.trim() ? block.convergence_signal : null,
      final_iteration: toNumber(finalRow.iteration) ?? toNumber(rows[rows.length - 1]?.iteration)
    }
  };
  return { data, scope: { ...scope, kind: "iteration-block" as const, blockIndex, lineStart: toNumber(block.line_start), lineEnd: toNumber(block.line_end) } };
}

export function buildScfFileFinalRows(scf: Record<string, unknown>): Record<string, unknown>[] {
  const excluded = new Set(["scf_iteration_blocks", "scf_iterations", "scf_algorithm_events", "scf_algorithm_summary"]);
  return Object.entries(scf).filter(([field]) => !excluded.has(field)).flatMap(([field, value]) => {
    const entries = isPlainObject(value) ? Object.entries(value).map(([key, nested]) => [`${field}.${key}`, nested] as const) : [[field, value] as const];
    return entries.map(([key, item]) => ({ field: key, value: item, scope: "Last printed file-level section; iteration-block association not reported" }));
  });
}
