import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import { getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";
import type { TableDataset } from "../workbenchModules/types";

export type CasscfMethodStage = "CASSCF" | "NEVPT2" | "QD-NEVPT2";
export type CasscfScientificState = {
  id: string;
  method: CasscfMethodStage;
  block: number | null;
  blockOccurrence: number | null;
  calculationOccurrence: number | null;
  sourceLine: number | null;
  methodOccurrence: number | null;
  root: number | null;
  multiplicity: number | null;
  symmetry: string;
  printedState: number | null;
  absoluteEnergyEh: number | null;
  relativeEnergyEv: number | null;
  reference: string;
  configurations: Record<string, unknown>[];
  configurationSource: string;
  correspondence: string;
  identityProvenance: Record<string, unknown>;
  source: Record<string, unknown>;
};

const records = (value: unknown) => getArray(value).filter(isPlainObject);

/** Ordinals are presentation labels, never a cross-method state identity. */
export function casscfRootIdentity(row: Record<string, unknown>): string | null {
  const mult = toNumber(row.multiplicity);
  const root = toNumber(row.root);
  if (mult === null || root === null) return null;
  return `M${mult}:R${root}`;
}

function compatibleRoot(left: Record<string, unknown>, right: Record<string, unknown>, sameMethod = true) {
  const key = casscfRootIdentity(left);
  if (!key || key !== casscfRootIdentity(right)) return false;
  const a = toNumber(left.block_index ?? left.block);
  const b = toNumber(right.block_index ?? right.block);
  if (a !== null && b !== null && a !== b) return false;
  for (const field of ["block_occurrence", "calculation_occurrence", ...(sameMethod ? ["method_occurrence", "result_block_occurrence"] : [])]) {
    const first = toNumber(left[field]), second = toNumber(right[field]);
    if (first !== null && second !== null && first !== second) return false;
  }
  for (const field of ["calculation_occurrence", ...(sameMethod ? ["method_stage", "method_occurrence"] : [])]) {
    if ((left[field] === undefined || left[field] === null) !== (right[field] === undefined || right[field] === null)) return false;
  }
  if (sameMethod && left.method_stage !== undefined && right.method_stage !== undefined && left.method_stage !== right.method_stage) return false;
  const firstSymmetry = left.symmetry ?? left.irrep, secondSymmetry = right.symmetry ?? right.irrep;
  return firstSymmetry === undefined || secondSymmetry === undefined || String(firstSymmetry) === String(secondSymmetry);
}

function uniqueRoot(rows: Record<string, unknown>[], row: Record<string, unknown>) {
  const candidates = rows.filter((candidate) => compatibleRoot(candidate, row));
  return candidates.length === 1 ? candidates[0] : null;
}

function uniqueLink(candidates: Record<string, unknown>[], row: Record<string, unknown>, owners: Record<string, unknown>[]) {
  const match = uniqueRoot(candidates, row);
  return match && owners.filter((owner) => compatibleRoot(owner, match)).length === 1 ? match : null;
}

function transitionRows(stage: Record<string, unknown>) {
  const transitions = getRecord(stage.transition_energies);
  const lowest = getRecord(transitions.lowest_root);
  const rows = records(transitions.states);
  if (Object.keys(lowest).length) rows.unshift({ ...lowest, delta_energy_eV: 0, reference: "lowest_root" });
  return rows;
}

function referenceLabel(stage: Record<string, unknown>, method: string) {
  const lowest = getRecord(getRecord(stage.transition_energies).lowest_root);
  const root = toNumber(lowest.root);
  const mult = toNumber(lowest.multiplicity);
  return root !== null && mult !== null
    ? `${method} lowest printed root: M=${mult}, root ${root}`
    : `${method} printed relative-energy reference (identity not supplied)`;
}

const sharedScientificStates = memoizeSnapshot((casscf: Record<string, unknown>) => buildCasscfScientificStatesUncached(casscf));

export function buildCasscfScientificStates(casscf: Record<string, unknown>): CasscfScientificState[] {
  return isWorkbenchSnapshot(casscf) ? sharedScientificStates(casscf) : buildCasscfScientificStatesUncached(casscf);
}

function buildCasscfScientificStatesUncached(casscf: Record<string, unknown>): CasscfScientificState[] {
  const output: CasscfScientificState[] = [];
  const blocks = records(casscf.state_blocks);
  const casRoots: Record<string, unknown>[] = blocks.length
    ? blocks.flatMap((block, occurrence) => records(block.roots).map((root) => ({
      ...root, multiplicity: block.multiplicity, block_index: block.block_index,
      block_occurrence: root.block_occurrence ?? block.block_occurrence ?? occurrence,
      calculation_occurrence: root.calculation_occurrence ?? block.calculation_occurrence,
      symmetry: root.symmetry ?? block.symmetry ?? block.irrep
    })))
    : records(casscf.states).length ? records(casscf.states) : records(casscf.state_assignments);

  function append(method: CasscfMethodStage, stage: Record<string, unknown>, rows: Record<string, unknown>[]) {
    const transitions = transitionRows(stage);
    const assignments = records(stage.state_assignments);
    const results = records(stage.state_results);
    rows.forEach((row, occurrence) => {
      const key = casscfRootIdentity(row);
      const sameStageUnique = rows.filter((candidate) => compatibleRoot(candidate, row)).length === 1;
      const transition = sameStageUnique ? uniqueLink(transitions, row, rows) : null;
      const result = sameStageUnique ? uniqueLink(results, row, rows) : null;
      const assignment = sameStageUnique ? uniqueLink(assignments, row, rows) : null;
      const parserCorrespondence = getRecord(assignment?.correspondence ?? row.correspondence);
      const parserRootStatus = String(getRecord(parserCorrespondence.casscf_root).status ?? "");
      // Only the parser can supply cross-method block scope. Preserve original row context in exports.
      const mappedContext: Record<string, unknown> = method === "NEVPT2" && parserRootStatus === "matched"
        ? { ...getRecord(getRecord(parserCorrespondence.casscf_root).identity), ...(assignment ?? row) } : {};
      const sourceBlock = toNumber(row.block_index ?? row.block);
      const sourceBlockOccurrence = toNumber(row.block_occurrence);
      const sourceCalculationOccurrence = toNumber(row.calculation_occurrence);
      const sourceSymmetry = row.symmetry ?? row.irrep;
      const block = sourceBlock ?? toNumber(mappedContext.block_index);
      const blockOccurrence = sourceBlockOccurrence ?? toNumber(mappedContext.block_occurrence);
      const calculationOccurrence = sourceCalculationOccurrence ?? toNumber(mappedContext.calculation_occurrence);
      const symmetry = String(sourceSymmetry ?? mappedContext.symmetry ?? mappedContext.irrep ?? "");
      const mappedFields = [
        sourceBlock === null && block !== null ? "block_index" : null,
        sourceBlockOccurrence === null && blockOccurrence !== null ? "block_occurrence" : null,
        sourceCalculationOccurrence === null && calculationOccurrence !== null ? "calculation_occurrence" : null,
        sourceSymmetry == null && symmetry ? "symmetry" : null
      ].filter(Boolean);
      const resolvedContext = { ...row, block_index: block, block_occurrence: blockOccurrence, calculation_occurrence: calculationOccurrence, ...(symmetry ? { symmetry } : {}) };
      const casCandidates = casRoots.filter((candidate) => compatibleRoot(candidate, resolvedContext, false));
      const cas = casCandidates.length === 1 && !["ambiguous", "unmatched", "unresolved"].includes(parserRootStatus) ? casCandidates[0] : null;
      const fromAssignment = row._workbench_record_source === "assignment";
      const rawConfigurations = fromAssignment && method !== "CASSCF" && row.configuration_source !== "pt2_result" ? [] : records(row.configurations);
      const resultConfigurations = records(result?.configurations);
      // QD eigenstates retain their own configurations; uncorrected character is never substituted.
      const inherited = method === "NEVPT2" && cas && parserRootStatus === "matched" ? records(cas.configurations) : [];
      const configurations = rawConfigurations.length ? rawConfigurations : resultConfigurations.length ? resultConfigurations : inherited;
      const configurationSource = rawConfigurations.length || resultConfigurations.length
        ? `${method} printed configurations`
        : inherited.length ? "CASSCF reference configurations (uncorrected)" : "No configurations printed for this record";
      const relativeEnergyEv = toNumber(row.delta_energy_eV) ?? toNumber(transition?.delta_energy_eV)
        ?? (method === "CASSCF" ? toNumber(row.relative_energy_eV) : null);
      const absoluteEnergyEh = toNumber(row.absolute_energy_Eh) ?? toNumber(row.energy_Eh) ?? toNumber(row.total_energy_Eh)
        ?? toNumber(result?.total_energy_Eh) ?? toNumber(result?.energy_Eh);
      const hasTransitionReference = toNumber(row.delta_energy_eV) !== null || toNumber(transition?.delta_energy_eV) !== null;
      output.push({
        id: `${method}:record${occurrence}:block-occ${blockOccurrence ?? "?"}:b${block ?? "?"}:${key ?? "unassigned"}`,
        method, block, blockOccurrence, root: toNumber(row.root),
        calculationOccurrence, sourceLine: toNumber(row.source_line),
        methodOccurrence: toNumber(row.method_occurrence),
        multiplicity: toNumber(row.multiplicity), symmetry,
        printedState: toNumber(row.state) ?? toNumber(transition?.state) ?? toNumber(assignment?.state),
        absoluteEnergyEh, relativeEnergyEv,
        reference: hasTransitionReference ? referenceLabel(stage, method)
          : `${method} printed root relative energy: block ${block ?? "?"}, occurrence ${blockOccurrence ?? "?"}; zero not identified`,
        configurations, configurationSource,
        correspondence: method === "CASSCF" ? "Printed CASSCF block/root"
          : method === "QD-NEVPT2" ? "QD eigenstate; cross-method character correspondence unresolved"
          : cas && sameStageUnique && parserRootStatus === "matched" ? "Unique parser-matched CASSCF reference root"
          : cas && sameStageUnique ? "Same multiplicity/root labels; parser correspondence not established"
          : `Cross-method correspondence ${parserRootStatus || "unresolved or ambiguous"}`,
        identityProvenance: {
          identity_context_source: mappedFields.length ? "source row plus parser-matched CASSCF reference context"
            : fromAssignment ? "parser assignment record" : "source row",
          parser_mapped_identity_fields: mappedFields.join(";"),
          source_record_kind: row._workbench_record_source ?? "casscf_root",
          source_block_index: sourceBlock, source_block_occurrence: sourceBlockOccurrence,
          source_calculation_occurrence: sourceCalculationOccurrence, source_symmetry: sourceSymmetry ?? null
        },
        source: { ...row, parser_assignment: assignment, correspondence: parserCorrespondence }
      });
    });
  }

  append("CASSCF", casscf, casRoots);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qd = getRecord(nevpt2.qd_nevpt2);
  for (const [method, stage] of [["NEVPT2", nevpt2], ["QD-NEVPT2", qd]] as const) {
    const totals = records(stage.total_energies);
    const results = records(stage.state_results);
    const assignments = records(stage.state_assignments);
    const base = totals.length ? totals : results.length ? results : assignments;
    const kind = totals.length ? "total" : results.length ? "result" : "assignment";
    const rows: Record<string, unknown>[] = base.map((row) => ({ ...row, _workbench_record_source: kind }));
    // Keep unmatched records reachable rather than restricting all methods to CASSCF coverage.
    for (const [sourceKind, extraRows] of [["result", results], ["assignment", assignments]] as const) {
      for (const row of extraRows) {
        if (!rows.some((candidate) => compatibleRoot(candidate, row))) rows.push({ ...row, _workbench_record_source: sourceKind });
      }
    }
    append(method, stage, rows);
  }
  return output;
}

export function casscfStateLabel(state: CasscfScientificState) {
  return `${state.method} · block ${state.block ?? "?"} · M=${state.multiplicity ?? "?"} · root ${state.root ?? "?"}${state.symmetry ? ` · ${state.symmetry}` : ""}`;
}

export function casscfStateExportRow(state: CasscfScientificState): Record<string, unknown> {
  return {
    state_id: state.id, method: state.method, block: state.block, block_occurrence: state.blockOccurrence,
    calculation_occurrence: state.calculationOccurrence, source_line: state.sourceLine,
    method_occurrence: state.methodOccurrence,
    multiplicity: state.multiplicity, root: state.root, symmetry: state.symmetry || null,
    printed_state: state.printedState, absolute_energy_Eh: state.absoluteEnergyEh,
    relative_energy_eV: state.relativeEnergyEv, relative_energy_reference: state.reference,
    correspondence: state.correspondence, configuration_source: state.configurationSource,
    ...state.identityProvenance
  };
}

export function casscfAveragingRows(casscf: Record<string, unknown>): Record<string, unknown>[] {
  return records(getRecord(casscf.ci_step).blocks).flatMap((block, occurrence) => {
    const roots = records(block.root_weights);
    return (roots.length ? roots : [{}]).map((root) => ({
      block: toNumber(block.block_index), block_occurrence: occurrence,
      multiplicity: toNumber(block.multiplicity), requested_roots: toNumber(block.number_roots),
      block_averaging_weight: toNumber(block.weight), root: toNumber(root.root),
      root_averaging_weight: toNumber(root.weight)
    }));
  });
}

export function casscfConvergenceLabel(casscf: Record<string, unknown>) {
  const convergence = getRecord(casscf.convergence);
  const summary = getRecord(casscf.summary);
  const status = String(convergence.status ?? summary.convergence_status ?? convergence.termination_status ?? "").toLowerCase();
  if (status === "converged") return "Converged (reported)";
  if (status === "not_converged") return "Not converged (reported)";
  if (status === "incomplete") return "Incomplete output";
  if (status === "not_confirmed") return "Convergence not confirmed";
  if (convergence.converged === true || summary.converged === true) return "Converged (reported)";
  if (convergence.failed === true || /failed|not_converged|not converged/.test(status)) return "Not converged (reported)";
  if (convergence.incomplete === true || /incomplete|truncated|interrupted/.test(status)) return "Incomplete output";
  return "Convergence not confirmed";
}

export function casscfTable(id: string, title: string, rows: Record<string, unknown>[], columns?: string[]): TableDataset {
  return { id: `casscf-${id}`, title, propertyKey: "casscf", path: `casscf.${id}`, rows,
    columns: columns ?? Array.from(new Set(rows.flatMap((row) => Object.keys(row)))) };
}

/** Lossless scalar paths also expose nested scheme/tensor payloads without another parser. */
export function casscfScalarRows(value: unknown, path = ""): Record<string, unknown>[] {
  if (Array.isArray(value)) return value.flatMap((item, index) => casscfScalarRows(item, `${path}[${index}]`));
  if (isPlainObject(value)) return Object.entries(value).flatMap(([key, item]) => casscfScalarRows(item, path ? `${path}.${key}` : key));
  return [{ field: path || "value", value: value ?? null }];
}

export function casscfPopulationSchemes(pass: Record<string, unknown>): string[] {
  const sections = getRecord(pass.sections);
  return Array.from(new Set([...getArray(pass.section_keys).map(String), ...Object.keys(sections)]))
    .filter((key) => Object.prototype.hasOwnProperty.call(sections, key));
}
