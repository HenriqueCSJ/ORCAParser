import type { PropertiesResponse } from "../api";
import { HARTREE_TO_EV } from "../workbenchDomain";
import { getCasscfAnalysisObject } from "../workbenchModules/propertyFields";
import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import { buildCasscfScientificStates } from "./casscfWorkflowModel";
import { getArray, getRecord, isPlainObject, toNumber } from "./workbenchShared";

export type CasscfActiveOrbital = {
  index: number;
  energyEh: number | null;
  occupation: number | null;
  active: boolean;
  composition: string;
  contributions: CasscfOrbitalContribution[];
  nContributions: number | null;
};

export type CasscfOrbitalContribution = {
  atomIndex: number | null;
  element: string;
  aoLabel: string;
  percent: number | null;
};

const activeOrbitalSnapshot = memoizeSnapshot(buildCasscfActiveOrbitalsUncached);
export function buildCasscfActiveOrbitals(casscf: Record<string, unknown>): CasscfActiveOrbital[] {
  return isWorkbenchSnapshot(casscf) ? activeOrbitalSnapshot(casscf) : buildCasscfActiveOrbitalsUncached(casscf);
}

function buildCasscfActiveOrbitalsUncached(casscf: Record<string, unknown>): CasscfActiveOrbital[] {
  const summary = getRecord(casscf.summary);
  const activeRange = getRecord(summary.active_orbital_range);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const activeMoBlock = getRecord(casscf.loewdin_reduced_active_mos);
  const activeRows = getArray(activeMoBlock.orbitals).filter(isPlainObject);
  const fullCompositionRows = getArray(getRecord(casscf.loewdin_orbital_compositions).orbitals).filter(isPlainObject);
  const fullCompositionByIndex = new Map<number, Record<string, unknown>>();
  fullCompositionRows.forEach((row) => {
    const index = toNumber(row.index ?? row.orbital ?? row.mo);
    if (index !== null) {
      fullCompositionByIndex.set(index, row);
    }
  });
  const orbitalRows = activeRows.length
    ? activeRows
    : getArray(casscf.orbital_energies).filter(isPlainObject);
  const rows = orbitalRows
    .map((row): CasscfActiveOrbital | null => {
      const index = toNumber(row.index ?? row.orbital ?? row.mo);
      if (index === null) {
        return null;
      }
      const energyEh = toNumber(row.energy_Eh) ??
        toNumber(row.energy_eh) ??
        (toNumber(row.energy_eV) !== null ? toNumber(row.energy_eV)! / HARTREE_TO_EV : null);
      const active = activeRows.length > 0 || (rangeFirst !== null && rangeLast !== null && index >= rangeFirst && index <= rangeLast);
      const fullRow = fullCompositionByIndex.get(index);
      const rowContributions = parseCasscfContributions(row);
      const fullContributions = fullRow ? parseCasscfContributions(fullRow) : [];
      const contributions = fullContributions.length > rowContributions.length ? fullContributions : rowContributions;
      const compositionSource = fullContributions.length > rowContributions.length ? fullRow ?? row : row;
      return {
        index,
        energyEh,
        occupation: toNumber(row.occupation),
        active,
        composition: formatCasscfOrbitalComposition(compositionSource),
        contributions,
        nContributions: toNumber(compositionSource.n_contributions)
      };
    })
    .filter((row): row is CasscfActiveOrbital => row !== null)
    .sort((a, b) => a.index - b.index);

  if (rangeFirst === null || rangeLast === null) {
    return rows;
  }
  const margin = 0;
  const focused = rows.filter((row) => row.index >= rangeFirst - margin && row.index <= rangeLast + margin);
  return focused.length ? focused : rows;
}

function parseCasscfContributions(row: Record<string, unknown>): CasscfOrbitalContribution[] {
  return getArray(row.contributions)
    .filter(isPlainObject)
    .map((item) => ({
      atomIndex: toNumber(item.atom_index),
      element: String(item.element ?? "").trim(),
      aoLabel: String(item.ao_label ?? "").trim(),
      percent: toNumber(item.percent)
    }))
    .filter((item) => item.element || item.aoLabel || item.percent !== null);
}

function formatCasscfOrbitalComposition(row: Record<string, unknown>) {
  const contributions = parseCasscfContributions(row);
  return contributions
    .slice()
    .sort((a, b) => (b.percent ?? 0) - (a.percent ?? 0))
    .slice(0, 3)
    .map((item) => {
      const element = item.element;
      const atom = item.atomIndex !== null ? String(item.atomIndex) : "";
      const ao = item.aoLabel;
      const percent = item.percent;
      const orbital = [element && `${element}${atom}`, ao].filter(Boolean).join(" ");
      return percent !== null ? `${orbital} ${percent.toFixed(1)}%` : orbital;
    })
    .filter(Boolean)
    .join("; ");
}

export function countCasscfWorkbenchPanels(properties: PropertiesResponse | null) {
  const casscf = getCasscfAnalysisObject(properties);
  if (!casscf) {
    return 0;
  }
  let count = 0;
  if (Object.keys(getRecord(casscf.summary)).length || buildCasscfActiveOrbitals(casscf).length) {
    count += 1;
  }
  if (getArray(getRecord(casscf.convergence).macro_iterations).length > 1) {
    count += 1;
  }
  // A corrected state contributes its energy whether it gets a comparison
  // row of its own or is paired with a CASSCF state.
  if (buildCasscfScientificStates(casscf).some((state) => state.method !== "CASSCF" && state.relativeEnergyEv !== null)) {
    count += 1;
  }
  if (getArray(getRecord(casscf.relativistic).qdpt_blocks).length) {
    count += 1;
  }
  if (getArray(casscf.population_analyses).length) {
    count += 1;
  }
  return count;
}
