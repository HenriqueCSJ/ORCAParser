import type {
  GeometryAtom
} from "../workbenchDomain";
import {
  normalizeElementSymbol
} from "./moleculeElementPalettes";
import {
  distanceBetweenAtoms
} from "./moleculeConnectivity";
import {
  inferredBondCutoff
} from "./moleculeViewerModel";

export type MoleculeAtomIndexBase = "zero" | "one";

export type BondIndexObservation = {
  rawIndex: number;
  symbol?: unknown;
};

export type BondIndexPairObservation = BondIndexObservation & {
  partnerRawIndex: number;
  partnerSymbol?: unknown;
};

export function buildBondOrderIndexResolver(
  atoms: GeometryAtom[],
  observations: BondIndexObservation[],
  pairObservations: BondIndexPairObservation[] = []
) {
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const finiteObservations = observations
    .map((observation) => ({
      rawIndex: Math.round(observation.rawIndex),
      symbol: normalizeBondOrderSymbol(observation.symbol)
    }))
    .filter((observation) => Number.isFinite(observation.rawIndex));
  const finitePairs = pairObservations
    .map((observation) => ({
      rawIndex: Math.round(observation.rawIndex),
      symbol: normalizeBondOrderSymbol(observation.symbol),
      partnerRawIndex: Math.round(observation.partnerRawIndex),
      partnerSymbol: normalizeBondOrderSymbol(observation.partnerSymbol)
    }))
    .filter((observation) => Number.isFinite(observation.rawIndex) && Number.isFinite(observation.partnerRawIndex));
  const rawIndices = Array.from(new Set([
    ...finiteObservations.map((observation) => observation.rawIndex),
    ...finitePairs.flatMap((observation) => [observation.rawIndex, observation.partnerRawIndex])
  ]));
  if (!atoms.length || !rawIndices.length) {
    return () => null;
  }
  const fallbackOffset = fallbackBondIndexOffset(rawIndices, atoms.length);
  const minRaw = Math.min(...rawIndices);
  const maxRaw = Math.max(...rawIndices);
  const offsetStart = 1 - minRaw;
  const offsetEnd = atoms.length - maxRaw;
  const candidateOffsets = offsetStart <= offsetEnd
    ? Array.from({ length: offsetEnd - offsetStart + 1 }, (_, index) => offsetStart + index)
    : [fallbackOffset];
  const uniqueObservations = Array.from(
    new Map(finiteObservations.map((observation) => [`${observation.rawIndex}:${observation.symbol ?? ""}`, observation])).values()
  );
  const scoreOffset = (offset: number) => {
    let score = -Math.abs(offset - fallbackOffset) * 0.01;
    for (const observation of uniqueObservations) {
      const atom = atomByRow.get(observation.rawIndex + offset);
      if (!atom) {
        score -= 8;
        continue;
      }
      score += 0.4;
      if (observation.symbol) {
        score += normalizeElementSymbol(atom.symbol) === observation.symbol ? 4 : -7;
      }
    }
    for (const observation of finitePairs) {
      const from = atomByRow.get(observation.rawIndex + offset);
      const to = atomByRow.get(observation.partnerRawIndex + offset);
      if (!from || !to || from.row === to.row) {
        score -= 10;
        continue;
      }
      if (observation.symbol) {
        score += normalizeElementSymbol(from.symbol) === observation.symbol ? 2 : -4;
      }
      if (observation.partnerSymbol) {
        score += normalizeElementSymbol(to.symbol) === observation.partnerSymbol ? 2 : -4;
      }
      const distanceAng = distanceBetweenAtoms(from, to);
      const cutoff = inferredBondCutoff(from, to);
      if (distanceAng >= 0.35 && distanceAng <= cutoff * 1.12) {
        score += 7;
      } else if (distanceAng >= 0.35 && distanceAng <= cutoff * 1.45) {
        score += 1.2;
      } else {
        score -= 8;
      }
    }
    return score;
  };
  const bestOffset = candidateOffsets
    .map((offset) => ({ offset, score: scoreOffset(offset) }))
    .sort((left, right) => right.score - left.score || Math.abs(left.offset) - Math.abs(right.offset))[0]?.offset ?? fallbackOffset;
  return (rawIndex: number, symbol?: unknown) => {
    const atom = atomByRow.get(Math.round(rawIndex) + bestOffset) ?? null;
    const expectedSymbol = normalizeBondOrderSymbol(symbol);
    if (atom && expectedSymbol && normalizeElementSymbol(atom.symbol) !== expectedSymbol) {
      return null;
    }
    return atom;
  };
}

export function fallbackBondIndexOffset(indices: number[], atomCount: number) {
  const base = inferParserBondIndexBase(indices, atomCount);
  return base === "zero" ? 1 : 0;
}

export function normalizeBondOrderSymbol(value: unknown) {
  const text = String(value ?? "").trim();
  if (!text) {
    return "";
  }
  return normalizeElementSymbol(text.replace(/[^A-Za-z]/g, ""));
}

export function bondAtomIndex(row: Record<string, unknown>, side: "from" | "to") {
  const keys = side === "from"
    ? ["atom_i", "atom_index_i", "from_index", "atom1_index", "atom_a_index", "i", "from", "atom1", "atom_a"]
    : ["atom_j", "atom_index_j", "to_index", "atom2_index", "atom_b_index", "j", "to", "atom2", "atom_b"];
  return firstNumber(...keys.map((key) => row[key]));
}

export function bondAtomSymbol(row: Record<string, unknown>, side: "from" | "to") {
  const keys = side === "from"
    ? ["symbol_i", "element_i", "from_symbol", "atom1_symbol", "atom_a_symbol", "symbol1", "element1"]
    : ["symbol_j", "element_j", "to_symbol", "atom2_symbol", "atom_b_symbol", "symbol2", "element2"];
  return keys.map((key) => row[key]).find((value) => normalizeBondOrderSymbol(value));
}

export function inferParserBondIndexBase(indices: number[], atomCount: number): MoleculeAtomIndexBase {
  if (!indices.length || indices.some((index) => index === 0)) {
    return "zero";
  }
  const integerIndices = indices.filter((index) => Number.isInteger(index));
  if (integerIndices.length === indices.length && integerIndices.every((index) => index >= 1 && index <= atomCount)) {
    return "one";
  }
  return "zero";
}

export function atomFromParsedBondIndex(atoms: GeometryAtom[], index: number, indexBase: MoleculeAtomIndexBase) {
  if (!Number.isInteger(index)) {
    return null;
  }
  return indexBase === "one" ? atoms[index - 1] ?? null : atoms[index] ?? null;
}

function firstNumber(...values: unknown[]) {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) {
      return value;
    }
    if (typeof value === "string" && value.trim() !== "") {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) {
        return parsed;
      }
    }
  }
  return null;
}
