import type {
  GeometryAtom,
  GeometryBond,
  GeometryInteraction,
  GeometryInteractionKind
} from "../workbenchDomain";
import {
  normalizeElementSymbol
} from "./moleculeElementPalettes";
import {
  covalentRadiusAngstrom,
  inferredBondCutoff,
  isHydrogenAtom,
  isMetalAtom,
  isMetalNonmetalPair,
  metalMetalInferredBondCutoff,
  maxDisplayValence,
  vdwRadiusAngstrom
} from "./moleculeViewerModel";
import { forEachMoleculeNeighborPair } from "./moleculeSpatialIndex";

const HYDROGEN_BOND_DONORS = new Set(["N", "O", "F"]);
const HYDROGEN_BOND_ACCEPTORS = new Set(["N", "O", "F", "S", "Cl"]);
const HALOGEN_BOND_DONORS = new Set(["Cl", "Br", "I"]);
const HALOGEN_BOND_ACCEPTORS = new Set(["N", "O", "S", "F", "Cl", "Br", "I"]);

export function buildIntermolecularInteractions(
  atoms: GeometryAtom[],
  parserBonds: GeometryBond[],
  covalentBonds: GeometryBond[]
): GeometryInteraction[] {
  if (atoms.length < 2 || atoms.length > 1200) {
    return [];
  }
  const components = molecularComponents(atoms, covalentBonds);
  if (new Set(components.values()).size < 2) {
    return [];
  }
  const covalentKeys = new Set(covalentBonds.map((bond) => atomPairKey(bond.from, bond.to)));
  const hydrogenDonorRows = new Set<number>();
  for (const bond of covalentBonds) {
    if (HYDROGEN_BOND_DONORS.has(normalizeElementSymbol(bond.to.symbol))) {
      hydrogenDonorRows.add(bond.from.row);
    }
    if (HYDROGEN_BOND_DONORS.has(normalizeElementSymbol(bond.from.symbol))) {
      hydrogenDonorRows.add(bond.to.row);
    }
  }
  const candidates: GeometryInteraction[] = [];
  const seen = new Set<string>();
  for (const bond of parserBonds) {
    const key = atomPairKey(bond.from, bond.to);
    if (
      bond.source !== "parser" ||
      bond.bondOrder === null ||
      covalentKeys.has(key) ||
      components.get(bond.from.row) === components.get(bond.to.row)
    ) {
      continue;
    }
    const vdwSum = vdwRadiusAngstrom(bond.from.symbol) + vdwRadiusAngstrom(bond.to.symbol);
    if (bond.bondOrder >= 0.01 || bond.distanceAng <= vdwSum * 1.12) {
      candidates.push(orderedInteraction(
        bond.from,
        bond.to,
        bond.distanceAng,
        "bond-order-contact",
        clampMoleculeConnectivityValue(Math.max(bond.bondOrder, (vdwSum * 1.12 - bond.distanceAng) / Math.max(vdwSum * 0.35, 0.1)), 0.15, 1),
        "bond-order",
        bond.bondOrder
      ));
      seen.add(key);
    }
  }
  const maximumVdwRadius = atoms.reduce((largest, atom) => Math.max(largest, vdwRadiusAngstrom(atom.symbol)), 0);
  // Parser-reported contacts above this distance were already considered in
  // full above. Distance inference includes hydrogen, halogen and vdW ranges.
  forEachMoleculeNeighborPair(atoms, Math.max(2.75, 2 * maximumVdwRadius * 0.96), (from, to) => {
    const key = atomPairKey(from, to);
    if (seen.has(key) || components.get(from.row) === components.get(to.row) || covalentKeys.has(key)) {
      return;
    }
    const interaction = classifyIntermolecularInteraction(from, to, hydrogenDonorRows);
    if (interaction) {
      candidates.push(interaction);
      seen.add(key);
    }
  });
  const atomCounts = new Map<number, number>();
  return candidates
    .sort((a, b) => b.strength - a.strength || a.distanceAng - b.distanceAng)
    .filter((interaction) => {
      const fromCount = atomCounts.get(interaction.from.row) ?? 0;
      const toCount = atomCounts.get(interaction.to.row) ?? 0;
      if (fromCount >= 4 || toCount >= 4) {
        return false;
      }
      atomCounts.set(interaction.from.row, fromCount + 1);
      atomCounts.set(interaction.to.row, toCount + 1);
      return true;
    })
    .slice(0, 160)
    .sort((a, b) => a.from.row - b.from.row || a.to.row - b.to.row);
}

export function buildCovalentComponentBonds(atoms: GeometryAtom[], parserBonds: GeometryBond[]) {
  const parserBondMap = new Map(parserBonds.map((bond) => [atomPairKey(bond.from, bond.to), bond]));
  return inferDisplayGeometryBonds(atoms).filter((bond) => {
    if (!isMetalNonmetalPair(bond.from, bond.to)) {
      return true;
    }
    const parserBondOrder = parserBondMap.get(atomPairKey(bond.from, bond.to))?.bondOrder ?? null;
    return parserBondOrder !== null && parserBondOrder >= 0.25;
  });
}

export function molecularComponents(atoms: GeometryAtom[], bonds: GeometryBond[]) {
  const parent = new Map<number, number>();
  for (const atom of atoms) {
    parent.set(atom.row, atom.row);
  }
  const find = (row: number): number => {
    const current = parent.get(row) ?? row;
    if (current === row) {
      return row;
    }
    const root = find(current);
    parent.set(row, root);
    return root;
  };
  const union = (left: number, right: number) => {
    const leftRoot = find(left);
    const rightRoot = find(right);
    if (leftRoot !== rightRoot) {
      parent.set(rightRoot, leftRoot);
    }
  };
  for (const bond of bonds) {
    union(bond.from.row, bond.to.row);
  }
  const components = new Map<number, number>();
  for (const atom of atoms) {
    components.set(atom.row, find(atom.row));
  }
  return components;
}

export function inferDisplayGeometryBonds(atoms: GeometryAtom[]): GeometryBond[] {
  const bonds: GeometryBond[] = [];
  const maxBondsPerAtom = new Map<number, number>();
  const candidates: Array<{ from: GeometryAtom; to: GeometryAtom; distanceAng: number; cutoff: number; inferredKind: GeometryBond["inferredKind"] }> = [];
  const maximumMetalRadius = atoms.reduce((largest, atom) => isMetalAtom(atom)
    ? Math.max(largest, covalentRadiusAngstrom(atom.symbol)) : largest, 0);
  // Nonmetal pairs are capped at 2.75 A; metal-metal pairs can reach the
  // largest covalent-radius sum plus the existing 0.64 A tolerance.
  forEachMoleculeNeighborPair(atoms, Math.max(2.75, 2 * maximumMetalRadius + 0.64), (from, to) => {
    const distanceAng = distanceBetweenAtoms(from, to);
    const cutoff = inferredBondCutoff(from, to);
    if (distanceAng >= 0.35 && distanceAng <= cutoff) {
      candidates.push({
        from,
        to,
        distanceAng,
        cutoff,
        inferredKind: metalMetalInferredBondCutoff(from, to) !== null ? "metal-metal" : "covalent"
      });
    }
  });
  candidates.sort((a, b) => (a.distanceAng / a.cutoff) - (b.distanceAng / b.cutoff));
  for (const candidate of candidates) {
    const fromMax = maxDisplayValence(candidate.from);
    const toMax = maxDisplayValence(candidate.to);
    const fromCount = maxBondsPerAtom.get(candidate.from.row) ?? 0;
    const toCount = maxBondsPerAtom.get(candidate.to.row) ?? 0;
    if (fromCount >= fromMax || toCount >= toMax) {
      continue;
    }
    maxBondsPerAtom.set(candidate.from.row, fromCount + 1);
    maxBondsPerAtom.set(candidate.to.row, toCount + 1);
    bonds.push({
      from: candidate.from.row < candidate.to.row ? candidate.from : candidate.to,
      to: candidate.from.row < candidate.to.row ? candidate.to : candidate.from,
      distanceAng: candidate.distanceAng,
      bondOrder: null,
      source: "inferred",
      inferredKind: candidate.inferredKind
    });
  }
  return bonds.sort((a, b) => a.from.row - b.from.row || a.to.row - b.to.row);
}

export function atomPairKey(from: GeometryAtom, to: GeometryAtom) {
  return [from.row, to.row].sort((a, b) => a - b).join(":");
}

export function distanceBetweenAtoms(from: GeometryAtom, to: GeometryAtom) {
  const dx = from.xAng - to.xAng;
  const dy = from.yAng - to.yAng;
  const dz = from.zAng - to.zAng;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function classifyIntermolecularInteraction(from: GeometryAtom, to: GeometryAtom, hydrogenDonorRows: Set<number>): GeometryInteraction | null {
  const distanceAng = distanceBetweenAtoms(from, to);
  const hydrogenBond = hydrogenBondInteraction(from, to, hydrogenDonorRows, distanceAng);
  if (hydrogenBond) {
    return hydrogenBond;
  }
  const halogenBond = halogenContactInteraction(from, to, distanceAng);
  if (halogenBond) {
    return halogenBond;
  }
  const vdwSum = vdwRadiusAngstrom(from.symbol) + vdwRadiusAngstrom(to.symbol);
  if (distanceAng >= 1.55 && distanceAng <= vdwSum * 0.92) {
    return orderedInteraction(from, to, distanceAng, "vdw-contact", clampMoleculeConnectivityValue((vdwSum * 0.92 - distanceAng) / Math.max(vdwSum * 0.22, 0.1), 0.15, 1));
  }
  return null;
}

function hydrogenBondInteraction(from: GeometryAtom, to: GeometryAtom, hydrogenDonorRows: Set<number>, distanceAng: number): GeometryInteraction | null {
  const fromHydrogen = isHydrogenAtom(from);
  const toHydrogen = isHydrogenAtom(to);
  if (fromHydrogen === toHydrogen || distanceAng > 2.75 || distanceAng < 1.05) {
    return null;
  }
  const hydrogen = fromHydrogen ? from : to;
  const acceptor = fromHydrogen ? to : from;
  if (!HYDROGEN_BOND_ACCEPTORS.has(normalizeElementSymbol(acceptor.symbol))) {
    return null;
  }
  if (!hydrogenDonorRows.has(hydrogen.row)) {
    return null;
  }
  return orderedInteraction(hydrogen, acceptor, distanceAng, "hydrogen-bond", clampMoleculeConnectivityValue((2.75 - distanceAng) / 1.05, 0.2, 1));
}

function halogenContactInteraction(from: GeometryAtom, to: GeometryAtom, distanceAng: number): GeometryInteraction | null {
  const fromSymbol = normalizeElementSymbol(from.symbol);
  const toSymbol = normalizeElementSymbol(to.symbol);
  const hasHalogenDonor = HALOGEN_BOND_DONORS.has(fromSymbol) || HALOGEN_BOND_DONORS.has(toSymbol);
  const hasAcceptor = HALOGEN_BOND_ACCEPTORS.has(fromSymbol) || HALOGEN_BOND_ACCEPTORS.has(toSymbol);
  if (!hasHalogenDonor || !hasAcceptor) {
    return null;
  }
  const vdwSum = vdwRadiusAngstrom(from.symbol) + vdwRadiusAngstrom(to.symbol);
  if (distanceAng >= 2.3 && distanceAng <= vdwSum * 0.96) {
    return orderedInteraction(from, to, distanceAng, "halogen-contact", clampMoleculeConnectivityValue((vdwSum * 0.96 - distanceAng) / Math.max(vdwSum * 0.18, 0.1), 0.2, 1));
  }
  return null;
}

function orderedInteraction(
  from: GeometryAtom,
  to: GeometryAtom,
  distanceAng: number,
  kind: GeometryInteractionKind,
  strength: number,
  source: GeometryInteraction["source"] = "distance",
  bondOrder: number | null = null
): GeometryInteraction {
  return {
    from: from.row < to.row ? from : to,
    to: from.row < to.row ? to : from,
    distanceAng,
    kind,
    strength,
    source,
    bondOrder
  };
}

function clampMoleculeConnectivityValue(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
