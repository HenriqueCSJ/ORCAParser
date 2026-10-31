import type {
  PropertiesResponse,
  WorkbenchJob
} from "../api";
import type {
  ChargeSpinScheme,
  GeometryAtom,
  GeometryBond,
  GeometryInteraction
} from "../workbenchDomain";
import {
  MOLECULE_BOND_CLASS_LABELS,
  moleculeBondClass,
  vdwRadiusAngstrom
} from "./moleculeViewerModel";
import { ANGSTROM, ANGSTROM_CUBED, ANGSTROM_SQUARED, formatAngstrom } from "./workbenchUnits";

export type MoleculeFactStripItem = {
  key: string;
  label: string;
  value: string;
  title: string;
};

export function inferMolecularCharge(properties: PropertiesResponse | null) {
  const all = properties?.properties ?? {};
  const metadata = getRecord(all.metadata);
  const jobSnapshot = getRecord(all.job_snapshot);
  const finalSnapshot = getRecord(all.final_snapshot);
  const context = getRecord(metadata.context ?? jobSnapshot.context ?? finalSnapshot.context);
  return firstNumber(
    metadata.charge,
    metadata.molecular_charge,
    context.charge,
    jobSnapshot.charge,
    jobSnapshot.molecular_charge,
    finalSnapshot.charge,
    finalSnapshot.molecular_charge
  );
}

export function inferMolecularMultiplicity(properties: PropertiesResponse | null) {
  const all = properties?.properties ?? {};
  const metadata = getRecord(all.metadata);
  const jobSnapshot = getRecord(all.job_snapshot);
  const finalSnapshot = getRecord(all.final_snapshot);
  const context = getRecord(metadata.context ?? jobSnapshot.context ?? finalSnapshot.context);
  return firstNumber(
    metadata.multiplicity,
    metadata.mult,
    context.multiplicity,
    jobSnapshot.multiplicity,
    jobSnapshot.mult,
    finalSnapshot.multiplicity,
    finalSnapshot.mult
  );
}

export function summarizeBondSources(bonds: GeometryBond[]) {
  const calculatedLabels = Array.from(new Set(bonds.map((bond) => bond.orderSourceShortLabel).filter(Boolean)));
  const parserCount = bonds.filter((bond) => bond.source === "parser").length;
  const inferredCount = bonds.length - parserCount;
  if (!bonds.length) {
    return "bond(s)";
  }
  if (calculatedLabels.length === 1) {
    return `${calculatedLabels[0]} bond(s)`;
  }
  if (calculatedLabels.length > 1) {
    return "calculated bond(s)";
  }
  if (parserCount && inferredCount) {
    return "mixed bond(s)";
  }
  return parserCount ? "parser bond(s)" : "display bond(s)";
}

export function bondSourceCardTitle(bonds: GeometryBond[]) {
  const source = bonds.find((bond) => bond.orderSourceShortLabel)?.orderSourceShortLabel;
  if (source) {
    return `${source} bonds`;
  }
  if (!bonds.length || bonds.some((bond) => bond.source === "parser")) {
    return "Parser bonds";
  }
  return "Display bonds";
}

export function bondSourceCardText(bonds: GeometryBond[]) {
  if (!bonds.length) {
    return "No bond-order or display connectivity available";
  }
  const source = bonds.find((bond) => bond.orderSourceLabel);
  if (source?.orderSourceLabel) {
    return `${source.orderSourceLabel}; calculated values attached to the structural scaffold`;
  }
  if (bonds.every((bond) => bond.source === "parser")) {
    return "Bond orders from parser output";
  }
  if (bonds.every((bond) => bond.source === "inferred")) {
    return "Inferred from parsed coordinates for display";
  }
  return "Parser bond orders plus display fallback";
}

export function summarizeComposition(atoms: GeometryAtom[]) {
  const counts = new Map<string, number>();
  for (const atom of atoms) {
    if (atom.symbol && atom.symbol !== "X") {
      counts.set(atom.symbol, (counts.get(atom.symbol) ?? 0) + 1);
    }
  }
  return Array.from(counts.entries())
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([symbol, count]) => `${symbol}${count}`)
    .join(" ");
}

export function buildMoleculeFactStrip({
  job,
  properties,
  atoms,
  visibleAtoms,
  visibleBonds,
  interactions,
  activePropertyScheme,
  mappedPropertyAtoms
}: {
  job: WorkbenchJob | null;
  properties: PropertiesResponse | null;
  atoms: GeometryAtom[];
  visibleAtoms: GeometryAtom[];
  visibleBonds: GeometryBond[];
  interactions: GeometryInteraction[];
  activePropertyScheme: ChargeSpinScheme | null;
  mappedPropertyAtoms: number;
}): MoleculeFactStripItem[] {
  const charge = inferMolecularCharge(properties) ?? firstNumber(job?.summary?.charge);
  const multiplicity = inferMolecularMultiplicity(properties) ?? firstNumber(job?.summary?.multiplicity);
  const electrons = inferMoleculeElectronCount(properties);
  const vdw = estimateMoleculeVdwMetrics(atoms);
  const formula = summarizeComposition(atoms) || "N/A";
  const items: MoleculeFactStripItem[] = [
    {
      key: "formula",
      label: "Formula",
      value: formula,
      title: "Element-count formula from the displayed coordinate table"
    },
    {
      key: "atoms",
      label: "Atoms",
      value: visibleAtoms.length === atoms.length ? String(atoms.length) : `${visibleAtoms.length}/${atoms.length}`,
      title: "Visible atoms over total parsed coordinate rows"
    },
    {
      key: "bonds",
      label: "Bonds",
      value: `${visibleBonds.length}`,
      title: `${visibleBonds.length} displayed covalent pair(s); ${interactions.length} possible noncovalent contact(s)`
    },
    {
      key: "electrons",
      label: "e-",
      value: electrons !== null ? formatMoleculeInteger(electrons) : "N/A",
      title: "Number of electrons parsed from metadata, job snapshot, final snapshot, or SCF block when available"
    },
    {
      key: "charge",
      label: "q",
      value: charge !== null ? formatSignedMoleculeInteger(charge) : "N/A",
      title: "Molecular charge parsed from ORCA metadata/context"
    },
    {
      key: "multiplicity",
      label: "Mult",
      value: multiplicity !== null ? formatMoleculeInteger(multiplicity) : "N/A",
      title: "Spin multiplicity parsed from ORCA metadata/context"
    },
    {
      key: "vdw-volume",
      label: "vdW V",
      value: `${formatCompactMetric(vdw.volume)} ${ANGSTROM_CUBED}`,
      title: "Approximate sum of atomic van der Waals sphere volumes; not a solvent-accessible or union molecular volume"
    },
    {
      key: "vdw-area",
      label: `vdW ${ANGSTROM_SQUARED}`,
      value: `${formatCompactMetric(vdw.area)} ${ANGSTROM_SQUARED}`,
      title: "Approximate sum of atomic van der Waals sphere areas; not a solvent-accessible surface area"
    }
  ];
  if (activePropertyScheme) {
    items.push({
      key: "property",
      label: "Overlay",
      value: `${activePropertyScheme.label} ${activePropertyScheme.kind} ${mappedPropertyAtoms}/${visibleAtoms.length}`,
      title: activePropertyScheme.provenance
    });
  }
  return items;
}

export function coordinateRanges(atoms: GeometryAtom[]) {
  if (!atoms.length) {
    return "N/A";
  }
  const extents = (axis: "xAng" | "yAng" | "zAng") => {
    let min = Infinity;
    let max = -Infinity;
    for (const atom of atoms) {
      min = Math.min(min, atom[axis]);
      max = Math.max(max, atom[axis]);
    }
    return max - min;
  };
  return `${extents("xAng").toFixed(2)} x ${extents("yAng").toFixed(2)} x ${extents("zAng").toFixed(2)} ${ANGSTROM}`;
}

export function bondLabel(bond: GeometryBond) {
  return `${bond.from.row} ${bond.from.symbol} - ${bond.to.row} ${bond.to.symbol}`;
}

export function bondReadout(bond: GeometryBond, showBondOrders: boolean) {
  const distance = formatAngstrom(bond.distanceAng, 3);
  const bondClass = moleculeBondClass(bond);
  const sourceText = bond.orderSourceLabel ? `${bond.orderSourceLabel}` : "parser bond order";
  if (bond.source === "inferred") {
    return `${bondLabel(bond)}: ${distance}, display connectivity inferred from covalent radii`;
  }
  if (!showBondOrders) {
    return `${bondLabel(bond)}: ${distance}, ${sourceText} hidden`;
  }
  return `${bondLabel(bond)}: ${distance}, ${bondValueLabel(bond)}, ${MOLECULE_BOND_CLASS_LABELS[bondClass]} class, ${sourceText}`;
}

export function selectBondOrderLabelBonds(bonds: GeometryBond[]) {
  const parserBonds = bonds.filter((bond) => bond.bondOrder !== null);
  if (parserBonds.length <= 140) {
    return parserBonds;
  }
  return parserBonds
    .slice()
    .sort((a, b) => (b.bondOrder ?? 0) - (a.bondOrder ?? 0))
    .slice(0, 140);
}

export function bondValueLabel(bond: GeometryBond) {
  if (bond.source === "inferred") {
    return "display";
  }
  return bond.bondOrder === null
    ? "BO N/A"
    : bond.bondOrder.toFixed(3);
}

export function interactionReadout(interaction: GeometryInteraction) {
  const bo = interaction.bondOrder !== null ? `, BO ${interaction.bondOrder.toFixed(3)}` : "";
  return `${interactionLabel(interaction)} ${interaction.from.row} ${interaction.from.symbol} ... ${interaction.to.row} ${interaction.to.symbol}: ${formatAngstrom(interaction.distanceAng, 3)}${bo}`;
}

export function shortInteractionLabel(interaction: GeometryInteraction) {
  if (interaction.kind === "bond-order-contact") {
    return interaction.bondOrder !== null ? `BO ${interaction.bondOrder.toFixed(2)}` : "BO";
  }
  if (interaction.kind === "hydrogen-bond") {
    return "H-bond";
  }
  if (interaction.kind === "halogen-contact") {
    return "X-contact";
  }
  return "vdW";
}

export function interactionLabel(interaction: GeometryInteraction) {
  if (interaction.kind === "bond-order-contact") {
    return "Intermolecular bond-order contact";
  }
  if (interaction.kind === "hydrogen-bond") {
    return "Intermolecular H-bond contact";
  }
  if (interaction.kind === "halogen-contact") {
    return "Intermolecular halogen contact";
  }
  return "Intermolecular vdW contact";
}

function inferMoleculeElectronCount(properties: PropertiesResponse | null) {
  const all = properties?.properties ?? {};
  const metadata = getRecord(all.metadata);
  const jobSnapshot = getRecord(all.job_snapshot);
  const finalSnapshot = getRecord(all.final_snapshot);
  const scf = getRecord(all.scf);
  const context = getRecord(metadata.context ?? jobSnapshot.context ?? finalSnapshot.context);
  return firstNumber(
    metadata.n_electrons,
    metadata.electrons,
    metadata.number_of_electrons,
    metadata.electron_count,
    context.n_electrons,
    context.electrons,
    context.number_of_electrons,
    context.electron_count,
    jobSnapshot.n_electrons,
    jobSnapshot.electrons,
    jobSnapshot.number_of_electrons,
    jobSnapshot.electron_count,
    finalSnapshot.n_electrons,
    finalSnapshot.electrons,
    finalSnapshot.number_of_electrons,
    finalSnapshot.electron_count,
    scf.n_electrons,
    scf.electrons,
    scf.number_of_electrons,
    scf.electron_count
  );
}

function estimateMoleculeVdwMetrics(atoms: GeometryAtom[]) {
  let volume = 0;
  let area = 0;
  for (const atom of atoms) {
    if (!atom.symbol || atom.symbol === "X") {
      continue;
    }
    const radius = vdwRadiusAngstrom(atom.symbol);
    volume += (4 / 3) * Math.PI * radius ** 3;
    area += 4 * Math.PI * radius ** 2;
  }
  return { volume, area };
}

function formatMoleculeInteger(value: number) {
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

function formatSignedMoleculeInteger(value: number) {
  const formatted = formatMoleculeInteger(value);
  return value > 0 ? `+${formatted}` : formatted;
}

function formatCompactMetric(value: number) {
  if (!Number.isFinite(value)) {
    return "N/A";
  }
  if (value >= 1000) {
    return value.toFixed(0);
  }
  if (value >= 100) {
    return value.toFixed(1);
  }
  return value.toFixed(2);
}

function getRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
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
