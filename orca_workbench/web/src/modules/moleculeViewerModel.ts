import {
  DEFAULT_MOLECULE_ROTATION
} from "../workbenchDomain";
import atomicPropertiesData from "../data/atomicProperties.json";
import {
  normalizeElementSymbol
} from "./moleculeElementPalettes";
import type {
  GeometryAtom,
  GeometryBond,
  GeometryInteraction,
  MoleculeBondDrawingMode,
  MoleculeFitInset,
  MoleculeRadiusModel,
  MoleculeRepresentationMode,
  MoleculeRotation
} from "../workbenchDomain";

export type MoleculeBondClass = "single" | "double" | "triple" | "weak" | "aromatic" | "metallic" | "inferred" | "intermolecular";

export type MoleculeBondClassVisibility = Record<MoleculeBondClass, boolean>;

export type MoleculeLabelPlacement = {
  x: number;
  y: number;
  anchor: "start" | "middle" | "end";
};

export type MoleculeLabelBox = {
  left: number;
  right: number;
  top: number;
  bottom: number;
};

export type MoleculeLabelSegment = {
  start: { x: number; y: number };
  end: { x: number; y: number };
  clearance: number;
  weight: number;
};

export type MoleculeLabelReservedGeometry = {
  boxes: MoleculeLabelBox[];
  segments: MoleculeLabelSegment[];
};

export type MoleculeLabelPlacementMaps = {
  atomLabels: Map<number, MoleculeLabelPlacement>;
  propertyLabels: Map<number, MoleculeLabelPlacement>;
  bondLabels: Map<string, MoleculeLabelPlacement>;
};

export type MoleculePngBackground = "white" | "transparent";
export type MoleculeCanvasDragMode = "rotate" | "pan";
export type MoleculePropertyPaletteKey = "cyan-rose" | "blue-orange" | "purple-green" | "rgb-classic" | "mono-red";
export type MoleculeLabelColorMode = "auto" | "dark" | "light" | "custom";
export type MoleculePropertyLabelMode = "active" | "selected" | "selected-atom" | "none";

export type MoleculeModeDisplacement = {
  atomRow: number;
  dx: number;
  dy: number;
  dz: number;
  magnitude: number | null;
};

export type MoleculePropertyPalette = {
  key: MoleculePropertyPaletteKey;
  label: string;
  shortLabel: string;
  negative: string;
  zero: string;
  positive: string;
  provenance: string;
};

export type MoleculeRotationPreset = {
  key: string;
  label: string;
  title: string;
  rotation: MoleculeRotation;
};

export type MoleculeDepthCueMode = "soft" | "balanced" | "strong";
export type MoleculeBackgroundMode = "light" | "dark" | "transparent";

type AtomicRadiiPm = {
  atomicSlaterPm: number | null;
  atomicRahmPm: number | null;
  covalentCorderoPm: number | null;
  covalentPyykkoSinglePm: number | null;
  covalentPyykkoDoublePm: number | null;
  covalentPyykkoTriplePm: number | null;
  covalentBraggPm: number | null;
  vanDerWaalsCrcPm: number | null;
  vanDerWaalsAlvarezPm: number | null;
  vanDerWaalsBondiPm: number | null;
  vanDerWaalsBatsanovPm: number | null;
  vanDerWaalsDreidingPm: number | null;
  vanDerWaalsUffPm: number | null;
  vanDerWaalsMm3Pm: number | null;
  vanDerWaalsRtPm: number | null;
  vanDerWaalsTruhlarPm: number | null;
  metallicSingleBondPm: number | null;
  metallicC12Pm: number | null;
};

type AtomicPropertyElement = {
  atomicNumber: number;
  symbol: string;
  name: string;
  period: number | null;
  group: number | null;
  block: string | null;
  atomicWeight: number | null;
  radiiPm: AtomicRadiiPm;
};

type AtomicRadiusField = keyof AtomicRadiiPm;

const ATOMIC_PROPERTY_ELEMENTS = (atomicPropertiesData.elements as AtomicPropertyElement[]);
const ATOMIC_PROPERTIES_BY_SYMBOL = new Map(ATOMIC_PROPERTY_ELEMENTS.map((element) => [element.symbol, element]));
const COVALENT_RADIUS_PRIORITY: AtomicRadiusField[] = ["covalentCorderoPm", "covalentPyykkoSinglePm", "covalentBraggPm"];
const VDW_RADIUS_PRIORITY: AtomicRadiusField[] = [
  "vanDerWaalsAlvarezPm",
  "vanDerWaalsCrcPm",
  "vanDerWaalsBondiPm",
  "vanDerWaalsBatsanovPm",
  "vanDerWaalsUffPm",
  "vanDerWaalsMm3Pm",
  "vanDerWaalsDreidingPm",
  "vanDerWaalsRtPm",
  "vanDerWaalsTruhlarPm"
];
const VDW_DISPLAY_FALLBACK_PRIORITY: AtomicRadiusField[] = [
  "atomicRahmPm",
  "atomicSlaterPm",
  "covalentPyykkoSinglePm"
];

export const MOLECULE_BOND_CLASS_LABELS: Record<MoleculeBondClass, string> = {
  single: "single",
  double: "double",
  triple: "triple",
  weak: "weak/partial BO",
  aromatic: "aromatic",
  metallic: "metal-metal",
  inferred: "inferred",
  intermolecular: "intermolecular"
};

export const MOLECULE_BOND_CLASS_SHORT_LABELS: Record<MoleculeBondClass, string> = {
  single: "single",
  double: "double",
  triple: "triple",
  weak: "weak",
  aromatic: "aromatic",
  metallic: "metal",
  inferred: "inferred",
  intermolecular: "intermol"
};

export const MOLECULE_BOND_CLASS_DESCRIPTIONS: Record<MoleculeBondClass, string> = {
  single: "Calculated BO in the single-bond range.",
  double: "Calculated BO in the double-bond range.",
  triple: "Calculated BO in the triple-bond range.",
  weak: "Calculated fractional BO below the single-bond display range; displayed as weak/partial connectivity.",
  aromatic: "Intermediate BO rendered as aromatic/resonance-like.",
  metallic: "Coordinate-derived close metal-metal scaffold; display connectivity only unless parser bond orders are available.",
  inferred: "Coordinate-derived display scaffold with no calculated BO value.",
  intermolecular: "Distance or BO-screened interfragment contact layer."
};

export const DEFAULT_MOLECULE_BOND_CLASS_VISIBILITY: MoleculeBondClassVisibility = {
  single: true,
  double: true,
  triple: true,
  weak: true,
  aromatic: true,
  metallic: true,
  inferred: true,
  intermolecular: true
};

export const MOLECULE_PRIMARY_SCENE_FIT_INSET: MoleculeFitInset = {
  left: 32,
  right: 32,
  top: 34,
  bottom: 34
};

export const MOLECULE_BOND_DRAWING_LABELS: Record<MoleculeBondDrawingMode, string> = {
  clean: "single-line sticks",
  multiplicity: "bond geometry"
};

export const MOLECULE_RADIUS_MODEL_LABELS: Record<MoleculeRadiusModel, string> = {
  auto: "auto",
  covalent: "covalent",
  vdw: "vdW"
};

export const MOLECULE_RADIUS_MODEL_DESCRIPTIONS: Record<MoleculeRadiusModel, string> = {
  auto: "Use data-backed covalent radii for stick views and data-backed van der Waals radii for spacefill.",
  covalent: "Use Cordero covalent radii when available, falling back to Pyykko/Bragg values; best for connectivity, bond order, and measurements.",
  vdw: "Use Alvarez/CRC/Bondi/Batsanov van der Waals radii when available; best for steric envelope and packing inspection."
};

export const MOLECULE_DEPTH_CUE_OPTIONS: Record<MoleculeDepthCueMode, { label: string; strength: number }> = {
  soft: { label: "soft", strength: 0.78 },
  balanced: { label: "balanced", strength: 1.12 },
  strong: { label: "strong", strength: 1.58 }
};

export const MOLECULE_BOND_DRAWING_DESCRIPTIONS: Record<MoleculeBondDrawingMode, string> = {
  clean: "One neutral stroke per displayed pair; useful for dense inspection when bond multiplicity would obscure the scaffold.",
  multiplicity: "Neutral chemical bond geometry: single one stroke, double two, triple three, aromatic one solid plus one dashed."
};

export const MOLECULE_BACKGROUND_ORDER: MoleculeBackgroundMode[] = ["light", "dark", "transparent"];

export const MOLECULE_BACKGROUND_LABELS: Record<MoleculeBackgroundMode, string> = {
  light: "light",
  dark: "dark",
  transparent: "transparent"
};

export const MOLECULE_PROPERTY_PALETTES: Record<MoleculePropertyPaletteKey, MoleculePropertyPalette> = {
  "cyan-rose": {
    key: "cyan-rose",
    label: "Cyan / white / rose",
    shortLabel: "cyan-rose",
    negative: "#0e7490",
    zero: "#f8fafc",
    positive: "#be123c",
    provenance: "Signed diverging scale; negative/electron-rich values in cyan, near-zero in white, positive/electron-poor values in rose."
  },
  "blue-orange": {
    key: "blue-orange",
    label: "Blue / white / orange",
    shortLabel: "blue-orange",
    negative: "#2563eb",
    zero: "#f8fafc",
    positive: "#ea580c",
    provenance: "Colorblind-friendlier signed diverging scale; useful for printed population maps."
  },
  "purple-green": {
    key: "purple-green",
    label: "Purple / white / green",
    shortLabel: "purple-green",
    negative: "#7c3aed",
    zero: "#f8fafc",
    positive: "#15803d",
    provenance: "Alternative signed diverging scale for charge/spin maps when blue-red semantics conflict with a figure palette."
  },
  "rgb-classic": {
    key: "rgb-classic",
    label: "Blue / green / red",
    shortLabel: "classic RGB",
    negative: "#2563eb",
    zero: "#16a34a",
    positive: "#dc2626",
    provenance: "Classic RGB signed scale; negative/low values in blue, near-zero midpoint in green, positive/high values in red. Useful for screen inspection; less print- and colorblind-safe than blue-orange."
  },
  "mono-red": {
    key: "mono-red",
    label: "Absolute value red heat",
    shortLabel: "absolute red heat",
    negative: "#dc2626",
    zero: "#f8fafc",
    positive: "#dc2626",
    provenance: "Absolute-value heat map: both negative and positive extremes are red, near-zero values are white, and the sign remains available in labels/readouts."
  }
};

export const MOLECULE_PROPERTY_PALETTE_ORDER: MoleculePropertyPaletteKey[] = ["cyan-rose", "blue-orange", "purple-green", "rgb-classic", "mono-red"];

export const MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE = 0.55;

export const MOLECULE_ROTATION_PRESETS: MoleculeRotationPreset[] = [
  {
    key: "iso",
    label: "Iso",
    title: "Isometric molecular-frame orientation",
    rotation: DEFAULT_MOLECULE_ROTATION
  },
  {
    key: "z",
    label: "+Z",
    title: "Look down the molecular +Z axis",
    rotation: { x: 0, y: 0, z: 0 }
  },
  {
    key: "y",
    label: "+Y",
    title: "Look down the molecular +Y axis",
    rotation: { x: -Math.PI / 2, y: 0, z: 0 }
  },
  {
    key: "x",
    label: "+X",
    title: "Look down the molecular +X axis",
    rotation: { x: 0, y: -Math.PI / 2, z: Math.PI / 2 }
  }
];

export function moleculeBondWidth(bondOrder: number | null, representation: MoleculeRepresentationMode = "ball-stick") {
  if (representation === "schematic") {
    return Math.max(4.8, Math.min(7.2, 5.0 + (bondOrder ?? 0.7) * 0.7));
  }
  if (representation === "licorice") {
    return Math.max(3.4, Math.min(7, 3.2 + (bondOrder ?? 0.7) * 1.4));
  }
  if (representation === "spacefill") {
    return Math.max(1.1, Math.min(3.2, 1.2 + (bondOrder ?? 0.7) * 0.7));
  }
  return Math.max(2.2, Math.min(8, 2.4 + (bondOrder ?? 0.7) * 2.2));
}

export function moleculeBondClassKeys(): MoleculeBondClass[] {
  return ["single", "double", "triple", "weak", "aromatic", "metallic", "inferred", "intermolecular"];
}

export function moleculeBondClassCountRecord(bonds: GeometryBond[], interactions: GeometryInteraction[] = []): Record<MoleculeBondClass, number> {
  const counts = Object.fromEntries(moleculeBondClassKeys().map((key) => [key, 0])) as Record<MoleculeBondClass, number>;
  for (const bond of bonds) {
    counts[moleculeBondClass(bond)] += 1;
  }
  counts.intermolecular += interactions.length;
  return counts;
}

export function summarizeMoleculeBondClasses(bonds: GeometryBond[], interactions: GeometryInteraction[] = []): Record<MoleculeBondClass, number> {
  return moleculeBondClassCountRecord(bonds, interactions);
}

export function visibleMoleculeBondClassLabels(visibleBondClasses: Record<string, boolean>) {
  return moleculeBondClassKeys()
    .filter((key) => visibleBondClasses[key] !== false)
    .map((key) => MOLECULE_BOND_CLASS_LABELS[key]);
}

export function hiddenMoleculeBondClassLabels(visibleBondClasses: Record<string, boolean>) {
  return moleculeBondClassKeys()
    .filter((key) => visibleBondClasses[key] === false)
    .map((key) => MOLECULE_BOND_CLASS_LABELS[key]);
}

export function moleculeBondClassVisibilityRecord(visibleBondClasses: Record<string, boolean>): Record<MoleculeBondClass, boolean> {
  return Object.fromEntries(
    moleculeBondClassKeys().map((key) => [key, visibleBondClasses[key] !== false])
  ) as Record<MoleculeBondClass, boolean>;
}

export function moleculeBondClass(bond: GeometryBond): MoleculeBondClass {
  if (bond.isIntermolecular) {
    return "intermolecular";
  }
  if (bond.source === "inferred" || bond.bondOrder === null) {
    if (bond.inferredKind === "metal-metal") {
      return "metallic";
    }
    return "inferred";
  }
  const order = Math.abs(bond.bondOrder);
  if (order >= 2.45) {
    return "triple";
  }
  if (order >= 1.65) {
    return "double";
  }
  if (order >= 1.25) {
    return "aromatic";
  }
  if (order >= 0.75) {
    return "single";
  }
  return "weak";
}

export function moleculeBondMultiplicity(bond: GeometryBond, showBondOrders: boolean) {
  if (!showBondOrders) {
    return 1;
  }
  const bondClass = moleculeBondClass(bond);
  if (bondClass === "triple") {
    return 3;
  }
  if (bondClass === "double") {
    return 2;
  }
  return 1;
}

export function moleculeBondSegmentOffsets(
  bond: GeometryBond,
  showBondOrders: boolean,
  bondDrawingMode: MoleculeBondDrawingMode,
  representation: MoleculeRepresentationMode
) {
  if (!showBondOrders || bondDrawingMode === "clean") {
    return [0];
  }
  const multiplicity = moleculeBondMultiplicity(bond, showBondOrders);
  const spread = representation === "licorice" ? 4.2 : representation === "spacefill" ? 2.6 : representation === "schematic" ? 5.2 : 5.5;
  if (multiplicity === 3) {
    return [-spread, 0, spread];
  }
  if (multiplicity === 2) {
    return [-spread * 0.56, spread * 0.56];
  }
  const bondClass = moleculeBondClass(bond);
  if (bondClass === "aromatic") {
    return [0, spread * 0.82];
  }
  return [0];
}

export function elementRadius(symbol: string) {
  return clampMoleculeModelValue(covalentRadiusAngstrom(symbol) * 17, 7.2, 21);
}

export function effectiveMoleculeRadiusModel(
  representation: MoleculeRepresentationMode,
  radiusModel: MoleculeRadiusModel
): Exclude<MoleculeRadiusModel, "auto"> {
  if (radiusModel !== "auto") {
    return radiusModel;
  }
  return representation === "spacefill" ? "vdw" : "covalent";
}

export function moleculeRadiusModelDescription(
  representation: MoleculeRepresentationMode,
  radiusModel: MoleculeRadiusModel
) {
  const effective = effectiveMoleculeRadiusModel(representation, radiusModel);
  return `${MOLECULE_RADIUS_MODEL_LABELS[radiusModel]} (${MOLECULE_RADIUS_MODEL_LABELS[effective]} radii active)`;
}

export function moleculeAtomBaseRadiusAngstrom(symbol: string, radiusModel: Exclude<MoleculeRadiusModel, "auto">) {
  return radiusModel === "vdw" ? vdwRadiusAngstrom(symbol) : covalentRadiusAngstrom(symbol);
}

export function moleculeAtomDisplayRadiusPx(
  symbol: string,
  representation: MoleculeRepresentationMode,
  radiusModel: MoleculeRadiusModel = "auto"
) {
  return moleculeAtomRadius(symbol, representation, radiusModel);
}

export function moleculeAtomRadius(
  symbol: string,
  representation: MoleculeRepresentationMode,
  radiusModel: MoleculeRadiusModel = "auto"
) {
  const effectiveRadius = effectiveMoleculeRadiusModel(representation, radiusModel);
  const base = moleculeAtomBaseRadiusAngstrom(symbol, effectiveRadius);
  if (representation === "schematic") {
    return clampMoleculeModelValue(
      base * (effectiveRadius === "vdw" ? 9.8 : 18.0),
      effectiveRadius === "vdw" ? 8.8 : 8.0,
      effectiveRadius === "vdw" ? 25.0 : 24.0
    );
  }
  if (representation === "licorice") {
    return clampMoleculeModelValue(
      base * (effectiveRadius === "vdw" ? 4.6 : 5.6),
      effectiveRadius === "vdw" ? 5.6 : 4.8,
      effectiveRadius === "vdw" ? 11.5 : 8.6
    );
  }
  if (representation === "spacefill") {
    return clampMoleculeModelValue(
      base * (effectiveRadius === "vdw" ? 11.2 : 15.2),
      effectiveRadius === "vdw" ? 10.5 : 6.5,
      effectiveRadius === "vdw" ? 30.0 : 22.0
    );
  }
  return clampMoleculeModelValue(
    base * (effectiveRadius === "vdw" ? 10.8 : 15.2),
    effectiveRadius === "vdw" ? 9.5 : 6.5,
    effectiveRadius === "vdw" ? 28.0 : 19.0
  );
}

export function covalentRadiusAngstrom(symbol: string) {
  return radiusAngstromFromPriority(symbol, COVALENT_RADIUS_PRIORITY) ?? fallbackCovalentRadiusAngstrom(symbol);
}

export function atomicElementProperties(symbol: string) {
  return ATOMIC_PROPERTIES_BY_SYMBOL.get(normalizeElementSymbol(symbol)) ?? null;
}

export function atomicRadiusDataCoverage() {
  return {
    elementCount: ATOMIC_PROPERTY_ELEMENTS.length,
    covalentElements: ATOMIC_PROPERTY_ELEMENTS.filter((element) => firstRadiusPm(element, COVALENT_RADIUS_PRIORITY) !== null).length,
    vdwElements: ATOMIC_PROPERTY_ELEMENTS.filter((element) => firstRadiusPm(element, VDW_RADIUS_PRIORITY) !== null).length
  };
}

export function atomicRadiusSourceLabel(symbol: string, radiusModel: Exclude<MoleculeRadiusModel, "auto">) {
  const element = atomicElementProperties(symbol);
  const priority = radiusModel === "vdw"
    ? [...VDW_RADIUS_PRIORITY, ...VDW_DISPLAY_FALLBACK_PRIORITY]
    : COVALENT_RADIUS_PRIORITY;
  const field = element ? firstRadiusField(element, priority) : null;
  if (!field) {
    return radiusModel === "vdw" ? "fallback vdW radius" : "fallback covalent radius";
  }
  return atomicRadiusFieldLabel(field);
}

export function maxDisplayValence(atom: GeometryAtom) {
  const normalized = normalizeElementSymbol(atom.symbol);
  const limits: Record<string, number> = {
    H: 1,
    F: 1,
    Cl: 1,
    Br: 1,
    I: 1,
    O: 3,
    S: 6,
    N: 4,
    P: 6,
    B: 4,
    C: 4
  };
  return limits[normalized] ?? 8;
}

export function inferredBondCutoff(from: GeometryAtom, to: GeometryAtom) {
  const metalMetalCutoff = metalMetalInferredBondCutoff(from, to);
  if (metalMetalCutoff !== null) {
    return metalMetalCutoff;
  }
  const radiusSum = covalentRadiusAngstrom(from.symbol) + covalentRadiusAngstrom(to.symbol);
  const tolerance = isHydrogenAtom(from) || isHydrogenAtom(to) ? 0.28 : 0.42;
  return Math.min(2.75, radiusSum + tolerance);
}

export function metalMetalInferredBondCutoff(from: GeometryAtom, to: GeometryAtom) {
  if (!isMetalAtom(from) || !isMetalAtom(to)) {
    return null;
  }
  const covalentSum = covalentRadiusAngstrom(from.symbol) + covalentRadiusAngstrom(to.symbol);
  const vdwSum = vdwRadiusAngstrom(from.symbol) + vdwRadiusAngstrom(to.symbol);
  const radiusScaledTolerance = Math.min(0.64, Math.max(0.48, covalentSum * 0.24));
  return Math.min(covalentSum + radiusScaledTolerance, vdwSum * 1.06);
}

export function vdwRadiusAngstrom(symbol: string) {
  return radiusAngstromFromPriority(symbol, VDW_RADIUS_PRIORITY) ??
    radiusAngstromFromPriority(symbol, VDW_DISPLAY_FALLBACK_PRIORITY) ??
    fallbackVdwRadiusAngstrom(symbol);
}

function radiusAngstromFromPriority(symbol: string, fields: AtomicRadiusField[]) {
  const element = atomicElementProperties(symbol);
  const radiusPm = element ? firstRadiusPm(element, fields) : null;
  return radiusPm === null ? null : radiusPm / 100;
}

function firstRadiusPm(element: AtomicPropertyElement, fields: AtomicRadiusField[]) {
  const field = firstRadiusField(element, fields);
  return field ? element.radiiPm[field] : null;
}

function firstRadiusField(element: AtomicPropertyElement, fields: AtomicRadiusField[]) {
  return fields.find((field) => {
    const value = element.radiiPm[field];
    return typeof value === "number" && Number.isFinite(value) && value > 0;
  }) ?? null;
}

function atomicRadiusFieldLabel(field: AtomicRadiusField) {
  const labels: Record<AtomicRadiusField, string> = {
    atomicSlaterPm: "Slater atomic radius",
    atomicRahmPm: "Rahm atomic radius",
    covalentCorderoPm: "Cordero covalent radius",
    covalentPyykkoSinglePm: "Pyykko single-bond covalent radius",
    covalentPyykkoDoublePm: "Pyykko double-bond covalent radius",
    covalentPyykkoTriplePm: "Pyykko triple-bond covalent radius",
    covalentBraggPm: "Bragg covalent radius",
    vanDerWaalsCrcPm: "CRC van der Waals radius",
    vanDerWaalsAlvarezPm: "Alvarez/Vogt van der Waals radius",
    vanDerWaalsBondiPm: "Bondi van der Waals radius",
    vanDerWaalsBatsanovPm: "Batsanov van der Waals radius",
    vanDerWaalsDreidingPm: "DREIDING van der Waals radius",
    vanDerWaalsUffPm: "UFF van der Waals parameter",
    vanDerWaalsMm3Pm: "MM3 van der Waals parameter",
    vanDerWaalsRtPm: "Rowland/Taylor van der Waals radius",
    vanDerWaalsTruhlarPm: "Truhlar van der Waals radius",
    metallicSingleBondPm: "single-bond metallic radius",
    metallicC12Pm: "12-coordinate metallic radius"
  };
  return labels[field];
}

function fallbackCovalentRadiusAngstrom(symbol: string) {
  const normalized = normalizeElementSymbol(symbol);
  return METAL_ELEMENTS.has(normalized) ? 1.45 : 0.9;
}

function fallbackVdwRadiusAngstrom(symbol: string) {
  const normalized = normalizeElementSymbol(symbol);
  return METAL_ELEMENTS.has(normalized) ? 2.15 : 1.8;
}

export function isHydrogenAtom(atom: Pick<GeometryAtom, "symbol">) {
  return normalizeElementSymbol(atom.symbol) === "H";
}

export function isCarbonAtom(atom: Pick<GeometryAtom, "symbol">) {
  return normalizeElementSymbol(atom.symbol) === "C";
}

const METAL_ELEMENTS = new Set([
  "Li", "Na", "K", "Rb", "Cs", "Fr",
  "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
  "Sc", "Y", "La", "Ac",
  "Ti", "Zr", "Hf", "Rf",
  "V", "Nb", "Ta", "Db",
  "Cr", "Mo", "W", "Sg",
  "Mn", "Tc", "Re", "Bh",
  "Fe", "Ru", "Os", "Hs",
  "Co", "Rh", "Ir", "Mt",
  "Ni", "Pd", "Pt", "Ds",
  "Cu", "Ag", "Au", "Rg",
  "Zn", "Cd", "Hg", "Cn",
  "Al", "Ga", "In", "Tl", "Nh",
  "Sn", "Pb", "Fl",
  "Bi", "Mc", "Lv",
  "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
  "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"
]);

export function isMetalAtom(atom: Pick<GeometryAtom, "symbol">) {
  return METAL_ELEMENTS.has(normalizeElementSymbol(atom.symbol));
}

export function isMetalNonmetalPair(from: GeometryAtom, to: GeometryAtom) {
  return isMetalAtom(from) !== isMetalAtom(to);
}

function clampMoleculeModelValue(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
