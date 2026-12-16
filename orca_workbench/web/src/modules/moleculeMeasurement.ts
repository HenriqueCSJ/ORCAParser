import type {
  GeometryAtom,
  MoleculeMeasurement,
  MoleculeMeasurementMode,
  MoleculeMeasurementRecord
} from "../workbenchDomain";
import {
  distanceBetweenAtoms
} from "./moleculeConnectivity";
import { formatAngstrom, formatDegrees } from "./workbenchUnits";

type Vector3 = {
  x: number;
  y: number;
  z: number;
};

export function formatAngleDegrees(radians: number) {
  return formatDegrees(radians * 180 / Math.PI, 1);
}

export function moleculeMeasurementAtomCount(mode: MoleculeMeasurementMode) {
  if (mode === "distance") {
    return 2;
  }
  if (mode === "angle") {
    return 3;
  }
  return 4;
}

export function measurementModeLabel(mode: MoleculeMeasurementMode) {
  if (mode === "distance") {
    return "Distance";
  }
  if (mode === "angle") {
    return "Angle";
  }
  return "Dihedral";
}

export function buildMoleculeMeasurement(mode: MoleculeMeasurementMode, atoms: GeometryAtom[]): MoleculeMeasurement | null {
  if (atoms.length !== moleculeMeasurementAtomCount(mode)) {
    return null;
  }
  if (mode === "distance") {
    const value = distanceBetweenAtoms(atoms[0], atoms[1]);
    return {
      kind: mode,
      label: "Distance",
      atoms,
      value,
      valueLabel: formatAngstrom(value, 3)
    };
  }
  if (mode === "angle") {
    const value = angleBetweenAtoms(atoms[0], atoms[1], atoms[2]);
    return {
      kind: mode,
      label: "Angle",
      atoms,
      value,
      valueLabel: formatDegrees(value, 2)
    };
  }
  const value = dihedralBetweenAtoms(atoms[0], atoms[1], atoms[2], atoms[3]);
  return {
    kind: mode,
    label: "Dihedral",
    atoms,
    value,
    valueLabel: formatDegrees(value, 2)
  };
}

export function moleculeMeasurementAtomOrder(measurement: Pick<MoleculeMeasurement, "atoms">) {
  return measurement.atoms.map((atom) => `${atom.symbol}${atom.row}`).join("-");
}

export function exportMoleculeMeasurements(records: MoleculeMeasurementRecord[]) {
  return records.map(record => ({
    id: record.id,
    sequence: record.sequence,
    mode: record.kind,
    value: record.value,
    unit: (record.kind === "distance" ? "angstrom" : "degree") as "angstrom" | "degree",
    value_label: record.valueLabel,
    atom_rows: record.atoms.map(atom => atom.row),
    atom_order: record.atoms.map(atom => `${atom.symbol}${atom.row}`),
    coordinates_A: record.atoms.map(atom => [atom.xAng, atom.yAng, atom.zAng] as [number, number, number])
  }));
}

export function moleculeMeasurementKey(measurement: Pick<MoleculeMeasurement, "kind" | "atoms">) {
  const rows = measurement.atoms.map((atom) => atom.row);
  if (measurement.kind === "distance") {
    return `distance:${rows.slice().sort((left, right) => left - right).join("-")}`;
  }
  if (measurement.kind === "angle") {
    const forward = rows.join("-");
    const reverse = rows.slice().reverse().join("-");
    return `angle:${forward < reverse ? forward : reverse}`;
  }
  const forward = rows.join("-");
  const reverse = rows.slice().reverse().join("-");
  return `dihedral:${forward < reverse ? forward : reverse}`;
}

export function moleculeMeasurementAnnotationLabel(measurement: MoleculeMeasurement) {
  const order = moleculeMeasurementAtomOrder(measurement);
  if (measurement.kind === "distance") {
    return `d(${order}) ${measurement.valueLabel}`;
  }
  if (measurement.kind === "angle") {
    return `∠(${order}) ${measurement.valueLabel}`;
  }
  return `τ(${order}) ${measurement.valueLabel}`;
}

export function moleculeMeasurementColor(sequence: number, backgroundMode: string) {
  const light = ["#111827", "#1d4ed8", "#7c3aed", "#0f766e", "#b45309", "#be123c"];
  const dark = ["#f8fafc", "#93c5fd", "#c4b5fd", "#5eead4", "#fde68a", "#fda4af"];
  const palette = backgroundMode === "dark" ? dark : light;
  return palette[(Math.max(1, sequence) - 1) % palette.length];
}

export function buildMoleculeMeasurementRecord(
  mode: MoleculeMeasurementMode,
  atoms: GeometryAtom[],
  sequence: number
): MoleculeMeasurementRecord | null {
  const measurement = buildMoleculeMeasurement(mode, atoms);
  if (!measurement) {
    return null;
  }
  return {
    ...measurement,
    id: `molecule-measurement-${sequence}`,
    sequence
  };
}

function angleBetweenAtoms(first: GeometryAtom, center: GeometryAtom, third: GeometryAtom) {
  const left = atomVector(center, first);
  const right = atomVector(center, third);
  const denominator = vectorMagnitude(left) * vectorMagnitude(right);
  if (!denominator) {
    return 0;
  }
  const cosine = clamp(dotProduct(left, right) / denominator, -1, 1);
  return Math.acos(cosine) * 180 / Math.PI;
}

function dihedralBetweenAtoms(first: GeometryAtom, second: GeometryAtom, third: GeometryAtom, fourth: GeometryAtom) {
  const b1 = atomVector(first, second);
  const b2 = atomVector(second, third);
  const b3 = atomVector(third, fourth);
  const normal1 = crossProduct(b1, b2);
  const normal2 = crossProduct(b2, b3);
  const b2Unit = normalizeVector(b2);
  const helper = crossProduct(normal1, b2Unit);
  const x = dotProduct(normal1, normal2);
  const y = dotProduct(helper, normal2);
  return Math.atan2(y, x) * 180 / Math.PI;
}

function atomVector(from: GeometryAtom, to: GeometryAtom): Vector3 {
  return {
    x: to.xAng - from.xAng,
    y: to.yAng - from.yAng,
    z: to.zAng - from.zAng
  };
}

function dotProduct(left: Vector3, right: Vector3) {
  return left.x * right.x + left.y * right.y + left.z * right.z;
}

function crossProduct(left: Vector3, right: Vector3): Vector3 {
  return {
    x: left.y * right.z - left.z * right.y,
    y: left.z * right.x - left.x * right.z,
    z: left.x * right.y - left.y * right.x
  };
}

function vectorMagnitude(vector: Vector3) {
  return Math.sqrt(dotProduct(vector, vector));
}

function normalizeVector(vector: Vector3): Vector3 {
  const magnitude = vectorMagnitude(vector) || 1;
  return {
    x: vector.x / magnitude,
    y: vector.y / magnitude,
    z: vector.z / magnitude
  };
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
