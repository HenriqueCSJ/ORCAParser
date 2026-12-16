import type {
  MoleculeMeasurementMode,
  MoleculeProjectedAtom
} from "../workbenchDomain";
import { clamp } from "./workbenchShared";

export type MoleculeMeasurementLabelPlacement = {
  x: number;
  y: number;
  anchor: "start" | "middle" | "end";
};

export function moleculeMeasurementLabelPlacement(
  kind: MoleculeMeasurementMode,
  projectedAtoms: MoleculeProjectedAtom[],
  index: number,
  label: string,
  collisionAtoms: MoleculeProjectedAtom[]
): MoleculeMeasurementLabelPlacement {
  const stagger = (index % 6) * 8;
  if (kind === "distance" && projectedAtoms.length >= 2) {
    const [first, second] = projectedAtoms;
    const dx = second.x - first.x;
    const dy = second.y - first.y;
    const length = Math.hypot(dx, dy) || 1;
    const direction = index % 2 === 0 ? 1 : -1;
    const offset = 20 + stagger;
    return {
      x: (first.x + second.x) / 2 + (-dy / length) * offset * direction,
      y: (first.y + second.y) / 2 + (dx / length) * offset * direction,
      anchor: "middle"
    };
  }
  if (kind === "angle" && projectedAtoms.length >= 3) {
    return moleculeAngleMeasurementLabelPlacement(projectedAtoms, index, label, collisionAtoms);
  }
  return {
    x: projectedAtoms.reduce((sum, point) => sum + point.x, 0) / projectedAtoms.length,
    y: projectedAtoms.reduce((sum, point) => sum + point.y, 0) / projectedAtoms.length - 28 - stagger,
    anchor: "middle"
  };
}

function moleculeAngleMeasurementLabelPlacement(
  projectedAtoms: MoleculeProjectedAtom[],
  index: number,
  label: string,
  collisionAtoms: MoleculeProjectedAtom[]
) {
  const [first, center, third] = projectedAtoms;
  const firstVector = normalize2d(first.x - center.x, first.y - center.y);
  const thirdVector = normalize2d(third.x - center.x, third.y - center.y);
  const bisector = normalize2d(firstVector.x + thirdVector.x, firstVector.y + thirdVector.y);
  const fallback = normalize2d(-(third.y - first.y), third.x - first.x);
  const centroid = {
    x: (first.x + center.x + third.x) / 3,
    y: (first.y + center.y + third.y) / 3
  };
  const awayFromMeasuredTriangle = normalize2d(center.x - centroid.x, center.y - centroid.y);
  const directions = uniqueMeasurementLabelDirections([
    bisector.length ? { x: -bisector.x, y: -bisector.y, length: bisector.length } : null,
    awayFromMeasuredTriangle.length ? awayFromMeasuredTriangle : null,
    fallback.length ? fallback : null,
    fallback.length ? { x: -fallback.x, y: -fallback.y, length: fallback.length } : null,
    bisector.length ? bisector : null
  ]);
  const baseOffset = Math.max(52, center.radius + 38) + (index % 6) * 8;
  const candidates = directions.flatMap((direction) => [0, 22, 44].map((extraOffset) => {
    const offset = baseOffset + extraOffset;
    return {
      x: center.x + direction.x * offset,
      y: center.y + direction.y * offset,
      anchor: moleculeMeasurementLabelAnchor(direction)
    };
  }));
  return candidates.reduce<MoleculeMeasurementLabelPlacement>((best, candidate) => {
    return moleculeMeasurementPlacementScore(candidate, label, collisionAtoms, center) >
      moleculeMeasurementPlacementScore(best, label, collisionAtoms, center)
      ? candidate
      : best;
  }, candidates[0] ?? {
    x: center.x,
    y: center.y - baseOffset,
    anchor: "middle"
  });
}

function uniqueMeasurementLabelDirections(
  directions: Array<{ x: number; y: number; length: number } | null>
) {
  const unique: Array<{ x: number; y: number; length: number }> = [];
  for (const direction of directions) {
    if (!direction?.length) {
      continue;
    }
    if (unique.some((item) => Math.hypot(item.x - direction.x, item.y - direction.y) < 0.18)) {
      continue;
    }
    unique.push(direction);
  }
  return unique.length ? unique : [{ x: 0, y: -1, length: 1 }];
}

function moleculeMeasurementLabelAnchor(direction: { x: number }) {
  return direction.x < -0.22 ? "end" as const : direction.x > 0.22 ? "start" as const : "middle" as const;
}

function moleculeMeasurementPlacementScore(
  placement: MoleculeMeasurementLabelPlacement,
  label: string,
  collisionAtoms: MoleculeProjectedAtom[],
  center: MoleculeProjectedAtom
) {
  const box = moleculeMeasurementLabelBox(placement, label);
  const clearance = collisionAtoms.length
    ? Math.min(...collisionAtoms.map((atom) => moleculeMeasurementLabelAtomClearance(box, atom)))
    : 0;
  const centerDistance = Math.hypot(placement.x - center.x, placement.y - center.y);
  return clearance * 6 + centerDistance * 0.08;
}

function moleculeMeasurementLabelBox(placement: MoleculeMeasurementLabelPlacement, label: string) {
  const width = clamp(label.length * 8.4 + 18, 72, 260);
  const height = 25;
  const left = placement.anchor === "start"
    ? placement.x - 2
    : placement.anchor === "end"
      ? placement.x - width + 2
      : placement.x - width / 2;
  return {
    left,
    right: left + width,
    top: placement.y - height + 6,
    bottom: placement.y + 8
  };
}

function moleculeMeasurementLabelAtomClearance(
  box: { left: number; right: number; top: number; bottom: number },
  atom: MoleculeProjectedAtom
) {
  const closestX = clamp(atom.x, box.left, box.right);
  const closestY = clamp(atom.y, box.top, box.bottom);
  return Math.hypot(atom.x - closestX, atom.y - closestY) - atom.radius - 6;
}

function normalize2d(x: number, y: number) {
  const length = Math.hypot(x, y);
  if (!length) {
    return { x: 0, y: 0, length: 0 };
  }
  return { x: x / length, y: y / length, length };
}
