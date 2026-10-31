import {
  MOLECULE_FULL_LABEL_LIMIT
} from "../workbenchDomain";
import type {
  GeometryBond,
  MoleculeProjectedAtom
} from "../workbenchDomain";
import type {
  MoleculeLabelBox,
  MoleculeLabelPlacement,
  MoleculeLabelPlacementMaps,
  MoleculeLabelReservedGeometry,
  MoleculeLabelSegment
} from "./moleculeViewerModel";

type MoleculeNumericPropertyValue = {
  value: number;
};

type MoleculeProjectedDipoleArrow = {
  start: { x: number; y: number };
  end: { x: number; y: number };
  headBase: { x: number; y: number };
  headBaseRx: number;
  originCap: { x: number; y: number; rx: number };
  strokeWidth: number;
  label: MoleculeLabelPlacement;
};

export function selectSharedMoleculePropertyLabelRows(projected: MoleculeProjectedAtom[], valuesByAtom: Map<number, number>, labelLimit?: number) {
  const mapped = projected
    .map((point) => ({ value: valuesByAtom.get(point.atom.row) ?? null, atomRow: point.atom.row }))
    .filter((item): item is { value: number; atomRow: number } => item.value !== null)
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
  const limit = labelLimit ?? (projected.length <= 24 ? 8 : projected.length <= 70 ? 10 : 12);
  return new Set(mapped.slice(0, limit).map((item) => item.atomRow));
}

export function buildSharedMoleculePropertyLabelPlacements(
  projected: MoleculeProjectedAtom[],
  labelRows: Set<number>,
  valuesByAtom: Map<number, number>,
  atomLabel: (point: MoleculeProjectedAtom, value: number | null) => string,
  width: number,
  height: number,
  mappedRadiusBoost: number
) {
  const placements = new Map<number, MoleculeLabelPlacement>();
  const occupied = projected.map((point) => {
    const radius = point.radius + (valuesByAtom.has(point.atom.row) ? mappedRadiusBoost : 0);
    return moleculeAtomReservedLabelBox({ ...point, radius });
  });
  const labelPoints = projected
    .filter((point) => labelRows.has(point.atom.row))
    .sort((left, right) => Math.abs(valuesByAtom.get(right.atom.row) ?? 0) - Math.abs(valuesByAtom.get(left.atom.row) ?? 0));
  for (const point of labelPoints) {
    const value = valuesByAtom.get(point.atom.row) ?? null;
    const adjustedPoint: MoleculeProjectedAtom = { ...point, radius: point.radius + (value !== null ? mappedRadiusBoost : 0) };
    const text = atomLabel(point, value);
    const placement = placeMoleculeLabel(adjustedPoint, text, "property", occupied, width, height);
    placements.set(point.atom.row, placement.placement);
    occupied.push(placement.box);
  }
  return placements;
}

export function selectMoleculePropertyLabelRows<T extends MoleculeNumericPropertyValue>(
  projected: MoleculeProjectedAtom[],
  valuesByAtom: Map<number, T>,
  density = 1
) {
  const mapped = projected
    .map((point) => ({ row: valuesByAtom.get(point.atom.row) ?? null, atomRow: point.atom.row }))
    .filter((item): item is { row: T; atomRow: number } => item.row !== null)
    .sort((left, right) => Math.abs(right.row.value) - Math.abs(left.row.value));
  const baseLimit = projected.length <= 24 ? 6 : projected.length <= 70 ? 8 : 10;
  const labelLimit = scaledMoleculeLabelLimit(baseLimit, projected.length, density);
  return new Set(mapped.slice(0, labelLimit).map((item) => item.atomRow));
}

export function selectMoleculeAtomLabelRows(
  projected: MoleculeProjectedAtom[],
  selectedAtomRow: number | null,
  measurementRows: number[],
  propertyLabelRows: Set<number>,
  density = 1
) {
  const rows = new Set<number>();
  if (projected.length <= MOLECULE_FULL_LABEL_LIMIT && density >= 0.95) {
    for (const point of projected) {
      rows.add(point.atom.row);
    }
    return rows;
  }
  if (selectedAtomRow !== null) {
    rows.add(selectedAtomRow);
  }
  for (const row of measurementRows) {
    rows.add(row);
  }
  for (const row of propertyLabelRows) {
    rows.add(row);
  }
  const sorted = projected.slice().sort((left, right) => left.atom.row - right.atom.row);
  const labelLimit = scaledMoleculeLabelLimit(MOLECULE_FULL_LABEL_LIMIT, projected.length, density);
  const stride = Math.max(1, Math.ceil(sorted.length / Math.max(1, labelLimit)));
  sorted.forEach((point, index) => {
    if (index % stride === 0 && rows.size < labelLimit) {
      rows.add(point.atom.row);
    }
  });
  return rows;
}

export function buildMoleculeLabelPlacements<T extends MoleculeNumericPropertyValue>(
  projected: MoleculeProjectedAtom[],
  atomLabelRows: Set<number>,
  propertyLabelRows: Set<number>,
  valuesByAtom: Map<number, T>,
  propertyLabelTextByAtom: Map<number, string[]> | null,
  bondLabelItems: Array<{ bond: GeometryBond; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom }>,
  width: number,
  height: number,
  reservedGeometry?: MoleculeLabelReservedGeometry,
  labelScale = 1
): MoleculeLabelPlacementMaps {
  const atomLabels = new Map<number, MoleculeLabelPlacement>();
  const propertyLabels = new Map<number, MoleculeLabelPlacement>();
  const bondLabels = new Map<string, MoleculeLabelPlacement>();
  const occupied = [
    ...moleculeViewerFurnitureReservedBoxes(width, height),
    ...(reservedGeometry?.boxes ?? []),
    ...projected.map((point) => moleculeAtomReservedLabelBox(point))
  ];
  const atomClearanceBoxes = projected.map((point) => moleculeAtomClearanceLabelBox(point));
  const reservedSegments = reservedGeometry?.segments ?? [];
  const propertyPoints = projected
    .filter((point) => propertyLabelRows.has(point.atom.row) && valuesByAtom.has(point.atom.row))
    .sort((left, right) => Math.abs(valuesByAtom.get(right.atom.row)?.value ?? 0) - Math.abs(valuesByAtom.get(left.atom.row)?.value ?? 0));
  for (const point of propertyPoints) {
    const row = valuesByAtom.get(point.atom.row);
    const lines = propertyLabelTextByAtom?.get(point.atom.row);
    const text = lines?.length
      ? lines.join("\n")
      : row ? row.value.toFixed(Math.abs(row.value) >= 10 ? 2 : 3) : "";
    const placement = placeMoleculeLabel(point, text, "property", occupied, width, height, reservedSegments, labelScale, atomClearanceBoxes);
    if (!placement.clear) {
      continue;
    }
    propertyLabels.set(point.atom.row, placement.placement);
    occupied.push(placement.box);
  }
  const bondPoints = bondLabelItems
    .slice()
    .sort((left, right) => Math.abs(right.bond.bondOrder ?? 0) - Math.abs(left.bond.bondOrder ?? 0));
  for (const item of bondPoints) {
    if (item.bond.bondOrder === null) {
      continue;
    }
    const text = item.bond.orderSourceShortLabel
      ? `${item.bond.orderSourceShortLabel} ${item.bond.bondOrder.toFixed(2)}`
      : item.bond.bondOrder.toFixed(2);
    const placement = placeMoleculeBondLabel(item.from, item.to, text, occupied, width, height, reservedSegments, labelScale);
    bondLabels.set(moleculeLayoutAtomPairKey(item.bond), placement.placement);
    occupied.push(placement.box);
  }
  const atomPoints = projected
    .filter((point) => atomLabelRows.has(point.atom.row))
    .sort((left, right) => left.atom.row - right.atom.row);
  for (const point of atomPoints) {
    const text = `${point.atom.symbol}${point.atom.row}`;
    const placement = placeMoleculeLabel(point, text, "atom", occupied, width, height, reservedSegments, labelScale);
    atomLabels.set(point.atom.row, placement.placement);
    occupied.push(placement.box);
  }
  return { atomLabels, propertyLabels, bondLabels };
}

export function moleculeDipoleArrowLabelReservations(arrow: MoleculeProjectedDipoleArrow): MoleculeLabelReservedGeometry {
  const headPad = Math.max(18, arrow.strokeWidth * 3.5);
  return {
    boxes: [
      moleculePaddedPointBox(arrow.end, headPad),
      moleculePaddedPointBox(arrow.headBase, Math.max(14, arrow.headBaseRx + 6)),
      moleculePaddedPointBox(arrow.originCap, Math.max(11, arrow.originCap.rx + 4)),
      moleculeLabelBox(arrow.label, "μ 0.00 D")
    ],
    segments: [
      {
        start: arrow.start,
        end: arrow.end,
        clearance: Math.max(22, arrow.strokeWidth * 4.2),
        weight: 65
      }
    ]
  };
}

export function moleculeLabelLeader(point: MoleculeProjectedAtom, placement: MoleculeLabelPlacement, kind: "atom" | "property") {
  const labelDistance = Math.hypot(placement.x - point.x, placement.y - point.y);
  const threshold = point.radius + (kind === "property" ? 7 : 12);
  if (labelDistance <= threshold) {
    return null;
  }
  const dx = placement.x - point.x;
  const dy = placement.y - point.y;
  const length = Math.hypot(dx, dy) || 1;
  const edgeRadius = point.radius + 2;
  return {
    x1: point.x + (dx / length) * edgeRadius,
    y1: point.y + (dy / length) * edgeRadius,
    x2: placement.x,
    y2: placement.y - 4
  };
}

export function distancePointToSegment(
  point: { x: number; y: number },
  start: { x: number; y: number },
  end: { x: number; y: number }
) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const lengthSq = dx * dx + dy * dy || 1;
  const t = clampMoleculeLayoutValue(((point.x - start.x) * dx + (point.y - start.y) * dy) / lengthSq, 0, 1);
  const x = start.x + dx * t;
  const y = start.y + dy * t;
  return Math.hypot(point.x - x, point.y - y);
}

function moleculeAtomReservedLabelBox(point: MoleculeProjectedAtom): MoleculeLabelBox {
  const margin = point.radius + 12;
  return {
    left: point.x - point.radius - margin,
    right: point.x + point.radius + margin,
    top: point.y - point.radius - margin,
    bottom: point.y + point.radius + margin
  };
}

function moleculeAtomClearanceLabelBox(point: MoleculeProjectedAtom): MoleculeLabelBox {
  const padding = 8;
  return {
    left: point.x - point.radius - padding,
    right: point.x + point.radius + padding,
    top: point.y - point.radius - padding,
    bottom: point.y + point.radius + padding
  };
}

function moleculeViewerFurnitureReservedBoxes(_width: number, height: number): MoleculeLabelBox[] {
  return [
    { left: 10, right: 122, top: Math.max(0, height - 126), bottom: height }
  ];
}

function moleculePaddedPointBox(point: { x: number; y: number }, padding: number): MoleculeLabelBox {
  return {
    left: point.x - padding,
    right: point.x + padding,
    top: point.y - padding,
    bottom: point.y + padding
  };
}

function placeMoleculeLabel(
  point: MoleculeProjectedAtom,
  text: string,
  kind: "atom" | "property",
  occupied: MoleculeLabelBox[],
  width: number,
  height: number,
  reservedSegments: MoleculeLabelSegment[] = [],
  labelScale = 1,
  clearBoxes: MoleculeLabelBox[] = []
) {
  const gap = kind === "property" ? 54 : 8;
  const primaryCandidates = kind === "property"
    ? [
        { x: point.x, y: point.y - point.radius - gap, anchor: "middle" as const },
        { x: point.x + point.radius + gap, y: point.y - point.radius - 2, anchor: "start" as const },
        { x: point.x - point.radius - gap, y: point.y - point.radius - 2, anchor: "end" as const },
        { x: point.x, y: point.y + point.radius + gap + 7, anchor: "middle" as const },
        { x: point.x + point.radius + gap, y: point.y + 4, anchor: "start" as const },
        { x: point.x - point.radius - gap, y: point.y + 4, anchor: "end" as const },
        { x: point.x + point.radius + gap + 14, y: point.y + point.radius + 12, anchor: "start" as const },
        { x: point.x - point.radius - gap - 14, y: point.y + point.radius + 12, anchor: "end" as const }
      ]
    : [
        { x: point.x + point.radius + gap, y: point.y + 4, anchor: "start" as const },
        { x: point.x - point.radius - gap, y: point.y + 4, anchor: "end" as const },
        { x: point.x, y: point.y - point.radius - gap, anchor: "middle" as const },
        { x: point.x, y: point.y + point.radius + gap + 8, anchor: "middle" as const },
        { x: point.x + point.radius + gap, y: point.y - point.radius - 3, anchor: "start" as const },
        { x: point.x - point.radius - gap, y: point.y - point.radius - 3, anchor: "end" as const },
        { x: point.x + point.radius + gap + 14, y: point.y + point.radius + 11, anchor: "start" as const },
        { x: point.x - point.radius - gap - 14, y: point.y + point.radius + 11, anchor: "end" as const }
      ];
  const candidates = primaryCandidates.concat(
    moleculeOutwardLabelCandidates(point, kind, gap, width, height),
    moleculeRadialLabelCandidates(point, kind, gap)
  );
  const scored = candidates
    .map((candidate) => {
      const placement = clampMoleculeLabelPlacementToViewport(candidate, text, labelScale, width, height);
      const box = moleculeLabelBox(placement, text, labelScale);
      return {
        placement,
        box,
        clear: !moleculeLabelOverlapsBoxes(box, clearBoxes, 0),
        score: moleculeLabelPlacementPenalty(box, occupied, width, height, reservedSegments) + Math.hypot(placement.x - point.x, placement.y - point.y) * (kind === "property" ? 0.035 : 0.12)
      };
    })
    .sort((left, right) => left.score - right.score);
  return scored.find((candidate) => candidate.clear) ?? scored[0];
}

function moleculeRadialLabelCandidates(
  point: MoleculeProjectedAtom,
  kind: "atom" | "property",
  gap: number
): MoleculeLabelPlacement[] {
  const base = point.radius + gap + (kind === "property" ? 10 : 8);
  const rings = kind === "property"
    ? [base, base + 20, base + 42, base + 68, base + 96, base + 132, base + 174]
    : [base, base + 18, base + 38, base + 62, base + 92];
  const directions = [
    { x: 0, y: -1 },
    { x: 1, y: -0.66 },
    { x: -1, y: -0.66 },
    { x: 1, y: 0 },
    { x: -1, y: 0 },
    { x: 0, y: 1 },
    { x: 0.72, y: 0.72 },
    { x: -0.72, y: 0.72 },
    { x: 0.72, y: -0.72 },
    { x: -0.72, y: -0.72 }
  ];
  return rings.flatMap((ring) => directions.map((direction) => {
    const length = Math.hypot(direction.x, direction.y) || 1;
    const dx = direction.x / length;
    const dy = direction.y / length;
    return {
      x: point.x + dx * ring,
      y: point.y + dy * ring + 4,
      anchor: Math.abs(dx) < 0.25 ? "middle" as const : dx < 0 ? "end" as const : "start" as const
    };
  }));
}

function moleculeOutwardLabelCandidates(
  point: MoleculeProjectedAtom,
  kind: "atom" | "property",
  gap: number,
  width: number,
  height: number
): MoleculeLabelPlacement[] {
  const vx = point.x - width / 2;
  const vy = point.y - height / 2;
  const length = Math.hypot(vx, vy) || 1;
  const dx = length > 6 ? vx / length : 0;
  const dy = length > 6 ? vy / length : -1;
  const px = -dy;
  const py = dx;
  const base = point.radius + gap + (kind === "property" ? 72 : 44);
  const rings = kind === "property"
    ? [base, base + 42, base + 88, base + 138, base + 194, base + 254]
    : [base, base + 32, base + 68];
  const offsets = kind === "property" ? [0, -44, 44, -82, 82] : [0, -32, 32];
  return rings.flatMap((ring) => offsets.map((offset) => {
    const x = point.x + dx * ring + px * offset;
    const y = point.y + dy * ring + py * offset + 4;
    return {
      x,
      y,
      anchor: Math.abs(dx) < 0.25 ? "middle" as const : dx < 0 ? "end" as const : "start" as const
    };
  }));
}

function placeMoleculeBondLabel(
  from: MoleculeProjectedAtom,
  to: MoleculeProjectedAtom,
  text: string,
  occupied: MoleculeLabelBox[],
  width: number,
  height: number,
  reservedSegments: MoleculeLabelSegment[] = [],
  labelScale = 1
) {
  const midpoint = {
    x: (from.x + to.x) / 2,
    y: (from.y + to.y) / 2
  };
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy) || 1;
  const nx = -dy / length;
  const ny = dx / length;
  const tx = dx / length;
  const ty = dy / length;
  const gap = 15;
  const candidates = [
    { x: midpoint.x + nx * gap, y: midpoint.y + ny * gap + 4, anchor: "middle" as const },
    { x: midpoint.x - nx * gap, y: midpoint.y - ny * gap + 4, anchor: "middle" as const },
    { x: midpoint.x + nx * gap + tx * 12, y: midpoint.y + ny * gap + ty * 12 + 4, anchor: "middle" as const },
    { x: midpoint.x - nx * gap - tx * 12, y: midpoint.y - ny * gap - ty * 12 + 4, anchor: "middle" as const },
    { x: midpoint.x + tx * 17, y: midpoint.y + ty * 17 + 4, anchor: "middle" as const },
    { x: midpoint.x - tx * 17, y: midpoint.y - ty * 17 + 4, anchor: "middle" as const },
    { x: midpoint.x, y: midpoint.y + 4, anchor: "middle" as const }
  ];
  const scored = candidates
    .map((candidate) => {
      const placement = clampMoleculeLabelPlacementToViewport(candidate, text, labelScale, width, height);
      const box = moleculeLabelBox(placement, text, labelScale);
      return {
        placement,
        box,
        score: moleculeLabelPlacementPenalty(box, occupied, width, height, reservedSegments) + Math.hypot(placement.x - midpoint.x, placement.y - midpoint.y) * 0.18
      };
    })
    .sort((left, right) => left.score - right.score);
  return scored[0];
}

function moleculeLabelBox(
  placement: MoleculeLabelPlacement,
  text: string,
  labelScale = 1
) {
  const lines = text.split("\n").filter(Boolean);
  const lineCount = Math.max(1, lines.length);
  const longestLine = lines.reduce((longest, line) => Math.max(longest, line.length), 0);
  const safeScale = clampMoleculeLayoutValue(Number.isFinite(labelScale) ? labelScale : 1, 0.75, 1.6);
  const textWidth = Math.max(20, longestLine * 8.6 * safeScale);
  const left = placement.anchor === "middle"
    ? placement.x - textWidth / 2
    : placement.anchor === "end"
      ? placement.x - textWidth
      : placement.x;
  const padX = 5 * safeScale;
  const padTop = 15 * safeScale;
  const padBottom = 9 * safeScale;
  const lineHeight = 15 * safeScale;
  return {
    left: left - padX,
    right: left + textWidth + padX,
    top: placement.y - padTop,
    bottom: placement.y + padBottom + (lineCount - 1) * lineHeight
  };
}

function clampMoleculeLabelPlacementToViewport(
  placement: MoleculeLabelPlacement,
  text: string,
  labelScale: number,
  width: number,
  height: number
): MoleculeLabelPlacement {
  const margin = 12;
  const box = moleculeLabelBox(placement, text, labelScale);
  let dx = 0;
  let dy = 0;
  if (box.left + dx < margin) {
    dx += margin - (box.left + dx);
  }
  if (box.right + dx > width - margin) {
    dx += width - margin - (box.right + dx);
  }
  if (box.top + dy < margin) {
    dy += margin - (box.top + dy);
  }
  if (box.bottom + dy > height - margin) {
    dy += height - margin - (box.bottom + dy);
  }
  if (!dx && !dy) {
    return placement;
  }
  return {
    ...placement,
    x: placement.x + dx,
    y: placement.y + dy
  };
}

function scaledMoleculeLabelLimit(baseLimit: number, availableCount: number, density: number) {
  if (!availableCount || density <= 0.05) {
    return 0;
  }
  const safeDensity = clampMoleculeLayoutValue(Number.isFinite(density) ? density : 1, 0.2, 3);
  return Math.min(availableCount, Math.max(1, Math.round(baseLimit * safeDensity)));
}

function moleculeLabelPlacementPenalty(
  box: MoleculeLabelBox,
  occupied: MoleculeLabelBox[],
  width: number,
  height: number,
  reservedSegments: MoleculeLabelSegment[] = []
) {
  let penalty = 0;
  if (box.left < 8) penalty += (8 - box.left) * 8;
  if (box.right > width - 8) penalty += (box.right - (width - 8)) * 8;
  if (box.top < 8) penalty += (8 - box.top) * 8;
  if (box.bottom > height - 8) penalty += (box.bottom - (height - 8)) * 8;
  for (const item of occupied) {
    const overlapX = Math.max(0, Math.min(box.right, item.right) - Math.max(box.left, item.left));
    const overlapY = Math.max(0, Math.min(box.bottom, item.bottom) - Math.max(box.top, item.top));
    penalty += overlapX * overlapY * 8;
  }
  for (const segment of reservedSegments) {
    const distance = distanceBoxToSegment(box, segment.start, segment.end);
    if (distance < segment.clearance) {
      penalty += (segment.clearance - distance) * segment.weight;
    }
  }
  return penalty;
}

function moleculeLabelOverlapsBoxes(box: MoleculeLabelBox, items: MoleculeLabelBox[], tolerance: number) {
  return items.some((item) => {
    const overlapX = Math.max(0, Math.min(box.right, item.right) - Math.max(box.left, item.left));
    const overlapY = Math.max(0, Math.min(box.bottom, item.bottom) - Math.max(box.top, item.top));
    return overlapX * overlapY > tolerance;
  });
}

function distanceBoxToSegment(
  box: MoleculeLabelBox,
  start: { x: number; y: number },
  end: { x: number; y: number }
) {
  const corners = [
    { x: box.left, y: box.top },
    { x: box.right, y: box.top },
    { x: box.left, y: box.bottom },
    { x: box.right, y: box.bottom }
  ];
  const center = { x: (box.left + box.right) / 2, y: (box.top + box.bottom) / 2 };
  const edgeSamples = [
    { x: center.x, y: box.top },
    { x: center.x, y: box.bottom },
    { x: box.left, y: center.y },
    { x: box.right, y: center.y }
  ];
  return Math.min(...corners.concat(edgeSamples, center).map((point) => distancePointToSegment(point, start, end)));
}

function moleculeLayoutAtomPairKey(bond: GeometryBond) {
  return [bond.from.row, bond.to.row].sort((a, b) => a - b).join(":");
}

function clampMoleculeLayoutValue(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
