import type {
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRotation
} from "../workbenchDomain";
import {
  DEFAULT_MOLECULE_ROTATION,
  DIPOLE_AU_TO_DEBYE
} from "../workbenchDomain";
import { distancePointToSegment } from "./moleculeLabelLayout";
import { MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE } from "./moleculeViewerModel";
import { projectMoleculePoint } from "./moleculeViewerMath";
import {
  clamp,
  firstNumber,
  formatNullableNumber,
  getRecord
} from "./workbenchShared";

const DIPOLE_DRAW_EPSILON_D = 1e-4;
export function MoleculeDipoleArrowDefs() {
  return (
    <defs>
      <linearGradient id="moleculeDipoleGradient" x1="0%" x2="100%" y1="0%" y2="0%">
        <stop offset="0%" stopColor="#fde7f3" stopOpacity="0.72" />
        <stop offset="42%" stopColor="#db2777" stopOpacity="0.94" />
        <stop offset="100%" stopColor="#831843" stopOpacity="1" />
      </linearGradient>
      <linearGradient id="moleculeDipoleConeGradient" x1="0%" x2="100%" y1="0%" y2="0%">
        <stop offset="0%" stopColor="#fbcfe8" stopOpacity="0.98" />
        <stop offset="52%" stopColor="#db2777" stopOpacity="0.98" />
        <stop offset="100%" stopColor="#831843" stopOpacity="1" />
      </linearGradient>
      <radialGradient id="moleculeDipoleOriginGradient" cx="34%" cy="28%" r="72%">
        <stop offset="0%" stopColor="#ffffff" stopOpacity="1" />
        <stop offset="44%" stopColor="#f9a8d4" stopOpacity="0.92" />
        <stop offset="100%" stopColor="#be185d" stopOpacity="0.94" />
      </radialGradient>
    </defs>
  );
}

export function MoleculeDipoleArrowOverlay({
  arrow,
  label,
  className = "",
  onMouseEnter,
  onMouseLeave
}: {
  arrow: NonNullable<ReturnType<typeof projectMoleculeDipoleArrow>>;
  label: string;
  className?: string;
  onMouseEnter?: () => void;
  onMouseLeave?: () => void;
}) {
  const groupClass = ["molecule-dipole-overlay", className].filter(Boolean).join(" ");
  return (
    <g className={groupClass} data-dipole-convention="chemistry-positive-tail-to-negative-head" onMouseEnter={onMouseEnter} onMouseLeave={onMouseLeave}>
      <title>Chemistry dipole arrow: crossed tail marks the positive end; arrowhead points toward the negative/electron-rich end. Parser vector components remain reported separately.</title>
      <line
        className="molecule-dipole-halo"
        x1={arrow.start.x}
        y1={arrow.start.y}
        x2={arrow.end.x}
        y2={arrow.end.y}
        strokeWidth={arrow.strokeWidth + 7}
      />
      <line
        className="molecule-dipole-shadow-line"
        x1={arrow.start.x + arrow.shadow.x}
        y1={arrow.start.y + arrow.shadow.y}
        x2={arrow.shaftEnd.x + arrow.shadow.x}
        y2={arrow.shaftEnd.y + arrow.shadow.y}
        strokeWidth={arrow.strokeWidth + 1.8}
      />
      <line
        className="molecule-dipole-shaft"
        x1={arrow.start.x}
        y1={arrow.start.y}
        x2={arrow.shaftEnd.x}
        y2={arrow.shaftEnd.y}
        strokeWidth={arrow.strokeWidth}
      />
      <line
        className="molecule-dipole-tail-cross-halo"
        x1={arrow.tailCross.start.x}
        y1={arrow.tailCross.start.y}
        x2={arrow.tailCross.end.x}
        y2={arrow.tailCross.end.y}
        strokeWidth={arrow.strokeWidth + 6}
      />
      <line
        className="molecule-dipole-tail-cross"
        x1={arrow.tailCross.start.x}
        y1={arrow.tailCross.start.y}
        x2={arrow.tailCross.end.x}
        y2={arrow.tailCross.end.y}
        strokeWidth={Math.max(2.2, arrow.strokeWidth * 0.82)}
      />
      <line
        className="molecule-dipole-highlight"
        x1={arrow.highlight.start.x}
        y1={arrow.highlight.start.y}
        x2={arrow.highlight.end.x}
        y2={arrow.highlight.end.y}
        strokeWidth={Math.max(1.2, arrow.strokeWidth * 0.24)}
      />
      <polygon className="molecule-dipole-head" points={arrow.headPoints} />
      {arrow.labelLeader && (
        <line
          className="molecule-dipole-label-leader molecule-property-label-leader"
          x1={arrow.end.x}
          y1={arrow.end.y}
          x2={arrow.label.x}
          y2={arrow.label.y - 4}
        />
      )}
      <text className="molecule-dipole-label" x={arrow.label.x} y={arrow.label.y} textAnchor={arrow.label.anchor}>{label}</text>
    </g>
  );
}

export function vectorObject(value: unknown) {
  const record = getRecord(value);
  return {
    x: firstNumber(record.x, record.X, record.dx, record.DX),
    y: firstNumber(record.y, record.Y, record.dy, record.DY),
    z: firstNumber(record.z, record.Z, record.dz, record.DZ)
  };
}

export function dipoleVectorDebye(dipole: Record<string, unknown> | null) {
  if (!dipole) {
    return { x: null, y: null, z: null };
  }
  const direct = vectorObject(dipole.total_dipole_Debye);
  if (direct.x !== null || direct.y !== null || direct.z !== null) {
    return direct;
  }
  const au = vectorObject(dipole.total_dipole_au);
  return {
    x: au.x !== null ? au.x * DIPOLE_AU_TO_DEBYE : null,
    y: au.y !== null ? au.y * DIPOLE_AU_TO_DEBYE : null,
    z: au.z !== null ? au.z * DIPOLE_AU_TO_DEBYE : null
  };
}

export function vectorMagnitudeNullable(vector: { x: number | null; y: number | null; z: number | null }) {
  if (vector.x === null || vector.y === null || vector.z === null) {
    return null;
  }
  return Math.hypot(vector.x, vector.y, vector.z);
}

export function hasDrawableVectorMagnitude(reportedMagnitude: number | null, vectorMagnitude: number | null) {
  if (reportedMagnitude === null || vectorMagnitude === null) {
    return false;
  }
  return Math.max(Math.abs(reportedMagnitude), Math.abs(vectorMagnitude)) > DIPOLE_DRAW_EPSILON_D;
}

export function formatVectorComponents(vector: { x: number | null; y: number | null; z: number | null }, digits: number, unit: string) {
  if (vector.x === null && vector.y === null && vector.z === null) {
    return "N/A";
  }
  const suffix = unit ? ` ${unit}` : "";
  return `x ${formatNullableNumber(vector.x, digits)}${suffix} / y ${formatNullableNumber(vector.y, digits)}${suffix} / z ${formatNullableNumber(vector.z, digits)}${suffix}`;
}

export function projectMoleculeDipoleArrow(
  vector: { x: number | null; y: number | null; z: number | null },
  projection: MoleculeProjection,
  projectedAtoms: MoleculeProjectedAtom[],
  width: number,
  height: number,
  magnitude: number | null,
  scale: number,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION
) {
  const origin = projectMoleculePoint(0, 0, 0, projection, rotation);
  const projected = projectMoleculePoint(vector.x ?? 0, vector.y ?? 0, vector.z ?? 0, projection, rotation);
  const dx = projected.x - origin.x;
  const dy = -(projected.y - origin.y);
  const norm = Math.hypot(dx, dy);
  if (!norm) {
    return null;
  }
  const ux = dx / norm;
  const uy = dy / norm;
  const momentNormal = { x: -uy, y: ux };
  const bounds = moleculeProjectedBounds(projectedAtoms, width, height);
  const center = bounds.center;
  const sceneRadius = Math.max(bounds.radius, 90);
  const defaultLength = clamp(
    sceneRadius * 1.15 + (magnitude ?? vectorMagnitudeNullable(vector) ?? 1) * 8 * MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE,
    132,
    Math.min(width, height) * 0.66
  );
  const length = clamp(
    defaultLength * (scale / MOLECULE_DIPOLE_VECTOR_DEFAULT_SCALE),
    96,
    Math.min(width, height) * 0.86
  );
  const baseStart = {
    x: center.x - ux * length * 0.42,
    y: center.y - uy * length * 0.42
  };
  const baseEnd = {
    x: center.x + ux * length * 0.58,
    y: center.y + uy * length * 0.58
  };
  const laneOffset = moleculeVectorLaneOffset(baseStart, baseEnd, momentNormal, projectedAtoms, width, height, sceneRadius);
  const momentTail = {
    x: baseStart.x + momentNormal.x * laneOffset,
    y: baseStart.y + momentNormal.y * laneOffset
  };
  const momentHead = {
    x: baseEnd.x + momentNormal.x * laneOffset,
    y: baseEnd.y + momentNormal.y * laneOffset
  };
  // Dipole components come from the parser unchanged. The glyph is rendered with
  // the chemistry convention: crossed positive tail, arrowhead toward negative.
  const start = momentHead;
  const end = momentTail;
  const arrowDx = end.x - start.x;
  const arrowDy = end.y - start.y;
  const arrowLength = Math.hypot(arrowDx, arrowDy) || 1;
  const arrowUx = arrowDx / arrowLength;
  const arrowUy = arrowDy / arrowLength;
  const normal = { x: -arrowUy, y: arrowUx };
  const depthFraction = clamp((projected.depth - origin.depth + 1.5) / 3, 0, 1);
  const strokeWidth = 4.0 + depthFraction * 1.4;
  const headLength = clamp(strokeWidth * 4.1, 18, 28);
  const headHalfWidth = clamp(strokeWidth * 1.45, 8, 13);
  const angleDeg = Math.atan2(arrowUy, arrowUx) * 180 / Math.PI;
  const shaftEnd = {
    x: end.x - arrowUx * headLength * 0.86,
    y: end.y - arrowUy * headLength * 0.86
  };
  const headBase = {
    x: end.x - arrowUx * headLength,
    y: end.y - arrowUy * headLength
  };
  const tailCrossHalf = clamp(strokeWidth * 2.1, 9, 14);
  const tailCross = {
    start: {
      x: start.x + normal.x * tailCrossHalf,
      y: start.y + normal.y * tailCrossHalf
    },
    end: {
      x: start.x - normal.x * tailCrossHalf,
      y: start.y - normal.y * tailCrossHalf
    }
  };
  const shadow = { x: 2.4 - depthFraction * 1.2, y: 3.6 - depthFraction * 1.6 };
  const headPoints = [
    `${end.x.toFixed(1)},${end.y.toFixed(1)}`,
    `${(headBase.x + normal.x * headHalfWidth).toFixed(1)},${(headBase.y + normal.y * headHalfWidth).toFixed(1)}`,
    `${(headBase.x - normal.x * headHalfWidth).toFixed(1)},${(headBase.y - normal.y * headHalfWidth).toFixed(1)}`
  ].join(" ");
  const highlightOffset = -Math.max(1.1, strokeWidth * 0.28);
  const highlight = {
    start: {
      x: start.x + normal.x * highlightOffset + arrowUx * strokeWidth * 1.6,
      y: start.y + normal.y * highlightOffset + arrowUy * strokeWidth * 1.6
    },
    end: {
      x: shaftEnd.x + normal.x * highlightOffset - arrowUx * strokeWidth * 0.7,
      y: shaftEnd.y + normal.y * highlightOffset - arrowUy * strokeWidth * 0.7
    }
  };
  const label = placeMoleculeVectorLabel(
    { x: end.x + arrowUx * 30, y: end.y + arrowUy * 30 },
    { x: arrowUx, y: arrowUy },
    normal,
    projectedAtoms,
    width,
    height
  );
  return {
    start,
    end,
    shaftEnd,
    headBase,
    normal,
    shadow,
    angleDeg,
    tailCross,
    highlight,
    highlightOffset,
    strokeWidth,
    originRadius: tailCrossHalf,
    originCap: {
      x: start.x,
      y: start.y,
      rx: tailCrossHalf,
      ry: tailCrossHalf
    },
    headBaseRx: headHalfWidth * 0.9,
    headBaseRy: headHalfWidth * 0.45,
    headPoints,
    label,
    labelLeader: Math.hypot(label.x - end.x, label.y - end.y) > 34
  };
}

function moleculeProjectedBounds(projectedAtoms: MoleculeProjectedAtom[], width: number, height: number) {
  if (!projectedAtoms.length) {
    return { center: { x: width / 2, y: height / 2 }, radius: Math.min(width, height) * 0.28 };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const point of projectedAtoms) {
    minX = Math.min(minX, point.x - point.radius);
    maxX = Math.max(maxX, point.x + point.radius);
    minY = Math.min(minY, point.y - point.radius);
    maxY = Math.max(maxY, point.y + point.radius);
  }
  const center = { x: (minX + maxX) / 2, y: (minY + maxY) / 2 };
  return {
    center,
    radius: Math.max(maxX - minX, maxY - minY) / 2
  };
}

function moleculeVectorLaneOffset(
  start: { x: number; y: number },
  end: { x: number; y: number },
  normal: { x: number; y: number },
  projectedAtoms: MoleculeProjectedAtom[],
  width: number,
  height: number,
  sceneRadius: number
) {
  const offsets = [
    0,
    sceneRadius * 0.18,
    -sceneRadius * 0.18,
    sceneRadius * 0.30,
    -sceneRadius * 0.30,
    sceneRadius * 0.42,
    -sceneRadius * 0.42
  ];
  const edgeMargin = 28;
  const scored = offsets.map((offset) => {
    const shiftedStart = { x: start.x + normal.x * offset, y: start.y + normal.y * offset };
    const shiftedEnd = { x: end.x + normal.x * offset, y: end.y + normal.y * offset };
    let score = Math.abs(offset) * 0.35;
    for (const point of projectedAtoms) {
      const distance = distancePointToSegment(point, shiftedStart, shiftedEnd);
      const clearance = point.radius + 11;
      if (distance < clearance) {
        score += (clearance - distance) * 42;
      }
      if (distance < point.radius + 3) {
        score += 1200;
      }
    }
    for (const item of [shiftedStart, shiftedEnd]) {
      if (item.x < edgeMargin) score += (edgeMargin - item.x) * 18;
      if (item.x > width - edgeMargin) score += (item.x - (width - edgeMargin)) * 18;
      if (item.y < edgeMargin) score += (edgeMargin - item.y) * 18;
      if (item.y > height - edgeMargin) score += (item.y - (height - edgeMargin)) * 18;
    }
    return { offset, score };
  });
  return scored.sort((left, right) => left.score - right.score)[0]?.offset ?? 0;
}

function placeMoleculeVectorLabel(
  preferred: { x: number; y: number },
  direction: { x: number; y: number },
  normal: { x: number; y: number },
  projectedAtoms: MoleculeProjectedAtom[],
  width: number,
  height: number
) {
  const labelWidth = 78;
  const labelHeight = 22;
  const firstAnchor: "start" | "end" = direction.x < -0.15 ? "end" : "start";
  const candidates: Array<{ x: number; y: number; anchor: "start" | "middle" | "end" }> = [
    { x: preferred.x, y: preferred.y, anchor: firstAnchor },
    { x: preferred.x + normal.x * 42, y: preferred.y + normal.y * 42, anchor: "middle" as const },
    { x: preferred.x - normal.x * 42, y: preferred.y - normal.y * 42, anchor: "middle" as const },
    { x: preferred.x + direction.x * 54, y: preferred.y + direction.y * 54, anchor: firstAnchor },
    { x: preferred.x + normal.x * 72, y: preferred.y + normal.y * 72, anchor: "middle" as const },
    { x: preferred.x - normal.x * 72, y: preferred.y - normal.y * 72, anchor: "middle" as const },
    { x: preferred.x - direction.x * 42, y: preferred.y - direction.y * 42, anchor: "middle" as const }
  ];
  const scored = candidates.map((candidate) => {
    const x = clamp(candidate.x, 18 + labelWidth / 2, width - 18 - labelWidth / 2);
    const y = clamp(candidate.y, 24, height - 18);
    const collisions = projectedAtoms.reduce((sum, point) => {
      const dx = Math.abs(point.x - x);
      const dy = Math.abs(point.y - y);
      const overlaps = dx < labelWidth / 2 + point.radius + 4 && dy < labelHeight / 2 + point.radius + 4;
      return sum + (overlaps ? 1 : 0);
    }, 0);
    const travel = Math.hypot(x - preferred.x, y - preferred.y);
    return { x, y, anchor: candidate.anchor, score: collisions * 1000 + travel };
  });
  const best = scored.sort((left, right) => left.score - right.score)[0];
  return {
    x: best.x,
    y: best.y,
    anchor: best.anchor
  };
}
