import { Fragment, ReactNode, CSSProperties } from "react";

import type {
  GeometryBond,
  GeometryInteraction,
  MoleculeBondDrawingMode,
  MoleculeProjectedAtom
} from "../workbenchDomain";
import type {
  MoleculeRepresentationMode
} from "../workbenchDomain";
import {
  moleculeBondClass,
  moleculeBondSegmentOffsets,
  moleculeBondWidth
} from "./moleculeViewerModel";
import type {
  MoleculeBondClass
} from "./moleculeViewerModel";

export type MoleculeDepthRange = {
  min: number;
  span: number;
};

export type MoleculeAromaticRingOverlay = {
  key: string;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  angleDegrees: number;
  depth: number;
  atomRows: number[];
};

export type MoleculeBondEndpointAnimation = {
  fromDx: number;
  fromDy: number;
  toDx: number;
  toDy: number;
  duration: string;
};

export function MoleculeBondClassGlyph({ bondClass }: { bondClass: MoleculeBondClass }) {
  if (bondClass === "double") {
    return (
      <svg className="molecule-bond-class-glyph" viewBox="0 0 36 18" aria-hidden="true">
        <line x1="4" y1="6" x2="32" y2="6" />
        <line x1="4" y1="12" x2="32" y2="12" />
      </svg>
    );
  }
  if (bondClass === "triple") {
    return (
      <svg className="molecule-bond-class-glyph" viewBox="0 0 36 18" aria-hidden="true">
        <line x1="4" y1="4" x2="32" y2="4" />
        <line x1="4" y1="9" x2="32" y2="9" />
        <line x1="4" y1="14" x2="32" y2="14" />
      </svg>
    );
  }
  if (bondClass === "aromatic") {
    return (
      <svg className="molecule-bond-class-glyph aromatic" viewBox="0 0 36 18" aria-hidden="true">
        <line x1="4" y1="7" x2="32" y2="7" />
        <line className="secondary" x1="4" y1="12" x2="32" y2="12" />
      </svg>
    );
  }
  if (bondClass === "intermolecular") {
    return (
      <svg className="molecule-bond-class-glyph intermolecular" viewBox="0 0 36 18" aria-hidden="true">
        <path d="M4 10 C11 3 17 15 24 8 S32 8 34 6" />
      </svg>
    );
  }
  return (
    <svg className={`molecule-bond-class-glyph ${bondClass}`} viewBox="0 0 36 18" aria-hidden="true">
      <line x1="4" y1="9" x2="32" y2="9" />
    </svg>
  );
}

export function MoleculeAtomSurface({
  point,
  fill,
  stroke,
  projectedDepthRange,
  depthCueStrength = 1,
  representation = "ball-stick"
}: {
  point: MoleculeProjectedAtom;
  fill: string;
  stroke: string;
  projectedDepthRange: MoleculeDepthRange;
  depthCueStrength?: number;
  representation?: MoleculeRepresentationMode;
}) {
  const displayScale = point.displayScale ?? 1;
  const outlineStyle = point.displayScale === undefined ? undefined : { strokeWidth: 1.65 * displayScale };
  if (representation === "schematic") {
    return (
      <Fragment>
        <circle
          className="molecule-atom-occlusion molecule-atom-schematic-underlay"
          cx={point.x}
          cy={point.y}
          r={point.radius + 2.2 * displayScale}
          fill="#ffffff"
          opacity={1}
          fillOpacity={1}
        />
        <circle
          className="molecule-atom-core molecule-atom-schematic-core"
          style={outlineStyle}
          cx={point.x}
          cy={point.y}
          r={point.radius}
          fill={fill}
          stroke={stroke}
          opacity={1}
          fillOpacity={1}
        />
      </Fragment>
    );
  }
  return (
    <Fragment>
      <ellipse
        className="molecule-atom-depth-shadow"
        cx={point.x + point.radius * 0.22}
        cy={point.y + point.radius * 0.28}
        rx={point.radius * 0.92}
        ry={point.radius * 0.58}
        opacity={moleculeAtomDepthShadowOpacity(point, projectedDepthRange, depthCueStrength)}
      />
      <circle
        className="molecule-atom-occlusion"
        cx={point.x}
        cy={point.y}
        r={point.radius + 0.85 * displayScale}
        fill={fill}
        opacity={1}
        fillOpacity={1}
      />
      <circle
        className="molecule-atom-core"
        style={outlineStyle}
        cx={point.x}
        cy={point.y}
        r={point.radius}
        fill={fill}
        stroke={stroke}
        opacity={1}
        fillOpacity={1}
      />
      <ellipse
        className="molecule-atom-rim-shade"
        cx={point.x + point.radius * 0.28}
        cy={point.y + point.radius * 0.28}
        rx={point.radius * 0.48}
        ry={point.radius * 0.34}
        opacity={moleculeAtomDepthShadeOpacity(point, projectedDepthRange, depthCueStrength)}
      />
      <ellipse
        className="molecule-atom-highlight"
        cx={point.x - point.radius * 0.34}
        cy={point.y - point.radius * 0.36}
        rx={point.radius * 0.36}
        ry={point.radius * 0.22}
        opacity={moleculeAtomDepthHighlightOpacity(point, projectedDepthRange, depthCueStrength)}
      />
    </Fragment>
  );
}

export function moleculeDepthRange(points: MoleculeProjectedAtom[]): MoleculeDepthRange {
  if (!points.length) {
    return { min: 0, span: 1 };
  }
  let min = Infinity;
  let max = -Infinity;
  for (const point of points) {
    min = Math.min(min, point.depth);
    max = Math.max(max, point.depth);
  }
  return { min, span: max - min || 1 };
}

export function moleculeAtomDepthFraction(point: MoleculeProjectedAtom, range: MoleculeDepthRange) {
  return clamp((point.depth - range.min) / range.span, 0, 1);
}

export function moleculeAtomDepthShadowOpacity(point: MoleculeProjectedAtom, range: MoleculeDepthRange, depthCueStrength = 1) {
  const fraction = moleculeAtomDepthFraction(point, range);
  return Number(clamp(0.10 + fraction * 0.18 + depthCueStrength * 0.03, 0.08, 0.32).toFixed(3));
}

export function moleculeAtomDepthShadeOpacity(point: MoleculeProjectedAtom, range: MoleculeDepthRange, depthCueStrength = 1) {
  const fraction = moleculeAtomDepthFraction(point, range);
  return Number(clamp(0.05 + fraction * 0.08 + depthCueStrength * 0.018, 0.04, 0.18).toFixed(3));
}

export function moleculeAtomDepthHighlightOpacity(point: MoleculeProjectedAtom, range: MoleculeDepthRange, depthCueStrength = 1) {
  const fraction = moleculeAtomDepthFraction(point, range);
  return Number(clamp(0.24 + fraction * 0.26 - (depthCueStrength - 1) * 0.03, 0.18, 0.52).toFixed(3));
}

export function buildAromaticRingOverlays(
  bonds: GeometryBond[],
  atomMap: Map<number, MoleculeProjectedAtom>
): MoleculeAromaticRingOverlay[] {
  const adjacency = new Map<number, Set<number>>();
  const addEdge = (left: number, right: number) => {
    if (!adjacency.has(left)) {
      adjacency.set(left, new Set());
    }
    if (!adjacency.has(right)) {
      adjacency.set(right, new Set());
    }
    adjacency.get(left)?.add(right);
    adjacency.get(right)?.add(left);
  };

  for (const bond of bonds) {
    if (moleculeBondClass(bond) !== "aromatic" || !atomMap.has(bond.from.row) || !atomMap.has(bond.to.row)) {
      continue;
    }
    addEdge(bond.from.row, bond.to.row);
  }

  if (adjacency.size < 5) {
    return [];
  }

  const cycles = new Map<string, number[]>();
  const starts = Array.from(adjacency.keys()).sort((left, right) => left - right);
  const maxCycles = 120;
  const canonicalCycleKey = (cycle: number[]) => cycle.slice().sort((left, right) => left - right).join("-");

  const visit = (start: number, current: number, path: number[], visited: Set<number>) => {
    if (cycles.size >= maxCycles) {
      return;
    }
    const neighbors = Array.from(adjacency.get(current) ?? []).sort((left, right) => left - right);
    for (const neighbor of neighbors) {
      if (neighbor === start) {
        if (path.length >= 5 && path.length <= 6) {
          cycles.set(canonicalCycleKey(path), [...path]);
        }
        continue;
      }
      if (path.length >= 6 || neighbor < start || visited.has(neighbor)) {
        continue;
      }
      visited.add(neighbor);
      path.push(neighbor);
      visit(start, neighbor, path, visited);
      path.pop();
      visited.delete(neighbor);
    }
  };

  for (const start of starts) {
    visit(start, start, [start], new Set([start]));
    if (cycles.size >= maxCycles) {
      break;
    }
  }

  return Array.from(cycles.entries())
    .map(([key, atomRows]) => {
      const points = atomRows
        .map((row) => atomMap.get(row) ?? null)
        .filter((point): point is MoleculeProjectedAtom => point !== null);
      if (points.length !== atomRows.length) {
        return null;
      }
      const cx = points.reduce((sum, point) => sum + point.x, 0) / points.length;
      const cy = points.reduce((sum, point) => sum + point.y, 0) / points.length;
      const centered = points.map((point) => ({ x: point.x - cx, y: point.y - cy }));
      const sxx = centered.reduce((sum, point) => sum + point.x * point.x, 0) / centered.length;
      const syy = centered.reduce((sum, point) => sum + point.y * point.y, 0) / centered.length;
      const sxy = centered.reduce((sum, point) => sum + point.x * point.y, 0) / centered.length;
      const trace = sxx + syy;
      const discriminant = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
      const lambdaMajor = Math.max(0, (trace + discriminant) / 2);
      const lambdaMinor = Math.max(0, (trace - discriminant) / 2);
      const angleDegrees = Number(((0.5 * Math.atan2(2 * sxy, sxx - syy) * 180) / Math.PI).toFixed(3));
      const depth = clamp(points.reduce((sum, point) => sum + point.depth, 0) / points.length, 0, 1);
      return {
        key: `aromatic-ring-${key}`,
        cx,
        cy,
        rx: clamp(Math.sqrt(lambdaMajor) * 0.88, 7, 30),
        ry: clamp(Math.sqrt(lambdaMinor) * 0.88, 5, 26),
        angleDegrees,
        depth,
        atomRows
      };
    })
    .filter((ring): ring is MoleculeAromaticRingOverlay => ring !== null)
    .sort((left, right) => left.depth - right.depth);
}

export function renderMoleculeBondSegments(
  bond: GeometryBond,
  from: MoleculeProjectedAtom,
  to: MoleculeProjectedAtom,
  showBondOrders: boolean,
  bondDrawingMode: MoleculeBondDrawingMode,
  representation: MoleculeRepresentationMode,
  depthRange?: MoleculeDepthRange,
  depthCueStrength = 1,
  animation?: MoleculeBondEndpointAnimation | null,
  bondThicknessScale = 1,
  endpointTrimScaleOverride: number | null = null
): ReactNode[] {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy) || 1;
  const ux = dx / length;
  const uy = dy / length;
  const nx = -dy / length;
  const ny = dx / length;
  const bondClass = moleculeBondClass(bond);
  const displayScale = ((from.displayScale ?? 1) + (to.displayScale ?? 1)) / 2;
  const offsets = moleculeBondSegmentOffsets(bond, showBondOrders, bondDrawingMode, representation).map(offset => offset * displayScale);
  const depthFraction = depthRange
    ? clamp((((from.depth + to.depth) / 2) - depthRange.min) / depthRange.span, 0, 1)
    : 1;
  const isSchematic = representation === "schematic";
  const depthOpacity = isSchematic ? 1 : Number(clamp(0.96 - (1 - depthFraction) * 0.18 * depthCueStrength, 0.64, 1).toFixed(3));
  const depthWidthScale = isSchematic || from.displayScale !== undefined ? 1 : 0.78 + Math.pow(depthFraction, 0.75) * 0.30;
  const thicknessScale = clamp(Number(bondThicknessScale) || 1, 0.55, 2.4);
  const strokeWidth = moleculeBondWidth(showBondOrders && bondDrawingMode === "clean" ? bond.bondOrder : null, representation) * depthWidthScale * thicknessScale * displayScale;
  const style: CSSProperties = {
    opacity: representation === "spacefill" ? Math.min(depthOpacity, 0.42) : depthOpacity
  };
  return offsets.map((offset, index) => {
    const aromaticOffset = showBondOrders && bondDrawingMode === "multiplicity" && bondClass === "aromatic" && index === 1;
    const visibleStrokeWidth = aromaticOffset ? Math.max(1.2 * displayScale, strokeWidth * 0.56) : strokeWidth;
    const maxEndpointTrim = Math.max(0, length / 2 - visibleStrokeWidth * 0.35);
    const endpointTrimScale = endpointTrimScaleOverride ?? (representation === "schematic" ? 0.58 : representation === "spacefill" ? 0.92 : 0.78);
    const fromTrim = clamp(from.radius * endpointTrimScale, 0, maxEndpointTrim);
    const toTrim = clamp(to.radius * endpointTrimScale, 0, maxEndpointTrim);
    const x1 = from.x + ux * fromTrim + nx * offset;
    const y1 = from.y + uy * fromTrim + ny * offset;
    const x2 = to.x - ux * toTrim + nx * offset;
    const y2 = to.y - uy * toTrim + ny * offset;
    const shadowShift = (0.9 + depthFraction * 0.8) * displayScale;
    const highlightShift = Math.max(0.55 * displayScale, visibleStrokeWidth * 0.18);
    const highlightWidth = Math.max(0.85 * displayScale, visibleStrokeWidth * 0.22);
    return (
      <g key={`${bond.from.row}-${bond.to.row}-${index}`} className="molecule-bond-depth-group">
        {!animation && !isSchematic && (
          <line
            x1={x1 + shadowShift}
            y1={y1 + shadowShift}
            x2={x2 + shadowShift}
            y2={y2 + shadowShift}
            className="molecule-bond-depth-shadow"
            strokeWidth={visibleStrokeWidth + 2.4 * displayScale}
            opacity={Number(clamp(0.10 + depthFraction * 0.10, 0.08, 0.20).toFixed(3))}
          />
        )}
        {!animation && (
          <line
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            className="molecule-bond-halo"
            strokeWidth={visibleStrokeWidth + 2.4 * displayScale}
            opacity={Number(clamp(0.10 + depthFraction * 0.12, 0.08, 0.24).toFixed(3))}
          />
        )}
        <line
          x1={x1}
          y1={y1}
          x2={x2}
          y2={y2}
          className={`molecule-bond molecule-bond-${bond.source} molecule-bond-order-${bondClass}${aromaticOffset ? " aromatic-offset" : ""}`}
          strokeWidth={visibleStrokeWidth}
          style={style}
        >
          {renderBondEndpointAnimation(x1, y1, x2, y2, animation)}
        </line>
        {!animation && !isSchematic && (
          <line
            x1={x1 - nx * highlightShift}
            y1={y1 - ny * highlightShift}
            x2={x2 - nx * highlightShift}
            y2={y2 - ny * highlightShift}
            className="molecule-bond-highlight"
            strokeWidth={highlightWidth}
            opacity={Number(clamp(0.10 + depthFraction * 0.14, 0.08, 0.26).toFixed(3))}
          />
        )}
      </g>
    );
  });
}

function renderBondEndpointAnimation(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  animation?: MoleculeBondEndpointAnimation | null
) {
  if (!animation) {
    return null;
  }
  return (
    <>
      <animate attributeName="x1" values={animationValues(x1, animation.fromDx)} dur={animation.duration} repeatCount="indefinite" />
      <animate attributeName="y1" values={animationValues(y1, animation.fromDy)} dur={animation.duration} repeatCount="indefinite" />
      <animate attributeName="x2" values={animationValues(x2, animation.toDx)} dur={animation.duration} repeatCount="indefinite" />
      <animate attributeName="y2" values={animationValues(y2, animation.toDy)} dur={animation.duration} repeatCount="indefinite" />
    </>
  );
}

function animationValues(value: number, delta: number) {
  return `${value.toFixed(3)};${(value + delta).toFixed(3)};${(value - delta).toFixed(3)};${value.toFixed(3)}`;
}

export function moleculeInteractionWidth(interaction: GeometryInteraction) {
  return 1.3 + interaction.strength * 2.2;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
