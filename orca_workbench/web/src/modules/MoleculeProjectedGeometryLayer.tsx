import { useMemo } from "react";
import { DEFAULT_MOLECULE_ROTATION } from "../workbenchDomain";
import type { GeometryAtom, GeometryBond, MoleculeProjectedAtom, MoleculeProjection, MoleculeRepresentationMode } from "../workbenchDomain";
import { elementColor, elementStroke } from "./moleculeElementPalettes";
import { moleculeLabelLeader } from "./moleculeLabelLayout";
import { MoleculeAtomSurface, moleculeDepthRange, renderMoleculeBondSegments } from "./moleculeRenderPrimitives";
import { projectMoleculeAtoms } from "./moleculeSceneProjection";
import { moleculeBondClass } from "./moleculeViewerModel";
import type { MoleculeLabelPlacement } from "./moleculeViewerModel";

export type MoleculeProjectedAtomAppearance = {
  glyph?: "surface" | "skeletal" | "circle";
  radius?: number;
  fill?: string;
  stroke?: string;
  strokeWidth?: number;
  fillOpacity?: number;
  className?: string;
  title?: string;
  selected?: boolean;
  emphasized?: boolean;
  outerRadius?: number;
  outerStroke?: string;
  outerStrokeWidth?: number;
  halo?: { radius: number; opacity: number; className?: string; fill?: string };
  label?: { text: string; placement?: MoleculeLabelPlacement; mode?: "boxed" | "offset"; dx?: number; dy?: number; leaderRadius?: number };
  dataAttributes?: Record<`data-${string}`, string | number | undefined>;
};

export type MoleculeProjectedBondAppearance = {
  glyph?: "molecular" | "line";
  stroke?: string;
  strokeWidth?: number;
  opacity?: number;
  inferredDashArray?: string;
  underlay?: { stroke: string; strokeWidth: number; opacity?: number };
  showBondOrders?: boolean;
  depthCueStrength?: number;
  thicknessScale?: number;
  endpointTrimScale?: number | null;
};

export type MoleculeProjectedGeometryLayerProps = {
  projected: MoleculeProjectedAtom[];
  bonds: GeometryBond[];
  width: number;
  height: number;
  representation?: MoleculeRepresentationMode;
  atomAppearance?: (point: MoleculeProjectedAtom) => MoleculeProjectedAtomAppearance;
  bondAppearance?: MoleculeProjectedBondAppearance;
  className?: string;
  atomsClassName?: string;
  bondsClassName?: string;
  opacity?: number;
  atomDepthCueStrength?: number;
  onAtomClick?: (point: MoleculeProjectedAtom) => void;
};

/** Static camera adapter for plotted molecular geometry and imported 2D layouts. */
export function projectMoleculeDrawingAtoms(atoms: GeometryAtom[], projection: MoleculeProjection, width: number, height: number) {
  return projectMoleculeAtoms(atoms, projection, width, height, DEFAULT_MOLECULE_ROTATION, "ball-stick", 1, null, "auto");
}

/**
 * Molecular geometry embedded in a caller-owned coordinate system. The caller
 * owns field samples, plane filtering and annotation semantics; this engine
 * layer owns atom/bond glyphs, painter ordering and molecular label drawing.
 */
export function MoleculeProjectedGeometryLayer({
  projected, bonds, width, height, representation = "ball-stick", atomAppearance,
  bondAppearance = {}, className, atomsClassName, bondsClassName, opacity,
  atomDepthCueStrength = 1, onAtomClick
}: MoleculeProjectedGeometryLayerProps) {
  const { sortedBonds, sortedAtoms, depthRange } = useMemo(() => {
    const byRow = new Map(projected.map(point => [point.atom.row, point]));
    return {
      sortedBonds: bonds.flatMap(bond => {
        const from = byRow.get(bond.from.row), to = byRow.get(bond.to.row);
        return from && to ? [{ bond, from, to }] : [];
      }).sort((a, b) => a.from.depth + a.to.depth - b.from.depth - b.to.depth),
      sortedAtoms: projected.slice().sort((a, b) => a.depth - b.depth),
      depthRange: moleculeDepthRange(projected)
    };
  }, [projected, bonds]);
  return (
    <g className={className} opacity={opacity} data-molecule-engine-layer="projected-geometry">
      <g className={bondsClassName}>
        {sortedBonds.map(({ bond, from, to }) => (
          <g key={`${bond.from.row}-${bond.to.row}`} className={`molecule-bond-group molecule-bond-class-${moleculeBondClass(bond)}`}>
            {bondAppearance.glyph === "line" ? <>
              {bondAppearance.underlay && <line x1={from.x} y1={from.y} x2={to.x} y2={to.y}
                stroke={bondAppearance.underlay.stroke} strokeWidth={bondAppearance.underlay.strokeWidth} strokeOpacity={bondAppearance.underlay.opacity} />}
              <line x1={from.x} y1={from.y} x2={to.x} y2={to.y} stroke={bondAppearance.stroke ?? "#536779"}
                strokeWidth={bondAppearance.strokeWidth ?? 1.2} opacity={bondAppearance.opacity}
                strokeDasharray={bond.source === "inferred" ? bondAppearance.inferredDashArray : undefined} />
            </> : renderMoleculeBondSegments(bond, from, to, bondAppearance.showBondOrders ?? true, "multiplicity", representation,
              depthRange, bondAppearance.depthCueStrength ?? 1, null, bondAppearance.thicknessScale ?? 1, bondAppearance.endpointTrimScale ?? null)}
          </g>
        ))}
      </g>
      <g className={atomsClassName}>
        {sortedAtoms.map(point => {
          const appearance = atomAppearance?.(point) ?? {};
          const adjusted = appearance.radius === undefined ? point : { ...point, radius: appearance.radius };
          const fill = appearance.fill ?? elementColor(point.atom.symbol), stroke = appearance.stroke ?? elementStroke(point.atom.symbol);
          const placement = appearance.label?.placement;
          const leaderPoint = appearance.label?.leaderRadius === undefined ? adjusted : { ...point, radius: appearance.label.leaderRadius };
          const leader = placement ? moleculeLabelLeader(leaderPoint, placement, "property") : null;
          return (
            <g key={point.atom.row} className={appearance.className} {...appearance.dataAttributes}
              onClick={onAtomClick ? () => onAtomClick(point) : undefined}>
              {appearance.halo && <circle className={appearance.halo.className} cx={point.x} cy={point.y}
                r={appearance.halo.radius} opacity={appearance.halo.opacity} fill={appearance.halo.fill} />}
              {appearance.glyph === "skeletal" ? <MoleculeSkeletalAtomGlyph point={adjusted} selected={appearance.selected ?? false} emphasized={appearance.emphasized ?? false} />
                : appearance.glyph === "circle" ? <>
                  <circle cx={point.x} cy={point.y} r={adjusted.radius} fill={fill} stroke={stroke}
                    strokeWidth={appearance.strokeWidth} fillOpacity={appearance.fillOpacity} />
                  {appearance.outerRadius !== undefined && <circle cx={point.x} cy={point.y} r={appearance.outerRadius}
                    fill="none" stroke={appearance.outerStroke} strokeWidth={appearance.outerStrokeWidth} />}
                </> : <MoleculeAtomSurface point={adjusted} fill={fill} stroke={stroke} projectedDepthRange={depthRange}
                  depthCueStrength={atomDepthCueStrength} representation={representation} />}
              {appearance.label && (appearance.label.mode === "boxed" && placement ? <>
                {leader && <line className="population-field-label-leader" x1={leader.x1} y1={leader.y1} x2={leader.x2} y2={leader.y2} />}
                <MoleculeProjectedAtomLabel width={width} height={height} label={appearance.label.text} placement={placement} />
              </> : <text x={point.x + (appearance.label.dx ?? 7)} y={point.y + (appearance.label.dy ?? -6)} fontSize="10.5"
                fill="#172638" stroke="#ffffff" strokeWidth="3" paintOrder="stroke" strokeLinejoin="round">{appearance.label.text}</text>)}
              {appearance.title && <title>{appearance.title}</title>}
            </g>
          );
        })}
      </g>
    </g>
  );
}

function MoleculeSkeletalAtomGlyph({ point, selected, emphasized }: { point: MoleculeProjectedAtom; selected: boolean; emphasized: boolean }) {
  const symbol = point.atom.symbol;
  const showSymbol = symbol !== "C" && (symbol !== "H" || emphasized || selected);
  return <>
    <circle className="population-skeletal-atom-hit" cx={point.x} cy={point.y} r={Math.max(12, point.radius + 5)} />
    {selected && <circle className="population-skeletal-atom-selected" cx={point.x} cy={point.y} r={Math.max(9, point.radius + 4)} />}
    {showSymbol ? <text className={`population-skeletal-atom-symbol element-${symbol.toLowerCase()}`} x={point.x} y={point.y + 4} textAnchor="middle">{symbol}</text>
      : emphasized ? <circle className="population-skeletal-atom-dot" cx={point.x} cy={point.y} r={3} /> : null}
  </>;
}

function MoleculeProjectedAtomLabel({ width, height, label, placement }: { width: number; height: number; label: string; placement: MoleculeLabelPlacement }) {
  const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));
  const labelWidth = clamp(label.length * 7.6 + 14, 72, 144), labelHeight = 22, inset = 7;
  const rectX = placement.anchor === "middle" ? clamp(placement.x - labelWidth / 2, 6, width - labelWidth - 6)
    : placement.anchor === "end" ? clamp(placement.x - labelWidth + inset, 6, width - labelWidth - 6)
      : clamp(placement.x - inset, 6, width - labelWidth - 6);
  const rectY = clamp(placement.y - 16, 6, height - labelHeight - 6);
  const textX = placement.anchor === "middle" ? rectX + labelWidth / 2 : placement.anchor === "end" ? rectX + labelWidth - inset : rectX + inset;
  return <g className="population-field-label-group" aria-hidden="true">
    <rect className="population-field-label-backplate" x={rectX} y={rectY} width={labelWidth} height={labelHeight} rx={5} />
    <text x={textX} y={rectY + 15} textAnchor={placement.anchor} className="population-field-label-halo">{label}</text>
    <text x={textX} y={rectY + 15} textAnchor={placement.anchor} className="population-field-label">{label}</text>
  </g>;
}
