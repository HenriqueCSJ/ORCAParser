import { useMemo } from "react";
import type { GeometryAtom, GeometryBond, MoleculeProjectedAtom } from "../workbenchDomain";
import { MoleculeProjectedGeometryLayer } from "./MoleculeProjectedGeometryLayer";

/** Independent structures in a single viewer, sharing one camera and fit. */
export type MoleculeStructureLayer = {
  key: string;
  label: string;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  color: string;
  opacity: number;
  visible?: boolean;
  emphasized?: boolean;
};

export type ProjectedMoleculeStructureLayer = MoleculeStructureLayer & {
  projected: MoleculeProjectedAtom[];
};

export function MoleculeStructureLayers({ layers, width, height, showBonds, showLabels }: {
  layers: ProjectedMoleculeStructureLayer[];
  width: number;
  height: number;
  showBonds: boolean;
  showLabels: boolean;
}) {
  return <g className="molecule-structure-layers" data-shared-molecule-source="orca-workbench-molecule-viewer">
    {layers.map(layer => <StructureLayer key={layer.key} layer={layer} width={width} height={height} showBonds={showBonds} showLabels={showLabels} />)}
  </g>;
}

function StructureLayer({ layer, width, height, showBonds, showLabels }: {
  layer: ProjectedMoleculeStructureLayer; width: number; height: number; showBonds: boolean; showLabels: boolean;
}) {
  const appearance = useMemo(() => (point: MoleculeProjectedAtom) => ({
    glyph: "circle" as const,
    radius: layer.emphasized ? 5.8 : 4.6,
    fill: layer.color,
    stroke: layer.color,
    strokeWidth: 1.8,
    fillOpacity: layer.emphasized ? .28 : .16,
    title: `${layer.label}: ${point.atom.symbol}${point.atom.row} (${point.atom.xAng.toFixed(3)}, ${point.atom.yAng.toFixed(3)}, ${point.atom.zAng.toFixed(3)}) Å`,
    dataAttributes: { "data-atom-row": point.atom.row },
    ...(showLabels ? { label: { text: `${point.atom.symbol}${point.atom.row}`, mode: "offset" as const, dx: 8, dy: -8 } } : {})
  }), [layer.emphasized, layer.label, layer.color, showLabels]);
  return <g className="molecule-structure-layer" data-structure-key={layer.key} data-structure-label={layer.label} opacity={layer.opacity} strokeLinecap="round">
    <MoleculeProjectedGeometryLayer projected={layer.projected} bonds={showBonds ? layer.bonds : []}
      width={width} height={height} atomAppearance={appearance}
      bondAppearance={{ glyph: "line", stroke: layer.color, strokeWidth: 2.4 }} />
  </g>;
}
