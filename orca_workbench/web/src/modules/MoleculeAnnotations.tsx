import type { MoleculeProjectedAtom } from "../workbenchDomain";

// Domain modules supply atom identities; the shared viewer owns projection,
// camera transforms, hidden atoms and inclusion in its SVG/PNG exports.
export type MoleculeAnnotation = {
  id: string;
  atomRows: number[];
  color: string;
  label?: string;
  description: string;
  dashed?: boolean;
  strokeWidth?: number;
  radiusOffset?: number;
};

export function MoleculeAnnotations({ annotations, projected }: {
  annotations: MoleculeAnnotation[];
  projected: MoleculeProjectedAtom[];
}) {
  const byRow = new Map(projected.map(point => [point.atom.row, point]));
  return <g className="molecule-annotations" pointerEvents="none">
    {annotations.map(annotation => {
      const points = annotation.atomRows.map(row => byRow.get(row));
      if (!points.length || points.length > 2 || points.some(point => !point)) return null;
      const first = points[0]!;
      const second = points[1];
      const x = second ? (first.x + second.x) / 2 : first.x;
      const y = second ? (first.y + second.y) / 2 : first.y - first.radius - (annotation.radiusOffset ?? 8);
      return <g key={annotation.id} data-annotation-id={annotation.id}
        data-atom-rows={annotation.atomRows.join(",")} className={`molecule-annotation ${second ? "molecule-pair-annotation" : "molecule-atom-annotation"}`}>
        <title>{annotation.description}</title>
        {second ? <line x1={first.x} y1={first.y} x2={second.x} y2={second.y}
          stroke={annotation.color} strokeWidth={annotation.strokeWidth ?? 3}
          strokeDasharray={annotation.dashed ? "7 5" : undefined} opacity="0.75" />
          : <circle cx={first.x} cy={first.y} r={first.radius + (annotation.radiusOffset ?? 8)}
            fill="none" stroke={annotation.color} strokeWidth={annotation.strokeWidth ?? 2}
            strokeDasharray={annotation.dashed ? "4 4" : undefined} />}
        {annotation.label && <text x={x} y={y - 7} textAnchor="middle" fontSize="12"
          fill={annotation.color} stroke="white" strokeWidth="3" paintOrder="stroke fill">{annotation.label}</text>}
      </g>;
    })}
  </g>;
}
