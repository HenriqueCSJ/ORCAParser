import { useMemo, useState } from "react";
import type { TableDataset } from "../workbenchModules/types";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";

// Coordinate availability is distinct from association with a property block.
export function useGeometrySource(tables: TableDataset[]) {
  const candidates = useMemo(() => tables.filter(isGeometryTable), [tables]);
  const [selectedId, select] = useState<string | null>(null);
  const table = candidates.find(candidate => candidate.id === selectedId)
    ?? (selectedId === null && candidates.length === 1 ? candidates[0] : null);
  const atoms = useMemo(() => table ? extractGeometryAtoms(table) : [], [table]);
  return { candidates, table, atoms, select };
}

export function GeometrySourceSelector({ source, label = "Analysis coordinates" }: {
  source: ReturnType<typeof useGeometrySource>;
  label?: string;
}) {
  return <div className="scientific-toolbar">
    <label>Coordinates <select aria-label={label} value={source.table?.id ?? ""} onChange={event => source.select(event.target.value)}>
      <option value="">Choose coordinates</option>
      {source.candidates.map(table => <option key={table.id} value={table.id}>{table.title}</option>)}
    </select></label>
    <span className="quiet-text">{source.table ? `${source.table.path} · property/geometry association unverified` : source.candidates.length ? "Select the coordinates for this analysis." : "No coordinate table is available."}</span>
  </div>;
}
