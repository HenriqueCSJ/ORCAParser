import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { matrixCellColor, matrixDisplayValue, matrixPairKey, type MatrixColorScale, type PropertyMatrixAxis, type PropertyMatrixCell } from "./propertyMatrixModel";

/** Reusable, keyboard-operable property matrix. Scientific identity and values are supplied by the owner. */
export function PropertyMatrix({ rows, columns, cell, scale, cutoff, selectedPairKey, onSelect, onPreview, cellSize, showValues, label, focusAtomId }: {
  rows: PropertyMatrixAxis[]; columns: PropertyMatrixAxis[];
  cell: (from: number, to: number) => PropertyMatrixCell;
  scale: MatrixColorScale; cutoff: number; selectedPairKey: string;
  onSelect: (from: number, to: number) => void;
  onPreview: (pair: [number, number] | null) => void;
  cellSize: number; showValues: boolean; label: string; focusAtomId?: number | null;
}) {
  const tableRef = useRef<HTMLTableElement>(null);
  const [focusCell, setFocusCell] = useState<[number, number]>([0, 0]);
  const [hovered, setHovered] = useState<[number, number] | null>(null);
  useEffect(() => {
    if (focusAtomId === null || focusAtomId === undefined) return;
    tableRef.current?.querySelector<HTMLButtonElement>(`[data-from="${focusAtomId}"][data-to="${focusAtomId}"]`)?.focus();
  }, [focusAtomId]);
  const active = hovered ?? (selectedPairKey ? selectedPairKey.split(":").map(Number) : null);
  function navigate(event: KeyboardEvent<HTMLButtonElement>, row: number, column: number) {
    let nextRow = row, nextColumn = column;
    if (event.key === "ArrowRight") nextColumn++;
    else if (event.key === "ArrowLeft") nextColumn--;
    else if (event.key === "ArrowDown") nextRow++;
    else if (event.key === "ArrowUp") nextRow--;
    else if (event.key === "Home") { nextColumn = 0; if (event.ctrlKey) nextRow = 0; }
    else if (event.key === "End") { nextColumn = columns.length - 1; if (event.ctrlKey) nextRow = rows.length - 1; }
    else return;
    event.preventDefault();
    nextRow = Math.max(0, Math.min(rows.length - 1, nextRow));
    nextColumn = Math.max(0, Math.min(columns.length - 1, nextColumn));
    setFocusCell([nextRow, nextColumn]);
    tableRef.current?.querySelector<HTMLButtonElement>(`[data-matrix-row="${nextRow}"][data-matrix-column="${nextColumn}"]`)?.focus();
  }
  const tabRow = Math.min(focusCell[0], rows.length - 1), tabColumn = Math.min(focusCell[1], columns.length - 1);
  return <div className="property-matrix-scroll" onMouseLeave={() => { setHovered(null); onPreview(null); }} onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) { setHovered(null); onPreview(null); } }}>
    <table ref={tableRef} className="property-matrix" aria-label={label} style={{ "--matrix-cell-size": `${cellSize}px` } as CSSProperties}>
      <thead><tr><th scope="col" className="property-matrix-corner">ORCA</th>{columns.map(axis => <th scope="col" key={axis.id} className={active?.includes(axis.id) ? "axis-active" : ""}>{axis.label}</th>)}</tr></thead>
      <tbody>{rows.map((row, r) => <tr key={row.id}><th scope="row" className={active?.includes(row.id) ? "axis-active" : ""}>{row.label}</th>{columns.map((column, c) => {
        const data = cell(row.id, column.id);
        const belowCutoff = data.status === "reported" && data.value !== null && Math.abs(data.value) < cutoff;
        const selected = row.id !== column.id && matrixPairKey(row.id, column.id) === selectedPairKey;
        const paint = data.value !== null && !belowCutoff ? matrixCellColor(data.value, scale) : { background: "#f7f8fa", color: "#475569" };
        const status = data.status === "diagonal" ? "same atom; not a bond" : data.status === "conflict" ? "conflicting source values" : data.value === null ? "not reported" : `${data.value}${belowCutoff ? "; below cutoff" : ""}`;
        return <td key={column.id}><button type="button" data-matrix-row={r} data-matrix-column={c} data-from={row.id} data-to={column.id}
          className={`property-matrix-cell ${data.status}${belowCutoff ? " below-cutoff" : ""}${selected ? " selected" : ""}`}
          style={data.status === "diagonal" ? undefined : paint} aria-label={`${row.label} – ${column.label}: ${status}`} aria-pressed={selected}
          title={`${row.label} – ${column.label}: ${status}`} tabIndex={r === tabRow && c === tabColumn ? 0 : -1}
          onPointerMove={() => { setHovered([row.id, column.id]); onPreview([row.id, column.id]); }}
          onFocus={() => { setFocusCell([r, c]); setHovered([row.id, column.id]); onPreview([row.id, column.id]); }}
          onKeyDown={event => navigate(event, r, c)} onClick={() => { if (row.id !== column.id) onSelect(row.id, column.id); }}>
          {data.status === "diagonal" ? "—" : data.status === "conflict" ? "!" : data.value === null ? "·" : showValues ? matrixDisplayValue(data.value) : ""}
        </button></td>;
      })}</tr>)}</tbody>
    </table>
  </div>;
}
