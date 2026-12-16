import { useEffect, useMemo, useState } from "react";
import type { BondOrderSource } from "../workbenchDomain";
import { downloadCsv } from "./workbenchShared";
import { bondMatrixAxes, bondMatrixCells, bondMatrixExport } from "./bondMatrixModel";
import { PropertyMatrix } from "./PropertyMatrix";
import { matrixCellColor, matrixColorScale, matrixReadoutValue } from "./propertyMatrixModel";

export function BondOrderMatrix({ source, sources, cutoff, selectedPairKey, onPairSelect, onInspect, onSourceChange }: {
  source: BondOrderSource; sources: BondOrderSource[]; cutoff: number; selectedPairKey: string;
  onPairSelect: (from: number, to: number) => void; onInspect: () => void; onSourceChange: (key: string) => void;
}) {
  const axes = useMemo(() => bondMatrixAxes(sources), [sources]);
  const cell = useMemo(() => bondMatrixCells(source.rows), [source]);
  const bySource = useMemo(() => sources.map(item => ({ source: item, cell: bondMatrixCells(item.rows) })), [sources]);
  const [preview, setPreview] = useState<[number, number] | null>(null);
  const [cellSize, setCellSize] = useState(44);
  const [showValues, setShowValues] = useState(true);
  const [sharedScale, setSharedScale] = useState(true);
  const [windowSize, setWindowSize] = useState(64);
  const [rowPage, setRowPage] = useState(0), [columnPage, setColumnPage] = useState(0);
  const [jumpAtom, setJumpAtom] = useState<number | null>(null);
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (!expanded) return;
    const escape = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") setExpanded(false); };
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [expanded]);
  const visibleAxes = axes.filter(axis => !filter.trim() || axis.label.toLowerCase().includes(filter.trim().toLowerCase()));
  const pageCount = Math.max(1, Math.ceil(visibleAxes.length / windowSize));
  const rowStart = Math.min(rowPage, pageCount - 1) * windowSize;
  const columnStart = Math.min(columnPage, pageCount - 1) * windowSize;
  const scale = useMemo(() => matrixColorScale((sharedScale ? sources : [source]).flatMap(item => item.rows.map(row => row.value))), [sources, source, sharedScale]);
  const pair = preview ?? (selectedPairKey ? selectedPairKey.split(":").map(Number) as [number, number] : null);
  const labels = new Map(axes.map(axis => [axis.id, axis.label]));
  const pairLabel = pair ? `${labels.get(pair[0])} – ${labels.get(pair[1])}` : "Inspect an atom pair";
  const current = pair ? cell(...pair) : null;
  const currentText = !current ? "Hover or focus a cell to read it. Click or press Enter to keep the pair selected."
    : current.status === "diagonal" ? "Same atom — diagonal is not a bond order."
    : current.status === "conflict" ? "Conflicting values in this source; inspect the source records."
    : current.value === null ? "Not reported in this source."
    : `${source.shortLabel}: ${matrixReadoutValue(current.value)}${Math.abs(current.value) < cutoff ? " · below the display cutoff" : ""}`;
  const exportRows = () => bondMatrixExport(source, axes, cutoff);
  const ticks = scale.signed ? [scale.min, 0, scale.max] : [0, scale.max / 2, scale.max];
  const stops = Array.from({ length: 11 }, (_, i) => matrixCellColor(scale.min + (scale.max - scale.min) * i / 10, scale).background);
  function jumpToAtom(value: string) {
    if (!value) return;
    const id = Number(value), position = visibleAxes.findIndex(axis => axis.id === id);
    if (position < 0) return;
    setRowPage(Math.floor(position / windowSize)); setColumnPage(Math.floor(position / windowSize)); setJumpAtom(id);
  }
  return <section className={`bond-order-matrix-panel${expanded ? " matrix-expanded" : ""}`} aria-label="Interactive bond-order matrix">
    <div className="bond-matrix-heading"><div><h3>Bond-order matrix</h3><span>{source.label} · dimensionless</span></div>
      {expanded && <label>Definition<select aria-label="Expanded matrix definition" value={source.key} onChange={event => onSourceChange(event.target.value)}>{sources.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}</select></label>}
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? "Close expanded matrix" : "Expand matrix"}</button>
      <button type="button" onClick={() => downloadCsv("orca-bond-order-matrix.csv", exportRows(), ["source", "atom_i", "atom_j", "orca_index_i", "orca_index_j", "bond_order", "above_cutoff", "provenance"])}>Export all reported pairs</button>
    </div>
    <div className="bond-matrix-tools" role="group" aria-label="Matrix controls">
      <label>Find atoms<input aria-label="Filter matrix atoms" value={filter} placeholder="e.g. -C or 16-S" onChange={event => { setFilter(event.target.value); setRowPage(0); setColumnPage(0); }} /></label>
      <label>Go to atom<select aria-label="Go to matrix atom" value="" onChange={event => jumpToAtom(event.target.value)}><option value="">Choose atom</option>{visibleAxes.map(axis => <option key={axis.id} value={axis.id}>{axis.label}</option>)}</select></label>
      <label>Cell size<select aria-label="Matrix cell size" value={cellSize} onChange={event => { setCellSize(Number(event.target.value)); if (Number(event.target.value) === 32) setShowValues(false); }}><option value={32}>Compact</option><option value={44}>Standard</option><option value={60}>Large</option></select></label>
      <label className="matrix-check"><input type="checkbox" checked={showValues} onChange={event => setShowValues(event.target.checked)} />Values</label>
      <label className="matrix-check"><input type="checkbox" checked={sharedScale} onChange={event => setSharedScale(event.target.checked)} />Same scale across definitions</label>
    </div>
    <div className="bond-matrix-legend"><span>Bond order</span><div className="matrix-color-key"><div style={{ background: `linear-gradient(to right, ${stops.join(", ")})` }} /><div>{ticks.map((tick, index) => <span key={index}>{Number(tick.toPrecision(3))}</span>)}</div></div><span>· not reported</span><span>— diagonal</span><span>Muted values: |BO| &lt; {cutoff}</span></div>
    <div className="matrix-pair-readout" aria-label="Matrix pair readout"><strong>{pairLabel}</strong><span>{currentText}</span>
      {pair && pair[0] !== pair[1] && <div className="matrix-pair-definitions">{bySource.map(item => {
        const datum = item.cell(...pair);
        return <span key={item.source.key} title={item.source.provenance} className={item.source.key === source.key ? "current" : ""}><b>{item.source.shortLabel}</b> {datum.status === "conflict" ? "conflicting" : datum.value === null ? "not reported" : matrixReadoutValue(datum.value)}</span>;
      })}</div>}
      {selectedPairKey && <button type="button" onClick={() => { setExpanded(false); onInspect(); }}>Inspect selected pair in molecule</button>}
    </div>
    {visibleAxes.length ? <PropertyMatrix rows={visibleAxes.slice(rowStart, rowStart + windowSize)} columns={visibleAxes.slice(columnStart, columnStart + windowSize)}
      cell={cell} scale={scale} cutoff={cutoff} selectedPairKey={selectedPairKey} onSelect={(from, to) => { onPairSelect(from, to); setPreview([from, to]); }}
      onPreview={setPreview} cellSize={cellSize} showValues={showValues} label={`${source.shortLabel} bond orders, ORCA atom indices`} focusAtomId={jumpAtom} />
      : <p className="quiet-text">No atom labels match this filter.</p>}
    <div className="matrix-navigation"><span>{visibleAxes.length} of {axes.length} source atoms · ORCA indices start at 0 · ? means element unreported or conflicting</span>
      {axes.length > 32 && <label>Atoms per window<select aria-label="Matrix atoms per window" value={windowSize} onChange={event => { setWindowSize(Number(event.target.value)); setRowPage(0); setColumnPage(0); }}><option value={32}>32</option><option value={64}>64</option><option value={128}>128</option></select></label>}
      {pageCount > 1 && ([['Rows',rowPage,setRowPage],['Columns',columnPage,setColumnPage]] as const).map(([name,page,setPage]) => <label key={name}>{name}<select aria-label={`Matrix ${name.toLowerCase()} window`} value={Math.min(page,pageCount-1)} onChange={event => setPage(Number(event.target.value))}>{Array.from({length:pageCount},(_,i)=><option key={i} value={i}>{visibleAxes[i*windowSize]?.label} – {visibleAxes[Math.min((i+1)*windowSize,visibleAxes.length)-1]?.label}</option>)}</select></label>)}
    </div>
    <p className="matrix-help">Arrow keys move between cells; Enter selects. Cells show 3 significant digits; the readout shows up to 12. Exports retain parsed precision. All reported values remain inspectable, including zero and values below cutoff. Different definitions and printed blocks are kept separate.</p>
    <details className="matrix-source-note"><summary>Source and atom numbering</summary><p>{source.provenance}. ORCA uses zero-based atom indices; NBO indices are converted once. Hover a definition in the pair readout for its source block.</p></details>
  </section>;
}
