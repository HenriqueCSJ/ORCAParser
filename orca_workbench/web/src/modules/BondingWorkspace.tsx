import { useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import type { BondOrderDefinitionSensitivityRow, BondOrderPoint, BondOrderSource, BondingGateTone, GeometryAtom, MoleculeProjection } from "../workbenchDomain";
import { inferDisplayGeometryBonds } from "./moleculeConnectivity";
import { MoleculeViewer } from "./MoleculeViewer";
import { buildGeometryBondsFromBondOrderSource } from "./MoleculeGeometryBonds";
import { buildBondOrderSources } from "./bondOrderSources";
import { BondOrderMatrix } from "./BondOrderMatrix";
export { buildBondOrderSources } from "./bondOrderSources";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, TablePreview } from "./ModulePanels";
import { useGeometrySource } from "./GeometrySourceSelection";
import { clamp, downloadCsv, firstNumber, formatNullableNumber, getArray, getRecord, isPlainObject, parseFiniteNumberInput, shortValue } from "./workbenchShared";
import { formatAngstrom } from "./workbenchUnits";
import { pearsonCorrelation, rankValues } from "./workbenchStats";
import { getNboObject, isBondOrderTable } from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";

export function BondingWorkspace({ properties, visibleKeys, tables }: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const { candidates: geometryTables, table: geometryTable, atoms, select: setGeometryId } = useGeometrySource(tables);
  const sources = useMemo(() => buildBondOrderSources(properties, atoms), [atoms, properties]);
  const [sourceKey, setSourceKey] = useState("");
  const activeSource = sources.find(source => source.key === sourceKey) ?? sources[0] ?? null;
  const [thresholdText, setThresholdText] = useState("0.05");
  const threshold = clamp(parseFiniteNumberInput(thresholdText, 0.05), 0, 5);
  const [activeView, setActiveView] = useState<"inspect" | "matrix" | "compare" | "data">("inspect");
  const [selectedPairKey, setSelectedPairKey] = useState("");
  const selectedPair = activeSource?.rows.find(row => bondOrderPairKey(row) === selectedPairKey) ?? null;
  const rowsAboveThreshold = useMemo(() => activeSource?.rows.filter(row => Math.abs(row.value) >= threshold) ?? [], [activeSource, threshold]);
  const valenceRows = useMemo(() => buildBondValenceRows(properties), [properties]);
  const comparisons = useMemo(() => buildBondSourceComparisons(sources), [sources]);
  const sensitivityRows = useMemo(() => buildBondDefinitionSensitivityRows(sources, threshold), [sources, threshold]);
  const sourceRows = useMemo(() => activeSource ? bondOrderExportRows(activeSource.rows, geometryTable) : [], [activeSource, geometryTable]);
  const bondTables = tables.filter(isBondOrderTable);
  const selectPair = (fromRow: number, toRow: number) => setSelectedPairKey(`${Math.min(fromRow, toRow)}:${Math.max(fromRow, toRow)}`);
  if (!activeSource) return <DomainEmpty title="No bond-order payload was detected"
    body="The selected parser payload did not include Mayer, NBO Mayer-Mulliken, Wiberg, NBI, or LMO bond-order rows."
    fallback={properties ? <DomainWorkspace view="bonding" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null} />;

  return <div className="bonding-workspace">
    <div className="scientific-toolbar" role="group" aria-label="Bond inspection context">
      <label>Bond-order source <select aria-label="Bond analysis source" value={activeSource.key} onChange={event => setSourceKey(event.target.value)}>{sources.map(source => <option key={source.key} value={source.key}>{source.label}</option>)}</select></label>
      <label>Coordinates <select aria-label="Bond analysis geometry" value={geometryTable?.id ?? ""} onChange={event => setGeometryId(event.target.value)}><option value="">Choose coordinates</option>{geometryTables.map(table => <option key={table.id} value={table.id}>{table.title}</option>)}</select></label>
      <label>Cutoff |BO| <input aria-label="Bond analysis cutoff" value={thresholdText} inputMode="decimal" onChange={event => setThresholdText(event.target.value)} /></label>
      <span>{activeSource.rows.length} reported pairs · {rowsAboveThreshold.length} above cutoff</span>
    </div>
    {geometryTable && <p className="quiet-text">Coordinates: {geometryTable.path} · association with this bond-order block is unverified.</p>}
    <div className="scientific-tabs" role="tablist" aria-label="Bond analysis views">{([['inspect','Inspect pairs'],['matrix','Matrix'],['compare','Compare definitions'],['data','Source data']] as const).map(([id,label]) => <button type="button" key={id} role="tab" aria-selected={activeView === id} onClick={() => setActiveView(id)}>{label}</button>)}</div>
    {selectedPair && activeView !== "matrix" && <div className="scientific-toolbar" aria-label="Selected bond pair"><strong>{selectedPair.atomILabel}–{selectedPair.atomJLabel}</strong><span>{activeSource.shortLabel}: {formatNullableNumber(selectedPair.value, 6)}</span><span>{selectedPair.distanceAng === null ? "Distance unavailable" : formatAngstrom(selectedPair.distanceAng, 4)}</span><button type="button" onClick={() => downloadCsv("orca-selected-bond-pair.csv", bondOrderExportRows([selectedPair], geometryTable), BOND_ORDER_COLUMNS)}>Export selected pair</button><button type="button" onClick={() => setSelectedPairKey("")}>Clear pair</button></div>}
    <div hidden={activeView !== "inspect"}>
      <BondingNetworkPanel atoms={atoms} sources={sources} activeSource={activeSource} sourceKey={activeSource.key} thresholdText={thresholdText} threshold={threshold} onSourceKey={setSourceKey} onThresholdText={setThresholdText} geometryPath={geometryTable?.path ?? ""} geometryId={geometryTable?.id ?? "no-geometry"} selectedPair={selectedPair} onPairSelect={selectPair} />
      <TablePreview table={{ id: `bond-pairs-${activeSource.key}-${geometryTable?.id ?? 'none'}`, title: "Bond-order pairs", propertyKey: "bonding", path: activeSource.provenance, rows: sourceRows, columns: BOND_ORDER_COLUMNS }} maxRows={25}
        defaultColumns={["atom_i", "atom_j", "bond_order", "distance_A", "source"]}
        selectionLabel="Inspect pair" rowKey={row => String(row.pair_key)}
        onRowSelect={row => setSelectedPairKey(String(row.pair_key))} isRowSelected={row => row.pair_key === selectedPairKey} />
    </div>
    {activeView === "matrix" && <BondOrderMatrix source={activeSource} sources={sources} cutoff={threshold} onPairSelect={selectPair} selectedPairKey={selectedPairKey} onInspect={() => setActiveView("inspect")} onSourceChange={setSourceKey} />}
    {activeView === "compare" && <>
      <BondingComparisonPanel comparisons={comparisons} onPairSelect={selectPair} selectedPairKey={selectedPairKey} />
      <TablePreview table={{ id: "bond-definition-statistics", title: "Definition comparison statistics", propertyKey: "bonding", path: "definition_comparison", rows: sensitivityRows.map(row => ({ ...row })), columns: ["leftSource", "rightSource", "overlapPairs", "pearson", "spearman", "rmsDelta", "meanAbsDelta", "thresholdFlipCount", "signFlipCount"] }} maxRows={25} />
      <BondingValencePanel rows={valenceRows} />
    </>}
    {activeView === "data" && <>
      <BondingSourcePanel sources={sources} activeSource={activeSource} />
      <TablePreview table={{ id: `bond-source-${activeSource.key}`, title: `${activeSource.label} complete data`, propertyKey: "bonding", path: activeSource.provenance, rows: sourceRows, columns: BOND_ORDER_COLUMNS }} maxRows={25} />
      <BondingValencePanel rows={valenceRows} />
      {bondTables.map(table => <TablePreview key={table.id} table={table} maxRows={25} />)}
    </>}
  </div>;
}

const BOND_ORDER_COLUMNS = ["source", "atom_i", "atom_j", "bond_order", "distance_A", "detail", "provenance", "geometry_table_id", "geometry_path", "geometry_association"];

function BondingNetworkPanel({
  atoms, sources, activeSource, sourceKey, thresholdText, threshold, onSourceKey, onThresholdText,
  geometryId, geometryPath, selectedPair, onPairSelect
}: {
  atoms: GeometryAtom[];
  sources: BondOrderSource[];
  activeSource: BondOrderSource | null;
  sourceKey: string;
  thresholdText: string;
  threshold: number;
  onSourceKey: (key: string) => void;
  onThresholdText: (value: string) => void;
  geometryId: string;
  geometryPath: string;
  selectedPair: BondOrderPoint | null;
  onPairSelect: (fromRow: number, toRow: number) => void;
}) {
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showAtomLabels, setShowAtomLabels] = useState(false);
  const scaffold = useMemo(() => inferDisplayGeometryBonds(atoms), [atoms]);
  const sceneBonds = useMemo(() => activeSource
    ? buildGeometryBondsFromBondOrderSource(atoms, scaffold, activeSource, threshold) : scaffold,
    [activeSource, atoms, scaffold, threshold]);
  const pairMatchesGeometry = selectedPair && atoms.some(atom => atom.row === selectedPair.atomIRow && atom.symbol === selectedPair.atomISymbol)
    && atoms.some(atom => atom.row === selectedPair.atomJRow && atom.symbol === selectedPair.atomJSymbol);
  return <section className="bonding-molecular-inspector">
    {atoms.length ? <MoleculeViewer
      key={geometryId}
      job={null}
      geometrySource={{ table_id: geometryId, path: geometryPath, association: "unverified" }}
      atoms={atoms}
      bonds={sceneBonds}
      projection={projection}
      showLabels={showAtomLabels}
      bondOrderSources={sources}
      activeBondOrderSource={activeSource}
      activeBondOrderSourceKey={sourceKey}
      bondOrderCutoff={threshold}
      bondOrderCutoffText={thresholdText}
      dipole={null}
      initialShowBondOrderLabels={true}
      highlightedAtomRows={selectedPair && pairMatchesGeometry ? [selectedPair.atomIRow, selectedPair.atomJRow] : []}
      onBondSelect={onPairSelect}
      onProjectionChange={setProjection}
      onShowLabelsChange={setShowAtomLabels}
      onBondOrderSourceKeyChange={onSourceKey}
      onBondOrderCutoffTextChange={onThresholdText}
    /> : <div className="empty-state small">Select coordinates to inspect the bond-order data in the molecular viewer.</div>}
    <p className="quiet-text">{activeSource?.provenance}. Structural bonds follow the coordinate scaffold; the table retains all reported pairs, including off-scaffold interactions.</p>
  </section>;
}

function BondingSourcePanel({
  sources,
  activeSource
}: {
  sources: ReturnType<typeof buildBondOrderSources>;
  activeSource: ReturnType<typeof buildBondOrderSources>[number] | null;
}) {
  return (
    <section className="bonding-source-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Bond-order definitions</p>
          <h3>{sources.length} calculated bond-order source(s)</h3>
        </div>
        <span className="quiet-text">Keep Mayer, Wiberg, NBI, and LMO-derived orders distinct; their definitions and thresholds are not interchangeable.</span>
      </div>
      <div className="bonding-source-grid">
        {sources.map((source) => (
          <article className={`bonding-source-card ${activeSource?.key === source.key ? "selected" : ""}`} key={source.key}>
            <span>{source.shortLabel}</span>
            <strong>{source.rows.length} pair(s)</strong>
            <small>{source.provenance}</small>
            <em>{source.rows[0] ? `${source.rows[0].atomILabel}-${source.rows[0].atomJLabel} ${formatNullableNumber(source.rows[0].value, 4)}` : "no numeric rows"}</em>
          </article>
        ))}
      </div>
    </section>
  );
}

function BondingValencePanel({ rows }: { rows: ReturnType<typeof buildBondValenceRows> }) {
  if (!rows.length) return <div className="empty-state small">Valence data were not reported.</div>;
  return <TablePreview table={{id:"bond-valence",title:"Valence and free valence",propertyKey:"bonding",path:"valence",rows:rows.map(row => ({...row})),columns:["label","source","totalValence","bondedValence","freeValence"]}} maxRows={25} columnLabels={{label:"Atom",totalValence:"Total valence",bondedValence:"Bonded valence",freeValence:"Free valence"}} />;
}

function BondingComparisonPanel({ comparisons, onPairSelect, selectedPairKey }: {
  comparisons: ReturnType<typeof buildBondSourceComparisons>;
  onPairSelect: (from:number,to:number)=>void;
  selectedPairKey: string;
}) {
  const sourceLabels=Array.from(new Set(comparisons.flatMap(row => row.values.map(value=>value.source))));
  const rows=comparisons.map(row => ({pair_key:row.key,pair:row.label,spread:row.spread,...Object.fromEntries(row.values.map(value=>[value.source,value.value]))}));
  return <TablePreview table={{id:"bond-definition-pairs",title:"Pairs across bond-order definitions",propertyKey:"bonding",path:"source_comparison",rows,columns:["pair","spread",...sourceLabels]}} maxRows={25}
    selectionLabel="Inspect pair" rowKey={row=>String(row.pair_key)} isRowSelected={row=>row.pair_key===selectedPairKey}
    onRowSelect={row=>{const [from,to]=String(row.pair_key).split(':').map(Number);onPairSelect(from,to);}} />;
}

export function countBondingWorkbenchPanels(properties: PropertiesResponse | null) {
  const sources = buildBondOrderSources(properties, []);
  const valenceRows = buildBondValenceRows(properties);
  return sources.reduce((count, source) => count + Number(source.rows.length > 0), 0) + Number(valenceRows.length > 0);
}

function buildBondValenceRows(properties: PropertiesResponse | null) {
  const allProperties = properties?.properties ?? {};
  const mayer = getRecord(allProperties.mayer);
  const finalMayer = getRecord(getRecord(allProperties.final_snapshot).mayer);
  const mayerRows = getArray(mayer.atomic_data).filter(isPlainObject).length
    ? getArray(mayer.atomic_data).filter(isPlainObject)
    : getArray(finalMayer.atoms).filter(isPlainObject);
  const nbo = getNboObject(properties);
  const nboRows = nbo ? getArray(nbo.nbo_mayer_mulliken_valencies).filter(isPlainObject) : [];
  return [
    ...mayerRows.map((row, index) => {
      const atomIndex = firstNumber(row.atom_index, row.index, row.atom) ?? index + 1;
      const symbol = shortValue(row.symbol);
      return {
        source: "Mayer",
        label: `${symbol !== "N/A" ? symbol : "Atom"}${Math.round(atomIndex)}`,
        totalValence: firstNumber(row.VA_total_valence, row.total_valence, row.valency, row.valence),
        bondedValence: firstNumber(row.BVA_bonded_valence, row.bonded_valence),
        freeValence: firstNumber(row.FA_free_valence, row.free_valence)
      };
    }),
    ...nboRows.map((row, index) => {
      const atomIndex = firstNumber(row.atom_orca_index);
      const printedIndex = firstNumber(row.atom_nbo_index, row.atom, row.index) ?? index + 1;
      const rowNumber = atomIndex !== null ? atomIndex + 1 : printedIndex;
      const symbol = shortValue(row.symbol);
      return {
        source: "NBO Mayer",
        label: `${symbol !== "N/A" ? symbol : "Atom"}${Math.round(rowNumber)}`,
        totalValence: firstNumber(row.valency, row.valence),
        bondedValence: null,
        freeValence: null
      };
    })
  ]
    .filter((row) => row.totalValence !== null || row.bondedValence !== null || row.freeValence !== null)
    .sort((left, right) =>
      Math.abs(right.freeValence ?? right.totalValence ?? 0) - Math.abs(left.freeValence ?? left.totalValence ?? 0)
    );
}

function buildBondSourceComparisons(sources: ReturnType<typeof buildBondOrderSources>) {
  const byPair = new Map<string, { label: string; values: { source: string; value: number }[] }>();
  for (const source of sources) {
    const seen = new Set<string>();
    for (const row of source.rows) {
      const key = bondOrderPairKey(row);
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      const entry = byPair.get(key) ?? { label: bondOrderPairLabel(row), values: [] };
      entry.values.push({ source: source.shortLabel, value: row.value });
      byPair.set(key, entry);
    }
  }
  return Array.from(byPair.entries())
    .map(([key, entry]) => {
      if (entry.values.length < 2) {
        return null;
      }
      const values = entry.values.map((item) => item.value);
      return {
        key,
        label: entry.label,
        values: entry.values,
        spread: Math.max(...values) - Math.min(...values)
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null)
    .sort((left, right) => right.spread - left.spread);
}

function buildBondDefinitionSensitivityRows(
  sources: ReturnType<typeof buildBondOrderSources>,
  threshold: number
): BondOrderDefinitionSensitivityRow[] {
  const rows: BondOrderDefinitionSensitivityRow[] = [];
  for (let leftIndex = 0; leftIndex < sources.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < sources.length; rightIndex += 1) {
      const left = sources[leftIndex];
      const right = sources[rightIndex];
      const leftByPair = strongestBondOrderRowsByPair(left.rows);
      const pairs = Array.from(strongestBondOrderRowsByPair(right.rows).values())
        .map((rightRow) => {
          const leftRow = leftByPair.get(bondOrderPairKey(rightRow));
          return leftRow ? { label: bondOrderPairLabel(rightRow), left: leftRow.value, right: rightRow.value } : null;
        })
        .filter((pair): pair is { label: string; left: number; right: number } => pair !== null)
        .sort((a, b) => a.label.localeCompare(b.label));
      if (pairs.length < 2) {
        continue;
      }
      const leftValues = pairs.map((pair) => pair.left);
      const rightValues = pairs.map((pair) => pair.right);
      const deltas = pairs.map((pair) => pair.left - pair.right);
      const meanAbsDelta = deltas.reduce((sum, delta) => sum + Math.abs(delta), 0) / deltas.length;
      const rmsDelta = Math.sqrt(deltas.reduce((sum, delta) => sum + delta * delta, 0) / deltas.length);
      const thresholdFlipCount = pairs.filter((pair) =>
        Math.abs(pair.left) >= threshold !== Math.abs(pair.right) >= threshold
      ).length;
      const signFlipCount = pairs.filter((pair) => {
        const leftSign = bondOrderValueSign(pair.left);
        const rightSign = bondOrderValueSign(pair.right);
        return leftSign !== 0 && rightSign !== 0 && leftSign !== rightSign;
      }).length;
      const worst = pairs
        .slice()
        .sort((a, b) => Math.abs(b.left - b.right) - Math.abs(a.left - a.right))[0] ?? null;
      const maxAbsDelta = worst ? Math.abs(worst.left - worst.right) : null;
      const pearson = pearsonCorrelation(leftValues, rightValues);
      const spearman = pearsonCorrelation(rankValues(leftValues), rankValues(rightValues));
      const lowCorrelation = (pearson !== null && pearson < 0.75) || (spearman !== null && spearman < 0.75);
      const tone: BondingGateTone = thresholdFlipCount || signFlipCount || lowCorrelation || (maxAbsDelta !== null && maxAbsDelta > 0.25)
        ? "warn"
        : "good";
      rows.push({
        key: `${left.key}:${right.key}`,
        leftSource: left.shortLabel,
        rightSource: right.shortLabel,
        overlapPairs: pairs.length,
        pearson,
        spearman,
        meanAbsDelta,
        rmsDelta,
        maxAbsDelta,
        maxDeltaPair: worst ? `${worst.label} |delta| ${formatNullableNumber(maxAbsDelta, 5)}` : "N/A",
        thresholdFlipCount,
        signFlipCount,
        detail: worst
          ? `largest disagreement at ${worst.label}: ${left.shortLabel} ${formatNullableNumber(worst.left, 5)} vs ${right.shortLabel} ${formatNullableNumber(worst.right, 5)}`
          : "no shared atom-pair rows after source mapping",
        tone
      });
    }
  }
  return rows.sort((left, right) =>
    Number(right.tone === "warn") - Number(left.tone === "warn") ||
    (right.rmsDelta ?? 0) - (left.rmsDelta ?? 0)
  );
}

function strongestBondOrderRowsByPair(rows: BondOrderPoint[]) {
  const byPair = new Map<string, BondOrderPoint>();
  for (const row of rows) {
    const key = bondOrderPairKey(row);
    const current = byPair.get(key);
    if (!current || Math.abs(row.value) > Math.abs(current.value)) {
      byPair.set(key, row);
    }
  }
  return byPair;
}

function bondOrderPairKey(row: BondOrderPoint) {
  return `${Math.min(row.atomIRow, row.atomJRow)}:${Math.max(row.atomIRow, row.atomJRow)}`;
}

function bondOrderPairLabel(row: BondOrderPoint) {
  return row.atomIRow <= row.atomJRow
    ? `${row.atomILabel}-${row.atomJLabel}`
    : `${row.atomJLabel}-${row.atomILabel}`;
}

function bondOrderValueSign(value: number) {
  if (Math.abs(value) < 1e-5) {
    return 0;
  }
  return value > 0 ? 1 : -1;
}

function bondOrderExportRows(rows: BondOrderPoint[], geometry: TableDataset | null = null) {
  return rows.map((row) => ({
    pair_key: bondOrderPairKey(row),
    source: row.sourceLabel,
    atom_i: row.atomILabel,
    atom_j: row.atomJLabel,
    bond_order: row.value,
    distance_A: row.distanceAng ?? "",
    detail: row.detail,
    provenance: row.provenance,
    geometry_table_id: geometry?.id ?? null,
    geometry_path: geometry?.path ?? null,
    geometry_association: geometry ? "selected coordinates; block association unverified" : "no coordinates selected"
  }));
}
