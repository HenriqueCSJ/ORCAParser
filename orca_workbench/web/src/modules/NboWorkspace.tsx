import { useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { MoleculeViewer } from "./MoleculeViewer";
import type { MoleculeAnnotation } from "./MoleculeAnnotations";
import { GeometrySourceSelector, useGeometrySource } from "./GeometrySourceSelection";
import { inferDisplayGeometryBonds } from "./moleculeConnectivity";
import { buildChargeSpinGeometryMapping, buildChargeSpinSchemes } from "./ChargeSpinWorkspace";
import {
  clamp,
  collectColumns,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  populationDivergingColor,
  shortValue,
  toNumber
} from "./workbenchShared";
import { downloadSvgElement } from "./workbenchSvgExport";
import { getNboObject, isNboTable } from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import type {
  GeometryAtom,
  ChargeSpinScheme,
  MoleculeProjection,
  NboClaimLanguageRow,
  NboClaimRouteManifest,
  NboClaimRouteRow,
  NboClaimRouteStatus,
  NboCmoPoint,
  NboGateRow,
  NboGateTone,
  NboInteractionPoint,
  NboInterpretationGate,
  NboReportProtocolManifest
} from "../workbenchDomain";
import { buildNboLocalizedOrbitals, nboLocalizedSources, nboClassLabel, prettifyOrbitalCharacterLabel, nboOrbitalMappingStatus, nboLocalizedExportRow } from "./nboLocalizedModel";
import type { NboLocalizedOrbital, NboLocalizedSource } from "./nboLocalizedModel";
export function NboWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const nbo = getNboObject(properties);
  const nboTables = tables.filter(isNboTable);
  const geometrySource = useGeometrySource(tables);
  const { table: geometryTable, atoms } = geometrySource;
  const [selectedOrbitalId, setSelectedOrbitalId] = useState("");
  const [localizedSource, setLocalizedSource] = useState<NboLocalizedSource>("nbo_summary");
  const localizedSources = nbo ? nboLocalizedSources(nbo) : [];
  const activeLocalizedSource = localizedSources.includes(localizedSource) ? localizedSource : localizedSources[0];
  const localizedOrbitals = useMemo(() => nbo ? buildNboLocalizedOrbitals(nbo, activeLocalizedSource) : [], [nbo, activeLocalizedSource]);
  const localizedRows = useMemo(() => localizedOrbitals.map(orbital => nboLocalizedExportRow(orbital, atoms)), [localizedOrbitals, atoms]);
  const selectedOrbital = localizedOrbitals.find(orbital => orbital.id === selectedOrbitalId) ?? null;
  const npaSchemes = useMemo(() => buildChargeSpinSchemes(properties, []).filter(scheme =>
    /npa|natural/i.test(scheme.label) && buildChargeSpinGeometryMapping(scheme, atoms).status === "compatible"
  ), [properties, atoms]);
  const classRows = useMemo(() => buildNboClassRows(localizedOrbitals), [localizedOrbitals]);
  const interactions = useMemo(() => nbo ? buildNboInteractionRows(nbo) : [], [nbo]);
  const cmoRows = useMemo(() => nbo ? buildNboCmoRows(nbo) : [], [nbo]);

  if (!nbo) {
    return (
      <DomainEmpty
        title="No NBO payload was detected"
        body="The selected job did not expose parser-backed Natural Bond Orbital data. Enable ORCA NBO output or select the nbo property when parsing."
        fallback={properties ? <DomainWorkspace view="nbo" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  const npaRows = getNboNpaRows(nbo);
  const nboBlocks = getArray(nbo.nbo_blocks).filter(isPlainObject);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const steric = getRecord(nbo.nlmo_steric);
  const warnings = getArray(nbo.warnings).map(String).filter(Boolean);
  const chargeExtrema = nboChargeExtrema(npaRows);
  const topInteraction = interactions.find((row) => row.e2 !== null) ?? interactions[0] ?? null;
  const readinessCards = buildNboReadinessCards(nbo, atoms, localizedOrbitals, interactions, cmoRows);
  const interpretationGate = buildNboInterpretationGate(nbo, atoms, localizedOrbitals, classRows, npaRows, interactions, cmoRows, readinessCards);
  const claimLedger = buildNboClaimLanguageRows(nbo, localizedOrbitals, classRows, npaRows, interactions, cmoRows, readinessCards, interpretationGate);
  const claimRoutes = buildNboClaimRouteRows(nbo, atoms, localizedOrbitals, classRows, npaRows, interactions, cmoRows, readinessCards, interpretationGate);
  const claimRouteManifest = buildNboClaimRouteManifest(nbo, claimRoutes);
  const reportProtocolRows = buildNboReportProtocolRows(nbo, atoms, localizedOrbitals, classRows, npaRows, interactions, cmoRows, readinessCards, interpretationGate);
  const reportProtocolManifest = {
    ...buildNboReportProtocolManifest(nbo, atoms, localizedOrbitals, classRows, npaRows, interactions, cmoRows, readinessCards, reportProtocolRows, claimLedger, claimRouteManifest, interpretationGate),
    localizedSource: { table: activeLocalizedSource ?? null, rowCount: localizedOrbitals.length }
  };
  const previewTables = nboTables.slice(0, 3);
  const localizedTable: TableDataset = {
    id: `nbo-localized:${localizedOrbitals[0]?.id ?? activeLocalizedSource ?? "empty"}`,
    title: "Localized NBO orbitals", propertyKey: "nbo", path: `nbo.${activeLocalizedSource ?? "nbo_summary"}`,
    rows: localizedRows, columns: collectColumns(localizedRows)
  };

  return (
    <div className="nbo-workspace">
      <section className="nbo-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Natural Bond Orbital analysis</p>
            <h3>{nboDensityLabel(nbo)}</h3>
          </div>
          <span className="quiet-text">{nboProvenanceText(nbo)}</span>
        </div>
        <div className="nbo-metric-grid">
          <article className="metric-card nbo-metric-card">
            <span>NBO block</span>
            <strong>{shortValue(nbo.nbo_block_index)}/{shortValue(nbo.nbo_block_count)}</strong>
            <small>{shortValue(nbo.stage)} / {shortValue(nbo.density_kind)}</small>
          </article>
          <article className="metric-card nbo-metric-card">
            <span>NPA atoms</span>
            <strong>{npaRows.length}</strong>
            <small>{chargeExtrema ? `${chargeExtrema.positive.label} ${formatNullableNumber(chargeExtrema.positive.charge, 4)} / ${chargeExtrema.negative.label} ${formatNullableNumber(chargeExtrema.negative.charge, 4)}` : "natural charges unavailable"}</small>
          </article>
          <article className="metric-card nbo-metric-card">
            <span>Localized NBOs</span>
            <strong>{localizedOrbitals.length}</strong>
            <small>{classRows.map((row) => `${row.label} ${row.count}`).slice(0, 4).join(" / ") || "orbital classes unavailable"}</small>
          </article>
          <article className="metric-card nbo-metric-card">
            <span>Donor-acceptor E(2)</span>
            <strong>{interactions.length || "not printed"}</strong>
            <small>{topInteraction?.e2 !== null && topInteraction ? `${formatNumber(topInteraction.e2, 2, " kcal/mol")} top stabilization` : "second-order table absent"}</small>
          </article>
          <article className="metric-card nbo-metric-card">
            <span>CMO/NBO character</span>
            <strong>{getArray(nbo.cmo_analysis).length || cmoRows.length || "not printed"}</strong>
            <small>{cmoRows[0]?.dominant ? `frontier window starts ${cmoRows[0].dominant}` : "canonical MO projection unavailable"}</small>
          </article>
        </div>
        {(warnings.length || nboBlocks.length > 1) && (
          <div className="nbo-provenance-strip">
            {warnings.slice(0, 3).map((warning) => <span key={warning}>{warning}</span>)}
            {nboBlocks.length > 1 && <span>{nboBlocks.length} printed NBO block(s); Workbench follows the parser-selected block.</span>}
          </div>
        )}
      </section>

      {localizedSources.length > 0 && <div className="scientific-toolbar">
        <label>Localized orbital source<select aria-label="Localized NBO source" value={activeLocalizedSource} onChange={event => setLocalizedSource(event.target.value as NboLocalizedSource)}>
          {localizedSources.map(source => <option key={source} value={source}>{source === "nbo_summary" ? "NBO summary" : "NBO orbital detail"} · {getArray(nbo[source]).filter(isPlainObject).length} rows</option>)}
        </select></label>
        <span className="quiet-text">{nboProvenanceText(nbo)}. Atom mapping affects the diagram only; every reported orbital remains in the table and export.</span>
      </div>}
      <GeometrySourceSelector source={geometrySource} label="NBO coordinates" />
      <NboLocalizedMap atoms={atoms} orbitals={localizedOrbitals} propertySchemes={npaSchemes}
        properties={properties} geometryTable={geometryTable} selectedOrbital={selectedOrbital} onClearSelection={() => setSelectedOrbitalId("")} />
      {localizedRows.length > 0 && <TablePreview table={localizedTable} maxRows={12}
        defaultColumns={["printed_nbo_index", "orbital_label", "orbital_class", "occupancy", "energy_Eh", "reported_atom_rows", "geometry_mapping", "source_table", "source_row", "source_block_index"]}
        rowKey={row => String(row.orbital_id)} selectionLabel="Inspect NBO"
        onRowSelect={row => setSelectedOrbitalId(String(row.orbital_id))}
        isRowSelected={row => row.orbital_id === selectedOrbital?.id} /> }
      <NboClassPanel rows={classRows} lewis={lewis} steric={steric} />
      <NboNpaPanel npaRows={npaRows} nbo={nbo} />
      <NboInteractionsPanel interactions={interactions} />
      <NboCmoPanel rows={cmoRows} />
      <NboReadinessPanel cards={readinessCards} />

      {previewTables.length ? (
        <section className="nbo-table-panel wb-panel">
          <div className="panel-headline">
            <div>
              <p className="eyebrow">Auditable NBO tables</p>
              <h3>{previewTables.length} representative parser table(s)</h3>
            </div>
            <span className="quiet-text">{nboTables.length} NBO/NPA/NLMO table(s) detected in this job.</span>
          </div>
          {previewTables.map((table) => <TablePreview key={table.id} table={table} maxRows={6} />)}
        </section>
      ) : (
        <section className="nbo-table-panel wb-panel">
          <div className="empty-state small">No row-oriented NBO tables were collected for this selection, but the structured NBO payload remains available in Raw data.</div>
        </section>
      )}
      <ModuleAuditDrawer
        title="NBO method notes and exports"
        summary="Claim ledger, route matrix, report protocol, and export actions."
      >
        <NboInterpretationGatePanel gate={interpretationGate} />
        <NboClaimLanguagePanel rows={claimLedger} />
        <NboClaimRouteMatrixPanel rows={claimRoutes} manifest={claimRouteManifest} />
        <NboReportProtocolPanel rows={reportProtocolRows} manifest={reportProtocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function NboInterpretationGatePanel({ gate }: { gate: NboInterpretationGate }) {
  return (
    <section className="nbo-gate-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NBO interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Every localized-bonding claim is tied to the selected density, NPA source, and printed NBO tables.</span>
      </div>
      <div className="nbo-gate-summary-grid">
        <article className={`nbo-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="nbo-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="nbo-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="nbo-evidence-grid" aria-label="NBO interpretation evidence">
        {gate.evidence.map((row) => (
          <div className={`nbo-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="nbo-report-grid" aria-label="NBO reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`nbo-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function NboClaimLanguagePanel({ rows }: { rows: NboClaimLanguageRow[] }) {
  const manifestText = JSON.stringify({
    schema: "orca-workbench/nbo-claim-language-ledger.v1",
    rows
  }, null, 2);
  return (
    <section className="nbo-claim-panel wb-panel" aria-label="NBO claim-language ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NBO claim-language ledger</p>
          <h3>Safe, qualified, and forbidden wording</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-nbo-claim-language-ledger.json", "application/json", manifestText)}>
          Export NBO claim ledger
        </button>
      </div>
      <span className="quiet-text">
        The ledger separates the localized Lewis model, NPA charge language, donor-acceptor E(2) estimates, CMO/NBO projections, and surface/archive handoff from claims the data do not support.
      </span>
      <div className="nbo-claim-grid">
        {rows.map((row) => (
          <article className={`nbo-claim-card ${row.tone}`} key={row.key}>
            <span>{row.label} / {row.verdict}</span>
            <strong>{row.phrase}</strong>
            <p>{row.replacement}</p>
            <small>{row.evidence}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function NboClaimRouteMatrixPanel({
  rows,
  manifest
}: {
  rows: NboClaimRouteRow[];
  manifest: NboClaimRouteManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="nbo-route-panel wb-panel" aria-label="NBO claim-route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NBO claim-route matrix</p>
          <h3>Evidence paths for each localized-bonding claim</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-nbo-claim-route-matrix.json", "application/json", manifestText)}>
          Export NBO claim routes
        </button>
      </div>
      <span className="quiet-text">
        Routes separate NPA charge, Lewis/localized bonding, donor-acceptor E(2), CMO/NBO frontier, surface/archive figure, and selected density/block claims before report language is written.
      </span>
      <div className="nbo-route-grid">
        {rows.map((row) => (
          <article className={`nbo-route-row ${row.status} ${row.tone}`} key={row.key}>
            <span>{row.label} / {row.status}</span>
            <strong>{row.claim}</strong>
            <p>{row.currentEvidence}</p>
            <small><b>Requires:</b> {row.requiredEvidence}</small>
            <small><b>Handoff:</b> {row.handoff}</small>
            <small><b>Caveat:</b> {row.caveat}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function NboReportProtocolPanel({
  rows,
  manifest
}: {
  rows: NboGateRow[];
  manifest: NboReportProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="nbo-protocol-panel wb-panel" aria-label="NBO report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NBO report protocol</p>
          <h3>Localized bonding report</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-nbo-report-protocol.json", "application/json", manifestText)}>
          Export NBO protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the selected density/block, Lewis and non-Lewis occupancy, NPA charge context, donor-acceptor E(2) evidence, CMO/NBO bridge, and surface/archive handoff.
      </span>
      <div className="nbo-protocol-grid">
        {rows.map((row) => (
          <article className={`nbo-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function NboLocalizedMap({
  atoms, orbitals, propertySchemes, properties, geometryTable, selectedOrbital, onClearSelection
}: {
  atoms: GeometryAtom[];
  orbitals: NboLocalizedOrbital[];
  propertySchemes: ChargeSpinScheme[];
  properties: PropertiesResponse | null;
  geometryTable: TableDataset | null;
  selectedOrbital: NboLocalizedOrbital | null;
  onClearSelection: () => void;
}) {
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showLabels, setShowLabels] = useState(false);
  const [classFilter, setClassFilter] = useState("interpretable");
  const [showAnnotations, setShowAnnotations] = useState(false);
  const [showAnnotationLabels, setShowAnnotationLabels] = useState(false);
  const bonds = useMemo(() => inferDisplayGeometryBonds(atoms), [atoms]);
  const visibleOrbitals = selectedOrbital ? [selectedOrbital] : orbitals.filter(orbital => nboClassFilterMatches(orbital.classKey, classFilter));
  const mappedOrbitals = visibleOrbitals.filter(orbital => nboOrbitalMappingStatus(orbital, atoms) === "mapped");
  const displayed = [
    ...mappedOrbitals.filter(orbital => orbital.atomRows.length === 2).slice(0, 220),
    ...mappedOrbitals.filter(orbital => orbital.atomRows.length === 1).slice(0, 220)
  ];
  const annotations: MoleculeAnnotation[] = (showAnnotations || selectedOrbital ? displayed : []).map(orbital => ({
    id: orbital.id,
    atomRows: orbital.atomRows,
    color: nboClassColor(orbital.classKey),
    label: selectedOrbital || showAnnotationLabels ? nboCompactOrbitalLabel(orbital) : undefined,
    description: nboLocalizedReadout(orbital),
    dashed: nboClassIsAntibonding(orbital.classKey) || orbital.classKey === "core",
    strokeWidth: orbital.atomRows.length === 2 ? nboLocalizedStrokeWidth(orbital) : 2,
    radiusOffset: nboCenterRadiusOffset(orbital)
  }));
  return <section className="nbo-map-panel wb-panel">
    <div className="canvas-toolbar compact-toolbar">
      <div><p className="eyebrow">Localized orbital inspection</p><h3>Molecular structure</h3></div>
      <div className="molecule-controls">
        <label>Orbital class<select aria-label="NBO class" value={classFilter} onChange={event => { setClassFilter(event.target.value); onClearSelection(); }}>
          <option value="interpretable">Lewis valence + lone pairs</option>
          <option value="bond">σ/π bonds</option><option value="lone">lone pairs</option>
          <option value="antibond">antibonds/Rydberg</option><option value="core">core</option><option value="all">all parsed NBOs</option>
        </select></label>
        <label className="inline-toggle"><input type="checkbox" checked={showAnnotations} onChange={event => { setShowAnnotations(event.target.checked); onClearSelection(); }} />Show NBO annotations</label>
        <label className="inline-toggle"><input type="checkbox" checked={showAnnotationLabels} onChange={event => setShowAnnotationLabels(event.target.checked)} />NBO annotation labels</label>
        {selectedOrbital && <button type="button" onClick={onClearSelection}>Clear NBO selection</button>}
      </div>
    </div>
    {selectedOrbital && <div className="plot-readout" aria-label="Selected NBO">{nboLocalizedReadout(selectedOrbital)} · {nboOrbitalMappingStatus(selectedOrbital, atoms)}</div>}
    {annotations.length > 0 && <div className="nbo-map-legend">
      <span><i style={{ background: nboClassColor("sigma") }} />σ</span>
      <span><i style={{ background: nboClassColor("pi") }} />π</span>
      <span><i style={{ background: nboClassColor("n") }} />lone pair</span>
      <span><i style={{ background: nboClassColor("sigma*") }} />antibond / Rydberg</span>
      <strong>Atom-center annotations; orbital surfaces are not loaded.</strong>
    </div>}
    {atoms.length && geometryTable ? <MoleculeViewer key={geometryTable.id}
      job={null} atoms={atoms} bonds={bonds} dipole={null} properties={properties}
      geometrySource={{ table_id: geometryTable.id, path: geometryTable.path, association: "unverified" }}
      projection={projection} showLabels={showLabels} onProjectionChange={setProjection} onShowLabelsChange={setShowLabels}
      propertySchemes={propertySchemes} annotations={annotations}
      highlightedAtomRows={selectedOrbital && mappedOrbitals.length ? selectedOrbital.atomRows : []}
    /> : <div className="empty-state small">Select coordinates to inspect NBO atom assignments.</div>}
    <div className="plot-readout" aria-label="NBO mapping summary">
      {annotations.length} of {visibleOrbitals.length} NBO(s) annotated; {visibleOrbitals.length - mappedOrbitals.length} lack a supported atom mapping.
      {mappedOrbitals.length > displayed.length && ` ${mappedOrbitals.length - displayed.length} exceed the 220-per-kind overview limit; select any table row to inspect it.`}
      {` All ${orbitals.length} source rows remain in the table/export. ORCA atom 0 = NBO atom 1.`}
      {propertySchemes.length > 0 ? " NPA coloring is available under Atom property." : " NPA coloring requires reported charges with matching atom identities."}
    </div>
  </section>;
}

function NboClassPanel({
  rows,
  lewis,
  steric
}: {
  rows: ReturnType<typeof buildNboClassRows>;
  lewis: Record<string, unknown>;
  steric: Record<string, unknown>;
}) {
  const lewisRows = buildNboLewisRows(lewis);
  const totalSteric = firstNumber(steric.total_steric_energy_kcal_mol, steric.total_steric_energy, steric.total_disjoint_steric_kcal_mol);
  return (
    <section className="nbo-class-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Lewis/NBO occupancy audit</p>
          <h3>{rows.length ? `${rows.length} orbital class(es)` : "No localized orbital classes parsed"}</h3>
        </div>
        <span className="quiet-text">Occupancy summaries help separate core, lone-pair, Ïƒ/Ï€, and acceptor character before chemical interpretation.</span>
      </div>
      <div className="nbo-class-grid">
        {rows.map((row) => (
          <article className="nbo-class-card" key={row.key}>
            <span><i style={{ background: nboClassColor(row.key) }} /> {row.label}</span>
            <strong>{row.count} orbital(s)</strong>
            <small>mean occ {formatNullableNumber(row.meanOccupancy, 4)} / range {formatNullableNumber(row.minOccupancy, 4)}-{formatNullableNumber(row.maxOccupancy, 4)}</small>
          </article>
        ))}
      </div>
      <div className="nbo-lewis-grid">
        {lewisRows.map((row) => (
          <article className="nbo-lewis-card" key={row.key}>
            <span>{row.label}</span>
            <strong>{formatNullableNumber(row.value, 4)}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
        {totalSteric !== null && (
          <article className="nbo-lewis-card">
            <span>NLMO steric energy</span>
            <strong>{formatNumber(totalSteric, 2, " kcal/mol")}</strong>
            <small>{getArray(steric.pairwise_contributions).length} pairwise steric term(s)</small>
          </article>
        )}
      </div>
    </section>
  );
}

function NboNpaPanel({ npaRows, nbo }: { npaRows: Record<string, unknown>[]; nbo: Record<string, unknown> }) {
  const chargeRows = buildNboChargeRows(npaRows);
  const configRows = getArray(nbo.electron_configurations).filter(isPlainObject).slice(0, 12);
  return (
    <section className="nbo-npa-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Natural population context</p>
          <h3>{chargeRows.length ? "Most polarized NPA centers" : "NPA charge rows unavailable"}</h3>
        </div>
        <span className="quiet-text">NPA charges are model-derived descriptors; use the charge spread, electron configuration, and selected density context together.</span>
      </div>
      {chargeRows.length ? (
        <div className="nbo-charge-list">
          {chargeRows.slice(0, 14).map((row) => (
            <div className={row.charge < 0 ? "nbo-charge-row negative" : "nbo-charge-row"} key={row.key}>
              <strong>{row.label}</strong>
              <i style={{ width: `${Math.max(4, Math.abs(row.charge) / Math.max(row.maxAbs, 1e-8) * 52)}%` }} />
              <span>{formatNumber(row.charge, 5, "")}</span>
              <small>{row.configuration || `core ${formatNullableNumber(row.core, 3)} / valence ${formatNullableNumber(row.valence, 3)}`}</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">No NPA summary table was available in the selected NBO block.</div>
      )}
      {configRows.length ? (
        <div className="nbo-config-strip">
          {configRows.map((row, index) => (
            <span key={`${shortValue(row.symbol)}-${shortValue(row.index)}-${index}`}>
              {shortValue(row.symbol)}{shortValue(row.index)} {shortValue(row.configuration)}
            </span>
          ))}
        </div>
      ) : null}
    </section>
  );
}

function NboInteractionsPanel({ interactions }: { interactions: NboInteractionPoint[] }) {
  const maxE2 = Math.max(...interactions.map((row) => row.e2 ?? 0), 1);
  return (
    <section className="nbo-interaction-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Donor-acceptor stabilization</p>
          <h3>{interactions.length ? `${interactions.length} second-order interaction(s)` : "E(2) table not printed"}</h3>
        </div>
        <span className="quiet-text">Ranked by second-order perturbation E(2); inspect gaps and Fock coupling before making mechanistic claims.</span>
      </div>
      {interactions.length ? (
        <div className="nbo-interaction-list">
          {interactions.slice(0, 24).map((row) => (
            <div className="nbo-interaction-row" key={`${row.index}-${row.donor}-${row.acceptor}`}>
              <strong>{row.donor}</strong>
              <span className="nbo-arrow">-&gt;</span>
              <strong>{row.acceptor}</strong>
              <i style={{ width: `${Math.max(3, ((row.e2 ?? 0) / maxE2) * 100)}%` }} />
              <em>{row.e2 !== null ? formatNumber(row.e2, 2, " kcal/mol") : "E(2) N/A"}</em>
              <small>gap {formatNullableNumber(row.gap, 3)} au / F {formatNullableNumber(row.fock, 3)} au</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">This NBO run did not print the second-order perturbation table. The localized orbital and CMO panels still summarize the chemically local basis.</div>
      )}
    </section>
  );
}

function NboCmoPanel({ rows }: { rows: NboCmoPoint[] }) {
  return (
    <section className="nbo-cmo-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Canonical MO character</p>
          <h3>{rows.length ? "Frontier CMO/NBO window" : "CMO/NBO projection not printed"}</h3>
        </div>
        <span className="quiet-text">Canonical orbitals are shown by dominant localized NBO character, preserving delocalization instead of over-naming a single bond.</span>
      </div>
      {rows.length ? (
        <div className="nbo-cmo-list">
          {rows.map((row) => (
            <div className={row.type === "occ" ? "nbo-cmo-row occupied" : "nbo-cmo-row virtual"} key={`${row.type}-${row.moIndex}`}>
              <strong>MO {row.moIndex}</strong>
              <span>{row.type === "occ" ? "occupied" : "virtual"}</span>
              <em>{formatNullableNumber(row.energyEh, 5)} Eh</em>
              <div className="nbo-cmo-contributions">
                {row.contributions.slice(0, 3).map((contribution, index) => (
                  <b key={`${row.moIndex}-${contribution.label}-${index}`}>
                    {contribution.label} {contribution.percent !== null ? formatNumber(contribution.percent, 1, "%") : ""}
                  </b>
                ))}
              </div>
              <i style={{ width: `${Math.max(4, row.dominantPercent ?? 0)}%` }} />
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">No CMO analysis rows were available in this NBO payload.</div>
      )}
    </section>
  );
}

function NboReadinessPanel({ cards }: { cards: ReturnType<typeof buildNboReadinessCards> }) {
  return (
    <section className="nbo-readiness-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Visualization readiness</p>
          <h3>NBO orbital surfaces and archive handoff</h3>
        </div>
        <span className="quiet-text">ORCA stores NBO orbitals in an NBO-specific orbital container; surface rendering needs that sidecar and an orca_plot-style workflow.</span>
      </div>
      <div className="nbo-readiness-grid">
        {cards.map((card) => (
          <article className={`nbo-readiness-card ${card.ready ? "ready" : card.kind}`} key={card.key}>
            <span>{card.label}</span>
            <strong>{card.detail}</strong>
            <small>{card.note}</small>
          </article>
        ))}
      </div>
      <div className="nbo-recipe-box">
        <code>orca_plot jobname.nbo -i</code>
        <span>Select the NBO orbital by printed index, generate cube/plt surfaces, then overlay donor/acceptor or lone-pair orbitals with the molecule view.</span>
      </div>
    </section>
  );
}

export function getNboNpaRows(nbo: Record<string, unknown>) {
  const overall = getArray(nbo.overall_npa_summary).filter(isPlainObject);
  if (overall.length) {
    return overall;
  }
  return getArray(nbo.npa_summary).filter(isPlainObject);
}

function nboClassColor(classKey: string) {
  if (classKey === "sigma") {
    return "#2563eb";
  }
  if (classKey === "pi") {
    return "#0f766e";
  }
  if (classKey === "n") {
    return "#d97706";
  }
  if (nboClassIsAntibonding(classKey)) {
    return "#be123c";
  }
  if (classKey === "core") {
    return "#64748b";
  }
  if (classKey === "rydberg") {
    return "#7c3aed";
  }
  return "#334155";
}

function nboClassIsAntibonding(classKey: string) {
  return classKey.includes("*") || classKey === "rydberg";
}

function nboClassFilterMatches(classKey: string, filter: string) {
  if (filter === "all") {
    return true;
  }
  if (filter === "bond") {
    return classKey === "sigma" || classKey === "pi";
  }
  if (filter === "lone") {
    return classKey === "n";
  }
  if (filter === "antibond") {
    return nboClassIsAntibonding(classKey);
  }
  if (filter === "core") {
    return classKey === "core";
  }
  return classKey === "sigma" || classKey === "pi" || classKey === "n";
}

function nboLocalizedStrokeWidth(orbital: NboLocalizedOrbital) {
  const occupancy = orbital.occupancy ?? 1;
  return clamp(2.4 + Math.sqrt(Math.max(occupancy, 0)) * 2.1, 2.5, 7.2);
}

function nboCenterRadiusOffset(orbital: NboLocalizedOrbital) {
  if (orbital.classKey === "core") {
    return 5;
  }
  return clamp(7 + (orbital.occupancy ?? 1) * 2.2, 8, 16);
}


function nboCompactOrbitalLabel(orbital: NboLocalizedOrbital) {
  return orbital.label.length > 28 ? `${orbital.classLabel} ${orbital.index}` : orbital.label;
}

function nboLocalizedReadout(orbital: NboLocalizedOrbital) {
  const energy = orbital.energyEh !== null ? ` / ${formatNumber(orbital.energyEh, 5, " Eh")}` : "";
  return `${orbital.label}: ${orbital.classLabel}, occ ${formatNullableNumber(orbital.occupancy, 4)}${energy}`;
}

function buildNboClassRows(orbitals: NboLocalizedOrbital[]) {
  const grouped = new Map<string, NboLocalizedOrbital[]>();
  for (const orbital of orbitals) {
    grouped.set(orbital.classKey, [...(grouped.get(orbital.classKey) ?? []), orbital]);
  }
  return Array.from(grouped.entries())
    .map(([key, items]) => {
      const occupations = items.map((item) => item.occupancy).filter((value): value is number => value !== null);
      const meanOccupancy = occupations.length ? occupations.reduce((sum, value) => sum + value, 0) / occupations.length : null;
      return {
        key,
        label: nboClassLabel(key),
        count: items.length,
        meanOccupancy,
        minOccupancy: occupations.length ? Math.min(...occupations) : null,
        maxOccupancy: occupations.length ? Math.max(...occupations) : null
      };
    })
    .sort((left, right) => nboClassSortWeight(left.key) - nboClassSortWeight(right.key) || right.count - left.count);
}

function nboClassSortWeight(key: string) {
  const weights: Record<string, number> = { core: 0, n: 1, sigma: 2, pi: 3, "n*": 4, "sigma*": 5, "pi*": 6, rydberg: 7 };
  return weights[key] ?? 20;
}

function buildNboLewisRows(lewis: Record<string, unknown>) {
  const rows = [
    ["total_lewis_occupancy", "Total Lewis occupancy", "electrons assigned to Lewis-like NBOs"],
    ["total_non_lewis_occupancy", "Total non-Lewis occupancy", "delocalization/acceptor population"],
    ["core_occupancy", "Core occupancy", "core natural orbitals"],
    ["valence_lewis_occupancy", "Valence Lewis occupancy", "bond and lone-pair valence population"],
    ["valence_non_lewis_occupancy", "Valence non-Lewis occupancy", "valence acceptor population"],
    ["rydberg_non_lewis_occupancy", "Rydberg non-Lewis occupancy", "diffuse/rydberg acceptor population"]
  ] as const;
  return rows
    .map(([key, label, detail]) => ({
      key,
      label,
      detail,
      value: firstNumber(lewis[key])
    }))
    .filter((row) => row.value !== null);
}

function nboChargeExtrema(npaRows: Record<string, unknown>[]) {
  const rows = buildNboChargeRows(npaRows);
  if (!rows.length) {
    return null;
  }
  return {
    positive: rows.slice().sort((left, right) => right.charge - left.charge)[0],
    negative: rows.slice().sort((left, right) => left.charge - right.charge)[0]
  };
}

function buildNboChargeRows(npaRows: Record<string, unknown>[]) {
  const parsed = npaRows
    .map((row, index) => {
      const charge = firstNumber(row.natural_charge, row.charge, row.q);
      if (charge === null) {
        return null;
      }
      const atomIndex = firstNumber(row.index, row.atom, row.atom_nbo_index) ?? index + 1;
      const symbol = shortValue(row.symbol);
      return {
        key: `${symbol}-${atomIndex}-${index}`,
        label: `${symbol !== "N/A" ? symbol : "Atom"}${Math.round(atomIndex)}`,
        charge,
        core: firstNumber(row.core_pop, row.core_population),
        valence: firstNumber(row.valence_pop, row.valence_population),
        rydberg: firstNumber(row.rydberg_pop, row.rydberg_population),
        configuration: shortValue(row.configuration) === "N/A" ? "" : shortValue(row.configuration),
        maxAbs: 1
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null);
  const maxAbs = Math.max(...parsed.map((row) => Math.abs(row.charge)), 1e-8);
  return parsed
    .map((row) => ({ ...row, maxAbs }))
    .sort((left, right) => Math.abs(right.charge) - Math.abs(left.charge));
}


function buildNboInteractionRows(nbo: Record<string, unknown>): NboInteractionPoint[] {
  const direct = getArray(nbo.e2_perturbation).filter(isPlainObject);
  const spinRows = ["alpha", "beta"]
    .flatMap((spin) => getArray(getRecord(nbo[spin]).e2_perturbation).filter(isPlainObject));
  const rows = direct.length ? direct : spinRows;
  return rows
    .map((row, index) => {
      const donorParts = [row.donor_nbo, row.donor_desc].map(shortValue).filter((value) => value !== "N/A");
      const acceptorParts = [row.acceptor_nbo, row.acceptor_desc].map(shortValue).filter((value) => value !== "N/A");
      return {
        index: index + 1,
        donor: shortValue(row.donor) !== "N/A" ? shortValue(row.donor) : donorParts.join(" "),
        acceptor: shortValue(row.acceptor) !== "N/A" ? shortValue(row.acceptor) : acceptorParts.join(" "),
        e2: firstNumber(row.E2_kcal_mol, row.e2_kcal_mol, row.E2, row.e2),
        gap: firstNumber(row.E_gap_au, row.energy_gap_au, row.gap_au, row["E(NL)-E(L)"]),
        fock: firstNumber(row.Fock_au, row.fock_au, row.F_au, row["F(L,NL)"])
      };
    })
    .filter((row) => row.donor || row.acceptor || row.e2 !== null)
    .sort((left, right) => (right.e2 ?? -Infinity) - (left.e2 ?? -Infinity));
}

function buildNboCmoRows(nbo: Record<string, unknown>): NboCmoPoint[] {
  const rows = getArray(nbo.cmo_analysis)
    .filter(isPlainObject)
    .map((row, index) => {
      const contributions = getArray(row.nbo_contributions)
        .filter(isPlainObject)
        .map((contribution) => {
          const rawPercent = firstNumber(contribution.approx_percent, contribution.percent);
          const weight = firstNumber(contribution.weight);
          return {
            label: prettifyOrbitalCharacterLabel(shortValue(contribution.character_label ?? contribution.nbo_desc ?? contribution.raw)),
            percent: rawPercent ?? (weight !== null ? weight * 100 : null)
          };
        });
      return {
        row,
        point: {
          moIndex: Math.round(firstNumber(row.mo_index, row.nbo_mo_index, row.orca_orbital_index) ?? index + 1),
          type: shortValue(row.type).toLowerCase(),
          energyEh: firstNumber(row.energy_au, row.energy_Eh, row.energy_eh),
          dominant: contributions[0]?.label ?? "NBO character unavailable",
          dominantPercent: contributions[0]?.percent ?? null,
          contributions
        } satisfies NboCmoPoint
      };
    });
  const occupied = rows.filter((item) => item.point.type === "occ");
  const virtual = rows.filter((item) => item.point.type !== "occ");
  const selected = occupied.length || virtual.length
    ? [...occupied.slice(-5), ...virtual.slice(0, 7)]
    : rows.slice(0, 12);
  return selected.map((item) => item.point);
}

function nboDensityLabel(nbo: Record<string, unknown>) {
  const stage = shortValue(nbo.stage);
  const density = shortValue(nbo.density_context);
  const kind = shortValue(nbo.density_kind);
  const root = shortValue(nbo.root);
  const parts = [
    stage !== "N/A" ? stage : "",
    density !== "N/A" ? density.replace(/_/g, " ") : "",
    kind !== "N/A" ? kind : "",
    root !== "N/A" ? `root ${root}` : ""
  ].filter(Boolean);
  return parts.length ? parts.join(" / ") : "Selected NBO density";
}

function nboProvenanceText(nbo: Record<string, unknown>) {
  const block = `${shortValue(nbo.nbo_block_index)}/${shortValue(nbo.nbo_block_count)}`;
  const line = shortValue(nbo.line_start);
  const cycle = shortValue(nbo.optimization_cycle);
  const final = nbo.is_final_cycle === true || nbo.is_after_final_stationary === true ? "final/stationary selection" : "parser-selected printed block";
  return `block ${block}${line !== "N/A" ? ` from line ${line}` : ""}${cycle !== "N/A" ? `, opt cycle ${cycle}` : ""}; ${final}`;
}

function buildNboReadinessCards(
  nbo: Record<string, unknown>,
  atoms: GeometryAtom[],
  orbitals: NboLocalizedOrbital[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[]
) {
  const archiveValue = shortValue(nbo.archive_file ?? nbo.nbo_archive ?? nbo.FILE47 ?? nbo.file47);
  const hasArchive = archiveValue !== "N/A";
  const mappedOrbitalCount = orbitals.filter(orbital => nboOrbitalMappingStatus(orbital, atoms) === "mapped").length;
  return [
    {
      key: "localized",
      label: "Localized orbital basis",
      ready: orbitals.length > 0,
      kind: "missing",
      detail: orbitals.length ? `${orbitals.length} NBO row(s)` : "not parsed",
      note: "Lewis-like NBO classes and occupancies for chemical interpretation"
    },
    {
      key: "map",
      label: "Molecule overlay",
      ready: mappedOrbitalCount > 0,
      kind: "missing",
      detail: atoms.length ? `${mappedOrbitalCount}/${orbitals.length} NBO row(s) map to ${atoms.length} atoms` : "coordinates missing",
      note: "Only complete atom mappings enter the diagram; unmapped rows remain in the table/export"
    },
    {
      key: "e2",
      label: "Donor-acceptor ladder",
      ready: interactions.length > 0,
      kind: "not-parsed",
      detail: interactions.length ? `${interactions.length} E(2) row(s)` : "E(2) table absent",
      note: "requires NBO second-order perturbation output"
    },
    {
      key: "cmo",
      label: "CMO/NBO character",
      ready: cmoRows.length > 0,
      kind: "not-parsed",
      detail: cmoRows.length ? `${cmoRows.length} frontier row(s)` : "CMO table absent",
      note: "links canonical MO interpretation to localized NBO contributors"
    },
    {
      key: "surface",
      label: "NBO orbital surfaces",
      ready: false,
      kind: "artifact",
      detail: "jobname.nbo sidecar needed",
      note: "ORCA/orca_plot can render NBO orbitals when the NBO orbital container is present"
    },
    {
      key: "archive",
      label: "NBO archive / FILE.47",
      ready: hasArchive,
      kind: "missing",
      detail: hasArchive ? archiveValue : "not reported",
      note: "handoff format for external NBO/Gennbo follow-up"
    }
  ];
}

function buildNboClaimLanguageRows(
  nbo: Record<string, unknown>,
  orbitals: NboLocalizedOrbital[],
  classRows: ReturnType<typeof buildNboClassRows>,
  npaRows: Record<string, unknown>[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[],
  readinessCards: ReturnType<typeof buildNboReadinessCards>,
  gate: NboInterpretationGate
): NboClaimLanguageRow[] {
  const chargeRows = buildNboChargeRows(npaRows);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const totalLewis = firstNumber(lewis.total_lewis_occupancy);
  const totalNonLewis = firstNumber(
    lewis.total_non_lewis_occupancy,
    lewis.valence_non_lewis_occupancy,
    lewis.rydberg_non_lewis_occupancy
  );
  const nonLewisPercent = totalLewis !== null && totalNonLewis !== null && totalLewis + totalNonLewis > 0
    ? totalNonLewis / (totalLewis + totalNonLewis) * 100
    : null;
  const e2Rows = interactions.filter((row) => row.e2 !== null);
  const topInteraction = e2Rows[0] ?? interactions[0] ?? null;
  const strongestCharge = chargeRows[0] ?? null;
  const topClass = classRows[0] ?? null;
  const cmoLead = cmoRows[0] ?? null;
  const archive = nboArchiveLabel(nbo);
  const archiveCard = readinessCards.find((card) => card.key === "archive");
  const surfaceCard = readinessCards.find((card) => card.key === "surface");
  const blockIndex = firstNumber(nbo.nbo_block_index);
  const blockCount = firstNumber(nbo.nbo_block_count);
  const blockLabel = blockIndex !== null && blockCount !== null
    ? `block ${Math.round(blockIndex)}/${Math.round(blockCount)}`
    : "parser-selected block";
  const localizedEvidence = orbitals.length
    ? `${orbitals.length} localized NBO row(s); leading class ${topClass ? `${topClass.label} (${topClass.count})` : "not classified"}; ${blockLabel}.`
    : `Localized NBO rows are absent; ${gate.verdict}.`;
  const lewisEvidence = totalLewis !== null || totalNonLewis !== null
    ? `Lewis ${formatNullableNumber(totalLewis, 3)} e; non-Lewis ${formatNullableNumber(totalNonLewis, 3)} e${nonLewisPercent !== null ? ` (${formatNullableNumber(nonLewisPercent, 2)}%)` : ""}.`
    : "Lewis/non-Lewis occupancy was not parsed for this block.";
  const e2Evidence = topInteraction?.e2 !== null && topInteraction
    ? `${topInteraction.donor} -> ${topInteraction.acceptor}: E(2) ${formatNumber(topInteraction.e2, 2, " kcal/mol")}, gap ${formatNullableNumber(topInteraction.gap, 3)} au, F ${formatNullableNumber(topInteraction.fock, 3)} au.`
    : "No ranked E(2) row is available; donor-acceptor wording must remain unavailable or explicitly requested.";
  const npaEvidence = strongestCharge
    ? `${strongestCharge.label} has the largest absolute NPA charge in this view (${formatNumber(strongestCharge.charge, 4, " e")}); ${chargeRows.length} atom row(s) parsed.`
    : "NPA natural charge rows are absent for this block.";
  const cmoEvidence = cmoLead
    ? `Lead CMO/NBO row: MO ${cmoLead.moIndex}, ${cmoLead.type || "unknown"} orbital, dominant contribution ${cmoLead.dominant}${cmoLead.dominantPercent !== null ? ` (${formatNullableNumber(cmoLead.dominantPercent, 1)}%)` : ""}.`
    : "CMO/NBO projection rows were not printed.";
  const surfaceEvidence = archive
    ? `Archive/sidecar reported as ${archive}; use orca_plot with selected NBO index and isovalue.`
    : `${surfaceCard?.detail ?? "jobname.nbo sidecar needed"}; archive state ${archiveCard?.detail ?? "not reported"}.`;

  return [
    {
      key: "safe-localized-model",
      label: "Safe wording",
      verdict: "safe",
      phrase: "localized Lewis model from the selected NBO block",
      replacement: "Use: the selected NBO block provides a localized Lewis model for discussing bond, lone-pair, acceptor, and natural population descriptors.",
      evidence: localizedEvidence,
      tone: orbitals.length ? "good" : "muted"
    },
    {
      key: "lewis-non-lewis-quality",
      label: "Required qualifier",
      verdict: totalLewis !== null || totalNonLewis !== null ? "qualified" : "forbidden",
      phrase: "single Lewis structure fully explains the density",
      replacement: "Use Lewis/non-Lewis occupancy as the quality check for a Lewis-like description; high non-Lewis population requires explicit resonance or delocalization language.",
      evidence: lewisEvidence,
      tone: totalLewis === null && totalNonLewis === null ? "muted" : nonLewisPercent !== null && nonLewisPercent > 5 ? "warn" : "good"
    },
    {
      key: "e2-not-bond-energy",
      label: "Forbidden wording",
      verdict: "forbidden",
      phrase: "E(2) donor-acceptor value is a measured bond energy",
      replacement: "Use: E(2) is a second-order perturbative donor-acceptor delocalization estimate, not a bond energy; report donor, acceptor, E(2), energy gap, and Fock coupling together.",
      evidence: e2Evidence,
      tone: e2Rows.length ? "warn" : "muted"
    },
    {
      key: "npa-not-formal-charge",
      label: "NPA charge wording",
      verdict: "forbidden",
      phrase: "NPA charge is a formal oxidation state or an observable charge",
      replacement: "Use: NPA charge is a natural population descriptor tied to the selected density and block; compare schemes before strong charge-transfer claims.",
      evidence: npaEvidence,
      tone: chargeRows.length ? "warn" : "muted"
    },
    {
      key: "localized-label-boundary",
      label: "Required qualifier",
      verdict: "qualified",
      phrase: "an NBO label proves a unique chemical bond in all resonance descriptions",
      replacement: "Use: the label identifies a localized orbital in one NBO Lewis-like representation; mention non-Lewis occupancy and donor-acceptor evidence when resonance or delocalization matters.",
      evidence: localizedEvidence,
      tone: orbitals.length && (totalLewis !== null || totalNonLewis !== null) ? "good" : "muted"
    },
    {
      key: "cmo-nbo-projection",
      label: "Required qualifier",
      verdict: "qualified",
      phrase: "CMO/NBO contribution is the full canonical orbital identity",
      replacement: "Use: CMO/NBO rows are projections or character summaries that bridge canonical and localized pictures; keep the MO index, energy, and leading contributors visible.",
      evidence: cmoEvidence,
      tone: cmoRows.length ? "good" : "warn"
    },
    {
      key: "surface-archive-handoff",
      label: "Surface/archive handoff",
      verdict: archive ? "safe" : "qualified",
      phrase: "localized NBO surface image is supported by the table alone",
      replacement: "Use: orbital figures require the NBO orbital sidecar/archive, selected orbital index, isovalue, phase/color convention, and molecule overlay.",
      evidence: surfaceEvidence,
      tone: archive ? "good" : "muted"
    },
    {
      key: "observable-boundary",
      label: "Forbidden wording",
      verdict: "forbidden",
      phrase: "NBO/NPA partitions are direct experimental observables",
      replacement: "Use: NBO/NPA quantities are scientifically useful localized-model descriptors; report method, basis, density, block selection, and caveats with any chemical interpretation.",
      evidence: gate.caveat,
      tone: "warn"
    }
  ];
}

function nboClaimRouteTone(status: NboClaimRouteStatus): NboGateTone {
  if (status === "ready") {
    return "good";
  }
  return status === "qualify" ? "warn" : "muted";
}

function buildNboClaimRouteRows(
  nbo: Record<string, unknown>,
  atoms: GeometryAtom[],
  orbitals: NboLocalizedOrbital[],
  classRows: ReturnType<typeof buildNboClassRows>,
  npaRows: Record<string, unknown>[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[],
  readinessCards: ReturnType<typeof buildNboReadinessCards>,
  gate: NboInterpretationGate
): NboClaimRouteRow[] {
  const chargeRows = buildNboChargeRows(npaRows);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const totalLewis = firstNumber(lewis.total_lewis_occupancy);
  const totalNonLewis = firstNumber(
    lewis.total_non_lewis_occupancy,
    lewis.valence_non_lewis_occupancy,
    lewis.rydberg_non_lewis_occupancy
  );
  const nonLewisPercent = totalLewis !== null && totalNonLewis !== null && totalLewis + totalNonLewis > 0
    ? totalNonLewis / (totalLewis + totalNonLewis) * 100
    : null;
  const e2Rows = interactions.filter((row) => row.e2 !== null);
  const topInteraction = e2Rows[0] ?? interactions[0] ?? null;
  const strongestCharge = chargeRows[0] ?? null;
  const topClass = classRows[0] ?? null;
  const cmoLead = cmoRows[0] ?? null;
  const archive = nboArchiveLabel(nbo);
  const archiveCard = readinessCards.find((card) => card.key === "archive");
  const surfaceCard = readinessCards.find((card) => card.key === "surface");
  const blockIndex = firstNumber(nbo.nbo_block_index);
  const blockCount = firstNumber(nbo.nbo_block_count);
  const warnings = getArray(nbo.warnings).map(String).filter(Boolean);
  const isFinalSelection = nbo.is_final_cycle === true || nbo.is_after_final_stationary === true;
  const densityLabel = nboDensityLabel(nbo);
  const blockLabel = blockIndex !== null && blockCount !== null
    ? `block ${Math.round(blockIndex)}/${Math.round(blockCount)}`
    : "parser-selected block";
  const chargeNet = chargeRows.length ? chargeRows.reduce((sum, row) => sum + row.charge, 0) : null;
  const route = (
    key: string,
    label: string,
    status: NboClaimRouteStatus,
    claim: string,
    currentEvidence: string,
    requiredEvidence: string,
    handoff: string,
    caveat: string
  ): NboClaimRouteRow => ({
    key,
    label,
    status,
    claim,
    currentEvidence,
    requiredEvidence,
    handoff,
    caveat,
    tone: nboClaimRouteTone(status)
  });

  const npaStatus: NboClaimRouteStatus = chargeRows.length ? "ready" : "missing";
  const localizedStatus: NboClaimRouteStatus = orbitals.length && (totalLewis !== null || totalNonLewis !== null)
    ? "ready"
    : orbitals.length
      ? "qualify"
      : "missing";
  const e2Status: NboClaimRouteStatus = e2Rows.length ? "ready" : interactions.length ? "qualify" : "missing";
  const cmoStatus: NboClaimRouteStatus = cmoRows.length ? "ready" : "missing";
  const surfaceStatus: NboClaimRouteStatus = archive && orbitals.length ? "ready" : orbitals.length ? "qualify" : "missing";
  const provenanceStatus: NboClaimRouteStatus = blockIndex !== null && blockCount !== null && isFinalSelection && !warnings.length
    ? "ready"
    : blockIndex !== null || blockCount !== null
      ? "qualify"
      : "missing";

  return [
    route(
      "npa-natural-charge",
      "NPA natural charge route",
      npaStatus,
      "Use NPA charges only as selected-density natural population descriptors.",
      strongestCharge
        ? `${strongestCharge.label} has the largest absolute NPA charge (${formatNumber(strongestCharge.charge, 4, " e")}); ${chargeRows.length} atom row(s), net ${formatNullableNumber(chargeNet, 4)} e, ${blockLabel}.`
        : `No NPA atom rows were parsed for ${blockLabel}.`,
      "NPA summary rows with natural charge, core/valence/Rydberg populations, net-charge balance, selected density/block, and cross-scheme context before strong charge-transfer language.",
      "Charges & spin / population comparison module; keep formal oxidation-state language out of NPA-only reports.",
      "Natural charge is a population-analysis descriptor, not a formal charge, oxidation state, or directly observable charge."
    ),
    route(
      "lewis-localized-bonding",
      "Lewis/localized bonding route",
      localizedStatus,
      "Use localized bonds, lone pairs, and acceptors as one Lewis-like NBO representation of the selected density.",
      orbitals.length
        ? `${orbitals.length} localized NBO row(s); leading class ${topClass ? `${topClass.label} (${topClass.count})` : "not classified"}; Lewis ${formatNullableNumber(totalLewis, 3)} e and non-Lewis ${formatNullableNumber(totalNonLewis, 3)} e${nonLewisPercent !== null ? ` (${formatNullableNumber(nonLewisPercent, 2)}%)` : ""}.`
        : `Localized NBO rows are absent; ${gate.verdict}.`,
      "Localized NBO class rows, occupancies, Lewis/non-Lewis population, selected density/block, and explicit resonance/delocalization caveats when non-Lewis population is chemically significant.",
      "NBO localized map, class panel, and Lewis/non-Lewis report protocol.",
      "A localized NBO label is model language; it does not prove a unique bond across all resonance or multireference descriptions."
    ),
    route(
      "donor-acceptor-e2",
      "Donor-acceptor E(2) route",
      e2Status,
      "Use E(2) as perturbative donor-acceptor delocalization evidence, not as a bond energy.",
      topInteraction?.e2 !== null && topInteraction
        ? `${topInteraction.donor} -> ${topInteraction.acceptor}: E(2) ${formatNumber(topInteraction.e2, 2, " kcal/mol")}, gap ${formatNullableNumber(topInteraction.gap, 3)} au, F ${formatNullableNumber(topInteraction.fock, 3)} au; ${e2Rows.length} ranked row(s).`
        : "No complete second-order perturbation row with E(2), gap, and Fock coupling was parsed.",
      "Donor label, acceptor label, E(2) in kcal/mol, E(NL)-E(L) gap, F(L,NL) coupling, print threshold, selected density/block, and ranking rationale.",
      "NBO interactions panel and report protocol; avoid hyperconjugation or charge-transfer claims when the E(2) table is absent.",
      "E(2) is a second-order perturbative stabilization estimate in the NBO basis, not a measured interaction or bond energy."
    ),
    route(
      "cmo-nbo-frontier",
      "CMO/NBO frontier bridge route",
      cmoStatus,
      "Use CMO/NBO rows to connect frontier canonical orbitals to localized contributors without collapsing one picture into the other.",
      cmoLead
        ? `Lead CMO/NBO row: MO ${cmoLead.moIndex}, ${cmoLead.type || "unknown"} orbital, dominant ${cmoLead.dominant}${cmoLead.dominantPercent !== null ? ` (${formatNullableNumber(cmoLead.dominantPercent, 1)}%)` : ""}.`
        : "CMO/NBO projection rows were not printed for this job.",
      "MO index, energy, occupancy/type, leading NBO contributors, contribution weights, spin channel when applicable, and the selected density/block.",
      "Orbitals module for HOMO/LUMO/active-space context; NBO CMO panel for localized-character bridge.",
      "Canonical molecular orbitals and localized NBOs answer different questions; projection rows are a bridge, not a replacement."
    ),
    route(
      "surface-archive-figure",
      "Surface/archive figure route",
      surfaceStatus,
      "Publish localized-orbital figures only when the NBO sidecar/archive and figure recipe are available.",
      archive
        ? `Archive/sidecar reported as ${archive}; ${atoms.length} atom coordinate row(s) available for molecule overlay.`
        : `${surfaceCard?.detail ?? "jobname.nbo sidecar needed"}; archive state ${archiveCard?.detail ?? "not reported"}; ${orbitals.length} localized row(s) parsed.`,
      "NBO orbital sidecar/archive, selected orbital index, isovalue, grid/phase/color convention, molecule overlay, atom labels, and export provenance.",
      "Molecular viewer surface handoff and ORCA/orca_plot recipe; do not infer a surface from a table label alone.",
      "A table row can identify an orbital candidate, but the figure requires the actual orbital container and rendering protocol."
    ),
    route(
      "selected-density-block",
      "Selected density/block route",
      provenanceStatus,
      "Tie every NBO/NPA claim to the parser-selected density, block, stage, and final-cycle provenance.",
      `${densityLabel}; ${blockLabel}; ${isFinalSelection ? "final/stationary selection" : "not marked as final/stationary"}${warnings.length ? `; ${warnings.length} parser warning(s).` : "."}`,
      "Density kind/context, NBO block index/count, line start, optimization/root/stage, final-cycle flag, parser warnings, and explicit policy for multiple printed NBO blocks.",
      "ORCA Parser provenance and Workbench report protocol; never merge SCF/post-HF or multiple NBO blocks silently.",
      "Post-HF and multi-block outputs can contain more than one density analysis; the selected block is part of the scientific result."
    )
  ];
}

function buildNboClaimRouteManifest(
  nbo: Record<string, unknown>,
  rows: NboClaimRouteRow[]
): NboClaimRouteManifest {
  const counts: Record<NboClaimRouteStatus, number> = { ready: 0, qualify: 0, missing: 0 };
  for (const row of rows) {
    counts[row.status] += 1;
  }
  return {
    schema: "orca-workbench/nbo-claim-route-matrix.v1",
    generatedAt: new Date().toISOString(),
    densityLabel: nboDensityLabel(nbo),
    rows,
    counts,
    researchAnchors: [
      "ORCA NBO output separates NPA, NBO, second-order E(2), and density/block provenance.",
      "NBO/NPA natural populations and localized orbitals are model descriptors, not direct observables.",
      "E(2) donor-acceptor rows require the E(2), energy gap, and Fock coupling fields together.",
      "Localized orbital figures require sidecar/archive data plus an explicit rendering protocol."
    ],
    caveats: Array.from(new Set(rows.map((row) => row.caveat))),
    exports: [
      "orca-nbo-claim-route-matrix.json",
      "orca-nbo-report-protocol.json",
      "orca-nbo-claim-language-ledger.json",
      nboArchiveLabel(nbo) ?? "NBO sidecar/archive not linked"
    ]
  };
}

function buildNboReportProtocolRows(
  nbo: Record<string, unknown>,
  atoms: GeometryAtom[],
  orbitals: NboLocalizedOrbital[],
  classRows: ReturnType<typeof buildNboClassRows>,
  npaRows: Record<string, unknown>[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[],
  readinessCards: ReturnType<typeof buildNboReadinessCards>,
  gate: NboInterpretationGate
): NboGateRow[] {
  const chargeRows = buildNboChargeRows(npaRows);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const totalLewis = firstNumber(lewis.total_lewis_occupancy);
  const totalNonLewis = firstNumber(
    lewis.total_non_lewis_occupancy,
    lewis.valence_non_lewis_occupancy,
    lewis.rydberg_non_lewis_occupancy
  );
  const nonLewisPercent = totalLewis !== null && totalNonLewis !== null && totalLewis + totalNonLewis > 0
    ? totalNonLewis / (totalLewis + totalNonLewis) * 100
    : null;
  const blockIndex = firstNumber(nbo.nbo_block_index);
  const blockCount = firstNumber(nbo.nbo_block_count);
  const isFinalSelection = nbo.is_final_cycle === true || nbo.is_after_final_stationary === true;
  const warnings = getArray(nbo.warnings).map(String).filter(Boolean);
  const archive = nboArchiveLabel(nbo);
  const e2Rows = interactions.filter((row) => row.e2 !== null);
  const topInteraction = e2Rows[0] ?? interactions[0] ?? null;
  const chargeNet = chargeRows.length ? chargeRows.reduce((sum, row) => sum + row.charge, 0) : null;
  const chargeExtrema = chargeRows.length ? {
    positive: chargeRows.slice().sort((left, right) => right.charge - left.charge)[0],
    negative: chargeRows.slice().sort((left, right) => left.charge - right.charge)[0]
  } : null;
  const classSummary = classRows
    .slice(0, 4)
    .map((row) => `${row.label} ${row.count}`)
    .join(" / ");
  const surfaceReady = readinessCards.find((card) => card.key === "archive")?.ready ?? false;

  return [
    {
      key: "selected-block",
      label: "Selected NBO block",
      value: blockIndex !== null && blockCount !== null ? `block ${Math.round(blockIndex)}/${Math.round(blockCount)}` : "parser-selected block",
      detail: `${nboDensityLabel(nbo)}; ${isFinalSelection ? "final/stationary selection" : "selection needs provenance note"}${warnings.length ? `; ${warnings.length} parser warning(s)` : ""}.`,
      tone: blockIndex !== null && blockCount !== null && isFinalSelection && !warnings.length ? "good" : "warn"
    },
    {
      key: "localization-model",
      label: "Localized bonding model",
      value: orbitals.length ? `${orbitals.length} NBO(s)` : "NBO rows missing",
      detail: classSummary || "Lewis-like localized orbitals are required before assigning bonds, lone pairs, or acceptors.",
      tone: orbitals.length ? "good" : "muted"
    },
    {
      key: "lewis-non-lewis",
      label: "Lewis / non-Lewis occupancy",
      value: totalLewis !== null ? `${formatNullableNumber(totalLewis, 3)} e Lewis` : "not parsed",
      detail: totalNonLewis !== null
        ? `Non-Lewis occupancy ${formatNullableNumber(totalNonLewis, 3)} e${nonLewisPercent !== null ? ` (${formatNullableNumber(nonLewisPercent, 2)}%)` : ""}; use this before resonance/delocalization language.`
        : "Report Lewis and non-Lewis populations when judging how single-Lewis-like the wavefunction is.",
      tone: totalLewis === null ? "muted" : nonLewisPercent !== null && nonLewisPercent > 5 ? "warn" : "good"
    },
    {
      key: "npa-charge-context",
      label: "NPA charge context",
      value: chargeRows.length ? `${chargeRows.length} atom(s), net ${formatNullableNumber(chargeNet, 4)} e` : "NPA missing",
      detail: chargeExtrema
        ? `Extrema ${chargeExtrema.positive.label} ${formatNullableNumber(chargeExtrema.positive.charge, 4)} / ${chargeExtrema.negative.label} ${formatNullableNumber(chargeExtrema.negative.charge, 4)}; NPA charges are model-derived.`
        : "Do not infer charge transfer without natural population rows and cross-scheme context.",
      tone: chargeRows.length ? "good" : "muted"
    },
    {
      key: "donor-acceptor-e2",
      label: "Donor-acceptor E(2)",
      value: e2Rows.length ? `${e2Rows.length} ranked row(s)` : "E(2) absent",
      detail: topInteraction?.e2 !== null && topInteraction
        ? `${topInteraction.donor} -> ${topInteraction.acceptor}: E(2) ${formatNumber(topInteraction.e2, 2, " kcal/mol")}, gap ${formatNullableNumber(topInteraction.gap, 3)} au, F ${formatNullableNumber(topInteraction.fock, 3)} au.`
        : "Hyperconjugation, LP -> Ïƒ*, and charge-transfer claims require E(2), gap, and Fock-coupling evidence.",
      tone: e2Rows.length ? "good" : "warn"
    },
    {
      key: "cmo-nbo-bridge",
      label: "CMO/NBO bridge",
      value: cmoRows.length ? `${cmoRows.length} frontier row(s)` : "not printed",
      detail: cmoRows.length
        ? `Lead frontier character ${cmoRows[0].dominant}; use this before connecting localized NBO terms to HOMO/LUMO language.`
        : "Canonical orbitals can be delocalized; request CMO/NBO rows before reducing frontier orbitals to one localized NBO.",
      tone: cmoRows.length ? "good" : "warn"
    },
    {
      key: "surface-archive",
      label: "Surface/archive handoff",
      value: archive ?? "jobname.nbo needed",
      detail: "NBO orbital figures need the ORCA NBO sidecar/archive, selected orbital index, isovalue, phase/color convention, and molecule overlay.",
      tone: surfaceReady ? "good" : "muted"
    },
    {
      key: "claim-boundary",
      label: "Claim boundary",
      value: "localization model, not observable",
      detail: gate.caveat,
      tone: "warn"
    },
    {
      key: "export-handoff",
      label: "Export handoff",
      value: "protocol JSON + map SVG + tables",
      detail: "Export this protocol with the localized map SVG, NPA rows, E(2) rows, CMO/NBO rows, and original parser provenance.",
      tone: orbitals.length || chargeRows.length ? "good" : "muted"
    }
  ];
}

function buildNboReportProtocolManifest(
  nbo: Record<string, unknown>,
  atoms: GeometryAtom[],
  orbitals: NboLocalizedOrbital[],
  classRows: ReturnType<typeof buildNboClassRows>,
  npaRows: Record<string, unknown>[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[],
  readinessCards: ReturnType<typeof buildNboReadinessCards>,
  protocolRows: NboGateRow[],
  claimLedger: NboClaimLanguageRow[],
  claimRouteMatrix: NboClaimRouteManifest,
  gate: NboInterpretationGate
): NboReportProtocolManifest {
  const chargeRows = buildNboChargeRows(npaRows);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const totalLewis = firstNumber(lewis.total_lewis_occupancy);
  const totalNonLewis = firstNumber(
    lewis.total_non_lewis_occupancy,
    lewis.valence_non_lewis_occupancy,
    lewis.rydberg_non_lewis_occupancy
  );
  const nonLewisPercent = totalLewis !== null && totalNonLewis !== null && totalLewis + totalNonLewis > 0
    ? totalNonLewis / (totalLewis + totalNonLewis) * 100
    : null;
  const chargeNet = chargeRows.length ? chargeRows.reduce((sum, row) => sum + row.charge, 0) : null;
  const positive = chargeRows.length ? chargeRows.slice().sort((left, right) => right.charge - left.charge)[0] : null;
  const negative = chargeRows.length ? chargeRows.slice().sort((left, right) => left.charge - right.charge)[0] : null;
  const archive = nboArchiveLabel(nbo);
  const warnings = getArray(nbo.warnings).map(String).filter(Boolean);

  return {
    schema: "orca-workbench/nbo-report-protocol.v1",
    provenance: {
      densityLabel: nboDensityLabel(nbo),
      blockIndex: firstNumber(nbo.nbo_block_index),
      blockCount: firstNumber(nbo.nbo_block_count),
      lineStart: firstNumber(nbo.line_start),
      stage: shortValue(nbo.stage),
      densityKind: shortValue(nbo.density_kind),
      root: shortValue(nbo.root),
      finalSelection: nbo.is_final_cycle === true || nbo.is_after_final_stationary === true,
      warnings
    },
    localizedModel: {
      orbitalCount: orbitals.length,
      classRows: classRows.map((row) => ({
        key: row.key,
        label: row.label,
        count: row.count,
        meanOccupancy: row.meanOccupancy,
        minOccupancy: row.minOccupancy,
        maxOccupancy: row.maxOccupancy
      })),
      lewis: {
        totalLewisOccupancy: totalLewis,
        totalNonLewisOccupancy: totalNonLewis,
        nonLewisPercent,
        caveat: "Lewis and non-Lewis occupancies summarize one localized representation of the selected density; high non-Lewis population requires explicit delocalization evidence."
      }
    },
    naturalPopulation: {
      atomCount: chargeRows.length,
      netCharge: chargeNet,
      extrema: {
        positive: positive ? { label: positive.label, charge: positive.charge } : null,
        negative: negative ? { label: negative.label, charge: negative.charge } : null
      },
      chargeRows: chargeRows.slice(0, 24).map((row) => ({
        label: row.label,
        charge: row.charge,
        configuration: row.configuration
      })),
      caveat: "NPA natural charges are population descriptors, not formal oxidation states or observables; report selected density, method, basis, block, and net balance."
    },
    donorAcceptor: {
      rowCount: interactions.length,
      topRows: interactions.slice(0, 16).map((row) => ({
        donor: row.donor,
        acceptor: row.acceptor,
        e2KcalMol: row.e2,
        gapAu: row.gap,
        fockAu: row.fock
      })),
      caveat: "Donor-acceptor language requires the second-order perturbation table; report E(2), energy gap, and Fock coupling together."
    },
    canonicalBridge: {
      rowCount: cmoRows.length,
      rows: cmoRows.slice(0, 16).map((row) => ({
        moIndex: row.moIndex,
        type: row.type,
        energyEh: row.energyEh,
        dominant: row.dominant,
        dominantPercent: row.dominantPercent
      }))
    },
    visualization: {
      atomCount: atoms.length,
      archive,
      surfaceRecipe: "orca_plot jobname.nbo -i",
      readiness: readinessCards.map((card) => ({
        key: card.key,
        label: card.label,
        ready: card.ready,
        detail: card.detail,
        note: card.note
      }))
    },
    claimLedger,
    claimRouteMatrix,
    reproducibility: {
      protocolRows,
      caveats: [
        gate.caveat,
        "NBO/NPA values are tied to the selected density and printed block; do not merge blocks without explaining the selection.",
        "Localized orbital pictures need the NBO sidecar/archive, selected orbital index, isovalue, and phase/color convention.",
        "Donor-acceptor stabilization claims should quote E(2), gap, and Fock coupling, not only the donor and acceptor labels."
      ],
      exports: [
        "orca-nbo-report-protocol.json",
        "orca-nbo-claim-language-ledger.json",
        "orca-nbo-claim-route-matrix.json",
        "orca-nbo-localized-map.svg",
        "NPA natural charge rows",
        "NBO E(2) donor-acceptor rows",
        "CMO/NBO frontier rows",
        archive ?? "NBO sidecar/archive not linked"
      ]
    }
  };
}

function nboArchiveLabel(nbo: Record<string, unknown>) {
  const archiveValue = shortValue(nbo.archive_file ?? nbo.nbo_archive ?? nbo.FILE47 ?? nbo.file47);
  return archiveValue === "N/A" ? null : archiveValue;
}

function buildNboInterpretationGate(
  nbo: Record<string, unknown>,
  atoms: GeometryAtom[],
  orbitals: NboLocalizedOrbital[],
  classRows: ReturnType<typeof buildNboClassRows>,
  npaRows: Record<string, unknown>[],
  interactions: NboInteractionPoint[],
  cmoRows: NboCmoPoint[],
  readinessCards: ReturnType<typeof buildNboReadinessCards>
): NboInterpretationGate {
  const chargeRows = buildNboChargeRows(npaRows);
  const nboBlocks = getArray(nbo.nbo_blocks).filter(isPlainObject);
  const lewis = getRecord(nbo.nbo_lewis_structure);
  const totalLewis = firstNumber(lewis.total_lewis_occupancy);
  const totalNonLewis = firstNumber(
    lewis.total_non_lewis_occupancy,
    lewis.valence_non_lewis_occupancy,
    lewis.rydberg_non_lewis_occupancy
  );
  const nonLewisPercent = totalLewis !== null && totalNonLewis !== null && totalLewis + totalNonLewis > 0
    ? totalNonLewis / (totalLewis + totalNonLewis) * 100
    : null;
  const blockIndex = firstNumber(nbo.nbo_block_index);
  const blockCount = firstNumber(nbo.nbo_block_count);
  const lineStart = firstNumber(nbo.line_start);
  const isFinalSelection = nbo.is_final_cycle === true || nbo.is_after_final_stationary === true;
  const readiness = new Map(readinessCards.map((card) => [card.key, card]));
  const archiveCard = readiness.get("archive");
  const surfaceCard = readiness.get("surface");
  const e2Rows = interactions.filter((row) => row.e2 !== null);
  const topInteraction = e2Rows[0] ?? interactions[0] ?? null;
  const chargeNet = chargeRows.reduce((sum, row) => sum + row.charge, 0);
  const chargeMin = chargeRows.length ? Math.min(...chargeRows.map((row) => row.charge)) : null;
  const chargeMax = chargeRows.length ? Math.max(...chargeRows.map((row) => row.charge)) : null;
  const warnings = getArray(nbo.warnings).map(String).filter(Boolean);
  const hasLocalizedModel = orbitals.length > 0 && classRows.length > 0;
  const hasNpa = chargeRows.length > 0;
  const hasProvenance = blockIndex !== null && blockCount !== null;
  const hasInterpretationCore = hasLocalizedModel && hasNpa;
  const hasE2 = e2Rows.length > 0;
  const blockLabel = hasProvenance
    ? `${Math.round(blockIndex)}/${Math.round(blockCount)}`
    : shortValue(nbo.nbo_block_index) !== "N/A"
      ? shortValue(nbo.nbo_block_index)
      : "parser-selected";
  const selectedDensity = nboDensityLabel(nbo);
  const classSummary = classRows
    .slice(0, 4)
    .map((row) => `${row.label} ${row.count}`)
    .join(" / ");
  const verdict = hasInterpretationCore
    ? hasE2
      ? "Localized wavefunction model ready with NPA and E(2) support"
      : "Localized wavefunction model ready; E(2) ranking absent"
    : hasLocalizedModel || hasNpa
      ? "Partial NBO evidence; constrain the chemical language"
      : "NBO payload needs more printed evidence before interpretation";
  const tone: NboGateTone = hasInterpretationCore && hasProvenance && !warnings.length
    ? "good"
    : hasInterpretationCore
      ? "warn"
      : "muted";
  const claim = hasInterpretationCore && hasE2
    ? "Use the localized wavefunction model for NPA charge context, Lewis/NBO occupancy, and ranked donor-acceptor E(2) interactions."
    : hasInterpretationCore
      ? "Use NPA charges and localized orbital classes, but do not rank donor-acceptor stabilization without printed E(2) rows."
      : hasNpa
        ? "Use NPA natural charges only as model-derived population descriptors until localized NBO rows are available."
        : "Treat this as provenance only until NPA and localized NBO tables are printed.";
  const recommendation = hasE2
    ? "Report donor, acceptor, E(2), energy gap, and Fock coupling for any hyperconjugation or charge-transfer claim."
    : "For donor-acceptor claims, request the NBO second-order perturbation table; for figures, preserve the jobname.nbo sidecar.";
  const caveat = "NBO/NPA partitions are a selected-density localization model, not an observable; quote scheme, density, block, and limitations.";

  const evidence: NboGateRow[] = [
    {
      key: "provenance",
      label: "Block provenance",
      value: `block ${blockLabel}`,
      detail: `${selectedDensity}${lineStart !== null ? ` from line ${Math.round(lineStart)}` : ""}; ${isFinalSelection ? "final/stationary selection" : "parser-selected printed block"}.`,
      tone: hasProvenance && (blockCount ?? 1) <= 1 ? "good" : hasProvenance ? "warn" : "muted"
    },
    {
      key: "density",
      label: "Density context",
      value: selectedDensity,
      detail: nboBlocks.length > 1
        ? `${nboBlocks.length} NBO block(s) were printed; report why this block is being interpreted.`
        : "Interpretation follows the parser-selected density/stage/root context.",
      tone: nboBlocks.length > 1 || !isFinalSelection ? "warn" : "good"
    },
    {
      key: "localized",
      label: "Localized basis",
      value: orbitals.length ? `${orbitals.length} NBO(s), ${classRows.length} class(es)` : "not parsed",
      detail: classSummary || "Print the NBO/NBOSUM tables before assigning bonds, lone pairs, or acceptors.",
      tone: orbitals.length ? "good" : "muted"
    },
    {
      key: "overlay",
      label: "Molecule overlay",
      value: atoms.length ? `${atoms.length} atom geometry` : "coordinates missing",
      detail: `${orbitals.filter(orbital => nboOrbitalMappingStatus(orbital, atoms) === "mapped").length}/${orbitals.length} NBO row(s) have a supported complete atom mapping. Unmapped records remain in the table and export.`,
      tone: orbitals.some(orbital => nboOrbitalMappingStatus(orbital, atoms) === "mapped") ? "good" : "muted"
    },
    {
      key: "npa",
      label: "NPA natural charges",
      value: chargeRows.length
        ? `${chargeRows.length} atom(s), net ${formatNumber(chargeNet, 4, " e")}`
        : "not parsed",
      detail: chargeRows.length && chargeMin !== null && chargeMax !== null
        ? `Charge span ${formatNumber(chargeMin, 4, " e")} to ${formatNumber(chargeMax, 4, " e")}; compare schemes before strong charge-transfer language.`
        : "Natural population analysis rows are required for charge statements.",
      tone: chargeRows.length ? "good" : "muted"
    },
    {
      key: "lewis",
      label: "Lewis occupancy",
      value: totalLewis !== null
        ? `${formatNumber(totalLewis, 3, " e")} Lewis`
        : "not parsed",
      detail: totalNonLewis !== null
        ? `${formatNumber(totalNonLewis, 3, " e")} non-Lewis${nonLewisPercent !== null ? ` (${formatNumber(nonLewisPercent, 2, "%")})` : ""}; high non-Lewis population needs explicit delocalization evidence.`
        : "Use class occupancies and non-Lewis population together when judging resonance or hyperconjugation.",
      tone: totalLewis === null ? "muted" : nonLewisPercent !== null && nonLewisPercent > 5 ? "warn" : "good"
    },
    {
      key: "e2",
      label: "E(2) donor-acceptor table",
      value: hasE2
        ? `${e2Rows.length} ranked row(s)`
        : "not printed",
      detail: topInteraction?.e2 !== null && topInteraction
        ? `${topInteraction.donor} -> ${topInteraction.acceptor}: E(2) ${formatNumber(topInteraction.e2, 2, " kcal/mol")}, gap ${formatNullableNumber(topInteraction.gap, 3)} au, F ${formatNullableNumber(topInteraction.fock, 3)} au.`
        : "Do not infer donor-acceptor stabilization from NPA charges or orbital labels alone.",
      tone: hasE2 ? "good" : "warn"
    },
    {
      key: "cmo",
      label: "CMO/NBO bridge",
      value: cmoRows.length ? `${cmoRows.length} frontier row(s)` : "not printed",
      detail: cmoRows.length
        ? `Dominant frontier character starts with ${cmoRows[0].dominant}; keep canonical delocalization visible.`
        : "CMO/NBO rows are needed when connecting localized NBO language to HOMO/LUMO or frontier-orbital claims.",
      tone: cmoRows.length ? "good" : "warn"
    },
    {
      key: "surface",
      label: "Surface/archive handoff",
      value: archiveCard?.ready ? archiveCard.detail : surfaceCard?.detail ?? "jobname.nbo needed",
      detail: "ORCA writes NBO orbitals to jobname.nbo; use orca_plot for surface evidence and report any figure isovalue.",
      tone: archiveCard?.ready ? "good" : "muted"
    }
  ];

  const reportRows: NboGateRow[] = [
    {
      key: "minimum-report",
      label: "Minimum report",
      value: "method, basis, density, block",
      detail: "Include NBO program/output source, selected density/stage/root, block index, and whether the selection is final.",
      tone: hasProvenance ? "good" : "warn"
    },
    {
      key: "charge-report",
      label: "Charge reporting",
      value: hasNpa ? "NPA scheme available" : "NPA missing",
      detail: "Call them NPA natural charges; do not present them as formal oxidation states or observables.",
      tone: hasNpa ? "good" : "muted"
    },
    {
      key: "donor-report",
      label: "Donor-acceptor reporting",
      value: hasE2 ? "E(2), gap, Fock available" : "E(2) absent",
      detail: "E(2) rankings require the second-order perturbation table and a well-defined one-electron operator.",
      tone: hasE2 ? "good" : "warn"
    },
    {
      key: "surface-report",
      label: "Orbital surface reporting",
      value: archiveCard?.ready ? "archive/sidecar named" : "sidecar not confirmed",
      detail: `Use ${archiveCard?.ready ? archiveCard.detail : "jobname.nbo"} with orca_plot before publishing localized-orbital images.`,
      tone: archiveCard?.ready ? "good" : "muted"
    }
  ];

  return {
    tone,
    verdict,
    claim,
    recommendation,
    caveat,
    evidence,
    reportRows
  };
}
