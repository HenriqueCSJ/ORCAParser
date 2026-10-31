import { useEffect, useMemo, useState } from "react";

import { resolveMoleculeGraph } from "../api";
import type { MoleculeGraphResponse, PropertiesResponse, WorkbenchJob } from "../api";
import type {
  BondOrderSource,
  ChargeSpinKind,
  ChargeSpinAtomValue,
  ChargeSpinScheme,
  GeometryAtom,
  GeometryBond,
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRepresentationMode,
  PopulationClaimLanguageRow,
  PopulationClaimRouteMatrixManifest,
  PopulationClaimRouteRow,
  PopulationGateRow,
  PopulationInterpretationGate,
  PopulationPoint,
  PopulationReportProtocolManifest,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { buildBondOrderSources } from "./BondingWorkspace";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { MoleculeViewer } from "./MoleculeViewer";
import { MoleculeProjectedGeometryLayer, projectMoleculeDrawingAtoms } from "./MoleculeProjectedGeometryLayer";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import {
  buildCovalentComponentBonds,
  molecularComponents
} from "./moleculeConnectivity";
import {
  elementColor,
  elementStroke
} from "./moleculeElementPalettes";
import {
  atomFromParsedBondIndex,
  inferParserBondIndexBase
} from "./moleculeAtomIndexing";
import {
  inferMolecularCharge,
  inferMolecularMultiplicity
} from "./moleculeReadouts";
import {
  buildMoleculeLabelPlacements
} from "./moleculeLabelLayout";
import {
  hiddenHydrogenRows
} from "./moleculeSceneProjection";
import {
  moleculeAtomRadius
} from "./moleculeViewerModel";
import { buildPopulationPoints, populationKindLabel, populationSchemeLabel, populationValueSign } from "./PopulationShared";
import { populationPairwiseStatistics } from "./populationPairwiseModel";
import {
  clamp,
  collectColumns,
  compactTableTitle,
  downloadCsv,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  formatSignedNumber,
  getRecord,
  interpolateRgb,
  parseFiniteNumberInput,
  populationDivergingColor,
  safeFileName,
  shortValue,
  truncateText,
  toNumber
} from "./workbenchShared";
import { downloadSvgElement } from "./workbenchSvgExport";
import {
  getDipoleObject,
  getPopulationColumns,
  isPopulationTable
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import {
  buildPopulationConsensusRows,
  buildPopulationDescriptorRows,
  buildPopulationExplorerManifest,
  buildPopulationGroupRows,
  buildPopulationPairMetrics,
  buildPopulationRelationshipRows,
  buildPopulationSchemeContexts,
  populationAtomExportRows,
  populationBalanceLabel,
  populationConsensusExportRows,
  populationDescriptorExportRows,
  populationDescriptorFileStem,
  populationGroupExportRows,
  populationMultiplicitySpinTarget,
  populationPairMetricExportRows,
  populationRelationshipExportRows,
  populationSchemeSortLabel,
  populationTableValueSummary,
  type PopulationConsensusRow,
  type PopulationDescriptorRow,
  type PopulationGroupRow,
  type PopulationPairMetric,
  type PopulationRelationshipRow,
  type PopulationSchemeContext
} from "./populationAnalysisModel";

export type PopulationBondBuilder = (
  atoms: GeometryAtom[],
  properties: PropertiesResponse | null,
  activeSource?: BondOrderSource | null,
  bondOrderCutoff?: number
) => GeometryBond[];

type PopulationMapMode = "value" | "delta" | "spread" | "zscore" | "sign";
type PopulationMapLayout = "viewer" | "rdkit" | "skeletal";
type PopulationMapLabelMode = "auto" | "selected" | "pinned" | "none";
type PopulationMapPaletteKey = "auto" | "charge" | "spin" | "deviation" | "classic-esp";
type PopulationResolvedMapPaletteKey = Exclude<PopulationMapPaletteKey, "auto">;
type PopulationAtomFilter = "all" | "top-deviation" | "sign-flip" | `element:${string}`;
type PopulationAtomSortKey = "map" | "spread" | "delta" | "atom";

type PopulationAtomComparisonRow = {
  key: string;
  atomRow: number;
  label: string;
  symbol: string;
  componentLabel: string;
  activeValue: number | null;
  referenceValue: number | null;
  delta: number | null;
  consensusMean: number | null;
  spread: number | null;
  standardDeviation: number | null;
  zScore: number | null;
  signClass: "consistent" | "sign-flip" | "near-zero" | "single";
  schemeCount: number;
  largestDelta: number | null;
  largestDeltaPair: string;
  coordinationNumber: number;
  meanBondOrder: number | null;
  values: ChargeSpinAtomValue[];
};

type PopulationMapPalette = {
  key: PopulationResolvedMapPaletteKey;
  label: string;
  shortLabel: string;
  negative: string;
  zero: string;
  positive: string;
  magnitudeLow: string;
  magnitudeHigh: string;
  stable: string;
  nearZero: string;
  signFlip: string;
  provenance: string;
};

const POPULATION_MAP_PALETTES: Record<PopulationResolvedMapPaletteKey, PopulationMapPalette> = {
  charge: {
    key: "charge",
    label: "Charge: teal / white / rose",
    shortLabel: "charge",
    negative: "#007a8a",
    zero: "#fbfdff",
    positive: "#b91c5c",
    magnitudeLow: "#f8fafc",
    magnitudeHigh: "#5b6f92",
    stable: "#64748b",
    nearZero: "#d97706",
    signFlip: "#b91c5c",
    provenance: "Signed population-charge palette: negative/electron-rich in teal, near-zero light, positive/electron-poor in rose."
  },
  spin: {
    key: "spin",
    label: "Spin: indigo / white / amber",
    shortLabel: "spin",
    negative: "#3156a3",
    zero: "#fbfdff",
    positive: "#c76a16",
    magnitudeLow: "#f8fafc",
    magnitudeHigh: "#6f4bb7",
    stable: "#64748b",
    nearZero: "#c0840c",
    signFlip: "#6d28d9",
    provenance: "Signed local-spin palette kept distinct from charge: spin imbalance in indigo/amber, near-zero light."
  },
  deviation: {
    key: "deviation",
    label: "Deviation: blue / white / orange",
    shortLabel: "deviation",
    negative: "#2563eb",
    zero: "#fbfdff",
    positive: "#ea580c",
    magnitudeLow: "#f8fafc",
    magnitudeHigh: "#7c3aed",
    stable: "#64748b",
    nearZero: "#f59e0b",
    signFlip: "#111827",
    provenance: "Comparison palette for deltas, z-scores, spread, and sign instability; magnitude-only maps use pale-to-violet."
  },
  "classic-esp": {
    key: "classic-esp",
    label: "Classic ESP: red / white / blue",
    shortLabel: "classic ESP",
    negative: "#b91c1c",
    zero: "#fbfdff",
    positive: "#1d4ed8",
    magnitudeLow: "#f8fafc",
    magnitudeHigh: "#475569",
    stable: "#64748b",
    nearZero: "#d97706",
    signFlip: "#111827",
    provenance: "Familiar ESP-style convention: negative regions red, positive regions blue, near-zero light."
  }
};

const POPULATION_MAP_PALETTE_ORDER: PopulationMapPaletteKey[] = ["auto", "charge", "spin", "deviation", "classic-esp"];

export function PopulationWorkspace({
  job,
  tables,
  properties,
  visibleKeys,
  buildMoleculeBonds
}: {
  job: WorkbenchJob | null;
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  buildMoleculeBonds: PopulationBondBuilder;
}) {
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = useMemo(() => geometryTable ? extractGeometryAtoms(geometryTable) : [], [geometryTable]);
  const populationTables = tables.filter(isPopulationTable);
  const contexts = useMemo(() => buildPopulationSchemeContexts(properties, tables, atoms), [atoms, properties, tables]);
  const chargeContexts = contexts.filter((context) => context.scheme.kind === "charge");
  const spinContexts = contexts.filter((context) => context.scheme.kind === "spin");
  const [kind, setKind] = useState<ChargeSpinKind>(chargeContexts.length || !spinContexts.length ? "charge" : "spin");
  const activeContexts = contexts.filter((context) => context.scheme.kind === kind);
  const [schemeId, setSchemeId] = useState("");
  const activeContext = activeContexts.find((context) => context.scheme.id === schemeId) ?? activeContexts[0] ?? null;
  const activeScheme = activeContext?.scheme ?? null;
  const [referenceSchemeId, setReferenceSchemeId] = useState("");
  const referenceScheme = activeContexts.find((context) => context.scheme.id === referenceSchemeId)?.scheme
    ?? activeContexts.find((context) => context.scheme.id !== activeScheme?.id)?.scheme
    ?? activeScheme;
  const [mapMode, setMapMode] = useState<PopulationMapMode>("value");
  const [atomFilter, setAtomFilter] = useState<PopulationAtomFilter>("all");
  const [atomSortKey, setAtomSortKey] = useState<PopulationAtomSortKey>("map");
  const [selectedAtomRow, setSelectedAtomRow] = useState<number | null>(null);
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showAtomLabels, setShowAtomLabels] = useState(true);
  const [bondOrderSourceKey, setBondOrderSourceKey] = useState("");
  const [bondOrderCutoffText, setBondOrderCutoffText] = useState("0.05");
  const bondOrderCutoff = clamp(parseFiniteNumberInput(bondOrderCutoffText, 0.05), 0, 5);
  const bondOrderSources = useMemo(() => buildBondOrderSources(properties, atoms), [atoms, properties]);
  const activeBondOrderSource = bondOrderSources.find((source) => source.key === bondOrderSourceKey) ?? bondOrderSources[0] ?? null;
  const bonds = useMemo(
    () => buildMoleculeBonds(atoms, properties, activeBondOrderSource, bondOrderCutoff),
    [activeBondOrderSource, atoms, bondOrderCutoff, buildMoleculeBonds, properties]
  );
  const pairMetrics = useMemo(
    () => buildPopulationPairMetrics(activeContexts.map((context) => context.scheme)),
    [activeContexts]
  );
  const consensusRows = useMemo(
    () => buildPopulationConsensusRows(activeContexts.map((context) => context.scheme)),
    [activeContexts]
  );
  const groupRows = useMemo(
    () => buildPopulationGroupRows(activeScheme, atoms, bonds),
    [activeScheme, atoms, bonds]
  );
  const relationshipRows = useMemo(
    () => buildPopulationRelationshipRows(activeScheme, atoms, bonds),
    [activeScheme, atoms, bonds]
  );
  const descriptorRows = useMemo(() => buildPopulationDescriptorRows(tables), [tables]);
  const atomComparisonRows = useMemo(
    () => buildPopulationAtomComparisonRows(activeScheme, referenceScheme, activeContexts.map((context) => context.scheme), atoms, bonds),
    [activeContexts, activeScheme, atoms, bonds, referenceScheme]
  );
  const filteredAtomRows = useMemo(
    () => filterPopulationAtomComparisonRows(atomComparisonRows, atomFilter, atomSortKey, mapMode),
    [atomComparisonRows, atomFilter, atomSortKey, mapMode]
  );
  const selectedAtomRowData = selectedAtomRow === null ? null : atomComparisonRows.find((row) => row.atomRow === selectedAtomRow) ?? null;
  const elementFilterOptions = useMemo(
    () => Array.from(new Set(atomComparisonRows.map((row) => row.symbol).filter(Boolean))).sort((left, right) => left.localeCompare(right)),
    [atomComparisonRows]
  );
  const expectedCharge = inferMolecularCharge(properties);
  const expectedMultiplicity = inferMolecularMultiplicity(properties);
  const expectedSpin = populationMultiplicitySpinTarget(expectedMultiplicity);
  const manifest = useMemo(
    () => buildPopulationExplorerManifest({
      activeContext,
      contexts,
      pairMetrics,
      consensusRows,
      groupRows,
      relationshipRows,
      descriptorRows,
      bondSources: bondOrderSources
    }),
    [activeContext, bondOrderSources, consensusRows, contexts, descriptorRows, groupRows, pairMetrics, relationshipRows]
  );
  const activeTable = activeContext
    ? populationTables.find((table) => table.title.includes(activeContext.scheme.label) || table.path.toLowerCase().includes(activeContext.scheme.label.toLowerCase())) ?? populationTables[0] ?? null
    : populationTables[0] ?? null;

  useEffect(() => {
    if (kind === "charge" && !chargeContexts.length && spinContexts.length) {
      setKind("spin");
    }
    if (kind === "spin" && !spinContexts.length && chargeContexts.length) {
      setKind("charge");
    }
  }, [chargeContexts.length, kind, spinContexts.length]);

  useEffect(() => {
    if (activeContexts.length && !activeContexts.some((context) => context.scheme.id === schemeId)) {
      setSchemeId(activeContexts[0].scheme.id);
    }
    if (!activeContexts.length && schemeId) {
      setSchemeId("");
    }
  }, [activeContexts, schemeId]);

  useEffect(() => {
    if (!activeContexts.length) {
      if (referenceSchemeId) {
        setReferenceSchemeId("");
      }
      return;
    }
    if (!activeContexts.some((context) => context.scheme.id === referenceSchemeId)) {
      const fallback = activeContexts.find((context) => context.scheme.id !== activeScheme?.id) ?? activeContexts[0];
      setReferenceSchemeId(fallback.scheme.id);
    }
  }, [activeContexts, activeScheme?.id, referenceSchemeId]);

  useEffect(() => {
    if (selectedAtomRow !== null && !atomComparisonRows.some((row) => row.atomRow === selectedAtomRow)) {
      setSelectedAtomRow(null);
    }
  }, [atomComparisonRows, selectedAtomRow]);

  useEffect(() => {
    if (bondOrderSources.length && !bondOrderSources.some((source) => source.key === bondOrderSourceKey)) {
      setBondOrderSourceKey(bondOrderSources[0].key);
    }
    if (!bondOrderSources.length && bondOrderSourceKey) {
      setBondOrderSourceKey("");
    }
  }, [bondOrderSourceKey, bondOrderSources]);

  if (!contexts.length && !populationTables.length) {
    return (
      <DomainEmpty
        title="No population table was detected"
        body="The selected data did not expose atom-indexed charges, spin populations, NPA summaries, reduced populations, or bond-order context suitable for the Population Analysis Explorer."
        fallback={properties ? <DomainWorkspace view="populations" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  return (
    <div className="domain-visual-workspace population-analysis-workspace">
      <PopulationExplorerHero
        contexts={contexts}
        activeContext={activeContext}
        pairMetrics={pairMetrics}
        consensusRows={consensusRows}
        groupRows={groupRows}
        relationshipRows={relationshipRows}
        descriptorRows={descriptorRows}
        bondOrderSources={bondOrderSources}
        expectedCharge={expectedCharge}
        expectedSpin={expectedSpin}
      />

      {atoms.length && activeContext ? (
        <MoleculeViewer
          job={job}
          atoms={atoms}
          bonds={bonds}
          projection={projection}
          showLabels={showAtomLabels}
          propertySchemes={activeContexts.map((context) => context.scheme)}
          preferredPropertySchemeId={activeContext.scheme.id}
          bondOrderSources={bondOrderSources}
          activeBondOrderSource={activeBondOrderSource}
          activeBondOrderSourceKey={activeBondOrderSource?.key ?? ""}
          bondOrderCutoff={bondOrderCutoff}
          bondOrderCutoffText={bondOrderCutoffText}
          dipole={getDipoleObject(properties)}
          properties={properties}
          initialRepresentationMode="ball-stick"
          initialShowBondOrders={false}
          initialShowBondOrderLabels={false}
          onProjectionChange={setProjection}
          onShowLabelsChange={setShowAtomLabels}
          onBondOrderSourceKeyChange={setBondOrderSourceKey}
          onBondOrderCutoffTextChange={setBondOrderCutoffText}
        />
      ) : (
        <section className="population-viewer-empty">
          <div className="panel-headline">
            <div>
              <p className="eyebrow">Molecule overlay</p>
              <h3>No atom-indexed scheme is available for the shared viewer</h3>
            </div>
          </div>
          <p className="quiet-text">Descriptor tables are still available below, but the molecule overlay needs atom-indexed charge or spin-population rows.</p>
        </section>
      )}

      <section className="population-control-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Comparison controls</p>
            <h3>{activeContext ? `${activeContext.scheme.label} map and plots` : "Descriptor tables only"}</h3>
          </div>
          <div className="population-control-actions">
            <button type="button" className={kind === "charge" ? "selected" : ""} disabled={!chargeContexts.length} onClick={() => setKind("charge")}>
              Charge
            </button>
            <button type="button" className={kind === "spin" ? "selected" : ""} disabled={!spinContexts.length} onClick={() => setKind("spin")}>
              Spin population
            </button>
          </div>
        </div>
        <div className="population-control-grid">
          <label>
            Primary scheme
            <select value={activeContext?.scheme.id ?? ""} disabled={!activeContexts.length} onChange={(event) => setSchemeId(event.target.value)}>
              {activeContexts.map((context) => (
                <option key={context.scheme.id} value={context.scheme.id}>
                  {populationSchemeSortLabel(context)}
                </option>
              ))}
            </select>
          </label>
          <label>
            Reference scheme
            <select value={referenceScheme?.id ?? ""} disabled={!activeContexts.length} onChange={(event) => setReferenceSchemeId(event.target.value)}>
              {activeContexts.map((context) => (
                <option key={context.scheme.id} value={context.scheme.id}>
                  {context.scheme.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Map quantity
            <select value={mapMode} onChange={(event) => setMapMode(event.target.value as PopulationMapMode)}>
              <option value="value">primary value</option>
              <option value="delta">primary - reference</option>
              <option value="spread">scheme spread</option>
              <option value="zscore">within-element z-score</option>
              <option value="sign">sign instability</option>
            </select>
          </label>
          <label>
            Atom subset
            <select value={atomFilter} onChange={(event) => setAtomFilter(event.target.value as PopulationAtomFilter)}>
              <option value="all">all mapped atoms</option>
              <option value="top-deviation">top deviations</option>
              <option value="sign-flip">sign flips</option>
              {elementFilterOptions.map((symbol) => (
                <option key={symbol} value={`element:${symbol}`}>{symbol} atoms</option>
              ))}
            </select>
          </label>
          <label>
            Sort atoms
            <select value={atomSortKey} onChange={(event) => setAtomSortKey(event.target.value as PopulationAtomSortKey)}>
              <option value="map">map intensity</option>
              <option value="spread">scheme spread</option>
              <option value="delta">delta vs reference</option>
              <option value="atom">atom index</option>
            </select>
          </label>
          <label>
            Bond context
            <select value={activeBondOrderSource?.key ?? ""} disabled={!bondOrderSources.length} onChange={(event) => setBondOrderSourceKey(event.target.value)}>
              {bondOrderSources.length ? bondOrderSources.map((source) => (
                <option key={source.key} value={source.key}>{source.shortLabel}</option>
              )) : <option value="">No bond-order source</option>}
            </select>
          </label>
          <label>
            Bond cutoff
            <input value={bondOrderCutoffText} inputMode="decimal" onChange={(event) => setBondOrderCutoffText(event.target.value)} />
          </label>
          <span className="quiet-text">{populationBalanceLabel(activeContext, expectedCharge, expectedSpin)}</span>
        </div>
      </section>

      {atoms.length && activeScheme ? (
        <PopulationFieldMap
          atoms={atoms}
          bonds={bonds}
          projection={projection}
          activeScheme={activeScheme}
          referenceScheme={referenceScheme}
          rows={filteredAtomRows}
          allRows={atomComparisonRows}
          mapMode={mapMode}
          molecularCharge={expectedCharge}
          molecularMultiplicity={expectedMultiplicity}
          selectedAtomRow={selectedAtomRow}
          onSelectAtom={setSelectedAtomRow}
        />
      ) : null}

      <div className="population-plot-grid">
        <PopulationDeviationBars rows={filteredAtomRows} mapMode={mapMode} selectedAtomRow={selectedAtomRow} onSelectAtom={setSelectedAtomRow} />
        <PopulationDistributionOverlay activeScheme={activeScheme} referenceScheme={referenceScheme} />
        <PopulationPairwisePanel rows={pairMetrics} />
        <PopulationPairwiseScatter
          activeScheme={activeScheme}
          referenceScheme={referenceScheme}
          rows={filteredAtomRows}
          selectedAtomRow={selectedAtomRow}
          onSelectAtom={setSelectedAtomRow}
        />
        <PopulationDisagreementHeatmap schemes={activeContexts.map((context) => context.scheme)} rows={pairMetrics} />
        <PopulationGroupPanel activeContext={activeContext} rows={groupRows} />
        <PopulationRelationshipPanel activeContext={activeContext} rows={relationshipRows} />
        <PopulationAtomComparisonTable rows={filteredAtomRows} activeScheme={activeScheme} referenceScheme={referenceScheme} selectedAtomRow={selectedAtomRow} selectedAtomRowData={selectedAtomRowData} onSelectAtom={setSelectedAtomRow} />
      </div>

      <PopulationExportPanel
        activeContext={activeContext}
        atomRows={filteredAtomRows}
        pairMetrics={pairMetrics}
        consensusRows={consensusRows}
        groupRows={groupRows}
        relationshipRows={relationshipRows}
        descriptorRows={descriptorRows}
        manifest={manifest}
      />

      {activeTable && (
        <section className="population-table-panel">
          <div className="panel-headline">
            <div>
              <p className="eyebrow">Parser-backed table</p>
              <h3>{activeTable.title}</h3>
            </div>
            <span className="quiet-text">{populationTableValueSummary(activeTable)}</span>
          </div>
          <TablePreview table={activeTable} maxRows={10} />
        </section>
      )}
    </div>
  );
}

function PopulationExplorerHero({
  contexts,
  activeContext,
  pairMetrics,
  consensusRows,
  groupRows,
  relationshipRows,
  descriptorRows,
  bondOrderSources,
  expectedCharge,
  expectedSpin
}: {
  contexts: PopulationSchemeContext[];
  activeContext: PopulationSchemeContext | null;
  pairMetrics: PopulationPairMetric[];
  consensusRows: PopulationConsensusRow[];
  groupRows: PopulationGroupRow[];
  relationshipRows: PopulationRelationshipRow[];
  descriptorRows: PopulationDescriptorRow[];
  bondOrderSources: BondOrderSource[];
  expectedCharge: number | null;
  expectedSpin: number | null;
}) {
  const chargeCount = contexts.filter((context) => context.scheme.kind === "charge").length;
  const spinCount = contexts.filter((context) => context.scheme.kind === "spin").length;
  const signFlipPairs = pairMetrics.filter((row) => row.signFlipCount > 0).length;
  const worstConsensus = consensusRows[0] ?? null;
  return (
    <section className="population-explorer-hero">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Population Analysis Explorer</p>
          <h3>{activeContext ? `${activeContext.scheme.label} ${activeContext.scheme.kind}` : "Population descriptors"}</h3>
        </div>
        <span className="quiet-text">
          Atom values, scheme deviations, uncertainty, group sums, and molecular maps from parser-backed population descriptors.
        </span>
      </div>
      <div className="population-explorer-metric-grid">
        <article className="metric-card population-explorer-metric">
          <span>Schemes</span>
          <strong>{chargeCount} / {spinCount}</strong>
          <small>charge / spin population descriptors</small>
        </article>
        <article className="metric-card population-explorer-metric">
          <span>Active balance</span>
          <strong>{activeContext ? formatNullableNumber(activeContext.scheme.net, 4) : "N/A"}</strong>
          <small>{activeContext?.scheme.kind === "charge" ? `expected charge ${formatNullableNumber(expectedCharge, 0)}` : `expected 2S ${formatNullableNumber(expectedSpin, 3)}`}</small>
        </article>
        <article className={signFlipPairs ? "metric-card population-explorer-metric warn" : "metric-card population-explorer-metric"}>
          <span>Scheme sensitivity</span>
          <strong>{pairMetrics.length}</strong>
          <small>{signFlipPairs ? `${signFlipPairs} pair(s) with sign flips` : "pairwise comparisons ready"}</small>
        </article>
        <article className={worstConsensus?.signClass === "sign-flip" ? "metric-card population-explorer-metric warn" : "metric-card population-explorer-metric"}>
          <span>Worst atom spread</span>
          <strong>{worstConsensus ? worstConsensus.label : "N/A"}</strong>
          <small>{worstConsensus ? `spread ${formatNullableNumber(worstConsensus.spread, 4)}` : "needs overlapping schemes"}</small>
        </article>
        <article className="metric-card population-explorer-metric">
          <span>Groups</span>
          <strong>{groupRows.length}</strong>
          <small>element and component summaries</small>
        </article>
        <article className="metric-card population-explorer-metric">
          <span>Bond context</span>
          <strong>{bondOrderSources.length}</strong>
          <small>{relationshipRows.length} atom relationship row(s)</small>
        </article>
        <article className="metric-card population-explorer-metric">
          <span>Shell/frontier rows</span>
          <strong>{descriptorRows.length}</strong>
          <small>reduced or frontier population descriptors</small>
        </article>
      </div>
    </section>
  );
}

function PopulationFieldMap({
  atoms,
  bonds,
  projection,
  activeScheme,
  referenceScheme,
  rows,
  allRows,
  mapMode,
  molecularCharge,
  molecularMultiplicity,
  selectedAtomRow,
  onSelectAtom
}: {
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  projection: MoleculeProjection;
  activeScheme: ChargeSpinScheme;
  referenceScheme: ChargeSpinScheme | null;
  rows: PopulationAtomComparisonRow[];
  allRows: PopulationAtomComparisonRow[];
  mapMode: PopulationMapMode;
  molecularCharge: number | null;
  molecularMultiplicity: number | null;
  selectedAtomRow: number | null;
  onSelectAtom: (atomRow: number | null) => void;
}) {
  const width = 1040;
  const height = Math.round(clamp(360 + Math.sqrt(atoms.length || 1) * 18, 430, 620));
  const [mapLayout, setMapLayout] = useState<PopulationMapLayout>("viewer");
  const [mapPaletteKey, setMapPaletteKey] = useState<PopulationMapPaletteKey>("auto");
  const [labelMode, setLabelMode] = useState<PopulationMapLabelMode>("auto");
  const [labelLimit, setLabelLimit] = useState(8);
  const [pinnedLabelRows, setPinnedLabelRows] = useState<Set<number>>(() => new Set());
  const [hideMapHydrogens, setHideMapHydrogens] = useState(false);
  const [hideMapCarbonHydrogens, setHideMapCarbonHydrogens] = useState(false);
  const [rdkitLayout, setRdkitLayout] = useState<MoleculeGraphResponse | null>(null);
  const [rdkitStatus, setRdkitStatus] = useState<"idle" | "loading" | "ready" | "fallback">("idle");
  const [rdkitMessage, setRdkitMessage] = useState("");
  const resolvedPaletteKey = resolvePopulationMapPalette(mapPaletteKey, mapMode, activeScheme.kind);
  const mapPalette = POPULATION_MAP_PALETTES[resolvedPaletteKey];
  const hiddenMapRows = useMemo(
    () => hiddenHydrogenRows(atoms, bonds, hideMapHydrogens, hideMapCarbonHydrogens),
    [atoms, bonds, hideMapCarbonHydrogens, hideMapHydrogens]
  );
  const visibleAtoms = useMemo(
    () => atoms.filter((atom) => !hiddenMapRows.has(atom.row)),
    [atoms, hiddenMapRows]
  );
  const visibleBonds = useMemo(
    () => bonds.filter((bond) => !hiddenMapRows.has(bond.from.row) && !hiddenMapRows.has(bond.to.row)),
    [bonds, hiddenMapRows]
  );
  const visibleRows = useMemo(
    () => rows.filter((row) => !hiddenMapRows.has(row.atomRow)),
    [hiddenMapRows, rows]
  );
  const visibleAllRows = useMemo(
    () => allRows.filter((row) => !hiddenMapRows.has(row.atomRow)),
    [allRows, hiddenMapRows]
  );
  const hiddenMapAtomCount = hiddenMapRows.size;
  const needsRdkitLayout = mapLayout === "rdkit" || mapLayout === "skeletal";
  const rdkitPayload = useMemo(
    () => ({
      atoms: visibleAtoms.map((atom) => ({
        row: atom.row,
        symbol: atom.symbol,
        x: atom.xAng,
        y: atom.yAng,
        z: atom.zAng
      })),
      bonds: visibleBonds.map((bond) => ({
        from_row: bond.from.row,
        to_row: bond.to.row,
        bond_order: bond.bondOrder
      })),
      charge: molecularCharge,
      multiplicity: molecularMultiplicity,
      include_mol_block: false,
      include_smiles: false,
      prefer_parser: true
    }),
    [molecularCharge, molecularMultiplicity, visibleAtoms, visibleBonds]
  );
  const rdkitLayoutKey = useMemo(
    () => [
      rdkitPayload.atoms.map((atom) => `${atom.row}:${atom.symbol}:${atom.x}:${atom.y}:${atom.z}`).join("|"),
      rdkitPayload.bonds.map((bond) => `${bond.from_row}:${bond.to_row}:${bond.bond_order ?? ""}`).sort().join("|"),
      `${rdkitPayload.charge ?? ""}:${rdkitPayload.multiplicity ?? ""}`
    ].join("::"),
    [rdkitPayload]
  );

  useEffect(() => {
    if (!needsRdkitLayout) {
      setRdkitStatus("idle");
      setRdkitMessage("");
      return undefined;
    }
    if (!rdkitPayload.atoms.length) {
      setRdkitStatus("fallback");
      setRdkitMessage("No atoms are available for RDKit depiction.");
      return undefined;
    }
    let cancelled = false;
    setRdkitStatus("loading");
    setRdkitMessage(mapLayout === "skeletal" ? "Generating skeletal line-angle layout..." : "Generating RDKit 2D layout...");
    resolveMoleculeGraph(rdkitPayload)
      .then((response) => {
        if (cancelled) {
          return;
        }
        setRdkitLayout(response);
        if (response.rdkit_available && response.coordinates.length === rdkitPayload.atoms.length && !response.selected_source.includes("conflict")) {
          setRdkitStatus("ready");
          setRdkitMessage(`RDKit ${response.rdkit_version ?? ""} ${response.selected_source.replace(/_/g, " ")}, ${response.bond_count} bond(s)`);
        } else {
          setRdkitStatus("fallback");
          setRdkitMessage(response.error || response.warnings[0] || "RDKit layout unavailable; using viewer projection.");
        }
      })
      .catch((error: Error) => {
        if (cancelled) {
          return;
        }
        setRdkitStatus("fallback");
        setRdkitMessage(error.message || "RDKit layout request failed; using viewer projection.");
      });
    return () => {
      cancelled = true;
    };
  }, [mapLayout, needsRdkitLayout, rdkitLayoutKey, rdkitPayload]);

  useEffect(() => {
    if (selectedAtomRow !== null && hiddenMapRows.has(selectedAtomRow)) {
      onSelectAtom(null);
    }
  }, [hiddenMapRows, onSelectAtom, selectedAtomRow]);

  useEffect(() => {
    setPinnedLabelRows((current) => {
      const visibleRowSet = new Set(visibleRows.map((row) => row.atomRow));
      const next = new Set([...current].filter((row) => visibleRowSet.has(row)));
      return next.size === current.size ? current : next;
    });
  }, [visibleRows]);

  const selectedAtomPinned = selectedAtomRow !== null && pinnedLabelRows.has(selectedAtomRow);
  const togglePinnedSelectedAtom = () => {
    if (selectedAtomRow === null || !visibleRows.some((row) => row.atomRow === selectedAtomRow)) {
      return;
    }
    setPinnedLabelRows((current) => {
      const next = new Set(current);
      if (next.has(selectedAtomRow)) {
        next.delete(selectedAtomRow);
      } else {
        next.add(selectedAtomRow);
      }
      return next;
    });
    setLabelMode("pinned");
  };

  const rdkitProjected = useMemo(
    () => rdkitLayout?.available && needsRdkitLayout
      ? projectPopulationRdkitAtoms(visibleAtoms, rdkitLayout, visibleBonds, width, height, mapLayout === "skeletal" ? "skeletal" : "rdkit", projection)
      : [],
    [height, mapLayout, needsRdkitLayout, projection, rdkitLayout, visibleAtoms, visibleBonds, width]
  );
  const projected = useMemo(
    () => needsRdkitLayout && rdkitStatus === "ready" && rdkitProjected.length === visibleAtoms.length
      ? rdkitProjected
      : projectMoleculeDrawingAtoms(visibleAtoms, projection, width, height),
    [height, needsRdkitLayout, projection, rdkitProjected, rdkitStatus, visibleAtoms, width]
  );
  const effectiveMapLayout: PopulationMapLayout = needsRdkitLayout && rdkitStatus === "ready" && rdkitProjected.length === visibleAtoms.length ? mapLayout : "viewer";
  const fieldRepresentation: MoleculeRepresentationMode = effectiveMapLayout === "skeletal" ? "schematic" : "ball-stick";
  const rowByAtom = new Map(visibleRows.map((row) => [row.atomRow, row]));
  const allRowByAtom = new Map(visibleAllRows.map((row) => [row.atomRow, row]));
  const mappedRows = visibleRows.filter((row) => populationMapValue(row, mapMode) !== null);
  const maxAbs = populationMapScale(mappedRows, mapMode);
  const fieldCells = useMemo(
    () => buildPopulationFieldCells(projected, rowByAtom, mapMode, width, height, maxAbs, mapPalette),
    [height, mapMode, mapPalette, maxAbs, projected, rowByAtom, width]
  );
  const useSkeletalContourMap = effectiveMapLayout === "skeletal";
  const labelRows = useMemo(
    () => selectPopulationFieldMapLabelRows(projected, mappedRows, mapMode, selectedAtomRow, effectiveMapLayout, labelMode, labelLimit, pinnedLabelRows),
    [effectiveMapLayout, labelLimit, labelMode, mapMode, mappedRows, pinnedLabelRows, projected, selectedAtomRow]
  );
  const labelValuesByAtom = useMemo(
    () => {
      const values = new Map<number, { value: number }>();
      for (const row of mappedRows) {
        const value = populationMapValue(row, mapMode);
        if (value !== null) {
          values.set(row.atomRow, { value });
        }
      }
      return values;
    },
    [mapMode, mappedRows]
  );
  const labelTextByAtom = useMemo(
    () => {
      const labels = new Map<number, string[]>();
      for (const row of mappedRows) {
        const value = populationMapValue(row, mapMode);
        if (value !== null) {
          labels.set(row.atomRow, [`${row.label} ${formatSignedNumber(value, mapMode === "zscore" ? 2 : 3)}`]);
        }
      }
      return labels;
    },
    [mapMode, mappedRows]
  );
  const labelPlacements = useMemo(
    () => buildMoleculeLabelPlacements(
      projected,
      new Set<number>(),
      labelRows,
      labelValuesByAtom,
      labelTextByAtom,
      [],
      width,
      height,
      undefined,
      effectiveMapLayout === "skeletal" ? 0.94 : 1
    ).propertyLabels,
    [effectiveMapLayout, height, labelRows, labelTextByAtom, labelValuesByAtom, projected, width]
  );
  const selectedRow = selectedAtomRow === null ? null : allRowByAtom.get(selectedAtomRow) ?? null;
  const visiblePinnedLabelCount = [...pinnedLabelRows].filter((row) => rowByAtom.has(row)).length;
  const updateLabelLimit = (value: string) => {
    const parsed = Number(value);
    setLabelLimit(Math.round(clamp(Number.isFinite(parsed) ? parsed : 0, 0, 24)));
  };
  return (
    <section className="population-field-map-panel" data-population-field-map="true">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Molecular population field</p>
          <h3>{populationMapModeLabel(mapMode)} map</h3>
        </div>
        <div className="population-map-readout">
          <strong>{activeScheme.label}</strong>
          <span>{mapMode === "delta" ? `vs ${referenceScheme?.label ?? "reference"}` : `${mappedRows.length}/${allRows.length} atom rows${hiddenMapAtomCount ? `; ${hiddenMapAtomCount} hidden` : ""}`}</span>
        </div>
      </div>
      <div className="population-map-toolbar" aria-label="Population map controls">
        <div className="population-map-toolbar-row">
          <div className="population-map-control-cluster population-map-view-controls">
            <label className="population-map-layout-control">
              Layout
              <select aria-label="Population map layout" value={mapLayout} onChange={(event) => setMapLayout(event.target.value as PopulationMapLayout)}>
                <option value="viewer">viewer</option>
                <option value="rdkit">RDKit 2D</option>
                <option value="skeletal">skeletal</option>
              </select>
            </label>
            <label className="population-map-layout-control population-map-palette-control" title={mapPalette.provenance}>
              Palette
              <span className="population-map-palette-swatch" style={{ background: populationMapGradient(mapMode, mapPalette) }} aria-hidden="true" />
              <select aria-label="Population map palette" value={mapPaletteKey} onChange={(event) => setMapPaletteKey(event.target.value as PopulationMapPaletteKey)}>
                {POPULATION_MAP_PALETTE_ORDER.map((paletteKey) => (
                  <option key={paletteKey} value={paletteKey}>
                    {paletteKey === "auto" ? `auto: ${mapPalette.shortLabel}` : POPULATION_MAP_PALETTES[paletteKey].shortLabel}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="population-map-control-cluster population-map-representation-controls" aria-label="Population map representation controls">
            <label className="inline-toggle" title="Hide all hydrogen atoms in the population map">
              <input
                aria-label="Hide population map hydrogens"
                type="checkbox"
                checked={hideMapHydrogens}
                onChange={(event) => setHideMapHydrogens(event.target.checked)}
              />
              Hide H
            </label>
            <label className="inline-toggle" title="Hide hydrogens attached to carbon in the population map">
              <input
                aria-label="Hide population map carbon-bound hydrogens"
                type="checkbox"
                checked={hideMapCarbonHydrogens}
                onChange={(event) => setHideMapCarbonHydrogens(event.target.checked)}
              />
              Hide C-H
            </label>
          </div>
          <div className="population-map-control-cluster population-map-label-controls" aria-label="Population map label controls">
            <label className="population-map-layout-control">
              Labels
              <select aria-label="Population map labels" value={labelMode} onChange={(event) => setLabelMode(event.target.value as PopulationMapLabelMode)}>
                <option value="auto">auto</option>
                <option value="selected">selected</option>
                <option value="pinned">pinned</option>
                <option value="none">hidden</option>
              </select>
            </label>
            <label className="population-map-label-count-control">
              Count
              <input
                aria-label="Population map label count"
                type="number"
                min={0}
                max={24}
                step={1}
                value={labelLimit}
                disabled={labelMode !== "auto"}
                onChange={(event) => updateLabelLimit(event.target.value)}
              />
            </label>
            <button
              type="button"
              className="population-map-pin-button"
              disabled={!selectedRow}
              onClick={togglePinnedSelectedAtom}
            >
              {selectedAtomPinned ? "Unpin" : "Pin"}
            </button>
            <button
              type="button"
              className="population-map-pin-button"
              disabled={!visiblePinnedLabelCount}
              onClick={() => setPinnedLabelRows(new Set())}
            >
              Clear
            </button>
            <span className="population-map-label-count-readout">{labelMode === "none" ? "0 shown" : `${labelPlacements.size} shown${visiblePinnedLabelCount ? ` / ${visiblePinnedLabelCount} pinned` : ""}`}</span>
          </div>
        </div>
        <div className="population-map-toolbar-status">
          <small className={`population-map-layout-status ${rdkitStatus}`}>{needsRdkitLayout ? rdkitMessage : "shared viewer projection"}</small>
        </div>
      </div>
      <svg
        id="populationFieldMap"
        className="population-field-map-svg molecule-svg molecule-bg-light"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Continuous atom-population field map over molecular geometry"
        data-map-mode={mapMode}
        data-map-layout={effectiveMapLayout}
        data-map-palette={resolvedPaletteKey}
        data-mapped-atoms={mappedRows.length}
        data-hidden-hydrogens={hideMapHydrogens ? "true" : "false"}
        data-hidden-carbon-hydrogens={hideMapCarbonHydrogens ? "true" : "false"}
        data-hidden-atom-count={hiddenMapAtomCount}
        data-label-mode={labelMode}
        data-label-count={labelPlacements.size}
        data-pinned-label-count={visiblePinnedLabelCount}
      >
        <title>{populationMapModeLabel(mapMode)} molecular population map</title>
        <desc>Atom-indexed population values are smoothed over the selected molecular map layout as a Gaussian field; this is not an ESP or cube-density surface.</desc>
        <defs>
          <filter id="populationSkeletalFieldBlur" x="-12%" y="-12%" width="124%" height="124%">
            <feGaussianBlur stdDeviation="8" />
          </filter>
        </defs>
        <rect x="0" y="0" width={width} height={height} className="molecule-bg" />
        {useSkeletalContourMap ? (
          <PopulationSkeletalContourLayer
            projected={projected}
            bonds={visibleBonds}
            rowsByAtom={rowByAtom}
            mode={mapMode}
            maxAbs={maxAbs}
            palette={mapPalette}
          />
        ) : (
          <g className="population-field-layer">
            {fieldCells.map((cell) => (
              <rect
                key={cell.key}
                x={cell.x}
                y={cell.y}
                width={cell.width + 0.8}
                height={cell.height + 0.8}
                fill={cell.color}
                opacity={cell.opacity}
              />
            ))}
          </g>
        )}
        <MoleculeProjectedGeometryLayer
          projected={projected}
          bonds={visibleBonds}
          width={width}
          height={height}
          representation={fieldRepresentation}
          bondsClassName="population-field-bonds"
          atomsClassName="population-field-atoms"
          atomDepthCueStrength={0.7}
          bondAppearance={{
            showBondOrders: useSkeletalContourMap,
            depthCueStrength: useSkeletalContourMap ? 0 : 0.82,
            thicknessScale: useSkeletalContourMap ? 0.72 : 0.85,
            endpointTrimScale: useSkeletalContourMap ? 0 : null
          }}
          onAtomClick={(point) => onSelectAtom(selectedAtomRow === point.atom.row ? null : point.atom.row)}
          atomAppearance={(point) => {
            const row = rowByAtom.get(point.atom.row) ?? null;
            const allRow = allRowByAtom.get(point.atom.row) ?? null;
            const value = row ? populationMapValue(row, mapMode) : null;
            const normalized = value === null ? 0 : Math.min(1, Math.abs(value) / maxAbs);
            const selected = selectedAtomRow === point.atom.row;
            const unstable = allRow?.signClass === "sign-flip";
            const spread = allRow?.spread ?? 0;
            const haloRadius = point.radius + 5 + Math.min(13, spread / Math.max(maxAbs, 1e-8) * 24);
            const shouldLabelAtom = labelRows.has(point.atom.row);
            const placement = shouldLabelAtom ? labelPlacements.get(point.atom.row) : undefined;
            return {
              glyph: useSkeletalContourMap ? "skeletal" : "surface",
              radius: point.radius + (!useSkeletalContourMap && row ? 2.5 : 0),
              fill: value !== null ? populationMapColor(value, maxAbs, mapMode, row, mapPalette) : elementColor(point.atom.symbol),
              stroke: selected ? "#111827" : value !== null ? "#ffffff" : elementStroke(point.atom.symbol),
              selected,
              emphasized: shouldLabelAtom || unstable,
              className: `population-field-atom${selected ? " selected" : ""}${unstable ? " sign-flip" : ""}`,
              dataAttributes: { "data-atom-row": point.atom.row },
              halo: !useSkeletalContourMap && allRow ? {
                className: "population-field-atom-halo",
                radius: selected ? haloRadius + 5 : haloRadius,
                opacity: selected ? 0.62 : unstable ? 0.48 : 0.18 + normalized * 0.28
              } : undefined,
              label: placement ? {
                text: `${point.atom.symbol}${point.atom.row} ${value !== null ? formatSignedNumber(value, mapMode === "zscore" ? 2 : 3) : ""}`,
                mode: "boxed",
                leaderRadius: point.radius + (row ? 2.5 : 0),
                placement
              } : undefined,
              title: allRow
                ? `${allRow.label}: ${populationMapModeLabel(mapMode)} ${formatNullableNumber(value, 5)}; spread ${formatNullableNumber(allRow.spread, 5)}; ${allRow.signClass}`
                : `${point.atom.label}: no mapped population row`
            };
          }}
        />
      </svg>
      <div className="population-field-map-footer">
        <div className="population-field-scale" aria-label="Population field color scale">
          <span>{mapMode === "spread" || mapMode === "sign" ? "0" : formatSignedNumber(-maxAbs, 2)}</span>
          <i style={{ background: useSkeletalContourMap ? populationSkeletalMapGradient(mapMode, mapPalette) : populationMapGradient(mapMode, mapPalette) }} />
          <span>{formatSignedNumber(maxAbs, 2)}</span>
        </div>
        <span className="quiet-text">
          {effectiveMapLayout === "skeletal"
            ? "Skeletal line-angle formula with smoothed atom-population contours; not an ESP, electron-density, or spin-density surface."
            : effectiveMapLayout === "rdkit"
              ? "RDKit 2D depiction with smoothed atom-population values; not an ESP, electron-density, or spin-density surface."
              : "Smoothed atom-population field on the shared viewer projection; not an ESP, electron-density, or spin-density surface."}
        </span>
        <button type="button" onClick={() => downloadSvgElement("populationFieldMap", "orca-population-field-map.svg")}>Export map SVG</button>
      </div>
      {selectedRow && (
        <div className="population-selected-atom-strip">
          <strong>{selectedRow.label}</strong>
          <span>active {formatNullableNumber(selectedRow.activeValue, 5)}</span>
          <span>delta {formatNullableNumber(selectedRow.delta, 5)}</span>
          <span>spread {formatNullableNumber(selectedRow.spread, 5)}</span>
          <span>{selectedRow.signClass}</span>
        </div>
      )}
    </section>
  );
}

function PopulationSkeletalContourLayer({
  projected,
  bonds,
  rowsByAtom,
  mode,
  maxAbs,
  palette
}: {
  projected: MoleculeProjectedAtom[];
  bonds: GeometryBond[];
  rowsByAtom: Map<number, PopulationAtomComparisonRow>;
  mode: PopulationMapMode;
  maxAbs: number;
  palette: PopulationMapPalette;
}) {
  const pointByAtom = new Map(projected.map((point) => [point.atom.row, point]));
  const contourPoints = projected
    .map((point) => {
      const row = rowsByAtom.get(point.atom.row) ?? null;
      const value = row ? populationMapValue(row, mode) : null;
      if (value === null) {
        return null;
      }
      const intensity = clamp(Math.abs(value) / Math.max(maxAbs, 1e-8), 0.08, 1);
      const radius = clamp(23 + intensity * 28 + (point.atom.symbol === "H" ? -5 : 0), 18, 56);
      return {
        key: `skeletal-contour-${point.atom.row}`,
        point,
        row,
        value,
        intensity,
        radius,
        color: populationSkeletalMapColor(value, maxAbs, mode, row, palette)
      };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);
  const contourByAtom = new Map(contourPoints.map((item) => [item.point.atom.row, item]));
  const links = bonds
    .map((bond) => {
      const from = contourByAtom.get(bond.from.row);
      const to = contourByAtom.get(bond.to.row);
      const fromPoint = pointByAtom.get(bond.from.row);
      const toPoint = pointByAtom.get(bond.to.row);
      if (!from || !to || !fromPoint || !toPoint) {
        return null;
      }
      if (!populationSkeletalShouldBridge(from.value, to.value, mode)) {
        return null;
      }
      const intensity = Math.max(from.intensity, to.intensity);
      return {
        key: `skeletal-contour-link-${bond.from.row}-${bond.to.row}`,
        from: fromPoint,
        to: toPoint,
        intensity,
        color: populationSkeletalMapColor((from.value + to.value) / 2, maxAbs, mode, from.row, palette),
        width: clamp((from.radius + to.radius) * 0.62, 22, 58)
      };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);

  return (
    <g className="population-skeletal-contour-layer" aria-hidden="true">
      <g className="population-skeletal-field-soft" filter="url(#populationSkeletalFieldBlur)">
        {links.map((link) => (
          <line
            key={`${link.key}-soft`}
            x1={link.from.x}
            y1={link.from.y}
            x2={link.to.x}
            y2={link.to.y}
            stroke={link.color}
            strokeWidth={link.width}
            opacity={0.11 + link.intensity * 0.18}
            strokeLinecap="round"
          />
        ))}
        {contourPoints.map((item) => (
          <circle
            key={`${item.key}-soft`}
            cx={item.point.x}
            cy={item.point.y}
            r={item.radius * 1.12}
            fill={item.color}
            opacity={0.16 + item.intensity * 0.24}
          />
        ))}
      </g>
      <g className="population-skeletal-field-contours">
        {links.map((link) => (
          <line
            key={`${link.key}-contour`}
            x1={link.from.x}
            y1={link.from.y}
            x2={link.to.x}
            y2={link.to.y}
            stroke={link.color}
            strokeWidth={Math.max(8, link.width * 0.46)}
            opacity={0.12 + link.intensity * 0.13}
            strokeLinecap="round"
          />
        ))}
        {contourPoints.flatMap((item) =>
          [0.46, 0.66, 0.86, 1.08].map((scale, index) => (
            <circle
              key={`${item.key}-ring-${index}`}
              cx={item.point.x}
              cy={item.point.y}
              r={item.radius * scale}
              fill="none"
              stroke={item.color}
              strokeWidth={index === 0 ? 1.5 : 1.1}
              opacity={clamp(0.34 - index * 0.055 + item.intensity * 0.16, 0.14, 0.52)}
            />
          ))
        )}
      </g>
    </g>
  );
}

function projectPopulationRdkitAtoms(
  atoms: GeometryAtom[],
  layout: Pick<MoleculeGraphResponse, "coordinates">,
  bonds: GeometryBond[],
  width: number,
  height: number,
  layoutMode: "rdkit" | "skeletal",
  sourceProjection: MoleculeProjection
): MoleculeProjectedAtom[] {
  if (!atoms.length) {
    return [];
  }
  const coordsByAtom = new Map(
    layout.coordinates
      .filter((coord) => Number.isFinite(coord.x) && Number.isFinite(coord.y))
      .map((coord) => [coord.atom_row, coord])
  );
  if (coordsByAtom.size !== atoms.length) {
    return [];
  }
  const xs = atoms.map((atom) => coordsByAtom.get(atom.row)?.x ?? 0);
  const ys = atoms.map((atom) => coordsByAtom.get(atom.row)?.y ?? 0);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const fitPaddingX = layoutMode === "skeletal" ? 190 : 150;
  const fitPaddingY = layoutMode === "skeletal" ? 130 : 110;
  const fitScale = Math.min(
    Math.max(1, width - fitPaddingX) / spanX,
    Math.max(1, height - fitPaddingY) / spanY
  );
  const medianBondLength = populationRdkitMedianBondLength(bonds, coordsByAtom);
  const targetBondLength = clamp(
    Math.sqrt((width * height) / Math.max(atoms.length, 1)) * (layoutMode === "skeletal" ? 0.52 : 0.72),
    layoutMode === "skeletal" ? 30 : 38,
    layoutMode === "skeletal" ? 54 : 86
  );
  const scale = layoutMode === "skeletal" && medianBondLength > 1e-8
    ? Math.min(fitScale, targetBondLength / medianBondLength)
    : fitScale;
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const projected = atoms.map((atom) => {
    const coord = coordsByAtom.get(atom.row);
    return {
      atom,
      x: width / 2 + ((coord?.x ?? centerX) - centerX) * scale,
      y: height / 2 - ((coord?.y ?? centerY) - centerY) * scale,
      depth: 0.5,
      radius: moleculeAtomRadius(atom.symbol, layoutMode === "skeletal" ? "schematic" : "ball-stick", "auto")
    };
  });
  return preserveExplicitHeteroHydrogenPlacement(projected, atoms, bonds, sourceProjection, width, height, layoutMode);
}

const POPULATION_MAP_GEOMETRY_ANCHORED_HYDROGENS = new Set(["N", "O", "P", "S", "SE"]);

function preserveExplicitHeteroHydrogenPlacement(
  rdkitProjected: MoleculeProjectedAtom[],
  atoms: GeometryAtom[],
  bonds: GeometryBond[],
  sourceProjection: MoleculeProjection,
  width: number,
  height: number,
  layoutMode: "rdkit" | "skeletal"
) {
  if (!rdkitProjected.length || !bonds.length) {
    return rdkitProjected;
  }
  const sourceProjected = projectMoleculeDrawingAtoms(atoms, sourceProjection, width, height);
  const sourceByRow = new Map(sourceProjected.map((point) => [point.atom.row, point]));
  const adjusted = rdkitProjected.map((point) => ({ ...point }));
  const adjustedByRow = new Map(adjusted.map((point) => [point.atom.row, point]));
  const adjustedHydrogens = new Set<number>();
  for (const bond of bonds) {
    const pair = populationMapHeteroHydrogenBond(bond);
    if (!pair || adjustedHydrogens.has(pair.hydrogen.row)) {
      continue;
    }
    const rdkitHeavy = adjustedByRow.get(pair.heavy.row);
    const rdkitHydrogen = adjustedByRow.get(pair.hydrogen.row);
    const sourceHeavy = sourceByRow.get(pair.heavy.row);
    const sourceHydrogen = sourceByRow.get(pair.hydrogen.row);
    if (!rdkitHeavy || !rdkitHydrogen || !sourceHeavy || !sourceHydrogen) {
      continue;
    }
    const sourceDx = sourceHydrogen.x - sourceHeavy.x;
    const sourceDy = sourceHydrogen.y - sourceHeavy.y;
    const sourceLength = Math.hypot(sourceDx, sourceDy);
    if (!Number.isFinite(sourceLength) || sourceLength < 1e-6) {
      continue;
    }
    const orientedDirection = populationMapHydrogenDirectionInRdkitFrame(pair.heavy, pair.hydrogen, bonds, sourceByRow, adjustedByRow, sourceDx / sourceLength, sourceDy / sourceLength);
    const currentLength = Math.hypot(rdkitHydrogen.x - rdkitHeavy.x, rdkitHydrogen.y - rdkitHeavy.y);
    const fallbackLength = sourceLength > 1e-6 ? sourceLength : (layoutMode === "skeletal" ? 32 : 36);
    const targetLength = clamp(
      Number.isFinite(currentLength) && currentLength > 1e-6 ? currentLength : fallbackLength,
      layoutMode === "skeletal" ? 24 : 22,
      layoutMode === "skeletal" ? 42 : 48
    );
    const margin = Math.max(10, rdkitHydrogen.radius + 2);
    rdkitHydrogen.x = clamp(rdkitHeavy.x + orientedDirection.x * targetLength, margin, width - margin);
    rdkitHydrogen.y = clamp(rdkitHeavy.y + orientedDirection.y * targetLength, margin, height - margin);
    rdkitHydrogen.depth = rdkitHeavy.depth + 0.001;
    adjustedHydrogens.add(pair.hydrogen.row);
  }
  return adjusted;
}

function populationMapHydrogenDirectionInRdkitFrame(
  heavy: GeometryAtom,
  hydrogen: GeometryAtom,
  bonds: GeometryBond[],
  sourceByRow: Map<number, MoleculeProjectedAtom>,
  rdkitByRow: Map<number, MoleculeProjectedAtom>,
  sourceUnitX: number,
  sourceUnitY: number
) {
  const sourceAnchorVector = populationMapHeavyNeighborVector(heavy, hydrogen, bonds, sourceByRow);
  const rdkitAnchorVector = populationMapHeavyNeighborVector(heavy, hydrogen, bonds, rdkitByRow);
  if (!sourceAnchorVector || !rdkitAnchorVector) {
    return { x: sourceUnitX, y: sourceUnitY };
  }
  const delta = Math.atan2(rdkitAnchorVector.y, rdkitAnchorVector.x) - Math.atan2(sourceAnchorVector.y, sourceAnchorVector.x);
  const cos = Math.cos(delta);
  const sin = Math.sin(delta);
  return {
    x: sourceUnitX * cos - sourceUnitY * sin,
    y: sourceUnitX * sin + sourceUnitY * cos
  };
}

function populationMapHeavyNeighborVector(
  heavy: GeometryAtom,
  hydrogen: GeometryAtom,
  bonds: GeometryBond[],
  pointsByRow: Map<number, MoleculeProjectedAtom>
) {
  const heavyPoint = pointsByRow.get(heavy.row);
  if (!heavyPoint) {
    return null;
  }
  const candidates = bonds
    .map((bond) => {
      if (bond.from.row === heavy.row) {
        return bond.to;
      }
      if (bond.to.row === heavy.row) {
        return bond.from;
      }
      return null;
    })
    .filter((atom): atom is GeometryAtom => atom !== null && atom.row !== hydrogen.row && normalizePopulationMapElementSymbol(atom.symbol) !== "H")
    .map((atom) => {
      const point = pointsByRow.get(atom.row);
      if (!point) {
        return null;
      }
      const dx = point.x - heavyPoint.x;
      const dy = point.y - heavyPoint.y;
      const length = Math.hypot(dx, dy);
      return Number.isFinite(length) && length > 1e-6 ? { x: dx / length, y: dy / length } : null;
    })
    .filter((vector): vector is { x: number; y: number } => vector !== null);
  if (!candidates.length) {
    return null;
  }
  const sum = candidates.reduce((acc, vector) => ({ x: acc.x + vector.x, y: acc.y + vector.y }), { x: 0, y: 0 });
  const sumLength = Math.hypot(sum.x, sum.y);
  if (sumLength > 1e-6) {
    return { x: sum.x / sumLength, y: sum.y / sumLength };
  }
  return candidates[0];
}

function populationMapHeteroHydrogenBond(bond: GeometryBond) {
  const fromSymbol = normalizePopulationMapElementSymbol(bond.from.symbol);
  const toSymbol = normalizePopulationMapElementSymbol(bond.to.symbol);
  if (fromSymbol === "H" && POPULATION_MAP_GEOMETRY_ANCHORED_HYDROGENS.has(toSymbol)) {
    return { hydrogen: bond.from, heavy: bond.to };
  }
  if (toSymbol === "H" && POPULATION_MAP_GEOMETRY_ANCHORED_HYDROGENS.has(fromSymbol)) {
    return { hydrogen: bond.to, heavy: bond.from };
  }
  return null;
}

function normalizePopulationMapElementSymbol(symbol: string) {
  return symbol.trim().toUpperCase();
}

function selectPopulationFieldMapLabelRows(
  projected: MoleculeProjectedAtom[],
  rows: PopulationAtomComparisonRow[],
  mapMode: PopulationMapMode,
  selectedAtomRow: number | null,
  mapLayout: PopulationMapLayout,
  labelMode: PopulationMapLabelMode,
  labelLimit: number,
  pinnedLabelRows: Set<number>
) {
  if (labelMode === "none") {
    return new Set<number>();
  }
  const pointByAtom = new Map(projected.map((point) => [point.atom.row, point]));
  const visibleRowSet = new Set(rows.map((row) => row.atomRow));
  if (labelMode === "selected") {
    return selectedAtomRow !== null && pointByAtom.has(selectedAtomRow) && visibleRowSet.has(selectedAtomRow)
      ? new Set([selectedAtomRow])
      : new Set<number>();
  }
  if (labelMode === "pinned") {
    return new Set([...pinnedLabelRows].filter((row) => pointByAtom.has(row) && visibleRowSet.has(row)));
  }
  const ranked = rows
    .map((row) => {
      const point = pointByAtom.get(row.atomRow);
      const value = populationMapValue(row, mapMode);
      return point && value !== null ? { point, row, value } : null;
    })
    .filter((item): item is { point: MoleculeProjectedAtom; row: PopulationAtomComparisonRow; value: number } => item !== null)
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
  const selected: typeof ranked = [];
  const safeLabelLimit = Math.round(clamp(labelLimit, 0, 24));
  if (!safeLabelLimit) {
    return new Set<number>();
  }
  const effectiveLabelLimit = Math.min(
    safeLabelLimit,
    mapLayout === "skeletal"
      ? projected.length <= 40 ? 10 : 12
      : projected.length <= 40 ? 12 : 16
  );
  const initialMinDistance = mapLayout === "skeletal"
    ? projected.length <= 60 ? 72 : 62
    : projected.length <= 60 ? 58 : 48;
  const targetMinimum = Math.min(mapLayout === "skeletal" ? 4 : 5, ranked.length, effectiveLabelLimit);
  for (const minDistance of [initialMinDistance, initialMinDistance * 0.75, initialMinDistance * 0.58]) {
    for (const candidate of ranked) {
      if (selected.length >= effectiveLabelLimit) {
        break;
      }
      if (selected.some((item) => item.row.atomRow === candidate.row.atomRow)) {
        continue;
      }
      if (selected.every((item) => Math.hypot(item.point.x - candidate.point.x, item.point.y - candidate.point.y) >= minDistance)) {
        selected.push(candidate);
      }
    }
    if (selected.length >= targetMinimum) {
      break;
    }
  }
  if (selectedAtomRow !== null && pointByAtom.has(selectedAtomRow) && rows.some((row) => row.atomRow === selectedAtomRow)) {
    const selectedCandidate = ranked.find((item) => item.row.atomRow === selectedAtomRow);
    if (selectedCandidate && !selected.some((item) => item.row.atomRow === selectedAtomRow)) {
      selected.unshift(selectedCandidate);
    }
  }
  return new Set(selected.slice(0, effectiveLabelLimit).map((item) => item.row.atomRow));
}

function populationRdkitMedianBondLength(
  bonds: GeometryBond[],
  coordsByAtom: Map<number, { atom_row: number; x: number; y: number }>
) {
  const lengths = bonds
    .map((bond) => {
      const from = coordsByAtom.get(bond.from.row);
      const to = coordsByAtom.get(bond.to.row);
      return from && to ? Math.hypot(to.x - from.x, to.y - from.y) : null;
    })
    .filter((length): length is number => length !== null && Number.isFinite(length) && length > 1e-8)
    .sort((left, right) => left - right);
  if (!lengths.length) {
    return 0;
  }
  const middle = Math.floor(lengths.length / 2);
  return lengths.length % 2 ? lengths[middle] : (lengths[middle - 1] + lengths[middle]) / 2;
}

function PopulationDeviationBars({
  rows,
  mapMode,
  selectedAtomRow,
  onSelectAtom
}: {
  rows: PopulationAtomComparisonRow[];
  mapMode: PopulationMapMode;
  selectedAtomRow: number | null;
  onSelectAtom: (atomRow: number | null) => void;
}) {
  const plotted = rows.slice(0, 22);
  const maxAbs = populationMapScale(plotted, mapMode);
  return (
    <section className="primary-chart population-chart population-ranked-chart">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Atom ranking</p>
          <h3>Largest {populationMapModeLabel(mapMode).toLowerCase()} atoms</h3>
        </div>
        <span className="quiet-text">click a row to select the atom on the map</span>
      </div>
      <div className="population-bar-list">
        {plotted.map((row) => {
          const value = populationMapValue(row, mapMode) ?? 0;
          const width = `${Math.max(3, Math.abs(value) / maxAbs * 48)}%`;
          return (
            <button
              type="button"
              className={`${value < 0 ? "population-row negative" : "population-row"}${selectedAtomRow === row.atomRow ? " selected" : ""}`}
              key={row.key}
              onClick={() => onSelectAtom(selectedAtomRow === row.atomRow ? null : row.atomRow)}
            >
              <strong>{row.label}</strong>
              <span className="zero-axis" />
              <i style={value < 0 ? { right: "50%", width } : { left: "50%", width }} />
              <em>{formatSignedNumber(value, 4)}</em>
            </button>
          );
        })}
        {!plotted.length && <div className="empty-state small">No numeric atom population rows are available for ranked plotting.</div>}
      </div>
    </section>
  );
}

function PopulationDistributionOverlay({
  activeScheme,
  referenceScheme
}: {
  activeScheme: ChargeSpinScheme | null;
  referenceScheme: ChargeSpinScheme | null;
}) {
  const activeValues = activeScheme?.rows.map((row) => row.value) ?? [];
  const referenceValues = referenceScheme?.rows.map((row) => row.value) ?? [];
  const values = [...activeValues, ...referenceValues];
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 0;
  const binCount = values.length > 36 ? 13 : 9;
  const span = Math.max(max - min, 1e-8);
  const binValues = (input: number[]) => {
    const bins = Array.from({ length: binCount }, (_, index) => ({ key: index, count: 0 }));
    for (const value of input) {
      const index = Math.min(binCount - 1, Math.max(0, Math.floor((value - min) / span * binCount)));
      bins[index].count += 1;
    }
    return bins;
  };
  const activeBins = binValues(activeValues);
  const referenceBins = binValues(referenceValues);
  const maxCount = Math.max(...activeBins.map((bin) => bin.count), ...referenceBins.map((bin) => bin.count), 1);
  return (
    <section className="primary-chart population-chart population-histogram-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Distribution overlay</p>
          <h3>{activeScheme ? `${activeScheme.label} vs ${referenceScheme?.label ?? "reference"}` : "No distribution"}</h3>
        </div>
        <span className="quiet-text">Range {formatNullableNumber(min, 4)} to {formatNullableNumber(max, 4)}</span>
      </div>
      <svg className="population-histogram-svg" viewBox="0 0 420 180" role="img" aria-label="Population value distribution overlay">
        {activeBins.map((bin, index) => {
          const slot = 320 / binCount;
          const width = slot * 0.42;
          const height = 120 * bin.count / maxCount;
          const x = 54 + index * slot + slot * 0.08;
          const y = 142 - height;
          const refBin = referenceBins[index];
          const refHeight = 120 * refBin.count / maxCount;
          return (
            <g key={bin.key}>
              <rect className="active" x={x} y={y} width={width} height={height} rx={3} />
              <rect className="reference" x={x + width + 2} y={142 - refHeight} width={width} height={refHeight} rx={3} />
            </g>
          );
        })}
        <line x1="48" x2="384" y1="142" y2="142" />
        <text x="62" y="24">{activeScheme?.label ?? "primary"}</text>
        <text x="194" y="24">{referenceScheme?.label ?? "reference"}</text>
      </svg>
    </section>
  );
}

function PopulationPairwisePanel({ rows }: { rows: PopulationPairMetric[] }) {
  return (
    <section className="population-pairwise-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Comparisons</p>
          <h3>Pairwise scheme metrics</h3>
        </div>
        <span className="quiet-text">{rows.length} comparable pair(s)</span>
      </div>
      <div className="population-pairwise-list">
        {rows.slice(0, 8).map((row) => (
          <div className={`population-pairwise-row ${row.status}`} key={row.key}>
            <strong>{row.leftScheme} vs {row.rightScheme}</strong>
            <span>r {formatNullableNumber(row.pearson, 3)}</span>
            <span>rho {formatNullableNumber(row.spearman, 3)}</span>
            <span>RMS {formatNullableNumber(row.rmsDelta, 4)}</span>
            <em>{row.signFlipCount} sign flip(s)</em>
          </div>
        ))}
        {!rows.length && <div className="empty-state small">Pairwise metrics need at least two schemes with shared atom rows.</div>}
      </div>
    </section>
  );
}

function PopulationPairwiseScatter({
  activeScheme,
  referenceScheme,
  rows,
  selectedAtomRow,
  onSelectAtom
}: {
  activeScheme: ChargeSpinScheme | null;
  referenceScheme: ChargeSpinScheme | null;
  rows: PopulationAtomComparisonRow[];
  selectedAtomRow: number | null;
  onSelectAtom: (atomRow: number | null) => void;
}) {
  const { points: pairedPoints, min, max, rms } = populationPairwiseStatistics(rows);
  const points = pairedPoints.slice(0, 240);
  const selectedPoint = pairedPoints.find(point => point.atomRow === selectedAtomRow);
  if (selectedPoint && !points.includes(selectedPoint)) points[points.length - 1] = selectedPoint;
  const span = Math.max(max - min, 1e-8);
  const x = (value: number) => 46 + (value - min) / span * 300;
  const y = (value: number) => 342 - (value - min) / span * 300;
  return (
    <section className="primary-chart population-scatter-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme scatter</p>
          <h3>{activeScheme ? `${activeScheme.label} vs ${referenceScheme?.label ?? "reference"}` : "No pairwise scatter"}</h3>
        </div>
      </div>
      <svg className="population-scatter-svg" viewBox="0 0 392 380" role="img" aria-label="Population scheme scatter plot">
        <line className="population-scatter-equality" x1={x(min)} y1={y(min)} x2={x(max)} y2={y(max)} />
        <line x1="46" y1="342" x2="346" y2="342" />
        <line x1="46" y1="42" x2="46" y2="342" />
        {points.map((point) => (
          <circle
            key={point.key}
            cx={x(point.activeValue ?? 0)}
            cy={y(point.referenceValue ?? 0)}
            r={selectedAtomRow === point.atomRow ? 6.5 : point.signClass === "sign-flip" ? 5 : 4}
            className={`${point.signClass === "sign-flip" ? "sign-flip" : ""}${selectedAtomRow === point.atomRow ? " selected" : ""}`}
            onClick={() => onSelectAtom(selectedAtomRow === point.atomRow ? null : point.atomRow)}
          >
            <title>{point.label}: {formatNullableNumber(point.activeValue, 4)} / {formatNullableNumber(point.referenceValue, 4)}; delta {formatNullableNumber(point.delta, 4)}</title>
          </circle>
        ))}
      </svg>
      <div className="plot-readout">{pairedPoints.length ? `RMS ${formatNullableNumber(rms, 4)} across all ${pairedPoints.length} paired atom(s) in the current filter; ${points.length} shown. Range includes all pairs. Select any atom in the complete table to show it here.` : "Needs two comparable schemes."}</div>
    </section>
  );
}

function PopulationDisagreementHeatmap({
  schemes,
  rows
}: {
  schemes: ChargeSpinScheme[];
  rows: PopulationPairMetric[];
}) {
  const byPair = new Map(rows.flatMap((row) => [
    [`${row.leftScheme}__${row.rightScheme}`, row],
    [`${row.rightScheme}__${row.leftScheme}`, row]
  ]));
  const maxRms = Math.max(...rows.map((row) => row.rmsDelta ?? 0), 1e-8);
  return (
    <section className="population-heatmap-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Disagreement matrix</p>
          <h3>RMS delta by scheme pair</h3>
        </div>
        <span className="quiet-text">darker cells mark larger disagreement</span>
      </div>
      <div className="population-heatmap-grid" style={{ gridTemplateColumns: `8rem repeat(${Math.max(schemes.length, 1)}, minmax(2.8rem, 1fr))` }}>
        <span />
        {schemes.map((scheme) => <strong key={scheme.id}>{scheme.label}</strong>)}
        {schemes.map((left) => [
          <strong key={`${left.id}-label`}>{left.label}</strong>,
          ...schemes.map((right) => {
            const row = left.id === right.id ? null : byPair.get(`${left.label}__${right.label}`) ?? null;
            const amount = row?.rmsDelta === null || row?.rmsDelta === undefined ? 0 : clamp(row.rmsDelta / maxRms, 0, 1);
            return (
              <span key={`${left.id}-${right.id}`} style={{ backgroundColor: row ? populationDivergingColor(amount, 1) : "#f8fafc" }}>
                {left.id === right.id ? "-" : formatNullableNumber(row?.rmsDelta, 3)}
              </span>
            );
          })
        ])}
      </div>
    </section>
  );
}

function PopulationGroupPanel({
  activeContext,
  rows
}: {
  activeContext: PopulationSchemeContext | null;
  rows: PopulationGroupRow[];
}) {
  return (
    <section className="population-group-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Groups</p>
          <h3>{activeContext ? `${activeContext.scheme.label} element and component sums` : "No active groups"}</h3>
        </div>
        <span className="quiet-text">geometry-derived accounting</span>
      </div>
      <div className="population-group-list">
        {rows.slice(0, 14).map((row) => (
          <div className={`population-group-row ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.groupKind}</span>
            <span>sum {formatSignedNumber(row.sum, 4)}</span>
            <em>{formatNullableNumber(row.share * 100, 1)}% |abs|</em>
          </div>
        ))}
        {!rows.length && <div className="empty-state small">Group sums need an active atom-indexed scheme.</div>}
      </div>
    </section>
  );
}

function PopulationRelationshipPanel({
  activeContext,
  rows
}: {
  activeContext: PopulationSchemeContext | null;
  rows: PopulationRelationshipRow[];
}) {
  const plotted = rows.filter((row) => row.meanBondOrder !== null).slice(0, 160);
  const maxBo = Math.max(...plotted.map((row) => row.meanBondOrder ?? 0), 1e-8);
  const maxAbsValue = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-8);
  const x = (value: number | null) => 42 + (value ?? 0) / maxBo * 300;
  const y = (value: number) => 168 - (value / maxAbsValue) * 126;
  return (
    <section className="population-relationship-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Relationships</p>
          <h3>{activeContext ? `${activeContext.scheme.label} vs bond context` : "No relationships"}</h3>
        </div>
        <span className="quiet-text">bond-order context appears when parser data exist</span>
      </div>
      <svg className="population-relationship-svg" viewBox="0 0 390 210" role="img" aria-label="Population value versus mean bond order">
        <line x1="42" x2="342" y1="168" y2="168" />
        <line x1="42" x2="42" y1="42" y2="168" />
        <text x="194" y="202" textAnchor="middle">mean |bond order|</text>
        {plotted.map((row) => (
          <circle key={row.key} cx={x(row.meanBondOrder)} cy={y(row.value)} r={row.parserBondCount ? 4.5 : 3} className={row.value < 0 ? "negative" : ""}>
            <title>{row.label}: value {formatNullableNumber(row.value, 4)}, mean BO {formatNullableNumber(row.meanBondOrder, 3)}</title>
          </circle>
        ))}
      </svg>
      <div className="population-relationship-list">
        {rows.slice(0, 6).map((row) => (
          <div className="population-relationship-row" key={row.key}>
            <strong>{row.label}</strong>
            <span>CN {row.coordinationNumber}</span>
            <span>max BO {formatNullableNumber(row.maxBondOrder, 3)}</span>
            <em>{row.strongestBondPartner}</em>
          </div>
        ))}
      </div>
    </section>
  );
}

function PopulationAtomComparisonTable({
  rows,
  activeScheme,
  referenceScheme,
  selectedAtomRow,
  selectedAtomRowData,
  onSelectAtom
}: {
  rows: PopulationAtomComparisonRow[];
  activeScheme: ChargeSpinScheme | null;
  referenceScheme: ChargeSpinScheme | null;
  selectedAtomRow: number | null;
  selectedAtomRowData: PopulationAtomComparisonRow | null;
  onSelectAtom: (atomRow: number | null) => void;
}) {
  const tableRows = rows.map(row => ({ ...row, active_scheme: activeScheme?.label ?? null, reference_scheme: referenceScheme?.label ?? null, active_source: activeScheme?.id ?? null, reference_source: referenceScheme?.id ?? null }));
  const table: TableDataset = {
    id: `population-comparison:${activeScheme?.id ?? "none"}:${referenceScheme?.id ?? "none"}`,
    title: "Atom population comparisons", propertyKey: "populations", path: "populations.atom_comparisons",
    rows: tableRows, columns: collectColumns(tableRows)
  };
  return (
    <section className="population-atom-table-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Atom comparison table</p>
          <h3>Values, deviations, stability, and bond context</h3>
        </div>
        <span className="quiet-text">{rows.length} filtered atom row(s)</span>
      </div>
      {selectedAtomRowData && (
        <div className="population-selected-atom-summary">
          <strong>{selectedAtomRowData.label}</strong>
          <span>component {selectedAtomRowData.componentLabel}</span>
          <span>active {formatNullableNumber(selectedAtomRowData.activeValue, 5)}</span>
          <span>reference {formatNullableNumber(selectedAtomRowData.referenceValue, 5)}</span>
          <span>spread {formatNullableNumber(selectedAtomRowData.spread, 5)}</span>
          <span>{selectedAtomRowData.largestDeltaPair}</span>
        </div>
      )}
      <TablePreview table={table} maxRows={12}
        defaultColumns={["label", "symbol", "activeValue", "referenceValue", "delta", "spread", "zScore", "signClass", "largestDeltaPair", "coordinationNumber", "meanBondOrder"]}
        columnLabels={{ label: "Atom", symbol: "Element", activeValue: "Active", referenceValue: "Reference", delta: "Delta", spread: "Spread", zScore: "z", signClass: "Sign", largestDeltaPair: "Worst pair", coordinationNumber: "CN", meanBondOrder: "Mean BO" }}
        rowKey={row => String(row.key)}
        isRowSelected={row => selectedAtomRow === row.atomRow}
        onRowSelect={row => onSelectAtom(selectedAtomRow === row.atomRow ? null : Number(row.atomRow))}
        selectionLabel="Select atom" />
      {!tableRows.length && <div className="empty-state small">No atoms match the current population filters.</div>}
    </section>
  );
}

function PopulationDescriptorPanel({ rows }: { rows: PopulationDescriptorRow[] }) {
  return (
    <section className="population-descriptor-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Shell and frontier descriptors</p>
          <h3>Reduced orbital and frontier population rows</h3>
        </div>
        <span className="quiet-text">{rows.length} descriptor row(s)</span>
      </div>
      <div className="population-descriptor-list">
        {rows.slice(0, 14).map((row) => (
          <div className="population-descriptor-row" key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.kind}</span>
            <span>{formatSignedNumber(row.value, 4)}</span>
            <em>{row.source}</em>
          </div>
        ))}
        {!rows.length && <div className="empty-state small">No reduced orbital, shell, or frontier population rows were detected in the visible parser tables.</div>}
      </div>
    </section>
  );
}

function PopulationExportPanel({
  activeContext,
  atomRows,
  pairMetrics,
  consensusRows,
  groupRows,
  relationshipRows,
  descriptorRows,
  manifest
}: {
  activeContext: PopulationSchemeContext | null;
  atomRows: PopulationAtomComparisonRow[];
  pairMetrics: PopulationPairMetric[];
  consensusRows: PopulationConsensusRow[];
  groupRows: PopulationGroupRow[];
  relationshipRows: PopulationRelationshipRow[];
  descriptorRows: PopulationDescriptorRow[];
  manifest: ReturnType<typeof buildPopulationExplorerManifest>;
}) {
  const stem = populationDescriptorFileStem(activeContext);
  return (
    <section className="population-export-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Exports</p>
          <h3>Population Analysis Explorer package</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-population-analysis-workbench.json", "application/json", JSON.stringify(manifest, null, 2))}>
          Export JSON manifest
        </button>
      </div>
      <div className="population-export-grid">
        <button type="button" disabled={!atomRows.length} onClick={() => downloadCsv("orca-population-filtered-atom-comparison.csv", populationAtomComparisonExportRows(atomRows), ["atom_row", "atom", "symbol", "component", "active_value", "reference_value", "delta", "consensus_mean", "spread", "standard_deviation", "z_score", "sign_class", "scheme_count", "largest_delta", "largest_delta_pair", "coordination_number", "mean_bond_order"])}>
          Filtered atom comparison CSV
        </button>
        <button type="button" disabled={!activeContext} onClick={() => downloadCsv(`${stem}-active-atoms.csv`, populationAtomExportRows(activeContext), ["scheme", "kind", "family", "atom_row", "atom_index_raw", "atom", "symbol", "value", "provenance"])}>
          Active atoms CSV
        </button>
        <button type="button" disabled={!pairMetrics.length} onClick={() => downloadCsv("orca-population-pairwise-metrics.csv", populationPairMetricExportRows(pairMetrics), ["left_scheme", "right_scheme", "shared_atoms", "pearson", "spearman", "mean_abs_delta", "rms_delta", "max_abs_delta", "max_delta_atom", "sign_flip_count", "status", "detail"])}>
          Pairwise CSV
        </button>
        <button type="button" disabled={!consensusRows.length} onClick={() => downloadCsv("orca-population-consensus.csv", populationConsensusExportRows(consensusRows), ["atom_row", "atom", "symbol", "scheme_count", "mean", "median", "spread", "standard_deviation", "mad", "sign_class", "values"])}>
          Consensus CSV
        </button>
        <button type="button" disabled={!groupRows.length} onClick={() => downloadCsv("orca-population-groups.csv", populationGroupExportRows(activeContext, groupRows), ["scheme", "kind", "group_kind", "group", "atom_count", "mapped_count", "sum", "absolute_sum", "absolute_share", "positive_rows", "negative_rows", "status", "detail"])}>
          Groups CSV
        </button>
        <button type="button" disabled={!relationshipRows.length} onClick={() => downloadCsv("orca-population-relationships.csv", populationRelationshipExportRows(activeContext, relationshipRows), ["scheme", "kind", "atom_row", "atom", "symbol", "value", "coordination_number", "parser_bond_count", "mean_bond_order", "max_bond_order", "strongest_bond_partner", "largest_bond_population_delta", "reference_distance_A", "detail"])}>
          Relationships CSV
        </button>
        <button type="button" disabled={!descriptorRows.length} onClick={() => downloadCsv("orca-population-descriptors.csv", populationDescriptorExportRows(descriptorRows), ["table", "kind", "label", "value", "source"])}>
          Descriptor CSV
        </button>
      </div>
    </section>
  );
}

function buildPopulationAtomComparisonRows(
  activeScheme: ChargeSpinScheme | null,
  referenceScheme: ChargeSpinScheme | null,
  schemes: ChargeSpinScheme[],
  atoms: GeometryAtom[],
  bonds: GeometryBond[]
): PopulationAtomComparisonRow[] {
  const atomRows = new Set<number>();
  for (const atom of atoms) {
    atomRows.add(atom.row);
  }
  for (const scheme of schemes) {
    for (const row of scheme.rows) {
      atomRows.add(row.atomRow);
    }
  }
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const activeByAtom = new Map((activeScheme?.rows ?? []).map((row) => [row.atomRow, row]));
  const referenceByAtom = new Map((referenceScheme?.rows ?? []).map((row) => [row.atomRow, row]));
  const valuesByAtom = new Map<number, ChargeSpinAtomValue[]>();
  for (const scheme of schemes) {
    const seen = new Set<number>();
    for (const row of scheme.rows) {
      if (seen.has(row.atomRow)) {
        continue;
      }
      seen.add(row.atomRow);
      const values = valuesByAtom.get(row.atomRow) ?? [];
      values.push(row);
      valuesByAtom.set(row.atomRow, values);
      atomRows.add(row.atomRow);
    }
  }

  const componentByAtom = new Map<number, string>();
  if (atoms.length) {
    const components = molecularComponents(atoms, buildCovalentComponentBonds(atoms, bonds));
    const componentLabels = new Map<number, string>();
    Array.from(new Set(Array.from(components.values())))
      .sort((left, right) => left - right)
      .forEach((component, index) => componentLabels.set(component, `C${index + 1}`));
    for (const atom of atoms) {
      const component = components.get(atom.row) ?? atom.row;
      componentByAtom.set(atom.row, componentLabels.get(component) ?? `C${component}`);
    }
  }

  const rows = Array.from(atomRows)
    .sort((left, right) => left - right)
    .map((atomRow) => {
      const atom = atomByRow.get(atomRow) ?? null;
      const values = valuesByAtom.get(atomRow) ?? [];
      const activeValue = activeByAtom.get(atomRow)?.value ?? null;
      const referenceValue = referenceByAtom.get(atomRow)?.value ?? null;
      const numeric = values.map((row) => row.value);
      const consensusMean = numeric.length ? numeric.reduce((sum, value) => sum + value, 0) / numeric.length : null;
      const spread = numeric.length > 1 ? Math.max(...numeric) - Math.min(...numeric) : null;
      const standardDeviation = consensusMean !== null && numeric.length > 1
        ? Math.sqrt(numeric.reduce((sum, value) => sum + (value - consensusMean) ** 2, 0) / numeric.length)
        : null;
      const signs = new Set(numeric.map(populationValueSign).filter((sign) => sign !== 0));
      const nearZero = numeric.some((value) => Math.abs(value) < 1e-5);
      const largest = largestPopulationDeltaPair(values);
      const atomBonds = bonds.filter((bond) => bond.from.row === atomRow || bond.to.row === atomRow);
      const bondOrders = atomBonds.map((bond) => Math.abs(bond.bondOrder ?? 0)).filter((value) => value > 0);
      return {
        key: `population-atom-${atomRow}`,
        atomRow,
        label: values[0]?.label ?? atom?.label ?? `Atom ${atomRow}`,
        symbol: values[0]?.symbol ?? atom?.symbol ?? "",
        componentLabel: componentByAtom.get(atomRow) ?? "C1",
        activeValue,
        referenceValue,
        delta: activeValue !== null && referenceValue !== null ? activeValue - referenceValue : null,
        consensusMean,
        spread,
        standardDeviation,
        zScore: null,
        signClass: values.length < 2
          ? "single" as const
          : signs.size > 1
            ? "sign-flip" as const
            : nearZero || signs.size === 0
              ? "near-zero" as const
              : "consistent" as const,
        schemeCount: values.length,
        largestDelta: largest.delta,
        largestDeltaPair: largest.pair,
        coordinationNumber: atomBonds.length,
        meanBondOrder: bondOrders.length ? bondOrders.reduce((sum, value) => sum + value, 0) / bondOrders.length : null,
        values
      };
    });

  const rowsByElement = new Map<string, PopulationAtomComparisonRow[]>();
  for (const row of rows) {
    if (row.activeValue === null) {
      continue;
    }
    const elementRows = rowsByElement.get(row.symbol) ?? [];
    elementRows.push(row);
    rowsByElement.set(row.symbol, elementRows);
  }
  for (const elementRows of rowsByElement.values()) {
    const values = elementRows.map((row) => row.activeValue ?? 0);
    const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
    const sd = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(values.length, 1));
    for (const row of elementRows) {
      row.zScore = sd > 1e-8 && row.activeValue !== null ? (row.activeValue - mean) / sd : 0;
    }
  }

  return rows.filter((row) => row.activeValue !== null || row.schemeCount > 1);
}

function largestPopulationDeltaPair(values: ChargeSpinAtomValue[]) {
  if (values.length < 2) {
    return { delta: null as number | null, pair: "single scheme" };
  }
  let bestDelta = -1;
  let bestPair = "";
  for (let leftIndex = 0; leftIndex < values.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < values.length; rightIndex += 1) {
      const delta = Math.abs(values[leftIndex].value - values[rightIndex].value);
      if (delta > bestDelta) {
        bestDelta = delta;
        bestPair = `${values[leftIndex].schemeLabel} vs ${values[rightIndex].schemeLabel}`;
      }
    }
  }
  return { delta: bestDelta >= 0 ? bestDelta : null, pair: bestPair || "N/A" };
}

function filterPopulationAtomComparisonRows(
  rows: PopulationAtomComparisonRow[],
  atomFilter: PopulationAtomFilter,
  sortKey: PopulationAtomSortKey,
  mapMode: PopulationMapMode
) {
  const filtered = rows.filter((row) => {
    if (atomFilter === "all") {
      return true;
    }
    if (atomFilter === "top-deviation") {
      return true;
    }
    if (atomFilter === "sign-flip") {
      return row.signClass === "sign-flip";
    }
    if (atomFilter.startsWith("element:")) {
      return row.symbol === atomFilter.slice("element:".length);
    }
    return true;
  });
  const sorted = filtered.slice().sort((left, right) => {
    if (sortKey === "atom") {
      return left.atomRow - right.atomRow;
    }
    if (sortKey === "spread") {
      return (right.spread ?? -1) - (left.spread ?? -1) || left.atomRow - right.atomRow;
    }
    if (sortKey === "delta") {
      return Math.abs(right.delta ?? 0) - Math.abs(left.delta ?? 0) || left.atomRow - right.atomRow;
    }
    return Math.abs(populationMapValue(right, mapMode) ?? 0) - Math.abs(populationMapValue(left, mapMode) ?? 0) || left.atomRow - right.atomRow;
  });
  return atomFilter === "top-deviation" ? sorted.slice(0, 24) : sorted;
}

function populationMapValue(row: PopulationAtomComparisonRow, mode: PopulationMapMode) {
  if (mode === "delta") {
    return row.delta;
  }
  if (mode === "spread") {
    return row.spread;
  }
  if (mode === "zscore") {
    return row.zScore;
  }
  if (mode === "sign") {
    if (row.signClass === "sign-flip") {
      return 1;
    }
    if (row.signClass === "near-zero") {
      return 0.35;
    }
    return row.schemeCount > 1 ? 0.08 : null;
  }
  return row.activeValue;
}

function populationMapScale(rows: PopulationAtomComparisonRow[], mode: PopulationMapMode) {
  const values = rows
    .map((row) => populationMapValue(row, mode))
    .filter((value): value is number => value !== null && Number.isFinite(value));
  if (!values.length) {
    return 1;
  }
  if (mode === "spread" || mode === "sign") {
    return Math.max(...values.map((value) => Math.abs(value)), 1e-8);
  }
  return Math.max(...values.map((value) => Math.abs(value)), 1e-8);
}

function populationMapModeLabel(mode: PopulationMapMode) {
  if (mode === "delta") {
    return "Delta vs reference";
  }
  if (mode === "spread") {
    return "Scheme spread";
  }
  if (mode === "zscore") {
    return "Within-element z-score";
  }
  if (mode === "sign") {
    return "Sign instability";
  }
  return "Primary value";
}

function resolvePopulationMapPalette(
  paletteKey: PopulationMapPaletteKey,
  mode: PopulationMapMode,
  kind: ChargeSpinKind
): PopulationResolvedMapPaletteKey {
  if (paletteKey !== "auto") {
    return paletteKey;
  }
  if (mode !== "value") {
    return "deviation";
  }
  return kind === "spin" ? "spin" : "charge";
}

function populationMapColor(
  value: number,
  maxAbs: number,
  mode: PopulationMapMode,
  row: PopulationAtomComparisonRow | null = null,
  palette: PopulationMapPalette = POPULATION_MAP_PALETTES.charge
) {
  const amount = clamp(Math.abs(value) / Math.max(maxAbs, 1e-8), 0, 1);
  if (mode === "spread") {
    return interpolateRgb(palette.magnitudeLow, palette.magnitudeHigh, amount);
  }
  if (mode === "sign") {
    if (row?.signClass === "sign-flip") {
      return palette.signFlip;
    }
    if (row?.signClass === "near-zero") {
      return palette.nearZero;
    }
    return palette.stable;
  }
  return value < 0
    ? interpolateRgb(palette.zero, palette.negative, amount)
    : interpolateRgb(palette.zero, palette.positive, amount);
}

function populationSkeletalShouldBridge(left: number, right: number, mode: PopulationMapMode) {
  if (mode === "spread" || mode === "sign") {
    return true;
  }
  if (Math.abs(left) < 1e-8 || Math.abs(right) < 1e-8) {
    return false;
  }
  return Math.sign(left) === Math.sign(right);
}

function populationSkeletalMapColor(
  value: number,
  maxAbs: number,
  mode: PopulationMapMode,
  row: PopulationAtomComparisonRow | null = null,
  palette: PopulationMapPalette = POPULATION_MAP_PALETTES.charge
) {
  const amount = clamp(Math.abs(value) / Math.max(maxAbs, 1e-8), 0, 1);
  if (mode === "spread") {
    return interpolateRgb(palette.magnitudeLow, palette.magnitudeHigh, amount);
  }
  if (mode === "sign") {
    if (row?.signClass === "sign-flip") {
      return palette.signFlip;
    }
    if (row?.signClass === "near-zero") {
      return palette.nearZero;
    }
    return palette.stable;
  }
  return value < 0
    ? interpolateRgb(palette.zero, palette.negative, amount)
    : interpolateRgb(palette.zero, palette.positive, amount);
}

function populationMapGradient(mode: PopulationMapMode, palette: PopulationMapPalette = POPULATION_MAP_PALETTES.charge) {
  if (mode === "spread") {
    return `linear-gradient(90deg, ${palette.magnitudeLow}, ${interpolateRgb(palette.magnitudeLow, palette.magnitudeHigh, 0.52)}, ${palette.magnitudeHigh})`;
  }
  if (mode === "sign") {
    return `linear-gradient(90deg, ${palette.stable}, ${palette.nearZero}, ${palette.signFlip})`;
  }
  return `linear-gradient(90deg, ${palette.negative}, ${palette.zero}, ${palette.positive})`;
}

function populationSkeletalMapGradient(mode: PopulationMapMode, palette: PopulationMapPalette = POPULATION_MAP_PALETTES.charge) {
  if (mode === "spread") {
    return `linear-gradient(90deg, ${palette.magnitudeLow}, ${interpolateRgb(palette.magnitudeLow, palette.magnitudeHigh, 0.52)}, ${palette.magnitudeHigh})`;
  }
  if (mode === "sign") {
    return `linear-gradient(90deg, ${palette.stable}, ${palette.nearZero}, ${palette.signFlip})`;
  }
  return `linear-gradient(90deg, ${palette.negative}, ${palette.zero}, ${palette.positive})`;
}

function buildPopulationFieldCells(
  projected: MoleculeProjectedAtom[],
  rowsByAtom: Map<number, PopulationAtomComparisonRow>,
  mode: PopulationMapMode,
  width: number,
  height: number,
  maxAbs: number,
  palette: PopulationMapPalette = POPULATION_MAP_PALETTES.charge
) {
  const valued = projected
    .map((point) => {
      const row = rowsByAtom.get(point.atom.row) ?? null;
      const value = row ? populationMapValue(row, mode) : null;
      return row && value !== null ? { point, row, value } : null;
    })
    .filter((item): item is { point: MoleculeProjectedAtom; row: PopulationAtomComparisonRow; value: number } => item !== null);
  if (!valued.length) {
    return [];
  }
  const columns = 56;
  const rows = Math.max(26, Math.round(columns * height / width));
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  const sigma = clamp(Math.sqrt((width * height) / Math.max(valued.length, 1)) * 0.22, 18, 52);
  const sigma2 = 2 * sigma * sigma;
  const cells: Array<{ key: string; x: number; y: number; width: number; height: number; color: string; opacity: number }> = [];
  for (let rowIndex = 0; rowIndex < rows; rowIndex += 1) {
    for (let columnIndex = 0; columnIndex < columns; columnIndex += 1) {
      const x = columnIndex * cellWidth + cellWidth / 2;
      const y = rowIndex * cellHeight + cellHeight / 2;
      let weighted = 0;
      let weightSum = 0;
      for (const item of valued) {
        const dx = x - item.point.x;
        const dy = y - item.point.y;
        const weight = Math.exp(-(dx * dx + dy * dy) / sigma2);
        if (weight < 0.018) {
          continue;
        }
        weighted += item.value * weight;
        weightSum += weight;
      }
      if (weightSum < 0.05) {
        continue;
      }
      const value = weighted / weightSum;
      const intensity = clamp(Math.abs(value) / Math.max(maxAbs, 1e-8), 0, 1);
      cells.push({
        key: `${columnIndex}-${rowIndex}`,
        x: columnIndex * cellWidth,
        y: rowIndex * cellHeight,
        width: cellWidth,
        height: cellHeight,
        color: populationMapColor(value, maxAbs, mode, null, palette),
        opacity: Number(clamp(0.08 + weightSum * 0.24 + intensity * 0.32, 0.08, 0.74).toFixed(3))
      });
    }
  }
  return cells;
}

function populationAtomComparisonExportRows(rows: PopulationAtomComparisonRow[]) {
  return rows.map((row) => ({
    atom_row: row.atomRow,
    atom: row.label,
    symbol: row.symbol,
    component: row.componentLabel,
    active_value: row.activeValue,
    reference_value: row.referenceValue,
    delta: row.delta,
    consensus_mean: row.consensusMean,
    spread: row.spread,
    standard_deviation: row.standardDeviation,
    z_score: row.zScore,
    sign_class: row.signClass,
    scheme_count: row.schemeCount,
    largest_delta: row.largestDelta,
    largest_delta_pair: row.largestDeltaPair,
    coordination_number: row.coordinationNumber,
    mean_bond_order: row.meanBondOrder
  }));
}

function populationScatterPoints(left: ChargeSpinScheme, right: ChargeSpinScheme) {
  const leftByAtom = new Map(left.rows.map((row) => [row.atomRow, row]));
  return right.rows
    .map((rightRow) => {
      const leftRow = leftByAtom.get(rightRow.atomRow);
      if (!leftRow) {
        return null;
      }
      const leftSign = populationValueSign(leftRow.value);
      const rightSign = populationValueSign(rightRow.value);
      return {
        key: `${left.id}-${right.id}-${rightRow.atomRow}`,
        label: rightRow.label,
        left: leftRow.value,
        right: rightRow.value,
        signFlip: leftSign !== 0 && rightSign !== 0 && leftSign !== rightSign
      };
    })
    .filter((point): point is NonNullable<typeof point> => point !== null);
}

function PopulationInterpretationGatePanel({ gate }: { gate: PopulationInterpretationGate }) {
  return (
    <section className={`population-gate-panel ${gate.status}`} aria-label="Population interpretation gate">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Population interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Every population value needs a scheme family, balance check, disagreement check, and report wording before chemical reuse.</span>
      </div>
      <div className="population-gate-summary-grid">
        <article className={`population-gate-card ${gate.status}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="population-gate-card warn">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="population-gate-card missing">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="population-gate-evidence-grid" aria-label="Population gate evidence">
        {gate.evidence.map((row) => (
          <article className={`population-gate-evidence-row ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
      <div className="population-gate-report-grid" aria-label="Population reporting protocol">
        {gate.reportRows.map((row) => (
          <article className={`population-gate-report-row ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function PopulationReportProtocolPanel({
  rows,
  manifest
}: {
  rows: PopulationGateRow[];
  manifest: PopulationReportProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const panelStatus: ProvenanceAuditStatus = rows.some((row) => row.status === "missing")
    ? "missing"
    : rows.some((row) => row.status === "warn") ? "warn" : "ok";
  return (
    <section className={`population-protocol-panel ${panelStatus}`} aria-label="Population report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme-qualified population protocol</p>
          <h3>Portable report record for charges, spin populations, and indices</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-population-report-protocol.json", "application/json", manifestText)}>
          Export population protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the selected scheme, scheme family, non-observable status, balance check, cross-scheme disagreement, atom mapping/extrema, claim language, and export package.
      </span>
      <div className="population-protocol-grid">
        {rows.map((row) => (
          <article className={`population-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function PopulationClaimLanguagePanel({ rows }: { rows: PopulationClaimLanguageRow[] }) {
  const manifestText = JSON.stringify({
    schema: "orca-workbench/population-claim-language-ledger.v1",
    rows,
    caveat: "Population-analysis wording must remain scheme-qualified because partial charges, spin populations, and bond-order indices are model-dependent descriptors."
  }, null, 2);
  return (
    <section className="population-claim-panel" aria-label="Population claim-language ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Claim-language ledger</p>
          <h3>Safe, qualified, and forbidden population wording</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-population-claim-language-ledger.json", "application/json", manifestText)}>
          Export claim ledger
        </button>
      </div>
      <span className="quiet-text">
        Report wording is treated as scientific data: the phrase, replacement, evidence, and forbidden shortcuts travel with the selected scheme.
      </span>
      <div className="population-claim-grid">
        {rows.map((row) => (
          <article className={`population-claim-card ${row.verdict} ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.phrase}</strong>
            <small>{row.replacement}</small>
            <em>{row.evidence}</em>
          </article>
        ))}
      </div>
    </section>
  );
}

function PopulationClaimRouteMatrixPanel({
  rows,
  manifest
}: {
  rows: PopulationClaimRouteRow[];
  manifest: PopulationClaimRouteMatrixManifest;
}) {
  const payload = JSON.stringify(manifest, null, 2);
  return (
    <section className="population-route-panel" aria-label="Population claim-route decision matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Population claim-route decision matrix</p>
          <h3>Which population model supports which scientific sentence</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-population-claim-route-matrix.json", "application/json", payload)}>
          Export route matrix
        </button>
      </div>
      <span className="quiet-text">
        Population analysis is useful because it routes claims: natural-charge, ESP-fit, density-partition,
        AO-population, local-spin, and bond-index routes answer different questions.
      </span>
      <div className="population-route-grid">
        {rows.map((row) => (
          <article className={`population-route-card ${row.status}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.claimTarget}</strong>
            <small><b>Current:</b> {row.currentEvidence}</small>
            <small><b>Required:</b> {row.requiredEvidence}</small>
            <em>{row.allowedLanguage}</em>
            <i>{row.forbiddenLanguage}</i>
            <code>{row.handoff}</code>
          </article>
        ))}
      </div>
    </section>
  );
}

function PopulationSchemeAuditPanel({
  table,
  tables
}: {
  table: TableDataset;
  tables: TableDataset[];
}) {
  const columns = getPopulationColumns(table);
  if (!columns) {
    return null;
  }
  const kind = populationKindLabel(table, columns.value);
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const activeScheme = populationSchemeLabel(table);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largestSpread = comparisons[0] ?? null;
  const netValues = schemes.map((scheme) => scheme.net);
  const netMin = netValues.length ? Math.min(...netValues) : 0;
  const netMax = netValues.length ? Math.max(...netValues) : 0;
  const guidance = populationSchemeGuidance(kind, schemes.length);

  return (
    <section className="population-scheme-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme audit</p>
          <h3>{kind} interpretation</h3>
        </div>
        <span className="quiet-text">{guidance}</span>
      </div>
      <div className="population-scheme-grid">
        <article className="metric-card">
          <span>Active scheme</span>
          <strong>{activeScheme}</strong>
          <small>{columns.value}</small>
        </article>
        <article className="metric-card">
          <span>Compared schemes</span>
          <strong>{schemes.length}</strong>
          <small>{schemes.map((scheme) => scheme.label).join(" / ") || "single parsed scheme"}</small>
        </article>
        <article className="metric-card">
          <span>Largest atom spread</span>
          <strong>{largestSpread ? formatNumber(largestSpread.spread, 5, "") : "N/A"}</strong>
          <small>{largestSpread ? largestSpread.label : "no comparable atoms"}</small>
        </article>
        <article className="metric-card">
          <span>Sign disagreements</span>
          <strong>{signFlips}</strong>
          <small>{kind === "Atomic charge" ? "scheme sign flips" : "opposite signed local values"}</small>
        </article>
        <article className="metric-card">
          <span>Net signed range</span>
          <strong>{formatNumber(netMin, 4, "")} to {formatNumber(netMax, 4, "")}</strong>
          <small>sum over numeric rows</small>
        </article>
      </div>
      {comparisons.length ? (
        <div className="population-scheme-list" aria-label="Population scheme comparison">
          {comparisons.slice(0, 12).map((row) => (
            <div className={`population-scheme-row ${row.signClass}`} key={row.key}>
              <strong>{row.label}</strong>
              <span className="population-scheme-spread">spread {formatNumber(row.spread, 5, "")}</span>
              <em title={populationSchemeValueSummary(row)}>
                {truncateText(populationSchemeValueSummary(row), 92)}
              </em>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">No atom-indexed rows from another parsed scheme could be compared to this table.</div>
      )}
    </section>
  );
}

function PopulationMethodPanel({
  table,
  tables
}: {
  table: TableDataset;
  tables: TableDataset[];
}) {
  const columns = getPopulationColumns(table);
  if (!columns) {
    return null;
  }
  const kind = populationKindLabel(table, columns.value);
  const points = buildPopulationPoints(table).points;
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  const mappedAtoms = mapPopulationValuesToAtoms(points, atoms).size;
  const schemeFamily = populationSchemeFamily(table, kind);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largestSpread = comparisons[0]?.spread ?? null;
  const rows = [
    {
      label: "Physical status",
      value: populationPhysicalStatus(kind),
      detail: populationPhysicalStatusDetail(kind),
      status: kind === "Bond order" ? "ok" : "warn"
    },
    {
      label: "Scheme family",
      value: schemeFamily.label,
      detail: schemeFamily.detail,
      status: schemeFamily.status
    },
    {
      label: "Basis/density dependence",
      value: "model-dependent",
      detail: populationBasisDependenceDetail(schemeFamily.label, table),
      status: "warn"
    },
    {
      label: "Comparability",
      value: `${schemes.length} scheme(s)`,
      detail: schemes.length > 1
        ? `${signFlips} sign flip(s); largest spread ${largestSpread !== null ? formatNumber(largestSpread, 5, "") : "N/A"}`
        : "single parsed scheme; avoid cross-scheme conclusions",
      status: schemes.length > 1 ? "ok" : "warn"
    },
    {
      label: "Atom mapping",
      value: atoms.length ? `${mappedAtoms}/${atoms.length}` : "row-only",
      detail: atoms.length ? `${geometryTable ? compactTableTitle(geometryTable.title) : "geometry table"} anchors signed extrema` : "no coordinate table for atom-level visual audit",
      status: atoms.length && mappedAtoms ? "ok" : atoms.length ? "warn" : "missing"
    },
    {
      label: "Reporting rule",
      value: "quote with scheme",
      detail: `${populationSchemeLabel(table)} ${kind.toLowerCase()} values should travel with method, basis/density context, net sum, and caveat.`,
      status: "ok"
    }
  ] satisfies Array<{ label: string; value: string; detail: string; status: ProvenanceAuditStatus }>;

  return (
    <section className="population-method-panel" aria-label="Population method interpretation">
      {rows.map((row) => (
        <article className={`population-method-card ${row.status}`} key={row.label}>
          <span>{row.label}</span>
          <strong>{row.value}</strong>
          <small>{row.detail}</small>
        </article>
      ))}
    </section>
  );
}

function PopulationDiagnosticsPanel({ table }: { table: TableDataset }) {
  const columns = getPopulationColumns(table);
  const points = buildPopulationPoints(table).points;
  if (!columns || !points.length) {
    return null;
  }
  const positives = points.filter((point) => point.value > 0);
  const negatives = points.filter((point) => point.value < 0);
  const net = points.reduce((sum, point) => sum + point.value, 0);
  const absSum = points.reduce((sum, point) => sum + Math.abs(point.value), 0);
  const largestPositive = positives.slice().sort((a, b) => b.value - a.value)[0] ?? null;
  const largestNegative = negatives.slice().sort((a, b) => a.value - b.value)[0] ?? null;
  return (
    <section className="population-diagnostics-panel">
      <article className="metric-card">
        <span>Population kind</span>
        <strong>{populationKindLabel(table, columns.value)}</strong>
        <small>{columns.value}</small>
      </article>
      <article className="metric-card">
        <span>Rows shown</span>
        <strong>{points.length}</strong>
        <small>{table.rows.length > points.length ? `${table.rows.length} total parser rows` : "all numeric rows"}</small>
      </article>
      <article className="metric-card">
        <span>Net signed sum</span>
        <strong>{formatNumber(net, 5, "")}</strong>
        <small>positive {positives.length} / negative {negatives.length}</small>
      </article>
      <article className="metric-card">
        <span>Absolute sum</span>
        <strong>{formatNumber(absSum, 5, "")}</strong>
        <small>diagnostic magnitude only</small>
      </article>
      <article className="metric-card">
        <span>Extrema</span>
        <strong>{largestPositive ? `${largestPositive.label} ${formatNumber(largestPositive.value, 4, "")}` : "N/A"}</strong>
        <small>{largestNegative ? `${largestNegative.label} ${formatNumber(largestNegative.value, 4, "")}` : "no negative value"}</small>
      </article>
    </section>
  );
}

function PopulationBarChart({ table }: { table: TableDataset }) {
  const columns = getPopulationColumns(table);
  const [hovered, setHovered] = useState<PopulationPoint | null>(null);
  if (!columns) {
    return <div className="empty-state">This table does not contain a recognizable population value.</div>;
  }
  const points = buildPopulationPoints(table).points;
  if (!points.length) {
    return <div className="empty-state">No numeric population values were found.</div>;
  }
  const maxAbs = Math.max(...points.map((point) => Math.abs(point.value)), 1);
  return (
    <div className="primary-chart population-chart">
      <div className="population-bar-list">
        {points.map((point) => (
          <button
            type="button"
            key={`${point.row}-${point.label}`}
            className={point.value < 0 ? "population-row negative" : "population-row"}
            onMouseEnter={() => setHovered(point)}
            onMouseLeave={() => setHovered(null)}
          >
            <span>{point.label}</span>
            <b className="zero-axis" />
            <i style={{ width: `${Math.max(2, (Math.abs(point.value) / maxAbs) * 48)}%` }} />
            <strong>{shortValue(point.value)}</strong>
          </button>
        ))}
      </div>
      <div className="plot-readout">
        {hovered
          ? `Row ${hovered.row} ${hovered.label}: ${columns.value}=${shortValue(hovered.value)}`
          : `Showing ${points.length} value(s) from ${columns.value}. Positive and negative bars are separated by the center axis.`}
      </div>
    </div>
  );
}

function buildPopulationInterpretationGate(
  table: TableDataset,
  tables: TableDataset[],
  properties: PropertiesResponse | null
): PopulationInterpretationGate {
  const columns = getPopulationColumns(table);
  const points = buildPopulationPoints(table).points;
  const kind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  const mappedAtoms = mapPopulationValuesToAtoms(points, atoms).size;
  const schemeFamily = populationSchemeFamily(table, kind);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largeSpreadThreshold = kind === "Atomic charge" ? 0.25 : kind === "Spin population" ? 0.15 : 0.2;
  const largeSpreads = comparisons.filter((row) => row.spread >= largeSpreadThreshold).length;
  const net = points.reduce((sum, point) => sum + point.value, 0);
  const absSum = points.reduce((sum, point) => sum + Math.abs(point.value), 0);
  const positives = points.filter((point) => point.value > 0);
  const negatives = points.filter((point) => point.value < 0);
  const strongestPositive = positives.slice().sort((left, right) => right.value - left.value)[0] ?? null;
  const strongestNegative = negatives.slice().sort((left, right) => left.value - right.value)[0] ?? null;
  const balance = populationBalanceGate(kind, net, properties);
  const comparabilityStatus: ProvenanceAuditStatus = schemes.length > 1
    ? signFlips || largeSpreads ? "warn" : "ok"
    : "warn";
  const mappingStatus: ProvenanceAuditStatus = atoms.length
    ? mappedAtoms ? mappedAtoms === atoms.length ? "ok" : "warn" : "missing"
    : "missing";
  const sourceStatus: ProvenanceAuditStatus = columns && points.length ? "ok" : columns ? "warn" : "missing";
  const hasWarnings = [
    sourceStatus,
    schemeFamily.status,
    balance.status,
    comparabilityStatus,
    mappingStatus
  ].includes("warn");
  const hasMissingCritical = sourceStatus === "missing" || !points.length;
  const status: ProvenanceAuditStatus = hasMissingCritical ? "missing" : hasWarnings ? "warn" : "ok";
  const schemeLabel = populationSchemeLabel(table);
  const claim = populationSafeClaim(kind, schemeLabel, schemeFamily.label);
  const recommendation = populationGateRecommendation(kind, schemeLabel, signFlips, largeSpreads, schemes.length, mappingStatus, balance.status);
  const caveat = populationGateCaveat(kind);
  const verdict = status === "missing"
    ? "Population table needs interpretable numeric rows"
    : status === "warn"
      ? "Scheme-qualified interpretation required"
      : "Population claim is report-ready with caveats";
  const extremaText = [
    strongestPositive ? `max + ${strongestPositive.label} ${formatNullableNumber(strongestPositive.value, 4)}` : "no positive value",
    strongestNegative ? `max - ${strongestNegative.label} ${formatNullableNumber(strongestNegative.value, 4)}` : "no negative value"
  ].join(" / ");
  const evidence: PopulationGateRow[] = [
    {
      key: "source",
      label: "Active parser table",
      value: schemeLabel,
      detail: columns ? `${compactTableTitle(table.title)}; value column ${columns.value}; ${points.length}/${table.rows.length} numeric row(s)` : "no recognized population value column",
      status: sourceStatus
    },
    {
      key: "family",
      label: "Scheme family",
      value: schemeFamily.label,
      detail: schemeFamily.detail,
      status: schemeFamily.status
    },
    {
      key: "physical",
      label: "Physical status",
      value: populationPhysicalStatus(kind),
      detail: populationPhysicalStatusDetail(kind),
      status: kind === "Bond order" ? "ok" : "warn"
    },
    {
      key: "balance",
      label: "Net/balance check",
      value: balance.value,
      detail: balance.detail,
      status: balance.status
    },
    {
      key: "agreement",
      label: "Cross-scheme agreement",
      value: schemes.length > 1 ? `${signFlips} sign flip(s), ${largeSpreads} large spread(s)` : "single scheme only",
      detail: comparisons.length
        ? `largest spread ${comparisons[0].label} ${formatNullableNumber(comparisons[0].spread, 5)} across ${schemes.length} scheme(s)`
        : "no second atom-indexed scheme could be compared to the active table",
      status: comparabilityStatus
    },
    {
      key: "mapping",
      label: "Geometry mapping",
      value: atoms.length ? `${mappedAtoms}/${atoms.length} atom(s)` : "no geometry",
      detail: atoms.length ? `${geometryTable ? compactTableTitle(geometryTable.title) : "geometry"} anchors map extrema` : "map and figure claims need coordinate provenance",
      status: mappingStatus
    },
    {
      key: "extrema",
      label: "Signed extrema",
      value: extremaText,
      detail: `net ${formatNullableNumber(net, 5)}; absolute sum ${formatNullableNumber(absSum, 5)}; positive rows ${positives.length}, negative rows ${negatives.length}`,
      status: points.length ? "ok" : "missing"
    },
    {
      key: "provenance",
      label: "Path provenance",
      value: table.propertyKey,
      detail: table.path,
      status: table.path ? "ok" : "warn"
    }
  ];
  const reportRows: PopulationGateRow[] = [
    {
      key: "minimum-report",
      label: "Minimum report",
      value: `${schemeLabel} ${kind.toLowerCase()}`,
      detail: "Quote scheme, value column, method/basis or density context, net sum, parser path, and selected geometry mapping.",
      status: sourceStatus
    },
    {
      key: "claim-language",
      label: "Claim language",
      value: populationClaimLanguage(kind),
      detail: populationClaimLanguageDetail(kind),
      status: kind === "Bond order" ? "ok" : "warn"
    },
    {
      key: "disagreement-report",
      label: "Disagreement report",
      value: schemes.length > 1 ? "required" : "not possible",
      detail: schemes.length > 1
        ? "Report sign flips and largest spreads before ranking atom charge/spin sites."
        : "State that only one comparable scheme was parsed; avoid cross-scheme consensus language.",
      status: comparabilityStatus
    },
    {
      key: "balance-report",
      label: "Balance report",
      value: balance.value,
      detail: balance.detail,
      status: balance.status
    },
    {
      key: "figure-table-report",
      label: "Figure/table handoff",
      value: mappedAtoms ? "map + table" : "table only",
      detail: mappedAtoms
        ? "Use the signed molecule map for extrema and the table preview/export for exact values."
        : "Without atom mapping, keep this as a row-level table with parser labels.",
      status: mappingStatus
    }
  ];
  return {
    status,
    verdict,
    claim,
    recommendation,
    caveat,
    evidence,
    reportRows
  };
}

function buildPopulationReportProtocolRows(
  table: TableDataset,
  tables: TableDataset[],
  properties: PropertiesResponse | null,
  gate: PopulationInterpretationGate
): PopulationGateRow[] {
  const columns = getPopulationColumns(table);
  const points = buildPopulationPoints(table).points;
  const kind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const schemeLabel = populationSchemeLabel(table);
  const schemeFamily = populationSchemeFamily(table, kind);
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largeSpreadThreshold = kind === "Atomic charge" ? 0.25 : kind === "Spin population" ? 0.15 : 0.2;
  const largeSpreads = comparisons.filter((row) => row.spread >= largeSpreadThreshold).length;
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  const mappedAtoms = mapPopulationValuesToAtoms(points, atoms).size;
  const net = points.length ? points.reduce((sum, point) => sum + point.value, 0) : null;
  const balance = populationBalanceGate(kind, net ?? 0, properties);
  const positives = points.filter((point) => point.value > 0);
  const negatives = points.filter((point) => point.value < 0);
  const strongestPositive = positives.slice().sort((left, right) => right.value - left.value)[0] ?? null;
  const strongestNegative = negatives.slice().sort((left, right) => left.value - right.value)[0] ?? null;

  return [
    {
      key: "selected-scheme",
      label: "Selected scheme",
      value: `${schemeLabel} ${kind.toLowerCase()}`,
      detail: columns
        ? `${compactTableTitle(table.title)}; value column ${columns.value}; parser path ${table.path || table.propertyKey}.`
        : "No recognized value column was detected for this parser table.",
      status: columns && points.length ? "ok" : columns ? "warn" : "missing"
    },
    {
      key: "scheme-family",
      label: "Scheme family",
      value: schemeFamily.label,
      detail: schemeFamily.detail,
      status: schemeFamily.status
    },
    {
      key: "non-observable-status",
      label: "Non-observable status",
      value: populationPhysicalStatus(kind),
      detail: populationPhysicalStatusDetail(kind),
      status: kind === "Bond order" ? "ok" : "warn"
    },
    {
      key: "balance-check",
      label: "Balance check",
      value: balance.value,
      detail: balance.detail,
      status: balance.status
    },
    {
      key: "cross-scheme-disagreement",
      label: "Cross-scheme disagreement",
      value: schemes.length > 1 ? `${signFlips} sign flip(s), ${largeSpreads} large spread(s)` : "single scheme only",
      detail: comparisons.length
        ? `Largest spread ${comparisons[0].label} ${formatNullableNumber(comparisons[0].spread, 5)} across ${schemes.length} scheme(s).`
        : "No second atom-indexed scheme could be compared; avoid consensus language.",
      status: schemes.length > 1 ? (signFlips || largeSpreads ? "warn" : "ok") : "warn"
    },
    {
      key: "atom-mapping-extrema",
      label: "Atom mapping / extrema",
      value: atoms.length ? `${mappedAtoms}/${atoms.length} atom(s)` : "row-only table",
      detail: `${strongestPositive ? `max + ${strongestPositive.label} ${formatNullableNumber(strongestPositive.value, 4)}` : "no positive value"}; ${strongestNegative ? `max - ${strongestNegative.label} ${formatNullableNumber(strongestNegative.value, 4)}` : "no negative value"}.`,
      status: atoms.length ? mappedAtoms ? mappedAtoms === atoms.length ? "ok" : "warn" : "missing" : "warn"
    },
    {
      key: "claim-language",
      label: "Claim language",
      value: populationClaimLanguage(kind),
      detail: populationClaimLanguageDetail(kind),
      status: kind === "Bond order" ? "ok" : "warn"
    },
    {
      key: "export-package",
      label: "Export package",
      value: "protocol JSON + map SVG + table",
      detail: `Export this protocol with ${schemeLabel} rows, the signed map when mapped, cross-scheme audit, and the original ORCA Parser payload. ${gate.caveat}`,
      status: points.length ? "ok" : "missing"
    }
  ];
}

function buildPopulationClaimLanguageRows(
  table: TableDataset,
  tables: TableDataset[],
  properties: PropertiesResponse | null,
  gate: PopulationInterpretationGate
): PopulationClaimLanguageRow[] {
  const columns = getPopulationColumns(table);
  const points = buildPopulationPoints(table).points;
  const kind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const schemeLabel = populationSchemeLabel(table);
  const schemeFamily = populationSchemeFamily(table, kind);
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largestSpread = comparisons[0] ?? null;
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  const mappedAtoms = mapPopulationValuesToAtoms(points, atoms).size;
  const net = points.reduce((sum, point) => sum + point.value, 0);
  const balance = populationBalanceGate(kind, net, properties);
  const positives = points.filter((point) => point.value > 0);
  const negatives = points.filter((point) => point.value < 0);
  const strongestPositive = positives.slice().sort((left, right) => right.value - left.value)[0] ?? null;
  const strongestNegative = negatives.slice().sort((left, right) => left.value - right.value)[0] ?? null;
  const extrema = [
    strongestPositive ? `most positive ${strongestPositive.label} ${formatNullableNumber(strongestPositive.value, 4)}` : "",
    strongestNegative ? `most negative ${strongestNegative.label} ${formatNullableNumber(strongestNegative.value, 4)}` : ""
  ].filter(Boolean).join("; ") || "no signed extrema";
  const disagreement = largestSpread
    ? `largest cross-scheme spread ${largestSpread.label} ${formatNullableNumber(largestSpread.spread, 5)}; ${signFlips} sign flip(s)`
    : schemes.length > 1
      ? "multiple schemes parsed, but no shared atom-index comparison"
      : "single comparable scheme only";
  const familyEvidence = `${schemeFamily.label}; ${schemeFamily.detail}`;
  const balanceEvidence = `${balance.value}; ${balance.detail}`;
  const mappingEvidence = atoms.length ? `${mappedAtoms}/${atoms.length} atom(s) mapped` : "row-only table; no geometry mapping";
  const route = populationClaimRouteName(kind, schemeFamily.label);
  const safePhrase = populationClaimSafePhrase(kind, schemeLabel, schemeFamily.label, extrema);
  const qualifierPhrase = populationClaimQualifierPhrase(kind, schemeLabel, route);
  const forbidden = populationClaimForbiddenPhrase(kind);
  const replacement = populationClaimReplacementPhrase(kind, schemeLabel, route);
  const rows: PopulationClaimLanguageRow[] = [
    {
      key: "safe-wording",
      label: "Safe wording",
      verdict: "safe",
      phrase: safePhrase,
      replacement: "Keep scheme, density/model context, balance, and exact row values attached to the sentence.",
      evidence: `${familyEvidence}; ${balanceEvidence}.`,
      status: points.length ? "ok" : "missing"
    },
    {
      key: "required-qualifiers",
      label: "Required qualifiers",
      verdict: "qualified",
      phrase: qualifierPhrase,
      replacement: "Add method/basis or density source, parser path, net sum, mapped atom count, and cross-scheme status.",
      evidence: `${mappingEvidence}; ${disagreement}.`,
      status: schemes.length > 1 && signFlips === 0 && mappedAtoms ? "ok" : "warn"
    },
    {
      key: "forbidden-observable",
      label: "Forbidden wording",
      verdict: "forbidden",
      phrase: forbidden,
      replacement,
      evidence: `${kind === "Atomic charge" || kind === "Spin population" ? "Population quantities are not observables" : "Bond orders are model-dependent indices"}; ${gate.caveat}`,
      status: "warn"
    },
    {
      key: "disagreement-language",
      label: "Disagreement language",
      verdict: signFlips || (largestSpread?.spread ?? 0) > 0.25 ? "qualified" : "safe",
      phrase: signFlips ? "Do not rank atoms without leading with the sign-flip/disagreement caveat." : "Ranking language is acceptable only inside the selected scheme.",
      replacement: largestSpread
        ? `Write: within ${schemeLabel}, extrema are ${extrema}; cross-scheme audit shows ${disagreement}.`
        : `Write: within ${schemeLabel}, extrema are ${extrema}; no cross-scheme consensus was demonstrated.`,
      evidence: disagreement,
      status: signFlips || schemes.length < 2 ? "warn" : "ok"
    },
    {
      key: "surface-boundary",
      label: "Surface boundary",
      verdict: "forbidden",
      phrase: "Do not call the atom-colored map an ESP, electron-density, spin-density, or orbital surface.",
      replacement: "Call it an atom-indexed population overlay; use cube/plt/grid provenance for volumetric surface claims.",
      evidence: "The molecule map colors parser rows on atoms; surface claims require the Density or Geometry surface-readiness handoff.",
      status: "warn"
    },
    {
      key: "table-precision",
      label: "Numerical wording",
      verdict: "qualified",
      phrase: "Report values to justified precision rather than narrating tiny differences as chemical effects.",
      replacement: `Use exact exported table values; phrase small differences as ${schemeLabel}-dependent trends unless supported by additional evidence.`,
      evidence: `net ${formatNullableNumber(net, 5)}; ${points.length} numeric row(s); ${columns ? `value column ${columns.value}` : "no value column"}.`,
      status: points.length ? "ok" : "missing"
    }
  ];
  if (kind === "Spin population") {
    rows.splice(3, 0, {
      key: "local-spin-language",
      label: "Local spin language",
      verdict: "qualified",
      phrase: "Use local spin localization or spin-population projection, not independent atomic spin state.",
      replacement: "Pair the row with multiplicity, <S^2>, total 2S balance, and spin-density surface readiness before open-shell assignments.",
      evidence: balanceEvidence,
      status: balance.status === "ok" ? "ok" : "warn"
    });
  }
  if (kind === "Atomic charge" && /esp/i.test(route)) {
    rows.splice(3, 0, {
      key: "esp-fit-language",
      label: "ESP-fit language",
      verdict: "qualified",
      phrase: "Use electrostatic-potential fit language, not orbital population language.",
      replacement: "Report grid/radii/dipole constraint and say the charges fit the ESP under that protocol.",
      evidence: "CHELPG/RESP rows should travel with grid, radii, orientation, and dipole-constraint settings.",
      status: "warn"
    });
  }
  if (kind === "Bond order") {
    rows.splice(3, 0, {
      key: "bond-index-language",
      label: "Bond-index language",
      verdict: "qualified",
      phrase: "Use bond-order index and threshold language, not formal bond multiplicity.",
      replacement: "Move to the Bond orders module for network, matrix, valence, distance, and threshold context before naming a bond.",
      evidence: "Bond-order rows are chemical indices and need source, distance, and cutoff context.",
      status: "warn"
    });
  }
  return rows;
}

function buildPopulationClaimRouteRows(
  table: TableDataset,
  tables: TableDataset[],
  properties: PropertiesResponse | null
): PopulationClaimRouteRow[] {
  const columns = getPopulationColumns(table);
  const activeKind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const activeFamily = populationSchemeFamily(table, activeKind).label;
  const chargeSchemes = buildComparablePopulationSchemes(tables, "Atomic charge");
  const spinSchemes = buildComparablePopulationSchemes(tables, "Spin population");
  const bondSchemes = buildComparablePopulationSchemes(tables, "Bond order");
  const chargeComparisons = buildPopulationSchemeComparisons(chargeSchemes);
  const spinComparisons = buildPopulationSchemeComparisons(spinSchemes);
  const molecularCharge = inferMolecularCharge(properties);
  const multiplicity = inferMolecularMultiplicity(properties);
  const hasFamily = (schemes: ReturnType<typeof buildComparablePopulationSchemes>, pattern: RegExp) =>
    schemes.some((scheme) => {
      const family = populationSchemeFamily(tables.find((candidate) => candidate.id === scheme.id) ?? table, "Atomic charge").label;
      return pattern.test(`${family} ${scheme.label} ${scheme.title}`.toLowerCase());
    });
  const hasChargeNatural = hasFamily(chargeSchemes, /natural|nbo|npa/);
  const hasEspFit = hasFamily(chargeSchemes, /esp|chelpg|resp|mk|merz|kollman/);
  const hasStockholder = hasFamily(chargeSchemes, /density|volume|hirshfeld|mbis|cm5|aim|bader|stockholder/);
  const hasAoPopulation = hasFamily(chargeSchemes, /orbital population|mulliken|loewdin|lowdin/);
  const activeRoute = populationClaimRouteName(activeKind, activeFamily);
  const chargeEvidence = chargeSchemes.length
    ? `${chargeSchemes.length} charge scheme(s); ${chargeComparisons.filter((row) => row.signClass === "sign-flip").length} sign flip(s); molecular charge ${molecularCharge ?? "unknown"}.`
    : "no atom-indexed charge scheme was parsed.";
  const spinEvidence = spinSchemes.length
    ? `${spinSchemes.length} spin-population scheme(s); ${spinComparisons.filter((row) => row.signClass === "sign-flip").length} sign flip(s); multiplicity ${multiplicity ?? "unknown"}.`
    : "no atom-indexed spin-population scheme was parsed.";
  const bondEvidence = bondSchemes.length
    ? `${bondSchemes.length} bond-order scheme(s); move to Bond orders for network/matrix context.`
    : "no bond-order index rows were parsed in this population view.";
  const routeStatus = (present: boolean, selected: boolean): ProvenanceAuditStatus =>
    present ? selected ? "ok" : "warn" : "missing";
  return [
    {
      key: "npa-natural-charge-route",
      route: "NPA / natural charge route",
      status: routeStatus(hasChargeNatural, /natural|npa|nbo/i.test(activeRoute)),
      claimTarget: "Chemical charge trend with natural-population context",
      currentEvidence: hasChargeNatural ? chargeEvidence : "NPA/NBO natural-charge rows are absent from the parsed population tables.",
      requiredEvidence: "NPA or NBO natural charges, selected density/block, molecular charge balance, and cross-scheme comparison.",
      allowedLanguage: "Allowed: NPA natural charge trend or natural-population electron-rich/electron-poor site.",
      forbiddenLanguage: "Forbidden: formal oxidation state or experimentally measured atom charge from NPA alone.",
      handoff: "Use NBO for localized-orbital evidence; use Charges & spin for scheme consensus and molecule overlay."
    },
    {
      key: "esp-fit-charge-route",
      route: "ESP-fit charge route",
      status: routeStatus(hasEspFit, /esp/i.test(activeRoute)),
      claimTarget: "Electrostatic-potential fit for force-field or electrostatics questions",
      currentEvidence: hasEspFit ? chargeEvidence : "CHELPG/RESP/MK-like ESP-fit rows are absent from the parsed population tables.",
      requiredEvidence: "ESP-fit scheme, grid or surface protocol, conformation, net charge, dipole constraint when used, and ESP surface boundary.",
      allowedLanguage: "Allowed: charges fitted to reproduce the molecular electrostatic potential under the reported grid protocol.",
      forbiddenLanguage: "Forbidden: atom charges are not an ESP surface, density surface, or orbital population claim.",
      handoff: "Use Electrostatics/Density for ESP mapped surfaces; keep these rows as atom-centered fit parameters."
    },
    {
      key: "stockholder-density-route",
      route: "Stockholder / density-partition route",
      status: routeStatus(hasStockholder, /density|partition|stockholder/i.test(activeRoute)),
      claimTarget: "Density-partition charge trend across atoms or fragments",
      currentEvidence: hasStockholder ? chargeEvidence : "Hirshfeld/MBIS/CM5/AIM-like density-partition rows are absent.",
      requiredEvidence: "Selected density, stockholder/volume definition, net charge balance, atom mapping, and comparison against ESP or NPA when available.",
      allowedLanguage: "Allowed: density-partition charge trend within the selected stockholder or volume model.",
      forbiddenLanguage: "Forbidden: unique observable charge, formal oxidation state, or ESP-fit equivalence.",
      handoff: "Use Density for volumetric provenance and Charges & spin for cross-scheme disagreement."
    },
    {
      key: "ao-population-screening-route",
      route: "AO-population screening route",
      status: routeStatus(hasAoPopulation, /ao|orbital population/i.test(activeRoute)),
      claimTarget: "Mulliken / Loewdin screening, MO character, and trend diagnostics",
      currentEvidence: hasAoPopulation ? chargeEvidence : "Mulliken/Loewdin AO-population rows are absent.",
      requiredEvidence: "Basis set, overlap/orthogonalization family, selected density, net balance, and cross-scheme disagreement.",
      allowedLanguage: "Allowed: basis-sensitive AO-population trend or screening evidence.",
      forbiddenLanguage: "Forbidden: robust atom charge, oxidation state, or cross-basis invariant conclusion.",
      handoff: "Use Orbitals for MO-character surfaces and NBO/stockholder/ESP routes for stronger charge claims."
    },
    {
      key: "local-spin-projection-route",
      route: "Local spin projection route",
      status: routeStatus(spinSchemes.length > 0, activeKind === "Spin population"),
      claimTarget: "Relative spin localization in an open-shell density",
      currentEvidence: spinEvidence,
      requiredEvidence: "Spin-population rows, multiplicity or 2S balance, <S^2> when parsed, unrestricted/open-shell context, and spin-density surface readiness.",
      allowedLanguage: "Allowed: local spin population or spin-density localization within the selected projection.",
      forbiddenLanguage: "Forbidden: independent atomic spin state or magnetic center assignment from one partition alone.",
      handoff: "Use Geometry/Density surface readiness for spin-density cubes; use EPR for spin-Hamiltonian claims."
    },
    {
      key: "bond-order-index-route",
      route: "Bond-order index route",
      status: routeStatus(bondSchemes.length > 0, activeKind === "Bond order"),
      claimTarget: "Model-dependent bonding index with distance and threshold context",
      currentEvidence: bondEvidence,
      requiredEvidence: "Bond-order source, atom-pair mapping, geometry distance, threshold/cutoff, valence/free-valence rows, and source disagreement when available.",
      allowedLanguage: "Allowed: Mayer/Wiberg/NBI/LMO bond-order index under the selected threshold.",
      forbiddenLanguage: "Forbidden: formal bond multiplicity or experimental bond count from the index alone.",
      handoff: "Use the Bond orders module for network, matrix, valence, definition-sensitivity, and CSV export."
    }
  ];
}

function buildPopulationClaimRouteMatrixManifest(
  table: TableDataset,
  tables: TableDataset[],
  rows: PopulationClaimRouteRow[]
): PopulationClaimRouteMatrixManifest {
  const columns = getPopulationColumns(table);
  const kind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const family = populationSchemeFamily(table, kind).label;
  return {
    schema: "orca-workbench/population-claim-route-matrix.v1",
    activeScheme: {
      label: populationSchemeLabel(table),
      kind,
      family
    },
    routeCount: rows.length,
    readyRoutes: rows.filter((row) => row.status === "ok").length,
    warningRoutes: rows.filter((row) => row.status === "warn").length,
    missingRoutes: rows.filter((row) => row.status === "missing").length,
    rows,
    caveats: [
      "Atomic population quantities are interpretive partitions, not quantum-mechanical observables.",
      "Do not collapse NPA, ESP-fit, density-partition, Mulliken/Loewdin, local-spin, and bond-order rows into one generic charge statement.",
      "Atom-colored population maps are overlays; ESP, electron-density, spin-density, and orbital surfaces require cube/plt/grid evidence.",
      "Use formal oxidation-state, local spin-state, or formal bond-order language only with independent chemical evidence."
    ],
    researchAnchors: [
      "ORCA 6.1 manual: population quantities are useful but not observables; ORCA exposes Mulliken, Loewdin, Mayer, NPA/NBO, MBIS, and CHELPG routes.",
      "DDEC6 literature: density-derived charge methods are designed for chemically consistent charge and spin moments across many materials.",
      "Partial-charge sensitivity studies: charge values depend on method, basis, and charge definition; route-specific caveats are required."
    ],
    exports: [
      "orca-population-claim-route-matrix.json",
      "orca-population-claim-language-ledger.json",
      "orca-population-report-protocol.json",
      "orca-population-map.svg",
      "active population table CSV"
    ]
  };
}

function buildPopulationReportProtocolManifest(
  table: TableDataset,
  tables: TableDataset[],
  properties: PropertiesResponse | null,
  gate: PopulationInterpretationGate,
  protocolRows: PopulationGateRow[],
  claimLedger: PopulationClaimLanguageRow[],
  claimRouteMatrix: PopulationClaimRouteMatrixManifest | null
): PopulationReportProtocolManifest {
  const columns = getPopulationColumns(table);
  const points = buildPopulationPoints(table).points;
  const kind = columns ? populationKindLabel(table, columns.value) : "Population value";
  const schemeFamily = populationSchemeFamily(table, kind);
  const schemes = buildComparablePopulationSchemes(tables, kind);
  const comparisons = buildPopulationSchemeComparisons(schemes);
  const largeSpreadThreshold = kind === "Atomic charge" ? 0.25 : kind === "Spin population" ? 0.15 : 0.2;
  const largeSpreads = comparisons.filter((row) => row.spread >= largeSpreadThreshold).length;
  const geometryTable = tables.find(isGeometryTable) ?? null;
  const atoms = geometryTable ? extractGeometryAtoms(geometryTable) : [];
  const mappedAtoms = mapPopulationValuesToAtoms(points, atoms).size;
  const positives = points.filter((point) => point.value > 0);
  const negatives = points.filter((point) => point.value < 0);
  const strongestPositive = positives.slice().sort((left, right) => right.value - left.value)[0] ?? null;
  const strongestNegative = negatives.slice().sort((left, right) => left.value - right.value)[0] ?? null;
  const net = points.length ? points.reduce((sum, point) => sum + point.value, 0) : null;
  const absSum = points.length ? points.reduce((sum, point) => sum + Math.abs(point.value), 0) : null;
  const balance = populationBalanceGate(kind, net ?? 0, properties);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;

  return {
    schema: "orca-workbench/population-report-protocol.v1",
    activeTable: {
      title: table.title,
      propertyKey: table.propertyKey,
      path: table.path,
      valueColumn: columns?.value ?? null,
      labelColumn: columns?.label ?? null,
      rowCount: table.rows.length,
      numericRows: points.length
    },
    selectedScheme: {
      label: populationSchemeLabel(table),
      kind,
      family: schemeFamily.label,
      familyDetail: schemeFamily.detail,
      physicalStatus: populationPhysicalStatus(kind)
    },
    diagnostics: {
      net,
      absSum,
      balance,
      mappedAtoms,
      atomCount: atoms.length,
      positiveRows: positives.length,
      negativeRows: negatives.length,
      extrema: {
        positive: strongestPositive ? { label: strongestPositive.label, value: strongestPositive.value } : null,
        negative: strongestNegative ? { label: strongestNegative.label, value: strongestNegative.value } : null
      }
    },
    crossScheme: {
      schemeCount: schemes.length,
      signFlips,
      largeSpreads,
      largestSpread: comparisons[0]
        ? {
            label: comparisons[0].label,
            spread: comparisons[0].spread,
            values: comparisons[0].values.map((item) => ({ scheme: item.scheme, value: item.value }))
          }
        : null,
      rows: comparisons.slice(0, 24).map((row) => ({
        label: row.label,
        spread: row.spread,
        signClass: row.signClass,
        values: row.values.map((item) => ({ scheme: item.scheme, value: item.value }))
      }))
    },
    reportLanguage: {
      claim: gate.claim,
      claimLanguage: populationClaimLanguage(kind),
      recommendation: gate.recommendation,
      caveat: gate.caveat
    },
    claimLedger,
    claimRouteMatrix: claimRouteMatrix ?? buildPopulationClaimRouteMatrixManifest(table, tables, buildPopulationClaimRouteRows(table, tables, properties)),
    reproducibility: {
      protocolRows,
      caveats: [
        gate.caveat,
        "Atomic population quantities and partial charges are model-dependent partitions, not quantum-mechanical observables.",
        "Mulliken and Loewdin-style orbital population partitions are useful for trends but are basis/overlap sensitive.",
        "ESP-fit charges such as CHELPG/RESP should travel with grid/surface, dipole constraint, conformation, and net-charge information.",
        "Spin population claims need total spin, <S^2>, local-spin method, and density provenance before atom-local spin language."
      ],
      exports: [
        "orca-population-report-protocol.json",
        "orca-population-claim-route-matrix.json",
        "orca-population-map.svg",
        "active population table CSV",
        "cross-scheme spread/sign-flip audit",
        "original ORCA Parser payload"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
        "https://nbo6.chem.wisc.edu/ex_npa.htm",
        "https://sobereva.com/multiwfn/"
      ]
    }
  };
}

function populationBalanceGate(kind: string, net: number, properties: PropertiesResponse | null): PopulationGateRow {
  if (kind === "Atomic charge") {
    const expectedCharge = inferMolecularCharge(properties);
    if (expectedCharge === null) {
      return {
        key: "balance",
        label: "Net/balance check",
        value: `net ${formatNullableNumber(net, 5)}`,
        detail: "molecular charge was not found; this is only a signed-sum diagnostic",
        status: "warn"
      };
    }
    const drift = Math.abs(net - expectedCharge);
    return {
      key: "balance",
      label: "Net/balance check",
      value: `q ${formatNullableNumber(net, 4)} vs ${formatNullableNumber(expectedCharge, 4)}`,
      detail: `absolute drift ${formatNullableNumber(drift, 5)} from molecular charge`,
      status: drift <= 0.02 ? "ok" : drift <= 0.15 ? "warn" : "missing"
    };
  }
  if (kind === "Spin population") {
    const multiplicity = inferMolecularMultiplicity(properties);
    if (multiplicity === null || multiplicity < 1) {
      return {
        key: "balance",
        label: "Net/balance check",
        value: `sum ${formatNullableNumber(net, 5)}`,
        detail: "multiplicity was not found; spin sum is a projection diagnostic only",
        status: "warn"
      };
    }
    const expectedSpin = Math.max(0, multiplicity - 1);
    const drift = Math.abs(net - expectedSpin);
    return {
      key: "balance",
      label: "Net/balance check",
      value: `sum ${formatNullableNumber(net, 4)} vs 2S ${formatNullableNumber(expectedSpin, 4)}`,
      detail: `multiplicity ${formatNullableNumber(multiplicity, 0)} implies 2S=${formatNullableNumber(expectedSpin, 0)}; local projections may not sum exactly`,
      status: drift <= 0.15 ? "ok" : drift <= 0.5 ? "warn" : "missing"
    };
  }
  if (kind === "Bond order") {
    return {
      key: "balance",
      label: "Index check",
      value: `sum ${formatNullableNumber(net, 4)}`,
      detail: "bond-order sums are not molecular charge or spin balances; read with distance, threshold, and valence context",
      status: "ok"
    };
  }
  return {
    key: "balance",
    label: "Descriptor check",
    value: `sum ${formatNullableNumber(net, 4)}`,
    detail: "generic population descriptor; no conserved molecular balance is inferred",
    status: "warn"
  };
}

function populationSafeClaim(kind: string, schemeLabel: string, family: string) {
  if (kind === "Atomic charge") {
    return `${schemeLabel} can support a scheme-qualified charge distribution claim as a ${family}, not an oxidation-state assignment.`;
  }
  if (kind === "Spin population") {
    return `${schemeLabel} can support relative local spin-density localization when tied to total multiplicity and scheme provenance.`;
  }
  if (kind === "Bond order") {
    return `${schemeLabel} can support a bond-order-index claim only with distance, threshold, and source context.`;
  }
  return `${schemeLabel} can be reused as a parser-provenance population descriptor, not as a standalone molecular property.`;
}

function populationGateRecommendation(
  kind: string,
  schemeLabel: string,
  signFlips: number,
  largeSpreads: number,
  schemeCount: number,
  mappingStatus: ProvenanceAuditStatus,
  balanceStatus: ProvenanceAuditStatus
) {
  if (mappingStatus === "missing") {
    return "Keep this as a table-level analysis until atom mapping or a coordinate table is available.";
  }
  if (balanceStatus === "missing") {
    return "Inspect the parser source and molecular state before reporting these values.";
  }
  if (schemeCount > 1 && (signFlips || largeSpreads)) {
    return `Lead with disagreement: ${signFlips} sign flip(s) and ${largeSpreads} large spread(s) qualify any ${kind.toLowerCase()} ranking.`;
  }
  if (kind === "Atomic charge" && /mulliken|loewdin/i.test(schemeLabel)) {
    return "Use this for trends only; prefer NPA, ESP-fit, or density-partition schemes when available.";
  }
  if (kind === "Spin population") {
    return "Pair the local spin rows with total spin, <S^2>, and spin-density surfaces when making open-shell claims.";
  }
  if (kind === "Bond order") {
    return "Move to the Bond orders module for matrix, threshold, valence, and network context before naming bonds.";
  }
  return "Report exact rows from the table export and use the signed map only as the visual guide.";
}

function populationGateCaveat(kind: string) {
  if (kind === "Bond order") {
    return "Bond orders are density-derived chemical indices; they are not experimental bond counts.";
  }
  if (kind === "Spin population") {
    return "Local spin populations partition the whole spin density; they are not independent atom spin states.";
  }
  return "Atomic population quantities and partial charges are not observables; they are useful interpretation models.";
}

function populationClaimLanguage(kind: string) {
  if (kind === "Atomic charge") {
    return "scheme-qualified charge";
  }
  if (kind === "Spin population") {
    return "local spin localization";
  }
  if (kind === "Bond order") {
    return "bond-order index";
  }
  return "population descriptor";
}

function populationClaimLanguageDetail(kind: string) {
  if (kind === "Atomic charge") {
    return "Use electron-rich/electron-poor or charge-transfer wording with scheme and disagreement caveats; do not say oxidation state.";
  }
  if (kind === "Spin population") {
    return "Use localization or spin-density wording; do not assign isolated atom spin states from one projection.";
  }
  if (kind === "Bond order") {
    return "Use index/threshold language and pair with geometry; do not equate directly to formal bond multiplicity.";
  }
  return "Keep the parser table path and column name attached to any reused value.";
}

function populationClaimRouteName(kind: string, family: string) {
  if (kind === "Spin population") {
    return "local-spin projection";
  }
  if (kind === "Bond order") {
    return "bond-order index";
  }
  if (/ESP/i.test(family)) {
    return "ESP-fit charge route";
  }
  if (/natural/i.test(family)) {
    return "natural-population charge route";
  }
  if (/density|volume/i.test(family)) {
    return "density-partition charge route";
  }
  if (/orbital population/i.test(family)) {
    return "AO-population screening route";
  }
  return "scheme-qualified population route";
}

function populationClaimSafePhrase(kind: string, schemeLabel: string, family: string, extrema: string) {
  if (kind === "Atomic charge") {
    return `Within the ${schemeLabel} ${family} model, the signed charge distribution has ${extrema}.`;
  }
  if (kind === "Spin population") {
    return `Within the ${schemeLabel} projection, local spin population is concentrated according to ${extrema}.`;
  }
  if (kind === "Bond order") {
    return `Within the ${schemeLabel} index, the largest bond-order rows are treated as model-dependent bonding evidence.`;
  }
  return `Within the ${schemeLabel} population table, the largest signed descriptors are ${extrema}.`;
}

function populationClaimQualifierPhrase(kind: string, schemeLabel: string, route: string) {
  if (kind === "Atomic charge") {
    return `${schemeLabel} values support ${route} language only after scheme, balance, and disagreement are reported.`;
  }
  if (kind === "Spin population") {
    return `${schemeLabel} values support ${route} language only with multiplicity, 2S balance, and total-spin context.`;
  }
  if (kind === "Bond order") {
    return `${schemeLabel} values support ${route} language only with threshold, distance, and valence context.`;
  }
  return `${schemeLabel} values support descriptor language only with parser provenance and column role.`;
}

function populationClaimForbiddenPhrase(kind: string) {
  if (kind === "Atomic charge") {
    return "Forbidden: atomic charges are observables, formal oxidation states, or direct ESP surfaces.";
  }
  if (kind === "Spin population") {
    return "Forbidden: atom spin populations are independent local spin states.";
  }
  if (kind === "Bond order") {
    return "Forbidden: a bond-order index is the formal bond count.";
  }
  return "Forbidden: a population descriptor is a standalone measured molecular property.";
}

function populationClaimReplacementPhrase(kind: string, schemeLabel: string, route: string) {
  if (kind === "Atomic charge") {
    return `Use: ${schemeLabel} gives a ${route}; oxidation-state or ESP-surface language needs independent evidence.`;
  }
  if (kind === "Spin population") {
    return `Use: ${schemeLabel} projects the total spin density into local contributions; local spin-state claims need spin-Hamiltonian context.`;
  }
  if (kind === "Bond order") {
    return `Use: ${schemeLabel} reports a ${route}; formal bond multiplicity needs chemical and structural context.`;
  }
  return `Use: ${schemeLabel} is a scheme-qualified population descriptor tied to parser provenance.`;
}

function mapPopulationValuesToAtoms(points: PopulationPoint[], atoms: GeometryAtom[]) {
  const mapped = new Map<number, PopulationPoint>();
  if (!points.length || !atoms.length) {
    return mapped;
  }
  const explicitIndices = points
    .map((point) => point.atomIndex)
    .filter((index): index is number => index !== null);
  const indexBase = inferParserBondIndexBase(explicitIndices, atoms.length);
  for (const point of points) {
    const indexedAtom = point.atomIndex !== null
      ? atomFromParsedBondIndex(atoms, point.atomIndex, indexBase)
      : null;
    const atom = indexedAtom ?? atoms[point.row - 1] ?? null;
    if (atom) {
      mapped.set(atom.row, point);
    }
  }
  return mapped;
}

function selectPopulationMapLabelRows(projected: MoleculeProjectedAtom[], valuesByAtom: Map<number, PopulationPoint>) {
  const mapped = projected
    .map((point) => ({ point, value: valuesByAtom.get(point.atom.row)?.value ?? null }))
    .filter((item): item is { point: MoleculeProjectedAtom; value: number } => item.value !== null);
  const labelLimit = projected.length <= 28 ? mapped.length : projected.length <= 52 ? 14 : 20;
  const minDistance = projected.length <= 28 ? 0 : projected.length <= 52 ? 46 : 36;
  const ranked = mapped.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const selected: typeof ranked = [];
  for (const candidate of ranked) {
    if (selected.length >= labelLimit) {
      break;
    }
    if (selected.every((item) => Math.hypot(item.point.x - candidate.point.x, item.point.y - candidate.point.y) >= minDistance)) {
      selected.push(candidate);
    }
  }
  const minimumLabels = Math.min(6, ranked.length);
  for (const candidate of ranked) {
    if (selected.length >= minimumLabels) {
      break;
    }
    if (!selected.some((item) => item.point.atom.row === candidate.point.atom.row)) {
      selected.push(candidate);
    }
  }
  return new Set(
    selected
      .map((item) => item.point.atom.row)
  );
}

function buildComparablePopulationSchemes(tables: TableDataset[], kind: string) {
  return tables
    .map((candidate) => {
      const columns = getPopulationColumns(candidate);
      if (!columns || populationKindLabel(candidate, columns.value) !== kind || kind === "Population value") {
        return null;
      }
      const points = buildPopulationPoints(candidate).points;
      const explicitIndices = points
        .map((point) => point.atomIndex)
        .filter((index): index is number => index !== null);
      const indexBase = inferParserBondIndexBase(explicitIndices, points.length);
      const values = new Map<number, PopulationPoint>();
      for (const point of points) {
        const key = comparablePopulationAtomKey(point, indexBase);
        if (key !== null && !values.has(key)) {
          values.set(key, point);
        }
      }
      if (!values.size) {
        return null;
      }
      return {
        id: candidate.id,
        label: populationSchemeLabel(candidate),
        title: candidate.title,
        columns,
        values,
        net: points.reduce((sum, point) => sum + point.value, 0),
        count: points.length
      };
    })
    .filter((scheme): scheme is NonNullable<typeof scheme> => scheme !== null);
}

function buildPopulationSchemeComparisons(schemes: ReturnType<typeof buildComparablePopulationSchemes>) {
  const allKeys = Array.from(new Set(schemes.flatMap((scheme) => Array.from(scheme.values.keys())))).sort((a, b) => a - b);
  return allKeys
    .map((key) => {
      const values = schemes
        .map((scheme) => {
          const point = scheme.values.get(key);
          return point ? { scheme: scheme.label, value: point.value, point } : null;
        })
        .filter((item): item is { scheme: string; value: number; point: PopulationPoint } => item !== null);
      if (values.length < 2) {
        return null;
      }
      const numeric = values.map((item) => item.value);
      const spread = Math.max(...numeric) - Math.min(...numeric);
      const rawSigns = numeric.map(populationValueSign);
      const signs = new Set(rawSigns.filter((sign) => sign !== 0));
      const hasNearZero = rawSigns.includes(0);
      return {
        key,
        label: comparablePopulationAtomLabel(key, values[0].point),
        values,
        spread,
        signClass: signs.size > 1 ? "sign-flip" : hasNearZero || signs.size === 0 ? "near-zero" : "consistent"
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null)
    .sort((a, b) => {
      const signPriority = Number(b.signClass === "sign-flip") - Number(a.signClass === "sign-flip");
      return signPriority || b.spread - a.spread;
    });
}

function comparablePopulationAtomKey(point: PopulationPoint, indexBase: "zero" | "one") {
  if (point.atomIndex !== null) {
    return point.atomIndex - (indexBase === "one" ? 1 : 0);
  }
  return point.row - 1;
}

function comparablePopulationAtomLabel(key: number, point: PopulationPoint) {
  const symbol = String(point.sourceRow.symbol ?? point.sourceRow.element ?? "").trim();
  return `${symbol || "Atom"} ${key + 1}`;
}

function populationSchemeValueSummary(row: ReturnType<typeof buildPopulationSchemeComparisons>[number]) {
  return row.values.map((item) => `${item.scheme} ${formatNumber(item.value, 4, "")}`).join(" / ");
}

function populationSchemeGuidance(kind: string, schemeCount: number) {
  if (kind === "Atomic charge") {
    return schemeCount > 1
      ? "Partial charges are scheme-dependent; compare spread and sign flips before assigning chemical meaning."
      : "Partial charges are not observables; use the scheme provenance and signed sum before interpreting sites.";
  }
  if (kind === "Spin population") {
    return "Local spin is a projection of a whole-molecule spin state; inspect signed localization and net spin together.";
  }
  if (kind === "Bond order") {
    return "Bond orders are chemical indices from the selected population model; use them with distances and connectivity.";
  }
  return "Population values are parser-provided descriptors; inspect provenance and row labels before interpretation.";
}

function populationPhysicalStatus(kind: string) {
  if (kind === "Atomic charge") {
    return "not observable";
  }
  if (kind === "Spin population") {
    return "projected local spin";
  }
  if (kind === "Bond order") {
    return "chemical index";
  }
  return "descriptor";
}

function populationPhysicalStatusDetail(kind: string) {
  if (kind === "Atomic charge") {
    return "atomic partial charges partition density by convention; do not read them as formal oxidation states.";
  }
  if (kind === "Spin population") {
    return "spin population partitions alpha-beta density; interpret relative to the total spin state and projection scheme.";
  }
  if (kind === "Bond order") {
    return "bond orders summarize density sharing; inspect distance, valence, and scheme before naming a bond.";
  }
  return "population rows are analysis descriptors and should remain tied to parser provenance.";
}

function populationSchemeFamily(table: TableDataset, kind: string): { label: string; detail: string; status: ProvenanceAuditStatus } {
  const context = `${populationSchemeLabel(table)} ${table.title} ${table.path} ${table.propertyKey}`.toLowerCase();
  if (kind === "Spin population" || /spin/.test(context)) {
    return {
      label: "spin-density projection",
      detail: "local alpha-beta population; sign and magnitude depend on the selected density partition",
      status: "warn"
    };
  }
  if (/chelpg|resp|esp|mk|merz|kollman/.test(context)) {
    return {
      label: "ESP fit",
      detail: "charges are fitted to reproduce electrostatic potential, not orbital populations",
      status: "ok"
    };
  }
  if (/nbo|npa|natural/.test(context)) {
    return {
      label: "natural population",
      detail: "natural atomic orbital occupancy/charge model; keep NBO block and density provenance",
      status: "ok"
    };
  }
  if (/mulliken|loewdin|lowdin/.test(context)) {
    return {
      label: "orbital population partition",
      detail: "basis-set-sensitive AO population partition; best for trends and cross-scheme comparison",
      status: "warn"
    };
  }
  if (/mayer|wiberg|nbi|bond/.test(context) || kind === "Bond order") {
    return {
      label: "bond-order index",
      detail: "density-sharing index; use with geometry, valence, and source threshold",
      status: "ok"
    };
  }
  if (/hirshfeld|mbis|cm5|aim|bader|becke|vdd/.test(context)) {
    return {
      label: "density/volume partition",
      detail: "real-space or stockholder-style partition; compare against ESP/orbital families before claims",
      status: "ok"
    };
  }
  return {
    label: "population descriptor",
    detail: "family not inferred from parser labels; keep table path and column names visible",
    status: "warn"
  };
}

function populationBasisDependenceDetail(family: string, table: TableDataset) {
  const source = compactTableTitle(table.title);
  if (family === "ESP fit") {
    return `${source}; sensitive to molecular surface/grid and conformer geometry.`;
  }
  if (family === "natural population") {
    return `${source}; sensitive to NBO block, selected density, and natural orbital occupancy.`;
  }
  if (family === "orbital population partition") {
    return `${source}; sensitive to basis set, overlap partition, and density choice.`;
  }
  if (family === "bond-order index") {
    return `${source}; source threshold, density, and distance context are required.`;
  }
  if (family === "spin-density projection") {
    return `${source}; compare with total multiplicity and spin-density surfaces when available.`;
  }
  return `${source}; parser path and column role define reuse context.`;
}
