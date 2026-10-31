import { useEffect, useMemo, useState } from "react";
import { isWorkbenchSnapshot, markWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import { sourceSnapshotSelector } from "../workbenchModules/sourceSnapshot";

import type { PropertiesResponse } from "../api";
import type {
  ChargeSpinAtomValue,
  ChargeSpinClaimLedgerRow,
  ChargeSpinComparison,
  ChargeSpinDecisionRow,
  ChargeSpinKind,
  ChargeSpinPartitionRow,
  ChargeSpinProtocolRow,
  ChargeSpinReportProtocolManifest,
  ChargeSpinScheme,
  ChargeSpinSchemeInsight,
  ChargeSpinSurfaceBridgeManifest,
  ChargeSpinSurfaceBridgeRow,
  ChargeSpinUncertaintyManifest,
  ChargeSpinUncertaintyRow,
  GeometryAtom,
  GeometryBond,
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRadiusModel,
  MoleculeRepresentationMode,
  ProvenanceAuditStatus
} from "../workbenchDomain";
import { getNboNpaRows } from "./NboWorkspace";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { densityHasAnySidecarRole, densityHasSidecarRole, densitySidecarFile } from "./DensitySidecars";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import {
  atomFromParsedBondIndex,
  inferParserBondIndexBase
} from "./moleculeAtomIndexing";
import {
  buildCovalentComponentBonds,
  molecularComponents
} from "./moleculeConnectivity";
import {
  normalizeElementSymbol
} from "./moleculeElementPalettes";
import {
  inferMolecularCharge,
  inferMolecularMultiplicity,
  summarizeComposition
} from "./moleculeReadouts";
import {
  MOLECULE_PROPERTY_PALETTES
} from "./moleculeViewerModel";
import type { MoleculePropertyPaletteKey } from "./moleculeViewerModel";
import { MoleculeViewer } from "./MoleculeViewer";
import { GeometrySourceSelector, useGeometrySource } from "./GeometrySourceSelection";
import { buildPopulationPoints, populationKindLabel, populationSchemeLabel, populationValueSign } from "./PopulationShared";
import {
  clamp,
  compactTableTitle,
  downloadCsv,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  formatSignedNumber,
  getArray,
  getRecord,
  interpolateRgb,
  isPlainObject,
  safeFileName,
  shortValue
} from "./workbenchShared";
import { downloadSvgElement } from "./workbenchSvgExport";
import { pearsonCorrelation, rankValues } from "./workbenchStats";
import {
  getNboObject,
  getPopulationColumns,
  getScfObject,
  isPopulationTable
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";

export type ChargeSpinBondBuilder = (atoms: GeometryAtom[], properties: PropertiesResponse | null) => GeometryBond[];

export function buildChargeSpinGeometryMapping(scheme: ChargeSpinScheme | null, atoms: GeometryAtom[]) {
  const base = { sourceRowCount: scheme?.rows.length ?? 0, coordinateAtomCount: atoms.length, mappedAtomCount: 0, propertyGeometryAssociation: "unverified" as const };
  if (!scheme) return { ...base, status: "unresolved" as const, reason: "No property scheme is selected." };
  if (!atoms.length) return { ...base, status: "not-selected" as const, reason: "Select coordinates to check atom correspondence." };
  if (scheme.rows.length !== atoms.length) return { ...base, status: "incompatible" as const, reason: `Property rows (${scheme.rows.length}) and coordinate atoms (${atoms.length}) differ; values remain available as source rows.` };
  const atomByRow = new Map(atoms.map(atom => [atom.row, atom]));
  const indices = scheme.rows.map(row => row.atomIndex);
  if (indices.some(index => index === null) || indices.some(index => !Number.isInteger(index))) return { ...base, status: "unresolved" as const, reason: "Complete integer atom indices are not reported; molecular coloring and geometry groups are unavailable." };
  const uniqueIndices = new Set(indices);
  const sortedIndices = [...uniqueIndices].sort((left, right) => Number(left) - Number(right));
  const contiguous = sortedIndices.length === atoms.length && (sortedIndices.every((value, index) => value === index) || sortedIndices.every((value, index) => value === index + 1));
  if (!contiguous || atomByRow.size !== atoms.length || new Set(scheme.rows.map(row => row.atomRow)).size !== atoms.length || scheme.rows.some(row => !atomByRow.has(row.atomRow))) return { ...base, status: "incompatible" as const, reason: "Atom indices do not form the same complete set; molecular coloring and geometry groups are unavailable." };
  for (const row of scheme.rows) {
    const atom = atomByRow.get(row.atomRow)!;
    const sourceSymbol = normalizeElementSymbol(row.symbol);
    const coordinateSymbol = normalizeElementSymbol(atom.symbol);
    if (!sourceSymbol || row.symbol === "Atom" || !coordinateSymbol) return { ...base, status: "unresolved" as const, reason: `Element identity is not reported for source atom ${row.atomIndex}; molecular coloring and geometry groups are unavailable.` };
    if (sourceSymbol !== coordinateSymbol) return { ...base, status: "incompatible" as const, reason: `Source atom ${row.atomIndex} is ${sourceSymbol}, but coordinate row ${atom.row} is ${coordinateSymbol}; source atom identities are preserved.` };
  }
  return { ...base, status: "compatible" as const, mappedAtomCount: scheme.rows.length, reason: "Atom count, indices and elements match. Property/geometry calculation and state association remains unverified." };
}

export function MoleculeInlinePropertyScale({
  scheme,
  mappedCount,
  atomCount,
  paletteKey
}: {
  scheme: ChargeSpinScheme;
  mappedCount: number;
  atomCount: number;
  paletteKey: MoleculePropertyPaletteKey;
}) {
  const palette = MOLECULE_PROPERTY_PALETTES[paletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  const maxAbs = scheme.maxAbs || Math.max(Math.abs(scheme.min), Math.abs(scheme.max), 1);
  return (
    <div className="molecule-inline-property-scale" aria-label={`${scheme.label} ${scheme.kind} color scale`}>
      <strong>{scheme.label} {scheme.kind}</strong>
      <span>{mappedCount}/{atomCount} atoms</span>
      <span className="molecule-inline-property-ramp">
        <i
          className="molecule-inline-property-gradient"
          style={{ background: `linear-gradient(90deg, ${palette.negative}, ${palette.zero}, ${palette.positive})` }}
        />
        <span className="molecule-inline-property-ticks" aria-hidden="true">
          <em>{formatSignedNumber(-maxAbs, 2)}</em>
          <em>0</em>
          <em>{formatSignedNumber(maxAbs, 2)}</em>
        </span>
      </span>
    </div>
  );
}

export function MoleculePropertyLegend({
  scheme,
  mappedCount,
  atomCount,
  paletteKey
}: {
  scheme: ChargeSpinScheme;
  mappedCount: number;
  atomCount: number;
  paletteKey: MoleculePropertyPaletteKey;
}) {
  const strongest = scheme.rows.slice(0, 4);
  const palette = MOLECULE_PROPERTY_PALETTES[paletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  return (
    <div className="molecule-property-legend">
      <div className="molecule-property-scale" aria-label={`${scheme.label} ${scheme.kind} color scale`}>
        <span>{scheme.min.toFixed(3)}</span>
        <i style={{ background: moleculePropertyPaletteCssGradient(paletteKey) }} />
        <span>{scheme.max.toFixed(3)}</span>
      </div>
      <div className="molecule-property-summary">
        <strong>{scheme.label} {scheme.kind}</strong>
        <span>{mappedCount}/{atomCount} atom(s) mapped; net {scheme.net.toFixed(4)}; palette {palette.shortLabel}</span>
        <small>{scheme.provenance}</small>
      </div>
      <div className="molecule-property-extrema">
        {strongest.map((row) => (
          <span key={row.key}>{row.label} {row.value.toFixed(3)}</span>
        ))}
      </div>
    </div>
  );
}

export function ChargeSpinWorkspace({
  properties,
  visibleKeys,
  tables,
  buildMoleculeBonds
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  buildMoleculeBonds: ChargeSpinBondBuilder;
}) {
  const geometrySource = useGeometrySource(tables);
  const { atoms } = geometrySource;
  const bonds = useMemo(() => buildMoleculeBonds(atoms, properties), [atoms, properties, buildMoleculeBonds]);
  const schemes = useMemo(() => buildChargeSpinSchemes(properties, tables, atoms), [atoms, properties, tables]);
  const chargeSchemes = schemes.filter((scheme) => scheme.kind === "charge");
  const spinSchemes = schemes.filter((scheme) => scheme.kind === "spin");
  const [kind, setKind] = useState<ChargeSpinKind>(chargeSchemes.length || !spinSchemes.length ? "charge" : "spin");
  const activeSchemes = schemes.filter((scheme) => scheme.kind === kind);
  const [schemeId, setSchemeId] = useState("");
  const activeScheme = activeSchemes.find((scheme) => scheme.id === schemeId) ?? activeSchemes[0] ?? null;
  const geometryMapping = useMemo(() => buildChargeSpinGeometryMapping(activeScheme, atoms), [activeScheme, atoms]);
  const comparisons = useMemo(() => buildChargeSpinComparisons(activeSchemes), [activeSchemes]);
  const uncertaintyRows = useMemo(() => buildChargeSpinUncertaintyRows(activeSchemes), [activeSchemes]);
  const uncertaintyManifest = useMemo(
    () => buildChargeSpinUncertaintyManifest(kind, activeScheme, activeSchemes, uncertaintyRows),
    [activeScheme, activeSchemes, kind, uncertaintyRows]
  );
  const decisionRows = useMemo(
    () => buildChargeSpinDecisionRows({
      activeScheme,
      activeSchemes,
      allSchemes: schemes,
      comparisons,
      spinSchemes,
      properties
    }),
    [activeScheme, activeSchemes, comparisons, properties, schemes, spinSchemes]
  );
  const partitionRows = useMemo(
    () => activeScheme ? buildChargeSpinPartitionRows(activeScheme, atoms, bonds) : [],
    [activeScheme, atoms, bonds]
  );
  const claimLedgerRows = useMemo(
    () => activeScheme
      ? buildChargeSpinClaimLedgerRows({
          activeScheme,
          activeSchemes,
          comparisons,
          properties
        })
      : [],
    [activeScheme, activeSchemes, comparisons, properties]
  );
  const surfaceBridgeRows = useMemo(
    () => activeScheme
      ? buildChargeSpinSurfaceBridgeRows({
          activeScheme,
          allSchemes: schemes,
          spinSchemes,
          properties
        })
      : [],
    [activeScheme, properties, schemes, spinSchemes]
  );
  const surfaceBridgeManifest = useMemo(
    () => activeScheme
      ? buildChargeSpinSurfaceBridgeManifest(activeScheme, surfaceBridgeRows, properties)
      : null,
    [activeScheme, properties, surfaceBridgeRows]
  );
  const reportProtocolRows = useMemo(
    () => activeScheme
      ? buildChargeSpinReportProtocolRows({
          activeScheme,
          activeSchemes,
          allSchemes: schemes,
          comparisons,
          partitionRows,
          spinSchemes,
          properties,
          atoms,
          geometryMapping
        })
      : [],
    [activeScheme, activeSchemes, atoms, comparisons, geometryMapping, partitionRows, properties, schemes, spinSchemes]
  );
  const reportProtocolManifest = useMemo(
    () => activeScheme
      ? buildChargeSpinReportProtocolManifest({
          activeScheme,
          activeSchemes,
          allSchemes: schemes,
          comparisons,
          partitionRows,
          spinSchemes,
          properties,
          atoms,
          geometryMapping,
          geometryTable: geometrySource.table,
          claimLedgerRows,
          decisionRows,
          protocolRows: reportProtocolRows
        })
      : null,
    [activeScheme, activeSchemes, atoms, claimLedgerRows, comparisons, decisionRows, geometryMapping, geometrySource.table, partitionRows, properties, reportProtocolRows, schemes, spinSchemes]
  );
  const largestSpread = comparisons[0] ?? null;
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const activeNetRange = activeSchemes.length
    ? `${formatNullableNumber(Math.min(...activeSchemes.map((scheme) => scheme.net)), 4)} to ${formatNullableNumber(Math.max(...activeSchemes.map((scheme) => scheme.net)), 4)}`
    : "N/A";

  useEffect(() => {
    if (kind === "charge" && !chargeSchemes.length && spinSchemes.length) {
      setKind("spin");
    }
    if (kind === "spin" && !spinSchemes.length && chargeSchemes.length) {
      setKind("charge");
    }
  }, [chargeSchemes.length, kind, spinSchemes.length]);

  useEffect(() => {
    if (activeSchemes.length && !activeSchemes.some((scheme) => scheme.id === schemeId)) {
      setSchemeId(activeSchemes[0].id);
    }
  }, [activeSchemes, schemeId]);

  if (!schemes.length) {
    return (
      <DomainEmpty
        title="No atomic charge or spin-population payload was detected"
        body="The selected parser payload did not expose Mulliken, Loewdin, Hirshfeld, MBIS, CHELPG, NPA, or spin-population rows."
        fallback={properties ? <DomainWorkspace view="charges" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  return (
    <div className="charge-spin-workspace">
      <GeometrySourceSelector source={geometrySource} label="Charge/spin coordinates" />
      <ChargeSpinMapPanel key={geometrySource.table?.id ?? "none"}
        geometryTable={geometrySource.table}
        atoms={atoms}
        bonds={bonds}
        activeScheme={activeScheme}
        geometryMapping={geometryMapping}
        kind={kind}
        schemes={activeSchemes}
        allSchemes={schemes}
        schemeId={activeScheme?.id ?? schemeId}
        onKind={setKind}
        onScheme={setSchemeId}
      />
      <section className="charge-spin-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Atomic charge and spin analysis</p>
            <h3>{activeScheme ? activeScheme.label : "Scheme-dependent local descriptors"}</h3>
          </div>
          <span className="quiet-text">
            Partial charges and local spin populations are interpretive projections, not observables. Compare schemes before assigning chemical meaning.
          </span>
        </div>
        <div className="charge-spin-metric-grid">
          <article className="metric-card charge-spin-metric-card">
            <span>Charge schemes</span>
            <strong>{chargeSchemes.length}</strong>
            <small>{chargeSchemes.map((scheme) => scheme.label).join(" / ") || "not parsed"}</small>
          </article>
          <article className="metric-card charge-spin-metric-card">
            <span>Spin schemes</span>
            <strong>{spinSchemes.length || "not parsed"}</strong>
            <small>{spinSchemes.length ? spinSchemes.map((scheme) => scheme.label).join(" / ") : "local spin rows absent"}</small>
          </article>
          <article className="metric-card charge-spin-metric-card">
            <span>Mapped atoms</span>
            <strong>{geometryMapping.status === "compatible" ? `${geometryMapping.mappedAtomCount}/${atoms.length}` : "Not mapped"}</strong>
            <small>{geometryMapping.status === "compatible" ? "count, index and element checks passed" : `${activeScheme?.rows.length ?? 0} complete source row(s)`}</small>
          </article>
          <article className="metric-card charge-spin-metric-card">
            <span>Largest spread</span>
            <strong>{largestSpread ? formatNullableNumber(largestSpread.spread, 5) : "N/A"}</strong>
            <small>{largestSpread ? largestSpread.label : "single scheme or no overlap"}</small>
          </article>
          <article className="metric-card charge-spin-metric-card">
            <span>Sign disagreements</span>
            <strong>{signFlips}</strong>
            <small>{kind === "charge" ? "charge sign flips across schemes" : "opposite local spin signs"}</small>
          </article>
          <article className="metric-card charge-spin-metric-card">
            <span>Net signed range</span>
            <strong>{activeNetRange}</strong>
            <small>{kind === "charge" ? "sum should track molecular charge" : "sum tracks projected spin population"}</small>
          </article>
        </div>
      </section>
      <ChargeSpinSchemePanel schemes={schemes} activeScheme={activeScheme} onScheme={setSchemeId} onKind={setKind} />
      <ChargeSpinGroupPartitionPanel activeScheme={activeScheme} atoms={atoms} rows={partitionRows} properties={properties} geometryTable={geometrySource.table} />
      <ChargeSpinConsensusPanel kind={kind} comparisons={comparisons} />
      <ChargeSpinUncertaintyPanel kind={kind} rows={uncertaintyRows} manifest={uncertaintyManifest} />
      <ChargeSpinLocalSpinPanel spinSchemes={spinSchemes} />
      <ChargeSpinRowsPanel activeScheme={activeScheme} comparisons={comparisons} />
      <ModuleAuditDrawer
        title="Charge/spin method notes and exports"
        summary="Scheme decision matrix, interpretation guardrails, surface bridge, and report protocol."
      >
        <ChargeSpinDecisionMatrixPanel rows={decisionRows} />
        <ChargeSpinInterpretationPanel activeScheme={activeScheme} activeSchemes={activeSchemes} comparisons={comparisons} properties={properties} />
        <ChargeSpinClaimLedgerPanel rows={claimLedgerRows} activeScheme={activeScheme} />
        <ChargeSpinSurfaceBridgePanel rows={surfaceBridgeRows} manifest={surfaceBridgeManifest} />
        <ChargeSpinReportProtocolPanel rows={reportProtocolRows} manifest={reportProtocolManifest} />
      </ModuleAuditDrawer>
    </div>
  );
}

function ChargeSpinMapPanel({
  geometryTable,
  atoms,
  bonds,
  activeScheme,
  geometryMapping,
  kind,
  schemes,
  allSchemes,
  schemeId,
  onKind,
  onScheme
}: {
  geometryTable: TableDataset | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  activeScheme: ChargeSpinScheme | null;
  geometryMapping: ReturnType<typeof buildChargeSpinGeometryMapping>;
  kind: ChargeSpinKind;
  schemes: ChargeSpinScheme[];
  allSchemes: ChargeSpinScheme[];
  schemeId: string;
  onKind: (kind: ChargeSpinKind) => void;
  onScheme: (id: string) => void;
}) {
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showLabels, setShowLabels] = useState(true);
  const hasCharge = allSchemes.some((scheme) => scheme.kind === "charge");
  const hasSpin = allSchemes.some((scheme) => scheme.kind === "spin");

  return (
    <section className="charge-spin-map-panel wb-panel" data-property-mapping-status={geometryMapping.status}>
      <div className="canvas-toolbar compact-toolbar">
        <div>
          <p className="eyebrow">Molecular map</p>
          <h3>{activeScheme ? `${activeScheme.label} ${kind === "charge" ? "charge" : "spin population"}` : "No active scheme"}</h3>
        </div>
        <div className="molecule-controls">
          <label>
            Property
            <select aria-label="Charge/spin property" value={kind} onChange={(event) => onKind(event.target.value as ChargeSpinKind)}>
              <option value="charge" disabled={!hasCharge}>charge</option>
              <option value="spin" disabled={!hasSpin}>spin</option>
            </select>
          </label>
          <label>
            Scheme
            <select aria-label="Charge/spin scheme" value={schemeId} onChange={(event) => onScheme(event.target.value)}>
              {schemes.map((scheme) => <option key={scheme.id} value={scheme.id}>{scheme.label}</option>)}
            </select>
          </label>
        </div>
      </div>
      {atoms.length ? <MoleculeViewer
        job={null} atoms={atoms} bonds={bonds} dipole={null}
        geometrySource={geometryTable ? { table_id: geometryTable.id, path: geometryTable.path, association: "unverified" } : null}
        projection={projection} showLabels={showLabels}
        propertySchemes={activeScheme && geometryMapping.status === "compatible" ? [activeScheme] : []}
        preferredPropertySchemeId={geometryMapping.status === "compatible" ? activeScheme?.id ?? "" : ""}
        onProjectionChange={setProjection} onShowLabelsChange={setShowLabels}
      /> : <div className="empty-state small">Select coordinates to map the atomic values. Complete values remain available below.</div>}
      {atoms.length > 0 && geometryMapping.status !== "compatible" && <p className="quiet-text" role="status">Property mapping unavailable: {geometryMapping.reason}</p>}
    </section>
  );
}

function ChargeSpinSchemePanel({
  schemes,
  activeScheme,
  onScheme,
  onKind
}: {
  schemes: ChargeSpinScheme[];
  activeScheme: ChargeSpinScheme | null;
  onScheme: (id: string) => void;
  onKind: (kind: ChargeSpinKind) => void;
}) {
  return (
    <section className="charge-spin-scheme-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme provenance</p>
          <h3>{schemes.length} parsed charge/spin scheme(s)</h3>
        </div>
        <span className="quiet-text">Mulliken/Loewdin are population partitions, CHELPG/RESP are ESP fits, NPA uses natural atomic orbitals, and local spin is a projection of the total wavefunction.</span>
      </div>
      <div className="charge-spin-source-grid">
        {schemes.map((scheme) => (
          <button
            type="button"
            className={`charge-spin-source-card ${activeScheme?.id === scheme.id ? "selected" : ""} ${scheme.kind}`}
            key={scheme.id}
            onClick={() => {
              onKind(scheme.kind);
              onScheme(scheme.id);
            }}
          >
            <span>{scheme.kind === "charge" ? "charge" : "spin"}</span>
            <strong>{scheme.label}</strong>
            <small>{scheme.rows.length} atom row(s), net {formatNullableNumber(scheme.net, 5)}</small>
            <em>{scheme.provenance}</em>
          </button>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinDecisionMatrixPanel({ rows }: { rows: ChargeSpinDecisionRow[] }) {
  const manifestText = JSON.stringify({
    schema: "orca-workbench-charge-spin-scheme-decision-matrix/v1",
    rows,
    caveats: [
      "Population quantities are useful descriptors but not observables.",
      "Use NPA/natural, density/stockholder, ESP-fit, AO population, and spin-projection rows for different scientific questions.",
      "Atom-colored charge and spin maps are not ESP, electron-density, or spin-density surfaces without cube/grid provenance."
    ],
    researchAnchors: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html#orca-chelpg"
    ]
  }, null, 2);
  return (
    <section className="charge-spin-decision-panel wb-panel" aria-label="Charge and spin scheme decision matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme decision matrix</p>
          <h3>Choose the population model for the scientific claim</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-charge-spin-scheme-decision-matrix.json", "application/json", manifestText)}>
          Export decision matrix
        </button>
      </div>
      <span className="quiet-text">
        NPA/natural charges, electrostatic-potential fits, density/stockholder partitions, AO populations, and local spin projections answer different questions; they are not observables.
      </span>
      <div className="charge-spin-decision-grid">
        {rows.map((row) => (
          <article className={`charge-spin-decision-card ${row.status}`} key={row.key}>
            <span>{row.claimRoute}</span>
            <strong>{row.preferredEvidence}</strong>
            <em>{row.activeEvidence}</em>
            <small>{row.useWhen}</small>
            <i>{row.failureMode}</i>
          </article>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinInterpretationPanel({
  activeScheme,
  activeSchemes,
  comparisons,
  properties
}: {
  activeScheme: ChargeSpinScheme | null;
  activeSchemes: ChargeSpinScheme[];
  comparisons: ChargeSpinComparison[];
  properties: PropertiesResponse | null;
}) {
  if (!activeScheme) {
    return null;
  }
  const insight = chargeSpinSchemeInsight(activeScheme);
  const route = chargeSpinRecommendedRoute(activeScheme, activeSchemes);
  const balance = chargeSpinBalanceCheck(activeScheme, properties);
  const agreement = chargeSpinAgreementCheck(activeScheme.kind, activeSchemes, comparisons);
  const report = chargeSpinReportingSentence(activeScheme, comparisons, balance);
  return (
    <section className="charge-spin-interpretation-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Interpretation guardrails</p>
          <h3>{activeScheme.label} is {insight.family}</h3>
        </div>
        <span className="quiet-text">
          Charge and spin values are not observables; they are useful only when the scheme, density/source, net balance, and disagreement pattern travel with the number.
        </span>
      </div>
      <div className="charge-spin-guardrail-grid">
        <article className={`charge-spin-guardrail-card ${insight.status}`}>
          <span>Scientific status</span>
          <strong>{insight.confidence}</strong>
          <small>{insight.bestUse}</small>
        </article>
        <article className={`charge-spin-guardrail-card ${route.status}`}>
          <span>Recommended route</span>
          <strong>{route.value}</strong>
          <small>{route.detail}</small>
        </article>
        <article className={`charge-spin-guardrail-card ${balance.status}`}>
          <span>Balance check</span>
          <strong>{balance.value}</strong>
          <small>{balance.detail}</small>
        </article>
        <article className={`charge-spin-guardrail-card ${agreement.status}`}>
          <span>Agreement</span>
          <strong>{agreement.value}</strong>
          <small>{agreement.detail}</small>
        </article>
      </div>
      <div className="charge-spin-report-box">
        <div>
          <span>Scheme-qualified report</span>
          <strong>{report.headline}</strong>
        </div>
        <p>{report.text}</p>
        <small>{insight.caution}</small>
      </div>
    </section>
  );
}

function ChargeSpinClaimLedgerPanel({
  rows,
  activeScheme
}: {
  rows: ChargeSpinClaimLedgerRow[];
  activeScheme: ChargeSpinScheme | null;
}) {
  if (!activeScheme) {
    return null;
  }
  return (
    <section className="charge-spin-claim-ledger-panel wb-panel" aria-label="Charge and spin claim ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Claim ledger</p>
          <h3>What {activeScheme.label} can and cannot support</h3>
        </div>
        <span className="quiet-text">
          Treat each atom number as a qualified claim: scheme family, non-observable status, balance check, cross-scheme evidence, and surface handoff must travel with the value.
        </span>
      </div>
      <div className="charge-spin-claim-ledger-grid">
        {rows.map((row) => (
          <article className={`charge-spin-claim-ledger-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinSurfaceBridgePanel({
  rows,
  manifest
}: {
  rows: ChargeSpinSurfaceBridgeRow[];
  manifest: ChargeSpinSurfaceBridgeManifest | null;
}) {
  if (!manifest) {
    return null;
  }
  const manifestText = JSON.stringify(manifest, null, 2);
  const readyCount = rows.filter((row) => row.status === "ok").length;
  const warnCount = rows.filter((row) => row.status === "warn").length;
  const blockedCount = rows.filter((row) => row.status === "missing").length;
  return (
    <section className="charge-spin-surface-bridge-panel wb-panel" aria-label="Charge and spin surface density bridge">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Surface/density bridge</p>
          <h3>Separate atom overlays from density, ESP, and spin-density figures</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-charge-spin-surface-bridge.json", "application/json", manifestText)}>
          Export surface bridge
        </button>
      </div>
      <span className="quiet-text">
        Atom-colored charge/spin maps are scheme-qualified population overlays. Electron-density, electrostatic-potential, and spin-density surface claims require cube/plt/grid provenance.
      </span>
      <div className="charge-spin-surface-summary">
        <article className={manifest.surfaceReadiness.electronDensityCube ? "charge-spin-surface-summary-card ok" : "charge-spin-surface-summary-card warn"}>
          <span>Electron density</span>
          <strong>{manifest.surfaceReadiness.electronDensityCube ? "cube/plot ready" : manifest.surfaceReadiness.densityContainer ? "container ready" : "not confirmed"}</strong>
          <small>{manifest.surfaceReadiness.densitySource}</small>
        </article>
        <article className={manifest.surfaceReadiness.electrostaticPotentialCube ? "charge-spin-surface-summary-card ok" : "charge-spin-surface-summary-card warn"}>
          <span>ESP surface</span>
          <strong>{manifest.surfaceReadiness.electrostaticPotentialCube ? "potential grid ready" : "grid missing"}</strong>
          <small>{manifest.surfaceReadiness.espSource}</small>
        </article>
        <article className={manifest.surfaceReadiness.spinDensityCube ? "charge-spin-surface-summary-card ok" : "charge-spin-surface-summary-card warn"}>
          <span>Spin density</span>
          <strong>{manifest.surfaceReadiness.spinDensityCube ? "signed grid ready" : "grid missing"}</strong>
          <small>{manifest.surfaceReadiness.spinDensitySource}</small>
        </article>
        <article className={warnCount || blockedCount ? "charge-spin-surface-summary-card warn" : "charge-spin-surface-summary-card ok"}>
          <span>Route status</span>
          <strong>{readyCount}/{rows.length} ready</strong>
          <small>{warnCount || blockedCount ? `${warnCount} qualified route(s), ${blockedCount} blocked route(s); keep caveats with the figure` : "all bridge routes have the minimum evidence"}</small>
        </article>
      </div>
      <div className="charge-spin-surface-bridge-grid">
        {rows.map((row) => (
          <article className={`charge-spin-surface-bridge-card ${row.status}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.currentEvidence}</strong>
            <em>{row.requiredEvidence}</em>
            <small>{row.allowedClaim}</small>
            <i>{row.forbiddenClaim}</i>
            <b>{row.nextAction}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinReportProtocolPanel({
  rows,
  manifest
}: {
  rows: ChargeSpinProtocolRow[];
  manifest: ChargeSpinReportProtocolManifest | null;
}) {
  if (!manifest) {
    return null;
  }
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="charge-spin-protocol-panel wb-panel" aria-label="Charge and spin report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Charge/spin report protocol</p>
          <h3>Scheme-qualified population report</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-charge-spin-report-protocol.json", "application/json", manifestText)}>
          Export report protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the active scheme family, scheme decision matrix, balance check, cross-scheme disagreement, fragment/group accounting, local-spin caveat, and export handoff.
      </span>
      <div className="charge-spin-protocol-grid">
        {rows.map((row) => (
          <article className={`charge-spin-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinGroupPartitionPanel({
  activeScheme,
  atoms,
  rows,
  properties,
  geometryTable
}: {
  activeScheme: ChargeSpinScheme | null;
  atoms: GeometryAtom[];
  rows: ChargeSpinPartitionRow[];
  properties: PropertiesResponse | null;
  geometryTable: TableDataset | null;
}) {
  if (!activeScheme || !rows.length) {
    return null;
  }
  const elementRows = rows.filter((row) => row.groupKind === "element");
  const componentRows = rows.filter((row) => row.groupKind === "component");
  const topRow = rows.slice().sort((left, right) => right.absSum - left.absSum)[0] ?? null;
  const expectedCharge = activeScheme.kind === "charge" ? inferMolecularCharge(properties) : null;
  const closureError = activeScheme.kind === "charge" && expectedCharge !== null ? activeScheme.net - expectedCharge : 0;
  const exportRows = chargeSpinPartitionExportRows(activeScheme, rows, geometryTable);
  const exportColumns = ["scheme", "kind", "group_kind", "group", "atom_count", "mapped_count", "sum", "absolute_sum", "absolute_share", "positive_rows", "negative_rows", "detail", "geometry_table_id", "geometry_path", "property_geometry_association"];
  const fragmentLabel = activeScheme.kind === "charge" ? "fragment charge" : "fragment spin population";
  return (
    <section className="charge-spin-partition-panel wb-panel" aria-label="Charge and spin group partition audit">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Fragment/group partition audit</p>
          <h3>{activeScheme.label} {fragmentLabel} accounting</h3>
        </div>
        <button type="button" disabled={!rows.length} onClick={() => downloadCsv("orca-charge-spin-group-partition.csv", exportRows, exportColumns)}>
          Export group CSV
        </button>
      </div>
      <div className="charge-spin-partition-card-grid">
        <article className="charge-spin-partition-card">
          <span>Element groups</span>
          <strong>{elementRows.length}</strong>
          <small>atomic rows summed by element from the active parser scheme</small>
        </article>
        <article className={componentRows.length > 1 ? "charge-spin-partition-card" : "charge-spin-partition-card warn"}>
          <span>Connectivity components</span>
          <strong>{componentRows.length || "N/A"}</strong>
          <small>{componentRows.length > 1 ? "component sums expose separated fragments" : "single component or row-only data; no separated fragment claim"}</small>
        </article>
        <article className="charge-spin-partition-card">
          <span>Dominant group</span>
          <strong>{topRow ? `${topRow.label} ${formatNullableNumber(topRow.sum, 4)}` : "N/A"}</strong>
          <small>{topRow ? `${(topRow.share * 100).toFixed(1)}% of absolute ${activeScheme.kind} partition` : "no mapped group rows"}</small>
        </article>
        <article className={Math.abs(closureError) <= 0.01 || activeScheme.kind === "spin" ? "charge-spin-partition-card" : "charge-spin-partition-card warn"}>
          <span>Net closure</span>
          <strong>{activeScheme.kind === "charge" && expectedCharge !== null ? `q ${formatNullableNumber(activeScheme.net, 4)} vs ${formatNullableNumber(expectedCharge, 4)}` : `net ${formatNullableNumber(activeScheme.net, 4)}`}</strong>
          <small>{activeScheme.kind === "charge" ? "group sums should preserve molecular charge when atom mapping is complete" : "spin-population groups are projections of the total spin density"}</small>
        </article>
      </div>
      <div className="charge-spin-partition-note">
        ORCA fragment charges/spin populations should be preferred when explicit fragments are parsed; otherwise these element and connectivity-component sums are geometry-derived audit groups for charge-transfer and spin-localization screening.
      </div>
      <div className="charge-spin-partition-list" aria-label="Grouped charge and spin rows">
        {rows.map((row) => (
          <div className={`charge-spin-partition-row ${row.status}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.groupKind === "element" ? "element group" : "connectivity component"}</span>
            <em>{formatNullableNumber(row.sum, 5)}</em>
            <small>{row.mappedCount}/{row.atomCount} mapped; {(row.share * 100).toFixed(1)}% |abs|</small>
            <i>{row.detail}</i>
          </div>
        ))}
      </div>
    </section>
  );
}

function ChargeSpinConsensusPanel({
  kind,
  comparisons
}: {
  kind: ChargeSpinKind;
  comparisons: ChargeSpinComparison[];
}) {
  return (
    <section className="charge-spin-consensus-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Cross-scheme consensus</p>
          <h3>{comparisons.length ? `${comparisons.length} comparable atom(s)` : "Single scheme or no shared atom rows"}</h3>
        </div>
        <span className="quiet-text">
          {kind === "charge"
            ? "Atoms with sign flips or large spreads need scheme-qualified discussion."
            : "Opposite local spin signs are meaningful only relative to the selected spin state and projection."}
        </span>
      </div>
      {comparisons.length ? (
        <div className="charge-spin-consensus-list">
          {comparisons.slice(0, 16).map((row) => (
            <div className={`charge-spin-consensus-row ${row.signClass}`} key={row.atomRow}>
              <strong>{row.label}</strong>
              <span>spread {formatNullableNumber(row.spread, 5)}</span>
              <em>mean {formatNullableNumber(row.mean, 5)}</em>
              <small>{row.values.map((value) => `${value.schemeLabel} ${formatNullableNumber(value.value, 3)}`).join(" / ")}</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">No two schemes share enough atom-indexed rows for a cross-scheme comparison.</div>
      )}
    </section>
  );
}

function ChargeSpinUncertaintyPanel({
  kind,
  rows,
  manifest
}: {
  kind: ChargeSpinKind;
  rows: ChargeSpinUncertaintyRow[];
  manifest: ChargeSpinUncertaintyManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const worstRow = rows
    .slice()
    .sort((left, right) => (right.rmsDelta ?? -1) - (left.rmsDelta ?? -1))[0] ?? null;
  return (
    <section className="charge-spin-uncertainty-panel wb-panel" aria-label="Charge and spin scheme uncertainty ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Scheme uncertainty ledger</p>
          <h3>{rows.length ? `${rows.length} pairwise ${kind} comparison(s)` : "No pairwise scheme uncertainty yet"}</h3>
        </div>
        <button type="button" disabled={!rows.length} onClick={() => downloadFile("orca-charge-spin-uncertainty-ledger.json", "application/json", manifestText)}>
          Export uncertainty ledger
        </button>
      </div>
      <span className="quiet-text">
        Pairwise correlations, rank stability, RMS disagreement, mean absolute delta, and sign flips make the scheme dependence visible before any atom-level charge or spin claim.
      </span>
      <div className="charge-spin-uncertainty-summary">
        <article className={worstRow?.status === "warn" ? "charge-spin-uncertainty-card warn" : "charge-spin-uncertainty-card"}>
          <span>Worst pair</span>
          <strong>{worstRow ? `${worstRow.leftScheme} vs ${worstRow.rightScheme}` : "N/A"}</strong>
          <small>{worstRow ? `RMS ${formatNullableNumber(worstRow.rmsDelta, 5)}; worst atom ${worstRow.maxDeltaAtom}` : "Need at least two schemes with shared atom rows."}</small>
        </article>
        <article className={manifest.summary.signFlipPairCount ? "charge-spin-uncertainty-card warn" : "charge-spin-uncertainty-card"}>
          <span>Sign-flip pairs</span>
          <strong>{manifest.summary.signFlipPairCount}</strong>
          <small>{kind === "charge" ? "charge sign changes across schemes" : "opposite projected spin signs across schemes"}</small>
        </article>
        <article className={manifest.summary.lowCorrelationPairCount ? "charge-spin-uncertainty-card warn" : "charge-spin-uncertainty-card"}>
          <span>Low correlation pairs</span>
          <strong>{manifest.summary.lowCorrelationPairCount}</strong>
          <small>Pearson or rank correlation below the Workbench review threshold.</small>
        </article>
      </div>
      {rows.length ? (
        <div className="charge-spin-uncertainty-list">
          {rows.map((row) => (
            <div className={`charge-spin-uncertainty-row ${row.status}`} key={row.key}>
              <strong>{row.leftScheme} vs {row.rightScheme}</strong>
              <span>{row.sharedAtoms} shared atom(s)</span>
              <em>r {formatNullableNumber(row.pearson, 3)} / rank {formatNullableNumber(row.spearman, 3)}</em>
              <small>RMS {formatNullableNumber(row.rmsDelta, 5)}; mean |delta| {formatNullableNumber(row.meanAbsDelta, 5)}; sign flips {row.signFlipCount}</small>
              <i>{row.detail}</i>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">Only one {kind} scheme, or no shared atom-indexed rows, is available for pairwise uncertainty analysis.</div>
      )}
    </section>
  );
}

function ChargeSpinLocalSpinPanel({ spinSchemes }: { spinSchemes: ChargeSpinScheme[] }) {
  const rows = spinSchemes
    .flatMap((scheme) => scheme.rows.map((row) => ({ ...row, scheme })))
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value))
    .slice(0, 14);
  return (
    <section className="charge-spin-local-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Local spin caution</p>
          <h3>{rows.length ? "Largest local spin populations" : "No local spin-population rows parsed"}</h3>
        </div>
        <span className="quiet-text">ORCA's local-spin analysis treats total spin as a whole-system property; atom/fragment values are projections, not independent spin states.</span>
      </div>
      {rows.length ? (
        <div className="charge-spin-local-list">
          {rows.map((row) => (
            <div className={row.value < 0 ? "charge-spin-local-row negative" : "charge-spin-local-row"} key={`${row.scheme.id}-${row.atomRow}`}>
              <strong>{row.label}</strong>
              <span>{row.scheme.label}</span>
              <em>{formatNullableNumber(row.value, 5)}</em>
              <small>{row.provenance}</small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state small">Spin-density surfaces may still be available in the Densities module, but atom-projected spin populations were not exposed for this job.</div>
      )}
    </section>
  );
}

function ChargeSpinRowsPanel({
  activeScheme,
  comparisons
}: {
  activeScheme: ChargeSpinScheme | null;
  comparisons: ChargeSpinComparison[];
}) {
  if (!activeScheme) return null;
  const rows = chargeSpinExportRows(activeScheme, comparisons);
  return <TablePreview table={{
    id: `charge-spin-${activeScheme.id}`, title: "Atomic charge and spin values",
    propertyKey: activeScheme.kind, path: activeScheme.provenance, rows,
    columns: ["scheme", "kind", "atom", "source_atom_index", "source_element", "source_atom_row", "value", "scheme_mean", "scheme_spread", "sign_class", "provenance"]
  }} maxRows={25} defaultColumns={["scheme", "kind", "atom", "value", "scheme_mean", "scheme_spread", "sign_class", "provenance"]} />;
}

export function countChargeSpinWorkbenchPanels(properties: PropertiesResponse | null, tables: TableDataset[]) {
  const schemes = buildChargeSpinSchemes(properties, tables, []);
  const chargeCount = schemes.filter((scheme) => scheme.kind === "charge").length;
  const spinCount = schemes.filter((scheme) => scheme.kind === "spin").length;
  const comparisons = buildChargeSpinComparisons(schemes.filter((scheme) => scheme.kind === "charge"));
  return chargeCount + spinCount + Number(comparisons.length > 0);
}

const populationSourceSnapshot = sourceSnapshotSelector(["final_snapshot", "mulliken", "loewdin", "hirshfeld", "mbis", "chelpg", "nbo"]);
const populationTableSequence = memoizeSnapshot((...tables: TableDataset[]) => markWorkbenchSnapshot(tables));
const sharedPopulationSchemes = memoizeSnapshot((properties: PropertiesResponse, tables: TableDataset[]) =>
  buildChargeSpinSchemesUncached(properties, tables));

export function buildChargeSpinSchemes(properties: PropertiesResponse | null, tables: TableDataset[], _atoms: GeometryAtom[] = []): ChargeSpinScheme[] {
  return isWorkbenchSnapshot(properties) && (!tables.length || isWorkbenchSnapshot(tables))
    ? sharedPopulationSchemes(populationSourceSnapshot(properties), populationTableSequence(...tables.filter(isPopulationTable)))
    : buildChargeSpinSchemesUncached(properties, tables);
}

function buildChargeSpinSchemesUncached(properties: PropertiesResponse | null, tables: TableDataset[]): ChargeSpinScheme[] {
  // Population identities belong to their source, independently of displayed coordinates.
  const schemes: ChargeSpinScheme[] = [];

  const addScheme = (
    label: string,
    kind: ChargeSpinKind,
    provenance: string,
    rows: ChargeSpinAtomValue[],
    sourcePriority: number
  ) => {
    if (!rows.length) {
      return;
    }
    const existingIndex = schemes.findIndex((scheme) => scheme.kind === kind && scheme.label === label);
    if (existingIndex >= 0 && schemes[existingIndex].sourcePriority <= sourcePriority) {
      return;
    }
    const values = rows.map((row) => row.value);
    const normalizedRows = rows
      .slice()
      .sort((left, right) => Math.abs(right.value) - Math.abs(left.value))
      .map((row) => ({
        ...row,
        schemeId: chargeSpinSchemeId(label, kind),
        schemeLabel: label,
        provenance
      }));
    const scheme: ChargeSpinScheme = {
      id: chargeSpinSchemeId(label, kind),
      label,
      kind,
      provenance,
      rows: normalizedRows,
      net: values.reduce((sum, value) => sum + value, 0),
      min: Math.min(...values),
      max: Math.max(...values),
      maxAbs: Math.max(...values.map((value) => Math.abs(value)), 1e-8),
      sourcePriority
    };
    if (existingIndex >= 0) {
      schemes.splice(existingIndex, 1, scheme);
    } else {
      schemes.push(scheme);
    }
  };

  const finalSnapshot = getRecord(properties?.properties.final_snapshot);
  const finalCharges = getRecord(finalSnapshot.charges);
  for (const [schemeKey, section] of Object.entries(finalCharges)) {
    const rows = chargeSpinRowsFromAtomicRows(
      getArray(getRecord(section).atoms ?? getRecord(section).atomic_charges ?? section),
      "charge",
      ["charge", "atomic_charge", "net_charge", "q", "qa"],
      chargeSpinSchemeDisplayLabel(schemeKey),
      "final snapshot charge selection"
    );
    addScheme(chargeSpinSchemeDisplayLabel(schemeKey), "charge", "final snapshot charge selection", rows, 0);
  }

  const topLevelSchemes: Array<{ key: string; label: string; priority: number }> = [
    { key: "mulliken", label: "Mulliken", priority: 1 },
    { key: "loewdin", label: "Loewdin", priority: 1 },
    { key: "hirshfeld", label: "Hirshfeld", priority: 1 },
    { key: "mbis", label: "MBIS", priority: 1 },
    { key: "chelpg", label: "CHELPG", priority: 1 }
  ];
  for (const scheme of topLevelSchemes) {
    const section = getRecord(properties?.properties[scheme.key]);
    const atomicRows = getArray(section.atomic_charges ?? section.atoms ?? section.rows);
    const chargeRows = chargeSpinRowsFromAtomicRows(
      atomicRows,
      "charge",
      ["charge", "atomic_charge", "net_charge", "q", "qa"],
      scheme.label,
      `${scheme.label} population analysis`
    );
    addScheme(scheme.label, "charge", `${scheme.label} population analysis`, chargeRows, scheme.priority);
    const spinRows = chargeSpinRowsFromAtomicRows(
      atomicRows,
      "spin",
      ["spin_population", "spin_density", "spin", "spin_pop"],
      scheme.label,
      `${scheme.label} spin population analysis`
    );
    addScheme(scheme.label, "spin", `${scheme.label} spin population analysis`, spinRows, scheme.priority);
  }

  const nbo = getNboObject(properties);
  const npaRows = nbo ? getNboNpaRows(nbo) : [];
  addScheme(
    "NPA",
    "charge",
    "NBO natural population analysis",
    chargeSpinRowsFromAtomicRows(
      npaRows,
      "charge",
      ["natural_charge", "charge", "q"],
      "NPA",
      "NBO natural population analysis"
    ),
    0.5
  );

  for (const table of tables.filter(isPopulationTable)) {
    const columns = getPopulationColumns(table);
    if (!columns) {
      continue;
    }
    const kind = populationKindLabel(table, columns.value);
    if (kind !== "Atomic charge" && kind !== "Spin population") {
      continue;
    }
    const schemeKind: ChargeSpinKind = kind === "Atomic charge" ? "charge" : "spin";
    const label = chargeSpinTableSchemeLabel(table, columns.value, schemeKind);
    if (!label) {
      continue;
    }
    const provenance = `${compactTableTitle(table.title)} table`;
    const rows = chargeSpinRowsFromPopulationTable(table, schemeKind, label, provenance);
    addScheme(label, schemeKind, provenance, rows, 3);
  }

  return schemes.sort((left, right) => {
    const kindOrder = Number(left.kind === "spin") - Number(right.kind === "spin");
    return kindOrder || chargeSpinSchemeSortRank(left) - chargeSpinSchemeSortRank(right) || left.sourcePriority - right.sourcePriority || left.label.localeCompare(right.label);
  });
}

function chargeSpinSourceSymbol(row: Record<string, unknown>, sourceLabel = "") {
  for (const value of [row.symbol, row.element, row.atom, row.label, sourceLabel]) {
    if (typeof value !== "string") continue;
    const match = /^\s*(?:\d+\s*)?([A-Za-z]{1,2})(?:\s*\d+)?\s*$/.exec(value);
    if (match) return normalizeElementSymbol(match[1]);
  }
  return "Atom";
}

function chargeSpinSourceLabel(row: Record<string, unknown>, fallback: string, explicitLabel?: unknown) {
  for (const value of [row.label, row.atom, explicitLabel]) {
    if (typeof value === "string" && value.trim() && !/^[A-Za-z]{1,2}$/.test(value.trim())) return value;
  }
  return fallback;
}

function chargeSpinRowsFromAtomicRows(
  rawRows: unknown[],
  kind: ChargeSpinKind,
  valueKeys: string[],
  schemeLabel: string,
  provenance: string
): ChargeSpinAtomValue[] {
  const rows = rawRows.filter(isPlainObject);
  if (!rows.length) {
    return [];
  }
  const explicitIndices = rows
    .map((row) => firstNumber(row.index, row.atom_index, row.atom_id, row.atom_number, row.center, row.n))
    .filter((index): index is number => index !== null);
  const indexBase = inferParserBondIndexBase(explicitIndices, rows.length);
  return rows
    .map((row, rowIndex) => {
      const value = firstNumber(...valueKeys.map((key) => row[key]));
      if (value === null) {
        return null;
      }
      const rawIndex = firstNumber(row.index, row.atom_index, row.atom_id, row.atom_number, row.center, row.n);
      const atomRow = chargeSpinFallbackAtomRow(rawIndex, rowIndex, indexBase);
      const symbol = chargeSpinSourceSymbol(row);
      const label = chargeSpinSourceLabel(row, `${symbol}${atomRow}`);
      return {
        key: `${schemeLabel}-${kind}-${atomRow}-${rowIndex}`,
        kind,
        schemeId: chargeSpinSchemeId(schemeLabel, kind),
        schemeLabel,
        atomRow,
        atomIndex: rawIndex,
        symbol,
        label,
        value,
        provenance,
        sourceRow: row
      };
    })
    .filter((row): row is ChargeSpinAtomValue => row !== null);
}

function chargeSpinRowsFromPopulationTable(
  table: TableDataset,
  kind: ChargeSpinKind,
  schemeLabel: string,
  provenance: string
): ChargeSpinAtomValue[] {
  const { points, columns } = buildPopulationPoints(table);
  const explicitIndices = points
    .map((point) => point.atomIndex)
    .filter((index): index is number => index !== null);
  const indexBase = inferParserBondIndexBase(explicitIndices, table.rows.length);
  return points.map((point, index) => {
    const atomRow = chargeSpinFallbackAtomRow(point.atomIndex, point.row - 1, indexBase);
    const symbol = chargeSpinSourceSymbol(point.sourceRow, point.label);
    return {
      key: `${table.id}-${kind}-${atomRow}-${index}`,
      kind,
      schemeId: chargeSpinSchemeId(schemeLabel, kind),
      schemeLabel,
      atomRow,
      atomIndex: point.atomIndex,
      symbol,
      label: chargeSpinSourceLabel(point.sourceRow, `${symbol}${atomRow}`, columns?.label ? point.sourceRow[columns.label] : undefined),
      value: point.value,
      provenance,
      sourceRow: point.sourceRow
    };
  });
}

function buildChargeSpinComparisons(schemes: ChargeSpinScheme[]): ChargeSpinComparison[] {
  const rowsByAtom = new Map<number, ChargeSpinAtomValue[]>();
  for (const scheme of schemes) {
    const seen = new Set<number>();
    for (const row of scheme.rows) {
      if (seen.has(row.atomRow)) {
        continue;
      }
      seen.add(row.atomRow);
      const rows = rowsByAtom.get(row.atomRow) ?? [];
      rows.push(row);
      rowsByAtom.set(row.atomRow, rows);
    }
  }
  return Array.from(rowsByAtom.entries())
    .map(([atomRow, values]) => {
      if (values.length < 2) {
        return null;
      }
      const numeric = values.map((row) => row.value);
      const spread = Math.max(...numeric) - Math.min(...numeric);
      const signs = new Set(numeric.map(populationValueSign).filter((sign) => sign !== 0));
      const hasNearZero = numeric.some((value) => Math.abs(value) < 1e-5);
      return {
        atomRow,
        label: values[0].label,
        values,
        mean: numeric.reduce((sum, value) => sum + value, 0) / numeric.length,
        spread,
        signClass: signs.size > 1 ? "sign-flip" as const : hasNearZero || signs.size === 0 ? "near-zero" as const : "consistent" as const
      };
    })
    .filter((row): row is ChargeSpinComparison => row !== null)
    .sort((left, right) => {
      const signPriority = Number(right.signClass === "sign-flip") - Number(left.signClass === "sign-flip");
      return signPriority || right.spread - left.spread;
    });
}

function buildChargeSpinUncertaintyRows(schemes: ChargeSpinScheme[]): ChargeSpinUncertaintyRow[] {
  const rows: ChargeSpinUncertaintyRow[] = [];
  for (let leftIndex = 0; leftIndex < schemes.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < schemes.length; rightIndex += 1) {
      const left = schemes[leftIndex];
      const right = schemes[rightIndex];
      const leftByAtom = new Map(left.rows.map((row) => [row.atomRow, row]));
      const pairs = right.rows
        .map((rightRow) => {
          const leftRow = leftByAtom.get(rightRow.atomRow);
          return leftRow ? { atomRow: rightRow.atomRow, label: rightRow.label, left: leftRow.value, right: rightRow.value } : null;
        })
        .filter((pair): pair is { atomRow: number; label: string; left: number; right: number } => pair !== null)
        .sort((a, b) => a.atomRow - b.atomRow);
      if (pairs.length < 2) {
        continue;
      }
      const leftValues = pairs.map((pair) => pair.left);
      const rightValues = pairs.map((pair) => pair.right);
      const deltas = pairs.map((pair) => pair.left - pair.right);
      const meanAbsDelta = deltas.reduce((sum, delta) => sum + Math.abs(delta), 0) / deltas.length;
      const rmsDelta = Math.sqrt(deltas.reduce((sum, delta) => sum + delta * delta, 0) / deltas.length);
      const signFlipCount = pairs.filter((pair) => {
        const leftSign = populationValueSign(pair.left);
        const rightSign = populationValueSign(pair.right);
        return leftSign !== 0 && rightSign !== 0 && leftSign !== rightSign;
      }).length;
      const worst = pairs
        .slice()
        .sort((a, b) => Math.abs(b.left - b.right) - Math.abs(a.left - a.right))[0] ?? null;
      const maxAbsDelta = worst ? Math.abs(worst.left - worst.right) : null;
      const pearson = pearsonCorrelation(leftValues, rightValues);
      const spearman = pearsonCorrelation(rankValues(leftValues), rankValues(rightValues));
      const threshold = left.kind === "charge" ? 0.25 : 0.15;
      const lowCorrelation = (pearson !== null && pearson < 0.75) || (spearman !== null && spearman < 0.75);
      const status: ProvenanceAuditStatus = signFlipCount || lowCorrelation || (maxAbsDelta !== null && maxAbsDelta > threshold)
        ? "warn"
        : "ok";
      rows.push({
        key: `${left.id}:${right.id}`,
        leftScheme: left.label,
        rightScheme: right.label,
        sharedAtoms: pairs.length,
        pearson,
        spearman,
        meanAbsDelta,
        rmsDelta,
        maxAbsDelta,
        maxDeltaAtom: worst ? `${worst.label} |delta| ${formatNullableNumber(maxAbsDelta, 5)}` : "N/A",
        signFlipCount,
        detail: worst
          ? `largest disagreement at ${worst.label}: ${left.label} ${formatNullableNumber(worst.left, 5)} vs ${right.label} ${formatNullableNumber(worst.right, 5)}`
          : "no shared atom rows after mapping",
        status
      });
    }
  }
  return rows.sort((left, right) =>
    Number(right.status === "warn") - Number(left.status === "warn") ||
    (right.rmsDelta ?? 0) - (left.rmsDelta ?? 0)
  );
}

function buildChargeSpinUncertaintyManifest(
  kind: ChargeSpinKind,
  activeScheme: ChargeSpinScheme | null,
  schemes: ChargeSpinScheme[],
  rows: ChargeSpinUncertaintyRow[]
): ChargeSpinUncertaintyManifest {
  const worst = rows
    .slice()
    .sort((left, right) => (right.rmsDelta ?? -1) - (left.rmsDelta ?? -1))[0] ?? null;
  return {
    schema: "orca-workbench-charge-spin-uncertainty-ledger/v1",
    kind,
    activeScheme: activeScheme?.label ?? null,
    schemeCount: schemes.length,
    comparablePairCount: rows.length,
    rows,
    summary: {
      worstPair: worst ? `${worst.leftScheme} vs ${worst.rightScheme}` : null,
      worstPairRmsDelta: worst?.rmsDelta ?? null,
      signFlipPairCount: rows.filter((row) => row.signFlipCount > 0).length,
      lowCorrelationPairCount: rows.filter((row) =>
        (row.pearson !== null && row.pearson < 0.75) || (row.spearman !== null && row.spearman < 0.75)
      ).length
    },
    caveats: [
      "Pairwise agreement quantifies scheme stability; it does not turn partial charges or spin populations into observables.",
      "Charge and spin comparisons require shared atom mapping, identical molecular state, and identical method/basis/density context.",
      "Pearson correlation checks value agreement, while rank correlation checks whether chemically important atoms remain similarly ordered.",
      "Large deltas or sign flips require scheme-qualified language and should not be hidden behind a single atom-colored map."
    ],
    researchAnchors: [
      "ORCA 6.1 manual: population quantities are useful interpretive descriptors but not observables.",
      "Mehta and Martin 2023: computed partial charges are sensitive to charge definition, basis set, and correlation or exchange-correlation treatment.",
      "Verstraelen et al. MBIS: density/stockholder charge models answer electrostatic-modeling questions distinct from AO populations and ESP fits."
    ],
    exports: [
      "orca-charge-spin-uncertainty-ledger.json",
      "orca-charge-spin-report-protocol.json",
      "orca-charge-spin-scheme-decision-matrix.json",
      "orca-charge-spin-group-partition.csv"
    ]
  };
}

function selectChargeSpinLabelRows(projected: MoleculeProjectedAtom[], valuesByAtom: Map<number, ChargeSpinAtomValue>) {
  const mapped = projected
    .map((point) => ({ point, row: valuesByAtom.get(point.atom.row) ?? null }))
    .filter((item): item is { point: MoleculeProjectedAtom; row: ChargeSpinAtomValue } => item.row !== null)
    .sort((left, right) => Math.abs(right.row.value) - Math.abs(left.row.value));
  const labelLimit = projected.length <= 34 ? mapped.length : projected.length <= 70 ? 16 : 24;
  const selected = mapped.slice(0, labelLimit);
  if (mapped.length && selected.length < Math.min(6, mapped.length)) {
    selected.push(...mapped.slice(selected.length, Math.min(6, mapped.length)));
  }
  return new Set(selected.map((item) => item.point.atom.row));
}

export function chargeSpinExportRows(activeScheme: ChargeSpinScheme, comparisons: ChargeSpinComparison[]) {
  const comparisonByAtom = new Map(comparisons.map((row) => [row.atomRow, row]));
  return activeScheme.rows.map((row) => {
    const comparison = comparisonByAtom.get(row.atomRow);
    return {
      scheme: activeScheme.label,
      kind: activeScheme.kind,
      atom: row.label,
      source_atom_index: row.atomIndex,
      source_element: row.symbol,
      source_atom_row: row.atomRow,
      value: row.value,
      scheme_mean: comparison?.mean ?? "",
      scheme_spread: comparison?.spread ?? "",
      sign_class: comparison?.signClass ?? "",
      provenance: row.provenance
    };
  });
}

export function buildChargeSpinPartitionRows(activeScheme: ChargeSpinScheme, atoms: GeometryAtom[], bonds: GeometryBond[]): ChargeSpinPartitionRow[] {
  if (buildChargeSpinGeometryMapping(activeScheme, atoms).status !== "compatible") return [];
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const totalAbs = Math.max(activeScheme.rows.reduce((sum, row) => sum + Math.abs(row.value), 0), 1e-8);
  const elementGroups = new Map<string, { label: string; atomRows: Set<number>; values: ChargeSpinAtomValue[] }>();
  for (const row of activeScheme.rows) {
    const atom = atomByRow.get(row.atomRow);
    const symbol = normalizeElementSymbol(atom?.symbol ?? row.symbol) || row.symbol || "Atom";
    const key = `element-${symbol}`;
    const group = elementGroups.get(key) ?? { label: symbol, atomRows: new Set<number>(), values: [] };
    group.atomRows.add(row.atomRow);
    group.values.push(row);
    elementGroups.set(key, group);
  }
  const elementRows = Array.from(elementGroups.entries()).map(([key, group]) => {
    const atomCount = atoms.length
      ? atoms.filter((atom) => normalizeElementSymbol(atom.symbol) === group.label).length || group.atomRows.size
      : group.atomRows.size;
    return chargeSpinPartitionRowFromValues({
      key,
      label: group.label,
      groupKind: "element",
      values: group.values,
      atomCount,
      totalAbs,
      detailPrefix: "element-summed active scheme rows; useful for chemically grouped charge/spin screening"
    });
  });

  const componentRows: ChargeSpinPartitionRow[] = [];
  if (atoms.length) {
    const covalentBonds = buildCovalentComponentBonds(atoms, bonds);
    const components = molecularComponents(atoms, covalentBonds);
    const componentAtoms = new Map<number, GeometryAtom[]>();
    for (const atom of atoms) {
      const component = components.get(atom.row) ?? atom.row;
      const rows = componentAtoms.get(component) ?? [];
      rows.push(atom);
      componentAtoms.set(component, rows);
    }
    const orderedComponents = Array.from(componentAtoms.entries())
      .sort((left, right) => left[1][0].row - right[1][0].row)
      .map(([component, componentAtomRows], index) => ({ component, atoms: componentAtomRows, label: `Component ${index + 1}` }));
    for (const component of orderedComponents) {
      const componentAtomRows = new Set(component.atoms.map((atom) => atom.row));
      const values = activeScheme.rows.filter((row) => componentAtomRows.has(row.atomRow));
      if (!values.length) {
        continue;
      }
      componentRows.push(chargeSpinPartitionRowFromValues({
        key: `component-${component.component}`,
        label: component.label,
        groupKind: "component",
        values,
        atomCount: component.atoms.length,
        totalAbs,
        detailPrefix: `${summarizeComposition(component.atoms) || "geometry component"}; connectivity-derived proxy, not an explicit ORCA fragment unless fragment rows are parsed`
      }));
    }
  }

  return [
    ...elementRows.sort((left, right) => right.absSum - left.absSum || left.label.localeCompare(right.label)),
    ...componentRows.sort((left, right) => left.label.localeCompare(right.label, undefined, { numeric: true }))
  ];
}

function chargeSpinPartitionRowFromValues({
  key,
  label,
  groupKind,
  values,
  atomCount,
  totalAbs,
  detailPrefix
}: {
  key: string;
  label: string;
  groupKind: ChargeSpinPartitionRow["groupKind"];
  values: ChargeSpinAtomValue[];
  atomCount: number;
  totalAbs: number;
  detailPrefix: string;
}): ChargeSpinPartitionRow {
  const sum = values.reduce((current, row) => current + row.value, 0);
  const absSum = values.reduce((current, row) => current + Math.abs(row.value), 0);
  const positiveCount = values.filter((row) => row.value > 1e-8).length;
  const negativeCount = values.filter((row) => row.value < -1e-8).length;
  const strongest = values.slice().sort((left, right) => Math.abs(right.value) - Math.abs(left.value))[0] ?? null;
  const mappedCount = new Set(values.map((row) => row.atomRow)).size;
  return {
    key,
    label,
    groupKind,
    atomCount,
    mappedCount,
    sum,
    absSum,
    share: absSum / totalAbs,
    positiveCount,
    negativeCount,
    detail: `${detailPrefix}; ${positiveCount} positive and ${negativeCount} negative row(s)${strongest ? `; largest ${strongest.label} ${formatNullableNumber(strongest.value, 4)}` : ""}`,
    status: atomCount && mappedCount < atomCount ? "warn" : "ok"
  };
}

function chargeSpinPartitionExportRows(activeScheme: ChargeSpinScheme, rows: ChargeSpinPartitionRow[], geometryTable: TableDataset | null) {
  return rows.map((row) => ({
    scheme: activeScheme.label,
    kind: activeScheme.kind,
    group_kind: row.groupKind,
    group: row.label,
    atom_count: row.atomCount,
    mapped_count: row.mappedCount,
    sum: row.sum,
    absolute_sum: row.absSum,
    absolute_share: row.share,
    positive_rows: row.positiveCount,
    negative_rows: row.negativeCount,
    detail: row.detail,
    geometry_table_id: geometryTable?.id ?? null,
    geometry_path: geometryTable?.path ?? null,
    property_geometry_association: "unverified"
  }));
}

function chargeSpinFallbackAtomRow(rawIndex: number | null, rowIndex: number, indexBase: "zero" | "one") {
  if (rawIndex === null) {
    return rowIndex + 1;
  }
  return Math.round(rawIndex + (indexBase === "zero" ? 1 : 0));
}

function chargeSpinSchemeId(label: string, kind: ChargeSpinKind) {
  return `${kind}-${safeFileName(label).toLowerCase()}`;
}

function chargeSpinSchemeDisplayLabel(key: string) {
  const normalized = key.toLowerCase();
  if (normalized === "loewdin" || normalized === "lowdin") {
    return "Loewdin";
  }
  if (normalized === "mulliken") {
    return "Mulliken";
  }
  if (normalized === "hirshfeld") {
    return "Hirshfeld";
  }
  if (normalized === "mbis") {
    return "MBIS";
  }
  if (normalized === "chelpg") {
    return "CHELPG";
  }
  if (normalized === "npa" || normalized === "natural") {
    return "NPA";
  }
  return key.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function chargeSpinTableSchemeLabel(table: TableDataset, valueColumn: string, kind: ChargeSpinKind) {
  const label = populationSchemeLabel(table);
  void valueColumn;
  if (label === "NBO/NPA") {
    return "NPA";
  }
  if (kind === "charge" && label === "Mayer") {
    return null;
  }
  return label;
}

function chargeSpinSchemeSortRank(scheme: ChargeSpinScheme) {
  const label = scheme.label.toLowerCase();
  if (scheme.kind === "spin") {
    if (label.includes("mulliken")) return 0;
    if (label.includes("loewdin")) return 1;
    if (label.includes("hirshfeld")) return 2;
    return 8;
  }
  if (label === "npa" || label.includes("natural")) return 0;
  if (label.includes("hirshfeld")) return 1;
  if (label.includes("mbis")) return 2;
  if (label.includes("chelpg") || label.includes("resp")) return 3;
  if (label.includes("loewdin")) return 4;
  if (label.includes("mulliken")) return 5;
  return 9;
}

export function chargeSpinColor(value: number, maxAbs: number, paletteKey: MoleculePropertyPaletteKey = "cyan-rose") {
  const palette = MOLECULE_PROPERTY_PALETTES[paletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  const normalized = clamp(value / Math.max(maxAbs, 1e-8), -1, 1);
  if (Math.abs(normalized) < 0.025) {
    return palette.zero;
  }
  if (normalized < 0) {
    return interpolateRgb(palette.zero, palette.negative, Math.abs(normalized));
  }
  return interpolateRgb(palette.zero, palette.positive, normalized);
}

function moleculePropertyPaletteCssGradient(paletteKey: MoleculePropertyPaletteKey) {
  const palette = MOLECULE_PROPERTY_PALETTES[paletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  return `linear-gradient(90deg, ${palette.negative} 0%, ${palette.zero} 50%, ${palette.positive} 100%)`;
}

export function moleculePropertyPaletteExport(paletteKey: string) {
  const palette = MOLECULE_PROPERTY_PALETTES[paletteKey as MoleculePropertyPaletteKey] ?? MOLECULE_PROPERTY_PALETTES["cyan-rose"];
  return {
    key: palette.key,
    label: palette.label,
    short_label: palette.shortLabel,
    negative: palette.negative,
    zero: palette.zero,
    positive: palette.positive,
    gradient_stops: [
      { offset: "0%", color: palette.negative },
      { offset: "50%", color: palette.zero },
      { offset: "100%", color: palette.positive }
    ],
    provenance: palette.provenance
  };
}

function buildChargeSpinDecisionRows({
  activeScheme,
  activeSchemes,
  allSchemes,
  comparisons,
  spinSchemes,
  properties
}: {
  activeScheme: ChargeSpinScheme | null;
  activeSchemes: ChargeSpinScheme[];
  allSchemes: ChargeSpinScheme[];
  comparisons: ChargeSpinComparison[];
  spinSchemes: ChargeSpinScheme[];
  properties: PropertiesResponse | null;
}): ChargeSpinDecisionRow[] {
  const chargeSchemes = allSchemes.filter((scheme) => scheme.kind === "charge");
  const activeLabel = activeScheme?.label.toLowerCase() ?? "";
  const activeKind = activeScheme?.kind ?? "charge";
  const findCharge = (pattern: RegExp) => chargeSchemes.find((scheme) => pattern.test(scheme.label.toLowerCase())) ?? null;
  const findSpin = (pattern: RegExp) => spinSchemes.find((scheme) => pattern.test(scheme.label.toLowerCase())) ?? null;
  const npa = findCharge(/npa|natural/);
  const esp = findCharge(/chelpg|resp|esp/);
  const density = findCharge(/hirshfeld|mbis|cm5|stockholder|bader|aim|becke/);
  const ao = findCharge(/mulliken|loewdin|lowdin/);
  const spin = findSpin(/spin|mulliken|loewdin|hirshfeld|mbis|npa|natural/);
  const scf = getScfObject(properties);
  const s2 = firstNumber(scf?.s_squared, scf?.S2);
  const spinContamination = firstNumber(scf?.spin_contamination);
  const densityPayload = getRecord(properties?.properties.density_analysis);
  const sidecars = getArray(densityPayload.sidecar_files).filter(isPlainObject);
  const hasContainer = densityHasSidecarRole(sidecars, "density_container") || getRecord(densityPayload.summary).has_density_container === true;
  const hasSpinCube = densityHasAnySidecarRole(sidecars, ["spin_density_cube", "spin_density_plot"]);
  const hasEspCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const disagreement = comparisons.length
    ? `${signFlips} sign flip(s); largest spread ${formatNullableNumber(comparisons[0].spread, 4)} on ${comparisons[0].label}`
    : activeSchemes.length > 1 ? "schemes parsed but no shared atom rows" : "single active-kind scheme";
  const activeEvidence = activeScheme
    ? `${activeScheme.label} selected; ${activeScheme.rows.length} atom row(s), net ${formatNullableNumber(activeScheme.net, 4)}`
    : "no active scheme";

  const rowStatus = (preferred: ChargeSpinScheme | null, pattern: RegExp, fallbackWarn = false): ProvenanceAuditStatus => {
    if (!preferred) {
      return fallbackWarn ? "warn" : "missing";
    }
    if (activeScheme && activeKind === preferred.kind && pattern.test(activeLabel)) {
      return "ok";
    }
    return "warn";
  };

  return [
    {
      key: "chemical-charge-route",
      claimRoute: "Chemical charge / charge transfer",
      preferredEvidence: npa ? `${npa.label} natural population route` : density ? `${density.label} density/stockholder fallback` : "NPA or density-partition charge missing",
      activeEvidence: `${activeEvidence}; ${disagreement}`,
      useWhen: "Use for chemically localized charge language, donor/acceptor trends, and charge-transfer descriptors after balance and cross-scheme spread are visible.",
      failureMode: "Do not turn partial charges into formal oxidation states; AO-only charges or sign flips make atom ranking a weak claim.",
      status: npa ? rowStatus(npa, /npa|natural/) : density ? rowStatus(density, /hirshfeld|mbis|cm5|stockholder|bader|aim|becke/) : "missing"
    },
    {
      key: "esp-fit-route",
      claimRoute: "Electrostatic-potential fit",
      preferredEvidence: esp ? `${esp.label} ESP-fit route` : "CHELPG/RESP not parsed",
      activeEvidence: esp ? `${esp.rows.length} ESP-fit atom row(s); ${hasEspCube ? "ESP cube present" : "ESP surface not confirmed"}` : "no parser-backed electrostatic fit charge",
      useWhen: "Use for electrostatic-potential, dipole-facing, or force-field-like charge questions; quote grid spacing, radii, total-charge constraint, and dipole constraint when available.",
      failureMode: "CHELPG/RESP charges can depend on grid, radii, orientation, symmetry, and buried atoms; they are not an orbital-population explanation.",
      status: rowStatus(esp, /chelpg|resp|esp/)
    },
    {
      key: "density-stockholder-route",
      claimRoute: "Density / stockholder partition",
      preferredEvidence: density ? `${density.label} density partition route` : "Hirshfeld/MBIS/CM5-like rows missing",
      activeEvidence: density ? `${density.rows.length} row(s); ${hasContainer ? "density container available" : "density grid handoff not confirmed"}` : "no stockholder or MBIS-like parser rows",
      useWhen: "Use for real-space density trends and related-structure comparisons when the same method, basis, density, and partition settings are kept fixed.",
      failureMode: "Hirshfeld-like charges can compress magnitudes; MBIS/stockholder values answer a different question than ESP fits or NPA.",
      status: rowStatus(density, /hirshfeld|mbis|cm5|stockholder|bader|aim|becke/)
    },
    {
      key: "ao-population-route",
      claimRoute: "AO population screen",
      preferredEvidence: ao ? `${ao.label} AO population route` : "Mulliken/Loewdin rows missing",
      activeEvidence: ao ? `${ao.rows.length} row(s); ${npa || density || esp ? "stronger charge route also available" : "no stronger charge route parsed"}` : "no AO population rows",
      useWhen: "Use as a screening descriptor or reduced orbital-population cue, especially for controlled same-basis series and MO-character inspection.",
      failureMode: "Mulliken and Loewdin are basis/overlap dependent; do not use them alone for strong charge-transfer or oxidation-state language.",
      status: ao ? "warn" : "missing"
    },
    {
      key: "local-spin-route",
      claimRoute: "Local spin localization",
      preferredEvidence: spin ? `${spin.label} spin projection plus total-spin diagnostics` : "atom-projected spin rows missing",
      activeEvidence: `${spin ? `${spin.rows.length} spin row(s)` : "no local-spin rows"}; <S^2> ${formatNullableNumber(s2, 4)}, contamination ${formatNullableNumber(spinContamination, 4)}; ${hasSpinCube ? "spin-density surface ready" : "spin-density surface not confirmed"}`,
      useWhen: "Use for open-shell, broken-symmetry, radical, and transition-metal spin localization only with multiplicity, <S^2>, and spin-density surface context.",
      failureMode: "Atom spin populations are projections of a whole-system spin state, not independent local spin quantum numbers.",
      status: spin ? (activeKind === "spin" ? "ok" : "warn") : "missing"
    },
    {
      key: "surface-figure-route",
      claimRoute: "Surface / figure handoff",
      preferredEvidence: hasEspCube && hasSpinCube ? "ESP and spin-density surfaces ready" : hasContainer ? "density container can seed cube generation" : "cube/grid sidecar missing",
      activeEvidence: `atom-colored map from ${activeScheme?.label ?? "no scheme"}; ESP cube ${hasEspCube ? "present" : "missing"}, spin-density cube ${hasSpinCube ? "present" : "missing"}`,
      useWhen: "Use atom-colored maps as population overlays; use electron-density, ESP, and spin-density cubes for surface claims with grid/isovalue provenance.",
      failureMode: "An atom-colored charge/spin map is not an ESP, electron-density, or spin-density surface.",
      status: hasEspCube || hasSpinCube ? "ok" : hasContainer ? "warn" : "missing"
    }
  ];
}

function chargeSpinSchemeInsight(scheme: ChargeSpinScheme): ChargeSpinSchemeInsight {
  const label = scheme.label.toLowerCase();
  if (scheme.kind === "spin") {
    return {
      family: "a local spin-density projection",
      confidence: label.includes("npa") || label.includes("natural") ? "compare with NBO/NPA spin" : "projection-dependent",
      bestUse: "Use for relative localization of unpaired density, then compare against total multiplicity and spin-density surfaces.",
      caution: "Do not translate an atom-projected spin population into an independent local spin state without the spin Hamiltonian/context.",
      status: "warn"
    };
  }
  if (/npa|natural/.test(label)) {
    return {
      family: "a natural population analysis charge",
      confidence: "preferred chemical-charge descriptor",
      bestUse: "Use first for chemically localized charge discussion when NBO/NPA is parsed.",
      caution: "NPA is still model-derived; quote method, basis/density context, and NBO block provenance.",
      status: "ok"
    };
  }
  if (/chelpg|resp|esp/.test(label)) {
    return {
      family: "an electrostatic-potential fit",
      confidence: "task-specific for electrostatics",
      bestUse: "Use for electrostatic-potential, dipole, or force-field-like charge questions rather than orbital population claims.",
      caution: "ESP-fit charges depend on grid, radii, restraints, orientation, and total-charge constraints.",
      status: "ok"
    };
  }
  if (/hirshfeld|mbis|cm5|bader|aim|stockholder|becke/.test(label)) {
    return {
      family: "a density/volume partition charge",
      confidence: "density-partition descriptor",
      bestUse: "Use for real-space or stockholder-style trends, especially when comparing related structures with the same settings.",
      caution: "Density partitions answer a different question than ESP fits or natural-orbital populations.",
      status: "ok"
    };
  }
  if (/loewdin|lowdin/.test(label)) {
    return {
      family: "an orthogonalized AO population charge",
      confidence: "screening/trend descriptor",
      bestUse: "Use for same-method trends and cross-scheme comparison, not as a standalone chemical assignment.",
      caution: "Loewdin reduces but does not remove AO population/basis dependence.",
      status: "warn"
    };
  }
  if (/mulliken/.test(label)) {
    return {
      family: "an AO-overlap population charge",
      confidence: "fragile screening descriptor",
      bestUse: "Use as a quick qualitative flag only when better schemes are absent or when comparing a controlled series.",
      caution: "Mulliken charges can be strongly basis-set dependent and should not be treated as oxidation states.",
      status: "warn"
    };
  }
  return {
    family: "a scheme-dependent atomic descriptor",
    confidence: "requires provenance",
    bestUse: "Use only with the parser row provenance and a second scheme or physical observable when possible.",
    caution: "Atomic charge and spin partitions are analysis models, not observables.",
    status: "warn"
  };
}

function chargeSpinRecommendedRoute(activeScheme: ChargeSpinScheme, schemes: ChargeSpinScheme[]) {
  const candidates = schemes.filter((scheme) => scheme.kind === activeScheme.kind);
  const npa = candidates.find((scheme) => /npa|natural/.test(scheme.label.toLowerCase()));
  const esp = candidates.find((scheme) => /chelpg|resp|esp/.test(scheme.label.toLowerCase()));
  const densityPartition = candidates.find((scheme) => /hirshfeld|mbis|cm5|bader|aim|stockholder/.test(scheme.label.toLowerCase()));
  const activeLabel = activeScheme.label.toLowerCase();
  if (activeScheme.kind === "spin") {
    return {
      value: candidates.length > 1 ? "compare spin projections" : "single spin projection",
      detail: candidates.length > 1
        ? "Local spin should be read from agreement among projected schemes, total spin state, and spin-density surfaces."
        : "Treat local spin rows as localization cues; total spin remains a whole-system property.",
      status: candidates.length > 1 ? "ok" as const : "warn" as const
    };
  }
  if (/chelpg|resp|esp/.test(activeLabel)) {
    return {
      value: "ESP/electrostatics route",
      detail: "This active scheme is the right family for electrostatic-potential or dipole-facing questions; use NPA/density partitions for bonding language.",
      status: "ok" as const
    };
  }
  if (npa) {
    return {
      value: activeScheme.id === npa.id ? "NPA chemical-charge route" : `prefer ${npa.label} for chemical charge`,
      detail: activeScheme.id === npa.id
        ? "NBO/NPA is available and selected; keep NBO provenance and compare extrema with other schemes."
        : `${activeScheme.label} can still diagnose disagreement, but ${npa.label} should lead chemical charge claims.`,
      status: activeScheme.id === npa.id ? "ok" as const : "warn" as const
    };
  }
  if (densityPartition) {
    return {
      value: activeScheme.id === densityPartition.id ? "density-partition route" : `compare with ${densityPartition.label}`,
      detail: "No NPA charge was selected; density/stockholder-style schemes are stronger than raw AO partitions for many charge trends.",
      status: activeScheme.id === densityPartition.id ? "ok" as const : "warn" as const
    };
  }
  if (esp) {
    return {
      value: "ESP scheme available",
      detail: `${esp.label} is available for electrostatic questions; avoid using it as an orbital-population statement.`,
      status: "ok" as const
    };
  }
  return {
    value: candidates.length > 1 ? "use disagreement first" : "single scheme only",
    detail: candidates.length > 1
      ? "Let spread and sign flips qualify any atom-level statement before reporting charges."
      : "A single AO population scheme is a weak basis for chemical conclusions; report it as a model-dependent descriptor.",
    status: "warn" as const
  };
}

function chargeSpinBalanceCheck(activeScheme: ChargeSpinScheme, properties: PropertiesResponse | null) {
  if (activeScheme.kind === "charge") {
    const expectedCharge = inferMolecularCharge(properties);
    if (expectedCharge === null) {
      return {
        value: `net ${formatNullableNumber(activeScheme.net, 5)}`,
        detail: "Molecular charge was not found in the parsed metadata, so only the signed sum can be audited here.",
        status: "warn" as const
      };
    }
    const drift = Math.abs(activeScheme.net - expectedCharge);
    return {
      value: `q ${formatNullableNumber(activeScheme.net, 4)} vs ${formatNullableNumber(expectedCharge, 4)}`,
      detail: `absolute drift ${formatNullableNumber(drift, 5)}; constrained schemes should sum to molecular charge.`,
      status: drift <= 0.02 ? "ok" as const : drift <= 0.15 ? "warn" as const : "missing" as const
    };
  }
  const multiplicity = inferMolecularMultiplicity(properties);
  if (multiplicity === null || multiplicity < 1) {
    return {
      value: `sum ${formatNullableNumber(activeScheme.net, 5)}`,
      detail: "Multiplicity was not found, so this spin-population sum is reported as a projection diagnostic only.",
      status: "warn" as const
    };
  }
  const expectedSpinPopulation = Math.max(0, multiplicity - 1);
  const drift = Math.abs(activeScheme.net - expectedSpinPopulation);
  return {
    value: `sum ${formatNullableNumber(activeScheme.net, 4)} vs 2S ${formatNullableNumber(expectedSpinPopulation, 4)}`,
    detail: `multiplicity ${formatNullableNumber(multiplicity, 0)} implies 2S=${formatNullableNumber(expectedSpinPopulation, 0)}; atom projections may deviate by scheme.`,
    status: drift <= 0.15 ? "ok" as const : drift <= 0.5 ? "warn" as const : "missing" as const
  };
}

function chargeSpinAgreementCheck(kind: ChargeSpinKind, schemes: ChargeSpinScheme[], comparisons: ChargeSpinComparison[]) {
  if (schemes.length < 2) {
    return {
      value: "no cross-scheme check",
      detail: "Only one comparable scheme is active, so the Workbench cannot score agreement for atom-level claims.",
      status: "warn" as const
    };
  }
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largeSpreadThreshold = kind === "charge" ? 0.25 : 0.15;
  const largeSpreads = comparisons.filter((row) => row.spread >= largeSpreadThreshold).length;
  return {
    value: `${signFlips} sign flip(s), ${largeSpreads} large spread(s)`,
    detail: comparisons.length
      ? `largest ${comparisons[0].label} spread ${formatNullableNumber(comparisons[0].spread, 5)} across ${schemes.length} scheme(s).`
      : "Schemes exist but did not share atom-indexed rows.",
    status: signFlips || largeSpreads ? "warn" as const : "ok" as const
  };
}

function chargeSpinReportingSentence(activeScheme: ChargeSpinScheme, comparisons: ChargeSpinComparison[], balance: { value: string; detail: string; status: ProvenanceAuditStatus }) {
  const strongest = activeScheme.rows.slice(0, 3).map((row) => `${row.label} ${formatNullableNumber(row.value, 4)}`);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const descriptor = activeScheme.kind === "charge" ? "atomic charges" : "local spin populations";
  const headline = `${activeScheme.label} ${descriptor}; ${balance.value}`;
  const disagreement = comparisons.length
    ? `${signFlips} atom(s) change sign across comparable schemes; largest spread is ${comparisons[0].label} ${formatNullableNumber(comparisons[0].spread, 4)}.`
    : "No second comparable scheme was available for this active property.";
  return {
    headline,
    text: `${activeScheme.provenance}: report ${activeScheme.label} ${descriptor} with method/basis and density context. Largest mapped centers are ${strongest.join(", ") || "not available"}. ${disagreement}`
  };
}

function buildChargeSpinClaimLedgerRows({
  activeScheme,
  activeSchemes,
  comparisons,
  properties
}: {
  activeScheme: ChargeSpinScheme;
  activeSchemes: ChargeSpinScheme[];
  comparisons: ChargeSpinComparison[];
  properties: PropertiesResponse | null;
}): ChargeSpinClaimLedgerRow[] {
  const insight = chargeSpinSchemeInsight(activeScheme);
  const balance = chargeSpinBalanceCheck(activeScheme, properties);
  const agreement = chargeSpinAgreementCheck(activeScheme.kind, activeSchemes, comparisons);
  const claimStrength = chargeSpinClaimStrength(activeScheme, activeSchemes, comparisons, balance, agreement, insight);
  const surface = chargeSpinSurfaceHandoff(activeScheme, properties);
  return [
    {
      key: "scheme-family",
      label: "Scheme family",
      value: insight.family,
      detail: `${activeScheme.label} is ${insight.confidence}; ${insight.bestUse}`,
      status: insight.status
    },
    {
      key: "non-observable-status",
      label: "Non-observable status",
      value: activeScheme.kind === "charge" ? "partition, not oxidation state" : "projection, not local spin state",
      detail: "Atomic charges and local spin populations are not observables; report scheme, density/source, basis/model context, and caveat with every atom value.",
      status: "warn"
    },
    {
      key: "balance-check",
      label: "Balance check",
      value: balance.value,
      detail: balance.detail,
      status: balance.status
    },
    {
      key: "cross-scheme-evidence",
      label: "Cross-scheme evidence",
      value: agreement.value,
      detail: agreement.detail,
      status: agreement.status
    },
    {
      key: "claim-strength",
      label: "Reporting strength",
      value: claimStrength.value,
      detail: claimStrength.detail,
      status: claimStrength.status
    },
    {
      key: "surface-handoff",
      label: "Surface handoff",
      value: surface.value,
      detail: surface.detail,
      status: surface.status
    }
  ];
}

function chargeSpinClaimStrength(
  activeScheme: ChargeSpinScheme,
  activeSchemes: ChargeSpinScheme[],
  comparisons: ChargeSpinComparison[],
  balance: { value: string; detail: string; status: ProvenanceAuditStatus },
  agreement: { value: string; detail: string; status: ProvenanceAuditStatus },
  insight: ChargeSpinSchemeInsight
) {
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const largeSpreadThreshold = activeScheme.kind === "charge" ? 0.25 : 0.15;
  const largeSpreads = comparisons.filter((row) => row.spread >= largeSpreadThreshold).length;
  if (!activeScheme.rows.length || balance.status === "missing") {
    return {
      value: "insufficient evidence",
      detail: "Do not reuse an atom-level value until the parser rows and charge/spin balance are understood.",
      status: "missing" as const
    };
  }
  if (signFlips || largeSpreads || agreement.status === "warn") {
    return {
      value: "screening with disagreement",
      detail: `${signFlips} sign flip(s) and ${largeSpreads} large spread(s); lead with disagreement before ranking atoms.`,
      status: "warn" as const
    };
  }
  if (activeSchemes.length < 2) {
    return {
      value: "single-scheme screening",
      detail: "A single charge/spin partition can support a scheme-qualified descriptor, but not a strong atom-level chemical assignment.",
      status: "warn" as const
    };
  }
  if (activeScheme.kind === "spin") {
    return {
      value: "localization-qualified",
      detail: "Use local spin wording only with total multiplicity, <S^2> when available, and spin-density surface handoff for open-shell claims.",
      status: balance.status === "ok" ? "ok" as const : "warn" as const
    };
  }
  return {
    value: insight.status === "ok" && balance.status === "ok" ? "scheme-qualified" : "qualified descriptor",
    detail: "Charge ranking is supported only as a scheme-qualified population statement; formal oxidation-state language needs independent bonding/chemical evidence.",
    status: insight.status === "ok" && balance.status === "ok" ? "ok" as const : "warn" as const
  };
}

function chargeSpinSurfaceHandoff(activeScheme: ChargeSpinScheme, properties: PropertiesResponse | null) {
  const density = getRecord(properties?.properties.density_analysis);
  const summary = getRecord(density.summary);
  const sidecars = getArray(density.sidecar_files).filter(isPlainObject);
  const hasContainer = densityHasSidecarRole(sidecars, "density_container") || summary.has_density_container === true;
  const hasDensityCube = densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]);
  const hasSpinCube = densityHasAnySidecarRole(sidecars, ["spin_density_cube", "spin_density_plot"]);
  const hasEspCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const lowerLabel = activeScheme.label.toLowerCase();
  if (activeScheme.kind === "spin") {
    return {
      value: hasSpinCube ? "spin-density surface ready" : hasContainer ? "generate SPINDENS cube" : "atom projection only",
      detail: hasSpinCube
        ? "Pair the local spin-population table with a signed spin-density surface and total-spin diagnostics."
        : "The current molecular map colors atom-projected spin populations; it is not a spin-density surface until cube/grid provenance is present.",
      status: hasSpinCube ? "ok" as const : hasContainer ? "warn" as const : "missing" as const
    };
  }
  if (/chelpg|resp|esp/.test(lowerLabel)) {
    return {
      value: hasDensityCube && hasEspCube ? "ESP mapped surface ready" : hasContainer ? "generate ESP + density cubes" : "ESP-fit charges only",
      detail: hasDensityCube && hasEspCube
        ? "An electrostatic-potential view can be mapped onto the density carrier when both cube grids travel with the figure."
        : "ESP-fit atom charges are not the same as an ESP surface; report grid/radius/restraint context and generate compatible density plus potential cubes for surface claims.",
      status: hasDensityCube && hasEspCube ? "ok" as const : "warn" as const
    };
  }
  return {
    value: hasDensityCube ? "density surface separate" : hasContainer ? "density cube can be generated" : "atom-color map only",
    detail: hasDensityCube
      ? "Keep atom-indexed charges separate from electron-density or ESP surfaces; the map remains a population overlay."
      : "The charge/spin map is an atom-indexed population overlay, not an observable density or ESP surface.",
    status: hasDensityCube || hasContainer ? "warn" as const : "missing" as const
  };
}

function chargeSpinSurfaceReadiness(properties: PropertiesResponse | null) {
  const density = getRecord(properties?.properties.density_analysis);
  const summary = getRecord(density.summary);
  const sidecars = getArray(density.sidecar_files).filter(isPlainObject);
  const densityContainer = densityHasSidecarRole(sidecars, "density_container") || summary.has_density_container === true;
  const electronDensityCube = densityHasAnySidecarRole(sidecars, ["electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot"]);
  const electrostaticPotentialCube = densityHasAnySidecarRole(sidecars, ["electrostatic_potential_cube", "electrostatic_potential_plot"]);
  const spinDensityCube = densityHasAnySidecarRole(sidecars, ["spin_density_cube", "spin_density_plot"]);
  return {
    densityContainer,
    electronDensityCube,
    electrostaticPotentialCube,
    spinDensityCube,
    densitySource: densitySidecarFile(sidecars, "electron_density_cube", "electron_density_plot", "volumetric_density_cube", "volumetric_density_plot", "density_container") || "no density cube/plot sidecar; generate with ORCA %plots ElDens or orca_plot",
    espSource: densitySidecarFile(sidecars, "electrostatic_potential_cube", "electrostatic_potential_plot") || "no electrostatic-potential cube/plot sidecar; ESP-fit atom charges are not a surface",
    spinDensitySource: densitySidecarFile(sidecars, "spin_density_cube", "spin_density_plot") || "no spin-density cube/plot sidecar; generate with ORCA %plots SpinDens or orca_plot"
  };
}

function buildChargeSpinSurfaceBridgeRows({
  activeScheme,
  allSchemes,
  spinSchemes,
  properties
}: {
  activeScheme: ChargeSpinScheme;
  allSchemes: ChargeSpinScheme[];
  spinSchemes: ChargeSpinScheme[];
  properties: PropertiesResponse | null;
}): ChargeSpinSurfaceBridgeRow[] {
  const readiness = chargeSpinSurfaceReadiness(properties);
  const chargeSchemes = allSchemes.filter((scheme) => scheme.kind === "charge");
  const natural = chargeSchemes.find((scheme) => /npa|natural/.test(scheme.label.toLowerCase())) ?? null;
  const esp = chargeSchemes.find((scheme) => /chelpg|resp|esp/.test(scheme.label.toLowerCase())) ?? null;
  const stockholder = chargeSchemes.find((scheme) => /hirshfeld|mbis|cm5|stockholder|bader|aim|becke/.test(scheme.label.toLowerCase())) ?? null;
  const ao = chargeSchemes.find((scheme) => /mulliken|loewdin|lowdin/.test(scheme.label.toLowerCase())) ?? null;
  const activeInsight = chargeSpinSchemeInsight(activeScheme);
  const scf = getScfObject(properties);
  const s2 = firstNumber(scf?.s_squared, scf?.S2);
  const multiplicity = inferMolecularMultiplicity(properties);
  const spinRows = spinSchemes.reduce((sum, scheme) => sum + scheme.rows.length, 0);
  const hasSurfaceCarrier = readiness.electronDensityCube || readiness.densityContainer;
  return [
    {
      key: "atom-overlay-route",
      route: "Atom overlay route",
      currentEvidence: `${activeScheme.label} ${activeScheme.kind} overlay; ${activeScheme.rows.length} atom row(s), net ${formatNullableNumber(activeScheme.net, 4)}`,
      requiredEvidence: "scheme label, net balance, atom mapping, cross-scheme spread, and parser provenance",
      allowedClaim: "Use for scheme-qualified local contrast and extrema on the molecule map.",
      forbiddenClaim: "This atom overlay is not an ESP surface, electron-density surface, or spin-density surface.",
      nextAction: "Export the map SVG with active rows CSV and the report protocol.",
      status: activeScheme.rows.length ? "ok" : "missing"
    },
    {
      key: "esp-surface-route",
      route: "ESP surface route",
      currentEvidence: esp ? `${esp.label} ESP-fit charges parsed; density grid ${readiness.electronDensityCube ? "ready" : "not confirmed"}, ESP grid ${readiness.electrostaticPotentialCube ? "ready" : "not confirmed"}` : "no CHELPG/RESP/ESP-fit atom rows parsed",
      requiredEvidence: "compatible electron-density carrier plus electrostatic-potential cube/plot, grid/radius/restraint context, and total-charge constraint",
      allowedClaim: "Use for electrostatic-potential figures and force-field-facing charge discussion.",
      forbiddenClaim: "Do not use NPA, Mulliken, Loewdin, or Hirshfeld charges as substitutes for an ESP map.",
      nextAction: readiness.electronDensityCube && readiness.electrostaticPotentialCube ? "Route to Density/Electrostatics surface rendering with shared grid provenance." : "Generate density and ESP cubes before making a surface figure.",
      status: readiness.electronDensityCube && readiness.electrostaticPotentialCube ? "ok" : esp || hasSurfaceCarrier ? "warn" : "missing"
    },
    {
      key: "spin-density-surface-route",
      route: "Spin-density surface route",
      currentEvidence: `${spinRows} atom-projected spin row(s); multiplicity ${formatNullableNumber(multiplicity, 0)}, <S^2> ${formatNullableNumber(s2, 4)}; spin-density grid ${readiness.spinDensityCube ? "ready" : "not confirmed"}`,
      requiredEvidence: "open-shell context, multiplicity, <S^2> when parsed, signed spin-density cube/plot, and positive/negative isovalue protocol",
      allowedClaim: "Use for radical, broken-symmetry, and transition-metal spin-localization figures.",
      forbiddenClaim: "Do not turn atom spin populations into independent local spin quantum numbers.",
      nextAction: readiness.spinDensityCube ? "Pair local spin rows with signed spin-density rendering and total-spin diagnostics." : "Generate a SpinDens cube/plot before a spin-density surface claim.",
      status: readiness.spinDensityCube ? "ok" : spinRows || readiness.densityContainer ? "warn" : "missing"
    },
    {
      key: "density-stockholder-route",
      route: "Density/stockholder route",
      currentEvidence: stockholder ? `${stockholder.label} partition parsed; ${readiness.densityContainer || readiness.electronDensityCube ? "density sidecar path available" : "density sidecar not confirmed"}` : "no Hirshfeld/MBIS/stockholder-like charge rows parsed",
      requiredEvidence: "same density, basis, and partition settings across compared structures, plus density container or cube provenance",
      allowedClaim: "Use for real-space density partition trends and related-structure comparison.",
      forbiddenClaim: "Do not mix stockholder, ESP-fit, NPA, and AO population values as one charge scale.",
      nextAction: stockholder && (readiness.densityContainer || readiness.electronDensityCube) ? "Use stockholder rows with density provenance in the report protocol." : "Prefer NPA/ESP routes or generate/parse density-partition evidence.",
      status: stockholder && (readiness.densityContainer || readiness.electronDensityCube) ? "ok" : stockholder || readiness.densityContainer ? "warn" : "missing"
    },
    {
      key: "natural-orbital-route",
      route: "NPA/NBO orbital route",
      currentEvidence: natural ? `${natural.label} natural charge rows parsed` : ao ? `${ao.label} AO population rows parsed; natural population route missing` : "no natural population evidence parsed",
      requiredEvidence: "NBO/NPA block provenance, density/source context, and charge/spin balance; optional NBO orbital/bonding context for chemical assignment",
      allowedClaim: "Use for chemically localized charge language when NPA/NBO provenance is available.",
      forbiddenClaim: "Do not infer oxidation states, redox assignments, or bond ionicity from a charge number alone.",
      nextAction: natural ? "Lead chemical-charge claims with NPA and compare against other schemes." : "Treat AO populations as screening only; parse NBO/NPA for stronger chemical-charge language.",
      status: natural ? "ok" : ao ? "warn" : "missing"
    },
    {
      key: "oxidation-state-boundary",
      route: "Formal oxidation-state boundary",
      currentEvidence: `${activeScheme.label} is ${activeInsight.family}`,
      requiredEvidence: "independent bonding, stoichiometric, ligand-redox, spectroscopy, or spin-Hamiltonian evidence",
      allowedClaim: "Use population values as supporting descriptors after the formal assignment is justified elsewhere.",
      forbiddenClaim: "Forbidden: assigning formal oxidation state or independent local spin state from population charges/spins alone.",
      nextAction: "Route oxidation-state language through bonding, spin, spectroscopy, and chemical model evidence rather than the charge table alone.",
      status: "warn"
    }
  ];
}

function buildChargeSpinSurfaceBridgeManifest(
  activeScheme: ChargeSpinScheme,
  rows: ChargeSpinSurfaceBridgeRow[],
  properties: PropertiesResponse | null
): ChargeSpinSurfaceBridgeManifest {
  const readiness = chargeSpinSurfaceReadiness(properties);
  return {
    schema: "orca-workbench-charge-spin-surface-bridge/v1",
    activeScheme: {
      id: activeScheme.id,
      label: activeScheme.label,
      kind: activeScheme.kind,
      provenance: activeScheme.provenance,
      rowCount: activeScheme.rows.length,
      net: activeScheme.net
    },
    surfaceReadiness: readiness,
    rows,
    caveats: [
      "Atomic charges and local spin populations are model-dependent partitions, not observables.",
      "Atom-colored overlays are not ESP, electron-density, or spin-density surfaces.",
      "ESP surface claims require electrostatic-potential grid provenance and a surface carrier.",
      "Spin-density claims require signed spin-density grid provenance plus total-spin diagnostics.",
      "Formal oxidation-state and independent local-spin-state language requires independent chemical evidence."
    ],
    researchAnchors: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
      "https://arxiv.org/abs/1512.08270",
      "https://arxiv.org/abs/1802.08771",
      "https://arxiv.org/abs/2111.12208"
    ],
    exports: [
      "orca-charge-spin-surface-bridge.json",
      "orca-charge-spin-report-protocol.json",
      "orca-charge-spin-map.svg",
      "active scheme CSV",
      "density/ESP/spin-density cube or plot artifacts when generated"
    ]
  };
}

function buildChargeSpinReportProtocolRows({
  activeScheme,
  activeSchemes,
  comparisons,
  partitionRows,
  spinSchemes,
  properties,
  atoms,
  geometryMapping
}: {
  activeScheme: ChargeSpinScheme;
  activeSchemes: ChargeSpinScheme[];
  allSchemes: ChargeSpinScheme[];
  comparisons: ChargeSpinComparison[];
  partitionRows: ChargeSpinPartitionRow[];
  spinSchemes: ChargeSpinScheme[];
  properties: PropertiesResponse | null;
  atoms: GeometryAtom[];
  geometryMapping: ReturnType<typeof buildChargeSpinGeometryMapping>;
}): ChargeSpinProtocolRow[] {
  const insight = chargeSpinSchemeInsight(activeScheme);
  const route = chargeSpinRecommendedRoute(activeScheme, activeSchemes);
  const balance = chargeSpinBalanceCheck(activeScheme, properties);
  const agreement = chargeSpinAgreementCheck(activeScheme.kind, activeSchemes, comparisons);
  const signFlips = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const mappedAtomCount = geometryMapping.mappedAtomCount;
  const topPartition = partitionRows.slice().sort((left, right) => right.absSum - left.absSum)[0] ?? null;
  const localSpinRows = spinSchemes.reduce((sum, scheme) => sum + scheme.rows.length, 0);
  return [
    {
      key: "scheme-family",
      label: "Scheme family",
      value: insight.family,
      detail: `${activeScheme.label}: ${insight.bestUse}`,
      status: insight.status
    },
    {
      key: "scheme-qualified-report",
      label: "Scheme-qualified report",
      value: insight.confidence,
      detail: "Population charges and local spin values are not observables; quote scheme, density/source, basis/model context, net balance, and caveat.",
      status: insight.status
    },
    {
      key: "balance-check",
      label: activeScheme.kind === "charge" ? "Net charge balance" : "2S balance",
      value: balance.value,
      detail: balance.detail,
      status: balance.status
    },
    {
      key: "cross-scheme-disagreement",
      label: "Cross-scheme disagreement",
      value: agreement.value,
      detail: `${agreement.detail} ${signFlips ? "Lead with disagreement before ranking atoms." : "Agreement still remains scheme-family dependent."}`,
      status: agreement.status
    },
    {
      key: "atom-mapping",
      label: "Atom mapping",
      value: atoms.length ? `${mappedAtomCount}/${atoms.length} atom(s)` : `${mappedAtomCount} atom row(s)`,
      detail: geometryMapping.reason,
      status: geometryMapping.status === "compatible" ? "ok" : "warn"
    },
    {
      key: "fragment-group-accounting",
      label: "Fragment/group accounting",
      value: `${partitionRows.length} group row(s)`,
      detail: topPartition
        ? `${topPartition.label} carries ${(topPartition.share * 100).toFixed(1)}% of absolute ${activeScheme.kind}; component rows are geometry-derived unless explicit ORCA fragments are parsed.`
        : "No element or connectivity-component partition rows could be built.",
      status: partitionRows.length ? "ok" : "warn"
    },
    {
      key: "local-spin-caveat",
      label: "Local spin caveat",
      value: activeScheme.kind === "spin" ? "active spin projection" : `${spinSchemes.length} spin scheme(s)`,
      detail: localSpinRows
        ? "Total spin is a whole-system property; atom/fragment spin populations are localization projections."
        : "No atom-projected spin rows are available; use spin-density surfaces before local-spin claims.",
      status: activeScheme.kind === "spin" || localSpinRows ? "warn" : "missing"
    },
    {
      key: "export-handoff",
      label: "Export handoff",
      value: "protocol JSON + map SVG + CSV",
      detail: "Export this protocol with the molecule map, active atom rows, group partition CSV, and original parser provenance.",
      status: activeScheme.rows.length ? "ok" : "missing"
    }
  ];
}

function buildChargeSpinReportProtocolManifest({
  activeScheme,
  activeSchemes,
  allSchemes,
  comparisons,
  partitionRows,
  spinSchemes,
  properties,
  atoms,
  geometryMapping,
  geometryTable,
  claimLedgerRows,
  decisionRows,
  protocolRows
}: {
  activeScheme: ChargeSpinScheme;
  activeSchemes: ChargeSpinScheme[];
  allSchemes: ChargeSpinScheme[];
  comparisons: ChargeSpinComparison[];
  partitionRows: ChargeSpinPartitionRow[];
  spinSchemes: ChargeSpinScheme[];
  properties: PropertiesResponse | null;
  atoms: GeometryAtom[];
  geometryMapping: ReturnType<typeof buildChargeSpinGeometryMapping>;
  geometryTable: TableDataset | null;
  claimLedgerRows: ChargeSpinClaimLedgerRow[];
  decisionRows: ChargeSpinDecisionRow[];
  protocolRows: ChargeSpinProtocolRow[];
}): ChargeSpinReportProtocolManifest & { geometryMapping: ReturnType<typeof buildChargeSpinGeometryMapping> & { tableId: string | null; path: string | null } } {
  const insight = chargeSpinSchemeInsight(activeScheme);
  const route = chargeSpinRecommendedRoute(activeScheme, activeSchemes);
  const balance = chargeSpinBalanceCheck(activeScheme, properties);
  const agreement = chargeSpinAgreementCheck(activeScheme.kind, activeSchemes, comparisons);
  const report = chargeSpinReportingSentence(activeScheme, comparisons, balance);
  const mappedAtomCount = geometryMapping.mappedAtomCount;
  const signFlipCount = comparisons.filter((row) => row.signClass === "sign-flip").length;
  const localSpinRows = spinSchemes
    .flatMap((scheme) => scheme.rows.map((row) => ({ row, scheme })))
    .sort((left, right) => Math.abs(right.row.value) - Math.abs(left.row.value));
  const caveats = [
    "Atomic charges and local spin populations are model-dependent partitions, not observables.",
    activeScheme.kind === "charge" ? "Do not translate partial charges into formal oxidation states without independent chemical evidence." : "Do not translate atom-projected spin populations into independent local spin states without spin-Hamiltonian context.",
    activeScheme.kind === "spin" || spinSchemes.length ? "Total spin belongs to the whole system; atom and fragment spin rows are localization diagnostics." : "",
    comparisons.length ? "Report cross-scheme spread and sign flips before ranking atom extrema." : "Only one comparable scheme was available; report the result as a single-scheme descriptor."
  ].filter((item): item is string => Boolean(item));
  return {
    schema: "orca-workbench-charge-spin-report-protocol/v1",
    geometryMapping: { ...geometryMapping, tableId: geometryTable?.id ?? null, path: geometryTable?.path ?? null },
    activeScheme: {
      id: activeScheme.id,
      label: activeScheme.label,
      kind: activeScheme.kind,
      provenance: activeScheme.provenance,
      rowCount: activeScheme.rows.length,
      mappedAtomCount,
      net: activeScheme.net,
      min: activeScheme.min,
      max: activeScheme.max,
      maxAbs: activeScheme.maxAbs
    },
    schemeUniverse: {
      chargeSchemes: allSchemes.filter((scheme) => scheme.kind === "charge").map((scheme) => scheme.label),
      spinSchemes: allSchemes.filter((scheme) => scheme.kind === "spin").map((scheme) => scheme.label),
      activeKindSchemeCount: activeSchemes.length
    },
    method: {
      family: insight.family,
      confidence: insight.confidence,
      bestUse: insight.bestUse,
      caution: insight.caution,
      recommendedRoute: route.value,
      routeDetail: route.detail
    },
    checks: {
      balance,
      agreement,
      signFlipCount,
      comparableAtomCount: comparisons.length
    },
    claimLedger: claimLedgerRows,
    schemeDecisionMatrix: decisionRows,
    atomExtrema: activeScheme.rows.slice(0, 12).map((row) => ({
      atom: row.label,
      value: row.value,
      provenance: row.provenance
    })),
    partitions: partitionRows.map((row) => ({
      label: row.label,
      groupKind: row.groupKind,
      atomCount: row.atomCount,
      mappedCount: row.mappedCount,
      sum: row.sum,
      absoluteShare: row.share,
      status: row.status,
      detail: row.detail
    })),
    localSpin: {
      schemeCount: spinSchemes.length,
      rowCount: localSpinRows.length,
      strongestRows: localSpinRows.slice(0, 12).map(({ row, scheme }) => ({
        atom: row.label,
        scheme: scheme.label,
        value: row.value,
        provenance: row.provenance
      })),
      caveat: "Local spin rows are projections of the total wavefunction; verify with multiplicity, <S^2>, spin-density surfaces, and spin-Hamiltonian context when needed."
    },
    report: {
      headline: report.headline,
      text: report.text,
      protocolRows,
      exports: [
        "orca-charge-spin-report-protocol.json",
        "orca-charge-spin-scheme-decision-matrix.json",
        "orca-charge-spin-uncertainty-ledger.json",
        "orca-charge-spin-map.svg",
        "orca-charge-spin-group-partition.csv",
        `orca-${safeFileName(activeScheme.label)}-${activeScheme.kind}.csv`
      ],
      caveats
    }
  };
}
