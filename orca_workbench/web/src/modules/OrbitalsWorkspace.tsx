import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse, WorkbenchJob, WorkbenchSummary } from "../api";
import { DomainEmpty, ModuleAuditDrawer, SummaryField, TablePreview } from "./ModulePanels";
import { formatEnergyValue, toDisplayEnergy } from "./workbenchEnergy";
import { isOrbitalSurfaceArtifact } from "./moleculeSurfaceArtifacts";
import { PlotExportMenu } from "./PlotExportMenu";
import {
  clamp,
  collectColumns,
  compactPathLabel,
  downloadFile,
  formatNullableNumber,
  formatNumber,
  isPlainObject,
  joinLimitedFileNames,
  orbitalFileName,
  parseFiniteNumberInput,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  buildOrbitalSources, orbitalChannelGroups, orbitalExportRow, orbitalFrontierPositions,
  orbitalOccupationStatus, orbitalPointIdentity, orbitalSurfaceEvidence, validOrbitalSelection
} from "./orbitalAnalysisModel";
import type { OrbitalSelectionState } from "./orbitalAnalysisModel";
import type { TableDataset } from "../workbenchModules/types";
import {
  DEFAULT_ORBITAL_WINDOW,
  ENERGY_UNITS,
  MAX_ORBITAL_WINDOW,
  MIN_ORBITAL_WINDOW,
  ORBITAL_LABEL_MIN_GAP
} from "../workbenchDomain";
import type {
  EnergyUnit,
  NumericPoint,
  OrbitalClaimLanguageRow,
  OrbitalDiagnosticTone,
  OrbitalFigureProtocolManifest,
  OrbitalFigureTargetMatrixManifest,
  OrbitalFigureTargetRow,
  OrbitalGateRow,
  OrbitalGroup,
  OrbitalInterpretationGate,
  OrbitalPoint,
  OrbitalSetAnalysis,
  OrbitalSurfaceHandoffManifest,
  OrbitalSurfaceHandoffRow,
  OrbitalSurfaceHandoffStatus,
  SpinChannel
} from "../workbenchDomain";

function readOrbitalSelection(key: string): OrbitalSelectionState {
  try {
    const value = JSON.parse(sessionStorage.getItem(key) ?? "null");
    if (typeof value?.sourceId === "string" && isPlainObject(value.selectedBySource)) {
      return { sourceId: value.sourceId, selectedBySource: Object.fromEntries(Object.entries(value.selectedBySource).filter((entry): entry is [string, string] => typeof entry[1] === "string")) };
    }
  } catch { /* Session storage can be unavailable; in-memory selection still works. */ }
  return { sourceId: "", selectedBySource: {} };
}

export function OrbitalsWorkspace({
  tables,
  properties,
  summary,
  job
}: {
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  summary: WorkbenchSummary | null;
  job: WorkbenchJob | null;
}) {
  const [windowSize, setWindowSize] = useState(DEFAULT_ORBITAL_WINDOW);
  const [energyUnit, setEnergyUnit] = useState<EnergyUnit>("eV");
  const [occupationCutoff, setOccupationCutoff] = useState(0.1);
  const [degeneracyTolerance, setDegeneracyTolerance] = useState(0.05);
  const selectionStorageKey = `orca-workbench:orbital-selection:v1:${job?.id ?? job?.path ?? "unassigned"}`;
  const [selection, setSelection] = useState(() => readOrbitalSelection(selectionStorageKey));
  useEffect(() => setSelection(readOrbitalSelection(selectionStorageKey)), [selectionStorageKey]);
  const sources = useMemo(() => buildOrbitalSources(tables), [tables]);
  const { source: activeSource, selected: selectedOrbital, selectedRow } = validOrbitalSelection(selection, sources);
  const orbitals = activeSource?.orbitals ?? [];
  const changeSelection = (next: OrbitalSelectionState) => {
    setSelection(next);
    try { sessionStorage.setItem(selectionStorageKey, JSON.stringify(next)); } catch { /* Keep the live selection. */ }
  };
  const selectOrbital = (id: string) => {
    if (activeSource) changeSelection({ sourceId: activeSource.id, selectedBySource: { ...selection.selectedBySource, [activeSource.id]: id } });
  };
  const analysis = useMemo(
    () => analyzeOrbitalSets(orbitals, windowSize, occupationCutoff, degeneracyTolerance, selectedOrbital ? orbitalPointIdentity(selectedOrbital) : null),
    [orbitals, windowSize, occupationCutoff, degeneracyTolerance, selectedOrbital]
  );
  const orbitalTable = activeSource ? {
    id: `orbital-analysis:${activeSource.id}`, title: "Orbital rows", propertyKey: activeSource.table.propertyKey,
    path: activeSource.table.path, rows: activeSource.rows, columns: collectColumns(activeSource.rows)
  } : null;
  const surfaceEvidence = orbitalSurfaceEvidence(job?.output_paths ?? []);
  const orbitalScalars = properties?.properties.orbital_energies
    ? collectNumericPoints(properties.properties.orbital_energies, "orbital_energies")
    : [];
  const showOccupationLegend = shouldShowOrbitalOccupationLegend(analysis);

  return (
    <div className="orbitals-workspace">
      <section className="summary-band compact">
        <SummaryField label="Selected-table orbital gap" value={formatNumber(analysis.combined.gapEv, 4, " eV")} />
        <SummaryField label="Energy" value={formatNumber(summary?.energy_Eh, 10, " Eh")} />
        <SummaryField label="Basis" value={summary?.basis_set} />
        <SummaryField label="Reference" value={summary?.reference} />
      </section>
      {sources.length > 0 && <div className="scientific-toolbar">
        <label>Orbital source / block<select aria-label="Orbital source / block" value={activeSource?.id ?? ""} onChange={event => changeSelection({ ...selection, sourceId: event.target.value })}>
          {sources.map(source => <option key={source.id} value={source.id}>{source.label} · {source.rows.length} rows</option>)}
        </select></label>
        <span className="quiet-text">Each parser table is inspected separately; source paths retain repeated blocks.</span>
      </div>}
      {orbitals.length ? (
        <>
          <div className="canvas-toolbar">
            <div>
              <p className="eyebrow">Frontier orbital window</p>
              <h3>{analysis.channels.map(channel => spinLabel(channel.spin)).join(" / ")}</h3>
            </div>
            <div className="orbital-control-grid">
              <label className="range-control">
                <span>Window</span>
                <input
                  type="number"
                  min={MIN_ORBITAL_WINDOW}
                  max={MAX_ORBITAL_WINDOW}
                  value={windowSize}
                  onChange={(event) => setWindowSize(parseOrbitalWindowInput(event.target.value))}
                />
              </label>
              <label className="range-control">
                <span>Occ cutoff</span>
                <input type="number" min={0} max={2} step={0.01} value={occupationCutoff} onChange={(event) => setOccupationCutoff(clamp(Number(event.target.value) || 0, 0, 2))} />
              </label>
              <label className="range-control">
                <span>Degenerate</span>
                <input type="number" min={0} max={0.5} step={0.01} value={degeneracyTolerance} onChange={(event) => setDegeneracyTolerance(clamp(Number(event.target.value) || 0, 0, 0.5))} />
              </label>
              <label className="range-control">
                <span>Units</span>
                <select value={energyUnit} onChange={(event) => setEnergyUnit(event.target.value as EnergyUnit)}>
                  <option value="eV">eV</option>
                  <option value="hartree">Hartree</option>
                  <option value="kcal/mol">kcal/mol</option>
                  <option value="kj/mol">kJ/mol</option>
                </select>
              </label>
            </div>
          </div>
          {analysis.unknownOccupationCount > 0 && <p className="scientific-context">Occupation is not reported for {analysis.unknownOccupationCount} orbital(s). HOMO/LUMO and the occupation-defined gap are unconfirmed for this table.</p>}
          {analysis.incompleteSpin && <p className="scientific-context">Only {analysis.channels[0].spin} spin is present in this table. The other channel may be available in another source; this is not evidence of a restricted calculation.</p>}
          <OrbitalMetricCards analysis={analysis} unit={energyUnit} />
          <OrbitalLadder analysis={analysis} unit={energyUnit} selectedOrbital={selectedOrbital} onSelect={orbital => selectOrbital(orbitalPointIdentity(orbital))} settings={{ source_table_id: activeSource?.table.id, source_property: activeSource?.table.propertyKey, source_path: activeSource?.table.path, selected_orbital_id: selectedRow?.orbital_id ?? null, selected_orbital: selectedOrbital ? orbitalExportRow(selectedOrbital) : null, window_size: windowSize, occupation_cutoff: occupationCutoff, degeneracy_tolerance_eV: degeneracyTolerance }} />
          {showOccupationLegend && <OrbitalOccupationLegend analysis={analysis} />}
          <div className="scientific-toolbar">
            <label>Inspect orbital<select aria-label="Inspect orbital" value={String(selectedRow?.orbital_id ?? "")} onChange={event => selectOrbital(event.target.value)}>
              <option value="">Frontier / active window</option>
              {activeSource?.rows.map(row => <option key={String(row.orbital_id)} value={String(row.orbital_id)}>{row.printed_orbital_index === null ? `Row ${row.source_row} (index not reported)` : `MO ${row.printed_orbital_index}`} · {String(row.spin_channel)} · {row.energy_eV === null ? "energy not reported" : formatEnergyValue(Number(row.energy_eV), energyUnit)} · occ {String(row.occupation ?? "not reported")}</option>)}
            </select></label>
            {selectedRow && <button type="button" onClick={() => downloadFile("orca-selected-orbital.json", "application/json", JSON.stringify({ source_job: job?.path ?? null, source_table: activeSource?.table.path, row: selectedRow, surface_association: surfaceEvidence }, null, 2))}>Export selected orbital</button>}
          </div>
          <div className="plot-readout" role="status" aria-live="polite">{selectedOrbital ? `Selected ${formatOrbitalBrief(selectedOrbital, energyUnit)}; source ${activeSource?.table.path}.` : selectedRow ? "Selected row has no reported orbital energy; it remains available in the table and export." : "Select a ladder group or any table row to retain an orbital for inspection."}</div>
          <p className="quiet-text">{surfaceEvidence.explanation} Surface loading is not available in this instrument; the export drawer provides external plotting guidance.</p>
          <OrbitalScientificPanel
            analysis={analysis}
            unit={energyUnit}
            job={job}
            windowSize={windowSize}
            occupationCutoff={occupationCutoff}
            degeneracyTolerance={degeneracyTolerance}
            selectedOrbital={selectedOrbital}
          />
        </>
      ) : (
        <div className="plot-workspace">
          <DomainEmpty title="No orbital table was detected" body="Scalar orbital metadata is still shown when available." />
          <ScalarBarChart points={orbitalScalars} />
        </div>
      )}
      {orbitalTable && <TablePreview table={orbitalTable} maxRows={12}
        defaultColumns={["printed_orbital_index", "spin_channel", "energy_eV", "energy_Eh", "occupation", "occupation_status", "irrep", "symmetry", "source_path", "source_row"]}
        onRowSelect={row => selectOrbital(String(row.orbital_id))} isRowSelected={row => row.orbital_id === selectedRow?.orbital_id}
        rowKey={row => String(row.orbital_id)} selectionLabel="Inspect orbital" />}
    </div>
  );
}

function OrbitalScientificPanel({
  analysis,
  unit,
  job,
  windowSize,
  occupationCutoff,
  degeneracyTolerance,
  selectedOrbital
}: {
  analysis: ReturnType<typeof analyzeOrbitalSets>;
  unit: EnergyUnit;
  job: WorkbenchJob | null;
  windowSize: number;
  occupationCutoff: number;
  degeneracyTolerance: number;
  selectedOrbital: OrbitalPoint | null;
}) {
  const gate = buildOrbitalInterpretationGate(analysis, unit, job, occupationCutoff, degeneracyTolerance);
  const diagnostics = buildOrbitalDiagnostics(analysis, unit);
  const channelRows = buildOrbitalChannelRows(analysis, unit);
  const surfaceItems = buildOrbitalSurfaceItems(job);
  const claimLedger = buildOrbitalClaimLanguageRows(analysis, unit, job, gate, surfaceItems, degeneracyTolerance);
  const sourceContext = analysis.combined.orbitals[0] ? orbitalExportRow(analysis.combined.orbitals[0]) : null;
  const scientificSelection = {
    source_table_id: sourceContext?.source_table_id ?? null,
    source_property: sourceContext?.source_property ?? null,
    source_path: sourceContext?.source_path ?? null,
    source_context: sourceContext?.source_context ?? {},
    selected_orbital: selectedOrbital ? orbitalExportRow(selectedOrbital) : null
  };
  const targetRows = buildOrbitalFigureTargetRows(analysis, unit, job, surfaceItems, degeneracyTolerance, selectedOrbital);
  const targetMatrix = { ...buildOrbitalFigureTargetMatrixManifest(job, targetRows), scientific_selection: scientificSelection };
  const surfaceHandoffRows = buildOrbitalSurfaceHandoffRows(analysis, unit, job, surfaceItems, targetRows);
  const surfaceHandoff = { ...buildOrbitalSurfaceHandoffManifest(job, targetRows, surfaceHandoffRows), scientific_selection: scientificSelection, association: orbitalSurfaceEvidence(job?.output_paths ?? []) };
  const recipe = buildOrbitalPlotRecipe(job, analysis, selectedOrbital);
  const protocolManifest = { ...buildOrbitalFigureProtocolManifest({
    analysis,
    unit,
    job,
    occupationCutoff,
    degeneracyTolerance,
    gate,
    claimLedger,
    targetMatrix,
    surfaceHandoff,
    windowSize,
    surfaceItems,
    selectedOrbital
  }), scientific_selection: scientificSelection };
  const protocolManifestText = JSON.stringify(protocolManifest, null, 2);
  return (
    <>
      <div className="orbital-tool-diagnostics">
        <div className="orbital-diagnostic-grid">
          {diagnostics.map((card) => (
            <article className={`orbital-diagnostic-card ${card.tone}`} key={card.label}>
              <span>{card.label}</span>
              <strong>{card.value}</strong>
              <small>{card.detail}</small>
            </article>
          ))}
        </div>

        <div className="orbital-channel-grid">
          {channelRows.map((row) => (
            <article className="orbital-channel-row" key={row.label}>
              <div>
                <strong>{row.label}</strong>
                <small>{row.mode}</small>
              </div>
              <span>{row.frontierA}</span>
              <span>{row.frontierB}</span>
              <em>{row.gap}</em>
            </article>
          ))}
        </div>
      </div>

      <ModuleAuditDrawer
        title="Orbital exports"
        summary="Protocol JSON, claim ledger, target matrix, viewer handoff, and plot recipe."
      >
        <section className="orbital-scientific-panel">
          <div className="panel-headline compact">
            <div>
              <p className="eyebrow">Orbital exports</p>
              <h3>{analysis.combined.fractionalCount ? "Natural-orbital / active-space package" : analysis.spinResolved ? "Spin-resolved frontier package" : "Frontier orbital package"}</h3>
            </div>
            <div className="orbital-protocol-actions">
              <button
                type="button"
                onClick={() => downloadFile("orca-orbital-figure-protocol.json", "application/json", protocolManifestText)}
              >
                Export orbital protocol
              </button>
              <button
                type="button"
                onClick={() => downloadFile("orca-orbital-plot-recipe.txt", "text/plain", recipe)}
              >
                Export plot recipe
              </button>
            </div>
          </div>

          <OrbitalInterpretationGatePanel gate={gate} />
          <OrbitalClaimLanguagePanel rows={claimLedger} />
          <OrbitalFigureTargetMatrixPanel rows={targetRows} manifest={targetMatrix} />
          <OrbitalSurfaceViewerHandoffPanel rows={surfaceHandoffRows} manifest={surfaceHandoff} />

          <div className="orbital-surface-strip">
            {surfaceItems.map((item) => (
              <span className={`orbital-surface-chip ${item.tone}`} key={item.label}>
                <strong>{item.label}</strong>
                <small>{item.detail}</small>
              </span>
            ))}
          </div>

          <pre className="orbital-recipe-box"><code>{recipe}</code></pre>
        </section>
      </ModuleAuditDrawer>
    </>
  );
}

function OrbitalClaimLanguagePanel({ rows }: { rows: OrbitalClaimLanguageRow[] }) {
  const payload = JSON.stringify({
    schema: "orca-workbench/orbital-claim-language-ledger.v1",
    rows
  }, null, 2);
  return (
    <section className="orbital-claim-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Orbital claim-language ledger</p>
          <h4>Safe, qualified, and forbidden orbital wording</h4>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-orbital-claim-language-ledger.json", "application/json", payload)}
        >
          Export orbital claim ledger
        </button>
      </div>
      <div className="orbital-claim-grid">
        {rows.map((row) => (
          <article className={`orbital-claim-card ${row.verdict}`} key={row.key}>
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

function OrbitalFigureTargetMatrixPanel({
  rows,
  manifest
}: {
  rows: OrbitalFigureTargetRow[];
  manifest: OrbitalFigureTargetMatrixManifest;
}) {
  const payload = JSON.stringify(manifest, null, 2);
  return (
    <section className="orbital-target-matrix-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Orbital figure target matrix</p>
          <h4>Which surfaces should be generated first</h4>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-orbital-target-matrix.json", "application/json", payload)}
        >
          Export target matrix
        </button>
      </div>
      <div className="orbital-target-matrix" aria-label="Orbital figure target matrix">
        {rows.map((row) => (
          <article className={`orbital-target-row ${row.status}`} key={row.key}>
            <span>{`P${row.priority}`}</span>
            <strong>{row.target}</strong>
            <em>{row.reason}</em>
            <small>{row.sourceRoute}</small>
            <i>{row.figureProtocol}</i>
            <b>{row.caveat}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function OrbitalSurfaceViewerHandoffPanel({
  rows,
  manifest
}: {
  rows: OrbitalSurfaceHandoffRow[];
  manifest: OrbitalSurfaceHandoffManifest;
}) {
  const payload = JSON.stringify(manifest, null, 2);
  return (
    <section className="orbital-surface-handoff-panel" aria-label="Orbital surface viewer handoff">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Orbital surface viewer handoff</p>
          <h4>From ORCA plots to a first-class molecular viewer</h4>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-orbital-viewer-handoff.json", "application/json", payload)}
        >
          Export viewer handoff
        </button>
      </div>
      <div className="orbital-surface-handoff-grid">
        {rows.map((row) => (
          <article className={`orbital-surface-handoff-card ${row.status}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.viewerTarget}</strong>
            <small>{row.source}</small>
            <em>{row.action}</em>
            <i>{row.evidence}</i>
            <b>{row.reportingRule}</b>
            <code>{row.exportArtifact}</code>
          </article>
        ))}
      </div>
    </section>
  );
}

function OrbitalInterpretationGatePanel({ gate }: { gate: OrbitalInterpretationGate }) {
  return (
    <section className={`orbital-gate-panel ${gate.tone}`}>
      <div className="orbital-gate-summary">
        <div>
          <p className="eyebrow">Orbital interpretation gate</p>
          <h4>{gate.verdict}</h4>
          <span>{gate.claimMode}</span>
        </div>
        <article>
          <strong>{gate.recommendation}</strong>
          <small>{gate.caveat}</small>
        </article>
      </div>

      <div className="orbital-gate-grid">
        {gate.evidence.map((row) => (
          <article className={`orbital-gate-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>

      <div className="orbital-protocol-list">
        {gate.protocol.map((row) => (
          <div className={`orbital-protocol-row ${row.tone}`} key={row.key}>
            <strong>{row.label}</strong>
            <span>{row.value}</span>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function buildOrbitalInterpretationGate(
  analysis: ReturnType<typeof analyzeOrbitalSets>,
  unit: EnergyUnit,
  job: WorkbenchJob | null,
  occupationCutoff: number,
  degeneracyTolerance: number
): OrbitalInterpretationGate {
  const fractionalCount = analysis.combined.fractionalCount;
  const inventory = orbitalOccupationInventory(analysis.combined.orbitals);
  const surfaceItems = buildOrbitalSurfaceItems(job);
  const hasWavefunction = surfaceItems.some((item) => item.label === "Wavefunction source" && item.tone === "good");
  const hasSurface = orbitalSurfaceEvidence(job?.output_paths ?? []).selectedOrbitalVerified;
  const channelGaps = analysis.channels.map((channel) => channel.gapEv).filter((value): value is number => value !== null);
  const minGap = channelGaps.length ? Math.min(...channelGaps) : analysis.combined.gapEv;
  const smallGap = minGap !== null && minGap < 0.2;
  const frontierDegenerateGroups = analysis.channels.flatMap((channel) =>
    channel.groups.filter((group) =>
      group.orbitals.length > 1 &&
      group.orbitals.some((orbital) => sameOrbital(orbital, channel.homo) || sameOrbital(orbital, channel.lumo))
    )
  );
  const frontierDegenerate = frontierDegenerateGroups.length > 0;
  const claimMode = fractionalCount
    ? "active/natural-orbital claim"
    : analysis.spinResolved
      ? "spin-resolved frontier claim"
      : frontierDegenerate
        ? "degenerate frontier-manifold claim"
        : analysis.unknownOccupationCount ? "occupation unavailable" : analysis.incompleteSpin ? "partial spin-channel evidence" : "occupation-qualified frontier claim";
  const tone: OrbitalDiagnosticTone = analysis.unknownOccupationCount || analysis.incompleteSpin || fractionalCount || analysis.spinResolved || frontierDegenerate || smallGap || !hasWavefunction
    ? "warn"
    : "good";
  const verdict = tone === "good"
    ? "Frontier-orbital claim is straightforward for this parsed table"
    : "Orbital claim needs qualified scientific language";
  const recommendation = fractionalCount
    ? "Report active/fractional orbitals instead of a simple HOMO-LUMO story."
    : analysis.spinResolved
      ? "Report alpha and beta channels separately, including the operator used for surfaces."
      : frontierDegenerate
        ? "Report the frontier manifold, not a single isolated orbital."
        : "Use HOMO/LUMO wording only with occupation, spin, and surface settings attached.";
  const caveat = "Orbital energies are SCF/KS eigenvalues; the frontier gap is not a vertical excitation energy or a measured redox gap.";
  const evidence: OrbitalGateRow[] = [
    {
      key: "claim",
      label: "Safe claim",
      value: claimMode,
      detail: fractionalCount ? `${fractionalCount} fractional orbital(s) detected` : "derived from occupations and spin channels",
      tone
    },
    {
      key: "gap",
      label: "Gap evidence",
      value: minGap !== null ? formatEnergyValue(minGap, unit) : "N/A",
      detail: smallGap ? "near-degenerate frontier gap; avoid over-interpreting a single level" : "orbital gap only, not excitation energy",
      tone: smallGap ? "warn" : "good"
    },
    {
      key: "occupation",
      label: "Occupation model",
      value: `${inventory.doubly + inventory.singly + inventory.fractional}/${inventory.total}`,
      detail: `cutoff ${occupationCutoff.toFixed(2)}; fractional ${inventory.fractional}; empty ${inventory.empty}; unknown ${inventory.unknown}`,
      tone: inventory.fractional || inventory.unknown ? "warn" : "good"
    },
    {
      key: "spin",
      label: "Spin channels",
      value: analysis.channels.map((channel) => spinLabel(channel.spin)).join(" / "),
      detail: analysis.spinResolved ? "alpha and beta ladders are not interchangeable" : analysis.incompleteSpin ? "Only one spin channel is present in the selected table" : "restricted or spin-unspecified orbital table",
      tone: analysis.spinResolved ? "warn" : "good"
    },
    {
      key: "degeneracy",
      label: "Degeneracy grouping",
      value: frontierDegenerate ? `${frontierDegenerateGroups.length} frontier group(s)` : "no frontier group",
      detail: `grouped within ${degeneracyTolerance.toFixed(3)} eV and occupation class`,
      tone: frontierDegenerate ? "warn" : "good"
    },
    {
      key: "surface",
      label: "Surface provenance",
      value: hasSurface ? "cube/plt present" : hasWavefunction ? "generate from gbw" : "missing source",
      detail: hasSurface ? "surface artifact already in output paths" : hasWavefunction ? "use orca_plot before publication figure export" : "no gbw/Molden/cube-like artifact reported",
      tone: hasSurface || hasWavefunction ? "good" : "warn"
    }
  ];
  const protocol: OrbitalGateRow[] = [
    {
      key: "plot-type",
      label: "Plot type",
      value: fractionalCount ? "UNO / natural orbital" : "MO surface",
      detail: "Keep molecular orbitals, UHF natural orbitals, electron density, and spin density as distinct ORCA plot quantities.",
      tone: fractionalCount ? "warn" : "good"
    },
    {
      key: "operator",
      label: "ORCA operator",
      value: "restricted/alpha = 0; beta = 1",
      detail: "operator must be recorded for UHF/UKS surface generation",
      tone: analysis.spinResolved ? "warn" : "good"
    },
    {
      key: "surface-file",
      label: "Surface file",
      value: hasSurface ? "render existing cube/plt" : "orca_plot gbw -> cube/plt",
      detail: "ORCA can plot MOs, natural orbitals, electron density, and spin density from plot-capable files",
      tone: hasSurface || hasWavefunction ? "good" : "warn"
    },
    {
      key: "format",
      label: "Output format",
      value: "Gaussian cube / gOpenMol plt",
      detail: "Gaussian cube is portable for molecular viewers; keep format and source sidecar with every figure.",
      tone: "good"
    },
    {
      key: "isosurface",
      label: "Isovalue / phase surface",
      value: "report value; test sensitivity",
      detail: "Avogadro recommends reporting isovalues; 0.01-0.10 can change orbital character visibly",
      tone: "warn"
    },
    {
      key: "resolution",
      label: "Grid/resolution",
      value: "state grid spacing or intervals",
      detail: "surface resolution affects cost and apparent smoothness; keep figure settings reproducible",
      tone: "muted"
    }
  ];
  return { tone, verdict, claimMode, recommendation, caveat, evidence, protocol };
}

function buildOrbitalClaimLanguageRows(
  analysis: ReturnType<typeof analyzeOrbitalSets>,
  unit: EnergyUnit,
  job: WorkbenchJob | null,
  gate: OrbitalInterpretationGate,
  surfaceItems: ReturnType<typeof buildOrbitalSurfaceItems>,
  degeneracyTolerance: number
): OrbitalClaimLanguageRow[] {
  const fractionalCount = analysis.combined.fractionalCount;
  const hasWavefunction = surfaceItems.some((item) => item.label === "Wavefunction source" && item.tone === "good");
  const hasSurface = orbitalSurfaceEvidence(job?.output_paths ?? []).selectedOrbitalVerified;
  const frontierDegenerateGroups = analysis.channels.flatMap((channel) =>
    channel.groups.filter((group) =>
      group.orbitals.length > 1 &&
      group.orbitals.some((orbital) => sameOrbital(orbital, channel.homo) || sameOrbital(orbital, channel.lumo))
    )
  );
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const gap = analysis.combined.gapEv;
  const frontierPhrase = analysis.combined.homo && analysis.combined.lumo
    ? `${formatOrbitalBrief(analysis.combined.homo, unit)} to ${formatOrbitalBrief(analysis.combined.lumo, unit)}`
    : "parsed orbital frontier window";
  return [
    {
      key: "safe-frontier",
      label: "Safe wording",
      verdict: gate.tone === "good" ? "safe" : "qualified",
      phrase: gate.claimMode,
      replacement: `Use: "The ${gate.claimMode} spans ${frontierPhrase}; the listed gap is ${gap !== null ? formatEnergyValue(gap, unit) : "not available"}."`,
      evidence: "Use occupations, spin channel, degeneracy grouping, and the parsed source together.",
      tone: gate.tone
    },
    {
      key: "gap-forbidden",
      label: "Forbidden wording",
      verdict: "forbidden",
      phrase: "HOMO-LUMO gap equals optical, redox, or vertical excitation energy",
      replacement: "Use: orbital eigenvalue gap; compare only against TDDFT, DeltaSCF, EOM, or experiment when those data are present.",
      evidence: "Orbital energies are SCF/KS eigenvalues; spectroscopy needs an excited-state method or measured transition.",
      tone: "warn"
    },
    {
      key: "source-file-boundary",
      label: "Source-file boundary",
      verdict: hasSurface ? "safe" : hasWavefunction ? "qualified" : "forbidden",
      phrase: hasSurface ? "Surface artifact is available" : hasWavefunction ? "Surface can be generated from wavefunction source" : "Scalar orbital table proves a 3D surface",
      replacement: hasSurface
        ? "Render the existing cube/plt and report source, MO index, operator, isovalue, and grid."
        : hasWavefunction
          ? "Generate the cube/plt first with orca_plot, then report it as a surface figure."
          : "Keep this as an orbital-energy table until a gbw/Molden/cube-like source exists.",
      evidence: hasSurface ? "cube/plt listed in parser outputs" : hasWavefunction ? "gbw/Molden-like source listed in parser outputs" : `no plot-capable source reported for ${sourceName}`,
      tone: hasSurface || hasWavefunction ? "good" : "warn"
    },
    {
      key: "spin-channel-language",
      label: "Spin-channel wording",
      verdict: analysis.spinResolved ? "qualified" : "safe",
      phrase: analysis.spinResolved ? "Alpha and beta orbitals are interchangeable" : "Restricted/single-channel frontier wording",
      replacement: analysis.spinResolved
        ? "Report alpha and beta ladders separately; ORCA operator 0 is alpha/restricted and operator 1 is beta."
        : "Report the restricted/single-channel frontier with occupation and energy units.",
      evidence: analysis.spinResolved ? `${analysis.channels.length} spin channels in parsed table` : "single orbital channel in parsed table",
      tone: analysis.spinResolved ? "warn" : "good"
    },
    {
      key: "fractional-language",
      label: "Fractional occupation wording",
      verdict: fractionalCount || analysis.unknownOccupationCount || analysis.incompleteSpin ? "qualified" : "safe",
      phrase: analysis.unknownOccupationCount ? "Occupation information is incomplete" : fractionalCount ? "A simple HOMO-LUMO picture describes the active space" : analysis.incompleteSpin ? "Only one spin channel is present" : "Reported occupation pattern",
      replacement: fractionalCount
        ? "Use natural-orbital or active-space language and quote occupations; center figures on fractional orbitals."
        : "HOMO/LUMO wording is acceptable when spin, occupation, and method context remain attached.",
      evidence: analysis.unknownOccupationCount ? `${analysis.unknownOccupationCount} occupations not reported; frontier assignment unconfirmed` : fractionalCount ? `${fractionalCount} fractional orbital(s) found` : "interpret the selected table in its reported spin and source context",
      tone: fractionalCount ? "warn" : "good"
    },
    {
      key: "degenerate-manifold-language",
      label: "Degenerate manifold",
      verdict: frontierDegenerateGroups.length ? "qualified" : "safe",
      phrase: frontierDegenerateGroups.length ? "A single isolated frontier orbital controls the chemistry" : "No frontier degeneracy within tolerance",
      replacement: frontierDegenerateGroups.length
        ? "Report the frontier manifold, listing all degenerate/near-degenerate orbitals and the tolerance."
        : "Single-orbital frontier language can be used if no other evidence contradicts it.",
      evidence: frontierDegenerateGroups.length
        ? `${frontierDegenerateGroups.length} frontier group(s) within ${degeneracyTolerance.toFixed(3)} eV`
        : `no grouped frontier levels within ${degeneracyTolerance.toFixed(3)} eV`,
      tone: frontierDegenerateGroups.length ? "warn" : "good"
    },
    {
      key: "publication-surface-protocol",
      label: "Figure protocol",
      verdict: "qualified",
      phrase: "Publication orbital figure",
      replacement: "Report source file/checkpoint, plot quantity, MO/natural-orbital index, ORCA operator, Gaussian cube or plt format, grid/resolution, isovalue, phase colors, and quality/recalculation state.",
      evidence: "ORCA %plots/orca_plot exposes plot quantity, ORCA operator, format, and grid; Avogadro exposes source-file and quality/recalculate controls.",
      tone: "warn"
    }
  ];
}

function buildOrbitalFigureProtocolManifest({
  analysis,
  unit,
  job,
  occupationCutoff,
  degeneracyTolerance,
  gate,
  claimLedger,
  targetMatrix,
  surfaceHandoff,
  windowSize,
  surfaceItems,
  selectedOrbital
}: {
  analysis: ReturnType<typeof analyzeOrbitalSets>;
  unit: EnergyUnit;
  job: WorkbenchJob | null;
  occupationCutoff: number;
  degeneracyTolerance: number;
  gate: OrbitalInterpretationGate;
  claimLedger: OrbitalClaimLanguageRow[];
  targetMatrix: OrbitalFigureTargetMatrixManifest;
  surfaceHandoff: OrbitalSurfaceHandoffManifest;
  windowSize: number;
  surfaceItems: ReturnType<typeof buildOrbitalSurfaceItems>;
  selectedOrbital: OrbitalPoint | null;
}): OrbitalFigureProtocolManifest {
  const paths = job?.output_paths ?? [];
  const surfaceFiles = paths.filter((path) => /\.(cube|cub|plt)$/i.test(path));
  const wavefunctionFiles = paths.filter((path) => /\.(gbw|molden|molden\.input|mkl|uno|uco|loc)$/i.test(path));
  const moldenFiles = paths.filter((path) => /\.(molden|molden\.input|mkl)$/i.test(path));
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const targets = buildOrbitalPlotTargets(analysis, selectedOrbital);
  const recipe = buildOrbitalPlotRecipe(job, analysis, selectedOrbital);
  return {
    schema: "orca-workbench/orbital-figure-protocol.v1",
    interpretationGate: {
      verdict: gate.verdict,
      claimMode: gate.claimMode,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      protocol: gate.protocol
    },
    claimLedger,
    targetMatrix,
    surfaceHandoff,
    orbitalWindow: {
      unit,
      windowSize,
      occupationCutoff,
      degeneracyToleranceEv: degeneracyTolerance,
      spinResolved: analysis.spinResolved,
      channelCount: analysis.channels.length,
      visibleOrbitalCount: analysis.combined.frontier.length,
      fractionalOrbitalCount: analysis.combined.fractionalCount,
      combinedGapEv: analysis.combined.gapEv
    },
    channelContracts: analysis.channels.map((channel) => ({
      spin: channel.spin,
      orbitalCount: channel.orbitals.length,
      frontierA: formatOrbitalBrief(channel.homo, unit),
      frontierB: formatOrbitalBrief(channel.lumo, unit),
      gapEv: channel.gapEv,
      occupationInventory: orbitalOccupationInventory(channel.orbitals),
      plotOperator: channel.spin === "beta" ? 1 : 0
    })),
    sourceFiles: {
      sourceName,
      sourcePath: job?.path ?? "",
      outputFileCount: paths.length,
      surfaceFiles,
      wavefunctionFiles,
      moldenFiles
    },
    surfaceProtocol: {
      plotTypes: [
        "molecular orbital",
        "UHF natural orbital",
        "electron density",
        "spin density"
      ],
      operatorConvention: "ORCA MO operator 0 is restricted/alpha; operator 1 is beta for UHF/UKS.",
      defaultFormat: "Gaussian_Cube",
      defaultGrid: "80 intervals minimum for inspection; increase for publication surfaces",
      defaultIsovalueAu: 0.03,
      defaultPaddingBohr: 7,
      recommendedTargets: targets,
      commands: recipe.split("\n").filter((line) => line.trim() && !line.startsWith("#")),
      sidecarStatus: surfaceItems
    },
    reproducibility: {
      caveats: [
        gate.caveat,
        "A molecular-orbital isosurface is a signed wavefunction visualization; phase color, isovalue, and operator must be reported with the figure.",
        "HOMO/LUMO gaps are orbital eigenvalue gaps and must not be presented as vertical excitation energies.",
        "Surface smoothness and apparent localization depend on grid resolution, cube bounds, and visualization quality settings."
      ],
      exports: [
        "orca-orbital-figure-protocol.json",
        "orca-orbital-target-matrix.json",
        "orca-orbital-viewer-handoff.json",
        "orca-orbital-plot-recipe.txt",
        "orca-frontier-orbitals.svg"
      ],
      researchAnchors: [
        "ORCA 6.1 manual: orbital and density plots, %plots, MO/UNO/ELDENS/SPINDENS, operator convention, Gaussian_Cube output, orca_plot interactive mode",
        "Avogadro molecular-orbital viewer: checkpoint/source-file requirement, low-quality quick render, quality recalculation controls",
        "Molden exchange format: [Atoms], [GTO], and [MO] sections carry geometry, basis, spin, orbital energies, occupations, and coefficients"
      ]
    }
  };
}

function buildOrbitalFigureTargetRows(
  analysis: ReturnType<typeof analyzeOrbitalSets>,
  unit: EnergyUnit,
  job: WorkbenchJob | null,
  surfaceItems: ReturnType<typeof buildOrbitalSurfaceItems>,
  degeneracyTolerance: number,
  selectedOrbital: OrbitalPoint | null = null
): OrbitalFigureTargetRow[] {
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const volumeEvidence = orbitalSurfaceEvidence(job?.output_paths ?? []);
  const status = volumeEvidence.status;
  const tone: OrbitalDiagnosticTone = status === "generate" ? "warn" : "muted";
  const sourceRoute = volumeEvidence.candidates.length
    ? "Inspect the listed orbital-volume candidates externally and verify orbital index, spin/operator, source block and geometry before using them."
    : status === "generate"
      ? `Generate a cube from the matching ${sourceName} sidecar after verifying the selected source block and orbital basis.`
      : volumeEvidence.explanation;
  const rows: OrbitalFigureTargetRow[] = [];
  const seen = new Set<string>();
  const addOrbitalTarget = (
    orbital: OrbitalPoint | null,
    reason: string,
    plotType: OrbitalFigureTargetRow["plotType"] = "MO",
    caveat = "Report phase colors, isovalue, grid/resolution, geometry source, and render quality with the figure."
  ) => {
    if (!orbital || orbitalExportRow(orbital).printed_orbital_index === null) {
      return;
    }
    const key = `${plotType}:${orbital.spin}:${orbital.index}:${reason}`;
    if (seen.has(key)) {
      return;
    }
    seen.add(key);
    const operator = orbital.spin === "beta" ? 1 : 0;
    const target = `${plotType === "UNO" ? "Natural orbital" : "MO"} ${orbital.index} (${spinLabel(orbital.spin)})`;
    const evidenceParts = [
      `energy ${formatEnergyValue(orbital.energy, unit)}`,
      `occupation ${formatNullableNumber(orbital.occupation, 3)}`,
      orbital.irrep ? `irrep ${orbital.irrep}` : null,
      `source ${orbitalExportRow(orbital).source_path ?? "not reported"}`
    ].filter(Boolean);
    rows.push({
      key,
      priority: rows.length + 1,
      target,
      spin: orbital.spin,
      orbitalIndex: orbital.index,
      operator,
      plotType,
      status,
      reason,
      evidence: evidenceParts.join("; "),
      sourceRoute,
      figureProtocol: plotType === "UNO"
        ? `UNO/natural-orbital target ${orbital.index}; operator is source-defined, verify the matching natural-orbital basis.`
        : `MO("${sourceName.replace(/\.(out|log)$/i, "")}.mo${orbital.index}.cube", ${orbital.index}, ${operator}); operator ${operator}`,
      caveat,
      tone
    });
  };

  if (selectedOrbital) addOrbitalTarget(selectedOrbital, "Explicitly selected orbital; verify source orbital basis before plotting", isFractionalOrbital(selectedOrbital) ? "UNO" : "MO");

  const fractional = analysis.combined.orbitals
    .filter(isFractionalOrbital)
    .sort((a, b) => orbitalFractionalPriority(b) - orbitalFractionalPriority(a) || Math.abs(a.energy) - Math.abs(b.energy) || a.index - b.index)
    .slice(0, 6);
  if (fractional.length) {
    for (const orbital of fractional) {
      addOrbitalTarget(
        orbital,
        `fractional occupation target; occupation ${formatNullableNumber(orbital.occupation, 3)}`,
        "UNO",
        "Do not call this HOMO/LUMO without the active-space or natural-orbital context."
      );
    }
  } else {
    const frontierGroups = analysis.channels.flatMap((channel) =>
      channel.groups.filter((group) =>
        group.orbitals.length > 1 &&
        group.orbitals.some((orbital) => sameOrbital(orbital, channel.homo) || sameOrbital(orbital, channel.lumo))
      )
    );
    if (frontierGroups.length) {
      for (const group of frontierGroups.slice(0, 3)) {
        for (const orbital of group.orbitals.slice(0, 4)) {
          addOrbitalTarget(
            orbital,
            `frontier manifold within ${degeneracyTolerance.toFixed(3)} eV; plot as a set, not a lone orbital`,
            "MO",
            "Near-degenerate frontier orbitals should be shown together with the energy tolerance."
          );
        }
      }
    } else {
      for (const channel of analysis.channels) {
        addOrbitalTarget(channel.homo, `${spinLabel(channel.spin)} occupied frontier`, "MO");
        addOrbitalTarget(channel.lumo, `${spinLabel(channel.spin)} virtual frontier`, "MO");
      }
    }
  }

  if (analysis.spinResolved) {
    rows.push({
      key: "spin-density-context",
      priority: rows.length + 1,
      target: "Spin-density context surface",
      spin: "combined",
      orbitalIndex: null,
      operator: "none",
      plotType: "spin-density",
      status,
      reason: "open-shell alpha/beta separation needs a spin-density companion before orbital-localization claims",
      evidence: `channels ${analysis.channels.map((channel) => spinLabel(channel.spin)).join(" / ")}`,
      sourceRoute,
      figureProtocol: `SpinDens("${sourceName.replace(/\.(out|log)$/i, "")}.spindens.cube");`,
      caveat: "Spin density is not an alpha or beta MO; keep spin-density and orbital surfaces separate.",
      tone
    });
  }

  if (!rows.length && analysis.combined.homo) {
    addOrbitalTarget(analysis.combined.homo, "fallback occupied frontier", "MO");
  }

  return rows.slice(0, 8).map((row, index) => ({ ...row, priority: index + 1 }));
}

function buildOrbitalFigureTargetMatrixManifest(
  job: WorkbenchJob | null,
  rows: OrbitalFigureTargetRow[]
): OrbitalFigureTargetMatrixManifest {
  return {
    schema: "orca-workbench/orbital-figure-target-matrix.v1",
    sourceName: orbitalFileName(job?.path || job?.name || "orca_job.out"),
    generatedAt: new Date().toISOString(),
    counts: {
      total: rows.length,
      ready: rows.filter((row) => row.status === "ready").length,
      generate: rows.filter((row) => row.status === "generate").length,
      blocked: rows.filter((row) => row.status === "blocked").length
    },
    rows,
    caveats: [
      "Choose orbital surfaces from occupation, spin channel, degeneracy, and chemical question, not from HOMO/LUMO habit alone.",
      "A scalar orbital-energy table does not prove a 3D orbital surface; require cube/plt/grid or a plot-capable gbw/Molden-like source.",
      "Every orbital figure needs plot quantity, orbital index, ORCA operator, source geometry, format, grid/resolution, isovalue, phase colors, and render-quality state."
    ],
    researchAnchors: [
      "ORCA 6.1 orbital/density plots: MO, UNO, ElDens, SpinDens, operator 0/1, Gaussian_Cube, cube bounds, and orca_plot interactive workflows",
      "Avogadro molecular-orbital workflow: checkpoint requirement, low-quality preview, quality selection, render, configure, and recalculate-all controls",
      "Molden format: [Atoms], [GTO], and [MO] sections carry geometry, basis, spin, energy, occupation, and coefficients for exchange"
    ],
    exports: [
      "orca-orbital-target-matrix.json",
      "orca-orbital-figure-protocol.json",
      "orca-orbital-plot-recipe.txt"
    ]
  };
}

function buildOrbitalSurfaceHandoffRows(
  analysis: ReturnType<typeof analyzeOrbitalSets>,
  unit: EnergyUnit,
  job: WorkbenchJob | null,
  surfaceItems: ReturnType<typeof buildOrbitalSurfaceItems>,
  targetRows: OrbitalFigureTargetRow[]
): OrbitalSurfaceHandoffRow[] {
  const inventory = orbitalSurfaceFileInventory(job);
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const baseName = sourceName.replace(/\.(out|log)$/i, "");
  const hasSurface = inventory.surfaceFiles.length > 0;
  const hasOrbitalSurface = inventory.orbitalSurfaceFiles.length > 0;
  const hasWavefunction = inventory.wavefunctionFiles.length > 0;
  const hasMolden = inventory.moldenFiles.length > 0;
  const primaryOrbitalTarget = targetRows.find((row) => row.orbitalIndex !== null) ?? null;
  const primaryTarget = primaryOrbitalTarget ?? targetRows[0] ?? null;
  const selectedTarget = primaryOrbitalTarget
    ? `${primaryOrbitalTarget.target}; ${primaryOrbitalTarget.evidence}`
    : analysis.combined.homo
      ? formatOrbitalBrief(analysis.combined.homo, unit)
      : "no selected orbital target";
  const targetStatus: OrbitalSurfaceHandoffStatus = orbitalSurfaceEvidence(job?.output_paths ?? []).status;
  const targetTone: OrbitalDiagnosticTone = targetStatus === "generate" ? "warn" : "muted";
  const sourceEvidence = hasWavefunction
    ? joinLimitedFileNames(inventory.wavefunctionFiles, 2)
    : hasMolden
      ? joinLimitedFileNames(inventory.moldenFiles, 2)
      : "no gbw/Molden-like source in parser outputs";
  const surfaceEvidence = hasOrbitalSurface
    ? joinLimitedFileNames(inventory.orbitalSurfaceFiles, 2)
    : hasSurface
      ? `${joinLimitedFileNames(inventory.surfaceFiles, 2)}; confirm this is an orbital cube before orbital wording`
      : "no cube/plt orbital surface artifact";
  const surfaceStatusText = surfaceItems.map((item) => `${item.label}: ${item.detail}`).join(" | ");

  return [
    {
      key: "orca-plot-source",
      route: "orca_plot route",
      status: hasWavefunction || hasMolden ? "generate" : "blocked",
      viewerTarget: "ORCA plot source / checkpoint route",
      source: `Source job ${sourceName}; ${sourceEvidence}.`,
      action: "Use ORCA %plots or orca_plot interactive mode to generate MO, UNO/UCO, electron-density, or spin-density grid files from a plot-capable sidecar.",
      evidence: surfaceStatusText,
      reportingRule: "Report source file, plot quantity, orbital number or density type, and ORCA operator before any viewer screenshot.",
      exportArtifact: `${baseName}.gbw -> ${baseName}.moN.cube`,
      tone: hasWavefunction || hasMolden ? "warn" : "muted"
    },
    {
      key: "mo-natural-cube",
      route: "MO/natural-orbital cube route",
      status: targetStatus,
      viewerTarget: selectedTarget,
      source: hasOrbitalSurface ? surfaceEvidence : sourceEvidence,
      action: primaryTarget
        ? `Generate or confirm ${primaryTarget.plotType} target ${primaryTarget.orbitalIndex ?? "density"} with operator ${primaryTarget.operator}.`
        : "Choose a HOMO, LUMO, frontier-manifold, or fractional natural-orbital target before rendering.",
      evidence: `${targetRows.length} ranked target(s). ${orbitalSurfaceEvidence(job?.output_paths ?? []).explanation}`,
      reportingRule: "Keep occupation, spin channel, irrep when available, orbital index, and operator with the cube filename.",
      exportArtifact: hasOrbitalSurface ? joinLimitedFileNames(inventory.orbitalSurfaceFiles, 1) : `${baseName}.moN.cube`,
      tone: targetTone
    },
    {
      key: "phase-isovalue-grid",
      route: "Phase/isovalue/grid route",
      status: targetStatus,
      viewerTarget: "Signed orbital phase plus reproducible isosurface settings",
      source: hasSurface ? surfaceEvidence : "cube/plt must be generated before phase colors are meaningful",
      action: "Render positive and negative phases with a fixed isovalue, fixed grid/resolution, opacity, and the same camera for compared orbitals.",
      evidence: "Default Workbench protocol: Gaussian_Cube, grid 80 or higher for inspection, isovalue 0.03 au, phase colors blue/orange.",
      reportingRule: "Never compare orbital shapes without matching isovalue, grid, phase-color convention, and source geometry.",
      exportArtifact: "phase/isovalue/grid fields in orca-orbital-viewer-handoff.json",
      tone: targetTone
    },
    {
      key: "webgl-viewer-route",
      route: "WebGL viewer route",
      status: targetStatus,
      viewerTarget: "NGL / 3Dmol.js / Mol* / Avogadro volume-capable viewer",
      source: hasSurface ? surfaceEvidence : sourceEvidence,
      action: hasOrbitalSurface
        ? "Inspect candidate orbital files in an external volume-capable viewer; verify the selected orbital and geometry association first."
        : "Generate cube/plt surfaces first, then hand them to a volume-capable viewer rather than drawing a fake 2D proxy.",
      evidence: "NGL supports density volumes including CUBE plus image export; 3Dmol exposes viewer state and volumetric rendering capability; Avogadro requires a checkpoint/source file and supports quality recalculation.",
      reportingRule: "Archive viewer name/version, file names, camera/state, surface level, opacity, labels, and image export settings.",
      exportArtifact: "viewer state + cube/plt + Workbench JSON handoff",
      tone: targetTone
    },
    {
      key: "publication-figure-route",
      route: "Publication figure route",
      status: targetRows.length ? targetStatus : "blocked",
      viewerTarget: "Publication figure archive",
      source: targetRows.length ? `${targetRows.length} target row(s); ${surfaceEvidence}` : "no orbital target selected",
      action: "Export target matrix, plot recipe, viewer handoff, cube/plt files, and final image together so a reader can reproduce the orbital panel.",
      evidence: "The figure must carry a chemical target rationale, not only a pretty HOMO/LUMO screenshot.",
      reportingRule: "The caption should state method context, orbital identity, occupation, spin/operator, isovalue, phase colors, grid, and source file.",
      exportArtifact: "orca-orbital-target-matrix.json + orca-orbital-viewer-handoff.json + image",
      tone: targetRows.length ? targetTone : "muted"
    },
    {
      key: "not-a-surface-boundary",
      route: "Not a surface boundary",
      status: "ready",
      viewerTarget: "Scalar orbital table is not a surface",
      source: `${analysis.combined.orbitals.length} scalar orbital row(s) parsed from ${sourceName}.`,
      action: "Use the ladder, claim-language ledger, and target matrix until cube/plt or wavefunction sidecars exist.",
      evidence: hasSurface ? "surface artifacts are present but still need orbital identity and settings." : "energies, occupations, and gaps do not encode a 3D isosurface.",
      reportingRule: "Do not publish surface language from eigenvalue tables alone; generate or attach the volumetric artifact first.",
      exportArtifact: "claim-language ledger boundary",
      tone: "good"
    }
  ];
}

function buildOrbitalSurfaceHandoffManifest(
  job: WorkbenchJob | null,
  targetRows: OrbitalFigureTargetRow[],
  rows: OrbitalSurfaceHandoffRow[]
): OrbitalSurfaceHandoffManifest {
  const inventory = orbitalSurfaceFileInventory(job);
  return {
    schema: "orca-workbench/orbital-surface-viewer-handoff.v1",
    sourceName: orbitalFileName(job?.path || job?.name || "orca_job.out"),
    generatedAt: new Date().toISOString(),
    counts: {
      total: rows.length,
      ready: rows.filter((row) => row.status === "ready").length,
      generate: rows.filter((row) => row.status === "generate").length,
      blocked: rows.filter((row) => row.status === "blocked").length
    },
    sourceFiles: {
      outputFileCount: job?.output_paths?.length ?? 0,
      surfaceFiles: inventory.surfaceFiles,
      orbitalSurfaceFiles: inventory.orbitalSurfaceFiles,
      wavefunctionFiles: inventory.wavefunctionFiles,
      moldenFiles: inventory.moldenFiles
    },
    selectedTargets: targetRows,
    rows,
    plotDefaults: {
      format: "Gaussian_Cube",
      grid: "80 intervals minimum for inspection; increase for publication",
      isovalueAu: 0.03,
      phaseColors: "positive blue, negative orange; keep convention fixed across compared orbitals",
      operatorConvention: "ORCA MO operator 0 is restricted/alpha; operator 1 is beta for UHF/UKS."
    },
    caveats: [
      "A scalar orbital-energy table is not a volumetric surface.",
      "Orbital surfaces are signed wavefunction visualizations, so phase-color convention and isovalue must travel with the image.",
      "Natural-orbital/active-space figures should be selected by occupation and state context, not renamed as simple HOMO/LUMO surfaces.",
      "HOMO-LUMO gaps are eigenvalue gaps and must not be reported as optical, redox, or vertical excitation energies."
    ],
    researchAnchors: [
      "ORCA 6.1 manual: %plots and orca_plot produce MO, UNO/UCO, electron-density, and spin-density plots with operator and Gaussian cube/gOpenMol output controls.",
      "Avogadro molecular-orbital workflow: source/checkpoint files are required, quick low-quality previews are separated from higher-quality recalculation.",
      "NGL viewer: WebGL molecular visualization includes CUBE density volumes, user interaction, selection, animation, and image export.",
      "3Dmol.js GLViewer: viewer state/export APIs and volumetric rendering checks support reproducible WebGL handoff."
    ],
    exports: [
      "orca-orbital-viewer-handoff.json",
      "orca-orbital-target-matrix.json",
      "orca-orbital-figure-protocol.json",
      "orca-orbital-plot-recipe.txt",
      "orca-frontier-orbitals.svg"
    ]
  };
}

function buildOrbitalDiagnostics(analysis: ReturnType<typeof analyzeOrbitalSets>, unit: EnergyUnit) {
  const fractionalCount = analysis.combined.fractionalCount;
  const inventory = orbitalOccupationInventory(analysis.combined.orbitals);
  const electronSummary = summarizeOrbitalElectrons(analysis);
  const channelGaps = analysis.channels.map((channel) => channel.gapEv).filter((value): value is number => value !== null);
  const spinGapDelta = channelGaps.length > 1 ? Math.max(...channelGaps) - Math.min(...channelGaps) : null;
  const gapLabel = analysis.combined.gapEv !== null ? formatEnergyValue(analysis.combined.gapEv, unit) : "N/A";
  const cards: Array<{ label: string; value: string; detail: string; tone: OrbitalDiagnosticTone }> = [
    {
      label: "Interpretation mode",
      value: analysis.unknownOccupationCount ? "occupation incomplete" : fractionalCount ? "active / NOON" : analysis.spinResolved ? "spin resolved" : analysis.incompleteSpin ? "single spin channel" : "frontier",
      detail: fractionalCount ? "fractional occupations drive the window" : analysis.spinResolved ? "alpha and beta channels are separate" : analysis.unknownOccupationCount ? "occupation unavailable; frontier gap unconfirmed" : analysis.incompleteSpin ? "only one spin channel is present" : "occupation-qualified single-channel view",
      tone: fractionalCount || analysis.spinResolved ? "warn" : "good"
    },
    {
      label: fractionalCount ? "Occupation-defined gap" : "Frontier gap",
      value: gapLabel,
      detail: fractionalCount ? "not a simple closed-shell HOMO-LUMO story" : "highest occupied-like to lowest empty-like",
      tone: fractionalCount ? "warn" : "good"
    },
    {
      label: "Printed occupation sum",
      value: electronSummary.value,
      detail: electronSummary.detail,
      tone: electronSummary.tone
    },
    {
      label: "Occupation classes",
      value: `${inventory.doubly + inventory.singly + inventory.fractional}/${inventory.total}`,
      detail: `near-filled ${inventory.doubly + inventory.singly}; fractional ${inventory.fractional}; empty ${inventory.empty}; unknown ${inventory.unknown}`,
      tone: inventory.fractional || inventory.unknown ? "warn" : "good"
    },
    {
      label: "Spin-channel gap split",
      value: spinGapDelta !== null ? formatEnergyValue(spinGapDelta, unit) : "N/A",
      detail: spinGapDelta !== null ? "alpha/beta gap separation" : "single channel or unavailable gap",
      tone: spinGapDelta !== null && spinGapDelta > 0.2 ? "warn" : "muted"
    }
  ];
  return cards;
}

function buildOrbitalChannelRows(analysis: ReturnType<typeof analyzeOrbitalSets>, unit: EnergyUnit) {
  return analysis.channels.map((channel) => {
    const fractional = channel.orbitals.filter(isFractionalOrbital).sort((a, b) => a.energy - b.energy || a.index - b.index);
    const occupied = channel.orbitals.filter((orbital) => isOccupiedOrbital(orbital, 0.1)).length;
    const empty = channel.orbitals.filter((orbital) => orbital.occupation !== null && orbital.occupation <= 0.02).length;
    const unknown = channel.orbitals.filter(orbital => orbital.occupation === null).length;
    const first = fractional[0] ?? channel.homo;
    const second = fractional[fractional.length - 1] ?? channel.lumo;
    return {
      label: spinLabel(channel.spin),
      mode: fractional.length ? `${fractional.length} fractional orbital(s)` : `${occupied} occupied-like / ${empty} empty-like / ${unknown} unknown`,
      frontierA: `${fractional.length ? "first frac" : "HOMO"} ${formatOrbitalBrief(first, unit)}`,
      frontierB: `${fractional.length ? "last frac" : "LUMO"} ${formatOrbitalBrief(second, unit)}`,
      gap: channel.gapEv !== null ? formatEnergyValue(channel.gapEv, unit) : "gap N/A"
    };
  });
}

function buildOrbitalSurfaceItems(job: WorkbenchJob | null) {
  const paths = job?.output_paths ?? [];
  const surfaceFiles = paths.filter((path) => /\.(cube|cub|plt)$/i.test(path));
  const wavefunctionFiles = paths.filter((path) => /\.(gbw|molden|molden\.input|mkl)$/i.test(path));
  const moldenFiles = paths.filter((path) => /\.(molden|molden\.input|mkl)$/i.test(path));
  return [
    {
      label: "3D surface data",
      detail: surfaceFiles.length ? `${joinLimitedFileNames(surfaceFiles, 2)}; selected orbital/geometry association unverified` : "no cube/plt artifact in Workbench outputs",
      tone: surfaceFiles.length ? "warn" : "muted" as OrbitalDiagnosticTone
    },
    {
      label: "Wavefunction source",
      detail: wavefunctionFiles.length ? joinLimitedFileNames(wavefunctionFiles, 2) : "no gbw/Molden-like artifact reported",
      tone: wavefunctionFiles.length ? "good" : "muted" as OrbitalDiagnosticTone
    },
    {
      label: "Molden exchange",
      detail: moldenFiles.length ? joinLimitedFileNames(moldenFiles, 2) : "not exported with this parse batch",
      tone: moldenFiles.length ? "good" : "muted" as OrbitalDiagnosticTone
    }
  ];
}

function buildOrbitalPlotRecipe(job: WorkbenchJob | null, analysis: ReturnType<typeof analyzeOrbitalSets>, selectedOrbital: OrbitalPoint | null = null) {
  const sourceName = orbitalFileName(job?.path || job?.name || "orca_job.out");
  const baseName = sourceName.replace(/\.(out|log)$/i, "");
  const targets = buildOrbitalPlotTargets(analysis, selectedOrbital);
  const lines = [
    "# ORCA Workbench orbital plotting recipe",
    `# Source: ${sourceName}`,
    `# Orbital table: ${analysis.combined.orbitals[0] ? orbitalExportRow(analysis.combined.orbitals[0]).source_path : "not reported"}`,
    "# Guidance only: verify the source block, matching geometry and orbital basis in the sidecar.",
    "# ORCA operator convention: 0 for restricted/alpha; 1 for beta.",
    `orca_plot ${baseName}.gbw -i`,
    "# Menu values: plot type molecular orbitals; grid 80; output format 3D Gaussian cube."
  ];
  if (targets.length) {
    lines.push("# Suggested orbital targets from the current Workbench window:");
    for (const target of targets) {
      lines.push(`MO ${target.index}, operator ${target.operator}, ${target.reason} -> ${baseName}.mo${target.index}${target.suffix}.cube`);
    }
  } else {
    lines.push("# No HOMO/LUMO or fractional-orbital target was available in the parsed table.");
  }
  return lines.join("\n");
}

function buildOrbitalPlotTargets(analysis: ReturnType<typeof analyzeOrbitalSets>, selectedOrbital: OrbitalPoint | null = null) {
  const fractional = analysis.combined.orbitals
    .filter(isFractionalOrbital)
    .sort((a, b) => orbitalFractionalPriority(b) - orbitalFractionalPriority(a) || a.energy - b.energy || a.index - b.index)
    .slice(0, 4)
    .map((orbital) => ({ orbital, reason: `fractional occ ${formatNullableNumber(orbital.occupation, 3)}` }));
  const frontier = analysis.channels.flatMap((channel) => [
    channel.homo ? { orbital: channel.homo, reason: `${spinLabel(channel.spin)} HOMO` } : null,
    channel.lumo ? { orbital: channel.lumo, reason: `${spinLabel(channel.spin)} LUMO` } : null
  ].filter((item): item is { orbital: OrbitalPoint; reason: string } => item !== null));
  const candidates = [...(selectedOrbital ? [{ orbital: selectedOrbital, reason: "explicitly selected orbital" }] : []), ...(fractional.length ? fractional : frontier)];
  const seen = new Set<string>();
  const targets: Array<{ index: number; operator: number; suffix: string; reason: string }> = [];
  for (const candidate of candidates) {
    if (orbitalExportRow(candidate.orbital).printed_orbital_index === null) continue;
    const key = `${candidate.orbital.spin}:${candidate.orbital.index}`;
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    targets.push({
      index: candidate.orbital.index,
      operator: candidate.orbital.spin === "beta" ? 1 : 0,
      suffix: candidate.orbital.spin === "beta" ? "b" : candidate.orbital.spin === "alpha" ? "a" : "r",
      reason: candidate.reason
    });
    if (targets.length >= 6) {
      break;
    }
  }
  return targets;
}

function orbitalSurfaceFileInventory(job: WorkbenchJob | null) {
  const paths = job?.output_paths ?? [];
  const surfaceFiles = paths.filter((path) => /\.(cube|cub|plt)$/i.test(path));
  const orbitalSurfaceFiles = surfaceFiles.filter(isOrbitalSurfaceArtifact);
  const wavefunctionFiles = paths.filter((path) => /\.(gbw|molden|molden\.input|mkl|uno|uco|loc)$/i.test(path));
  const moldenFiles = paths.filter((path) => /\.(molden|molden\.input|mkl)$/i.test(path));
  return {
    surfaceFiles,
    orbitalSurfaceFiles,
    wavefunctionFiles,
    moldenFiles
  };
}

function orbitalOccupationInventory(orbitals: OrbitalPoint[]) {
  return orbitals.reduce((inventory, orbital) => {
    const occupationClass = orbitalOccupationClass(orbital.occupation, orbital.spin);
    inventory.total += 1;
    if (occupationClass === "doubly-occupied") {
      inventory.doubly += 1;
    } else if (occupationClass === "singly-occupied") {
      inventory.singly += 1;
    } else if (occupationClass === "fractional") {
      inventory.fractional += 1;
    } else if (occupationClass === "empty") {
      inventory.empty += 1;
    } else {
      inventory.unknown += 1;
    }
    return inventory;
  }, { total: 0, doubly: 0, singly: 0, fractional: 0, empty: 0, unknown: 0 });
}

function summarizeOrbitalElectrons(analysis: ReturnType<typeof analyzeOrbitalSets>) {
  const channelSums = analysis.channels.map((channel) => ({
    spin: channel.spin,
    sum: orbitalOccupationSum(channel.orbitals),
    missing: channel.orbitals.some((orbital) => orbital.occupation === null)
  }));
  if (channelSums.some((channel) => channel.sum === null)) {
    return { value: "N/A", detail: "occupation values unavailable", tone: "muted" as OrbitalDiagnosticTone };
  }
  const total = channelSums.reduce((sum, channel) => sum + (channel.sum ?? 0), 0);
  if (analysis.spinResolved) {
    const alpha = channelSums.find((channel) => channel.spin === "alpha")?.sum ?? 0;
    const beta = channelSums.find((channel) => channel.spin === "beta")?.sum ?? 0;
    return {
      value: `${total.toFixed(2)} e`,
      detail: `printed alpha ${alpha.toFixed(2)} / beta ${beta.toFixed(2)}; d ${Math.abs(alpha - beta).toFixed(2)}`,
      tone: "good" as OrbitalDiagnosticTone
    };
  }
  return {
    value: `${total.toFixed(2)} e`,
    detail: channelSums.some((channel) => channel.missing) ? "partial sum; occupations are missing" : analysis.incompleteSpin ? `selected ${channelSums[0].spin} channel only; not a total electron count` : "printed orbital table",
    tone: "good" as OrbitalDiagnosticTone
  };
}

function orbitalOccupationSum(orbitals: OrbitalPoint[]) {
  const values = orbitals.map((orbital) => orbital.occupation).filter((value): value is number => value !== null);
  return values.length ? values.reduce((sum, value) => sum + value, 0) : null;
}

function orbitalFractionalPriority(orbital: OrbitalPoint) {
  const occupation = orbital.occupation;
  if (occupation === null) {
    return 0;
  }
  const center = orbital.spin === "alpha" || orbital.spin === "beta" ? 0.5 : 1;
  return Math.max(0, 1 - Math.abs(occupation - center) / center);
}

function formatOrbitalBrief(orbital: OrbitalPoint | null, unit: EnergyUnit) {
  if (!orbital) {
    return "N/A";
  }
  const occupation = orbital.occupation !== null ? `, occ ${orbital.occupation.toFixed(3)}` : "";
  const irrep = orbital.irrep ? `, ${orbital.irrep}` : "";
  return `${orbital.label.startsWith("row ") ? orbital.label : `MO ${orbital.label}`} (${formatEnergyValue(orbital.energy, unit)}${occupation}${irrep})`;
}

function OrbitalMetricCards({ analysis, unit }: { analysis: ReturnType<typeof analyzeOrbitalSets>; unit: EnergyUnit }) {
  const primary = analysis.combined;
  const frontierCount = primary?.frontier.length ?? 0;
  const channelLabel = analysis.channels.map((channel) => spinLabel(channel.spin)).join(" / ") || "No channel";
  const formatEnergy = (value: number | null | undefined) => value === null || value === undefined ? "N/A" : formatEnergyValue(value, unit);
  const fractionalCount = primary?.fractionalCount ?? 0;
  const occupationSpan = primary?.occupationRange
    ? `${primary.occupationRange.min.toFixed(3)}-${primary.occupationRange.max.toFixed(3)}`
    : "N/A";
  return (
    <div className="orbital-metric-grid">
      <article className="metric-card">
        <span>{fractionalCount ? "Frontier / active limits" : "Frontier limits"}</span>
        <strong>{formatEnergy(primary?.homo?.energy)} / {formatEnergy(primary?.lumo?.energy)}</strong>
        <small>{fractionalCount ? "highest occupied-like / lowest empty-like" : "HOMO / LUMO"}</small>
      </article>
      <article className="metric-card">
        <span>{fractionalCount ? "Fractional occupations" : "HOMO-LUMO gap"}</span>
        {fractionalCount ? <strong>{fractionalCount}</strong> : <strong>{formatEnergy(primary?.gapEv)}</strong>}
        <small>{fractionalCount ? `NOON span ${occupationSpan}` : "Parser frontier separation"}</small>
      </article>
      <article className="metric-card">
        <span>{fractionalCount ? "Active window shown" : "Orbitals shown"}</span>
        <strong>{frontierCount}</strong>
        <small>{fractionalCount ? "Centered on fractional occupations" : "Current frontier window"}</small>
      </article>
      <article className="metric-card">
        <span>Spin channels</span>
        <strong>{analysis.channels.length}</strong>
        <small>{channelLabel}</small>
      </article>
    </div>
  );
}

function OrbitalOccupationLegend({ analysis }: { analysis: ReturnType<typeof analyzeOrbitalSets> }) {
  const fractionalCount = analysis.combined.fractionalCount;
  const classes = orbitalOccupationClasses(analysis);
  return (
    <div className="orbital-occupation-legend">
      {classes.has("doubly-occupied") && <span><i className="occupation-swatch doubly-occupied" /> near 2</span>}
      {classes.has("singly-occupied") && <span><i className="occupation-swatch singly-occupied" /> spin occ. 1</span>}
      {classes.has("fractional") && <span><i className="occupation-swatch fractional" /> fractional active</span>}
      {classes.has("empty") && <span><i className="occupation-swatch empty" /> empty</span>}
      <strong>{fractionalCount ? `${fractionalCount} fractional orbital(s)` : "Occupation classes"}</strong>
    </div>
  );
}

function shouldShowOrbitalOccupationLegend(analysis: ReturnType<typeof analyzeOrbitalSets>) {
  const classes = orbitalOccupationClasses(analysis);
  return analysis.combined.fractionalCount > 0 || classes.has("singly-occupied");
}

function orbitalOccupationClasses(analysis: ReturnType<typeof analyzeOrbitalSets>) {
  return new Set(analysis.channels.flatMap((channel) => channel.groups.map((group) => group.occupationClass)));
}

function OrbitalLadder({ analysis, unit, settings, selectedOrbital, onSelect }: {
  analysis: ReturnType<typeof analyzeOrbitalSets>; unit: EnergyUnit; settings: Record<string, unknown>;
  selectedOrbital: OrbitalPoint | null; onSelect: (orbital: OrbitalPoint) => void;
}) {
  const [hovered, setHovered] = useState<OrbitalGroup | null>(null);
  const visibleGroups = analysis.channels.flatMap((channel) => channel.groups);
  const visibleOrbitals = visibleGroups.flatMap((group) => group.orbitals);
  const visibleRange = compactOrbitalRangeLabel(visibleOrbitals);
  if (!visibleOrbitals.length) {
    return (
      <div className="primary-chart">
        <div className="empty-state small">
          No usable orbital energy rows were available for a frontier ladder. The raw orbital-like tables remain available in the table browser.
        </div>
        <div className="plot-readout">Showing 0 frontier orbital(s).</div>
      </div>
    );
  }
  const energies = visibleOrbitals.map((orbital) => toDisplayEnergy(orbital.energy, unit));
  const minEnergy = Math.min(...energies);
  const maxEnergy = Math.max(...energies);
  const padding = Math.max((maxEnergy - minEnergy) * 0.08, Math.abs(maxEnergy || minEnergy || 1) * 0.01);
  const yMin = minEnergy - padding;
  const yMax = maxEnergy + padding;
  const span = yMax - yMin || 1;
  const width = 1040;
  const height = 580;
  const pad = { left: 92, right: 62, top: 54, bottom: 52 };
  const yScale = (energyEv: number) => {
    const energy = toDisplayEnergy(energyEv, unit);
    return height - pad.bottom - ((energy - yMin) / span) * (height - pad.top - pad.bottom);
  };
  const channels = analysis.channels.length > 1
    ? analysis.channels.map((channel, index) => ({
        channel, center: pad.left + (width - pad.left - pad.right) * (index + 0.5) / analysis.channels.length,
        laneWidth: Math.min(275, (width - pad.left - pad.right) / analysis.channels.length * 0.7),
        side: index === 0 ? "left" as const : "right" as const
      }))
    : [
        { channel: analysis.channels[0], center: width * 0.52, laneWidth: 430, side: "both" as const }
      ];
  const ticks = Array.from({ length: 8 }, (_, index) => yMin + (index / 7) * span);
  return (
    <div className="primary-chart">
      <PlotExportMenu filename="orca-frontier-orbitals" data={analysis.channels.flatMap((channel) => channel.groups.flatMap((group) => group.orbitals.map((orbital) => ({
        ...orbitalExportRow(orbital), spin_channel: channel.spin, group_labels: group.labels.join(", "),
        group_energy_eV: group.meanEnergyEv, plotted_group_energy: toDisplayEnergy(group.meanEnergyEv, unit), plotted_energy_unit: unit
      }))))} settings={{ ...settings, energy_unit: unit, plotted_orbitals: visibleOrbitals.length, spin_resolved: analysis.spinResolved, width, height }} />
      <svg id="orbitalPlot" className="orbital-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Orbital energy ladder">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {ticks.map((tick) => {
          const y = height - pad.bottom - ((tick - yMin) / span) * (height - pad.top - pad.bottom);
          return (
            <g key={tick}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
              <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{tick.toFixed(ENERGY_UNITS[unit].decimals > 3 ? 2 : 1)}</text>
            </g>
          );
        })}
        {channels.map(({ channel, center, laneWidth, side }) => (
          <g key={channel.spin}>
            <text x={center} y={34} textAnchor="middle" className={`orbital-channel-label ${channel.spin}`}>
              {spinLabel(channel.spin)}
            </text>
            {buildOrbitalGroupLayout(channel, yScale, pad.top + 16, height - pad.bottom - 12).map(({ group, y, labelY, showLabel }) => (
                <OrbitalGroupMark
                  key={`${channel.spin}-${group.labels.join("-")}-${group.meanEnergyEv}`}
                  group={group}
                  channel={channel}
                  center={center}
                  laneWidth={laneWidth}
                  labelSide={side}
                  unit={unit}
                  y={y}
                  labelY={labelY}
                  showLabel={showLabel}
                  onHover={setHovered}
                  selected={Boolean(selectedOrbital && group.orbitals.some(orbital => sameOrbital(orbital, selectedOrbital)))}
                  onSelect={() => onSelect(group.orbitals.find(orbital => sameOrbital(orbital, selectedOrbital)) ?? group.orbitals[0])}
                />
              ))}
            {channel.fractionalCount === 0 && channel.homo && channel.lumo && channel.gapEv !== null
              && channel.frontier.some(orbital => sameOrbital(orbital, channel.homo))
              && channel.frontier.some(orbital => sameOrbital(orbital, channel.lumo)) && (
              <GapPointer
                x={center}
                yHomo={yScale(channel.homo.energy)}
                yLumo={yScale(channel.lumo.energy)}
                gapEv={channel.gapEv}
                unit={unit}
              />
            )}
          </g>
        ))}
        <text transform={`rotate(-90 ${22} ${height / 2})`} x={22} y={height / 2} textAnchor="middle" className="axis-title">energy / {ENERGY_UNITS[unit].label}</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `${hovered.labels.join(", ")}: ${formatEnergyValue(hovered.meanEnergyEv, unit)}, occ=${hovered.meanOccupation === null ? "unknown" : hovered.meanOccupation.toFixed(3)}, ${occupationClassLabel(hovered.occupationClass)}${hovered.irreps.length ? `, ${hovered.irreps.join("/")}` : ""}`
          : `Showing ${visibleOrbitals.length} ${analysis.combined.fractionalCount ? "active-space orbital(s)" : "frontier orbital(s)"}${visibleRange ? ` (${visibleRange})` : ""}. ${selectedOrbital ? `Window includes selected ${formatOrbitalBrief(selectedOrbital, unit)}.` : analysis.combined.fractionalCount ? "Window is centered on fractional occupations." : "Degenerate groups are collapsed when they share occupancy and energy within the selected tolerance."}`}
      </div>
    </div>
  );
}

function OrbitalGroupMark({
  group,
  channel,
  center,
  laneWidth,
  labelSide,
  unit,
  y,
  labelY,
  showLabel,
  onHover,
  selected,
  onSelect
}: {
  group: OrbitalGroup;
  channel: OrbitalSetAnalysis;
  center: number;
  laneWidth: number;
  labelSide: "left" | "right" | "both";
  unit: EnergyUnit;
  y: number;
  labelY: number;
  showLabel: boolean;
  onHover: (group: OrbitalGroup | null) => void;
  selected: boolean;
  onSelect: () => void;
}) {
  const isHomo = channel.homo ? group.orbitals.some((orbital) => sameOrbital(orbital, channel.homo)) : false;
  const isLumo = channel.lumo ? group.orbitals.some((orbital) => sameOrbital(orbital, channel.lumo)) : false;
  const frontier = isHomo || isLumo;
  const lineCount = Math.min(group.orbitals.length, 6);
  const segmentWidth = lineCount === 1 ? laneWidth : (laneWidth * 0.74) / lineCount;
  const gap = lineCount === 1 ? 0 : (laneWidth * 0.22) / Math.max(lineCount - 1, 1);
  const firstX = center - laneWidth / 2;
  const labels = compactOrbitalGroupLabel(group);
  const energyLabel = formatEnergyValue(group.meanEnergyEv, unit);
  const valueLabel = group.occupationClass === "fractional" && group.meanOccupation !== null
    ? `${energyLabel}, occ ${group.meanOccupation.toFixed(2)}`
    : energyLabel;
  const leaderOffset = Math.abs(labelY - y);
  return (
    <g
      className={`orbital-group ${frontier ? "frontier" : ""} ${selected ? "selected" : ""}`}
      role="button" tabIndex={0} aria-pressed={selected}
      aria-label={`Inspect ${group.labels.join(", ")} ${spinLabel(channel.spin)}`}
      onClick={onSelect}
      onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(); } }}
      onMouseEnter={() => onHover(group)}
      onMouseLeave={() => onHover(null)}
    >
      <rect x={firstX - 8} y={y - 9} width={laneWidth + 16} height={18} fill="transparent" stroke={selected ? "currentColor" : "none"} strokeWidth={1.5} rx={3} />
      {Array.from({ length: lineCount }, (_, index) => {
        const x1 = lineCount === 1 ? firstX : firstX + index * (segmentWidth + gap);
        const x2 = lineCount === 1 ? firstX + laneWidth : x1 + segmentWidth;
        return (
          <line
            key={`${labels}-${index}`}
            x1={x1}
            x2={x2}
            y1={y}
            y2={y}
            className={`orbital-level ${group.occupationClass} ${frontier ? "frontier" : ""}`}
          />
        );
      })}
      {showLabel && leaderOffset > 3 && (labelSide === "left" || labelSide === "both") && (
        <line x1={firstX - 3} x2={firstX - 24} y1={y} y2={labelY} className="orbital-label-leader" />
      )}
      {showLabel && leaderOffset > 3 && (labelSide === "right" || labelSide === "both") && (
        <line x1={firstX + laneWidth + 3} x2={firstX + laneWidth + 24} y1={y} y2={labelY} className="orbital-label-leader" />
      )}
      {showLabel && (labelSide === "left" || labelSide === "both") && (
        <text x={firstX - 10} y={labelY + 4} textAnchor="end" className={frontier ? "axis-label frontier-label orbital-label-text" : "axis-label orbital-label-text"}>
          {frontier && channel.fractionalCount === 0 ? `${isHomo ? "HOMO " : "LUMO "}${labels}` : labels}
        </text>
      )}
      {showLabel && (labelSide === "right" || labelSide === "both") && (
        <text x={firstX + laneWidth + 10} y={labelY + 4} textAnchor="start" className={frontier ? "axis-label frontier-label orbital-label-text" : "axis-label orbital-label-text"}>
          {labelSide === "both" ? valueLabel : labels}
        </text>
      )}
    </g>
  );
}

function GapPointer({ x, yHomo, yLumo, gapEv, unit }: { x: number; yHomo: number; yLumo: number; gapEv: number; unit: EnergyUnit }) {
  const textY = (yHomo + yLumo) / 2;
  return (
    <g className="gap-pointer">
      <line x1={x} x2={x} y1={yHomo - 5} y2={yLumo + 5} />
      <path d={`M ${x - 5} ${yHomo - 10} L ${x} ${yHomo - 1} L ${x + 5} ${yHomo - 10}`} />
      <path d={`M ${x - 5} ${yLumo + 10} L ${x} ${yLumo + 1} L ${x + 5} ${yLumo + 10}`} />
      <rect x={x - 68} y={textY - 14} width={136} height={28} rx={7} />
      <text x={x} y={textY + 4} textAnchor="middle">Gap {formatEnergyValue(gapEv, unit)}</text>
    </g>
  );
}

function ScalarBarChart({ points }: { points: NumericPoint[] }) {
  const [hovered, setHovered] = useState<NumericPoint | null>(null);
  if (!points.length) {
    return <div className="empty-state small">No scalar numeric fields are available for this property.</div>;
  }
  const maxAbs = Math.max(...points.map((point) => Math.abs(point.value)), 1);
  return (
    <div className="scalar-chart">
      {points.map((point) => (
        <button
          type="button"
          className={point.value < 0 ? "scalar-bar-row negative" : "scalar-bar-row"}
          key={point.path}
          onMouseEnter={() => setHovered(point)}
          onMouseLeave={() => setHovered(null)}
        >
          <span className="scalar-label">{point.label}</span>
          <span className="scalar-track">
            <span className="scalar-bar" style={{ width: `${Math.max(3, (Math.abs(point.value) / maxAbs) * 100)}%` }} />
          </span>
          <strong>{shortValue(point.value)}</strong>
        </button>
      ))}
      <div className="plot-readout">
        {hovered ? `${hovered.path}: ${shortValue(hovered.value)}` : "Hover a bar to inspect the exact parsed field."}
      </div>
    </div>
  );
}

function collectNumericPoints(value: unknown, path: string, points: NumericPoint[] = [], depth = 0) {
  if (points.length >= 100 || depth > 6) {
    return points;
  }
  const numeric = toNumber(value);
  if (numeric !== null) {
    points.push({
      label: compactPathLabel(path),
      path,
      value: numeric
    });
    return points;
  }
  if (Array.isArray(value)) {
    value.slice(0, 24).forEach((item, index) => {
      if (!isComplexValue(item)) {
        collectNumericPoints(item, `${path}[${index}]`, points, depth + 1);
      }
    });
    return points;
  }
  if (isPlainObject(value)) {
    for (const [key, nested] of Object.entries(value)) {
      if (Array.isArray(nested)) {
        continue;
      }
      collectNumericPoints(nested, `${path}.${key}`, points, depth + 1);
    }
  }
  return points;
}

function analyzeOrbitalSets(orbitals: OrbitalPoint[], windowSize: number, occupationCutoff: number, degeneracyToleranceEv: number, selectedId: string | null = null) {
  const channels = orbitalChannelGroups(orbitals).map(channel => buildOrbitalSetAnalysis(channel.spin, channel.orbitals, windowSize, occupationCutoff, degeneracyToleranceEv, selectedId));
  const spinResolved = channels.some(channel => channel.spin === "alpha") && channels.some(channel => channel.spin === "beta");
  const incompleteSpin = channels.length === 1 && channels[0].spin !== "restricted";
  const unknownOccupationCount = orbitals.filter(orbital => orbital.occupation === null).length;
  const channelFrontiers = channels.flatMap(channel => [channel.homo, channel.lumo].filter((orbital): orbital is OrbitalPoint => orbital !== null));
  const globalHomo = channelFrontiers.filter(orbital => orbitalOccupationStatus(orbital, occupationCutoff) === "occupied").sort((a, b) => b.energy - a.energy)[0] ?? null;
  const globalLumo = channelFrontiers.filter(orbital => orbitalOccupationStatus(orbital, occupationCutoff) === "unoccupied").sort((a, b) => a.energy - b.energy)[0] ?? null;
  const occupationRange = orbitalOccupationRange(orbitals);
  const combined = {
    spin: "combined" as const,
    orbitals,
    frontier: channels.flatMap(channel => channel.frontier),
    groups: [],
    homo: unknownOccupationCount ? null : globalHomo,
    lumo: unknownOccupationCount ? null : globalLumo,
    gapEv: !unknownOccupationCount && globalHomo && globalLumo ? globalLumo.energy - globalHomo.energy : null,
    fractionalCount: orbitals.filter(isFractionalOrbital).length,
    occupationRange
  };
  return { channels, combined, spinResolved, incompleteSpin, unknownOccupationCount };
}

function buildOrbitalSetAnalysis(
  spin: SpinChannel,
  orbitals: OrbitalPoint[],
  windowSize: number,
  occupationCutoff: number,
  degeneracyToleranceEv: number,
  selectedId: string | null = null
): OrbitalSetAnalysis {
  const sorted = [...orbitals].sort((a, b) => a.energy - b.energy || a.index - b.index);
  const { homoPosition, lumoPosition } = orbitalFrontierPositions(sorted, occupationCutoff);
  const selectedPosition = selectedId ? sorted.findIndex(orbital => orbitalPointIdentity(orbital) === selectedId) : -1;
  const fractionalPositions = sorted
    .map((orbital, index) => isFractionalOrbital(orbital) ? index : -1)
    .filter((index) => index >= 0);
  const homo = homoPosition === null ? null : sorted[homoPosition] ?? null;
  const lumo = lumoPosition < 0 ? null : sorted[lumoPosition] ?? null;
  const center = fractionalPositions.length
    ? Math.round((fractionalPositions[0] + fractionalPositions[fractionalPositions.length - 1]) / 2)
    : homoPosition ?? Math.max(0, Math.floor(sorted.length / 2));
  const start = selectedPosition >= 0 ? Math.max(0, selectedPosition - windowSize + 1) : fractionalPositions.length
    ? Math.max(0, fractionalPositions[0] - windowSize)
    : Math.max(0, center - windowSize + 1);
  const end = selectedPosition >= 0 ? Math.min(sorted.length, selectedPosition + windowSize + 1) : fractionalPositions.length
    ? Math.min(sorted.length, fractionalPositions[fractionalPositions.length - 1] + windowSize + 1)
    : Math.min(sorted.length, (lumoPosition >= 0 ? lumoPosition : center) + windowSize);
  const frontier = sorted.slice(start, end);
  return {
    spin,
    orbitals: sorted,
    frontier,
    groups: groupDegenerateOrbitals(frontier, degeneracyToleranceEv, occupationCutoff),
    homo,
    lumo,
    gapEv: homo && lumo ? lumo.energy - homo.energy : null,
    fractionalCount: sorted.filter(isFractionalOrbital).length,
    occupationRange: orbitalOccupationRange(sorted)
  };
}

function groupDegenerateOrbitals(orbitals: OrbitalPoint[], toleranceEv: number, occupationCutoff: number): OrbitalGroup[] {
  const sorted = [...orbitals].sort((a, b) => a.energy - b.energy || a.index - b.index);
  if (!sorted.length) {
    return [];
  }
  const groups: OrbitalGroup[] = [];
  let current: OrbitalPoint[] = [sorted[0]];
  for (const orbital of sorted.slice(1)) {
    const meanEnergy = current.reduce((total, item) => total + item.energy, 0) / current.length;
    const sameOccupationClass = orbitalOccupationClass(orbital.occupation, orbital.spin) === orbitalOccupationClass(current[0].occupation, current[0].spin);
    const occupationDelta = orbital.occupation !== null && current[0].occupation !== null
      ? Math.abs(orbital.occupation - current[0].occupation)
      : 0;
    if (sameOccupationClass && occupationDelta <= 0.08 && Math.abs(orbital.energy - meanEnergy) <= toleranceEv) {
      current.push(orbital);
    } else {
      groups.push(makeOrbitalGroup(current, occupationCutoff));
      current = [orbital];
    }
  }
  groups.push(makeOrbitalGroup(current, occupationCutoff));
  return groups;
}

function buildOrbitalGroupLayout(
  channel: OrbitalSetAnalysis,
  yScale: (energyEv: number) => number,
  labelTop: number,
  labelBottom: number
) {
  const points = channel.groups.map((group, index) => {
    const y = yScale(group.meanEnergyEv);
    const frontier =
      (channel.homo ? group.orbitals.some((orbital) => sameOrbital(orbital, channel.homo)) : false) ||
      (channel.lumo ? group.orbitals.some((orbital) => sameOrbital(orbital, channel.lumo)) : false);
    return { group, y, labelY: y, index, frontier, showLabel: false };
  });
  if (!points.length) {
    return points;
  }
  const sortedByScreenY = [...points].sort((a, b) => a.y - b.y || a.index - b.index);
  const availableHeight = Math.max(labelBottom - labelTop, ORBITAL_LABEL_MIN_GAP);
  const maxLabels = Math.max(2, Math.floor(availableHeight / ORBITAL_LABEL_MIN_GAP) + 1);
  if (points.length <= Math.min(12, maxLabels)) {
    for (const point of sortedByScreenY) {
      point.showLabel = true;
    }
  } else {
    const selected = new Set<number>();
    for (const point of sortedByScreenY) {
      if (point.frontier) {
        selected.add(point.index);
      }
    }
    let lastCandidateY = Number.NEGATIVE_INFINITY;
    for (const point of sortedByScreenY) {
      if (selected.size >= maxLabels) {
        break;
      }
      if (point.frontier) {
        lastCandidateY = point.y;
        continue;
      }
      if (point.y - lastCandidateY >= ORBITAL_LABEL_MIN_GAP * 1.7) {
        selected.add(point.index);
        lastCandidateY = point.y;
      }
    }
    if (selected.size < Math.min(maxLabels, points.length)) {
      for (const point of sortedByScreenY) {
        if (selected.size >= Math.min(maxLabels, points.length)) {
          break;
        }
        selected.add(point.index);
      }
    }
    for (const point of points) {
      point.showLabel = selected.has(point.index);
    }
  }
  distributeOrbitalLabels(sortedByScreenY.filter((point) => point.showLabel), labelTop, labelBottom);
  return points;
}

function distributeOrbitalLabels<T extends { y: number; labelY: number }>(labels: T[], labelTop: number, labelBottom: number) {
  if (!labels.length) {
    return;
  }
  const sorted = labels.sort((a, b) => a.y - b.y);
  const requiredHeight = (sorted.length - 1) * ORBITAL_LABEL_MIN_GAP;
  const availableHeight = labelBottom - labelTop;
  const gap = requiredHeight > availableHeight && sorted.length > 1
    ? Math.max(14, availableHeight / (sorted.length - 1))
    : ORBITAL_LABEL_MIN_GAP;

  for (let index = 0; index < sorted.length; index += 1) {
    const desired = clamp(sorted[index].y, labelTop, labelBottom);
    sorted[index].labelY = index === 0 ? desired : Math.max(desired, sorted[index - 1].labelY + gap);
  }

  const overflow = sorted[sorted.length - 1].labelY - labelBottom;
  if (overflow > 0) {
    for (const label of sorted) {
      label.labelY -= overflow;
    }
  }

  for (let index = 0; index < sorted.length; index += 1) {
    const lowerBound = labelTop + index * gap;
    sorted[index].labelY = Math.max(sorted[index].labelY, lowerBound);
  }
}

function makeOrbitalGroup(orbitals: OrbitalPoint[], occupationCutoff: number): OrbitalGroup {
  const occupations = orbitals.map((orbital) => orbital.occupation).filter((value): value is number => value !== null);
  const meanOccupation = occupations.length ? occupations.reduce((sum, value) => sum + value, 0) / occupations.length : null;
  return {
    orbitals,
    meanEnergyEv: orbitals.reduce((total, orbital) => total + orbital.energy, 0) / orbitals.length,
    meanOccupation,
    occupied: isOccupiedOrbital(orbitals[0], occupationCutoff),
    occupationClass: orbitalOccupationClass(meanOccupation, orbitals[0]?.spin ?? "restricted"),
    labels: orbitals.map((orbital) => orbital.label),
    irreps: Array.from(new Set(orbitals.map((orbital) => orbital.irrep).filter((irrep): irrep is string => Boolean(irrep))))
  };
}

function orbitalOccupationRange(orbitals: OrbitalPoint[]) {
  const occupations = orbitals.map((orbital) => orbital.occupation).filter((value): value is number => value !== null);
  if (!occupations.length) {
    return null;
  }
  return {
    min: Math.min(...occupations),
    max: Math.max(...occupations)
  };
}

function isFractionalOrbital(orbital: Pick<OrbitalPoint, "occupation" | "spin">) {
  const occupation = orbital.occupation;
  if (occupation === null || occupation <= 0.02) {
    return false;
  }
  if (orbital.spin === "alpha" || orbital.spin === "beta") {
    return occupation < 0.98;
  }
  return occupation < 1.98;
}

function orbitalOccupationClass(occupation: number | null, spin: SpinChannel = "restricted"): OrbitalGroup["occupationClass"] {
  if (occupation === null) {
    return "unknown";
  }
  if (occupation <= 0.02) {
    return "empty";
  }
  if (spin === "alpha" || spin === "beta") {
    if (occupation >= 0.98) {
      return "singly-occupied";
    }
    return "fractional";
  }
  if (occupation >= 1.98) {
    return "doubly-occupied";
  }
  return "fractional";
}

function occupationClassLabel(occupationClass: OrbitalGroup["occupationClass"]) {
  if (occupationClass === "doubly-occupied") {
    return "near-doubly occupied";
  }
  if (occupationClass === "singly-occupied") {
    return "near-singly occupied";
  }
  if (occupationClass === "fractional") {
    return "fractional active";
  }
  if (occupationClass === "empty") {
    return "empty";
  }
  return "unknown occupation";
}

function isOccupiedOrbital(orbital: OrbitalPoint, occupationCutoff: number) {
  return orbitalOccupationStatus(orbital, occupationCutoff) === "occupied";
}

function sameOrbital(left: OrbitalPoint, right: OrbitalPoint | null) {
  return Boolean(right && orbitalPointIdentity(left) === orbitalPointIdentity(right));
}

function compactOrbitalGroupLabel(group: OrbitalGroup) {
  const indices = group.orbitals.map((orbital) => orbital.index).sort((a, b) => a - b);
  const first = indices[0];
  const last = indices[indices.length - 1];
  const base = indices.length === 1 || first === last ? `MO ${first}` : `MO ${first}-${last}`;
  const irrep = group.irreps.length ? ` (${group.irreps.join("/")})` : "";
  const count = group.orbitals.length > 1 ? ` x${group.orbitals.length}` : "";
  return `${base}${irrep}${count}`;
}

function compactOrbitalRangeLabel(orbitals: OrbitalPoint[]) {
  if (!orbitals.length) {
    return "";
  }
  const spinResolved = orbitals.some((orbital) => orbital.spin === "alpha") && orbitals.some((orbital) => orbital.spin === "beta");
  if (spinResolved) {
    return ["alpha", "beta"].map((spin) => {
      const indices = orbitals.filter((orbital) => orbital.spin === spin).map((orbital) => orbital.index).sort((a, b) => a - b);
      if (!indices.length) {
        return "";
      }
      return `${spin === "alpha" ? "alpha" : "beta"} MO ${indices[0]}-${indices[indices.length - 1]}`;
    }).filter(Boolean).join("; ");
  }
  const indices = orbitals.map((orbital) => orbital.index).sort((a, b) => a - b);
  return `MO ${indices[0]}-${indices[indices.length - 1]}`;
}

function spinLabel(spin: SpinChannel | "combined") {
  if (spin === "alpha") {
    return "Alpha spin";
  }
  if (spin === "beta") {
    return "Beta spin";
  }
  return "Restricted orbitals";
}

function parseOrbitalWindowInput(value: string) {
  return clamp(Math.round(parseFiniteNumberInput(value, DEFAULT_ORBITAL_WINDOW)), MIN_ORBITAL_WINDOW, MAX_ORBITAL_WINDOW);
}

function isComplexValue(value: unknown) {
  return Array.isArray(value) || isPlainObject(value);
}
