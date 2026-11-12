import { Fragment, useEffect, useMemo, useState } from "react";
import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { DeferredDetails, DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { PlotExportMenu } from "./PlotExportMenu";
import { CasscfAveragingPanel, CasscfPopulationInspector, CasscfStatesInspector } from "./CasscfScientistPanels";
import { buildCasscfScientificStates, casscfAveragingRows, casscfConvergenceLabel, casscfRootIdentity, casscfScalarRows, casscfTable } from "./casscfWorkflowModel";
import {
  compactTableTitle,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  isExcitedStateTable,
  isMultiReferenceTable
} from "../workbenchModules/moduleSelectors";
import { getCasscfAnalysisObject } from "../workbenchModules/propertyFields";
import type { TableDataset } from "../workbenchModules/types";
import { HARTREE_TO_EV } from "../workbenchDomain";
import type {
  CasscfClaimRouteMatrixManifest,
  CasscfClaimRouteRow,
  CasscfGateRow,
  CasscfGateTone,
  CasscfInterpretationGate,
  CasscfProtocolRow,
  CasscfReportProtocolManifest
} from "../workbenchDomain";
export function MultiReferenceWorkspace({
  tables,
  properties,
  visibleKeys
}: {
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
}) {
  const stateTables = useMemo(() => tables.filter((table) => isMultiReferenceTable(table) && isExcitedStateTable(table)), [tables]);
  const casscf = getCasscfAnalysisObject(properties);
  const [activeId, setActiveId] = useState("");
  const [task, setTask] = useState("states");
  const activeTable = stateTables.find((table) => table.id === activeId) ?? stateTables[0] ?? null;
  const hasSpinOrbit = Boolean(getArray(getRecord(casscf?.relativistic).qdpt_blocks).length);
  const tasks = [{ id: "states", label: "States" }, { id: "active", label: "Active space" },
    { id: "convergence", label: "Convergence" }, { id: "populations", label: "Populations" },
    ...(hasSpinOrbit ? [{ id: "spin", label: "Spin-orbit" }] : [])];
  const activeTask = tasks.some((item) => item.id === task) ? task : "states";
  const activeOrbitals = useMemo(() => activeTask === "active" && casscf ? buildCasscfActiveOrbitals(casscf) : [], [activeTask, casscf]);

  useEffect(() => {
    if (stateTables.length && !stateTables.some((table) => table.id === activeId)) {
      setActiveId(stateTables[0].id);
    }
  }, [activeId, stateTables]);

  if (!activeTable && !casscf) {
    return (
      <DomainEmpty
        title="No multireference state table was detected"
        body="The CASSCF/NEVPT2 domain is present, but no energy-ladder table was found in the selected properties."
        fallback={properties ? <DomainWorkspace view="multireference" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  return (
    <div className="domain-visual-workspace multireference-workspace">
      {casscf && <>
        <div className="scientific-context casscf-workspace-context">
          <strong>{String(getRecord(casscf.summary).method_label ?? "CASSCF / NEVPT2")}</strong>
          <span> · CAS({String(getRecord(casscf.summary).active_electrons ?? getRecord(casscf.input).nel ?? "?")}, {String(getRecord(casscf.summary).active_orbitals ?? getRecord(casscf.input).norb ?? "?")})</span>
          <span> · {getArray(casscf.state_blocks).length} printed block(s) · {casscfConvergenceLabel(casscf)}</span>
        </div>
        <div className="scientific-tabs" role="tablist" aria-label="CASSCF scientific tasks">
          {tasks.map((item, index) => <button key={item.id} type="button" role="tab" id={`casscf-tab-${item.id}`}
            aria-selected={activeTask === item.id} aria-controls={`casscf-task-${item.id}`} tabIndex={activeTask === item.id ? 0 : -1}
            onClick={() => setTask(item.id)} onKeyDown={(event) => {
              if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
              event.preventDefault();
              const next = event.key === "Home" ? 0 : event.key === "End" ? tasks.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + tasks.length) % tasks.length;
              setTask(tasks[next].id);
              (event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>("button")[next])?.focus();
            }}>{item.label}</button>)}
        </div>
        <section role="tabpanel" id={`casscf-task-${activeTask}`} aria-labelledby={`casscf-tab-${activeTask}`}>
          {activeTask === "states" && <>
            <CasscfStatesInspector casscf={casscf} />
            <DeferredDetails className="scientific-context" summary={<summary>Compare CASSCF and NEVPT2 excitation energies</summary>}>
              <CasscfNevpt2Panel casscf={casscf} />
            </DeferredDetails>
          </>}
          {activeTask === "active" && <>
            <CasscfActiveSpacePanel casscf={casscf} activeOrbitals={activeOrbitals} />
            <CasscfAveragingPanel casscf={casscf} />
            <TablePreview table={casscfTable("active-orbitals", "Complete active-orbital roster", activeOrbitals.map((orbital) => ({
              orbital: orbital.index, active: orbital.active, energy_Eh: orbital.energyEh, occupation: orbital.occupation,
              composition: orbital.composition, contribution_count: orbital.contributions.length
            })))} maxRows={15} />
            <details className="scientific-context"><summary>All printed atom/AO contributions</summary>
              <TablePreview table={casscfTable("orbital-contributions", "Active-orbital contributions", activeOrbitals.flatMap((orbital) => orbital.contributions.map((contribution) => ({ orbital: orbital.index, ...contribution }))))} maxRows={15} />
            </details>
            {getArray(getRecord(getRecord(casscf.nevpt2).qd_nevpt2).state_specific_natural_orbitals).length > 0 && <details className="scientific-context"><summary>QD-NEVPT2 state-specific natural occupations</summary>
              <p>These corrected state-specific occupations are separate from the CASSCF occupations shown above.</p>
              <TablePreview table={casscfTable("qd-natural-orbitals", "Corrected state-specific natural occupations", getArray(getRecord(getRecord(casscf.nevpt2).qd_nevpt2).state_specific_natural_orbitals).filter(isPlainObject).flatMap((row) => getArray(row.natural_occupations).map((occupation, index) => ({ block: row.block_index, multiplicity: row.multiplicity, root: row.root, active_orbital_position: index, occupation, file: row.file }))))} maxRows={15} />
            </details>}
          </>}
          {activeTask === "convergence" && <>
            <p className="scientific-context">{casscfConvergenceLabel(casscf)}. A missing convergence phrase does not establish an explicit failure.</p>
            <CasscfConvergencePanel casscf={casscf} />
            <TablePreview table={casscfTable("macro-iterations", "Complete macro-iteration history", getArray(getRecord(casscf.convergence).macro_iterations).filter(isPlainObject).map((row) => ({ ...row, phase: row.phase ?? (row.final_printing_iteration ? "final_printing" : "optimization") })))} maxRows={15} />
            <details className="scientific-context"><summary>Optimization / CI settings and thresholds</summary><TablePreview table={casscfTable("convergence-settings", "Retained convergence settings", casscfScalarRows({ orbital_improvement: casscf.orbital_improvement, scf_settings: casscf.scf_settings, ci_step: casscf.ci_step }))} maxRows={15} /></details>
          </>}
          {activeTask === "populations" && <CasscfPopulationInspector casscf={casscf} />}
          {activeTask === "spin" && <CasscfRelativisticPanel casscf={casscf} />}
        </section>
      </>}
      {activeTask === "states" && activeTable && (
        <DeferredDetails className="scientific-context" open={!casscf} summary={<summary>Additional parsed state tables · {stateTables.length}</summary>}>
          <CasscfParsedStateTables tables={stateTables} activeTable={activeTable} onSelect={setActiveId} />
        </DeferredDetails>
      )}
      <ModuleAuditDrawer
        title="CASSCF/NEVPT2 method notes and exports"
        summary="Method qualifications, supporting data, and export settings."
        defer
      >
        {casscf && <CasscfAuditPanels casscf={casscf} stateTables={stateTables} />}
      </ModuleAuditDrawer>
    </div>
  );
}

function CasscfParsedStateTables({ tables, activeTable, onSelect }: {
  tables: TableDataset[];
  activeTable: TableDataset;
  onSelect: (id: string) => void;
}) {
  return <>
    <div className="canvas-toolbar">
      <div>
        <p className="eyebrow">CASSCF / NEVPT2 state ladder</p>
        <h3>{activeTable.title}</h3>
      </div>
      <select value={activeTable.id} title={activeTable.title} onChange={(event) => onSelect(event.target.value)}>
        {tables.map((table) => <option key={table.id} value={table.id}>{compactTableTitle(table.title)}</option>)}
      </select>
    </div>
    <TablePreview table={activeTable} maxRows={10} />
  </>;
}

function CasscfAuditPanels({ casscf, stateTables }: { casscf: Record<string, unknown>; stateTables: TableDataset[] }) {
  const { gate, claimRows, protocolRows, manifest } = useMemo(() => {
    const orbitals = buildCasscfActiveOrbitals(casscf);
    const gate = buildCasscfInterpretationGate(casscf, orbitals, stateTables);
    const claimRows = buildCasscfClaimRouteRows(casscf, orbitals, stateTables, gate);
    const protocolRows = buildCasscfProtocolRows(casscf, orbitals, stateTables, gate);
    const manifest = buildCasscfReportProtocolManifest(casscf, orbitals, stateTables, gate, protocolRows, claimRows);
    return { gate, claimRows, protocolRows, manifest };
  }, [casscf, stateTables]);
  return <>
    <CasscfInterpretationGatePanel gate={gate} />
    <CasscfClaimRouteMatrixPanel rows={claimRows} manifest={manifest.claimRouteMatrix} />
    <CasscfReportProtocolPanel rows={protocolRows} manifest={manifest} />
  </>;
}

function CasscfInterpretationGatePanel({ gate }: { gate: CasscfInterpretationGate }) {
  return (
    <section className={`casscf-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Multireference interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Active-space definition, NOON evidence, root character, NEVPT2, QDPT, and density provenance stay together.</span>
      </div>
      <div className="casscf-gate-summary-grid">
        <article className={`casscf-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="casscf-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="casscf-gate-card warn">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="casscf-gate-evidence-grid" aria-label="CASSCF multireference evidence">
        {gate.evidence.map((row) => (
          <div className={`casscf-gate-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="casscf-gate-report-grid" aria-label="CASSCF reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`casscf-gate-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function CasscfClaimRouteMatrixPanel({
  rows,
  manifest
}: {
  rows: CasscfClaimRouteRow[];
  manifest: CasscfClaimRouteMatrixManifest;
}) {
  return (
    <section className="casscf-route-panel" aria-label="CASSCF claim-route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">CASSCF claim-route matrix</p>
          <h3>Route active-space, root, NEVPT2, QD, and density language</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-casscf-claim-route-matrix.json", "application/json", JSON.stringify(manifest, null, 2))}
        >
          Export CASSCF claim routes
        </button>
      </div>
      <p className="quiet-text">
        Active-space, NOON, root-character, NEVPT2, QD-NEVPT2, QDPT/SOC, and density-pass claims are different scientific routes; ORCA Parser remains the authority for parsed evidence.
      </p>
      <div className="casscf-route-grid">
        {rows.map((row) => (
          <article className={`casscf-route-row ${row.status}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.currentEvidence}</strong>
            <small><b>Required:</b> {row.requiredEvidence}</small>
            <em><b>Allowed:</b> {row.allowedLanguage}</em>
            <i><b>Forbidden:</b> {row.forbiddenLanguage}</i>
            <code>{row.handoff}</code>
          </article>
        ))}
      </div>
    </section>
  );
}

function CasscfReportProtocolPanel({
  rows,
  manifest
}: {
  rows: CasscfProtocolRow[];
  manifest: CasscfReportProtocolManifest;
}) {
  return (
    <section className={`casscf-protocol-panel ${manifest.interpretationGate.evidence.some((row) => row.tone === "warn") ? "warn" : "good"}`} aria-label="CASSCF report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">CASSCF report protocol</p>
          <h3>{manifest.activeSpace.casLabel} | active-space hypothesis record</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-casscf-report-protocol.json", "application/json", JSON.stringify(manifest, null, 2))}
        >
          Export CASSCF protocol
        </button>
      </div>
      <p className="quiet-text">
        CASSCF/NEVPT2 interpretation is only report-ready when the active-space hypothesis, NOONs, root/state model, convergence, dynamic-correlation correction, and QDPT/SOC scope remain attached.
      </p>
      <div className="casscf-protocol-grid">
        {rows.map((row) => (
          <article className={`casscf-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function CasscfActiveSpacePanel({
  casscf,
  activeOrbitals
}: {
  casscf: Record<string, unknown>;
  activeOrbitals: CasscfActiveOrbital[];
}) {
  const summary = getRecord(casscf.summary);
  const activeRange = getRecord(summary.active_orbital_range);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const convergence = getRecord(casscf.convergence);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qdNevpt2 = getRecord(nevpt2.qd_nevpt2);
  const stateBlocks = getArray(casscf.state_blocks);
  const multiplicities = getArray(summary.multiplicities).map(String).join(", ");
  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const rangeLabel = rangeFirst !== null && rangeLast !== null
    ? `${rangeFirst}-${rangeLast}`
    : "unknown";
  const final = getRecord(convergence.final);
  const converged = summary.converged;

  return (
    <section className="casscf-active-space">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">CASSCF active space</p>
          <h3>{nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "Active-space summary"}</h3>
        </div>
        <span className="quiet-text">Dedicated CASSCF view: active range, occupations, dominant configurations, and PT2 context.</span>
      </div>
      <div className="casscf-summary-grid">
        <article className="metric-card active-space-card">
          <span>Active orbitals</span>
          <strong>{rangeLabel}</strong>
          <small>{norb !== null ? `${norb} orbital(s)` : "from CASSCF summary"}</small>
        </article>
        <article className="metric-card active-space-card">
          <span>Active electrons</span>
          <strong>{nel ?? "N/A"}</strong>
          <small>{nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "not reported"}</small>
        </article>
        <article className="metric-card active-space-card">
          <span>State blocks</span>
          <strong>{stateBlocks.length || shortValue(summary.state_block_count)}</strong>
          <small>{multiplicities ? `multiplicity ${multiplicities}` : "multiplicities unknown"}</small>
        </article>
        <article className="metric-card active-space-card">
          <span>Convergence</span>
          <strong>{casscfConvergenceLabel(casscf)}</strong>
          <small>{formatNumber(summary.final_gradient_norm ?? final.gradient_norm, 4, " grad")}</small>
        </article>
        <article className="metric-card active-space-card">
          <span>PT2</span>
          <strong>{summary.pt2_method ? String(summary.pt2_method) : getArray(nevpt2.state_results).length ? "NEVPT2" : "N/A"}</strong>
          <small>{getArray(qdNevpt2.state_results).length ? "QD-NEVPT2 present" : "No QD correction detected"}</small>
        </article>
      </div>
      {activeOrbitals.some((orbital) => orbital.active) && (
        <CasscfActiveSpaceDiagnostics activeOrbitals={activeOrbitals} nel={nel} norb={norb} />
      )}
      {activeOrbitals.length ? (
        <CasscfActiveOrbitalChart orbitals={activeOrbitals} rangeFirst={rangeFirst} rangeLast={rangeLast} />
      ) : (
        <div className="empty-state small">No active-orbital energies or occupations were exposed in the selected properties.</div>
      )}
      {activeOrbitals.length > 0 && <CasscfCompositionHeatmap orbitals={activeOrbitals} />}
    </section>
  );
}

type CasscfMacroPoint = {
  iteration: number;
  energyEh: number | null;
  relEnergyMilliEh: number | null;
  deltaEnergyMicroEh: number | null;
  gradientNorm: number | null;
  maxGradient: number | null;
  gapExtAct: number | null;
  gapActInt: number | null;
  occupationSpread: number | null;
  rotationLabel: string;
  orbitalUpdate: string;
  densityStatus: string;
  phase: string;
};

function CasscfConvergencePanel({ casscf }: { casscf: Record<string, unknown> }) {
  const points = useMemo(() => buildCasscfMacroPoints(casscf), [casscf]);
  const [hovered, setHovered] = useState<CasscfMacroPoint | null>(null);
  if (!points.length) {
    return <DomainEmpty title="No macro-iteration history was retained" body="The convergence status and retained optimization settings are shown separately." />;
  }
  const finalPoint = points[points.length - 1];
  const width = 1040;
  const height = 330;
  const pad = { left: 72, right: 38, top: 34, bottom: 58 };
  const xMin = Math.min(...points.map((point) => point.iteration));
  const xMax = Math.max(...points.map((point) => point.iteration));
  const xSpan = xMax - xMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const energyValues = points.map((point) => point.relEnergyMilliEh).filter((value): value is number => value !== null);
  const eMin = Math.min(...energyValues, 0);
  const eMax = Math.max(...energyValues, 1);
  const eSpan = eMax - eMin || 1;
  const yScaleEnergy = (value: number | null) => height - pad.bottom - (((value ?? eMin) - eMin) / eSpan) * (height - pad.top - pad.bottom);
  const maxGradient = Math.max(...points.map((point) => point.gradientNorm ?? 0), 0);
  const energyPolyline = points
    .filter((point) => point.relEnergyMilliEh !== null)
    .map((point) => `${xScale(point.iteration)},${yScaleEnergy(point.relEnergyMilliEh)}`)
    .join(" ");
  const barWidth = Math.max(8, Math.min(34, (width - pad.left - pad.right) / points.length * 0.42));

  return (
    <section className="casscf-detail-panel casscf-convergence-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Orbital optimization</p>
          <h3>Macro-iteration convergence</h3>
        </div>
        <span className="quiet-text">Energy settling, orbital-gradient collapse, active-space gaps, and update diagnostics.</span>
      </div>
      <div className="casscf-summary-grid compact">
        <article className="metric-card">
          <span>Macro iterations</span>
          <strong>{points.length}</strong>
          <small>last printed cycle {finalPoint.iteration}</small>
        </article>
        <article className="metric-card">
          <span>Last printed gradient</span>
          <strong>{formatNumber(finalPoint.gradientNorm, 4, "")}</strong>
          <small>max {formatNumber(finalPoint.maxGradient, 4, "")}</small>
        </article>
        <article className="metric-card">
          <span>Last printed energy</span>
          <strong>{formatNumber(finalPoint.energyEh, 6, " Eh")}</strong>
          <small>{formatNumber(finalPoint.deltaEnergyMicroEh, 2, " microEh step")}</small>
        </article>
        <article className="metric-card">
          <span>Active gaps</span>
          <strong>{formatNumber(finalPoint.gapExtAct, 3, " Eh")}</strong>
          <small>act-int {formatNumber(finalPoint.gapActInt, 3, " Eh")}</small>
        </article>
        <article className="metric-card">
          <span>Occupation spread</span>
          <strong>{formatNumber(finalPoint.occupationSpread, 3, "")}</strong>
          <small>{finalPoint.rotationLabel ? `rotation ${finalPoint.rotationLabel}` : "rotation not reported"}</small>
        </article>
      </div>
      <div className="primary-chart casscf-convergence-chart">
        <PlotExportMenu filename="casscf-convergence" data={points.map((point) => ({ ...point, gradient_normalized: point.gradientNorm !== null && maxGradient > 0 ? point.gradientNorm / maxGradient : null }))}
          settings={{ energy_reference: "last macro iteration with a printed energy", energy_unit: "mEh", gradient_scale: "normalized to maximum printed gradient", maximum_gradient: maxGradient, status: casscfConvergenceLabel(casscf), phases: "final printing distinguished in data" }} />
        <svg className="casscf-convergence-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="CASSCF macro iteration convergence">
          <rect x="0" y="0" width={width} height={height} className="chart-bg" />
          <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const value = eMin + fraction * eSpan;
            const y = yScaleEnergy(value);
            return (
              <g key={fraction}>
                <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
                <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{value.toFixed(2)}</text>
              </g>
            );
          })}
          {points.map((point) => {
            const x = xScale(point.iteration);
            const barHeight = maxGradient > 0 ? ((point.gradientNorm ?? 0) / maxGradient) * (height - pad.top - pad.bottom) : 0;
            return (
              <g key={`grad-${point.iteration}`} onMouseEnter={() => setHovered(point)} onMouseLeave={() => setHovered(null)}>
                <rect x={x - barWidth / 2} y={height - pad.bottom - barHeight} width={barWidth} height={barHeight} rx={4} className="casscf-gradient-bar" />
              </g>
            );
          })}
          <polyline points={energyPolyline} className="casscf-energy-line" fill="none" />
          {points.filter((point) => point.relEnergyMilliEh !== null).map((point) => {
            const x = xScale(point.iteration);
            const y = yScaleEnergy(point.relEnergyMilliEh);
            return (
              <circle key={`energy-${point.iteration}`} cx={x} cy={y} r={point.phase === "final_printing" ? 8 : 5} className="casscf-energy-dot" onMouseEnter={() => setHovered(point)} onMouseLeave={() => setHovered(null)}><title>Macro {point.iteration}: {point.phase}</title></circle>
            );
          })}
          <text x={width / 2} y={height - 14} textAnchor="middle" className="axis-title">macro iteration</text>
          <text x={16} y={24} className="axis-title">relative E / mEh</text>
          <text x={220} y={24} className="axis-label">Line: E − last printed E · Bars: gradient / maximum gradient · Large markers: final printing</text>
        </svg>
        <div className="plot-readout">
          {hovered
            ? `Macro ${hovered.iteration} (${hovered.phase}): relE=${formatNumber(hovered.relEnergyMilliEh, 3, " mEh")}, grad=${formatNumber(hovered.gradientNorm, 5, "")}, update=${hovered.orbitalUpdate || "n/a"}, density=${hovered.densityStatus || "n/a"}`
            : "Line: energy relative to the last printed macro energy. Bars: normalized orbital gradients. Larger energy markers identify final-printing records."}
        </div>
      </div>
    </section>
  );
}

type CasscfStateComparison = {
  key: string;
  label: string;
  state: number | null;
  root: number | null;
  multiplicity: number | null;
  occupation: string;
  weight: number | null;
  casscfEv: number | null;
  nevpt2Ev: number | null;
  qdEv: number | null;
  correctionEv: number | null;
  qdShiftEv: number | null;
  absoluteCorrectionEh: number | null;
  correspondence: string;
  casscfReference: string | null;
  correctedReference: string | null;
};

function CasscfNevpt2Panel({ casscf }: { casscf: Record<string, unknown> }) {
  const comparisons = useMemo(() => buildCasscfStateComparisons(casscf), [casscf]);
  const [hovered, setHovered] = useState<CasscfStateComparison | null>(null);
  if (!comparisons.length || !comparisons.some((row) => row.nevpt2Ev !== null || row.qdEv !== null)) {
    return null;
  }
  const visible = comparisons;
  const correctionRows = comparisons.filter((row) => row.correctionEv !== null);
  const largestRedShift = correctionRows.reduce<CasscfStateComparison | null>((best, row) => {
    if (!best || (row.correctionEv ?? 0) < (best.correctionEv ?? 0)) {
      return row;
    }
    return best;
  }, null);
  const largestBlueShift = correctionRows.reduce<CasscfStateComparison | null>((best, row) => {
    if (!best || (row.correctionEv ?? 0) > (best.correctionEv ?? 0)) {
      return row;
    }
    return best;
  }, null);
  const width = Math.max(1040, visible.length * 40);
  const height = 420;
  const pad = { left: 70, right: 34, top: 66, bottom: 72 };
  const energies = visible.flatMap((row) => [row.casscfEv, row.nevpt2Ev, row.qdEv]).filter((value): value is number => value !== null);
  const yMin = Math.min(...energies, 0);
  const yMax = Math.max(...energies, 1);
  const ySpan = yMax - yMin || 1;
  const xStep = (width - pad.left - pad.right) / Math.max(visible.length, 1);
  const xScale = (index: number) => pad.left + index * xStep + xStep / 2;
  const yScale = (value: number | null) => height - pad.bottom - (((value ?? yMin) - yMin) / ySpan) * (height - pad.top - pad.bottom);

  return (
    <section className="casscf-detail-panel casscf-nevpt2-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NEVPT2 and QD-NEVPT2</p>
          <h3>Perturbative state shifts</h3>
        </div>
        <span className="quiet-text">Only parser-matched CASSCF references are connected. QD eigenstates retain a separate identity.</span>
      </div>
      <div className="casscf-summary-grid compact">
        <article className="metric-card">
          <span>Compared states</span>
          <strong>{comparisons.length}</strong>
          <small>{comparisons.some((row) => row.qdEv !== null) ? "QD-NEVPT2 available" : "state-specific PT2 only"}</small>
        </article>
        <article className="metric-card">
          <span>Most negative excitation shift</span>
          <strong>{largestRedShift ? formatNumber(largestRedShift.correctionEv, 3, " eV") : "N/A"}</strong>
          <small>{largestRedShift?.label ?? "no correction column"}</small>
        </article>
        <article className="metric-card">
          <span>Most positive excitation shift</span>
          <strong>{largestBlueShift ? formatNumber(largestBlueShift.correctionEv, 3, " eV") : "N/A"}</strong>
          <small>{largestBlueShift?.label ?? "no correction column"}</small>
        </article>
        <article className="metric-card">
          <span>QD eigenstates</span>
          <strong>{comparisons.filter((row) => row.qdEv !== null).length}</strong>
          <small>character correspondence unresolved</small>
        </article>
        <article className="metric-card">
          <span>Configurations</span>
          <strong>{comparisons.filter((row) => row.occupation !== "unknown").length}</strong>
          <small>dominant occupations retained</small>
        </article>
      </div>
      <div className="primary-chart casscf-nevpt2-chart">
        <PlotExportMenu filename="casscf-nevpt2-comparison" data={visible.map((row) => ({ ...row }))}
          settings={{ energy_unit: "eV", reference: "each method's printed lowest root; differences only computed for matching reference identities", correspondence: "parser-matched CASSCF reference; no automatic QD character mapping", compared_records: visible.length }} />
        <div style={{ overflowX: "auto" }}><svg className="casscf-nevpt2-svg" style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="CASSCF NEVPT2 state energy comparison">
          <rect x="0" y="0" width={width} height={height} className="chart-bg" />
          <g aria-label="Method legend">
            <circle cx={310} cy={22} r={5} className="casscf-dot casscf-dot-cas" /><text x={322} y={27} className="axis-label">CASSCF</text>
            <circle cx={425} cy={22} r={5} className="casscf-dot casscf-dot-nevpt2" /><text x={437} y={27} className="axis-label">NEVPT2</text>
            <circle cx={540} cy={22} r={5} className="casscf-dot casscf-dot-qd" /><text x={552} y={27} className="axis-label">QD-NEVPT2 (separate eigenstates)</text>
          </g>
          <text x={70} y={47} className="axis-label">Each method uses its printed lowest-root reference. Connectors require parser-matched CASSCF reference character.</text>
          <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const value = yMin + fraction * ySpan;
            const y = yScale(value);
            return (
              <g key={fraction}>
                <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
                <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{value.toFixed(2)}</text>
              </g>
            );
          })}
          {visible.map((row, index) => {
            const x = xScale(index);
            const yCasscf = yScale(row.casscfEv);
            const yNevpt2 = yScale(row.nevpt2Ev);
            const yQd = yScale(row.qdEv);
            const plottedY = [row.casscfEv, row.nevpt2Ev, row.qdEv].filter((value): value is number => value !== null).map(yScale);
            const connector = plottedY.length > 1;
            return (
              <g key={row.key} onMouseEnter={() => setHovered(row)} onMouseLeave={() => setHovered(null)}>
                <title>{row.label}</title>
                {connector && <line x1={x} x2={x} y1={Math.min(...plottedY)} y2={Math.max(...plottedY)} className="casscf-shift-line" />}
                {row.casscfEv !== null && <circle cx={x - 10} cy={yCasscf} r={6} className="casscf-dot casscf-dot-cas" />}
                {row.nevpt2Ev !== null && <circle cx={x} cy={yNevpt2} r={6} className="casscf-dot casscf-dot-nevpt2" />}
                {row.qdEv !== null && <circle cx={x + 10} cy={yQd} r={6} className="casscf-dot casscf-dot-qd" />}
                <text x={x} y={height - 34} textAnchor="middle" className="axis-label" transform={`rotate(-35 ${x} ${height - 34})`}>{row.multiplicity !== null ? `M${row.multiplicity}` : "M?"} R{row.root ?? "?"}</text>
              </g>
            );
          })}
          <text x={width / 2} y={height - 6} textAnchor="middle" className="axis-title">Multiplicity / root · method-specific references retained</text>
          <text x={16} y={24} className="axis-title">transition energy / eV</text>
        </svg></div>
        <div className="casscf-legend">
          <span><i className="legend-dot cas" /> CASSCF</span>
          <span><i className="legend-dot nevpt2" /> NEVPT2</span>
          <span><i className="legend-dot qd" /> QD-NEVPT2</span>
        </div>
        <div className="plot-readout">
          {hovered
            ? `${hovered.label}: CAS=${formatNumber(hovered.casscfEv, 3, " eV")}, NEVPT2=${formatNumber(hovered.nevpt2Ev, 3, " eV")}, QD=${formatNumber(hovered.qdEv, 3, " eV")}, occ ${hovered.occupation}`
            : "Connectors compare parser-matched CASSCF/NEVPT2 reference roots; QD eigenstates are separate. Missing corrections remain absent."}
        </div>
      </div>
      <TablePreview table={casscfTable("state-comparisons", "Complete state comparison data", comparisons.map((row) => ({ ...row })))} maxRows={10} />
    </section>
  );
}

function CasscfRelativisticPanel({ casscf }: { casscf: Record<string, unknown> }) {
  const relativistic = getRecord(casscf.relativistic);
  const blocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const [hovered, setHovered] = useState<Record<string, unknown> | null>(null);
  const [variant, setVariant] = useState(0);
  const [gIndex, setGIndex] = useState(0);
  const [dIndex, setDIndex] = useState(0);
  const [levelId, setLevelId] = useState("");
  if (!blocks.length) {
    return null;
  }
  const activeVariant = Math.min(variant, blocks.length - 1);
  const firstBlock = blocks[activeVariant];
  const levels = getArray(firstBlock.levels).filter(isPlainObject);
  const allG = getArray(firstBlock.g_matrices).filter(isPlainObject);
  const allD = getArray(firstBlock.d_tensors).filter(isPlainObject);
  const selectedG = allG[Math.min(gIndex, Math.max(0, allG.length - 1))] ?? {};
  const firstGFactors = getRecord(selectedG.g_factors);
  const firstD = allD[Math.min(dIndex, Math.max(0, allD.length - 1))] ?? {};
  const eigenvectors = getArray(firstBlock.eigenvectors).filter(isPlainObject);
  const selectedEigenvector = eigenvectors.find((row) => String(row.state) === levelId) ?? eigenvectors[0] ?? {};
  const vectorRows = getArray(selectedEigenvector.components).filter(isPlainObject).map((row) => ({ variant: firstBlock.label, level: selectedEigenvector.state, ...row }));
  const width = Math.max(1040, levels.length * 20);
  const height = 320;
  const pad = { left: 70, right: 34, top: 32, bottom: 58 };
  const energies = levels.map((level) => toNumber(level.energy_cm_1) ?? toNumber(level["energy_cm-1"]) ?? toNumber(level.energy_cm1) ?? toNumber(level.energy_cm)).filter((value): value is number => value !== null);
  const yMin = 0;
  const yMax = Math.max(...energies, 1);
  const ySpan = yMax - yMin || 1;
  const xStep = (width - pad.left - pad.right) / Math.max(levels.length, 1);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);

  return (
    <section className="casscf-detail-panel casscf-relativistic-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">QDPT / spin properties</p>
          <h3>Relativistic state splitting</h3>
        </div>
        <span className="quiet-text">Shows parsed quasi-degenerate levels plus g-matrix and zero-field-splitting summaries.</span>
      </div>
      <div className="scientific-toolbar">
        <label>QDPT variant<select aria-label="QDPT variant" value={activeVariant} onChange={(event) => { setVariant(Number(event.target.value)); setGIndex(0); setDIndex(0); setLevelId(""); setHovered(null); }}>
          {blocks.map((block, index) => <option value={index} key={index}>{index + 1}. {String(block.label ?? "QDPT")} · {String(block.mode ?? "mode not reported")}</option>)}
        </select></label>
        {allG.length > 0 && <label>g tensor<select aria-label="QDPT g tensor" value={Math.min(gIndex, allG.length - 1)} onChange={(event) => setGIndex(Number(event.target.value))}>
          {allG.map((tensor, index) => <option key={index} value={index}>{index + 1}. {String(tensor.label ?? tensor.heading ?? "g tensor")}</option>)}
        </select></label>}
        {allD.length > 0 && <label>D tensor<select aria-label="QDPT D tensor" value={Math.min(dIndex, allD.length - 1)} onChange={(event) => setDIndex(Number(event.target.value))}>
          {allD.map((tensor, index) => <option key={index} value={index}>{index + 1}. {String(tensor.label ?? tensor.heading ?? "D tensor")}</option>)}
        </select></label>}
        <button type="button" onClick={() => downloadFile(`casscf-qdpt-variant-${activeVariant + 1}.json`, "application/json", JSON.stringify(firstBlock, null, 2))}>Export complete variant</button>
      </div>
      <p className="scientific-context">Variant {activeVariant + 1} of {blocks.length}: {String(firstBlock.label ?? "diagonal-energy model not retained")}. All levels and tensors below belong to this variant. Thermal-population temperature: {String(firstBlock.temperature_K ?? firstBlock.temperature ?? "not retained")}.</p>
      <div className="casscf-summary-grid compact">
        <article className="metric-card">
          <span>QDPT blocks</span>
          <strong>{blocks.length}</strong>
          <small>{levels.length} level(s) in selected variant</small>
        </article>
        <article className="metric-card">
          <span>g iso</span>
          <strong>{formatNumber(firstGFactors.iso, 6, "")}</strong>
          <small>{allG.length} g tensor(s) in selected variant</small>
        </article>
        <article className="metric-card">
          <span>D</span>
          <strong>{formatNumber(firstD.D_cm_1 ?? firstD["D_cm-1"], 5, " cm-1")}</strong>
          <small>E/D {formatNumber(firstD.E_over_D, 5, "")}</small>
        </article>
        <article className="metric-card">
          <span>Stabilization</span>
          <strong>{formatNumber(firstBlock.energy_stabilization_cm_1 ?? firstBlock["energy_stabilization_cm-1"], 2, " cm-1")}</strong>
          <small>{String(firstBlock.mode ?? "QDPT mode")}</small>
        </article>
        <article className="metric-card">
          <span>Basis</span>
          <strong>{String(getRecord(relativistic.basis).label ?? "parsed")}</strong>
          <small>{levels.length} level(s) shown</small>
        </article>
      </div>
      {levels.length > 0 && (
        <div className="primary-chart casscf-level-chart">
          <PlotExportMenu filename={`casscf-qdpt-variant-${activeVariant + 1}`} data={levels.filter((level) => firstNumber(level.energy_cm_1, level["energy_cm-1"], level.energy_cm1, level.energy_cm) !== null).map((level) => ({ variant: firstBlock.label, mode: firstBlock.mode, temperature_K: firstBlock.temperature_K ?? null, ...level }))}
            settings={{ variant_index: activeVariant, diagonal_energy_model: firstBlock.label, mode: firstBlock.mode, energy_unit: "cm-1", reference: "selected QDPT variant lowest level", levels: levels.length }} />
          <div style={{ overflowX: "auto" }}><svg className="casscf-level-svg" style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="QDPT level splitting">
            <rect x="0" y="0" width={width} height={height} className="chart-bg" />
            <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
            <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
            {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
              const value = yMin + fraction * ySpan;
              const y = yScale(value);
              return (
                <g key={fraction}>
                  <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
                  <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{value.toFixed(1)}</text>
                </g>
              );
            })}
            {levels.map((level, index) => {
              const energy = firstNumber(level.energy_cm_1, level["energy_cm-1"], level.energy_cm1, level.energy_cm);
              if (energy === null) return null;
              const population = toNumber(level.boltzmann_population);
              const x = pad.left + index * xStep + xStep / 2;
              const y = yScale(energy);
              return (
                <g key={`${String(level.state ?? index)}-${index}`} onMouseEnter={() => setHovered(level)} onMouseLeave={() => setHovered(null)}>
                  <title>Variant {activeVariant + 1}, level {String(level.state ?? index)}: {energy} cm-1; thermal population {population ?? "not retained"}</title>
                  <line x1={x - Math.min(14, xStep * 0.35)} x2={x + Math.min(14, xStep * 0.35)} y1={y} y2={y} className="casscf-level-line" />
                  {population !== null && <circle cx={x} cy={y - 10} r={Math.max(3, Math.min(9, population * 22))} className="casscf-population-dot" />}
                </g>
              );
            })}
            <text x={width / 2} y={height - 12} textAnchor="middle" className="axis-title">QDPT level order</text>
            <text x={16} y={24} className="axis-title">{String(firstBlock.label ?? "QDPT")} · energy / cm-1</text>
          </svg></div>
          <div className="plot-readout">
            {hovered
              ? `Level ${shortValue(hovered.state)}: ${formatNumber(hovered.energy_cm_1 ?? hovered["energy_cm-1"] ?? hovered.energy_cm1 ?? hovered.energy_cm, 3, " cm-1")}, Boltzmann ${formatNumber(hovered.boltzmann_population, 4, "")}`
              : "Horizontal ticks are QDPT levels; dot size follows parsed Boltzmann population when available."}
          </div>
        </div>
      )}
      <TablePreview table={casscfTable(`qdpt-levels-${activeVariant}`, "All levels in selected QDPT variant", levels.map((level) => ({ ...level, variant: firstBlock.label, mode: firstBlock.mode })))} maxRows={15} />
      {eigenvectors.length > 0 && <div className="scientific-context">
        <label>Inspect level mixing<select aria-label="QDPT eigenvector level" value={String(selectedEigenvector.state ?? "")} onChange={(event) => setLevelId(event.target.value)}>
          {eigenvectors.map((row, index) => <option key={index} value={String(row.state)}>Level {String(row.state)} · {formatNumber(row["energy_cm-1"], 4, " cm-1")}</option>)}
        </select></label>
        <p>Printed eigenvector component weights are distinct from Boltzmann populations and state-averaging weights.</p>
        <TablePreview table={casscfTable(`qdpt-eigenvector-${activeVariant}-${selectedEigenvector.state}`, "Printed level-mixing components", vectorRows)} maxRows={15} />
      </div>}
      {(allG.length > 0 || allD.length > 0) && <details className="scientific-context"><summary>Selected tensor components and principal values</summary>
        <TablePreview table={casscfTable(`qdpt-tensors-${activeVariant}-${gIndex}-${dIndex}`, "Selected variant tensor data", casscfScalarRows({ variant: firstBlock.label, selected_g_tensor: selectedG, selected_d_tensor: firstD }))} maxRows={15} />
      </details>}
    </section>
  );
}

type CasscfActiveOrbital = {
  index: number;
  energyEh: number | null;
  occupation: number | null;
  active: boolean;
  composition: string;
  contributions: CasscfOrbitalContribution[];
  nContributions: number | null;
};

type CasscfOrbitalContribution = {
  atomIndex: number | null;
  element: string;
  aoLabel: string;
  percent: number | null;
};

function CasscfActiveSpaceDiagnostics({
  activeOrbitals,
  nel,
  norb
}: {
  activeOrbitals: CasscfActiveOrbital[];
  nel: number | null;
  norb: number | null;
}) {
  const occupied = activeOrbitals.filter((orbital) => orbital.active && orbital.occupation !== null);
  const openShell = occupied.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value >= 0.65 && value <= 1.35;
  });
  const correlating = occupied.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return (value > 0.02 && value < 0.35) || (value > 1.65 && value < 1.98);
  });
  const edge = occupied.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value <= 0.02 || value >= 1.98;
  });
  const fractionalStrength = occupied.reduce((sum, orbital) => sum + casscfOccupationImportance(orbital.occupation), 0);
  const electronCheck = occupied.reduce((sum, orbital) => sum + (orbital.occupation ?? 0), 0);
  const mismatch = nel !== null ? electronCheck - nel : null;
  return (
    <section className="casscf-as-diagnostics">
      <div className="casscf-as-notes">
        <article className="metric-card">
          <span>Occupation diagnostic</span>
          <strong>{formatNumber(fractionalStrength, 2, "")}</strong>
          <small>heuristic sum of distances from 0/2; not an active-space validation</small>
        </article>
        <article className="metric-card">
          <span>Open-shell-like</span>
          <strong>{openShell.length}</strong>
          <small>occupation between 0.65 and 1.35</small>
        </article>
        <article className="metric-card">
          <span>Correlating edge</span>
          <strong>{correlating.length}</strong>
          <small>weakly occupied or almost filled, but not closed</small>
        </article>
        <article className={edge.length ? "metric-card warning-card" : "metric-card"}>
          <span>Near 0/2</span>
          <strong>{edge.length}</strong>
          <small>{edge.length ? "inspect active-space necessity" : "no hard occupation-limit warnings"}</small>
        </article>
        <article className={mismatch !== null && Math.abs(mismatch) > 0.05 ? "metric-card warning-card" : "metric-card"}>
          <span>Electron check</span>
          <strong>{formatNumber(electronCheck, 2, "")}</strong>
          <small>{nel !== null && norb !== null ? `target CAS(${nel}, ${norb})` : "target unknown"}</small>
        </article>
      </div>
      <div className="casscf-noon-panel">
        <div className="casscf-noon-axis">
          {[0, 0.5, 1, 1.5, 2].map((tick) => (
            <span key={tick} style={{ left: `${(tick / 2) * 100}%` }}>{tick.toFixed(tick % 1 === 0 ? 0 : 1)}</span>
          ))}
        </div>
        <div className="casscf-noon-track">
          {occupied.map((orbital, index) => {
            const occ = orbital.occupation ?? 0;
            const left = Math.max(0, Math.min(100, (occ / 2) * 100));
            const quality = classifyCasscfOccupation(orbital.occupation);
            return (
              <span
                key={orbital.index}
                className={`casscf-noon-point ${quality.tone}`}
                style={{ left: `${left}%`, top: `${18 + (index % 3) * 24}px` }}
                title={`MO ${orbital.index}: occ ${orbital.occupation !== null ? orbital.occupation.toFixed(4) : "N/A"} (${quality.label})`}
              >
                {orbital.index}
              </span>
            );
          })}
        </div>
        <div className="casscf-quality-legend">
          <span className="casscf-quality-chip open">open-shell</span>
          <span className="casscf-quality-chip correlating">correlating</span>
          <span className="casscf-quality-chip moderate">moderate</span>
          <span className="casscf-quality-chip edge">near 0/2</span>
        </div>
      </div>
    </section>
  );
}

function CasscfCompositionHeatmap({ orbitals }: { orbitals: CasscfActiveOrbital[] }) {
  const [showAll, setShowAll] = useState(false);
  const allLabels = buildCasscfCompositionLabels(orbitals, Number.MAX_SAFE_INTEGER);
  const labels = showAll ? allLabels : allLabels.slice(0, 12);
  if (!labels.length) {
    return null;
  }
  const maxPercent = Math.max(
    ...orbitals.flatMap((orbital) => labels.map((label) => casscfContributionPercent(orbital, label))),
    1
  );
  const width = Math.max(920, 150 + orbitals.length * 68);
  const height = 70 + labels.length * 30;
  const cellWidth = (width - 150) / Math.max(1, orbitals.length);
  const plottedRows = labels.flatMap((label) => orbitals.map((orbital) => ({
    orbital: orbital.index, atom_ao_group: label,
    percent: orbital.contributions.some((contribution) => casscfContributionLabel(contribution) === label)
      ? casscfContributionPercent(orbital, label) : null
  })));
  return (
    <section className="casscf-composition-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Active-orbital identity</p>
          <h3>Loewdin AO-composition heatmap</h3>
        </div>
        <span className="quiet-text">{labels.length} of {allLabels.length} atom/AO groups shown. Blank cells mean no printed contribution.</span>
      </div>
      <div className="scientific-toolbar"><label>AO groups<select aria-label="CASSCF composition group coverage" value={showAll ? "all" : "12"} onChange={(event) => setShowAll(event.target.value === "all")}><option value="12">Leading 12 groups</option><option value="all">All {allLabels.length} printed groups</option></select></label></div>
      <div className="primary-chart">
        <PlotExportMenu filename="casscf-orbital-composition" data={plottedRows} settings={{ population_scheme: "Loewdin", value_unit: "percent", displayed_groups: labels.length, total_groups: allLabels.length, missing_values: "not printed", maximum_color_value: maxPercent }} />
        <div style={{ overflow: "auto", maxHeight: 520 }}><svg style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="CASSCF active orbital Loewdin composition">
          <rect width={width} height={height} className="chart-bg" />
          <text x={15} y={22} className="axis-title">Loewdin AO contributions / % · {labels.length} of {allLabels.length} groups · blank = not printed</text>
          {orbitals.map((orbital, index) => <text key={orbital.index} x={150 + (index + .5) * cellWidth} y={47} textAnchor="middle" className="axis-label">MO {orbital.index}</text>)}
          {labels.map((label, rowIndex) => <Fragment key={label}>
            <text x={140} y={77 + rowIndex * 30} textAnchor="end" className="axis-label">{label}</text>
            {orbitals.map((orbital, columnIndex) => {
              const printed = orbital.contributions.some((contribution) => casscfContributionLabel(contribution) === label);
              const percent = casscfContributionPercent(orbital, label);
              const alpha = printed ? Math.max(.1, Math.min(.75, percent / maxPercent)) : 0;
              return <g key={orbital.index}><title>{label}, MO {orbital.index}: {printed ? `${percent}%` : "not printed"}</title>
                <rect className="casscf-composition-cell" x={150 + columnIndex * cellWidth + 1} y={58 + rowIndex * 30} width={cellWidth - 2} height={28} fill={printed ? `rgba(14,165,233,${alpha})` : "#f1f5f9"} />
                {printed && <text x={150 + (columnIndex + .5) * cellWidth} y={77 + rowIndex * 30} textAnchor="middle" className="axis-label">{percent.toFixed(1)}</text>}
              </g>;
            })}
          </Fragment>)}
        </svg></div>
      </div>
    </section>
  );
}

function CasscfActiveOrbitalChart({
  orbitals,
  rangeFirst,
  rangeLast
}: {
  orbitals: CasscfActiveOrbital[];
  rangeFirst: number | null;
  rangeLast: number | null;
}) {
  const visible = orbitals;
  const energies = visible.map((orbital) => orbital.energyEh).filter((value): value is number => value !== null);
  const rawMinEnergy = energies.length ? Math.min(...energies) : 0;
  const rawMaxEnergy = energies.length ? Math.max(...energies) : 1;
  const padding = Math.max((rawMaxEnergy - rawMinEnergy) * 0.12, 0.02);
  const minEnergy = rawMinEnergy - padding;
  const maxEnergy = rawMaxEnergy + padding;
  const span = maxEnergy - minEnergy || 1;
  const width = Math.max(1040, visible.length * 40);
  const height = 350;
  const pad = { left: 70, right: 36, top: 34, bottom: 66 };
  const xStep = (width - pad.left - pad.right) / Math.max(visible.length, 1);
  const yScale = (value: number | null) => {
    const energy = value ?? minEnergy;
    return height - pad.bottom - ((energy - minEnergy) / span) * (height - pad.top - pad.bottom);
  };
  const activeStart = visible.findIndex((orbital) => orbital.active);
  const activeEnd = visible.reduce((current, orbital, index) => orbital.active ? index : current, -1);
  const activeBandX = activeStart >= 0 ? pad.left + activeStart * xStep : null;
  const activeBandWidth = activeStart >= 0 && activeEnd >= activeStart ? (activeEnd - activeStart + 1) * xStep : 0;
  const ticks = Array.from({ length: 5 }, (_, index) => minEnergy + (index / 4) * span);

  return (
    <div className="primary-chart casscf-active-chart">
      <PlotExportMenu filename="casscf-active-orbitals" data={visible.map((orbital) => ({ orbital: orbital.index, active: orbital.active, energy_Eh: orbital.energyEh, occupation: orbital.occupation, composition: orbital.composition }))}
        settings={{ energy_unit: "Eh", occupation_unit: "electron", active_first: rangeFirst, active_last: rangeLast, orbital_source: "CASSCF printed active MO / orbital energy block" }} />
      <div style={{ overflowX: "auto" }}><svg className="casscf-active-svg" style={{ minWidth: width }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="CASSCF active orbital occupations">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        {activeBandX !== null && (
          <rect x={activeBandX} y={pad.top - 8} width={activeBandWidth} height={height - pad.top - pad.bottom + 16} className="active-orbital-band" />
        )}
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {ticks.map((tick) => {
          const y = yScale(tick);
          return (
            <g key={tick}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
              <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{tick.toFixed(2)}</text>
            </g>
          );
        })}
        {visible.map((orbital, index) => {
          const x = pad.left + index * xStep + xStep / 2;
          const y = yScale(orbital.energyEh);
          const occ = orbital.occupation ?? 0;
          const barHeight = Math.max(2, Math.min(1, occ / 2) * 46);
          return (
            <g key={orbital.index}>
              {orbital.energyEh !== null && <line x1={x - Math.min(18, xStep * 0.35)} x2={x + Math.min(18, xStep * 0.35)} y1={y} y2={y} className={orbital.active ? "casscf-active-level active" : "casscf-active-level"} />}
              {orbital.occupation !== null && <rect x={x - 5} y={height - pad.bottom - barHeight} width={10} height={barHeight} rx={4} className={orbital.active ? "casscf-occ-bar active" : "casscf-occ-bar"} />}
              {(visible.length <= 16 || orbital.active || index % 3 === 0) && (
                <text x={x} y={height - 36} textAnchor="middle" className={orbital.active ? "axis-label frontier-label" : "axis-label"}>{orbital.index}</text>
              )}
              {orbital.active && (
                <text x={x} y={y - 10} textAnchor="middle" className="axis-label frontier-label">{orbital.occupation !== null ? orbital.occupation.toFixed(2) : ""}</text>
              )}
            </g>
          );
        })}
        <text x={width / 2} y={height - 10} textAnchor="middle" className="axis-title">MO index; active range {rangeFirst ?? "?"}-{rangeLast ?? "?"}</text>
        <text x={16} y={24} className="axis-title">E / Eh</text>
        <text x={160} y={24} className="axis-label">Levels: printed MO energies · Bars: occupations on a 0–2 electron scale</text>
      </svg></div>
      <div className="casscf-active-list">
        {visible.filter((orbital) => orbital.active).map((orbital) => (
          <div key={orbital.index} className="casscf-active-row">
            <strong>MO {orbital.index}</strong>
            <span>occ {orbital.occupation !== null ? orbital.occupation.toFixed(4) : "N/A"}</span>
            <em>{orbital.energyEh !== null ? `${orbital.energyEh.toFixed(5)} Eh` : "energy N/A"}</em>
            <small>{orbital.composition || "composition not printed"}</small>
          </div>
        ))}
      </div>
    </div>
  );
}

function buildCasscfInterpretationGate(
  casscf: Record<string, unknown>,
  activeOrbitals: CasscfActiveOrbital[],
  stateTables: TableDataset[]
): CasscfInterpretationGate {
  const summary = getRecord(casscf.summary);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const convergence = getRecord(casscf.convergence);
  const final = getRecord(convergence.final);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qdNevpt2 = getRecord(nevpt2.qd_nevpt2);
  const pt2Settings = getRecord(casscf.pt2_settings);
  const relativistic = getRecord(casscf.relativistic);
  const activeRange = getRecord(summary.active_orbital_range);
  const stateBlocks = getArray(casscf.state_blocks).filter(isPlainObject);
  const stateAssignments = getArray(casscf.state_assignments).filter(isPlainObject);
  const populationAnalyses = getArray(casscf.population_analyses).filter(isPlainObject);
  const qdptBlocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const qdptLevels = qdptBlocks.flatMap((block) => getArray(block.levels).filter(isPlainObject));
  const qdptG = qdptBlocks.flatMap((block) => getArray(block.g_matrices).filter(isPlainObject));
  const qdptD = qdptBlocks.flatMap((block) => getArray(block.d_tensors).filter(isPlainObject));

  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const casLabel = nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "CAS definition missing";
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const rangeLabel = rangeFirst !== null && rangeLast !== null ? `${rangeFirst}-${rangeLast}` : "range not parsed";
  const activeRows = activeOrbitals.filter((orbital) => orbital.active);
  const focusedOrbitals = activeRows.length ? activeRows : activeOrbitals;
  const occupationRows = focusedOrbitals.filter((orbital) => orbital.occupation !== null);
  const fractionalRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value > 0.02 && value < 1.98;
  });
  const openShellRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value >= 0.65 && value <= 1.35;
  });
  const correlatingRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return (value > 0.02 && value < 0.35) || (value > 1.65 && value < 1.98);
  });
  const edgeRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value <= 0.02 || value >= 1.98;
  });
  const compositionLabels = buildCasscfCompositionLabels(focusedOrbitals, 6);
  const compositionRows = focusedOrbitals.filter((orbital) => orbital.contributions.length || orbital.composition).length;

  const macroPoints = buildCasscfMacroPoints(casscf);
  const finalPoint = macroPoints.length ? macroPoints[macroPoints.length - 1] : null;
  const convergenceLabel = casscfConvergenceLabel(casscf);
  const converged = convergenceLabel === "Converged (reported)" ? true : convergenceLabel === "Not converged (reported)" ? false : null;
  const finalGradient = firstNumber(summary.final_gradient_norm, final.gradient_norm, finalPoint?.gradientNorm);
  const maxGradient = firstNumber(summary.final_max_gradient, final.max_gradient, finalPoint?.maxGradient);
  const gapExtAct = firstNumber(summary.final_energy_gap_ext_act_Eh, final.energy_gap_ext_act_Eh, finalPoint?.gapExtAct);
  const gapActInt = firstNumber(summary.final_energy_gap_act_int_Eh, final.energy_gap_act_int_Eh, finalPoint?.gapActInt);
  const rotationLabel = shortValue(summary.final_rotation_label ?? final.rotation_label ?? finalPoint?.rotationLabel);
  const activeSpaceChanged = gapActInt !== null && gapActInt < 0;

  const comparisons = buildCasscfStateComparisons(casscf);
  const comparedStates = comparisons.filter((row) => row.nevpt2Ev !== null || row.qdEv !== null);
  const qdShiftRows = comparisons.filter((row) => row.qdShiftEv !== null && Math.abs(row.qdShiftEv) > 1e-4);
  const correctionValues = comparisons.map((row) => row.correctionEv).filter((value): value is number => value !== null);
  const maxCorrection = correctionValues.reduce<number | null>(
    (best, value) => best === null || Math.abs(value) > Math.abs(best) ? value : best,
    null
  );
  const dominantRows = buildCasscfDominantConfigurations(casscf);
  const leadDominant = dominantRows.find((row) => row.weight !== null) ?? null;
  const mixedRoots = dominantRows.filter((row) => row.weight !== null && row.weight < 0.85).length;
  const stateTableRows = stateTables.reduce((sum, table) => sum + table.rows.length, 0);

  const multiplicities = getArray(summary.multiplicities).map(String).filter(Boolean);
  const rawLines = getArray(input.raw_lines).map(String).join(" ");
  const hasActConstraints = /actconstraints/i.test(`${rawLines} ${Object.keys(inputSettings).join(" ")}`);
  const nRoots = getArray(input.nroots).length
    ? getArray(input.nroots).map(String).join(", ")
    : shortValue(input.nroots ?? inputSettings.nroots);
  const pt2Method = shortValue(summary.pt2_method ?? pt2Settings.pt2_method ?? input.ptmethod);
  const pt2Orbitals = shortValue(pt2Settings.orbitals ?? pt2Settings.orbital_basis ?? pt2Settings.canonstep);
  const qdNatOrbs = inputSettings.qdnatorbs ?? inputSettings.QDNatOrbs ?? inputSettings.qd_nat_orbs;
  const qdPopulation = inputSettings.qdpopulationanalysis ?? inputSettings.QDPopulationAnalysis ?? inputSettings.qd_population_analysis;
  const hasNaturalOrbitalHandoff = qdNatOrbs === true || /natural|natorb/i.test(`${shortValue(qdNatOrbs)} ${pt2Orbitals}`);
  const hasNevpt2 = getArray(nevpt2.state_results).length > 0 || comparedStates.length > 0 || pt2Method.toLowerCase().includes("nevpt2");
  const hasQdNevpt2 = getArray(qdNevpt2.state_results).length > 0 || qdShiftRows.length > 0 || Object.keys(qdNevpt2).length > 0;
  const qdptModes = Array.from(new Set(qdptBlocks.map((block) => String(block.mode ?? "").trim()).filter(Boolean))).slice(0, 3);
  const hasActiveDefinition = nel !== null && norb !== null;
  const hasNoonEvidence = occupationRows.length > 0;
  const hasStateEvidence = stateBlocks.length > 0 || stateAssignments.length > 0 || stateTableRows > 0 || comparisons.length > 0;
  const reportReady = hasActiveDefinition && hasNoonEvidence && hasStateEvidence && hasNevpt2 && converged === true;
  const tone: CasscfGateTone = !hasActiveDefinition ? "muted" : reportReady && (hasQdNevpt2 || qdptBlocks.length || populationAnalyses.length) ? "good" : "warn";
  const verdict = !hasActiveDefinition
    ? "Active-space definition is incomplete"
    : converged === false
      ? "CASSCF evidence present, but convergence needs review"
      : reportReady
        ? "Core multireference evidence is available for inspection"
        : "Partial multireference evidence";
  const claim = reportReady
    ? `${casLabel} has NOON/root/NEVPT2 evidence for a multireference discussion, not an automatic final answer.`
    : hasActiveDefinition
      ? `${casLabel} is parsed, but the active-space, root, convergence, or dynamic-correlation evidence is incomplete.`
      : "The CASSCF module needs active-electron/orbital metadata before scientific claims are safe.";
  const recommendation = reportReady
    ? "Inspect active natural orbitals and NOONs, then report root weights, state averaging, NEVPT2/QD settings, and QDPT scope."
    : "Re-run or inspect output for active orbitals, NOON values, root/state blocks, convergence, NEVPT2 settings, and natural orbital dumps.";
  const caveat = "CASSCF and NEVPT2 claims depend on active-space choice; local minima, root mixing, and missing dynamic-correlation provenance can change the story.";

  const evidence: CasscfGateRow[] = [
    {
      key: "active-space-definition",
      label: "Active-space definition",
      value: casLabel,
      detail: `Active orbital range ${rangeLabel}; ${focusedOrbitals.length || norb || 0} orbital row(s) visible for inspection.`,
      tone: hasActiveDefinition ? "good" : "muted"
    },
    {
      key: "noon-evidence",
      label: "NOON active orbital evidence",
      value: hasNoonEvidence ? `${fractionalRows.length}/${occupationRows.length} fractional` : "NOON missing",
      detail: hasNoonEvidence
        ? `${openShellRows.length} open-shell-like, ${correlatingRows.length} correlating, ${edgeRows.length} near 0/2; NOON values are the active-space audit trail.`
        : "Natural orbital occupation numbers are required to judge whether the active space is chemically balanced.",
      tone: hasNoonEvidence ? (fractionalRows.length ? "good" : "warn") : "muted"
    },
    {
      key: "orbital-character",
      label: "Orbital character",
      value: compositionRows ? `${compositionRows} orbital(s) with AO composition` : "composition missing",
      detail: compositionRows
        ? `Leading characters: ${compositionLabels.join(", ") || "AO labels parsed"}; inspect active natural orbital pictures before publication.`
        : "Active orbitals need AO/fragment character or rendered orbital images; CAS(n,m) alone is not enough.",
      tone: compositionRows ? "good" : "warn"
    },
    {
      key: "convergence-local-minimum",
      label: "Convergence and local minima",
      value: converged === true ? "converged" : converged === false ? "not converged" : "unknown",
      detail: `Macro cycles ${macroPoints.length || shortValue(summary.n_macro_iterations)}; grad ${formatNullableNumber(finalGradient, 5)}, max ${formatNullableNumber(maxGradient, 5)}; ext-act ${formatNullableNumber(gapExtAct, 4)} Eh, act-int ${formatNullableNumber(gapActInt, 4)} Eh; rotation ${rotationLabel}.`,
      tone: converged === false || activeSpaceChanged ? "warn" : macroPoints.length || converged === true ? "good" : "muted"
    },
    {
      key: "state-root-coverage",
      label: "State averaging and roots",
      value: stateBlocks.length ? `${stateBlocks.length} state block(s)` : hasStateEvidence ? `${stateTableRows || comparisons.length} state row(s)` : "not parsed",
      detail: `Multiplicities ${multiplicities.join(", ") || shortValue(input.mult)}; nroots ${nRoots}; ${stateAssignments.length} parser assignment(s).`,
      tone: hasStateEvidence ? "good" : "muted"
    },
    {
      key: "root-character",
      label: "Root character",
      value: dominantRows.length ? `${dominantRows.length} dominant configuration(s)` : "not parsed",
      detail: dominantRows.length
        ? `Lead weight ${leadDominant?.weight !== null && leadDominant ? `${(leadDominant.weight * 100).toFixed(1)}%` : "unknown"}; ${mixedRoots} root(s) below 85% dominance need root-mixing language.`
        : "Report configuration weights or CI-vector character before assigning electronic states.",
      tone: dominantRows.length ? (mixedRoots ? "warn" : "good") : "muted"
    },
    {
      key: "nevpt2-qd",
      label: "NEVPT2 / QD correction",
      value: hasNevpt2 ? (pt2Method !== "N/A" ? pt2Method : "NEVPT2 parsed") : "not detected",
      detail: hasNevpt2
        ? `${comparedStates.length} compared state(s); max PT2 shift ${formatNullableNumber(maxCorrection, 3)} eV; ${qdShiftRows.length} QD shifted state(s); orbitals ${pt2Orbitals}.`
        : "Dynamic-correlation claims need a named NEVPT2 variant, state handling, and orbital canonicalization/natural orbital context.",
      tone: hasNevpt2 ? (hasQdNevpt2 ? "good" : "warn") : "muted"
    },
    {
      key: "qdpt-soc",
      label: "QDPT / SOC spin properties",
      value: qdptBlocks.length ? `${qdptBlocks.length} QDPT block(s)` : "not detected",
      detail: qdptBlocks.length
        ? `${qdptLevels.length} coupled level(s), ${qdptG.length} g matrix/matrices, ${qdptD.length} D tensor(s); modes ${qdptModes.join(", ") || "parsed"}.`
        : "Magnetic anisotropy or spin-Hamiltonian claims need the SOC/QDPT state manifold and operator scope.",
      tone: qdptBlocks.length ? "good" : "muted"
    },
    {
      key: "density-natural-orbital-handoff",
      label: "Density / natural orbital handoff",
      value: populationAnalyses.length ? `${populationAnalyses.length} population pass(es)` : "density passes missing",
      detail: `QD population analysis ${shortValue(qdPopulation)}; natural orbital request ${shortValue(qdNatOrbs)}; ActConstraints ${hasActConstraints ? "detected" : "not detected"}.`,
      tone: populationAnalyses.length || hasNaturalOrbitalHandoff ? "good" : "warn"
    }
  ];

  const reportRows: CasscfGateRow[] = [
    {
      key: "minimum-report",
      label: "Minimum report",
      value: "CAS, charge, spin, roots",
      detail: "Report CAS(n,m), charge/multiplicity, state averaging, nroots per multiplicity, basis, ORCA version, and whether roots are CASSCF, NEVPT2, or QD-NEVPT2.",
      tone: hasActiveDefinition && hasStateEvidence ? "good" : "warn"
    },
    {
      key: "active-space-report",
      label: "Active-space report",
      value: hasNoonEvidence ? "NOONs and characters" : "needs NOONs",
      detail: "List active orbital indices, NOON values, AO/fragment character, selection method such as AVAS/manual, and whether active orbitals were inspected or constrained.",
      tone: hasNoonEvidence && compositionRows ? "good" : "warn"
    },
    {
      key: "state-root-report",
      label: "State/root report",
      value: dominantRows.length ? "weights available" : "weights missing",
      detail: "Show root ladder, dominant configurations, weights, state averaging, root mixing, and any near-degeneracy that changes assignments.",
      tone: dominantRows.length ? (mixedRoots ? "warn" : "good") : "muted"
    },
    {
      key: "dynamic-correlation-report",
      label: "Dynamic correlation report",
      value: hasNevpt2 ? pt2Method : "not reported",
      detail: "Name NEVPT2 variant, state-specific versus strongly contracted handling, canonical/natural orbital policy, frozen/deleted orbitals, and density files used for analysis.",
      tone: hasNevpt2 ? "good" : "muted"
    },
    {
      key: "magnetic-qdpt-report",
      label: "Magnetic/QDPT report",
      value: qdptBlocks.length ? "SOC/QDPT state manifold" : "not in file",
      detail: "For g/D/EPR or magnetic susceptibility, report SOC/SSC/Zeeman operator scope, included states, tensor frames, units, and downstream SINGLE_ANISO/EasySpin assumptions.",
      tone: qdptBlocks.length ? "good" : "muted"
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

function buildCasscfClaimRouteRows(
  casscf: Record<string, unknown>,
  activeOrbitals: CasscfActiveOrbital[],
  stateTables: TableDataset[],
  gate: CasscfInterpretationGate
): CasscfClaimRouteRow[] {
  const summary = getRecord(casscf.summary);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const activeRange = getRecord(summary.active_orbital_range);
  const convergence = getRecord(casscf.convergence);
  const final = getRecord(convergence.final);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qdNevpt2 = getRecord(nevpt2.qd_nevpt2);
  const relativistic = getRecord(casscf.relativistic);
  const pt2Settings = getRecord(casscf.pt2_settings);
  const stateBlocks = getArray(casscf.state_blocks).filter(isPlainObject);
  const stateAssignments = getArray(casscf.state_assignments).filter(isPlainObject);
  const populationAnalyses = getArray(casscf.population_analyses).filter(isPlainObject);
  const qdptBlocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const qdptLevels = qdptBlocks.flatMap((block) => getArray(block.levels).filter(isPlainObject));
  const qdptG = qdptBlocks.flatMap((block) => getArray(block.g_matrices).filter(isPlainObject));
  const qdptD = qdptBlocks.flatMap((block) => getArray(block.d_tensors).filter(isPlainObject));

  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const casLabel = nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "CAS definition missing";
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const activeRangeLabel = rangeFirst !== null && rangeLast !== null ? `${rangeFirst}-${rangeLast}` : "range not parsed";
  const activeRows = activeOrbitals.filter((orbital) => orbital.active);
  const focusedOrbitals = activeRows.length ? activeRows : activeOrbitals;
  const occupationRows = focusedOrbitals.filter((orbital) => orbital.occupation !== null);
  const fractionalRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value > 0.02 && value < 1.98;
  });
  const edgeRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value <= 0.02 || value >= 1.98;
  });
  const openShellRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value >= 0.65 && value <= 1.35;
  });
  const compositionRows = focusedOrbitals.filter((orbital) => orbital.contributions.length || orbital.composition).length;
  const compositionLabels = buildCasscfCompositionLabels(focusedOrbitals, 5);

  const macroPoints = buildCasscfMacroPoints(casscf);
  const finalPoint = macroPoints.length ? macroPoints[macroPoints.length - 1] : null;
  const convergenceLabel = casscfConvergenceLabel(casscf);
  const converged = convergenceLabel === "Converged (reported)" ? true : convergenceLabel === "Not converged (reported)" ? false : null;
  const finalGradient = firstNumber(summary.final_gradient_norm, final.gradient_norm, finalPoint?.gradientNorm);
  const maxGradient = firstNumber(summary.final_max_gradient, final.max_gradient, finalPoint?.maxGradient);
  const gapExtAct = firstNumber(summary.final_energy_gap_ext_act_Eh, final.energy_gap_ext_act_Eh, finalPoint?.gapExtAct);
  const gapActInt = firstNumber(summary.final_energy_gap_act_int_Eh, final.energy_gap_act_int_Eh, finalPoint?.gapActInt);
  const activeRotationRisk = gapActInt !== null && gapActInt < 0;

  const comparisons = buildCasscfStateComparisons(casscf);
  const comparedStates = comparisons.filter((row) => row.nevpt2Ev !== null || row.qdEv !== null);
  const correctionValues = comparisons.map((row) => row.correctionEv).filter((value): value is number => value !== null);
  const maxCorrection = correctionValues.reduce<number | null>(
    (best, value) => best === null || Math.abs(value) > Math.abs(best) ? value : best,
    null
  );
  const qdShiftRows = comparisons.filter((row) => row.qdShiftEv !== null && Math.abs(row.qdShiftEv) > 1e-4);
  const qdStateResults = getArray(qdNevpt2.state_results).filter(isPlainObject);
  const qdHamiltonianRows = qdStateResults.filter((row) => Object.keys(getRecord(row.hamiltonian)).length || getArray(row.configurations).length);
  const qdNaturalOrbitals = getArray(qdNevpt2.natural_orbitals).filter(isPlainObject);
  const dominantRows = buildCasscfDominantConfigurations(casscf);
  const mixedRoots = dominantRows.filter((row) => row.weight !== null && row.weight < 0.85).length;
  const stateTableRows = stateTables.reduce((sum, table) => sum + table.rows.length, 0);
  const hasStateEvidence = stateBlocks.length > 0 || stateAssignments.length > 0 || stateTableRows > 0 || comparisons.length > 0;

  const multiplicities = getArray(summary.multiplicities).map(String).filter(Boolean);
  const nRoots = getArray(input.nroots).length
    ? getArray(input.nroots).map(String).join(", ")
    : shortValue(input.nroots ?? inputSettings.nroots);
  const rawLines = getArray(input.raw_lines).map(String).join(" ");
  const hasActConstraints = /actconstraints/i.test(`${rawLines} ${Object.keys(inputSettings).join(" ")}`);
  const pt2Method = shortValue(summary.pt2_method ?? pt2Settings.pt2_method ?? input.ptmethod);
  const pt2Orbitals = shortValue(pt2Settings.orbitals ?? pt2Settings.orbital_basis ?? pt2Settings.canonstep);
  const qdNatOrbs = inputSettings.qdnatorbs ?? inputSettings.QDNatOrbs ?? inputSettings.qd_nat_orbs;
  const qdPopulation = inputSettings.qdpopulationanalysis ?? inputSettings.QDPopulationAnalysis ?? inputSettings.qd_population_analysis;
  const hasNevpt2 = getArray(nevpt2.state_results).length > 0 || comparedStates.length > 0 || pt2Method.toLowerCase().includes("nevpt2");
  const hasQdNevpt2 = qdStateResults.length > 0 || qdShiftRows.length > 0 || Object.keys(qdNevpt2).length > 0;
  const hasNaturalOrbitalHandoff = qdNaturalOrbitals.length > 0 || qdNatOrbs === true || /natural|natorb/i.test(`${shortValue(qdNatOrbs)} ${pt2Orbitals}`);

  return [
    {
      key: "active-space-definition-route",
      route: "Active-space definition route",
      status: nel !== null && norb !== null ? "ok" : "missing",
      currentEvidence: `${casLabel}; active range ${activeRangeLabel}; ${focusedOrbitals.length || 0} active-orbital row(s).`,
      requiredEvidence: "CAS(n,m), charge/multiplicity, active orbital range, input block, active-electron/orbital count, and source of starting orbitals.",
      allowedLanguage: "This calculation used the stated active-space hypothesis, with active/inactive/external orbital boundaries reported.",
      forbiddenLanguage: "CASSCF proves multireference character simply because the keyword was used, or CAS(n,m) is sufficient without orbital evidence.",
      handoff: "Keep this route attached to Setup, Orbitals, Excited states, and Provenance before discussing CASSCF energies or states."
    },
    {
      key: "noon-balance-route",
      route: "NOON balance route",
      status: occupationRows.length ? (fractionalRows.length ? "ok" : "warn") : "missing",
      currentEvidence: occupationRows.length
        ? `${fractionalRows.length}/${occupationRows.length} fractional NOON(s), ${openShellRows.length} open-shell-like, ${edgeRows.length} near 0/2.`
        : "No natural orbital occupations parsed for the active-space window.",
      requiredEvidence: "Natural orbital occupation numbers for active and nearby orbitals, with near-0/2 edge orbitals called out explicitly.",
      allowedLanguage: "NOONs support a balanced active-space discussion when chemically relevant fractional occupations are visible.",
      forbiddenLanguage: "Near-doubly occupied or near-empty orbitals are automatically important active orbitals, or NOONs are observables.",
      handoff: "Use the NOON strip and orbital figure target matrix; consider a larger/different active space when edge occupations dominate."
    },
    {
      key: "orbital-character-selection-route",
      route: "Orbital-character selection route",
      status: compositionRows ? "ok" : focusedOrbitals.length ? "warn" : "missing",
      currentEvidence: compositionRows
        ? `${compositionRows} orbital(s) have AO/fragment character; leading labels ${compositionLabels.join(", ") || "parsed"}.`
        : "Active orbital identities exist, but AO/fragment character or surface inspection is incomplete.",
      requiredEvidence: "AO/fragment composition, orbital pictures or cube handoff, starting-orbital source, and any ActConstraints/localization discipline.",
      allowedLanguage: "The active orbitals are assigned by inspected character, with natural-orbital or localized-orbital provenance.",
      forbiddenLanguage: "The active space is chemically correct without showing which orbitals are active or why they belong there.",
      handoff: "Send surface targets to the Orbitals/Geometry viewer and keep ActConstraints or starting-orbital choices in the report protocol."
    },
    {
      key: "convergence-local-minimum-route",
      route: "Convergence and local-minimum route",
      status: converged === false || activeRotationRisk ? "warn" : macroPoints.length || converged === true ? "ok" : "missing",
      currentEvidence: `Converged ${converged === null ? "unknown" : String(converged)}; ${macroPoints.length} macro cycle(s); grad ${formatNullableNumber(finalGradient, 5)}, max ${formatNullableNumber(maxGradient, 5)}; ext-act ${formatNullableNumber(gapExtAct, 4)} Eh, act-int ${formatNullableNumber(gapActInt, 4)} Eh.`,
      requiredEvidence: "Macro-iteration history, final orbital-gradient residuals, energy gap between subspaces, starting-orbital provenance, and local-minimum caveat.",
      allowedLanguage: "The reported CASSCF solution is converged or reviewable under the stated orbital-optimization evidence.",
      forbiddenLanguage: "A converged CASSCF is necessarily the global active-space solution or the only chemically meaningful root ordering.",
      handoff: activeRotationRisk
        ? "Flag active/internal rotation risk and inspect alternative starting orbitals or active-space constraints before publication language."
        : "Keep convergence rows beside active-space and root assignments whenever downstream NEVPT2 or QDPT claims are shown."
    },
    {
      key: "state-averaging-root-route",
      route: "State-averaging and root route",
      status: hasStateEvidence && casscfAveragingRows(casscf).length > 0 && casscfAveragingRows(casscf).every((row) => row.block_averaging_weight !== null && row.root_averaging_weight !== null) ? "ok" : "missing",
      currentEvidence: `${stateBlocks.length} state block(s), ${stateAssignments.length} assignment row(s), ${stateTableRows} state-table row(s); multiplicities ${multiplicities.join(", ") || shortValue(input.mult)}, nroots ${nRoots}; ${casscfAveragingRows(casscf).length} explicit averaging-weight record(s).`,
      requiredEvidence: "State-average multiplicities, nroots, root weights, state labels, state-specific versus averaged orbital caveat, and root-order/near-degeneracy notes.",
      allowedLanguage: "State-averaged CASSCF roots are described with their multiplicities, weights, and assignment caveats.",
      forbiddenLanguage: "State-averaged orbitals are state-specific by default, or root index alone identifies an electronic state across geometries.",
      handoff: "Pair this route with Excited states, Transition orbitals, and Spectra before assigning vertical transitions or spin-state ladders."
    },
    {
      key: "root-character-mixing-route",
      route: "Root-character and mixing route",
      status: dominantRows.length ? (mixedRoots ? "warn" : "ok") : "missing",
      currentEvidence: dominantRows.length
        ? `${dominantRows.length} dominant configuration row(s); ${mixedRoots} below 85% dominance.`
        : "No dominant configuration/CI-vector rows parsed for root-character claims.",
      requiredEvidence: "Dominant configurations, CI/root weights, near-degenerate roots, state labels, and whether NTO or orbital-transition evidence exists.",
      allowedLanguage: "A root may be described as dominant or mixed using its printed configuration weights and root context.",
      forbiddenLanguage: "Assign n-Ï€*, Ï€-Ï€*, CT, spin-state, or ligand-field labels without CI/NTO/root-character evidence.",
      handoff: "Use NTO/Transition orbitals when available and keep mixed-root language in spectra or photophysics reports."
    },
    {
      key: "nevpt2-dynamic-correlation-route",
      route: "NEVPT2 dynamic-correlation route",
      status: hasNevpt2 ? "ok" : "missing",
      currentEvidence: hasNevpt2
        ? `${pt2Method}; ${comparedStates.length} compared state(s); max shift ${formatNullableNumber(maxCorrection, 3)} eV; orbitals ${pt2Orbitals}.`
        : "No NEVPT2 state result or PT2 method was detected.",
      requiredEvidence: "Named NEVPT2 variant, frozen-core policy, canonicalization/orbital option, state-specific or state-averaged handling, and corrected state energies.",
      allowedLanguage: "NEVPT2-corrected energies are discussed as dynamic-correlation corrections on the stated CASSCF reference.",
      forbiddenLanguage: "NEVPT2 fixes an inadequate active space, or corrected energies are comparable without variant/orbital/frozen-core context.",
      handoff: "Export the CASSCF protocol and keep NEVPT2 rows tied to active-space and state-averaging evidence."
    },
    {
      key: "qd-nevpt2-reference-relaxation-route",
      route: "QD-NEVPT2 reference-relaxation route",
      status: hasQdNevpt2 ? (qdHamiltonianRows.length || qdShiftRows.length ? "ok" : "warn") : hasNevpt2 ? "warn" : "missing",
      currentEvidence: hasQdNevpt2
        ? `${qdStateResults.length} QD state-result row(s), ${qdHamiltonianRows.length} Hamiltonian/configuration row(s), ${qdShiftRows.length} shifted state(s), ${qdNaturalOrbitals.length} QD natural-orbital row(s).`
        : "QD-NEVPT2 was not detected; only diagonal/state-specific PT2 evidence is available.",
      requiredEvidence: "QDType/effective-Hamiltonian route, off-diagonal mixing or right eigenvectors, QD-corrected densities/natural orbitals, and state manifold.",
      allowedLanguage: "QD-NEVPT2 re-mixes reference states through an effective Hamiltonian when the QD evidence is printed.",
      forbiddenLanguage: "Diagonal NEVPT2 and QD-NEVPT2 are interchangeable, or avoided crossings/mixed roots are resolved without QD evidence.",
      handoff: "Use QD rows before state-mixing, SOC, MCD/CD, or EPR-style property language; otherwise keep the claim diagonal-PT2-limited."
    },
    {
      key: "qdpt-soc-magnetic-route",
      route: "QDPT/SOC magnetic-property route",
      status: qdptBlocks.length ? "ok" : "missing",
      currentEvidence: qdptBlocks.length
        ? `${qdptBlocks.length} QDPT block(s), ${qdptLevels.length} level(s), ${qdptG.length} g matrix/matrices, ${qdptD.length} D tensor(s).`
        : "No QDPT/SOC block was parsed for spin-Hamiltonian or magnetic-property claims.",
      requiredEvidence: "Included-state manifold, SOC/SSC/Zeeman operator scope, effective Hamiltonian levels, tensor units/frames, and downstream EPR/SINGLE_ANISO assumptions.",
      allowedLanguage: "Magnetic tensors or levels are QDPT/SOC properties of the declared multistate manifold.",
      forbiddenLanguage: "A scalar CASSCF or NEVPT2 energy table proves g, D, MCD, susceptibility, or EPR behavior.",
      handoff: "Send g/D tensors and levels to EPR or magnetic-property modules with the state manifold and operator scope attached."
    },
    {
      key: "density-natural-orbital-provenance-route",
      route: "Density and natural-orbital provenance route",
      status: populationAnalyses.length || hasNaturalOrbitalHandoff ? "ok" : "warn",
      currentEvidence: `${populationAnalyses.length} population pass(es); QDPopulationAnalysis ${shortValue(qdPopulation)}; QDNatOrbs ${shortValue(qdNatOrbs)}; ActConstraints ${hasActConstraints ? "detected" : "not detected"}.`,
      requiredEvidence: "Density container/pass label, CASSCF versus NEVPT2/QD-corrected density, natural-orbital dump, population-analysis section keys, and surface/density handoff.",
      allowedLanguage: "Charges, spin populations, densities, or natural orbitals are tied to the stated CASSCF/NEVPT2/QD density pass.",
      forbiddenLanguage: "Population or density conclusions are independent of the CASSCF/QD density context, or one pass can stand for all states.",
      handoff: `Use Populations, Densities, and Raw data for pass-level audit; current gate verdict: ${gate.verdict}.`
    }
  ];
}

function buildCasscfClaimRouteMatrixManifest(
  casscf: Record<string, unknown>,
  rows: CasscfClaimRouteRow[]
): CasscfClaimRouteMatrixManifest {
  const summary = getRecord(casscf.summary);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const activeRange = getRecord(summary.active_orbital_range);
  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  return {
    schema: "orca-workbench/casscf-claim-route-matrix.v1",
    activeSpace: {
      casLabel: nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "CAS definition missing",
      activeElectrons: nel,
      activeOrbitals: norb,
      activeRange: rangeFirst !== null && rangeLast !== null ? `${rangeFirst}-${rangeLast}` : "not parsed"
    },
    routeCount: rows.length,
    readyRoutes: rows.filter((row) => row.status === "ok").length,
    warningRoutes: rows.filter((row) => row.status === "warn").length,
    missingRoutes: rows.filter((row) => row.status === "missing").length,
    rows,
    caveats: [
      "CASSCF active spaces are scientific hypotheses; route claims through CAS(n,m), NOON, orbital-character, convergence, and state evidence.",
      "NEVPT2 adds dynamic correlation to the stated reference; it does not repair a chemically incomplete active space.",
      "QD-NEVPT2, QDPT, SOC, densities, and natural orbitals are separate claim routes with separate evidence requirements."
    ],
    researchAnchors: [
      "ORCA 6.1 CASSCF manual: active/inactive/external spaces, CAS(n,m), natural active orbitals, state averaging, local minima, and density containers",
      "ORCA 6.1 NEVPT2 manual: Dyall Hamiltonian, SC/FIC/DLPNO variants, state-specific canonicalization, and QD-NEVPT2 effective Hamiltonian",
      "OpenMolcas NEVPT2 tutorial: NEVPT2 starts from a CAS-like reference and requires explicit preparation of reference/RDM/integral evidence"
    ],
    exports: ["orca-casscf-claim-route-matrix.json"]
  };
}

function buildCasscfProtocolRows(
  casscf: Record<string, unknown>,
  activeOrbitals: CasscfActiveOrbital[],
  stateTables: TableDataset[],
  gate: CasscfInterpretationGate
): CasscfProtocolRow[] {
  const summary = getRecord(casscf.summary);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const activeRange = getRecord(summary.active_orbital_range);
  const convergence = getRecord(casscf.convergence);
  const final = getRecord(convergence.final);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qdNevpt2 = getRecord(nevpt2.qd_nevpt2);
  const relativistic = getRecord(casscf.relativistic);
  const pt2Settings = getRecord(casscf.pt2_settings);
  const stateBlocks = getArray(casscf.state_blocks).filter(isPlainObject);
  const stateAssignments = getArray(casscf.state_assignments).filter(isPlainObject);
  const populationAnalyses = getArray(casscf.population_analyses).filter(isPlainObject);
  const qdptBlocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const qdptLevels = qdptBlocks.flatMap((block) => getArray(block.levels).filter(isPlainObject));
  const qdptG = qdptBlocks.flatMap((block) => getArray(block.g_matrices).filter(isPlainObject));
  const qdptD = qdptBlocks.flatMap((block) => getArray(block.d_tensors).filter(isPlainObject));
  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const activeRows = activeOrbitals.filter((orbital) => orbital.active);
  const focusedOrbitals = activeRows.length ? activeRows : activeOrbitals;
  const occupationRows = focusedOrbitals.filter((orbital) => orbital.occupation !== null);
  const fractionalRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value > 0.02 && value < 1.98;
  });
  const openShellRows = occupationRows.filter((orbital) => {
    const value = orbital.occupation ?? 0;
    return value >= 0.65 && value <= 1.35;
  });
  const compositionRows = focusedOrbitals.filter((orbital) => orbital.contributions.length || orbital.composition).length;
  const macroPoints = buildCasscfMacroPoints(casscf);
  const finalPoint = macroPoints.length ? macroPoints[macroPoints.length - 1] : null;
  const convergenceLabel = casscfConvergenceLabel(casscf);
  const converged = convergenceLabel === "Converged (reported)" ? true : convergenceLabel === "Not converged (reported)" ? false : null;
  const finalGradient = firstNumber(summary.final_gradient_norm, final.gradient_norm, finalPoint?.gradientNorm);
  const gapActInt = firstNumber(summary.final_energy_gap_act_int_Eh, final.energy_gap_act_int_Eh, finalPoint?.gapActInt);
  const activeSpaceChangedRisk = gapActInt !== null && gapActInt < 0;
  const comparisons = buildCasscfStateComparisons(casscf);
  const comparedStates = comparisons.filter((row) => row.nevpt2Ev !== null || row.qdEv !== null);
  const qdShiftRows = comparisons.filter((row) => row.qdShiftEv !== null && Math.abs(row.qdShiftEv) > 1e-4);
  const correctionValues = comparisons.map((row) => row.correctionEv).filter((value): value is number => value !== null);
  const maxCorrection = correctionValues.reduce<number | null>(
    (best, value) => best === null || Math.abs(value) > Math.abs(best) ? value : best,
    null
  );
  const dominantRows = buildCasscfDominantConfigurations(casscf);
  const mixedRoots = dominantRows.filter((row) => row.weight !== null && row.weight < 0.85).length;
  const pt2Method = shortValue(summary.pt2_method ?? pt2Settings.pt2_method ?? input.ptmethod);
  const pt2Orbitals = shortValue(pt2Settings.orbitals ?? pt2Settings.orbital_basis ?? pt2Settings.canonstep);
  const hasNevpt2 = getArray(nevpt2.state_results).length > 0 || comparedStates.length > 0 || pt2Method.toLowerCase().includes("nevpt2");
  const hasQdNevpt2 = getArray(qdNevpt2.state_results).length > 0 || qdShiftRows.length > 0 || Object.keys(qdNevpt2).length > 0;
  const qdNatOrbs = inputSettings.qdnatorbs ?? inputSettings.QDNatOrbs ?? inputSettings.qd_nat_orbs;
  const qdPopulation = inputSettings.qdpopulationanalysis ?? inputSettings.QDPopulationAnalysis ?? inputSettings.qd_population_analysis;
  const rawLines = getArray(input.raw_lines).map(String).join(" ");
  const hasActConstraints = /actconstraints/i.test(`${rawLines} ${Object.keys(inputSettings).join(" ")}`);
  const stateTableRows = stateTables.reduce((sum, table) => sum + table.rows.length, 0);
  const nRoots = getArray(input.nroots).length
    ? getArray(input.nroots).map(String).join(", ")
    : shortValue(input.nroots ?? inputSettings.nroots);
  const multiplicities = getArray(summary.multiplicities).map(String).filter(Boolean);
  return [
    {
      key: "active-space",
      label: "Active-space hypothesis",
      value: nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "CAS definition missing",
      detail: `Active range ${rangeFirst !== null && rangeLast !== null ? `${rangeFirst}-${rangeLast}` : "not parsed"}; active orbitals are a scientific choice, not a parser default.`,
      status: nel !== null && norb !== null ? "ok" : "missing"
    },
    {
      key: "noons",
      label: "NOON balance",
      value: occupationRows.length ? `${fractionalRows.length}/${occupationRows.length} fractional` : "NOONs missing",
      detail: `${openShellRows.length} open-shell-like active orbital(s); NOONs audit whether the chosen active space is chemically balanced.`,
      status: occupationRows.length && fractionalRows.length ? "ok" : occupationRows.length ? "warn" : "missing"
    },
    {
      key: "orbital-character",
      label: "Active-orbital character",
      value: compositionRows ? `${compositionRows} characterized` : "composition missing",
      detail: "AO/fragment character and orbital images should justify why each active orbital belongs in the space.",
      status: compositionRows ? "ok" : "warn"
    },
    {
      key: "convergence",
      label: "Convergence / local minimum",
      value: converged === true ? "converged" : converged === false ? "not converged" : "unknown",
      detail: `Macro cycles ${macroPoints.length}; final gradient ${formatNullableNumber(finalGradient, 5)}; active/internal gap ${formatNullableNumber(gapActInt, 4)} Eh.`,
      status: converged === false || activeSpaceChangedRisk ? "warn" : macroPoints.length || converged === true ? "ok" : "missing"
    },
    {
      key: "state-model",
      label: "State averaging / roots",
      value: stateBlocks.length ? `${stateBlocks.length} state block(s)` : stateTableRows ? `${stateTableRows} state row(s)` : "not parsed",
      detail: `Multiplicities ${multiplicities.join(", ") || shortValue(input.mult)}; nroots ${nRoots}; ${stateAssignments.length} state assignment row(s).`,
      status: stateBlocks.length || stateAssignments.length || stateTableRows ? "ok" : "missing"
    },
    {
      key: "root-character",
      label: "Root character",
      value: dominantRows.length ? `${dominantRows.length} dominant configuration(s)` : "weights missing",
      detail: `${mixedRoots} root(s) below 85% dominance need mixed-root language and state-assignment caution.`,
      status: dominantRows.length ? mixedRoots ? "warn" : "ok" : "missing"
    },
    {
      key: "nevpt2",
      label: "NEVPT2 / QD correction",
      value: hasNevpt2 ? pt2Method : "not detected",
      detail: `${comparedStates.length} compared state(s), max PT2 shift ${formatNullableNumber(maxCorrection, 3)} eV, ${qdShiftRows.length} QD-shifted state(s), orbitals ${pt2Orbitals}.`,
      status: hasNevpt2 ? hasQdNevpt2 ? "ok" : "warn" : "missing"
    },
    {
      key: "qdpt-soc",
      label: "QDPT / SOC scope",
      value: qdptBlocks.length ? `${qdptBlocks.length} QDPT block(s)` : "not detected",
      detail: `${qdptLevels.length} coupled level(s), ${qdptG.length} g matrix/matrices, ${qdptD.length} D tensor(s); magnetic claims need this scope attached.`,
      status: qdptBlocks.length ? "ok" : "missing"
    },
    {
      key: "density-handoff",
      label: "Density / natural-orbital handoff",
      value: populationAnalyses.length ? `${populationAnalyses.length} population pass(es)` : "passes missing",
      detail: `QDNatOrbs ${shortValue(qdNatOrbs)}; QDPopulationAnalysis ${shortValue(qdPopulation)}; ActConstraints ${hasActConstraints ? "detected" : "not detected"}.`,
      status: populationAnalyses.length || qdNatOrbs !== undefined ? "ok" : "warn"
    },
    {
      key: "export",
      label: "Report handoff",
      value: "protocol JSON + active-space panels",
      detail: `${gate.reportRows.length} reporting checklist row(s); export this protocol with NOON, state, NEVPT2/QD, and QDPT/SOC evidence.`,
      status: "ok"
    }
  ];
}

function buildCasscfReportProtocolManifest(
  casscf: Record<string, unknown>,
  activeOrbitals: CasscfActiveOrbital[],
  stateTables: TableDataset[],
  gate: CasscfInterpretationGate,
  protocolRows: CasscfProtocolRow[],
  claimRouteRows: CasscfClaimRouteRow[]
): CasscfReportProtocolManifest {
  const summary = getRecord(casscf.summary);
  const input = getRecord(casscf.input);
  const inputSettings = getRecord(input.settings);
  const activeRange = getRecord(summary.active_orbital_range);
  const convergence = getRecord(casscf.convergence);
  const final = getRecord(convergence.final);
  const nevpt2 = getRecord(casscf.nevpt2);
  const qdNevpt2 = getRecord(nevpt2.qd_nevpt2);
  const relativistic = getRecord(casscf.relativistic);
  const pt2Settings = getRecord(casscf.pt2_settings);
  const stateBlocks = getArray(casscf.state_blocks).filter(isPlainObject);
  const stateAssignments = getArray(casscf.state_assignments).filter(isPlainObject);
  const populationAnalyses = getArray(casscf.population_analyses).filter(isPlainObject);
  const qdptBlocks = getArray(relativistic.qdpt_blocks).filter(isPlainObject);
  const qdptLevels = qdptBlocks.flatMap((block) => getArray(block.levels).filter(isPlainObject));
  const qdptG = qdptBlocks.flatMap((block) => getArray(block.g_matrices).filter(isPlainObject));
  const qdptD = qdptBlocks.flatMap((block) => getArray(block.d_tensors).filter(isPlainObject));
  const nel = toNumber(summary.active_electrons) ?? toNumber(input.nel) ?? toNumber(inputSettings.nel);
  const norb = toNumber(summary.active_orbitals) ?? toNumber(input.norb) ?? toNumber(inputSettings.norb);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const activeRows = activeOrbitals.filter((orbital) => orbital.active);
  const focusedOrbitals = activeRows.length ? activeRows : activeOrbitals;
  const macroPoints = buildCasscfMacroPoints(casscf);
  const finalPoint = macroPoints.length ? macroPoints[macroPoints.length - 1] : null;
  const convergenceLabel = casscfConvergenceLabel(casscf);
  const converged = convergenceLabel === "Converged (reported)" ? true : convergenceLabel === "Not converged (reported)" ? false : null;
  const finalGradient = firstNumber(summary.final_gradient_norm, final.gradient_norm, finalPoint?.gradientNorm);
  const maxGradient = firstNumber(summary.final_max_gradient, final.max_gradient, finalPoint?.maxGradient);
  const gapExtAct = firstNumber(summary.final_energy_gap_ext_act_Eh, final.energy_gap_ext_act_Eh, finalPoint?.gapExtAct);
  const gapActInt = firstNumber(summary.final_energy_gap_act_int_Eh, final.energy_gap_act_int_Eh, finalPoint?.gapActInt);
  const comparisons = buildCasscfStateComparisons(casscf);
  const comparedStates = comparisons.filter((row) => row.nevpt2Ev !== null || row.qdEv !== null);
  const qdShiftRows = comparisons.filter((row) => row.qdShiftEv !== null && Math.abs(row.qdShiftEv) > 1e-4);
  const correctionValues = comparisons.map((row) => row.correctionEv).filter((value): value is number => value !== null);
  const maxCorrection = correctionValues.reduce<number | null>(
    (best, value) => best === null || Math.abs(value) > Math.abs(best) ? value : best,
    null
  );
  const pt2Method = shortValue(summary.pt2_method ?? pt2Settings.pt2_method ?? input.ptmethod);
  const pt2Orbitals = shortValue(pt2Settings.orbitals ?? pt2Settings.orbital_basis ?? pt2Settings.canonstep);
  const hasNevpt2 = getArray(nevpt2.state_results).length > 0 || comparedStates.length > 0 || pt2Method.toLowerCase().includes("nevpt2");
  const hasQdNevpt2 = getArray(qdNevpt2.state_results).length > 0 || qdShiftRows.length > 0 || Object.keys(qdNevpt2).length > 0;
  const qdNatOrbs = inputSettings.qdnatorbs ?? inputSettings.QDNatOrbs ?? inputSettings.qd_nat_orbs;
  const qdPopulation = inputSettings.qdpopulationanalysis ?? inputSettings.QDPopulationAnalysis ?? inputSettings.qd_population_analysis;
  const rawLines = getArray(input.raw_lines).map(String).join(" ");
  const hasActConstraints = /actconstraints/i.test(`${rawLines} ${Object.keys(inputSettings).join(" ")}`);
  const stateTableCount = stateTables.reduce((sum, table) => sum + table.rows.length, 0);
  const claimRouteMatrix = buildCasscfClaimRouteMatrixManifest(casscf, claimRouteRows);
  return {
    schema: "orca-workbench/casscf-report-protocol.v1",
    interpretationGate: {
      verdict: gate.verdict,
      claim: gate.claim,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      reportRows: gate.reportRows
    },
    activeSpace: {
      casLabel: nel !== null && norb !== null ? `CAS(${nel}, ${norb})` : "CAS definition missing",
      activeElectrons: nel,
      activeOrbitals: norb,
      activeRange: rangeFirst !== null && rangeLast !== null ? `${rangeFirst}-${rangeLast}` : "not parsed",
      activeOrbitalCount: focusedOrbitals.length,
      noonRows: focusedOrbitals.map((orbital) => {
        const quality = classifyCasscfOccupation(orbital.occupation);
        const leading = orbital.contributions.slice().sort((left, right) => (right.percent ?? 0) - (left.percent ?? 0))[0];
        return {
          index: orbital.index,
          label: `MO ${orbital.index}`,
          occupation: orbital.occupation,
          energyEv: orbital.energyEh !== null ? orbital.energyEh * HARTREE_TO_EV : null,
          active: orbital.active,
          quality: quality.label,
          leadingCharacter: leading ? `${casscfContributionLabel(leading)} ${formatNullableNumber(leading.percent, 1)}%` : orbital.composition || "not parsed"
        };
      }),
      activeSpaceCaveat: "Active orbitals are the scientific hypothesis of the calculation; CAS(n,m), NOONs, and orbital character must be inspected together."
    },
    stateModel: {
      multiplicities: getArray(summary.multiplicities).map(String).filter(Boolean),
      stateBlockCount: stateBlocks.length,
      stateAssignmentCount: stateAssignments.length,
      stateTableCount,
      dominantConfigurations: buildCasscfDominantConfigurations(casscf)
    },
    convergence: {
      converged,
      macroIterationCount: macroPoints.length,
      finalGradientNorm: finalGradient,
      finalMaxGradient: maxGradient,
      gapExternalActiveEh: gapExtAct,
      gapActiveInternalEh: gapActInt,
      activeSpaceChangedRisk: gapActInt !== null && gapActInt < 0,
      localMinimumCaveat: "CASSCF optimization can converge to local minima; active-space rotations, starting orbitals, and convergence diagnostics should remain attached."
    },
    dynamicCorrelation: {
      nevpt2Present: hasNevpt2,
      qdNevpt2Present: hasQdNevpt2,
      pt2Method,
      comparedStateCount: comparedStates.length,
      maxCorrectionEv: maxCorrection,
      qdShiftedStateCount: qdShiftRows.length,
      pt2Orbitals
    },
    qdptSoc: {
      qdptBlockCount: qdptBlocks.length,
      levelCount: qdptLevels.length,
      gMatrixCount: qdptG.length,
      dTensorCount: qdptD.length,
      modes: Array.from(new Set(qdptBlocks.map((block) => String(block.mode ?? "").trim()).filter(Boolean))).slice(0, 6),
      caveat: "SOC/QDPT magnetic-property claims require included-state, operator, frame, and unit provenance."
    },
    densityHandoff: {
      populationPassCount: populationAnalyses.length,
      qdPopulationAnalysis: shortValue(qdPopulation),
      qdNaturalOrbitals: shortValue(qdNatOrbs),
      actConstraints: hasActConstraints ? "detected" : "not detected"
    },
    claimRouteMatrix,
    reproducibility: {
      protocolRows,
      caveats: [
        gate.caveat,
        "Active orbitals and NOONs must be inspected; a CAS(n,m) label alone does not validate the model space.",
        "State-averaged CASSCF roots require root weights, multiplicities, and assignment caveats before excited-state claims.",
        "NEVPT2 and QD-NEVPT2 corrections must be reported with contraction/state handling and orbital canonicalization or natural-orbital context.",
        "QDPT/SOC magnetic properties depend on the included-state manifold and operator scope."
      ],
      exports: [
        "orca-casscf-report-protocol.json",
        "orca-casscf-claim-route-matrix.json"
      ],
      researchAnchors: [
        "ORCA 6.1 CASSCF manual: active/inactive/external spaces, CAS(n,m), natural active orbitals, active-space rotations, local-minimum risk",
        "ORCA 6.1 NEVPT2 manual: SC/FIC/DLPNO variants, QD-NEVPT2 state relaxation, PTSettings and orbital context",
        "ORCA 6.1 QDPT magnetic properties manual: SOC/SSC/Zeeman operator scope and effective Hamiltonian state manifold",
        "OpenMolcas RASSCF manual: state-average roots, weights, and orbital/root selection discipline"
      ]
    }
  };
}

function casscfOccupationImportance(occupation: number | null) {
  if (occupation === null) {
    return 0;
  }
  return Math.max(0, Math.min(1, 1 - Math.abs(occupation - 1)));
}

function classifyCasscfOccupation(occupation: number | null) {
  if (occupation === null) {
    return { label: "unknown", tone: "moderate" };
  }
  if (occupation <= 0.02 || occupation >= 1.98) {
    return { label: "near 0/2", tone: "edge" };
  }
  if ((occupation > 0.02 && occupation < 0.35) || (occupation > 1.65 && occupation < 1.98)) {
    return { label: "correlating", tone: "correlating" };
  }
  if (occupation >= 0.65 && occupation <= 1.35) {
    return { label: "open-shell-like", tone: "open" };
  }
  return { label: "moderately fractional", tone: "moderate" };
}

function buildCasscfCompositionLabels(orbitals: CasscfActiveOrbital[], maxLabels: number) {
  const scores = new Map<string, number>();
  for (const orbital of orbitals) {
    const top = orbital.contributions;
    for (const contribution of top) {
      const label = casscfContributionLabel(contribution);
      scores.set(label, Math.max(scores.get(label) ?? 0, contribution.percent ?? 0));
    }
  }
  return Array.from(scores.entries())
    .sort((left, right) => right[1] - left[1])
    .slice(0, maxLabels)
    .map(([label]) => label);
}

function casscfContributionPercent(orbital: CasscfActiveOrbital, label: string) {
  return orbital.contributions
    .filter((contribution) => casscfContributionLabel(contribution) === label)
    .reduce((sum, contribution) => sum + (contribution.percent ?? 0), 0);
}

function casscfContributionLabel(contribution: CasscfOrbitalContribution) {
  const atom = contribution.atomIndex !== null ? String(contribution.atomIndex) : "";
  const element = contribution.element || "AO";
  const ao = contribution.aoLabel || "?";
  return `${element}${atom} ${ao}`.trim();
}

function buildCasscfMacroPoints(casscf: Record<string, unknown>): CasscfMacroPoint[] {
  const convergence = getRecord(casscf.convergence);
  const rows = getArray(convergence.macro_iterations).filter(isPlainObject);
  const energies = rows.map((row) => toNumber(row.energy_Eh) ?? toNumber(row.energy_eh)).filter((value): value is number => value !== null);
  const finalEnergy = energies.length ? energies[energies.length - 1] : null;
  return rows.map((row, index) => {
    const occupations = getArray(row.active_occupations).map(toNumber).filter((value): value is number => value !== null);
    const energyEh = toNumber(row.energy_Eh) ?? toNumber(row.energy_eh);
    return {
      iteration: toNumber(row.macro_iteration) ?? index + 1,
      energyEh,
      relEnergyMilliEh: energyEh !== null && finalEnergy !== null ? (energyEh - finalEnergy) * 1000 : null,
      deltaEnergyMicroEh: toNumber(row.delta_energy_Eh) !== null ? toNumber(row.delta_energy_Eh)! * 1_000_000 : null,
      gradientNorm: toNumber(row.gradient_norm),
      maxGradient: toNumber(row.max_gradient),
      gapExtAct: toNumber(row.energy_gap_ext_act_Eh),
      gapActInt: toNumber(row.energy_gap_act_int_Eh),
      occupationSpread: occupations.length ? Math.max(...occupations) - Math.min(...occupations) : null,
      rotationLabel: String(row.rotation_label ?? ""),
      orbitalUpdate: String(row.orbital_update ?? row.phase ?? ""),
      densityStatus: String(row.density_convergence_status ?? (row.all_densities_recomputed ? "all_densities_recomputed" : "")),
      phase: String(row.phase ?? "optimization")
    };
  });
}

const sharedStateComparisons = memoizeSnapshot((casscf: Record<string, unknown>) => buildCasscfStateComparisonsUncached(casscf));

function buildCasscfStateComparisons(casscf: Record<string, unknown>): CasscfStateComparison[] {
  return isWorkbenchSnapshot(casscf) ? sharedStateComparisons(casscf) : buildCasscfStateComparisonsUncached(casscf);
}

function buildCasscfStateComparisonsUncached(casscf: Record<string, unknown>): CasscfStateComparison[] {
  const states = buildCasscfScientificStates(casscf);
  const casStates = states.filter((state) => state.method === "CASSCF");
  const nevStates = states.filter((state) => state.method === "NEVPT2");
  const consumed = new Set<string>();
  const casReference = casscfRootIdentity(getRecord(getRecord(casscf.transition_energies).lowest_root));
  const nevReference = casscfRootIdentity(getRecord(getRecord(getRecord(casscf.nevpt2).transition_energies).lowest_root));
  const comparableReferences = casReference !== null && casReference === nevReference;
  const rows: CasscfStateComparison[] = [];
  for (const state of states) {
    if (consumed.has(state.id)) continue;
    const key = casscfRootIdentity(state.source);
    const candidate = state.method === "CASSCF" && key && casStates.filter((row) => casscfRootIdentity(row.source) === key).length === 1
      ? nevStates.filter((row) => casscfRootIdentity(row.source) === key && row.correspondence.startsWith("Unique")) : [];
    const nev = candidate.length === 1 ? candidate[0] : null;
    if (nev) consumed.add(nev.id);
    const configurations = state.configurations;
    const dominant = configurations.reduce<Record<string, unknown> | null>((best, row) => !best || (toNumber(row.weight) ?? -1) > (toNumber(best.weight) ?? -1) ? row : best, null);
    const casEnergy = state.method === "CASSCF" && !state.reference.includes("zero not identified") ? state.relativeEnergyEv : null;
    const nevEnergy = state.method === "NEVPT2" ? state.relativeEnergyEv : nev?.relativeEnergyEv ?? null;
    const correctedState = nev ?? (state.method !== "CASSCF" ? state : null);
    const assignment = getRecord(correctedState?.source.parser_assignment);
    const assignmentCorrespondence = getRecord(assignment.correspondence);
    const printedCorrection = getRecord(assignmentCorrespondence.transition_correction).status === "matched" ? toNumber(assignment.transition_correction_eV) : null;
    const absoluteCorrection = getRecord(assignmentCorrespondence.pt2_result).status === "matched" ? toNumber(assignment.root_total_energy_correction_Eh) : null;
    rows.push({
      key: state.id, label: `${state.method}${nev ? " / NEVPT2" : ""} · block ${state.block ?? "?"} · M${state.multiplicity ?? "?"} root ${state.root ?? "?"}`,
      state: state.printedState, root: state.root, multiplicity: state.multiplicity,
      occupation: String(dominant?.occupation_string ?? "unknown"), weight: toNumber(dominant?.weight),
      casscfEv: casEnergy, nevpt2Ev: nevEnergy, qdEv: state.method === "QD-NEVPT2" ? state.relativeEnergyEv : null,
      correctionEv: printedCorrection ?? (comparableReferences && casEnergy !== null && nevEnergy !== null ? nevEnergy - casEnergy : null),
      qdShiftEv: null, absoluteCorrectionEh: absoluteCorrection,
      correspondence: correctedState?.correspondence ?? state.correspondence,
      casscfReference: state.method === "CASSCF" ? state.reference : null,
      correctedReference: correctedState?.reference ?? null
    });
  }
  return rows;
}

function getDominantConfiguration(row: Record<string, unknown>) {
  const dominant = getRecord(row.dominant_configuration);
  if (Object.keys(dominant).length) {
    return dominant;
  }
  const configs = getArray(row.configurations).filter(isPlainObject);
  return getRecord(configs[0]);
}

const activeOrbitalSnapshot = memoizeSnapshot(buildCasscfActiveOrbitalsUncached);
function buildCasscfActiveOrbitals(casscf: Record<string, unknown>): CasscfActiveOrbital[] {
  return isWorkbenchSnapshot(casscf) ? activeOrbitalSnapshot(casscf) : buildCasscfActiveOrbitalsUncached(casscf);
}

function buildCasscfActiveOrbitalsUncached(casscf: Record<string, unknown>): CasscfActiveOrbital[] {
  const summary = getRecord(casscf.summary);
  const activeRange = getRecord(summary.active_orbital_range);
  const rangeFirst = toNumber(activeRange.first_index);
  const rangeLast = toNumber(activeRange.last_index);
  const activeMoBlock = getRecord(casscf.loewdin_reduced_active_mos);
  const activeRows = getArray(activeMoBlock.orbitals).filter(isPlainObject);
  const fullCompositionRows = getArray(getRecord(casscf.loewdin_orbital_compositions).orbitals).filter(isPlainObject);
  const fullCompositionByIndex = new Map<number, Record<string, unknown>>();
  fullCompositionRows.forEach((row) => {
    const index = toNumber(row.index ?? row.orbital ?? row.mo);
    if (index !== null) {
      fullCompositionByIndex.set(index, row);
    }
  });
  const orbitalRows = activeRows.length
    ? activeRows
    : getArray(casscf.orbital_energies).filter(isPlainObject);
  const rows = orbitalRows
    .map((row): CasscfActiveOrbital | null => {
      const index = toNumber(row.index ?? row.orbital ?? row.mo);
      if (index === null) {
        return null;
      }
      const energyEh = toNumber(row.energy_Eh) ??
        toNumber(row.energy_eh) ??
        (toNumber(row.energy_eV) !== null ? toNumber(row.energy_eV)! / HARTREE_TO_EV : null);
      const active = activeRows.length > 0 || (rangeFirst !== null && rangeLast !== null && index >= rangeFirst && index <= rangeLast);
      const fullRow = fullCompositionByIndex.get(index);
      const rowContributions = parseCasscfContributions(row);
      const fullContributions = fullRow ? parseCasscfContributions(fullRow) : [];
      const contributions = fullContributions.length > rowContributions.length ? fullContributions : rowContributions;
      const compositionSource = fullContributions.length > rowContributions.length ? fullRow ?? row : row;
      return {
        index,
        energyEh,
        occupation: toNumber(row.occupation),
        active,
        composition: formatCasscfOrbitalComposition(compositionSource),
        contributions,
        nContributions: toNumber(compositionSource.n_contributions)
      };
    })
    .filter((row): row is CasscfActiveOrbital => row !== null)
    .sort((a, b) => a.index - b.index);

  if (rangeFirst === null || rangeLast === null) {
    return rows;
  }
  const margin = 0;
  const focused = rows.filter((row) => row.index >= rangeFirst - margin && row.index <= rangeLast + margin);
  return focused.length ? focused : rows;
}

function parseCasscfContributions(row: Record<string, unknown>): CasscfOrbitalContribution[] {
  return getArray(row.contributions)
    .filter(isPlainObject)
    .map((item) => ({
      atomIndex: toNumber(item.atom_index),
      element: String(item.element ?? "").trim(),
      aoLabel: String(item.ao_label ?? "").trim(),
      percent: toNumber(item.percent)
    }))
    .filter((item) => item.element || item.aoLabel || item.percent !== null);
}

function formatCasscfOrbitalComposition(row: Record<string, unknown>) {
  const contributions = parseCasscfContributions(row);
  return contributions
    .slice()
    .sort((a, b) => (b.percent ?? 0) - (a.percent ?? 0))
    .slice(0, 3)
    .map((item) => {
      const element = item.element;
      const atom = item.atomIndex !== null ? String(item.atomIndex) : "";
      const ao = item.aoLabel;
      const percent = item.percent;
      const orbital = [element && `${element}${atom}`, ao].filter(Boolean).join(" ");
      return percent !== null ? `${orbital} ${percent.toFixed(1)}%` : orbital;
    })
    .filter(Boolean)
    .join("; ");
}

function buildCasscfDominantConfigurations(casscf: Record<string, unknown>) {
  const assignments = getArray(casscf.state_assignments).filter(isPlainObject);
  const states = assignments.length ? assignments : getArray(casscf.states).filter(isPlainObject);
  return states.map((state, index) => {
    const dominant = getRecord(state.dominant_configuration);
    const configurations = getArray(state.configurations).filter(isPlainObject);
    const config = Object.keys(dominant).length ? dominant : getRecord(configurations[0]);
    const root = toNumber(state.root);
    const multiplicity = toNumber(state.multiplicity);
    const stateIndex = toNumber(state.state);
    return {
      root,
      multiplicity,
      state: stateIndex ?? index,
      label: `${multiplicity !== null ? `M${multiplicity} ` : ""}${root !== null ? `root ${root}` : `state ${stateIndex ?? index}`}`,
      occupation: String(config.occupation_string ?? "unknown"),
      weight: toNumber(config.weight)
    };
  });
}

export function countCasscfWorkbenchPanels(properties: PropertiesResponse | null) {
  const casscf = getCasscfAnalysisObject(properties);
  if (!casscf) {
    return 0;
  }
  let count = 0;
  if (Object.keys(getRecord(casscf.summary)).length || buildCasscfActiveOrbitals(casscf).length) {
    count += 1;
  }
  if (getArray(getRecord(casscf.convergence).macro_iterations).length > 1) {
    count += 1;
  }
  // A corrected state contributes its energy whether it gets a comparison
  // row of its own or is paired with a CASSCF state.
  if (buildCasscfScientificStates(casscf).some((state) => state.method !== "CASSCF" && state.relativeEnergyEv !== null)) {
    count += 1;
  }
  if (getArray(getRecord(casscf.relativistic).qdpt_blocks).length) {
    count += 1;
  }
  if (getArray(casscf.population_analyses).length) {
    count += 1;
  }
  return count;
}

