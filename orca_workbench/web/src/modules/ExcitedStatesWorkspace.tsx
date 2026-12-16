import { isWorkbenchSnapshot, memoizeSnapshot } from "../workbenchModules/snapshotMemo";
import { sourceSnapshotSelector } from "../workbenchModules/sourceSnapshot";
import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { stateBrightnessClass, stateBrightnessLabel } from "./excitedStateShared";
import { buildNboCmoLookup, cmoEndpointCaption, cmoPairExportFields, pairTransitionCmo, type NboCmoLookup, type NboCmoPair } from "./nboCmoModel";
import { NTO_ENERGY_TOLERANCE_EV, ntoAlignmentCounts, ntoAlignmentLabel, ntoIdentityCompatible, resolveNtoAssociation, type NtoAssociation, type NtoReferenceState } from "./transitionOrbitalIdentity";
import {
  compactTableTitle,
  downloadCsv,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  medianNumber,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  BRIGHT_OSCILLATOR_CUTOFF,
  EV_NM_PRODUCT,
  EV_TO_CM1
} from "../workbenchDomain";
import type {
  ExcitedGateRow,
  ExcitedGateTone,
  ExcitedInterpretationGate,
  ExcitedNtoPairPoint,
  ExcitedReportProtocolManifest,
  ExcitedStatePoint as BaseExcitedStatePoint,
  ExcitedTransitionPoint as BaseExcitedTransitionPoint,
  StatePoint,
  TransitionOrbitalPairPoint,
  TransitionOrbitalProtocolRow,
  TransitionOrbitalReportProtocolManifest as BaseTransitionOrbitalReportProtocolManifest,
  TransitionOrbitalStatePoint as BaseTransitionOrbitalStatePoint
} from "../workbenchDomain";
import {
  countVisibleKeyMatches,
  getEomSteomObject,
  getNboObject,
  getStateColumns,
  getTddftObject,
  isExcitedStateTable
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
type ExcitedTransitionPoint = BaseExcitedTransitionPoint & { cmo: NboCmoPair };
type ExcitedStatePoint = Omit<BaseExcitedStatePoint, "transitions"> & { transitions: ExcitedTransitionPoint[] };
type TransitionOrbitalStatePoint = BaseTransitionOrbitalStatePoint & {
  associationReason: string;
  associationBasis: NtoAssociation<NtoReferenceState>["basis"];
  parserMatchedState: number | null;
  sourceRecord: Record<string, unknown>;
};
type TransitionOrbitalReportProtocolManifest = Omit<BaseTransitionOrbitalReportProtocolManifest, "selectedState" | "coverage"> & {
  selectedState: BaseTransitionOrbitalReportProtocolManifest["selectedState"] & {
    matchedState: number | null;
    parserNearestState: number | null;
    energyAlignment: string;
    associationBasis: string | null;
    associationDetail: string;
    sourceRecord: Record<string, unknown>;
  };
  coverage: BaseTransitionOrbitalReportProtocolManifest["coverage"] & { energyUnknownCount: number; energyReviewCount: number };
};
export function ExcitedStatesWorkspace({
  tables,
  properties,
  visibleKeys
}: {
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
}) {
  const stateTables = tables.filter(isExcitedStateTable);
  const tddft = getTddftObject(properties);
  const cmoLookup = useMemo(() => buildNboCmoLookup(getNboObject(properties)), [properties]);
  const parsedStates = useMemo(() => tddft ? buildTddftStatePoints(tddft, cmoLookup) : [], [tddft, cmoLookup]);
  const [activeId, setActiveId] = useState("");
  const [selectedState, setSelectedState] = useState<number | null>(null);
  const [energyUnit, setEnergyUnit] = useState<"eV" | "nm" | "cm-1">("eV");
  const activeTable = stateTables.find((table) => table.id === activeId) ?? stateTables[0] ?? null;
  const selectedPoint =
    parsedStates.find((point) => point.state === selectedState) ??
    parsedStates.find((point) => (point.oscillator ?? 0) >= 1e-4) ??
    parsedStates[0] ??
    null;
  const interpretationGate = useMemo(
    () => tddft ? buildExcitedInterpretationGate(tddft, parsedStates, selectedPoint) : null,
    [parsedStates, selectedPoint, tddft]
  );
  const reportProtocolRows = useMemo(
    () => tddft && interpretationGate
      ? buildExcitedReportProtocolRows(tddft, parsedStates, selectedPoint, interpretationGate)
      : [],
    [interpretationGate, parsedStates, selectedPoint, tddft]
  );
  const reportProtocolManifest = useMemo(
    () => tddft && interpretationGate
      ? buildExcitedReportProtocolManifest(tddft, parsedStates, selectedPoint, interpretationGate, reportProtocolRows)
      : null,
    [interpretationGate, parsedStates, reportProtocolRows, selectedPoint, tddft]
  );

  useEffect(() => {
    if (stateTables.length && !stateTables.some((table) => table.id === activeId)) {
      setActiveId(stateTables[0].id);
    }
  }, [activeId, stateTables]);

  useEffect(() => {
    if (!parsedStates.length) {
      setSelectedState(null);
      return;
    }
    if (selectedState === null || !parsedStates.some((point) => point.state === selectedState)) {
      const firstBright = parsedStates.find((point) => (point.oscillator ?? 0) >= 1e-4);
      setSelectedState((firstBright ?? parsedStates[0]).state);
    }
  }, [parsedStates, selectedState]);

  if (tddft && parsedStates.length) {
    return (
      <div className="domain-visual-workspace excited-workspace">
        <ExcitedStateHeroPanel tddft={tddft} states={parsedStates} selected={selectedPoint} />
        <ExcitedStateControlsPanel
          states={parsedStates}
          selectedState={selectedPoint?.state ?? null}
          energyUnit={energyUnit}
          onSelectedStateChange={setSelectedState}
          onEnergyUnitChange={setEnergyUnit}
        />
        <ExcitedStateLadder states={parsedStates} selected={selectedPoint} energyUnit={energyUnit} onSelectState={setSelectedState} />
        <ExcitedStateCompositionPanel selected={selectedPoint} />
        <ExcitedStateNtoPanel selected={selectedPoint} />
        <ExcitedStateTrajectoryPanel tddft={tddft} />
        {activeTable && <TablePreview table={activeTable} maxRows={8} />}
        <ModuleAuditDrawer
          title="Excited-state method notes and exports"
          summary="Interpretation gate, report protocol, and root-assignment caveats."
        >
          {interpretationGate && <ExcitedStateGatePanel gate={interpretationGate} />}
          {interpretationGate && <ExcitedStateReportProtocolPanel rows={reportProtocolRows} manifest={reportProtocolManifest} />}
        </ModuleAuditDrawer>
      </div>
    );
  }

  if (!activeTable) {
    return (
      <DomainEmpty
        title="No excited-state energy table was detected"
        body="Excited-state data is available only as structured records or spectra for this selection."
        fallback={properties ? <DomainWorkspace view="excited" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  return (
    <div className="domain-visual-workspace excited-workspace">
      <div className="canvas-toolbar">
        <div>
          <p className="eyebrow">Excited-state analysis</p>
          <h3>{activeTable.title}</h3>
        </div>
        <select value={activeTable.id} title={activeTable.title} onChange={(event) => setActiveId(event.target.value)}>
          {stateTables.map((table) => <option key={table.id} value={table.id}>{compactTableTitle(table.title)}</option>)}
        </select>
      </div>
      <StateDiagnosticsPanel table={activeTable} />
      <StateEnergyChart table={activeTable} />
      <TablePreview table={activeTable} maxRows={10} />
    </div>
  );
}

function StateDiagnosticsPanel({ table }: { table: TableDataset }) {
  const columns = getStateColumns(table);
  const states = buildStatePoints(table).states;
  if (!columns || !states.length) {
    return null;
  }
  const oscillatorRows = states.filter((state) => state.oscillator !== null);
  const bright = oscillatorRows.filter((state) => (state.oscillator ?? 0) > 1e-4);
  const brightest = oscillatorRows.slice().sort((a, b) => (b.oscillator ?? 0) - (a.oscillator ?? 0))[0] ?? null;
  const firstBright = bright.slice().sort((a, b) => a.energy - b.energy)[0] ?? null;
  const minEnergy = Math.min(...states.map((state) => state.energy));
  const maxEnergy = Math.max(...states.map((state) => state.energy));
  return (
    <section className="state-diagnostics-panel">
      <article className="metric-card">
        <span>States</span>
        <strong>{states.length}</strong>
        <small>{columns.energy}</small>
      </article>
      <article className="metric-card">
        <span>Energy span</span>
        <strong>{formatNumber(maxEnergy - minEnergy, 4, "")}</strong>
        <small>{formatNumber(minEnergy, 4, "")} to {formatNumber(maxEnergy, 4, "")}</small>
      </article>
      <article className="metric-card">
        <span>Bright states</span>
        <strong>{bright.length}</strong>
        <small>{oscillatorRows.length ? `${oscillatorRows.length - bright.length} dark/weak` : "no oscillator column"}</small>
      </article>
      <article className="metric-card">
        <span>Brightest state</span>
        <strong>{brightest ? brightest.label : "N/A"}</strong>
        <small>{brightest ? `f=${formatNumber(brightest.oscillator, 5, "")}` : "oscillator strength unavailable"}</small>
      </article>
      <article className="metric-card">
        <span>First bright</span>
        <strong>{firstBright ? firstBright.label : "N/A"}</strong>
        <small>{firstBright ? `${formatNumber(firstBright.energy, 4, "")}, f=${formatNumber(firstBright.oscillator, 5, "")}` : "threshold f > 1e-4"}</small>
      </article>
    </section>
  );
}

function ExcitedStateHeroPanel({
  tddft,
  states,
  selected
}: {
  tddft: Record<string, unknown>;
  states: ExcitedStatePoint[];
  selected: ExcitedStatePoint | null;
}) {
  const summary = getRecord(tddft.summary);
  const bright = states.filter((state) => (state.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF);
  const firstBright = [...bright].sort((a, b) => a.energyEv - b.energyEv)[0] ?? null;
  const brightest = [...states].sort((a, b) => (b.oscillator ?? 0) - (a.oscillator ?? 0))[0] ?? null;
  const ntoReady = states.filter((state) => state.ntoOutputFile).length;
  const rootOrder = summary.final_state_order_matches_root_order;
  const ntoAlignment = summary.nto_root_alignment_consistent;
  return (
    <section className="excited-hero-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">TDDFT / CIS excited states</p>
          <h3>{shortValue(summary.final_method ?? selected?.method ?? "State ladder")} {shortValue(summary.final_manifold ?? selected?.manifold ?? "")}</h3>
        </div>
        <span className={ntoAlignment === false ? "density-badge warn" : "density-badge good"}>
          {ntoAlignment === false ? "NTO alignment check" : ntoReady ? "NTO linked" : "state assignments"}
        </span>
      </div>
      <div className="density-metric-grid">
        <article className="metric-card">
          <span>States</span>
          <strong>{states.length}</strong>
          <small>{shortValue(summary.nroots)} requested root(s)</small>
        </article>
        <article className="metric-card">
          <span>Bright states</span>
          <strong>{bright.length}</strong>
          <small>{`f >= ${BRIGHT_OSCILLATOR_CUTOFF}`}</small>
        </article>
        <article className="metric-card">
          <span>First bright</span>
          <strong>{firstBright?.label ?? "N/A"}</strong>
          <small>{firstBright ? `${formatNumber(firstBright.energyEv, 3, " eV")} / ${formatNumber(firstBright.wavelengthNm, 1, " nm")}` : "not detected"}</small>
        </article>
        <article className="metric-card">
          <span>Brightest</span>
          <strong>{brightest?.label ?? "N/A"}</strong>
          <small>{brightest?.oscillator !== null && brightest ? `f=${formatNumber(brightest.oscillator, 6, "")}` : "oscillator unavailable"}</small>
        </article>
        <article className="metric-card">
          <span>NTO states</span>
          <strong>{ntoReady}</strong>
          <small>{ntoAlignment === false ? "review energy matching" : "matched by parser"}</small>
        </article>
        <article className="metric-card">
          <span>Root order</span>
          <strong>{rootOrder === false ? "Energy-sorted" : rootOrder === true ? "Root-sorted" : "Unknown"}</strong>
          <small>{shortValue(summary.trajectory_class ?? "single point")}</small>
        </article>
      </div>
    </section>
  );
}

function ExcitedStateGatePanel({ gate }: { gate: ExcitedInterpretationGate }) {
  return (
    <section className={`excited-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Excited-state interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Root energies, oscillator strengths, transition moments, orbital terms, and NTO compactness stay together.</span>
      </div>
      <div className="excited-gate-summary-grid">
        <article className={`excited-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="excited-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="excited-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="excited-evidence-grid" aria-label="Excited-state interpretation evidence">
        {gate.evidence.map((row) => (
          <div className={`excited-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="excited-report-grid" aria-label="Excited-state reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`excited-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function ExcitedStateReportProtocolPanel({
  rows,
  manifest
}: {
  rows: ExcitedGateRow[];
  manifest: ExcitedReportProtocolManifest | null;
}) {
  if (!manifest) {
    return null;
  }
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="excited-protocol-panel wb-panel" aria-label="Excited-state report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Excited-state report protocol</p>
          <h3>Root-qualified transition report</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-excited-state-report-protocol.json", "application/json", manifestText)}>
          Export report protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the selected root, vertical evidence, oscillator/transition-moment table, dominant transitions, NTO compactness, root-order risk, spectrum linkage, and photophysics boundary.
      </span>
      <div className="excited-protocol-grid">
        {rows.map((row) => (
          <article className={`excited-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ExcitedStateControlsPanel({
  states,
  selectedState,
  energyUnit,
  onSelectedStateChange,
  onEnergyUnitChange
}: {
  states: ExcitedStatePoint[];
  selectedState: number | null;
  energyUnit: "eV" | "nm" | "cm-1";
  onSelectedStateChange: (state: number) => void;
  onEnergyUnitChange: (unit: "eV" | "nm" | "cm-1") => void;
}) {
  return (
    <section className="excited-control-panel wb-panel">
      <div className="excited-control-grid">
        <label>
          <span>State</span>
          <select value={selectedState ?? ""} onChange={(event) => onSelectedStateChange(Number(event.target.value))}>
            {states.map((state) => (
              <option key={state.state} value={state.state}>
                {state.label} | {formatNumber(state.energyEv, 3, " eV")} | {state.oscillator !== null ? `f=${state.oscillator.toPrecision(4)}` : "f=N/A"}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>Axis</span>
          <select value={energyUnit} onChange={(event) => onEnergyUnitChange(event.target.value as "eV" | "nm" | "cm-1")}>
            <option value="eV">eV</option>
            <option value="nm">nm</option>
            <option value="cm-1">cm-1</option>
          </select>
        </label>
      </div>
      <div className="excited-legend">
        <span><i className="state-swatch bright" /> bright</span>
        <span><i className="state-swatch weak" /> weak</span>
        <span><i className="state-swatch dark" /> dark</span>
      </div>
    </section>
  );
}

function ExcitedStateLadder({
  states,
  selected,
  energyUnit,
  onSelectState
}: {
  states: ExcitedStatePoint[];
  selected: ExcitedStatePoint | null;
  energyUnit: "eV" | "nm" | "cm-1";
  onSelectState: (state: number) => void;
}) {
  const [hovered, setHovered] = useState<ExcitedStatePoint | null>(null);
  const values = states
    .map((state) => excitedEnergyValue(state, energyUnit))
    .filter((value): value is number => value !== null);
  const minValue = Math.min(...values, 0);
  const maxValue = Math.max(...values, 1);
  const span = maxValue - minValue || 1;
  const width = 1040;
  const height = 520;
  const pad = { left: 78, right: 30, top: 38, bottom: 86 };
  const xStep = (width - pad.left - pad.right) / Math.max(states.length, 1);
  const yScale = (value: number) => height - pad.bottom - ((value - minValue) / span) * (height - pad.top - pad.bottom);
  const maxOsc = Math.max(...states.map((state) => state.oscillator ?? 0), BRIGHT_OSCILLATOR_CUTOFF);
  const tickEvery = Math.max(1, Math.ceil(states.length / 18));
  const active = hovered ?? selected;
  return (
    <div className="primary-chart excited-ladder-panel">
      <PlotExportMenu filename="orca-excited-state-ladder" data={states.map((state, index) => ({
        order: index + 1, state: state.state, label: state.label, method: state.method, manifold: state.manifold,
        multiplicity: state.multiplicity, energy_eV: state.energyEv, plot_energy: excitedEnergyValue(state, energyUnit),
        plot_energy_unit: energyUnit, oscillator_strength: state.oscillator
      }))} settings={{ energy_unit: energyUnit, selected_state: selected?.state ?? null, root_count: states.length, width, height }} />
      <svg className="state-svg excited-state-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="TDDFT excited-state ladder">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {states.map((state, index) => {
          const value = excitedEnergyValue(state, energyUnit);
          if (value === null) {
            return null;
          }
          const x = pad.left + index * xStep + xStep / 2;
          const y = yScale(value);
          const osc = state.oscillator ?? 0;
          const stickHeight = maxOsc > 0 ? Math.max(2, (osc / maxOsc) * 58) : 2;
          const selectedClass = selected?.state === state.state ? " selected" : "";
          const tone = stateBrightnessClass(state.oscillator);
          return (
            <g
              key={state.state}
              className={`excited-state-mark ${tone}${selectedClass}`}
              onMouseEnter={() => setHovered(state)}
              onMouseLeave={() => setHovered(null)}
              onClick={() => onSelectState(state.state)}
            >
              <title>{`${state.label}: ${formatExcitedEnergy(state, energyUnit)}, f=${state.oscillator !== null ? state.oscillator.toPrecision(5) : "N/A"}`}</title>
              <line x1={x - 13} x2={x + 13} y1={y} y2={y} className="state-level" />
              <circle cx={x} cy={y} r={state.oscillator && maxOsc > 0 ? 5 + (state.oscillator / maxOsc) * 10 : 5.5} className="state-dot" />
              <line x1={x} x2={x} y1={height - pad.bottom} y2={height - pad.bottom - stickHeight} className="excited-oscillator-stick" />
              {(states.length <= 18 || index % tickEvery === 0 || index === states.length - 1) && (
                <text x={x} y={height - 44} textAnchor="middle" className="axis-label">{state.state}</text>
              )}
            </g>
          );
        })}
        <text x={width / 2} y={height - 16} textAnchor="middle" className="axis-title">state / root order</text>
        <text x={16} y={24} className="axis-title">{energyUnit}</text>
        <text x={width - 180} y={height - 30} className="axis-label">stick height = oscillator strength</text>
      </svg>
      <div className="plot-readout">
        {active
          ? `${active.label}: ${formatExcitedEnergy(active, energyUnit)}, f=${active.oscillator !== null ? active.oscillator.toPrecision(6) : "N/A"}, ${active.significantTransitionCount} significant transition(s)`
          : `Showing ${states.length} excited state(s); levels carry energy, sticks/circles carry oscillator strength.`}
      </div>
    </div>
  );
}

function ExcitedStateCompositionPanel({ selected }: { selected: ExcitedStatePoint | null }) {
  const [rowLimit, setRowLimit] = useState(12);
  if (!selected) {
    return null;
  }
  const maxWeight = Math.max(...selected.transitions.map((transition) => transition.weight ?? 0), 1e-6);
  return (
    <section className="excited-composition-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Selected-state composition</p>
          <h3>{selected.label} | {formatNumber(selected.energyEv, 4, " eV")} | {formatNumber(selected.wavelengthNm, 1, " nm")}</h3>
        </div>
        <span className={`density-badge ${stateBrightnessClass(selected.oscillator) === "bright" ? "good" : "warn"}`}>
          {stateBrightnessLabel(selected.oscillator)}
        </span>
      </div>
      <div className="excited-state-readout">
        <article>
          <span>Multiplicity</span>
          <strong>{shortValue(selected.multiplicity)}</strong>
          <small>{selected.sSquared !== null ? `<S^2> ${formatNumber(selected.sSquared, 4, "")}` : selected.manifold}</small>
        </article>
        <article>
          <span>Oscillator</span>
          <strong>{selected.oscillator !== null ? selected.oscillator.toPrecision(6) : "N/A"}</strong>
          <small>{stateBrightnessLabel(selected.oscillator)}</small>
        </article>
        <article>
          <span>Transition weight</span>
          <strong>{selected.transitionWeight !== null ? selected.transitionWeight.toFixed(3) : "N/A"}</strong>
          <small>{selected.significantTransitionCount} significant term(s)</small>
        </article>
        <article>
          <span>NTO lead pair</span>
          <strong>{selected.ntoOccupation !== null ? selected.ntoOccupation.toFixed(3) : "N/A"}</strong>
          <small>{selected.significantNtoPairCount} significant pair(s)</small>
        </article>
      </div>
      <p className="quiet-text">ORCA orbital indices start at 0; NBO CMO indices start at 1. Character describes the canonical orbital projected onto NBOs.</p>
      <ScientificDetailLimit label="Transition rows" total={selected.transitions.length} limit={rowLimit} onChange={setRowLimit} />
      <button type="button" disabled={!selected.transitions.length} onClick={() => {
        const rows = selected.transitions.map(({ cmo, ...row }) => ({ state: selected.state, label: selected.label, ...row, ...cmoPairExportFields(cmo) }));
        downloadCsv(`orca-state-${selected.state}-transitions.csv`, rows, Object.keys(rows[0] ?? {}));
      }}>Export all transitions</button>
      {selected.transitions.length ? (
        <div className="excited-transition-list">
          {selected.transitions.slice(0, rowLimit || undefined).map((transition, index) => {
            const width = `${Math.max(4, ((transition.weight ?? 0) / maxWeight) * 100)}%`;
            return (
              <div className="excited-transition-row" key={`${transition.from}-${transition.to}-${index}`}>
                <div>
                  <strong>{`${transition.from} -> ${transition.to}`}</strong>
                  <small className="excited-cmo-from" title={cmoEndpointCaption(transition.cmo.from)}>From: {transition.cmo.from.character || transition.cmo.from.status}{transition.cmo.from.nboIndex !== null ? ` [NBO CMO ${transition.cmo.from.nboIndex}${transition.cmo.from.spin}]` : ""}</small>
                  <small className="excited-cmo-to" title={cmoEndpointCaption(transition.cmo.to)}>To: {transition.cmo.to.character || transition.cmo.to.status}{transition.cmo.to.nboIndex !== null ? ` [NBO CMO ${transition.cmo.to.nboIndex}${transition.cmo.to.spin}]` : ""}</small>
                  <small>{transition.reported ? "above ORCA print threshold" : "below print threshold"}</small>
                </div>
                <div className="excited-transition-bar" aria-hidden="true"><span style={{ width }} /></div>
                <code>{transition.weight !== null ? transition.weight.toFixed(5) : "N/A"}</code>
                <small>c={transition.coefficient !== null ? transition.coefficient.toFixed(5) : "N/A"}</small>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="empty-state small">No orbital-transition composition was exposed for this state.</div>
      )}
    </section>
  );
}

function ExcitedStateNtoPanel({ selected }: { selected: ExcitedStatePoint | null }) {
  const [rowLimit, setRowLimit] = useState(12);
  if (!selected) {
    return null;
  }
  const maxOccupation = Math.max(...selected.ntoPairs.map((pair) => pair.occupation ?? 0), 1e-6);
  return (
    <section className="excited-nto-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Natural transition orbitals</p>
          <h3>{selected.ntoOutputFile ? selected.ntoOutputFile : `${selected.label} NTO assignment`}</h3>
        </div>
        <span className={selected.ntoConsistent === true ? "density-badge good" : "density-badge"}>
          {selected.ntoConsistent === false ? "energy mismatch" : selected.ntoPairs.length ? `alignment ${ntoAlignmentLabel(selected.ntoConsistent)}` : "no matched NTO record"}
        </span>
      </div>
      <ScientificDetailLimit label="Selected-state NTO pairs" total={selected.ntoPairs.length} limit={rowLimit} onChange={setRowLimit} />
      <button type="button" disabled={!selected.ntoPairs.length} onClick={() => downloadCsv(`orca-state-${selected.state}-nto-pairs.csv`, selected.ntoPairs.map((row) => ({ state: selected.state, label: selected.label, ...row })), ["state", "label", "from", "to", "occupation", "reported"])}>Export all NTO pairs</button>
      {selected.ntoPairs.length ? (
        <div className="excited-nto-grid">
          <div className="excited-nto-list">
            {selected.ntoPairs.slice(0, rowLimit || undefined).map((pair, index) => {
              const width = `${Math.max(4, ((pair.occupation ?? 0) / maxOccupation) * 100)}%`;
              return (
                <div className="excited-nto-row" key={`${pair.from}-${pair.to}-${index}`}>
                  <div>
                    <strong>{`${pair.from} -> ${pair.to}`}</strong>
                    <small>{pair.reported ? "dominant pair" : "minor pair"}</small>
                  </div>
                  <div className="excited-transition-bar nto" aria-hidden="true"><span style={{ width }} /></div>
                  <code>{pair.occupation !== null ? pair.occupation.toFixed(5) : "N/A"}</code>
                </div>
              );
            })}
          </div>
          <div className="excited-recipe-box">
            <span>NTO plotting</span>
            <code>{selected.ntoOutputFile ? `orca_plot ${selected.ntoOutputFile} -i` : "Request DoNTO true in %tddft"}</code>
            <small>{selected.ntoOutputFile ? "Inspect the saved .nto summary in Raw data → Binary companion files. For surfaces, use the external utility with the donor and acceptor indices shown here." : "Parser will link NTO files when ORCA prints the NTO section."}</small>
          </div>
        </div>
      ) : (
        <div className="empty-state small">No NTO pairs were parsed for this selected state.</div>
      )}
    </section>
  );
}

function ExcitedStateTrajectoryPanel({ tddft }: { tddft: Record<string, unknown> }) {
  const trajectory = getRecord(tddft.trajectory);
  const final = getRecord(trajectory.final_summary);
  const stepSummaries = getArray(trajectory.step_summaries);
  const stateRows = getArray(trajectory.state_rows);
  if (!Object.keys(final).length && !stepSummaries.length && !stateRows.length) {
    return null;
  }
  return (
    <section className="excited-trajectory-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Root and trajectory diagnostics</p>
          <h3>{shortValue(final.trajectory_class ?? trajectory.kind ?? "single-point state set")}</h3>
        </div>
        <span className={(toNumber(final.possible_root_flip_count) ?? 0) > 0 ? "density-badge warn" : "density-badge good"}>
          {(toNumber(final.possible_root_flip_count) ?? 0) > 0 ? "root flip watch" : "root stable"}
        </span>
      </div>
      <div className="casscf-summary-grid compact">
        <article className="metric-card">
          <span>Steps</span>
          <strong>{shortValue(final.step_count ?? stepSummaries.length)}</strong>
          <small>{stateRows.length ? `${stateRows.length} state row(s)` : "single block"}</small>
        </article>
        <article className="metric-card">
          <span>S1 energy</span>
          <strong>{formatNumber(final.final_S1_energy_eV, 4, " eV")}</strong>
          <small>{formatNumber(final.final_S1_wavelength_nm, 1, " nm")}</small>
        </article>
        <article className="metric-card">
          <span>S1 oscillator</span>
          <strong>{formatNumber(final.final_S1_oscillator_strength, 6, "")}</strong>
          <small>max {formatNumber(final.maximum_S1_oscillator_strength, 6, "")}</small>
        </article>
        <article className="metric-card">
          <span>S2-S1 gap</span>
          <strong>{formatNumber(final.final_S2_minus_S1_eV ?? final.minimum_S2_minus_S1_eV, 4, " eV")}</strong>
          <small>{shortValue(final.near_degeneracy_step_count)} near-degenerate step(s)</small>
        </article>
        <article className="metric-card">
          <span>Root flips</span>
          <strong>{shortValue(final.possible_root_flip_count ?? 0)}</strong>
          <small>{shortValue(final.brightest_state_change_count ?? 0)} bright-state change(s)</small>
        </article>
      </div>
    </section>
  );
}

export function TransitionOrbitalsWorkspace({
  properties,
  visibleKeys,
  tables
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
}) {
  const states = useMemo(() => buildTransitionOrbitalStatePoints(properties), [properties]);
  const [selectedId, setSelectedId] = useState("");
  const [energyUnit, setEnergyUnit] = useState<"eV" | "nm" | "cm-1">("eV");
  const selected = states.find((state) => state.id === selectedId) ?? states[0] ?? null;
  const exportRows = useMemo(() => buildTransitionOrbitalExportRows(states), [states]);
  const protocolRows = useMemo(() => selected ? buildTransitionOrbitalProtocolRows(selected, states) : [], [selected, states]);
  const protocolManifest = useMemo(
    () => selected ? buildTransitionOrbitalReportProtocolManifest(selected, states, protocolRows) : null,
    [protocolRows, selected, states]
  );

  useEffect(() => {
    if (!states.length) {
      setSelectedId("");
      return;
    }
    if (!states.some((state) => state.id === selectedId)) {
      setSelectedId(states[0].id);
    }
  }, [states, selectedId]);

  if (!states.length) {
    return (
      <DomainEmpty
        title="No natural transition orbitals were detected"
        body="The Workbench did not find ORCA NTO state blocks in the selected parser payload."
        fallback={properties ? <DomainWorkspace view="transition_orbitals" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  return (
    <div className="domain-visual-workspace nto-workspace">
      <TransitionOrbitalHeroPanel states={states} selected={selected} />
      <TransitionOrbitalControls
        states={states}
        selectedId={selected?.id ?? ""}
        energyUnit={energyUnit}
        exportRows={exportRows}
        onSelectedIdChange={setSelectedId}
        onEnergyUnitChange={setEnergyUnit}
      />
      <TransitionOrbitalLandscape states={states} selected={selected} energyUnit={energyUnit} onSelectState={setSelectedId} />
      <TransitionOrbitalPairPanel selected={selected} />
      <TransitionOrbitalReadinessPanel selected={selected} states={states} />
      <ModuleAuditDrawer
        title="NTO method notes and exports"
        summary="Report protocol, plotting caveats, and transition-density handoff."
      >
        {selected && protocolManifest && <TransitionOrbitalProtocolPanel selected={selected} rows={protocolRows} manifest={protocolManifest} />}
      </ModuleAuditDrawer>
    </div>
  );
}

function TransitionOrbitalHeroPanel({
  states,
  selected
}: {
  states: TransitionOrbitalStatePoint[];
  selected: TransitionOrbitalStatePoint | null;
}) {
  const plotReady = states.filter((state) => state.outputFile).length;
  const alignment = ntoAlignmentCounts(states);
  const leadingValues = states.map((state) => state.leadingOccupation).filter((value): value is number => value !== null);
  const medianLeading = medianNumber(leadingValues);
  const fragmented = states.filter((state) => ntoCompactnessClass(state) === "fragmented").length;
  const effectiveValues = states.map((state) => state.participationRatio).filter((value): value is number => value !== null);
  const maxEffective = effectiveValues.length ? Math.max(...effectiveValues) : null;
  const sourceNames = Array.from(new Set(states.map((state) => state.source))).join(" + ");
  return (
    <section className="nto-hero-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Natural transition orbitals</p>
          <h3>{sourceNames || "Transition-density compression"}</h3>
        </div>
        <span className={alignment.review || alignment.unknown ? "density-badge" : "density-badge good"}>
          {alignment.review ? "alignment review" : alignment.unknown ? "alignment unknown" : "root-aligned"}
        </span>
      </div>
      <div className="nto-metric-grid">
        <article className="nto-metric-card">
          <span>NTO states</span>
          <strong>{states.length}</strong>
          <small>{plotReady} plot-ready file(s)</small>
        </article>
        <article className="nto-metric-card">
          <span>Selected</span>
          <strong>{selected?.label ?? "N/A"}</strong>
          <small>{selected ? `${formatTransitionOrbitalEnergy(selected, "eV")} / ${formatTransitionOrbitalEnergy(selected, "nm")}` : "no state"}</small>
        </article>
        <article className="nto-metric-card">
          <span>Lead occupation</span>
          <strong>{selected?.leadingOccupation !== null && selected ? selected.leadingOccupation.toFixed(3) : "N/A"}</strong>
          <small>median {medianLeading !== null ? medianLeading.toFixed(3) : "N/A"}</small>
        </article>
        <article className="nto-metric-card">
          <span>Effective pairs</span>
          <strong>{selected?.participationRatio !== null && selected ? selected.participationRatio.toFixed(2) : "N/A"}</strong>
          <small>max {maxEffective !== null ? maxEffective.toFixed(2) : "N/A"}</small>
        </article>
        <article className="nto-metric-card">
          <span>Fragmented states</span>
          <strong>{fragmented}</strong>
          <small>{states.length - fragmented} compact/mixed</small>
        </article>
        <article className="nto-metric-card">
          <span>Threshold</span>
          <strong>{selected?.printThreshold !== null && selected ? selected.printThreshold.toExponential(1) : "N/A"}</strong>
          <small>{selected?.significantPairCount ?? 0} significant pair(s)</small>
        </article>
      </div>
    </section>
  );
}

function TransitionOrbitalProtocolPanel({
  selected,
  rows,
  manifest
}: {
  selected: TransitionOrbitalStatePoint;
  rows: TransitionOrbitalProtocolRow[];
  manifest: TransitionOrbitalReportProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className={`nto-protocol-panel ${ntoCompactnessClass(selected)}`} aria-label="NTO report protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">NTO report protocol</p>
          <h3>{selected.label} | transition-density compression</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-transition-orbital-report-protocol.json", "application/json", manifestText)}
        >
          Export NTO protocol
        </button>
      </div>
      <p className="quiet-text">
        Natural transition orbitals compress the 1TDM by singular value decomposition; report compactness, participation ratio, threshold, alignment, and plotting sidecars before assigning donor-hole and acceptor-particle character.
      </p>
      <div className="nto-protocol-grid">
        {rows.map((row) => (
          <article className={`nto-protocol-card ${row.status}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function TransitionOrbitalControls({
  states,
  selectedId,
  energyUnit,
  exportRows,
  onSelectedIdChange,
  onEnergyUnitChange
}: {
  states: TransitionOrbitalStatePoint[];
  selectedId: string;
  energyUnit: "eV" | "nm" | "cm-1";
  exportRows: Record<string, unknown>[];
  onSelectedIdChange: (id: string) => void;
  onEnergyUnitChange: (unit: "eV" | "nm" | "cm-1") => void;
}) {
  const exportColumns = [
    "source",
    "state",
    "matched_state",
    "parser_nearest_state",
    "method",
    "manifold",
    "energy_eV",
    "wavelength_nm",
    "oscillator_strength",
    "output_file",
    "pair",
    "occupation",
    "normalized_occupation",
    "cumulative_occupation",
    "effective_pair_count",
    "energy_alignment",
    "alignment_basis",
    "alignment_detail"
  ];
  return (
    <section className="nto-control-panel wb-panel">
      <div className="nto-control-grid">
        <label>
          <span>State</span>
          <select value={selectedId} onChange={(event) => onSelectedIdChange(event.target.value)}>
            {states.map((state) => (
              <option key={state.id} value={state.id}>
                {state.label} | {formatTransitionOrbitalEnergy(state, "eV")} | lead n={state.leadingOccupation !== null ? state.leadingOccupation.toFixed(3) : "N/A"}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>Axis</span>
          <select value={energyUnit} onChange={(event) => onEnergyUnitChange(event.target.value as "eV" | "nm" | "cm-1")}>
            <option value="eV">eV</option>
            <option value="nm">nm</option>
            <option value="cm-1">cm-1</option>
          </select>
        </label>
        <button type="button" className="nto-export-button" disabled={!exportRows.length} onClick={() => downloadCsv("orca-transition-orbitals.csv", exportRows, exportColumns)}>
          Export NTO CSV
        </button>
      </div>
      <div className="nto-legend">
        <span><i className="nto-swatch compact" /> single-pair</span>
        <span><i className="nto-swatch mixed" /> mixed</span>
        <span><i className="nto-swatch fragmented" /> fragmented</span>
      </div>
    </section>
  );
}

function TransitionOrbitalLandscape({
  states,
  selected,
  energyUnit,
  onSelectState
}: {
  states: TransitionOrbitalStatePoint[];
  selected: TransitionOrbitalStatePoint | null;
  energyUnit: "eV" | "nm" | "cm-1";
  onSelectState: (id: string) => void;
}) {
  const [hovered, setHovered] = useState<TransitionOrbitalStatePoint | null>(null);
  const values = states
    .map((state) => transitionOrbitalEnergyValue(state, energyUnit))
    .filter((value): value is number => value !== null);
  if (!values.length) {
    return null;
  }
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const span = maxValue - minValue || 1;
  const width = 1040;
  const height = 430;
  const pad = { left: 76, right: 34, top: 34, bottom: 82 };
  const xStep = (width - pad.left - pad.right) / Math.max(states.length, 1);
  const yScale = (value: number) => height - pad.bottom - ((value - minValue) / span) * (height - pad.top - pad.bottom);
  const maxEffective = Math.max(...states.map((state) => state.participationRatio ?? 1), 1);
  const tickEvery = Math.max(1, Math.ceil(states.length / 22));
  const active = hovered ?? selected;
  return (
    <section className="nto-landscape-panel wb-panel">
      <div className="primary-chart nto-state-chart">
        <PlotExportMenu filename="orca-nto-state-landscape" data={states.map((state, index) => ({
          order: index + 1, id: state.id, source: state.source, state: state.state, label: state.label,
          energy_eV: state.energyEv, plot_energy: transitionOrbitalEnergyValue(state, energyUnit), plot_energy_unit: energyUnit,
          leading_occupation: state.leadingOccupation, effective_pairs: state.participationRatio
        }))} settings={{ energy_unit: energyUnit, selected_state: selected?.id ?? null, state_count: states.length, width, height }} />
        <svg className="nto-state-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Natural transition orbital state landscape">
          <rect className="chart-bg" width={width} height={height} />
          <line x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} className="axis-line" />
          <line x1={pad.left} x2={pad.left} y1={pad.top} y2={height - pad.bottom} className="axis-line" />
          {states.map((state, index) => {
            const value = transitionOrbitalEnergyValue(state, energyUnit);
            if (value === null) {
              return null;
            }
            const x = pad.left + index * xStep + xStep / 2;
            const y = yScale(value);
            const lead = state.leadingOccupation ?? 0;
            const radius = 5 + Math.min(13, ((state.participationRatio ?? 1) / maxEffective) * 13);
            const stemHeight = Math.max(5, lead * 58);
            const selectedClass = selected?.id === state.id ? " selected" : "";
            const tone = ntoCompactnessClass(state);
            return (
              <g
                key={state.id}
                className={`nto-state-mark ${tone}${selectedClass}`}
                onMouseEnter={() => setHovered(state)}
                onMouseLeave={() => setHovered(null)}
                onClick={() => onSelectState(state.id)}
              >
                <title>{`${state.label}: ${formatTransitionOrbitalEnergy(state, energyUnit)}, lead ${state.leadingPairLabel} n=${state.leadingOccupation !== null ? state.leadingOccupation.toFixed(4) : "N/A"}`}</title>
                <line x1={x} x2={x} y1={height - pad.bottom} y2={height - pad.bottom - stemHeight} className="nto-lead-stick" />
                <line x1={x - 12} x2={x + 12} y1={y} y2={y} className="state-level" />
                <circle cx={x} cy={y} r={radius} className="state-dot" />
                {(states.length <= 22 || index % tickEvery === 0 || index === states.length - 1) && (
                  <text x={x} y={height - 42} textAnchor="middle" className="axis-label">{state.state ?? index + 1}</text>
                )}
              </g>
            );
          })}
          <text x={width / 2} y={height - 16} textAnchor="middle" className="axis-title">ORCA state/root order</text>
          <text x={18} y={24} className="axis-title">{energyUnit}</text>
        </svg>
        <div className="plot-readout">
          {active
            ? `${active.label}: ${formatTransitionOrbitalEnergy(active, energyUnit)}, ${active.leadingPairLabel}, lead n=${active.leadingOccupation !== null ? active.leadingOccupation.toFixed(4) : "N/A"}, effective pairs=${active.participationRatio !== null ? active.participationRatio.toFixed(2) : "N/A"}`
            : `Showing ${states.length} NTO state(s). Compact transitions cluster near one effective donor/acceptor pair.`}
        </div>
      </div>
      <TransitionOrbitalStateRows states={states} selected={selected} onSelectState={onSelectState} />
    </section>
  );
}

function TransitionOrbitalStateRows({
  states,
  selected,
  onSelectState
}: {
  states: TransitionOrbitalStatePoint[];
  selected: TransitionOrbitalStatePoint | null;
  onSelectState: (id: string) => void;
}) {
  const [rowLimit, setRowLimit] = useState(20);
  const rows = states.slice(0, rowLimit || undefined);
  const displayRows = selected && !rows.some((row) => row.id === selected.id) ? [selected, ...rows] : rows;
  return (
    <div className="nto-state-list">
      <ScientificDetailLimit label="NTO states" total={states.length} limit={rowLimit} onChange={setRowLimit} />
      {displayRows.length > rows.length && <p className="quiet-text">Selected state also shown.</p>}
      {displayRows.map((state) => (
        <button
          type="button"
          key={state.id}
          className={`nto-state-row ${selected?.id === state.id ? "selected" : ""}`}
          onClick={() => onSelectState(state.id)}
        >
          <span>{state.label}</span>
          <strong>{state.leadingPairLabel}</strong>
          <small>{formatTransitionOrbitalEnergy(state, "eV")} | n={state.leadingOccupation !== null ? state.leadingOccupation.toFixed(3) : "N/A"} | PR={state.participationRatio !== null ? state.participationRatio.toFixed(2) : "N/A"}</small>
        </button>
      ))}
    </div>
  );
}

function TransitionOrbitalPairPanel({ selected }: { selected: TransitionOrbitalStatePoint | null }) {
  const [rowLimit, setRowLimit] = useState(12);
  if (!selected) {
    return null;
  }
  const rows = selected.pairs.slice(0, rowLimit || undefined);
  const maxOccupation = Math.max(...rows.map((pair) => pair.occupation ?? 0), 1e-6);
  return (
    <section className="nto-pair-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Donor-hole to acceptor-particle pairs</p>
          <h3>{selected.label} | {ntoCompactnessLabel(selected)}</h3>
        </div>
        <span className={`density-badge ${ntoCompactnessClass(selected) === "fragmented" ? "warn" : "good"}`}>
          {selected.significantPairCount} significant pair(s)
        </span>
      </div>
      <div className="excited-state-readout">
        <article>
          <span>Pair count</span>
          <strong>{selected.pairCount}</strong>
          <small>{rows.length} of {selected.pairs.length} parsed row(s) shown by occupation</small>
        </article>
        <article>
          <span>Occupation sum</span>
          <strong>{selected.totalOccupation.toFixed(3)}</strong>
          <small>printed NTO weight</small>
        </article>
        <article>
          <span>Entropy pairs</span>
          <strong>{selected.entropyPairCount !== null ? selected.entropyPairCount.toFixed(2) : "N/A"}</strong>
          <small>TheoDORE-style fragmentation cue</small>
        </article>
        <article>
          <span>Minor-pair tail</span>
          <strong>{selected.tailOccupation !== null ? selected.tailOccupation.toFixed(3) : "N/A"}</strong>
          <small>weight outside significant pairs</small>
        </article>
      </div>
      <ScientificDetailLimit label="NTO pair rows" total={selected.pairs.length} limit={rowLimit} onChange={setRowLimit} />
      {rows.length ? (
        <div className="nto-pair-list">
          {rows.map((pair, index) => {
            const width = `${Math.max(3, ((pair.occupation ?? 0) / maxOccupation) * 100)}%`;
            const spinLabel = pair.fromSpin || pair.toSpin ? `${pair.fromSpin ?? "?"}->${pair.toSpin ?? "?"} spin` : "spin not printed";
            return (
              <div className="nto-pair-row" key={`${pair.from}-${pair.to}-${index}`}>
                <div className="nto-pair-orbitals">
                  <span>hole</span>
                  <strong>{pair.from}</strong>
                  <i aria-hidden="true" />
                  <span>particle</span>
                  <strong>{pair.to}</strong>
                </div>
                <div className="excited-transition-bar nto" aria-hidden="true"><span style={{ width }} /></div>
                <code>n={pair.occupation !== null ? pair.occupation.toFixed(6) : "N/A"}</code>
                <small>{spinLabel} | cumulative {(pair.cumulativeOccupation * 100).toFixed(1)}%</small>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="empty-state small">No donor/acceptor NTO pairs were parsed for this state.</div>
      )}
    </section>
  );
}

function TransitionOrbitalReadinessPanel({
  selected,
  states
}: {
  selected: TransitionOrbitalStatePoint | null;
  states: TransitionOrbitalStatePoint[];
}) {
  if (!selected) {
    return null;
  }
  const leading = selected.pairs[0] ?? null;
  const alignedCount = ntoAlignmentCounts(states).aligned;
  const fileCount = states.filter((state) => state.outputFile).length;
  const command = selected.outputFile ? `orca_plot ${selected.outputFile} -i` : "DoNTO true in %tddft / %mdci";
  return (
    <section className="nto-readiness-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Plot and audit readiness</p>
          <h3>{selected.outputFile ?? `${selected.label} without linked .nto file`}</h3>
        </div>
        <span className={selected.outputFile ? "density-badge good" : "density-badge warn"}>
          {selected.outputFile ? "plot-ready" : "request NTO output"}
        </span>
      </div>
      <div className="nto-readiness-grid">
        <article className="nto-readiness-card command">
          <span>ORCA plotting</span>
          <code>{command}</code>
          <small>{selected.outputFile ? "Cube generation can use the donor/acceptor orbital numbers above." : "The parser will link ORCA NTO sections once printed."}</small>
        </article>
        <article className="nto-readiness-card">
          <span>Leading hole</span>
          <strong>{leading?.from ?? "N/A"}</strong>
          <small>{leading?.fromIndex !== null && leading ? `ORCA index ${leading.fromIndex}` : "no donor orbital"}</small>
        </article>
        <article className="nto-readiness-card">
          <span>Leading particle</span>
          <strong>{leading?.to ?? "N/A"}</strong>
          <small>{leading?.toIndex !== null && leading ? `ORCA index ${leading.toIndex}` : "no acceptor orbital"}</small>
        </article>
        <article className="nto-readiness-card">
          <span>Energy alignment</span>
          <strong>{ntoAlignmentLabel(selected.energyConsistent)}</strong>
          <small>{alignedCount}/{states.length} state(s) aligned within parser tolerance</small>
          <small>{selected.associationReason}</small>
          <small>Printed root {selected.state ?? "not reported"}; matched reference {selected.matchedState ?? "unresolved"}; parser nearest candidate {selected.parserMatchedState ?? "not reported"}.</small>
        </article>
        <article className="nto-readiness-card">
          <span>Files linked</span>
          <strong>{fileCount}</strong>
          <small>{selected.printThreshold !== null ? `print threshold ${selected.printThreshold}` : "threshold unavailable"}</small>
        </article>
      </div>
    </section>
  );
}

function buildTransitionOrbitalProtocolRows(selected: TransitionOrbitalStatePoint, states: TransitionOrbitalStatePoint[]): TransitionOrbitalProtocolRow[] {
  const leading = selected.pairs[0] ?? null;
  const compactness = ntoCompactnessClass(selected);
  const significantPairs = selected.pairs.slice(0, selected.significantPairCount);
  const significantCoverage = significantPairs.reduce((sum, pair) => sum + pair.normalizedOccupation, 0);
  const plotReady = states.filter((state) => state.outputFile).length;
  const alignedCount = ntoAlignmentCounts(states).aligned;
  const command = selected.outputFile ? `orca_plot ${selected.outputFile} -i` : "DoNTO true in %tddft / %mdci";
  return [
    {
      key: "selected-root",
      label: "Selected root",
      value: `${selected.label} / ${formatTransitionOrbitalEnergy(selected, "eV")}`,
      detail: `oscillator ${formatNullableNumber(selected.oscillator, 6)}; wavelength ${formatTransitionOrbitalEnergy(selected, "nm")}`,
      status: selected.energyEv !== null ? "ok" : "warn"
    },
    {
      key: "transition-density-model",
      label: "1TDM / SVD model",
      value: "NTO donor-hole -> particle",
      detail: "Natural transition orbitals are singular-vector pairs of the one-particle transition density matrix.",
      status: "ok"
    },
    {
      key: "compactness",
      label: "Compactness",
      value: `${ntoCompactnessLabel(selected)}; lead n=${formatNullableNumber(selected.leadingOccupation, 4)}`,
      detail: compactness === "compact" ? "single-pair language is reasonable with caveats" : "mixed or fragmented transitions need multiple pair labels",
      status: compactness === "compact" ? "ok" : "warn"
    },
    {
      key: "participation",
      label: "Participation ratio",
      value: `PR ${formatNullableNumber(selected.participationRatio, 2)}; entropy pairs ${formatNullableNumber(selected.entropyPairCount, 2)}`,
      detail: "Participation and entropy pair counts describe how many NTO pairs carry the transition density.",
      status: selected.participationRatio !== null ? "ok" : "warn"
    },
    {
      key: "coverage",
      label: "Significant-pair coverage",
      value: `${selected.significantPairCount}/${selected.pairCount} pair(s); ${(significantCoverage * 100).toFixed(1)}%`,
      detail: `tail occupation ${formatNullableNumber(selected.tailOccupation, 4)} outside the significant printed set`,
      status: significantCoverage >= 0.95 ? "ok" : "warn"
    },
    {
      key: "threshold",
      label: "NTOThresh / print cutoff",
      value: selected.printThreshold !== null ? selected.printThreshold.toExponential(1) : "not parsed",
      detail: "ORCA omits NTO occupations below the threshold, so the tail must travel with reports.",
      status: selected.printThreshold !== null ? "ok" : "warn"
    },
    {
      key: "alignment",
      label: "Root alignment",
      value: ntoAlignmentLabel(selected.energyConsistent),
      detail: `${selected.associationReason} ${alignedCount}/${states.length} state(s) have verified root alignment.`,
      status: selected.energyConsistent === true ? "ok" : selected.energyConsistent === false ? "warn" : "missing"
    },
    {
      key: "sidecar",
      label: ".nto sidecar",
      value: selected.outputFile ?? "request DoNTO",
      detail: selected.outputFile ? `${plotReady}/${states.length} state(s) have linked NTO files` : "Use DoNTO true and NTOStates to generate plot-ready NTO files.",
      status: selected.outputFile ? "ok" : "missing"
    },
    {
      key: "plotting",
      label: "ORCA plotting",
      value: command,
      detail: "The binary reader can inspect the .nto file. Generate hole and particle CUBE grids externally for the same root and record the grid and isovalue.",
      status: selected.outputFile ? "ok" : "warn"
    },
    {
      key: "language",
      label: "Report language",
      value: leading ? `${leading.from} -> ${leading.to}` : "no leading pair",
      detail: "Describe NTO hole/particle character; do not collapse fragmented transition density into one canonical HOMO/LUMO assignment.",
      status: leading ? "ok" : "missing"
    }
  ];
}

function buildTransitionOrbitalReportProtocolManifest(
  selected: TransitionOrbitalStatePoint,
  states: TransitionOrbitalStatePoint[],
  protocolRows: TransitionOrbitalProtocolRow[]
): TransitionOrbitalReportProtocolManifest {
  const command = selected.outputFile ? `orca_plot ${selected.outputFile} -i` : "DoNTO true in %tddft / %mdci";
  return {
    schema: "orca-workbench/transition-orbital-report-protocol.v1",
    selectedState: {
      label: selected.label,
      source: selected.source,
      method: selected.method,
      state: selected.state,
      energyEv: selected.energyEv,
      wavelengthNm: selected.wavelengthNm,
      oscillator: selected.oscillator,
      outputFile: selected.outputFile,
      matchedState: selected.matchedState,
      parserNearestState: selected.parserMatchedState,
      energyAlignment: ntoAlignmentLabel(selected.energyConsistent),
      associationBasis: selected.associationBasis,
      associationDetail: selected.associationReason,
      sourceRecord: selected.sourceRecord
    },
    transitionDensity: {
      model: "Natural transition orbitals from singular value decomposition of the one-particle transition density matrix.",
      pairCount: selected.pairCount,
      significantPairCount: selected.significantPairCount,
      leadingPair: selected.leadingPairLabel,
      leadingOccupation: selected.leadingOccupation,
      totalOccupation: selected.totalOccupation,
      participationRatio: selected.participationRatio,
      entropyPairCount: selected.entropyPairCount,
      tailOccupation: selected.tailOccupation,
      compactnessClass: ntoCompactnessClass(selected),
      pairs: buildTransitionOrbitalExportRows([selected])
    },
    coverage: {
      stateCount: states.length,
      plotReadyCount: states.filter((state) => state.outputFile).length,
      fragmentedCount: states.filter((state) => ntoCompactnessClass(state) === "fragmented").length,
      mixedCount: states.filter((state) => ntoCompactnessClass(state) === "mixed").length,
      compactCount: states.filter((state) => ntoCompactnessClass(state) === "compact").length,
      energyAlignedCount: ntoAlignmentCounts(states).aligned,
      energyUnknownCount: ntoAlignmentCounts(states).unknown,
      energyReviewCount: ntoAlignmentCounts(states).review
    },
    plotting: {
      command,
      requestKeyword: "DoNTO true",
      statesKeyword: "NTOStates state-list, empty means all states",
      thresholdKeyword: "NTOThresh controls printed occupations",
      defaultFormat: "Gaussian_Cube from orca_plot",
      defaultIsovalueAu: 0.03,
      caveat: "Use the external NTO plotting route for both surfaces. Match the grid, isovalue, selected root, method and transition-density analysis."
    },
    reproducibility: {
      protocolRows,
      caveats: [
        "NTOs compress transition density; fragmented states require more than one donor-hole/particle pair in the assignment.",
        "NTO occupation thresholds hide small terms, so threshold and tail occupation must be reported.",
        "NTO surfaces are figure artifacts and need sidecar file, isovalue, grid, phase/color convention, and root alignment.",
        "Canonical orbital terms, NTO pairs, oscillator strengths, and simulated spectrum envelopes answer different questions and should remain separate."
      ],
      exports: [
        "orca-transition-orbital-report-protocol.json",
        "orca-transition-orbitals.csv"
      ],
      researchAnchors: [
        "ORCA 6.1 TDDFT manual: DoNTO, NTOStates, NTOThresh, saved .nto files, and multi-pair interpretation examples",
        "TheoDORE transition-density analysis: NTOs as SVD of the 1TDM, participation ratio, and entropy pair count",
        "ORCA 6.1 plotting manual: orca_plot and cube/plt orbital surface generation"
      ]
    }
  };
}

export function StateEnergyChart({ table }: { table: TableDataset }) {
  const columns = getStateColumns(table);
  const [hovered, setHovered] = useState<StatePoint | null>(null);
  if (!columns) {
    return <div className="empty-state">This table does not contain state/root energy columns.</div>;
  }
  const states = buildStatePoints(table).states;
  if (!states.length) {
    return <div className="empty-state">No numeric state energies were found.</div>;
  }
  const minEnergy = Math.min(...states.map((state) => state.energy), 0);
  const maxEnergy = Math.max(...states.map((state) => state.energy), 1);
  const span = maxEnergy - minEnergy || 1;
  const width = 1040;
  const height = 520;
  const pad = { left: 72, right: 28, top: 36, bottom: 66 };
  const xStep = (width - pad.left - pad.right) / Math.max(states.length, 1);
  const yScale = (value: number) => height - pad.bottom - ((value - minEnergy) / span) * (height - pad.top - pad.bottom);
  const maxOsc = Math.max(...states.map((state) => state.oscillator ?? 0), 0);
  const tickEvery = Math.max(1, Math.ceil(states.length / 16));
  return (
    <div className="primary-chart">
      <PlotExportMenu filename="orca-state-energy-ladder" data={states.map((state) => ({ ...state, energy_column: columns.energy }))}
        settings={{ parser_path: table.path, energy_column: columns.energy, state_count: states.length, width, height }} />
      <svg className="state-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Excited state energy ladder">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {states.map((state, index) => {
          const x = pad.left + index * xStep + xStep / 2;
          const y = yScale(state.energy);
          const radius = state.oscillator && maxOsc > 0 ? 5 + (state.oscillator / maxOsc) * 12 : 6;
          return (
            <g key={`${state.row}-${state.label}`} onMouseEnter={() => setHovered(state)} onMouseLeave={() => setHovered(null)}>
              <line x1={x - 14} x2={x + 14} y1={y} y2={y} className="state-level" />
              <circle cx={x} cy={y} r={radius} className="state-dot" />
              {(states.length <= 18 || index % tickEvery === 0 || index === states.length - 1) && (
                <text x={x} y={height - 32} textAnchor="middle" className="axis-label">{index + 1}</text>
              )}
            </g>
          );
        })}
        <text x={width / 2} y={height - 10} textAnchor="middle" className="axis-title">state order</text>
        <text x={16} y={24} className="axis-title">{columns.energy}</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `${hovered.label}: ${columns.energy}=${shortValue(hovered.energy)}${hovered.oscillator !== null ? `, oscillator=${shortValue(hovered.oscillator)}` : ""}`
          : `Showing ${states.length} state(s). Circle size reflects oscillator strength when available.`}
      </div>
    </div>
  );
}

function buildStatePoints(table: TableDataset) {
  const columns = getStateColumns(table);
  if (!columns) {
    return { columns: null, states: [] as StatePoint[] };
  }
  const states = table.rows
    .map((row, index) => {
      const energy = toNumber(row[columns.energy]);
      if (energy === null) {
        return null;
      }
      const state = columns.state ? String(row[columns.state] ?? index + 1) : String(index + 1);
      const root = columns.root ? String(row[columns.root] ?? "") : "";
      return {
        label: root ? `State ${state} / root ${root}` : `State ${state}`,
        energy,
        oscillator: columns.oscillator ? toNumber(row[columns.oscillator]) : null,
        row: index + 1
      };
    })
    .filter((point): point is StatePoint => point !== null);
  return { columns, states };
}

function buildExcitedReportProtocolRows(
  tddft: Record<string, unknown>,
  states: ExcitedStatePoint[],
  selected: ExcitedStatePoint | null,
  gate: ExcitedInterpretationGate
): ExcitedGateRow[] {
  const summary = getRecord(tddft.summary);
  const spectra = getRecord(tddft.spectra);
  const absorption = getRecord(spectra.absorption_electric_dipole);
  const absorptionRows = getArray(absorption.transitions).filter(isPlainObject);
  const trajectorySummary = getRecord(getRecord(tddft.trajectory).final_summary);
  const oscillatorRows = states.filter((state) => state.oscillator !== null);
  const brightStates = states.filter((state) => (state.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF);
  const transitionCoverage = states.filter((state) => state.transitions.length > 0).length;
  const ntoCoverage = states.filter((state) => state.ntoPairs.length > 0).length;
  const ntoFiles = states.filter((state) => state.ntoOutputFile).length;
  const selectedTransition = selected?.transitions[0] ?? null;
  const selectedNto = selected?.ntoPairs[0] ?? null;
  const selectedCompactness = selected ? excitedStateNtoCompactnessLabel(selected) : "NTO missing";
  const selectedNtoClass = selected ? excitedStateNtoCompactnessClass(selected) : "missing";
  const selectedNtoTone: ExcitedGateTone = selectedNtoClass === "compact" ? "good" : selectedNtoClass === "missing" ? "muted" : "warn";
  const rootOrder = summary.final_state_order_matches_root_order;
  const ntoAlignment = summary.nto_root_alignment_consistent;
  const rootFlipCount = toNumber(trajectorySummary.possible_root_flip_count) ?? 0;
  const brightStateChanges = toNumber(trajectorySummary.brightest_state_change_count) ?? 0;
  const nearDegenerateSteps = toNumber(trajectorySummary.near_degeneracy_step_count);
  const hasRootRisk = ntoAlignment === false || rootOrder === false || rootFlipCount > 0 || brightStateChanges > 0;
  const selectedEnergy = selected
    ? `${formatNumber(selected.energyEv, 3, " eV")}${selected.wavelengthNm !== null ? ` / ${formatNumber(selected.wavelengthNm, 1, " nm")}` : ""}`
    : "not selected";

  return [
    {
      key: "selected-root-provenance",
      label: "Selected root",
      value: selected ? `${selected.method} ${selected.label}` : "no root selected",
      detail: selected
        ? `${selectedEnergy}; f=${formatNullableNumber(selected.oscillator, 6)}; ${selected.manifold || "manifold"} multiplicity ${shortValue(selected.multiplicity)}.`
        : "Select one root before assigning a band, state character, or photophysical claim.",
      tone: selected && selected.oscillator !== null ? "good" : "muted"
    },
    {
      key: "vertical-root-ladder",
      label: "Vertical root ladder",
      value: `${states.length} root(s)`,
      detail: `Report NRoots ${shortValue(summary.nroots ?? states.length)}, state/root order, energy units, and the fact that these are vertical electronic states.`,
      tone: states.length ? "good" : "muted"
    },
    {
      key: "oscillator-transition-moment",
      label: "Oscillator / transition moment",
      value: `${brightStates.length} bright of ${oscillatorRows.length}`,
      detail: "Use ORCA OPS oscillator strengths and electric transition-dipole/momentum components as absorption evidence; do not reuse f as fluorescence yield.",
      tone: oscillatorRows.length ? (brightStates.length ? "good" : "warn") : "muted"
    },
    {
      key: "dominant-transition-assignment",
      label: "Dominant transitions",
      value: selectedTransition ? `${selectedTransition.from} -> ${selectedTransition.to}` : `${transitionCoverage}/${states.length} covered`,
      detail: selectedTransition
        ? `Lead coefficient/weight ${formatNullableNumber(selectedTransition.weight, 5)}; keep ORCA TPrint/print-threshold context with Ï€-Ï€*, n-Ï€*, CT, or mixed labels.`
        : "Orbital-transition rows are needed before reducing the root to a one-electron assignment.",
      tone: selectedTransition ? "good" : transitionCoverage ? "warn" : "muted"
    },
    {
      key: "nto-compactness",
      label: "NTO compactness",
      value: selected ? selectedCompactness : `${ntoCoverage}/${states.length} root(s)`,
      detail: selectedNto
        ? `Lead NTO ${selectedNto.from} -> ${selectedNto.to}, occupation ${formatNullableNumber(selectedNto.occupation, 4)}; ${ntoFiles} plot-ready file(s).`
        : "Use NTO occupations/participation as transition-density compression; fragmented roots need more than a single orbital label.",
      tone: selectedNto ? selectedNtoTone : "warn"
    },
    {
      key: "root-order-risk",
      label: "Root-order risk",
      value: hasRootRisk ? "review" : "aligned",
      detail: `${rootFlipCount} possible root flip(s), ${brightStateChanges} bright-state change(s)${nearDegenerateSteps !== null ? `, ${nearDegenerateSteps} near-degenerate step(s)` : ""}; trajectory/root-homing caveat travels with optimized-state claims.`,
      tone: hasRootRisk ? "warn" : "good"
    },
    {
      key: "spectrum-linkage",
      label: "Spectrum linkage",
      value: `${absorptionRows.length} absorption row(s)`,
      detail: "Link the chosen root to stick contributors, broadening model, shift, and spectrum-module envelope without confusing simulated band shape with raw roots.",
      tone: absorptionRows.length ? "good" : "muted"
    },
    {
      key: "photophysics-boundary",
      label: "Photophysics boundary",
      value: "vertical, not yield",
      detail: gate.caveat,
      tone: "warn"
    },
    {
      key: "export-handoff",
      label: "Export handoff",
      value: selected?.ntoOutputFile ? "figure-ready NTO link" : "protocol JSON",
      detail: selected?.ntoOutputFile
        ? `Preserve ${selected.ntoOutputFile}, isovalue/plot settings, selected root, and assignment rows in the figure/report handoff.`
        : "Export this protocol with the parser payload; request NTO output when a donor-hole/particle figure is needed.",
      tone: selected?.ntoOutputFile ? "good" : "warn"
    }
  ];
}

function buildExcitedReportProtocolManifest(
  tddft: Record<string, unknown>,
  states: ExcitedStatePoint[],
  selected: ExcitedStatePoint | null,
  gate: ExcitedInterpretationGate,
  protocolRows: ExcitedGateRow[]
): ExcitedReportProtocolManifest {
  const summary = getRecord(tddft.summary);
  const spectra = getRecord(tddft.spectra);
  const absorption = getRecord(spectra.absorption_electric_dipole);
  const absorptionRows = getArray(absorption.transitions).filter(isPlainObject);
  const trajectorySummary = getRecord(getRecord(tddft.trajectory).final_summary);
  const oscillatorRows = states.filter((state) => state.oscillator !== null);
  const brightStates = states.filter((state) => (state.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF);
  const firstBright = brightStates.slice().sort((a, b) => a.energyEv - b.energyEv)[0] ?? null;
  const brightest = oscillatorRows.slice().sort((a, b) => (b.oscillator ?? 0) - (a.oscillator ?? 0))[0] ?? null;
  const transitionCoverage = states.filter((state) => state.transitions.length > 0).length;
  const ntoCoverage = states.filter((state) => state.ntoPairs.length > 0).length;
  const ntoFiles = states.filter((state) => state.ntoOutputFile).length;
  const selectedTransition = selected?.transitions[0] ?? null;
  const selectedNto = selected?.ntoPairs[0] ?? null;
  const rootOrder = summary.final_state_order_matches_root_order === false
    ? "energy-sorted"
    : summary.final_state_order_matches_root_order === true ? "root-sorted" : "unknown";
  const ntoAlignment = typeof summary.nto_root_alignment_consistent === "boolean" ? summary.nto_root_alignment_consistent : null;
  const rootFlipCount = toNumber(trajectorySummary.possible_root_flip_count) ?? 0;
  const brightStateChanges = toNumber(trajectorySummary.brightest_state_change_count) ?? 0;
  const nearDegenerateSteps = toNumber(trajectorySummary.near_degeneracy_step_count);
  const s2s1Gap = firstNumber(trajectorySummary.final_S2_minus_S1_eV, trajectorySummary.minimum_S2_minus_S1_eV);
  const selectedCompactness = selected ? excitedStateNtoCompactnessLabel(selected) : "NTO missing";

  return {
    schema: "orca-workbench/excited-state-report-protocol.v1",
    source: {
      method: shortValue(summary.final_method ?? selected?.method ?? "TDDFT/CIS"),
      manifold: shortValue(summary.final_manifold ?? selected?.manifold ?? "unknown"),
      requestedRoots: shortValue(summary.nroots ?? states.length),
      stateCount: states.length,
      oscillatorRowCount: oscillatorRows.length,
      transitionCoverage,
      ntoCoverage,
      rootOrder
    },
    selectedRoot: selected ? {
      label: selected.label,
      state: selected.state,
      method: selected.method,
      manifold: selected.manifold,
      multiplicity: selected.multiplicity,
      energyEv: selected.energyEv,
      energyCm1: selected.energyCm1,
      wavelengthNm: selected.wavelengthNm,
      oscillator: selected.oscillator,
      brightness: stateBrightnessLabel(selected.oscillator),
      sSquared: selected.sSquared,
      leadTransition: selectedTransition ? {
        from: selectedTransition.from,
        to: selectedTransition.to,
        weight: selectedTransition.weight,
        coefficient: selectedTransition.coefficient
      } : null,
      leadNto: selectedNto ? {
        from: selectedNto.from,
        to: selectedNto.to,
        occupation: selectedNto.occupation,
        compactness: selectedCompactness,
        outputFile: selected.ntoOutputFile
      } : null
    } : null,
    transitionEvidence: {
      brightStateCount: brightStates.length,
      firstBright: firstBright ? { label: firstBright.label, energyEv: firstBright.energyEv, oscillator: firstBright.oscillator } : null,
      brightest: brightest ? { label: brightest.label, energyEv: brightest.energyEv, oscillator: brightest.oscillator } : null,
      dominantTransitionRows: selected?.significantTransitionCount ?? 0,
      printThresholdCaveat: "ORCA omits small wavefunction-composition coefficients unless TPrint is tightened; assignment labels must state the effective threshold."
    },
    ntoEvidence: {
      plotReadyCount: ntoFiles,
      selectedCompactness,
      selectedPairCount: selected?.significantNtoPairCount ?? 0,
      transitionDensityCaveat: "NTO occupations compress the 1TDM; fragmented or high-participation transitions should not be described by one donor/acceptor orbital pair."
    },
    spectrumLinkage: {
      absorptionRowCount: absorptionRows.length,
      broadeningCaveat: "Stick transitions, broadening model, global shift, and experimental comparison belong in the spectrum simulation protocol, not in the raw root table."
    },
    trajectoryRisk: {
      rootOrder,
      ntoAlignmentConsistent: ntoAlignment,
      rootFlipCount,
      brightStateChangeCount: brightStateChanges,
      nearDegenerateStepCount: nearDegenerateSteps,
      s2s1GapEv: s2s1Gap
    },
    reproducibility: {
      protocolRows,
      caveats: [
        gate.caveat,
        "Report root number, method, manifold, model chemistry, vertical energy, wavelength, oscillator strength, transition-moment evidence, dominant configurations, and NTO compactness together.",
        "For optimized excited states or scans, review root following/root flipping before carrying labels across geometries."
      ],
      exports: [
        "orca-excited-state-report-protocol.json",
        selected?.ntoOutputFile ?? "NTO output file not linked",
        "spectrum simulation protocol when assigning bands or envelopes"
      ]
    }
  };
}

function buildExcitedInterpretationGate(
  tddft: Record<string, unknown>,
  states: ExcitedStatePoint[],
  selected: ExcitedStatePoint | null
): ExcitedInterpretationGate {
  const summary = getRecord(tddft.summary);
  const spectra = getRecord(tddft.spectra);
  const absorption = getRecord(spectra.absorption_electric_dipole);
  const absorptionRows = getArray(absorption.transitions).filter(isPlainObject);
  const trajectory = getRecord(tddft.trajectory);
  const trajectorySummary = getRecord(trajectory.final_summary);
  const oscillatorRows = states.filter((state) => state.oscillator !== null);
  const brightStates = states.filter((state) => (state.oscillator ?? 0) >= BRIGHT_OSCILLATOR_CUTOFF);
  const firstBright = brightStates.slice().sort((a, b) => a.energyEv - b.energyEv)[0] ?? null;
  const brightest = states.slice().sort((a, b) => (b.oscillator ?? 0) - (a.oscillator ?? 0))[0] ?? null;
  const transitionCoverage = states.filter((state) => state.transitions.length > 0).length;
  const ntoCoverage = states.filter((state) => state.ntoPairs.length > 0).length;
  const ntoFiles = states.filter((state) => state.ntoOutputFile).length;
  const rootOrder = summary.final_state_order_matches_root_order;
  const ntoAlignment = summary.nto_root_alignment_consistent;
  const rootFlipCount = toNumber(trajectorySummary.possible_root_flip_count) ?? 0;
  const brightStateChanges = toNumber(trajectorySummary.brightest_state_change_count) ?? 0;
  const nearDegenerateSteps = toNumber(trajectorySummary.near_degeneracy_step_count);
  const s2s1Gap = firstNumber(trajectorySummary.final_S2_minus_S1_eV, trajectorySummary.minimum_S2_minus_S1_eV);
  const selectedBrightness = stateBrightnessClass(selected?.oscillator ?? null);
  const selectedNtoClass = selected ? excitedStateNtoCompactnessClass(selected) : "missing";
  const selectedNtoTone: ExcitedGateTone = selectedNtoClass === "compact" ? "good" : selectedNtoClass === "missing" ? "muted" : "warn";
  const hasRootWarning = ntoAlignment === false || rootFlipCount > 0 || brightStateChanges > 0;
  const tone: ExcitedGateTone = !states.length || !oscillatorRows.length || transitionCoverage === 0
    ? "muted"
    : hasRootWarning || selectedNtoClass === "fragmented"
      ? "warn"
      : "good";
  const verdict = !states.length
    ? "Excited-state payload needs parsed roots before interpretation"
    : !oscillatorRows.length
      ? "Excited roots need oscillator-strength evidence"
      : hasRootWarning
        ? "Root assignment needs review before photophysical claims"
        : selectedNtoClass === "fragmented"
          ? "Selected root is transition-density fragmented"
          : "Vertical root assignment is ready with stated caveats";
  const claim = !selected
    ? "Do not assign bands until a root with energy, intensity, and composition evidence is selected."
    : selectedBrightness === "bright"
      ? `${selected.label} can be discussed as an electric-dipole bright vertical transition when the oscillator strength, transition-moment table, and dominant orbital/NTO assignment are quoted.`
      : selectedBrightness === "weak"
        ? `${selected.label} is weak under the parsed oscillator-strength table; treat it as a possible shoulder or hidden contributor, not the main absorption band.`
        : `${selected.label} is dark in the parsed electric-dipole table; do not make an absorption-band claim without other intensity mechanisms or experimental context.`;
  const recommendation = !selected
    ? "Select the band/root of interest, then report method, manifold, root number, energy, wavelength, oscillator strength, dominant terms, and NTO compactness."
    : selectedNtoClass === "missing"
      ? "Request or preserve NTO output for this root; orbital-term weights alone can be hard to interpret for mixed excitations."
      : "For publication, pair this root with its spectrum peak contributors, NTO donor-hole/particle pair, root-order caveat, and solvent/model provenance.";
  const caveat = "TDDFT/CIS vertical excitations are method-dependent transition-density models; oscillator strength is transition-moment evidence, not fluorescence yield or an experimental spectrum.";

  const energyValues = states.map((state) => state.energyEv);
  const energySpan = energyValues.length ? Math.max(...energyValues) - Math.min(...energyValues) : null;
  const selectedEnergy = selected ? `${formatNumber(selected.energyEv, 3, " eV")}${selected.wavelengthNm !== null ? ` / ${formatNumber(selected.wavelengthNm, 1, " nm")}` : ""}` : "not selected";
  const selectedTransition = selected?.transitions[0] ?? null;
  const selectedNto = selected?.ntoPairs[0] ?? null;

  const evidence: ExcitedGateRow[] = [
    {
      key: "root-coverage",
      label: "Root ladder coverage",
      value: `${states.length} state(s)`,
      detail: `${shortValue(summary.nroots ?? states.length)} requested root(s); energy span ${energySpan !== null ? formatNumber(energySpan, 3, " eV") : "N/A"}.`,
      tone: states.length ? "good" : "muted"
    },
    {
      key: "oscillator-coverage",
      label: "Oscillator / transition-moment evidence",
      value: `${brightStates.length} bright of ${oscillatorRows.length}`,
      detail: brightest
        ? `Brightest parsed root is ${brightest.label} with f=${formatNullableNumber(brightest.oscillator, 6)}; first bright is ${firstBright?.label ?? "N/A"}.`
        : "ORCA OPS/TDDFT intensity rows are required before assigning absorption strength.",
      tone: oscillatorRows.length ? (brightStates.length ? "good" : "warn") : "muted"
    },
    {
      key: "selected-root",
      label: "Selected root",
      value: selected ? `${selected.label}, ${stateBrightnessLabel(selected.oscillator)}` : "none",
      detail: selected ? `${selectedEnergy}; f=${formatNullableNumber(selected.oscillator, 6)}.` : "Select a state to qualify a band assignment.",
      tone: selected ? (selectedBrightness === "bright" ? "good" : "warn") : "muted"
    },
    {
      key: "composition",
      label: "Canonical composition",
      value: `${transitionCoverage}/${states.length} root(s)`,
      detail: selectedTransition
        ? `${selected?.label ?? "Selected root"} lead term ${selectedTransition.from} -> ${selectedTransition.to}, weight ${formatNullableNumber(selectedTransition.weight, 4)}; ORCA omits terms below the print threshold.`
        : "Dominant orbital-transition weights are needed before reducing a root to a one-electron picture.",
      tone: transitionCoverage ? "good" : "muted"
    },
    {
      key: "nto",
      label: "NTO / transition-density compactness",
      value: selected ? excitedStateNtoCompactnessLabel(selected) : `${ntoCoverage} root(s)`,
      detail: selectedNto
        ? `Lead NTO ${selectedNto.from} -> ${selectedNto.to}, occupation ${formatNullableNumber(selectedNto.occupation, 4)}; ${ntoFiles} plot-ready file(s).`
        : `${ntoCoverage} root(s) have NTO pairs; NTOs compress the transition density and reveal mixed or fragmented character.`,
      tone: selectedNtoTone
    },
    {
      key: "alignment",
      label: "Root order and trajectory",
      value: ntoAlignment === false || rootFlipCount > 0 ? "review" : rootOrder === false ? "energy-sorted" : "aligned",
      detail: `${rootFlipCount} possible root flip(s), ${brightStateChanges} bright-state change(s)${nearDegenerateSteps !== null ? `, ${nearDegenerateSteps} near-degenerate step(s)` : ""}${s2s1Gap !== null ? `; S2-S1 ${formatNumber(s2s1Gap, 4, " eV")}` : ""}.`,
      tone: hasRootWarning || rootOrder === false ? "warn" : "good"
    },
    {
      key: "spectrum-link",
      label: "Spectrum linkage",
      value: `${absorptionRows.length} absorption row(s)`,
      detail: "Keep sticks, broadening assumptions, and peak contributors separate from the vertical root list.",
      tone: absorptionRows.length ? "good" : "muted"
    },
    {
      key: "spin",
      label: "Spin / manifold label",
      value: selected ? `${shortValue(selected.manifold || "manifold")} ${shortValue(selected.multiplicity)}` : shortValue(summary.final_manifold ?? "unknown"),
      detail: selected?.sSquared !== null && selected ? `<S^2> ${formatNumber(selected.sSquared, 4, "")}; spin/multiplicity labels travel with root assignments.` : "Use method and manifold labels when mixing singlet, triplet, spin-flip, EOM, or STEOM results.",
      tone: selected && selected.multiplicity !== null ? "good" : "warn"
    }
  ];

  const reportRows: ExcitedGateRow[] = [
    {
      key: "root-report",
      label: "Minimum root report",
      value: selected ? `${selected.method}, ${selected.label}` : "method + root",
      detail: "Report method/manifold, root index, vertical energy, wavelength, oscillator strength, and whether length/velocity or other transition-moment terms were used.",
      tone: selected && selected.oscillator !== null ? "good" : "warn"
    },
    {
      key: "assignment-report",
      label: "Assignment report",
      value: selectedTransition ? `${selectedTransition.from} -> ${selectedTransition.to}` : "needs terms",
      detail: "Quote dominant orbital-transition weights and the ORCA print threshold before calling a state Ï€-Ï€*, n-Ï€*, CT, or mixed.",
      tone: selectedTransition ? "good" : "muted"
    },
    {
      key: "nto-report",
      label: "NTO report",
      value: selectedNto ? `${formatNullableNumber(selectedNto.occupation, 3)} lead occupation` : "NTO missing",
      detail: "Use donor-hole/particle pairs and plot-ready files for figures; report isovalue and file provenance for surfaces.",
      tone: selectedNto ? selectedNtoTone : "warn"
    },
    {
      key: "photophysics-caveat",
      label: "Photophysics caveat",
      value: "vertical, not yield",
      detail: "Absorption intensity does not by itself prove fluorescence, lifetime, state ordering after relaxation, or experimental band shape.",
      tone: "warn"
    }
  ];

  return { tone, verdict, claim, recommendation, caveat, evidence, reportRows };
}

function excitedStateNtoCompactnessClass(state: ExcitedStatePoint): "compact" | "mixed" | "fragmented" | "missing" {
  const lead = state.ntoOccupation ?? 0;
  if (!state.ntoPairs.length) {
    return "missing";
  }
  if (lead >= 0.85 && state.significantNtoPairCount <= 2) {
    return "compact";
  }
  if (lead >= 0.55 && state.significantNtoPairCount <= 4) {
    return "mixed";
  }
  return "fragmented";
}

function excitedStateNtoCompactnessLabel(state: ExcitedStatePoint) {
  const compactness = excitedStateNtoCompactnessClass(state);
  if (compactness === "compact") {
    return "compact transition density";
  }
  if (compactness === "mixed") {
    return "mixed NTO character";
  }
  if (compactness === "fragmented") {
    return "fragmented transition density";
  }
  return "NTO missing";
}

function excitedStateLabel(state: number, multiplicity: number | null) {
  if (multiplicity === 1) return `S${state}`;
  if (multiplicity === 3) return `T${state}`;
  return multiplicity !== null ? `State ${state} (multiplicity ${multiplicity})` : `State ${state} (multiplicity unknown)`;
}

function ScientificDetailLimit({ label, total, limit, onChange }: { label: string; total: number; limit: number; onChange: (value: number) => void }) {
  const choices = Array.from(new Set([12, 20, 50, 100, limit])).filter((value) => value > 0).sort((a, b) => a - b);
  return <div className="scientific-toolbar">
    <label>{label}<select aria-label={label} value={limit} onChange={(event) => onChange(Number(event.target.value))}>
      {choices.map((value) => <option key={value} value={value}>{value}</option>)}
      <option value={0}>All {total}</option>
    </select></label>
    <span className="quiet-text">Showing {limit ? Math.min(limit, total) : total} of {total}</span>
  </div>;
}

function buildTddftStatePoints(tddft: Record<string, unknown>, cmoLookup: NboCmoLookup = buildNboCmoLookup(null)): Array<ExcitedStatePoint & { blockIndex: number | null }> {
  const finalBlock = getRecord(tddft.final_excited_state_block);
  const states = getArray(finalBlock.states).filter(isPlainObject);
  const spectra = getRecord(tddft.spectra);
  const absorption = getRecord(spectra.absorption_electric_dipole);
  const spectrumRows = getArray(absorption.transitions).filter(isPlainObject);
  const ntoStates = getArray(tddft.nto_states).filter(isPlainObject);
  const references = states.map((state, index) => ({
    sourceState: state,
    state: toNumber(state.state) ?? index + 1,
    energyEv: firstNumber(state.energy_eV, state.energy_ev, state.de_ev),
    method: String(state.method ?? finalBlock.method ?? "TDDFT/CIS"),
    manifold: String(state.manifold ?? finalBlock.manifold ?? ""),
    multiplicity: firstNumber(state.multiplicity, finalBlock.multiplicity),
    blockIndex: firstNumber(state.block_index, finalBlock.block_index)
  })).filter((reference): reference is typeof reference & { energyEv: number } => reference.energyEv !== null);
  const associations = ntoStates.map(row => ({ row, association: resolveNtoAssociation(row, references) }));
  return references
    .map((reference) => {
      const state = reference.sourceState;
      const { state: stateNumber, energyEv } = reference;
      const spectrum = findAssignedSpectrumRow(spectrumRows, reference, references);
      const ntoMatches = associations.filter(item => item.association.matched === reference);
      const ntoMatch = ntoMatches.length === 1 ? ntoMatches[0] : null;
      const nto = ntoMatch?.row;
      const transitions = buildExcitedTransitions(
        getArray(state.transitions).length ? getArray(state.transitions) : getArray(state.significant_transitions), cmoLookup
      );
      const ntoPairs = buildExcitedNtoPairs(
        getArray(nto?.pairs).length ? getArray(nto?.pairs) : getArray(nto?.significant_pairs)
      );
      const transitionWeight = transitions.length
        ? transitions.reduce((sum, transition) => sum + (transition.weight ?? 0), 0)
        : null;
      const leadNto = ntoPairs.slice().sort((a, b) => (b.occupation ?? 0) - (a.occupation ?? 0))[0] ?? null;
      return {
        state: stateNumber,
        label: excitedStateLabel(stateNumber, reference.multiplicity),
        method: reference.method,
        manifold: reference.manifold,
        multiplicity: reference.multiplicity,
        blockIndex: reference.blockIndex,
        energyEv,
        energyCm1: firstNumber(state.energy_cm1, spectrum?.energy_cm1),
        wavelengthNm: firstNumber(state.wavelength_nm, spectrum?.wavelength_nm, energyEv > 0 ? EV_NM_PRODUCT / energyEv : null),
        oscillator: firstNumber(state.oscillator_strength, state.fosc, spectrum?.oscillator_strength),
        energyRank: toNumber(state.energy_rank),
        sSquared: firstNumber(state.s_squared, state.s2),
        transitions,
        transitionWeight,
        significantTransitionCount: toNumber(state.significant_transition_count) ?? transitions.filter((transition) => (transition.weight ?? 0) >= 0.1).length,
        ntoPairs,
        ntoOccupation: leadNto?.occupation ?? null,
        significantNtoPairCount: toNumber(nto?.significant_pair_count) ?? ntoPairs.filter((pair) => (pair.occupation ?? 0) >= 0.1).length,
        ntoOutputFile: typeof nto?.output_file === "string" ? nto.output_file : null,
        ntoConsistent: ntoMatch?.association.alignment ?? null
      };
    })
    .sort((a, b) => (a.energyRank ?? a.state) - (b.energyRank ?? b.state));
}

function buildExcitedTransitions(rows: unknown[], cmoLookup: NboCmoLookup): ExcitedTransitionPoint[] {
  return rows
    .filter(isPlainObject)
    .map((row) => ({
      from: excitedOrbitalLabel(row, "from"),
      to: excitedOrbitalLabel(row, "to"),
      weight: firstNumber(row.weight, row.contribution, row.coefficient_squared),
      coefficient: firstNumber(row.coefficient, row.amplitude),
      reported: row.meets_reporting_threshold !== false,
      cmo: pairTransitionCmo(row, cmoLookup)
    }))
    .sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0));
}

function buildExcitedNtoPairs(rows: unknown[]): ExcitedNtoPairPoint[] {
  return rows
    .filter(isPlainObject)
    .map((row) => ({
      from: excitedOrbitalLabel(row, "from"),
      to: excitedOrbitalLabel(row, "to"),
      occupation: firstNumber(row.occupation, row.weight),
      reported: row.meets_reporting_threshold !== false
    }))
    .sort((a, b) => (b.occupation ?? 0) - (a.occupation ?? 0));
}

const transitionSourceSnapshot = sourceSnapshotSelector(["tddft", "eom_steom"]);
const sharedTransitionStates = memoizeSnapshot((properties: PropertiesResponse) => buildTransitionOrbitalStatePointsUncached(properties));

function buildTransitionOrbitalStatePoints(properties: PropertiesResponse | null): TransitionOrbitalStatePoint[] {
  return isWorkbenchSnapshot(properties) ? sharedTransitionStates(transitionSourceSnapshot(properties)) : buildTransitionOrbitalStatePointsUncached(properties);
}

function buildTransitionOrbitalStatePointsUncached(properties: PropertiesResponse | null): TransitionOrbitalStatePoint[] {
  const states: TransitionOrbitalStatePoint[] = [];
  const tddft = getTddftObject(properties);
  if (tddft) {
    const excitedStates = buildTddftStatePoints(tddft);
    states.push(...getArray(tddft.nto_states)
      .filter(isPlainObject)
      .map((row, index) => buildTransitionOrbitalStatePoint(row, index, "TDDFT/CIS", "tddft", resolveNtoAssociation(row, excitedStates)))
      .filter((state): state is TransitionOrbitalStatePoint => state !== null));
  }
  const eomSteom = getEomSteomObject(properties);
  if (eomSteom) {
    states.push(...getArray(eomSteom.nto_states)
      .filter(isPlainObject)
      .map((row, index) => buildTransitionOrbitalStatePoint(row, index, "EOM/STEOM", "eom_steom", resolveNtoAssociation<ExcitedStatePoint>(row, [])))
      .filter((state): state is TransitionOrbitalStatePoint => state !== null));
  }
  return states
    .sort((left, right) => {
      const sourceOrder = left.source.localeCompare(right.source);
      if (sourceOrder !== 0) {
        return sourceOrder;
      }
      return (left.energyEv ?? left.state ?? 0) - (right.energyEv ?? right.state ?? 0);
    });
}

function buildTransitionOrbitalStatePoint(
  row: Record<string, unknown>,
  index: number,
  source: string,
  sourceKey: string,
  association: NtoAssociation<ExcitedStatePoint>
): TransitionOrbitalStatePoint | null {
  const pairs = buildTransitionOrbitalPairs(getArray(row.pairs).length ? getArray(row.pairs) : getArray(row.significant_pairs));
  if (!pairs.length) {
    return null;
  }
  const matched = association.matched;
  const stateNumber = toNumber(row.state);
  const energyEv = firstNumber(row.energy_eV, row.energy_ev, matched?.energyEv);
  const energyCm1 = firstNumber(row.energy_cm1, matched?.energyCm1, energyEv !== null ? energyEv * EV_TO_CM1 : null);
  const wavelengthNm = firstNumber(row.wavelength_nm, matched?.wavelengthNm, energyEv && energyEv > 0 ? EV_NM_PRODUCT / energyEv : null);
  const leading = pairs[0] ?? null;
  const totalOccupation = pairs.reduce((sum, pair) => sum + (pair.occupation ?? 0), 0);
  const sumSquares = pairs.reduce((sum, pair) => sum + (pair.occupation ?? 0) ** 2, 0);
  const participationRatio = totalOccupation > 0 && sumSquares > 0 ? (totalOccupation * totalOccupation) / sumSquares : null;
  const entropy = totalOccupation > 0
    ? -pairs.reduce((sum, pair) => {
        const probability = (pair.occupation ?? 0) / totalOccupation;
        return probability > 0 ? sum + probability * Math.log2(probability) : sum;
      }, 0)
    : null;
  const entropyPairCount = entropy !== null ? 2 ** entropy : null;
  const significantPairCount = toNumber(row.significant_pair_count) ?? pairs.filter((pair) => pair.reported || (pair.occupation ?? 0) >= 0.1).length;
  const significantOccupation = pairs.slice(0, significantPairCount).reduce((sum, pair) => sum + (pair.occupation ?? 0), 0);
  const outputFile = typeof row.output_file === "string" && row.output_file ? row.output_file : null;
  const labelBase = stateNumber !== null
    ? matched?.state === stateNumber ? matched.label : excitedStateLabel(stateNumber, toNumber(row.multiplicity))
    : `NTO record ${index + 1}`;
  return {
    id: `${sourceKey}-${stateNumber ?? "unreported"}-${outputFile ?? "no-file"}-${index}`,
    source,
    sourceKey,
    label: `${source} ${labelBase}`,
    method: typeof row.method === "string" && row.method ? row.method : matched?.method ?? source,
    manifold: typeof row.manifold === "string" ? row.manifold : matched?.manifold ?? "",
    state: stateNumber,
    matchedState: matched?.state ?? null,
    parserMatchedState: toNumber(row.energy_matched_state),
    energyEv,
    energyCm1,
    wavelengthNm,
    oscillator: firstNumber(row.oscillator_strength, row.fosc, matched?.oscillator),
    outputFile,
    printThreshold: toNumber(row.print_threshold),
    pairCount: toNumber(row.pair_count) ?? pairs.length,
    significantPairCount,
    pairs,
    leadingOccupation: leading?.occupation ?? null,
    leadingPairLabel: leading ? `${leading.from} -> ${leading.to}` : "No NTO pair",
    totalOccupation,
    participationRatio,
    entropyPairCount,
    tailOccupation: totalOccupation > 0 ? Math.max(0, totalOccupation - significantOccupation) : null,
    energyConsistent: association.alignment,
    associationBasis: association.basis,
    associationReason: association.reason,
    sourceRecord: row
  };
}

function buildTransitionOrbitalPairs(rows: unknown[]): TransitionOrbitalPairPoint[] {
  const basePairs = rows
    .filter(isPlainObject)
    .map((row) => ({
      from: excitedOrbitalLabel(row, "from"),
      to: excitedOrbitalLabel(row, "to"),
      fromIndex: toNumber(row.from_index),
      toIndex: toNumber(row.to_index),
      fromSpin: typeof row.from_spin === "string" ? row.from_spin : null,
      toSpin: typeof row.to_spin === "string" ? row.to_spin : null,
      occupation: firstNumber(row.occupation, row.weight),
      normalizedOccupation: 0,
      cumulativeOccupation: 0,
      reported: row.meets_reporting_threshold !== false
    }))
    .sort((left, right) => (right.occupation ?? 0) - (left.occupation ?? 0));
  const total = basePairs.reduce((sum, pair) => sum + (pair.occupation ?? 0), 0);
  let cumulative = 0;
  return basePairs.map((pair) => {
    const normalized = total > 0 ? (pair.occupation ?? 0) / total : 0;
    cumulative += normalized;
    return {
      ...pair,
      normalizedOccupation: normalized,
      cumulativeOccupation: cumulative
    };
  });
}

function transitionOrbitalEnergyValue(state: TransitionOrbitalStatePoint, unit: "eV" | "nm" | "cm-1") {
  if (unit === "nm") {
    return state.wavelengthNm;
  }
  if (unit === "cm-1") {
    return state.energyCm1 ?? (state.energyEv !== null ? state.energyEv * EV_TO_CM1 : null);
  }
  return state.energyEv;
}

function formatTransitionOrbitalEnergy(state: TransitionOrbitalStatePoint, unit: "eV" | "nm" | "cm-1") {
  const value = transitionOrbitalEnergyValue(state, unit);
  if (value === null) {
    return "N/A";
  }
  if (unit === "cm-1") {
    return `${value.toFixed(0)} cm-1`;
  }
  return `${value.toFixed(unit === "nm" ? 1 : 3)} ${unit}`;
}

function ntoCompactnessClass(state: TransitionOrbitalStatePoint) {
  const lead = state.leadingOccupation ?? 0;
  const effective = state.participationRatio ?? 99;
  if (lead >= 0.85 && effective <= 1.35) {
    return "compact";
  }
  if (lead >= 0.55 && effective <= 2.5) {
    return "mixed";
  }
  return "fragmented";
}

function ntoCompactnessLabel(state: TransitionOrbitalStatePoint) {
  const className = ntoCompactnessClass(state);
  if (className === "compact") {
    return "single dominant NTO pair";
  }
  if (className === "mixed") {
    return "two-to-few pair transition";
  }
  return "fragmented transition-density character";
}

function buildTransitionOrbitalExportRows(states: TransitionOrbitalStatePoint[]) {
  return states.flatMap((state) => state.pairs.map((pair) => ({
    source: state.source,
    state: state.state ?? state.label,
    matched_state: state.matchedState,
    parser_nearest_state: state.parserMatchedState,
    method: state.method,
    manifold: state.manifold,
    energy_eV: state.energyEv,
    wavelength_nm: state.wavelengthNm,
    oscillator_strength: state.oscillator,
    output_file: state.outputFile,
    pair: `${pair.from} -> ${pair.to}`,
    occupation: pair.occupation,
    normalized_occupation: pair.normalizedOccupation,
    cumulative_occupation: pair.cumulativeOccupation,
    effective_pair_count: state.participationRatio,
    energy_alignment: ntoAlignmentLabel(state.energyConsistent),
    alignment_basis: state.associationBasis,
    alignment_detail: state.associationReason
  })));
}

function findAssignedSpectrumRow(rows: Record<string, unknown>[], reference: NtoReferenceState, references: NtoReferenceState[]) {
  const candidates = rows.filter(row => {
    const stateNumber = firstNumber(row.assignment_state, row.to_root);
    const rowEnergy = firstNumber(row.energy_eV, row.energy_ev);
    if (stateNumber !== reference.state || rowEnergy === null || !ntoIdentityCompatible(row, reference)) return false;
    if (Math.abs(rowEnergy - reference.energyEv) > NTO_ENERGY_TOLERANCE_EV + 1e-12) return false;
    return references.filter(state => state.state === stateNumber && ntoIdentityCompatible(row, state)).length === 1;
  });
  return candidates.length === 1 ? candidates[0] : null;
}

function excitedOrbitalLabel(row: Record<string, unknown>, side: "from" | "to") {
  const direct = row[`${side}_orbital`];
  if (direct !== null && direct !== undefined && direct !== "") {
    return String(direct);
  }
  const index = toNumber(row[`${side}_index`]);
  const spin = row[`${side}_spin`];
  return index !== null ? `${index}${spin ? String(spin) : ""}` : "?";
}

function excitedEnergyValue(state: ExcitedStatePoint, unit: "eV" | "nm" | "cm-1") {
  if (unit === "nm") {
    return state.wavelengthNm;
  }
  if (unit === "cm-1") {
    return state.energyCm1 ?? state.energyEv * EV_TO_CM1;
  }
  return state.energyEv;
}

function formatExcitedEnergy(state: ExcitedStatePoint, unit: "eV" | "nm" | "cm-1") {
  const value = excitedEnergyValue(state, unit);
  if (value === null) {
    return "N/A";
  }
  if (unit === "cm-1") {
    return `${value.toFixed(0)} cm-1`;
  }
  return `${value.toFixed(unit === "nm" ? 1 : 4)} ${unit}`;
}

export function countTransitionOrbitalWorkbenchPanels(properties: PropertiesResponse | null, visibleKeys: string[]) {
  const states = buildTransitionOrbitalStatePoints(properties);
  if (states.length) {
    return states.length;
  }
  return countVisibleKeyMatches(visibleKeys, ["transition_orbital", "natural_transition", "nto"]);
}
