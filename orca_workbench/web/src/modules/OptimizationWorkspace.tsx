import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms } from "./geometryTables";
import { formatEnergyValue, toDisplayEnergy } from "./workbenchEnergy";
import {
  compactTableTitle,
  clamp,
  downloadCsv,
  downloadFile,
  firstNumber,
  formatNullableNumber,
  formatNumber,
  getArray,
  getRecord,
  isPlainObject,
  parseFiniteNumberInput,
  shortValue,
  toNumber
} from "./workbenchShared";
import { ANGSTROM } from "./workbenchUnits";
import { MoleculeViewer } from "./MoleculeViewer";
import type { MoleculeStructureLayer } from "./MoleculeStructureLayers";
import { downloadSvgElement, downloadSvgElementAsPng } from "./workbenchSvgExport";
import {
  getGeomOptObject,
  getOptimizationColumns,
  getVibrationsObject,
  isOptimizationTable
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import { ENERGY_UNITS } from "../workbenchDomain";
import type {
  EnergyUnit,
  GeometryAtom,
  GeometryBond,
  MoleculeRepresentationMode,
  MoleculeProjection,
  OptimizationClaimRouteRow,
  OptimizationCriterionPoint,
  OptimizationCyclePoint,
  OptimizationGateRow,
  OptimizationGateTone,
  OptimizationInterpretationGate,
  OptimizationPoint,
  OptimizationProtocolManifest,
  OptimizationStationaryClaimRow
} from "../workbenchDomain";

export type OptimizationBondBuilder = (atoms: GeometryAtom[], properties: PropertiesResponse | null) => GeometryBond[];

const OPTIMIZATION_COMPARISON_EXPORT_COLUMNS = [
  "record_type",
  "role",
  "metric",
  "from_cycle",
  "to_cycle",
  "cycle",
  "visible",
  "color",
  "value",
  "unit",
  "bond",
  "energy_Eh",
  "relative_energy_kcal_mol",
  "visible_atoms",
  "hidden_atoms",
  "projection",
  "zoom",
  "pan_x",
  "pan_y",
  "rotation_x",
  "rotation_y",
  "rotation_z",
  "overlay_opacity",
  "bonds_visible",
  "hide_hydrogens",
  "hide_carbon_hydrogens"
];

export type OptimizationMoleculeViewerProps = {
  job: null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  projection: MoleculeProjection;
  showLabels: boolean;
  dipole: null;
  fitReferenceAtoms?: GeometryAtom[] | null;
  controlsVariant?: "full" | "hidden";
  sceneVariant?: "standard" | "compact";
  initialRepresentationMode?: MoleculeRepresentationMode;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
};
export function OptimizationWorkspace({
  tables,
  properties,
  visibleKeys,
  buildMoleculeBonds,
  renderMoleculeViewer
}: {
  tables: TableDataset[];
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  buildMoleculeBonds: OptimizationBondBuilder;
  renderMoleculeViewer: (props: OptimizationMoleculeViewerProps) => ReactNode;
}) {
  const geomOpt = getGeomOptObject(properties);
  const cyclePoints = useMemo(() => geomOpt ? buildOptimizationCyclePoints(geomOpt) : [], [geomOpt]);
  const seriesTables = tables.filter(isOptimizationTable);
  const [activeId, setActiveId] = useState("");
  const [selectedCycle, setSelectedCycle] = useState<number | null>(null);
  const [energyUnit, setEnergyUnit] = useState<EnergyUnit>("kcal/mol");
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showStructureLabels, setShowStructureLabels] = useState(false);
  const activeTable = seriesTables.find((table) => table.id === activeId) ?? seriesTables[0] ?? null;
  const selectedPoint = cyclePoints.find((point) => point.cycle === selectedCycle) ?? cyclePoints[cyclePoints.length - 1] ?? null;
  const vibrations = useMemo(() => getVibrationsObject(properties), [properties]);
  const optimizationGate = useMemo(
    () => geomOpt ? buildOptimizationInterpretationGate(geomOpt, cyclePoints, vibrations) : null,
    [cyclePoints, geomOpt, vibrations]
  );
  const stationaryClaimRows = useMemo(
    () => geomOpt ? buildOptimizationStationaryClaimRows(geomOpt, cyclePoints, vibrations) : [],
    [cyclePoints, geomOpt, vibrations]
  );
  const claimRouteRows = useMemo(
    () => geomOpt ? buildOptimizationClaimRouteRows(geomOpt, cyclePoints, vibrations) : [],
    [cyclePoints, geomOpt, vibrations]
  );
  const optimizationProtocolManifest = useMemo(
    () => geomOpt && optimizationGate
      ? buildOptimizationProtocolManifest(geomOpt, cyclePoints, selectedPoint, optimizationGate, vibrations, stationaryClaimRows, claimRouteRows)
      : null,
    [claimRouteRows, cyclePoints, geomOpt, optimizationGate, selectedPoint, stationaryClaimRows, vibrations]
  );

  useEffect(() => {
    if (!cyclePoints.length) {
      setSelectedCycle(null);
      return;
    }
    if (selectedCycle === null || !cyclePoints.some((point) => point.cycle === selectedCycle)) {
      setSelectedCycle(cyclePoints[cyclePoints.length - 1].cycle);
    }
  }, [cyclePoints, selectedCycle]);

  useEffect(() => {
    if (seriesTables.length && !seriesTables.some((table) => table.id === activeId)) {
      setActiveId(seriesTables[0].id);
    }
  }, [activeId, seriesTables]);

  if (geomOpt && cyclePoints.length) {
    return (
      <div className="domain-visual-workspace optimization-workspace">
        <OptimizationHeroPanel geomOpt={geomOpt} points={cyclePoints} selectedPoint={selectedPoint} energyUnit={energyUnit} />
        <OptimizationControlsPanel
          points={cyclePoints}
          selectedCycle={selectedPoint?.cycle ?? null}
          energyUnit={energyUnit}
          onSelectedCycleChange={setSelectedCycle}
          onEnergyUnitChange={setEnergyUnit}
        />
        <OptimizationTrajectory points={cyclePoints} selectedCycle={selectedPoint?.cycle ?? null} energyUnit={energyUnit} onSelectCycle={setSelectedCycle} />
        <OptimizationPlaybackPanel
          points={cyclePoints}
          energyUnit={energyUnit}
          projection={projection}
          showLabels={showStructureLabels}
          buildMoleculeBonds={buildMoleculeBonds}
          renderMoleculeViewer={renderMoleculeViewer}
          onProjectionChange={setProjection}
          onShowLabelsChange={setShowStructureLabels}
          onSelectCycle={setSelectedCycle}
        />
        <OptimizationConvergencePanel points={cyclePoints} selectedPoint={selectedPoint} />
        <OptimizationStructurePanel
          selectedPoint={selectedPoint}
        />
        <OptimizationComparisonPanel
          points={cyclePoints}
          selectedPoint={selectedPoint}
          energyUnit={energyUnit}
          projection={projection}
          buildMoleculeBonds={buildMoleculeBonds}
        />
        <OptimizationDiagnosticsPanel geomOpt={geomOpt} points={cyclePoints} selectedPoint={selectedPoint} energyUnit={energyUnit} />
        {activeTable && <TablePreview table={activeTable} maxRows={10} />}
        <ModuleAuditDrawer
          title="Optimization method notes and exports"
          summary="Stationary-point claim checks, route matrix, protocol export, and caveats."
        >
          {optimizationGate && <OptimizationInterpretationGatePanel gate={optimizationGate} />}
          {optimizationGate && <OptimizationStationaryClaimPanel rows={stationaryClaimRows} />}
          {optimizationGate && optimizationProtocolManifest && (
            <OptimizationClaimRoutePanel rows={claimRouteRows} manifest={optimizationProtocolManifest} />
          )}
          {optimizationGate && optimizationProtocolManifest && (
            <OptimizationProtocolPanel gate={optimizationGate} manifest={optimizationProtocolManifest} />
          )}
        </ModuleAuditDrawer>
      </div>
    );
  }

  if (!activeTable) {
    return (
      <DomainEmpty
        title="No trajectory-like optimization table was detected"
        body="No line plot was drawn because the selected data does not contain an ordered cycle/iteration series."
        fallback={properties ? <DomainWorkspace view="optimization" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  return (
    <div className="domain-visual-workspace optimization-workspace">
      <div className="canvas-toolbar">
        <div>
          <p className="eyebrow">Optimization trajectory</p>
          <h3>{activeTable.title}</h3>
        </div>
        <select value={activeTable.id} title={activeTable.title} onChange={(event) => setActiveId(event.target.value)}>
          {seriesTables.map((table) => <option key={table.id} value={table.id}>{compactTableTitle(table.title)}</option>)}
        </select>
      </div>
      <OptimizationTableDiagnosticsPanel table={activeTable} />
      <OptimizationTableTrajectory table={activeTable} />
      <TablePreview table={activeTable} maxRows={10} />
    </div>
  );
}

function OptimizationInterpretationGatePanel({ gate }: { gate: OptimizationInterpretationGate }) {
  return (
    <section className={`optimization-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Optimization interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Convergence criteria, trajectory behavior, optimizer protocol, and frequency follow-up stay together.</span>
      </div>
      <div className="optimization-gate-summary-grid">
        <article className={`optimization-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="optimization-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="optimization-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="optimization-gate-evidence-grid" aria-label="Optimization interpretation evidence">
        {gate.evidence.map((row) => (
          <div className={`optimization-gate-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="optimization-gate-report-grid" aria-label="Optimization reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`optimization-gate-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function OptimizationStationaryClaimPanel({ rows }: { rows: OptimizationStationaryClaimRow[] }) {
  if (!rows.length) {
    return null;
  }
  return (
    <section className="optimization-stationary-panel" aria-label="Stationary-point claim ledger">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Stationary-point claim ledger</p>
          <h3>What this optimized geometry is allowed to be called</h3>
        </div>
        <span className="quiet-text">
          A converged geometry, a minimum, and a transition-state candidate are different claims; the Hessian/frequency evidence decides the last two.
        </span>
      </div>
      <div className="optimization-stationary-grid">
        {rows.map((row) => (
          <article className={`optimization-stationary-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function OptimizationClaimRoutePanel({
  rows,
  manifest
}: {
  rows: OptimizationClaimRouteRow[];
  manifest: OptimizationProtocolManifest;
}) {
  if (!rows.length) {
    return null;
  }
  const manifestText = JSON.stringify({
    schema: "orca-workbench/optimization-claim-route-matrix.v1",
    claimRouteMatrix: rows,
    parserAuthority: "ORCA Parser remains the authority for cycles, criteria, settings, geometries, and frequency/Hessian evidence.",
    linkedProtocol: manifest.schema,
    sourceExports: manifest.reproducibility.exports
  }, null, 2);
  return (
    <section className="optimization-route-panel wb-panel" aria-label="Optimization claim-route matrix">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Optimization claim-route matrix</p>
          <h3>Route minimum, TS, failure, and reuse language through evidence</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-optimization-claim-routes.json", "application/json", manifestText)}>
          Export claim routes
        </button>
      </div>
      <span className="quiet-text">
        An optimization trajectory, a stationary point, a minimum, a transition-state candidate, and a downstream reusable geometry are separate claims; ORCA Parser remains the authority.
      </span>
      <div className="optimization-route-grid">
        {rows.map((row) => (
          <article className={`optimization-route-row ${row.tone}`} key={row.key}>
            <span>{row.route}</span>
            <strong>{row.currentEvidence}</strong>
            <em>{row.requiredEvidence}</em>
            <small>{row.allowedLanguage}</small>
            <i>{row.forbiddenLanguage}</i>
            <b>{row.handoff}</b>
          </article>
        ))}
      </div>
    </section>
  );
}

function OptimizationProtocolPanel({
  gate,
  manifest
}: {
  gate: OptimizationInterpretationGate;
  manifest: OptimizationProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const rows = [...gate.evidence, ...gate.reportRows];
  return (
    <section className={`optimization-protocol-panel ${gate.tone}`} aria-label="Optimization protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Optimization protocol</p>
          <h3>Convergence criteria, optimizer settings, and stationary-point follow-up</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-geometry-optimization-protocol.json", "application/json", manifestText)}>
          Export optimization protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the ORCA convergence signal, criterion contract, worst residual, energy trajectory, optimizer protocol, selected-cycle geometry, trajectory handoff, and frequency/Hessian follow-up.
      </span>
      <div className="optimization-protocol-grid" aria-label="Optimization protocol evidence">
        {rows.map((row) => (
          <article className={`optimization-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function OptimizationHeroPanel({
  geomOpt,
  points,
  selectedPoint,
  energyUnit
}: {
  geomOpt: Record<string, unknown>;
  points: OptimizationCyclePoint[];
  selectedPoint: OptimizationCyclePoint | null;
  energyUnit: EnergyUnit;
}) {
  const first = points[0] ?? null;
  const final = points[points.length - 1] ?? null;
  const totalDrop = first?.energyEh !== null && final?.energyEh !== null && first && final
    ? (final.energyEh - first.energyEh) * ENERGY_UNITS["kcal/mol"].factor
    : null;
  return (
    <section className="optimization-hero-panel wb-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Geometry optimization</p>
          <h3>Cycle trajectory, convergence criteria, and selected geometry</h3>
        </div>
        <span className={geomOpt.converged === true ? "density-badge good" : "density-badge warn"}>
          {geomOpt.converged === true ? "converged" : "not converged"}
        </span>
      </div>
      <div className="density-metric-grid">
        <article className="metric-card">
          <span>Cycles</span>
          <strong>{shortValue(geomOpt.n_cycles ?? points.length)}</strong>
          <small>{shortValue(geomOpt.opt_keyword ?? "optimization")}</small>
        </article>
        <article className="metric-card">
          <span>Final energy</span>
          <strong>{formatNumber(geomOpt.final_energy_Eh, 8, " Eh")}</strong>
          <small>selected cycle {shortValue(selectedPoint?.cycle)}</small>
        </article>
        <article className="metric-card">
          <span>Energy descent</span>
          <strong>{formatOptimizationEnergy(totalDrop, energyUnit)}</strong>
          <small>final minus first cycle</small>
        </article>
        <article className="metric-card">
          <span>RMSD initial-final</span>
          <strong>{formatNumber(geomOpt.rmsd_initial_to_final_ang, 4, ` ${ANGSTROM}`)}</strong>
          <small>mass weighted {formatNumber(geomOpt.mass_weighted_rmsd_initial_to_final_ang, 4, ` ${ANGSTROM}`)}</small>
        </article>
      </div>
    </section>
  );
}

function OptimizationControlsPanel({
  points,
  selectedCycle,
  energyUnit,
  onSelectedCycleChange,
  onEnergyUnitChange
}: {
  points: OptimizationCyclePoint[];
  selectedCycle: number | null;
  energyUnit: EnergyUnit;
  onSelectedCycleChange: (cycle: number) => void;
  onEnergyUnitChange: (unit: EnergyUnit) => void;
}) {
  const exportRows = points.map((point) => ({
    cycle: point.cycle,
    energy_Eh: point.energyEh,
    relative_energy_kcal_mol: point.relativeEnergyKcal,
    energy_change_Eh: point.energyChangeEh,
    trust_radius_bohr: point.trustRadiusBohr,
    rmsd_to_initial_ang: point.rmsdToInitialAng,
    rmsd_to_previous_ang: point.rmsdToPreviousAng,
    converged_criteria: point.criteria.filter((criterion) => criterion.converged === true).length,
    total_criteria: point.criteria.length,
    geometry_atoms: point.geometryAtoms.length
  }));
  return (
    <section className="optimization-control-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Trajectory controls</p>
          <h3>Energy units and selected optimization cycle</h3>
        </div>
        <button type="button" onClick={() => downloadCsv("orca-geometry-optimization-profile.csv", exportRows, Object.keys(exportRows[0] ?? {}))}>
          Export profile CSV
        </button>
      </div>
      <div className="optimization-control-grid">
        <label>
          <span>Energy unit</span>
          <select aria-label="Optimization energy unit" value={energyUnit} onChange={(event) => onEnergyUnitChange(event.target.value as EnergyUnit)}>
            {Object.keys(ENERGY_UNITS).map((unit) => <option key={unit} value={unit}>{ENERGY_UNITS[unit as EnergyUnit].label}</option>)}
          </select>
        </label>
        <label>
          <span>Selected cycle</span>
          <select
            aria-label="Optimization selected cycle"
            value={selectedCycle ?? ""}
            onChange={(event) => onSelectedCycleChange(parseFiniteNumberInput(event.target.value, selectedCycle ?? points[0]?.cycle ?? 1))}
          >
            {points.map((point) => (
              <option key={point.cycle} value={point.cycle}>
                {`Cycle ${point.cycle} - ${formatOptimizationEnergy(point.relativeEnergyKcal, energyUnit)}`}
              </option>
            ))}
          </select>
        </label>
      </div>
    </section>
  );
}

function OptimizationDiagnosticsPanel({
  geomOpt,
  points,
  selectedPoint,
  energyUnit
}: {
  geomOpt: Record<string, unknown>;
  points: OptimizationCyclePoint[];
  selectedPoint: OptimizationCyclePoint | null;
  energyUnit: EnergyUnit;
}) {
  if (points.length < 2) {
    return null;
  }
  const final = points[points.length - 1];
  const worst = selectedPoint ? worstOptimizationCriterion(selectedPoint.criteria) : null;
  const minPoint = points.filter((point) => point.energyEh !== null).sort((a, b) => (a.energyEh ?? 0) - (b.energyEh ?? 0))[0] ?? null;
  const finalPasses = final.criteria.filter((criterion) => criterion.converged === true).length;
  const maxStep = points.slice().sort((a, b) => Math.abs(b.rmsdToPreviousAng ?? 0) - Math.abs(a.rmsdToPreviousAng ?? 0))[0] ?? null;
  return (
    <section className="optimization-diagnostics-panel">
      <article className="metric-card">
        <span>Settings</span>
        <strong>{shortValue(getRecord(geomOpt.settings)["Update method            Update"] ?? "optimizer")}</strong>
        <small>{shortValue(getRecord(geomOpt.settings)["Initial Hessian          InHess"] ?? "initial Hessian unavailable")}</small>
      </article>
      <article className="metric-card">
        <span>Coordinate system</span>
        <strong>{shortValue(getRecord(geomOpt.settings)["Choice of coordinates    CoordSys"] ?? "N/A")}</strong>
        <small>MaxIter {shortValue(getRecord(geomOpt.settings)["Max. no of cycles        MaxIter"])}</small>
      </article>
      <article className="metric-card">
        <span>Lowest parsed energy</span>
        <strong>{minPoint ? `cycle ${minPoint.cycle}` : "N/A"}</strong>
        <small>{minPoint ? formatOptimizationEnergy(minPoint.relativeEnergyKcal, energyUnit) : "no energy series"}</small>
      </article>
      <article className="metric-card">
        <span>Final criteria pass</span>
        <strong>{finalPasses}/{final.criteria.length}</strong>
        <small>{final.orcaConverged ? "ORCA signaled convergence" : "cycle criteria still open"}</small>
      </article>
      <article className="metric-card">
        <span>Selected bottleneck</span>
        <strong>{worst?.label ?? "N/A"}</strong>
        <small>{worst?.ratio !== null && worst ? `${formatNumber(worst.ratio, 2, "x tolerance")}` : "no criterion ratio"}</small>
      </article>
      <article className="metric-card">
        <span>Largest geometry move</span>
        <strong>{maxStep ? `cycle ${maxStep.cycle}` : "N/A"}</strong>
        <small>{formatNumber(maxStep?.rmsdToPreviousAng, 4, ` ${ANGSTROM} RMSD to previous`)}</small>
      </article>
    </section>
  );
}

function OptimizationTrajectory({
  points,
  selectedCycle,
  energyUnit,
  onSelectCycle
}: {
  points: OptimizationCyclePoint[];
  selectedCycle: number | null;
  energyUnit: EnergyUnit;
  onSelectCycle: (cycle: number) => void;
}) {
  const [hovered, setHovered] = useState<OptimizationCyclePoint | null>(null);
  if (points.length < 2) {
    return <div className="empty-state">A trajectory plot needs at least two parsed optimization cycles.</div>;
  }
  const width = 1040;
  const height = 500;
  const pad = { left: 72, right: 36, top: 36, bottom: 62 };
  const energyValues = points
    .map((point) => point.relativeEnergyKcal)
    .filter((value): value is number => value !== null)
    .map((value) => optimizationEnergyDisplayValue(value, energyUnit));
  const yMin = Math.min(...energyValues, 0);
  const yMax = Math.max(...energyValues, 1);
  const ySpan = yMax - yMin || 1;
  const xMin = Math.min(...points.map((point) => point.cycle));
  const xMax = Math.max(...points.map((point) => point.cycle));
  const xSpan = xMax - xMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const linePoints = points
    .filter((point) => point.relativeEnergyKcal !== null)
    .map((point) => `${xScale(point.cycle)},${yScale(optimizationEnergyDisplayValue(point.relativeEnergyKcal ?? 0, energyUnit))}`)
    .join(" ");
  const ratios = points.map((point) => maxOptimizationCriterionRatio(point.criteria) ?? 0);
  const maxRatio = Math.max(...ratios, 1);
  const ratioHeight = 68;
  return (
    <section className="primary-chart optimization-chart">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Energy and convergence trajectory</p>
          <h3>{points.length} parsed optimization cycle(s)</h3>
        </div>
        <span className="quiet-text">Line = relative energy; bottom bars = worst criterion/tolerance ratio.</span>
      </div>
      <svg className="trajectory-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Optimization trajectory">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = pad.top + fraction * (height - pad.top - pad.bottom - ratioHeight);
          return <line className="grid-line" key={fraction} x1={pad.left} x2={width - pad.right} y1={y} y2={y} />;
        })}
        <line x1={pad.left} y1={height - pad.bottom - ratioHeight} x2={width - pad.right} y2={height - pad.bottom - ratioHeight} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {points.map((point, index) => {
          const x = xScale(point.cycle);
          const ratio = ratios[index] ?? 0;
          const barHeight = Math.min(ratioHeight - 8, (ratio / maxRatio) * (ratioHeight - 8));
          return (
            <rect
              key={`ratio-${point.cycle}`}
              className={ratio <= 1 ? "optimization-ratio-bar good" : "optimization-ratio-bar"}
              x={x - 5}
              y={height - pad.bottom - barHeight}
              width={10}
              height={barHeight}
            />
          );
        })}
        <polyline points={linePoints} className="trajectory-line" fill="none" />
        {points.map((point) => (
          <circle
            key={`${point.row}-${point.cycle}-${point.energyEh}`}
            cx={xScale(point.cycle)}
            cy={yScale(optimizationEnergyDisplayValue(point.relativeEnergyKcal ?? 0, energyUnit))}
            r={selectedCycle === point.cycle ? 7 : 5}
            className={`trajectory-point${selectedCycle === point.cycle ? " selected" : ""}`}
            onMouseEnter={() => setHovered(point)}
            onMouseLeave={() => setHovered(null)}
            onClick={() => onSelectCycle(point.cycle)}
          />
        ))}
        <text x={width / 2} y={height - 10} textAnchor="middle" className="axis-title">Optimization cycle</text>
        <text x={16} y={24} className="axis-title">Relative energy ({ENERGY_UNITS[energyUnit].label})</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `Cycle ${hovered.cycle}: relative energy ${formatOptimizationEnergy(hovered.relativeEnergyKcal, energyUnit)}, worst criterion ${formatNumber(maxOptimizationCriterionRatio(hovered.criteria), 2, "x tolerance")}, RMSD initial ${formatNumber(hovered.rmsdToInitialAng, 4, ` ${ANGSTROM}`)}`
          : `Showing ${points.length} optimization cycle(s); click a cycle to inspect its convergence table and geometry.`}
      </div>
    </section>
  );
}

function OptimizationPlaybackPanel({
  points,
  energyUnit,
  projection,
  showLabels,
  buildMoleculeBonds,
  renderMoleculeViewer,
  onProjectionChange,
  onShowLabelsChange,
  onSelectCycle
}: {
  points: OptimizationCyclePoint[];
  energyUnit: EnergyUnit;
  projection: MoleculeProjection;
  showLabels: boolean;
  buildMoleculeBonds: OptimizationBondBuilder;
  renderMoleculeViewer: (props: OptimizationMoleculeViewerProps) => ReactNode;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
  onSelectCycle: (cycle: number) => void;
}) {
  const playablePoints = points.filter((point) => point.geometryAtoms.length);
  const [frame, setFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [speed, setSpeed] = useState(0.8);
  const frameRef = useRef<number | null>(null);
  const lastTimestampRef = useRef<number | null>(null);
  const maxFrame = Math.max(0, playablePoints.length - 1);
  const guarded = playablePoints.some((point) => point.geometryAtoms.length > 260);
  const fitReferenceAtoms = useMemo(() => buildOptimizationFitReferenceAtoms(playablePoints), [playablePoints]);
  const frameState = useMemo(() => interpolateOptimizationFrame(playablePoints, clamp(frame, 0, maxFrame)), [frame, maxFrame, playablePoints]);
  const segmentIndex = Math.min(Math.floor(clamp(frame, 0, maxFrame)), maxFrame);
  const segmentPoint = playablePoints[segmentIndex] ?? playablePoints[0] ?? null;
  const segmentBonds = useMemo(() => buildMoleculeBonds(segmentPoint?.geometryAtoms ?? [], null), [buildMoleculeBonds, segmentPoint]);
  const animatedBonds = useMemo(() => remapBondsToAtoms(segmentBonds, frameState.atoms), [frameState.atoms, segmentBonds]);

  useEffect(() => {
    if (frame > maxFrame) {
      setFrame(maxFrame);
    }
  }, [frame, maxFrame]);

  useEffect(() => {
    if (!isPlaying || guarded || playablePoints.length < 2) {
      lastTimestampRef.current = null;
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
      return;
    }
    const animate = (timestamp: number) => {
      const previous = lastTimestampRef.current ?? timestamp;
      const elapsedSeconds = Math.max(0, (timestamp - previous) / 1000);
      lastTimestampRef.current = timestamp;
      setFrame((current) => {
        const next = current + elapsedSeconds * clamp(speed, 0.1, 3);
        if (next <= maxFrame) {
          return next;
        }
        if (loop) {
          return next % Math.max(maxFrame, 1);
        }
        setIsPlaying(false);
        return maxFrame;
      });
      frameRef.current = window.requestAnimationFrame(animate);
    };
    frameRef.current = window.requestAnimationFrame(animate);
    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  }, [guarded, isPlaying, loop, maxFrame, playablePoints.length, speed]);

  if (playablePoints.length < 2) {
    return (
      <section className="optimization-playback-panel wb-panel">
        <div className="empty-state small">Animation needs at least two parsed optimization geometries.</div>
      </section>
    );
  }

  const nearestPoint = frameState.nearest ?? playablePoints[Math.round(clamp(frame, 0, maxFrame))] ?? null;
  const frameLabel = frameState.to && frameState.from !== frameState.to
    ? `Cycle ${frameState.from?.cycle} -> ${frameState.to.cycle} (${formatNumber(frameState.fraction, 2, "")})`
    : `Cycle ${nearestPoint?.cycle ?? "N/A"}`;
  const handleFrameChange = (value: number) => {
    const next = clamp(value, 0, maxFrame);
    setFrame(next);
    const nearest = playablePoints[Math.round(next)];
    if (nearest) {
      onSelectCycle(nearest.cycle);
    }
  };

  return (
    <section className="optimization-playback-panel wb-panel" data-optimization-playback={isPlaying && !guarded ? "running" : "paused"}>
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Trajectory animation</p>
          <h3>Smooth interpolation through parsed optimization steps</h3>
        </div>
        <span className={guarded ? "density-badge warn" : "density-badge good"}>
          {guarded ? "large system guarded" : `${playablePoints.length} geometry frames`}
        </span>
      </div>
      <div className="optimization-playback-grid">
        <div className="optimization-playback-viewer">
          {renderMoleculeViewer({
            job: null,
            atoms: frameState.atoms,
            bonds: animatedBonds,
            projection,
            showLabels,
            dipole: null,
            fitReferenceAtoms,
            controlsVariant: "hidden",
            sceneVariant: "compact",
            initialRepresentationMode: "licorice",
            onProjectionChange,
            onShowLabelsChange
          })}
        </div>
        <div className="optimization-playback-controls">
          <button type="button" className={isPlaying ? "active" : ""} disabled={guarded} aria-pressed={isPlaying} onClick={() => setIsPlaying(!isPlaying)}>
            {isPlaying ? "Pause" : "Play"}
          </button>
          <button type="button" onClick={() => handleFrameChange(0)}>First</button>
          <button type="button" onClick={() => handleFrameChange(maxFrame)}>Final</button>
          <label>
            <span>Frame</span>
            <input
              aria-label="Optimization animation frame"
              type="range"
              min={0}
              max={maxFrame}
              step={0.02}
              value={clamp(frame, 0, maxFrame)}
              onChange={(event) => handleFrameChange(Number(event.target.value))}
            />
            <strong>{frameLabel}</strong>
          </label>
          <label>
            <span>Cycle</span>
            <select
              aria-label="Optimization playback selected cycle"
              value={String(nearestPoint?.cycle ?? "")}
              onChange={(event) => {
                const cycle = Number(event.target.value);
                const index = playablePoints.findIndex((point) => point.cycle === cycle);
                if (index >= 0) {
                  handleFrameChange(index);
                }
              }}
            >
              {playablePoints.map((point, index) => (
                <option key={point.cycle} value={point.cycle}>
                  {`Cycle ${point.cycle} - ${formatOptimizationEnergy(point.relativeEnergyKcal, energyUnit)}${index === maxFrame ? " final" : ""}`}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Speed</span>
            <input
              aria-label="Optimization animation speed"
              type="range"
              min={0.1}
              max={3}
              step={0.05}
              value={speed}
              onChange={(event) => setSpeed(clamp(Number(event.target.value) || 0.8, 0.1, 3))}
            />
            <strong>{formatNumber(speed, 2, "x")}</strong>
          </label>
          <label className="optimization-playback-toggle">
            <input aria-label="Loop optimization animation" type="checkbox" checked={loop} onChange={(event) => setLoop(event.target.checked)} />
            <span>Loop</span>
          </label>
          <label className="optimization-playback-toggle">
            <input aria-label="Show optimization animation labels" type="checkbox" checked={showLabels} onChange={(event) => onShowLabelsChange(event.target.checked)} />
            <span>Labels</span>
          </label>
          <div className="optimization-playback-readout">
            <strong>{frameLabel}</strong>
            <span>Energy {formatNumber(frameState.energyEh, 8, " Eh")}</span>
            <span>Relative {formatOptimizationEnergy(frameState.relativeEnergyKcal, energyUnit)}</span>
            <span>Worst criterion {formatNumber(maxOptimizationCriterionRatio(nearestPoint?.criteria ?? []), 2, "x tolerance")}</span>
          </div>
        </div>
      </div>
      <div className="plot-readout">
        Interpolated coordinates are display-only and computed for the current frame; parsed cycle geometries, energies, and convergence criteria remain the source of record.{guarded ? " Playback is disabled for this large system; use the frame slider for sampled inspection." : ""}
      </div>
    </section>
  );
}

function OptimizationConvergencePanel({ points, selectedPoint }: { points: OptimizationCyclePoint[]; selectedPoint: OptimizationCyclePoint | null }) {
  if (!selectedPoint) {
    return null;
  }
  const final = points[points.length - 1] ?? selectedPoint;
  const tolerances = selectedPoint.criteria.length ? selectedPoint.criteria : final.criteria;
  return (
    <section className="optimization-convergence-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Convergence thresholds</p>
          <h3>Cycle {selectedPoint.cycle} criterion audit</h3>
        </div>
        <span className={selectedPoint.criteria.every((criterion) => criterion.converged === true) ? "density-badge good" : "density-badge warn"}>
          {selectedPoint.criteria.filter((criterion) => criterion.converged === true).length}/{selectedPoint.criteria.length} passed
        </span>
      </div>
      <div className="optimization-criterion-grid">
        {tolerances.map((criterion) => (
          <article className={criterion.converged === true ? "optimization-criterion-card good" : "optimization-criterion-card"} key={criterion.key}>
            <strong>{criterion.label}</strong>
            <span>{formatNumber(criterion.value, 6, "")} / {formatNumber(criterion.tolerance, 6, "")}</span>
            <i style={{ width: `${Math.min(100, Math.max(0, (criterion.ratio ?? 0) * 100))}%` }} />
            <small>{criterion.converged === true ? "within tolerance" : criterion.converged === false ? "above tolerance" : "status unavailable"}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function OptimizationStructurePanel({
  selectedPoint
}: {
  selectedPoint: OptimizationCyclePoint | null;
}) {
  const atomCount = selectedPoint?.geometryAtoms.length ?? 0;
  return (
    <section className="optimization-structure-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Selected cycle metadata</p>
          <h3>{selectedPoint ? `Cycle ${selectedPoint.cycle} structure record` : "No cycle selected"}</h3>
        </div>
        <span className={atomCount ? "density-badge good" : "density-badge warn"}>{atomCount ? `${atomCount} parsed atoms` : "no geometry"}</span>
      </div>
      <div className="optimization-structure-readout">
        <span>Energy {formatNumber(selectedPoint?.energyEh, 8, " Eh")}</span>
        <span>Relative {formatOptimizationEnergy(selectedPoint?.relativeEnergyKcal, "kcal/mol")}</span>
        <span>Trust radius {formatNumber(selectedPoint?.trustRadiusBohr, 4, " bohr")}</span>
        <span>RMSD from initial {formatNumber(selectedPoint?.rmsdToInitialAng, 4, ` ${ANGSTROM}`)}</span>
        <span>RMSD to previous {formatNumber(selectedPoint?.rmsdToPreviousAng, 4, ` ${ANGSTROM}`)}</span>
        <span>Geometry source {atomCount ? "parsed cycle geometry" : "not parsed for selected cycle"}</span>
      </div>
    </section>
  );
}

function OptimizationComparisonPanel({
  points,
  selectedPoint,
  energyUnit,
  projection,
  buildMoleculeBonds
}: {
  points: OptimizationCyclePoint[];
  selectedPoint: OptimizationCyclePoint | null;
  energyUnit: EnergyUnit;
  projection: MoleculeProjection;
  buildMoleculeBonds: OptimizationBondBuilder;
}) {
  const geometryPoints = useMemo(() => points.filter((point) => point.geometryAtoms.length), [points]);
  const first = geometryPoints[0] ?? null;
  const final = geometryPoints[geometryPoints.length - 1] ?? null;
  const defaultSelectedCycle = selectedPoint?.geometryAtoms.length ? selectedPoint.cycle : final?.cycle ?? first?.cycle ?? 0;
  const [comparisonCycles, setComparisonCycles] = useState({
    reference: first?.cycle ?? 0,
    selected: defaultSelectedCycle,
    target: final?.cycle ?? 0
  });
  const [comparisonColors, setComparisonColors] = useState({
    reference: "#64748b",
    selected: "#2563eb",
    target: "#16a34a"
  });
  const [comparisonVisible, setComparisonVisible] = useState({
    reference: true,
    selected: true,
    target: true
  });
  const [overlayOpacity, setOverlayOpacity] = useState(0.72);
  const [comparisonProjection, setComparisonProjection] = useState<MoleculeProjection>(projection);
  const [showComparisonLabels, setShowComparisonLabels] = useState(false);
  const viewProtocolRef = useRef<(() => Record<string, unknown>) | null>(null);
  const pointByCycle = useMemo(() => new Map(geometryPoints.map((point) => [point.cycle, point])), [geometryPoints]);

  useEffect(() => {
    setComparisonCycles((current) => {
      const next = {
        reference: pointByCycle.has(current.reference) ? current.reference : first?.cycle ?? 0,
        selected: pointByCycle.has(current.selected) ? current.selected : defaultSelectedCycle,
        target: pointByCycle.has(current.target) ? current.target : final?.cycle ?? 0
      };
      return next.reference === current.reference && next.selected === current.selected && next.target === current.target
        ? current
        : next;
    });
  }, [defaultSelectedCycle, final?.cycle, first?.cycle, pointByCycle]);

  const reference = pointByCycle.get(comparisonCycles.reference) ?? first;
  const selected = pointByCycle.get(comparisonCycles.selected) ?? final;
  const target = pointByCycle.get(comparisonCycles.target) ?? final;
  // Keep the engine's molecular input and fit envelope stable when comparison roles change.
  const baseAtoms = useMemo(() => first?.geometryAtoms ?? [], [first]);
  const baseBonds = useMemo(() => buildMoleculeBonds(baseAtoms, null), [baseAtoms, buildMoleculeBonds]);
  const bondsByCycle = useMemo(() => {
    const byCycle = new Map<number, GeometryBond[]>();
    if (first) byCycle.set(first.cycle, baseBonds);
    for (const point of [reference, selected, target]) {
      if (point && !byCycle.has(point.cycle)) byCycle.set(point.cycle, buildMoleculeBonds(point.geometryAtoms, null));
    }
    return byCycle;
  }, [first, reference, selected, target, baseBonds, buildMoleculeBonds]);
  const fitReferenceAtoms = useMemo(() => buildOptimizationFitReferenceAtoms(geometryPoints), [geometryPoints]);
  const roleStates = useMemo(() => !reference || !selected || !target ? [] : [
    { key: "reference" as const, label: "Reference", className: "initial", point: reference, color: comparisonColors.reference, visible: comparisonVisible.reference },
    { key: "selected" as const, label: "Compare", className: "selected", point: selected, color: comparisonColors.selected, visible: comparisonVisible.selected },
    { key: "target" as const, label: "Target", className: "final", point: target, color: comparisonColors.target, visible: comparisonVisible.target }
  ], [reference, selected, target, comparisonColors, comparisonVisible]);
  const structureLayers = useMemo<MoleculeStructureLayer[]>(() => roleStates.map((state) => ({
    key: state.key,
    label: `${state.label}: cycle ${state.point.cycle}`,
    atoms: state.point.geometryAtoms,
    bonds: bondsByCycle.get(state.point.cycle) ?? [],
    color: state.color,
    opacity: overlayOpacity,
    emphasized: state.key === "selected",
    visible: state.visible
  })), [roleStates, bondsByCycle, overlayOpacity]);
  if (!first || !final || !reference || !selected || !target) {
    return null;
  }
  const topologyBonds = bondsByCycle.get(reference.cycle) ?? [];
  const referenceToTarget = compareOptimizationGeometries(reference, target, topologyBonds);
  const referenceToSelected = compareOptimizationGeometries(reference, selected, topologyBonds);
  const selectedToTarget = selected === target ? null : compareOptimizationGeometries(selected, target, bondsByCycle.get(selected.cycle) ?? []);
  const energyDrop = reference.energyEh !== null && target.energyEh !== null
    ? (target.energyEh - reference.energyEh) * ENERGY_UNITS["kcal/mol"].factor
    : null;
  const updateComparisonCycle = (key: keyof typeof comparisonCycles, cycle: number) => {
    setComparisonCycles((current) => ({ ...current, [key]: cycle }));
  };
  const updateComparisonColor = (key: keyof typeof comparisonColors, color: string) => {
    setComparisonColors((current) => ({ ...current, [key]: color }));
  };
  const updateComparisonVisible = (key: keyof typeof comparisonVisible, visible: boolean) => {
    setComparisonVisible((current) => ({ ...current, [key]: visible }));
  };
  const exportComparisonCsv = () => {
    const protocol = viewProtocolRef.current?.() ?? {};
    const camera = getRecord(protocol.camera);
    const pan = getRecord(camera.pan);
    const rotation = getRecord(camera.free_rotation_rad);
    const scene = getRecord(protocol.scene);
    const exportedLayers = getArray(protocol.structure_layers).map(getRecord);
    const viewSettings = {
      projection: camera.projection ?? comparisonProjection,
      zoom: camera.zoom,
      pan_x: pan.x,
      pan_y: pan.y,
      rotation_x: rotation.x ?? null,
      rotation_y: rotation.y ?? null,
      rotation_z: rotation.z ?? null,
      overlay_opacity: overlayOpacity,
      bonds_visible: exportedLayers[0]?.bonds_visible,
      hide_hydrogens: scene.hide_all_hydrogen,
      hide_carbon_hydrogens: scene.hide_carbon_hydrogen
    };
    const rows: Record<string, unknown>[] = roleStates.map((state) => {
      const layer = exportedLayers.find((item) => item?.key === state.key);
      return {
        record_type: "state",
        role: state.label,
        cycle: state.point.cycle,
        visible: state.visible,
        color: state.color,
        energy_Eh: state.point.energyEh,
        relative_energy_kcal_mol: state.point.relativeEnergyKcal,
        visible_atoms: getArray(layer?.visible_atom_rows).length,
        hidden_atoms: getArray(layer?.hidden_atom_rows).length,
        ...viewSettings
      };
    });
    const addMetric = (
      role: string,
      metric: string,
      value: number | null,
      unit: string,
      fromCycle: number,
      toCycle: number
    ) => {
      rows.push({
        record_type: "metric",
        role,
        metric,
        from_cycle: fromCycle,
        to_cycle: toCycle,
        value,
        unit,
        ...viewSettings
      });
    };
    addMetric("reference_to_compare", "rmsd", referenceToSelected.rmsdAng, "angstrom", reference.cycle, selected.cycle);
    addMetric("reference_to_compare", "max_atom_shift", referenceToSelected.maxAtomDisplacementAng, "angstrom", reference.cycle, selected.cycle);
    addMetric("reference_to_target", "rmsd", referenceToTarget.rmsdAng, "angstrom", reference.cycle, target.cycle);
    addMetric("reference_to_target", "max_atom_shift", referenceToTarget.maxAtomDisplacementAng, "angstrom", reference.cycle, target.cycle);
    addMetric("reference_to_target", "energy_drop", energyDrop, "kcal/mol", reference.cycle, target.cycle);
    if (selectedToTarget) {
      addMetric("compare_to_target", "rmsd", selectedToTarget.rmsdAng, "angstrom", selected.cycle, target.cycle);
      addMetric("compare_to_target", "max_atom_shift", selectedToTarget.maxAtomDisplacementAng, "angstrom", selected.cycle, target.cycle);
    }
    referenceToTarget.topBondChanges.forEach((change) => {
      rows.push({
        record_type: "bond_change",
        role: "reference_to_target",
        metric: "bond_distance_delta",
        from_cycle: reference.cycle,
        to_cycle: target.cycle,
        value: change.deltaAng,
        unit: "angstrom",
        bond: change.label,
        ...viewSettings
      });
    });
    downloadCsv("orca-optimization-comparison.csv", rows, OPTIMIZATION_COMPARISON_EXPORT_COLUMNS);
  };
  return (
    <section className="optimization-comparison-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Trajectory comparison</p>
          <h3>Superimposed optimization steps and geometry changes</h3>
        </div>
        <span className="quiet-text">Choose cycles, colors, visibility, opacity, and bond overlay.</span>
      </div>
      <div className="optimization-comparison-controls" aria-label="Optimization comparison controls">
        {roleStates.map((state) => (
          <article key={state.key} className={`optimization-comparison-control ${state.className}`}>
            <label>
              <span>{state.label} step</span>
              <select
                aria-label={`Comparison ${state.label.toLowerCase()} cycle`}
                value={comparisonCycles[state.key]}
                onChange={(event) => updateComparisonCycle(state.key, Number(event.target.value))}
              >
                {geometryPoints.map((point) => (
                  <option key={`${state.key}-${point.cycle}`} value={point.cycle}>
                    {`Cycle ${point.cycle} - ${formatOptimizationEnergy(point.relativeEnergyKcal, energyUnit)}`}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Color</span>
              <input
                aria-label={`Comparison ${state.label.toLowerCase()} color`}
                type="color"
                value={comparisonColors[state.key]}
                onChange={(event) => updateComparisonColor(state.key, event.target.value)}
              />
            </label>
            <label className="optimization-comparison-toggle">
              <input
                aria-label={`Show ${state.label.toLowerCase()} overlay`}
                type="checkbox"
                checked={comparisonVisible[state.key]}
                onChange={(event) => updateComparisonVisible(state.key, event.target.checked)}
              />
              <span>Show</span>
            </label>
          </article>
        ))}
      </div>
      <div className="optimization-comparison-grid">
        <div className="optimization-comparison-visual-stack">
          <MoleculeViewer
            job={null}
            atoms={baseAtoms}
            bonds={baseBonds}
            projection={comparisonProjection}
            showLabels={showComparisonLabels}
            dipole={null}
            fitReferenceAtoms={fitReferenceAtoms}
            structureLayers={structureLayers}
            svgId="optimizationComparisonSvg"
            controlsVariant="comparison"
            sceneVariant="compact"
            initialRepresentationMode="licorice"
            viewProtocolRef={viewProtocolRef}
            onProjectionChange={setComparisonProjection}
            onShowLabelsChange={setShowComparisonLabels}
          />
          <div className="optimization-comparison-visual-controls" aria-label="Optimization comparison visual controls">
            <label className="optimization-comparison-visual-wide">
              <span>Opacity</span>
              <input
                aria-label="Comparison overlay opacity"
                type="range"
                min={0.2}
                max={1}
                step={0.02}
                value={overlayOpacity}
                onChange={(event) => setOverlayOpacity(clamp(Number(event.target.value) || 0.72, 0.2, 1))}
              />
            </label>
            <div className="optimization-comparison-export-actions" aria-label="Optimization comparison exports">
              <button type="button" aria-label="Export optimization comparison SVG" onClick={() => downloadSvgElement("optimizationComparisonSvg", "orca-optimization-comparison.svg")}>Export SVG</button>
              <button type="button" aria-label="Export optimization comparison PNG" onClick={() => downloadSvgElementAsPng("optimizationComparisonSvg", "orca-optimization-comparison.png", 4, { background: "white" })}>Export PNG</button>
              <button type="button" aria-label="Export optimization comparison CSV" onClick={exportComparisonCsv}>Export CSV</button>
            </div>
          </div>
        </div>
        <div className="optimization-comparison-readout">
          <article>
            <span>Energy drop</span>
            <strong>{formatOptimizationEnergy(energyDrop, energyUnit)}</strong>
            <small>{`target cycle ${target.cycle} minus reference cycle ${reference.cycle}`}</small>
          </article>
          <article>
            <span>Reference to compare</span>
            <strong>{formatNumber(referenceToSelected.rmsdAng, 4, ` ${ANGSTROM}`)}</strong>
            <small>max atom shift {formatNumber(referenceToSelected.maxAtomDisplacementAng, 4, ` ${ANGSTROM}`)}</small>
          </article>
          <article>
            <span>Reference to target</span>
            <strong>{formatNumber(referenceToTarget.rmsdAng, 4, ` ${ANGSTROM}`)}</strong>
            <small>max atom shift {formatNumber(referenceToTarget.maxAtomDisplacementAng, 4, ` ${ANGSTROM}`)}</small>
          </article>
          <article>
            <span>Compare to target</span>
            <strong>{selectedToTarget ? formatNumber(selectedToTarget.rmsdAng, 4, ` ${ANGSTROM}`) : "same cycle"}</strong>
            <small>{selectedToTarget ? `max atom shift ${formatNumber(selectedToTarget.maxAtomDisplacementAng, 4, ` ${ANGSTROM}`)}` : "compare and target use the same parsed cycle"}</small>
          </article>
          <div className="optimization-bond-change-list">
            <strong>Largest bond-distance changes</strong>
            {referenceToTarget.topBondChanges.length ? referenceToTarget.topBondChanges.map((change) => (
              <span key={change.key}>
                {change.label}: {formatNumber(change.deltaAng, 4, ` ${ANGSTROM}`)}
              </span>
            )) : <span>No comparable bonds were inferred.</span>}
          </div>
        </div>
      </div>
    </section>
  );
}

function OptimizationTableDiagnosticsPanel({ table }: { table: TableDataset }) {
  const { columns, points } = buildOptimizationPoints(table);
  if (!columns || points.length < 2) {
    return null;
  }
  const first = points[0];
  const final = points[points.length - 1];
  const deltas = points.slice(1).map((point, index) => ({
    row: point.row,
    delta: point.y - points[index].y
  }));
  const largestStep = deltas.slice().sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))[0] ?? null;
  const minPoint = points.slice().sort((a, b) => a.y - b.y)[0];
  return (
    <section className="optimization-diagnostics-panel">
      <article className="metric-card">
        <span>Trajectory points</span>
        <strong>{points.length}</strong>
        <small>{columns.x ?? "row index"} vs {columns.y}</small>
      </article>
      <article className="metric-card">
        <span>Initial / final</span>
        <strong>{shortValue(first.y)} / {shortValue(final.y)}</strong>
        <small>rows {first.row} to {final.row}</small>
      </article>
      <article className="metric-card">
        <span>Total change</span>
        <strong>{shortValue(final.y - first.y)}</strong>
        <small>{columns.y}</small>
      </article>
      <article className="metric-card">
        <span>Largest step</span>
        <strong>{largestStep ? shortValue(largestStep.delta) : "N/A"}</strong>
        <small>{largestStep ? `ending row ${largestStep.row}` : "no step delta"}</small>
      </article>
      <article className="metric-card">
        <span>Minimum value</span>
        <strong>{shortValue(minPoint.y)}</strong>
        <small>{columns.x ?? "index"}={shortValue(minPoint.x)}</small>
      </article>
    </section>
  );
}

function OptimizationTableTrajectory({ table }: { table: TableDataset }) {
  const columns = getOptimizationColumns(table);
  const [hovered, setHovered] = useState<OptimizationPoint | null>(null);
  if (!columns) {
    return <div className="empty-state">This table does not contain cycle/iteration and value columns.</div>;
  }
  const points = buildOptimizationPoints(table).points;
  if (points.length < 2) {
    return <div className="empty-state">A trajectory plot needs at least two numeric ordered points.</div>;
  }
  const width = 1040;
  const height = 500;
  const pad = { left: 72, right: 28, top: 36, bottom: 62 };
  const xMin = Math.min(...points.map((point) => point.x));
  const xMax = Math.max(...points.map((point) => point.x));
  const yMin = Math.min(...points.map((point) => point.y));
  const yMax = Math.max(...points.map((point) => point.y));
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const linePoints = points.map((point) => `${xScale(point.x)},${yScale(point.y)}`).join(" ");
  return (
    <div className="primary-chart">
      <svg className="trajectory-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Optimization trajectory">
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        <polyline points={linePoints} className="trajectory-line" fill="none" />
        {points.map((point) => (
          <circle key={`${point.row}-${point.x}-${point.y}`} cx={xScale(point.x)} cy={yScale(point.y)} r={5} className="trajectory-point" onMouseEnter={() => setHovered(point)} onMouseLeave={() => setHovered(null)} />
        ))}
        <text x={width / 2} y={height - 10} textAnchor="middle" className="axis-title">{columns.x ?? "row index"}</text>
        <text x={16} y={24} className="axis-title">{columns.y}</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `Row ${hovered.row}: ${columns.x ?? "index"}=${shortValue(hovered.x)}, ${columns.y}=${shortValue(hovered.y)}`
          : `Showing ${points.length} ordered optimization point(s).`}
      </div>
    </div>
  );
}

function buildOptimizationInterpretationGate(
  geomOpt: Record<string, unknown>,
  points: OptimizationCyclePoint[],
  vibrations: Record<string, unknown> | null
): OptimizationInterpretationGate {
  const final = points[points.length - 1] ?? null;
  const first = points[0] ?? null;
  const settings = getRecord(geomOpt.settings);
  const tolerances = getRecord(geomOpt.tolerances);
  const orcaConverged = geomOpt.converged === true || final?.orcaConverged === true;
  const finalCriteria = final?.criteria ?? [];
  const passedCriteria = finalCriteria.filter((criterion) => criterion.converged === true).length;
  const openCriteria = finalCriteria.filter((criterion) => criterion.converged !== true);
  const worst = worstOptimizationCriterion(finalCriteria);
  const cycleCount = toNumber(geomOpt.n_cycles) ?? points.length;
  const maxIter = firstNumber(settings["Max. no of cycles        MaxIter"], settings.MaxIter, settings.maxiter);
  const reachedMaxIter = maxIter !== null && cycleCount >= maxIter && !orcaConverged;
  const energyDropKcal = first?.energyEh !== null && final?.energyEh !== null && first && final
    ? (final.energyEh - first.energyEh) * ENERGY_UNITS["kcal/mol"].factor
    : null;
  const energyIncreases = points.slice(1).filter((point, index) => {
    const previous = points[index];
    return point.energyEh !== null && previous?.energyEh !== null && point.energyEh > previous.energyEh + 1e-10;
  }).length;
  const energyRows = points.filter((point) => point.energyEh !== null);
  const lowestPoint = energyRows.slice().sort((a, b) => (a.energyEh ?? 0) - (b.energyEh ?? 0))[0] ?? null;
  const finalIsLowest = Boolean(final && lowestPoint && final.cycle === lowestPoint.cycle);
  const coordinateSystem = shortValue(settings["Choice of coordinates    CoordSys"] ?? settings.CoordSys ?? settings.coordinates);
  const updateMethod = shortValue(settings["Update method            Update"] ?? settings.Update ?? settings.update_method);
  const initialHessian = shortValue(settings["Initial Hessian          InHess"] ?? settings.InHess ?? settings.initial_hessian);
  const trustRadius = final?.trustRadiusBohr ?? firstNumber(settings.Trust, settings.trust_radius, settings["Trust"]);
  const maxStepSetting = firstNumber(settings.MaxStep, settings.max_step, tolerances.TolMaxD);
  const geometryCycles = points.filter((point) => point.geometryAtoms.length > 0).length;
  const finalGeometryAtoms = final?.geometryAtoms.length ?? getArray(geomOpt.final_geometry_angstrom).length;
  const imaginaryRows = vibrations ? getArray(vibrations.imaginary_modes).filter(isPlainObject) : [];
  const frequencyRows = vibrations ? getArray(vibrations.modes).filter(isPlainObject) : [];
  const imaginaryCount = vibrations
    ? imaginaryRows.length || frequencyRows.filter((mode) => (firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency) ?? 0) < -1).length
    : null;
  const hasFrequencyCheck = Boolean(vibrations && frequencyRows.length);
  const stationarityTone: OptimizationGateTone = !hasFrequencyCheck
    ? "warn"
    : imaginaryCount === 0
      ? "good"
      : "warn";
  const residualTone: OptimizationGateTone = !finalCriteria.length
    ? "muted"
    : openCriteria.length || !orcaConverged
      ? "warn"
      : "good";
  const tone: OptimizationGateTone = !points.length
    ? "muted"
    : orcaConverged && !openCriteria.length && hasFrequencyCheck && imaginaryCount === 0
      ? "good"
      : "warn";
  const verdict = !points.length
    ? "Optimization payload needs cycle evidence"
    : !orcaConverged
      ? "Optimization is not yet converged"
      : !hasFrequencyCheck
        ? "ORCA converged geometry; stationary-point class still unverified"
        : imaginaryCount === 0
          ? "Converged minimum candidate with frequency support"
          : imaginaryCount === 1
            ? "Converged geometry with one imaginary mode"
            : `Converged geometry with ${imaginaryCount} imaginary modes`;
  const claim = !orcaConverged
    ? "Use the trajectory to diagnose why optimization has not converged; do not reuse the final geometry as an optimized stationary point."
    : hasFrequencyCheck && imaginaryCount === 0
      ? "Use the final geometry as a method-specific minimum candidate, while reporting criteria, optimizer settings, and the frequency check."
      : "Use the final geometry as an ORCA-converged structure only; do not call it a minimum or transition state without the frequency/Hessian evidence.";
  const recommendation = !orcaConverged
    ? reachedMaxIter
      ? "Increase MaxIter or restart from the last geometry after inspecting the open convergence criteria and largest geometry moves."
      : "Inspect the worst criterion, optimizer settings, SCF quality, and geometry jumps before continuing or tightening the run."
    : hasFrequencyCheck
      ? "Report convergence thresholds and imaginary-mode count with the final coordinates; inspect any imaginary mode before chemical assignment."
      : "Run a frequency calculation on the final geometry to classify it as a minimum, transition state, or higher-order saddle point.";
  const caveat = "A converged optimization is a stationary-point candidate; only the Hessian/frequency pattern classifies minimum versus transition state.";
  const openLabels = openCriteria.map((criterion) => criterion.label).join(", ");
  const frequencyValue = !hasFrequencyCheck
    ? "frequency check absent"
    : imaginaryCount === 0
      ? "0 imaginary modes"
      : imaginaryCount === 1
        ? "1 imaginary mode"
        : `${imaginaryCount} imaginary modes`;

  const evidence: OptimizationGateRow[] = [
    {
      key: "status",
      label: "ORCA convergence signal",
      value: orcaConverged ? "converged" : reachedMaxIter ? "MaxIter reached" : "not converged",
      detail: `${formatNullableNumber(cycleCount, 0)} cycle(s)${maxIter !== null ? ` of MaxIter ${formatNullableNumber(maxIter, 0)}` : ""}; final cycle ${shortValue(final?.cycle)}.`,
      tone: orcaConverged ? "good" : "warn"
    },
    {
      key: "criteria",
      label: "Criterion contract",
      value: finalCriteria.length ? `${passedCriteria}/${finalCriteria.length} passed` : "criteria not parsed",
      detail: openCriteria.length
        ? `Convergence criteria open under the criterion contract: ${openLabels}.`
        : "Convergence criteria are within the parsed criterion contract for energy, gradient, and step tolerances.",
      tone: residualTone
    },
    {
      key: "worst-residual",
      label: "Worst residual",
      value: worst?.ratio !== null && worst ? `${worst.label} ${formatNumber(worst.ratio, 2, "x tol")}` : "ratio unavailable",
      detail: worst ? `value ${formatNullableNumber(worst.value, 8)} vs tolerance ${formatNullableNumber(worst.tolerance, 8)}.` : "Criterion values and tolerances are needed for a residual audit.",
      tone: worst && (worst.ratio ?? 0) <= 1 ? "good" : finalCriteria.length ? "warn" : "muted"
    },
    {
      key: "energy-path",
      label: "Energy path",
      value: energyDropKcal !== null ? formatOptimizationEnergy(energyDropKcal, "kcal/mol") : "energy path absent",
      detail: `${energyIncreases} uphill step(s); ${lowestPoint ? `lowest parsed energy at cycle ${lowestPoint.cycle}` : "lowest cycle unavailable"}${finalIsLowest ? "; final cycle is lowest." : "."}`,
      tone: finalIsLowest || !energyRows.length ? "good" : "warn"
    },
    {
      key: "optimizer-protocol",
      label: "Optimizer protocol",
      value: [coordinateSystem !== "N/A" ? coordinateSystem : "", updateMethod !== "N/A" ? updateMethod : ""].filter(Boolean).join(" / ") || "protocol partial",
      detail: `Initial Hessian ${initialHessian}; trust ${trustRadius !== null ? `${formatNullableNumber(trustRadius, 3)} bohr` : "not printed"}${maxStepSetting !== null ? `; max-step/tolerance ${formatNullableNumber(maxStepSetting, 4)}` : ""}.`,
      tone: Object.keys(settings).length ? "good" : "muted"
    },
    {
      key: "geometry-coverage",
      label: "Geometry coverage",
      value: `${geometryCycles}/${points.length} cycle geometries`,
      detail: `${finalGeometryAtoms || "N/A"} atom(s) in final geometry; RMSD initial-final ${formatNumber(geomOpt.rmsd_initial_to_final_ang, 4, ` ${ANGSTROM}`)}.`,
      tone: geometryCycles ? "good" : "muted"
    },
    {
      key: "frequency-followup",
      label: "Frequency follow-up",
      value: frequencyValue,
      detail: hasFrequencyCheck
        ? "Frequency/Hessian evidence is available for stationary-point classification."
        : "Optimization alone does not prove a true minimum or first-order saddle point.",
      tone: stationarityTone
    },
    {
      key: "reuse-scope",
      label: "Reuse scope",
      value: hasFrequencyCheck && imaginaryCount === 0 ? "minimum-candidate geometry" : orcaConverged ? "optimized-geometry candidate" : "diagnostic trajectory",
      detail: "Downstream spectra, thermochemistry, and surfaces should cite the final cycle, convergence thresholds, and frequency status.",
      tone: orcaConverged ? (hasFrequencyCheck ? stationarityTone : "warn") : "muted"
    }
  ];

  const reportRows: OptimizationGateRow[] = [
    {
      key: "geometry-report",
      label: "Final geometry report",
      value: `cycle ${shortValue(final?.cycle)}; ${formatNumber(geomOpt.final_energy_Eh, 8, " Eh")}`,
      detail: "Report final electronic energy, coordinates source, cycle number, and whether the final cycle is the lowest parsed energy.",
      tone: final ? "good" : "muted"
    },
    {
      key: "convergence-report",
      label: "Convergence report",
      value: `${passedCriteria}/${finalCriteria.length || 0} criteria`,
      detail: "Quote TolE, TolMaxG, TolRMSG, TolMaxD, TolRMSD or the named ORCA convergence level; disclose open criteria.",
      tone: residualTone
    },
    {
      key: "protocol-report",
      label: "Optimizer protocol report",
      value: [updateMethod !== "N/A" ? updateMethod : "", initialHessian !== "N/A" ? initialHessian : ""].filter(Boolean).join(" / ") || "settings partial",
      detail: "Report coordinate system, update/RFO/BFGS style, initial Hessian source, trust radius, MaxStep/MaxIter, and constraints if present.",
      tone: Object.keys(settings).length ? "good" : "muted"
    },
    {
      key: "stationarity-report",
      label: "Stationary-point report",
      value: frequencyValue,
      detail: "Use no-imaginary-mode language for minima and one relevant imaginary mode for transition-state candidates; otherwise keep it a candidate.",
      tone: stationarityTone
    },
    {
      key: "trajectory-report",
      label: "Trajectory handoff",
      value: "energy + residual trace",
      detail: "Keep the energy trajectory, worst criterion ratio, selected-cycle geometry, and exported profile CSV with any reused structure.",
      tone: points.length > 1 ? "good" : "muted"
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

function buildOptimizationStationaryClaimRows(
  geomOpt: Record<string, unknown>,
  points: OptimizationCyclePoint[],
  vibrations: Record<string, unknown> | null
): OptimizationStationaryClaimRow[] {
  const final = points[points.length - 1] ?? null;
  const first = points[0] ?? null;
  const settings = getRecord(geomOpt.settings);
  const tolerances = getRecord(geomOpt.tolerances);
  const orcaConverged = geomOpt.converged === true || final?.orcaConverged === true;
  const finalCriteria = final?.criteria ?? [];
  const passedCriteria = finalCriteria.filter((criterion) => criterion.converged === true).length;
  const openCriteria = finalCriteria.filter((criterion) => criterion.converged !== true);
  const worst = worstOptimizationCriterion(finalCriteria);
  const frequencyRows = vibrations ? getArray(vibrations.modes).filter(isPlainObject) : [];
  const imaginaryRows = vibrations ? getArray(vibrations.imaginary_modes).filter(isPlainObject) : [];
  const imaginaryCount = vibrations
    ? imaginaryRows.length || frequencyRows.filter((mode) => (firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency) ?? 0) < -1).length
    : null;
  const hasFrequencyCheck = Boolean(vibrations && frequencyRows.length);
  const coordinateSystem = shortValue(settings["Choice of coordinates    CoordSys"] ?? settings.CoordSys ?? settings.coordinates);
  const initialHessian = shortValue(settings["Initial Hessian          InHess"] ?? settings.InHess ?? settings.initial_hessian);
  const updateMethod = shortValue(settings["Update method            Update"] ?? settings.Update ?? settings.update_method);
  const maxIter = firstNumber(settings["Max. no of cycles        MaxIter"], settings.MaxIter, settings.maxiter);
  const cycleCount = toNumber(geomOpt.n_cycles) ?? points.length;
  const reachedMaxIter = maxIter !== null && cycleCount >= maxIter && !orcaConverged;
  const energyDropKcal = first?.energyEh !== null && final?.energyEh !== null && first && final
    ? (final.energyEh - first.energyEh) * ENERGY_UNITS["kcal/mol"].factor
    : null;
  const energyRows = points.filter((point) => point.energyEh !== null);
  const lowestPoint = energyRows.slice().sort((a, b) => (a.energyEh ?? 0) - (b.energyEh ?? 0))[0] ?? null;
  const finalIsLowest = Boolean(final && lowestPoint && final.cycle === lowestPoint.cycle);
  const classification = !orcaConverged
    ? "not an optimized stationary point"
    : !hasFrequencyCheck
      ? "optimized-geometry candidate"
      : imaginaryCount === 0
        ? "minimum candidate"
        : imaginaryCount === 1
          ? "transition-state candidate"
          : "higher-order saddle candidate";
  const hessianDetail = !hasFrequencyCheck
    ? "No Hessian/frequency payload is available, so the final geometry cannot be called a minimum or transition state."
    : imaginaryCount === 0
      ? "No imaginary mode was parsed; this supports minimum-candidate language when the Hessian was computed at the final geometry."
      : imaginaryCount === 1
        ? "One imaginary mode supports TS-candidate language only if the displacement follows the intended reaction coordinate."
        : `${imaginaryCount} imaginary modes indicate a higher-order saddle or instability; do not report a minimum or first-order TS.`;
  const reuseValue = !orcaConverged
    ? "diagnostic only"
    : !hasFrequencyCheck
      ? "structure-only candidate"
      : imaginaryCount === 0
        ? "minimum-backed reuse"
        : imaginaryCount === 1
          ? "TS-candidate reuse"
          : "reoptimize before reuse";
  return [
    {
      key: "convergence-boundary",
      label: "Convergence boundary",
      value: orcaConverged ? "ORCA-converged geometry" : reachedMaxIter ? "MaxIter/open trajectory" : "not converged",
      detail: `${formatNullableNumber(cycleCount, 0)} cycle(s)${maxIter !== null ? ` of MaxIter ${formatNullableNumber(maxIter, 0)}` : ""}; convergence is necessary but not sufficient for minimum or TS language.`,
      tone: orcaConverged ? "good" : "warn"
    },
    {
      key: "criterion-residuals",
      label: "Criterion residuals",
      value: finalCriteria.length ? `${passedCriteria}/${finalCriteria.length} final criteria passed` : "criterion contract missing",
      detail: worst ? `Worst residual ${worst.label}: ${formatNumber(worst.ratio, 2, "x tolerance")}; open criteria ${openCriteria.map((row) => row.label).join(", ") || "none"}.` : "Energy, gradient, and displacement tolerances must travel with the final structure.",
      tone: finalCriteria.length ? (openCriteria.length ? "warn" : "good") : "muted"
    },
    {
      key: "hessian-frequency-classification",
      label: "Hessian/frequency classification",
      value: classification,
      detail: hessianDetail,
      tone: !orcaConverged ? "warn" : hasFrequencyCheck && imaginaryCount === 0 ? "good" : "warn"
    },
    {
      key: "ts-mode-relevance",
      label: "TS mode relevance",
      value: hasFrequencyCheck ? `${formatNullableNumber(imaginaryCount, 0)} imaginary mode(s)` : "mode not checked",
      detail: imaginaryCount === 1
        ? "Inspect the imaginary normal mode and connect it to IRC/scan/reactant-product evidence before transition-state language."
        : "A transition-state claim needs exactly one relevant imaginary mode; other counts require reoptimization or different reaction-coordinate evidence.",
      tone: hasFrequencyCheck && imaginaryCount === 1 ? "warn" : hasFrequencyCheck && imaginaryCount === 0 ? "muted" : "warn"
    },
    {
      key: "downstream-reuse",
      label: "Downstream reuse",
      value: reuseValue,
      detail: `${energyDropKcal !== null ? `Energy change ${formatOptimizationEnergy(energyDropKcal, "kcal/mol")}; ` : ""}${finalIsLowest ? "final cycle is the lowest parsed energy; " : ""}spectra, thermochemistry, population, and surface interpretation must cite convergence plus Hessian/frequency status.`,
      tone: hasFrequencyCheck && imaginaryCount === 0 ? "good" : orcaConverged ? "warn" : "muted"
    },
    {
      key: "optimizer-hessian-provenance",
      label: "Optimizer/Hessian provenance",
      value: [coordinateSystem !== "N/A" ? coordinateSystem : "", updateMethod !== "N/A" ? updateMethod : ""].filter(Boolean).join(" / ") || "settings partial",
      detail: `Initial Hessian ${initialHessian}; exact or high-quality Hessian evidence is especially important for TS optimization and frequency classification.`,
      tone: Object.keys(settings).length ? "good" : "muted"
    }
  ];
}

function buildOptimizationClaimRouteRows(
  geomOpt: Record<string, unknown>,
  points: OptimizationCyclePoint[],
  vibrations: Record<string, unknown> | null
): OptimizationClaimRouteRow[] {
  const final = points[points.length - 1] ?? null;
  const settings = getRecord(geomOpt.settings);
  const tolerances = getRecord(geomOpt.tolerances);
  const orcaConverged = geomOpt.converged === true || final?.orcaConverged === true;
  const finalCriteria = final?.criteria ?? [];
  const openCriteria = finalCriteria.filter((criterion) => criterion.converged !== true);
  const passedCriteria = finalCriteria.filter((criterion) => criterion.converged === true).length;
  const worst = worstOptimizationCriterion(finalCriteria);
  const frequencyRows = vibrations ? getArray(vibrations.modes).filter(isPlainObject) : [];
  const imaginaryRows = vibrations ? getArray(vibrations.imaginary_modes).filter(isPlainObject) : [];
  const imaginaryCount = vibrations
    ? imaginaryRows.length || frequencyRows.filter((mode) => (firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency) ?? 0) < -1).length
    : null;
  const hasFrequencyCheck = Boolean(vibrations && frequencyRows.length);
  const coordinateSystem = shortValue(settings["Choice of coordinates    CoordSys"] ?? settings.CoordSys ?? settings.coordinates);
  const updateMethod = shortValue(settings["Update method            Update"] ?? settings.Update ?? settings.update_method);
  const initialHessian = shortValue(settings["Initial Hessian          InHess"] ?? settings.InHess ?? settings.initial_hessian);
  const maxIter = firstNumber(settings["Max. no of cycles        MaxIter"], settings.MaxIter, settings.maxiter);
  const cycleCount = toNumber(geomOpt.n_cycles) ?? points.length;
  const finalGeometryAtoms = final?.geometryAtoms.length ?? getArray(geomOpt.final_geometry_angstrom).length;
  const criterionEvidence = finalCriteria.length
    ? `${passedCriteria}/${finalCriteria.length} final criteria passed${worst ? `; worst residual ${worst.label} ${formatNumber(worst.ratio, 2, "x tolerance")}` : ""}`
    : "final energy/gradient/displacement criteria were not parsed";
  const frequencyEvidence = hasFrequencyCheck
    ? `${frequencyRows.length} frequency mode(s); ${formatNullableNumber(imaginaryCount, 0)} imaginary mode(s)`
    : "frequency/Hessian evidence absent";
  const optimizerEvidence = [
    coordinateSystem !== "N/A" ? coordinateSystem : "",
    updateMethod !== "N/A" ? updateMethod : "",
    initialHessian !== "N/A" ? `InHess ${initialHessian}` : ""
  ].filter(Boolean).join(" / ") || "optimizer settings partial";
  const routeTone = (required: boolean, caution = false): OptimizationGateTone => required ? (caution ? "warn" : "good") : "warn";
  return [
    {
      key: "converged-geometry-route",
      route: "Converged-geometry route",
      currentEvidence: orcaConverged
        ? `ORCA convergence signal at cycle ${shortValue(final?.cycle)}`
        : `${cycleCount} cycle(s)${maxIter !== null ? ` of MaxIter ${formatNullableNumber(maxIter, 0)}` : ""}; convergence not proven`,
      requiredEvidence: "Printed ORCA convergence signal plus closed energy, maximum/RMS gradient, and maximum/RMS displacement thresholds.",
      allowedLanguage: orcaConverged ? "Allowed: ORCA-converged geometry at the stated model chemistry." : "Allowed: optimization trajectory or last attempted geometry.",
      forbiddenLanguage: "Forbidden: minimum, transition state, or production geometry from an open optimization.",
      handoff: "Use this route before any stationary-point, frequency, thermochemistry, population, spectrum, or surface handoff.",
      tone: routeTone(orcaConverged)
    },
    {
      key: "criterion-contract-route",
      route: "Criterion-contract route",
      currentEvidence: criterionEvidence,
      requiredEvidence: "TolE, TolMaxG, TolRMSG, TolMaxD, TolRMSD or named ORCA convergence level, with every final criterion closed.",
      allowedLanguage: !openCriteria.length && finalCriteria.length ? "Allowed: all parsed final criteria satisfy the convergence contract." : "Allowed: partially converged trajectory with named open criteria.",
      forbiddenLanguage: "Forbidden: hide the worst residual or collapse several criteria into a single green check.",
      handoff: "Attach the criterion contract to the exported optimization protocol and selected-cycle geometry.",
      tone: finalCriteria.length ? (openCriteria.length ? "warn" : "good") : "muted"
    },
    {
      key: "minimum-classification-route",
      route: "Minimum-classification route",
      currentEvidence: frequencyEvidence,
      requiredEvidence: "Converged geometry, Hessian/frequency calculation at the final geometry, and zero chemically meaningful imaginary modes.",
      allowedLanguage: orcaConverged && hasFrequencyCheck && imaginaryCount === 0
        ? "Allowed: minimum candidate at the stated model chemistry."
        : "Allowed: optimized-geometry candidate pending Hessian/frequency classification.",
      forbiddenLanguage: "Forbidden: converged optimization equals minimum when frequency/Hessian evidence is absent or imaginary modes remain.",
      handoff: "Link to Vibrations for mode count, low-frequency treatment, scale factor, and thermochemistry status.",
      tone: routeTone(orcaConverged && hasFrequencyCheck && imaginaryCount === 0)
    },
    {
      key: "transition-state-route",
      route: "Transition-state route",
      currentEvidence: frequencyEvidence,
      requiredEvidence: "OptTS or equivalent TS search provenance, converged geometry, exactly one relevant imaginary mode, and IRC/scan/reactant-product evidence for that displacement.",
      allowedLanguage: orcaConverged && hasFrequencyCheck && imaginaryCount === 1
        ? "Allowed: transition-state candidate only after mode animation confirms the intended reaction coordinate."
        : "Allowed: TS search attempt or saddle candidate, with missing evidence named.",
      forbiddenLanguage: "Forbidden: TS claim from a high-energy point, endpoint scan maximum, or imaginary-mode count without mode relevance.",
      handoff: "Hand off to Scan/IRC/Vibrations with selected mode atoms, TS active atoms, and reaction-coordinate evidence.",
      tone: orcaConverged && hasFrequencyCheck && imaginaryCount === 1 ? "warn" : "muted"
    },
    {
      key: "optimizer-hessian-route",
      route: "Optimizer/Hessian provenance route",
      currentEvidence: `${optimizerEvidence}; ${Object.keys(tolerances).length ? "tolerances parsed" : "tolerances partial"}`,
      requiredEvidence: "Coordinate system, update/eigenvector-following route, initial Hessian source, MaxIter/MaxStep/trust radius, constraints, and exact/read/model Hessian status.",
      allowedLanguage: Object.keys(settings).length ? "Allowed: optimizer protocol is source-qualified." : "Allowed: optimization result with incomplete optimizer settings.",
      forbiddenLanguage: "Forbidden: compare optimization quality without coordinate, Hessian, constraint, and tolerance provenance.",
      handoff: "Keep optimizer/Hessian provenance with restarts, TS refinement, constrained scans, and failed-convergence diagnostics.",
      tone: Object.keys(settings).length ? "good" : "muted"
    },
    {
      key: "downstream-reuse-route",
      route: "Downstream-reuse route",
      currentEvidence: `${finalGeometryAtoms || "N/A"} final/selected atom(s); ${orcaConverged ? "converged" : "not converged"}; ${frequencyEvidence}`,
      requiredEvidence: "Final coordinates, model chemistry, selected cycle, criterion contract, stationary-point class, SCF caveats, and parser provenance.",
      allowedLanguage: orcaConverged && hasFrequencyCheck && imaginaryCount === 0
        ? "Allowed: geometry may seed spectra, thermochemistry, populations, and surfaces with frequency status attached."
        : "Allowed: diagnostic or structure-only handoff with stationary-point caveat.",
      forbiddenLanguage: "Forbidden: downstream property interpretation that silently drops convergence, SCF, or frequency/Hessian caveats.",
      handoff: "ORCA Parser remains the authority; Workbench modules must receive final-cycle, criterion, and stationary-class metadata.",
      tone: orcaConverged && hasFrequencyCheck && imaginaryCount === 0 ? "good" : orcaConverged ? "warn" : "muted"
    }
  ];
}

function buildOptimizationProtocolManifest(
  geomOpt: Record<string, unknown>,
  points: OptimizationCyclePoint[],
  selectedPoint: OptimizationCyclePoint | null,
  gate: OptimizationInterpretationGate,
  vibrations: Record<string, unknown> | null,
  stationaryClaimRows: OptimizationStationaryClaimRow[],
  claimRouteRows: OptimizationClaimRouteRow[]
): OptimizationProtocolManifest {
  const final = points[points.length - 1] ?? null;
  const first = points[0] ?? null;
  const settings = getRecord(geomOpt.settings);
  const tolerances = getRecord(geomOpt.tolerances);
  const orcaConverged = geomOpt.converged === true || final?.orcaConverged === true;
  const finalCriteria = final?.criteria ?? [];
  const passedCriteria = finalCriteria.filter((criterion) => criterion.converged === true).length;
  const openCriteria = finalCriteria.filter((criterion) => criterion.converged !== true);
  const worstResidual = worstOptimizationCriterion(finalCriteria);
  const energyRows = points.filter((point) => point.energyEh !== null);
  const lowestPoint = energyRows.slice().sort((a, b) => (a.energyEh ?? 0) - (b.energyEh ?? 0))[0] ?? null;
  const finalIsLowest = final && lowestPoint ? final.cycle === lowestPoint.cycle : null;
  const totalEnergyDropKcalMol = first?.energyEh !== null && final?.energyEh !== null && first && final
    ? (final.energyEh - first.energyEh) * ENERGY_UNITS["kcal/mol"].factor
    : null;
  const uphillStepCount = points.slice(1).filter((point, index) => {
    const previous = points[index];
    return point.energyEh !== null && previous?.energyEh !== null && point.energyEh > previous.energyEh + 1e-10;
  }).length;
  const coordinateSystem = shortValue(settings["Choice of coordinates    CoordSys"] ?? settings.CoordSys ?? settings.coordinates);
  const updateMethod = shortValue(settings["Update method            Update"] ?? settings.Update ?? settings.update_method);
  const initialHessian = shortValue(settings["Initial Hessian          InHess"] ?? settings.InHess ?? settings.initial_hessian);
  const maxIter = firstNumber(settings["Max. no of cycles        MaxIter"], settings.MaxIter, settings.maxiter);
  const trustRadiusBohr = final?.trustRadiusBohr ?? firstNumber(settings.Trust, settings.trust_radius, settings["Trust"]);
  const maxStepOrDisplacementTolerance = firstNumber(settings.MaxStep, settings.max_step, tolerances.TolMaxD);
  const finalAtomCount = final?.geometryAtoms.length || getArray(geomOpt.final_geometry_angstrom).length;
  const imaginaryRows = vibrations ? getArray(vibrations.imaginary_modes).filter(isPlainObject) : [];
  const frequencyRows = vibrations ? getArray(vibrations.modes).filter(isPlainObject) : [];
  const imaginaryModeCount = vibrations
    ? imaginaryRows.length || frequencyRows.filter((mode) => (firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency) ?? 0) < -1).length
    : null;
  const hasFrequencyFollowup = Boolean(vibrations && frequencyRows.length);
  const frequencyStatus = !hasFrequencyFollowup
    ? "frequency/Hessian follow-up absent"
    : imaginaryModeCount === 0
      ? "minimum candidate: no imaginary modes"
      : imaginaryModeCount === 1
        ? "transition-state candidate only if the imaginary mode matches the reaction coordinate"
        : "higher-order saddle candidate";

  return {
    schema: "orca-workbench/geometry-optimization-protocol.v1",
    interpretationGate: {
      verdict: gate.verdict,
      claim: gate.claim,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      reportRows: gate.reportRows
    },
    stationaryPointLedger: stationaryClaimRows,
    claimRouteMatrix: claimRouteRows,
    trajectory: {
      cycleCount: points.length,
      orcaConverged,
      finalCycle: final?.cycle ?? null,
      selectedCycle: selectedPoint?.cycle ?? null,
      lowestCycle: lowestPoint?.cycle ?? null,
      finalIsLowest,
      totalEnergyDropKcalMol,
      uphillStepCount,
      points: points.map((point) => ({
        cycle: point.cycle,
        energyEh: point.energyEh,
        relativeEnergyKcalMol: point.relativeEnergyKcal,
        energyChangeEh: point.energyChangeEh,
        trustRadiusBohr: point.trustRadiusBohr,
        rmsdToInitialAng: point.rmsdToInitialAng,
        rmsdToPreviousAng: point.rmsdToPreviousAng,
        passedCriteria: point.criteria.filter((criterion) => criterion.converged === true).length,
        totalCriteria: point.criteria.length,
        geometryAtomCount: point.geometryAtoms.length
      }))
    },
    convergence: {
      finalCriteria,
      passedCriteria,
      openCriteria,
      worstResidual,
      criterionContract: "ORCA optimization evidence is reported as an AND-style contract over energy, maximum/RMS gradient, maximum/RMS displacement, and the printed convergence signal."
    },
    optimizer: {
      optKeyword: shortValue(geomOpt.opt_keyword ?? "optimization"),
      coordinateSystem,
      updateMethod,
      initialHessian,
      maxIter,
      trustRadiusBohr,
      maxStepOrDisplacementTolerance,
      settings,
      tolerances
    },
    selectedGeometry: {
      selectedCycle: selectedPoint?.cycle ?? null,
      atomCount: selectedPoint?.geometryAtoms.length ?? 0,
      finalAtomCount,
      rmsdInitialToFinalAng: toNumber(geomOpt.rmsd_initial_to_final_ang),
      selectedRmsdToInitialAng: selectedPoint?.rmsdToInitialAng ?? null,
      selectedRmsdToPreviousAng: selectedPoint?.rmsdToPreviousAng ?? null,
      atoms: (selectedPoint?.geometryAtoms ?? []).map((atom) => ({
        index: atom.row,
        element: atom.symbol,
        label: atom.label,
        xAng: atom.xAng,
        yAng: atom.yAng,
        zAng: atom.zAng
      }))
    },
    frequencyFollowup: {
      present: hasFrequencyFollowup,
      imaginaryModeCount,
      modeCount: frequencyRows.length,
      status: frequencyStatus,
      minimumClaimAllowed: hasFrequencyFollowup && imaginaryModeCount === 0,
      transitionStateClaimAllowed: hasFrequencyFollowup && imaginaryModeCount === 1,
      caveat: "An optimization convergence flag alone does not classify a stationary point; the Hessian/frequency pattern must travel with the final coordinates."
    },
    reproducibility: {
      caveats: [
        gate.caveat,
        "Retain the ORCA Parser payload as the source of record for cycles, criteria, settings, and geometries.",
        "Reuse downstream spectra, thermochemistry, population, and surface results only with the convergence and frequency/Hessian status attached."
      ],
      exports: [
        "orca-geometry-optimization-protocol.json",
        "orca-optimization-claim-routes.json",
        "orca-geometry-optimization-profile.csv",
        "selected-cycle coordinates from ORCA Parser"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_TS.html"
      ]
    }
  };
}

function interpolateOptimizationFrame(points: OptimizationCyclePoint[], frame: number) {
  if (!points.length) {
    return {
      from: null,
      to: null,
      nearest: null,
      fraction: 0,
      atoms: [] as GeometryAtom[],
      energyEh: null as number | null,
      relativeEnergyKcal: null as number | null
    };
  }
  const safeFrame = clamp(frame, 0, Math.max(0, points.length - 1));
  const fromIndex = Math.floor(safeFrame);
  const toIndex = Math.min(points.length - 1, fromIndex + 1);
  const from = points[fromIndex] ?? points[0];
  const to = points[toIndex] ?? from;
  const fraction = from === to ? 0 : safeFrame - fromIndex;
  const nearest = fraction < 0.5 ? from : to;
  const atoms = interpolateOptimizationAtoms(from.geometryAtoms, to.geometryAtoms, fraction);
  return {
    from,
    to,
    nearest,
    fraction,
    atoms: atoms.length ? atoms : nearest.geometryAtoms,
    energyEh: interpolateNullableNumber(from.energyEh, to.energyEh, fraction),
    relativeEnergyKcal: interpolateNullableNumber(from.relativeEnergyKcal, to.relativeEnergyKcal, fraction)
  };
}

function interpolateOptimizationAtoms(fromAtoms: GeometryAtom[], toAtoms: GeometryAtom[], fraction: number): GeometryAtom[] {
  if (!fromAtoms.length || !toAtoms.length) {
    return fromAtoms.length ? fromAtoms : toAtoms;
  }
  const toByIdentity = new Map(toAtoms.map((atom) => [`${atom.row}:${atom.symbol}`, atom]));
  return fromAtoms
    .map((fromAtom) => {
      const toAtom = toByIdentity.get(`${fromAtom.row}:${fromAtom.symbol}`);
      if (!toAtom) {
        return null;
      }
      const x = interpolateNumber(fromAtom.xAng, toAtom.xAng, fraction);
      const y = interpolateNumber(fromAtom.yAng, toAtom.yAng, fraction);
      const z = interpolateNumber(fromAtom.zAng, toAtom.zAng, fraction);
      return {
        ...fromAtom,
        x,
        y,
        z,
        xAng: x,
        yAng: y,
        zAng: z
      };
    })
    .filter((atom): atom is GeometryAtom => atom !== null);
}

function interpolateNullableNumber(from: number | null, to: number | null, fraction: number) {
  if (from === null && to === null) {
    return null;
  }
  if (from === null) {
    return to;
  }
  if (to === null) {
    return from;
  }
  return interpolateNumber(from, to, fraction);
}

function interpolateNumber(from: number, to: number, fraction: number) {
  return from + (to - from) * clamp(fraction, 0, 1);
}

function buildOptimizationFitReferenceAtoms(points: OptimizationCyclePoint[]): GeometryAtom[] | null {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const point of points) {
    for (const atom of point.geometryAtoms) {
      minX = Math.min(minX, atom.xAng); maxX = Math.max(maxX, atom.xAng);
      minY = Math.min(minY, atom.yAng); maxY = Math.max(maxY, atom.yAng);
      minZ = Math.min(minZ, atom.zAng); maxZ = Math.max(maxZ, atom.zAng);
    }
  }
  if (!Number.isFinite(minX)) return null;
  const corners: GeometryAtom[] = [];
  let row = -1;
  for (const x of [minX, maxX]) {
    for (const y of [minY, maxY]) {
      for (const z of [minZ, maxZ]) {
        corners.push({
          row: row--,
          label: "fit",
          symbol: "C",
          x,
          y,
          z,
          xAng: x,
          yAng: y,
          zAng: z
        });
      }
    }
  }
  return corners;
}

function remapBondsToAtoms(bonds: GeometryBond[], atoms: GeometryAtom[]): GeometryBond[] {
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  return bonds
    .map((bond) => {
      const from = atomByRow.get(bond.from.row);
      const to = atomByRow.get(bond.to.row);
      if (!from || !to) {
        return null;
      }
      return {
        ...bond,
        from,
        to,
        distanceAng: atomDistanceAng(from, to)
      };
    })
    .filter((bond): bond is GeometryBond => bond !== null);
}

function compareOptimizationGeometries(from: OptimizationCyclePoint, to: OptimizationCyclePoint, topologyBonds: GeometryBond[]) {
  const fromAtoms = new Map(from.geometryAtoms.map((atom) => [atom.row, atom]));
  const toAtoms = new Map(to.geometryAtoms.map((atom) => [atom.row, atom]));
  const atomDeltas = from.geometryAtoms
    .map((fromAtom) => {
      const toAtom = toAtoms.get(fromAtom.row);
      if (!toAtom || toAtom.symbol !== fromAtom.symbol) {
        return null;
      }
      const displacement = atomDistanceAng(fromAtom, toAtom);
      return { atom: fromAtom, displacement };
    })
    .filter((item): item is { atom: GeometryAtom; displacement: number } => item !== null);
  const rmsdAng = atomDeltas.length
    ? Math.sqrt(atomDeltas.reduce((sum, item) => sum + item.displacement ** 2, 0) / atomDeltas.length)
    : null;
  const maxAtomDisplacementAng = atomDeltas.length ? Math.max(...atomDeltas.map((item) => item.displacement)) : null;
  const topBondChanges = topologyBonds
    .map((bond) => {
      const fromA = fromAtoms.get(bond.from.row);
      const fromB = fromAtoms.get(bond.to.row);
      const toA = toAtoms.get(bond.from.row);
      const toB = toAtoms.get(bond.to.row);
      if (!fromA || !fromB || !toA || !toB) {
        return null;
      }
      const deltaAng = atomDistanceAng(toA, toB) - atomDistanceAng(fromA, fromB);
      return {
        key: `${bond.from.row}-${bond.to.row}`,
        label: `${bond.from.symbol}${bond.from.row}-${bond.to.symbol}${bond.to.row}`,
        deltaAng
      };
    })
    .filter((change): change is { key: string; label: string; deltaAng: number } => change !== null)
    .sort((left, right) => Math.abs(right.deltaAng) - Math.abs(left.deltaAng))
    .slice(0, 4);
  return {
    rmsdAng,
    maxAtomDisplacementAng,
    topBondChanges
  };
}

function atomDistanceAng(left: GeometryAtom, right: GeometryAtom) {
  return Math.hypot(left.xAng - right.xAng, left.yAng - right.yAng, left.zAng - right.zAng);
}

export function buildOptimizationCyclePoints(geomOpt: Record<string, unknown>): OptimizationCyclePoint[] {
  const rawCycles = getArray(geomOpt.cycles).filter(isPlainObject);
  const energyValues = rawCycles
    .map((cycle) => toNumber(cycle.energy_Eh))
    .filter((value): value is number => value !== null);
  const minEnergy = energyValues.length ? Math.min(...energyValues) : null;
  return rawCycles
    .map((cycle, index) => {
      const cycleNumber = toNumber(cycle.cycle) ?? index + 1;
      const energyEh = toNumber(cycle.energy_Eh);
      return {
        cycle: cycleNumber,
        row: index + 1,
        energyEh,
        relativeEnergyKcal: energyEh !== null && minEnergy !== null ? (energyEh - minEnergy) * ENERGY_UNITS["kcal/mol"].factor : null,
        energyChangeEh: toNumber(cycle.energy_change_Eh),
        trustRadiusBohr: toNumber(cycle.trust_radius_bohr),
        rmsdToInitialAng: toNumber(cycle.rmsd_to_initial_ang),
        rmsdToPreviousAng: toNumber(cycle.rmsd_to_previous_ang),
        geometryAtoms: buildGeometryAtomsFromParsedList(getArray(cycle.geometry_angstrom).filter(isPlainObject)),
        criteria: buildOptimizationCriteria(getRecord(cycle.convergence)),
        internalMaxima: getRecord(cycle.internal_coord_maxima),
        orcaConverged: cycle.orca_converged === true
      };
    });
}

export function buildGeometryAtomsFromParsedList(rows: Record<string, unknown>[]): GeometryAtom[] {
  return extractGeometryAtoms({
    id: "optimization-cycle-geometry",
    title: `Optimization cycle geometry / ${ANGSTROM}`,
    propertyKey: "geom_opt",
    path: "geom_opt.cycles.geometry_angstrom",
    rows,
    // Parsed optimization geometries are Cartesian Angstrom rows; keep all
    // three coordinates required instead of treating a missing z as planar.
    columns: ["element", "symbol", "x", "y", "z"]
  });
}

function buildOptimizationCriteria(convergence: Record<string, unknown>): OptimizationCriterionPoint[] {
  return Object.entries(convergence).map(([key, raw]) => {
    const record = getRecord(raw);
    const value = toNumber(record.value);
    const tolerance = toNumber(record.tolerance);
    const ratio = value !== null && tolerance !== null && tolerance !== 0 ? Math.abs(value) / Math.abs(tolerance) : null;
    return {
      key,
      label: optimizationCriterionLabel(key),
      value,
      tolerance,
      ratio,
      converged: typeof record.converged === "boolean" ? record.converged : null
    };
  });
}

function optimizationCriterionLabel(key: string) {
  return key
    .replace(/^max_/, "MAX ")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
    .replace("Rms", "RMS")
    .replace("Max", "MAX");
}

function optimizationEnergyDisplayValue(valueKcal: number, unit: EnergyUnit) {
  return toDisplayEnergy(valueKcal / ENERGY_UNITS["kcal/mol"].factor, unit);
}

function formatOptimizationEnergy(valueKcal: number | null | undefined, unit: EnergyUnit) {
  if (valueKcal === null || valueKcal === undefined || !Number.isFinite(valueKcal)) {
    return "N/A";
  }
  return formatEnergyValue(valueKcal / ENERGY_UNITS["kcal/mol"].factor, unit);
}

function maxOptimizationCriterionRatio(criteria: OptimizationCriterionPoint[]) {
  const ratios = criteria
    .map((criterion) => criterion.ratio)
    .filter((ratio): ratio is number => ratio !== null && Number.isFinite(ratio));
  return ratios.length ? Math.max(...ratios) : null;
}

function worstOptimizationCriterion(criteria: OptimizationCriterionPoint[]) {
  return criteria
    .filter((criterion) => criterion.ratio !== null)
    .sort((a, b) => (b.ratio ?? 0) - (a.ratio ?? 0))[0] ?? null;
}

export function buildOptimizationPoints(table: TableDataset) {
  const columns = getOptimizationColumns(table);
  if (!columns) {
    return { columns: null, points: [] as OptimizationPoint[] };
  }
  const points = table.rows
    .map((row, index) => {
      const x = columns.x ? toNumber(row[columns.x]) ?? index + 1 : index + 1;
      const y = toNumber(row[columns.y]);
      if (y === null) {
        return null;
      }
      return { x, y, row: index + 1 };
    })
    .filter((point): point is OptimizationPoint => point !== null);
  return { columns, points };
}

