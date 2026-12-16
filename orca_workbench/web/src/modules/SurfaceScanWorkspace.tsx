import { ReactNode, useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { inferDisplayGeometryBonds } from "./moleculeConnectivity";
import { normalizeElementSymbol } from "./moleculeElementPalettes";
import { availableScanProfile, buildSurfaceScanExportRows, buildSurfaceScanPoints, findSurfaceScanFrame, scanProfilePoints, scanSeriesSegments, type SurfaceScanPoint, type SurfaceScanStructureFrame } from "./surfaceScanModel";
import { formatEnergyValue, toDisplayEnergy } from "./workbenchEnergy";
import {
  downloadCsv,
  downloadFile,
  formatNullableNumber,
  formatNumber,
  formatPropertyTitle,
  getArray,
  getRecord,
  isPlainObject,
  parseFiniteNumberInput,
  shortValue,
  toNumber
} from "./workbenchShared";
import {
  getSurfaceScanObject,
  keyMatchesView
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import { ENERGY_UNITS } from "../workbenchDomain";
import type {
  EnergyUnit,
  GeometryAtom,
  GeometryBond,
  MoleculeProjection,
  SurfaceScanGateRow,
  SurfaceScanGateTone,
  SurfaceScanInterpretationGate
} from "../workbenchDomain";
type SurfaceScanProtocolManifest = ReturnType<typeof buildSurfaceScanProtocolManifest>;

export type SurfaceScanMoleculeViewerProps = {
  job: null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  projection: MoleculeProjection;
  showLabels: boolean;
  dipole: null;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
};
export function SurfaceScanWorkspace({
  properties,
  visibleKeys,
  tables,
  renderMoleculeViewer
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  renderMoleculeViewer: (props: SurfaceScanMoleculeViewerProps) => ReactNode;
}) {
  const scan = getSurfaceScanObject(properties);
  const [energyUnit, setEnergyUnit] = useState<EnergyUnit>("kcal/mol");
  const [surfaceMode, setSurfaceMode] = useState<"actual" | "scf" | "both">("both");
  const [selectedStep, setSelectedStep] = useState<number | null>(null);
  const [coordinateIndex, setCoordinateIndex] = useState(0);
  const [projection, setProjection] = useState<MoleculeProjection>("iso");
  const [showStructureLabels, setShowStructureLabels] = useState(true);
  const parameters = useMemo(() => scan ? getArray(scan.parameters).filter(isPlainObject) : [], [scan]);
  const steps = useMemo(() => scan ? getArray(scan.steps).filter(isPlainObject) : [], [scan]);
  const coordinateCount = Math.max(0, parameters.length, ...steps.map(step => getArray(step.coordinate_values).length));
  const activeCoordinate = coordinateCount ? Math.min(coordinateIndex, coordinateCount - 1) : -1;
  const scanPoints = useMemo(() => buildSurfaceScanPoints(steps, activeCoordinate), [steps, activeCoordinate]);
  const structureFrames = useMemo(() => scan ? buildSurfaceScanFrames(scan) : [], [scan]);
  const selectedPoint = scanPoints.find((point) => point.row === selectedStep) ?? scanPoints[0] ?? null;
  const selectedFrame = selectedPoint ? findSurfaceScanFrame(structureFrames, selectedPoint) : null;
  const structureAtoms = selectedFrame?.atoms ?? [];
  const structureBonds = useMemo(() => inferDisplayGeometryBonds(structureAtoms), [structureAtoms]);
  const sidecars = useMemo(() => scan ? getRecord(scan.sidecar_files) : {}, [scan]);
  const scanGate = useMemo(
    () => scan ? buildSurfaceScanInterpretationGate(scan, scanPoints, parameters, sidecars, structureFrames) : null,
    [scan, scanPoints, parameters, sidecars, structureFrames]
  );
  const scanProtocolManifest = useMemo(
    () => scan && scanGate
      ? buildSurfaceScanProtocolManifest(scan, scanPoints, parameters, sidecars, structureFrames, selectedPoint, selectedFrame, surfaceMode, scanGate)
      : null,
    [scan, scanGate, scanPoints, parameters, sidecars, structureFrames, selectedPoint, selectedFrame, surfaceMode]
  );
  useEffect(() => {
    if (!scanPoints.length) {
      setSelectedStep(null);
      return;
    }
    if (selectedStep === null || !scanPoints.some((point) => point.row === selectedStep)) {
      setSelectedStep(scanPoints[0].row);
    }
  }, [scanPoints, selectedStep]);
  const scanTables = tables.filter((table) => keyMatchesView(table.propertyKey, "scan"));
  if (!scan) {
    return (
      <DomainEmpty
        title="No surface-scan payload was detected"
        body="The Workbench could not find scan parameters, constrained optimization steps, or surface sidecar files."
        fallback={properties ? <DomainWorkspace view="scan" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  return (
    <div className="domain-visual-workspace scan-workspace">
      <section className="scan-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">Surface scan</p>
            <h3>Coordinate scan profile and generated trajectory files</h3>
          </div>
          <span className="density-badge">{shortValue(scan.mode)} scan</span>
        </div>
        <div className="density-metric-grid">
          <article className="metric-card">
            <span>Parameters</span>
            <strong>{shortValue(scan.n_parameters ?? parameters.length)}</strong>
            <small>{parameters.map((row) => shortValue(row.label)).filter(Boolean).join(", ") || "labels not parsed"}</small>
          </article>
          <article className="metric-card">
            <span>Steps</span>
            <strong>{shortValue(scan.n_constrained_optimizations ?? steps.length)}</strong>
            <small>{shortValue(scan.simultaneous_scan ?? "single coordinate")}</small>
          </article>
          <article className="metric-card">
            <span>Energy span</span>
            <strong>{formatNumber(scan.actual_energy_span_kcal_mol, 4, " kcal/mol")}</strong>
            <small>actual surface</small>
          </article>
          <article className="metric-card">
            <span>SCF span</span>
            <strong>{formatNumber(scan.scf_energy_span_kcal_mol, 4, " kcal/mol")}</strong>
            <small>SCF sidecar surface</small>
          </article>
        </div>
      </section>
      <SurfaceScanControlsPanel
        points={scanPoints}
        energyUnit={energyUnit}
        surfaceMode={surfaceMode}
        selectedStep={selectedPoint?.row ?? null}
        onEnergyUnitChange={setEnergyUnit}
        onSurfaceModeChange={setSurfaceMode}
        onSelectedStepChange={setSelectedStep}
        coordinateIndex={activeCoordinate}
        coordinateCount={coordinateCount}
        parameters={parameters}
        onCoordinateChange={setCoordinateIndex}
      />
      <SurfaceScanChart
        points={scanPoints}
        energyUnit={energyUnit}
        surfaceMode={surfaceMode}
        selectedStep={selectedPoint?.row ?? null}
        onSelectStep={setSelectedStep}
      />
      <SurfaceScanStructurePanel
        selectedPoint={selectedPoint}
        selectedFrame={selectedFrame}
        atoms={structureAtoms}
        bonds={structureBonds}
        projection={projection}
        showLabels={showStructureLabels}
        onProjectionChange={setProjection}
        onShowLabelsChange={setShowStructureLabels}
        renderMoleculeViewer={renderMoleculeViewer}
      />
      <SurfaceScanCoordinatePanel parameters={parameters} scan={scan} points={scanPoints} />
      <SurfaceScanDiagnosticsPanel points={scanPoints} energyUnit={energyUnit} />
      <SurfaceScanDecisionPanel points={scanPoints} parameters={parameters} energyUnit={energyUnit} selectedPoint={selectedPoint} />
      <SurfaceScanSidecarPanel scan={scan} sidecars={sidecars} selectedPoint={selectedPoint} selectedFrame={selectedFrame} />
      <SurfaceScanStepList points={scanPoints} selectedStep={selectedPoint?.row ?? null} energyUnit={energyUnit} onSelectStep={setSelectedStep} />
      <details className="scientific-context"><summary>Complete scan records and source fields</summary>
      <TablePreview table={{ id: "surface-scan-complete-steps", title: "Complete scan step records", propertyKey: "surface_scan", path: "surface_scan.steps", rows: buildSurfaceScanExportRows(scanPoints), columns: Object.keys(buildSurfaceScanExportRows(scanPoints)[0] ?? {}) }} maxRows={12}
        onRowSelect={row => setSelectedStep(Number(row.source_row))} isRowSelected={row => row.source_row === selectedPoint?.row} selectionLabel="Inspect scan record" />
      </details>
      {scanTables[0] && <TablePreview table={scanTables[0]} maxRows={12} />}
      <ModuleAuditDrawer
        title="Scan method notes and exports"
        summary="Interpretation gate, scan protocol, and sidecar/file caveats."
      >
        {scanGate && <SurfaceScanInterpretationGatePanel gate={scanGate} />}
        {scanGate && scanProtocolManifest && (
          <SurfaceScanProtocolPanel gate={scanGate} manifest={scanProtocolManifest} />
        )}
      </ModuleAuditDrawer>
    </div>
  );
}

function SurfaceScanInterpretationGatePanel({ gate }: { gate: SurfaceScanInterpretationGate }) {
  return (
    <section className="scan-gate-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Surface-scan interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Coordinate definition, actual-energy profile, extrema, and sidecar structures stay together.</span>
      </div>
      <div className="scan-gate-summary-grid">
        <article className={`scan-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="scan-gate-card warn">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="scan-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="scan-gate-evidence-grid">
        {gate.evidence.map((row) => (
          <article className={`scan-gate-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
      <div className="scan-gate-report-grid">
        {gate.reportRows.map((row) => (
          <article className={`scan-gate-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function SurfaceScanProtocolPanel({
  gate,
  manifest
}: {
  gate: SurfaceScanInterpretationGate;
  manifest: SurfaceScanProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const rows = [...gate.evidence, ...gate.reportRows];
  return (
    <section className={`scan-protocol-panel ${gate.tone}`} aria-label="Surface-scan protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Surface-scan protocol</p>
          <h3>Coordinate definition, extrema, structures, and TS handoff</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-surface-scan-protocol.json", "application/json", manifestText)}>
          Export scan protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the relaxed-scan contract, coordinate definition, actual energy profile, SCF diagnostic surface, endpoint/interior extrema, direction/order risk, sidecar provenance, selected structure, and TS/frequency follow-up.
      </span>
      <div className="scan-protocol-grid" aria-label="Surface-scan protocol evidence">
        {rows.map((row) => (
          <article className={`scan-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function SurfaceScanControlsPanel({
  points,
  energyUnit,
  surfaceMode,
  selectedStep,
  onEnergyUnitChange,
  onSurfaceModeChange,
  onSelectedStepChange,
  coordinateIndex,
  coordinateCount,
  parameters,
  onCoordinateChange
}: {
  points: SurfaceScanPoint[];
  energyUnit: EnergyUnit;
  surfaceMode: "actual" | "scf" | "both";
  selectedStep: number | null;
  onEnergyUnitChange: (unit: EnergyUnit) => void;
  onSurfaceModeChange: (mode: "actual" | "scf" | "both") => void;
  onSelectedStepChange: (step: number) => void;
  coordinateIndex: number;
  coordinateCount: number;
  parameters: Record<string, unknown>[];
  onCoordinateChange: (index: number) => void;
}) {
  const exportRows = buildSurfaceScanExportRows(points);
  const exportColumns = Object.keys(exportRows[0] ?? {});
  return (
    <section className="scan-control-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Scan controls</p>
          <h3>Coordinate, surface, and selected structure</h3>
        </div>
        <button type="button" onClick={() => downloadCsv("orca-surface-scan-selected-profile.csv", exportRows, exportColumns)}>
          Export profile CSV
        </button>
      </div>
      <div className="scan-control-grid">
        <label><span>Profile coordinate</span><select aria-label="Surface scan coordinate" value={coordinateIndex} onChange={event => onCoordinateChange(Number(event.target.value))}>
          <option value={-1}>Scan step</option>
          {Array.from({ length: coordinateCount }, (_, index) => <option key={index} value={index}>{points.find(point => point.coordinateLabels[index])?.coordinateLabels[index] || String(parameters[index]?.label ?? `Coordinate ${index + 1}`)}{parameters[index]?.unit ? ` (${parameters[index].unit})` : ""}</option>)}
        </select><small>{coordinateCount > 1 ? "One coordinate projection of the ordered scan; other coordinates may also vary." : coordinateCount ? "Reported scan coordinate" : "No coordinate values reported; using explicit step numbers."}</small></label>
        <label>
          <span>Energy unit</span>
          <select aria-label="Surface scan energy unit" value={energyUnit} onChange={(event) => onEnergyUnitChange(event.target.value as EnergyUnit)}>
            {Object.keys(ENERGY_UNITS).map((unit) => <option key={unit} value={unit}>{ENERGY_UNITS[unit as EnergyUnit].label}</option>)}
          </select>
        </label>
        <label>
          <span>Surface</span>
          <select aria-label="Surface scan energy surface" value={surfaceMode} onChange={(event) => onSurfaceModeChange(event.target.value as "actual" | "scf" | "both")}>
            <option value="both">actual + SCF</option>
            <option value="actual">actual energy</option>
            <option value="scf">SCF energy</option>
          </select>
        </label>
        <label>
          <span>Selected step</span>
          <select
            aria-label="Surface scan selected step"
            value={selectedStep ?? ""}
            onChange={(event) => onSelectedStepChange(parseFiniteNumberInput(event.target.value, selectedStep ?? points[0]?.step ?? 1))}
          >
            {points.map((point) => (
              <option key={point.row} value={point.row}>
                {`${scanStepLabel(point)} - ${formatScanCoordinate(point)}`}
              </option>
            ))}
          </select>
        </label>
      </div>
    </section>
  );
}

function SurfaceScanCoordinatePanel({
  parameters,
  scan,
  points
}: {
  parameters: Record<string, unknown>[];
  scan: Record<string, unknown>;
  points: SurfaceScanPoint[];
}) {
  const firstCoordinate = points[0]?.coord;
  const lastCoordinate = points[points.length - 1]?.coord;
  const direction = points.length >= 2 && firstCoordinate != null && lastCoordinate != null ? lastCoordinate - firstCoordinate : null;
  const hasPeriodicTorsion = parameters.some((parameter) => {
    const kind = String(parameter.kind ?? "").toUpperCase();
    const start = toNumber(parameter.start);
    const end = toNumber(parameter.end);
    return kind === "D" && start !== null && end !== null && Math.abs(end - start) >= 360;
  });
  return (
    <section className="scan-coordinate-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Reaction coordinate</p>
          <h3>{parameters.length ? `${parameters.length} scanned coordinate(s)` : "Coordinate definition unavailable"}</h3>
        </div>
        <span className={hasPeriodicTorsion ? "density-badge warn" : "density-badge"}>
          {hasPeriodicTorsion ? "periodic torsion" : `${shortValue(scan.mode)} scan`}
        </span>
      </div>
      <div className="scan-coordinate-grid">
        {parameters.map((parameter, index) => (
          <article className="scan-coordinate-card" key={`${shortValue(parameter.label)}-${index}`}>
            <strong>{shortValue(parameter.label ?? parameter.coordinate_type ?? `Coordinate ${index + 1}`)}</strong>
            <span>{shortValue(parameter.coordinate_type ?? parameter.kind)} {formatScanAtomList(getArray(parameter.atoms))}</span>
            <small>
              {parameter.mode === "values"
                ? `${getArray(parameter.values).length} explicit value(s), ${shortValue(parameter.unit)}`
                : `${formatNullableNumber(parameter.start, 4)} -> ${formatNullableNumber(parameter.end, 4)} ${shortValue(parameter.unit)} in ${shortValue(parameter.steps)} step(s)`}
            </small>
          </article>
        ))}
        {!parameters.length && <div className="empty-state small">No scan coordinate block was parsed.</div>}
      </div>
      <div className="scan-audit-row">
        <strong>Scan audit</strong>
        <span>{direction === null ? "direction unavailable" : direction < 0 ? "decreasing coordinate" : direction > 0 ? "increasing coordinate" : "flat coordinate"}</span>
        <span>{shortValue(scan.simultaneous_scan ?? "single/nested scan")}</span>
        <span>{hasPeriodicTorsion ? "torsion endpoints may be equivalent" : "non-periodic coordinate view"}</span>
      </div>
    </section>
  );
}

function SurfaceScanDiagnosticsPanel({ points, energyUnit }: { points: SurfaceScanPoint[]; energyUnit: EnergyUnit }) {
  const available = availableScanProfile(points);
  if (!available.length) {
    return null;
  }
  const minimum = available.slice().sort((a, b) => a.energy - b.energy)[0];
  const maximum = available.slice().sort((a, b) => b.energy - a.energy)[0];
  const span = maximum.energy - minimum.energy;
  const both = points.filter((point) => point.actualEnergy !== null && point.scfEnergy !== null);
  const maxRelaxationDelta = both.length
    ? Math.max(...both.map((point) => Math.abs((point.actualEnergy ?? 0) - (point.scfEnergy ?? 0))))
    : null;
  return (
    <section className="scan-diagnostics-panel">
      <article className="metric-card">
        <span>Scan points</span>
        <strong>{points.length}</strong>
        <small>{available.length} energies in the analysis series; {both.length} actual/SCF pairs</small>
      </article>
      <article className="metric-card">
        <span>Minimum</span>
        <strong>{scanStepLabel(minimum)}</strong>
        <small>{formatScanEnergy(minimum.energy, energyUnit)} at {formatNumber(minimum.coord, 4, "")}</small>
      </article>
      <article className="metric-card">
        <span>Barrier/span</span>
        <strong>{formatScanEnergy(span, energyUnit)}</strong>
        <small>maximum at {scanStepLabel(maximum)}</small>
      </article>
      <article className="metric-card">
        <span>SCF relaxation delta</span>
        <strong>{formatScanEnergy(maxRelaxationDelta, energyUnit)}</strong>
        <small>{both.length ? "max |actual - SCF|" : "paired energies unavailable"}</small>
      </article>
    </section>
  );
}

function SurfaceScanDecisionPanel({
  points,
  parameters,
  energyUnit,
  selectedPoint
}: {
  points: SurfaceScanPoint[];
  parameters: Record<string, unknown>[];
  energyUnit: EnergyUnit;
  selectedPoint: SurfaceScanPoint | null;
}) {
  const available = availableScanProfile(points);
  if (!available.length) {
    return null;
  }
  const minimum = available.slice().sort((a, b) => a.energy - b.energy)[0];
  const maximum = available.slice().sort((a, b) => b.energy - a.energy)[0];
  const extrema = findSurfaceScanLocalExtrema(points);
  const profile = scanProfilePoints(points);
  const firstEnergy = profile[0]?.energy;
  const lastEnergy = profile[profile.length - 1]?.energy;
  const endpointDelta = firstEnergy != null && lastEnergy != null ? lastEnergy - firstEnergy : null;
  const hasStructureFrames = points.some((point) => point.structureFrame !== null);
  const tsGuessQuality = extrema.maxima.some(point => point.row === maximum.row) ? "bracketed sampled maximum" : "maximum not bracketed";
  return (
    <section className="scan-decision-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Surface interpretation</p>
          <h3>Minima, barrier candidate, and structure linkage</h3>
        </div>
        <span className="density-badge">{tsGuessQuality}</span>
      </div>
      <div className="scan-decision-grid">
        <article className="scan-decision-card">
          <span>Barrier candidate</span>
          <strong>{scanStepLabel(maximum)}</strong>
          <small>{formatScanEnergy(maximum.energy, energyUnit)} at {formatScanCoordinate(maximum)}</small>
        </article>
        <article className="scan-decision-card">
          <span>Lowest sampled energy</span>
          <strong>{scanStepLabel(minimum)}</strong>
          <small>{formatScanEnergy(minimum.energy, energyUnit)} at {formatScanCoordinate(minimum)}</small>
        </article>
        <article className="scan-decision-card">
          <span>Endpoint bias</span>
          <strong>{formatScanEnergy(endpointDelta, energyUnit)}</strong>
          <small>last minus first relative energy</small>
        </article>
        <article className="scan-decision-card">
          <span>Local extrema</span>
          <strong>{extrema.maxima.length}/{extrema.minima.length}</strong>
          <small>maxima/minima detected along ordered coordinate</small>
        </article>
        <article className="scan-decision-card">
          <span>Selected structure</span>
          <strong>{selectedPoint ? scanStepLabel(selectedPoint) : "N/A"}</strong>
          <small>{hasStructureFrames ? `frame ${shortValue(selectedPoint?.structureFrame)}` : "no structure frames parsed"}</small>
        </article>
        <article className="scan-decision-card">
          <span>Coordinate class</span>
          <strong>{parameters.map((parameter) => shortValue(parameter.kind)).filter(Boolean).join(" + ") || "N/A"}</strong>
          <small>{parameters.map((parameter) => shortValue(parameter.coordinate_type)).filter(Boolean).join(", ") || "definition unavailable"}</small>
        </article>
      </div>
    </section>
  );
}

function SurfaceScanChart({
  points,
  energyUnit,
  surfaceMode,
  selectedStep,
  onSelectStep
}: {
  points: SurfaceScanPoint[];
  energyUnit: EnergyUnit;
  surfaceMode: "actual" | "scf" | "both";
  selectedStep: number | null;
  onSelectStep: (step: number) => void;
}) {
  const [hovered, setHovered] = useState<SurfaceScanPoint | null>(null);
  const actualSegments = scanSeriesSegments(points, "actualEnergy");
  const scfSegments = scanSeriesSegments(points, "scfEnergy");
  const visibleSamples = [...(surfaceMode === "scf" ? [] : actualSegments.flat()), ...(surfaceMode === "actual" ? [] : scfSegments.flat())];
  if (!visibleSamples.length) return <div className="empty-state small">No energies and coordinates are available for this profile. All parsed step records remain available below.</div>;
  const width = 1040;
  const height = 360;
  const pad = { left: 68, right: 42, top: 30, bottom: 54 };
  const xMin = Math.min(...visibleSamples.map(sample => sample.x));
  const xMax = Math.max(...visibleSamples.map(sample => sample.x));
  const allEnergies = visibleSamples.map(sample => scanEnergyDisplayValue(sample.y, energyUnit));
  const yMin = Math.min(...allEnergies, 0);
  const yMax = Math.max(...allEnergies, 1);
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const xScale = (value: number) => pad.left + ((value - xMin) / xSpan) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const segmentPath = (segment: typeof actualSegments[number]) => segment.map(sample => `${xScale(sample.x)},${yScale(scanEnergyDisplayValue(sample.y, energyUnit))}`).join(" ");
  const available = scanProfilePoints(points, surfaceMode).filter((point): point is SurfaceScanPoint & { energy: number; coord: number } => point.energy !== null && point.coord !== null);
  const maxPoint = available.slice().sort((a, b) => b.energy - a.energy)[0];
  const minPoint = available.slice().sort((a, b) => a.energy - b.energy)[0];
  const extrema = findSurfaceScanLocalExtrema(points, surfaceMode);
  return (
    <section className="primary-chart scan-chart">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Relaxed scan profile</p>
          <h3>Relative energy along {points[0]?.coordinateLabel ?? "the selected coordinate"}</h3>
        </div>
        <span className="quiet-text">Click a point to synchronize the selected structure.</span>
      </div>
      <PlotExportMenu filename="orca-surface-scan-profile" data={points.map((point) => ({
        source_row: point.row, step: point.reportedStep, coordinate: point.coord, coordinate_label: point.coordinateLabel,
        selected_energy: scanPointEnergyKcal(point, surfaceMode) === null ? null : scanEnergyDisplayValue(scanPointEnergyKcal(point, surfaceMode)!, energyUnit),
        actual_energy: point.actualEnergy === null ? null : scanEnergyDisplayValue(point.actualEnergy, energyUnit),
        scf_energy: point.scfEnergy === null ? null : scanEnergyDisplayValue(point.scfEnergy, energyUnit),
        energy_unit: energyUnit,
        selected: point.row === selectedStep
      }))} settings={{ energy_unit: energyUnit, surface_mode: surfaceMode, selected_source_row: selectedStep, selected_step: points.find(point => point.row === selectedStep)?.reportedStep ?? null, coordinate_index: points[0]?.coordinateIndex, coordinate_label: points[0]?.coordinateLabel, missing_values: "gaps; no interpolation or energy-source substitution", width, height }} />
      <svg viewBox={`0 0 ${width} ${height}`} className="scan-svg" role="img" aria-label="Surface scan energy profile">
        <rect className="chart-bg" width={width} height={height} />
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = pad.top + fraction * (height - pad.top - pad.bottom);
          return <line className="grid-line" key={fraction} x1={pad.left} x2={width - pad.right} y1={y} y2={y} />;
        })}
        {surfaceMode !== "scf" && actualSegments.map((segment, index) => <polyline key={`actual-${index}`} className="scan-profile-line" points={segmentPath(segment)} />)}
        {surfaceMode !== "actual" && scfSegments.map((segment, index) => <polyline key={`scf-${index}`} className="scan-profile-line scf" points={segmentPath(segment)} />)}
        {available.filter(point => point === maxPoint || point === minPoint || [...extrema.maxima, ...extrema.minima].some(extremum => extremum.row === point.row)).map((point) => {
          const kind = point === maxPoint ? "maximum" : point === minPoint ? "minimum" : extrema.maxima.some(extremum => extremum.row === point.row) ? "local-max" : "local-min";
          return (
            <circle
              key={`extrema-${kind}-${point.row}`}
              className={`scan-extrema-point ${kind}`}
              cx={xScale(point.coord)}
              cy={yScale(scanEnergyDisplayValue(point.energy, energyUnit))}
              r={point === maxPoint || point === minPoint ? 8 : 6}
            />
          );
        })}
        {visibleSamples.map(({ point, x, y }, index) => (
          <circle
            key={`${point.row}-${index}`}
            className={`scan-point${selectedStep === point.row ? " selected" : ""}`}
            cx={xScale(x)}
            cy={yScale(scanEnergyDisplayValue(y, energyUnit))}
            r={4.2}
            onMouseEnter={() => setHovered(point)}
            onMouseLeave={() => setHovered(null)}
            onClick={() => onSelectStep(point.row)}
          />
        ))}
        <text className="axis-title" x={width / 2} y={height - 16} textAnchor="middle">{points[0]?.coordinateLabel ?? "Scanned coordinate"}</text>
        <text className="axis-title" x={18} y={24}>Relative energy ({ENERGY_UNITS[energyUnit].label})</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `${scanStepLabel(hovered)}: ${formatScanCoordinate(hovered)}, actual=${formatScanEnergy(hovered.actualEnergy, energyUnit)}, SCF=${formatScanEnergy(hovered.scfEnergy, energyUnit)}`
          : `${points.length} parsed steps. Solid line: actual energy; secondary line: SCF. Missing coordinates or energies remain gaps; points follow scan order.`}
      </div>
    </section>
  );
}

function SurfaceScanStructurePanel({
  selectedPoint,
  selectedFrame,
  atoms,
  bonds,
  projection,
  showLabels,
  onProjectionChange,
  onShowLabelsChange,
  renderMoleculeViewer
}: {
  selectedPoint: SurfaceScanPoint | null;
  selectedFrame: SurfaceScanStructureFrame | null;
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  projection: MoleculeProjection;
  showLabels: boolean;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
  renderMoleculeViewer: (props: SurfaceScanMoleculeViewerProps) => ReactNode;
}) {
  return (
    <section className="scan-structure-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Selected scan structure</p>
          <h3>{selectedPoint ? `${scanStepLabel(selectedPoint)} at ${formatScanCoordinate(selectedPoint)}` : "No scan step selected"}</h3>
        </div>
        <span className={selectedFrame ? "density-badge good" : "density-badge warn"}>
          {selectedFrame ? selectedFrame.reportedFrame !== null ? `frame ${selectedFrame.reportedFrame}` : "step-linked frame" : "no verified frame"}
        </span>
      </div>
      <div className="scan-structure-readout">
        <span>{selectedPoint?.optimizedXyzFile ? `optimized XYZ ${selectedPoint.optimizedXyzFile}` : "optimized XYZ file not listed"}</span>
        <span>{selectedFrame?.energyEh !== null && selectedFrame ? `frame energy ${formatNumber(selectedFrame.energyEh, 8, " Eh")}` : "frame energy unavailable"}</span>
        <span>{selectedFrame ? `${selectedFrame.atomCount} atom(s)` : "sidecar structure unavailable"}</span>
      </div>
      {atoms.length ? (
        renderMoleculeViewer({
          job: null,
          atoms,
          bonds,
          projection,
          showLabels,
          dipole: null,
          onProjectionChange,
          onShowLabelsChange
        })
      ) : (
        <div className="empty-state small">No unique, consistent frame or step identity links a parsed structure to this record.</div>
      )}
    </section>
  );
}

function SurfaceScanSidecarPanel({
  scan,
  sidecars,
  selectedPoint,
  selectedFrame
}: {
  scan: Record<string, unknown>;
  sidecars: Record<string, unknown>;
  selectedPoint: SurfaceScanPoint | null;
  selectedFrame: SurfaceScanStructureFrame | null;
}) {
  const cards = Object.entries(sidecars);
  return (
    <section className="scan-sidecar-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Scan sidecars</p>
          <h3>Surface, optimized XYZ, and trajectory files</h3>
        </div>
        <span className="quiet-text">{shortValue(scan.structure_frame_count ?? sidecars.allxyz_frame_count ?? 0)} structure frame(s) parsed/listed</span>
      </div>
      <div className="scan-sidecar-grid">
        {cards.map(([key, value]) => (
          <article className="scan-sidecar-card" key={key}>
            <strong>{formatPropertyTitle(key)}</strong>
            <code title={shortValue(value)}>{shortValue(value)}</code>
            <small>{scanSidecarRole(key)}</small>
          </article>
        ))}
        <article className="scan-sidecar-card selected">
          <strong>Selected step file</strong>
          <code>{shortValue(selectedPoint?.optimizedXyzFile ?? selectedFrame?.comment ?? "not listed")}</code>
          <small>{selectedFrame ? selectedFrame.reportedFrame !== null ? `linked to frame ${selectedFrame.reportedFrame}` : "linked by printed step identity" : "no parsed frame linked"}</small>
        </article>
      </div>
    </section>
  );
}

function SurfaceScanStepList({
  points,
  selectedStep,
  energyUnit,
  onSelectStep
}: {
  points: SurfaceScanPoint[];
  selectedStep: number | null;
  energyUnit: EnergyUnit;
  onSelectStep: (step: number) => void;
}) {
  const [rowLimit, setRowLimit] = useState(40);
  if (!points.length) {
    return null;
  }
  const firstRows = points.slice(0, rowLimit || undefined);
  const selected = points.find((point) => point.row === selectedStep);
  const visible = selected && !firstRows.includes(selected) ? [selected, ...firstRows] : firstRows;
  return (
    <section className="scan-step-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Ordered scan steps</p>
          <h3>{visible.length} step(s) with coordinate and structure links</h3>
        </div>
        <span className="quiet-text">Rows are ordered by parser scan step.</span>
      </div>
      <div className="scientific-toolbar"><label>Steps shown<select aria-label="Scan rows shown" value={rowLimit} onChange={(event) => setRowLimit(Number(event.target.value))}>
        <option value={40}>40</option><option value={100}>100</option><option value={0}>All {points.length}</option>
      </select></label><span className="quiet-text">Showing {visible.length} of {points.length}; selected step always included.</span></div>
      <div className="scan-step-list">
        {visible.map((point) => (
          <button
            type="button"
            className={`scan-step-row${selectedStep === point.row ? " selected" : ""}`}
            key={point.row}
            onClick={() => onSelectStep(point.row)}
          >
            <strong>{scanStepLabel(point)}</strong>
            <span>{formatScanCoordinate(point)}</span>
            <span>actual {formatScanEnergy(point.actualEnergy, energyUnit)}</span>
            <span>SCF {formatScanEnergy(point.scfEnergy, energyUnit)}</span>
            <em>{point.optimizedXyzFile ?? "XYZ not listed"}</em>
          </button>
        ))}
      </div>
    </section>
  );
}

function buildSurfaceScanInterpretationGate(
  scan: Record<string, unknown>,
  points: SurfaceScanPoint[],
  parameters: Record<string, unknown>[],
  sidecars: Record<string, unknown>,
  frames: SurfaceScanStructureFrame[]
): SurfaceScanInterpretationGate {
  const nParameters = toNumber(scan.n_parameters) ?? parameters.length;
  const nConstrained = toNumber(scan.n_constrained_optimizations) ?? points.length;
  const simultaneous = scan.simultaneous_scan === true;
  const mode = shortValue(scan.mode ?? (nParameters > 1 ? simultaneous ? "simultaneous" : "nested" : "single"));
  const actualCount = points.filter((point) => point.actualEnergy !== null).length;
  const scfCount = points.filter((point) => point.scfEnergy !== null).length;
  const paired = points.filter((point) => point.actualEnergy !== null && point.scfEnergy !== null);
  const maxActualScfDelta = paired.length
    ? Math.max(...paired.map((point) => Math.abs((point.actualEnergy ?? 0) - (point.scfEnergy ?? 0))))
    : null;
  const available = availableScanProfile(points);
  const minimum = available.slice().sort((a, b) => a.energy - b.energy)[0] ?? null;
  const maximum = available.slice().sort((a, b) => b.energy - a.energy)[0] ?? null;
  const extrema = findSurfaceScanLocalExtrema(points);
  const span = minimum && maximum ? maximum.energy - minimum.energy : null;
  const firstPoint = points[0] ?? null;
  const lastPoint = points[points.length - 1] ?? null;
  const hasInteriorMaximum = Boolean(maximum && extrema.maxima.some(point => point.row === maximum.row));
  const endpointMaximum = Boolean(maximum && firstPoint && lastPoint && (maximum.row === firstPoint.row || maximum.row === lastPoint.row));
  const frameCoverage = points.filter((point) => findSurfaceScanFrame(frames, point)).length;
  const hasFullFrameCoverage = points.length > 0 && frameCoverage >= points.length;
  const sidecarKeys = Object.entries(sidecars)
    .filter(([, value]) => value !== null && value !== undefined && shortValue(value) !== "N/A")
    .map(([key]) => key);
  const hasActualSidecar = sidecarKeys.some((key) => key.includes("actual"));
  const hasScfSidecar = sidecarKeys.some((key) => key.includes("scf"));
  const hasStructureSidecar = sidecarKeys.some((key) => key.includes("allxyz") || key.includes("trajectory"));
  const hasPeriodicTorsion = surfaceScanHasPeriodicTorsion(parameters);
  const direction = firstPoint?.coord != null && lastPoint?.coord != null
    ? lastPoint.coord > firstPoint.coord ? "increasing" : lastPoint.coord < firstPoint.coord ? "decreasing" : "flat"
    : "unavailable";
  const directionRisk = nParameters > 1 && !simultaneous
    ? "nested scan order can affect the profile"
    : hasPeriodicTorsion
      ? "periodic torsion endpoints may duplicate a geometry"
      : `${direction} coordinate order`;
  const coordinateSummary = parameters.length
    ? parameters.map(formatSurfaceScanParameter).join("; ")
    : "scan coordinate definition not parsed";
  const maxNeighbors = maximum && hasInteriorMaximum
    ? [`step ${maximum.step - 1}`, `step ${maximum.step + 1}`].join(" and ")
    : "not bracketed by two scan neighbors";
  const pointTone: SurfaceScanGateTone = points.length >= 2 ? "good" : "muted";
  const energyTone: SurfaceScanGateTone = actualCount === points.length && actualCount > 0 ? "good" : actualCount || scfCount ? "warn" : "muted";
  const extremaTone: SurfaceScanGateTone = hasInteriorMaximum ? "good" : endpointMaximum ? "warn" : "muted";
  const directionTone: SurfaceScanGateTone = nParameters > 1 && !simultaneous || hasPeriodicTorsion ? "warn" : "good";
  const sidecarTone: SurfaceScanGateTone = hasActualSidecar && hasStructureSidecar ? "good" : sidecarKeys.length ? "warn" : "muted";
  const structureTone: SurfaceScanGateTone = hasFullFrameCoverage ? "good" : frameCoverage ? "warn" : "muted";
  const tone: SurfaceScanGateTone = !points.length
    ? "muted"
    : actualCount < points.length || !hasFullFrameCoverage || endpointMaximum || directionTone === "warn"
      ? "warn"
      : "good";
  const verdict = !points.length
    ? "Surface scan payload lacks ordered profile points"
    : endpointMaximum
      ? "Relaxed-scan profile parsed; barrier/TS claim is endpoint-limited"
      : hasInteriorMaximum
        ? "Interior high-energy structure can seed a transition-state search"
        : "Relaxed-scan profile parsed with no clear barrier maximum";
  const claim = !points.length
    ? "Use the raw parser payload only; no scan profile claim is supported yet."
    : endpointMaximum
      ? "Use this as a relaxed coordinate profile and energy span, not as a transition-state or barrier maximum."
      : hasInteriorMaximum ? "The bracketed sampled maximum can supply a search candidate; it is not a verified transition state."
      : "Inspect the available sampled energies and missing records; no bracketed barrier candidate is established.";
  const recommendation = hasInteriorMaximum
    ? `Use step ${maximum?.step ?? "N/A"} plus ${maxNeighbors} as TS-search inputs, then verify with OptTS and a frequency/Hessian calculation.`
    : "Extend or reverse the scan, inspect endpoint structures, and run TS/frequency validation before claiming a barrier.";
  const caveat = "A relaxed scan constrains selected coordinates while relaxing the rest; scan maxima are guesses, and direction, ordering, periodicity, and missing sidecars can change the interpretation.";
  const evidence: SurfaceScanGateRow[] = [
    {
      key: "contract",
      label: "Relaxed-scan contract",
      value: `${points.length}/${nConstrained} point(s)`,
      detail: `${nParameters} coordinate(s); ${mode}; constrained optimizations along the scan coordinate.`,
      tone: pointTone
    },
    {
      key: "coordinate",
      label: "Coordinate definition",
      value: coordinateSummary,
      detail: hasPeriodicTorsion ? "Dihedral range is periodic; inspect duplicate endpoint chemistry before ranking extrema." : "Report atom indices, coordinate type, unit, start/end, and step count.",
      tone: parameters.length ? directionTone : "warn"
    },
    {
      key: "energy_surface",
      label: "Energy surface",
      value: actualCount ? "actual energy primary" : scfCount ? "SCF-only profile" : "energy missing",
      detail: `${actualCount} actual value(s), ${scfCount} SCF value(s); span ${formatScanEnergy(span, "kcal/mol")}.`,
      tone: energyTone
    },
    {
      key: "actual_scf",
      label: "Actual vs SCF",
      value: maxActualScfDelta !== null ? `max delta ${formatScanEnergy(maxActualScfDelta, "kcal/mol")}` : "not paired",
      detail: "Use actual energy for final scan energetics when parsed; SCF is a diagnostic surface.",
      tone: maxActualScfDelta !== null ? "good" : "warn"
    },
    {
      key: "extrema",
      label: "Extrema / TS seed",
      value: maximum ? `max step ${maximum.step}, min step ${minimum?.step ?? "N/A"}` : "unavailable",
      detail: hasInteriorMaximum ? `Interior maximum at ${formatScanCoordinate(maximum!)}; neighbors ${maxNeighbors}.` : "The maximum is not bracketed by complete neighboring coordinate/energy records.",
      tone: extremaTone
    },
    {
      key: "direction",
      label: "Direction/order risk",
      value: directionRisk,
      detail: `${firstPoint ? formatScanCoordinate(firstPoint) : "start N/A"} -> ${lastPoint ? formatScanCoordinate(lastPoint) : "end N/A"}.`,
      tone: directionTone
    },
    {
      key: "structures",
      label: "Structure handoff",
      value: `${frameCoverage}/${points.length} frame(s)`,
      detail: hasFullFrameCoverage ? "Every plotted step can synchronize to a parsed optimized structure." : "Missing structure frames weaken geometry-level interpretation.",
      tone: structureTone
    },
    {
      key: "sidecars",
      label: "Sidecar provenance",
      value: `${sidecarKeys.length} file cue(s)`,
      detail: `${hasActualSidecar ? "actual dat" : "actual dat missing"}; ${hasScfSidecar ? "SCF dat" : "SCF dat missing"}; ${hasStructureSidecar ? "XYZ trajectory/allxyz" : "structure sidecar missing"}.`,
      tone: sidecarTone
    }
  ];
  const reportRows: SurfaceScanGateRow[] = [
    {
      key: "coordinate_report",
      label: "Coordinate report",
      value: coordinateSummary,
      detail: "Quote coordinate type, atom indices, unit, step range, scan direction, and Simul_Scan/nested mode.",
      tone: parameters.length ? directionTone : "warn"
    },
    {
      key: "energy_report",
      label: "Energy report",
      value: span !== null ? `span ${formatScanEnergy(span, "kcal/mol")}` : "span unavailable",
      detail: `Report actual relative energies, min step ${minimum?.step ?? "N/A"}, max step ${maximum?.step ?? "N/A"}, and SCF/actual differences when present.`,
      tone: energyTone
    },
    {
      key: "structure_report",
      label: "Structure report",
      value: `${frameCoverage} parsed frame(s)`,
      detail: `Name the optimized XYZ/allxyz files and link min/max/selected steps to concrete structures, especially ${maximum?.optimizedXyzFile ?? "the high-energy step"}.`,
      tone: structureTone
    },
    {
      key: "ts_report",
      label: "Transition-state handoff",
      value: hasInteriorMaximum ? `step ${maximum?.step ?? "N/A"} candidate` : "not bracketed",
      detail: hasInteriorMaximum ? `Use the high-energy structure and neighboring structures (${maxNeighbors}) only as an OptTS/Hessian starting point.` : "Endpoint maxima need a wider/reversed scan, NEB/IRC context, or separate constrained optimization before TS language.",
      tone: extremaTone
    },
    {
      key: "reuse_report",
      label: "Reuse scope",
      value: "profile, not proof",
      detail: "Downstream mechanistic claims must carry method/basis, constrained coordinate, profile direction, sidecar provenance, and frequency/Hessian validation status.",
      tone: "warn"
    }
  ];
  return { tone, verdict, claim, recommendation, caveat, evidence, reportRows };
}

function buildSurfaceScanProtocolManifest(
  scan: Record<string, unknown>,
  points: SurfaceScanPoint[],
  parameters: Record<string, unknown>[],
  sidecars: Record<string, unknown>,
  frames: SurfaceScanStructureFrame[],
  selectedPoint: SurfaceScanPoint | null,
  selectedFrame: SurfaceScanStructureFrame | null,
  surfaceMode: "actual" | "scf" | "both",
  gate: SurfaceScanInterpretationGate
) {
  const nParameters = toNumber(scan.n_parameters) ?? parameters.length;
  const nConstrained = toNumber(scan.n_constrained_optimizations) ?? points.length;
  const simultaneous = scan.simultaneous_scan === true;
  const mode = shortValue(scan.mode ?? (nParameters > 1 ? simultaneous ? "simultaneous" : "nested" : "single"));
  const actualValues = points.map((point) => point.actualEnergy).filter((value): value is number => value !== null);
  const scfValues = points.map((point) => point.scfEnergy).filter((value): value is number => value !== null);
  const paired = points.filter((point) => point.actualEnergy !== null && point.scfEnergy !== null);
  const maxActualScfDeltaKcalMol = paired.length
    ? Math.max(...paired.map((point) => Math.abs((point.actualEnergy ?? 0) - (point.scfEnergy ?? 0))))
    : null;
  const available = availableScanProfile(points);
  const minimum = available.slice().sort((a, b) => a.energy - b.energy)[0] ?? null;
  const maximum = available.slice().sort((a, b) => b.energy - a.energy)[0] ?? null;
  const firstPoint = points[0] ?? null;
  const lastPoint = points[points.length - 1] ?? null;
  const extrema = findSurfaceScanLocalExtrema(points);
  const interiorMaximum = Boolean(maximum && extrema.maxima.some(point => point.row === maximum.row));
  const endpointMaximum = Boolean(maximum && firstPoint && lastPoint && (maximum.row === firstPoint.row || maximum.row === lastPoint.row));
  const frameCoverage = points.filter((point) => findSurfaceScanFrame(frames, point)).length;
  const normalizedSidecars = Object.fromEntries(
    Object.entries(sidecars).map(([key, value]) => [key, shortValue(value)])
  );

  return {
    schema: "orca-workbench/surface-scan-protocol.v1",
    interpretationGate: {
      verdict: gate.verdict,
      claim: gate.claim,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      reportRows: gate.reportRows
    },
    coordinateContract: {
      mode,
      selectedCoordinateIndex: points[0]?.coordinateIndex ?? null,
      selectedCoordinateLabel: points[0]?.coordinateLabel ?? "not reported",
      parameterCount: nParameters,
      constrainedOptimizationCount: nConstrained,
      simultaneousScan: simultaneous,
      hasPeriodicTorsion: surfaceScanHasPeriodicTorsion(parameters),
      summaries: parameters.map(formatSurfaceScanParameter),
      parameters: parameters.map((parameter) => ({
        label: shortValue(parameter.label ?? parameter.coordinate_type ?? parameter.kind),
        kind: shortValue(parameter.kind ?? parameter.coordinate_type),
        atoms: formatScanAtomList(getArray(parameter.atoms)),
        unit: shortValue(parameter.unit),
        start: toNumber(parameter.start),
        end: toNumber(parameter.end),
        steps: toNumber(parameter.steps),
        values: getArray(parameter.values).map(toNumber).filter((value): value is number => value !== null)
      }))
    },
    energyProfile: {
      pointCount: points.length,
      actualEnergyCount: actualValues.length,
      scfEnergyCount: scfValues.length,
      actualEnergySpanKcalMol: actualValues.length ? Math.max(...actualValues) - Math.min(...actualValues) : null,
      scfEnergySpanKcalMol: scfValues.length ? Math.max(...scfValues) - Math.min(...scfValues) : null,
      maxActualScfDeltaKcalMol,
      viewMode: surfaceMode,
      points: points.map((point) => ({
        step: point.reportedStep,
        sourceRow: point.row,
        coordinate: point.coord,
        coordinateValues: point.coordinateValues,
        coordinateLabels: point.coordinateLabels,
        actualEnergyKcalMol: point.actualEnergy,
        scfEnergyKcalMol: point.scfEnergy,
        actualEnergyEh: point.actualEnergyEh,
        scfEnergyEh: point.scfEnergyEh,
        optimizedXyzFile: point.optimizedXyzFile,
        structureFrame: point.structureFrame,
        sourceRecord: point.sourceRecord
      }))
    },
    extrema: {
      minimumStep: minimum?.reportedStep ?? null,
      maximumStep: maximum?.reportedStep ?? null,
      interiorMaximum,
      endpointMaximum,
      localMaxima: extrema.maxima.map((point) => ({ step: point.reportedStep, coordinate: point.coord, energyKcalMol: point.energy })),
      localMinima: extrema.minima.map((point) => ({ step: point.reportedStep, coordinate: point.coord, energyKcalMol: point.energy })),
      transitionStateSeed: interiorMaximum
        ? `Use scan step ${maximum?.step ?? "N/A"} and its neighboring structures only as OptTS/Hessian starting evidence.`
        : "No bracketed interior maximum; do not claim a transition state from this scan alone."
    },
    structures: {
      frameCount: frames.length,
      frameCoverage,
      selectedStep: selectedPoint?.reportedStep ?? null,
      selectedFrame: selectedFrame?.reportedFrame ?? null,
      selectedAtomCount: selectedFrame?.atomCount ?? 0,
      sidecars: normalizedSidecars
    },
    selectedStep: {
      step: selectedPoint?.reportedStep ?? null,
      coordinate: selectedPoint?.coord ?? null,
      actualEnergyKcalMol: selectedPoint?.actualEnergy ?? null,
      scfEnergyKcalMol: selectedPoint?.scfEnergy ?? null,
      optimizedXyzFile: selectedPoint?.optimizedXyzFile ?? null,
      atoms: (selectedFrame?.atoms ?? []).map((atom) => ({
        index: atom.row,
        element: atom.symbol,
        label: atom.label,
        xAng: atom.xAng,
        yAng: atom.yAng,
        zAng: atom.zAng
      }))
    },
    reproducibility: {
      caveats: [
        gate.caveat,
        "Relaxed scans provide constrained-coordinate profiles, not verified transition states or intrinsic reaction coordinates.",
        "Carry coordinate direction/order, actual-vs-SCF energy choice, sidecar files, selected structures, and frequency/Hessian follow-up with any barrier language."
      ],
      exports: [
        "orca-surface-scan-protocol.json",
        "orca-surface-scan-selected-profile.csv",
        "ORCA .allxyz or trajectory sidecar when available"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_scans.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_TS.html"
      ]
    }
  };
}

function formatSurfaceScanParameter(parameter: Record<string, unknown>) {
  const label = shortValue(parameter.label ?? parameter.coordinate_type ?? parameter.kind);
  const atoms = formatScanAtomList(getArray(parameter.atoms));
  const unit = shortValue(parameter.unit);
  if (parameter.mode === "values") {
    return `${label} ${atoms}; ${getArray(parameter.values).length} value(s) ${unit}`;
  }
  return `${label} ${atoms}; ${formatNullableNumber(parameter.start, 4)} -> ${formatNullableNumber(parameter.end, 4)} ${unit}, ${shortValue(parameter.steps)} step(s)`;
}

function surfaceScanHasPeriodicTorsion(parameters: Record<string, unknown>[]) {
  return parameters.some((parameter) => {
    const kind = String(parameter.kind ?? "").toUpperCase();
    const start = toNumber(parameter.start);
    const end = toNumber(parameter.end);
    return kind === "D" && start !== null && end !== null && Math.abs(end - start) >= 360;
  });
}

function buildSurfaceScanFrames(scan: Record<string, unknown>): SurfaceScanStructureFrame[] {
  return getArray(scan.structure_frames)
    .filter(isPlainObject)
    .map((frame, frameIndex) => {
      const atoms = getArray(frame.atoms)
        .filter(isPlainObject)
        .map((atom, atomIndex) => {
          const x = toNumber(atom.x_ang);
          const y = toNumber(atom.y_ang);
          const z = toNumber(atom.z_ang);
          const symbol = normalizeElementSymbol(String(atom.element ?? atom.symbol ?? ""));
          if (x === null || y === null || z === null || !symbol) {
            return null;
          }
          return {
            row: atomIndex + 1,
            label: `${atomIndex + 1} ${symbol}`,
            symbol,
            x,
            y,
            z,
            xAng: x,
            yAng: y,
            zAng: z
          };
        })
        .filter((atom): atom is GeometryAtom => atom !== null);
      return {
        frame: toNumber(frame.frame) ?? frameIndex + 1,
        reportedFrame: toNumber(frame.frame),
        step: toNumber(frame.step),
        comment: shortValue(frame.comment),
        atomCount: toNumber(frame.atom_count) ?? atoms.length,
        energyEh: toNumber(frame.energy_Eh),
        atoms
      };
    });
}

function scanPointEnergyKcal(point: SurfaceScanPoint, mode: "actual" | "scf" | "both") {
  if (mode === "scf") {
    return point.scfEnergy;
  }
  return mode === "actual" ? point.actualEnergy : point.actualEnergy ?? point.scfEnergy;
}

function scanEnergyDisplayValue(valueKcal: number, unit: EnergyUnit) {
  return toDisplayEnergy(valueKcal / ENERGY_UNITS["kcal/mol"].factor, unit);
}

function formatScanEnergy(valueKcal: number | null | undefined, unit: EnergyUnit) {
  if (valueKcal === null || valueKcal === undefined || !Number.isFinite(valueKcal)) {
    return "N/A";
  }
  return formatEnergyValue(valueKcal / ENERGY_UNITS["kcal/mol"].factor, unit);
}

function formatScanCoordinate(point: SurfaceScanPoint) {
  if (point.coordinateValues.length) {
    return point.coordinateValues.map((value, index) => `${point.coordinateLabels[index] ?? `q${index + 1}`}=${formatNumber(value, 4, "")}`).join(", ");
  }
  return "coordinate not reported";
}

function scanStepLabel(point: SurfaceScanPoint) {
  return point.reportedStep === null ? `Source row ${point.row} (step not reported)` : `Step ${point.reportedStep}`;
}

function formatScanAtomList(values: unknown[]) {
  const atoms = values.map(shortValue).filter(Boolean);
  return atoms.length ? `atoms ${atoms.join("-")}` : "";
}

function findSurfaceScanLocalExtrema(points: SurfaceScanPoint[], mode: "actual" | "scf" | "both" = "both") {
  const profile = scanProfilePoints(points, mode);
  const maxima: SurfaceScanPoint[] = [];
  const minima: SurfaceScanPoint[] = [];
  for (let index = 1; index < points.length - 1; index += 1) {
    const previous = profile[index - 1].energy;
    const current = profile[index].energy;
    const next = profile[index + 1].energy;
    if (previous === null || current === null || next === null) continue;
    const reportedStep = points[index].reportedStep;
    if (reportedStep === null || points[index - 1].reportedStep !== reportedStep - 1 || points[index + 1].reportedStep !== reportedStep + 1) continue;
    if ([points[index - 1].coord, points[index].coord, points[index + 1].coord].some(coordinate => coordinate === null)) continue;
    if (current > previous && current > next) {
      maxima.push(profile[index]);
    }
    if (current < previous && current < next) {
      minima.push(profile[index]);
    }
  }
  return { maxima, minima };
}

function scanSidecarRole(key: string) {
  if (key.includes("actual")) {
    return "relative actual-energy surface";
  }
  if (key.includes("scf")) {
    return "relative SCF-energy surface";
  }
  if (key.includes("allxyz") || key.includes("xyzall")) {
    return "optimized scan structures";
  }
  if (key.includes("trajectory")) {
    return "optimization trajectory";
  }
  if (key.includes("frame")) {
    return "structure frame count";
  }
  return "scan sidecar";
}

