import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse, WorkbenchJob } from "../api";
import type { TableDataset } from "../workbenchModules/types";
import { DomainWorkspace } from "./DataWorkspaces";
import { PlotExportMenu } from "./PlotExportMenu";
import { DomainEmpty, ModuleAuditDrawer, TablePreview } from "./ModulePanels";
import { getGoatObject, keyMatchesView } from "../workbenchModules/moduleSelectors";
import {
  clamp,
  collectColumns,
  downloadCsv,
  downloadFile,
  finiteOr,
  firstNumber,
  formatNumber,
  getArray,
  isPlainObject,
  parseFiniteNumberInput,
  shortValue,
  stringOrNull,
  toNumber
} from "./workbenchShared";
import { buildConformerPoints, filterConformerPoints, conformerPopulationSum, conformerRetainedCoverage, buildConformerExportRows, conformerCoverageCount, conformerParticipationRatio, conformerRetentionStatus } from "./conformerPopulationModel";
import type { ConformerPoint, ConformerPopulationBasis, ConformerDegeneracyBasis } from "./conformerPopulationModel";
import type {
  ConformerGateRow,
  ConformerGateTone,
  ConformerInterpretationGate,
  ConformerProtocolManifest as BaseConformerProtocolManifest
} from "../workbenchDomain";

type ConformerProtocolManifest = Omit<BaseConformerProtocolManifest, "curation" | "weighting" | "selectedConformer"> & {
  curation: Omit<BaseConformerProtocolManifest["curation"], "retainedPopulationPercent"> & { retainedPopulationPercent: number | null; unknownCount: number; populationBasis: ConformerPopulationBasis };
  weighting: BaseConformerProtocolManifest["weighting"] & { populationBasis: ConformerPopulationBasis; degeneracyBasis: ConformerDegeneracyBasis };
  selectedConformer: Omit<BaseConformerProtocolManifest["selectedConformer"], "retained"> & { retained: boolean | null; retentionStatus: string };
};

export function ConformerWorkspace({
  properties,
  visibleKeys,
  tables,
  job
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  job: WorkbenchJob | null;
}) {
  const goat = getGoatObject(properties);
  const defaultEnergyCutoff = finiteOr(firstNumber(goat?.conformer_energy_window_kcal_mol, goat?.max_relative_energy_kcal_mol), 3);
  const defaultTemperature = finiteOr(firstNumber(goat?.temperature_K), 298.15);
  const [energyCutoff, setEnergyCutoff] = useState(defaultEnergyCutoff);
  const [populationCutoff, setPopulationCutoff] = useState(1);
  const [temperature, setTemperature] = useState(defaultTemperature);
  const [populationBasis, setPopulationBasis] = useState<ConformerPopulationBasis>("reported");
  const [degeneracyBasis, setDegeneracyBasis] = useState<ConformerDegeneracyBasis>("reported");
  const [selectedConformer, setSelectedConformer] = useState<number | null>(null);
  const ensemble = useMemo(() => goat ? getArray(goat.ensemble).filter(isPlainObject) : [], [goat]);
  const conformerPoints = useMemo(() => buildConformerPoints(ensemble, temperature, populationBasis, degeneracyBasis, toNumber(goat?.temperature_K)), [ensemble, temperature, populationBasis, degeneracyBasis, goat?.temperature_K]);
  const retainedPoints = filterConformerPoints(conformerPoints, energyCutoff, populationCutoff);
  const maxParsedEnergy = Math.max(...conformerPoints.flatMap(point => point.energy === null ? [] : [point.energy]), defaultEnergyCutoff, 0.1);
  const selectedPoint = conformerPoints.find((point) => point.conformer === selectedConformer) ?? conformerPoints[0] ?? null;
  const conformerGate = useMemo(
    () => goat ? buildConformerInterpretationGate(goat, conformerPoints, retainedPoints, selectedPoint, energyCutoff, populationCutoff, temperature, job) : null,
    [goat, conformerPoints, retainedPoints, selectedPoint, energyCutoff, populationCutoff, temperature, job]
  );
  const conformerProtocolManifest = useMemo(
    () => goat && conformerGate
      ? buildConformerProtocolManifest(goat, conformerPoints, retainedPoints, selectedPoint, conformerGate, energyCutoff, populationCutoff, temperature, job)
      : null,
    [goat, conformerPoints, retainedPoints, selectedPoint, conformerGate, energyCutoff, populationCutoff, temperature, job]
  );

  useEffect(() => {
    setEnergyCutoff(defaultEnergyCutoff);
    setPopulationCutoff(1);
    setTemperature(defaultTemperature);
    setPopulationBasis("reported");
    setDegeneracyBasis("reported");
    setSelectedConformer(null);
  }, [job?.id, defaultEnergyCutoff, defaultTemperature]);

  useEffect(() => {
    if (!conformerPoints.length) {
      setSelectedConformer(null);
      return;
    }
    if (selectedConformer === null || !conformerPoints.some((point) => point.conformer === selectedConformer)) {
      setSelectedConformer(conformerPoints[0].conformer);
    }
  }, [conformerPoints, selectedConformer]);

  const conformerTables = tables.filter((table) => keyMatchesView(table.propertyKey, "conformers"));
  if (!goat) {
    return (
      <DomainEmpty
        title="No GOAT conformer payload was detected"
        body="The Workbench could not find a GOAT ensemble, conformer energies, populations, or thermochemistry summary."
        fallback={properties ? <DomainWorkspace view="conformers" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }
  return (
    <div className="domain-visual-workspace conformer-workspace">
      <section className="goat-hero-panel wb-panel">
        <div className="panel-headline">
          <div>
            <p className="eyebrow">GOAT conformer ensemble</p>
            <h3>Energy window, populations, and conformational thermochemistry</h3>
          </div>
          <span className={goat.global_minimum_found === true ? "density-badge good" : "density-badge"}>
            {goat.global_minimum_found === true ? "global minimum found" : "ensemble parsed"}
          </span>
        </div>
        <div className="density-metric-grid">
          <article className="metric-card">
            <span>Conformers</span>
            <strong>{shortValue(goat.n_conformers ?? ensemble.length)}</strong>
            <small>{shortValue(goat.conformers_below_energy_window)} below window</small>
          </article>
          <article className="metric-card">
            <span>Energy window</span>
            <strong>{formatNumber(goat.conformer_energy_window_kcal_mol, 2, " kcal/mol")}</strong>
            <small>max parsed {formatNumber(goat.max_relative_energy_kcal_mol, 3, " kcal/mol")}</small>
          </article>
          <article className="metric-card">
            <span>Reported top population</span>
            <strong>{formatNumber(goat.top_population_percent, 2, "%")}</strong>
            <small>conformer {shortValue(goat.global_minimum_conformer)}</small>
          </article>
          <article className="metric-card">
            <span>Sconf</span>
            <strong>{formatNumber(goat.sconf_cal_molK, 2, " cal/mol K")}</strong>
            <small>Gconf {formatNumber(goat.gconf_kcal_mol, 2, " kcal/mol")}</small>
          </article>
          <article className="metric-card">
            <span>Sidecar XYZ</span>
            <strong>{shortValue(goat.final_ensemble_xyz_file)}</strong>
            <small>minimum {shortValue(goat.global_minimum_xyz_file)}</small>
          </article>
        </div>
      </section>
      <ConformerControlsPanel
        energyCutoff={energyCutoff}
        maxEnergy={maxParsedEnergy}
        populationCutoff={populationCutoff}
        temperature={temperature}
        populationBasis={populationBasis}
        degeneracyBasis={degeneracyBasis}
        onPopulationBasisChange={setPopulationBasis}
        onDegeneracyBasisChange={setDegeneracyBasis}
        points={conformerPoints}
        retainedPoints={retainedPoints}
        totalPoints={conformerPoints.length}
        onEnergyCutoffChange={setEnergyCutoff}
        onPopulationCutoffChange={setPopulationCutoff}
        onTemperatureChange={setTemperature}
        onReset={() => {
          setEnergyCutoff(defaultEnergyCutoff);
          setPopulationCutoff(1);
          setTemperature(defaultTemperature);
          setPopulationBasis("reported");
          setDegeneracyBasis("reported");
        }}
      />
      <ConformerDiagnosticsPanel points={conformerPoints} retainedPoints={retainedPoints} />
      <ConformerDecisionPanel
        goat={goat}
        points={conformerPoints}
        retainedPoints={retainedPoints}
        selectedPoint={selectedPoint}
        energyCutoff={energyCutoff}
        populationCutoff={populationCutoff}
        temperature={temperature}
      />
      <ConformerDistributionChart
        temperature={temperature}
        populationCutoff={populationCutoff}
        points={conformerPoints}
        retainedPoints={retainedPoints}
        energyCutoff={energyCutoff}
        selectedConformer={selectedConformer}
        onSelectConformer={setSelectedConformer}
      />
      <ConformerStructureLinkPanel goat={goat} job={job} />
      <ConformerRankedList
        points={conformerPoints}
        energyCutoff={energyCutoff}
        populationCutoff={populationCutoff}
        selectedConformer={selectedConformer}
        onSelectConformer={setSelectedConformer}
      />
      {conformerTables[0] && <TablePreview table={conformerTables[0]} maxRows={12} />}
      <ModuleAuditDrawer
        title="Conformer method notes and exports"
        summary="GOAT ensemble interpretation gate, protocol export, and caveats."
      >
        {conformerGate && <ConformerInterpretationGatePanel gate={conformerGate} />}
        {conformerGate && conformerProtocolManifest && (
          <ConformerProtocolPanel gate={conformerGate} manifest={conformerProtocolManifest} />
        )}
      </ModuleAuditDrawer>
    </div>
  );
}

function ConformerInterpretationGatePanel({ gate }: { gate: ConformerInterpretationGate }) {
  return (
    <section className="conformer-gate-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Conformer interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Energy window, Boltzmann coverage, thermochemistry, and sidecar structures stay together.</span>
      </div>
      <div className="conformer-gate-summary-grid">
        <article className={`conformer-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="conformer-gate-card warn">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="conformer-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="conformer-gate-evidence-grid">
        {gate.evidence.map((row) => (
          <article className={`conformer-gate-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
      <div className="conformer-gate-report-grid">
        {gate.reportRows.map((row) => (
          <article className={`conformer-gate-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ConformerProtocolPanel({
  gate,
  manifest
}: {
  gate: ConformerInterpretationGate;
  manifest: ConformerProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  const rows = [...gate.evidence, ...gate.reportRows];
  return (
    <section className={`conformer-protocol-panel ${gate.tone}`} aria-label="GOAT ensemble protocol">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">GOAT ensemble protocol</p>
          <h3>Global minimum, Boltzmann coverage, and retained conformer handoff</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-goat-ensemble-protocol.json", "application/json", manifestText)}>
          Export conformer protocol
        </button>
      </div>
      <span className="quiet-text">
        This records the GOAT ensemble contract, global-minimum signal, energy window, degeneracy, Boltzmann weighting, cumulative coverage, retained/excluded subset, Sconf/Gconf, sidecar structures, and target-level refinement.
      </span>
      <div className="conformer-protocol-grid" aria-label="GOAT ensemble protocol evidence">
        {rows.map((row) => (
          <article className={`conformer-protocol-card ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function ConformerControlsPanel({
  energyCutoff,
  maxEnergy,
  populationCutoff,
  temperature,
  populationBasis,
  degeneracyBasis,
  onPopulationBasisChange,
  onDegeneracyBasisChange,
  points,
  retainedPoints,
  totalPoints,
  onEnergyCutoffChange,
  onPopulationCutoffChange,
  onTemperatureChange,
  onReset
}: {
  energyCutoff: number;
  maxEnergy: number;
  populationCutoff: number;
  temperature: number;
  populationBasis: ConformerPopulationBasis;
  degeneracyBasis: ConformerDegeneracyBasis;
  onPopulationBasisChange: (value: ConformerPopulationBasis) => void;
  onDegeneracyBasisChange: (value: ConformerDegeneracyBasis) => void;
  points: ConformerPoint[];
  retainedPoints: ConformerPoint[];
  totalPoints: number;
  onEnergyCutoffChange: (value: number) => void;
  onPopulationCutoffChange: (value: number) => void;
  onTemperatureChange: (value: number) => void;
  onReset: () => void;
}) {
  const rangeMax = Math.max(maxEnergy, energyCutoff, 0.1);
  const exportRows = buildConformerExportRows(retainedPoints, energyCutoff, populationCutoff);
  const exportColumns = collectColumns(exportRows);
  const unknownCount = points.filter(point => conformerRetentionStatus(point, energyCutoff, populationCutoff) === "unknown").length;
  return (
    <section className="conformer-control-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Ensemble curation</p>
          <h3>Energy, population, and thermal weighting controls</h3>
        </div>
        <button type="button" onClick={onReset}>Reset GOAT defaults</button>
      </div>
      <div className="conformer-control-grid">
        <label>
          <span>Population basis</span>
          <select aria-label="Conformer population basis" value={populationBasis} onChange={event => onPopulationBasisChange(event.target.value as ConformerPopulationBasis)}>
            <option value="reported">Reported GOAT populations</option>
            <option value="recomputed">Recomputed at selected temperature</option>
          </select>
          <small>Controls retention, coverage, plots and exported working populations.</small>
        </label>
        <label>
          <span>Recomputation degeneracy</span>
          <select aria-label="Conformer degeneracy basis" value={degeneracyBasis} onChange={event => onDegeneracyBasisChange(event.target.value as ConformerDegeneracyBasis)}>
            <option value="reported">Reported degeneracies</option>
            <option value="equal">Assume equal degeneracy (g = 1)</option>
          </select>
          <small>{degeneracyBasis === "equal" ? "Assumed g = 1 for every conformer; reported values remain in exports." : "Missing degeneracy remains unknown until an assumption is selected."}</small>
        </label>
        <label>
          <span>Energy cutoff</span>
          <input
            aria-label="Conformer energy cutoff"
            type="range"
            min="0"
            max={rangeMax}
            step="0.05"
            value={clamp(energyCutoff, 0, rangeMax)}
            onChange={(event) => onEnergyCutoffChange(clamp(parseFiniteNumberInput(event.target.value, energyCutoff), 0, rangeMax))}
          />
          <input
            aria-label="Conformer energy cutoff value"
            type="number"
            min="0"
            step="0.05"
            value={Number.isFinite(energyCutoff) ? energyCutoff : 0}
            onChange={(event) => onEnergyCutoffChange(Math.max(0, parseFiniteNumberInput(event.target.value, energyCutoff)))}
          />
          <small>kcal/mol above the current minimum</small>
        </label>
        <label>
          <span>Population cutoff</span>
          <input
            aria-label="Conformer population cutoff"
            type="range"
            min="0"
            max="20"
            step="0.1"
            value={clamp(populationCutoff, 0, 20)}
            onChange={(event) => onPopulationCutoffChange(clamp(parseFiniteNumberInput(event.target.value, populationCutoff), 0, 100))}
          />
          <input
            aria-label="Conformer population cutoff value"
            type="number"
            min="0"
            max="100"
            step="0.1"
            value={Number.isFinite(populationCutoff) ? populationCutoff : 0}
            onChange={(event) => onPopulationCutoffChange(clamp(parseFiniteNumberInput(event.target.value, populationCutoff), 0, 100))}
          />
          <small>minimum percent population to keep in the working subset</small>
        </label>
        <label>
          <span>Temperature</span>
          <input
            aria-label="Conformer temperature"
            type="number"
            min="1"
            step="0.5"
            value={Number.isFinite(temperature) ? temperature : 298.15}
            onChange={(event) => onTemperatureChange(Math.max(1, parseFiniteNumberInput(event.target.value, temperature)))}
          />
          <small>{populationBasis === "recomputed" ? "K, controls the working populations and retention." : "K, used for comparison only; reported populations remain unchanged."}</small>
        </label>
        <div className="conformer-export-box">
          <strong>{retainedPoints.length}/{totalPoints}</strong>
          <span>{unknownCount} retention decision(s) unknown</span>
          <span>{formatNumber(conformerRetainedCoverage(points, retainedPoints), 2, "%")} retained population</span>
          <button type="button" disabled={!retainedPoints.length} onClick={() => downloadCsv("orca-goat-retained-ensemble.csv", exportRows, exportColumns)}>
            Export retained CSV
          </button>
        </div>
      </div>
      {points[0]?.recomputationStatus !== "available" && <div className="plot-readout">Boltzmann recomputation unavailable: {points[0]?.recomputationStatus ?? "ensemble not reported"}. The complete ensemble remains in the ranked rows and export.</div>}
    </section>
  );
}

function ConformerDiagnosticsPanel({ points, retainedPoints }: { points: ConformerPoint[]; retainedPoints: ConformerPoint[] }) {
  if (!points.length) {
    return null;
  }
  const energies = points.flatMap(point => point.energy === null ? [] : [point.energy]);
  const energyMin = energies.length ? Math.min(...energies) : null;
  const energyMax = energies.length ? Math.max(...energies) : null;
  const dominant = points.every(point => point.percent !== null) ? points.slice().sort((a, b) => (b.percent as number) - (a.percent as number))[0] : null;
  const participation = conformerParticipationRatio(points);
  const coverage90 = conformerCoverageCount(points, 90);
  const retainedCoverage = conformerRetainedCoverage(points, retainedPoints);
  return (
    <section className="conformer-diagnostics-panel">
      <article className="metric-card">
        <span>Ensemble rows</span>
        <strong>{points.length}</strong>
        <small>parser population table</small>
      </article>
      <article className="metric-card">
        <span>Energy span</span>
        <strong>{formatNumber(energyMax !== null && energyMin !== null ? energyMax - energyMin : null, 3, " kcal/mol")}</strong>
        <small>{formatNumber(energyMin, 3, "")} to {formatNumber(energyMax, 3, "")}; {energies.length}/{points.length} energies reported</small>
      </article>
      <article className="metric-card">
        <span>Dominant conformer</span>
        <strong>{dominant ? `#${dominant.conformer}` : "N/A"}</strong>
        <small>{dominant ? formatNumber(dominant.percent, 2, "%") : "population unavailable"}</small>
      </article>
      <article className="metric-card">
        <span>90% coverage</span>
        <strong>{coverage90 ?? "N/A"}</strong>
        <small>conformers needed for cumulative population</small>
      </article>
      <article className="metric-card">
        <span>Effective count</span>
        <strong>{formatNumber(participation, 2, "")}</strong>
        <small>participation ratio from selected population basis</small>
      </article>
      <article className="metric-card">
        <span>Working subset</span>
        <strong>{retainedPoints.length}</strong>
        <small>{formatNumber(retainedCoverage, 2, "%")} retained after cutoffs</small>
      </article>
    </section>
  );
}

function ConformerDecisionPanel({
  goat,
  points,
  retainedPoints,
  selectedPoint,
  energyCutoff,
  populationCutoff,
  temperature
}: {
  goat: Record<string, unknown>;
  points: ConformerPoint[];
  retainedPoints: ConformerPoint[];
  selectedPoint: ConformerPoint | null;
  energyCutoff: number;
  populationCutoff: number;
  temperature: number;
}) {
  if (!points.length) {
    return null;
  }
  const coverage = conformerRetainedCoverage(points, retainedPoints);
  const coverageRows = [90, 95, 99].map((target) => ({
    target,
    count: conformerCoverageCount(points, target)
  }));
  const degeneracyRows = points.filter((point) => (point.usedDegeneracy ?? 0) > 1).length;
  const auditDeltas = points
    .map((point) => point.populationDelta)
    .filter((value): value is number => value !== null);
  const maxAuditDelta = auditDeltas.length ? Math.max(...auditDeltas.map(Math.abs)) : null;
  const retainedEnergyMax = retainedPoints.length ? Math.max(...retainedPoints.map((point) => point.energy as number)) : null;
  const dominant = points.every(point => point.percent !== null) ? retainedPoints.slice().sort((a, b) => (b.percent as number) - (a.percent as number))[0] ?? points.slice().sort((a, b) => (b.percent as number) - (a.percent as number))[0] : null;
  const subsetLabel = coverage === null ? "coverage unknown" : coverage >= 95 ? "at least 95% retained" : coverage >= 90 ? "at least 90% retained" : "below 90% retained";
  return (
    <section className="conformer-decision-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Scientific decision layer</p>
          <h3>Coverage, weighting audit, and representative conformer</h3>
        </div>
        <span className={coverage !== null && coverage >= 95 ? "density-badge good" : "density-badge warn"}>{subsetLabel}</span>
      </div>
      <div className="conformer-decision-grid">
        <article className="conformer-decision-card">
          <span>Retained coverage</span>
          <strong>{formatNumber(coverage, 2, "%")}</strong>
          <small>{`${retainedPoints.length} of ${points.length} conformers pass dE <= ${formatNumber(energyCutoff, 2, " kcal/mol")} and pop >= ${formatNumber(populationCutoff, 2, "%")}`}</small>
        </article>
        <article className="conformer-decision-card">
          <span>Representative</span>
          <strong>#{dominant?.conformer ?? "N/A"}</strong>
          <small>{dominant ? `${formatNumber(dominant.energy, 3, " kcal/mol")}, ${formatNumber(dominant.percent, 2, "%")}` : "No retained conformer"}</small>
        </article>
        <article className="conformer-decision-card">
          <span>Thermal model</span>
          <strong>{formatNumber(temperature, 2, " K")}</strong>
          <small>{degeneracyRows} degeneracy-adjusted row(s); GOAT printed T {formatNumber(goat.temperature_K, 2, " K")}</small>
        </article>
        <article className="conformer-decision-card">
          <span>Audit drift</span>
          <strong>{formatNumber(maxAuditDelta, 3, "%")}</strong>
          <small>max |GOAT percent - recomputed Boltzmann percent|</small>
        </article>
      </div>
      <div className="conformer-coverage-strip">
        {coverageRows.map((row) => (
          <div className="conformer-coverage-row" key={row.target}>
            <strong>{row.target}%</strong>
            <span>{row.count ?? "N/A"} conformer(s)</span>
            <i style={{ width: `${Math.min(100, row.target)}%` }} />
          </div>
        ))}
      </div>
      <div className="conformer-audit-row">
        <strong>Selected conformer</strong>
        <span>{selectedPoint ? `#${selectedPoint.conformer}` : "N/A"}</span>
        <span>dE {selectedPoint ? formatNumber(selectedPoint.energy, 3, " kcal/mol") : "N/A"}</span>
        <span>GOAT pop {selectedPoint ? formatNumber(selectedPoint.printedPercent, 3, "%") : "N/A"}</span>
        <span>Boltzmann {selectedPoint ? formatNumber(selectedPoint.boltzmannPercent, 3, "%") : "N/A"}</span>
        <span>{retainedEnergyMax !== null ? `subset span ${formatNumber(retainedEnergyMax, 3, " kcal/mol")}` : "no retained subset"}</span>
      </div>
    </section>
  );
}

function ConformerDistributionChart({
  temperature,
  populationCutoff,
  points,
  retainedPoints,
  energyCutoff,
  selectedConformer,
  onSelectConformer
}: {
  temperature: number;
  populationCutoff: number;
  points: ConformerPoint[];
  retainedPoints: ConformerPoint[];
  energyCutoff: number;
  selectedConformer: number | null;
  onSelectConformer: (conformer: number) => void;
}) {
  const [hovered, setHovered] = useState<ConformerPoint | null>(null);
  if (!points.length) {
    return <div className="empty-state small">No conformer population rows were parsed.</div>;
  }
  const visible = points.filter((point): point is ConformerPoint & { energy: number; percent: number } => point.energy !== null && point.percent !== null).sort((a, b) => a.energy - b.energy);
  const retainedSet = new Set(retainedPoints.map((point) => point.conformer));
  const width = 1040;
  const height = 360;
  const pad = { left: 68, right: 42, top: 30, bottom: 54 };
  const xMax = Math.max(...visible.map((point) => point.energy), energyCutoff, 1);
  const yMax = Math.max(...visible.map((point) => point.percent), 1);
  const xScale = (value: number) => pad.left + (value / xMax) * (width - pad.left - pad.right);
  const yScale = (value: number) => height - pad.bottom - (value / yMax) * (height - pad.top - pad.bottom);
  const cumulativePath = visible
    .filter((point) => point.activeCumulative !== null)
    .map((point) => `${xScale(point.energy)},${height - pad.bottom - ((point.activeCumulative ?? 0) / 100) * (height - pad.top - pad.bottom)}`)
    .join(" ");
  const cutoffX = xScale(clamp(energyCutoff, 0, xMax));
  return (
    <section className="primary-chart goat-chart">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Population distribution</p>
          <h3>{visible.length} conformers</h3>
        </div>
        <span className="quiet-text">x = relative energy; bar height = percent population; dashed line = cumulative coverage</span>
      </div>
      <PlotExportMenu filename="orca-conformer-distribution" data={points.map((point) => ({
        ...buildConformerExportRows([point], energyCutoff, populationCutoff)[0], plotted_population_percent: point.percent,
        plotted_cumulative_percent: point.activeCumulative,
        plotted: point.energy !== null && point.percent !== null, selected: selectedConformer === point.conformer
      }))} settings={{ energy_unit: "kcal/mol", temperature_K: temperature, population_basis: points[0]?.populationBasis, degeneracy_basis: points[0]?.degeneracyBasis, population_cutoff_percent: populationCutoff, energy_cutoff: energyCutoff, selected_conformer: selectedConformer, retained_conformers: Array.from(retainedSet), width, height }} />
      <svg viewBox={`0 0 ${width} ${height}`} className="goat-svg" role="img" aria-label="GOAT conformer population distribution">
        <rect className="chart-bg" width={width} height={height} />
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = pad.top + fraction * (height - pad.top - pad.bottom);
          return <line className="grid-line" key={fraction} x1={pad.left} x2={width - pad.right} y1={y} y2={y} />;
        })}
        <line className="axis-line" x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} />
        <line className="axis-line" x1={pad.left} x2={pad.left} y1={pad.top} y2={height - pad.bottom} />
        <line className="goat-cutoff-line" x1={cutoffX} x2={cutoffX} y1={pad.top} y2={height - pad.bottom} />
        {visible.map((point) => (
          <line
            className={[
              "goat-population-stick",
              conformerRetentionStatus(point, energyCutoff, populationCutoff),
              selectedConformer === point.conformer ? "selected" : ""
            ].filter(Boolean).join(" ")}
            key={point.id}
            x1={xScale(point.energy)}
            x2={xScale(point.energy)}
            y1={height - pad.bottom}
            y2={yScale(point.percent)}
            onMouseEnter={() => setHovered(point)}
            onMouseLeave={() => setHovered(null)}
            onClick={() => onSelectConformer(point.conformer)}
          />
        ))}
        {cumulativePath && <polyline className="goat-cumulative-line" points={cumulativePath} />}
        <text className="axis-title" x={width / 2} y={height - 16} textAnchor="middle">Relative energy (kcal/mol)</text>
        <text className="axis-title" x={18} y={24}>Population %</text>
      </svg>
      <div className="plot-readout">
        {hovered
          ? `Conformer ${hovered.conformer}: dE=${formatNumber(hovered.energy, 3, " kcal/mol")}, ${hovered.populationBasis} pop=${formatNumber(hovered.percent, 3, "%")}, reported degeneracy=${shortValue(hovered.degeneracy)}${hovered.activeCumulative !== null ? `, cumulative=${formatNumber(hovered.activeCumulative, 2, "%")}` : ""}`
          : `${points[0]?.populationBasis} populations. Showing ${visible.length} of ${points.length} conformer(s); missing values remain in the ranked rows/export. Retained subset: ${retainedPoints.length} conformer(s), ${formatNumber(conformerRetainedCoverage(points, retainedPoints), 2, "%")} population.`}
      </div>
    </section>
  );
}

function ConformerStructureLinkPanel({ goat, job }: { goat: Record<string, unknown>; job: WorkbenchJob | null }) {
  const sidecars = [
    {
      label: "Final ensemble XYZ",
      role: "all conformers in one structure file",
      file: stringOrNull(goat.final_ensemble_xyz_file)
    },
    {
      label: "Global minimum XYZ",
      role: "lowest-energy representative geometry",
      file: stringOrNull(goat.global_minimum_xyz_file)
    }
  ].filter((sidecar): sidecar is { label: string; role: string; file: string } => Boolean(sidecar.file));
  return (
    <section className="conformer-structure-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Structure linkage</p>
          <h3>GOAT sidecar files and molecular-viewer handoff</h3>
        </div>
        <span className="quiet-text">Sidecars come from ORCA; this panel tracks whether the Workbench saw them.</span>
      </div>
      <div className="conformer-structure-grid">
        {sidecars.map((sidecar) => {
          const resolvedPath = resolveWorkbenchOutputPath(job, sidecar.file);
          return (
            <article className="conformer-structure-chip" key={sidecar.label}>
              <div>
                <strong>{sidecar.label}</strong>
                <span>{sidecar.role}</span>
              </div>
              <em title={resolvedPath ?? sidecar.file}>{resolvedPath ? compactFilesystemPath(resolvedPath) : sidecar.file}</em>
              <small className={resolvedPath ? "good" : "warn"}>{resolvedPath ? "listed in parser outputs" : "filename parsed; file not listed"}</small>
            </article>
          );
        })}
        {!sidecars.length && <div className="empty-state small">No GOAT XYZ sidecar filenames were parsed.</div>}
      </div>
    </section>
  );
}

function ConformerRankedList({
  points,
  energyCutoff,
  populationCutoff,
  selectedConformer,
  onSelectConformer
}: {
  points: ConformerPoint[];
  energyCutoff: number;
  populationCutoff: number;
  selectedConformer: number | null;
  onSelectConformer: (conformer: number) => void;
}) {
  const [rowLimit, setRowLimit] = useState(40);
  if (!points.length) {
    return null;
  }
  const ranked = points.slice().sort((a, b) => (a.energy ?? Infinity) - (b.energy ?? Infinity));
  const visible = ranked.slice(0, rowLimit || undefined);
  const selected = ranked.find((point) => point.conformer === selectedConformer);
  const displayed = selected && !visible.includes(selected) ? [selected, ...visible] : visible;
  return (
    <section className="conformer-rank-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Ranked conformers</p>
          <h3>Energy-sorted ensemble rows with cutoff status</h3>
        </div>
        <span className="quiet-text">Click a row to make it the active representative.</span>
      </div>
      <div className="scientific-toolbar">
        <label>Conformer<select aria-label="Select conformer from full ensemble" value={selectedConformer ?? ""} onChange={(event) => onSelectConformer(Number(event.target.value))}>
          {ranked.map((point) => <option key={point.id} value={point.conformer}>{point.printedConformer === null ? `Source row ${point.sourceRowNumber} (index not reported)` : `#${point.printedConformer}`} · {formatNumber(point.energy, 3, " kcal/mol")} · {formatNumber(point.percent, 2, "%")}</option>)}
        </select></label>
        <label>Rows shown<select aria-label="Conformer rows shown" value={rowLimit} onChange={(event) => setRowLimit(Number(event.target.value))}>
          <option value={40}>40</option><option value={100}>100</option><option value={0}>All {ranked.length}</option>
        </select></label>
        <span className="quiet-text">Showing {displayed.length} of {ranked.length}; selected conformer always included.</span>
        <button type="button" onClick={() => { const rows = buildConformerExportRows(ranked, energyCutoff, populationCutoff); downloadCsv("orca-goat-full-ensemble.csv", rows, collectColumns(rows)); }}>Export full ensemble CSV</button>
      </div>
      <div className="conformer-rank-list">
        {displayed.map((point) => (
          <button
            type="button"
            className={[
              "conformer-ranked-row",
              conformerRetentionStatus(point, energyCutoff, populationCutoff),
              selectedConformer === point.conformer ? "selected" : ""
            ].filter(Boolean).join(" ")}
            key={point.id}
            onClick={() => onSelectConformer(point.conformer)}
          >
            <strong>{point.printedConformer !== null ? `#${point.printedConformer}` : `Source row ${point.sourceRowNumber} (index not reported)`}</strong>
            <span>dE {formatNumber(point.energy, 3, " kcal/mol")}</span>
            <span>pop {formatNumber(point.percent, 2, "%")}</span>
            <span>cum {formatNumber(point.activeCumulative, 2, "%")}</span>
            <span>reported g {shortValue(point.degeneracy)}</span>
            <em>{conformerRetentionStatus(point, energyCutoff, populationCutoff) === "unknown" ? "retention unknown" : conformerRetentionStatus(point, energyCutoff, populationCutoff) === "retained" ? "retained" : "outside cutoff"}</em>
          </button>
        ))}
      </div>
    </section>
  );
}

function buildConformerInterpretationGate(
  goat: Record<string, unknown>,
  points: ConformerPoint[],
  retainedPoints: ConformerPoint[],
  selectedPoint: ConformerPoint | null,
  energyCutoff: number,
  populationCutoff: number,
  temperature: number,
  job: WorkbenchJob | null
): ConformerInterpretationGate {
  const nConformers = toNumber(goat.n_conformers) ?? points.length;
  const belowWindow = toNumber(goat.conformers_below_energy_window);
  const energyWindow = toNumber(goat.conformer_energy_window_kcal_mol);
  const maxRelative = toNumber(goat.max_relative_energy_kcal_mol);
  const populationComplete = points.length > 0 && points.every(point => point.percent !== null);
  const topPopulation = populationComplete ? Math.max(...points.map(point => point.percent as number)) : null;
  const globalMinimumConformer = toNumber(goat.global_minimum_conformer);
  const globalMinimumFound = goat.global_minimum_found === true;
  const finalCumulative = conformerPopulationSum(points);
  const retainedCoverage = conformerRetainedCoverage(points, retainedPoints);
  const coverage90 = conformerCoverageCount(points, 90);
  const coverage95 = conformerCoverageCount(points, 95);
  const coverage99 = conformerCoverageCount(points, 99);
  const participation = conformerParticipationRatio(points);
  const maxAuditDelta = conformerMaxPopulationDelta(points);
  const degeneracyRows = points.filter((point) => (point.usedDegeneracy ?? 0) > 1).length;
  const sconf = toNumber(goat.sconf_cal_molK);
  const gconf = toNumber(goat.gconf_kcal_mol);
  const printedTemperature = toNumber(goat.temperature_K);
  const finalEnsembleFile = stringOrNull(goat.final_ensemble_xyz_file);
  const globalMinimumFile = stringOrNull(goat.global_minimum_xyz_file);
  const finalEnsembleResolved = finalEnsembleFile ? resolveWorkbenchOutputPath(job, finalEnsembleFile) : null;
  const globalMinimumResolved = globalMinimumFile ? resolveWorkbenchOutputPath(job, globalMinimumFile) : null;
  const sidecarCount = [finalEnsembleFile, globalMinimumFile].filter(Boolean).length;
  const resolvedSidecarCount = [finalEnsembleResolved, globalMinimumResolved].filter(Boolean).length;
  const needsEnsemble = populationComplete ? (topPopulation as number) < 70 || (participation ?? 1) > 1.5 || (coverage90 ?? 1) > 1 : null;
  const retainedTone: ConformerGateTone = retainedCoverage === null ? "muted" : retainedCoverage >= 95 ? "good" : "warn";
  const sidecarTone: ConformerGateTone = resolvedSidecarCount >= 2 ? "good" : sidecarCount ? "warn" : "muted";
  const boltzmannTone: ConformerGateTone = maxAuditDelta === null ? "muted" : maxAuditDelta <= 2 ? "good" : "warn";
  const thermochemistryTone: ConformerGateTone = sconf !== null || gconf !== null ? "good" : "warn";
  const ensembleTone: ConformerGateTone = points.length ? "good" : "muted";
  const dominanceTone: ConformerGateTone = needsEnsemble === null ? "muted" : needsEnsemble ? "warn" : "good";
  const tone: ConformerGateTone = !points.length
    ? "muted"
    : retainedCoverage === null || retainedCoverage < 90 || sidecarTone === "muted" || boltzmannTone === "warn"
      ? "warn"
      : needsEnsemble
        ? "warn"
        : "good";
  const verdict = !points.length
    ? "GOAT payload lacks ensemble rows"
    : needsEnsemble === null ? "Selected population basis lacks complete evidence"
    : needsEnsemble
      ? "GOAT ensemble requires Boltzmann-weighted interpretation"
      : "GOAT ensemble has a dominant conformer, with provenance still required";
  const claim = !points.length
    ? "No conformer-population claim is supported until the ensemble table is parsed."
    : needsEnsemble === null ? "Population dominance and ensemble coverage remain unknown for the selected basis."
    : needsEnsemble
      ? "Use this as a GOAT conformer ensemble; do not reduce flexible-molecule properties to the global minimum alone."
      : "Use the lowest conformer as a dominant representative only with the full ensemble coverage and method context attached.";
  const recommendation = retainedCoverage === null
    ? "Resolve the missing population or energy evidence before assigning retained coverage; all conformer records remain available."
    : retainedCoverage >= 95
    ? `The selected ${points[0]?.populationBasis} basis retains ${retainedPoints.length} conformer(s) covering ${formatNumber(retainedCoverage, 2, "%")}. Carry the population basis, its temperature and model assumptions into property calculations.`
    : `Relax the cutoffs or include more conformers before property reuse; the current subset covers ${formatNumber(retainedCoverage, 2, "%")}.`;
  const caveat = "GOAT is a conformer-search and global-minimum tool; quantitative spectra, thermochemistry, and solution properties still need target-level refinement, solvent/model consistency, and Boltzmann weighting.";
  const evidence: ConformerGateRow[] = [
    {
      key: "ensemble_contract",
      label: "GOAT ensemble contract",
      value: `${points.length}/${nConformers} row(s)`,
      detail: `${belowWindow ?? "N/A"} conformer(s) below ${formatNumber(energyWindow, 2, " kcal/mol")} window; max parsed ${formatNumber(maxRelative, 3, " kcal/mol")}.`,
      tone: ensembleTone
    },
    {
      key: "global_minimum",
      label: "Global-minimum signal",
      value: globalMinimumFound ? `found, conformer #${shortValue(globalMinimumConformer)}` : "not confirmed",
      detail: `${globalMinimumFile ?? "globalminimum.xyz not parsed"}; lowest energy ${formatNumber(goat.lowest_energy_conformer_Eh, 8, " Eh")}.`,
      tone: globalMinimumFound ? "good" : "warn"
    },
    {
      key: "dominance",
      label: "Population dominance",
      value: `${formatNumber(topPopulation, 2, "%")} top population`,
      detail: `Effective conformer count ${formatNumber(participation, 2, "")}; ${coverage90 ?? "N/A"} conformer(s) needed for 90% coverage.`,
      tone: dominanceTone
    },
    {
      key: "coverage",
      label: "Retained coverage",
      value: `${formatNumber(retainedCoverage, 2, "%")} retained`,
      detail: `${retainedPoints.length} conformer(s) pass dE <= ${formatNumber(energyCutoff, 2, " kcal/mol")} and pop >= ${formatNumber(populationCutoff, 2, "%")}.`,
      tone: retainedTone
    },
    {
      key: "boltzmann",
      label: "Boltzmann audit",
      value: maxAuditDelta !== null ? `max drift ${formatNumber(maxAuditDelta, 3, "%")}` : "not recomputed",
      detail: `Recomputed at ${formatNumber(temperature, 2, " K")}; printed T ${formatNumber(printedTemperature, 2, " K")}; ${points[0]?.degeneracyBasis === "equal" ? "assumed equal g=1" : "reported degeneracies"}. Retention uses ${points[0]?.populationBasis} populations.`,
      tone: boltzmannTone
    },
    {
      key: "thermochemistry",
      label: "Conformer thermochemistry",
      value: `Sconf ${formatNumber(sconf, 2, " cal/mol K")}`,
      detail: `Gconf ${formatNumber(gconf, 2, " kcal/mol")}; final cumulative ${formatNumber(finalCumulative, 2, "%")}.`,
      tone: thermochemistryTone
    },
    {
      key: "structure_sidecars",
      label: "Structure sidecars",
      value: `${resolvedSidecarCount}/${sidecarCount} listed`,
      detail: `${finalEnsembleFile ?? "finalensemble.xyz missing"}; ${globalMinimumFile ?? "globalminimum.xyz missing"}.`,
      tone: sidecarTone
    },
    {
      key: "selected_conformer",
      label: "Selected conformer",
      value: selectedPoint ? `#${selectedPoint.conformer}` : "N/A",
      detail: selectedPoint ? `dE ${formatNumber(selectedPoint.energy, 3, " kcal/mol")}; pop ${formatNumber(selectedPoint.percent, 2, "%")}; cumulative ${formatNumber(selectedPoint.activeCumulative, 2, "%")}.` : "No selected conformer is available.",
      tone: selectedPoint ? "good" : "muted"
    }
  ];
  const reportRows: ConformerGateRow[] = [
    {
      key: "ensemble_report",
      label: "Ensemble report",
      value: `${nConformers} conformer(s)`,
      detail: "Report GOAT method/model, energy window, number of conformers, global-minimum status, and finalensemble/globalminimum XYZ files.",
      tone: ensembleTone
    },
    {
      key: "coverage_report",
      label: "Coverage report",
      value: `90/95/99% = ${coverage90 ?? "N/A"}/${coverage95 ?? "N/A"}/${coverage99 ?? "N/A"}`,
      detail: "State how many conformers are needed for cumulative population thresholds before choosing a working subset.",
      tone: coverage95 !== null ? "good" : "warn"
    },
    {
      key: "weighting_report",
      label: "Weighting report",
      value: `${formatNumber(temperature, 2, " K")}`,
      detail: "Quote percent_total, percent_cumulative, degeneracy, recomputed Boltzmann check, and temperature for any averaged property.",
      tone: boltzmannTone
    },
    {
      key: "property_report",
      label: "Property handoff",
      value: needsEnsemble === null ? "population basis unknown" : needsEnsemble ? "ensemble-weighted" : "dominant plus audit",
      detail: "Spectra, NMR, VCD/ECD, solvation, and thermochemistry should use retained conformers or explicitly justify a single-conformer shortcut.",
      tone: needsEnsemble === null ? "muted" : needsEnsemble ? "warn" : "good"
    },
    {
      key: "refinement_report",
      label: "Refinement scope",
      value: "target-level required",
      detail: "For quantitative claims, refine or re-rank the ensemble at the method, basis, solvent, and property level used in the final interpretation.",
      tone: "warn"
    }
  ];
  return { tone, verdict, claim, recommendation, caveat, evidence, reportRows };
}

function buildConformerProtocolManifest(
  goat: Record<string, unknown>,
  points: ConformerPoint[],
  retainedPoints: ConformerPoint[],
  selectedPoint: ConformerPoint | null,
  gate: ConformerInterpretationGate,
  energyCutoff: number,
  populationCutoff: number,
  temperature: number,
  job: WorkbenchJob | null
): ConformerProtocolManifest {
  const nConformers = toNumber(goat.n_conformers) ?? points.length;
  const dominantPoint = points.every(point => point.percent !== null) ? points.slice().sort((a, b) => (b.percent as number) - (a.percent as number))[0] ?? null : null;
  const globalMinimumConformer = toNumber(goat.global_minimum_conformer);
  const finalCumulative = conformerPopulationSum(points);
  const finalEnsembleFile = stringOrNull(goat.final_ensemble_xyz_file);
  const globalMinimumFile = stringOrNull(goat.global_minimum_xyz_file);
  const selectedRetention = selectedPoint ? conformerRetentionStatus(selectedPoint, energyCutoff, populationCutoff) : "unknown";

  return {
    schema: "orca-workbench/goat-ensemble-protocol.v1",
    interpretationGate: {
      verdict: gate.verdict,
      claim: gate.claim,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      evidence: gate.evidence,
      reportRows: gate.reportRows
    },
    ensemble: {
      conformerCount: nConformers,
      parsedRows: points.length,
      globalMinimumFound: goat.global_minimum_found === true,
      globalMinimumConformer,
      dominantConformer: dominantPoint?.conformer ?? null,
      energyWindowKcalMol: toNumber(goat.conformer_energy_window_kcal_mol),
      maxRelativeEnergyKcalMol: toNumber(goat.max_relative_energy_kcal_mol),
      conformersBelowWindow: toNumber(goat.conformers_below_energy_window),
      finalCumulativePercent: finalCumulative,
      effectiveConformerCount: conformerParticipationRatio(points),
      coverageCounts: {
        p90: conformerCoverageCount(points, 90),
        p95: conformerCoverageCount(points, 95),
        p99: conformerCoverageCount(points, 99)
      }
    },
    curation: {
      energyCutoffKcalMol: energyCutoff,
      populationCutoffPercent: populationCutoff,
      retainedCount: retainedPoints.length,
      retainedPopulationPercent: conformerRetainedCoverage(points, retainedPoints),
      excludedCount: points.filter(point => conformerRetentionStatus(point, energyCutoff, populationCutoff) === "excluded").length,
      unknownCount: points.filter(point => conformerRetentionStatus(point, energyCutoff, populationCutoff) === "unknown").length,
      populationBasis: points[0]?.populationBasis ?? "reported",
      retainedConformers: buildConformerExportRows(retainedPoints, energyCutoff, populationCutoff)
    },
    weighting: {
      temperatureK: temperature,
      populationBasis: points[0]?.populationBasis ?? "reported",
      degeneracyBasis: points[0]?.degeneracyBasis ?? "reported",
      printedTemperatureK: toNumber(goat.temperature_K),
      maxPopulationDeltaPercent: conformerMaxPopulationDelta(points),
      degeneracyAdjustedRows: points.filter((point) => (point.usedDegeneracy ?? 0) > 1).length,
      allConformers: buildConformerExportRows(points, energyCutoff, populationCutoff)
    },
    thermochemistry: {
      sconfCalMolK: toNumber(goat.sconf_cal_molK),
      gconfKcalMol: toNumber(goat.gconf_kcal_mol),
      lowestEnergyConformerEh: toNumber(goat.lowest_energy_conformer_Eh)
    },
    sidecars: {
      finalEnsembleFile,
      finalEnsembleResolvedPath: finalEnsembleFile ? resolveWorkbenchOutputPath(job, finalEnsembleFile) : null,
      globalMinimumFile,
      globalMinimumResolvedPath: globalMinimumFile ? resolveWorkbenchOutputPath(job, globalMinimumFile) : null
    },
    selectedConformer: {
      conformer: selectedPoint?.printedConformer ?? null,
      relativeEnergyKcalMol: selectedPoint?.energy ?? null,
      percentTotal: selectedPoint?.percent ?? null,
      cumulativePercent: selectedPoint?.activeCumulative ?? null,
      degeneracy: selectedPoint?.degeneracy ?? null,
      retained: selectedRetention === "unknown" ? null : selectedRetention === "retained",
      retentionStatus: selectedRetention
    },
    reproducibility: {
      caveats: [
        gate.caveat,
        "GOAT establishes a conformer ensemble and global-minimum search result; quantitative property claims still need method/solvent/property-level consistency.",
        "Carry energy window, degeneracy, Boltzmann population, cumulative coverage, retained/excluded rules, and sidecar files with any averaged property."
      ],
      exports: [
        "orca-goat-ensemble-protocol.json",
        "orca-goat-retained-ensemble.csv",
        finalEnsembleFile ?? "finalensemble.xyz not parsed",
        globalMinimumFile ?? "globalminimum.xyz not parsed"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/tutorials/prop/goat.html"
      ]
    }
  };
}

function conformerMaxPopulationDelta(points: ConformerPoint[]) {
  const deltas = points
    .map((point) => point.populationDelta)
    .filter((value): value is number => value !== null && Number.isFinite(value));
  return deltas.length ? Math.max(...deltas.map(Math.abs)) : null;
}

function fileBasename(path: string) {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path;
}

function resolveWorkbenchOutputPath(job: WorkbenchJob | null, filename: string) {
  const target = fileBasename(filename).toLowerCase();
  return job?.output_paths?.find((candidate) => fileBasename(candidate).toLowerCase() === target) ?? null;
}

function compactFilesystemPath(path: string) {
  const pieces = path.split(/[\\/]/).filter(Boolean);
  if (pieces.length <= 3) {
    return path;
  }
  return `${pieces[pieces.length - 3]} / ${pieces[pieces.length - 2]} / ${pieces[pieces.length - 1]}`;
}

