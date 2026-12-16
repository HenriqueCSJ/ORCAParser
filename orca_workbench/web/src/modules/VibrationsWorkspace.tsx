import { useEffect, useMemo, useState } from "react";
import type { PropertiesResponse } from "../api";
import { DomainWorkspace } from "./DataWorkspaces";
import { DomainEmpty, TablePreview } from "./ModulePanels";
import { extractGeometryAtoms, isGeometryTable } from "./geometryTables";
import { distanceBetweenAtoms } from "./moleculeConnectivity";
import { MoleculeViewer } from "./MoleculeViewer";
import { buildVibrationDisplacementData, flattenVibrationThermochemistry, resolveVibrationGeometrySource, vibrationAssignmentEvidence, vibrationDisplacementAtomRow } from "./vibrationInspectorModel";
import type { VibrationDisplacementDataRow } from "./vibrationInspectorModel";
import type { MoleculeModeDisplacement } from "./moleculeViewerModel";
import { downloadSvgElement, downloadSvgElementAsPng } from "./workbenchSvgExport";
import {
  buildSpectralEnvelopeCurve,
  estimateSpectralPeaks,
  spectralCurvePath
} from "./spectralKernels";
import type {
  EnvelopeSeries,
  SpectralCurvePoint,
  SpectralExportPackage,
  SpectralLineShape,
  SpectralPeak,
  StickSeries
} from "./spectralKernels";
import {
  clamp,
  downloadCsv,
  downloadFile,
  finiteOr,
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
  getVibrationsObject,
  keyMatchesView
} from "../workbenchModules/moduleSelectors";
import type { TableDataset } from "../workbenchModules/types";
import type {
  GeometryAtom,
  GeometryBond,
  MoleculeProjection,
  VibrationClaimLanguageRow,
  VibrationClaimRouteMatrixManifest,
  VibrationClaimRouteRow,
  VibrationFrequencyProtocolManifest,
  VibrationGateRow,
  VibrationGateTone,
  VibrationInterpretationGate,
  VibrationModeContribution
} from "../workbenchDomain";

export type VibrationsBondBuilder = (atoms: GeometryAtom[], properties: PropertiesResponse | null) => GeometryBond[];

function parseOptionalNumberInput(value: string) {
  if (value.trim() === "") {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}
export function VibrationsWorkspace({
  properties,
  visibleKeys,
  tables,
  buildMoleculeBonds
}: {
  properties: PropertiesResponse | null;
  visibleKeys: string[];
  tables: TableDataset[];
  buildMoleculeBonds: VibrationsBondBuilder;
}) {
  const vibrations = getVibrationsObject(properties);
  const geometryTables = useMemo(() => tables.filter(isGeometryTable), [tables]);
  const [geometrySourceId, setGeometrySourceId] = useState("");
  const geometrySource = resolveVibrationGeometrySource(geometryTables, geometrySourceId);
  const geometryTable = geometrySource.table;
  const geometryContext = {
    frequency_source: "vibrations",
    frequency_scope: "final parsed frequency result; repeated frequency blocks are not exposed",
    geometry_source: geometryTable?.path ?? null,
    geometry_table_id: geometryTable?.id ?? null,
    geometry_association: geometrySource.association
  };
  const atoms = useMemo(() => geometryTable ? extractGeometryAtoms(geometryTable) : [], [geometryTable]);
  const bonds = useMemo(() => buildMoleculeBonds(atoms, properties), [atoms, buildMoleculeBonds, properties]);
  const modes = useMemo(() => getArray(vibrations?.modes).filter(isPlainObject), [vibrations]);
  const vibrationTables = tables.filter((table) => keyMatchesView(table.propertyKey, "vibrations"));
  const strongest = strongestVibrationalMode(modes);
  const firstMode = firstNumber(strongest?.mode, modes[0]?.mode) ?? 0;
  const [activeModeNumber, setActiveModeNumber] = useState(firstMode);
  const [fwhm, setFwhm] = useState(18);
  const [frequencyScaleFactor, setFrequencyScaleFactor] = useState(
    firstNumber(vibrations?.scaling_factor, vibrations?.frequency_scale_factor, vibrations?.scalefreq) ?? 1
  );
  const [frequencyShift, setFrequencyShift] = useState(0);
  const [ramanIntensityMode, setRamanIntensityMode] = useState<RamanIntensityMode>("activity");
  const [ramanLaserNm, setRamanLaserNm] = useState(RAMAN_DEFAULT_LASER_NM);
  const parserThermoDefaults = getRecord(vibrations?.thermochemistry);
  const defaultRamanTemperatureK = firstNumber(parserThermoDefaults.temperature_K, parserThermoDefaults.temperature) ?? RAMAN_DEFAULT_TEMPERATURE_K;
  const [ramanTemperatureK, setRamanTemperatureK] = useState(defaultRamanTemperatureK);
  const [amplitude, setAmplitude] = useState(0.4);
  const [vectorScale, setVectorScale] = useState(3);
  const [animationSpeed, setAnimationSpeed] = useState(0.9);
  const [showVectors, setShowVectors] = useState(true);
  const [modeAnimationEnabled, setModeAnimationEnabled] = useState(true);
  const [animateModeBonds, setAnimateModeBonds] = useState(true);
  const [modeProjection, setModeProjection] = useState<MoleculeProjection>("free");
  const [showModeViewerLabels, setShowModeViewerLabels] = useState(false);
  const activeMode = modes.find((mode) => toNumber(mode.mode) === activeModeNumber) ?? strongest ?? modes[0] ?? null;
  const modeDisplacements = useMemo(() => buildModeDisplacements(activeMode), [activeMode]);

  useEffect(() => {
    if (modes.length && !modes.some((mode) => toNumber(mode.mode) === activeModeNumber)) {
      setActiveModeNumber(firstNumber(strongest?.mode, modes[0]?.mode) ?? 0);
    }
  }, [activeModeNumber, modes, strongest]);

  useEffect(() => {
    setRamanTemperatureK(defaultRamanTemperatureK);
  }, [defaultRamanTemperatureK]);

  if (!vibrations) {
    return (
      <DomainEmpty
        title="No vibrational-frequency payload was detected"
        body="The parser did not expose frequency, normal-mode, IR, or thermochemistry data for this selection."
        fallback={properties ? <DomainWorkspace view="vibrations" properties={properties} visibleKeys={visibleKeys} focusedProperty="" onFocusProperty={() => undefined} tables={tables} /> : null}
      />
    );
  }

  const reportedFrequencies = modes.map(vibrationModeFrequency).filter((value): value is number => value !== null);
  const imaginaryCount = Math.max(getArray(vibrations.imaginary_modes).length, reportedFrequencies.filter(value => value < 0).length);
  const nearZeroCount = getArray(vibrations.near_zero_modes).length;
  const thermo = getRecord(vibrations.thermochemistry);
  const summaryRows = buildVibrationalSummaryRows(vibrations, modes, atoms, thermo, frequencyScaleFactor, frequencyShift);

  return (
    <div className="domain-visual-workspace vibration-workspace" data-inspector="vibrational-mode-inspector">
      <section className="vibration-panel vibration-instrument-panel wb-panel">
        <div className="panel-headline compact">
          <div>
            <p className="eyebrow">Vibrational Mode Inspector</p>
            <h3>IR/Raman spectrum, selected normal mode, and thermochemistry</h3>
          </div>
          <span className={imaginaryCount ? "density-badge warn" : "density-badge good"}>
            {imaginaryCount ? `${imaginaryCount} imaginary mode(s)` : reportedFrequencies.length ? "no imaginary modes reported" : "frequencies not reported"}
          </span>
        </div>
        <div className="vibration-metric-grid">
          {summaryRows.map((row) => (
            <article className={`metric-card vibration-metric-card ${row.tone}`} key={row.key}>
              <span>{row.label}</span>
              <strong>{row.value}</strong>
              <small>{row.detail}</small>
            </article>
          ))}
        </div>
        {nearZeroCount > 0 || imaginaryCount > 0 ? (
          <div className="vibration-caveat-strip">
            Imaginary and near-zero modes are stationary-point diagnostics; inspect the selected displacement before using spectra or thermochemistry for assignment.
          </div>
        ) : null}
      </section>

      <section className="vibration-mode-workbench">
        <VibrationalSpectrum
          modes={modes}
          activeMode={activeMode}
          vibrations={vibrations}
          properties={properties}
          atoms={atoms}
          modeDisplacements={modeDisplacements}
          thermo={thermo}
          geometryContext={geometryContext}
          fwhm={fwhm}
          setFwhm={setFwhm}
          frequencyScaleFactor={frequencyScaleFactor}
          setFrequencyScaleFactor={setFrequencyScaleFactor}
          frequencyShift={frequencyShift}
          setFrequencyShift={setFrequencyShift}
          ramanIntensityMode={ramanIntensityMode}
          setRamanIntensityMode={setRamanIntensityMode}
          ramanLaserNm={ramanLaserNm}
          setRamanLaserNm={setRamanLaserNm}
          ramanTemperatureK={ramanTemperatureK}
          setRamanTemperatureK={setRamanTemperatureK}
          animationState={{
            amplitude,
            vectorScale,
            animationSpeed,
            showVectors,
            animateModeBonds,
            modeAnimationEnabled
          }}
          onSelect={setActiveModeNumber}
        />
        <VibrationalMoleculeModePanel
          geometryTables={geometryTables}
          geometrySource={geometrySource}
          onGeometrySourceChange={setGeometrySourceId}
          modes={modes}
          atoms={atoms}
          bonds={bonds}
          mode={activeMode}
          activeModeNumber={activeModeNumber}
          setActiveModeNumber={setActiveModeNumber}
          modeDisplacements={modeDisplacements}
          amplitude={amplitude}
          setAmplitude={setAmplitude}
          vectorScale={vectorScale}
          setVectorScale={setVectorScale}
          animationSpeed={animationSpeed}
          setAnimationSpeed={setAnimationSpeed}
          showVectors={showVectors}
          setShowVectors={setShowVectors}
          modeAnimationEnabled={modeAnimationEnabled}
          setModeAnimationEnabled={setModeAnimationEnabled}
          animateModeBonds={animateModeBonds}
          setAnimateModeBonds={setAnimateModeBonds}
          projection={modeProjection}
          showLabels={showModeViewerLabels}
          onProjectionChange={setModeProjection}
          onShowLabelsChange={setShowModeViewerLabels}
        />
      </section>

      <section className="vibration-inspector-grid">
        <VibrationalModeInspectorPanel
          geometryConfirmed={geometrySource.confirmed}
          geometryContext={geometryContext}
          atoms={atoms}
          mode={activeMode}
          modes={modes}
          vibrations={vibrations}
          frequencyScaleFactor={frequencyScaleFactor}
          frequencyShift={frequencyShift}
          ramanLaserNm={ramanLaserNm}
          ramanTemperatureK={ramanTemperatureK}
        />
        <VibrationalThermochemistryPanel thermo={thermo} vibrations={vibrations} geometryContext={geometryContext} />
      </section>
      {vibrationTables[0] && <TablePreview table={vibrationTables[0]} maxRows={10} />}
    </div>
  );
}

function VibrationModeControlStrip({
  modes,
  activeMode,
  activeModeNumber,
  setActiveModeNumber,
  frequencyScaleFactor
}: {
  modes: Record<string, unknown>[];
  activeMode: Record<string, unknown> | null;
  activeModeNumber: number;
  setActiveModeNumber: (mode: number) => void;
  frequencyScaleFactor: number;
}) {
  const rawFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const scaledFrequency = rawFrequency !== null ? rawFrequency * frequencyScaleFactor : null;
  const irIntensity = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol, activeMode?.ir_intensity, activeMode?.intensity);
  const ramanActivity = firstNumber(activeMode?.raman_activity, activeMode?.raman_activity_A4_amu, activeMode?.raman_intensity, activeMode?.raman_intensity_A4_amu);
  return (
    <div className="vibration-mode-control-strip" aria-label="Selected vibrational mode controls">
      <label className="vibration-mode-picker">
        <span>Mode</span>
        <select value={String(activeModeNumber)} onChange={(event) => setActiveModeNumber(Number(event.target.value))}>
          {modes.map((mode) => (
            <option key={shortValue(mode.mode)} value={String(toNumber(mode.mode) ?? 0)}>
              {vibrationModeOption(mode)}
            </option>
          ))}
        </select>
      </label>
      <div className="vibration-mode-readout-mini">
        <strong>{formatNullableNumber(scaledFrequency, 1)} cm-1</strong>
        <span>IR {formatNullableNumber(irIntensity, 2)} km/mol</span>
        <span>Raman {formatNullableNumber(ramanActivity, 3)}</span>
      </div>
    </div>
  );
}

function buildVibrationalSummaryRows(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  frequencyScaleFactor: number,
  frequencyShift: number
): VibrationGateRow[] {
  const modeContract = buildVibrationModeCountContract(vibrations, modes, atoms);
  const frequencies = modes
    .map(vibrationModeFrequency)
    .filter((frequency): frequency is number => frequency !== null);
  const imaginaryRows = modes.filter((mode) => vibrationModeClass(mode).label === "imaginary");
  const lowRows = modes.filter((mode) => {
    const frequency = vibrationModeFrequency(mode);
    return frequency !== null && frequency > 0 && frequency < 100;
  });
  const irRows = modes.filter((mode) => (vibrationModeIrIntensity(mode) ?? 0) > 0);
  const ramanRows = modes.filter((mode) => vibrationModeRamanActivity(mode) !== null);
  const strongestIr = irRows.slice().sort((left, right) => (vibrationModeIrIntensity(right) ?? 0) - (vibrationModeIrIntensity(left) ?? 0))[0] ?? null;
  const strongestRaman = ramanRows.slice().sort((left, right) => (vibrationModeRamanActivity(right) ?? 0) - (vibrationModeRamanActivity(left) ?? 0))[0] ?? null;
  const temperature = firstNumber(thermo.temperature_K, thermo.temperature);
  return [
    {
      key: "mode-count",
      label: "3N contract",
      value: modeContract.expected !== null ? `${formatNullableNumber(modeContract.parsed, 0)} / ${modeContract.expected}` : shortValue(vibrations.n_modes ?? modes.length),
      detail: `${modeContract.geometry}; ${modeContract.detail}`,
      tone: modeContract.tone
    },
    {
      key: "imaginary",
      label: "Imaginary",
      value: String(imaginaryRows.length),
      detail: imaginaryRows.length ? `Strongest imaginary mode ${shortValue(imaginaryRows[0]?.mode)} at ${formatNullableNumber(vibrationModeFrequency(imaginaryRows[0]), 2)} cm-1.` : "No parsed imaginary modes.",
      tone: imaginaryRows.length ? "warn" : "good"
    },
    {
      key: "low-frequency",
      label: "Low frequency",
      value: String(lowRows.length),
      detail: `${lowRows.length} positive mode(s) below 100 cm-1; low-frequency entropy can be sensitive.`,
      tone: lowRows.length ? "warn" : "good"
    },
    {
      key: "ir-active",
      label: "IR active",
      value: String(firstNumber(vibrations.n_ir_active) ?? irRows.length),
      detail: strongestIr ? `Strongest IR mode ${shortValue(strongestIr.mode)} at ${formatNullableNumber(vibrationModeFrequency(strongestIr), 1)} cm-1.` : "No positive IR intensities parsed.",
      tone: irRows.length ? "good" : "muted"
    },
    {
      key: "raman-active",
      label: "Raman active",
      value: String(ramanRows.length),
      detail: strongestRaman ? `Strongest Raman activity mode ${shortValue(strongestRaman.mode)} at ${formatNullableNumber(vibrationModeFrequency(strongestRaman), 1)} cm-1.` : "Raman controls activate only when parser payload includes Raman activity.",
      tone: ramanRows.length ? "good" : "muted"
    },
    {
      key: "range",
      label: "Frequency range",
      value: frequencies.length ? `${formatNullableNumber(Math.min(...frequencies), 0)}-${formatNullableNumber(Math.max(...frequencies), 0)} cm-1` : "N/A",
      detail: `Scale ${formatNumber(frequencyScaleFactor, 4, "")}; shift ${formatNumber(frequencyShift, 1, " cm-1")}; raw frequencies remain exportable.`,
      tone: frequencies.length ? "good" : "muted"
    },
    {
      key: "thermo",
      label: "Thermochemistry",
      value: temperature !== null ? formatNumber(temperature, 2, " K") : "not printed",
      detail: `${thermo.quasi_rrho === true ? "Quasi-RRHO" : "RRHO/harmonic"}; ZPE ${formatThermoValue(thermo.zero_point_energy_kcal_mol, " kcal/mol")}; G ${formatThermoValue(thermo.final_gibbs_free_energy_Eh ?? thermo.g_eel_Eh, " Eh")}.`,
      tone: Object.keys(thermo).length ? "good" : "muted"
    }
  ];
}

function buildVibrationalInspectorPackage({
  properties,
  vibrations,
  atoms,
  activeMode,
  modeDisplacements,
  thermo,
  spectrumModel,
  envelopePeaks,
  controls
}: {
  properties: PropertiesResponse | null;
  vibrations: Record<string, unknown>;
  atoms: GeometryAtom[];
  activeMode: Record<string, unknown> | null;
  modeDisplacements: MoleculeModeDisplacement[];
  thermo: Record<string, unknown>;
  spectrumModel: VibrationalSpectraModel;
  envelopePeaks: SpectralPeak<VibrationSpectrumRow>[];
  controls: Record<string, unknown>;
}) {
  const frequencyScaleFactor = firstNumber(controls.frequencyScaleFactor) ?? 1;
  const frequencyShift = firstNumber(controls.frequencyShiftCm1) ?? 0;
  const ramanLaserNm = firstNumber(controls.ramanLaserNm) ?? RAMAN_DEFAULT_LASER_NM;
  const ramanTemperatureK = firstNumber(controls.ramanTemperatureK) ?? RAMAN_DEFAULT_TEMPERATURE_K;
  return {
    schema: "orca-workbench/vibrational-mode-inspector.v1",
    parserProvenance: buildVibrationalParserProvenance(properties, vibrations),
    controls,
    selectedMode: activeMode
      ? buildSelectedModeExportPayload(activeMode, atoms, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK, getArray(vibrations.modes).filter(isPlainObject))
      : null,
    spectrumModel,
    thermochemistry: {
      rows: buildThermochemistryRows(thermo),
      raw: thermo
    },
    modeAnimation: {
      atomCount: atoms.length,
      displacementVectorCount: modeDisplacements.length,
      displacements: modeDisplacements
    },
    bandSummary: envelopePeaks.map((peak) => ({
      frequencyCm1: peak.x,
      intensity: peak.y,
      nearestMode: peak.nearest?.mode ?? null,
      contributors: peak.contributors.map((item) => ({
        label: item.label,
        mode: item.point.mode,
        fraction: item.fraction,
        value: item.value
      }))
    })),
    derivedSummary: buildVibrationalSummaryRows(vibrations, getArray(vibrations.modes).filter(isPlainObject), atoms, thermo, frequencyScaleFactor, frequencyShift),
    caveats: [
      "Harmonic sticks plus convolution are a viewer-side spectral model, not an experimental spectrum.",
      "Frequency scale and shift controls are presentation assumptions and are exported separately from raw parser frequencies.",
      "Raman activity, derived relative Stokes intensity, and plotted y-axis transforms are separate quantities.",
      "Normal-mode amplitude, vector overlays, and bond animation are display controls only.",
      "Low-frequency modes can strongly affect RRHO/quasi-RRHO thermochemistry."
    ]
  };
}

function buildVibrationalParserProvenance(properties: PropertiesResponse | null, vibrations: Record<string, unknown>) {
  const metadata = getRecord(properties?.properties.metadata);
  const jobSnapshot = getRecord(properties?.properties.job_snapshot);
  return {
    parserSection: "vibrations",
    propertyKeys: properties?.property_keys ?? [],
    sourceFile: shortValue(properties?.properties.source_file ?? metadata.source_file ?? jobSnapshot.source_file),
    modeCount: firstNumber(vibrations.n_modes),
    vibrationCount: firstNumber(vibrations.n_vibrations),
    hasIrSpectrum: getArray(vibrations.ir_spectrum).length > 0,
    hasRamanActivity: getArray(vibrations.modes).filter(isPlainObject).some((mode) => vibrationModeRamanActivity(mode) !== null),
    hasThermochemistry: Object.keys(getRecord(vibrations.thermochemistry)).length > 0
  };
}

function VibrationFrequencyProtocolPanel({
  rows,
  manifest
}: {
  rows: VibrationGateRow[];
  manifest: VibrationFrequencyProtocolManifest;
}) {
  const manifestText = JSON.stringify(manifest, null, 2);
  return (
    <section className="vibration-protocol-panel">
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Frequency protocol</p>
          <h3>Assumptions attached to the selected mode</h3>
        </div>
        <button type="button" onClick={() => downloadFile("orca-vibration-frequency-protocol.json", "application/json", manifestText)}>
          Export frequency protocol
        </button>
      </div>
      <span className="quiet-text">Scale, envelope, entropy, thermochemistry, normal-mode displacement, and vector display stay explicit.</span>
      <div className="vibration-protocol-grid" aria-label="Frequency protocol assumptions">
        {rows.map((row) => (
          <article className={`vibration-protocol-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function VibrationInterpretationGatePanel({ gate }: { gate: VibrationInterpretationGate }) {
  return (
    <section className={`vibration-gate-panel ${gate.tone}`}>
      <div className="panel-headline">
        <div>
          <p className="eyebrow">Frequency interpretation gate</p>
          <h3>{gate.verdict}</h3>
        </div>
        <span className="quiet-text">Harmonic frequencies, IR sticks, normal-mode displacement vectors, and thermochemistry stay tied to their assumptions.</span>
      </div>
      <div className="vibration-gate-summary-grid">
        <article className={`vibration-gate-card ${gate.tone}`}>
          <span>Safe claim</span>
          <strong>{gate.claim}</strong>
        </article>
        <article className="vibration-gate-card">
          <span>Next action</span>
          <strong>{gate.recommendation}</strong>
        </article>
        <article className="vibration-gate-card caution">
          <span>Scientific caution</span>
          <strong>{gate.caveat}</strong>
        </article>
      </div>
      <div className="vibration-evidence-grid" aria-label="Frequency interpretation evidence">
        {gate.evidence.map((row) => (
          <div className={`vibration-evidence-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
      <div className="vibration-report-grid" aria-label="Frequency reporting checklist">
        {gate.reportRows.map((row) => (
          <div className={`vibration-report-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function VibrationClaimLanguagePanel({ rows }: { rows: VibrationClaimLanguageRow[] }) {
  const payload = JSON.stringify({
    schema: "orca-workbench/vibration-claim-language-ledger.v1",
    rows
  }, null, 2);
  return (
    <section className="vibration-claim-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Vibration claim-language ledger</p>
          <h3>Safe, qualified, and forbidden frequency wording</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-vibration-claim-language-ledger.json", "application/json", payload)}
        >
          Export vibration claim ledger
        </button>
      </div>
      <div className="vibration-claim-grid" aria-label="Frequency claim-language ledger">
        {rows.map((row) => (
          <article className={`vibration-claim-card ${row.verdict}`} key={row.key}>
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

function VibrationClaimRouteMatrixPanel({
  rows,
  manifest
}: {
  rows: VibrationClaimRouteRow[];
  manifest: VibrationClaimRouteMatrixManifest;
}) {
  const payload = JSON.stringify(manifest, null, 2);
  return (
    <section className="vibration-route-panel wb-panel" aria-label="Vibration claim-route matrix">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Vibration claim-route matrix</p>
          <h3>Which frequency evidence supports which scientific sentence</h3>
        </div>
        <button
          type="button"
          onClick={() => downloadFile("orca-vibration-claim-route-matrix.json", "application/json", payload)}
        >
          Export vibration route matrix
        </button>
      </div>
      <span className="quiet-text">
        IR sticks, broadened envelopes, Raman activity, normal-mode animation, stationary-point class,
        and thermochemistry are routed as different claims before they become figures.
      </span>
      <div className="vibration-route-grid" aria-label="Vibration claim routes">
        {rows.map((row) => (
          <article className={`vibration-route-card ${row.tone}`} key={row.key}>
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

type VibrationSpectrumKind = "ir" | "raman";
type RamanIntensityMode = "activity" | "relative-stokes";
type VibrationYAxisMode = "raw" | "relative-100" | "normalized" | "transmittance";

const RAMAN_DEFAULT_LASER_NM = 532;
const RAMAN_DEFAULT_TEMPERATURE_K = 298.15;
const HC_OVER_K_CM_K = 1.438776877;
const RAMAN_STOKES_EQUATION = "I_S proportional to ((nu0 - nui)^4 / nui) * S_i / (1 - exp(-hc nui / kT))";

type VibrationSpectrumRow = {
  key: string;
  label: string;
  mode: number;
  rawFrequency: number;
  scaledFrequency: number;
  frequency: number;
  irIntensity: number | null;
  ramanActivity: number | null;
  intensity: number;
  displayIntensity: number;
  x: number;
  scaledIntensity: number;
  classification: string;
  ramanRawStokesIntensity: number | null;
  ramanRelativeStokesIntensity: number | null;
  ramanLaserWavenumberCm1: number | null;
  ramanScatteredWavenumberCm1: number | null;
  ramanFrequencyFactor: number | null;
  ramanThermalFactor: number | null;
};

type VibrationDisplacementRow = VibrationDisplacementDataRow;

type ThermochemistryRow = {
  category: string;
  key: string;
  label: string;
  value: unknown;
  unit: string;
  display: string;
};

const VIBRATION_FIGURE_DATA_COLUMNS = [
  "series",
  "spectrum",
  "point_index",
  "mode",
  "raw_frequency_cm_1",
  "scaled_frequency_cm_1",
  "frequency_cm_1",
  "frequency_shift_cm_1",
  "frequency_scale_factor",
  "convolution",
  "intensity",
  "display_intensity",
  "y_axis_mode",
  "ir_intensity_km_mol",
  "raman_activity",
  "raman_intensity_mode",
  "raman_relative_stokes_intensity",
  "raman_raw_stokes_intensity",
  "raman_laser_nm",
  "raman_laser_wavenumber_cm_1",
  "raman_scattered_wavenumber_cm_1",
  "raman_frequency_factor",
  "raman_thermal_factor",
  "raman_temperature_K",
  "classification",
  "fwhm_cm_1",
  "range_min_cm_1",
  "range_max_cm_1"
];

const VIBRATION_SELECTED_MODE_COLUMNS = [
  "mode",
  "classification",
  "raw_frequency_cm_1",
  "scaled_frequency_cm_1",
  "shifted_frequency_cm_1",
  "frequency_scale_factor",
  "frequency_shift_cm_1",
  "ir_intensity_km_mol",
  "raman_activity",
  "raman_relative_stokes_intensity",
  "reduced_mass_amu",
  "force_constant",
  "displacement_norm",
  "max_displacement",
  "strongest_atoms"
];

const VIBRATION_DISPLACEMENT_COLUMNS = [
  "mode",
  "atom_row",
  "atom_index",
  "atom_label",
  "symbol",
  "dx",
  "dy",
  "dz",
  "magnitude",
  "share",
  "source_row",
  "geometry_mapping",
  "source_record"
];

const VIBRATION_ALL_MODES_COLUMNS = [
  "mode",
  "classification",
  "raw_frequency_cm_1",
  "scaled_frequency_cm_1",
  "shifted_frequency_cm_1",
  "ir_intensity_km_mol",
  "raman_activity",
  "raman_relative_stokes_intensity",
  "reduced_mass_amu",
  "force_constant",
  "max_displacement",
  "displacement_count"
];

const VIBRATION_THERMO_COLUMNS = [
  "category",
  "key",
  "label",
  "value",
  "unit",
  "display"
];

type VibrationalSpectraModel = {
  family: "vibrational";
  spectrumKind: VibrationSpectrumKind;
  sticks: StickSeries<VibrationSpectrumRow>;
  envelope: EnvelopeSeries;
  exportPackage: SpectralExportPackage;
};

function VibrationalSpectrum({
  modes,
  activeMode,
  vibrations,
  properties,
  atoms,
  modeDisplacements,
  thermo,
  geometryContext,
  fwhm,
  setFwhm,
  frequencyScaleFactor,
  setFrequencyScaleFactor,
  frequencyShift,
  setFrequencyShift,
  ramanIntensityMode,
  setRamanIntensityMode,
  ramanLaserNm,
  setRamanLaserNm,
  ramanTemperatureK,
  setRamanTemperatureK,
  animationState,
  onSelect
}: {
  modes: Record<string, unknown>[];
  activeMode: Record<string, unknown> | null;
  vibrations: Record<string, unknown>;
  properties: PropertiesResponse | null;
  atoms: GeometryAtom[];
  modeDisplacements: MoleculeModeDisplacement[];
  thermo: Record<string, unknown>;
  geometryContext: Record<string, unknown>;
  fwhm: number;
  setFwhm: (value: number) => void;
  frequencyScaleFactor: number;
  setFrequencyScaleFactor: (value: number) => void;
  frequencyShift: number;
  setFrequencyShift: (value: number) => void;
  ramanIntensityMode: RamanIntensityMode;
  setRamanIntensityMode: (mode: RamanIntensityMode) => void;
  ramanLaserNm: number;
  setRamanLaserNm: (value: number) => void;
  ramanTemperatureK: number;
  setRamanTemperatureK: (value: number) => void;
  animationState: {
    amplitude: number;
    vectorScale: number;
    animationSpeed: number;
    showVectors: boolean;
    animateModeBonds: boolean;
    modeAnimationEnabled: boolean;
  };
  onSelect: (mode: number) => void;
}) {
  const allRows = useMemo(() => modes
    .map((mode) => ({
      mode: toNumber(mode.mode),
      rawFrequency: firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency),
      irIntensity: firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol, mode.ir_intensity, mode.intensity),
      ramanActivity: firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu),
      classification: String(mode.classification ?? "")
    }))
    .filter((row): row is Omit<
      VibrationSpectrumRow,
      | "key"
      | "label"
      | "scaledFrequency"
      | "frequency"
      | "intensity"
      | "displayIntensity"
      | "x"
      | "scaledIntensity"
      | "ramanRawStokesIntensity"
      | "ramanRelativeStokesIntensity"
      | "ramanLaserWavenumberCm1"
      | "ramanScatteredWavenumberCm1"
      | "ramanFrequencyFactor"
      | "ramanThermalFactor"
    > => row.mode !== null && row.rawFrequency !== null), [modes]);
  const [spectrumKind, setSpectrumKind] = useState<VibrationSpectrumKind>("ir");
  const [lineShape, setLineShape] = useState<SpectralLineShape>("gaussian");
  const [showSticks, setShowSticks] = useState(true);
  const [showEnvelope, setShowEnvelope] = useState(true);
  const [yAxisMode, setYAxisMode] = useState<VibrationYAxisMode>("raw");
  const [rangeMin, setRangeMin] = useState<number | null>(null);
  const [rangeMax, setRangeMax] = useState<number | null>(null);
  const frequencies = allRows.map((row) => row.rawFrequency * frequencyScaleFactor + frequencyShift);
  const domainMin = frequencies.length ? Math.min(0, ...frequencies) : 0;
  const domainMax = frequencies.length ? Math.max(...frequencies, 100) : 100;
  const hasRaman = allRows.some((row) => row.ramanActivity !== null);
  useEffect(() => {
    if (spectrumKind === "raman" && !hasRaman) {
      setSpectrumKind("ir");
    }
  }, [hasRaman, spectrumKind]);
  useEffect(() => {
    setRangeMin(Math.floor(domainMin));
    setRangeMax(Math.ceil(domainMax));
  }, [domainMin, domainMax]);
  if (!allRows.length) {
    return <div className="empty-state small">No frequency rows were parsed for the vibrational spectrum.</div>;
  }
  const ramanDerivedRows = allRows.map((row) => {
    const scaledFrequency = row.rawFrequency * frequencyScaleFactor;
    return {
      ...row,
      scaledFrequency,
      frequency: scaledFrequency + frequencyShift,
      raman: buildRamanDerivedMetrics(row.ramanActivity, scaledFrequency, ramanLaserNm, ramanTemperatureK)
    };
  });
  const maxRawRamanStokes = Math.max(...ramanDerivedRows.map((row) => row.raman.rawStokesIntensity ?? 0), 0);
  const rows: VibrationSpectrumRow[] = ramanDerivedRows.map((row) => {
    const ramanRelativeStokesIntensity = maxRawRamanStokes > 0 && row.raman.rawStokesIntensity !== null
      ? (row.raman.rawStokesIntensity / maxRawRamanStokes) * 100
      : null;
    const ramanPlotIntensity = ramanIntensityMode === "relative-stokes"
      ? (ramanRelativeStokesIntensity ?? 0)
      : (row.ramanActivity ?? 0);
    const intensity = spectrumKind === "raman" ? ramanPlotIntensity : (row.irIntensity ?? 0);
    return {
      ...row,
      key: `mode-${row.mode}`,
      label: `Mode ${row.mode}`,
      intensity,
      displayIntensity: intensity,
      x: row.frequency,
      scaledIntensity: intensity,
      ramanRawStokesIntensity: row.raman.rawStokesIntensity,
      ramanRelativeStokesIntensity,
      ramanLaserWavenumberCm1: row.raman.laserWavenumberCm1,
      ramanScatteredWavenumberCm1: row.raman.scatteredWavenumberCm1,
      ramanFrequencyFactor: row.raman.frequencyFactor,
      ramanThermalFactor: row.raman.thermalFactor
    };
  });
  const width = 860;
  const height = 300;
  const pad = { left: 58, right: 24, top: 20, bottom: 42 };
  const xMin = Math.min(finiteOr(rangeMin, domainMin), finiteOr(rangeMax, domainMax));
  const xMax = Math.max(finiteOr(rangeMin, domainMin), finiteOr(rangeMax, domainMax));
  const visibleRows = rows.filter((row) => row.frequency >= xMin && row.frequency <= xMax);
  const xSpan = Math.max(xMax - xMin, 1);
  const xScale = (frequency: number) => pad.left + ((frequency - xMin) / xSpan) * (width - pad.left - pad.right);
  const rawCurve = buildVibrationalEnvelope(visibleRows, xMin, xMax, fwhm, 300, lineShape);
  const rawMaxIntensity = Math.max(...visibleRows.map((row) => Math.abs(row.intensity)), ...rawCurve.map((point) => Math.abs(point.y)), 1);
  const displayRows = visibleRows.map((row) => ({
    ...row,
    displayIntensity: convertVibrationYAxisValue(row.intensity, rawMaxIntensity, yAxisMode)
  }));
  const curve = rawCurve.map((point) => ({
    ...point,
    y: convertVibrationYAxisValue(point.y, rawMaxIntensity, yAxisMode)
  }));
  const envelopePeaks = estimateSpectralPeaks(curve, displayRows, fwhm, lineShape, 0.08);
  const maxIntensity = vibrationYAxisMax(yAxisMode, displayRows, curve);
  const yScale = (intensity: number) => height - pad.bottom - (intensity / maxIntensity) * (height - pad.top - pad.bottom);
  const stickBaseline = vibrationYAxisBaseline(yAxisMode);
  const activeNumber = toNumber(activeMode?.mode);
  const curvePath = spectralCurvePath(curve, xScale, yScale);
  const strongest = rows.slice().sort((a, b) => b.intensity - a.intensity)[0];
  const strongestDisplayRow = displayRows.find((row) => row.mode === strongest?.mode) ?? displayRows.slice().sort((a, b) => b.intensity - a.intensity)[0] ?? null;
  const activeRow = displayRows.find((row) => row.mode === activeNumber) ?? strongestDisplayRow ?? null;
  const spectrumLabel = spectrumKind === "raman" ? "Raman" : "IR";
  const yAxisLabel = vibrationYAxisLabel(spectrumKind, ramanIntensityMode, yAxisMode);
  const exportSlug = `orca-vibration-${spectrumKind}-spectrum`;
  const resetRange = () => {
    setRangeMin(Math.floor(domainMin));
    setRangeMax(Math.ceil(domainMax));
  };
  const zoomRange = (factor: number) => {
    const domainSpan = Math.max(domainMax - domainMin, 1);
    const currentSpan = Math.max(xMax - xMin, domainSpan * 0.01);
    const targetSpan = clamp(currentSpan * factor, domainSpan * 0.01, domainSpan * 8);
    const center = (xMin + xMax) / 2;
    setRangeMin(Math.round(center - targetSpan / 2));
    setRangeMax(Math.round(center + targetSpan / 2));
  };
  const panRange = (direction: -1 | 1) => {
    const span = Math.max(xMax - xMin, 1);
    const delta = span * 0.18 * direction;
    setRangeMin(Math.round(xMin + delta));
    setRangeMax(Math.round(xMax + delta));
  };
  const figureRows = buildVibrationFigureDataRows(displayRows, curve, spectrumKind, fwhm, xMin, xMax, frequencyScaleFactor, frequencyShift, lineShape, yAxisMode, ramanIntensityMode, ramanLaserNm, ramanTemperatureK);
  const vibrationalModel = buildVibrationalSpectraModel({
    spectrumKind,
    visibleRows: displayRows,
    curve,
    figureRows,
    fwhm,
    lineShape,
    rangeMin: xMin,
    rangeMax: xMax,
    frequencyScaleFactor,
    frequencyShift,
    yAxisMode,
    showSticks,
    showEnvelope,
    ramanIntensityMode,
    ramanLaserNm,
    ramanTemperatureK
  });
  const inspectorPackage = buildVibrationalInspectorPackage({
    properties,
    vibrations,
    atoms,
    activeMode,
    modeDisplacements,
    thermo,
    spectrumModel: vibrationalModel,
    envelopePeaks,
    controls: {
      ...geometryContext,
      spectrumKind,
      lineShape,
      fwhmCm1: fwhm,
      frequencyScaleFactor,
      frequencyShiftCm1: frequencyShift,
      rangeMinCm1: xMin,
      rangeMaxCm1: xMax,
      yAxisMode,
      showSticks,
      showEnvelope,
      ramanIntensityMode: spectrumKind === "raman" ? ramanIntensityMode : null,
      ramanLaserNm: spectrumKind === "raman" ? ramanLaserNm : null,
      ramanTemperatureK: spectrumKind === "raman" ? ramanTemperatureK : null,
      ...animationState
    }
  });
  const activeFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const activeScaledFrequency = activeFrequency !== null ? activeFrequency * frequencyScaleFactor : null;
  const activeIr = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol, activeMode?.ir_intensity, activeMode?.intensity);
  const activeRaman = firstNumber(activeMode?.raman_activity, activeMode?.raman_activity_A4_amu, activeMode?.raman_intensity, activeMode?.raman_intensity_A4_amu);
  return (
    <section className="vibration-panel vibration-spectrum-panel wb-panel">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">{spectrumLabel} spectrum</p>
          <h3>{visibleRows.length} visible mode(s), sticks plus envelope</h3>
        </div>
        <span className="quiet-text">{lineShapeLabel(lineShape)} / FWHM {fwhm} cm-1 / shift {formatNumber(frequencyShift, 1, " cm-1")}</span>
      </div>
      <div className="vibration-spectrum-controls">
        <label>
          Signal
          <select aria-label="Signal" value={spectrumKind} onChange={(event) => setSpectrumKind(event.target.value as VibrationSpectrumKind)}>
            <option value="ir">IR</option>
            <option value="raman" disabled={!hasRaman}>Raman</option>
          </select>
        </label>
        {spectrumKind === "raman" && (
          <>
            <label className="vibration-raman-control">
              Raman basis
              <select aria-label="Raman intensity basis" value={ramanIntensityMode} onChange={(event) => setRamanIntensityMode(event.target.value as RamanIntensityMode)}>
                <option value="activity">ORCA activity</option>
                <option value="relative-stokes">Relative Stokes</option>
              </select>
            </label>
            <label className="vibration-raman-control">
              Laser / nm
              <input aria-label="Raman laser wavelength" type="number" min={180} max={2000} step={1} value={ramanLaserNm} onChange={(event) => setRamanLaserNm(clamp(Number(event.target.value) || RAMAN_DEFAULT_LASER_NM, 180, 2000))} />
            </label>
            <label className="vibration-raman-control">
              Temp / K
              <input aria-label="Raman temperature" type="number" min={1} max={1200} step={0.1} value={ramanTemperatureK} onChange={(event) => setRamanTemperatureK(clamp(Number(event.target.value) || RAMAN_DEFAULT_TEMPERATURE_K, 1, 1200))} />
            </label>
          </>
        )}
        <label>
          Convolution
          <select aria-label="Convolution mode" value={lineShape} onChange={(event) => setLineShape(event.target.value as SpectralLineShape)}>
            <option value="gaussian">Gaussian</option>
            <option value="lorentzian">Lorentzian</option>
            <option value="pseudo-voigt">Pseudo-Voigt</option>
          </select>
        </label>
        <label>
          FWHM / cm-1
          <input aria-label="Vibrational FWHM" type="number" min={4} max={120} step={1} value={fwhm} onChange={(event) => setFwhm(clamp(Number(event.target.value) || 18, 4, 120))} />
        </label>
        <label>
          Shift / cm-1
          <input aria-label="Frequency shift" type="number" min={-1000} max={1000} step={1} value={frequencyShift} onChange={(event) => setFrequencyShift(clamp(Number(event.target.value) || 0, -1000, 1000))} />
        </label>
        <label>
          Scale
          <input
            aria-label="Frequency scale factor"
            type="number"
            min={0.5}
            max={1.5}
            step={0.0001}
            value={frequencyScaleFactor}
            onChange={(event) => setFrequencyScaleFactor(clamp(Number(event.target.value) || 1, 0.5, 1.5))}
          />
        </label>
        <label>
          Y axis
          <select aria-label="Vibrational y-axis representation" value={yAxisMode} onChange={(event) => setYAxisMode(event.target.value as VibrationYAxisMode)}>
            <option value="raw">Raw units</option>
            <option value="relative-100">Relative max=100</option>
            <option value="normalized">Normalized 0-1</option>
            <option value="transmittance">%T estimate</option>
          </select>
        </label>
        <label className="vibration-spectrum-toggle">
          <input aria-label="Show vertical sticks" type="checkbox" checked={showSticks} onChange={(event) => setShowSticks(event.target.checked)} />
          <span>Verticals</span>
        </label>
        <label className="vibration-spectrum-toggle">
          <input aria-label="Show envelope" type="checkbox" checked={showEnvelope} onChange={(event) => setShowEnvelope(event.target.checked)} />
          <span>Envelope</span>
        </label>
        <label>
          From
          <input type="number" value={rangeMin ?? ""} step="1" onChange={(event) => setRangeMin(parseOptionalNumberInput(event.target.value))} />
        </label>
        <label>
          To
          <input type="number" value={rangeMax ?? ""} step="1" onChange={(event) => setRangeMax(parseOptionalNumberInput(event.target.value))} />
        </label>
        <button type="button" onClick={() => zoomRange(0.5)}>Zoom in</button>
        <button type="button" onClick={() => zoomRange(2)}>Zoom out</button>
        <button type="button" onClick={() => panRange(-1)}>Pan lower</button>
        <button type="button" onClick={() => panRange(1)}>Pan higher</button>
        <button type="button" onClick={resetRange}>Full range</button>
        <button type="button" onClick={() => downloadSvgElement("vibrationSpectrumPlot", `${exportSlug}.svg`)}>Export SVG</button>
        <button type="button" onClick={() => downloadSvgElementAsPng("vibrationSpectrumPlot", `${exportSlug}.png`)}>Export PNG</button>
        <button type="button" onClick={() => downloadSvgElementAsPng("vibrationSpectrumPlot", `${exportSlug}-publication.png`, 4)}>Export print PNG</button>
        <button type="button" onClick={() => downloadCsv(`${exportSlug}-data.csv`, figureRows, VIBRATION_FIGURE_DATA_COLUMNS)}>Export plot CSV</button>
        <button type="button" onClick={() => downloadFile(`${exportSlug}-figure-package.json`, "application/json", JSON.stringify(vibrationalModel.exportPackage, null, 2))}>Export figure JSON</button>
        <button type="button" onClick={() => downloadFile("orca-vibrational-inspector-package.json", "application/json", JSON.stringify(inspectorPackage, null, 2))}>Export inspector JSON</button>
      </div>
      <RamanAnalysisPanel
        activeRow={spectrumKind === "raman" ? activeRow : null}
        intensityMode={ramanIntensityMode}
        laserNm={ramanLaserNm}
        temperatureK={ramanTemperatureK}
      />
      <svg
        id="vibrationSpectrumPlot"
        className="vibration-spectrum-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${spectrumLabel} vibrational spectrum`}
        data-active-mode={activeRow ? String(activeRow.mode) : ""}
        data-spectrum-kind={spectrumKind}
        data-raman-intensity-mode={spectrumKind === "raman" ? ramanIntensityMode : ""}
        data-convolution={lineShape}
        data-y-axis-mode={yAxisMode}
      >
        <rect x="0" y="0" width={width} height={height} className="chart-bg" />
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const frequency = xMin + fraction * (xMax - xMin);
          return (
            <g key={fraction}>
              <line x1={xScale(frequency)} x2={xScale(frequency)} y1={pad.top} y2={height - pad.bottom} className="grid-line" />
              <text x={xScale(frequency)} y={height - 18} textAnchor="middle" className="axis-label">{frequency.toFixed(0)}</text>
            </g>
          );
        })}
        {vibrationYAxisTicks(maxIntensity).map((intensity) => {
          const y = yScale(intensity);
          return (
            <g key={`y-${intensity}`}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
              <text x={pad.left - 10} y={y + 4} textAnchor="end" className="axis-label">{formatVibrationYAxisTick(intensity, yAxisMode, maxIntensity)}</text>
            </g>
          );
        })}
        {showEnvelope && curvePath && <path d={curvePath} className="vibration-envelope" />}
        {showEnvelope && envelopePeaks.map((peak) => {
          const nearestMode = peak.nearest?.mode ?? null;
          return (
            <circle
              key={`peak-hit-${peak.x.toFixed(2)}-${nearestMode ?? "none"}`}
              className="vibration-envelope-hit"
              cx={xScale(peak.x)}
              cy={yScale(peak.y)}
              r={9}
              onClick={() => {
                if (nearestMode !== null) {
                  onSelect(nearestMode);
                }
              }}
            />
          );
        })}
        {showSticks && displayRows.map((row) => {
          const x = xScale(row.frequency);
          const y = yScale(row.displayIntensity);
          const y0 = yScale(stickBaseline);
          const active = row.mode === activeNumber;
          return (
            <g key={row.mode} className={active ? "vibration-stick active" : "vibration-stick"} onClick={() => onSelect(row.mode)}>
              <line x1={x} x2={x} y1={y0} y2={y} />
              <circle cx={x} cy={y} r={active ? 4 : 2.6} />
              {(active || row.mode === strongest?.mode) && (
                <text x={clamp(x, pad.left + 32, width - pad.right - 32)} y={Math.max(pad.top + 12, y - 10)} textAnchor="middle" className="vibration-mode-label">
                  {row.mode} / {row.frequency.toFixed(0)}
                </text>
              )}
            </g>
          );
        })}
        <text x={width / 2} y={height - 2} textAnchor="middle" className="axis-title">frequency / cm-1</text>
        <text transform={`rotate(-90 18 ${height / 2})`} x={18} y={height / 2} textAnchor="middle" className="axis-title">{yAxisLabel}</text>
      </svg>
      <div className="plot-readout">
        {activeMode
          ? `Mode ${shortValue(activeMode.mode)}: raw ${formatNullableNumber(activeFrequency, 2)} cm-1, scaled ${formatNullableNumber(activeScaledFrequency, 2)} cm-1, plotted ${formatNullableNumber(activeRow?.frequency, 2)} cm-1, IR ${formatNullableNumber(activeIr, 2)} km/mol, Raman ${formatNullableNumber(activeRaman, 3)}, relative Stokes ${formatNullableNumber(activeRow?.ramanRelativeStokesIntensity, 2)}, ${shortValue(activeMode.classification)}. Selected stick is linked to the molecule normal-mode animation.`
          : "Select a stick to inspect its normal-mode displacement vectors."}
      </div>
      <VibrationalBandSummary peaks={envelopePeaks} spectrumKind={spectrumKind} yAxisLabel={yAxisLabel} onSelect={onSelect} />
    </section>
  );
}

function convertVibrationYAxisValue(value: number, maxRawIntensity: number, mode: VibrationYAxisMode) {
  const magnitude = Math.max(0, Math.abs(value));
  const denominator = Math.max(maxRawIntensity, 1e-9);
  if (mode === "relative-100") {
    return (magnitude / denominator) * 100;
  }
  if (mode === "normalized") {
    return magnitude / denominator;
  }
  if (mode === "transmittance") {
    return 100 * Math.pow(10, -magnitude / denominator);
  }
  return value;
}

function VibrationalBandSummary({
  peaks,
  spectrumKind,
  yAxisLabel,
  onSelect
}: {
  peaks: SpectralPeak<VibrationSpectrumRow>[];
  spectrumKind: VibrationSpectrumKind;
  yAxisLabel: string;
  onSelect: (mode: number) => void;
}) {
  if (!peaks.length) {
    return null;
  }
  return (
    <div className="vibration-band-summary" aria-label="Broadened spectrum peak summary">
      <div className="vibration-band-summary-head">
        <strong>{spectrumKind === "raman" ? "Raman" : "IR"} band summary</strong>
        <span>Envelope maxima from the current convolution and cm-1 range.</span>
      </div>
      <div className="vibration-band-summary-list">
        {peaks.slice(0, 5).map((peak, index) => {
          const nearestMode = peak.nearest?.mode ?? null;
          const lead = peak.contributors[0];
          return (
            <button
              type="button"
              className="vibration-band-summary-row"
              key={`${peak.x.toFixed(2)}-${index}`}
              onClick={() => nearestMode !== null && onSelect(nearestMode)}
            >
              <span>{peak.x.toFixed(1)} cm-1</span>
              <strong>Mode {nearestMode ?? "N/A"}</strong>
              <small>{formatNumber(Math.abs(peak.y), 2, "")} {yAxisLabel}; lead {lead ? `${lead.point.label} ${formatNumber(lead.fraction * 100, 0, "%")}` : "N/A"}</small>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function vibrationYAxisMax(mode: VibrationYAxisMode, rows: VibrationSpectrumRow[], curve: SpectralCurvePoint[]) {
  if (mode === "transmittance") {
    return 100;
  }
  return Math.max(...rows.map((row) => Math.abs(row.displayIntensity)), ...curve.map((point) => Math.abs(point.y)), mode === "normalized" ? 1 : 1);
}

function vibrationYAxisBaseline(mode: VibrationYAxisMode) {
  return mode === "transmittance" ? 100 : 0;
}

function vibrationYAxisTicks(maxIntensity: number) {
  return [0, 0.25, 0.5, 0.75, 1].map((fraction) => fraction * maxIntensity);
}

function formatVibrationYAxisTick(value: number, mode: VibrationYAxisMode, maxIntensity: number) {
  if (mode === "normalized") {
    return value.toFixed(2);
  }
  if (mode === "relative-100" || mode === "transmittance") {
    return value.toFixed(0);
  }
  return value.toFixed(maxIntensity >= 10 ? 0 : 2);
}

function vibrationYAxisLabel(
  spectrumKind: VibrationSpectrumKind,
  ramanIntensityMode: RamanIntensityMode,
  yAxisMode: VibrationYAxisMode
) {
  if (yAxisMode === "relative-100") {
    return "relative intensity / max=100";
  }
  if (yAxisMode === "normalized") {
    return "normalized intensity / max=1";
  }
  if (yAxisMode === "transmittance") {
    return "estimated transmittance / %T";
  }
  if (spectrumKind === "raman") {
    return ramanIntensityMode === "relative-stokes" ? "relative Stokes intensity / max=100" : "Raman activity / A^4 amu^-1";
  }
  return "IR intensity / km mol-1";
}

function lineShapeLabel(lineShape: SpectralLineShape) {
  if (lineShape === "pseudo-voigt") {
    return "Pseudo-Voigt";
  }
  return lineShape[0].toUpperCase() + lineShape.slice(1);
}

function RamanAnalysisPanel({
  activeRow,
  intensityMode,
  laserNm,
  temperatureK
}: {
  activeRow: VibrationSpectrumRow | null;
  intensityMode: RamanIntensityMode;
  laserNm: number;
  temperatureK: number;
}) {
  if (!activeRow || activeRow.ramanActivity === null) {
    return null;
  }
  const invalidStokes = activeRow.ramanRawStokesIntensity === null;
  return (
    <div className="vibration-raman-panel" aria-label="Raman intensity analysis">
      <div className="vibration-raman-panel-head">
        <strong>Raman intensity analysis</strong>
        <span>{intensityMode === "relative-stokes" ? "plotting derived relative Stokes intensity" : "plotting ORCA Raman activity"}</span>
      </div>
      <div className="vibration-raman-grid">
        <article className="vibration-raman-card">
          <span>Activity S_i</span>
          <strong>{formatNullableNumber(activeRow.ramanActivity, 3)}</strong>
          <small>A^4 amu^-1 from the parsed Raman channel.</small>
        </article>
        <article className="vibration-raman-card">
          <span>Laser line</span>
          <strong>{formatNumber(laserNm, 1, " nm")}</strong>
          <small>nu0 {formatNullableNumber(activeRow.ramanLaserWavenumberCm1, 1)} cm-1.</small>
        </article>
        <article className="vibration-raman-card">
          <span>Stokes term</span>
          <strong>{formatNullableNumber(activeRow.ramanScatteredWavenumberCm1, 1)} cm-1</strong>
          <small>{invalidStokes ? "Laser line must exceed the vibrational shift." : "Uses (nu0 - nui)^4 / nui."}</small>
        </article>
        <article className="vibration-raman-card">
          <span>Thermal factor</span>
          <strong>{formatNullableNumber(activeRow.ramanThermalFactor, 4)}</strong>
          <small>T {formatNumber(temperatureK, 1, " K")}; Bose population correction.</small>
        </article>
        <article className="vibration-raman-card emphasis">
          <span>Relative Stokes</span>
          <strong>{formatNullableNumber(activeRow.ramanRelativeStokesIntensity, 2)}</strong>
          <small>Normalized to the strongest derived Raman line = 100.</small>
        </article>
      </div>
      <p>{RAMAN_STOKES_EQUATION}. This is a viewer-side relative intensity estimate; activity and experimental intensity are not interchangeable.</p>
    </div>
  );
}

function ramanLaserWavenumberCm1(laserNm: number) {
  if (!Number.isFinite(laserNm) || laserNm <= 0) {
    return null;
  }
  return 1e7 / laserNm;
}

function buildRamanDerivedMetrics(
  ramanActivity: number | null,
  frequencyCm1: number,
  laserNm: number,
  temperatureK: number
) {
  const laserWavenumberCm1 = ramanLaserWavenumberCm1(laserNm);
  if (
    ramanActivity === null ||
    laserWavenumberCm1 === null ||
    !Number.isFinite(frequencyCm1) ||
    !Number.isFinite(temperatureK) ||
    frequencyCm1 <= 0 ||
    temperatureK <= 0
  ) {
    return {
      laserWavenumberCm1,
      scatteredWavenumberCm1: null,
      frequencyFactor: null,
      thermalFactor: null,
      rawStokesIntensity: null
    };
  }
  const scatteredWavenumberCm1 = laserWavenumberCm1 - frequencyCm1;
  if (scatteredWavenumberCm1 <= 0) {
    return {
      laserWavenumberCm1,
      scatteredWavenumberCm1,
      frequencyFactor: null,
      thermalFactor: null,
      rawStokesIntensity: null
    };
  }
  const thermalDenominator = 1 - Math.exp(-(HC_OVER_K_CM_K * frequencyCm1) / temperatureK);
  if (thermalDenominator <= 0) {
    return {
      laserWavenumberCm1,
      scatteredWavenumberCm1,
      frequencyFactor: null,
      thermalFactor: null,
      rawStokesIntensity: null
    };
  }
  const frequencyFactor = (scatteredWavenumberCm1 ** 4) / frequencyCm1;
  const thermalFactor = 1 / thermalDenominator;
  return {
    laserWavenumberCm1,
    scatteredWavenumberCm1,
    frequencyFactor,
    thermalFactor,
    rawStokesIntensity: ramanActivity * frequencyFactor * thermalFactor
  };
}

function buildVibrationalSpectraModel({
  spectrumKind,
  visibleRows,
  curve,
  figureRows,
  fwhm,
  lineShape,
  rangeMin,
  rangeMax,
  frequencyScaleFactor,
  frequencyShift,
  yAxisMode,
  showSticks,
  showEnvelope,
  ramanIntensityMode,
  ramanLaserNm,
  ramanTemperatureK
}: {
  spectrumKind: VibrationSpectrumKind;
  visibleRows: VibrationSpectrumRow[];
  curve: SpectralCurvePoint[];
  figureRows: Record<string, unknown>[];
  fwhm: number;
  lineShape: SpectralLineShape;
  rangeMin: number;
  rangeMax: number;
  frequencyScaleFactor: number;
  frequencyShift: number;
  yAxisMode: VibrationYAxisMode;
  showSticks: boolean;
  showEnvelope: boolean;
  ramanIntensityMode: RamanIntensityMode;
  ramanLaserNm: number;
  ramanTemperatureK: number;
}): VibrationalSpectraModel {
  return {
    family: "vibrational",
    spectrumKind,
    sticks: {
      key: `${spectrumKind}-sticks`,
      label: spectrumKind === "raman" ? "Raman mode sticks" : "IR mode sticks",
      points: visibleRows
    },
    envelope: {
      key: `${spectrumKind}-envelope`,
      label: "Broadened harmonic envelope",
      curve
    },
    exportPackage: {
      schema: "orca-workbench/vibration-spectrum-figure-package.v1",
      family: "vibrational",
      controls: {
        spectrum: spectrumKind,
        rangeMinCm1: rangeMin,
        rangeMaxCm1: rangeMax,
        fwhmCm1: fwhm,
        convolutionMode: lineShape,
        frequencyScaleFactor,
        frequencyShiftCm1: frequencyShift,
        yAxisMode,
        showVerticalSticks: showSticks,
        showEnvelope,
        ramanIntensityMode: spectrumKind === "raman" ? ramanIntensityMode : null,
        ramanLaserNm: spectrumKind === "raman" ? ramanLaserNm : null,
        ramanTemperatureK: spectrumKind === "raman" ? ramanTemperatureK : null,
        ramanStokesEquation: spectrumKind === "raman" ? RAMAN_STOKES_EQUATION : null,
        visibleModes: visibleRows.length
      },
      data: figureRows
    }
  };
}

function buildVibrationFigureDataRows(
  sticks: VibrationSpectrumRow[],
  curve: SpectralCurvePoint[],
  spectrumKind: VibrationSpectrumKind,
  fwhm: number,
  rangeMin: number,
  rangeMax: number,
  frequencyScaleFactor: number,
  frequencyShift: number,
  lineShape: SpectralLineShape,
  yAxisMode: VibrationYAxisMode,
  ramanIntensityMode: RamanIntensityMode,
  ramanLaserNm: number,
  ramanTemperatureK: number
): Record<string, unknown>[] {
  return [
    ...sticks.map((row, index) => ({
      series: "stick",
      spectrum: spectrumKind,
      point_index: index + 1,
      mode: row.mode,
      raw_frequency_cm_1: row.rawFrequency,
      scaled_frequency_cm_1: row.scaledFrequency,
      frequency_cm_1: row.frequency,
      frequency_shift_cm_1: frequencyShift,
      frequency_scale_factor: frequencyScaleFactor,
      convolution: lineShape,
      intensity: row.intensity,
      display_intensity: row.displayIntensity,
      y_axis_mode: yAxisMode,
      ir_intensity_km_mol: row.irIntensity,
      raman_activity: row.ramanActivity,
      raman_intensity_mode: spectrumKind === "raman" ? ramanIntensityMode : null,
      raman_relative_stokes_intensity: row.ramanRelativeStokesIntensity,
      raman_raw_stokes_intensity: row.ramanRawStokesIntensity,
      raman_laser_nm: spectrumKind === "raman" ? ramanLaserNm : null,
      raman_laser_wavenumber_cm_1: row.ramanLaserWavenumberCm1,
      raman_scattered_wavenumber_cm_1: row.ramanScatteredWavenumberCm1,
      raman_frequency_factor: row.ramanFrequencyFactor,
      raman_thermal_factor: row.ramanThermalFactor,
      raman_temperature_K: spectrumKind === "raman" ? ramanTemperatureK : null,
      classification: row.classification,
      fwhm_cm_1: fwhm,
      range_min_cm_1: rangeMin,
      range_max_cm_1: rangeMax
    })),
    ...curve.map((point, index) => ({
      series: "envelope",
      spectrum: spectrumKind,
      point_index: index + 1,
      frequency_cm_1: point.x,
      frequency_shift_cm_1: frequencyShift,
      frequency_scale_factor: frequencyScaleFactor,
      convolution: lineShape,
      intensity: point.y,
      display_intensity: point.y,
      y_axis_mode: yAxisMode,
      raman_intensity_mode: spectrumKind === "raman" ? ramanIntensityMode : null,
      raman_laser_nm: spectrumKind === "raman" ? ramanLaserNm : null,
      raman_temperature_K: spectrumKind === "raman" ? ramanTemperatureK : null,
      fwhm_cm_1: fwhm,
      range_min_cm_1: rangeMin,
      range_max_cm_1: rangeMax
    }))
  ];
}

function VibrationalMoleculeModePanel({
  geometryTables,
  geometrySource,
  onGeometrySourceChange,
  modes,
  atoms,
  bonds,
  mode,
  activeModeNumber,
  setActiveModeNumber,
  modeDisplacements,
  amplitude,
  setAmplitude,
  vectorScale,
  setVectorScale,
  animationSpeed,
  setAnimationSpeed,
  showVectors,
  setShowVectors,
  modeAnimationEnabled,
  setModeAnimationEnabled,
  animateModeBonds,
  setAnimateModeBonds,
  projection,
  showLabels,
  onProjectionChange,
  onShowLabelsChange
}: {
  geometryTables: TableDataset[];
  geometrySource: ReturnType<typeof resolveVibrationGeometrySource>;
  onGeometrySourceChange: (id: string) => void;
  modes: Record<string, unknown>[];
  atoms: GeometryAtom[];
  bonds: GeometryBond[];
  mode: Record<string, unknown> | null;
  activeModeNumber: number;
  setActiveModeNumber: (mode: number) => void;
  modeDisplacements: MoleculeModeDisplacement[];
  amplitude: number;
  setAmplitude: (value: number) => void;
  vectorScale: number;
  setVectorScale: (value: number) => void;
  animationSpeed: number;
  setAnimationSpeed: (value: number) => void;
  showVectors: boolean;
  setShowVectors: (value: boolean) => void;
  modeAnimationEnabled: boolean;
  setModeAnimationEnabled: (value: boolean) => void;
  animateModeBonds: boolean;
  setAnimateModeBonds: (value: boolean) => void;
  projection: MoleculeProjection;
  showLabels: boolean;
  onProjectionChange: (projection: MoleculeProjection) => void;
  onShowLabelsChange: (show: boolean) => void;
}) {
  const activeModeLabel = shortValue(mode?.mode ?? "N/A");
  const rawFrequency = firstNumber(mode?.["frequency_cm-1"], mode?.frequency_cm_1, mode?.frequency);
  const irIntensity = firstNumber(mode?.ir_intensity_km_mol, mode?.intensity_km_mol, mode?.ir_intensity, mode?.intensity);
  const ramanActivity = firstNumber(mode?.raman_activity, mode?.raman_activity_A4_amu, mode?.raman_intensity, mode?.raman_intensity_A4_amu);
  const [viewerResetKey, setViewerResetKey] = useState(0);
  const hasDisplacements = modeDisplacements.length > 0;
  const resetModeView = () => {
    onProjectionChange("free");
    onShowLabelsChange(false);
    setAmplitude(0.4);
    setVectorScale(3);
    setAnimationSpeed(0.9);
    setShowVectors(true);
    setAnimateModeBonds(true);
    setModeAnimationEnabled(true);
    setViewerResetKey((key) => key + 1);
  };
  return (
    <section className="vibration-mode-panel vibration-molecule-mode-panel wb-panel" data-active-mode={activeModeLabel}>
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Molecule-coupled normal mode</p>
          <h3>Mode {activeModeLabel} in the shared molecular viewer</h3>
        </div>
        <span className="quiet-text">linked from selected spectrum stick / {formatNullableNumber(mode?.max_displacement, 4)} max vector</span>
      </div>
      <div className="scientific-toolbar">
        <label>Geometry source<select aria-label="Vibration geometry source" value={geometrySource.table?.id ?? ""} onChange={event => onGeometrySourceChange(event.target.value)}>
          {!geometrySource.table && <option value="">Select geometry</option>}
          {geometryTables.map(table => <option key={table.id} value={table.id}>{table.title} — {table.path}</option>)}
        </select></label>
        <span className="quiet-text">Frequency source: final parsed frequency result</span>
      </div>
      <p className="quiet-text scientific-context" data-geometry-association={geometrySource.association}>{geometrySource.detail}</p>
      {atoms.length && mode ? (
        <>
          <MoleculeViewer
            key={`${geometrySource.table?.id ?? "no-geometry"}-${viewerResetKey}`}
            job={null}
            atoms={atoms}
            bonds={bonds}
            projection={projection}
            showLabels={showLabels}
            dipole={null}
            properties={null}
            modeDisplacements={modeDisplacements}
            modeVectorScale={vectorScale}
            modeAnimationScale={amplitude}
            modeAnimationSpeed={animationSpeed}
            modeAnimationEnabled={modeAnimationEnabled && hasDisplacements}
            modeAnimateBonds={animateModeBonds}
            showModeVectors={showVectors}
            modeLabel={`Mode ${activeModeLabel}`}
            controlsVariant="hidden"
            sceneVariant="compact"
            initialShowBondOrderLabels={false}
            onProjectionChange={onProjectionChange}
            onShowLabelsChange={onShowLabelsChange}
          />
          <div className="vibration-molecule-animation-controls" aria-label="Normal-mode animation controls">
            <label className="vibration-mode-picker">
              <span>Mode</span>
              <select aria-label="Vibrational normal mode" value={String(activeModeNumber)} onChange={(event) => setActiveModeNumber(Number(event.target.value))}>
                {modes.map((item) => (
                  <option key={shortValue(item.mode)} value={String(toNumber(item.mode) ?? 0)}>
                    {vibrationModeOption(item)}
                  </option>
                ))}
              </select>
            </label>
            <div className="vibration-mode-readout-mini">
              <strong>{formatNullableNumber(rawFrequency, 1)} cm-1</strong>
              <span>IR {formatNullableNumber(irIntensity, 2)} km/mol</span>
              <span>Raman {formatNullableNumber(ramanActivity, 3)}</span>
            </div>
            <button
              type="button"
              className={modeAnimationEnabled ? "active" : ""}
              aria-pressed={modeAnimationEnabled}
              disabled={!hasDisplacements}
              onClick={() => setModeAnimationEnabled(!modeAnimationEnabled)}
            >
              {modeAnimationEnabled ? "Pause" : "Play"}
            </button>
            <button type="button" onClick={() => setViewerResetKey((key) => key + 1)}>Fit molecule</button>
            <button type="button" onClick={resetModeView}>Reset view</button>
            <label>
              <span>Amplitude</span>
              <input
                aria-label="Normal-mode animation amplitude"
                type="range"
                min={0.1}
                max={1.2}
                step={0.05}
                value={amplitude}
                onChange={(event) => setAmplitude(clamp(Number(event.target.value) || 0.4, 0.1, 1.2))}
              />
              <strong>{formatNumber(amplitude, 2, "x")}</strong>
            </label>
            <label>
              <span>Vector scale</span>
              <input
                aria-label="Normal-mode vector scale"
                type="range"
                min={0.35}
                max={5}
                step={0.05}
                value={vectorScale}
                onChange={(event) => setVectorScale(clamp(Number(event.target.value) || 3, 0.35, 5))}
              />
              <strong>{formatNumber(vectorScale, 2, "x")}</strong>
            </label>
            <label>
              <span>Speed</span>
              <input
                aria-label="Normal-mode animation speed"
                type="range"
                min={0.25}
                max={2}
                step={0.05}
                value={animationSpeed}
                onChange={(event) => setAnimationSpeed(clamp(Number(event.target.value) || 0.85, 0.25, 2))}
              />
              <strong>{formatNumber(animationSpeed, 2, "x")}</strong>
            </label>
            <label>
              <span>View</span>
              <select aria-label="Vibrational molecule projection" value={projection} onChange={(event) => onProjectionChange(event.target.value as MoleculeProjection)}>
                <option value="free">free rotation</option>
                <option value="iso">isometric</option>
                <option value="xy">xy</option>
                <option value="xz">xz</option>
                <option value="yz">yz</option>
              </select>
            </label>
            <label className="vibration-animation-toggle">
              <input aria-label="Show normal-mode vectors" type="checkbox" checked={showVectors} disabled={!hasDisplacements} onChange={(event) => setShowVectors(event.target.checked)} />
              <span>Vectors</span>
            </label>
            <label className="vibration-animation-toggle">
              <input aria-label="Show vibrational molecule labels" type="checkbox" checked={showLabels} onChange={(event) => onShowLabelsChange(event.target.checked)} />
              <span>Labels</span>
            </label>
            <label className="vibration-animation-toggle">
              <input aria-label="Animate bond endpoints" type="checkbox" checked={animateModeBonds} disabled={!hasDisplacements} onChange={(event) => setAnimateModeBonds(event.target.checked)} />
              <span>Bonds</span>
            </label>
          </div>
        </>
      ) : (
        <div className="empty-state small">No geometry/mode pair is available for normal-mode visualization.</div>
      )}
      <div className="plot-readout">
        {hasDisplacements ? `${modeDisplacements.length} complete reported displacement vector(s); amplitude, vector scale, and speed are display settings.` : "No complete displacement vectors are available for this mode. The geometry is shown without mode animation."}
      </div>
    </section>
  );
}

function buildModeDisplacements(mode: Record<string, unknown> | null): MoleculeModeDisplacement[] {
  return mode ? buildVibrationDisplacementData(mode, []).flatMap(row =>
    row.atom_row !== null && row.dx !== null && row.dy !== null && row.dz !== null
      ? [{ atomRow: row.atom_row, dx: row.dx, dy: row.dy, dz: row.dz, magnitude: row.magnitude }]
      : []) : [];
}

function VibrationalModeInspectorPanel({
  geometryConfirmed,
  geometryContext,
  atoms,
  mode,
  modes,
  vibrations,
  frequencyScaleFactor,
  frequencyShift,
  ramanLaserNm,
  ramanTemperatureK
}: {
  geometryConfirmed: boolean;
  geometryContext: Record<string, unknown>;
  atoms: GeometryAtom[];
  mode: Record<string, unknown> | null;
  modes: Record<string, unknown>[];
  vibrations: Record<string, unknown>;
  frequencyScaleFactor: number;
  frequencyShift: number;
  ramanLaserNm: number;
  ramanTemperatureK: number;
}) {
  if (!mode) {
    return null;
  }
  const modeNumber = toNumber(mode.mode);
  const rows = buildVibrationModeInspectorRows(mode, atoms, vibrations, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK, geometryConfirmed);
  const contributions = buildVibrationModeContributions(mode, atoms, 8);
  const displacementRows = buildVibrationModeDisplacementRows(mode, atoms);
  const selectedModeRows = buildSelectedModeCsvRows(mode, atoms, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK, modes);
  const selectedModePayload = { ...buildSelectedModeExportPayload(mode, atoms, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK, modes), context: geometryContext };
  const allModeRows = buildAllVibrationModeRows(modes, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK);
  const modeSlug = modeNumber !== null ? `mode-${modeNumber}` : "selected-mode";
  return (
    <section className="vibration-panel vibration-mode-inspector-panel wb-panel" data-selected-mode={shortValue(mode.mode)}>
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Mode Inspector</p>
          <h3>Mode {shortValue(mode.mode)} facts and atom displacements</h3>
        </div>
        <div className="vibration-export-strip">
          <button type="button" onClick={() => downloadFile(`orca-vibration-${modeSlug}.json`, "application/json", JSON.stringify(selectedModePayload, null, 2))}>Export selected JSON</button>
          <button type="button" onClick={() => downloadCsv(`orca-vibration-${modeSlug}.csv`, selectedModeRows, VIBRATION_SELECTED_MODE_COLUMNS)}>Export selected CSV</button>
          <button type="button" onClick={() => downloadCsv(`orca-vibration-${modeSlug}-displacements.csv`, displacementRows, VIBRATION_DISPLACEMENT_COLUMNS)}>Export displacement CSV</button>
          <button type="button" onClick={() => downloadCsv("orca-vibration-all-modes.csv", allModeRows, VIBRATION_ALL_MODES_COLUMNS)}>Export all modes CSV</button>
        </div>
      </div>
      <div className="vibration-mode-inspector-grid" aria-label="Selected vibrational mode facts">
        {rows.map((row) => (
          <article className={`vibration-mode-inspector-row ${row.tone}`} key={row.key}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
      <div className="vibration-mode-contribution-list" aria-label="Displacement contribution by atom">
        {contributions.length > 0 && <span className="quiet-text">Leading {contributions.length} atoms by squared displacement; all reported vectors are in the table below.</span>}
        {contributions.length ? contributions.map((item) => (
          <div className="vibration-mode-contribution-row" key={item.key}>
            <span>{item.atomLabel}</span>
            <strong>{formatNumber(item.share * 100, 1, "%")}</strong>
            <i aria-hidden="true"><b style={{ width: `${Math.max(3, item.share * 100).toFixed(1)}%` }} /></i>
            <small>{formatNumber(item.magnitude, 4, "")}; {item.vector}</small>
          </div>
        )) : (
          <div className="empty-state small">No atom-level displacement contribution was parsed for this mode.</div>
        )}
      </div>
      {displacementRows.length ? (
        <div className="vibration-displacement-table" aria-label="Atom displacement table">
          <TablePreview key={`displacements-${modeSlug}`} table={{ id: `vibration-${modeSlug}-displacements`, title: `Mode ${modeNumber ?? "selected"} atom displacements`, propertyKey: "vibrations", path: `vibrations.modes.${modeNumber ?? "selected"}.displacements`, rows: displacementRows, columns: VIBRATION_DISPLACEMENT_COLUMNS }} maxRows={18} defaultColumns={["atom_label", "dx", "dy", "dz", "magnitude", "share", "geometry_mapping"]} />
          <p className="quiet-text">Share is the fraction of the complete reported squared displacement norm, not an atomic population. Missing components remain unavailable.</p>
        </div>
      ) : null}
    </section>
  );
}

function VibrationalThermochemistryPanel({
  thermo,
  vibrations,
  geometryContext
}: {
  thermo: Record<string, unknown>;
  vibrations: Record<string, unknown>;
  geometryContext: Record<string, unknown>;
}) {
  const rows = buildThermochemistryRows(thermo);
  const cardRows = rows.filter((row) => row.category !== "entropy-component" && row.category !== "partition-function").slice(0, 10);
  if (!rows.length) {
    return null;
  }
  const payload = {
    schema: "orca-workbench/vibration-thermochemistry.v1",
    context: geometryContext,
    raw: thermo,
    stationaryPoint: {
      imaginaryModes: getArray(vibrations.imaginary_modes).length,
      nearZeroModes: getArray(vibrations.near_zero_modes).length,
      nModes: firstNumber(vibrations.n_modes),
      nVibrations: firstNumber(vibrations.n_vibrations)
    },
    rows
  };
  return (
    <section className="vibration-panel vibration-thermo-panel wb-panel" aria-label="Vibrational thermochemistry">
      <div className="panel-headline compact">
        <div>
          <p className="eyebrow">Thermochemistry</p>
          <h3>Frequency-job totals, corrections, and assumptions</h3>
        </div>
        <div className="vibration-export-strip">
          <button type="button" onClick={() => downloadCsv("orca-vibration-thermochemistry.csv", rows, VIBRATION_THERMO_COLUMNS)}>Export thermo CSV</button>
          <button type="button" onClick={() => downloadFile("orca-vibration-thermochemistry.json", "application/json", JSON.stringify(payload, null, 2))}>Export thermo JSON</button>
        </div>
      </div>
      <div className="vibration-thermo-grid">
        {cardRows.map((row) => (
          <article className="vibration-thermo-card" key={String(row.key)}>
            <span>{row.label}</span>
            <strong>{row.display}</strong>
            <small>{row.category}</small>
          </article>
        ))}
      </div>
      <div className="vibration-thermo-table" aria-label="Thermochemistry table">
        <TablePreview table={{ id: "vibration-thermochemistry", title: "Thermochemistry terms", propertyKey: "vibrations", path: "vibrations.thermochemistry", rows, columns: VIBRATION_THERMO_COLUMNS }} maxRows={16} defaultColumns={["label", "value", "unit", "category"]} />
      </div>
    </section>
  );
}

function buildThermochemistryRows(thermo: Record<string, unknown>): ThermochemistryRow[] {
  const rows: ThermochemistryRow[] = [];
  const seen = new Set<string>();
  const add = (key: string, label: string, category: string, fallbackUnit = "") => {
    if (seen.has(key) || !(key in thermo)) {
      return;
    }
    const value = thermo[key];
    if (Array.isArray(value) || isPlainObject(value) && !("value" in value)) {
      return;
    }
    const numeric = isPlainObject(value) ? toNumber(value.value) : toNumber(value);
    const unit = isPlainObject(value) && typeof value.unit === "string" ? value.unit : fallbackUnit.trim();
    rows.push({
      category,
      key,
      label,
      value: numeric ?? shortValue(value),
      unit,
      display: numeric !== null ? formatThermoValue(value, fallbackUnit ? ` ${fallbackUnit.trim()}` : "") : shortValue(value)
    });
    seen.add(key);
  };
  [
    ["temperature_K", "Temperature", "conditions", "K"],
    ["temperature", "Temperature", "conditions", "K"],
    ["pressure", "Pressure", "conditions", ""],
    ["scale_factor", "Scale factor", "conditions", ""],
    ["quasi_rrho", "Quasi-RRHO", "conditions", ""],
    ["cut_off_frequency", "Cutoff frequency", "conditions", "cm-1"],
    ["qrrho_reference_frequency", "Quasi-RRHO reference", "conditions", "cm-1"],
    ["zero_point_energy_kcal_mol", "ZPE", "correction", "kcal/mol"],
    ["zero_point_energy_Eh", "ZPE", "correction", "Eh"],
    ["thermal_correction_to_energy_kcal_mol", "Thermal correction to E", "correction", "kcal/mol"],
    ["total_thermal_correction_kcal_mol", "Thermal correction", "correction", "kcal/mol"],
    ["total_correction_kcal_mol", "Total correction", "correction", "kcal/mol"],
    ["thermal_enthalpy_correction_kcal_mol", "Thermal correction to H", "correction", "kcal/mol"],
    ["thermal_free_energy_correction_kcal_mol", "Thermal correction to G", "correction", "kcal/mol"],
    ["electronic_energy_Eh", "Electronic energy", "total", "Eh"],
    ["total_enthalpy_Eh", "Total enthalpy", "total", "Eh"],
    ["final_gibbs_free_energy_Eh", "Gibbs free energy", "total", "Eh"],
    ["g_eel_Eh", "Gibbs free energy", "total", "Eh"],
    ["total_entropy_cal_mol_k", "Total entropy", "entropy-component", "cal/mol/K"],
    ["electronic_entropy_cal_mol_k", "Electronic entropy", "entropy-component", "cal/mol/K"],
    ["translational_entropy_cal_mol_k", "Translational entropy", "entropy-component", "cal/mol/K"],
    ["rotational_entropy_cal_mol_k", "Rotational entropy", "entropy-component", "cal/mol/K"],
    ["vibrational_entropy_cal_mol_k", "Vibrational entropy", "entropy-component", "cal/mol/K"],
    ["heat_capacity_cal_mol_k", "Heat capacity", "heat-capacity", "cal/mol/K"],
    ["cv_cal_mol_k", "Cv", "heat-capacity", "cal/mol/K"],
    ["cp_cal_mol_k", "Cp", "heat-capacity", "cal/mol/K"],
    ["electronic_partition_function", "Electronic partition function", "partition-function", ""],
    ["translational_partition_function", "Translational partition function", "partition-function", ""],
    ["rotational_partition_function", "Rotational partition function", "partition-function", ""],
    ["vibrational_partition_function", "Vibrational partition function", "partition-function", ""]
  ].forEach(([key, label, category, unit]) => add(key, label, category, unit));
  for (const term of flattenVibrationThermochemistry(thermo)) {
    const key = String(term.key);
    if (seen.has(key)) {
      continue;
    }
    const lower = key.toLowerCase();
    const category = lower.includes("entropy")
      ? "entropy-component"
      : lower.includes("partition")
        ? "partition-function"
        : lower.includes("heat") || lower.includes("capacity")
          ? "heat-capacity"
          : lower.includes("correction") || lower.includes("zpe") || lower.includes("zero_point")
            ? "correction"
            : lower.includes("energy") || lower.includes("enthalpy") || lower.includes("gibbs")
              ? "total"
              : "conditions";
    const label = key.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
    const unit = typeof term.unit === "string" && term.unit ? term.unit : inferThermoUnit(key);
    const value = term.value;
    rows.push({ category, key, label, value, unit, display: value === null ? "not reported" : `${typeof value === "object" ? JSON.stringify(value) : String(value)}${unit ? ` ${unit}` : ""}` });
    seen.add(key);
  }
  return rows;
}

function inferThermoUnit(key: string) {
  const lower = key.toLowerCase();
  if (lower.endsWith("_eh") || lower.includes("hartree")) {
    return "Eh";
  }
  if (lower.includes("kcal_mol_k")) {
    return "kcal/mol/K";
  }
  if (lower.includes("kj_mol_k")) {
    return "kJ/mol/K";
  }
  if (lower.includes("cal_mol_k")) {
    return "cal/mol/K";
  }
  if (lower.includes("j_mol_k")) return "J/mol/K";
  if (lower.includes("kcal_mol")) return "kcal/mol";
  if (lower.includes("kj_mol")) return "kJ/mol";
  if (lower.endsWith("temperature_k")) {
    return "K";
  }
  if (lower.endsWith("_cm_1") || lower.endsWith("_cm-1")) {
    return "cm-1";
  }
  if (lower.endsWith("_atm")) return "atm";
  if (lower.endsWith("_bar")) return "bar";
  if (lower.endsWith("_pa")) return "Pa";
  return "";
}

function strongestVibrationalMode(modes: Record<string, unknown>[]) {
  return modes
    .filter((mode) => toNumber(mode.mode) !== null)
    .slice()
    .sort((a, b) => (firstNumber(b.ir_intensity_km_mol, 0) ?? 0) - (firstNumber(a.ir_intensity_km_mol, 0) ?? 0))[0] ?? null;
}

function buildVibrationModeInspectorRows(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[],
  vibrations: Record<string, unknown>,
  frequencyScaleFactor: number,
  frequencyShift: number,
  ramanLaserNm: number,
  ramanTemperatureK: number,
  geometryConfirmed = false
): VibrationGateRow[] {
  const modeNumber = toNumber(mode.mode);
  const classification = vibrationModeClass(mode);
  const rawFrequency = vibrationModeFrequency(mode);
  const scaledFrequency = rawFrequency !== null ? rawFrequency * frequencyScaleFactor : null;
  const shiftedFrequency = scaledFrequency !== null ? scaledFrequency + frequencyShift : null;
  const irIntensity = vibrationModeIrIntensity(mode);
  const ramanActivity = vibrationModeRamanActivity(mode);
  const ramanRelative = vibrationModeRelativeRaman(mode, getArray(vibrations.modes).filter(isPlainObject), frequencyScaleFactor, ramanLaserNm, ramanTemperatureK);
  const reducedMass = vibrationModeReducedMass(mode);
  const forceConstant = vibrationModeForceConstant(mode);
  const displacementRows = buildVibrationModeDisplacementRows(mode, atoms);
  const displacementNorm = vibrationModeDisplacementNorm(displacementRows);
  const maxDisplacement = Math.max(...displacementRows.map((row) => toNumber(row.magnitude) ?? 0), 0) || firstNumber(mode.max_displacement);
  const strongestAtoms = buildVibrationModeContributions(mode, atoms, 4);
  const assignment = vibrationAssignmentEvidence(mode, atoms, geometryConfirmed);
  return [
    {
      key: "classification",
      label: "Classification",
      value: `${classification.label}${modeNumber !== null ? ` / mode ${modeNumber}` : ""}`,
      detail: classification.detail,
      tone: classification.tone
    },
    {
      key: "frequency",
      label: "Frequency",
      value: `${formatNullableNumber(rawFrequency, 2)} -> ${formatNullableNumber(shiftedFrequency, 2)} cm-1`,
      detail: `Raw ORCA ${formatNullableNumber(rawFrequency, 2)} cm-1; scale ${formatNumber(frequencyScaleFactor, 4, "")}; shift ${formatNumber(frequencyShift, 1, " cm-1")}; scaled ${formatNullableNumber(scaledFrequency, 2)} cm-1.`,
      tone: rawFrequency !== null ? "good" : "muted"
    },
    {
      key: "ir",
      label: "IR intensity",
      value: irIntensity !== null ? formatNumber(irIntensity, 2, " km/mol") : "not printed",
      detail: "Plotted as the IR stick height before display normalization or transmittance transform.",
      tone: irIntensity !== null ? "good" : "muted"
    },
    {
      key: "raman",
      label: "Raman channel",
      value: ramanActivity !== null ? formatNumber(ramanActivity, 3, "") : "not printed",
      detail: ramanActivity !== null
        ? `Activity is separate from derived relative Stokes intensity ${formatNullableNumber(ramanRelative, 2)} at ${formatNumber(ramanLaserNm, 1, " nm")} and ${formatNumber(ramanTemperatureK, 1, " K")}.`
        : "No Raman activity row was parsed for this mode.",
      tone: ramanActivity !== null ? "good" : "muted"
    },
    {
      key: "reduced-mass",
      label: "Reduced mass",
      value: reducedMass !== null ? formatNumber(reducedMass, 4, " amu") : "not printed",
      detail: "Shown when ORCA exposes mode reduced mass in the structured payload.",
      tone: reducedMass !== null ? "good" : "muted"
    },
    {
      key: "force-constant",
      label: "Force constant",
      value: forceConstant !== null ? formatNumber(forceConstant, 4, "") : "not printed",
      detail: "Shown separately from frequency because force constants, masses, and displacements answer different questions.",
      tone: forceConstant !== null ? "good" : "muted"
    },
    {
      key: "displacement-norm",
      label: "Displacement norm",
      value: `${formatNullableNumber(displacementNorm, 4)} / max ${formatNullableNumber(maxDisplacement, 4)}`,
      detail: `${displacementRows.length} reported vector row(s); ${assignment.completeMapping ? "complete index mapping to selected geometry" : "geometry mapping incomplete or unavailable"}. Display amplitude does not change these values.`,
      tone: assignment.completeMapping ? "good" : "muted"
    },
    {
      key: "strongest-atoms",
      label: "Strongest atoms",
      value: strongestAtoms.length ? strongestAtoms.map((item) => item.atomLabel).join(", ") : "not resolved",
      detail: strongestAtoms.length
        ? strongestAtoms.map((item) => `${item.atomLabel} ${formatNumber(item.share * 100, 1, "%")}`).join("; ")
        : "Atom-ranked contributions need normal-mode displacement vectors.",
      tone: strongestAtoms.length ? "good" : "muted"
    },
    {
      key: "stationary-caveat",
      label: "Mode caveat",
      value: assignment.label,
      detail: assignment.detail,
      tone: assignment.tone
    }
  ];
}

function buildSelectedModeExportPayload(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[],
  frequencyScaleFactor: number,
  frequencyShift: number,
  ramanLaserNm: number,
  ramanTemperatureK: number,
  allModes: Record<string, unknown>[] = [mode]
) {
  return {
    schema: "orca-workbench/vibration-selected-mode.v1",
    selectedMode: buildSelectedModeCsvRows(mode, atoms, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK, allModes)[0],
    rawMode: mode,
    displacementRows: buildVibrationModeDisplacementRows(mode, atoms),
    strongestContributions: buildVibrationModeContributions(mode, atoms, 12),
    caveats: [
      "Normal-mode amplitudes are display choices; frequencies and displacements come from the parsed harmonic calculation.",
      "Raman activity is not an experimental Raman intensity unless laser, temperature, frequency factor, and normalization assumptions are declared.",
      "Imaginary and near-zero modes should be interpreted as stationary-point or low-frequency diagnostics before spectrum assignment."
    ]
  };
}

function buildSelectedModeCsvRows(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[],
  frequencyScaleFactor: number,
  frequencyShift: number,
  ramanLaserNm: number,
  ramanTemperatureK: number,
  allModes: Record<string, unknown>[] = [mode]
): Record<string, unknown>[] {
  const selectedModeNumber = toNumber(mode.mode);
  const selectedRows = buildAllVibrationModeRows(allModes, frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK);
  const fallbackRow = buildAllVibrationModeRows([mode], frequencyScaleFactor, frequencyShift, ramanLaserNm, ramanTemperatureK)[0] ?? {};
  const baseRow = selectedRows.find((row) => row.mode === selectedModeNumber)
    ?? fallbackRow;
  return [baseRow].map((row) => ({
    ...row,
    frequency_scale_factor: frequencyScaleFactor,
    frequency_shift_cm_1: frequencyShift,
    displacement_norm: vibrationModeDisplacementNorm(buildVibrationModeDisplacementRows(mode, atoms)),
    strongest_atoms: buildVibrationModeContributions(mode, atoms, 5).map((item) => `${item.atomLabel} ${formatNumber(item.share * 100, 1, "%")}`).join("; ")
  }));
}

function buildAllVibrationModeRows(
  modes: Record<string, unknown>[],
  frequencyScaleFactor: number,
  frequencyShift: number,
  ramanLaserNm: number,
  ramanTemperatureK: number
): Record<string, unknown>[] {
  return modes.map((mode) => {
    const rawFrequency = vibrationModeFrequency(mode);
    const scaledFrequency = rawFrequency !== null ? rawFrequency * frequencyScaleFactor : null;
    const shiftedFrequency = scaledFrequency !== null ? scaledFrequency + frequencyShift : null;
    return {
      mode: toNumber(mode.mode),
      classification: vibrationModeClass(mode).label,
      raw_frequency_cm_1: rawFrequency,
      scaled_frequency_cm_1: scaledFrequency,
      shifted_frequency_cm_1: shiftedFrequency,
      ir_intensity_km_mol: vibrationModeIrIntensity(mode),
      raman_activity: vibrationModeRamanActivity(mode),
      raman_relative_stokes_intensity: vibrationModeRelativeRaman(mode, modes, frequencyScaleFactor, ramanLaserNm, ramanTemperatureK),
      reduced_mass_amu: vibrationModeReducedMass(mode),
      force_constant: vibrationModeForceConstant(mode),
      max_displacement: firstNumber(mode.max_displacement),
      displacement_count: getArray(mode.displacements).filter(isPlainObject).length
    };
  });
}

function buildVibrationModeDisplacementRows(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[]
): VibrationDisplacementRow[] {
  return buildVibrationDisplacementData(mode, atoms);
}

function resolveModeDisplacementAtomRow(item: Record<string, unknown>) {
  return vibrationDisplacementAtomRow(item);
}

function vibrationModeDisplacementNorm(rows: VibrationDisplacementRow[]) {
  if (!rows.length || rows.some(row => row.magnitude === null)) {
    return null;
  }
  const squareSum = rows.reduce((sum, row) => {
    return sum + (row.magnitude ?? 0) ** 2;
  }, 0);
  return Math.sqrt(squareSum);
}

function vibrationModeFrequency(mode: Record<string, unknown>) {
  return firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
}

function vibrationModeIrIntensity(mode: Record<string, unknown>) {
  return firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol, mode.ir_intensity, mode.intensity);
}

function vibrationModeRamanActivity(mode: Record<string, unknown>) {
  return firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu);
}

function vibrationModeReducedMass(mode: Record<string, unknown>) {
  return firstNumber(mode.reduced_mass_amu, mode.reduced_mass, mode.red_mass_amu, mode.reduced_mass_u);
}

function vibrationModeForceConstant(mode: Record<string, unknown>) {
  return firstNumber(mode.force_constant_mDyne_A, mode.force_constant_mdyne_angstrom, mode.force_constant, mode.force_constant_N_m);
}

function vibrationModeRelativeRaman(
  mode: Record<string, unknown>,
  modes: Record<string, unknown>[],
  frequencyScaleFactor: number,
  ramanLaserNm: number,
  ramanTemperatureK: number
) {
  const values = modes.map((candidate) => {
    const frequency = vibrationModeFrequency(candidate);
    const scaled = frequency !== null ? frequency * frequencyScaleFactor : null;
    return scaled !== null
      ? buildRamanDerivedMetrics(vibrationModeRamanActivity(candidate), scaled, ramanLaserNm, ramanTemperatureK).rawStokesIntensity
      : null;
  });
  const max = Math.max(...values.map((value) => value ?? 0), 0);
  const selectedFrequency = vibrationModeFrequency(mode);
  const selectedScaled = selectedFrequency !== null ? selectedFrequency * frequencyScaleFactor : null;
  const selected = selectedScaled !== null
    ? buildRamanDerivedMetrics(vibrationModeRamanActivity(mode), selectedScaled, ramanLaserNm, ramanTemperatureK).rawStokesIntensity
    : null;
  return max > 0 && selected !== null ? (selected / max) * 100 : null;
}

function buildVibrationModeAuditRows(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[],
  vibrations: Record<string, unknown>
): VibrationGateRow[] {
  const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
  const intensity = firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol);
  const modeNumber = toNumber(mode.mode);
  const classification = vibrationModeClass(mode);
  const contributions = buildVibrationModeContributions(mode, atoms, 6);
  const leadContribution = contributions[0] ?? null;
  const participation = vibrationModeParticipation(mode);
  const derivative = vibrationTransitionDipoleDerivative(mode);
  const raman = firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu);
  const displacements = getArray(mode.displacements).filter(isPlainObject);
  const mappedDisplacements = displacements.filter((item) => toNumber(item.atom_index) !== null).length;
  const frequencyLabel = frequency !== null ? formatNumber(frequency, 2, " cm-1") : "frequency unavailable";
  const parsedRamanCount = getArray(vibrations.modes)
    .filter(isPlainObject)
    .filter((item) => firstNumber(item.raman_activity, item.raman_activity_A4_amu, item.raman_intensity, item.raman_intensity_A4_amu) !== null)
    .length;
  return [
    {
      key: "mode-class",
      label: "Mode class",
      value: `${classification.label}${modeNumber !== null ? ` / mode ${modeNumber}` : ""}`,
      detail: `${frequencyLabel}; ${classification.detail}`,
      tone: classification.tone
    },
    {
      key: "displacement-contribution",
      label: "Displacement contribution",
      value: leadContribution ? `${leadContribution.atomLabel} ${formatNumber(leadContribution.share * 100, 1, "%")}` : "not resolved",
      detail: leadContribution
        ? "Ranked by squared displacement magnitude; this is normal-mode motion evidence, not an energy decomposition."
        : "Atom-level displacement vectors are required before assigning a mode to local molecular motion.",
      tone: leadContribution ? "good" : "muted"
    },
    {
      key: "participation",
      label: "Participation ratio",
      value: participation.effectiveAtoms !== null
        ? `${formatNumber(participation.effectiveAtoms, 2, " effective atom(s)")}`
        : "not available",
      detail: participation.fraction !== null
        ? `${formatNumber(participation.fraction * 100, 1, "%")} of mapped atoms participate effectively; low values indicate a localized mode.`
        : "Participation needs nonzero displacement magnitudes across mapped atoms.",
      tone: participation.effectiveAtoms !== null ? (participation.fraction !== null && participation.fraction < 0.35 ? "warn" : "good") : "muted"
    },
    {
      key: "transition-dipole-derivative",
      label: "Transition-dipole derivative",
      value: derivative
        ? `|dmu/dQ| ${formatNumber(derivative.magnitude, 4, " au")}`
        : intensity !== null ? "intensity only" : "not printed",
      detail: derivative
        ? `x ${formatNumber(derivative.x, 4, "")}, y ${formatNumber(derivative.y, 4, "")}, z ${formatNumber(derivative.z, 4, "")}; IR ${intensity !== null ? formatNumber(intensity, 2, " km/mol") : "not printed"}.`
        : "IR activity is strongest when the normal coordinate changes the dipole; keep derivative evidence when ORCA prints it.",
      tone: derivative ? "good" : intensity !== null ? "warn" : "muted"
    },
    {
      key: "raman-channel",
      label: "Raman channel",
      value: raman !== null ? formatNumber(raman, 3, "") : parsedRamanCount ? `${parsedRamanCount} mode(s)` : "not printed",
      detail: raman !== null
        ? "ORCA Raman activity is parsed; derive relative Stokes intensity only with declared laser line, temperature, frequency factor, and normalization."
        : "No Raman activity channel was parsed; do not infer Raman intensity from IR sticks.",
      tone: raman !== null ? "good" : "warn"
    },
    {
      key: "vector-completeness",
      label: "Vector completeness",
      value: `${mappedDisplacements}/${atoms.length || mappedDisplacements} atom vector(s)`,
      detail: "Mode animation and assignment should stay tied to geometry-indexed displacement vectors; amplitude remains a display choice.",
      tone: atoms.length && mappedDisplacements >= atoms.length ? "good" : mappedDisplacements ? "warn" : "muted"
    }
  ];
}

function buildVibrationModeContributions(
  mode: Record<string, unknown>,
  atoms: GeometryAtom[],
  limit: number
): VibrationModeContribution[] {
  const atomByRow = new Map(atoms.map((atom) => [atom.row, atom]));
  const scored = getArray(mode.displacements)
    .filter(isPlainObject)
    .map((item) => {
      const atomRow = resolveModeDisplacementAtomRow(item);
      if (atomRow === null || atomRow <= 0) {
        return null;
      }
      const atom = atomByRow.get(atomRow);
      const dx = firstNumber(item.dx, item.displacement_x, item.x);
      const dy = firstNumber(item.dy, item.displacement_y, item.y);
      const dz = firstNumber(item.dz, item.displacement_z, item.z);
      if (dx === null || dy === null || dz === null) return null;
      const magnitude = Math.hypot(dx, dy, dz);
      return {
        key: `mode-${shortValue(mode.mode)}-atom-${atomRow}`,
        atomLabel: atom ? `${atom.symbol}${atom.row}` : `Atom ${atomRow}`,
        magnitude,
        weight: magnitude * magnitude,
        vector: `dx ${formatNumber(dx, 3, "")}, dy ${formatNumber(dy, 3, "")}, dz ${formatNumber(dz, 3, "")}`
      };
    })
    .filter((item): item is {
      key: string;
      atomLabel: string;
      magnitude: number;
      weight: number;
      vector: string;
    } => item !== null)
    .filter((item) => item.magnitude > 0);
  const total = scored.reduce((sum, item) => sum + item.weight, 0);
  if (total <= 0) {
    return [];
  }
  return scored
    .sort((left, right) => right.weight - left.weight)
    .slice(0, limit)
    .map((item) => ({
      key: item.key,
      atomLabel: item.atomLabel,
      share: item.weight / total,
      magnitude: item.magnitude,
      vector: item.vector
    }));
}

function vibrationModeParticipation(mode: Record<string, unknown>) {
  const weights = getArray(mode.displacements)
    .filter(isPlainObject)
    .map((item) => {
      const magnitude = firstNumber(item.magnitude) ?? Math.hypot(firstNumber(item.dx, 0) ?? 0, firstNumber(item.dy, 0) ?? 0, firstNumber(item.dz, 0) ?? 0);
      return magnitude * magnitude;
    })
    .filter((weight) => weight > 0);
  const sum = weights.reduce((total, weight) => total + weight, 0);
  const sumSquares = weights.reduce((total, weight) => total + weight * weight, 0);
  if (!weights.length || sum <= 0 || sumSquares <= 0) {
    return { effectiveAtoms: null as number | null, fraction: null as number | null };
  }
  const effectiveAtoms = (sum * sum) / sumSquares;
  return {
    effectiveAtoms,
    fraction: effectiveAtoms / weights.length
  };
}

function vibrationTransitionDipoleDerivative(mode: Record<string, unknown>) {
  const derivative = getRecord(mode.transition_dipole_derivative_au);
  const x = firstNumber(derivative.x);
  const y = firstNumber(derivative.y);
  const z = firstNumber(derivative.z);
  if (x === null || y === null || z === null) {
    return null;
  }
  return {
    x,
    y,
    z,
    magnitude: Math.hypot(x, y, z)
  };
}

function vibrationModeClass(mode: Record<string, unknown>) {
  const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
  const classification = String(mode.classification ?? "").toLowerCase();
  if (frequency === null) return { label: classification || "frequency not reported", detail: "The parser did not report a frequency for this mode.", tone: "muted" as VibrationGateTone };
  if (frequency !== null && frequency < -1) {
    return {
      label: "imaginary",
      detail: "negative harmonic frequency; inspect this as a reaction-coordinate or instability vector.",
      tone: "warn" as VibrationGateTone
    };
  }
  if (classification.includes("near") || (frequency !== null && Math.abs(frequency) < 20)) {
    return {
      label: "translational/rotational-like",
      detail: "translation/rotation-like row; do not assign this as a vibrational band.",
      tone: "muted" as VibrationGateTone
    };
  }
  if (frequency !== null && frequency > 0 && frequency < 100) {
    return {
      label: "low-frequency real mode",
      detail: "positive low-frequency mode; assignments and entropy are sensitive to the harmonic/RRHO treatment.",
      tone: "warn" as VibrationGateTone
    };
  }
  return {
    label: "real vibration",
    detail: "positive harmonic normal mode; assignment should use both stick intensity and displacement pattern.",
    tone: "good" as VibrationGateTone
  };
}

function buildVibrationModeCountContract(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  atoms: GeometryAtom[]
) {
  const atomCount = atoms.length;
  const parsedVibrations = firstNumber(vibrations.n_vibrations) ?? modes.filter((mode) => {
    const label = vibrationModeClass(mode).label;
    return mode.is_vibration === true || (label !== "imaginary" && !label.includes("translational"));
  }).length;
  if (atomCount < 2) {
    return {
      expected: null as number | null,
      parsed: parsedVibrations,
      geometry: atomCount ? `${atomCount} atom geometry` : "geometry unavailable",
      detail: "3N-6/3N-5 mode-count contract needs a parsed molecular geometry.",
      tone: "muted" as VibrationGateTone
    };
  }
  const linear = isApproximatelyLinearMolecule(atoms);
  const expected = Math.max(0, 3 * atomCount - (linear ? 5 : 6));
  const delta = parsedVibrations !== null ? parsedVibrations - expected : null;
  return {
    expected,
    parsed: parsedVibrations,
    geometry: `${linear ? "linear" : "nonlinear"} ${atomCount}-atom geometry`,
    detail: `${linear ? "linear" : "nonlinear"} molecule expects ${expected} vibrational mode(s); parsed ${formatNullableNumber(parsedVibrations, 0)}${delta ? ` (delta ${delta > 0 ? "+" : ""}${delta})` : ""}.`,
    tone: parsedVibrations === expected ? "good" as VibrationGateTone : "warn" as VibrationGateTone
  };
}

function isApproximatelyLinearMolecule(atoms: GeometryAtom[]) {
  if (atoms.length <= 2) {
    return true;
  }
  const origin = atoms[0];
  const reference = atoms.slice(1).find((atom) => distanceBetweenAtoms(origin, atom) > 1e-4);
  if (!reference) {
    return false;
  }
  const axis = {
    x: reference.x - origin.x,
    y: reference.y - origin.y,
    z: reference.z - origin.z
  };
  const axisLength = Math.hypot(axis.x, axis.y, axis.z);
  if (axisLength <= 1e-6) {
    return false;
  }
  const unit = { x: axis.x / axisLength, y: axis.y / axisLength, z: axis.z / axisLength };
  const span = Math.max(...atoms.map((atom) => distanceBetweenAtoms(origin, atom)), axisLength, 1);
  const maxPerpendicular = atoms.reduce((maxDistance, atom) => {
    const vector = { x: atom.x - origin.x, y: atom.y - origin.y, z: atom.z - origin.z };
    const projection = vector.x * unit.x + vector.y * unit.y + vector.z * unit.z;
    const parallel = { x: unit.x * projection, y: unit.y * projection, z: unit.z * projection };
    const perpendicular = Math.hypot(vector.x - parallel.x, vector.y - parallel.y, vector.z - parallel.z);
    return Math.max(maxDistance, perpendicular);
  }, 0);
  return maxPerpendicular / span < 1e-3;
}

function buildVibrationClaimLanguageRows(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  activeMode: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  gate: VibrationInterpretationGate,
  fwhm: number,
  frequencyScaleFactor: number,
  amplitude: number,
  animationSpeed: number,
  showVectors: boolean
): VibrationClaimLanguageRow[] {
  const frequencyRows = modes
    .map((mode) => ({
      mode: toNumber(mode.mode),
      frequency: firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency),
      intensity: firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol),
      displacements: getArray(mode.displacements).filter(isPlainObject).length
    }))
    .filter((row): row is { mode: number; frequency: number; intensity: number | null; displacements: number } => row.mode !== null && row.frequency !== null);
  const imaginaryCount = getArray(vibrations.imaginary_modes).filter(isPlainObject).length
    || frequencyRows.filter((row) => row.frequency < -1).length;
  const lowBelow100 = frequencyRows.filter((row) => row.frequency > 0 && row.frequency < 100).length;
  const parsedScaling = firstNumber(vibrations.scaling_factor, vibrations.frequency_scale_factor, vibrations.scalefreq);
  const activeFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const activeIntensity = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol);
  const activeModeNumber = toNumber(activeMode?.mode);
  const activeDisplacements = getArray(activeMode?.displacements).filter(isPlainObject);
  const ramanRows = modes.filter((mode) =>
    firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu) !== null
  );
  const hasModeVectors = atoms.length > 0 && activeDisplacements.length > 0;
  const qrrho = thermo.quasi_rrho === true;
  const cutoff = firstNumber(thermo.cut_off_frequency);
  const selectedModeLabel = activeFrequency !== null
    ? `mode ${formatNullableNumber(activeModeNumber, 0)} at ${formatNumber(activeFrequency, 2, " cm-1")}`
    : "selected mode without parsed frequency";
  return [
    {
      key: "stationary-point-wording",
      label: "Safe wording",
      verdict: imaginaryCount === 0 ? "safe" : "qualified",
      phrase: imaginaryCount === 0 ? "minimum candidate at the stated model chemistry" : "imaginary-mode stationary-point claim",
      replacement: imaginaryCount === 0
        ? "Use minimum-candidate language with method, basis, frequency calculation type, and low-mode caveats."
        : "Use transition-state or instability language only after the imaginary normal mode is inspected.",
      evidence: `${gate.verdict}; ${imaginaryCount} imaginary mode(s) in the parsed frequency payload.`,
      tone: imaginaryCount === 0 ? "good" : "warn"
    },
    {
      key: "spectrum-forbidden",
      label: "Forbidden wording",
      verdict: "forbidden",
      phrase: "The broadened harmonic envelope is the experimental IR or Raman spectrum",
      replacement: `Use: harmonic sticks plus Gaussian FWHM ${formatNumber(fwhm, 0, " cm-1")}; compare to experiment only with stated scaling, phase, temperature, and assignment caveats.`,
      evidence: "ORCA mapspc produces plotted .dat curves from computed sticks; broadening and scaling are report assumptions.",
      tone: "warn"
    },
    {
      key: "scale-language",
      label: "Required qualifier",
      verdict: "safe",
      phrase: "scaled harmonic frequency comparison",
      replacement: `Quote raw and scaled values; active ${selectedModeLabel} uses viewer scale ${formatNumber(frequencyScaleFactor, 4, "")}${parsedScaling !== null ? `, with parsed scale ${formatNumber(parsedScaling, 4, "")} also recorded` : ""}.`,
      evidence: parsedScaling !== null ? "frequency scale factor is present in the parsed payload" : "no scale factor found in parser output; viewer scale is a declared display/reporting assumption",
      tone: Math.abs(frequencyScaleFactor - 1) > 1e-6 || parsedScaling !== null ? "good" : "warn"
    },
    {
      key: "mode-assignment-boundary",
      label: "Mode assignment",
      verdict: hasModeVectors ? "safe" : "qualified",
      phrase: "frequency alone assigns a local vibration",
      replacement: hasModeVectors
        ? "Assign the band from frequency, IR intensity, displacement contribution, participation ratio, and animated normal-mode vectors."
        : "Treat frequency-only labels as provisional until atom-indexed displacement vectors are available.",
      evidence: hasModeVectors ? `${activeDisplacements.length}/${atoms.length} displacement vectors for ${selectedModeLabel}` : "selected mode lacks geometry-indexed normal-mode vectors",
      tone: hasModeVectors ? "good" : "warn"
    },
    {
      key: "raman-activity-boundary",
      label: "Raman wording",
      verdict: "forbidden",
      phrase: "Raman activity is directly the experimental Raman intensity",
      replacement: ramanRows.length
        ? "Report Raman activity separately; experimental Raman intensity also depends on laser line, frequency factor, temperature, and normalization."
        : "Do not infer Raman intensity from IR sticks; run/parse Raman activity and declare laser line, temperature, frequency factor, and normalization before Raman claims.",
      evidence: ramanRows.length ? `${ramanRows.length} mode(s) include Raman activity-like rows` : "no Raman activity rows were parsed",
      tone: ramanRows.length ? "warn" : "muted"
    },
    {
      key: "low-frequency-thermo",
      label: "Thermochemistry qualifier",
      verdict: lowBelow100 ? "qualified" : "safe",
      phrase: lowBelow100 ? "low-frequency RRHO entropy is routine" : "low-frequency entropy risk is limited",
      replacement: lowBelow100
        ? `Quote low-mode count, ${qrrho ? "Quasi-RRHO" : "RRHO/harmonic"} treatment, and cutoff${cutoff !== null ? ` ${formatNumber(cutoff, 2, " cm-1")}` : ""}.`
        : "Thermochemistry claims still need temperature, pressure, ZPE, and RRHO/Quasi-RRHO provenance.",
      evidence: `${lowBelow100} positive mode(s) below 100 cm-1; ${qrrho ? "Quasi-RRHO parsed" : "RRHO/harmonic treatment shown"}.`,
      tone: lowBelow100 ? "warn" : "good"
    },
    {
      key: "ir-intensity-boundary",
      label: "IR intensity wording",
      verdict: activeIntensity !== null ? "safe" : "qualified",
      phrase: activeIntensity !== null ? "IR-active harmonic normal mode" : "mode lacks IR intensity evidence",
      replacement: activeIntensity !== null
        ? `Quote ${selectedModeLabel} with IR ${formatNumber(activeIntensity, 2, " km/mol")} and transition-dipole derivative evidence when printed.`
        : "Do not call a line IR-active without parsed intensity or transition-dipole derivative evidence.",
      evidence: "ORCA IR rows distinguish frequency, eps/intensity, integrated coefficient, and transition-dipole derivative terms when available.",
      tone: activeIntensity !== null ? "good" : "warn"
    },
    {
      key: "visual-amplitude-boundary",
      label: "Viewer wording",
      verdict: "forbidden",
      phrase: "Changing animation amplitude changes the computed frequency or intensity",
      replacement: `Use: amplitude is visual only; speed is visual only (${formatNumber(amplitude, 1, "x")}, speed ${formatNumber(animationSpeed, 1, "x")}, vectors ${showVectors ? "shown" : "hidden"}); frequency and intensity remain parser values.`,
      evidence: "Avogadro-style vibration controls expose amplitude, force vectors, and speed as visualization settings.",
      tone: "muted"
    }
  ];
}

function buildVibrationClaimRouteRows(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  activeMode: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  gate: VibrationInterpretationGate,
  fwhm: number,
  frequencyScaleFactor: number,
  amplitude: number,
  animationSpeed: number,
  showVectors: boolean
): VibrationClaimRouteRow[] {
  const frequencyRows = modes
    .map((mode) => ({
      mode: toNumber(mode.mode),
      frequency: firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency),
      intensity: firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol),
      isVibration: mode.is_vibration === true || vibrationModeClass(mode).label === "real vibration"
    }))
    .filter((row): row is { mode: number; frequency: number; intensity: number | null; isVibration: boolean } => row.mode !== null && row.frequency !== null);
  const vibrationalRows = frequencyRows.filter((row) => row.isVibration || Math.abs(row.frequency) > 1);
  const imaginaryRows = getArray(vibrations.imaginary_modes).filter(isPlainObject);
  const imaginaryCount = imaginaryRows.length || frequencyRows.filter((row) => row.frequency < -1).length;
  const nearZeroCount = getArray(vibrations.near_zero_modes).filter(isPlainObject).length
    || frequencyRows.filter((row) => Math.abs(row.frequency) <= 20).length;
  const positiveLowModes = frequencyRows.filter((row) => row.frequency > 0 && row.frequency < 100).length;
  const activeFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const activeIntensity = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol);
  const activeModeNumber = toNumber(activeMode?.mode);
  const activeDisplacements = getArray(activeMode?.displacements).filter(isPlainObject);
  const modeContributions = activeMode ? buildVibrationModeContributions(activeMode, atoms, 6) : [];
  const ramanRows = modes.filter((mode) =>
    firstNumber(mode.raman_activity, mode.raman_activity_A4_amu, mode.raman_intensity, mode.raman_intensity_A4_amu) !== null
  );
  const derivative = vibrationTransitionDipoleDerivative(activeMode ?? {});
  const parsedScaling = firstNumber(vibrations.scaling_factor, vibrations.frequency_scale_factor, vibrations.scalefreq);
  const activeScaleLabel = formatNumber(frequencyScaleFactor, 4, "");
  const qrrho = thermo.quasi_rrho === true;
  const cutoff = firstNumber(thermo.cut_off_frequency);
  const temperature = firstNumber(thermo.temperature_K, thermo.temperature);
  const pressure = firstNumber(thermo.pressure);
  const hasThermoEnergy = firstNumber(thermo.zero_point_energy_kcal_mol, thermo.final_gibbs_free_energy_Eh, thermo.g_eel_Eh) !== null;
  const modeContract = buildVibrationModeCountContract(vibrations, modes, atoms);
  const hasModeVectors = atoms.length > 0 && activeDisplacements.length > 0;
  const selectedModeLabel = activeFrequency !== null
    ? `mode ${formatNullableNumber(activeModeNumber, 0)} at ${formatNumber(activeFrequency, 2, " cm-1")}`
    : "selected mode unresolved";
  const selectedScaledModeLabel = activeFrequency !== null
    ? `scaled ${formatNumber(activeFrequency * frequencyScaleFactor, 2, " cm-1")}`
    : "scaled frequency unresolved";
  const routeTone = (ready: boolean, partial: boolean): VibrationGateTone => ready ? "good" : partial ? "warn" : "muted";

  return [
    {
      key: "stationary-point-classification-route",
      route: "Stationary-point classification route",
      tone: routeTone(frequencyRows.length > 0 && modeContract.tone === "good" && imaginaryCount <= 1, frequencyRows.length > 0),
      claimTarget: "Minimum, transition-state, or higher-order saddle classification",
      currentEvidence: `${gate.verdict}; ${imaginaryCount} imaginary mode(s), ${nearZeroCount} near-zero mode(s), mode count ${modeContract.parsed}/${modeContract.expected ?? "expected unresolved"}.`,
      requiredEvidence: "Frequency/Hessian job on the final geometry, 3N-6 or 3N-5 mode-count contract, imaginary-mode count, and inspected imaginary normal-mode displacement.",
      allowedLanguage: imaginaryCount === 0
        ? "Allowed: minimum candidate at the stated model chemistry with low-frequency caveats."
        : imaginaryCount === 1 ? "Allowed: transition-state candidate only if the imaginary mode matches the intended reaction coordinate." : "Allowed: higher-order saddle or unstable stationary point.",
      forbiddenLanguage: "Forbidden: optimized geometry equals minimum; optimization convergence alone is not a Hessian/frequency classification.",
      handoff: "Link Optimization and Vibrations: final coordinates, Hessian source, mode-count contract, imaginary-mode animation, and parser section travel together."
    },
    {
      key: "ir-band-assignment-route",
      route: "IR band assignment route",
      tone: routeTone(activeFrequency !== null && activeIntensity !== null && hasModeVectors, activeFrequency !== null && activeIntensity !== null),
      claimTarget: "Computed harmonic IR band or contributor assignment",
      currentEvidence: `${selectedModeLabel} (${selectedScaledModeLabel}); IR ${activeIntensity !== null ? formatNumber(activeIntensity, 2, " km/mol") : "not printed"}; FWHM ${formatNumber(fwhm, 0, " cm-1")}; viewer scale ${activeScaleLabel}${parsedScaling !== null ? `; parsed scale ${formatNumber(parsedScaling, 4, "")}` : ""}.`,
      requiredEvidence: "Raw frequency, optional scale factor, IR intensity or transition-dipole derivative, FWHM/line-shape protocol, selected normal-mode vectors, and displacement contribution.",
      allowedLanguage: "Allowed: broadened harmonic IR stick/envelope under the stated scale, FWHM, and normal-mode assignment protocol.",
      forbiddenLanguage: "Forbidden: calling the broadened harmonic envelope an experimental spectrum or treating FWHM as an ab initio linewidth.",
      handoff: "Use the stick/envelope plot, selected-mode audit, transition-dipole derivative when printed, and export the frequency protocol with the figure."
    },
    {
      key: "raman-evidence-route",
      route: "Raman evidence route",
      tone: routeTone(ramanRows.length > 0, modes.length > 0),
      claimTarget: "Raman activity or Raman-intensity comparison",
      currentEvidence: ramanRows.length
        ? `${ramanRows.length} mode(s) have Raman activity/intensity-like rows; selected mode ${selectedModeLabel}.`
        : "No Raman activity/intensity rows are present in the parsed vibration payload.",
      requiredEvidence: "Raman activity or Raman tensor data, frequency factor, laser line, temperature, normalization/broadening, and mode assignment.",
      allowedLanguage: "Allowed: Raman activity from ORCA, or simulated Raman intensity only with declared laser/frequency/thermal assumptions.",
      forbiddenLanguage: "Forbidden: infer Raman intensity from IR intensity; Raman activity is not an experimental Raman intensity.",
      handoff: "Keep Raman as a separate channel from IR; export activity values and the assumptions needed to convert activity into intensity."
    },
    {
      key: "normal-mode-figure-route",
      route: "Normal-mode figure route",
      tone: routeTone(hasModeVectors && modeContributions.length > 0, activeFrequency !== null),
      claimTarget: "Animated normal-mode displacement figure and molecular-motion label",
      currentEvidence: `${activeDisplacements.length}/${atoms.length || activeDisplacements.length} displacement vector(s); top contribution ${modeContributions[0]?.atomLabel ?? "not resolved"}; amplitude ${formatNumber(amplitude, 1, "x")}; speed ${formatNumber(animationSpeed, 1, "x")}; vectors ${showVectors ? "shown" : "hidden"}.`,
      requiredEvidence: "Geometry atom mapping, atom-indexed displacement vectors, displacement contribution or participation ratio, selected mode number, and visual amplitude/vector settings.",
      allowedLanguage: "Allowed: selected harmonic normal-mode displacement pattern with atom contributions and visual amplitude clearly labeled.",
      forbiddenLanguage: "Forbidden: frequency-only local assignment, or implying animation amplitude changes the computed frequency/intensity.",
      handoff: "Export selected-mode SVG/view state plus atom contribution table; keep the animation as visualization of ORCA vectors."
    },
    {
      key: "thermochemistry-free-energy-route",
      route: "Thermochemistry/free-energy route",
      tone: routeTone(hasThermoEnergy && temperature !== null && pressure !== null, hasThermoEnergy),
      claimTarget: "ZPE, thermal correction, enthalpy, entropy, or Gibbs free-energy statement",
      currentEvidence: `${hasThermoEnergy ? "energy corrections parsed" : "corrections missing"}; T ${temperature ?? "unknown"} K; P ${pressure ?? "unknown"}; ${qrrho ? "Quasi-RRHO" : "RRHO/harmonic"}; cutoff ${cutoff ?? "not reported"} cm-1; low modes ${positiveLowModes}.`,
      requiredEvidence: "Thermochemistry block, temperature, pressure, ZPE/free-energy terms, RRHO or Quasi-RRHO method, cutoff/reference frequency, and low-frequency mode audit.",
      allowedLanguage: "Allowed: thermochemistry or free energy at the stated T/P and low-frequency protocol.",
      forbiddenLanguage: "Forbidden: publication free energy without entropy treatment, cutoff, and imaginary/low-mode status.",
      handoff: "Pair the thermochemistry card with the frequency protocol and the low-frequency route before exporting tables or manuscript text."
    },
    {
      key: "low-frequency-entropy-route",
      route: "Low-frequency entropy route",
      tone: routeTone(positiveLowModes === 0 && nearZeroCount === 0, positiveLowModes > 0 || nearZeroCount > 0),
      claimTarget: "Treatment of floppy, hindered, translational/rotational, and near-zero modes",
      currentEvidence: `${positiveLowModes} positive mode(s) below 100 cm-1; ${nearZeroCount} near-zero mode(s); ${qrrho ? "Quasi-RRHO enabled" : "RRHO/harmonic treatment visible"}.`,
      requiredEvidence: "List of low/near-zero modes, entropy method, Quasi-RRHO or cutoff policy, frequency scaling, and warning when modes are imaginary or geometry is not a true stationary point.",
      allowedLanguage: "Allowed: low-frequency entropy treatment under the declared cutoff or Quasi-RRHO policy.",
      forbiddenLanguage: "Forbidden: silently discarding low frequencies, or treating floppy-mode entropy as exact harmonic thermodynamics.",
      handoff: "Surface low-mode counts next to thermochemistry and export the cutoff/reference frequency with free-energy claims."
    }
  ];
}

function buildVibrationClaimRouteMatrixManifest(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  activeMode: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  rows: VibrationClaimRouteRow[]
): VibrationClaimRouteMatrixManifest {
  const frequencyRows = modes
    .map((mode) => firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency))
    .filter((frequency): frequency is number => frequency !== null);
  const imaginaryRows = getArray(vibrations.imaginary_modes).filter(isPlainObject);
  const imaginaryCount = imaginaryRows.length || frequencyRows.filter((frequency) => frequency < -1).length;
  const nearZeroCount = getArray(vibrations.near_zero_modes).filter(isPlainObject).length
    || frequencyRows.filter((frequency) => Math.abs(frequency) <= 20).length;
  return {
    schema: "orca-workbench/vibration-claim-route-matrix.v1",
    routeCount: rows.length,
    readyRoutes: rows.filter((row) => row.tone === "good").length,
    warningRoutes: rows.filter((row) => row.tone === "warn").length,
    mutedRoutes: rows.filter((row) => row.tone === "muted").length,
    selectedMode: {
      mode: toNumber(activeMode?.mode),
      frequencyCm1: firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency),
      irIntensityKmMol: firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol)
    },
    stationaryPoint: {
      imaginaryCount,
      nearZeroCount,
      modeCountContract: buildVibrationModeCountContract(vibrations, modes, atoms)
    },
    rows,
    caveats: [
      "A frequency calculation classifies stationary-point character; optimization convergence alone does not prove a minimum or transition state.",
      "Computed IR envelopes are harmonic sticks plus broadening and scaling assumptions, not experimental spectra.",
      "Raman activity is not an experimental Raman intensity without laser, temperature, frequency-factor, and normalization assumptions.",
      "Normal-mode assignment needs atom-indexed displacement vectors and contributions, not frequency-only labels.",
      "Thermochemistry and free-energy claims must carry T/P, RRHO or Quasi-RRHO treatment, cutoff, and low/imaginary-mode status."
    ],
    researchAnchors: [
      "ORCA 6.1 frequency and thermochemistry manuals: frequencies, normal-mode animations, orca_mapspc envelopes, scale factors, and Quasi-RRHO assumptions are distinct report items.",
      "ORCA 6.1 vibration spectroscopy manual: IR intensity rows, transition dipole derivatives, Raman activities, and mapspc-generated curves are separate evidence channels.",
      "Avogadro vibration viewer: amplitude, vector visibility, and animation controls are visualization settings for normal-mode displacement, not recalculation."
    ],
    exports: [
      "orca-vibration-claim-route-matrix.json",
      "orca-vibration-frequency-protocol.json",
      "orca-vibration-claim-language-ledger.json",
      "IR stick/envelope SVG",
      "selected normal-mode vector view",
      "thermochemistry summary"
    ]
  };
}

function buildVibrationFrequencyProtocolManifest(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  activeMode: Record<string, unknown> | null,
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  gate: VibrationInterpretationGate,
  claimLedger: VibrationClaimLanguageRow[],
  claimRouteMatrix: VibrationClaimRouteMatrixManifest,
  protocolRows: VibrationGateRow[],
  fwhm: number,
  frequencyScaleFactor: number,
  amplitude: number,
  animationSpeed: number,
  showVectors: boolean
): VibrationFrequencyProtocolManifest {
  const parsedScaling = firstNumber(vibrations.scaling_factor, vibrations.frequency_scale_factor, vibrations.scalefreq);
  const activeFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const activeIntensity = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol);
  const activeModeNumber = toNumber(activeMode?.mode);
  const activeDisplacements = getArray(activeMode?.displacements).filter(isPlainObject);
  const frequencyRows = modes
    .map((mode) => ({
      mode: toNumber(mode.mode),
      frequency: firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency),
      intensity: firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol),
      isVibration: mode.is_vibration === true || vibrationModeClass(mode).label === "real vibration"
    }))
    .filter((row): row is { mode: number; frequency: number; intensity: number | null; isVibration: boolean } => row.mode !== null && row.frequency !== null);
  const vibrationalRows = frequencyRows.filter((row) => row.isVibration || Math.abs(row.frequency) > 1);
  const irActiveRows = vibrationalRows.filter((row) => (row.intensity ?? 0) > 0);
  const strongest = strongestVibrationalMode(modes);
  const imaginaryRows = getArray(vibrations.imaginary_modes).filter(isPlainObject);
  const imaginaryCount = imaginaryRows.length || frequencyRows.filter((row) => row.frequency < -1).length;
  const nearZeroCount = getArray(vibrations.near_zero_modes).filter(isPlainObject).length
    || frequencyRows.filter((row) => Math.abs(row.frequency) <= 20).length;
  const qrrhoReference = firstNumber(thermo.qrrho_reference_frequency, thermo.qrrho_ref_frequency, thermo.qrrho_ref_frequency_cm_1);

  return {
    schema: "orca-workbench/vibration-frequency-protocol.v1",
    stationaryPoint: {
      verdict: gate.verdict,
      claim: gate.claim,
      recommendation: gate.recommendation,
      caveat: gate.caveat,
      imaginaryCount,
      nearZeroCount,
      modeCountContract: buildVibrationModeCountContract(vibrations, modes, atoms)
    },
    claimLedger,
    claimRouteMatrix,
    selectedMode: {
      mode: activeModeNumber,
      frequencyCm1: activeFrequency,
      scaledFrequencyCm1: activeFrequency !== null ? activeFrequency * frequencyScaleFactor : null,
      irIntensityKmMol: activeIntensity,
      classification: shortValue(activeMode?.classification ?? vibrationModeClass(activeMode ?? {}).label),
      displacementVectors: activeDisplacements.length,
      maxDisplacement: firstNumber(activeMode?.max_displacement),
      topContributions: activeMode ? buildVibrationModeContributions(activeMode, atoms, 8) : []
    },
    spectrum: {
      modeCount: firstNumber(vibrations.n_modes) ?? modes.length,
      vibrationCount: firstNumber(vibrations.n_vibrations) ?? vibrationalRows.length,
      irActiveCount: firstNumber(vibrations.n_ir_active) ?? irActiveRows.length,
      lineShape: "Gaussian envelope over harmonic sticks",
      fwhmCm1: fwhm,
      scalingFactor: frequencyScaleFactor,
      parsedScalingFactor: parsedScaling,
      strongestMode: strongest
        ? {
            mode: toNumber(strongest.mode),
            frequencyCm1: firstNumber(strongest["frequency_cm-1"], strongest.frequency_cm_1, strongest.frequency),
            irIntensityKmMol: firstNumber(strongest.ir_intensity_km_mol, strongest.intensity_km_mol)
          }
        : null
    },
    thermochemistry: {
      temperatureK: firstNumber(thermo.temperature_K, thermo.temperature),
      pressure: firstNumber(thermo.pressure),
      quasiRrho: thermo.quasi_rrho === true,
      cutoffFrequencyCm1: firstNumber(thermo.cut_off_frequency),
      qrrhoReferenceFrequencyCm1: qrrhoReference,
      zeroPointEnergyKcalMol: firstNumber(thermo.zero_point_energy_kcal_mol),
      finalGibbsFreeEnergyEh: firstNumber(thermo.final_gibbs_free_energy_Eh, thermo.g_eel_Eh)
    },
    visualState: {
      amplitude,
      animationSpeed,
      showVectors
    },
    reproducibility: {
      protocolRows,
      gateEvidence: gate.evidence,
      reportRows: gate.reportRows,
      caveats: [
        "Harmonic IR envelopes are broadened stick plots; FWHM is a display assumption unless fitted to experiment.",
        "Frequency scale factors are model-chemistry dependent and must be reported separately from raw ORCA frequencies.",
        "Imaginary and near-zero modes classify the stationary point and low-frequency entropy risk before spectral assignment.",
        "Normal-mode assignment needs displacement vectors and atom contributions, not only frequency and intensity values.",
        "Thermochemistry claims must carry temperature, pressure, RRHO or Quasi-RRHO treatment, cutoff, and ZPE/free-energy correction source."
      ],
      exports: [
        "orca-vibration-frequency-protocol.json",
        "orca-vibration-claim-route-matrix.json",
        "IR stick/envelope SVG",
        "selected normal-mode vector view",
        "mode contribution table",
        "thermochemistry summary",
        "original ORCA Parser payload"
      ],
      researchAnchors: [
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/frequencies.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html",
        "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/vibrations.html"
      ]
    }
  };
}

function buildVibrationProtocolRows(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  activeMode: Record<string, unknown> | null,
  thermo: Record<string, unknown>,
  fwhm: number,
  frequencyScaleFactor: number,
  amplitude: number,
  animationSpeed: number,
  showVectors: boolean
): VibrationGateRow[] {
  const parsedScaling = firstNumber(vibrations.scaling_factor, vibrations.frequency_scale_factor, vibrations.scalefreq);
  const activeFrequency = firstNumber(activeMode?.["frequency_cm-1"], activeMode?.frequency_cm_1, activeMode?.frequency);
  const activeIntensity = firstNumber(activeMode?.ir_intensity_km_mol, activeMode?.intensity_km_mol);
  const activeModeNumber = toNumber(activeMode?.mode);
  const scaledFrequency = activeFrequency !== null ? activeFrequency * frequencyScaleFactor : null;
  const activeDisplacements = getArray(activeMode?.displacements).filter(isPlainObject);
  const activeMaxDisplacement = firstNumber(activeMode?.max_displacement);
  const frequencyRows = modes
    .map((mode) => firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency))
    .filter((frequency): frequency is number => frequency !== null);
  const positiveFrequencies = frequencyRows.filter((frequency) => frequency > 0);
  const lowBelow50 = positiveFrequencies.filter((frequency) => frequency < 50).length;
  const lowBelow100 = positiveFrequencies.filter((frequency) => frequency < 100).length;
  const imaginaryCount = getArray(vibrations.imaginary_modes).filter(isPlainObject).length
    || frequencyRows.filter((frequency) => frequency < -1).length;
  const qrrho = thermo.quasi_rrho === true;
  const cutoff = firstNumber(thermo.cut_off_frequency);
  const qrrhoReference = firstNumber(thermo.qrrho_reference_frequency, thermo.qrrho_ref_frequency, thermo.qrrho_ref_frequency_cm_1);
  const temperature = firstNumber(thermo.temperature_K, thermo.temperature);
  const pressure = firstNumber(thermo.pressure);
  const zpe = firstNumber(thermo.zero_point_energy_kcal_mol);
  const gibbs = firstNumber(thermo.final_gibbs_free_energy_Eh, thermo.g_eel_Eh);
  const selectedModeValue = activeFrequency !== null
    ? `mode ${formatNullableNumber(activeModeNumber, 0)} at ${formatNumber(activeFrequency, 2, " cm-1")}`
    : "no selected mode";
  const selectedModeDetail = [
    activeIntensity !== null ? `IR ${formatNumber(activeIntensity, 2, " km/mol")}` : "IR intensity not printed",
    shortValue(activeMode?.classification),
    activeMaxDisplacement !== null ? `max vector ${formatNumber(activeMaxDisplacement, 4, "")}` : `${activeDisplacements.length} displacement vector(s)`
  ].filter(Boolean).join("; ");

  return [
    {
      key: "scale-protocol",
      label: "Scale protocol",
      value: `${formatNumber(frequencyScaleFactor, 4, "")}${scaledFrequency !== null ? ` -> ${formatNumber(scaledFrequency, 1, " cm-1")}` : ""}`,
      detail: parsedScaling !== null
        ? `Viewer scale is active; parser payload also reports scale ${formatNumber(parsedScaling, 4, "")}. Raw ORCA frequencies remain available.`
        : "Viewer scale is active; no model-chemistry scale factor was printed, so experimental comparison must state the chosen scale.",
      tone: Math.abs(frequencyScaleFactor - 1) > 1e-6 || parsedScaling !== null ? "good" : "warn"
    },
    {
      key: "envelope-protocol",
      label: "Envelope protocol",
      value: `Gaussian FWHM ${formatNumber(fwhm, 0, " cm-1")}`,
      detail: "The continuous curve is a plotting envelope for unresolved sticks, not an experimental bandwidth or anharmonic calculation.",
      tone: "warn"
    },
    {
      key: "low-frequency-entropy",
      label: "Low-frequency entropy",
      value: `${lowBelow100} below 100 cm-1`,
      detail: `${lowBelow50} below 50 cm-1; ${qrrho ? "Quasi-RRHO" : "RRHO/harmonic"}${cutoff !== null ? ` cutoff ${formatNumber(cutoff, 2, " cm-1")}` : ""}${qrrhoReference !== null ? `, ref ${formatNumber(qrrhoReference, 2, " cm-1")}` : ""}.`,
      tone: lowBelow100 ? "warn" : "good"
    },
    {
      key: "selected-mode",
      label: "Selected mode",
      value: selectedModeValue,
      detail: selectedModeDetail,
      tone: activeMode && activeDisplacements.length ? "good" : "muted"
    },
    {
      key: "thermochemistry-protocol",
      label: "Thermochemistry protocol",
      value: temperature !== null
        ? `${formatNumber(temperature, 2, " K")}${pressure !== null ? ` / ${formatNumber(pressure, 2, " atm")}` : ""}`
        : "thermo header absent",
      detail: `${zpe !== null ? `ZPE ${formatNumber(zpe, 2, " kcal/mol")}` : "ZPE not parsed"}${gibbs !== null ? `; G ${formatNumber(gibbs, 6, " Eh")}` : ""}; ${imaginaryCount ? `${imaginaryCount} imaginary mode(s) affect stationarity.` : "no parsed imaginary modes."}`,
      tone: Object.keys(thermo).length ? (imaginaryCount ? "warn" : "good") : "muted"
    },
    {
      key: "visual-amplitude",
      label: "Visual amplitude",
      value: `${formatNumber(amplitude, 1, "x")} / speed ${formatNumber(animationSpeed, 1, "x")} / vectors ${showVectors ? "on" : "off"}`,
      detail: "Amplitude and speed change only the display of mass-weighted Cartesian displacements; they do not rescale the computed frequency.",
      tone: "muted"
    }
  ];
}

function buildVibrationInterpretationGate(
  vibrations: Record<string, unknown>,
  modes: Record<string, unknown>[],
  atoms: GeometryAtom[],
  thermo: Record<string, unknown>,
  fwhm: number
): VibrationInterpretationGate {
  const frequencyRows = modes
    .map((mode) => ({
      mode: toNumber(mode.mode),
      frequency: firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency),
      intensity: firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol),
      isVibration: mode.is_vibration === true || String(mode.classification ?? "").toLowerCase() === "vibration",
      displacementCount: getArray(mode.displacements).filter(isPlainObject).length,
      maxDisplacement: firstNumber(mode.max_displacement)
    }))
    .filter((row): row is {
      mode: number;
      frequency: number;
      intensity: number | null;
      isVibration: boolean;
      displacementCount: number;
      maxDisplacement: number | null;
    } => row.mode !== null && row.frequency !== null);
  const vibrationalRows = frequencyRows.filter((row) => row.isVibration || Math.abs(row.frequency) > 1);
  const imaginaryRowsFromPayload = getArray(vibrations.imaginary_modes).filter(isPlainObject);
  const imaginaryRows = imaginaryRowsFromPayload.length
    ? imaginaryRowsFromPayload
    : frequencyRows.filter((row) => row.frequency < -1);
  const nearZeroRows = getArray(vibrations.near_zero_modes).filter(isPlainObject);
  const lowFrequencyRows = vibrationalRows.filter((row) => row.frequency > 0 && row.frequency < 100);
  const irRows = vibrationalRows.filter((row) => row.intensity !== null);
  const activeIrRows = irRows.filter((row) => (row.intensity ?? 0) > 0);
  const strongest = strongestVibrationalMode(modes);
  const strongestFrequency = firstNumber(strongest?.["frequency_cm-1"], strongest?.frequency_cm_1, strongest?.frequency);
  const strongestIntensity = firstNumber(strongest?.ir_intensity_km_mol, strongest?.intensity_km_mol);
  const displacementRows = vibrationalRows.filter((row) => row.displacementCount > 0 && row.maxDisplacement !== null && row.maxDisplacement > 0);
  const scaling = firstNumber(vibrations.scaling_factor, vibrations.frequency_scale_factor, vibrations.scalefreq);
  const qrrho = thermo.quasi_rrho === true;
  const cutoff = firstNumber(thermo.cut_off_frequency);
  const temperature = firstNumber(thermo.temperature_K, thermo.temperature);
  const pressure = firstNumber(thermo.pressure);
  const zpe = firstNumber(thermo.zero_point_energy_kcal_mol);
  const imaginaryCount = imaginaryRows.length;
  const modeCount = firstNumber(vibrations.n_modes) ?? modes.length;
  const vibrationCount = firstNumber(vibrations.n_vibrations) ?? vibrationalRows.length;
  const irActiveCount = firstNumber(vibrations.n_ir_active) ?? activeIrRows.length;
  const hasModeViewer = atoms.length > 0 && displacementRows.length > 0;
  const modeContract = buildVibrationModeCountContract(vibrations, modes, atoms);
  const tone: VibrationGateTone = !frequencyRows.length
    ? "muted"
    : imaginaryCount === 0 && hasModeViewer
      ? "good"
      : "warn";
  const verdict = !frequencyRows.length
    ? "Frequency payload needs parsed modes before interpretation"
    : imaginaryCount === 0
      ? "Minimum-frequency check passed for harmonic interpretation"
      : imaginaryCount === 1
        ? "One imaginary mode: transition-state or instability diagnostic"
        : `${imaginaryCount} imaginary modes: not a clean minimum or transition state`;
  const claim = !frequencyRows.length
    ? "Do not use this module for spectrum or thermochemistry claims until frequency rows are available."
    : imaginaryCount === 0
      ? "Use the IR sticks, harmonic envelope, normal-mode displacement vectors, and thermochemistry as minimum-structure evidence with scaling and broadening caveats."
      : imaginaryCount === 1
        ? "Use this primarily as transition-state evidence; inspect the imaginary mode before assigning spectrum or minimum thermochemistry."
        : "Use this as a structural-instability diagnostic; reoptimize or refine the Hessian before spectrum or thermochemistry claims.";
  const recommendation = imaginaryCount === 0
    ? "When comparing to experiment, report the frequency scaling factor, FWHM line broadening, temperature, pressure, and Quasi-RRHO/cutoff assumptions."
    : "Animate the imaginary normal mode, follow the reaction coordinate or reoptimize, then rerun frequencies at the intended stationary point.";
  const caveat = "Computed IR envelopes are harmonic sticks plus ad hoc broadening, not experimental spectra; scale factors are model-chemistry dependent.";

  const evidence: VibrationGateRow[] = [
    {
      key: "stationary-point",
      label: "Stationary-point class",
      value: imaginaryCount === 0 ? "minimum candidate" : imaginaryCount === 1 ? "one imaginary mode" : `${imaginaryCount} imaginary modes`,
      detail: imaginaryCount === 0
        ? "No imaginary mode was parsed; continue to low-frequency and thermochemistry checks."
        : "Imaginary modes are structure diagnostics and should be inspected in the mode viewer before chemical assignment.",
      tone: imaginaryCount === 0 ? "good" : "warn"
    },
    {
      key: "mode-coverage",
      label: "Mode coverage",
      value: `${formatNullableNumber(modeCount, 0)} mode(s), ${formatNullableNumber(vibrationCount, 0)} vibration(s)`,
      detail: `${nearZeroRows.length} near-zero mode(s); ${lowFrequencyRows.length} positive mode(s) below 100 cm-1 can strongly affect entropy.`,
      tone: frequencyRows.length ? (lowFrequencyRows.length || nearZeroRows.length ? "warn" : "good") : "muted"
    },
    {
      key: "mode-count-contract",
      label: "3N mode-count contract",
      value: modeContract.expected !== null
        ? `${formatNullableNumber(modeContract.parsed, 0)}/${modeContract.expected} vibrations`
        : "geometry needed",
      detail: `${modeContract.geometry}; ${modeContract.detail}`,
      tone: modeContract.tone
    },
    {
      key: "ir-coverage",
      label: "IR intensity coverage",
      value: `${formatNullableNumber(irActiveCount, 0)} IR-active mode(s)`,
      detail: strongest && strongestFrequency !== null
        ? `Strongest parsed stick is mode ${shortValue(strongest.mode)} at ${formatNumber(strongestFrequency, 2, " cm-1")} with IR ${formatNullableNumber(strongestIntensity, 2)} km/mol.`
        : "IR intensity rows are needed before treating the plot as a spectrum.",
      tone: activeIrRows.length ? "good" : "muted"
    },
    {
      key: "scaling",
      label: "Frequency scaling",
      value: scaling !== null ? `scale ${formatNumber(scaling, 4, "")}` : "not printed",
      detail: "Harmonic frequencies often need model-specific scale factors for experimental comparison or ZPE work.",
      tone: scaling !== null ? "good" : "warn"
    },
    {
      key: "broadening",
      label: "Line-shape assumption",
      value: `Gaussian FWHM ${formatNumber(fwhm, 0, " cm-1")}`,
      detail: "Broadening is a display parameter for unresolved sticks; it is not produced by the harmonic Hessian calculation.",
      tone: "warn"
    },
    {
      key: "vectors",
      label: "Normal-mode displacement",
      value: hasModeViewer ? `${displacementRows.length} mode(s) with vectors` : "vectors incomplete",
      detail: hasModeViewer
        ? `${atoms.length} atom geometry anchors the animation; amplitude slider is visual only.`
        : "Mode assignment needs geometry plus displacement vectors, not only frequency/intensity numbers.",
      tone: hasModeViewer ? "good" : "muted"
    },
    {
      key: "thermo",
      label: "Thermochemistry assumptions",
      value: temperature !== null ? `${formatNumber(temperature, 2, " K")}${pressure !== null ? ` / ${formatNumber(pressure, 2, " atm")}` : ""}` : "not printed",
      detail: `${qrrho ? "Quasi-RRHO enabled" : "RRHO/harmonic treatment"}${cutoff !== null ? `; cutoff ${formatNumber(cutoff, 2, " cm-1")}` : ""}${zpe !== null ? `; ZPE ${formatNumber(zpe, 2, " kcal/mol")}` : ""}.`,
      tone: Object.keys(thermo).length ? (qrrho ? "good" : "warn") : "muted"
    }
  ];

  const reportRows: VibrationGateRow[] = [
    {
      key: "stationary-report",
      label: "Stationary-point report",
      value: imaginaryCount === 0 ? "minimum candidate" : imaginaryCount === 1 ? "TS candidate" : "unstable",
      detail: "Report the number and character of imaginary modes before using frequencies as minimum or transition-state evidence.",
      tone: imaginaryCount <= 1 ? "good" : "warn"
    },
    {
      key: "spectrum-report",
      label: "Spectrum report",
      value: "sticks, scale, FWHM",
      detail: "Keep raw IR sticks separate from the broadened envelope, and cite the scaling factor used for comparison.",
      tone: irRows.length ? "good" : "muted"
    },
    {
      key: "assignment-report",
      label: "Mode assignment",
      value: "frequency + vector",
      detail: "Assign peaks by selected mode number, frequency, intensity, and displacement pattern; include symmetry labels when available.",
      tone: hasModeViewer ? "good" : "warn"
    },
    {
      key: "thermo-report",
      label: "Thermochemistry report",
      value: qrrho ? "Quasi-RRHO" : "RRHO/harmonic",
      detail: "Quote temperature, pressure, low-frequency treatment, cutoff, and ZPE/free-energy correction source.",
      tone: Object.keys(thermo).length ? "good" : "muted"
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

function vibrationModeOption(mode: Record<string, unknown>) {
  const frequency = firstNumber(mode["frequency_cm-1"], mode.frequency_cm_1, mode.frequency);
  const intensity = firstNumber(mode.ir_intensity_km_mol, mode.intensity_km_mol);
  const suffix = intensity !== null ? `, IR ${intensity.toFixed(1)}` : "";
  return `Mode ${shortValue(mode.mode)} - ${frequency !== null ? frequency.toFixed(1) : "N/A"} cm-1${suffix}`;
}

function buildVibrationalEnvelope(
  rows: VibrationSpectrumRow[],
  minFrequency: number,
  maxFrequency: number,
  fwhm: number,
  count: number,
  lineShape: SpectralLineShape
) {
  return buildSpectralEnvelopeCurve(rows, minFrequency, maxFrequency, Math.max(fwhm, 1), lineShape, count);
}

function formatThermoValue(value: unknown, suffix: string) {
  if (isPlainObject(value)) {
    const numeric = toNumber(value.value);
    const unit = typeof value.unit === "string" ? ` ${value.unit}` : suffix;
    return numeric === null ? shortValue(value) : `${numeric.toFixed(Math.abs(numeric) >= 100 ? 2 : 4)}${unit}`;
  }
  const numeric = toNumber(value);
  if (numeric === null) {
    return shortValue(value);
  }
  return `${numeric.toFixed(Math.abs(numeric) >= 100 ? 2 : 4)}${suffix}`;
}

