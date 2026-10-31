import { ChangeEvent, useEffect, useMemo, useState } from "react";
import { TablePreview } from "./ModulePanels";
import {
  buildSpectralComparisonMetrics,
  buildSpectralPeakTableRows,
  buildSpectralStickExportRows,
  SPECTRAL_BLOCK_EXPORT_COLUMNS,
  convertSpectralAxisValue as convertAxisValue,
  spectralComparisonCompatibility,
  spectralYDomain
} from "./spectraMasterModel";
import type { ComparisonMetrics, MasterStickPoint, SpectralComparisonCompatibility } from "./spectraMasterModel";
import {
  DEFAULT_SPECTRAL_SERIES_STYLE,
  buildImportedSpectralDataset
} from "../workbenchModules/spectralDatasets";
import type {
  SpectralAnnotationMode,
  SpectralAxisUnit,
  SpectralCurvePointRecord,
  SpectralDataset,
  SpectralDatasetSummary,
  SpectralLabelMode,
  SpectralMarkerShape,
  SpectralSelectionSet,
  SpectralSeriesStyle,
  SpectralSignalKind
} from "../workbenchModules/spectralDatasets";
import {
  buildSpectralEnvelopeCurve,
  estimateSpectralPeaks,
  integrateAbsSpectralCurve,
  interpolateSpectralCurveY,
  spectralCurvePath,
  spectralDomain
} from "./spectralKernels";
import type {
  SpectralCurvePoint,
  SpectralLineShape,
  SpectralPeak
} from "./spectralKernels";

type SpectraMasterWorkbenchProps = {
  datasets: SpectralDataset[];
  summary: SpectralDatasetSummary;
};

type MasterNormalization = "raw" | "max" | "sum" | "area" | "value";
type MasterBaselineMode = "none" | "linear";
type MasterDerivativeOrder = 0 | 1 | 2;
type MasterStyleTarget = "active" | "comparison" | "residual";
type MasterLabelTarget = "peaks" | "sticks" | "both";
type MasterAnnotationTarget = "stick" | "peak" | "band" | "range";

type MasterControls = {
  axisUnit: SpectralAxisUnit;
  reverseAxis: boolean;
  normalization: MasterNormalization;
  normalizationReferenceX: number | null;
  lineShape: SpectralLineShape;
  fwhm: number;
  showSticks: boolean;
  shift: number;
  scale: number;
  rangeMin: number | null;
  rangeMax: number | null;
  peakThresholdPercent: number;
  baselineMode: MasterBaselineMode;
  smoothingWindow: number;
  derivativeOrder: MasterDerivativeOrder;
};

type MasterBottomTab = "peaks" | "sticks" | "insights" | "comparison";

type MasterLabelControls = {
  mode: SpectralLabelMode;
  target: MasterLabelTarget;
  textSource: SpectralAnnotationMode;
  maxLabels: number;
  thresholdPercent: number;
  fontSize: number;
  showLeaders: boolean;
  showComparisonLabels: boolean;
};

type MasterAnnotation = {
  id: string;
  datasetId: string;
  target: MasterAnnotationTarget;
  targetId: string;
  label: string;
  text: string;
  x: number;
  y: number;
  axisUnit: SpectralAxisUnit;
  color: string;
  createdAt: string;
};

type ProcessedCurveResult = {
  curve: SpectralCurvePoint[];
  denominator: number;
  steps: Array<{ step: string; detail: string }>;
};

const EV_TO_CM1 = 8065.544005;
const EV_NM_PRODUCT = 1239.841984;
const MASTER_PLOT_ID = "spectraMasterPlot";

const STYLE_PALETTE = [
  "#2563eb",
  "#dc2626",
  "#0f766e",
  "#7c3aed",
  "#b45309",
  "#0f172a",
  "#be123c"
];

function defaultComparisonStyle(style: SpectralSeriesStyle): SpectralSeriesStyle {
  return {
    ...style,
    color: "#9333ea",
    dash: "dashed",
    opacity: 0.82,
    envelopeFill: true,
    fillOpacity: 0.12
  };
}

function defaultResidualStyle(): SpectralSeriesStyle {
  return {
    ...DEFAULT_SPECTRAL_SERIES_STYLE,
    color: "#475569",
    lineWidth: 1.5,
    dash: "dotted",
    opacity: 0.72,
    markerSize: 3,
    stickWidth: 1,
    envelopeFill: false,
    fillOpacity: 0.08,
    labelMode: "none",
    annotationMode: "axis",
    legendVisible: true
  };
}

export function SpectraMasterWorkbench({ datasets, summary }: SpectraMasterWorkbenchProps) {
  const [importedDatasets, setImportedDatasets] = useState<SpectralDataset[]>([]);
  const allDatasets = useMemo(() => [...datasets, ...importedDatasets], [datasets, importedDatasets]);
  const [familyFilter, setFamilyFilter] = useState("all");
  const filteredDatasets = allDatasets.filter((dataset) => familyFilter === "all" || dataset.family === familyFilter);
  const [activeId, setActiveId] = useState("");
  const [compareId, setCompareId] = useState("");
  const activeDataset = filteredDatasets.find((dataset) => dataset.id === activeId) ?? filteredDatasets[0] ?? null;
  const compareDataset = allDatasets.find((dataset) => dataset.id === compareId && dataset.id !== activeDataset?.id) ?? null;
  const [styleByDataset, setStyleByDataset] = useState<Record<string, SpectralSeriesStyle>>({});
  const [styleTarget, setStyleTarget] = useState<MasterStyleTarget>("active");
  const activeStyle: SpectralSeriesStyle = activeDataset ? styleByDataset[activeDataset.id] ?? activeDataset.defaultStyle : DEFAULT_SPECTRAL_SERIES_STYLE;
  const compareStyle: SpectralSeriesStyle = compareDataset
    ? styleByDataset[compareDataset.id] ?? defaultComparisonStyle(compareDataset.defaultStyle)
    : defaultComparisonStyle(DEFAULT_SPECTRAL_SERIES_STYLE);
  const [residualStyle, setResidualStyle] = useState<SpectralSeriesStyle>(() => defaultResidualStyle());
  const [controls, setControls] = useState<MasterControls>({
    axisUnit: "eV",
    reverseAxis: false,
    normalization: "raw",
    normalizationReferenceX: null,
    lineShape: "gaussian",
    fwhm: 0.18,
    showSticks: true,
    shift: 0,
    scale: 1,
    rangeMin: null,
    rangeMax: null,
    peakThresholdPercent: 8,
    baselineMode: "none",
    smoothingWindow: 1,
    derivativeOrder: 0
  });
  const [selectedStickId, setSelectedStickId] = useState<string | null>(null);
  const [selectedPeakIndex, setSelectedPeakIndex] = useState<number | null>(null);
  const [selectionLabel, setSelectionLabel] = useState("Selected band");
  const [savedSelections, setSavedSelections] = useState<SpectralSelectionSet[]>([]);
  const [labelControls, setLabelControls] = useState<MasterLabelControls>({
    mode: "peaks",
    target: "peaks",
    textSource: "axis",
    maxLabels: 8,
    thresholdPercent: 20,
    fontSize: 11,
    showLeaders: true,
    showComparisonLabels: false
  });
  const [annotations, setAnnotations] = useState<MasterAnnotation[]>([]);
  const [annotationDraft, setAnnotationDraft] = useState("");
  const [styleJson, setStyleJson] = useState("");
  const [importTitle, setImportTitle] = useState("Imported reference");
  const [importText, setImportText] = useState("");
  const [importAxisUnit, setImportAxisUnit] = useState<SpectralAxisUnit>("nm");
  const [importSignalKind, setImportSignalKind] = useState<SpectralSignalKind>("generic-intensity");
  const [importError, setImportError] = useState("");
  const [bottomTab, setBottomTab] = useState<MasterBottomTab>("peaks");

  useEffect(() => {
    if (!activeDataset) {
      return;
    }
    const axisUnit = activeDataset.primaryAxis.transformableUnits.includes(controls.axisUnit)
      ? controls.axisUnit
      : activeDataset.primaryAxis.unit;
    setControls((current) => ({
      ...current,
      axisUnit,
      fwhm: defaultFwhmForAxis(activeDataset, axisUnit),
      reverseAxis: axisUnit === "nm" ? current.reverseAxis : false,
      rangeMin: null,
      rangeMax: null
    }));
    setSelectedStickId(null);
    setSelectedPeakIndex(null);
  }, [activeDataset?.id]);

  useEffect(() => {
    if (filteredDatasets.length && !filteredDatasets.some((dataset) => dataset.id === activeId)) {
      setActiveId(filteredDatasets[0].id);
    }
  }, [activeId, filteredDatasets]);

  const activeUnits = activeDataset?.primaryAxis.transformableUnits.length
    ? activeDataset.primaryAxis.transformableUnits
    : activeDataset ? [activeDataset.primaryAxis.unit] : ["eV" as SpectralAxisUnit];
  const comparisonCompatibility = useMemo(() => spectralComparisonCompatibility(activeDataset, compareDataset, controls.axisUnit), [activeDataset, compareDataset, controls.axisUnit]);
  const activeRawPoints = useMemo(
    () => activeDataset ? buildMasterStickPoints(activeDataset, { ...controls, normalization: "raw" }, activeStyle) : [],
    [activeDataset, activeStyle.stickScale, controls.axisUnit, controls.shift, controls.scale]
  );
  const compareRawPoints = useMemo(
    () => compareDataset && comparisonCompatibility.canOverlay ? buildMasterStickPoints(compareDataset, { ...controls, normalization: "raw", shift: 0, scale: 1 }, compareStyle) : [],
    [compareDataset, compareStyle.stickScale, controls.axisUnit, comparisonCompatibility.canOverlay]
  );
  const importedRawCurve = useMemo(
    () => activeDataset ? buildImportedDisplayCurve(activeDataset, controls, activeStyle) : [],
    [activeDataset, activeStyle.stickScale, controls.axisUnit, controls.shift, controls.scale]
  );
  const compareImportedRawCurve = useMemo(
    () => compareDataset && comparisonCompatibility.canOverlay ? buildImportedDisplayCurve(compareDataset, { ...controls, shift: 0, scale: 1 }, compareStyle) : [],
    [compareDataset, compareStyle.stickScale, controls.axisUnit, comparisonCompatibility.canOverlay]
  );
  const plotDomain = useMemo(() => spectralDomain([...activeRawPoints, ...compareRawPoints, ...importedRawCurve, ...compareImportedRawCurve]), [activeRawPoints, compareRawPoints, importedRawCurve, compareImportedRawCurve]);
  const xMin = Math.min(finiteOr(controls.rangeMin, plotDomain.min), finiteOr(controls.rangeMax, plotDomain.max));
  const xMax = Math.max(finiteOr(controls.rangeMin, plotDomain.min), finiteOr(controls.rangeMax, plotDomain.max));
  const visibleRawPoints = useMemo(() => activeRawPoints.filter((point) => point.x >= xMin && point.x <= xMax), [activeRawPoints, xMin, xMax]);
  const visibleCompareRawPoints = useMemo(() => compareRawPoints.filter((point) => point.x >= xMin && point.x <= xMax), [compareRawPoints, xMin, xMax]);
  const activeRawCurve = useMemo(() => importedRawCurve.length
    ? importedRawCurve.filter((point) => point.x >= xMin && point.x <= xMax)
    : buildSpectralEnvelopeCurve(visibleRawPoints, xMin, xMax, Math.max(controls.fwhm, 1e-6), controls.lineShape, 420), [importedRawCurve, visibleRawPoints, xMin, xMax, controls.fwhm, controls.lineShape]);
  const compareRawCurve = useMemo(() => compareImportedRawCurve.length
    ? compareImportedRawCurve.filter((point) => point.x >= xMin && point.x <= xMax)
    : buildSpectralEnvelopeCurve(visibleCompareRawPoints, xMin, xMax, Math.max(controls.fwhm, 1e-6), controls.lineShape, 420), [compareImportedRawCurve, visibleCompareRawPoints, xMin, xMax, controls.fwhm, controls.lineShape]);
  const processedActiveCurve = useMemo(() => processCurveForPlot(activeRawCurve, controls), [activeRawCurve, controls.baselineMode, controls.smoothingWindow, controls.derivativeOrder, controls.normalization, controls.normalizationReferenceX, controls.axisUnit]);
  const processedCompareCurve = useMemo(() => processCurveForPlot(compareRawCurve, controls), [compareRawCurve, controls.baselineMode, controls.smoothingWindow, controls.derivativeOrder, controls.normalization, controls.normalizationReferenceX, controls.axisUnit]);
  const activeCurve = processedActiveCurve.curve;
  const compareCurve = processedCompareCurve.curve;
  const activePoints = useMemo(() => scalePointsForNormalization(activeRawPoints, stickNormalizationDenominator(activeRawPoints, controls, processedActiveCurve.denominator)), [activeRawPoints, controls.normalization, processedActiveCurve.denominator]);
  const comparePoints = useMemo(() => scalePointsForNormalization(compareRawPoints, stickNormalizationDenominator(compareRawPoints, controls, processedCompareCurve.denominator)), [compareRawPoints, controls.normalization, processedCompareCurve.denominator]);
  const visiblePoints = useMemo(() => activePoints.filter((point) => point.x >= xMin && point.x <= xMax), [activePoints, xMin, xMax]);
  const visibleComparePoints = useMemo(() => comparePoints.filter((point) => point.x >= xMin && point.x <= xMax), [comparePoints, xMin, xMax]);
  const peaks = useMemo(() => estimateSpectralPeaks(activeCurve, visiblePoints, Math.max(controls.fwhm, 1e-6), controls.lineShape, controls.peakThresholdPercent / 100), [activeCurve, visiblePoints, controls.fwhm, controls.lineShape, controls.peakThresholdPercent]);
  const comparison = useMemo(() => buildSpectralComparisonMetrics(activeCurve, compareCurve, peaks, compareDataset ? visibleComparePoints : [], comparisonCompatibility), [activeCurve, compareCurve, peaks, compareDataset, visibleComparePoints, comparisonCompatibility]);
  const selectedPoint = selectedStickId ? activePoints.find((point) => point.key === selectedStickId) ?? null : null;
  const selectedPeak = selectedPeakIndex !== null ? peaks[selectedPeakIndex] ?? null : null;
  const insightRows = buildInsightRows(activeDataset, visiblePoints, peaks, activeCurve, comparison, controls);
  const warnings = buildControlWarnings(activeDataset, controls, importError);
  if (compareDataset && !comparisonCompatibility.canCalculateMetrics) warnings.push(comparisonCompatibility.reason);
  const yValues = [
    ...(controls.showSticks ? visiblePoints.map((point) => point.scaledIntensity) : []),
    ...(controls.showSticks ? visibleComparePoints.map((point) => point.scaledIntensity) : []),
    ...activeCurve.map((point) => point.y),
    ...compareCurve.map((point) => point.y),
    ...comparison.residualCurve.map((point) => point.y)
  ].filter(Number.isFinite);
  const yDomain = spectralYDomain(yValues, Boolean(activeDataset?.primarySignal.signed || (comparisonCompatibility.canOverlay && compareDataset?.primarySignal.signed)));
  const yMin = yDomain.min;
  const yMax = yDomain.max;
  const processingSteps = [...processedActiveCurve.steps, ...processedCompareCurve.steps.map((step) => ({ ...step, step: `comparison ${step.step}` }))];
  const plotRows = buildPlotRows(activeDataset, activeCurve, visiblePoints, peaks, controls);
  const comparisonRows = buildComparisonRows(comparison).map(row => ({
    ...row,
    comparison_status: comparisonCompatibility.status,
    comparison_note: comparisonCompatibility.reason,
    axis_unit: controls.axisUnit
  }));
  const annotationRows = buildAnnotationRows(annotations);
  const stylePackage = {
    schema: "orca-workbench/spectra-master-style-package.v1",
    activeDataset: activeDataset?.id ?? null,
    comparisonDataset: compareDataset?.id ?? null,
    styles: {
      active: activeStyle,
      comparison: compareStyle,
      residual: residualStyle
    },
    labels: labelControls
  };
  const analysisPackage = {
    schema: "orca-workbench/spectra-master-analysis.v1",
    activeDataset: activeDataset?.id ?? null,
    comparisonDataset: compareDataset?.id ?? null,
    controls,
    style: stylePackage,
    warnings,
    insights: insightRows,
    comparison,
    comparisonCompatibility,
    selections: savedSelections,
    annotations,
    processing: processingSteps
  };
  const figurePackage = {
    schema: "orca-workbench/spectra-master-figure-package.v1",
    createdAt: new Date().toISOString(),
    activeDataset: activeDataset?.title ?? null,
    comparisonDataset: compareDataset?.title ?? null,
    controls,
    style: stylePackage,
    warnings,
    plotRows,
    peaks: buildPeakRows(peaks),
    bands: buildBandRows(peaks, activeCurve),
    selections: buildSelectionRows(savedSelections, activePoints),
    annotations: annotationRows,
    comparison: comparisonRows,
    comparisonCompatibility,
    processing: processingSteps
  };

  const updateControls = (patch: Partial<MasterControls>) => setControls((current) => ({ ...current, ...patch }));
  const effectiveStyleTarget: MasterStyleTarget = styleTarget === "comparison" && !compareDataset ? "active" : styleTarget;
  const editableStyle = effectiveStyleTarget === "comparison"
    ? compareStyle
    : effectiveStyleTarget === "residual"
      ? residualStyle
      : activeStyle;
  const editableStyleName = effectiveStyleTarget === "comparison" ? "Comparison" : effectiveStyleTarget === "residual" ? "Residual" : "Active";
  const updateActiveStyle = (patch: Partial<SpectralSeriesStyle>) => {
    if (!activeDataset) {
      return;
    }
    setStyleByDataset((current) => ({
      ...current,
      [activeDataset.id]: { ...(current[activeDataset.id] ?? activeDataset.defaultStyle), ...patch }
    }));
  };
  const updateCompareStyle = (patch: Partial<SpectralSeriesStyle>) => {
    if (!compareDataset) {
      return;
    }
    setStyleByDataset((current) => ({
      ...current,
      [compareDataset.id]: { ...(current[compareDataset.id] ?? defaultComparisonStyle(compareDataset.defaultStyle)), ...patch }
    }));
  };
  const updateEditableStyle = (patch: Partial<SpectralSeriesStyle>) => {
    if (effectiveStyleTarget === "comparison") {
      updateCompareStyle(patch);
      return;
    }
    if (effectiveStyleTarget === "residual") {
      setResidualStyle((current) => ({ ...current, ...patch }));
      return;
    }
    updateActiveStyle(patch);
  };
  const resetRange = () => updateControls({ rangeMin: null, rangeMax: null });
  const zoomRange = (factor: number) => {
    const span = Math.max(xMax - xMin, 1e-9);
    const center = (xMax + xMin) / 2;
    const target = span * factor;
    updateControls({ rangeMin: center - target / 2, rangeMax: center + target / 2 });
  };
  const panRange = (direction: -1 | 1) => {
    const span = Math.max(xMax - xMin, 1e-9);
    const delta = span * 0.18 * direction;
    updateControls({ rangeMin: xMin + delta, rangeMax: xMax + delta });
  };
  const saveSelection = () => {
    if (!activeDataset || !selectedPoint) {
      return;
    }
    const selection: SpectralSelectionSet = {
      id: `selection-${Date.now()}`,
      label: selectionLabel.trim() || selectedPoint.label,
      datasetId: activeDataset.id,
      stickIds: [selectedPoint.key],
      range: [xMin, xMax],
      createdAt: new Date().toISOString()
    };
    setSavedSelections((current) => [...current, selection]);
  };
  const saveVisibleRangeSelection = () => {
    if (!activeDataset) {
      return;
    }
    const selection: SpectralSelectionSet = {
      id: `range-${Date.now()}`,
      label: selectionLabel.trim() || `Range ${formatNumber(xMin, 1)}-${formatNumber(xMax, 1)} ${controls.axisUnit}`,
      datasetId: activeDataset.id,
      stickIds: visiblePoints.map((point) => point.key),
      range: [xMin, xMax],
      createdAt: new Date().toISOString()
    };
    setSavedSelections((current) => [...current, selection]);
  };
  const addAnnotation = () => {
    if (!activeDataset) {
      return;
    }
    const targetPeak = selectedPeak;
    const targetPoint = selectedPoint ?? targetPeak?.nearest ?? visiblePoints[0] ?? null;
    if (!targetPoint && !targetPeak) {
      return;
    }
    const x = targetPeak?.x ?? targetPoint?.x ?? xMin;
    const y = targetPeak?.y ?? targetPoint?.scaledIntensity ?? 0;
    const target: MasterAnnotationTarget = targetPeak ? "peak" : targetPoint ? "stick" : "range";
    const label = targetPeak
      ? `Peak ${(selectedPeakIndex ?? 0) + 1}`
      : targetPoint?.label ?? "Selected range";
    const text = annotationDraft.trim() || label;
    const annotation: MasterAnnotation = {
      id: `annotation-${Date.now()}`,
      datasetId: activeDataset.id,
      target,
      targetId: targetPeak ? `peak-${selectedPeakIndex ?? 0}` : targetPoint?.key ?? `range-${Date.now()}`,
      label,
      text,
      x,
      y,
      axisUnit: controls.axisUnit,
      color: editableStyle.color,
      createdAt: new Date().toISOString()
    };
    setAnnotations((current) => [...current, annotation]);
    setAnnotationDraft("");
  };
  const removeAnnotation = (id: string) => setAnnotations((current) => current.filter((annotation) => annotation.id !== id));
  const loadImport = () => {
    const result = buildImportedSpectralDataset({
      title: importTitle,
      text: importText,
      axisUnit: importAxisUnit,
      signalKind: importSignalKind
    });
    if (!result.dataset) {
      setImportError(result.errors.join("; ") || "Could not import the pasted spectrum.");
      return;
    }
    setImportedDatasets((current) => [...current, result.dataset as SpectralDataset]);
    setActiveId(result.dataset.id);
    setImportError("");
  };
  const handleImportFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    setImportTitle(file.name.replace(/\.[^.]+$/, ""));
    file.text().then(setImportText).catch(() => setImportError("Could not read the selected file."));
  };
  const applyStyleJson = () => {
    try {
      const parsed = JSON.parse(styleJson) as Partial<SpectralSeriesStyle>;
      updateEditableStyle(sanitizeStylePatch(parsed));
    } catch {
      setImportError("Style JSON could not be parsed.");
    }
  };

  if (!allDatasets.length) {
    return (
      <section className="spectra-master-workbench spectra-instrument-shell empty" aria-label="Spectra master workbench">
        <div className="spectra-command-bar" aria-label="Spectra instrument status">
          <strong>Spectra</strong>
          <span>No spectral dataset loaded</span>
          <span>Parser boundary: structured payloads/imports only</span>
        </div>
        <div className="spectra-master-empty spectra-pane">
          <div className="spectra-pane-title">
            <strong>No spectrum</strong>
            <span>Load CSV/XY or parse a job with spectral tables</span>
          </div>
        </div>
        <SpectralImportPanel
          title={importTitle}
          text={importText}
          axisUnit={importAxisUnit}
          signalKind={importSignalKind}
          error={importError}
          onTitleChange={setImportTitle}
          onTextChange={setImportText}
          onAxisUnitChange={setImportAxisUnit}
          onSignalKindChange={setImportSignalKind}
          onLoad={loadImport}
          onFile={handleImportFile}
        />
      </section>
    );
  }

  return (
    <section
      className="spectra-master-workbench spectra-instrument-shell"
      aria-label="Spectra master workbench"
      data-master-dataset-count={allDatasets.length}
      data-active-family={activeDataset?.family ?? ""}
      data-comparison-active={compareDataset && comparisonCompatibility.canOverlay ? "true" : "false"}
      data-comparison-status={comparisonCompatibility.status}
    >
      <div className="spectra-command-bar" aria-label="Spectra instrument status">
        <div className="spectra-command-title">
          <strong>Spectra</strong>
          <span>{activeDataset?.family ?? "none"} / {activeDataset?.kind ?? "none"}</span>
        </div>
        <div className="spectra-status-strip" aria-label="Spectra status">
          <span>{allDatasets.length} dataset(s)</span>
          <span>{summary.parserBackedCount} parser-backed</span>
          <span>{controls.showSticks ? activePoints.length : 0} visible sticks</span>
          <span>{peaks.length} peaks</span>
          <span>{compareDataset ? comparisonCompatibility.status === "quantitative" ? "comparison on" : comparisonCompatibility.status === "overlay-only" ? "visual overlay" : "comparison unavailable" : "comparison off"}</span>
        </div>
      </div>

      <aside className="spectra-source-rail spectra-pane" aria-label="Spectral dataset source rail">
        <div className="spectra-pane-title">
          <strong>Sources</strong>
          <span>{importedDatasets.length} imported</span>
        </div>
        <label>
          Family
          <select aria-label="Spectra family filter" value={familyFilter} onChange={(event) => setFamilyFilter(event.target.value)}>
            <option value="all">All families</option>
            {Array.from(new Set(allDatasets.map((dataset) => dataset.family))).map((family) => (
              <option key={family} value={family}>{family}</option>
            ))}
          </select>
        </label>
        <label>
          Active dataset
          <select aria-label="Active spectral dataset" value={activeDataset?.id ?? ""} onChange={(event) => setActiveId(event.target.value)}>
            {filteredDatasets.map((dataset) => (
              <option key={dataset.id} value={dataset.id}>{dataset.title}</option>
            ))}
          </select>
        </label>
        <label>
          Compare
          <select aria-label="Comparison spectral dataset" value={compareDataset?.id ?? ""} onChange={(event) => setCompareId(event.target.value)}>
            <option value="">None</option>
            {allDatasets.filter((dataset) => dataset.id !== activeDataset?.id).map((dataset) => (
              <option key={dataset.id} value={dataset.id}>{dataset.title}</option>
            ))}
          </select>
        </label>
        {compareDataset && <small aria-label="Spectral comparison compatibility">{comparisonCompatibility.reason}</small>}
        <div className="spectra-dataset-list" aria-label="Spectral dataset list">
          {allDatasets.map((dataset) => (
            <button
              type="button"
              key={dataset.id}
              className={dataset.id === activeDataset?.id ? "active" : ""}
              onClick={() => setActiveId(dataset.id)}
            >
              <strong>{dataset.title}</strong>
              <span>{dataset.family} / {dataset.kind}</span>
              <small>{dataset.sticks.length || dataset.importedCurve?.length || 0} pt; {dataset.primarySignal.label}</small>
            </button>
          ))}
        </div>
        <SpectralImportPanel
          title={importTitle}
          text={importText}
          axisUnit={importAxisUnit}
          signalKind={importSignalKind}
          error={importError}
          onTitleChange={setImportTitle}
          onTextChange={setImportText}
          onAxisUnitChange={setImportAxisUnit}
          onSignalKindChange={setImportSignalKind}
          onLoad={loadImport}
          onFile={handleImportFile}
        />
      </aside>

      <main className="spectra-master-center spectra-pane" aria-label="Spectra plot instrument">
        <div className="spectra-viewport-header">
          <div className="spectra-active-readout">
            <strong>{activeDataset?.title ?? "No dataset"}</strong>
            <span>{activeDataset?.primaryAxis.label}; {activeDataset?.primarySignal.label}</span>
          </div>
          <div className="spectra-view-tools" aria-label="Spectra view controls">
            <button type="button" onClick={() => zoomRange(0.5)}>Zoom +</button>
            <button type="button" onClick={() => zoomRange(2)}>Zoom -</button>
            <button type="button" onClick={() => panRange(-1)}>Left</button>
            <button type="button" onClick={() => panRange(1)}>Right</button>
            <button type="button" onClick={resetRange}>Full</button>
          </div>
        </div>

        {warnings.length > 0 && (
          <div className="spectra-control-alerts" aria-label="Spectral control alerts">
            {warnings.map((warning) => <span key={warning}>{warning}</span>)}
          </div>
        )}

        <div className="spectra-master-plot-shell">
          <SpectraMasterPlot
            activeDataset={activeDataset}
            compareDataset={comparisonCompatibility.canOverlay ? compareDataset : null}
            comparisonCompatibility={comparisonCompatibility}
            activeStyle={activeStyle}
            compareStyle={compareStyle}
            residualStyle={residualStyle}
            labelControls={labelControls}
            points={visiblePoints}
            comparePoints={visibleComparePoints}
            curve={activeCurve}
            compareCurve={compareCurve}
            residualCurve={comparison.residualCurve}
            peaks={peaks}
            selectedPeakIndex={selectedPeakIndex}
            selectedStickId={selectedStickId}
            annotations={annotations}
            controls={controls}
            showSticks={controls.showSticks}
            xMin={xMin}
            xMax={xMax}
            yMin={yMin}
            yMax={yMax}
            onSelectStick={(id) => {
              setSelectedStickId(id);
              setSelectedPeakIndex(null);
            }}
            onSelectPeak={(index) => setSelectedPeakIndex(index)}
          />
        </div>

        <div className="spectra-master-toolbar" aria-label="Spectral plot controls">
          <div className="spectra-control-group spectra-axis-controls">
            <span>Axis</span>
            <label>
              Unit
              <select aria-label="Master spectra axis" value={controls.axisUnit} onChange={(event) => updateControls({ axisUnit: event.target.value as SpectralAxisUnit })}>
                {activeUnits.map((unit) => <option key={unit} value={unit}>{unit}</option>)}
              </select>
            </label>
            <label className="spectra-master-toggle">
              <input aria-label="Reverse wavelength axis" type="checkbox" checked={controls.reverseAxis} disabled={controls.axisUnit !== "nm"} onChange={(event) => updateControls({ reverseAxis: event.target.checked })} />
              <span>Reverse nm</span>
            </label>
          </div>
          <div className="spectra-control-group spectra-range-controls">
            <span>Range</span>
            <label>
              From
              <input aria-label="Master spectra range from" type="number" value={controls.rangeMin ?? ""} step="0.1" onChange={(event) => updateControls({ rangeMin: parseOptionalNumberInput(event.target.value) })} />
            </label>
            <label>
              To
              <input aria-label="Master spectra range to" type="number" value={controls.rangeMax ?? ""} step="0.1" onChange={(event) => updateControls({ rangeMax: parseOptionalNumberInput(event.target.value) })} />
            </label>
          </div>
          <div className="spectra-control-group spectra-envelope-controls">
            <span>Envelope</span>
            <label>
              Shape
              <select aria-label="Master spectra line shape" value={controls.lineShape} onChange={(event) => updateControls({ lineShape: event.target.value as SpectralLineShape })}>
                <option value="gaussian">Gaussian</option>
                <option value="lorentzian">Lorentzian</option>
                <option value="pseudo-voigt">Pseudo-Voigt</option>
              </select>
            </label>
            <label>
              FWHM
              <input aria-label="Master spectra FWHM" type="number" min="0.0001" value={controls.fwhm} step={controls.axisUnit === "eV" ? "0.01" : "1"} onChange={(event) => updateControls({ fwhm: parseFiniteNumberInput(event.target.value, controls.fwhm) })} />
              <small>{controls.axisUnit}</small>
            </label>
            <label className="spectra-master-toggle">
              <input aria-label="Show master sticks" type="checkbox" checked={controls.showSticks} onChange={(event) => updateControls({ showSticks: event.target.checked })} />
              <span>Sticks</span>
            </label>
            {activeDataset?.controls.defaultFwhmReason && (
              <small className="spectra-control-note">{activeDataset.controls.defaultFwhmReason}</small>
            )}
          </div>
          <div className="spectra-control-group spectra-transform-controls">
            <span>Transform</span>
            <label>
              Shift
              <input aria-label="Master spectra shift" type="number" value={controls.shift} step={controls.axisUnit === "eV" ? "0.01" : "1"} onChange={(event) => updateControls({ shift: parseFiniteNumberInput(event.target.value, 0) })} />
            </label>
            <label>
              Scale
              <input aria-label="Master spectra scale" type="number" min="0.1" max="3" value={controls.scale} step="0.001" onChange={(event) => updateControls({ scale: parseFiniteNumberInput(event.target.value, 1) })} />
            </label>
          </div>
          <div className="spectra-control-group spectra-analysis-controls">
            <span>Analysis</span>
            <label>
              Normalize
              <select aria-label="Master spectra normalization" value={controls.normalization} onChange={(event) => updateControls({ normalization: event.target.value as MasterNormalization })}>
                <option value="raw">Raw</option>
                <option value="max">Max = 1</option>
                <option value="sum">Sum(abs) = 1</option>
                <option value="area">Area = 1</option>
                <option value="value">Value at x = 1</option>
              </select>
            </label>
            <label>
              Ref x
              <input aria-label="Normalization reference x" type="number" value={controls.normalizationReferenceX ?? ""} step={controls.axisUnit === "eV" ? "0.01" : "1"} onChange={(event) => updateControls({ normalizationReferenceX: parseOptionalNumberInput(event.target.value) })} />
            </label>
            <label>
              Peak %
              <input aria-label="Master spectra peak cutoff" type="number" min="1" max="50" value={controls.peakThresholdPercent} onChange={(event) => updateControls({ peakThresholdPercent: parseFiniteNumberInput(event.target.value, 8) })} />
            </label>
          </div>
          <div className="spectra-control-group spectra-process-controls">
            <span>Process</span>
            <label>
              Baseline
              <select aria-label="Spectra baseline correction" value={controls.baselineMode} onChange={(event) => updateControls({ baselineMode: event.target.value as MasterBaselineMode })}>
                <option value="none">None</option>
                <option value="linear">Linear endpoints</option>
              </select>
            </label>
            <label>
              Smooth
              <input aria-label="Spectra smoothing window" type="number" min="1" max="41" step="2" value={controls.smoothingWindow} onChange={(event) => updateControls({ smoothingWindow: sanitizeOddWindow(parseFiniteNumberInput(event.target.value, 1)) })} />
            </label>
            <label>
              Derivative
              <select aria-label="Spectra derivative order" value={controls.derivativeOrder} onChange={(event) => updateControls({ derivativeOrder: Number(event.target.value) as MasterDerivativeOrder })}>
                <option value={0}>None</option>
                <option value={1}>First</option>
                <option value={2}>Second</option>
              </select>
            </label>
          </div>
        </div>

        <div className="spectra-master-export-bar" aria-label="Spectra master exports">
          <details className="spectra-export-menu" aria-label="Spectra export menu">
            <summary>Export</summary>
            <div className="spectra-export-menu-panel" role="menu">
              <fieldset>
                <legend>Figure</legend>
                <button type="button" onClick={() => downloadSvgElement(MASTER_PLOT_ID, "orca-spectra-master-workbench.svg")}>Export master SVG</button>
                <button type="button" onClick={() => downloadSvgElementAsPng(MASTER_PLOT_ID, "orca-spectra-master-workbench.png")}>Export master PNG</button>
                <button type="button" onClick={() => downloadSvgElementAsPng(MASTER_PLOT_ID, "orca-spectra-master-workbench-publication.png", 4)}>Export master print PNG</button>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-figure-package.json", "application/json", JSON.stringify(figurePackage, null, 2))}>Export figure package JSON</button>
              </fieldset>
              <fieldset>
                <legend>Data</legend>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-plot.csv", plotRows, MASTER_PLOT_COLUMNS)}>Export master plot CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-sticks.csv", buildSpectralStickExportRows(activeDataset, activePoints, controls.axisUnit), activeDataset?.source.block ? [...MASTER_STICK_COLUMNS, ...SPECTRAL_BLOCK_EXPORT_COLUMNS] : MASTER_STICK_COLUMNS)}>Export master sticks CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-peaks.csv", buildPeakRows(peaks), MASTER_PEAK_COLUMNS)}>Export master peaks CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-bands.csv", buildBandRows(peaks, activeCurve), MASTER_BAND_COLUMNS)}>Export master bands CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-selection.csv", buildSelectionRows(savedSelections, activePoints), MASTER_SELECTION_COLUMNS)}>Export master selection CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-annotations.csv", annotationRows, MASTER_ANNOTATION_COLUMNS)}>Export annotations CSV</button>
                <button type="button" onClick={() => downloadCsv("orca-spectra-master-comparison.csv", comparisonRows, MASTER_COMPARISON_COLUMNS)}>Export master comparison CSV</button>
                <button type="button" disabled={!activeDataset?.importedCurve?.length} onClick={() => downloadCsv("orca-spectra-imported-reference.csv", buildImportedRows(activeDataset), ["x", "y", "x_unit"])}>Export imported CSV</button>
              </fieldset>
              <fieldset>
                <legend>Analysis</legend>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-style.json", "application/json", JSON.stringify(stylePackage, null, 2))}>Export master style JSON</button>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-analysis.json", "application/json", JSON.stringify(analysisPackage, null, 2))}>Export master analysis JSON</button>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-processing.json", "application/json", JSON.stringify(processingSteps, null, 2))}>Export processing JSON</button>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-report.md", "text/markdown", buildMarkdownReport(activeDataset, compareDataset, insightRows, warnings, comparison, annotations, processingSteps))}>Export master report MD</button>
                <button type="button" onClick={() => downloadFile("orca-spectra-master-full-package.json", "application/json", JSON.stringify({ ...figurePackage, analysis: analysisPackage }, null, 2))}>Export full package JSON</button>
              </fieldset>
            </div>
          </details>
          <span>{plotRows.length} plot row(s); {annotations.length} annotation(s)</span>
        </div>

        <div className="spectra-bottom-tabs" aria-label="Spectra data tabs">
          {(["peaks", "sticks", "insights", "comparison"] as MasterBottomTab[]).map((tab) => (
            <button key={tab} type="button" className={bottomTab === tab ? "active" : ""} onClick={() => setBottomTab(tab)}>
              {tab}
            </button>
          ))}
        </div>

        <div className="spectra-master-bottom" aria-label="Spectral diagnostics and tables">
          {bottomTab === "peaks" && <SpectralPeakTable key={activeDataset?.id} datasetId={activeDataset?.id ?? "none"} peaks={peaks} controls={controls} selectedPeakIndex={selectedPeakIndex} onSelectStick={setSelectedStickId} onSelectPeak={setSelectedPeakIndex} />}
          {bottomTab === "sticks" && <SpectralStickTable key={activeDataset?.id} dataset={activeDataset} points={visiblePoints} controls={controls} selectedStickId={selectedStickId} onSelectStick={setSelectedStickId} />}
          {bottomTab === "insights" && <SpectralInsightPanel rows={insightRows} />}
          {bottomTab === "comparison" && <SpectralComparisonPanel metrics={comparison} compareDataset={compareDataset} compatibility={comparisonCompatibility} axisUnit={controls.axisUnit} />}
        </div>
      </main>

      <aside className="spectra-master-inspector spectra-pane" aria-label="Spectral style and selection inspector">
        <div className="spectra-pane-title">
          <strong>Inspector</strong>
          <span>{visiblePoints.length} visible stick(s)</span>
        </div>
        <div className="spectra-inspector-card">
          <strong>{activeDataset?.title ?? "No dataset"}</strong>
          <span>{activeDataset?.family} / {activeDataset?.kind}</span>
          <small>{activeDataset?.primarySignal.label}</small>
        </div>
        <div className="spectra-style-editor" aria-label="Spectral style editor">
          <label className="spectra-wide-control">
            Style target
            <select aria-label="Spectral style target" value={styleTarget} onChange={(event) => setStyleTarget(event.target.value as MasterStyleTarget)}>
              <option value="active">Active envelope/sticks</option>
              <option value="comparison" disabled={!compareDataset}>Comparison envelope/sticks</option>
              <option value="residual">Residual curve</option>
            </select>
          </label>
          <small className="spectra-editor-readout">{editableStyleName} styling</small>
          <label>
            Color
            <input aria-label="Spectral series color" type="color" value={editableStyle.color} onChange={(event) => updateEditableStyle({ color: event.target.value })} />
          </label>
          <div className="spectra-palette-row">
            {STYLE_PALETTE.map((color) => (
              <button key={color} type="button" title={color} style={{ background: color }} onClick={() => updateEditableStyle({ color })} />
            ))}
          </div>
          <label>
            Line width
            <input aria-label="Spectral line width" type="range" min="0.5" max="8" step="0.1" value={editableStyle.lineWidth} onChange={(event) => updateEditableStyle({ lineWidth: parseFiniteNumberInput(event.target.value, 2.4) })} />
          </label>
          <label>
            Dash
            <select aria-label="Spectral dash style" value={editableStyle.dash} onChange={(event) => updateEditableStyle({ dash: event.target.value as SpectralSeriesStyle["dash"] })}>
              <option value="solid">Solid</option>
              <option value="dashed">Dashed</option>
              <option value="dotted">Dotted</option>
            </select>
          </label>
          <label>
            Opacity
            <input aria-label="Spectral opacity" type="range" min="0.1" max="1" step="0.05" value={editableStyle.opacity} onChange={(event) => updateEditableStyle({ opacity: parseFiniteNumberInput(event.target.value, 1) })} />
          </label>
          <label>
            Stick scale
            <input aria-label="Spectral stick scale" type="range" min="0.1" max="3" step="0.05" value={editableStyle.stickScale} onChange={(event) => updateEditableStyle({ stickScale: parseFiniteNumberInput(event.target.value, 1) })} />
          </label>
          <label>
            Stick width
            <input aria-label="Spectral stick width" type="range" min="1" max="8" step="0.25" value={editableStyle.stickWidth} onChange={(event) => updateEditableStyle({ stickWidth: parseFiniteNumberInput(event.target.value, 2) })} />
          </label>
          <label>
            Marker
            <select aria-label="Spectral marker shape" value={editableStyle.markerShape} onChange={(event) => updateEditableStyle({ markerShape: event.target.value as SpectralMarkerShape })}>
              <option value="circle">Circle</option>
              <option value="square">Square</option>
              <option value="diamond">Diamond</option>
              <option value="tick">Tick</option>
            </select>
          </label>
          <label>
            Marker size
            <input aria-label="Spectral marker size" type="range" min="2" max="12" step="0.5" value={editableStyle.markerSize} onChange={(event) => updateEditableStyle({ markerSize: parseFiniteNumberInput(event.target.value, 4) })} />
          </label>
          <label className="spectra-master-toggle">
            <input aria-label="Spectral envelope fill" type="checkbox" checked={editableStyle.envelopeFill} onChange={(event) => updateEditableStyle({ envelopeFill: event.target.checked })} />
            <span>Fill envelope</span>
          </label>
          <label>
            Fill opacity
            <input aria-label="Spectral fill opacity" type="range" min="0.05" max="0.7" step="0.05" value={editableStyle.fillOpacity} onChange={(event) => updateEditableStyle({ fillOpacity: parseFiniteNumberInput(event.target.value, 0.16) })} />
          </label>
          <label className="spectra-master-toggle">
            <input aria-label="Spectral legend visible" type="checkbox" checked={editableStyle.legendVisible} onChange={(event) => updateEditableStyle({ legendVisible: event.target.checked })} />
            <span>Legend</span>
          </label>
          <textarea aria-label="Spectral style JSON" value={styleJson} onChange={(event) => setStyleJson(event.target.value)} placeholder="Paste style JSON" />
          <div className="spectra-inline-actions">
            <button type="button" onClick={() => setStyleJson(JSON.stringify(editableStyle, null, 2))}>Load current style</button>
            <button type="button" onClick={applyStyleJson}>Apply style JSON</button>
          </div>
        </div>
        <div className="spectra-label-card" aria-label="Spectral label controls">
          <div className="spectra-pane-title">
            <strong>Labels</strong>
            <span>{labelControls.mode}</span>
          </div>
          <label>
            Mode
            <select aria-label="Spectral label mode" value={labelControls.mode} onChange={(event) => setLabelControls((current) => ({ ...current, mode: event.target.value as SpectralLabelMode }))}>
              <option value="none">None</option>
              <option value="peaks">Peaks</option>
              <option value="selected">Selected</option>
              <option value="threshold">Above threshold</option>
              <option value="manual">Manual annotations</option>
            </select>
          </label>
          <label>
            Target
            <select aria-label="Spectral label target" value={labelControls.target} onChange={(event) => setLabelControls((current) => ({ ...current, target: event.target.value as MasterLabelTarget }))}>
              <option value="peaks">Peaks/bands</option>
              <option value="sticks">Sticks</option>
              <option value="both">Peaks and sticks</option>
            </select>
          </label>
          <label>
            Text
            <select aria-label="Spectral label text source" value={labelControls.textSource} onChange={(event) => setLabelControls((current) => ({ ...current, textSource: event.target.value as SpectralAnnotationMode }))}>
              <option value="axis">Axis value</option>
              <option value="intensity">Intensity</option>
              <option value="state">State/mode</option>
              <option value="assignment">Assignment</option>
              <option value="custom">Custom/manual</option>
            </select>
          </label>
          <label>
            Max labels
            <input aria-label="Spectral max labels" type="number" min="1" max="80" value={labelControls.maxLabels} onChange={(event) => setLabelControls((current) => ({ ...current, maxLabels: clamp(parseFiniteNumberInput(event.target.value, current.maxLabels), 1, 80) }))} />
          </label>
          <label>
            Threshold %
            <input aria-label="Spectral label threshold" type="number" min="1" max="100" value={labelControls.thresholdPercent} onChange={(event) => setLabelControls((current) => ({ ...current, thresholdPercent: clamp(parseFiniteNumberInput(event.target.value, current.thresholdPercent), 1, 100) }))} />
          </label>
          <label>
            Font
            <input aria-label="Spectral label font size" type="number" min="8" max="18" value={labelControls.fontSize} onChange={(event) => setLabelControls((current) => ({ ...current, fontSize: clamp(parseFiniteNumberInput(event.target.value, current.fontSize), 8, 18) }))} />
          </label>
          <label className="spectra-master-toggle">
            <input aria-label="Spectral label leaders" type="checkbox" checked={labelControls.showLeaders} onChange={(event) => setLabelControls((current) => ({ ...current, showLeaders: event.target.checked }))} />
            <span>Leaders</span>
          </label>
          <label className="spectra-master-toggle">
            <input aria-label="Label comparison spectrum" type="checkbox" checked={labelControls.showComparisonLabels} onChange={(event) => setLabelControls((current) => ({ ...current, showComparisonLabels: event.target.checked }))} />
            <span>Comparison labels</span>
          </label>
        </div>
        <div className="spectra-selection-card" aria-label="Spectral selections">
          <div className="spectra-pane-title">
            <strong>{selectedPoint ? selectedPoint.label : "No stick selected"}</strong>
            <span>{selectedPoint ? `${formatNumber(selectedPoint.x, 3)} ${controls.axisUnit}` : "Selection"}</span>
          </div>
          <small>{selectedPoint ? `${formatNumber(selectedPoint.scaledIntensity, 4)} plotted intensity` : "Click a stick or marker to select it."}</small>
          <label>
            Name
            <input aria-label="Spectral selection name" value={selectionLabel} onChange={(event) => setSelectionLabel(event.target.value)} />
          </label>
          <button type="button" disabled={!selectedPoint} onClick={saveSelection}>Save named selection</button>
          <button type="button" disabled={!visiblePoints.length} onClick={saveVisibleRangeSelection}>Save visible range</button>
          <div className="spectra-selection-list">
            {savedSelections.map((selection) => (
              <span key={selection.id}>{selection.label}</span>
            ))}
          </div>
        </div>
        <div className="spectra-annotation-card" aria-label="Spectral annotations">
          <div className="spectra-pane-title">
            <strong>Annotations</strong>
            <span>{annotations.length} saved</span>
          </div>
          <small>{selectedPeak ? `Peak ${selectedPeakIndex! + 1} selected` : selectedPoint ? `${selectedPoint.label} selected` : "Select a stick, peak, or visible range."}</small>
          <label>
            Text
            <input aria-label="Spectral annotation text" value={annotationDraft} onChange={(event) => setAnnotationDraft(event.target.value)} placeholder="Manual peak/band note" />
          </label>
          <button type="button" disabled={!selectedPoint && !selectedPeak && !visiblePoints.length} onClick={addAnnotation}>Add annotation</button>
          <div className="spectra-annotation-list">
            {annotations.map((annotation) => (
              <button key={annotation.id} type="button" onClick={() => removeAnnotation(annotation.id)} title="Remove annotation">
                <strong>{annotation.label}</strong>
                <span>{annotation.text}</span>
              </button>
            ))}
          </div>
        </div>
      </aside>
    </section>
  );
}

function SpectralImportPanel({
  title,
  text,
  axisUnit,
  signalKind,
  error,
  onTitleChange,
  onTextChange,
  onAxisUnitChange,
  onSignalKindChange,
  onLoad,
  onFile
}: {
  title: string;
  text: string;
  axisUnit: SpectralAxisUnit;
  signalKind: SpectralSignalKind;
  error: string;
  onTitleChange: (value: string) => void;
  onTextChange: (value: string) => void;
  onAxisUnitChange: (value: SpectralAxisUnit) => void;
  onSignalKindChange: (value: SpectralSignalKind) => void;
  onLoad: () => void;
  onFile: (event: ChangeEvent<HTMLInputElement>) => void;
}) {
  return (
    <div className="spectra-import-panel" aria-label="Import reference spectrum">
      <div className="spectra-pane-title">
        <strong>Import</strong>
        <span>CSV / XY</span>
      </div>
      <label>
        Title
        <input aria-label="Imported spectrum title" value={title} onChange={(event) => onTitleChange(event.target.value)} />
      </label>
      <label>
        File
        <input aria-label="Imported spectrum file" type="file" accept=".csv,.xy,.txt,.dat" onChange={onFile} />
      </label>
      <label>
        Axis unit
        <select aria-label="Imported spectrum axis unit" value={axisUnit} onChange={(event) => onAxisUnitChange(event.target.value as SpectralAxisUnit)}>
          <option value="nm">nm</option>
          <option value="eV">eV</option>
          <option value="cm-1">cm-1</option>
          <option value="mT">mT</option>
          <option value="GHz">GHz</option>
          <option value="ppm">ppm</option>
          <option value="a.u.">a.u.</option>
        </select>
      </label>
      <label>
        Signal
        <select aria-label="Imported spectrum signal kind" value={signalKind} onChange={(event) => onSignalKindChange(event.target.value as SpectralSignalKind)}>
          <option value="generic-intensity">Generic intensity</option>
          <option value="oscillator-strength">Oscillator strength</option>
          <option value="rotatory-strength">Rotatory strength</option>
          <option value="ir-intensity">IR intensity</option>
          <option value="raman-activity">Raman activity</option>
        </select>
      </label>
      <textarea aria-label="Imported spectrum XY data" value={text} onChange={(event) => onTextChange(event.target.value)} placeholder={"x,y\n300,0.2\n310,0.4"} />
      <button type="button" onClick={onLoad}>Load imported spectrum</button>
      {error && <small className="spectra-import-error">{error}</small>}
    </div>
  );
}

function SpectraMasterPlot({
  activeDataset,
  compareDataset,
  comparisonCompatibility,
  activeStyle,
  compareStyle,
  residualStyle,
  labelControls,
  points,
  comparePoints,
  curve,
  compareCurve,
  residualCurve,
  peaks,
  selectedPeakIndex,
  selectedStickId,
  annotations,
  controls,
  showSticks,
  xMin,
  xMax,
  yMin,
  yMax,
  onSelectStick,
  onSelectPeak
}: {
  activeDataset: SpectralDataset | null;
  compareDataset: SpectralDataset | null;
  comparisonCompatibility: SpectralComparisonCompatibility;
  activeStyle: SpectralSeriesStyle;
  compareStyle: SpectralSeriesStyle;
  residualStyle: SpectralSeriesStyle;
  labelControls: MasterLabelControls;
  points: MasterStickPoint[];
  comparePoints: MasterStickPoint[];
  curve: SpectralCurvePoint[];
  compareCurve: SpectralCurvePoint[];
  residualCurve: SpectralCurvePoint[];
  peaks: SpectralPeak<MasterStickPoint>[];
  selectedPeakIndex: number | null;
  selectedStickId: string | null;
  annotations: MasterAnnotation[];
  controls: MasterControls;
  showSticks: boolean;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  onSelectStick: (id: string) => void;
  onSelectPeak: (index: number) => void;
}) {
  const width = 1080;
  const height = 520;
  const pad = { left: 72, right: 26, top: 34, bottom: 58 };
  const xSpan = Math.max(xMax - xMin, 1e-9);
  const ySpan = Math.max(yMax - yMin, 1e-9);
  const xScale = (value: number) => {
    const fraction = (value - xMin) / xSpan;
    const displayed = controls.reverseAxis ? 1 - fraction : fraction;
    return pad.left + displayed * (width - pad.left - pad.right);
  };
  const yScale = (value: number) => height - pad.bottom - ((value - yMin) / ySpan) * (height - pad.top - pad.bottom);
  const baseline = yScale(0);
  const activePath = spectralCurvePath(curve, xScale, yScale);
  const comparePath = spectralCurvePath(compareCurve, xScale, yScale);
  const residualPath = spectralCurvePath(residualCurve, xScale, yScale);
  const shouldLabel = (point: MasterStickPoint) => {
    if (labelControls.mode === "none" || labelControls.mode === "manual" || labelControls.target === "peaks") {
      return false;
    }
    if (labelControls.mode === "selected") {
      return point.key === selectedStickId;
    }
    if (labelControls.mode === "threshold") {
      const max = Math.max(...points.map((item) => Math.abs(item.scaledIntensity)), 1);
      return Math.abs(point.scaledIntensity) >= max * (labelControls.thresholdPercent / 100);
    }
    return labelControls.mode === "peaks";
  };
  const shouldLabelCompareStick = (point: MasterStickPoint) => {
    if (!labelControls.showComparisonLabels || labelControls.target === "peaks" || labelControls.mode === "none" || labelControls.mode === "manual") {
      return false;
    }
    const max = Math.max(...comparePoints.map((item) => Math.abs(item.scaledIntensity)), 1);
    return Math.abs(point.scaledIntensity) >= max * (labelControls.thresholdPercent / 100);
  };
  const peakLabels = labelControls.mode !== "none" && labelControls.mode !== "manual" && labelControls.target !== "sticks"
    ? peaks
      .map((peak, index) => ({ peak, index }))
      .filter(({ peak, index }) => labelControls.mode !== "selected" || index === selectedPeakIndex || peak.nearest?.key === selectedStickId)
      .slice(0, labelControls.maxLabels)
    : [];
  const annotationsInRange = annotations.filter((annotation) =>
    annotation.datasetId === activeDataset?.id && annotation.x >= xMin && annotation.x <= xMax
  );
  return (
    <svg
      id={MASTER_PLOT_ID}
      className="spectra-master-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Adaptive master spectra plot"
      data-active-dataset={activeDataset?.id ?? ""}
      data-comparison-dataset={compareDataset?.id ?? ""}
      data-axis-unit={controls.axisUnit}
      data-y-min={yMin}
      data-y-max={yMax}
      data-comparison-status={comparisonCompatibility.status}
      data-line-width={activeStyle.lineWidth}
      data-line-dash={activeStyle.dash}
    >
      <title>{activeDataset?.title ?? "Spectra master workbench"}</title>
      <desc>Adaptive spectral plot with parser-backed datasets, imported references, selections, and style controls. {comparisonCompatibility.reason}</desc>
      <rect x="0" y="0" width={width} height={height} className="chart-bg" />
      {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
        const value = xMin + tick * (xMax - xMin);
        const x = xScale(value);
        return (
          <g key={`x-${tick}`}>
            <line x1={x} x2={x} y1={pad.top} y2={height - pad.bottom} className="grid-line" />
            <text x={x} y={height - 24} textAnchor="middle" className="axis-label">{formatNumber(value, controls.axisUnit === "eV" ? 3 : 1)}</text>
          </g>
        );
      })}
      {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
        const value = yMin + tick * (yMax - yMin);
        const y = yScale(value);
        return (
          <g key={`y-${tick}`}>
            <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="grid-line" />
            <text x={pad.left - 12} y={y + 4} textAnchor="end" className="axis-label">{formatNumber(value, 3)}</text>
          </g>
        );
      })}
      <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis-line" />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis-line" />
      <line x1={pad.left} x2={width - pad.right} y1={baseline} y2={baseline} className="zero-spectrum-line" />
      {activeStyle.envelopeFill && activePath && (
        <path
          d={`${activePath} L ${xScale(xMax).toFixed(2)} ${baseline.toFixed(2)} L ${xScale(xMin).toFixed(2)} ${baseline.toFixed(2)} Z`}
          fill={activeStyle.color}
          opacity={activeStyle.fillOpacity}
        />
      )}
      {comparePath && (
        <path
          d={comparePath}
          fill="none"
          stroke={compareStyle.color}
          strokeWidth={compareStyle.lineWidth}
          strokeDasharray={dashArray(compareStyle.dash)}
          opacity={compareStyle.opacity}
          className="spectra-master-curve comparison"
        />
      )}
      {compareStyle.envelopeFill && comparePath && (
        <path
          d={`${comparePath} L ${xScale(xMax).toFixed(2)} ${baseline.toFixed(2)} L ${xScale(xMin).toFixed(2)} ${baseline.toFixed(2)} Z`}
          fill={compareStyle.color}
          opacity={compareStyle.fillOpacity}
        />
      )}
      {residualPath && (
        <path
          d={residualPath}
          fill="none"
          stroke={residualStyle.color}
          strokeWidth={residualStyle.lineWidth}
          strokeDasharray={dashArray(residualStyle.dash)}
          opacity={residualStyle.opacity}
          className="spectra-master-curve residual"
        />
      )}
      {activePath && (
        <path
          d={activePath}
          fill="none"
          stroke={activeStyle.color}
          strokeWidth={activeStyle.lineWidth}
          strokeDasharray={dashArray(activeStyle.dash)}
          opacity={activeStyle.opacity}
          className="spectra-master-curve active"
        />
      )}
      {showSticks && comparePoints.map((point) => (
        <g key={`compare-${point.key}`} className="spectra-master-stick comparison">
          <line
            x1={xScale(point.x)}
            x2={xScale(point.x)}
            y1={baseline}
            y2={yScale(point.scaledIntensity)}
            stroke={compareStyle.color}
            strokeWidth={Math.max(1, compareStyle.stickWidth)}
            opacity={Math.min(compareStyle.opacity, 0.52)}
          />
          {shouldLabelCompareStick(point) && (
            <text
              x={clamp(xScale(point.x), pad.left + 36, width - pad.right - 36)}
              y={Math.max(pad.top + 14, yScale(point.scaledIntensity) - 10)}
              textAnchor="middle"
              className="spectra-master-label comparison"
              style={{ fontSize: labelControls.fontSize }}
            >
              {stickAnnotation(point, labelControls.textSource, controls.axisUnit)}
            </text>
          )}
        </g>
      ))}
      {showSticks && points.map((point) => {
        const x = xScale(point.x);
        const y = yScale(point.scaledIntensity);
        const selected = point.key === selectedStickId;
        const labelIndex = points.filter(shouldLabel).findIndex((candidate) => candidate.key === point.key);
        const showLabel = shouldLabel(point) && labelIndex >= 0 && labelIndex < Math.max(1, labelControls.maxLabels);
        return (
          <g
            key={point.key}
            className={selected ? "spectra-master-stick selected" : "spectra-master-stick"}
            role="button"
            tabIndex={0}
            onClick={() => onSelectStick(point.key)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelectStick(point.key);
              }
            }}
          >
            <line
              x1={x}
              x2={x}
              y1={baseline}
              y2={y}
              stroke={activeStyle.color}
              strokeWidth={selected ? activeStyle.stickWidth + 1.5 : activeStyle.stickWidth}
              opacity={activeStyle.opacity}
            />
            {renderMarker(x, y, activeStyle, selected)}
            {showLabel && (
              <>
                {labelControls.showLeaders && <line x1={x} x2={clamp(x, pad.left + 36, width - pad.right - 36)} y1={y - 3} y2={Math.max(pad.top + 14, y - 15)} className="spectra-label-leader" />}
                <text
                  x={clamp(x, pad.left + 36, width - pad.right - 36)}
                  y={Math.max(pad.top + 14, y - 10)}
                  textAnchor="middle"
                  className="spectra-master-label"
                  style={{ fontSize: labelControls.fontSize }}
                >
                  {stickAnnotation(point, labelControls.textSource, controls.axisUnit)}
                </text>
              </>
            )}
          </g>
        );
      })}
      {peakLabels.map(({ peak, index }) => {
        const x = xScale(peak.x);
        const y = yScale(peak.y);
        const selected = index === selectedPeakIndex;
        return (
        <g key={`peak-${peak.x}-${index}`} className={selected ? "spectra-master-peak-label selected" : "spectra-master-peak-label"} role="button" tabIndex={0} onClick={() => onSelectPeak(index)} onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            onSelectPeak(index);
          }
        }}>
          <circle cx={x} cy={y} r={selected ? 5.5 : 4} fill={activeStyle.color} />
          {labelControls.showLeaders && <line x1={x} x2={clamp(x, pad.left + 42, width - pad.right - 42)} y1={y - 4} y2={Math.max(pad.top + 15, y - 20)} className="spectra-label-leader" />}
          <text x={clamp(x, pad.left + 42, width - pad.right - 42)} y={Math.max(pad.top + 15, y - 14)} textAnchor="middle" style={{ fontSize: labelControls.fontSize }}>
            {peakAnnotation(peak, index, labelControls.textSource, controls.axisUnit)}
          </text>
        </g>
        );
      })}
      {annotationsInRange.map((annotation, index) => {
        const x = xScale(annotation.x);
        const y = yScale(annotation.y);
        const labelX = clamp(x + 32 + (index % 3) * 18, pad.left + 54, width - pad.right - 70);
        const labelY = clamp(y - 28 - (index % 4) * 18, pad.top + 18, height - pad.bottom - 16);
        return (
          <g key={annotation.id} className="spectra-manual-annotation">
            <line x1={x} y1={y} x2={labelX - 6} y2={labelY + 3} stroke={annotation.color} />
            <circle cx={x} cy={y} r="3.8" fill={annotation.color} />
            <text x={labelX} y={labelY} textAnchor="start" style={{ fontSize: labelControls.fontSize }}>
              {annotation.text}
            </text>
          </g>
        );
      })}
      {activeStyle.legendVisible && (
        <g className="spectra-master-legend" transform={`translate(${pad.left + 8} ${pad.top + 8})`}>
          <rect x="0" y="0" width="290" height={compareDataset ? 72 : 48} rx="6" />
          <line x1="12" x2="52" y1="22" y2="22" stroke={activeStyle.color} strokeWidth={activeStyle.lineWidth} strokeDasharray={dashArray(activeStyle.dash)} />
          <text x="62" y="26">{activeDataset?.title ?? "Active spectrum"}</text>
          {compareDataset && (
            <>
              <line x1="12" x2="52" y1="50" y2="50" stroke={compareStyle.color} strokeWidth={compareStyle.lineWidth} strokeDasharray={dashArray(compareStyle.dash)} />
              <text x="62" y="54">{compareDataset.title}{comparisonCompatibility.status === "overlay-only" ? " (visual overlay)" : ""}</text>
            </>
          )}
        </g>
      )}
      <text x={width / 2} y={height - 8} textAnchor="middle" className="axis-title">{controls.axisUnit}</text>
      <text transform={`rotate(-90 24 ${height / 2})`} x={24} y={height / 2} textAnchor="middle" className="axis-title">{comparisonCompatibility.status === "overlay-only" ? "plotted signals / separate source units" : activeDataset?.primarySignal.label ?? "intensity"}</text>
    </svg>
  );
}

function SpectralInsightPanel({ rows }: { rows: Array<{ label: string; value: string; detail: string; tone: string }> }) {
  return (
    <section className="spectra-master-panel spectra-insights-panel">
      <div className="spectra-pane-title">
        <strong>Insights</strong>
        <span>Family-aware diagnostics</span>
      </div>
      <div className="spectra-insight-grid">
        {rows.map((row) => (
          <article key={row.label} className={`spectra-insight-card ${row.tone}`}>
            <span>{row.label}</span>
            <strong>{row.value}</strong>
            <small>{row.detail}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function SpectralComparisonPanel({ metrics, compareDataset, compatibility, axisUnit }: { metrics: ComparisonMetrics; compareDataset: SpectralDataset | null; compatibility: SpectralComparisonCompatibility; axisUnit: SpectralAxisUnit }) {
  return (
    <section className="spectra-master-panel spectra-comparison-panel">
      <div className="spectra-pane-title">
        <strong>Comparison</strong>
        <span>{compareDataset ? compareDataset.title : "No comparison dataset"}</span>
      </div>
      <p className="quiet-text">{compatibility.reason}</p>
      <div className="spectra-comparison-grid">
        <MetricCard label="Overlap" value={String(metrics.overlapCount)} />
        <MetricCard label="RMSE" value={formatNullable(metrics.rmse, 4)} />
        <MetricCard label="MAE" value={formatNullable(metrics.mae, 4)} />
        <MetricCard label="Cosine" value={formatNullable(metrics.cosine, 4)} />
        <MetricCard label="Residual max" value={formatNullable(metrics.maxResidual, 4)} />
        <MetricCard label={`Strongest peak-to-stick shift / ${axisUnit}`} value={formatNullable(metrics.suggestedShift, 3)} />
      </div>
    </section>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <article className="spectra-metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </article>
  );
}

function SpectralPeakTable({
  datasetId,
  peaks,
  controls,
  selectedPeakIndex,
  onSelectStick,
  onSelectPeak
}: {
  datasetId: string;
  peaks: SpectralPeak<MasterStickPoint>[];
  controls: MasterControls;
  selectedPeakIndex: number | null;
  onSelectStick: (id: string) => void;
  onSelectPeak: (index: number) => void;
}) {
  const rows = buildSpectralPeakTableRows(peaks, controls.axisUnit);
  return (
    <section className="spectra-master-panel spectra-peak-table">
      <div className="spectra-pane-title">
        <strong>Peaks</strong>
        <span>{peaks.length} resolved candidate(s)</span>
      </div>
      <TablePreview
        table={{ id: `${datasetId}-peaks`, title: "Spectral peaks", propertyKey: "spectra", path: "spectra.peaks", rows, columns: ["peak", "x", "axis_unit", "height", "lead", "contributors"] }}
        maxRows={12}
        defaultColumns={["peak", "x", "height", "lead", "contributors"]}
        columnLabels={{ x: `Position / ${controls.axisUnit}` }}
        rowKey={row => `${datasetId}-peak-${row.peak}`}
        isRowSelected={row => Number(row.peak) - 1 === selectedPeakIndex}
        selectionLabel="Select peak"
        onRowSelect={row => {
          const index = Number(row.peak) - 1;
          onSelectPeak(index);
          const point = peaks[index]?.nearest;
          if (point) onSelectStick(point.key);
        }}
        renderCell={(value, column) => column === "x" ? formatNumber(Number(value), controls.axisUnit === "eV" ? 3 : 1) : column === "height" ? formatNumber(Number(value), 4) : String(value ?? "Not reported")}
      />
    </section>
  );
}

function SpectralStickTable({
  dataset,
  points,
  controls,
  selectedStickId,
  onSelectStick
}: {
  dataset: SpectralDataset | null;
  points: MasterStickPoint[];
  controls: MasterControls;
  selectedStickId: string | null;
  onSelectStick: (id: string) => void;
}) {
  const rows = buildSpectralStickExportRows(dataset, points, controls.axisUnit);
  return (
    <section className="spectra-master-panel spectra-stick-table">
      <div className="spectra-pane-title">
        <strong>Transitions / modes</strong>
        <span>{points.length} visible stick(s)</span>
      </div>
      <TablePreview
        table={{ id: `${dataset?.id ?? "none"}-sticks`, title: "Spectral transitions and modes", propertyKey: dataset?.source.propertyKey ?? "spectra", path: dataset?.source.path ?? "spectra.sticks", rows, columns: MASTER_STICK_COLUMNS }}
        maxRows={25}
        defaultColumns={["label", "x", "intensity", "source_row"]}
        columnLabels={{ x: `Position / ${controls.axisUnit}`, intensity: "Plotted intensity", raw_x: "Native position", raw_axis_unit: "Native axis unit", raw_intensity: "Native intensity" }}
        rowKey={row => String(row.stick_id)}
        isRowSelected={row => row.stick_id === selectedStickId}
        selectionLabel="Select transition or mode"
        onRowSelect={row => onSelectStick(String(row.stick_id))}
        renderCell={(value, column) => column === "x" ? formatNumber(Number(value), controls.axisUnit === "eV" ? 3 : 1) : column === "intensity" ? formatNumber(Number(value), 5) : String(value ?? "Not reported")}
      />
    </section>
  );
}

function buildMasterStickPoints(dataset: SpectralDataset, controls: MasterControls, style: SpectralSeriesStyle): MasterStickPoint[] {
  const transformed = dataset.sticks
    .map((stick): MasterStickPoint | null => {
      const nativeX = transformedNativeX(stick.x, stick.xUnit, dataset, controls);
      const displayX = convertAxisValue(nativeX, stick.xUnit, controls.axisUnit);
      if (displayX === null) {
        return null;
      }
      return {
        key: stick.id,
        label: stick.label,
        datasetId: dataset.id,
        source: stick,
        rawX: stick.x,
        rawY: stick.value,
        x: displayX,
        scaledIntensity: stick.value * style.stickScale
      };
    })
    .filter((point): point is MasterStickPoint => point !== null);
  return transformed;
}

function buildImportedDisplayCurve(dataset: SpectralDataset, controls: MasterControls, style: SpectralSeriesStyle): SpectralCurvePoint[] {
  if (!dataset.importedCurve?.length) {
    return [];
  }
  const points = dataset.importedCurve
    .map((point) => {
      const nativeX = transformedNativeX(point.x, point.xUnit, dataset, controls);
      const x = convertAxisValue(nativeX, point.xUnit, controls.axisUnit);
      return x === null ? null : { x, y: point.y * style.stickScale };
    })
    .filter((point): point is SpectralCurvePoint => point !== null)
    .sort((left, right) => left.x - right.x);
  return points;
}

function processCurveForPlot(curve: SpectralCurvePoint[], controls: MasterControls): ProcessedCurveResult {
  let working = curve.slice().sort((left, right) => left.x - right.x);
  const steps: ProcessedCurveResult["steps"] = [];
  if (!working.length) {
    return { curve: [], denominator: 1, steps };
  }
  if (controls.baselineMode === "linear" && working.length > 1) {
    working = subtractLinearBaseline(working);
    steps.push({ step: "baseline", detail: "Linear endpoint baseline subtracted from the displayed curve." });
  }
  const smoothingWindow = sanitizeOddWindow(controls.smoothingWindow);
  if (smoothingWindow > 1) {
    working = smoothSpectralCurve(working, smoothingWindow);
    steps.push({ step: "smoothing", detail: `Moving-average smoothing window ${smoothingWindow} point(s).` });
  }
  if (controls.derivativeOrder > 0) {
    working = derivativeSpectralCurve(working, controls.derivativeOrder);
    steps.push({ step: "derivative", detail: `${controls.derivativeOrder === 1 ? "First" : "Second"} derivative of the displayed curve.` });
  }
  const denominator = curveNormalizationDenominator(working, controls);
  if (controls.normalization !== "raw") {
    working = working.map((point) => ({ ...point, y: point.y / denominator }));
    steps.push({ step: "normalization", detail: normalizationDetail(controls, denominator) });
  }
  return { curve: working, denominator, steps };
}

function subtractLinearBaseline(curve: SpectralCurvePoint[]) {
  const first = curve[0];
  const last = curve[curve.length - 1];
  const span = last.x - first.x || 1;
  return curve.map((point) => {
    const fraction = (point.x - first.x) / span;
    const baseline = first.y + fraction * (last.y - first.y);
    return { ...point, y: point.y - baseline };
  });
}

function smoothSpectralCurve(curve: SpectralCurvePoint[], requestedWindow: number) {
  const window = sanitizeOddWindow(requestedWindow);
  if (window <= 1 || curve.length < 3) {
    return curve;
  }
  const radius = Math.floor(window / 2);
  return curve.map((point, index) => {
    const slice = curve.slice(Math.max(0, index - radius), Math.min(curve.length, index + radius + 1));
    const y = slice.reduce((sum, item) => sum + item.y, 0) / Math.max(slice.length, 1);
    return { ...point, y };
  });
}

function derivativeSpectralCurve(curve: SpectralCurvePoint[], order: MasterDerivativeOrder) {
  let working = curve;
  for (let step = 0; step < order; step += 1) {
    working = working.map((point, index) => {
      const left = working[Math.max(0, index - 1)];
      const right = working[Math.min(working.length - 1, index + 1)];
      const dx = right.x - left.x || 1;
      return { ...point, y: (right.y - left.y) / dx };
    });
  }
  return working;
}

function curveNormalizationDenominator(curve: SpectralCurvePoint[], controls: MasterControls) {
  if (controls.normalization === "sum") {
    return positiveOrOne(curve.reduce((sum, point) => sum + Math.abs(point.y), 0));
  }
  if (controls.normalization === "area") {
    return positiveOrOne(integrateAbsSpectralCurve(curve));
  }
  if (controls.normalization === "value") {
    const x = controls.normalizationReferenceX ?? curve[Math.floor(curve.length / 2)]?.x ?? 0;
    return positiveOrOne(Math.abs(interpolateSpectralCurveY(curve, x)));
  }
  if (controls.normalization === "max") {
    return positiveOrOne(Math.max(...curve.map((point) => Math.abs(point.y)), 0));
  }
  return 1;
}

function normalizationDetail(controls: MasterControls, denominator: number) {
  if (controls.normalization === "area") {
    return `Absolute area normalized to 1 with denominator ${formatNumber(denominator, 6)}.`;
  }
  if (controls.normalization === "value") {
    return `Value-at-x normalization at ${formatNumber(controls.normalizationReferenceX, 3)} ${controls.axisUnit}; denominator ${formatNumber(denominator, 6)}.`;
  }
  if (controls.normalization === "sum") {
    return `Sum(abs y) normalized to 1 with denominator ${formatNumber(denominator, 6)}.`;
  }
  return `Maximum absolute signal normalized to 1 with denominator ${formatNumber(denominator, 6)}.`;
}

function scalePointsForNormalization(points: MasterStickPoint[], denominator: number) {
  const safeDenominator = positiveOrOne(denominator);
  return points.map((point) => ({ ...point, scaledIntensity: point.scaledIntensity / safeDenominator }));
}

function stickNormalizationDenominator(points: MasterStickPoint[], controls: MasterControls, curveDenominator: number) {
  if (controls.normalization === "raw") {
    return 1;
  }
  if (controls.normalization === "max") {
    return positiveOrOne(Math.max(...points.map((point) => Math.abs(point.scaledIntensity)), 0));
  }
  if (controls.normalization === "sum") {
    return positiveOrOne(points.reduce((sum, point) => sum + Math.abs(point.scaledIntensity), 0));
  }
  return curveDenominator;
}

function positiveOrOne(value: number) {
  return Number.isFinite(value) && value > 0 ? value : 1;
}

function transformedNativeX(value: number, unit: SpectralAxisUnit, dataset: SpectralDataset, controls: MasterControls) {
  if (dataset.family === "electronic" && unit === "eV") {
    return value + controls.shift;
  }
  if (dataset.family === "vibrational" && unit === "cm-1") {
    return value * controls.scale + controls.shift;
  }
  return value * controls.scale + controls.shift;
}

function defaultFwhmForAxis(dataset: SpectralDataset, axisUnit: SpectralAxisUnit) {
  const value = convertFwhmWidth(dataset.controls.defaultFwhm, dataset.controls.defaultFwhmUnit, axisUnit, dataset);
  const precision = axisUnit === "eV" ? 3 : 1;
  return roundNumber(Math.max(value, 1e-6), precision);
}

function convertFwhmWidth(value: number, from: SpectralAxisUnit, to: SpectralAxisUnit, dataset: SpectralDataset) {
  if (from === to) {
    return value;
  }
  if (from === "eV" && to === "cm-1") {
    return value * EV_TO_CM1;
  }
  if (from === "cm-1" && to === "eV") {
    return value / EV_TO_CM1;
  }
  if (to === "nm") {
    const centerEv = medianDatasetAxis(dataset, "eV") ?? 2.5;
    const halfWidthEv = from === "eV"
      ? value / 2
      : from === "cm-1"
        ? value / EV_TO_CM1 / 2
        : null;
    if (halfWidthEv !== null && centerEv > halfWidthEv) {
      const lowerNm = EV_NM_PRODUCT / (centerEv + halfWidthEv);
      const upperNm = EV_NM_PRODUCT / (centerEv - halfWidthEv);
      return Math.abs(upperNm - lowerNm);
    }
  }
  if (from === "nm" && (to === "eV" || to === "cm-1")) {
    const centerNm = medianDatasetAxis(dataset, "nm") ?? 400;
    const evWidth = EV_NM_PRODUCT * value / Math.max(centerNm ** 2, 1e-9);
    return to === "cm-1" ? evWidth * EV_TO_CM1 : evWidth;
  }
  return value;
}

function medianDatasetAxis(dataset: SpectralDataset, unit: SpectralAxisUnit) {
  const values = dataset.sticks
    .map((stick) => convertAxisValue(stick.x, stick.xUnit, unit))
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
    .sort((left, right) => left - right);
  if (!values.length) {
    return null;
  }
  const mid = Math.floor(values.length / 2);
  return values.length % 2 === 0 ? (values[mid - 1] + values[mid]) / 2 : values[mid];
}

function buildInsightRows(
  dataset: SpectralDataset | null,
  points: MasterStickPoint[],
  peaks: SpectralPeak<MasterStickPoint>[],
  curve: SpectralCurvePoint[],
  comparison: ComparisonMetrics,
  controls: MasterControls
) {
  if (!dataset) {
    return [];
  }
  const strongest = points.slice().sort((left, right) => Math.abs(right.scaledIntensity) - Math.abs(left.scaledIntensity))[0] ?? null;
  const darkCount = dataset.family === "electronic"
    ? points.filter((point) => Math.abs(point.rawY) < 1e-4).length
    : 0;
  const lowModes = dataset.family === "vibrational"
    ? dataset.diagnostics?.lowFrequencyModeCount ?? points.filter((point) => point.rawX > 0 && point.rawX < 100).length
    : 0;
  const imaginaryModeCount = dataset.family === "vibrational" ? dataset.diagnostics?.imaginaryModeCount ?? 0 : 0;
  const nearZeroModeCount = dataset.family === "vibrational" ? dataset.diagnostics?.nearZeroModeCount ?? 0 : 0;
  const signed = dataset.primarySignal.signed ? "signed signal" : "positive signal";
  const area = integrateAbsSpectralCurve(curve);
  return [
    {
      label: dataset.family === "vibrational" ? "Strongest mode" : "Strongest stick",
      value: strongest ? strongest.label : "N/A",
      detail: strongest ? `${formatNumber(strongest.x, controls.axisUnit === "eV" ? 3 : 1)} ${controls.axisUnit}; ${formatNumber(strongest.scaledIntensity, 4)} plotted.` : "No visible stick.",
      tone: strongest ? "ok" : "missing"
    },
    {
      label: "Resolved peaks",
      value: String(peaks.length),
      detail: "Envelope maxima under the current line shape, FWHM, range, and cutoff.",
      tone: peaks.length ? "ok" : "warn"
    },
    {
      label: "Integrated area",
      value: formatNumber(area, 4),
      detail: `Absolute envelope area in the active ${controls.axisUnit} axis.`,
      tone: "ok"
    },
    {
      label: dataset.family === "electronic" ? "Dark transitions" : "Imaginary / low modes",
      value: dataset.family === "electronic" ? String(darkCount) : `${imaginaryModeCount} / ${lowModes}`,
      detail: dataset.family === "electronic"
        ? "Oscillator/rotatory rows near zero in the visible range."
        : vibrationalModeDiagnosticDetail(dataset, lowModes, nearZeroModeCount),
      tone: darkCount || imaginaryModeCount || lowModes ? "warn" : "ok"
    },
    {
      label: "Signal type",
      value: dataset.primarySignal.label,
      detail: `${signed}; ${dataset.primarySignal.unit}.`,
      tone: dataset.primarySignal.signed ? "warn" : "ok"
    },
    {
      label: "Comparison fit",
      value: comparison.rmse === null ? "N/A" : formatNumber(comparison.rmse, 4),
      detail: comparison.overlapCount ? `${comparison.overlapCount} overlap samples; cosine ${formatNullable(comparison.cosine, 3)}.` : "Choose a comparison dataset to calculate residuals.",
      tone: comparison.overlapCount ? "ok" : "missing"
    }
  ];
}

function vibrationalModeDiagnosticDetail(dataset: SpectralDataset, lowModes: number, nearZeroModeCount: number) {
  const imaginaryFrequencies = dataset.diagnostics?.imaginaryModeFrequenciesCm1 ?? [];
  if (imaginaryFrequencies.length) {
    return `Negative frequencies: ${imaginaryFrequencies.map((frequency) => `${formatNumber(frequency, 1)} cm-1`).join(", ")}. Inspect geometry and Hessian before interpreting IR/Raman bands.`;
  }
  return `No parser-reported imaginary modes. ${lowModes} mode(s) below 100 cm-1; ${nearZeroModeCount} near-zero mode(s) need entropy and assignment care.`;
}

function buildControlWarnings(dataset: SpectralDataset | null, controls: MasterControls, importError: string) {
  const warnings: string[] = [];
  if (!dataset) {
    return warnings;
  }
  if (controls.axisUnit === "nm" && Math.abs(controls.shift) > 1e-9 && dataset.family === "electronic") {
    warnings.push("Energy shifts are applied before wavelength conversion; nm shifts are nonlinear.");
  }
  if (dataset.kind === "vibrational-raman") {
    warnings.push("Raman activity is not experimental Raman intensity without laser and temperature assumptions.");
  }
  if (dataset.family === "vibrational" && (Math.abs(controls.scale - 1) > 1e-9 || Math.abs(controls.shift) > 1e-9)) {
    warnings.push("Frequency scale and shift are model assumptions and must travel with exports.");
  }
  if (controls.baselineMode !== "none") {
    warnings.push("Baseline correction is display-side processing; export raw and processed curves together.");
  }
  if (controls.smoothingWindow > 1 || controls.derivativeOrder > 0) {
    warnings.push("Smoothing and derivatives alter plotted intensities and must be reported as post-processing.");
  }
  if (controls.normalization === "value" && controls.normalizationReferenceX === null) {
    warnings.push("Value-at-x normalization is using the curve midpoint until a reference x is provided.");
  }
  if (dataset.family === "vibrational" && (dataset.diagnostics?.imaginaryModeCount ?? 0) > 0) {
    warnings.push(`Parser reports ${dataset.diagnostics?.imaginaryModeCount} imaginary/negative mode(s); inspect the Hessian before interpreting IR/Raman bands.`);
  }
  if (dataset.source.adapter === "imported-xy") {
    warnings.push("Imported reference data use the declared unit; metadata were not inferred from raw text.");
  }
  warnings.push("Broadening is a visualization/simulation assumption, not an ab initio linewidth.");
  if (importError) {
    warnings.push(importError);
  }
  return Array.from(new Set(warnings));
}

function buildPlotRows(dataset: SpectralDataset | null, curve: SpectralCurvePoint[], points: MasterStickPoint[], peaks: SpectralPeak<MasterStickPoint>[], controls: MasterControls) {
  return [
    ...curve.map((point, index) => ({
      row_type: "curve",
      dataset: dataset?.title ?? "N/A",
      point_index: index + 1,
      x: point.x,
      y: point.y,
      axis_unit: controls.axisUnit,
      signal: dataset?.primarySignal.label ?? "N/A"
    })),
    ...points.map((point, index) => ({
      row_type: "stick",
      dataset: dataset?.title ?? "N/A",
      point_index: index + 1,
      label: point.label,
      x: point.x,
      y: point.scaledIntensity,
      raw_x: point.rawX,
      raw_y: point.rawY,
      raw_axis_unit: point.source.xUnit,
      raw_signal_unit: dataset?.primarySignal.unit ?? "Not reported",
      axis_unit: controls.axisUnit,
      source_row: point.source.sourceRowIndex + 1
    })),
    ...peaks.map((peak, index) => ({
      row_type: "peak",
      dataset: dataset?.title ?? "N/A",
      point_index: index + 1,
      label: peak.nearest?.label ?? "N/A",
      x: peak.x,
      y: peak.y,
      axis_unit: controls.axisUnit
    }))
  ];
}

const MASTER_PLOT_COLUMNS = ["row_type", "dataset", "point_index", "label", "x", "y", "axis_unit", "raw_x", "raw_y", "raw_axis_unit", "raw_signal_unit", "signal", "source_row"];
const MASTER_STICK_COLUMNS = ["dataset", "dataset_id", "stick_id", "label", "x", "axis_unit", "intensity", "raw_x", "raw_axis_unit", "raw_intensity", "raw_signal_unit", "source_row", "source_property", "source_path", "source_table_id", "signal"];
const MASTER_PEAK_COLUMNS = ["peak", "x", "y", "lead", "contributors"];
const MASTER_BAND_COLUMNS = ["band", "center", "height", "area", "fwhm", "left", "right", "lead", "contributors"];
const MASTER_SELECTION_COLUMNS = ["selection", "dataset_id", "stick_id", "label", "x", "intensity", "range_min", "range_max", "created_at"];
const MASTER_ANNOTATION_COLUMNS = ["annotation_id", "dataset_id", "target", "target_id", "label", "text", "x", "y", "axis_unit", "color", "created_at"];
const MASTER_COMPARISON_COLUMNS = ["metric", "value", "axis_unit", "comparison_status", "comparison_note"];

function buildPeakRows(peaks: SpectralPeak<MasterStickPoint>[]) {
  return peaks.map((peak, index) => ({
    peak: index + 1,
    x: peak.x,
    y: peak.y,
    lead: peak.nearest?.label ?? "N/A",
    contributors: peak.contributors.map((item) => `${item.label} ${formatNumber(item.fraction * 100, 1)}%`).join("; ")
  }));
}

function buildBandRows(peaks: SpectralPeak<MasterStickPoint>[], curve: SpectralCurvePoint[]) {
  return peaks.map((peak, index) => ({
    band: index + 1,
    center: peak.x,
    height: peak.y,
    area: integrateAbsSpectralCurve(curve.filter((point) => point.x >= bandLeftBoundary(peaks, index, curve) && point.x <= bandRightBoundary(peaks, index, curve))),
    fwhm: estimatePeakFwhm(curve, peak),
    left: bandLeftBoundary(peaks, index, curve),
    right: bandRightBoundary(peaks, index, curve),
    lead: peak.nearest?.label ?? "N/A",
    contributors: peak.contributors.map((item) => `${item.label} ${formatNumber(item.fraction * 100, 1)}%`).join("; ")
  }));
}

function bandLeftBoundary(peaks: SpectralPeak<MasterStickPoint>[], index: number, curve: SpectralCurvePoint[]) {
  if (!curve.length) {
    return peaks[index]?.x ?? 0;
  }
  const previous = peaks[index - 1]?.x;
  return previous === undefined ? curve[0].x : (previous + peaks[index].x) / 2;
}

function bandRightBoundary(peaks: SpectralPeak<MasterStickPoint>[], index: number, curve: SpectralCurvePoint[]) {
  if (!curve.length) {
    return peaks[index]?.x ?? 0;
  }
  const next = peaks[index + 1]?.x;
  return next === undefined ? curve[curve.length - 1].x : (next + peaks[index].x) / 2;
}

function estimatePeakFwhm(curve: SpectralCurvePoint[], peak: SpectralPeak<MasterStickPoint>) {
  const halfHeight = Math.abs(peak.y) / 2;
  if (!curve.length || halfHeight <= 0) {
    return null;
  }
  const peakIndex = curve.reduce((best, point, index) =>
    Math.abs(point.x - peak.x) < Math.abs(curve[best].x - peak.x) ? index : best,
  0);
  let leftX = curve[0].x;
  for (let index = peakIndex; index > 0; index -= 1) {
    if (Math.abs(curve[index].y) <= halfHeight) {
      leftX = curve[index].x;
      break;
    }
  }
  let rightX = curve[curve.length - 1].x;
  for (let index = peakIndex; index < curve.length; index += 1) {
    if (Math.abs(curve[index].y) <= halfHeight) {
      rightX = curve[index].x;
      break;
    }
  }
  return Math.abs(rightX - leftX);
}

function buildSelectionRows(selections: SpectralSelectionSet[], points: MasterStickPoint[]) {
  return selections.flatMap((selection) =>
    selection.stickIds.map((stickId) => {
      const point = points.find((candidate) => candidate.key === stickId);
      return {
        selection: selection.label,
        dataset_id: selection.datasetId,
        stick_id: stickId,
        label: point?.label ?? "N/A",
        x: point?.x ?? null,
        intensity: point?.scaledIntensity ?? null,
        range_min: selection.range?.[0] ?? null,
        range_max: selection.range?.[1] ?? null,
        created_at: selection.createdAt
      };
    })
  );
}

function buildComparisonRows(metrics: ComparisonMetrics) {
  return [
    { metric: "overlap_count", value: metrics.overlapCount },
    { metric: "rmse", value: metrics.rmse },
    { metric: "mae", value: metrics.mae },
    { metric: "cosine", value: metrics.cosine },
    { metric: "mean_residual", value: metrics.meanResidual },
    { metric: "max_residual", value: metrics.maxResidual },
    { metric: "suggested_shift", value: metrics.suggestedShift }
  ];
}

function buildImportedRows(dataset: SpectralDataset | null) {
  return (dataset?.importedCurve ?? []).map((point) => ({
    x: point.x,
    y: point.y,
    x_unit: point.xUnit
  }));
}

function buildAnnotationRows(annotations: MasterAnnotation[]) {
  return annotations.map((annotation) => ({
    annotation_id: annotation.id,
    dataset_id: annotation.datasetId,
    target: annotation.target,
    target_id: annotation.targetId,
    label: annotation.label,
    text: annotation.text,
    x: annotation.x,
    y: annotation.y,
    axis_unit: annotation.axisUnit,
    color: annotation.color,
    created_at: annotation.createdAt
  }));
}

function buildMarkdownReport(
  dataset: SpectralDataset | null,
  compareDataset: SpectralDataset | null,
  insights: Array<{ label: string; value: string; detail: string }>,
  warnings: string[],
  comparison: ComparisonMetrics,
  annotations: MasterAnnotation[],
  processingSteps: Array<{ step: string; detail: string }>
) {
  return [
    `# Spectra Master Workbench Report`,
    ``,
    `Active dataset: ${dataset?.title ?? "N/A"}`,
    `Comparison dataset: ${compareDataset?.title ?? "none"}`,
    ``,
    `## Insights`,
    ...insights.map((item) => `- ${item.label}: ${item.value}. ${item.detail}`),
    ``,
    `## Comparison`,
    `- RMSE: ${formatNullable(comparison.rmse, 4)}`,
    `- MAE: ${formatNullable(comparison.mae, 4)}`,
    `- Cosine: ${formatNullable(comparison.cosine, 4)}`,
    `- Suggested shift: ${formatNullable(comparison.suggestedShift, 4)}`,
    ``,
    `## Processing`,
    ...(processingSteps.length ? processingSteps.map((step) => `- ${step.step}: ${step.detail}`) : [`- No display-side processing beyond line-shape broadening.`]),
    ``,
    `## Annotations`,
    ...(annotations.length ? annotations.map((annotation) => `- ${annotation.label}: ${annotation.text} (${formatNumber(annotation.x, 3)} ${annotation.axisUnit})`) : [`- No manual annotations.`]),
    ``,
    `## Caveats`,
    ...warnings.map((warning) => `- ${warning}`)
  ].join("\n");
}

function stickAnnotation(point: MasterStickPoint, mode: SpectralAnnotationMode, axisUnit: SpectralAxisUnit) {
  if (mode === "none") {
    return "";
  }
  if (mode === "state" || mode === "mode" || mode === "assignment" || mode === "custom") {
    return point.label;
  }
  if (mode === "intensity") {
    return formatNumber(point.scaledIntensity, 3);
  }
  return `${formatNumber(point.x, axisUnit === "eV" ? 3 : 1)} ${axisUnit}`;
}

function peakAnnotation(peak: SpectralPeak<MasterStickPoint>, index: number, mode: SpectralAnnotationMode, axisUnit: SpectralAxisUnit) {
  if (mode === "none") {
    return "";
  }
  if (mode === "state" || mode === "mode" || mode === "assignment" || mode === "custom") {
    return peak.nearest?.label ?? `Peak ${index + 1}`;
  }
  if (mode === "intensity") {
    return formatNumber(peak.y, 3);
  }
  return `${formatNumber(peak.x, axisUnit === "eV" ? 3 : 1)} ${axisUnit}`;
}

function renderMarker(x: number, y: number, style: SpectralSeriesStyle, selected: boolean) {
  const size = selected ? style.markerSize + 1.5 : style.markerSize;
  const common = {
    fill: "#ffffff",
    stroke: style.color,
    strokeWidth: selected ? 2.5 : 1.7,
    opacity: style.opacity
  };
  if (style.markerShape === "square") {
    return <rect x={x - size / 2} y={y - size / 2} width={size} height={size} {...common} />;
  }
  if (style.markerShape === "diamond") {
    return <rect x={x - size / 2} y={y - size / 2} width={size} height={size} transform={`rotate(45 ${x} ${y})`} {...common} />;
  }
  if (style.markerShape === "tick") {
    return <line x1={x - size} x2={x + size} y1={y} y2={y} stroke={style.color} strokeWidth={selected ? 3 : 2} opacity={style.opacity} />;
  }
  return <circle cx={x} cy={y} r={size} {...common} />;
}

function dashArray(dash: SpectralSeriesStyle["dash"]) {
  if (dash === "dashed") {
    return "9 6";
  }
  if (dash === "dotted") {
    return "2 5";
  }
  return undefined;
}

function sanitizeStylePatch(value: Partial<SpectralSeriesStyle>): Partial<SpectralSeriesStyle> {
  return {
    color: typeof value.color === "string" ? value.color : undefined,
    lineWidth: numericOrUndefined(value.lineWidth),
    dash: value.dash === "solid" || value.dash === "dashed" || value.dash === "dotted" ? value.dash : undefined,
    opacity: numericOrUndefined(value.opacity),
    markerShape: value.markerShape === "circle" || value.markerShape === "square" || value.markerShape === "diamond" || value.markerShape === "tick" ? value.markerShape : undefined,
    markerSize: numericOrUndefined(value.markerSize),
    stickWidth: numericOrUndefined(value.stickWidth),
    stickScale: numericOrUndefined(value.stickScale),
    envelopeFill: typeof value.envelopeFill === "boolean" ? value.envelopeFill : undefined,
    fillOpacity: numericOrUndefined(value.fillOpacity),
    labelMode: value.labelMode === "none" || value.labelMode === "peaks" || value.labelMode === "selected" || value.labelMode === "threshold" || value.labelMode === "manual" ? value.labelMode : undefined,
    annotationMode: value.annotationMode === "none" || value.annotationMode === "state" || value.annotationMode === "mode" || value.annotationMode === "axis" || value.annotationMode === "intensity" || value.annotationMode === "assignment" || value.annotationMode === "custom" ? value.annotationMode : undefined,
    legendVisible: typeof value.legendVisible === "boolean" ? value.legendVisible : undefined
  };
}

function numericOrUndefined(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function parseOptionalNumberInput(value: string) {
  if (value.trim() === "") {
    return null;
  }
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
}

function parseFiniteNumberInput(value: string, fallback: number) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : fallback;
}

function sanitizeOddWindow(value: number) {
  const integer = Math.max(1, Math.min(41, Math.round(value)));
  return integer % 2 === 0 ? integer + 1 : integer;
}

function finiteOr(value: number | null | undefined, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function formatNumber(value: unknown, digits: number) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "N/A";
}

function roundNumber(value: number, digits: number) {
  const scale = 10 ** digits;
  return Math.round(value * scale) / scale;
}

function formatNullable(value: number | null, digits: number) {
  return value === null ? "N/A" : formatNumber(value, digits);
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function downloadCsv(filename: string, rows: Record<string, unknown>[], columns: string[]) {
  downloadFile(filename, "text/csv", rowsToCsv(rows, columns));
}

function rowsToCsv(rows: Record<string, unknown>[], columns: string[]) {
  const header = columns.map(csvEscape).join(",");
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(","));
  return [header, ...body].join("\n");
}

function csvEscape(value: unknown) {
  const text = csvCellText(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function csvCellText(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return JSON.stringify(value);
}

function downloadFile(filename: string, mimeType: string, content: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function downloadSvgElement(elementId: string, filename: string) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvg(svg);
  downloadFile(filename, "image/svg+xml;charset=utf-8", source);
}

function downloadSvgElementAsPng(elementId: string, filename: string, scale = 2) {
  const svg = document.getElementById(elementId);
  if (!(svg instanceof SVGElement)) {
    return;
  }
  const source = serializeSvg(svg);
  const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml;charset=utf-8" }));
  const image = new Image();
  image.onload = () => {
    const viewBox = svg.getAttribute("viewBox")?.split(/\s+/).map(Number);
    const width = viewBox && viewBox.length === 4 ? viewBox[2] : svg.clientWidth || 1200;
    const height = viewBox && viewBox.length === 4 ? viewBox[3] : svg.clientHeight || 700;
    const safeScale = clamp(scale, 1, 8);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * safeScale));
    canvas.height = Math.max(1, Math.round(height * safeScale));
    const context = canvas.getContext("2d");
    if (!context) {
      URL.revokeObjectURL(url);
      return;
    }
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    const link = document.createElement("a");
    link.href = canvas.toDataURL("image/png");
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };
  image.onerror = () => URL.revokeObjectURL(url);
  image.src = url;
}

function serializeSvg(svg: SVGElement) {
  const clone = svg.cloneNode(true) as SVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const viewBox = clone.getAttribute("viewBox")?.split(/\s+/).map(Number);
  if (viewBox && viewBox.length === 4) {
    clone.setAttribute("width", String(viewBox[2]));
    clone.setAttribute("height", String(viewBox[3]));
  }
  return `<?xml version="1.0" encoding="utf-8"?>\n${new XMLSerializer().serializeToString(clone)}`;
}
