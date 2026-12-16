import type { SpectralAxisUnit, SpectralDataset } from "../workbenchModules/spectralDatasets";
import { interpolateSpectralCurveY } from "./spectralKernels";
import type { SpectralCurvePoint, SpectralPeak, SpectralStickPoint } from "./spectralKernels";

export type MasterStickPoint = SpectralStickPoint & {
  datasetId: string;
  source: SpectralDataset["sticks"][number];
  rawX: number;
  rawY: number;
};

export const SPECTRAL_BLOCK_EXPORT_COLUMNS = ["source_block", "source_block_title", "source_kind", "soc_corrected", "source_record_json"];

export type SpectralComparisonCompatibility = {
  status: "none" | "incompatible-axis" | "overlay-only" | "quantitative";
  canOverlay: boolean;
  canCalculateMetrics: boolean;
  reason: string;
};

export type ComparisonMetrics = {
  overlapCount: number;
  rmse: number | null;
  mae: number | null;
  cosine: number | null;
  meanResidual: number | null;
  maxResidual: number | null;
  suggestedShift: number | null;
  residualCurve: SpectralCurvePoint[];
};

export function convertSpectralAxisValue(value: number, from: SpectralAxisUnit, to: SpectralAxisUnit) {
  if (from === to) return value;
  const ev = from === "eV" ? value : from === "nm" && value > 0 ? 1239.841984 / value : from === "cm-1" ? value / 8065.544005 : null;
  if (ev === null) return null;
  if (to === "eV") return ev;
  if (to === "nm") return ev > 0 ? 1239.841984 / ev : null;
  if (to === "cm-1") return ev * 8065.544005;
  return null;
}

export function spectralComparisonCompatibility(
  active: SpectralDataset | null,
  comparison: SpectralDataset | null,
  axisUnit: SpectralAxisUnit
): SpectralComparisonCompatibility {
  if (!active || !comparison) return { status: "none", canOverlay: false, canCalculateMetrics: false, reason: "Choose a comparison dataset." };
  const supportsAxis = (dataset: SpectralDataset) => dataset.primaryAxis.unit === axisUnit || dataset.primaryAxis.transformableUnits.includes(axisUnit);
  if (!supportsAxis(active) || !supportsAxis(comparison)) {
    return { status: "incompatible-axis", canOverlay: false, canCalculateMetrics: false, reason: `Comparison unavailable: both datasets must support the displayed ${axisUnit} axis.` };
  }
  const unit = (dataset: SpectralDataset) => dataset.primarySignal.unit.trim().toLowerCase();
  const unspecifiedUnit = (value: string) => !value || ["imported units", "unknown", "not reported", "a.u.", "au", "arbitrary units"].includes(value);
  if (active.primarySignal.kind !== comparison.primarySignal.kind || active.primarySignal.signed !== comparison.primarySignal.signed) {
    return { status: "overlay-only", canOverlay: true, canCalculateMetrics: false, reason: "Visual overlay only: the datasets report different signal quantities. Residuals and numerical comparison scores are unavailable." };
  }
  if (active.primarySignal.kind === "generic-intensity" || unspecifiedUnit(unit(active)) || unspecifiedUnit(unit(comparison)) || unit(active) !== unit(comparison)) {
    return { status: "overlay-only", canOverlay: true, canCalculateMetrics: false, reason: "Visual overlay only: matching signal units have not been established. Residuals and numerical comparison scores are unavailable." };
  }
  return { status: "quantitative", canOverlay: true, canCalculateMetrics: true, reason: `Matching signal quantity and units (${active.primarySignal.unit}); metrics describe the processed curves in their shared displayed range.` };
}

export function spectralYDomain(values: number[], signedSignal: boolean) {
  const finiteValues = values.filter(Number.isFinite);
  const maximum = Math.max(...finiteValues.map(value => Math.abs(value)), 0) || 1;
  return { min: signedSignal || finiteValues.some(value => value < 0) ? -maximum * 1.1 : 0, max: maximum * 1.14 };
}

export function buildSpectralStickExportRows(dataset: SpectralDataset | null, points: MasterStickPoint[], axisUnit: SpectralAxisUnit): Record<string, unknown>[] {
  return points.map(point => ({
    dataset: dataset?.title ?? "N/A",
    dataset_id: point.datasetId,
    stick_id: point.key,
    label: point.label,
    x: point.x,
    axis_unit: axisUnit,
    intensity: point.scaledIntensity,
    raw_x: point.rawX,
    raw_axis_unit: point.source.xUnit,
    raw_intensity: point.rawY,
    raw_signal_unit: dataset?.primarySignal.unit ?? "Not reported",
    source_row: point.source.sourceRowIndex + 1,
    source_property: dataset?.source.propertyKey ?? null,
    source_path: dataset?.source.path ?? null,
    source_table_id: dataset?.source.tableId ?? null,
    signal: dataset?.primarySignal.label ?? point.source.signalKind,
    ...(dataset?.source.block ? {
      source_block: dataset.source.block.key,
      source_block_title: dataset.source.block.title,
      source_kind: point.source.metadata.spectrumKind,
      soc_corrected: point.source.metadata.socCorrected,
      source_record_json: point.source.metadata.sourceRow
    } : {})
  }));
}

export function buildSpectralPeakTableRows(peaks: SpectralPeak<MasterStickPoint>[], axisUnit: SpectralAxisUnit): Record<string, unknown>[] {
  return peaks.map((peak, index) => ({
    peak: index + 1,
    x: peak.x,
    axis_unit: axisUnit,
    height: peak.y,
    lead: peak.nearest?.label ?? "Not reported",
    contributors: peak.contributors.map(item => `${item.label} ${(item.fraction * 100).toFixed(1)}%`).join("; ")
  }));
}

export function buildSpectralComparisonMetrics(
  activeCurve: SpectralCurvePoint[],
  compareCurve: SpectralCurvePoint[],
  peaks: SpectralPeak<MasterStickPoint>[],
  comparePoints: MasterStickPoint[],
  compatibility: SpectralComparisonCompatibility
): ComparisonMetrics {
  const empty: ComparisonMetrics = { overlapCount: 0, rmse: null, mae: null, cosine: null, meanResidual: null, maxResidual: null, suggestedShift: null, residualCurve: [] };
  if (!compatibility.canCalculateMetrics || activeCurve.length < 2 || compareCurve.length < 2) return empty;
  const min = Math.max(activeCurve[0].x, compareCurve[0].x);
  const max = Math.min(activeCurve[activeCurve.length - 1].x, compareCurve[compareCurve.length - 1].x);
  const residualCurve = activeCurve.filter(point => point.x >= min && point.x <= max)
    .map(point => ({ x: point.x, y: point.y - interpolateSpectralCurveY(compareCurve, point.x) }));
  if (!residualCurve.length) return empty;
  const activeVector = residualCurve.map(point => interpolateSpectralCurveY(activeCurve, point.x));
  const compareVector = residualCurve.map(point => interpolateSpectralCurveY(compareCurve, point.x));
  const sq = residualCurve.reduce((sum, point) => sum + point.y ** 2, 0);
  const abs = residualCurve.reduce((sum, point) => sum + Math.abs(point.y), 0);
  const dot = activeVector.reduce((sum, value, index) => sum + value * compareVector[index], 0);
  const normA = Math.sqrt(activeVector.reduce((sum, value) => sum + value ** 2, 0));
  const normB = Math.sqrt(compareVector.reduce((sum, value) => sum + value ** 2, 0));
  const primaryPeak = peaks.slice().sort((left, right) => Math.abs(right.y) - Math.abs(left.y))[0] ?? null;
  const comparePeak = comparePoints.slice().sort((left, right) => Math.abs(right.scaledIntensity) - Math.abs(left.scaledIntensity))[0] ?? null;
  return {
    overlapCount: residualCurve.length,
    rmse: Math.sqrt(sq / residualCurve.length),
    mae: abs / residualCurve.length,
    cosine: normA && normB ? dot / (normA * normB) : null,
    meanResidual: residualCurve.reduce((sum, point) => sum + point.y, 0) / residualCurve.length,
    maxResidual: Math.max(...residualCurve.map(point => Math.abs(point.y))),
    suggestedShift: primaryPeak && comparePeak ? comparePeak.x - primaryPeak.x : null,
    residualCurve
  };
}
