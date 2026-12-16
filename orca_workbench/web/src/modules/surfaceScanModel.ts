import type { SurfaceScanPoint as BasePoint, SurfaceScanStructureFrame as BaseFrame } from "../workbenchDomain";
import { getArray, firstNumber, toNumber, stringOrNull } from "./workbenchShared";

export type SurfaceScanPoint = Omit<BasePoint, "energy" | "coord" | "coordinateValues"> & {
  energy: number | null;
  coord: number | null;
  coordinateValues: Array<number | null>;
  coordinateIndex: number;
  coordinateLabel: string;
  reportedStep: number | null;
  row: number;
  sourceRecord: Record<string, unknown>;
};
export type SurfaceScanStructureFrame = BaseFrame & { reportedFrame: number | null };

export function buildSurfaceScanPoints(steps: Record<string, unknown>[], coordinateIndex = 0): SurfaceScanPoint[] {
  return steps.map((sourceRecord, index) => {
    const coordinateValues = getArray(sourceRecord.coordinate_values).map(toNumber);
    const coordinateLabels = getArray(sourceRecord.coordinate_labels).map(value => typeof value === "string" ? value : "");
    const reportedStep = toNumber(sourceRecord.step);
    const actualEnergy = toNumber(sourceRecord.relative_actual_energy_kcal_mol);
    const scfEnergy = toNumber(sourceRecord.relative_scf_energy_kcal_mol);
    return {
      step: reportedStep ?? index + 1, reportedStep, row: index + 1,
      coord: coordinateIndex === -1 ? reportedStep : coordinateValues[coordinateIndex] ?? null,
      coordinateIndex,
      coordinateLabel: coordinateIndex === -1 ? "Scan step" : coordinateLabels[coordinateIndex] || `Coordinate ${coordinateIndex + 1}`,
      coordinateValues, coordinateLabels, actualEnergy, scfEnergy,
      actualEnergyEh: toNumber(sourceRecord.actual_energy_Eh),
      scfEnergyEh: toNumber(sourceRecord.scf_energy_Eh),
      energy: firstNumber(actualEnergy, scfEnergy),
      optimizedXyzFile: stringOrNull(sourceRecord.optimized_xyz_file),
      structureFrame: toNumber(sourceRecord.structure_frame), sourceRecord
    };
  });
}

export function findSurfaceScanFrame(frames: SurfaceScanStructureFrame[], point: SurfaceScanPoint) {
  if (point.structureFrame !== null) {
    const candidates = frames.filter(frame => frame.reportedFrame === point.structureFrame);
    if (candidates.length !== 1) return null;
    const frame = candidates[0];
    return point.reportedStep !== null && frame.step !== null && point.reportedStep !== frame.step ? null : frame;
  }
  if (point.reportedStep === null) return null;
  const candidates = frames.filter(frame => frame.step === point.reportedStep);
  return candidates.length === 1 ? candidates[0] : null;
}

export function scanProfilePoints(points: SurfaceScanPoint[], mode: "actual" | "scf" | "both" = "both") {
  const field = mode === "scf" || (mode === "both" && !points.some(point => point.actualEnergy !== null)) ? "scfEnergy" : "actualEnergy";
  return points.map(point => ({ ...point, energy: point[field] }));
}

export function availableScanProfile(points: SurfaceScanPoint[]) {
  return scanProfilePoints(points).filter((point): point is SurfaceScanPoint & { energy: number } => point.energy !== null);
}

export function scanSeriesSegments(points: SurfaceScanPoint[], field: "actualEnergy" | "scfEnergy") {
  const segments: Array<Array<{ x: number; y: number; point: SurfaceScanPoint }>> = [];
  let segment: typeof segments[number] = [];
  let previousStep: number | null = null;
  for (const point of points) {
    const value = point[field];
    const stepGap = previousStep !== null && point.reportedStep !== null && point.reportedStep !== previousStep + 1;
    if (point.coord === null || value === null || stepGap) {
      if (segment.length) segments.push(segment);
      segment = [];
    }
    if (point.coord !== null && value !== null) segment.push({ x: point.coord, y: value, point });
    previousStep = point.reportedStep;
  }
  if (segment.length) segments.push(segment);
  return segments;
}

export function buildSurfaceScanExportRows(points: SurfaceScanPoint[]) {
  return points.map(point => ({
    source_row: point.row, step: point.reportedStep, coordinate: point.coord,
    selected_coordinate: point.coordinateLabel,
    coordinate_labels: point.coordinateLabels,
    coordinate_values: point.coordinateValues,
    relative_actual_energy_kcal_mol: point.actualEnergy,
    relative_scf_energy_kcal_mol: point.scfEnergy,
    actual_energy_Eh: point.actualEnergyEh, scf_energy_Eh: point.scfEnergyEh,
    optimized_xyz_file: point.optimizedXyzFile, structure_frame: point.structureFrame,
    source_record: point.sourceRecord
  }));
}
