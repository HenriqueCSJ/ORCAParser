import { GAS_CONSTANT_KCAL_MOL_K } from "../workbenchDomain";
import { toNumber } from "./workbenchShared";

export type ConformerPopulationBasis = "reported" | "recomputed";
export type ConformerDegeneracyBasis = "reported" | "equal";
export type ConformerRetentionStatus = "retained" | "excluded" | "unknown";
export type ConformerPoint = {
  id: string;
  sourceRowNumber: number;
  sourceRow: Record<string, unknown>;
  conformer: number;
  printedConformer: number | null;
  energy: number | null;
  degeneracy: number | null;
  usedDegeneracy: number | null;
  degeneracyBasis: ConformerDegeneracyBasis;
  printedPercent: number | null;
  percent: number | null;
  cumulative: number | null;
  activeCumulative: number | null;
  boltzmannPercent: number | null;
  boltzmannCumulative: number | null;
  populationDelta: number | null;
  populationBasis: ConformerPopulationBasis;
  temperatureK: number;
  reportedTemperatureK: number | null;
  recomputationStatus: string;
};

export function buildConformerPoints(ensemble: Record<string, unknown>[], temperatureK: number, populationBasis: ConformerPopulationBasis, degeneracyBasis: ConformerDegeneracyBasis = "reported", reportedTemperatureK: number | null = null): ConformerPoint[] {
  const points: ConformerPoint[] = ensemble.map((row, index) => ({
    id: `goat.ensemble:${index}`, sourceRowNumber: index + 1, sourceRow: row,
    conformer: toNumber(row.conformer) ?? index + 1, printedConformer: toNumber(row.conformer),
    energy: toNumber(row.relative_energy_kcal_mol), degeneracy: toNumber(row.degeneracy),
    usedDegeneracy: degeneracyBasis === "equal" ? 1 : toNumber(row.degeneracy), degeneracyBasis,
    printedPercent: toNumber(row.percent_total), cumulative: toNumber(row.percent_cumulative),
    percent: null, activeCumulative: null, boltzmannPercent: null, boltzmannCumulative: null,
    populationDelta: null, populationBasis, temperatureK, reportedTemperatureK, recomputationStatus: "available"
  }));
  const status = !Number.isFinite(temperatureK) || temperatureK <= 0 ? "temperature unavailable or invalid"
    : points.some(point => point.energy === null) ? "incomplete ensemble energies"
    : points.some(point => point.usedDegeneracy === null || point.usedDegeneracy <= 0) ? "incomplete or invalid degeneracies"
    : "available";
  // A partial ensemble cannot be normalized as if the unknown conformers had zero weight.
  if (points.length && status === "available") {
    const minEnergy = Math.min(...points.map(point => point.energy as number));
    const logWeights = points.map(point => Math.log(point.usedDegeneracy as number) - ((point.energy as number) - minEnergy) / (GAS_CONSTANT_KCAL_MOL_K * temperatureK));
    const maxLogWeight = Math.max(...logWeights);
    const weights = logWeights.map(value => Math.exp(value - maxLogWeight));
    const total = weights.reduce((sum, value) => sum + value, 0);
    points.forEach((point, index) => { point.boltzmannPercent = weights[index] / total * 100; });
    let sum = 0;
    points.slice().sort((a, b) => (a.energy as number) - (b.energy as number)).forEach(point => {
      sum += point.boltzmannPercent as number;
      point.boltzmannCumulative = sum;
    });
  }
  for (const point of points) {
    point.recomputationStatus = status;
    const reported = point.printedPercent !== null && point.printedPercent >= 0 && point.printedPercent <= 100 ? point.printedPercent : null;
    point.percent = populationBasis === "reported" ? reported : point.boltzmannPercent;
    point.populationDelta = reported !== null && point.boltzmannPercent !== null ? reported - point.boltzmannPercent : null;
  }
  if (points.every(point => point.energy !== null && point.percent !== null)) {
    let cumulative = 0;
    points.slice().sort((a, b) => (a.energy as number) - (b.energy as number)).forEach(point => {
      cumulative += point.percent as number;
      point.activeCumulative = cumulative;
    });
  }
  return points;
}

export function conformerRetentionStatus(point: ConformerPoint, energyCutoff: number, populationCutoff: number): ConformerRetentionStatus {
  if (point.energy === null || point.percent === null) return "unknown";
  return point.energy <= energyCutoff && point.percent >= populationCutoff ? "retained" : "excluded";
}

export function filterConformerPoints(points: ConformerPoint[], energyCutoff: number, populationCutoff: number) {
  return points.filter(point => conformerRetentionStatus(point, energyCutoff, populationCutoff) === "retained");
}

export function conformerPopulationSum(points: ConformerPoint[]): number | null {
  if (points.some(point => point.percent === null)) return null;
  return points.reduce((sum, point) => sum + (point.percent as number), 0);
}

export function conformerRetainedCoverage(points: ConformerPoint[], retained: ConformerPoint[]): number | null {
  return points.some(point => point.energy === null || point.percent === null) ? null : conformerPopulationSum(retained);
}

export function buildConformerExportRows(points: ConformerPoint[], energyCutoff?: number, populationCutoff?: number) {
  return points.map(point => ({
    ...point.sourceRow, conformer: point.printedConformer, source_table: "goat.ensemble", source_row: point.sourceRowNumber,
    relative_energy_kcal_mol: point.energy, degeneracy: point.degeneracy,
    recomputation_degeneracy: point.usedDegeneracy, degeneracy_basis: point.degeneracyBasis,
    orca_percent_total: point.printedPercent, boltzmann_percent: point.boltzmannPercent,
    percent_cumulative: point.cumulative, boltzmann_cumulative_percent: point.boltzmannCumulative,
    population_delta_percent: point.populationDelta, population_basis: point.populationBasis,
    selected_population_percent: point.percent, selected_cumulative_percent: point.activeCumulative,
    recomputation_temperature_K: point.temperatureK, recomputation_status: point.recomputationStatus,
    reported_temperature_K: point.reportedTemperatureK,
    ...(energyCutoff === undefined || populationCutoff === undefined ? {} : {
      energy_cutoff_kcal_mol: energyCutoff, population_cutoff_percent: populationCutoff,
      retention_status: conformerRetentionStatus(point, energyCutoff, populationCutoff)
    })
  }));
}

export function conformerCoverageCount(points: ConformerPoint[], thresholdPercent: number) {
  if (!points.length || points.some(point => point.percent === null)) return null;
  let sum = 0;
  const byPopulation = points.slice().sort((a, b) => (b.percent as number) - (a.percent as number));
  for (let index = 0; index < byPopulation.length; index += 1) {
    sum += byPopulation[index].percent as number;
    if (sum >= thresholdPercent) return index + 1;
  }
  return null;
}

export function conformerParticipationRatio(points: ConformerPoint[]) {
  if (!points.length || points.some(point => point.percent === null)) return null;
  const denominator = points.reduce((sum, point) => sum + ((point.percent as number) / 100) ** 2, 0);
  return denominator > 0 ? 1 / denominator : null;
}
