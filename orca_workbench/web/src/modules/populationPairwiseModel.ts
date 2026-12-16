export type PopulationPairwiseValue = {
  activeValue: number | null;
  referenceValue: number | null;
};

/** Statistics describe all paired records supplied by the scientific filter, before any display limit. */
export function populationPairwiseStatistics<T extends PopulationPairwiseValue>(rows: T[]) {
  const points = rows.filter((row): row is T & { activeValue: number; referenceValue: number } =>
    typeof row.activeValue === "number" && Number.isFinite(row.activeValue)
    && typeof row.referenceValue === "number" && Number.isFinite(row.referenceValue));
  let min = Infinity;
  let max = -Infinity;
  let squaredDifferenceSum = 0;
  for (const point of points) {
    min = Math.min(min, point.activeValue, point.referenceValue);
    max = Math.max(max, point.activeValue, point.referenceValue);
    squaredDifferenceSum += (point.activeValue - point.referenceValue) ** 2;
  }
  return {
    points,
    min: points.length ? min : -1,
    max: points.length ? max : 1,
    rms: points.length ? Math.sqrt(squaredDifferenceSum / points.length) : null
  };
}
