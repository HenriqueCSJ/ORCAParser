export type SpectralLineShape = "gaussian" | "lorentzian" | "pseudo-voigt";

export type SpectralAxisSpec = {
  key: string;
  label: string;
  decimals: number;
  defaultWidth: number;
};

export type SpectralConvolutionSpec = {
  lineShape: SpectralLineShape;
  fwhm: number;
  samples: number;
};

export type SpectralSelectionState = {
  selectedKey: string | null;
  hoveredKey: string | null;
};

export type SpectralStickPoint = {
  key: string;
  label: string;
  x: number;
  scaledIntensity: number;
};

export type SpectralCurvePoint = {
  x: number;
  y: number;
};

export type SpectralPeakContributor<TPoint extends SpectralStickPoint = SpectralStickPoint> = {
  label: string;
  fraction: number;
  value: number;
  point: TPoint;
};

export type SpectralPeak<TPoint extends SpectralStickPoint = SpectralStickPoint> = {
  x: number;
  y: number;
  nearest: TPoint | null;
  contributors: SpectralPeakContributor<TPoint>[];
};

export type SpectralExportPackage = {
  schema: string;
  family: string;
  controls: Record<string, unknown>;
  data: Record<string, unknown>[];
};

export type StickSeries<TPoint extends SpectralStickPoint = SpectralStickPoint> = {
  key: string;
  label: string;
  points: TPoint[];
};

export type EnvelopeSeries = {
  key: string;
  label: string;
  curve: SpectralCurvePoint[];
};

export function buildSpectralEnvelopeCurve<TPoint extends SpectralStickPoint>(
  points: TPoint[],
  min: number,
  max: number,
  fwhm: number,
  lineShape: SpectralLineShape,
  samples: number
): SpectralCurvePoint[] {
  if (!points.length || max <= min) {
    return [];
  }
  const curve: SpectralCurvePoint[] = [];
  const safeFwhm = Math.max(fwhm, 1e-6);
  const step = (max - min) / Math.max(samples - 1, 1);
  for (let index = 0; index < samples; index += 1) {
    const x = min + step * index;
    let y = 0;
    for (const point of points) {
      y += point.scaledIntensity * spectralLineShapeKernel(x - point.x, safeFwhm, lineShape);
    }
    curve.push({ x, y });
  }
  return curve;
}

export function spectralLineShapeKernel(delta: number, fwhm: number, lineShape: SpectralLineShape) {
  const safeFwhm = Math.max(fwhm, 1e-6);
  const gaussian = Math.exp(-4 * Math.log(2) * (delta / safeFwhm) ** 2);
  const lorentzian = 1 / (1 + 4 * (delta / safeFwhm) ** 2);
  if (lineShape === "gaussian") {
    return gaussian;
  }
  if (lineShape === "lorentzian") {
    return lorentzian;
  }
  return 0.5 * gaussian + 0.5 * lorentzian;
}

export function estimateSpectralPeaks<TPoint extends SpectralStickPoint>(
  curve: SpectralCurvePoint[],
  sticks: TPoint[],
  fwhm: number,
  lineShape: SpectralLineShape,
  thresholdFraction: number
): SpectralPeak<TPoint>[] {
  if (curve.length < 3) {
    return [];
  }
  const safeThresholdFraction = Math.min(0.5, Math.max(0.01, thresholdFraction));
  const maxAbs = Math.max(...curve.map((point) => Math.abs(point.y)), 0);
  const threshold = maxAbs * safeThresholdFraction;
  const peaks: SpectralPeak<TPoint>[] = [];
  for (let index = 1; index < curve.length - 1; index += 1) {
    const prev = Math.abs(curve[index - 1].y);
    const current = Math.abs(curve[index].y);
    const next = Math.abs(curve[index + 1].y);
    if (current >= threshold && current >= prev && current >= next) {
      const x = curve[index].x;
      const nearest = sticks.reduce<TPoint | null>((best, stick) => {
        if (!best) {
          return stick;
        }
        return Math.abs(stick.x - x) < Math.abs(best.x - x) ? stick : best;
      }, null);
      const rawContributors = sticks
        .map((stick) => ({
          label: stick.label,
          value: stick.scaledIntensity * spectralLineShapeKernel(x - stick.x, fwhm, lineShape),
          point: stick
        }))
        .filter((item) => Math.abs(item.value) > 0);
      const total = rawContributors.reduce((sum, item) => sum + Math.abs(item.value), 0) || 1;
      const contributors = rawContributors
        .map((item) => ({ ...item, fraction: Math.abs(item.value) / total }))
        .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
      const step = Math.abs((curve[1]?.x ?? x) - (curve[0]?.x ?? x));
      if (!peaks.some((peak) => Math.abs(peak.x - x) < step * 8)) {
        peaks.push({ x, y: curve[index].y, nearest, contributors });
      }
    }
  }
  // Keep the scientific result complete. Callers may limit labels or previews,
  // but peak/contributor exports and tables must receive every detected result.
  return peaks.sort((a, b) => a.x - b.x);
}

export function spectralDomain(points: Array<{ x: number }>) {
  if (!points.length) {
    return { min: 0, max: 1 };
  }
  const values = points.map((point) => point.x).filter(Number.isFinite);
  if (!values.length) {
    return { min: 0, max: 1 };
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || Math.max(Math.abs(max), 1);
  return {
    min: min - span * 0.04,
    max: max + span * 0.04
  };
}

export function normalizeSpectralIntensities<TPoint extends { scaledIntensity: number }>(
  points: TPoint[],
  normalization: "raw" | "max" | "sum"
): TPoint[] {
  const denominator = spectralNormalizationDenominator(points, normalization);
  return points.map((point) => ({
    ...point,
    scaledIntensity: denominator ? point.scaledIntensity / denominator : point.scaledIntensity
  }));
}

export function spectralNormalizationDenominator(
  points: Array<{ scaledIntensity: number }>,
  normalization: "raw" | "max" | "sum"
) {
  if (normalization === "raw") {
    return 1;
  }
  if (normalization === "sum") {
    const sum = points.reduce((total, point) => total + Math.abs(point.scaledIntensity), 0);
    return sum > 0 ? sum : 1;
  }
  const maxAbs = Math.max(...points.map((point) => Math.abs(point.scaledIntensity)), 0);
  return maxAbs > 0 ? maxAbs : 1;
}

export function integrateAbsSpectralCurve(curve: SpectralCurvePoint[]) {
  if (curve.length < 2) {
    return 0;
  }
  let area = 0;
  for (let index = 1; index < curve.length; index += 1) {
    const dx = Math.abs(curve[index].x - curve[index - 1].x);
    area += dx * (Math.abs(curve[index].y) + Math.abs(curve[index - 1].y)) / 2;
  }
  return area;
}

export function interpolateSpectralCurveY(curve: SpectralCurvePoint[], x: number) {
  if (!curve.length) {
    return 0;
  }
  if (x <= curve[0].x) {
    return curve[0].y;
  }
  if (x >= curve[curve.length - 1].x) {
    return curve[curve.length - 1].y;
  }
  for (let index = 1; index < curve.length; index += 1) {
    const left = curve[index - 1];
    const right = curve[index];
    if (x >= left.x && x <= right.x) {
      const fraction = (x - left.x) / (right.x - left.x || 1);
      return left.y + (right.y - left.y) * fraction;
    }
  }
  return 0;
}

export function spectralCurvePath(
  points: SpectralCurvePoint[],
  xScale: (value: number) => number,
  yScale: (value: number) => number
) {
  return points
    .map((point, index) => `${index === 0 ? "M" : "L"} ${xScale(point.x).toFixed(2)} ${yScale(point.y).toFixed(2)}`)
    .join(" ");
}
