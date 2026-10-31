/** Shared quantitative color encoding. Missing values never enter the scale. */
export type MatrixColorScale = { min: number; max: number; signed: boolean };

export function matrixColorScale(values: Array<number | null>): MatrixColorScale {
  const finite = values.filter((value): value is number => value !== null && Number.isFinite(value));
  const extent = finite.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0) || 1;
  const signed = finite.some(value => value < 0);
  return { min: signed ? -extent : 0, max: extent, signed };
}

function rgb(hex: string) { return [1, 3, 5].map(index => parseInt(hex.slice(index, index + 2), 16)); }
export function relativeLuminance(hex: string) {
  const [r, g, b] = rgb(hex).map(value => {
    const s = value / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
export function matrixTextColor(background: string) {
  const luminance = relativeLuminance(background);
  return (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) ? "#000000" : "#ffffff";
}
export function matrixCellColor(value: number, scale: MatrixColorScale) {
  const t = Math.max(0, Math.min(1, Math.abs(value) / Math.max(Math.abs(scale.min), scale.max, 1e-12)));
  const low = rgb("#f5f7fa"), high = rgb(value < 0 ? "#994b08" : "#174f80");
  const background = `#${low.map((channel, i) => Math.round(channel + (high[i] - channel) * t).toString(16).padStart(2, "0")).join("")}`;
  return { background, color: matrixTextColor(background) };
}

export type PropertyMatrixAxis = { id: number; label: string };
export type PropertyMatrixCell = { value: number | null; status: "reported" | "missing" | "diagonal" | "conflict" };
export function matrixPairKey(from: number, to: number) { return `${Math.min(from, to)}:${Math.max(from, to)}`; }
export function matrixDisplayValue(value: number) {
  if (value === 0) return "0";
  return Math.abs(value) < 0.001 || Math.abs(value) >= 1000
    ? value.toExponential(2).replace(/\.?0+e/, "e") : Number(value.toPrecision(3)).toString();
}
export function matrixReadoutValue(value: number) { return Number(value.toPrecision(12)).toString(); }
