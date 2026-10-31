type FieldRange = { min: number; max: number; suggested_isovalue?: number };

/** A display starting point, never a probability enclosure or numerical threshold. */
export function suggestedSurfaceCutoff(field: FieldRange) {
  const peak = Math.max(Math.abs(field.min), Math.abs(field.max));
  const hint = field.suggested_isovalue;
  return Number((hint != null && Number.isFinite(hint) && hint > 0 ? hint : peak > 0 ? peak * .1 : .002).toPrecision(6));
}

export function surfaceCutoffRange(field: FieldRange) {
  const peak = Math.max(Math.abs(field.min), Math.abs(field.max));
  const maximum = Number.isFinite(peak) && peak > 0 ? peak : suggestedSurfaceCutoff(field) * 10;
  const minimum = Math.max(Number.MIN_VALUE, Math.min(maximum * 1e-4, suggestedSurfaceCutoff(field) * .01));
  return { minimum, maximum };
}

/** Logarithmic slider positions; the exact numeric entry is not restricted to this range. */
export function surfaceCutoffPosition(value: number, minimum: number, maximum: number) {
  if (!(value > 0) || !Number.isFinite(value)) return 0;
  const span = Math.log(maximum) - Math.log(minimum);
  return span > 0 ? Math.max(0, Math.min(1000, 1000 * (Math.log(value) - Math.log(minimum)) / span)) : 0;
}

export function surfaceCutoffAtPosition(position: number, minimum: number, maximum: number) {
  const fraction = Math.max(0, Math.min(1000, position)) / 1000;
  return Number(Math.exp(Math.log(minimum) + fraction * (Math.log(maximum) - Math.log(minimum))).toPrecision(6));
}

export function surfaceCutoffMessage(field: FieldRange, value: string, sign: string) {
  const level = Number(value);
  if (!value.trim() || !(level > 0) || !Number.isFinite(level)) return "Enter a finite cutoff greater than zero.";
  const positive = field.min < level && field.max > level;
  const negative = field.min < -level && field.max > -level;
  if (!(sign === "positive" ? positive : sign === "negative" ? negative : positive || negative)) return "No selected isosurface crosses this cutoff. Lower it or change the signs.";
  return "";
}
