export const ANGSTROM = "Å";
export const ANGSTROM_SQUARED = "Å²";
export const ANGSTROM_CUBED = "Å³";
export const DEGREE = "°";

export function formatAngstrom(value: number, digits = 3) {
  return `${value.toFixed(digits)} ${ANGSTROM}`;
}

export function formatDegrees(value: number, digits = 2) {
  return `${value.toFixed(digits)}${DEGREE}`;
}
