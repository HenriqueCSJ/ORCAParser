import { ENERGY_UNITS } from "../workbenchDomain";
import type { EnergyUnit } from "../workbenchDomain";

export function toDisplayEnergy(valueEv: number, unit: EnergyUnit) {
  return valueEv * ENERGY_UNITS[unit].factor;
}

export function formatEnergyValue(valueEv: number, unit: EnergyUnit) {
  const config = ENERGY_UNITS[unit];
  return `${toDisplayEnergy(valueEv, unit).toFixed(config.decimals)} ${config.label}`;
}
