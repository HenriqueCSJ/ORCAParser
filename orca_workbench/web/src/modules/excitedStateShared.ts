import { BRIGHT_OSCILLATOR_CUTOFF } from "../workbenchDomain";
import { findAssignedNtoRecord, type NtoReferenceState } from "./transitionOrbitalIdentity";

export function findAssignedNtoState(rows: Record<string, unknown>[], stateNumber: number, energyEv: number, context?: Omit<NtoReferenceState, "state" | "energyEv">) {
  return findAssignedNtoRecord(rows, stateNumber, energyEv, context);
}

export function stateBrightnessClass(oscillator: number | null) {
  if (oscillator === null) {
    return "dark";
  }
  if (oscillator >= BRIGHT_OSCILLATOR_CUTOFF) {
    return "bright";
  }
  if (oscillator > 0) {
    return "weak";
  }
  return "dark";
}

export function stateBrightnessLabel(oscillator: number | null) {
  const tone = stateBrightnessClass(oscillator);
  if (tone === "bright") {
    return "bright";
  }
  if (tone === "weak") {
    return "weak";
  }
  return oscillator === null ? "f unavailable" : "dark";
}
