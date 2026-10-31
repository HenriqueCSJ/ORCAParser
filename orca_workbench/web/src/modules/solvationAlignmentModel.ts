export type SolvationAlignmentStatus = "aligned" | "mismatched" | "unknown";

function reportedModel(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const model = value.trim().toUpperCase();
  return !model || /^(N\/A|UNKNOWN|NONE|NULL|NOT PARSED|UNAVAILABLE)$/.test(model) ? null : model;
}

export function solvationInputOutputConsistent(summary: Record<string, unknown>): boolean | null {
  const inputModel = reportedModel(summary.input_model);
  // primary_model may come from the input directive; it is not independent output evidence.
  const outputModel = reportedModel(summary.output_model);
  if (inputModel === null || outputModel === null) return null;
  return inputModel === outputModel || (inputModel === "CPCMC" && outputModel === "CPCM");
}

export function solvationAlignmentStatus(consistent: boolean | null): SolvationAlignmentStatus {
  return consistent === null ? "unknown" : consistent ? "aligned" : "mismatched";
}

export function solvationAlignmentTone(consistent: boolean | null): "good" | "warn" | "muted" {
  return consistent === null ? "muted" : consistent ? "good" : "warn";
}
