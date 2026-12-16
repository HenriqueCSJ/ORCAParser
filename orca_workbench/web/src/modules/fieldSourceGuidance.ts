/** Reader guidance is independent of the output file inventory.
 * A filename identifies a candidate. Only the field engine validates a field.
 */
export const fieldGuide = {
  saved: "In Densities → Generate from output, choose Saved wavefunction under Source options. Automatic tries the ORCA Parser binary reader first.",
  printed: "Use Printed output when the matching basis, MO coefficients and any required density matrices are complete.",
  orbital: "In Densities, choose the saved orbital set, spin channel and zero-based orbital index. Verify the state, geometry and basis before generating the field.",
  electron: "In Densities, select the exact electron-density record for the method and state, then generate the field.",
  spin: "In Densities, select the matching spin-density record and generate the signed field. Display both signs.",
  esp: "Supply a separate ESP grid from an external tool. Match the density, state, geometry and grid before mapping the potential.",
  inspect: "Raw data → Binary companion files shows summaries, state records and matrix previews. Generate spatial fields in Densities."
} as const;

/** Lines shared by the plain-text orbital and molecular-viewer recipes. */
export function fieldRecipeSteps() {
  return [
    "# " + fieldGuide.saved,
    "# Keep the original GBW and matching density files beside the output. Verify the selected record and geometry.",
    "# " + fieldGuide.printed,
    "# Generate and inspect the field in Workbench. For a portable grid, export CUBE.",
    "# For unsupported sources or an explicit external check, use the matching ORCA installation."
  ];
}

// Include legacy exchange files for external workflows. These are never a
// guarantee that the Parser can construct a field from the named file.
export function isOrbitalSourceCandidate(path: string) {
  return /\.(gbw|qro|uno|loc|natorbs|uco|molden|molden\.input|mkl)$/i.test(path);
}
