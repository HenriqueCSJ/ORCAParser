import type { BuiltinWorkbenchModuleId, WorkbenchScientificPresentationProfile } from "./types";

export const WORKBENCH_MODULE_PRESENTATION: Record<BuiltinWorkbenchModuleId, WorkbenchScientificPresentationProfile> = {
  overview: {
    primaryQuestion: "Is this parsed ORCA job scientifically ready, and where should I inspect first?",
    recommendedView: "Computation coverage cockpit with job identity, parser health, warnings, available modules, and export readiness.",
    auditSignal: "Parser warnings, missing model chemistry, missing molecular state, unavailable modules, or export gaps.",
    scientistCaution: "The overview routes interpretation; it should not replace method-specific validation.",
    evidenceChecklist: ["source path", "ORCA version", "model chemistry", "molecular state", "parser warnings", "available modules", "export routes"]
  },
  setup: {
    primaryQuestion: "What model chemistry and molecular state were actually run?",
    recommendedView: "Model/basis panel with charge, multiplicity, coordinate provenance, input blocks, and basis slots.",
    auditSignal: "Missing method, basis, auxiliary basis, ECP, charge, multiplicity, input blocks, or coordinate source.",
    scientistCaution: "A downstream property is only interpretable with the exact model and input contract attached.",
    evidenceChecklist: ["method", "basis set", "charge", "multiplicity", "input blocks", "coordinates", "metadata"]
  },
  scf: {
    primaryQuestion: "Is the wavefunction or density stable enough to trust downstream properties?",
    recommendedView: "Convergence trace with thresholds, algorithm events, energy terms, spin checks, and iteration table.",
    auditSignal: "Unmet thresholds, oscillatory energy, SOSCF/DIIS/TRAH regime changes, large residuals, spin contamination, or absent stability evidence.",
    scientistCaution: "A converged number is a stationary SCF solution; it is not automatically a minimum, the chemically intended state, or a free pass for spectra, populations, density surfaces, or correlated follow-up.",
    evidenceChecklist: ["SCF iteration table", "threshold values", "convergence flags", "algorithm regime", "energy components", "spin expectation", "stability analysis"]
  },
  spectra: {
    primaryQuestion: "What parser-backed spectra are available, and what assumptions shape each plotted band?",
    recommendedView: "Master spectra workbench with a shared spectral dataset inventory, adaptive stick + broadened-envelope plot, family-aware axis/FWHM/line-shape/shift/scale/normalization controls, per-series style and annotation routes, band/peak tables, comparison overlay with reference alignment, and SVG/PNG/CSV/style-JSON/figure-JSON export.",
    auditSignal: "Dataset family, parser source, axis units, signal kind, line shape, FWHM, shift or scale, normalization, style state, peak/band contributors, comparison residuals, and assignment coverage.",
    scientistCaution: "Vertical electronic transitions and harmonic IR/Raman sticks are simulated spectra; broadened envelopes, scale factors, shifts, and reference alignment are post-processing assumptions, not experimental proof.",
    evidenceChecklist: ["spectral dataset inventory", "family and source", "axis units", "oscillator or rotatory strengths", "IR/Raman intensities", "line shape and FWHM", "shift, scale, and normalization", "series style state", "band contributors", "apparent band width", "integrated band area", "canonical assignments", "NTO linkage", "mode linkage"]
  },
  orbitals: {
    primaryQuestion: "Which occupied, virtual, spin, or active orbitals control the chemistry?",
    recommendedView: "Spin/occupation-aware orbital ladder with frontier window, degeneracy grouping, selected targets, and surface readiness controls.",
    auditSignal: "Missing spin channel, occupations, gap definition, degeneracy grouping, selected targets, surface source files, or plot-file readiness.",
    scientistCaution: "Closed-shell HOMO/LUMO language can mislead for open-shell, near-degenerate, or multireference cases; orbital gaps are not spectra and surface figures need target-selection rationale, source-file, isovalue, grid, phase, viewer state, and quality provenance. A scalar orbital table is not a surface.",
    evidenceChecklist: ["orbital energies", "occupations", "spin channel", "HOMO/LUMO summary", "frontier gap", "degeneracy", "surface file readiness", "selected targets"]
  },
  nbo: {
    primaryQuestion: "What localized bonding picture does the chosen density support?",
    recommendedView: "NPA/NBO dashboard with natural charges, localized orbital classes, Lewis/non-Lewis occupancy, donor-acceptor ladder, and CMO bridge.",
    auditSignal: "Missing density block, NPA atom table, localized-orbital coverage, Lewis/non-Lewis route, donor-acceptor E(2)/gap/Fock route, CMO/NBO contribution, or surface sidecar state.",
    scientistCaution: "Localized orbital language is an analysis model, not a direct observable; NPA charges are not formal oxidation states and E(2) values are perturbative delocalization estimates, not bond energies.",
    evidenceChecklist: ["NBO block provenance", "NPA atom table", "localized orbital rows", "Lewis occupancy", "donor-acceptor E(2)", "CMO character rows", "surface sidecars", "tables"]
  },
  geometry: {
    primaryQuestion: "What structure, connectivity, and atom properties are being interpreted?",
    recommendedView: "Large molecular scene with representation controls, atom selection, measurements, property overlays, dipole vector, and coordinate/export tools.",
    auditSignal: "Missing coordinates, representation mode, selection state, bond source, atom-property mapping, dipole availability, measurements, or surface readiness.",
    scientistCaution: "A pretty molecule is not enough; atom-indexed charge/spin overlays are model-dependent partitions, a dipole arrow is a global moment, and true ESP/density/spin/orbital surfaces require cube/plt/grid provenance.",
    evidenceChecklist: ["final geometry coordinates", "representation mode", "bond connectivity", "atom-indexed properties", "global dipole vector", "selected atom", "measurement state", "surface readiness"]
  },
  bonding: {
    primaryQuestion: "Which bond-order model supports the bonding interpretation?",
    recommendedView: "Molecular bond-order network with source selector, threshold/cutoff, matrix, distance context, valence diagnostics, and source comparison.",
    auditSignal: "Missing source, threshold, atom-pair mapping, distance context, matrix, valence/free-valence sums, cross-source spread, or table provenance.",
    scientistCaution: "Bond orders are model- and partition-dependent indices, not observables, formal bond counts, or interchangeable across definitions.",
    evidenceChecklist: ["bond-order table", "source scheme", "threshold/cutoff", "atom pair mapping", "distance context", "bond-order matrix", "valence/free-valence rows", "source spread"]
  },
  charges: {
    primaryQuestion: "Where are charge and spin localized across schemes?",
    recommendedView: "Charge/spin molecular map with property and scheme controls, signed scale, extrema, net checks, fragment sums, and comparison table.",
    auditSignal: "Missing atom-indexed charge rows, spin population rows, scheme provenance, net charge or 2S balance, cross-scheme evidence, extrema, atom mapping, or density source.",
    scientistCaution: "Partial charges and spin populations are model-dependent partitions, not formal oxidation states, ESP surfaces, or independent local spin states.",
    evidenceChecklist: ["atom-indexed charge rows", "spin population rows", "scheme provenance", "net charge/spin sums", "cross-scheme evidence", "pairwise correlations", "sign-flip pairs", "geometry atom mapping"]
  },
  optimization: {
    primaryQuestion: "How did the structure move, and did it satisfy the convergence contract?",
    recommendedView: "Cycle trajectory with energy trace, residuals, trust radius, thresholds, and selected-cycle geometry.",
    auditSignal: "Missing ORCA convergence signal, open energy/gradient/step criteria, worst residual ratio, Hessian/frequency classification, optimizer settings, displacement, final geometry source, or follow-up status.",
    scientistCaution: "A final geometry card without the trajectory and frequency/Hessian status can hide failed convergence or an unverified stationary-point class; convergence alone is not minimum or TS proof.",
    evidenceChecklist: ["optimization cycles", "energy trace", "criterion residuals", "gradient criteria", "step criteria", "trust radius", "cycle geometries", "Hessian/frequency classification"]
  },
  electrostatics: {
    primaryQuestion: "How is molecular polarity oriented relative to the structure and environment?",
    recommendedView: "Dipole/vector-on-molecule view with component decomposition, rotational-axis context, solvation context, and ESP readiness.",
    auditSignal: "Missing origin/frame, nuclear/electronic/total components, rotational axes, units, solvent model, ESP-fit charge availability, density cube, or ESP cube.",
    scientistCaution: "Dipole components alone are hard to interpret without geometry and model provenance; a dipole arrow, atom charges, and an MEP surface are not interchangeable electrostatic evidence.",
    evidenceChecklist: ["dipole vector", "component decomposition", "geometry frame", "rotational axes", "solvation context", "ESP-fit charge", "density cube", "ESP cube"]
  },
  solvation: {
    primaryQuestion: "Which solvent model and cavity assumptions shaped the result?",
    recommendedView: "Input/output solvent audit with dielectric data, cavity/surface diagnostics, energy terms, optical-response parameters, and workflow history.",
    auditSignal: "Missing requested vs printed model, solvent identity, epsilon, refractive index for optical shifts, cavity construction, CPCM support, SMD terms, ALPB shift, COSMO-RS workflow, or parser history.",
    scientistCaution: "Solvation labels and energies are not interchangeable; CPCM, SMD, ALPB, and COSMO-RS answer different thermodynamic questions and cannot be compared without like-with-like model, thermodynamic object, cavity/surface, state, and parser-provenance checks.",
    evidenceChecklist: ["input solvent model", "printed solvent model", "dielectric constant", "refractive index", "cavity surface data", "CPCM support", "SMD terms", "solvation history"]
  },
  populations: {
    primaryQuestion: "How do population partitions agree, disagree, and qualify chemical claims?",
    recommendedView: "Population scheme explorer with molecule map, grouped charge/spin accounting, signed extrema, balance check, spread/sign flips, and scheme-qualified table.",
    auditSignal: "Missing scheme family, scheme reliability, atom-indexed values, charge/spin balance, fragment sums, sign flips, atom mapping, extrema, surface handoff, or parser path.",
    scientistCaution: "Charges and spin populations should be quoted with scheme, basis, density, balance, disagreement caveat, and no oxidation-state language.",
    evidenceChecklist: ["population scheme table", "scheme reliability", "atom-indexed values", "charge or spin column", "basis/density context", "charge or 2S balance", "fragment/group accounting", "parser path"]
  },
  density: {
    primaryQuestion: "Which density was analyzed, and what volumetric artifacts are available?",
    recommendedView: "Density source and surface-readiness view with electron/spin/ESP/difference choices, method qualification, cube/grid/isovalue settings, and dipole links.",
    auditSignal: "Missing density source, ORCA plot keyword, sidecar files, cube availability, compatible grid, isovalue/format provenance, surface type, density differences, population overlay, or dipoles.",
    scientistCaution: "Density-derived surfaces need grid provenance before visual chemical interpretation; atom-colored population maps are overlays, not density, ESP, or spin-density surfaces.",
    evidenceChecklist: ["density analysis pass", "density kind", "sidecar artifacts", "cube/grid readiness", "compatible grid", "isovalue/grid/format", "surface type", "dipole linkage"]
  },
  vibrations: {
    primaryQuestion: "Which normal modes explain spectral lines and thermochemical flags?",
    recommendedView: "Normal-mode inspector with cm^-1-first IR/Raman context linked to selected-mode animation, frequency scale factor, displacement contributions, transition-dipole/Raman evidence, low/imaginary modes, thermochemistry, and a parser-backed handoff into the Spectra master workbench.",
    auditSignal: "Missing frequency sign, 3N mode count, frequency scale factor, FWHM context, intensity, displacement coverage, participation ratio, transition-dipole derivative, low-frequency entropy treatment, Spectra handoff, or thermochemistry source.",
    scientistCaution: "Low and imaginary modes must be treated as structure diagnostics; IR/Raman envelopes are broadened harmonic sticks, not experiment, Raman activity is not Raman intensity without laser/temperature assumptions, and animation amplitude/speed are only viewer settings.",
    evidenceChecklist: ["frequency table", "frequency scale factor", "IR/Raman intensities", "normal-mode displacements", "displacement contribution", "participation ratio", "transition-dipole derivative", "imaginary-mode flags", "Spectra handoff", "thermochemistry block"]
  },
  excited: {
    primaryQuestion: "Which excited roots are bright, dark, mixed, or method-sensitive?",
    recommendedView: "Vertical root ladder with oscillator strengths, transition moments, dominant transitions, NTO compactness, root-order metadata, and spectrum links.",
    auditSignal: "Missing root order, vertical energy, oscillator/transition-moment evidence, transition weights, spin/multiplicity, NTO occupation, spectrum linkage, or root-flip metadata.",
    scientistCaution: "A state list without assignment context is not enough; vertical TDDFT/CIS roots and oscillator strengths are transition-density evidence, not fluorescence yields or experimental spectra.",
    evidenceChecklist: ["excited-state energies", "oscillator strengths", "transition moments", "dominant transitions", "spin or multiplicity", "NTO compactness", "spectrum linkage", "root metadata"]
  },
  transition_orbitals: {
    primaryQuestion: "How compactly do NTO pairs describe each electronic transition?",
    recommendedView: "State landscape with donor-hole/acceptor-particle pairs, occupations, participation/entropy counts, threshold, root alignment, and plot readiness.",
    auditSignal: "Missing 1TDM/SVD model, leading occupation, participation ratio, entropy pair count, NTOThresh, tail weight, root alignment, or .nto output linkage.",
    scientistCaution: "Small leading NTO occupation means the transition is fragmented and needs extra care.",
    evidenceChecklist: ["NTO state rows", "1TDM/SVD model", "hole-particle pairs", "occupation weights", "participation ratio", "entropy pair count", "NTOThresh", "plot output file"]
  },
  multireference: {
    primaryQuestion: "Which multireference claims are justified by active-space, root, NEVPT2, QD, QDPT, and density evidence?",
    recommendedView: "NOON/active-orbital strip, AO character heatmap, convergence history, root configurations, NEVPT2/QD shifts, QDPT context, and density provenance.",
    auditSignal: "Missing CAS(n,m), active orbital range, fractional NOONs, orbital character, convergence hints, state averaging, root weights, correction shifts, QDPT/SOC manifold, or density passes.",
    scientistCaution: "Fractional occupations are central evidence, but they are not self-validating; active orbitals must be inspected and root assignments must carry state-averaging and dynamic-correlation context.",
    evidenceChecklist: ["active-space definition", "NOON values", "orbital character", "CASSCF convergence", "root energies", "configuration weights", "NEVPT2 or QD corrections", "natural orbital provenance"]
  },
  coupled: {
    primaryQuestion: "What belongs to ground-state CC quality versus EOM/STEOM excited-state interpretation?",
    recommendedView: "CC convergence/residuals with reference model, basis/core policy, T1/S diagnostics, largest amplitudes, triples/F12/DLPNO settings, and EOM/STEOM roots.",
    auditSignal: "Missing reference determinant, basis/core policy, CC convergence, T1/singles norm, S/D diagnostic, triples/F12/DLPNO settings, EOM/STEOM residuals, transition moments, or NTO occupations.",
    scientistCaution: "A converged CC number is not benchmark evidence unless the reference determinant, basis/core treatment, PNO settings, and excited-root model are chemically appropriate.",
    evidenceChecklist: ["reference determinant", "basis and frozen-core policy", "CC iteration diagnostics", "T1 or S diagnostic", "triples/F12/DLPNO terms", "largest amplitudes", "EOM/STEOM roots", "transition moments or NTO links"]
  },
  epr: {
    primaryQuestion: "Which EPR spin-Hamiltonian claims are justified, and which still need spin, frame, gauge, or simulation evidence?",
    recommendedView: "Tensor dashboard and resonance-field window with principal g/Delta-g, ZFS, isotope-specific A/Q nuclei, frames, units, and EasySpin export.",
    auditSignal: "Missing spin S, unit conversion, tensor frames, g values, SOC context, field-window markers, isotope labels, microwave frequency, field range, line broadening, or sample/orientation model.",
    scientistCaution: "Parsed EPR tensors are not a spectrum; simulated spectra require a declared spin system plus microwave frequency, field/frequency range, line broadening, temperature, sample/orientation model, and fitted assumptions.",
    evidenceChecklist: ["g tensor and Delta-g", "field-window preview", "ZFS D and E/D", "hyperfine A", "EFG/Q", "tensor frames", "EasySpin units", "mwFreq and field range"]
  },
  conformers: {
    primaryQuestion: "Which conformers dominate the ensemble, and which were discarded?",
    recommendedView: "Energy/population distribution with cumulative coverage thresholds, retained/excluded subset, sidecar structure handoff, and ranked ensemble rows.",
    auditSignal: "Missing global-minimum status, relative-energy window, degeneracy, Boltzmann weights, coverage, retained subset population, Sconf/Gconf, or structure files.",
    scientistCaution: "A single global minimum can be a useful representative, but flexible-molecule properties need ensemble coverage, target-level refinement, and Boltzmann weighting before quantitative claims.",
    evidenceChecklist: ["global-minimum signal", "conformer energy table", "relative energies", "Boltzmann populations", "cumulative coverage", "effective conformer count", "structure files", "retained/excluded flags"]
  },
  scan: {
    primaryQuestion: "Where are barriers and minima along the scanned coordinate?",
    recommendedView: "Coordinate-coupled energy profile with actual/SCF comparison, extrema classification, selected structure, and sidecar provenance.",
    auditSignal: "Missing coordinate definition, scan direction/order, actual-vs-SCF profile, extrema classification, linked structures, sidecar files, or TS/frequency follow-up.",
    scientistCaution: "A scan curve can suggest a TS guess or barrier, but endpoint maxima, periodic torsions, direction/order effects, and missing Hessian/frequency validation can make barrier language unsafe.",
    evidenceChecklist: ["scan coordinate definition", "actual energy profile", "SCF diagnostic surface", "endpoint/interior extrema", "step geometries", "sidecar trajectory files", "TS/frequency follow-up"]
  },
  tables: {
    primaryQuestion: "Can row-level parser data be reused without losing scientific meaning?",
    recommendedView: "Dataset explorer with family inventory, active-table profile, roles, units, missingness, numeric ranges, and CSV scope.",
    auditSignal: "Path provenance, row count, column roles, inferred units, missing cells, CSV dialect, schema fields, and filtered export state.",
    scientistCaution: "Tables should remain tied to parser paths, property families, schema metadata, and unit/context caveats when exported.",
    evidenceChecklist: ["parser path", "row arrays", "column names", "column roles", "inferred units", "missingness profile", "CSV dialect"]
  },
  provenance: {
    primaryQuestion: "Can another scientist audit, rerun, or cite this parser result?",
    recommendedView: "Lineage record with source, ORCA version, input, model chemistry, snapshots, warnings, artifact inventory, and FAIR cues.",
    auditSignal: "Missing source path, ORCA version, input blocks, snapshots, parser warnings, artifact inventory, provenance relations, or reusable metadata.",
    scientistCaution: "A polished figure without exportable provenance is not reusable scientific evidence.",
    evidenceChecklist: ["source file", "ORCA version", "input contract", "model chemistry", "artifact inventory", "FAIR readiness", "parser warnings"]
  },
  raw: {
    primaryQuestion: "What exactly did ORCA Parser expose before interpretation?",
    recommendedView: "Schema-aware raw payload browser with selected JSON scope, shape summaries, row arrays, path highlights, table links, snapshots, and preview state.",
    auditSignal: "Missing selected groups, object/array shape, row arrays, clipping state, snapshot availability, table linkage, path taxonomy, or export size.",
    scientistCaution: "Raw JSON is an audit layer; scientific interpretation still belongs in the property modules, and sampled browser previews must not be mistaken for truncated exports.",
    evidenceChecklist: ["selected parser groups", "selected JSON scope", "JSON shape summary", "row-array extraction", "path highlights", "table reuse linkage", "snapshot views", "preview clipping state"]
  },
  exports: {
    primaryQuestion: "What package leaves the Workbench, and is it reusable?",
    recommendedView: "Reuse package manifest with selected JSON, tables, provenance, warnings, backend artifacts, and README.",
    auditSignal: "Selected scope, table inventory, model metadata, warnings, file names, and writer status.",
    scientistCaution: "Exports should carry caveats and provenance, not just convenient values.",
    evidenceChecklist: ["selected JSON", "row-level CSV tables", "provenance text", "warning state", "reuse manifest"]
  }
};
