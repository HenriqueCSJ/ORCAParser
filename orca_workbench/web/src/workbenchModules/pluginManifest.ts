import { WORKBENCH_MODULE_PRESENTATION } from "./modulePresentation";
import type { BuiltinWorkbenchModuleId, WorkbenchModuleManifestEntry, WorkbenchModuleManifestMetadata } from "./types";

export type {
  TableDataset,
  WorkbenchModuleCategory,
  WorkbenchModuleContext,
  WorkbenchModuleId,
  WorkbenchModuleManifestEntry,
  WorkbenchModuleManifestMetadata,
  WorkbenchModulePlugin,
  WorkbenchModuleRenderProps,
  WorkbenchModuleRuntimeDefinition,
  WorkbenchModuleTone,
  WorkbenchScientificPresentationProfile
} from "./types";
export { WORKBENCH_MODULE_PRESENTATION } from "./modulePresentation";

export const WORKBENCH_MODULE_MANIFEST: Record<BuiltinWorkbenchModuleId, WorkbenchModuleManifestMetadata> = {
  overview: {
    id: "overview",
    label: "Overview",
    hint: "Calculation summary and available analyses",
    tone: "blue",
    category: "summary",
    scientificContract: "Identify the calculation, show available analyses and reported warnings, and keep parser status separate from scientific convergence.",
    presentationPriority: ["job identity", "parser health", "available modules", "warning state", "model summary", "module routing", "exports"],
    researchSources: [
      "https://molssi-qc-schema.readthedocs.io/en/latest/",
      "https://qcarchive.molssi.org/",
      "https://nomad-lab.eu/prod/v1/docs/examples/computational_data/metainfo.html",
      "https://orca-manual.mpi-muelheim.mpg.de/contents/utilitiesvisualization/orca_2json.html"
    ]
  },
  setup: {
    id: "setup",
    label: "Setup",
    hint: "Method, basis set, and input settings",
    tone: "blue",
    category: "scientific",
    scientificContract: "Show the model actually run: method, reference, basis/ECP/auxiliary basis, charge, multiplicity, coordinates, and input blocks.",
    presentationPriority: ["method and reference", "basis/ECP/auxiliary basis", "charge and multiplicity", "coordinates", "input blocks", "provenance", "export"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/input.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/coordinates.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structure.html",
      "https://molssi-qc-schema.readthedocs.io/en/latest/",
      "https://nomad-lab.eu/prod/v1/docs/examples/computational_data/metainfo.html"
    ]
  },
  scf: {
    id: "scf",
    label: "SCF",
    hint: "Convergence, energy, spin quality",
    tone: "green",
    category: "scientific",
    scientificContract: "Make SCF quality inspectable: convergence trace, thresholds, algorithm events, energy terms, spin checks, and stability signals.",
    presentationPriority: ["convergence trace", "thresholds", "algorithm events", "energy terms", "spin quality", "iteration table", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/scfconv.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/stabilityanalysis.html",
      "https://manual.q-chem.com/5.1/sect-convergence.html",
      "https://manual.q-chem.com/6.3/sub_stability_analysis.html",
      "https://psicode.org/psi4manual/1.9.x/scf.html"
    ]
  },
  spectra: {
    id: "spectra",
    label: "Spectra",
    hint: "Adaptive spectra workbench",
    tone: "violet",
    category: "scientific",
    scientificContract: "Serve as the master spectral workbench for parser-backed spectral datasets: electronic UV/Vis absorption, CD/ECD, vibrational IR, Raman, and future emission or adjacent spectrum families when structured parser payloads exist. Plot sticks plus adjustable broadened envelopes (Gaussian/Lorentzian/pseudo-Voigt, FWHM, shift, scale, normalization), resolve bands with apparent width/area and contributors, expose per-series style and annotation routes, compare against another dataset or reference peak, and export every dataset, figure, style, selection, peak, and band package. Vertical electronic transitions and harmonic IR/Raman sticks remain simulated spectra, not an experimental spectrum.",
    presentationPriority: ["shared spectral dataset inventory", "adaptive stick + broadened envelope plot", "family-aware axis / FWHM / line-shape / shift / scale / normalization controls", "series style and annotation controls", "oscillator, rotatory, IR, or Raman intensities", "resolved band and peak tables", "per-transition or per-mode editor", "comparison overlay and reference alignment", "diagnostics", "SVG / PNG / CSV / style JSON / figure JSON export"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/tddft.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/ops.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/asageneral.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/asa.html",
      "https://specdis-software.jimdofree.com/",
      "https://gausssum.sourceforge.net/GaussSum_UVVis_Convolution.pdf",
      "https://s5405ceb7c180225f.jimcontent.com/download/version/1507403398/module/10950503395/name/Manual_V171.pdf",
      "https://gausssum.sourceforge.net/Example/index.html",
      "https://iupac.org/what-we-do/digital-standards/jcamp-dx/"
    ]
  },
  orbitals: {
    id: "orbitals",
    label: "Orbitals",
    hint: "Energies, gaps, frontier windows",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Inspect energies, spin channels, occupations, frontier gaps and degeneracy groups. Generate the chosen orbital field in Densities after verifying its index and source.",
    presentationPriority: ["energy ladder", "spin channels", "occupations", "frontier gap", "degeneracy groups", "target selection", "surface readiness", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html",
      "https://avogadro.cc/docs/tutorials/viewing-molecular-orbitals/",
      "https://3dmol.csb.pitt.edu/doc/GLViewer.html",
      "https://www.theochem.ru.nl/molden/molden_format.html",
      "https://gaussian.com/cubegen/",
      "https://sobereva.com/multiwfn/Multiwfn_manual.html"
    ]
  },
  nbo: {
    id: "nbo",
    label: "NBO",
    hint: "Natural bonds, NPA, CMO character",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Show localized wavefunction analysis with NBO/NPA block provenance, natural charges, Lewis occupancy, donor-acceptor interactions, CMO character, and orbital links.",
    presentationPriority: ["NPA charges", "localized orbitals", "Lewis occupancy", "donor-acceptor ladder", "CMO character", "block provenance", "tables", "exports"],
    researchSources: [
      "https://nbo7.chem.wisc.edu/",
      "https://nbo7.chem.wisc.edu/webnbo_css.htm",
      "https://nbo7.chem.wisc.edu/keyword_css.htm",
      "https://nbo7.chem.wisc.edu/nboman.pdf",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nbo.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html"
    ]
  },
  geometry: {
    id: "geometry",
    label: "Geometry",
    hint: "Structure, atom selection, and measurements",
    tone: "green",
    category: "scientific",
    scientificContract: "Make the molecule view the main instrument: fast structure rendering, representation controls, atom selection, measurements, property overlays, dipole vectors, and coordinate export.",
    presentationPriority: ["molecule viewer", "representation controls", "atom selection", "measurements", "property overlays", "dipole vector", "coordinate export", "surface readiness"],
    researchSources: [
      "https://3dmol.csb.pitt.edu/doc/",
      "https://3dmol.csb.pitt.edu/doc/GLViewer.html",
      "https://nglviewer.org/ngldev/api/manual/molecular-representations.html",
      "https://nglviewer.org/ngl/api/manual/",
      "https://avogadro.cc/docs/tutorials/viewing-electrostatic-potential.html",
      "https://www.faccts.de/docs/orca/6.1/tutorials/prop/esp.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/plots.html",
      "https://molstar.org/viewer-docs/",
      "https://molstar.org/docs/plugin/selections/",
      "https://molstar.org/viewer-docs/managing-the-display/",
      "https://molstar.org/viewer-docs/tips/measurements/",
      "https://molstar.org/viewer-docs/images-movies/",
      "https://molstar.org/viewer-docs/volumes-and-segmentations/overview/",
      "https://www.cgl.ucsf.edu/chimerax/docs/user/commands/label.html",
      "https://two.avogadro.cc/index.html"
    ]
  },
  bonding: {
    id: "bonding",
    label: "Bond orders",
    hint: "Mayer, Wiberg, NBI, LMO networks",
    tone: "green",
    category: "scientific",
    scientificContract: "Show bond-order evidence as a network, matrix, and table with source selector, threshold controls, distances, valence diagnostics, and cross-source comparison.",
    presentationPriority: ["bond-order network", "source selector", "threshold control", "distance context", "matrix", "valence diagnostics", "source comparison", "CSV export"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nbo.html",
      "https://nbo6.chem.wisc.edu/nboman.pdf",
      "https://pubs.aip.org/aip/jcp/article/161/8/082503/3309709/A-comprehensive-electron-wavefunction-analysis",
      "https://arxiv.org/abs/2408.14643"
    ]
  },
  charges: {
    id: "charges",
    label: "Charges & spin",
    hint: "Scheme consensus and spin localization",
    tone: "rose",
    category: "scientific",
    scientificContract: "Show atom-indexed charge and spin maps with scheme controls, signed scale, extrema, scheme agreement, net balance, fragment sums, and exportable tables.",
    presentationPriority: ["charge/spin map", "scheme controls", "signed scale", "extrema", "scheme agreement", "net balance", "fragment sums", "tables"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nbo.html",
      "https://arxiv.org/abs/1512.08270",
      "https://arxiv.org/abs/1802.08771",
      "https://arxiv.org/abs/2111.12208",
      "https://arxiv.org/abs/2309.12184",
      "https://arxiv.org/abs/1608.05556",
      "https://nbo6.chem.wisc.edu/ex_npa.htm",
      "https://manual.q-chem.com/5.2/Ch11.S2.SS1.html"
    ]
  },
  electrostatics: {
    id: "electrostatics",
    label: "Electrostatics",
    hint: "Dipoles, solvent, rotational axes",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Show electrostatics as geometry-aware vectors and components: dipole on molecule, nuclear/electronic totals, rotational axes, solvent context, and ESP readiness.",
    presentationPriority: ["dipole on molecule", "component totals", "rotational axes", "solvent context", "ESP readiness", "charge model links", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/electric.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/properties.html",
      "https://www.faccts.de/docs/orca/6.1/tutorials/prop/esp.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
      "https://avogadro.cc/docs/tutorials/viewing-electrostatic-potential.html",
      "https://nglviewer.org/ngl/api/manual/"
    ]
  },
  solvation: {
    id: "solvation",
    label: "Solvation",
    hint: "CPCM, SMD, ALPB, COSMO-RS environment",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Show solvent model inputs and outputs with dielectric data, cavity/surface terms, electrostatic and non-electrostatic components, optical parameters, and history.",
    presentationPriority: ["solvent identity", "model audit", "dielectric data", "cavity/surface terms", "energy components", "optical parameters", "history", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/solvationmodels.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/solvationmodels.html",
      "https://www.faccts.de/docs/orca/6.1/tutorials/prop/cpcm.html",
      "https://manual.q-chem.com/5.3/topic_solvation.html",
      "https://gaussian.com/scrf/"
    ]
  },
  optimization: {
    id: "optimization",
    label: "Optimization",
    hint: "Cycles, convergence, trajectories",
    tone: "amber",
    category: "scientific",
    scientificContract: "Show optimization as a trajectory: cycle selector, energy trace, gradient and step residuals, thresholds, selected geometry, and Hessian/frequency status.",
    presentationPriority: ["energy trace", "cycle selector", "gradient residuals", "step residuals", "thresholds", "selected geometry", "Hessian/frequency status", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_TS.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/frequencies.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/geomopt.html",
      "https://www.faccts.de/docs/orca/6.0/tutorials/prop/geoopt.html",
      "https://avogadro.cc/docs/menus/extensions-menu.html"
    ]
  },
  conformers: {
    id: "conformers",
    label: "Conformers",
    hint: "GOAT ensembles and minima",
    tone: "green",
    category: "scientific",
    scientificContract: "Show conformer ensembles with energy ranks, Boltzmann populations, cumulative coverage, retained/excluded structures, and sidecar availability.",
    presentationPriority: ["energy ranks", "Boltzmann populations", "coverage curve", "retained subset", "excluded structures", "Sconf/Gconf", "sidecars", "export"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/tutorials/prop/goat.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/quickstartguide/recommendations.html",
      "https://crest-lab.github.io/crest-docs/page/examples/example_2.html",
      "https://pubs.rsc.org/en/content/articlehtml/2025/sc/d5sc06406f"
    ]
  },
  scan: {
    id: "scan",
    label: "Surface scans",
    hint: "Relaxed/rigid coordinates",
    tone: "amber",
    category: "scientific",
    scientificContract: "Show scan coordinates, energy profiles, SCF diagnostics, extrema, selected structures, and sidecar trajectories.",
    presentationPriority: ["coordinate definition", "energy profile", "SCF diagnostics", "extrema", "selected structure", "trajectory sidecars", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_scans.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/typical/optimizations.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/geomopt.html",
      "https://discuss.avogadro.cc/t/plotting-conformer-trajectory-energies/7214"
    ]
  },
  populations: {
    id: "populations",
    label: "Populations",
    hint: "Charges, spin density, bond orders",
    tone: "rose",
    category: "scientific",
    scientificContract: "Show population partitions with scheme selector, atom map, signed extrema, charge/spin balance, group sums, cross-scheme spread, and tables.",
    presentationPriority: ["scheme selector", "molecule map", "signed extrema", "charge/spin balance", "group sums", "scheme spread", "tables", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
      "https://manual.q-chem.com/5.2/Ch11.S2.SS1.html",
      "https://sobereva.com/multiwfn/",
      "https://nbo6.chem.wisc.edu/ex_npa.htm",
      "https://nbo6.chem.wisc.edu/nboman.pdf",
      "https://doi.org/10.1039/C6RA04656H"
    ]
  },
  density: {
    id: "density",
    label: "Densities",
    hint: "3D surfaces, 2D sections and field operations",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Use the Parser binary reader first for supported saved fields. Generate grids from saved or printed sources, or import CUBE. Report the method, state and density type. ESP requires a separate potential grid.",
    presentationPriority: ["density kind", "source method", "cube/grid readiness", "surface selector", "ESP/spin/electron density", "dipole link", "plot recipe", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/detailed/densities.html",
      "https://avogadro.cc/docs/tutorials/viewing-electrostatic-potential.html",
      "https://nglviewer.org/ngl/api/classes/volume.html"
    ]
  },
  vibrations: {
    id: "vibrations",
    label: "Vibrations",
    hint: "IR/Raman modes and thermochemistry",
    tone: "violet",
    category: "scientific",
    scientificContract: "Show the vibrational normal-mode and thermochemistry instrument: cm^-1-first IR/Raman context, selected-mode animation, displacement vectors, frequency scale factor, Raman laser and temperature assumptions, low/imaginary flags, and thermochemistry context. The same parser-backed IR/Raman sticks must also adapt into the Spectra master workbench for cross-family plotting, styling, comparison, and export; Vibrations keeps normal-mode animation and structural diagnostics instead of duplicating the shared spectral engine.",
    presentationPriority: ["mode selector", "selected-mode animation and vectors", "IR/Raman spectral context", "cm^-1 controls", "frequency scale factor", "Raman laser and temperature assumptions", "displacement contributions", "intensities", "low/imaginary flags", "thermochemistry", "Spectra master-workbench handoff", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/frequencies.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/vibrations.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html",
      "https://comp.chem.umn.edu/freqscale/",
      "https://goodvibespy.readthedocs.io/en/latest/source/README.html",
      "https://avogadro.cc/docs/tutorials/viewing-vibrations/"
    ]
  },
  excited: {
    id: "excited",
    label: "Excited states",
    hint: "TDDFT, CIS, EOM, STEOM states",
    tone: "violet",
    category: "scientific",
    scientificContract: "Show excited states as a root ladder with energies, oscillator strengths, transition moments, dominant configurations, NTO links, and spectrum linkage.",
    presentationPriority: ["root ladder", "oscillator strengths", "transition moments", "dominant configurations", "NTO compactness", "spectrum link", "exports"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/tddft.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/ops.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/eom.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/steom.html",
      "https://theodore-qc.sourceforge.io/docs/transition_density_analysis.html",
      "https://pubs.aip.org/aip/jcp/article/152/8/084108/199402/TheoDORE-A-toolbox-for-a-detailed-and-automated",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html"
    ]
  },
  transition_orbitals: {
    id: "transition_orbitals",
    label: "Transition orbitals",
    hint: "NTO donor/acceptor pairs",
    tone: "cyan",
    category: "scientific",
    scientificContract: "Show NTO pairs by state with hole/particle orbitals, occupations, participation metrics, thresholds, root alignment, and plot-file readiness.",
    presentationPriority: ["state selector", "hole/particle pairs", "occupations", "participation", "threshold", "root alignment", "plot readiness", "CSV export"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/tddft.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/eom.html",
      "https://theodore-qc.sourceforge.io/docs/transition_density_analysis.html",
      "https://pubs.acs.org/doi/10.1021/ct300687u",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html"
    ]
  },
  multireference: {
    id: "multireference",
    label: "CASSCF / NEVPT2",
    hint: "Active spaces and roots",
    tone: "amber",
    category: "scientific",
    scientificContract: "Show multireference evidence with active-space definition, NOON strip, orbital character, convergence, root weights, NEVPT2/QD shifts, and density provenance.",
    presentationPriority: ["active space", "NOON strip", "orbital character", "convergence", "root weights", "NEVPT2/QD shifts", "QDPT context", "density provenance"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/CASSCF.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/NEVPT2.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/qdpt_magnetic_properties.html",
      "https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/rasscf.html",
      "https://molcas.gitlab.io/OpenMolcas/sphinx/tutorials/tut_nevpt2.html"
    ]
  },
  coupled: {
    id: "coupled",
    label: "Coupled cluster",
    hint: "CCSD, DLPNO, EOM/STEOM",
    tone: "violet",
    category: "scientific",
    scientificContract: "Show coupled-cluster quality with reference model, basis/core policy, CC residuals, T1/S diagnostics, amplitudes, triples/F12/DLPNO settings, and EOM/STEOM roots.",
    presentationPriority: ["reference model", "basis/core policy", "CC residuals", "T1/S diagnostics", "amplitudes", "triples/F12/DLPNO", "EOM/STEOM roots", "NTO links"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/mdci.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/quickstartguide/recommendations.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/eom.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/steom.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/dleom.html",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/dlpno-steom.html",
      "https://arxiv.org/abs/2301.11393"
    ]
  },
  epr: {
    id: "epr",
    label: "EPR",
    hint: "g, hyperfine, ZFS, EFG",
    tone: "green",
    category: "scientific",
    scientificContract: "Show spin-Hamiltonian data with g, ZFS, hyperfine, EFG/Q, tensor frames, units, resonance-field preview, and EasySpin-ready export.",
    presentationPriority: ["g tensor", "ZFS", "hyperfine", "EFG/Q", "tensor frames", "field-window preview", "EasySpin export", "simulation inputs"],
    researchSources: [
      "https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/epr.html",
      "https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/properties.html",
      "https://www.faccts.de/docs/orca/6.0/tutorials/spec/EPR.html",
      "https://easyspin.org/documentation/spinsystem.html",
      "https://easyspin.org/documentation/pepper.html",
      "https://easyspin.org/documentation/resfields.html",
      "https://easyspin.org/documentation/orca.html",
      "https://easyspin.org/documentation/frames.html"
    ]
  },
  tables: {
    id: "tables",
    label: "Tables",
    hint: "Row data, columns, quality",
    tone: "neutral",
    category: "scientific",
    scientificContract: "Show parser tables with family filters, row browser, column roles, units, missingness, numeric ranges, provenance paths, and CSV export.",
    presentationPriority: ["family filters", "row browser", "column roles", "units", "missingness", "numeric ranges", "provenance paths", "CSV export"],
    researchSources: [
      "https://specs.frictionlessdata.io/table-schema/",
      "https://www.w3.org/TR/tabular-data-model/",
      "https://datatracker.ietf.org/doc/html/rfc4180",
      "https://molssi-qc-schema.readthedocs.io/en/latest/",
      "https://nomad-lab.eu/prod/v1/docs/examples/computational_data/metainfo.html"
    ]
  },
  provenance: {
    id: "provenance",
    label: "Provenance",
    hint: "Audit and reproducibility",
    tone: "neutral",
    category: "scientific",
    scientificContract: "Show provenance as source, ORCA version, input, model chemistry, parser sections, snapshots, warnings, artifact inventory, and exportable lineage.",
    presentationPriority: ["source file", "ORCA version", "input blocks", "model chemistry", "parser sections", "snapshots", "warnings", "lineage export"],
    researchSources: [
      "https://www.w3.org/TR/prov-o/",
      "https://www.researchobject.org/ro-crate/",
      "https://molssi-qc-schema.readthedocs.io/en/latest/",
      "https://qcarchive.molssi.org/",
      "https://nomad-lab.eu/prod/v1/docs/examples/computational_data/metainfo.html",
      "https://www.go-fair.org/fair-principles/",
      "https://www.faccts.de/docs/orca/6.1/manual/contents/structure.html"
    ]
  },
  raw: {
    id: "raw",
    label: "Raw data",
    hint: "Binary files, JSON and snapshots",
    tone: "neutral",
    category: "scientific",
    scientificContract: "Inspect parser output, snapshots and tables. Read binary companion summaries, density states and matrix previews on demand. Export the selected result as JSON.",
    presentationPriority: ["binary companion files", "section filters", "JSON shape", "row arrays", "snapshots", "table links", "path highlights", "preview state", "export"],
    researchSources: [
      "https://molssi-qc-schema.readthedocs.io/en/latest/",
      "https://qcarchive.molssi.org/",
      "https://nomad-lab.eu/prod/v1/docs/examples/computational_data/metainfo.html",
      "https://www.researchobject.org/ro-crate/",
      "https://orca-manual.mpi-muelheim.mpg.de/contents/utilitiesvisualization/orca_2json.html"
    ]
  },
  exports: {
    id: "exports",
    label: "Exports",
    hint: "Figures, data, and analysis settings",
    tone: "blue",
    category: "scientific",
    scientificContract: "Treat exports as a reproducible scientific data package: selected JSON, row tables, provenance, backend artifacts, warning state, method/model metadata, and reuse manifest must travel together.",
    presentationPriority: ["reuse manifest", "selected parser payload", "row-level CSV", "provenance and warnings", "backend writer status", "repository-ready package notes"],
    researchSources: [
      "https://www.researchobject.org/ro-crate/",
      "https://specs.frictionlessdata.io/data-package/",
      "https://specs.frictionlessdata.io/table-schema/",
      "https://www.w3.org/TR/prov-o/",
      "https://molssi-qc-schema.readthedocs.io/en/latest/"
    ]
  }
};

export function moduleManifest(id: BuiltinWorkbenchModuleId): WorkbenchModuleManifestEntry {
  return {
    ...WORKBENCH_MODULE_MANIFEST[id],
    presentation: WORKBENCH_MODULE_PRESENTATION[id]
  };
}
