# ORCA Workbench Property Visualization Standard

This is the domain-evidence reference for the Workbench. For current interaction
order, visual identity, and development priorities, use the
[Workbench direction](../docs/WORKBENCH_DIRECTION.md) and
[CASSCF implementation brief](../docs/CASSCF_WORKSPACE_BRIEF.md).
Those documents supersede older presentation-order requirements below that put
gates, claim matrices, ledgers, or protocols before the scientific instrument.
Preserve the evidence and necessary local qualifications, but keep extended
method narratives and architecture inventories in optional details. Statements
below about minimum exports are evidence requirements, not substitutes for
figure and matching-data export.

The Workbench must stay parser-backed:
it consumes structured parser output and renderable artifacts, but it must not
rediscover chemistry by scraping text in React. When a scientific view needs an
artifact the parser did not provide, the UI must say exactly what is missing and
which ORCA-side artifact would enable the view.

## Saved data and spatial fields

For supported saved sources the [Parser reader](../docs/BINARY_READER.md) is
the default. **Densities → Generate from output** evaluates a selected
orbital or electron/spin density directly. Use **Source options** to require
the binary reader, select complete printed records or choose compatible ORCA
utilities. A spatial grid can also come from **Import CUBE**. The [field
guide](../docs/NATIVE_FIELDS.md) describes which sources are eligible.

Record the actual route, exact orbital or density identity, geometry and grid
in the handoff. Distinguish a proposed source from a validated field. A binary
summary, a list of eigenvalues and an AO matrix preview do not establish a
rendered surface. **Raw data → Binary companion files** exports inspected
records as JSON. NBO-specific files, ESP evaluation and unsupported orbital
sets still need an appropriate external source for their grids.

## Research Baseline

- Avogadro treats molecular properties, atom/bond/angle/torsion data, symmetry,
  orbital surfaces, vibrational modes, conformer plots, spectra, and QTAIM as
  distinct analysis tools, not one generic chart family.
- Avogadro and ORCA both point to real 3D orbital/density/spin-density surfaces
  as the natural visualization for electronic structure; ORCA generates these
  through `orca_plot` or `%plots` and cube/plt-like artifacts.
- NGL shows the right browser baseline for molecular rendering: WebGL structure
  representations such as `ball+stick`, `licorice`, `spacefill`, and surfaces,
  plus volume surfaces, dots, and slices for scalar fields.
- ORCA spectra are line transitions first, then broadening/convolution through
  `orca_mapspc`-style controls. A Workbench spectrum must preserve sticks,
  intensities, units, broadening, assignments, and export.
- Avogadro explicitly warns that surface resolution and isosurface values change
  interpretation. Any orbital/density surface must expose and report isovalue,
  resolution, smoothing, sign/color, and source artifact.
- EasySpin and ORCA/ADF EPR documentation make clear that EPR is tensor and
  spin-Hamiltonian data, not just scalar cards.

Primary references used: Avogadro Analyze menu, Avogadro MO/ESP/vibration
tutorials, ORCA 6.0 properties/utilities/UV-Vis/GOAT/EPR docs, NGL manual,
SCM ADF EPR docs, EasySpin docs, and the Multiwfn 2024 JCP overview.

## Global Rules

1. Parser output is authoritative. The frontend may derive display transforms
   such as unit conversions, normalized intensities, visible ranges, and layout
   projections; it may not parse new chemistry from raw output text.
2. Every module needs three layers: a domain-native visualization, specialist
   controls, and an auditable table/export trail.
3. Every Workbench part must be registered as a manifest-backed module with a
   scientific contract, presentation question, first-view rule, audit signal,
   caution, evidence checklist, research sources, runtime registration, parser
   boundary, and export/protocol route. The Overview must export a plugin
   architecture audit proving that registry/manifest/presentation alignment.
4. Scalar bars are secondary summaries only. They must not replace molecular
   geometry, orbital surfaces, density maps, normal modes, tensor views, or
   conformer/scan structures.
5. Explain exactly what is missing. For a missing orbital grid, direct the
   user to the matching saved orbital set or a complete printed block in
   Densities. Offer a compatible CUBE if neither source is available.
6. All visuals must be printable/exportable with method, basis, state, units,
   thresholds, isovalues, broadening, and provenance visible or bundled.
7. Spectra is the master spectral workbench. Electronic UV/Vis/CD/ECD,
   vibrational IR/Raman, emission/vibronic, X-ray/core, EPR-field, NMR,
   Mossbauer, and imported experimental spectra must route through a shared
   spectral dataset contract when structured parser or import payloads exist.
   Family modules may still own non-spectral context such as normal-mode
   animation, thermochemistry, spin-Hamiltonian tensors, or molecular scenes,
   but sticks, envelopes, axes, styles, annotations, selections, comparisons,
   insights, and exports belong to the shared Spectra instrument.

## Property Families

### Job Snapshot, Metadata, Basis Set, Solvation

Primary view: compact method card plus provenance timeline. Show method, basis,
auxiliary basis, charge/multiplicity, solvent model, job type, status, warnings,
program/version, wall time, and source files.

Controls: compare jobs, filter warnings, copy citation-ready method snippet.

Do not: hide method/basis details behind raw JSON only.

### Solvation

Primary view: claim-first solvent evidence. Show the active model family,
requested versus printed solvent/model, dielectric and cavity/surface evidence,
energy-term completeness, and a claim matrix that separates CPCM electrostatic
polarization, SMD ENP + CDS/non-electrostatic free energy, ALPB/xTB shifts,
COSMO-RS thermodynamic dGsolv, optical/response solvent-shift readiness, and
cross-model comparison boundaries.

Also show an exportable comparability ledger before manuscript-facing
solvent-effect comparisons. The ledger separates like-with-like model route,
thermodynamic-object route, standard-state and concentration route,
cavity/surface reproducibility route, optical/response route, and parser
provenance route. It must state which comparisons are safe, which require
qualification, and which are blocked because CPCM, SMD, ALPB/xTB, and COSMO-RS
terms are different scientific objects.

Controls: export claim matrix JSON, export full solvation protocol JSON, export
comparability ledger JSON, export parser history, inspect cavity/surface
diagnostics, inspect term rows, and keep model-family workflow cards visible.

Do not: present CPCM, SMD, ALPB, and COSMO-RS labels as interchangeable solvent
effects, or claim optical/response solvent shifts without refractive-index
context when the method requires it. Do not rank solvent effects across
different model families or thermodynamic objects without like-with-like model
chemistry, solvent identity, cavity/surface construction,
standard-state/concentration context, and parser history.

### SCF

Primary view: publication gate, wavefunction-quality protocol, downstream
handoff matrix, and convergence traces for energy, delta-E, RMS/Max density or
gradient where parsed, DIIS/SOSCF/TRAH events, spin contamination where
available, and final energy card.

Controls: log/linear residual axis, show thresholds, iteration range, alpha/beta
channel split, export SCF protocol, export downstream handoff.

The downstream handoff matrix must say which modules may inherit the SCF
reference and which need more evidence before scientific claims: energy/setup,
optimization/frequencies, charges/spin/NBO/local bonding, density/orbital
surfaces, spectra/response properties, and correlated or multireference
follow-up. Each row must carry current evidence, required evidence, and an
explicit handoff caveat. A converged SCF is stationary evidence; stability
analysis is the local-minimum check. Open-shell, broken-symmetry, diradical, and
transition-metal claims require <S^2>, UCO/UNO/QRO context, and spin-population
evidence where available.

Do not: show only final energy when iteration data exist, or allow downstream
property modules to silently ignore SCF threshold, spin, or stability caveats.

### Geometry and Final Snapshot Geometry

Primary view: molecule renderer first. Minimum acceptable current fallback is
ball-and-stick projection from parser coordinates and parser bond orders. Target
standard is WebGL with ball+stick/licorice/spacefill, atom labels, bond order
thickness, orientation triad, depth cueing, selection/picking loci, auto-fit,
measurement picking, local-environment inspection, property overlays, parsed
global dipole-vector overlay, surface-readiness evidence, viewer capability
matrix, quantified render budget, adaptive label policy, SVG node estimate,
WebGL handoff recommendation, and exportable camera/scene state. The Geometry
module must export a viewer handoff package: an XYZ coordinate package, scene
state JSON, selection/measurement state, atom-property caveats, and NGL/3Dmol.js
/ Mol* / Avogadro / ChimeraX routing notes. A first-class molecular viewer must
distinguish the fast pickable atom/protocol scene from WebGL/volume/ray-traced
handoff needs: electron density, ESP mapped to electron density, spin density,
MO/natural-orbital surfaces, and related cube/plt/grid artifacts need their own
provenance, recipe, grid, isovalue, file-format handoff, final image archive,
and performance/label budget record.

Secondary views: atom table, bond table, angle/torsion measurement table,
coordinate-unit switch, point group/symmetry if parsed, structure warnings,
viewer capability JSON, render-budget JSON, surface-readiness JSON, field source
and optional ORCA `orca_plot`/`%plots` recipe, viewer handoff JSON, viewer XYZ, and publication
image handoff.

Do not: use bond-distance bar charts as the geometry visualization, or treat a
global dipole arrow, atom-indexed population colors, or inferred sticks as an
ESP/density/spin/orbital surface.

### Geometry Optimization

Primary view: optimization interpretation gate plus stationary-point claim
ledger and an exportable claim-route matrix. The matrix separates
converged-geometry route, criterion-contract route, minimum-classification
route, transition-state route, optimizer/Hessian provenance route, and
downstream-reuse route before any manuscript or module handoff language. Each
route must carry current evidence, required evidence, allowed wording,
forbidden wording, handoff, and ORCA Parser provenance. Follow with an
exportable protocol, energy/convergence trajectory, and a structure viewer at
the selected cycle.

Controls: animate steps, pin cycles, compare initial/final, show convergence
thresholds, switch energy units, select cycle, export selected geometry,
export claim routes, and export optimization protocol.

Do not: flatten cycles into a table without trajectory context, or call a
converged geometry a minimum/transition state without frequency/Hessian
evidence. Do not call a high-energy point, endpoint scan maximum, or
uninspected imaginary-mode count a transition state.

### Surface Scan

Primary view: potential-energy profile with actual vs SCF energies when both are
available, selected scan coordinate(s), minima/barriers, and synchronized
structure viewer for the selected step.

Controls: coordinate selector, relative/absolute energy, kcal/mol/eV/Hartree,
show sidecar structures when parsed.

Do not: show a line chart without the coordinate and selected structure.

### GOAT / Conformer Ensembles

Primary view: ensemble table plus conformer energy-population landscape:
relative energy, Boltzmann population, cumulative population, global minimum,
and energy-window coverage.

Controls: energy cutoff, population cutoff, temperature, cluster/RMSD grouping
when available, overlay/select conformer in 3D, export ensemble XYZ.

Do not: present conformers as unrelated rows without weights and structures.

### Orbital Energies, QRO, CASSCF Natural Orbitals

Primary view: orbital ladder plus active/frontier window and an orbital figure
target matrix. Fractional occupations must be first-class: CASSCF/NOON windows
should center on fractionally occupied orbitals, not fake HOMO/LUMO logic. The
module must include a claim-language ledger separating safe, qualified, and
forbidden wording: SCF/KS orbital gaps must not be presented as optical, redox,
or vertical excitation energies; spin channels must carry alpha/beta operator
context; degenerate frontiers must be reported as manifolds; and surface claims
require source-file evidence.

Target view: actual MO/natural-orbital isosurfaces from cube/plt/grid artifacts,
with positive/negative phases, spin channel, occupation, energy, irrep, isovalue,
resolution, source artifact, and quality/recalculation state.

Controls: energy unit, occupation threshold, spin channel, degeneracy tolerance,
active-window size, export target matrix, export figure protocol, isovalue,
surface quality, sign/color.

For orbital surfaces, export the selected saved or printed source and its
operator, phase, isovalue and grid settings. For imports, include the CUBE
identity and quantity. Distinguish the internal viewer route from optional
`%plots` or `orca_plot` instructions for external tools.

The target matrix must rank which orbital surfaces to generate first and explain
why: fractional/natural-orbital targets for active-space cases, alpha/beta HOMO
and LUMO targets for spin-resolved cases, frontier-manifold targets for
near-degeneracies, and spin-density context surfaces for open-shell claims. Each
row must carry plot type, ORCA operator, selected orbital index when applicable,
source route, status (ready/generate/blocked), and figure caveat.

Do not: imply a surface exists when only scalar orbital energies were parsed.

### Density Analysis, Electron Density, Spin Density, ESP

Primary view: density visualization protocol plus an exportable density
claim-route matrix before surface rendering. The matrix separates
electron-density surface route, spin-density surface route, ESP mapped surface
route, density-difference route, method-qualified density route, and
population-link route. Then show density-derived scalar summaries plus, when
artifacts exist, surface/volume visualization: electron density, spin density,
density difference, ESP mapped to VdW/solvent-accessible/solvent-excluded
surface, and volume slices.

Controls: surface type, color map, isovalue, resolution, smoothing, opacity,
positive/negative density difference, atom labels.

Report the reader and density record, grid, isovalue, opacity, color scale,
method, state and relaxation status. Include the imported file and any ORCA
plot keyword when applicable. Check grid compatibility for mapped and
difference fields. Spin-density surfaces require open-shell context and both-sign
rendering. ESP mapped surfaces require both a carrier density surface and an
ESP cube/potential grid with a compatible geometry/grid.

Do not: use only cards for density analysis if volumetric artifacts are present.
Do not present atom-colored population maps, CHELPG/RESP/NPA charges, dipole
arrows, or orbital lobes as electron-density, ESP, spin-density, or
density-difference surfaces.

### Populations, Mulliken, Loewdin, Hirshfeld, MBIS, CHELPG, NBO

Primary view: claim-route decision matrix plus molecule colored by
charge/spin/population value, with scheme selector, atom labels, and a claim
ledger that states scheme family/reliability, non-observable status, charge or
2S balance, cross-scheme evidence, and surface handoff. The charge/spin module
must expose an exportable surface/density bridge that separates atom overlays
from ESP mapped surfaces, electron-density surfaces, spin-density surfaces,
density/stockholder partitions, NPA/NBO orbital routes, and the formal
oxidation-state boundary. The population module must also expose a
claim-language ledger that separates safe wording, required qualifiers, and
forbidden wording such as observable partial charges, formal oxidation states
from charges alone, independent local spin states from spin populations, and
atom-colored population maps misnamed as ESP/density surfaces. The decision
matrix must separate NPA/natural charges for chemical-charge language,
CHELPG/RESP ESP-fit charges for electrostatic questions,
Hirshfeld/MBIS/stockholder charges for density-partition trends,
Mulliken/Loewdin as AO-population screening, and local spin populations as
total-spin projections. The population module must additionally export a
claim-route decision matrix that keeps these route boundaries visible even when
a route is missing: NPA/natural charge, ESP-fit charge, stockholder/density
partition, AO-population screening, local-spin projection, and bond-order index.
Each route must carry current evidence, required evidence, allowed wording,
forbidden wording, and a downstream handoff. Secondary: signed atom table,
scheme comparison,
pairwise uncertainty ledger with value correlation, rank stability, RMS/mean
absolute disagreement, sign-flip counts and worst-atom drivers, histogram,
grouped charge/spin accounting, and bond-order network/matrix for Mayer/NBO-like
data.

Controls: scheme selector, charge/spin property selector, color scale center,
thresholds, atom selection, bond-order cutoff, compare schemes, export scheme
decision matrix, export population claim-route matrix, export uncertainty
ledger, export surface/density bridge.

Do not: make signed bars the only population view, or present atom-colored
charge/spin overlays as ESP, electron-density, or spin-density surfaces without
cube/grid provenance.

### NBO, NPA, and Localized Bonding

Primary view: interpretation gate plus claim-language ledger and claim-route
matrix before the raw NBO tables. The NBO module must show the selected
density/block, localized NBO classes, Lewis/non-Lewis occupancy, NPA natural
charges, donor-acceptor E(2)/gap/Fock evidence, CMO/NBO projection rows, and
surface/archive readiness.

Controls: NBO class selector, projection selector, labels, export localized map,
export NBO report protocol, export NBO claim-language ledger, export NBO
claim-route matrix.

Claim routes: NPA natural-charge claims require NPA summary rows, net-charge
balance, selected density/block, and cross-scheme context. Lewis/localized
bonding claims require localized NBO classes plus Lewis/non-Lewis occupancy.
Donor-acceptor claims require the E(2), E(NL)-E(L), and F(L,NL) fields
together. CMO/NBO frontier claims require projection rows that keep MO index,
energy, and leading localized contributors visible. Surface/archive figure
claims require the NBO sidecar/archive, selected orbital index, isovalue,
phase/color convention, and molecule overlay. Density/block claims must stay
tied to the ORCA Parser selected block.

Do not: describe NPA charge as a formal oxidation state, E(2) as a bond energy,
or NBO/NPA partitions as observables. Do not publish localized-orbital surfaces
from table labels alone; require the NBO sidecar/archive, selected orbital index,
isovalue, phase/color convention, and molecule overlay.

### Mayer Bonds and Bond Orders

Primary view: interpretation gate plus bond-order network over the molecule.
Edge thickness/color maps to bond order; tooltip gives atom pair, distance, bond
order, and parser provenance. The source selector, current cutoff, and geometry
distance must remain visible with the figure.

Secondary: sortable bond table, matrix/heatmap for dense systems, valence/free
valence diagnostics, and a definition-sensitivity ledger for overlapping
Mayer/Wiberg/NBI/LMO sources. The ledger must report source-pair overlap,
Pearson/rank correlation, RMS and mean absolute disagreement, threshold flips,
sign flips, strongest disagreement, and a JSON export.

Do not: let horizontal bars stand in for molecular connectivity, or treat
Mayer/Wiberg/NBI/LMO values as interchangeable formal bond counts.

### Dipole and Multipoles

Primary view: molecular structure with the total dipole vector in the molecular
frame, plus an electrostatic claim-route matrix before raw component tables. The
matrix must separate global dipole reporting, electronic/nuclear cancellation,
MEP/ESP surface interpretation, ESP-fit charge use, solvent electrostatic
context, rotational-axis dipoles, and electric-property readiness.

Secondary: component decomposition, principal-axis/rotational context,
solvation/dielectric context, ESP surface readiness, and dipole-block comparison
when multiple method/density blocks are parsed.

Controls: vector scale, coordinate frame/projection, units, show components,
export dipole SVG, export electrostatics report protocol, export claim-route
matrix, compare method/density dipole blocks.

Do not: show only x/y/z numbers without spatial direction; do not describe a
dipole arrow or ESP-fit charges as an MEP surface without compatible
electron-density and electrostatic-potential cube/grid provenance.

### TDDFT, CIS, EOM, STEOM, CASSCF Excited States

Primary view: electronic transition stick spectrum plus broadened envelope, with energy,
wavelength, oscillator/rotatory strength, transition dipole components,
assignments, NTO/canonical contribution summaries, state table, and an
ORCA-mapspc-style assumption ledger for line shape, FWHM, axis transform,
normalization, shift/comparison state, band-model boundaries, and an
exportable `orca_mapspc` command/profile seed that records the expected
continuous `.dat` band-shape file and `.stk` line-spectrum file. The Workbench
must also provide a spectrum exchange package: stick CSV, continuous-envelope
CSV, JCAMP-DX-style text, and an exchange manifest that keeps axis, broadening,
normalization, shifts, source columns, and simulated-not-experimental caveats
attached to the exported data. When a reference or experimental spectrum is used,
add a calibration ledger with
reference peak, UV shift, local shifts, residual metrics, curve similarity,
matching rule, and the explicit boundary that a shifted/convoluted calculated
curve remains a simulated spectrum. The spectra module must also expose a
bandshape route ledger that separates vertical stick evidence,
`orca_mapspc`-style convolution, SpecDis-style comparison, conformer/Boltzmann
summation, ORCA_ASA/ORCA_ESD vibronic bandshape escalation, and publication
exchange. The ledger must make the forbidden wording explicit: a Gaussian or
Lorentzian convolution of vertical sticks is not a vibronic spectrum,
fluorescence bandshape, finite-temperature ensemble spectrum, or experimental
linewidth unless the required route evidence is present.

Controls: eV/nm/cm^-1 axis, Gaussian/Lorentzian/Voigt, FWHM, intensity scaling,
state filter, assignment labels, reference peak, compare overlay,
left/right/averaged STEOM selection, calibration ledger export,
`orca_mapspc` profile export, exchange package export, bandshape route ledger
export.

Do not: collapse vertical transitions into a decorative curve only. Do not place
IR/Raman mode selectors, frequency scale factors, or normal-mode animation
controls in the electronic spectra viewer.

### Vibrational Frequencies, IR, Raman

Primary view: stationary-point interpretation gate plus an exportable
claim-language ledger, claim-route matrix, and frequency protocol, followed by
IR/Raman stick spectrum plus animated normal mode on the molecule. The route
matrix must separate stationary-point classification, IR band assignment, Raman
evidence, normal-mode figure, thermochemistry/free-energy, and low-frequency
entropy claims.

Show imaginary modes, near-zero translational/rotational modes, displacement
vectors, frequency, intensity, reduced mass, force constant, transition-dipole
derivative, Raman activity, frequency scale factor, FWHM/broadening, and
thermochemistry assumptions when parsed. The module must include a
claim-language ledger that separates safe, qualified, and forbidden wording: a
harmonic broadened envelope is not an experimental spectrum, Raman activity is
not Raman intensity without laser/frequency/thermal assumptions, frequency-only
labels are not mode assignments without displacement vectors, visual amplitude
is not a recalculation, optimization convergence alone does not classify a
stationary point, and low-frequency entropy language must carry RRHO/Quasi-RRHO
and cutoff provenance.

Controls: mode selector, frequency scale factor, FWHM, animation
amplitude/speed, vector visibility, and IR/Raman broadened spectrum parameters.

Do not: show frequencies without the selected normal-mode geometry. Do not
export thermochemistry/free-energy claims without temperature, pressure,
low-frequency treatment, cutoff/reference frequency, and imaginary-mode status.

### CASSCF / NEVPT2 / Multireference

Primary view: interpretation gate plus an exportable CASSCF claim-route matrix
and active-space dashboard. The matrix separates active-space definition, NOON
balance, orbital-character selection, convergence/local-minimum, state
averaging/root, root-character/mixing, NEVPT2 dynamic-correlation, QD-NEVPT2
reference-relaxation, QDPT/SOC magnetic-property, and density/natural-orbital
provenance routes before showing the NOON strip, active-orbital ladder,
dominant configurations, root/state ladder, state-averaging weights,
convergence, NEVPT2/QD-NEVPT2 shifts, and warnings.

Controls: root selector, active orbital selector, occupation thresholds,
configuration cutoff, PT2 correction view, spin/state labels.

Minimum exports: CASSCF report protocol and CASSCF claim-route matrix.

Do not: apply closed-shell HOMO/LUMO language to fractional active spaces, call
CAS(n,m) self-validating, use NEVPT2 as a repair for an uninspected active
space, or describe QD-NEVPT2/QDPT/SOC/density claims without their state
manifold, operator, density-pass, and orbital-provenance route.

### Coupled Cluster, EOM, STEOM

Primary view: method diagnostics and state ladder: correlation energy,
iteration/residual convergence, amplitudes/diagnostics when parsed, EOM/STEOM
excited states, oscillator strengths, and spectrum linkage.

Controls: residual axis, amplitude cutoff, state selection, right/left/averaged
STEOM spectrum, compare methods.

Do not: present CC as a generic energy table when convergence/state data exist.

### EPR, Hyperfine, EFG, ZFS

Primary view: interpretation gate plus an exportable EPR claim-route matrix and
spin-Hamiltonian dashboard. The matrix separates spin-Hamiltonian parameter
route, g-shift and gauge route, ZFS anisotropy route, hyperfine isotope route,
EFG/Q quadrupole route, tensor-frame route, resonance-field window route,
cw-spectrum simulation route, and parser provenance route. Each route must name
current evidence, required evidence, allowed wording, forbidden wording, and
handoff.

The dashboard then shows g tensor, A tensors by nucleus, Q/EFG, ZFS D/E,
principal values, principal axes/orientation, atom contribution maps when
parsed, and a visual g-only resonance-field window that seeds EasySpin
`Exp.Range` / `CenterSweep` while naming hyperfine, ZFS, broadening, linewidth,
temperature, and sample/orientation assumptions still required for a spectrum.

Controls: tensor selector, units, isotropic/anisotropic split, top nuclei,
coordinate frame, EasySpin-style export/simulation hook, claim-route JSON
export, field-window protocol export, and full simulation protocol export.

Do not: reduce EPR to a few scalar cards or draw a fitted cw spectrum without
declared spin system, microwave frequency, field range, line width, temperature,
orientation/sample model, and broadening assumptions. It is tensor data tied to
frames. Do not compare small g shifts without gauge/origin context or assign
hyperfine/quadrupole splittings without isotope-specific A/Q/EFG evidence.

### Raw Data, Tables, Exports, Provenance

Primary view: audit and export layer, not the scientific interface. Tables must
remain searchable, sortable, filterable, and downloadable; raw JSON must be
available for inspection; exports must include selected properties and tables.

Controls: property filters, table filters, export detail, selected-file scope.

Do not: treat raw tables as a replacement for domain-specific visualization.
