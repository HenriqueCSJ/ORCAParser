# ORCA Parser

Structured parsing for [ORCA](https://orcaforum.kofo.mpg.de/) quantum-chemistry output files.

`orca_parser` turns ORCA jobs into clean JSON, CSV, HDF5, and Markdown so the results are easier to inspect, compare, automate, and feed into downstream analysis pipelines.

It is designed for real multistep ORCA outputs, not just ideal single-point jobs. That includes excited-state optimizations, GOAT conformer searches, relaxed surface scans, DeltaSCF jobs, CASSCF/NEVPT2 active-space calculations, coupled-cluster CCSD/CCSD(T)/F12 jobs, EOM/STEOM-CCSD excited-state jobs, symmetry-aware calculations, and spin-resolved wavefunctions.

Use the [binary reader 3.4](docs/BINARY_READER.md) to open saved orbitals, densities, CIS vectors and companion files directly. ORCA Workbench uses the same Parser plugin. Start with [installation](#installation), [Python examples](#direct-binary-and-companion-files) or the [saved-field guide](docs/NATIVE_FIELDS.md).

## Why this project exists

- Parse ORCA outputs once and reuse the data everywhere.
- Keep machine-readable exports and human-readable reports aligned.
- Prefer final converged data for multistep jobs instead of accidentally using the first printed block.
- Make it easier to add new calculation families without rewriting every output writer.

## Highlights

- Built-in parser modules covering SCF, orbitals, solvation, TDDFT/CIS, EOM/STEOM, coupled cluster, GOAT, density-specific analyses, population analyses, dipole moments, NBO/NPA, EPR, geometry optimization, and relaxed scans
- Text reports in JSON, CSV, HDF5 and Markdown
- Direct binary access through `open_reader("binary")` with ordered parallel reads, reusable state and matrix sessions, optional native validation, SQLite summaries, JSON Lines and NPZ export
- RHF/RKS and UHF/UKS support, including spin-resolved data
- GOAT ensemble parsing with populations, energy windows, global minimum, and ensemble thermochemistry
- CASSCF / SC-NEVPT2 / QD-NEVPT2 parsing with active-space convergence histories, CAS roots, transition-energy assignments, density matrices, spectra, QDPT relativistic properties, and active-MO compositions
- CCSD / CCSD(T) / F12 parsing with MDCI wavefunction settings, CC convergence, T1/singles diagnostics, F12 corrections, perturbative triples, and natural occupations
- EOM/STEOM-CCSD parsing with IP/EA active-root selection, EOM and STEOM root amplitudes, active/singles character, unrelaxed excited-state dipoles, spectra through the shared spectrum parser, and NTOs through the shared transition-orbital parser
- Double-hybrid / MP2 optimization density tracking that keeps SCF, unrelaxed MP2, and relaxed MP2 population/NBO analyses separate for initial and final geometries
- Excited-state geometry optimization support with target-root tracking, root-follow metadata, and cycle-by-cycle TDDFT/CIS state/spectrum trajectory diagnostics
- Vibrational-frequency parsing with ORCA mode-count metadata, normal-mode displacement vectors, IR/Raman stick spectra, NEARIR overtone/combination bands when printed, and thermochemistry/free-energy metadata
- Repeated NBO/NPA blocks are provenance-aware: optimization jobs select the final valid NBO block, record block/cycle/density/root metadata, and keep supplemental non-density NBO subsections when ORCA prints them only in another block
- TDDFT/NTO handling that preserves ORCA root numbering while also exposing energy rank
- Symmetry-aware parsing for UseSym jobs, with explicit no-symmetry normalization when ORCA defaults symmetry off
- Recursive directory parsing for `*.out` and `*.log`, while skipping ORCA helper/ECP files such as `*_atom83.out`
- Normalized parse-time views for downstream development: `job_snapshot`, `job_series`, and `final_snapshot`

## Supported workflows

| Workflow | What is extracted |
| --- | --- |
| Single point | Final energy, orbitals, dipole, population analyses, spectra, NBO, EPR, symmetry, solvation |
| Saved orbitals and densities | GBW-family arrays, named AO matrices, indexed CAS states and validated unindexed QD-NEVPT2 recovery |
| Companion files | Real restricted singlet TDA CIS amplitudes, optimization history, Hessians, gradients and supported property text |
| DeltaSCF | Occupation controls, MOM/IMOM metadata, explicit excited-state labeling |
| TDDFT / CIS vertical excitations | Excited states, CI contributions, NTOs, absorption/CD spectra, root-energy ranking |
| EOM / STEOM-CCSD | CIS seed roots, IP/EA active-space selection, EOM roots, STEOM roots/amplitudes, shared-format spectra, NTOs, and unrelaxed excited-state dipoles |
| CCSD / CCSD(T) / F12 | MDCI wavefunction setup, CC convergence history, F12 corrections, perturbative triples, T1/singles diagnostics, largest amplitudes, and natural orbital occupations |
| Excited-state geometry optimization | Final converged geometry-dependent properties, target-state metadata, per-cycle history, and TDDFT/CIS optimization-step state tracking |
| Ground-state geometry optimization | Per-cycle energies, convergence criteria, trust radii, RMSD, final geometry |
| Double-hybrid / MP2 geometry optimization | Initial/final SCF density, unrelaxed MP2 density, relaxed MP2 density, MP2 density-formation metadata, density-specific population/NBO analyses, and density dipoles when printed |
| Frequencies / IR / Raman | Harmonic frequencies, ORCA vibration cutoff/count metadata, normal-mode Cartesian displacements, IR sticks, Raman activities/depolarization, overtone/combination bands when printed, and thermochemistry/free-energy corrections |
| Relaxed surface scan | Scan coordinates, mode, per-step energies, sidecar trajectories |
| GOAT conformer search | Final ensemble table, populations, relative energies, thermochemistry, xyz references |
| CASSCF / NEVPT2 | Macro-iteration convergence history, active occupations, CAS-SCF roots/configurations joined to SA-CASSCF/NEVPT2/QD-NEVPT2 state assignments, density/spin-density matrices, Loewdin active MOs, UV/CD spectra, QDPT eigenvectors, g tensors, and D tensors |
| UseSym / symmetry-cleanup jobs | Point group, reduced/orbital irrep groups, symmetry-perfected geometries when printed |

## Requirements

- Python 3.10+
- Base JSON, CSV, and Markdown parsing uses the Python standard library
- Optional: `numpy` for Kabsch-aligned RMSD during geometry optimization analysis
- Optional: `numpy` and `h5py` for HDF5 export
- The `binary` extra installs NumPy 1.23+ for the reader. The optional C kernels can be built separately. Supported direct reads require no ORCA executable.
- The `workbench` extra includes binary reading, numerical field evaluation and the local web backend. A source checkout also needs a [frontend build](#orca-workbench-local-web-ui) for the browser interface.

## Installation

Standard install:

```bash
python -m pip install .
```

Editable install for development:

```bash
python -m pip install -e .
```

Install the binary reader from the repository root. Choose `.[workbench]` instead for the full application.

```bash
python -m pip install ".[binary]"
python -m orca_parser.manual binary
python -m orca_parser.binary --help
```

For an existing wheel, replace `.` in the install argument with the wheel path and keep the extra inside the quotes, for example `python -m pip install "./orca_parser-1.0.0-py3-none-any.whl[binary]"`. The Parser distribution and the reader have independent versions. The same wheel provides the `workbench` extra.

Install optional HDF5 support:

```bash
python -m pip install ".[hdf5]"
```

Editable development install with test dependencies:

```bash
python -m pip install -e ".[test]"
```

The `test` and `dev` extras include the Workbench backend and HTTP test client,
so the Python test suite can collect both parser and Workbench tests.

Editable install with the ORCA Workbench backend dependencies:

```bash
python -m pip install -e ".[workbench]"
```

Editable install with the optional `xyzrender` publication geometry renderer:

```bash
python -m pip install -e ".[workbench-xyzrender]"
```

### Development checks and distributable wheels

Run `python -m pytest -q` from the repository root. Some regressions use local
private `sample_outs` fixtures; keep those files out of version control. Tests
that mark these fixtures optional report a skip when they are unavailable.

From `orca_workbench/web`, install the locked frontend dependencies with
`npm ci`, then run `npm run build`. The resulting `web/dist` files are included
in a wheel built afterward from the repository root:

```bash
python -m pip wheel . --no-deps --wheel-dir dist
```

Build the frontend before packaging a Workbench wheel. The Python library works without Node. Both source distributions and wheels carry the Markdown manuals. Run `python -m orca_parser.manual --list` to find a topic or `python -m orca_parser.manual binary --path` to locate the installed guide for a Markdown viewer. Offline help works without the numerical extras.

`npm run test:job-details` runs a focused browser regression with mocked API
responses and a temporary local Vite server. It checks job-switching races,
failed requests, and property selection during polling, without requiring ORCA
sample files or a running backend. It uses installed Microsoft Edge by default;
set `WORKBENCH_BROWSER_CHANNEL` to another installed Playwright browser channel
when needed. The broader `npm run test:ui` requires the local backend and
reference calculation files.

`npm run test:scientist-ui` checks complete scientific-data access, local plot
downloads, state/tensor selection, and responsive controls with synthetic data.
`npm run test:casscf-model` checks state identities, correspondence, missing
values, and convergence labels without a browser or private calculation files.

Parser plugin filenames must be valid Python identifiers. Files with backup or
sync suffixes such as `module-NotebookAW.py` are excluded from discovery, while
two valid plugin modules declaring the same key still raise an error.

For the recovered development history, architecture map, repairs, verification
results, and remaining limits, see the
[2026-09-16 reconciliation and development handoff](docs/RECONCILIATION_2026-09-16.md).

For the scientist-first interface direction, common module contract, visual
identity, and staged roadmap, see the
[Workbench direction](docs/WORKBENCH_DIRECTION.md) and the
[CASSCF workspace implementation brief](docs/CASSCF_WORKSPACE_BRIEF.md).
The [redesign implementation record](docs/WORKBENCH_REDESIGN_IMPLEMENTATION.md)
separates delivered behavior, verified workflows, and future development.

The [Home screen and Compound workflow direction](docs/WORKBENCH_HOME_AND_COMPOUND.md)
documents the new analysis entry points and current-session navigation, plus the
source-backed proposal for a future ORCA input generator and visual workflow builder.

Large outputs show [opening progress](docs/WORKBENCH_OPENING_PROGRESS.md), including
processing stages, elapsed time and result loading, with recovery for interrupted
connections and failed detail downloads.

The current specialist-instrument refactor is recorded in
[Implementation and verification](docs/SPECIALIST_INSTRUMENT_IMPLEMENTATION.md),
with [all 26 modules reviewed](docs/MODULE_CAPABILITY_REVIEW.md).

## Privacy guardrails

This repo now includes an explicit tracked-file safety check so local scratch
artifacts and private reference outputs do not quietly leak into git history.

- CI runs `tools/check_tracked_private_artifacts.py` from the source repository on configured pushes and pull requests
- blocked patterns live in the repository file `.privacy_guardrails.json`
- the current guardrail blocks tracked `.codex*`, `.pytest_tmp`, `.pytest_cache`, `sample_md`, `sample_outs`, and `codex_eval_tmp_privacy` paths

To enable the local pre-commit hook:

```bash
git config core.hooksPath .githooks
```

To run the check manually:

```bash
python tools/check_tracked_private_artifacts.py --repo-root .
```

## Quick start

### Command line

```bash
# Inspect saved files directly and reuse summaries from a local SQLite index
python -m orca_parser.binary files water.gbw water.hess --index reader.sqlite

# Parse a single file (JSON + CSV by default)
orca_parser water.out

# Extract only selected sections
orca_parser water.out --sections charges mos

# Produce a Markdown report
orca_parser water.out --markdown

# Compare several jobs in one report
orca_parser water.out ethanol.out benzene.out --compare --outdir results/

# Recursively compare all ORCA outputs in a directory tree
orca_parser calculations/ --compare --outdir results/

# Human-readable summary to stdout
orca_parser water.out --summary

# GOAT final ensemble
orca_parser conformers.out --sections goat --markdown --csv

# Relaxed scan
orca_parser relaxscan.out --sections scan --markdown --csv

# Excited-state optimization
orca_parser excited_opt.out --sections tddft opt --markdown --csv

# Double-hybrid optimization with SCF/MP2 relaxed and unrelaxed density contexts
orca_parser double_hybrid_opt.out --sections opt --markdown --csv

# CASSCF / NEVPT2 active-space report
orca_parser casscf.out --sections casscf --markdown --csv

# Keep a wider CASSCF orbital-energy / Loewdin active-window range
orca_parser casscf.out --sections casscf --casscf-orbital-window 50 --markdown

# CCSD(T)/F12 coupled-cluster report
orca_parser ccsdt.out --sections ccsdt --markdown --csv

# EOM/STEOM-CCSD report
orca_parser steom.out --sections steom --markdown --csv

# Frequency, IR/Raman, normal modes, and thermochemistry
orca_parser freq.out --sections vibrations --markdown --csv
```

### Recursive batch safety

- Completed jobs release their raw in-memory line buffers before the next file
  is parsed. Compare mode retains a compact comparison snapshot plus the
  already-rendered individual report, so memory does not grow with the total
  size of the raw archive. JSON and CSV outputs remain full fidelity.
- CLI and Workbench batches share output naming per destination directory.
  With a flat `--outdir` or shared Workbench export folder, repeated basenames
  use the shortest distinguishing parent-folder suffix. Separate destination
  folders can retain the same basename. Same-parent `.out`/`.log` collisions
  also use the input extension, with numeric suffixes as needed. Original names
  are reserved, comparisons account for case, and generated stems are limited
  to 200 characters. Unique basenames keep their legacy output names. This
  protects a planned batch. CLI and Workbench exports also preserve existing
  files: if any requested destination is occupied, the whole export family
  uses the next free numbered stem (for example, `job__2.json` and
  `job__2_csv/`). Comparison reports follow the same rule. Direct writer API
  calls still use the exact destination supplied by their caller.
- Per-atom charge comparisons tolerate different molecule sizes. Columns are
  aligned by one-based output atom index, and unavailable entries are shown as
  `—` with an explicit alignment note.

### ORCA Workbench local web UI

The project also includes a modern local web workbench:

```bash
orca_workbench
```

This starts the FastAPI backend on `http://127.0.0.1:8765`. For frontend
development, run the React/Vite interface in another terminal:

```bash
cd orca_workbench/web
npm install
npm run dev
```

Then open `http://127.0.0.1:5173`.

To build the frontend so the Python server can serve it directly:

```bash
cd orca_workbench/web
npm install
npm run build
cd ../..
orca_workbench
```

After a build, open `http://127.0.0.1:8765`. A wheel that includes the built interface needs only `orca_workbench`.

For saved data, open the matching output with its original files beside it.
**Densities → Source options** offers **Automatic · binary first**, an explicit
Parser reader, a compatible ORCA installation and the printed route. Select
the exact orbital set or density record before generating a field. **Raw data →
Binary companion files** lists files on demand. Load a summary, select a state
or preview a matrix, then export the displayed result as JSON. For a complete
matrix use the Python API or NPZ. See [density viewer](docs/DENSITY_VIEWER.md).

The server keeps a private copy of the frontend build it starts with so open
pages can load analysis modules during a later rebuild. Restart the server to
serve a new build. Use `orca_workbench --frontend-dir PATH` to start with a
specific built frontend directory.

ORCA Workbench is a parser-backed scientific workbench and data visualizer. It
lets you open local ORCA `.out` / `.log` files or folders with native file
dialogs, automatically parses the selected outputs, discovers the property
blocks actually present, selects those parsed properties for viewing by default,
and then builds the visible analysis panels from what was actually parsed.
The visualization contract for each property family is maintained in
[`orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md`](orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md).

The interface is organized around detected scientific domains rather than a
fixed list of generic parser tabs. For example, a TDDFT output exposes spectra,
orbitals, geometry, populations, excited-state, table, provenance, raw-data, and
export workspaces only when those surfaces are present. A CASSCF/NEVPT2 output
adds the multireference workspace; a plain optimization does not pretend to have
spectra. Utility views such as `Overview`, `Tables`, `Provenance`, `Raw data`,
and `Exports` remain available when the parsed payload supports them.

Plots are chosen by data type, not forced through one generic chart. UV/visible
spectra use an interactive spectrum workbench with unit and range controls,
normalization, Gaussian/Lorentzian broadening, FWHM, per-transition shifts,
optional canonical/NTO transition annotations, comparison overlays, peak
readouts, and SVG/PNG exports. Orbital data use frontier-level ladders with
dense-label deconfliction and windows that can be narrowed to a single orbital.
Geometry views start from a molecule renderer and keep bond-distance/bond-order
tables as secondary audit data, not as the structure visualization. Population,
density, and bond-order views use molecule-linked maps and provenance cards
before falling back to scalar summaries. Excited-state,
multireference, and coupled-cluster states use energy ladders and method-aware
state summaries. GOAT ensembles, relaxed scans, and optimization histories are
drawn only when ordered conformer/cycle/scan data are present.
Frequency outputs expose a dedicated Vibrations workspace for IR/Raman sticks,
broadened envelopes, selected normal-mode animation, low-frequency diagnostics,
Raman activity/intensity caveats, and thermochemistry context. Vibrational
spectra are kept separate from electronic UV/visible spectra so IR/Raman plots
can use cm^-1-first controls and ORCA's printed thermochemical assumptions.
When `xyzrender` is installed, the geometry workspace also exposes an optional
publication SVG renderer fed from parser coordinates, with independent toggles
for bond-order rendering and intermolecular/NCI interaction detection.

CASSCF and NEVPT2 outputs get their own active-space view instead of being
flattened into generic tables. The workbench displays active-orbital occupation
patterns, dominant configurations, active-MO composition windows, convergence
histories, NEVPT2/QD-NEVPT2 state corrections, QDPT relativistic properties, EPR
tensors when present, and the same shared spectrum controls used for TDDFT/CIS
spectra.

Global JSON/CSV/Markdown/HDF5 exports remain available through the parser
backend. The workbench also provides immediate client-side exports for the
currently selected structured JSON, all visible tables, and filtered table rows.
The default workflow is data-first: open outputs -> parse everything
discoverable -> use the detected scientific panels -> hide irrelevant property
blocks -> visualize and export the curated analysis surface.

The workbench is intentionally a wrapper around the existing parser. It does
not reimplement population, NBO, spectra, TDDFT, CASSCF, NEVPT2, or any other
scientific parser logic. Parser options exposed by modules, such as the CASSCF
orbital-window control, are discovered from the same plugin metadata used by
the CLI.

The browser-level smoke test exercises the real GUI, including automatic
parsing, detected-domain navigation, spectra/orbital/table visualization,
property filtering, screenshots, and JSON/CSV downloads. Start the backend
first, then run:

```bash
cd orca_workbench/web
npm run test:ui
```

By default the test uses the private local fixture
`sample_outs/Diox/TDDFT/RDB_vinyl_a_TDDFT_Diox.out` and `http://127.0.0.1:8765/`.
The fixture is ignored by Git and is not bundled with the package. Supply that
file locally or set `WORKBENCH_SAMPLE` to another appropriate ORCA output;
set `WORKBENCH_URL` to use another running server. For the independent mocked
job-selection regression, use `npm run test:job-details`.

The older standard-library Tk prototype remains available as a fallback:

```bash
orca_workbench_tk
```

### Python API

```python
from orca_parser import ORCAParser

parser = ORCAParser("water.out")
data = parser.parse()

energy = data["scf"]["final_single_point_energy_Eh"]
charges = data["mulliken"]["atomic_charges"]

parser.to_json("water.json")
parser.to_csv("water_csv/")
parser.to_markdown("water.md")

# Normalized parse-time views
job = data["job_snapshot"]
final = data["final_snapshot"]
series = data["job_series"]

print(job["calculation_family"])
print(final["orbital_energies"]["HOMO_energy_eV"])
print(len(series.get("goat", {}).get("ensemble", [])))
```

## Output formats

| Format | Purpose | Default |
| --- | --- | --- |
| JSON | Full structured export for downstream tooling | On |
| CSV | One table per section for spreadsheets and scripts | On |
| HDF5 | Hierarchical binary export for large workflows | Off |
| Markdown | Human-readable / AI-readable report | Off |

### JSON

```bash
orca_parser water.out
orca_parser water.out --compact
orca_parser water.out --gzip
orca_parser water.out --indent 4 --strip-none
```

### CSV

```bash
orca_parser water.out
orca_parser water.out --no-csv
```

### HDF5

Requires the optional HDF5 dependencies (`python -m pip install ".[hdf5]"`).

```bash
orca_parser water.out --hdf5 --no-json --no-csv
orca_parser water.out --hdf5 --h5-compression lzf
orca_parser water.out --hdf5 --h5-level 9
```

### Markdown

```bash
orca_parser water.out --markdown
orca_parser *.out --compare --outdir results/
orca_parser water.out --markdown --detail-scope compact
orca_parser *.out --compare --detail-scope full
orca_parser conformers.out --markdown --goat-max-relative-energy-kcal 3
orca_parser conformers.out other.out --compare --goat-max-relative-energy-kcal all
```

## Markdown detail policy

Markdown uses a shared render-policy layer so bulky sections behave consistently.

- Stand-alone reports default to `full`
- Compare mode defaults to `compact`
- `--detail-scope compact` forces compact rendering
- `--detail-scope full` forces full rendering

This currently affects Markdown/report truncation behavior. JSON and CSV remain full-fidelity exports.

GOAT-specific behavior:

- Stand-alone GOAT Markdown prints the full ensemble by default
- Compare mode truncates GOAT tables at `dE <= 10 kcal/mol` by default
- `--goat-max-relative-energy-kcal` overrides that behavior

## TDDFT / NTO reporting policy

The TDDFT module keeps ORCA's printed root numbering and adds extra metadata instead of silently renumbering states by energy.

- `state` = ORCA printed root number
- `energy_rank` = where that root falls after sorting by excitation energy
- NTO mapping uses an energy-matching tolerance of `+/-0.005 eV`
- Optimization-step spectra are kept separate from final single-point TDDFT spectra with `source_context = optimization_step_spectrum` or `final_single_point_tddft`
- Trajectory CSVs join each cycle's `STATE` block to the same-cycle electric-dipole spectrum, preserving ORCA roots, ranked `S1`/`S2` labels, oscillator strengths, transition dipoles, root-following overlaps, near-degeneracy flags, and possible root/state tracking changes
- Singlet, triplet, and other manifolds are tracked separately; oscillator strengths from a singlet spectrum are not assigned to triplet roots that happen to share the same printed root number

Fixed parser-level thresholds:

- CI / MO-basis contributions: keep all contributions with `weight >= 10%`
- NTO pairs: keep all pairs with `n >= 0.10`
- Oscillator strengths: always keep the printed value, including dark states
- Lowest-root safety margin: expose at least the lowest 5 roots in the TDDFT summary helpers

## CASSCF / NEVPT2 reporting policy

The CASSCF module treats active-space convergence as a history, not just a final number.

- Every macro-iteration keeps `E(CAS)`, `DE`, Ext-Act/Act-Int gaps, active occupations, `||g||`, `Max(G)`, rotation labels, FreezeAct/related option metrics, orbital-update mode, and SuperCI details when printed.
- CAS-SCF state blocks preserve ORCA block, multiplicity, root, absolute energy, relative energy, and configuration weights/occupation strings.
- Markdown reports join SA-CASSCF transition rows to the matching CAS-SCF root/configuration data, so rows expose state, root, multiplicity, transition energy, absolute energy, dominant configuration, and all printed configuration weights as explicit `weight -> configuration` pairs such as `0.28237 -> 210000`.
- NEVPT2 and QD-NEVPT2 reports join transition energies, transition-energy corrections, total energies, root energy corrections, and corrected CI configurations into digestible state tables instead of raw Van Vleck text dumps.
- Density and spin-density matrices are exported as JSON-safe row/column/matrix structures rather than NumPy objects.
- QD-NEVPT2 corrected density/spin-density matrices, corrected reduced active MOs, and state-specific natural-orbital occupations/files are parsed separately from the uncorrected CASSCF values.
- CASSCF, CASSCF with NEVPT2 diagonal energies, QD-NEVPT2, TDDFT/CIS, and SOC-corrected QDPT UV/CD spectra are parsed through the shared ORCA spectrum table parser.
- QDPT relativistic sections are parsed into level, eigenvector-component, g-matrix, zero-field-splitting, and SOC-corrected spectrum summary tables for each printed energy model.
- Ordinary Mulliken/Loewdin/Mayer/Hirshfeld/MBIS/CHELPG population analysis is handled by the existing population modules, including repeated CASSCF/QD-NEVPT2 population-analysis passes. NBO output is handled by the existing NBO module. The `casscf` and `nevpt2` aliases expand to those shared modules automatically rather than reimplementing their grammars inside the CASSCF parser.
- The CASSCF module only owns CASSCF-specific population-like tables: Loewdin reduced active MOs, QD-NEVPT2 corrected reduced active MOs, state-specific QD-NEVPT2 natural-orbital occupations, and a bounded Loewdin orbital-composition window around the active space.
- Raw ORCA report blocks are not embedded in normal JSON/HDF5/Markdown output; long Van Vleck, spectra, and relativistic sections are represented by parsed tables.
- Markdown keeps CASSCF orbital-energy tables centered on the active/frontier window; it does not print the full orbital list by default.
- `--casscf-orbital-window N` (alias: `--casscf-orbital-energy-window N`) controls how many orbitals below and above the active/frontier range are retained from CASSCF orbital-energy and Loewdin active-window tables. The default is `30`.

## Coupled-cluster / EOM / STEOM reporting policy

The coupled-cluster module owns MDCI/CC-specific data, and only that data.

- `coupled_cluster` parses wavefunction settings, algorithmic/DLPNO settings, CC iteration history, coupled-cluster energy components, F12 corrections, perturbative triples, largest amplitudes, and CC natural orbital occupations.
- `eom_steom` parses CIS seed roots, IP/EA active-root selection, EOM roots, STEOM roots, root amplitudes, active/singles character, unrelaxed excited-state dipoles, STEOM spectra, and STEOM NTOs.
- Ordinary Mulliken/Loewdin/Mayer/Hirshfeld/MBIS/CHELPG population analysis is still handled by the existing population modules. NBO output is still handled by the existing NBO module. The `cc`, `ccsd`, `ccsdt`, `coupled_cluster`, `eom`, `steom`, and `eom_steom` aliases expand to those shared modules instead of copying their grammars.
- STEOM and EOM spectra use `spectrum_parser.py`, the same shared table parser used by TDDFT/CIS and CASSCF-derived spectra.
- STEOM NTOs use `transition_orbitals.py`, the same shared NTO parser used by TDDFT/CIS.
- TDDFT no longer consumes STEOM/CASSCF spectra or NTOs merely because the table format is shared; method-specific context decides which module owns the output.
- Raw ORCA report blocks are not embedded in normal CC/EOM/STEOM JSON, HDF5, CSV, or Markdown output.

## Double-hybrid / MP2 density reporting policy

The `density_analysis` module exists for ORCA outputs where one calculation prints population analyses for more than one density object.

- Double-hybrid and MP2 optimizations can print the SCF density, unrelaxed MP2 density, and relaxed MP2 density at the optimization geometry and again at the final stationary geometry.
- These are preserved as separate structured records with `stage` (`initial`, `final`, or cycle-specific), `density_kind` (`scf`, `mp2_unrelaxed`, `mp2_relaxed`), and the printed density filename such as `F3CNO.scfp`, `F3CNO.pmp2ur`, or `F3CNO.pmp2re`.
- The module records MP2 density-formation metadata, including stored relaxed/unrelaxed-density flags, SCF/correlated/energy-weighted density names, density trace, natural occupations, MP2 total energy, and gradient norm when printed.
- Mulliken, Loewdin, Mayer, Hirshfeld, MBIS, CHELPG, and NBO analyses inside each density block are parsed by their existing owner modules. `density_analysis` only slices the ORCA output into density contexts and calls those modules.
- Density-specific dipole blocks are parsed through the shared dipole parser and kept separate for SCF, unrelaxed MP2, and relaxed MP2 densities when ORCA prints them.
- The `opt` alias includes `density_analysis`, so double-hybrid geometry optimizations do not lose the MP2 density contexts when parsed as ordinary optimizations.

## Common recipes

### Single point, full standalone report

```bash
orca_parser sp.out --markdown
```

### Compact standalone report

```bash
orca_parser sp.out --markdown --detail-scope compact
```

### Full compare report

```bash
orca_parser calc_a.out calc_b.out --compare --detail-scope full
```

### GOAT ensemble within a chosen energy window

```bash
orca_parser goat.out --sections goat --markdown --goat-max-relative-energy-kcal 5
```

### TDDFT spectroscopy export

```bash
orca_parser vertical_tddft.out --sections tddft --markdown --csv
```

## Extracted data

### Core sections

These are always included.

| Module | Data |
| --- | --- |
| `metadata` | ORCA version, job name, method, basis, charge, multiplicity, job metadata, symmetry metadata |
| `geometry` | Cartesian coordinates, internal coordinates, symmetry-perfected geometry when printed |
| `basis_set` | Basis groups, atom mappings, shell count |
| `scf` | Final single-point energy, components, convergence diagnostics and tolerances, DIIS/SOSCF iteration histories, DFT data, spin expectation |

### Optional sections

| Module | Data |
| --- | --- |
| `orbital_energies` | HOMO/LUMO, orbital energies, irrep labels, occupied orbitals per irrep |
| `molecular_orbitals` | All printed real MO coefficient matrices, source blocks, spin channels, AO identities, occupations and printed precision |
| `basis_definitions` | Full orbital-basis primitives, contractions, shell definitions, atom mappings and same-job geometry |
| `qro` | Quasi-restricted orbitals for UHF calculations |
| `solvation` | CPCM/SMD, ALPB, COSMO-RS, and `%cpcm` / `%cosmors` metadata |
| `tddft` | Excited states, spectra, CI contributions, NTOs, energy-rank metadata, excited-state optimization metadata, and TDDFT/CIS optimization-step trajectory diagnostics |
| `coupled_cluster` | CCSD/CCSD(T)/F12 wavefunction settings, CC convergence, diagnostics, F12/triples corrections, largest amplitudes, and natural occupations |
| `eom_steom` | EOM/STEOM active-root selection, EOM roots, STEOM amplitudes, spectra, NTOs, and unrelaxed excited-state dipoles |
| `density_analysis` | Density-specific SCF, unrelaxed MP2, and relaxed MP2 population/NBO analyses, MP2 density formation metadata, sidecar density containers, and density dipoles |
| `casscf` | CASSCF convergence history, active-space setup, joined CAS-SCF/NEVPT2/QD-NEVPT2 state assignments, matrices, energy components, active-MO compositions, repeated population-analysis passes, spectra including SOC-corrected QDPT tables, QDPT eigenvectors, g tensors, and D tensors |
| `goat` | Final ensemble, populations, relative energies, thermochemistry, minimum/ensemble xyz references |
| `surface_scan` | Scan definitions, mode, coordinates, energies, optimized xyz files, sidecar files |
| `mulliken` | Charges, spin populations, reduced orbital charges |
| `loewdin` | Charges, spin populations, reduced orbital charges |
| `mayer` | Bond orders and atomic valence data |
| `hirshfeld` | Charges and spin populations |
| `mbis` | Charges, populations, valence-shell data |
| `chelpg` | Electrostatic potential charges |
| `dipole` | Cartesian dipole components, total magnitude, rotational constants |
| `vibrations` | Harmonic frequencies, ORCA vibration-count metadata, normal-mode displacements, IR/Raman stick spectra, overtone/combination bands when printed, and thermochemistry/free-energy corrections |
| `nbo` | NAO, NPA, Wiberg indices, Lewis structure, E(2), NLMO; repeated optimization blocks are selected by final-block provenance and NPA CSV/Markdown includes block/density/root metadata |
| `epr` | ZFS, g-tensor, hyperfine coupling, EFG, quadrupole |
| `geom_opt` | Per-cycle energies, convergence criteria, trust radii, RMSD, optimization settings |

### Section aliases

| Alias | Expands to |
| --- | --- |
| `all` | Everything |
| `charges` | `mulliken`, `loewdin`, `hirshfeld`, `mbis`, `chelpg` |
| `population` | `mulliken`, `loewdin`, `mayer` |
| `mos` | `orbital_energies`, `qro`, `molecular_orbitals`, `basis_definitions` |
| `bonds` | `mayer`, `loewdin` |
| `nbo` | `nbo` |
| `dipole` | `dipole` |
| `solvation` | `solvation` |
| `tddft` | `tddft` |
| `cc`, `ccsd`, `ccsdt`, `coupled_cluster` | `coupled_cluster`, `mulliken`, `loewdin`, `mayer`, `hirshfeld`, `mbis`, `chelpg`, `nbo`, `dipole` |
| `eom`, `steom`, `eom_steom` | `coupled_cluster`, `eom_steom`, `mulliken`, `loewdin`, `mayer`, `hirshfeld`, `mbis`, `chelpg`, `nbo`, `dipole` |
| `density_analysis`, `densities` | `density_analysis` |
| `double_hybrid` | `geom_opt`, `density_analysis` |
| `casscf` | `casscf`, `mulliken`, `loewdin`, `mayer`, `hirshfeld`, `mbis`, `chelpg`, `nbo` |
| `nevpt2` | `casscf`, `mulliken`, `loewdin`, `mayer`, `hirshfeld`, `mbis`, `chelpg`, `nbo` |
| `geometry` | `geometry`, `basis_set` |
| `epr` | `epr` |
| `freq`, `vibrations` | `vibrations` |
| `goat` | `goat` |
| `opt` | `geom_opt`, `density_analysis` |
| `scan` | `surface_scan` |

## CLI reference

The text command below works on outputs and directories. Use the dedicated
[reader CLI](docs/BINARY_READER.md) for binary inputs. It exposes three batch
commands with separate help and streams JSON Lines by default.

```bash
python -m orca_parser.binary files --help
python -m orca_parser.binary matrices --help
python -m orca_parser.binary states --help
python -m orca_parser.manual native-fields
```

```text
orca_parser [options] FILE [FILE ...]

Positional:
  FILE
      One or more ORCA output files or directories.
      Directories are searched recursively for *.out and *.log files.
      Auxiliary helper/ECP files such as *_atom83.out are skipped.

Section selection:
  --sections SEC [SEC ...]
      Sections or aliases to parse (default: all)

Output formats:
  --json / --no-json
  --csv / --no-csv
  --hdf5 / --no-hdf5
  --markdown / --no-markdown
  --compare

Markdown/report controls:
  --detail-scope auto|full|compact
  --goat-max-relative-energy-kcal N|all
  --casscf-orbital-window N / --casscf-orbital-energy-window N

JSON options:
  --indent N
  --compact
  --gzip
  --strip-none

HDF5 options:
  --h5-compression FILTER
  --h5-level N

Misc:
  --outdir DIR
  --summary
  --quiet
```

For the full up-to-date help text, run:

```bash
orca_parser --help
```

## Development notes

The codebase now has normalized parse-time views that downstream tooling should prefer over raw module payloads.

- `data["job_snapshot"]`
  Canonical job identity, family classification, display labels, symmetry summary, DeltaSCF metadata, excited-state metadata
- `data["final_snapshot"]`
  Normalized geometry-dependent properties such as geometry, frontier orbitals,
  dipole, charges, and bond orders. Optimization/scan selection is labeled as
  the last reported step; inspect convergence status separately.
- `data["job_series"]`
  Authoritative stepwise histories for GOAT, geometry optimization, relaxed scans, and excited-state optimization cycles

These layers exist to prevent repeated "first block vs last block" bugs and to keep Markdown, CSV, and CLI summaries aligned.

Calculation-family output behavior is also moving toward registry-driven dispatch, so new families can be added with less scattered wiring than before.
Parser-section registration now follows the same direction through `parser_section_registry.py`, so new sections and aliases can be added without editing `parser.py`.
Common standalone/comparison markdown sections now register through `output/markdown_section_registry.py`, and common CSV exports register through `output/csv_section_registry.py`, so new output sections can be added without extending the top-level writer lists.

### Reader plugins

A file reader can register `PluginBundle.reader_factory` independently of a text
section. See `orca_parser/modules/binary.py` for lazy registration. Calling
`open_reader("binary")` creates an application-owned reader. Registering a reader
does not scan companion files or import NumPy during ordinary text parsing.
Workbench consumes normalized records through this interface. Use the existing
`orca_fields` evaluator for supported spatial fields.

### How to incorporate a new module now

The recommended path is now an explicit plugin bundle with automatic
discovery.

1. Add a new module file under `orca_parser/modules/`.
2. Subclass `BaseModule` and implement `parse()`.
3. Export a `PLUGIN_BUNDLE` that declares what the module contributes:
   - parser sections
   - section aliases
   - optional calculation-family behavior
   - optional Markdown / CSV section hooks
   - optional CLI-visible plugin options
   - short documentation metadata
4. Let autodiscovery register the bundle into the existing registries.

That means a new feature can usually arrive by *adding one file* instead of
editing the top-level parser, Markdown writer, CSV writer, and help text in
parallel.

Example shape:

```python
from orca_parser.modules.base import BaseModule
from orca_parser.plugin_bundle import PluginBundle, PluginMetadata, PluginOption
from orca_parser.parser_section_plugin import ParserSectionAlias, ParserSectionPlugin


class MyNewModule(BaseModule):
    name = "my_new_section"

    def parse(self, lines):
        return {"example": True}


PLUGIN_BUNDLE = PluginBundle(
    metadata=PluginMetadata(
        key="my_new_plugin",
        name="My New Plugin",
        short_help="Parse my new ORCA section.",
        docs_path="docs/my_new_plugin.md",
        examples=("orca_parser calc.out --sections my_new_section",),
    ),
    parser_sections=(
        ParserSectionPlugin(key="my_new_section", module_class=MyNewModule),
    ),
    parser_aliases=(
        ParserSectionAlias(name="my_new_alias", section_keys=("my_new_section",)),
    ),
    options=(
        PluginOption(
            dest="my_new_threshold",
            flags=("--my-new-threshold",),
            help="Example plugin-owned CLI option.",
            default=0.1,
            type=float,
        ),
    ),
)
```

The parser/CLI bootstrap layer discovers `PLUGIN_BUNDLE` objects under
`orca_parser.modules` automatically. Plugin-owned option values are exposed to
modules through `self.context["plugin_options"]` and carried into parsed data
as `data["plugin_options"]`, so future family/render hooks can use the same
declarative option channel.

Sections can also declare lexical markers through
`ParserSectionPlugin(..., source_markers=(...))`. Import `SourceMarker` from
`orca_parser.source_index`. A string pattern matches an entire stripped line;
`ignore_case=True` uses lowercase equality. A compiled regular expression
searches the original line and preserves its captured text. Namespace marker
keys by plugin, for example `my_plugin:cycle`. Conflicting definitions for the
same key are rejected; identical declarations share their events.

Workbench result reuse is opt-in. Parser sections and calculation families can
declare `cache_version="1"` when their interpretation is deterministic and all
external input dependencies are tracked. Unversioned extensions continue to
parse normally with reuse disabled. See
[the live result cache contract](docs/WORKBENCH_RESULT_CACHE.md) for input
ownership, versioning, concurrent requests and lifetime requirements.

Eligible multi-file Workbench batches use bounded processes through the same
parser service. Single/small/unsupported plans keep serial processing. See
[parallel parsing](docs/WORKBENCH_PARALLEL_PARSING.md) for plugin compatibility,
memory admission, launch settings and measured limits.

The parser freezes the active declarations and builds one `SourceIndex` per
parse. `BaseModule` receives it as `self.source_index`; standalone module
callers can use `self.source_index_for(lines, markers)` to build an isolated
index. `events(key)`, `first(key)`, `at_or_before(key, line)` and
`count_through(key, line)` use zero-based, inclusive source positions. Check
`applies_to(lines)` and `supports(markers)` before reusing an index with another
buffer. Slices have independent coordinates. Source lines are read-only and
must never be edited in place. Keep indexes out of the exported context/data.
Indexes locate printed evidence; method, root, spin and stage interpretation
remain the responsibility of the owning plugin.

If the new data is authoritative final-step or stepwise history data, wire it
into the normalized parse-time layers instead of teaching each writer how to
guess it from raw payloads:
- `final_snapshot` for selected geometry-dependent properties, with an explicit
  selection label; the snapshot does not independently establish convergence
- `job_series` for stepwise histories
- `job_snapshot` for normalized job identity / classification

## Important ORCA-specific behavior

- Helper/ECP files such as `*_atom83.out` are treated as auxiliary ORCA outputs and skipped
- Recursive directory parsing skips helper files automatically
- Passing a helper file directly raises a validation error
- DeltaSCF jobs are labeled explicitly instead of being treated as ordinary single points
- `%tddft` / `%cis` geometry optimizations are labeled as excited-state optimizations
- Excited-state optimizations export target-state metadata, root-follow history, and cycle-by-cycle state/spectrum trajectory tables when available
- Geometry-dependent properties for multistep jobs use the selected latest
  reported blocks and available provenance; inspect convergence metadata before
  treating those properties as converged results
- UseSym jobs report point-group and irrep-group information separately when ORCA prints both
- If neither `UseSym` nor an explicit `%sym` request enables symmetry, the normalized input intent is treated as symmetry-off to match ORCA's default behavior
- GOAT jobs are exported as GOAT calculations, not ordinary single points or optimizations
- Relaxed surface scans are treated as scan jobs, not ordinary geometry optimizations

## Direct binary and companion files

Inspect a completed calculation without running ORCA. This example needs only a
GBW. Add a density container and its matching index to list named matrices.

```python
from pathlib import Path
from orca_parser import open_reader

with open_reader("binary") as reader:
    gbw = Path("run.gbw")
    print(reader.summary(gbw))
    density = gbw.with_suffix(".densities")
    if density.is_file():
        menu = reader.summary(density)
        if menu["matrices"]:
            name = menu["matrices"][0]
            matrix = reader.matrix(density, name, version=menu["source_version"])
            print(name, matrix.shape)
```

Use `open_states` and `open_matrices` for repeated selections. For batches use
`read_many`, `state_map` and `density_map`. The [binary manual](docs/BINARY_READER.md)
covers required companions, array semantics, active ranges, CIS numbering,
parallel memory budgets, cache invalidation, the Workbench API and troubleshooting.
The [saved-field guide](docs/NATIVE_FIELDS.md) distinguishes direct reads,
optional utility extraction and supported field sources.

## Printed wavefunctions for internal visualization

`orca_parser calculation.out --sections mos` retains full printed MO coefficients and orbital-basis definitions when `PrintMOs` and `PrintBasis` are present. The parser preserves RHF/RKS, UHF/UKS and ROHF/ROKS layouts and reports incomplete or ambiguous data.

The Workbench now generates orbital amplitudes, SCF electron density and supported spin density internally from these records: open **Densities → Generate from output**, select the source block, property and grid, then **Generate field**. No CUBE input or ORCA installation is required for supported printed wavefunctions. CUBE remains an import/export format. Install the numerical dependencies with `pip install -e ".[workbench]"`, or use `.[fields]` for the standalone numerical package.

This is a working candidate with explicit printed-precision and spin-validation limits. See [internal field generation](docs/INTERNAL_FIELDS.md), [the printed-wavefunction contract](docs/PRINTED_WAVEFUNCTION_CONTRACT.md) and [the density viewer](docs/DENSITY_VIEWER.md).

## License

GNU General Public License v3. See [LICENSE](LICENSE).
