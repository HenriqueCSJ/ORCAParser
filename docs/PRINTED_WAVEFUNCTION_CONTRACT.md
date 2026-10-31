# Printed wavefunctions and internal field evaluation

## Status and direction

**The parser layer and internal SCF/CASSCF field evaluators are implemented.** This
document defines the import and scientific contract. The evaluator consumes
these records in the separate `orca_fields` package; Workbench exposes generation
and the shared viewer. Supported fields, numerical checks, measured performance
and reference-comparison limits are in [INTERNAL_FIELDS.md](INTERNAL_FIELDS.md).
The [physics audit](DENSITY_PHYSICS.md) distinguishes printed-source fidelity,
analytical normalization, and sampling convergence.
Electrostatic-potential evaluation is not implemented.
Original CASSCF matrix-to-orbital association, state averaging and numerical
validation are described in [CASSCF_FIELDS.md](CASSCF_FIELDS.md).

The preferred route is internal evaluation from complete retained wavefunction
data. Installing ORCA must not be a prerequisite when the output already
contains sufficient information. A user-configured ORCA directory is an
optional future fallback for missing or unsupported data, using compatible
postprocessing utilities. Selecting that fallback must not silently launch a
new electronic-structure calculation.

The volumetric viewer generates supported fields internally or imports spatial
grids, then renders their surfaces and slices. Grid import, field evaluation, mesh extraction, and rendering are
separate capabilities. The existing `orbital_energies` section contains orbital
energies and occupations; `basis_set` contains composition and group mappings.
Neither supplies the full coefficient matrix and primitive basis needed for
internal reconstruction. The new `molecular_orbitals` and `basis_definitions`
sections address that data gap only.

## Retaining and importing the required output

For a calculation that the scientist already intends to run, request:

```text
! PrintBasis PrintMOs
```

The explicit print flags are:

```text
%output
  Print[P_Basis] 2
  Print[P_MOs] 1
end
```

`P_Basis 2` includes primitives in input format; `P_MOs` prints the coefficients
on convergence. Printing initial guesses or iteration matrices is different.
These options increase output size and cannot recover information omitted
from an existing text file. See the official
[output-control documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/output.html).

The normal import is:

```console
python -m orca_parser "job.out" --sections mos --no-csv --outdir parsed
```

The `mos` alias includes the existing `orbital_energies` and `qro`
sections plus `molecular_orbitals` and `basis_definitions`. The explicit form is:

```console
python -m orca_parser "job.out" --sections molecular_orbitals basis_definitions --no-csv --outdir parsed
```

These commands parse retained output; they do not evaluate a grid or run ORCA.
Inspect the JSON section diagnostics before attempting reconstruction. A missing
section means that the necessary printed block was not found, not that its
coefficients are zero. A structurally complete block is not yet a numerically
validated wavefunction.

## Source and selection contract

Keep every printed block, with its one-based source line positions and job
context. ORCA atom and orbital indices remain zero-based. Basis primitive row
numbers retain their printed convention rather than being confused with atom
indices.

Do not combine the first basis, last geometry, and last orbital matrix merely
because each is individually readable. Optimization steps, concatenated jobs,
spin channels, SCF results, and subsequent correlated calculations can print
different objects. A consumer must resolve one compatible geometry, orbital
basis, coefficient block, spin channel, and property/state identity. Ambiguous
associations remain unresolved.

MO headers can include qualifiers, for example `MOLECULAR ORBITALS (RHF, ROHF)`.
AO row labels and coefficient-column indices are authoritative. Orbital basis
blocks must be kept separate from `AUXILIARY/J`, `AuxJK`, `AuxC`, and other
fitting bases. Preserve custom atom/group assignments and explicit members;
neither a basis name nor an element-only lookup can reconstruct every job.

## Printed basis schema

The new `basis_definitions` section uses `schema_version: 1` and contains
`index_convention`, `coefficient_convention`, `blocks`, and `summary`.

Each block retains `block_index`, `job_start_line`, `source_start_line`,
`source_end_line`, preceding `geometry`, `groups`, `atom_group_mapping`,
`definitions`, resolved or unresolved `atom_definitions`, `counts`, `status`,
and `diagnostics`.

A definition retains its `definition_index`, explicit `selector`, `shells`,
source lines, and status. A shell retains `shell_index`, its printed `label`,
`angular_momenta`, expected and parsed primitive counts, `coefficient_columns`,
and `primitives`. Primitive records retain their printed index, numerical
`exponent` and `coefficients`, `printed_tokens`, `printed_precision`, and source
line. Input coefficients are preserved without normalization or rescaling.

Selectors distinguish element names, atomic numbers, and explicit atom members.
A bare `NewGTO 6` can identify carbon by atomic number; it must not silently
select ORCA atom 6. The legacy `L` combined-SP label is not angular momentum 8;
numeric higher-angular-momentum syntax must retain its separate meaning.

The derived `spherical_ao_count`, when available, assumes real spherical shells;
it must agree with the selected MO rows. Unknown shell syntax, contraction
column meanings, or atom assignments are diagnostics, not permission to invent
a basis. Exact selector handling and final parser diagnostics remain subject
to the root integration checks.

## Molecular-orbital schema

The new `molecular_orbitals` section uses `schema_version: 1`, `index_base: 0`,
`source_line_base: 1`, `coefficient_layout: "ao_rows_by_mo_columns"`,
`energy_units: "Eh"`, `occupation_units: "electrons"`, `blocks`, and
`precision_note`.

Each block has an `id` such as `mo-block-1`, its printed `header`,
`reference_type` (`UHF`, `RHF`, `RHF/ROHF`, or `unknown`),
`source: {line_start, line_end}`, `spin_assignment`, `channels`, `diagnostics`,
`completeness_scope`, `terminated_by_eof`, and `status`. Block status is
`complete`, `partial`, `ambiguous`, or `unsupported`. Completeness refers to the
printed matrix, not a complete wavefunction or a verified field-generation
input.

A channel has `id`, `spin` (`alpha`, `beta`, `restricted`, or `unassigned`),
`source`, `mo_indices`, `energies_Eh`, `occupations`, `ao_rows`,
`coefficients[AO][MO]`, `shape: [nAO, nMO]`, `missing_coefficient_count`,
`column_blocks`, `printed_precision`, `status`, and `diagnostics`.
`column_blocks` retains the printed column pagination and source locations.

Each AO row preserves its zero-based `row` ordinal, ORCA `atom_index`, `symbol`,
`label`, `printed_label`, one-based `source_line`, and `occurrence`.
Repeated labels must not collapse distinct radial shells or duplicate source
rows. `printed_precision` separately describes coefficients, orbital energies,
and occupations using `decimal_places`, `notation`, `exponent_range`, and
`source`. Missing or malformed entries are `null`; a printed numerical zero
remains zero.

ORCA coefficient columns can touch when a large positive value fills its fixed
width (for example `0.000000101.272251`). When tokenization cannot resolve the
expected values, the Parser uses the page's independently printed column
boundaries and validates every cell. It does not guess a split from decimal
digits, invent missing values or accept surrounding malformed content.

Spin attribution records whether it came from explicit labels or a supported
reference-header/table convention. Independent print blocks never repair each
other. Complex/spinor representations require an explicit supported evaluator;
the real-coefficient parser does not discard imaginary parts. No implicit
final-block selection, basis/geometry association, or wavefunction evaluation
is part of this section.

## Scientific conventions and limits

ORCA uses pure spherical 5D and 7F functions, including basis families sometimes
used with Cartesian functions elsewhere. Preserve per-atom modifications,
ghost centers, and ECP information rather than inferring the entire basis from
one global name. See the official
[basis-set documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html).

ORCA's native p order is `pz, px, py`; its d order is
`dz2, dxz, dyz, dx2-y2, dxy`. Higher-shell phases are also specific to ORCA:
the f(+3) and f(-3) polynomials have negative prefactors in its convention.
Angular and radial normalization are separate. The complete formulas are in
[real solid harmonics](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/orca_2json.html#definition-of-the-real-solid-harmonic-orbitals).
An evaluator must implement the supported convention explicitly; reusing a
different engine's shell order or signs without conversion is unacceptable.

Printed input-format contraction coefficients are not already evaluated,
normalized AO values. The older official manual describes them as unnormalized
in its [basis example](https://www.faccts.de/docs/orca/6.0/manual/contents/typical/properties.html).
Primitive and contraction normalization must be tested against overlap and
reference-field results. Do not silently renormalize molecular orbitals to hide
an incorrect basis transformation.

The retained TDDFT example
`sample_outs/RDB_LMMP/a/CH2Cl2/TDDFT/RDB_LMMP_TDDFT_CH2Cl2.out`
prints six-decimal MO coefficients and five-decimal occupations in its MO
table. That is an observed example, not a universal ORCA precision guarantee.
Retain token resolution, including exponent notation. Label a resulting field
as reconstructed from printed coefficients; do not imply binary-wavefunction
precision or convert omitted/overflowed values to zero.

For a compatible real-orbital SCF representation, electron density is
`rho(r) = sum_i occupation_i * psi_i(r)^2`. Use actual occupations, including
fractional values, rather than the frontier-orbital display's occupation cutoff.
UHF/UKS needs both coefficient sets: total density is alpha plus beta, and spin
density is alpha minus beta. ORCA uses orbital operators 0 and 1 for those two
channels, while ROHF collects spatial orbitals under operator 0. See
[orbital and density plots](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/plots.html).
General ROHF spin coupling must not be inferred solely from total spatial
occupations.

`state_context` retains effective output evidence, excluding input echoes and
comments. Matched sources expose nullable exact `reported_alpha_electrons`,
`reported_beta_electrons` and `reported_multiplicity`; DFT quadrature counts do
not populate exact spin counts. A conservative `explicit_high_spin` reconstruction
record carries the channel, indices, alpha/beta occupation vectors, maximum-Ms
convention and source evidence. The evaluator independently verifies the record.
This contract has synthetic/analytical coverage, with native high-spin validation
still pending. Multiconfigurational/transformed orbitals do not inherit SCF identity.

Printed normalization does not establish identity with a saved binary density.
The retained F3CNO diagnostic demonstrates a representation difference beyond
print rounding. Exported precision never recovers missing source information.

An SCF reconstruction is not automatically a CASSCF, correlated, excited-state,
transition, or difference density. A correlated one-electron density requires
the matching one-particle density matrix, or matching natural orbitals and
occupations with a justified diagonal representation. State-averaged and
state-specific objects must remain distinguishable. TDDFT relaxed and unrelaxed
densities are separate quantities; see
[TDDFT density analysis](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/tddft.html#population-analysis-of-excited-states)
and [CASSCF orbital representations](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/CASSCF.html).

Electrostatic potential additionally requires the nuclear contribution and the
Coulomb potential of the selected electron density. Pointwise density values,
orbital amplitudes, and atomic population charges are not substitutes for that
operation. The evaluator must define its ECP/ghost-charge treatment, coordinate
units, potential units, and boundary approximation if solving from a finite
grid. ORCA's optional `orca_vpot` utility uses matching geometry/basis, a selected
density, and target positions in atomic units. See
[orca_vpot](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html#orca-vpot).

## Optional ORCA fallback

A configured ORCA directory may later provide `orca_2json`, `orca_2mkl`,
`orca_plot`, or `orca_vpot` for an explicitly selected input and property.
`orca_2json` can export basis and MO data from GBW-like containers; density
matrices require the matching `.densities` data and an explicit request.
See [export options](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/orca_2json.html).

The Workbench must check executable/container compatibility and report exactly
which route was used. If neither complete printed data nor a compatible
configured fallback is available, explain the missing data. Do not silently
change the method, state, geometry, basis, or requested property. This fallback
is an intended integration, not an existing one-click generation feature.

## Required evaluator validation and performance tests

Before enabling internal evaluation as a supported route:

1. Check source mapping, dimensions, finite values, shell coverage, occupations,
   and compatibility of the selected geometry and matrix. Test partial blocks,
   alpha/beta separation, repeated jobs, custom atom bases, and unsupported
   shells explicitly.
2. Test analytical primitive/contracted overlaps and `C^T S C` against the
   appropriate identity matrix, with tolerances tied to printed resolution.
   Record failures rather than repairing them by hidden normalization.
   Identify discarded/null vectors from linear-dependence handling before
   interpreting matrix dimensions, zero orbital energies, or virtual orbitals.
3. Compare asymmetric s/p/d/f test cases with compatible ORCA reference fields
   at identical physical points. Detect axis permutations and relative basis
   phase errors. A whole-orbital sign change may be physically equivalent for
   one orbital density, but cannot excuse inconsistent component signs.
4. Compare total and spin densities independently. Check `Tr(P S)` against the
   represented electron count and the alpha/beta difference. Account for ECP
   electrons; do not assume the sum of atomic numbers is the represented count.
5. Separate wavefunction reconstruction error from finite-grid integration
   error. Compare pointwise fields before comparing grid integrals. Refine box
   extent and spacing around diffuse tails and nuclear cusps. A visually useful
   preview is not automatically suitable for quantitative integration.
6. Validate any state/correlated route against its selected density matrix.
   Validate ESP separately, including its sign, nuclear/electronic parts, ECP
   behavior, and spatial boundary treatment. Do not advertise those routes on
   the strength of an SCF electron-density test.
7. Benchmark text import, normalization/overlap preparation, AO evaluation,
   orbital contractions, field accumulation, mesh extraction, and display
   separately. Report atom/AO/orbital/grid counts, elapsed time, and peak memory.
   Use bounded numerical batches and compiled array kernels where profiling
   supports them; the orchestration language alone is not the bottleneck.
8. Reuse unchanged source data and grids. Camera, colors, transparency, clipping,
   and isovalue interaction must not reparse coefficients or regenerate fields.
   Make preview sampling explicit and prevent stale asynchronous results from
   replacing a newer request.

The implementation and root checks are recorded in [INTERNAL_FIELDS.md](INTERNAL_FIELDS.md).
The requirements above remain applicable when extending supported representations.

## Implemented ownership and root checks

All source-file grammar belongs to ORCA Parser: `modules/molecular_orbitals.py`,
`modules/basis_definitions.py`, and the reusable `cube.py` reader. The Workbench
imports these outputs; it does not parse a second copy of ORCA text. Shared job
boundaries live in `wavefunction_context.py`; `wavefunction_sources.py` binds
printed matrices to the nearest preceding orbital basis and current geometry
within a job. It verifies per-atom AO shell/component order, dimensions, source
identities and reported electron-count consistency. It neither chooses a final
scientific state nor certifies a reconstructed field.

The parser preserves RHF/RKS, UHF/UKS and ROHF/ROKS declarations. Header wording,
reported reference, resolved reference and spatial/spin layout remain separate.
A combined `RHF, ROHF` print heading is resolved only by compatible same-job
evidence. In some DFT outputs ORCA reports the HF-style spatial reference label;
method/functional information is retained elsewhere and is not guessed from the
coefficient matrix. Shared open-shell orbitals are never copied into fabricated
alpha/beta matrices. Fractional occupations remain numeric source values.

Root verified 61 focused MO/basis/association/plugin tests, including all six
reference spellings and partial/ambiguous inputs. Two retained output files also
passed the normal `ORCAParser.parse(sections=["mos"])` entry point: F3CNO has two
independent UHF blocks, each with alpha/beta 342 by 342 matrices; the RDB_LMMP
restricted fixture has a 1722 by 1722 matrix. No coefficients are missing; all three
blocks match their full basis/component ordering, geometry identities and printed
electron totals (48 or 340). Each retained coefficient matrix prints six decimals.
Those original checks established parser/data consistency. Subsequent internal
reconstruction checks are recorded separately in [INTERNAL_FIELDS.md](INTERNAL_FIELDS.md).

After transferring the CUBE reader into the parser, the combined suite passed
94 tests: the 61 above, 28 volume-operation tests and five reader/ownership tests.
The parser-only CUBE API is `orca_parser.cube.read_cube(path)` or
`orca_parser.cube.parse_cube(text)`. Grid reading uses optional NumPy; ordinary
ORCA text parsing remains available without NumPy, SciPy or Workbench imports.

Pre-parser checkpoint: `checkpoint/mo-parser-before-20260917` at `cde5212`.
The tested CUBE reader/viewer is independent of the internal evaluator.
The native ORCA generation benchmark remains a reference/fallback test, not the
required product route. No new electronic-structure calculation was launched.
