# Saved orbitals and density matrices

## Choose the saved source

Open the completed calculation in Workbench and go to **Densities → Generate
from output**. With saved-file evidence the selector tries **Automatic ·
binary first**. To choose explicitly, expand **Source options**, set
**Wavefunction source** to **Saved wavefunction** and select a **Saved
wavefunction reader**. Choose **ORCA Parser binary reader** to require direct
access without starting a utility. Use **Printed output** for a complete
[printed wavefunction](PRINTED_WAVEFUNCTION_CONTRACT.md).

1. Keep the original same-stem `.gbw` beside the output. Saved orbital sets
   include GBW and recognized QRO, UNO, LOC and NATORBS derivatives.
   For electron or spin density keep `.densities` and its matching
   `.densitiesinfo` when present. Unindexed recovery is limited to the
   [validated QD layout](BINARY_READER.md#formats-and-checks) and needs the
   matching `.out` and GBW. Never manufacture an index.
2. Select the exact record in **Saved density or orbitals**. For an orbital,
   choose the spin channel and zero-based orbital index. Verify the method,
   multiplicity and root in **Source details**. A unique electron-density
   record can be offered automatically. Competing records require a choice.
3. Set the property and grid and choose **Generate field**. Review the reported
   reader and source. If a companion changed, select **Refresh source
   availability** and choose the record again. Generation, cancellation,
   sections and CUBE export use the [shared viewer](DENSITY_VIEWER.md).

For a list, state projection or matrix preview without a field, use **Raw data
→ Binary companion files**. The [binary manual](BINARY_READER.md) also covers
full arrays in Python and NPZ. A readable container alone does not establish
that its vectors are valid inputs for a field.

## Optional ORCA utilities

When the direct reader cannot recognize the saved files, automatic discovery
can try the utility route. You can also select an installation yourself under
**ORCA installation settings**. A failed field validation is a reason to
inspect the source and retain the selected root and density.

The Workbench discovers local ORCA installations and conventional WSL ORCA
directories. An optional installation directory/WSL distribution can be entered.
Use the same ORCA version that wrote the binary files. Directory version labels
are hints; the utility must accept the file and the export retains its actual
ORCA header. A version mismatch is an error, never a reason to reinterpret data.

The external route launches `orca_plot` and `orca_2json` on isolated copies. This extracts
existing parameters; it does not restart an SCF, CASSCF or NEVPT2 calculation.
WSL extraction uses its native temporary filesystem to avoid repeated binary
I/O across the Windows mount. Original calculation files are never modified.

## Responsibilities and data

`orca_parser.binary` checks file identity and binary layouts, reads selected
matrices, converts the primitive coefficient convention and preserves AO order.
It returns the shared saved-wavefunction records directly in memory.
`orca_parser.native_wavefunction` owns the official JSON/MessagePack grammar,
AO/basis/geometry/orbital association, and exact native density identities.
`orca_workbench.native_wavefunctions` owns utility discovery, isolated staging,
extraction, cancellation and bounded session caches. `orca_fields` validates
and evaluates the resulting structured records using its existing compiled
CPU kernels. The existing generation queue and viewer are reused.

The official [orca_2json utility](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/orca_2json.html)
provides basis functions, molecular orbitals and explicitly named densities.
MessagePack avoids large intermediate text exports. It is included in the
Workbench installation dependencies.

- Saved orbitals provide their actual coefficients and zero-based index.
- Natural-orbital amplitudes remain usable independently of their occupations.
  Direct NATORBS selection provides amplitudes only. For the official export
  route, occupation-derived density additionally needs a matched, independently
  reported electron count and valid occupations. Native occupations are never
  accepted as their own electron-count check; nuclear charges alone do not
  establish effective-core or ghost-atom conventions.
- A named total/spin density uses that exact complete AO matrix, including all
  off-diagonal terms. Total occupations never replace a correlated spin matrix.
- `root` and `iroot`, multiplicity, method token and SOC identity stay distinct.
  Generic `scfp`/`scfr` storage names alone do not establish a correlated state.
- MO intermediate matrices are excluded from the AO density selector.

## Numerical contract

For AO values `chi`, the field is `chi^T P chi`. The factorization uses
`S=L L^T`, diagonalizes `L^T P L=U w U^T`, and evaluates orbitals
`C=L^-T U` with weights `w`. Every eigenvalue is retained, including tiny
signed values. No rank cutoff, orbital repair, occupation clipping or density
rescaling is applied. This preserves the original AO quadratic form.

Checks include the complete native MO overlap matrix, density symmetry,
dimensions, finite real values, `Tr(P S)` and occupation bounds. A saved spin
matrix is checked on its own and, when the exact companion total density is
available, through `(D+S)/2` and `(D-S)/2`. An unknown state expectation remains
unknown; it is not inferred from a generic filename or the preceding SCF guess.

Explicit supported occupation bounds are [0,2] for the total matrix, [-1,1]
for spin differences and [0,1] for spin-resolved matrices, with a small numeric
tolerance. A perturbative matrix outside these bounds is currently rejected
with an explanation; it is not silently repaired or offered as a supported
N-representable density. Native real spherical s/p/d/f/g functions are supported.

## Limits

Saved parameter fidelity does not establish finite-grid convergence. Refine
grid spacing and box extent for quantitative work. X2C/DKH fields retain the
reported orbital representation; relativistic property picture-change is not
applied. ECP core density reconstruction and complex spinor/vector-spin fields
remain unsupported. SOC electron matrices are available when an explicit real
AO scalar density is stored; scalar natural occupations cannot reconstruct SOC
spin density. Saved corrected-reference densities are not relabeled as a full
perturbatively corrected NEVPT2 density.

Generation uses bounded parallel CPU work, not GPU computation. GPU/WebGL
continues to handle 3D display. Extraction and prepared-wavefunction caches
avoid repeating those stages for a new grid on the same unchanged source.

## Historical utility-route checks

The following results describe the September 2026 utility implementation at
the time of the original tests. Its pre-change checkpoint was
`checkpoint/native-wavefunction-before-20260917` at `23ecdec`. These timings
include staging and external extraction. See the [reader comparison](BINARY_READER.md#validation)
for direct binary access.

### Retained BiC check

The user's `Bi/CAS_5_7_NEVPT2/BiC.out` calculation has 61 atoms and 2,002 AOs.
ORCA 6.1.1 successfully discovered 105 scalar density records, one GBW orbital
set and 20 root-specific QD-NEVPT2 natural-orbital files. Initial discovery and
staging took 70.95 s, including the 2.75 GB density container and all orbital
file checks. Extracting quartet-root-0 spin plus its exact total companion took
14.74 s. These are one-run measurements on the development machine.

The saved root-0 quartet AO electron/spin traces are 443.000000254 and
2.999999978, versus 443 and 3 expected. Both pass the occupation checks without
clipping or rescaling. At 128 deterministic molecular points, the factorized
fields agree with direct AO quadratic forms within 5.33e-15 (electron) and
1.11e-16 e/bohr^3 (spin). This is a root-specific saved source, distinct from
the printed equal quartet/doublet ensemble with spin integral 2.

An independent ORCA 6.1.1 `orca_plot` spin grid for the same named record,
sampled at 24 cubed points, agrees with the internal evaluator with relative
L2 error 2.82e-6 and maximum absolute error 2.15e-7 e/bohr^3. The reference
CUBE rounds both coordinates and field values. This check establishes agreement
on that grid, not grid convergence or relativistic picture-change correctness.

Full-rank 80-cubed electron/spin evaluation on four CPU workers took
40.11/39.60 s, excluding extraction/preparation. A 24-cubed spin grid took
1.67 s. Full AO matrices retain all eigenvalues; their evaluation is slower
than the smaller occupied/active expansion of the printed route. The interface
shows progress throughout and supports cancellation.

Two additional retained sources exposed limits that are deliberately enforced:

- `BiC.mult.4.iroot.0.QD-NEVPT2.natorbs` has an occupation sum of
  443.2044292479763. Active MO 225 retains a larger occupation than the root's
  printed final natural occupations. Its orbital normalization passes, so
  amplitudes remain available; its occupations are rejected for total density
  rather than repaired or replaced with a printed value.
- `Tdens-CASQDSOC.root.0.p` exports a nonsymmetric AO matrix, with maximum
  transpose difference 0.0020745. Its scalar quadratic trace is 442.985125,
  against 443 expected. This retained SOC record is rejected. The implementation
  does not relax validation thresholds or renormalize it to make a plot.

### Workbench verification

The actual BiC output was reparsed in the running production server. Automatic
selection found the matching WSL ORCA 6.1.1 installation. The UI generated the
exact quartet-root-0 spin record at 48 cubed, showed progress throughout, and
opened it in the existing 3D viewer. The same field was inspected in the
full-width 2D section view, with controls hidden and exports available.
The spin preview took 36 s from submission to display in this cold-session
check (15.43 s numerical sampling, 6.40 s preparation, plus extraction/transfer).

Native `BiC.gbw` MO 219 was then generated through the same controls. Cached
parameters were reused; the complete task took 7 s, with 1.14 s preparation
and 1.67 s sampling. Its analytical norm was 0.999999998066. Both generated
fields remain selectable in the live viewer.

Root validation passed 248 targeted Python tests, the generation model check,
the production TypeScript/Vite build and the native/printed UI lifecycle
regression. The build retains its existing large-chunk warning.
