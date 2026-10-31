# Density physics and numerical verification

17 September 2026. This audit covers the printed-wavefunction density pipeline,
field arithmetic, section data, and scientific display semantics. It is not a
certification of every Workbench module or every ORCA wavefunction family.
Pre-change checkpoint: `checkpoint/density-physics-before-20260917` (`d152ee9`).

## Physical contract

For real unrestricted SCF orbitals, the evaluator computes

\[
\rho=\sum_i n_i^\alpha|\phi_i^\alpha|^2+
       \sum_j n_j^\beta|\phi_j^\beta|^2,\qquad
\rho_s=\sum_i n_i^\alpha|\phi_i^\alpha|^2-
       \sum_j n_j^\beta|\phi_j^\beta|^2.
\]

Here spin density means alpha-minus-beta **electron number density**. It is not
magnetization, a local expectation of S squared, or an independently correlated
spin density. All-space integrals are N and N-alpha minus N-beta. A single
orbital amplitude is normalized using the integral of its squared amplitude,
not its signed amplitude integral. No occupation factor is applied to an orbital
amplitude or to the user's explicit square operation.

RHF/RKS uses shared spatial occupations and zero spin density. Restricted
high-spin reconstruction requires affirmative effective output, exact spin
counts, consistent multiplicity, and complete integer spatial occupations.
The Parser emits explicit alpha/beta occupations; the evaluator independently
checks them. General CAHF/SAHF/user-CSF cases are not inferred. ORCA documents
ROKS as high-spin only, whereas ROHF includes more general cases.
[ORCA reference types](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/hftype.html).

Matched original CASSCF 1-RDMs now have a separate full-matrix route;
see [CASSCF_FIELDS.md](CASSCF_FIELDS.md) for ensemble identity, off-diagonal
spin terms and validation against the retained Bi CAS(5,7) output.

ECP core densities, other correlated/transition density matrices, spinors/complex
orbitals, internal electrostatic potentials, and shells above g remain outside
this evaluator. Unsupported data must not silently become an SCF density.

## Source identity and precision

The Parser owns all ORCA text interpretation. A generic MO heading cannot
override an effective UHF declaration and pass with only one spin channel.
Input echoes and comments are not effective state evidence. Transformed/natural
orbital headings and explicit multiconfigurational context cannot inherit a
canonical SCF density identity. Missing data are not zeros and blocks are never
silently substituted. Exact reported alpha/beta populations remain distinct from
DFT quadrature lines named N(Alpha) and N(Beta).

Generated fields and imported CUBE samples now retain float64 values, as do
arithmetic, interpolation, section probes and CSV data. Generated/derived CUBE
exports carry 17 significant digits. Original CUBEs remain unchanged on export.
Mesh/rendering transport uses float32 separately. This fixes an actual defect:
two imported samples 1.00000001 and 1.00000000 previously subtracted to zero.

Density summation uses Neumaier compensation across orbitals and spin channels.
Complex containers, nonfinite counts, invalid occupations, inconsistent spin
populations and ill-conditioned grids fail explicitly. Full analytical C-transpose
S C tests retain their original printed-precision-aware tolerances; coefficients
are neither repaired nor renormalized. The analytical checks establish internal
consistency, not equality to an independently saved binary wavefunction.

## F3CNO discrepancy isolated

Previously, the retained 120-cubed native spin comparison failed the original
relative-L2 and peak-scaled maximum criterion of 5e-5. A new diagnostic used
**ORCA 6.1.0 orca_2json on copies of existing GBW/density files**, with no new
electronic-structure calculation and no change to the production generation
route. This official utility exports stored orbitals and density matrices.
[ORCA JSON utility](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/orca_2json.html).

Both saved density matrices equal the matrices constructed from binary MOs:
relative L2 differences are 8.43e-16 for scfp and 4.26e-15 for scfr. The printed
block instead differs from those matrices by 5.09e-5 and 9.22e-5 respectively.
Thousands of occupied coefficients differ beyond their printed half-unit even
after individual MO phase alignment. Orbital rotations alone need not change a
density; the density-matrix and real-space comparisons are the relevant evidence.

On identical grids and printed AO centers:

- Printed MOs: spin relative L2 **8.80756e-5**, peak-scaled maximum **2.57088e-4**.
- Binary MOs: spin relative L2 **1.61151e-6**, peak-scaled maximum **1.85530e-6**.
- Binary MOs and binary centers: **1.90443e-6** and **2.61868e-6**.

Both binary-orbital checks pass the unchanged 5e-5 criterion. Printed-MO total
density still passes: 5.88152e-6 relative L2 and 8.42320e-6 peak-scaled maximum.
Independent retained generator box endpoints define the comparison coordinates;
no fitting, rescaling, or changed acceptance threshold is involved. Remaining
micro-scale differences are not assigned a unique cause: printed basis/grid
coordinates and native ASCII samples still limit this diagnostic.

Thus the dominant failed spin comparison is isolated to the printed-versus-saved
source representation, rather than evidence of a wrong alpha-minus-beta formula
or AO evaluator. The exact internal ORCA step responsible for the representation
change is not established. Energy-only SCF termination is a contextual observation,
not proof of that mechanism. Printed generation must continue to identify its own
source instead of claiming to reproduce a saved binary density exactly.

Local repeatable diagnostic and results:
`output/density-physics/diagnose_reference.py`, `reference-diagnosis.json`,
`F3CNO.json`, and `export.log`. These are retained local validation data, not a
new runtime dependency or a published scientific figure.

## Grid accuracy and the actual AsC case

Analytical normalization and grid quadrature are different checks. The viewer
now separates the historical rectangular sample/voxel sum, composite trapezoidal
integration over the sampled endpoint box, and orbital norm. A single grid has
no automatic convergence certificate. Singleton axes have no box integral.

The actual AsC source reparses consistently with 1,943 AOs, occupations 198/195,
393 electrons and multiplicity four. Internal spin generation on an 80-cubed grid
completed in 13.50 seconds including preparation in this local run. Its analytical
all-space spin integral is **2.99997781**, versus the occupation expectation **3**.
The sampled box integral is **2.98301314**, so this grid is **not** a quantitatively
converged spin-population integration. No rescaling hides the difference. This
case has no independent native AsC spin-grid comparison in this audit.

AsC explicitly reports **X2C** in its effective output. The Parser now records
this method without inferring it from a basis name. Generated fields and the
pre-generation controls identify an **X2C orbital representation**, with
relativistic property picture-change **not applied**. Printed MOs/basis alone
do not supply the decoupling/property transformation needed to certify a fully
transformed relativistic local density. This distinction particularly matters
for core-sensitive analysis; the AO-representation spin integral above is not a
validation of transformed relativistic observables.
[ORCA picture-change documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/relativistic.html#picture-change-effects).

For quantitative use, refine grid spacing and box extent separately and inspect
both integral changes and the actual local feature of interest. Agreement of an
integral alone cannot certify local features; a narrow core peak can be missed.
Interpolating an existing grid supplies no new wavefunction information.

## Display and derived data

- Operations and resampling retain input warnings and a flat, deduplicated source
  history, which remains available after parent grids leave the session cache.
- Unknown imported CUBEs start with unknown quantity/units; electron density is
  no longer asserted by default.
- Negative values retain signed defaults regardless of their absolute scale.
- Default sign convention is blue negative, orange positive across representations.
- Two-dimensional color limits default to the entire field. Current-section and
  fixed manual scales are explicit choices, so scrolling does not silently amplify
  low-density tails.
- One full-width representation remains active at a time; scientific corrections
  do not change the established shared molecular style or single-view workflow.

## Verification boundary

Regression coverage includes independent Gaussian quadrature, displaced overlaps,
spin conservation, weak-difference cancellation, float64 import/operation/export,
skew-grid quadrature, source cardinality/state association, conservative high-spin
contracts, effective relativistic-method metadata, API lifecycle and real-backend
browser interactions. Final root verification passed 267 focused Python tests,
generation model and
lifecycle browser checks, the production build, and the real-backend volume
browser regression with two retained native fields. Root inspected the resulting
software UI screenshots. Restricted
high-spin support currently has analytical and synthetic contract tests; a suitable
native retained high-spin reference is still required for external validation.

Neither printing more digits in an export nor passing a software regression
recovers precision absent from the source or establishes scientific convergence.
