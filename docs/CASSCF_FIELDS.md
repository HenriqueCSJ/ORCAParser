# CASSCF orbitals and density fields

17 September 2026. Pre-change checkpoint: `checkpoint/cas-density-before-20260917`
at `5ee19e9`. This extension repairs the earlier SCF-only generator. It does not
run a new ORCA calculation or require ORCA when the retained output is sufficient.

## Selecting a source

This guide covers the **Printed output** route. For an indexed CAS state or a
supported unindexed QD-NEVPT2 record, use [the binary reader](BINARY_READER.md)
or select the exact [saved wavefunction](NATIVE_FIELDS.md) in Workbench.
A printed state average and a saved individual root represent different sources.

## Source identity

The Parser identifies final original CASSCF spatial orbitals separately from
the preceding SCF guess. `wavefunction_sources.sources[].casscf_density` binds
the active-space electron and optional spin 1-RDM to one coefficient channel,
inactive/active orbital ranges, geometry, basis and explicit weighted states.
It records matrix precision and source lines. Text parsing remains entirely
in ORCAParser; the numerical evaluator consumes these structured records.

The current text association requires explicit converged orbital finalization,
a completed final-printing density recomputation, natural active orbitals,
matching final/printed occupations, complete matrices, explicit normalized
global root weights, and an uninterrupted original CASSCF source. It rejects
ambiguous, unfinished, conflicting and post-NEVPT2 associations. This is a
deliberately bounded supported output pattern, not every possible CAS print mode.
Electron and spin matrices are independently required for their respective
fields; total natural occupations never stand in for spin information.

## Evaluation

With inactive spatial orbitals i and active orbitals p,q:

```
rho(r)  = 2 sum_i psi_i(r)^2 + sum_pq D_pq psi_p(r) psi_q(r)
spin(r) =                     sum_pq S_pq psi_p(r) psi_q(r)
```

Spin means alpha-minus-beta electron number density for the reported
maximum-Ms state or weighted ensemble. Its integral is the weighted sum of
`multiplicity - 1`, not the multiplicity of the preceding SCF guess.

The evaluator validates real symmetry, completeness, electron trace and
eigenvalue bounds. When spin is present, `(D+S)/2` and `(D-S)/2` must obey
the alpha/beta occupation bounds [0,1], within printed resolution. Both full
matrices are evaluated through a real spectral factorization. Off-diagonal
terms and signed weights are retained; no clipping, rescaling or inferred
spin occupations are applied. Factorization does not alter the original
CAS orbitals available through the orbital-amplitude selector.

All-space normalization uses the full contraction with `C_active^T S_AO
C_active`, including off-diagonal terms, plus inactive pairs for electron
density. The existing compiled Gaussian kernels, bounded parallel batches,
float64 storage, progress, cancellation, cache and shared viewer are reused.
GPU generation remains unimplemented; 3D display uses WebGL.

## Retained Bi test

The retained example uses `Bi/CAS_5_7_NEVPT2/BiC.out`.
No files in the calculation folder were modified.

- 61 atoms, 2,002 spatial orbitals; inactive ORCA indices 0–218, active 219–225.
- CAS(5,7), ten quartet and ten doublet roots, each with global weight 0.05.
- Convergence at line 3265; finalization 3266; final-printing iteration 3271.
- Electron/spin matrices at lines 5454/5478; coefficient block at line 221761.
- Full electron and spin traces are 443 and 2; active electron trace is 5.
- Nonzero off-diagonal spin entries, including -0.022389, are retained.

On this machine, preparation took 1.29 s. Four CPU workers generated 80-cubed
spin/electron grids in 5.41/8.40 s respectively (compiled kernel cache already
available; excludes parsing and display). The analytical all-space integrals
were 1.9999988393 and 443.0000319609, with no normalization adjustment.
Direct quadratic evaluation at 40 deterministic points agreed with the
factorized spin field within 2.35e-17 e/bohr^3. Discarding spin off-diagonal
terms would change sampled values by up to 5.73e-5 e/bohr^3 in that point set.
These are numerical reconstruction checks, not finite-grid convergence proof.

## Scope and limits

The Workbench names this source **CASSCF CAS(5,7) · state average · 20 states**.
It is not an individual root, a full NEVPT2 dynamically correlated density,
or a spin-orbit density. The folder's saved root-specific QD-NEVPT2 natural
orbitals and density containers are now handled by the separate
[saved-wavefunction route](NATIVE_FIELDS.md). Its exact root/density selection
does not change the identity of the printed state average described here.

Printed coefficients/matrices/coordinates limit precision. The X2C field is
an orbital-representation reconstruction: property picture-change is not
applied. Grid resolution and box convergence remain the user's explicit
scientific checks; an 80-cubed preview does not resolve every near-nuclear
feature. ECP core reconstruction and complex spinor support remain excluded.

ORCA's [CASSCF documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/CASSCF.html)
distinguishes natural/canonical orbital spaces and state averaging. Its
[NEVPT2 documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/NEVPT2.html)
distinguishes corrected reference wavefunctions from perturbative density
corrections. These are distinct source contracts in this implementation.

## Regression checks

Analytical normalized Gaussian fixtures compare the implementation directly
against full quadratic forms, test signed spin weights, serial/parallel
agreement, exact original orbital amplitudes, off-diagonal normalization,
zero-weight state identity, optional missing spin data and invalid matrix
rejection. Parser fixtures cover source boundaries, convergence/finalization,
occupations, weights, symmetry, precision and incomplete records. Existing
SCF/API regressions and generation lifecycle checks remain applicable.
