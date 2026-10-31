# ORCA Workbench module architecture

The Workbench is organized as scientist-facing plugins. ORCA Parser remains the
authoritative extraction layer; Workbench modules consume parser-normalized jobs,
properties, row tables, provenance, and snapshots, then present the best tool for
the scientific question.

For interface and plugin changes, apply the current
[interface standard](../../../../docs/WORKBENCH_INTERFACE_STANDARD.md).
The [Workbench direction](../../../../docs/WORKBENCH_DIRECTION.md) and
[CASSCF brief](../../../../docs/CASSCF_WORKSPACE_BRIEF.md) retain scientific
workflow context, subject to their historical-status notes. Each module must
make its selected scientific object, complete-data access, comparison semantics,
and figure/data export behavior explicit. The contracts below support those
tools; they should not become the main user-facing content.

## Files

The current [interface and plugin standard](../../../../docs/WORKBENCH_INTERFACE_STANDARD.md)
defines shared UI primitives, numerical ownership, cache invalidation and
automatically discovered source plugins. Use `pluginSdk.ts` for new extensions.

- `types.ts` defines the plugin contract shared by the host and every module.
- `pluginManifest.ts` stores static module identity, scientific contract,
  presentation priority, tone, and research-source anchors.
- `modulePresentation.ts` stores the module-specific presentation profile:
  primary question, recommended first view, audit signal, caution, and parser
  evidence checklist.
- `pluginRuntime.ts` merges the static manifest with the runtime renderer,
  availability gate, and count function via `defineWorkbenchModule`.
- `pluginArchitecture.ts` contains registry-level, data-only helpers for
  evidence readiness, plugin lookup, and architecture audit export.
- `pluginDiscovery.ts` validates versioned bundles from `plugins/**/*.plugin.{ts,tsx}`;
  the host discovers them at build time and includes them in its existing registry.

## Plugin boundary

Each plugin has three parts:

1. Manifest identity and scientific contract.
2. Runtime behavior: `count`, optional `isAvailable`, and `render`.
3. Parser-backed context: active job, selected parser property keys, extracted
   row tables, provenance, snapshots, and host export settings.

Renderers should stay focused on tool behavior. They should not own registry
audit rules, global module lookup, or manifest export logic.

## Spectroscopy Workbench Boundary

Spectra is the master spectral workbench. It consumes a shared spectral dataset
contract and adapts to the parser-backed spectrum families that are actually
available in the job: electronic UV/Vis absorption, CD/ECD, vibrational IR,
Raman, and future emission, X-ray/core, EPR-field, NMR, Mossbauer, or imported
experimental datasets when structured payloads exist.

- `spectra` owns the shared spectral dataset inventory, stick/envelope plotting,
  axis and unit transforms, line-shape/FWHM/shift/scale/normalization controls,
  per-series style and annotation routes, selections, comparison, peak/band
  analysis, and exports for datasets, figures, styles, peaks, bands, and
  selections.
- `vibrations` remains the normal-mode and molecule-animation specialist. It
  owns selected-mode animation, displacement vectors, low/imaginary-mode
  diagnostics, Raman laser/temperature assumptions, and thermochemistry context,
  while its parser-backed IR/Raman sticks also feed the Spectra master
  workbench.
- `epr` remains a spin-Hamiltonian and tensor workspace until a real spectral
  simulation payload is available. Parsed EPR tensors alone are not a spectrum.
- Emission/vibronic, X-ray/core spectroscopy, NMR, Mossbauer, and other families
  can join the Spectra inventory only through structured parser payloads and
  family-native controls; the UI must not fake missing physics.

The shared spectral dataset contract may describe family vocabulary such as
oscillator strength, rotatory strength, IR intensity, Raman activity, frequency
scale factor, or reference alignment as typed metadata. React still treats these
as parser-backed inputs plus presentation-layer transforms, not as raw-output
extraction.

React must remain parser-backed. A viewer may derive display transforms and
presentation-layer metrics from structured parser payloads, but it must not
scrape ORCA text or infer missing spectroscopy data.

Named `{key, title, ...tables}` block arrays from any producer also participate
in the common table/spectral discovery. Their optional `PropertyTableBlock`
descriptor is exported by the plugin SDK. Existing table IDs stay stable; new
leaf tables retain original row positions and complete source records. The
same electronic adapter separates source kind/gauge/SOC contexts and honors
native transition labels. Do not create a separate method-owned spectrum
renderer or merge different gauges into one curve.

## Modularization rule

When extracting more code from `App.tsx`, prefer this order:

1. Move pure data builders into `workbenchModules`, `modules`, or
   `workbenchDomain` as appropriate.
2. Move one complete workspace renderer only when its helper types and data
   builders can move with it cleanly.
3. Keep layout/CSS behavior unchanged unless the task is explicitly UI work.
4. Validate with `npm run build`, the applicable model and synthetic browser
   suites (`test:casscf-model`, `test:scientist-ui`, `test:job-details`),
   `npm run test:ui` when reference outputs/backend are available, and
   `git diff --check` before creating a checkpoint commit. Report unavailable
   fixture or renderer coverage explicitly.
