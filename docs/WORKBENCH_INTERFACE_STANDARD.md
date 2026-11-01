# Workbench interface and plugin standard

Contract: `orca-workbench/interface.v1` (31 October 2026). This is an implemented
software baseline; user acceptance of the appearance and scientific figure
approval are separate from implementation verification.

## One owner for each operation

ORCA Parser extracts and normalizes printed evidence. A Workbench module receives
structured data and selects the relevant scientific objects. Shared instruments
own plotting, molecular rendering, tables, comparison and export behavior.

| Operation | Shared owner | Consumer responsibility |
| --- | --- | --- |
| ORCA spectral table extraction | `orca_parser/modules/spectrum_parser.py` / `parse_spectrum_table` | TDDFT, CASSCF and coupled-cluster parsers identify their own section boundaries |
| Spectral dataset adaptation | `workbenchModules/spectralDatasets.ts` | Supply structured tables, source identity, physical quantity and units |
| Spectral instrument | `SpectraMasterWorkbench.tsx` | Select datasets; keep method-specific interpretation in the scientific module |
| Broadening, peak finding, integration | `spectralKernels.ts` | Pass explicit numerical settings; do not copy the formulas |
| Molecular view | `MoleculeViewer` and the existing shared engine | Supply compatible coordinates, properties and selections |
| Row inspection and CSV | `ModulePanels.TablePreview` | Supply complete rows and column metadata |
| Module frame and navigation | `WorkbenchShell` | Supply a valid plugin manifest and renderer |
| Panels, fields, toolbars and messages | `WorkbenchUi.tsx`, `workbenchInterface.css` | Compose these primitives; retain scientifically meaningful warning severity |

A new method does not justify a new spectrum plotter. TDDFT, STEOM/EOM and CASSCF
electronic absorption and CD/ECD records use the same electronic table adapter
and instrument. Absorption and signed rotatory strength retain different signal
semantics. Missing physics or source correspondence must remain explicit.

Raw Raman activity and laser/temperature-dependent relative Stokes intensity are
different quantities. The Vibrations specialist retains its mode animation and
Raman assumptions; its activity sticks also feed Spectra. Consolidating the
remaining specialist controls must preserve those assumptions and exports.

## Reuse and invalidation

- Parser responses and the host's extracted table arrays are immutable snapshots.
  Navigation counts and consumers share one cached spectral projection keyed by
  both snapshot identities. New parser responses or table selections invalidate
  it; in-place mutation is outside the contract. Weak references avoid retaining
  closed job snapshots solely for this cache.
- Within the master instrument, coordinate transforms, envelopes, processing,
  peak finding and comparison metrics are memoized by their actual inputs.
  Selecting a peak, editing an annotation or changing line color does not
  re-convolve an unchanged spectrum. Changing width, shape, signal scale, units,
  range or processing settings invalidates the corresponding stage.
- The transitional electronic audit plot mounts only when explicitly opened.
  Its remaining assignment/calibration paths are a migration boundary, not a
  template for new plugins. Do not expand or copy this alternate instrument.
- A module must consume an existing normalized value or shared service before
  implementing a new derivation. A display transform must keep its units and
  settings separate from the source value.

## Common visual grammar

All plugin renderers run inside the host's `.wb-module` frame carrying the
interface version. Application furniture uses the shared tokens:

| Element | Standard |
| --- | --- |
| Text and surfaces | Neutral shared theme; one application accent |
| Field/button text | 13 px; regular field text; 500 button weight |
| Labels | 12 px; sentence case; weight 500 |
| Panel headings | 15 px; weight 600 |
| Controls | Minimum 32 px height; 4 px corner radius |
| Panels | 6 px corner radius; 16 px padding (12 px on narrow screens) |
| Spacing | 4, 8, 12, 16 px tokens |
| Focus | Visible application accent outline; keyboard-accessible native controls |
| Tables | Shared search, columns, paging, complete/filtered export and row selection |

Use `WorkbenchPanel`, `WorkbenchToolbar`, `WorkbenchField`, `WorkbenchNotice`,
`DomainEmpty`, `TablePreview`, and `ModuleAuditDrawer` from `pluginSdk.ts`.
Existing specialist panels adopt the same `wb-panel` primitive class. Scientific
color scales, molecular rendering identity, chart units and warning meanings
remain the shared instrument/domain owner's responsibility. Decorative module
gradients, a second dark application header and module-specific control sizes
must not create independent application themes.

A workspace presents the selected object and its local controls, the primary
instrument, linked complete-data access and optional method details. Keep labels
readable at the ordinary viewport; wrap controls and long source names. Confine
wide data to a labeled, keyboard-focusable scroll region. Never hide scientific
records to make the layout fit.

## Automatically discovered Workbench plugins

Add a `*.plugin.ts` or `*.plugin.tsx` below
`orca_workbench/web/src/workbenchModules/plugins/` (nested folders are supported).
Export a `WORKBENCH_PLUGIN` bundle. Vite discovers these files automatically;
there is no additional `App.tsx` registration or built-in ID-list edit.
Built-ins continue through the existing manifest/runtime registry.

This is **build-time source discovery**. Run the frontend build and restart or
reload the installed application to distribute a new plugin. It is not runtime
installation of arbitrary JavaScript from an external directory. Python parser
plugins continue using their separate existing `PLUGIN_BUNDLE(S)` discovery.

Minimal `plugins/lab/example.plugin.tsx`:

```tsx
import {
  WORKBENCH_INTERFACE_CONTRACT, WorkbenchPanel,
  type WorkbenchPluginBundle
} from "../../pluginSdk";

export const WORKBENCH_PLUGIN = {
  id: "lab.example",
  interfaceContract: WORKBENCH_INTERFACE_CONTRACT,
  modules: [{
    id: "lab_example", label: "Example", hint: "Inspect a normalized result",
    tone: "neutral", category: "scientific",
    scientificContract: "Present existing parser evidence without re-extraction.",
    presentationPriority: ["selected object", "complete data"],
    researchSources: [],
    presentation: {
      primaryQuestion: "Which result was reported?", recommendedView: "Result panel",
      auditSignal: "Result absent", scientistCaution: "Preserve the source context.",
      evidenceChecklist: ["normalized result"]
    },
    cacheCapabilities: true,
    dataScope: ({ catalog, visibleKeys }) => ({
      keys: catalog.property_keys.filter(key => key === "example"),
      available: visibleKeys.includes("example")
    }),
    count: ({ visibleKeys }) => visibleKeys.includes("example") ? 1 : 0,
    render: ({ properties }) => <WorkbenchPanel title="Example result">
      <pre>{JSON.stringify(properties?.properties.example ?? null, null, 2)}</pre>
    </WorkbenchPanel>
  }]
} satisfies WorkbenchPluginBundle;
```

Module IDs use lowercase letters, digits, underscores or hyphens, starting with
a letter. Use a lab/package prefix. Bundle IDs and module IDs must be unique;
module IDs cannot override built-ins. Discovery validates version, presentation,
metadata and callbacks and fails with the source filename on a conflict.
If validation fails, the host reports the filename and keeps built-in analyses
usable; the extension set is not partially registered. JavaScript syntax/import
errors are still build errors.
Discovered modules appear under Extensions and inherit search, collapsed
navigation, the host frame and existing evidence/export bookkeeping.

## Sharing published results

The host adopts each successfully owned HTTP result as a read-only property
snapshot. Jobs, selected-key arrays, extracted tables and geometry frames also
carry explicit publication markers. Markers live in a WeakSet; they add no
fields to parser data or exports. Publication covers nested dependencies. Make
a new snapshot after an edit rather than changing published records in place.

The SDK exports `adoptPropertySnapshot`, `markWorkbenchSnapshot`,
`isWorkbenchSnapshot` and `memoizeSnapshot`. The latter is for synchronous pure
derived models, keyed by every input reference. It uses weak references, reuses
A/B/A snapshots, and retries a failed build. Promise-producing callbacks are
rejected. Persistent artifacts and asynchronous request ownership use their
separate service protocols.

`cacheCapabilities: true` opts a plugin into shared `count`/`isAvailable` results
across navigation, overview and audit consumers. Those callbacks must depend
only on the supplied immutable context. Built-ins opt in through
`defineWorkbenchModule`; extensions with omitted/false flags keep ordinary
evaluation. Caching also requires published job, properties, selected keys and
tables, so standalone mutable contexts continue to recompute.

Reuse the owning model selectors. Spectral datasets already share one model
across methods and instruments. Published bond-order sources now normalize
printed values once, with coordinate projections keyed by their own immutable
frames; incompatible source elements retain unknown distances. Population
identities remain independent of coordinates. CASSCF states/comparisons and NBO
CMO lookups reuse their published source revisions. Unpublished inputs retain
standalone mutation compatibility. The closed developer audit is constructed
when opened and still exports its complete source-scoped manifest.

## Verification and remaining migration

For scoped loading, optionally declare `dataScope({catalog, job, visibleKeys})`
returning `{keys, fields?, available}`. Declare every section used by count, availability,
rendering and module exports, including indirect shared-model dependencies.
Use catalog field/column metadata and existing owner predicates for inexpensive
availability; do not build scientific models just for navigation. A module
without this callback retains complete-data behavior. Discovery validates an
optional callback and reports incompatible definitions through the existing
interface contract.

With a catalog response, `properties.property_keys` is the complete inventory
and `properties.properties` contains loaded sections. The host waits for the
active module's requirements, and defers count/availability callbacks until those
requirements are loaded. The shared capability result can carry `pending: true`;
its deferred count is not a scientific zero. Built-in declarations reuse the
actual table-column/path predicates, including the common spectral owner for
every electronic method. Do not split spectrum engines by parser section.

The optional render callback `ensureProperties(keys)` resolves complete sections
from the current activation. Full audits and exports use it before reading
otherwise-unloaded data. Do not fill a published map in place. Replace the wrapper
and retain unchanged section references. Derived owners should key actual source
sections/tables, rather than the changing aggregate wrapper. See
`WORKBENCH_PROPERTY_VIEWS.md` for revisions, cancellation and compatibility.

When the catalog advertises `property_fields`, `fields` maps an object section
to complete direct members, for example `{new_method: ["spectra"]}`. Declare
every field consumed by the module and its shared models. The host waits for
all of them. These members live in `properties.field_scopes` as immutable
`{value}` slots; a partial object never enters `properties.properties`.
Use SDK `objectFieldView` for a declared object input or `resolvePropertyTable`
for the original complete table array. The shared table collector already
supports both complete sections and field slots. Literal field names can
contain dots. Keep declared field arrays stable to share input-view identity.
Old servers/undeclared extensions retain complete-section behavior. A complete
audit/export requests `ensureProperties`; it assembles missing members without
transferring or recalculating fields already owned by the activation.

Run `npm run test:plugin-interface`, `npm run test:instrument-models`,
`npm run test:instrument-ui` and `npm run build` from `orca_workbench/web`.
The interface suite exercises discovery, conflicts, incompatible versions,
extension navigation/rendering, shared projection invalidation, common
TDDFT/CASSCF/STEOM/CD adaptation and default non-mounting of the legacy plot.
Browser suites cover controls, selections and exported data.

Inspect CASSCF, SCF and Spectra at the same viewport with retained outputs and
check narrow-screen reflow. Existing specialized components still need gradual
composition through the primitives; the source retains legacy CSS and the
explicit electronic audit plot during that migration. This standard supersedes
older module-specific decoration, not domain behavior or prior scientific
source/identity safeguards.
