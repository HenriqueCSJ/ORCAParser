# Performance milestones

The user authorized implementation on 31 October 2026, one tested and benchmarked
milestone at a time. Each milestone gets a separate local checkpoint. Source
outputs on D: remain read only; no electronic-structure jobs are launched.

## Recovery baseline

- Branch: `performance/milestones-20261031`.
- Baseline commit: `abf570d286c57bb96159758fb441ec45dd2156ae`.
- Tag: `checkpoint/performance-before-20261031`.
- The baseline preserves the previously mixed checkout, including synchronization
  copies. Nine pre-existing extra EOF blank lines were retained deliberately.
- Existing compiled frontend backup and private benchmark records:
  `D:\Codex_Work\ORCAParser2\performance-20261031`.

## Milestone 1 — supporting result views

Status: verified; separate milestone checkpoint follows the recovery baseline.

The service records provenance using the parser warnings already collected.
The web server prepares supporting views once per published result, with one
per-job build lock and a short metadata lock for publication. Replacement of a
result invalidates its cache; an old in-flight build cannot publish after a
replacement. Snapshot projection no longer makes an indented JSON string only
to parse it again for the HTTP response. The desktop fallback also reuses the
prepared provenance string.

The web UI loads scientific properties independently of supporting information.
Supporting retries do not refetch properties. Separate cancellation and error
ownership prevent a late supporting response/error from changing another job.

Real-output HTTP request medians (seven full TestClient responses per endpoint;
OS caches uncontrolled; exports disabled):

| Case | Provenance before / after | Snapshots before / after |
| --- | --- | --- |
| TDDFT, 18 MiB | 1759.01 / 2.51 ms | 20.03 / 7.02 ms |
| CASSCF, 19 MiB | 1491.87 / 3.26 ms | 24.36 / 8.91 ms |

Each case's complete canonical parser data and the JSON payloads of provenance,
snapshots and properties matched the baseline. Seven request-time warning-tree
walks became zero. This milestone does not reduce the properties payload size.

A separate end-to-end browser scenario imposes a 1000 ms provenance response
and supplies a small synthetic scientific payload. Five independent contexts:
median click-to-visible-data 1706.95 -> 403.45 ms; maxima 1721.68 -> 479.28 ms.
This is a controlled loading test, not a claim that every scientific instrument
now opens in 403 ms. Browser rendering on large real data remains to be profiled.

Repeated fresh-instance full-parse controls (three samples per case) produced
medians of 27.86 -> 22.79 s for TDDFT and 38.12 -> 33.35 s for CASSCF. Canonical
data matched in every repetition and across versions. No parser algorithm was
changed in this milestone, so these timing differences are not claimed as a
causal parsing speedup. The new provenance preparation itself took a median
0.052 ms in both cases. No full-parse regression appeared in these controls;
OS/hardware cache and scheduling remain uncontrolled.

Verification completed:

- 42 backend/service/progress/result-view/desktop tests passed. Forced-overlap
  requests build once; replacement during preparation discards old views; view
  errors can retry; failed jobs cannot reuse a previous successful view.
- Browser loading regressions passed: scientific data does not wait for delayed
  supporting information; supporting retry does not refetch properties; stale
  successes/failures, selection, progress, timeout and reconnect remain guarded.
- Scientist workflow passed: complete/filtered exports, TDDFT state identity,
  CASSCF root/pass selection, density-source status and desktop/mobile viewport.
- TypeScript and production build passed, with the existing bundle-size warning.
- Tracked-diff whitespace check passed.

Reproduce using `tools/benchmark_workbench_details.py`,
`tools/benchmark_parser.py` and
`orca_workbench/web/tests/workbench-loading-benchmark.cjs` against both source
roots. Input lists and raw reports stay outside Git. Request medians include the
complete HTTP response through TestClient; the UI scenario uses a real headless
browser. These are software benchmarks, not scientific validation or universal
latency guarantees.

## Milestone 2 — shared lexical source index

Status: verified; separate milestone checkpoint follows milestone 1.

Plugins declare optional immutable lexical markers. The parser freezes active
plugins and builds one index per parse, reused by the CASSCF occurrence, density
stage and TDDFT cycle lookups. Marker grammars retain the owning modules' exact
case/boundary rules. Indexes never enter exported scientific context or global
state. Standalone/sliced inputs receive an isolated index or conservative
fallback; no within-file parallelism was introduced.

Literal headers share dictionary lookups; identical regex declarations share
events. Conservative ASCII case-folding acceleration retains original capture
text, with the original regex for Unicode input and unsupported pattern forms.
Queries use immutable tuples and binary search instead of repeated full scans.
The standalone index-construction median fell from 1.266 to 0.451 s on the
258,264-line TDDFT input (three samples, seven markers).

Fresh-instance full-parse medians (three samples per case; exports disabled;
OS caches and scheduling uncontrolled), compared with milestone 1:

| Case | Before / after | Reduction |
| --- | --- | --- |
| RDB TDDFT | 22.792 / 19.720 s | 13.5% |
| Neutral HHol CASSCF | 33.351 / 25.977 s | 22.1% |
| F3CNO OPT | 0.337 / 0.270 s | 19.9% |
| F3CNO frequencies | 6.117 / 5.550 s | 9.3% |
| F3CNO scan | 19.374 / 9.329 s | 51.8% |

Complete canonical data matched the prior version in every case and repetition.
The benchmark includes index construction. Reports: `parser-m2-final.json`,
`parser-m2-supplement.json`, `m2-comparison-all.json`, and index microbenchmarks
in the external performance directory.

Verification completed:

- 63 focused tests passed, including exact legacy helper equivalence, marker
  conflicts, frozen declarations, source/slice coordinates, Unicode/capture
  behavior and barrier-forced isolation between simultaneous parser instances.
- Full regression suite: 659 passed, one optional skip (1046.96 s). The suite
  includes actual-file fixtures, parser/plugin discovery, normalized histories,
  exports, field generation and Workbench service/race checks.
- Fourteen read-only D: outputs: 2354 printed-value/identity checks passed,
  including 200 matched NEVPT2 roots. Thirteen completed files parsed; one
  incomplete file was correctly rejected. Report: `m2-real-validation.json`.
- Tracked-diff whitespace check passed. Broad correctness checks ran together;
  their durations are not performance measurements. Repeated performance
  samples ran separately, before those checks.

## Milestone 3 — MO numeric rows

Status: verified; separate milestone checkpoint follows milestone 2.

Common whitespace-separated rows are fully validated before splitting. Rows
with touching values, malformed text or missing columns still use the original
positional parser and independently printed fixed-width bounds. Printed
precision and underflow checks use string partition instead of repeated regex
splitting. Overflow, finite-value checks, signed zero, source/MO/AO identity and
all diagnostics are preserved. No shared mutable parsing cache or concurrency
was introduced.

The first candidate-only timings could not establish a full-file improvement
against older measurements. Fresh controls therefore alternated checkpoint and
candidate order over three rounds, each in a new process. Five real inputs per
process, exports disabled, lightweight inclusive timers, OS caches/scheduling
uncontrolled. Complete canonical data matched in all 30 version/case samples.

| Case | Full parse before / after | MO stage before / after |
| --- | --- | --- |
| RDB TDDFT | 17.865 / 15.790 s (11.6% lower) | 6.246 / 4.161 s (33.4% lower) |
| Neutral HHol CASSCF | 25.006 / 22.666 s (9.4% lower) | 7.143 / 4.901 s (31.4% lower) |
| F3CNO OPT | 0.333 / 0.269 s | 0.020 / 0.020 s |
| F3CNO frequencies | 5.168 / 5.217 s | 0.401 / 0.299 s |
| F3CNO scan | 8.701 / 8.707 s | 0.700 / 0.723 s |

The F3CNO controls contain no MO print blocks and do not execute the changed
numeric path. Their differences illustrate variation outside that path and are
not claimed causal speedups. Frequency and scan full-parse medians are
approximately flat relative to their sample variation. Reports:
`m3-paired-*-m[23].json`, `m3-paired-comparison.json`; the
external driver alternates the existing `tools/benchmark_parser.py` against the
two source roots. Earlier candidate-only samples remain in `parser-m3.json`.

Verification completed:

- 233 focused parser, printed-wavefunction source, analytical field and field-API
  tests passed, including three actual parser-to-field tests for ordinary/D/E
  notation and negative orbital phase. A truncated initial test fixture was
  correctly rejected; the fixture now includes a printed section terminator.
- 3039 seeded malformed/numeric/missing/fixed-width rows matched checkpoint
  values, printed precision and diagnostics exactly against the actual checkout.
- The 135 MB unrestricted AsC output also retained identical complete canonical
  data. Both 1943-by-1943 spin matrices remain complete with zero missing
  coefficients (7,550,498 values), including the previously problematic touching
  fixed-width cells. One verification run per version took 138.756 / 113.375 s;
  these are individual samples, not repeated benchmark medians. Reports:
  `m3-asc-before.json`, `m3-asc-after.json`, `m3-asc-comparison.json`.
- The benchmark report now projects the parser's existing MO status, shapes,
  missing counts and precision without traversing or transferring its matrices.
- Whitespace check passed. The broad 659-pass/one-skip suite belongs to milestone
  2; milestone 3 reran the 233 relevant tests and complete real-data comparisons.

## Milestone 4A — shared Workbench snapshot models

Status: verified; a separate 4A checkpoint follows milestone 3. Scoped transport
remains milestone 4B.

Real CASSCF, TDDFT and frequency payloads were captured once from fresh M3
parses, with complete canonical data matching the accepted parser controls.
The browser harness reuses those private fixtures; it never reparses files.
Baseline profiles showed repeated navigation/model work and construction of
the closed developer audit. A profile run is separate from timing controls.

The host explicitly publishes immutable response/job/selection/table/frame
snapshots. A common weak-reference selector service shares pure synchronous
models. Capabilities are evaluated once for each complete published context;
legacy/dynamic extensions keep ordinary evaluation unless they explicitly opt
in. Mutable standalone inputs recompute, failed builds retry, and no cache
metadata enters scientific data or exports.

Bond-order normalization is shared before projecting a selected coordinate
frame. Distances share source/element identity and are deduplicated across
definitions within a frame; unknown associations stay null. Population sources
remain coordinate independent. CASSCF states/comparisons, NBO CMO lookups,
transition-orbital models, table extraction and geometry frames reuse the
corresponding published revisions. The existing shared spectral cache remains
authoritative. The developer audit is deferred until opened and builds its
common evidence corpus once.

Before/after comparisons matched all 27 complete model outputs (nine projections
per real fixture): source/coordinate bond models, population schemes, CASSCF
states and exports, CMO lookup, module capabilities, audit manifest excluding
generation time, and the shared spectral datasets. Eight new contract tests
cover reuse, every dependency key, A/B/A, mutable callers, coordinate changes,
error retry and legacy plugin opt-in. Broader CommonJS checks exposed imports
after cache initialization; the imports were moved before initializers before
acceptance.

The new plain CJS real-payload browser harness records source-derived ready
DOM, long tasks, CDP metrics, complete response byte sizes and optional CPU
profiles. Three fresh contexts per case are used for timing controls, with
profiles disabled. Vite development code and locally fulfilled real API bodies
exclude parser, server encoding, compression and network latency. Source/data
fixtures and reports remain outside Git. These controls do not establish
scientific plot approval or universal loading latency.

Final browser medians (milliseconds, three contexts per case):

| Case | Load Overview before / after | Return to Overview before / after |
| --- | --- | --- |
| CASSCF | 727.2 / 523.0 | 170.0 / 60.3 |
| TDDFT | 938.6 / 622.5 | 217.1 / 65.1 |
| Frequencies | 641.8 / 490.7 | 177.9 / 60.5 (from Spectra) |

Initial Overview was 23.5–33.7% faster; return medians were 64.5–70.0% lower
(including the frequency return from Vibrations, 184.7 / 58.6 ms). Median
return-phase long-task time fell to zero. CASSCF instrument opening improved
692.6 / 422.6 ms. TDDFT/frequency Spectra opening improved modestly; Vibrations
opening was essentially unchanged (234.2 / 233.6 ms). Complete response byte
counts stayed equal, so these gains do not claim transport-size reduction.
Reports: `m4a-ui-before-final.json`, `m4a-ui-after-final.json`,
`m4a-ui-comparison.json`. Earlier failed/preliminary harness runs are excluded.

Final checks: 23 model suites, 17 instrument UI suites and the production build
passed, including eight new ownership/reuse contracts, deferred audit export
and reopen, job-selection/cancellation/retry races, complete scientific exports
and desktop/mobile workflows. All 27 model outputs matched after final fixes.
The existing production bundle-size warning remains for milestone 8. The old
8788 backend retained its jobs; its page/assets were checked against the new
frontend build, without restarting or claiming adoption of backend changes.

## Milestone 4B1 — versioned property transport

Status: verified server substep; checkpoint
`checkpoint/performance-m4b1-20261031`. The frontend adoption is 4B2 and remains
required. No navigation/loading improvement is claimed for this substep alone.

`property_views.py` owns a generic catalog, complete section projection and
table-page transport. The legacy full projection was moved without changing
its function body (AST comparison against M4A passed), and remains importable
through the original server helper. Default full requests do not build indexes.
Unknown plugin sections follow the same generic path; no scientific quantities
or method-specific spectrum engines are introduced.

Each job publication increments a revision and invalidates its index. One
per-job build lock deduplicates preparation outside the short metadata lock.
Result identity and revision are rechecked before publication, including the
same object being republished. The catalog job/summary anchor belongs to that
same result. Scope/table requests require a revision; stale reads return 409,
known stale requests avoid index work, and failures remain retryable. A result
replaced during a build cannot supply newer data to an older scoped request.

Catalog descriptors preserve complete-traversal table IDs, JSON/JavaScript key
order, all columns, mixed-array source row positions and dotted plugin keys.
Pages contain original complete records; scopes contain complete sections.
Human title formatting remains with the existing client owner. The protocol
and compatibility/ownership contract are in `WORKBENCH_PROPERTY_VIEWS.md`.

Real replay uses the three existing verified M3 canonical/response fixtures;
no ORCA output is reparsed. An initial cross-language comparison exposed that
canonical comparison JSON sorts object keys. The replay now first verifies
value equality, then restores original captured response member order. This
is important for future cache rehydration, too. The initial unordered preflight
is excluded from accepted correctness/timing evidence.

Accepted seven-request warm medians and actual response bytes:

| Case | Full bytes / catalog bytes | Full / catalog median | Requested section median | 200-row page median |
| --- | --- | --- | --- | --- |
| TDDFT | 8,472,893 / 54,711 | 87.28 / 7.34 ms | 32.69 ms (tddft) | 9.10 ms |
| CASSCF | 4,656,283 / 25,551 | 70.94 / 7.04 ms | 70.36 ms (casscf) | 6.78 ms |
| Frequencies | 3,546,768 / 90,845 | 33.11 / 3.81 ms | 3.74 ms (vibrations) | 4.08 ms |

Catalogs are 97.44–99.45% smaller than complete responses. First catalog
responses, including the one-time scan, took 123.73 / 23.95 / 30.64 ms in one
sample per respective case; the first TDDFT catalog was slower than its full
response. Large complete CASSCF sections remain costly. Section timings are
not complete instrument timings, and no browser, network, compression, source
parsing or exports are included. Endpoint order is rotated; no heavy tests ran
during accepted measurements. Raw reports: `m4b1-before-final.json`,
`m4b1-after-final.json`; final table projections/comparison and
`m4b1-verification.json` remain external.

Mixed endpoint runs showed variation in the unmodified full response. Separate
full-only controls used two fresh processes per version, seven requests each,
in candidate/checkpoint then checkpoint/candidate order. Process median ranges:
TDDFT before 75.12–76.97 / after 73.44–73.90 ms; CASSCF before 56.82–59.56 /
after 53.14–70.01 ms; frequencies before 32.61–44.39 / after 37.02–40.23 ms.
These controls establish no consistent full-path improvement or regression;
do not interpret one mixed-run difference as a causal change. Reports:
`m4b1-full-{before,after}-{a,b}.json`. Full response byte sizes are identical
between checkpoint and candidate.

Verification: 154 targeted backend/service/progress/desktop/field API tests
passed, including new precision, hidden/unknown parameter, revision, concurrent
deduplication, replacement, same-object republication and error-retry cases.
The actual shared browser collector matched every ID/path/column/value and
source row position in all 380 complete datasets (25,337 records): TDDFT
115/14,548, CASSCF 58/5,290, frequencies 207/5,499. All visible sections
reconstruct the complete original response. No frontend source/build changes
were required for this server step. The old 8788 runtime/jobs remain intact;
new protocol behavior was verified in fresh test apps, not deployed there.

Next: 4B2 must consume the catalog, declare plugin data requirements with a
complete-data fallback for legacy extensions, preserve stable section/table
references, guard job/revision/activation races, and load complete data before
exports/audits. Re-run real-payload browser controls before claiming a user-
visible loading gain. Parsing still has one file worker; isolated parallel
files remain milestone 6.

## Milestone 4B2 — catalog-first scientific views

Status: verified client substep, checkpoint
`checkpoint/performance-m4b2-20261031`. Generic table paging remains 4B3; the
overall performance goal remains active.
The documentation review checkpoint
`checkpoint/performance-m4b2-reviewed-20261031` also records the subsequently
confirmed CASSCF spectrum-discovery gap below; its software is unchanged.

The client negotiates the catalog on the existing properties URL and retains
complete-response compatibility with older backends. `PropertySession` owns one
job activation/revision, shares overlapping pending sections, replaces property
maps atomically and retains unchanged source references. Job/revision/retry
generations hide old data immediately; aborted/late responses cannot publish
into a new activation. There is no unbounded cross-job browser cache.

Built-ins declare dependencies through optional plugin `dataScope` callbacks;
undeclared legacy extensions retain complete-data behavior. Declarations use
the actual shared column/path predicates. Overview and the inspector's section
list use inventory metadata. Scientific callbacks defer until required sections
are loaded. Complete JSON/CSV exports ensure selected data and recheck both
activation and selection ownership before success or error publication. Full
developer audits load the complete inventory. Supporting endpoints optionally
check the same revision before/after preparation, retaining legacy shapes.

Catalog table IDs and materialized references survive scope order/filtering.
Bond/population/transition/spectral caches key their actual relevant sources,
preserving reuse after unrelated section arrivals. The common spectral engine
continues to own all spectral methods. Initial Spectra requests no longer load
NBO solely for the closed legacy audit; opening that audit ensures NBO once.
Local density/surface files remain independent of calculation-detail loading;
pending density views receive no partial scientific context.

The new browser scenarios found a real revision-refresh race: the old navigation
fallback moved the user to Overview while a catalog refreshed. It now waits for
the selected analysis's dependencies before deciding availability. A final
adversarial export test also reproduced stale errors changing the message after
selection changed; the error path now uses the same ownership check as success.
Both fixes have passing regressions. Reopening audits reuses loaded sections.

Verification: 156 targeted backend tests; 24 model suites (seven new scoped
ownership/reuse contracts); all 18 UI suites in the broad run, followed by the
expanded 17-case scoped suite after the final export-error guard; TypeScript and
production build. Real-data checks matched all 27 complete M4A model projections,
all 78 built-in declared-dependency count/availability cases and nine scoped
bond/population/spectral outputs. The shared builders also leave all three
complete input property trees unchanged. Existing CASSCF/CMO/root/spin/atom/unit,
complete export, mobile and standalone workflows remain covered. These are
software checks, not scientific artifact approval.

Accepted quiet controls: `m4b2-ui-before-quiet.json` and
`m4b2-ui-after-quiet.json`, three fresh Edge contexts per case; all 18 trials
passed with zero page/console/request/protocol errors. The M4A control checkout's
frontend is identical to 4B1's frontend. Responses are pre-stringified real
fixture data; catalog/keys/revisions and actual UTF-8 body bytes are checked,
rather than returning full results regardless of query. Earlier `*-final.json`
controls predate the NBO dependency correction and are excluded from accepted
measurements. Worker smoke measurements remain preliminary only. Earlier
verified-window controls preceded the final export-error guard and showed CASSCF approximately
flat; the final quiet window above remains authoritative. A subsequent before-
checkpoint run overlapped archive/HTTP preparation and is excluded.

| Case | Overview before / after | First analysis before / after | Median sum of timed Overview + first analysis |
| --- | --- | --- | --- |
| CASSCF | 390.4 / 293.7 ms | 407.5 / 613.0 ms | 812.3 / 920.2 ms (13.3% higher) |
| TDDFT | 642.5 / 295.2 ms | 327.6 / 498.8 ms | 955.3 / 794.0 ms (16.9% lower) |
| Frequencies | 496.5 / 305.2 ms | 254.9 / 284.0 ms | 753.8 / 599.9 ms (20.4% lower) |

Overview is 24.8–54.1% faster in these frontend controls, with 97.4–99.5% less
initial property-response data. The first analysis activation defers transfer and
adaptation and is slower; this is not a universal navigation speedup. CASSCF's
two-phase median is 13.3% higher in this final window: a remaining first-
activation regression, not a completed speed improvement for that workflow.
The sums are timed work in two separate phases, not continuous user wall time. They do not include source parsing, real network/compression, backend JSON
encoding or the cold server catalog scan measured separately in 4B1.

Total scenario body bytes: CASSCF 4,865,725 -> 4,082,580; TDDFT 8,602,591 ->
3,824,641; frequencies 3,574,460 -> 184,929 (including its Vibrations visit).
Actual first scientific scopes were casscf, tddft, and vibrations, respectively;
frequency mode inspection fetched only its remaining geometry/setup sections.
Every return to Overview used zero requests/bytes. Return medians nevertheless
increased from 57–73 ms to 77–86 ms, with median long-task time still zero;
retain this limitation for later rendering/retention work. First Vibrations
activation was 230.0 / 288.4 ms. Do not add reductions across different baseline
windows or claim every operation improved.

Raw reports/comparison/verification and private protocol fixtures remain under
the external performance directory. The existing large production bundle warning
remains for milestone 8. Compiled frontend backups are external. The old 8788
backend/jobs were preserved, with health/page/current assets checked; it uses the
full-response compatibility path until a later controlled backend upgrade.

Next: 4B3 must consume paged table transport in the general explorer while
preserving global search/sort and complete exports. Large first-activation
payloads, especially CASSCF, still need measured reduction without silently
dropping scientific detail. Then continue canonical caching/ownership, isolated
file workers, browser workers/rendering and lazy code.

Post-checkpoint payload inspection found an important pre-existing coverage gap:
the real CASSCF fixture contains six `casscf.spectra` block objects, each with
nested absorption/CD rows. The generic collector stops at arrays and describes
the block list rather than discovering its nested transition tables; the shared
spectral adapter consequently emits zero datasets for this fixture. Equality
with old model outputs did not prove coverage of all parsed science. The next
step must fix generic nested-block discovery/adaptation through the existing
shared spectral engine, with source/root/spin/SOC identity and complete rows.
Do not add a separate CASSCF spectrum renderer.

The same inspection measured 3,843,099 bytes in the CASSCF section: spectra
1,521,640; NEVPT2 1,044,649; Loewdin orbital compositions 372,611; relativistic
data 316,289. These are JSON size profiles of saved data, not new parsing or
calculations. Reports `m4b2-casscf-payload-profile.json` and
`m4b2-casscf-adapter-gap.json` retain the bounded evidence externally. Address
this missing adapter and unnecessary first-view transfer before treating the
CASSCF workflow as improved.

## Milestone 4B3A — generic named spectral blocks

Status: verified coverage/correctness substep, checkpoint
`checkpoint/performance-m4b3a-20261031`. This does not complete 4B3 or the
performance goal.

Generic named `{key, title, ...tables}` array records now expose nested tables
through the existing common collector, catalog and electronic spectral adapter.
No CASSCF-specific spectral renderer or second numerical engine was added.
Candidate block locations are collected during the existing table scan; an
initial implementation's second complete tree walk was removed before the
accepted controls. Ordinary per-atom orbital rows are not expanded. Every old
table ID/column/record/source position remains unchanged; new tables append
after them. Catalog pages also resolve array indices in native paths.

The adapter separates mixed source kind/gauge/SOC groups, preserves native
transition labels (including root zero and fractional printed SOC labels), and
retains complete original records and printed wavelengths/wavenumbers. The
explicit `rotatory_strength_1e40_cgs` field is labeled `10^-40 cgs`, with no
numerical rescaling. Ambiguous legacy `rotatory_strength_cgs` contracts remain
unchanged and need an explicit unit declaration before cross-source quantitative
comparison. New-block CSV includes block/kind/SOC and full source record JSON;
old flat CSV column layouts remain unchanged. TDDFT's 400 existing sticks now
use their native transition labels; every other existing spectral field matches
the prior checkpoint, and the frequency dataset is unchanged.

The retained neutral HHol CASSCF output independently supplies six named blocks,
12 absorption/CD tables and 2,874 transitions (1,437 per channel). A separate
printed-row scanner, without invoking the production parser, matched every
retained numerical field and native label/root/multiplicity/irrep/SOC/source
header. The historical browser JSON captures had already normalized 225 signed
zero fields through `JSON.stringify`; comparison accounts for that boundary.
Synthetic actual `-0` inputs still retain their sign in the shared model.
The actual browser collector/catalog/adapter/export models agree on all 392
tables and 28,211 records across CASSCF, TDDFT and frequencies. Raw input trees
remain unchanged; all 78 scoped dependency counts/availability and nine scoped
owner-model comparisons pass. Six other owner fingerprints per fixture remain
unchanged; intentional navigation/audit/spectral coverage changes are recorded.

Accepted quiet catalog-construction controls alternate before/after order over
nine fresh indexes per fixture, using already captured payloads. Medians:
CASSCF 19.03 -> 47.87 ms for 58 -> 70 tables; TDDFT 64.12 -> 62.48 ms for 115;
frequencies 25.58 -> 25.34 ms for 207. The extra CASSCF work indexes newly
exposed records once per result. It is not a speedup. Complete HTTP replay
reconstructs every section and table exactly. CASSCF catalog JSON grows from
25,551 to 33,215 bytes; full/section bodies and all original pages are unchanged.
Warm catalog medians are 4.15–4.80 ms in the final control. Full response and
section timing varies; no causal HTTP speed gain is claimed.

Fresh Edge contexts, three trials per fixture, before/after historical scenarios:
CASSCF Overview 263.8 -> 282.8 ms, first multireference 555.3 -> 607.4 ms;
TDDFT Overview 268.6 -> 278.5 ms, first Spectra 483.5 -> 476.4 ms; frequency
Overview 255.6 -> 276.7 ms, Spectra 261.6 -> 271.3 ms, Vibrations 260.0 ->
267.3 ms. All nine before and twelve after contexts pass without page, console,
protocol or failed-request errors. The extra three after contexts explicitly
open CASSCF Spectra after multireference: median 184.1 ms (178.3–196.1), zero
additional requests/bytes in all three; Overview return median 64.8 ms. There
was no old CASSCF spectral view to compare. Historical-scenario first CASSCF
analysis is 52.1 ms slower here; first-view transfer and main-thread work remain
required improvements. Local route fulfillment excludes parser, server cold
construction/encoding, network and compression; Vite transforms, scheduling and
all samples are retained. These are measured controls, not universal latencies.

Verification: 75 targeted backend/service/progress/desktop tests; 25 model and
18 browser instrument suites (including 18 scoped ownership/race/export cases);
four named-block model checks; TypeScript and final production build pass.
The existing bundle-size warning remains. D: outputs were read only, no ORCA
calculation or parser replay was needed. The old 8788 backend/jobs are intact;
health/page/new compiled assets return 200. New Python behavior is verified in
fresh test apps rather than deployed into that retained process.

Reproduction: `tools/validate_workbench_named_spectra.py`,
`web/tests/workbench-named-spectra-fixtures.cjs`,
`tools/benchmark_workbench_property_index.py`, the existing HTTP benchmark and
`web/tests/workbench-real-loading-benchmark.cjs --casscf-spectra true`.
Private fixtures, source paths, raw reports and build backups remain under the
existing external performance directory. Accepted reports are
`m4b3a-index-quiet.json`, `m4b3a-http-before.json`,
`m4b3a-http-after-final.json`, `m4b3a-ui-before-quiet.json` and
`m4b3a-ui-after-quiet.json`; the earlier pre-fusion HTTP candidate is superseded.

Parallelization status at this checkpoint: independent HTTP requests and bounded
native density batches already overlap; file parsing still has one worker,
parser plugins remain sequential, and costly browser analysis still runs on the
main thread. Isolated independent-file workers remain milestone 6, browser
workers milestone 7. One browser execution worker assisted this iteration;
accepted benchmarks ran without other root/worker tests or builds alongside.

## Milestone 4B3B — versioned table pages and global operations

Status: verified, checkpoint `checkpoint/performance-m4b3b-20261031`.
The general table explorer now consumes pages; large first-activation scientific
sections and the remaining performance milestones are still required.

An optional catalog capability enables `view=table-query`. Filtering/sorting
operate on every original record before paging, with complete columns, native
source positions and a revision anchor. Old full/scope/table response shapes
remain intact. The portable local/server ordering contract is documented in
`WORKBENCH_PROPERTY_VIEWS.md`: numeric values sort numerically, labels use stable
case-insensitive natural ordering rather than host-locale collation, and missing
values stay last. Structured fields named `toString` remain data. No scientific
values or parser algorithms were changed.

The existing shared grid supplies search, sort, columns, page/All controls and
full/filtered CSV. Tables counts/library use metadata and entry requests no
complete sections. Source profiles/protocol are mounted only after their details
panel opens, and then load only the selected complete table. If another view
already owns a complete section, the provider reuses its exact records without
table requests or a second scientific adaptation. No partial page is published
as a scientific property section. Old catalogs lacking the capability use
complete sections; older full-response backends remain supported.

Per-result server caches retain at most eight queries/250,000 source positions,
with no copied records. Separate build/cache locks deduplicate cold builds while
letting prepared pages and job progress remain available. Publication changes
invalidate the catalog/index and a post-query revision check rejects replacement.
The client shares pending reads, retains at most four small pages/2000 records,
and clears caches on activation cancellation. Local canonical query views are
also bounded. Full reads stop requesting more pages when their observer closes;
table/query/column/job changes suppress old export success/error. One automatic
409 refresh remains bounded, and explicit retry after further replacements
reloads the catalog (tested revisions 1 -> 2 -> 3).

Root verification: 90 backend/service/progress/desktop tests; 26 model and 19
browser instrument suites; final eight query-owner models and 20 paged browser
checks. Tests cover hidden/nested off-page search, stable global sorting, complete
5005-record page assembly, byte-exact full/filtered 2125/1063-record CSV, both
fallbacks, canonical zero-refetch reuse, cache limits/deduplication, prepared-page
availability during a blocked cold query, cancellation, replacement, retries and
stale success/error. All 392 table views/28,211 records reconstruct unchanged.
The actual JS/Python owners agree on 2352 complete global queries and 19,998
numeric/nested-JSON text controls. All 27 shared scientific/navigation/audit model
fingerprints match 4B3A; 78 scoped dependency and nine owner-model comparisons
pass. TypeScript, production build and whitespace checks pass; the existing
large-bundle warning remains. No source output, ORCA calculation or fresh parse
was required for these retained-data controls.

Quiet Edge/Vite comparisons use three isolated contexts per real fixture and
pre-stringified, complete captured responses. Before is 4B3A (`ada3b2f`); both
roots receive the same catalog metadata, with the older client ignoring the new
capability. Rows/cells/source positions are checked after each measured phase.
No other root/worker tests, builds or archiving ran alongside accepted timings.

First Tables medians, before -> final after:

- CASSCF 415.7 -> 138.3 ms; response body 4,652,262 -> 3923 bytes.
- TDDFT 614.4 -> 154.7 ms; response body 8,444,845 -> 3609 bytes.
- Frequencies 381.8 -> 172.4 ms; response body 3,543,486 -> 938 bytes.

These final controls reduce first-table time by 55–75%, with over 99.9% fewer
body bytes. The earlier quiet after control gave 172.5/191.2/206.0 ms (46–69%
lower); it remains recorded rather than excluded. A cold, second/largest table
now needs one small request (4283/5028/8585 bytes); previously every table had
already been downloaded. Its first after control was 18–33 ms slower than the
resident baseline; final medians 106.2/133.1/157.6 ms were near or below baseline
115.3/135.7/166.6 ms. Do not claim universal faster navigation to a resident
table. Final per-trial combined first+largest medians are 534.2 -> 244.5 ms,
745.3 -> 287.8 ms and 547.3 -> 334.8 ms (39–61% lower); earlier control gains
were 27–54%. Cached/canonical reopening and complete exports remain functional.

All nine before and nine final after contexts pass without page, console,
protocol or failed-request errors. All samples are retained, including the
final TDDFT Overview first-trial 1930.5 ms outlier. Overview payloads are identical;
no causal Overview improvement is claimed. Vite transforms, host scheduling and
background load remain uncontrolled; local routes exclude parser, server cold
indexing/encoding, compression and network delay. This is not a universal latency
promise or a parsing speedup.

Actual FastAPI replay separately reconstructs full sections and every original
table. Legacy full/section/200-row page sizes are unchanged; catalog grows only
81 bytes for capability metadata. New largest-table 50-row bodies are
5028/4383/8603 bytes for TDDFT/CASSCF/frequencies. Warm query medians span
3.88–12.99 ms. Cold page/sort/negative global-search controls span 4.61–27.36 ms.
Frequency HTTP full/unchanged endpoint times vary substantially, so no causal
gain/regression is attributed to those paths from this timing set.

Accepted raw reports: `m4b3b-tables-before-quiet.json`,
`m4b3b-tables-after-final-quiet.json`, `m4b3b-http-before-quiet.json` and
`m4b3b-http-after-quiet.json`. The earlier after browser control is retained as
`m4b3b-tables-after-quiet.json`. Reproduce with the new
`web/tests/workbench-tables-benchmark.cjs`, extended HTTP benchmark,
`tools/validate_workbench_table_queries.py` and
`web/tests/workbench-table-query-fixtures.cjs`. Private fixtures/reports/build
backups stay in the existing external performance directory. Root independently
reviewed and reran the browser worker's bounded tests and timing harness.
The last full UI recheck passed all 20 checks after a cold development-server
navigation timeout was separated from unchanged 15-second interaction limits;
failed setup now closes its context. The failed bootstrap receipt is retained.
Final complete-read result typing was clarified and tested separately; it does
not change the measured default page-loading path.

The old 8788 backend/jobs remain intact; the new Python query backend was tested
in fresh apps, not loaded into that retained process. Health/page/final compiled
assets return 200; older-server fallback stays usable there. Paging activates on
a fresh backend launch. Final compiled build backup is
`m4b3b-frontend-dist-verified.zip`; the earlier archive is retained.

Limits/next: a record can contain large nested arrays despite a row-count cap.
Explicit All/details/exports still materialize the selected complete table.
Oversized query indexes are not retained; cold builds serialize per result.
General exploration no longer requires complete sections, but first CASSCF
scientific analyses still transfer about 3.84 MB. Reduce those transfers with
explicit completeness/ownership before progressing to canonical caching,
isolated files, browser workers/rendering and lazy code. File parsing still has
one worker; no unsafe parallel plugin execution was introduced.

## Milestone 4B3C — complete object fields

Generic field projection now lets a scientific view request complete direct
members of a parser-owned object. The optional catalog capability enables a
versioned POST request; source values are referenced without parsing, numerical
derivation, rescaling or record truncation. The original full/section/table
responses retain their shapes. Plugins can declare `dataScope.fields` alongside
complete section keys; legacy modules/servers retain full-section behavior.

The activation keeps complete fields in separate immutable slots. A partial
object never enters the complete-properties map. Overlapping requests share
pending fields, a pending complete section takes precedence, and complete
audits/exports fetch only missing fields before assembling native member order.
Unchanged arrays/boxes retain their identity. General table pages use those
canonical arrays without refetch; CASSCF state and shared spectral model
identities survive unrelated member publication. Cancellation, revision
validation, bounded automatic refresh and explicit retries retain their existing
owners. Literal dotted/prototype field names, nulls and native row gaps stay data.

CASSCF analysis declares all reported members except the independent `spectra`
bundle. Spectra selects complete first-member contributors through the same
electronic-table predicates for every method. Vibrations retains its complete
section for mode diagnostics. Opening the explicit legacy electronic audit first
loads complete producer sections plus NBO when present. No method-specific
spectrum engine was added. Built-in metadata scopes now reuse immutable
catalog/job/selection inputs; mutable standalone callers recompute. The
electronic contributor predicate runs once per scope build.

Exact first-instrument JSON bodies in saved-data browser replays:
CASSCF analysis 3,843,507 -> 2,321,950 bytes (39.6% lower); TDDFT Spectra
3,612,127 -> 665,359 (81.6% lower). Frequencies retains its 29,024-byte
complete vibration response. CASSCF Spectra after analysis needs a deferred
1,521,771-byte response, versus zero after the old eager complete section;
opening both transfers 214 more bytes of response wrappers. This explicitly
trades later fetch latency for reduced state-only loading.

Seven-response TestClient medians include backend encoding: the former complete
CASSCF section 45.12 ms / 3,846,267 bytes versus analysis members
32.52 ms / 2,318,983 bytes; TDDFT complete section 32.04 ms / 3,613,831 bytes
versus spectral member 9.24 ms / 665,439 bytes. Complete fields reconstruct
every visible object; complete sections and all 392 table views / 28,211 records
retain the previous data. Full/section/page/query bodies are unchanged; catalog
capability metadata adds 65 bytes. These HTTP timings exclude browser, network
and parsing; unchanged-path timing variation is not an attributed speedup.

The first browser control and reversed-order repeat preceded the final metadata
scope optimization. TDDFT opening medians improved 591.1 -> 495.1 ms and
529.1 -> 505.2 ms. CASSCF state-only medians varied in opposite directions
(647.3 -> 724.5 ms; 734.5 -> 577.5 ms). Opening CASSCF Spectra after states
was 53–59% slower; combined instrument-opening medians increased
872.8 -> 1004.4 ms and 899.5 -> 1034.5 ms. Frequency instrument paths also
varied despite identical response bytes. All 48 contexts passed; every sample,
including slower results, is retained. Separate profiles are diagnostic, not
latency controls: React development rendering is substantial and field-loading
helpers were not principal self-time entries. No universal CASSCF/browser
speedup is claimed from these measurements.

After the final metadata-scope optimization, a separate quiet three-trial
control passed all 12 contexts. First CASSCF analysis median was 696.4 ms;
TDDFT Spectra 510.6 ms; frequency Spectra/Vibrations 344.5/332.3 ms. In the
CASSCF state-to-Spectra scenario, instrument medians were 649.6/355.0 ms,
with a 1004.6 ms median per-trial sum. Thus TDDFT is 3.5–13.6% lower than
the two baseline medians, while CASSCF state-only remains mixed and the
combined CASSCF sequence is still 11.7–15.1% slower. Frequency controls do
not establish a gain. The smaller payloads and faster backend encoding are
verified; CASSCF browser speed is unresolved. Do not select only the favorable
timing set. The metadata change removes a repeated predicate pass and shares
declarations, but these controls do not establish its isolated latency effect.

Final verification: 97 backend checks; 27 model suites including eight field
contracts; 20 browser suites including seven field scenarios and 20 paged-table
checks; TypeScript/production build; 27 unchanged real-data model fingerprints;
78 scoped module count/availability comparisons; all 392 full-versus-field
table owners / 28,211 record references unchanged. A new mutable-metadata test
first exposed an overbroad cache and passed after caching was restricted to
published inputs. The repository whitespace check passes.

Private evidence is in the existing external performance directory:
`m4b3c-browser-{before,after}-quiet.json`,
`m4b3c-browser-{before,after}-reversed-quiet.json`,
`m4b3c-browser-after-final-quiet.json`, `m4b3c-http-{before,after}-quiet.json`,
`m4b3c-profile-{before,after}.json` plus their separate profiles,
`m4b3c-shared-scoped-final.json`, final model/UI logs and the field-UI receipt.
Run the field-fixture utility with `--validate-only true` to check all original
table references without rewriting private fixtures. All source captures and
earlier slower controls remain intact. No parser run or ORCA calculation was
needed. Local checkpoint: `checkpoint/performance-m4b3c-20261031`.

The production build retains the existing large-chunk warning. The compiled
HTML/main/CSS/volume chunk match the bytes served by the preserved 8788 process
(all 200); the verified archive is `m4b3c-frontend-dist-verified.zip`. That Python
process still exposes only the legacy `job_id` property parameter and no field
route. New backend behavior was verified in fresh apps and takes effect on a
fresh backend launch; its existing jobs were not restarted or erased. No push.

Current execution model, checked in source for the user's parallelization
question: both web and desktop parsing use a background executor with
`max_workers=1`, and their batch loops process files sequentially. The core
parser invokes plugins sequentially against their shared context/index. Some
independent browser HTTP reads overlap; these are concurrent loading, not
multicore file parsing. There are no browser compute workers yet. Internal
field generation has its own separately bounded single-worker queue. Independent
file processes belong to milestone 6 and require memory limits, deterministic
output reservations, failure/cancellation handling and result-equality/race
benchmarks before enabling them. Development used one bounded browser-test
helper; accepted timing runs were sequential without competing project checks.

## Milestone 5A — one live calculation owner

The web and Tk stores now supply one result owner to the parsing service.
Eligible repeated opens share the complete scientific data, warning scan,
summary preparation, provenance, table layout/query cache and supporting
snapshots. Job IDs/revisions, progress, mutable summaries, configuration facades,
export reservations and export warnings remain independent. No new numerical
or spectral engine was added. Temporary parser/source buffers are released;
intentional source fragments inside reported data remain intact.

Reuse is explicitly versioned for parser sections and calculation families.
Undeclared extensions and unsupported/cyclic option values keep ordinary parsing
with reuse disabled. The key includes typed options, paths/working directory,
the resolved primary target, ordered runtime plugin/family identities/versions
and registry revisions. Registry A/B/A changes cannot silently validate an old
in-flight configuration. Scientific interpretation still belongs to the plugins.

The primary bytes and recorded companion contents are checked with full hashes,
including same-size edits with restored timestamps. Missing files, metadata and
glob inventories are dependencies too. Cube inventories use existence/type/size,
without reading giant cube contents. Scan counts and structures share a frozen
sidecar read. Relative reads are pinned to the opening folder. Observed changes
while reading/building/waiting reject publication and permit retry; a changed
working folder cannot redirect exports. This is validation of observed inputs,
not a filesystem transaction or a lock against later external writes.

In-flight requests deduplicate outside the short metadata lock. Shared build or
view failures can be retried. Completed entries are weak, retaining no extra
scientific payload after all owners release it. Multiple still-owned companion
versions support A/B/A reopening; identical late publication keeps one owner.
Existing partial-result reporting survives module exceptions, but those results
are not retained for reuse, allowing a later open to retry a temporary failure.
This does not yet bound the store's retained job history or recover sessions
after restart. Those remain 5B/5C. The cache/input/plugin contract is documented
in [WORKBENCH_RESULT_CACHE.md](WORKBENCH_RESULT_CACHE.md).

Quiet controls compare 4B3C (`762c400`) without reuse to the new owner. Each has
three trials per real TDDFT, CASSCF and frequency output, round-robin, retaining
the first result during reopens. Before has one reopen per trial (18 opens);
the first after control has three (36 opens). Complete data digests match, and
all 27 after reopens perform zero parser, warning, summary, provenance, table
tree or snapshot walks. Actual scientific data/table/query owners are identical.
The complete raw samples remain in the external performance directory.

Initial repeated-service medians, before -> after:

- TDDFT: 8.277 s -> 35.47 ms.
- CASSCF: 12.661 s -> 37.48 ms.
- Frequencies: 2.757 s -> 8.37 ms.

Repeated supporting/catalog medians separately fall from 40.96/33.87/15.86 ms
to 0.187/0.161/0.189 ms. First-open medians were 8.564/12.974/2.807 s before
and 8.093/12.203/2.819 s after. These controls do not establish a fresh-parser
speedup; frequency first-open is slightly slower and host/OS caches are
uncontrolled. The service timing includes complete source/dependency freshness
reads, but excludes exports, HTTP encoding, network and browser rendering.

A separate 135,428,645-byte real Native-MO output took 82.102 s first and
240.58/247.72 ms on two reopens. Its complete digest matches the retained M3
result with both 1943x1943 coefficient blocks (7,550,498 coefficients). This is
a one-trial large-file check, not a three-trial comparative first-parse claim.
Raw output lines retained by the new parser facades are zero, versus about
5.7–33.0 MB logical raw-line objects on these three older facades. This is an
object-retention diagnostic, not measured process RSS or a claim that reported
source fragments have been removed. No raw source or ORCA calculation changed.

After the companion-version and family-contract corrections, a final quiet
three-trial control passed all 36 opens and 27 zero-extraction reopens, with
complete data digests again equal to before. Reopen medians were
49.25/47.90/13.86 ms; supporting/catalog medians 0.341/0.365/0.444 ms.
First-open medians were 13.872/18.876/4.186 s, slower than both earlier sets.
These worse samples are retained. No other project tests/builds ran alongside
accepted timing sets, but external host load/OS state remain uncontrolled; these
controls establish live reuse, not a first-parse improvement or the isolated
cost of the final guards. First-time parsing remains part of the active goal.
The large-MO control predates these final identity/publication guards and is
retained as a diagnostic, not a final-version comparative timing claim.

Reports/harness: `m5a-before-quiet.json`, `m5a-after-quiet.json`,
`m5a-after-final-quiet.json`, `m5a-large-mo-quiet.json`, private manifests and
`tools/benchmark_workbench_result_cache.py`.

First complete backend run passed 744 checks/one skip before later hardening.
A later run had 757 passes/two skips and one new test failure: a prior integration
test deliberately installed an unversioned drop-in extension, so selecting all
sections correctly bypassed reuse. The shared-failure test now explicitly selects
the cacheable SCF plan; it also passes after that drop-in integration test.
Final focused checks, including the subsequent partial-module retry guard:
148 passed/one skip. The preceding family-contract run had 147 passes/one skip.
Native Windows link creation is unavailable; the separate resolved-target
identity test passes. Failed/earlier receipts are preserved.

After the user resumed work, the final-code complete backend suite passed:
763 passed/two skips in 551.39 s (`m5a-full-backend-resumed.txt`). The skips are
unavailable user-supplied Raman samples and Windows symlink creation privileges.
This run includes the last partial-module retry guard. No tests ran alongside
the accepted benchmarks. Repository whitespace checks pass. Local checkpoint:
`checkpoint/performance-m5a-20261031`; no push or retained-server restart.

No frontend source changed in 5A. Fresh TestClient apps exercise the new service
and API ownership; the preserved 8788 Python process still runs the older backend
and retains its original jobs. This does not resolve first-time parsing or the
known CASSCF state-to-Spectra browser latency. File/plugin parsing remains
sequential. Bounded independent-file processes belong to milestone 6, following
the remaining lifetime/recovery work and measured memory/race checks.

## Milestone 6A — isolated per-file process controls

An opt-in `ProcessRunner` offloads eligible cache-miss calculations. Parent
canonical ownership deduplicates duplicates and reopens. Inline/process paths
call one extraction service; plugins within each file stay sequential. Captured
family plans are context-scoped rather than globally replaced. Child companion
observations are adopted and revalidated against the parent's admitted primary.
Exports and output reservations remain per job in the parent. Child data uses
trusted, exclusive internal transport files, with the child exiting before the
parent materializes its owner; user inputs are never unpickled.

Admission permits two workers with a 4 GiB worker budget, 1 GiB system reserve
and a conservative byte-size reservation. RSS checks are sampled, not kernel
limits; this does not bound retained parent job history. A file reserving the
complete budget runs alone. Native child pools use one thread. Crashes, observed
overruns and shutdown do not automatically repeat extraction. Partial-module
reporting remains retryable without caching the failed section. See
[WORKBENCH_PARALLEL_PARSING.md](WORKBENCH_PARALLEL_PARSING.md).

Final focused verification: 183 passed/one native-symlink skip in 46.25 s,
`m6a-targeted-exit-final.txt`. Includes real processes, an importable versioned
extension, duplicate/independent opens, primary/companion edits, registry A/B/A,
dependency adoption, six independently reserved exports, failure/recovery,
resource/setup failures and twenty active/queued shutdown repeats. Initial tests
exposed Windows closed-pipe EOF handling and conditional join cleanup. Further
observations showed a listed PID with confirmed termination and native wait
success; tests verify exit/creation identity rather than immediate PID-list
disappearance. Earlier failed receipts/diagnostics are retained. No frontend
code changed.

Accepted controls are sequential, without competing project tests/builds. Fresh
client per trial/mode, three rotated trials, the same three TDDFT, CASSCF and
frequency D: outputs, all complete digests equal to 5A, all warm reopens sharing
parent owners without another worker. Source validation, startup, preparation,
serialization, receipt and cleanup are included. These measure the service,
excluding browser, HTTP encoding and network. Host/OS load is uncontrolled;
every sample is retained.

Clean speed controls (`m6a-speed-quiet.json`), batch seconds:

- Inline: 26.251 / 26.261 / 27.044; median26.261.
- One process: 29.381 / 34.670 / 33.906; median33.906 (29.1% slower).
- Two processes: 15.697 / 18.200 / 16.077; median16.077 (38.8% lower than
  inline, 52.6% lower than one process).

Median child startup is about0.98–1.00 s; median transport write/read about
0.14–0.15/0.10 s. Warm request medians remain about36 ms. One process is not a
single-file speed optimization: dispatch must avoid overhead without useful
overlap. Small/unsupported plans need serial fallback.

Separate instrumented memory controls (`m6a-process-quiet.json`) pass all nine
clients/27 fresh and27 repeated opens. Maximum sampled client-tree RSS:
inline310,161,408 bytes (~296 MiB), one process355,143,680 (~339 MiB), two
processes524,091,392 (~500 MiB). Instrumented time medians were
55.066/34.269/19.980 s, with substantial tree-sampling/GIL overhead. These are
memory controls; clean timing omits that extra sampler but retains ordinary
worker resource checks. RSS sums can double-count shared pages and25 ms sampling
can miss short peaks. Worker kernel peak RSS is recorded separately where
available. This is not total desktop memory.

One large Native-MO diagnostic (`m6a-large-mo-memory.json`) passes the complete
135,428,645-byte AsC output and retained5A/M3 digest, including both1943x1943
blocks /7,550,498 coefficients. Instrumented first request72.899 s; sampled
client-tree peak1,504,149,504 bytes (~1.40 GiB), worker kernel peak1,458,479,104.
It reserves the full4 GiB allowance and runs alone. Reopening starts no second
worker. This one diagnostic does not establish a fresh-parser speedup versus
older82.102 s controls or general large-file scaling.

The interfaces still use their old single-worker batch loops at this checkpoint.
Next: shared bounded batch scheduling, frozen configuration/factory guards,
deterministic result/export ordering, small/unsupported serial fallback,
shutdown ownership and actual Store/API validation before enabling a default.
No raw source, ORCA calculation, old8788 backend/jobs or compiled frontend changed.
Checkpoint: `checkpoint/performance-m6a-20261101`; no push.

## Milestone 6B — shared Workbench batch dispatch

Web and Tk now use one bounded `BatchRunner`. It submits only configured active
slots, keeps original result/comparison order and plans export names before any
parallel completion. By default, two distinct eligible sources of at least
3 MiB enable up to two processes; single, duplicate-only, small and unsupported
plans keep the original inline serial path. This threshold is conservative and
not a universal cost predictor. Memory reservations can still serialize larger
files. The modern launcher exposes worker count/budget/reserve; worker count one
keeps inline processing. No GUI styling, scientific engine or wire shape changed.

Queued web requests snapshot typed option values, sections and export flags;
opaque legacy values retain their identities and serial compatibility. Eligible
batches freeze registry/options/factory identity. Configuration changes reject
pending work instead of silently invoking legacy plugins concurrently. Factory
capture precedes progress observers, preventing data from being built under the
wrong cache key. Submission/close is atomic; rejected work leaves no ghost jobs,
queued jobs finish explicitly, and a lifetime guard suppresses late publication.
Web lifespan and Tk close stop their dispatchers. Per-job cancellation and safe
interruption of active inline parsing remain future work.

Focused checks: 198 passed/one skip (`m6b-focused-native-exit.txt`). Complete
final-code suite: 813 passed/two skips in 586.26 s (`m6b-full-backend-release.txt`),
covering the shared dispatcher, twenty shutdown repeats and existing parser,
export, API and model contracts. Skips remain absent Raman examples and Windows
link privileges. Earlier checks caught an obsolete FastAPI event-handler API,
replaced with lifespan. Installed psutil's wait performs PID-list polling even
after native exit; Windows verification now directly waits on a correctly typed
kernel handle and checks creation identity. Earlier failures are retained.

Actual API controls compare detached 6A (`54e1d36`, still serial interfaces) with
the integration. Each root/trial runs in a fresh client, alternating before/after
order across three quiet trials. Batch POST, discovery, source validation,
transport and 100 ms status polling are included; complete-data hashes follow
timing. All 18 fresh opens and 18 reopens pass, complete data equals the retained
5A reference, reopened jobs have new IDs but the same data owners, and all after
clients start exactly three processes with peak concurrency two. Reopens start
none. All exports are disabled and raw sources remain unchanged.

Three-file API batch seconds, all samples:

- Before: 27.182 / 27.430 / 26.693; median 27.182.
- After: 23.078 / 19.580 / 14.523; median 19.580, 28.0% lower.

Paired gains range 15–46%; the slower after trial is retained. Pooled metadata
poll p95 is 253.77 -> 3.82 ms in this ASGI test, indicating reduced parser/GIL
contention in the parent, not a browser-frame or TCP latency guarantee. Reopened
batch medians 108.62 -> 106.71 ms are essentially unchanged at the polling scale.
This measures batch throughput, not faster cold parsing within one file.

Separate one-trial-per-root API memory controls pass all complete results and
reopens. Sampled client/process-tree peaks: 330,993,664 -> 570,261,504 bytes
(315.66 -> 543.84 MiB). Instrumented times 39.425 -> 16.168 s are retained only
as memory controls. Tree sampling adds overhead, shared pages can be counted
twice and short peaks may be missed. Active-worker admission/monitoring does not
bound total retained-session memory. The 6A Native-MO diagnostic remains the
separate large-file check; no new large-file speed claim is made here.

Evidence: `m6b-api-{speed,memory}-quiet-reviewed.json` plus original reports and
per-client group files in the existing private performance directory. Reviewed
copies correct an inherited direct-service header: these controls include ASGI
metadata encoding, while excluding full-property encoding, TCP and browser work.
Every original group/timing/memory sample is unchanged and original reports are
preserved. The corrected driver also passes the before/after synthetic protocol
smoke (`m6b-api-harness-smoke.json`). No project tests/builds overlapped accepted
timings. Host load and OS caches remain uncontrolled.

Checkpoint: `checkpoint/performance-m6b-20261101`. Old 8788/jobs, raw D: outputs,
compiled frontend and earlier checkpoints remain intact; no push or calculation.
Retained-job bounds/session recovery, first-file parsing and CASSCF/browser
rendering remain unfinished parts of the broader speed work.

## Milestone 5B1 — standalone lossless calculation archive

This foundation is separate from the running Workbench stores: it does not yet
bound retained jobs, recover a UI session or reuse snapshots for new requests.
`CalculationArchive` saves one canonical object once, restores complete primitive
graphs without scientific extraction, deduplicates overlapping writes/reads and
offers an estimated-value-byte LRU with explicit active leases. Container aliases,
cycles, tuples, bytes, integer precision and floating-point bits survive. Derived
views are rebuilt through the existing owner. Unsupported custom objects require
a declared codec and fail explicitly; values are never truncated or stringified.

Private snapshots authenticate bytes before reconstruction and reject class
resolution; they are not a public pickle import format. A versioned SQLite
catalog publishes a reference after the generated blob is durable. Failed writes
preserve earlier entries; shutdown permits accepted I/O to finish. Storage does
not delete sources or prior snapshots. Historical reads deliberately require no
source access. Future live reuse must validate source dependencies and portable
code/configuration identity; this historical archive alone cannot prove freshness.

Final focused regression: 217 passed/one Windows link-privilege skip in 22.59 s
(`m5b1-focused-release.txt`), including 19 archive cases. Checks cover exact graphs,
restart without original input, overlapping reads/writes, pin/release/eviction,
dead-owner bookkeeping, corruption, unsupported reducers, failed publication,
multiple archive instances and close during a write. Large value/view destruction
runs outside the metadata lock. The prior full 813-pass suite belongs to 6B; it
was not rerun for this standalone, unintegrated module.

Quiet controls use the three already retained complete D: captures. Fresh
archives and zero strong budgets force cold reconstruction; ORCA parsing is
replaced by an assertion failure. Cases rotate across three trials. All nine
saved/restored complete-data digests equal the 5A reference; live repeated reads
return the same owner and released owners leave no retained weak bookkeeping.
Median write/cold-read milliseconds: TDDFT 774.39/106.54, CASSCF 786.09/110.73,
frequencies 251.68/34.74. The slower CASSCF write (1528.04 ms) is retained.
These are standalone snapshot-I/O measurements, not Workbench reopen times or
fresh-parse speedups. Captured JSON cannot establish original container aliasing;
the independent exact-graph tests cover the codec contract.

Evidence: `m5b1-archive-quiet.json` and its generated private archives, plus
`tools/benchmark_calculation_archive.py`. RSS readings are phase endpoints, not
peaks. Estimated Python weights can overcount atomic aliases and exclude most
derived views, external references, allocator retention and transient I/O. Active
leases may exceed the cache budget. No whole-application RSS or disk bound is
claimed, and the 135 MB Native-MO source was not re-extracted for this control.

Checkpoint: `checkpoint/performance-m5b1-20261101`. Workbench integration and safe
session/live-input recovery remain 5B2/5C. No frontend, live server, numerical
engine, raw source or calculation changed.

## Milestone 5B2 — integrate idle result residency

Web and Tk retain lightweight job facades instead of full parser/data graphs.
The shared archive owns idle canonical values, with a default 256 MiB allowance
in estimated Python value bytes. BatchRunner prepares these references before
publication, so the batch result list and Tk event queue do not independently
retain every completed calculation. Job summaries, progress, warnings and output
paths remain available without reading snapshots. Legacy parser results without
a canonical contract remain unchanged and are counted as unmanaged. Storage or
codec failure preserves the successful in-memory result with an explicit warning;
the idle bound does not cover these fallbacks.

HTTP leases span ASGI response encoding, streaming and background response work.
Nested synchronous operations share one request scope. Tk previews and comparison
exports use the same lease scope; active operations may exceed the idle budget.
Background internal-field tasks retain their exact canonical owner until terminal
completion/cancellation. No numerical field/spectral owner is duplicated. Job
catalog references are weak for archived results, snapshot views remain with the
canonical owner, and query resolvers avoid a data-retention reference cycle.

Evicted results reopen within the same session through recorded snapshot
references. The existing primary/configuration key and complete companion-input
checks still apply, with dependency validation repeated after disk restoration.
This avoids extraction on valid disk-backed reopens. Historical job views remain
exact after the source changes, while a new open validates the current inputs.
Runtime identities are intentionally not portable across Python restarts;
session recovery and portable code/schema/configuration identities remain 5C.
Corrupt snapshots produce an explicit unavailable response, without silently
rerunning scientific extraction. Existing metadata and earlier files survive.

The server exposes `--result-memory-mib` and `--result-archive-dir`. Default
private storage is a separate generated session under local application data,
created lazily and preserved on close. No disk bound/automatic deletion is
introduced. The value allowance is not a whole-application RSS limit: active
workers/leases, exports, prepared field buffers, most derived view allocations,
external references, unsupported plugins and the allocator remain outside it.

Full final-code regression: 844 passed/two existing skips in 448.31 s
(`m5b2-full-release.txt`). Twelve new ownership cases include streamed responses,
response errors, concurrent scopes, weak catalog release, complete comparison
equality, background fields, same-size/restored-mtime edits, source mutation
during disk restore and explicit corruption failure. Initial test-only routes
were incorrectly added after the SPA catchall; corrected registration and the
earlier failed log are retained.

Actual API controls alternate detached 5B1 and the integration in fresh clients
over three quiet rounds. A 64 MiB allowance deliberately forces eviction; the
production default is 256 MiB. First batch seconds before: 13.905/13.563/13.998;
after: 14.782/14.667/14.379. Median 13.905 -> 14.667 s is **5.5% slower** due to
the new storage work. Reopen medians 105.65 -> 313.36 ms include 100 ms status
polling and disk restoration. All eighteen fresh and eighteen reopened results
retain complete reference data; each client extracts three files only, and
reopens start no new workers. Metadata polling starts no disk loads. Catalog,
page, provenance and snapshot requests pass with the same native table counts.

Median post-batch idle parent RSS after explicit GC: 200,978,432 -> 158,797,824
bytes (191.67 -> 151.44 MiB, 21.0% lower). After view requests: 203,927,552 ->
162,938,880 bytes (194.48 -> 155.39 MiB, 20.1% lower). These are endpoints, not
peaks or universal savings. A separate one-trial-per-root memory control samples
tree peaks 540.36 -> 544.08 MiB: no peak reduction is established. Its instrumented
durations are not clean speed measurements. The final archive retains one
56.56 MiB estimated calculation under the forced budget, without fallback,
unmanaged results, outstanding leases or extractions on reopen.

Evidence: `m5b2-retention-speed-final-quiet.json`,
`m5b2-retention-memory-quiet.json` and their original groups, plus
`tools/benchmark_workbench_retention.py`. An initial harness zipped manifest
order against API-sorted discovery order, correctly failing a mismatched digest;
the driver now identifies cases by source path. That failed control is preserved
and excluded. Timing excludes later full-data verification and view requests,
TCP and browser rendering; host load/OS caches remain uncontrolled. Project
tests/builds did not overlap accepted timings. No general speedup is claimed.

An additional real-source smoke with the production 256 MiB allowance passes
complete data, all view checks and reopen identity with three retained values,
three writes and zero disk loads (`m5b2-default-residency-smoke.json`). This single
run is a default-path correctness check, not another controlled speed claim.

Checkpoint: `checkpoint/performance-m5b2-20261101`. User set a stop boundary of
at most twenty further minutes from 11:32:37 UTC on 1 November 2026, then pause
the Goal even if broader work remains. No later milestone was begun. Previous
5B1 checkpoint and all raw D: sources/live servers remain preserved.

## EOM/STEOM header scanning

The Python parser now skips the header regex on ASCII lines that lack the
required `-CCSD` token. The original pattern still decides boundary, case and
whitespace matches on candidates and Unicode lines. Method detection, CIS seed
termination and block discovery use the same predicate. The plugin retains its
existing shared spectrum-table and NTO parsers.

Fresh parse controls compare `3353515` with the candidate under the same Windows
Python 3.13.9, with exports disabled. Three rounds alternate version order and
rotate file order. All 24 complete canonical data digests match within each
case. Sources on D: keep their original sizes and timestamps. Medians in seconds:

| Real output | Complete parse before / after | EOM/STEOM stage before / after |
| --- | --- | --- |
| RDB TDDFT | 13.627 / 11.295 (17.1% lower) | 1.394 / 0.068 |
| Neutral HHol CASSCF | 17.656 / 17.327 (1.9% lower) | 1.347 / 0.053 |
| F3CNO frequencies | 4.145 / 3.952 (4.7% lower) | 0.160 / 0.012 |
| F3CNO STEOM | 2.781 / 2.510 (9.7% lower) | 0.393 / 0.201 |

The complete CASSCF parse was slower in two rounds and faster in one. The
stage time improved in all four cases in every round. The positive STEOM case
includes two EOM-DLPNO blocks and one STEOM block. Timing includes the Workbench
parsing service and excludes digest generation, browser and network latency.
Host load and OS caches remain uncontrolled. Private inputs, per-round timings
and complete-data comparisons are in `m9-eom-speed.json` and `m9-eom-speed/`
under the existing performance directory.

The separate memory control samples process RSS every 50 ms across all four
sources and digest verification. Peak RSS was 257.91 / 266.82 MiB, before /
after, in one instrumented pair. All eight digests match. This pair establishes
no memory saving, and its instrumented durations are excluded from the speed
medians. Report: `m9-eom-memory.json` and its raw samples.

The 16 focused tests cover existing coupled-cluster/STEOM examples, literal
and Unicode parity with the original regex, and concurrent direct module
parses without input echoes. In the independent D: concurrency control, a
barrier releases two opens of the STEOM source and one TDDFT open together.
Both STEOM parses retain the three blocks and spectra, TDDFT has no EOM/STEOM
section, and each full payload matches its serial digest (`m9-eom-real-race.json`).

Full regression: 856 passed and two existing skips (missing Raman samples and
Windows symbolic-link privileges), in 654.33 s (`m9-eom-full-release.txt`).
Local checkpoint: `checkpoint/performance-eom-scan-20261112`.

## CASSCF panels on first open

States mounts the NEVPT2 comparison, additional parsed-state tables and method
audit on their first native disclosure toggle. Closing and reopening retains
the mounted controls within the calculation. A new job or result revision
mounts its own workspace. The shared audit drawer enables deferral by opt-in.
The audit builds its view models when opened and serializes each JSON export on
click. The Active Space tab and the audit reuse the active-orbital model for the
same immutable snapshot. The availability count checks corrected energies in
the shared states model and leaves construction of comparisons to consumers.

The real-payload browser benchmark supports an external Vite production build
with `--dist`. It adds independent States-to-Spectra, first-audit and
first-NEVPT2 scenarios with `--casscf-deferred true`. A separate correctness
mode checks collapsed DOM and retained selections, then compares audit downloads
by size and SHA-256. The retained HHol CASSCF, RDB TDDFT and F3CNO frequency
fixtures supply pre-serialized API responses from real D: results.

The four quiet blocks use `06f2ebd` and the candidate production builds in
before/after/after/before order, with the fixture order reversed in round two.
All 120 isolated contexts passed, ten per scenario per build. Catalog and
scientific requests matched on revision, keys, fields and response byte counts.
The click-to-ready measurements include two browser animation frames. They
cover the replayed client interactions. Startup, real network and backend
latency are outside this measurement.

| CASSCF path | Median before / after |
| --- | --- |
| States alone | 137.45 / 120.80 ms (12.1% lower) |
| States then Spectra, sum per trial | 258.15 / 236.50 ms (8.4% lower) |
| First audit opening after States | 28.30 / 28.30 ms |
| States then audit, sum per trial | 166.40 / 156.80 ms |
| First NEVPT2 comparison opening after States | 14.30 / 28.25 ms |
| States then NEVPT2 comparison, sum per trial | 162.20 / 151.20 ms |

For States alone the CDP main-thread task median was 78.64 / 56.46 ms, the
ready-endpoint node count was 5,894 / 3,035 and JS heap was 9.60 / 8.46 MiB.
Heap samples are endpoints with uncontrolled garbage collection. First NEVPT2
opening takes on the work deferred from States. TDDFT Spectra was 106.45 /
110.05 ms, frequency Spectra 71.20 / 70.45 ms and Vibrations 62.50 / 62.00 ms.
These controls retain the small fluctuations on unaffected paths. The initial
production script remains about 2.07 MB. The existing chunk-size warning recurs.

TypeScript and production build passed. All 27 model and 20 browser suites
passed. The three real fixtures reproduced 27 shared-model fingerprints and 78
scoped dependency checks. The real CASSCF correctness replay passed on both
builds, including all three panel disclosures and exact exports (9,575 and
30,022 bytes). The first added table check matched both comboboxes in the panel.
The corrected locator targets the table selector, and the passing runs verify
close/reopen retention. The scientist workflow additionally queues a native
toggle during a job switch and compares the exports across A/B/A.

Private evidence in the existing performance directory: `casscf-production-quiet-*.json`,
`casscf-production-quiet-comparison.json`, `casscf-production-verified-{before,after}.json`,
`casscf-production-{models,ui,audit-race}.txt` and isolated production builds.
Local checkpoint: `checkpoint/performance-casscf-disclosure-20261112`.

## Specialist code on demand and Workbench startup

Sixteen built-in specialist views load their renderers on first selection.
The selected view begins loading code alongside its scoped data. Preload and
render share one request and one module instance for the page. Loaded code
stores only the renderer. The mounted view receives the current job and
revision through the existing workspace, so late completion cannot select a
different instrument or publish old job data. A load failure leaves navigation
usable and offers a Workbench reload from the affected view.

The registry still owns discovery, ordering, labels and availability. Shared
CASSCF orbital/count and NBO population selectors stay available without their
renderers. Home, Overview and the shared geometry/data components are available
at startup. The initial prototype used Suspense and added a visible reveal
delay on first open. The final loader publishes module readiness directly to
the mounted component. The prototype runs remain separate from the comparison.

The normal Python launcher copies its selected frontend build for the lifetime
of the process. Existing pages can load old chunks while the original build
directory is replaced. New processes can use a completed build with
`--frontend-dir`. This private copy occurs at server startup, outside browser
navigation timing. The build retains Vite's ordinary clean output and package
layout.

The quiet browser control compares `f996e46` and the final production build in
four before/after/after/before blocks. All 60 isolated contexts passed, with 30
cold startups per build and ten first/warm runs per real fixture per build.
Startup measures navigation to actionable Home plus two animation frames.
The replay uses loopback Vite preview and pre-serialized real D: data. The
browser clock excludes launcher, live API and parser startup.

| Path | Median before / after |
| --- | --- |
| Cold Home | 286.40 / 154.20 ms (46.2% lower) |
| Initial JS, decoded | 2,072,797 / 1,152,420 bytes (44.4% lower) |
| Initial JS, preview-encoded | 588,744 / 328,595 bytes |
| JS heap at Home | 3.74 / 3.58 MiB |
| First CASSCF States | 124.95 / 129.35 ms |
| First TDDFT Spectra | 111.65 / 111.90 ms |
| First frequency Vibrations after Spectra | 64.40 / 66.95 ms |

Navigation through Home, Overview and the first specialist sums to 477.60 /
357.10 ms for CASSCF, 473.40 / 339.55 ms for TDDFT and 442.70 / 308.20 ms for
frequencies (medians of per-context sums). First opens download their chunks.
The warm opens download zero JavaScript and remain within 2.1 ms of baseline
medians. Resource byte counts are from the browser. Heap values are snapshots
at ready Home with uncontrolled garbage collection. All property revisions,
member lists and response body sizes matched across both builds.

TypeScript, production build, 27 model suites, 20 browser suites and 69 focused
Python tests passed. Real shared models reproduce 27 fingerprints and 78
scoped checks. The production race replay holds the CASSCF chunk while its data
arrives, opens Spectra and releases the chunk. Spectra stays active and returning
to CASSCF reuses the single code request. A separate forced chunk failure shows
the reload action and permits switching to Spectra. CASSCF exports and retained
controls match the previous checkpoint. The launcher tests preserve old assets
after source build replacement and reject an entry change during copying.
One separate FastAPI smoke served the real Home and deferred CASSCF chunk
byte-for-byte from the private copy. Copying that build took 325.9 ms in that
single run. The browser comparison starts after serving is ready.
Orbitals and Conformers tests now wait for their loaded controls before counting
rows. Initial failures and the slower Suspense prototype are retained privately.

Evidence: `startup-specialists-quiet-*.json`,
`startup-specialists-quiet-comparison.json`, `startup-specialists-correctness-release.json`,
`startup-specialists-ui-release.txt`, `startup-specialists-models-final.txt` and
`startup-specialists-server-tests-final.txt` in the existing performance
directory. Local checkpoint: `checkpoint/performance-specialist-startup-20261112`.

## MO page assembly with bounded temporary rows

The parser transfers each printed MO page into its channel as it arrives. It
releases the page's temporary AO row dictionaries and coefficient lists before
reading the next one. The final dense matrices, printed column metadata and
first-seen AO metadata remain available. Rows are aligned by exact printed atom,
symbol, label and occurrence. Gaps before, between or after observations remain
null. Page diagnostics precede alignment diagnostics, and printed spin changes
and orbital index restarts still delimit channels. The numeric token grammar is
the existing parser's.

The parser benchmark can sample the Windows process working-set high-water mark
and endpoint RSS immediately after parsing, before complete-result serialization.
This mode uses one fresh process per input sample. Measurements include the
interpreter and the Workbench parsing service. Source size and modification time
are checked, and each complete canonical digest is computed after timing.

Fresh Windows Python processes compare `630e93c` with the streaming assembly.
Three alternating pairs run the 135,428,645-byte AsC output. Two pairs each
run the retained TDDFT and CASSCF controls. All 14 complete data digests match
by source. AsC retains both complete 1,943 × 1,943 alpha and beta matrices,
7,550,498 coefficients in total. Exports are disabled during measurement.

| Real output | Parse time before / after | MO stage before / after | Peak working set before / after |
| --- | --- | --- | --- |
| AsC unrestricted | 73.22 / 75.11 s | 25.72 / 25.28 s | 1,392.52 / 654.66 MiB (53.0% lower) |
| RDB TDDFT | 9.74 / 9.18 s | 3.04 / 2.53 s | 220.96 / 133.57 MiB (39.6% lower) |
| Neutral HHol CASSCF | 14.09 / 14.06 s | 3.15 / 2.96 s | 246.24 / 141.09 MiB (42.7% lower) |

The AsC complete parse median was 2.6% slower. The MO-stage medians fell across
all three cases, with variation between samples. AsC endpoint working set was
1,351.76 / 621.26 MiB with the result still in memory. Host load and file caches
are uncontrolled. These measurements cover a fresh single-file process and
its parser service. Workbench session, process-tree and archive memory have
separate controls.

Private evidence: `mo-stream-comparison.json`, `mo-stream-paired.py` and the
per-process reports under the existing performance directory. All 500 exact
synthetic comparisons with the old assembly pass. They cover repeated and
reordered AO rows, invalid or missing tokens, spin switches and index restarts.
The tracked regression checks the first observation, missing cells, signed zero
and diagnostic order when an AO occurrence disappears and returns later.

Three real service parses overlap at their first MO page, including two opens
of the same TDDFT source. Every full payload matches the corresponding serial
digest (`mo-stream-real-race.json`). The focused parser, wavefunction and
Workbench regression suite finished with 576 passed and one existing Windows
link-privilege skip (`mo-stream-regressions.txt`). Local checkpoint:
`checkpoint/performance-mo-stream-20261112`.

## Warning collection for dense numerical results

The shared Workbench warning collector skips exact builtin numbers, booleans
and null values while traversing sequences. Other values still go through the
same mapping and container checks. Mapping keys still determine whether a
numeric value itself is a warning. Warning paths, traversal order, repeated
messages, formatting and limits retain their existing semantics. Inline and
isolated extraction continue to use one collector.

The parser benchmark now verifies the ordered warning list, provenance text and
summary alongside complete parser data. These comparisons happen after timing
and memory measurement. The tracked regression puts a custom Mapping that is
also a float subclass after ordinary numeric cells. It checks exact paths,
numeric warning payloads, repeated messages and truncation at each limit.

Fresh Windows processes compare `9c5ee94` with this change. Three alternating
pairs parse the 135 MB AsC output, and two pairs each parse the real TDDFT,
CASSCF and STEOM controls from D:. All 18 runs match complete canonical data,
warning list, summary and provenance by source. TDDFT retains two warnings
and STEOM retains eleven. Exports are disabled.

| Real output | Complete service time before / after | Warning collection before / after |
| --- | --- | --- |
| AsC | 69.16 / 62.79 s (9.2% lower) | 7.048 / 1.648 s (76.6% lower) |
| RDB TDDFT | 8.77 / 8.19 s | 1.185 / 0.399 s |
| Neutral HHol CASSCF | 13.20 / 12.53 s | 1.119 / 0.328 s |
| F3CNO STEOM | 1.43 / 1.31 s | 0.143 / 0.054 s |

AsC peak working-set medians are 654.80 and 654.77 MiB. The other cases also
show only small peak variations. Readings are process high-water marks through
parse return. File caches and host scheduling are uncontrolled. The AsC wall
samples are 69.16 / 73.48 / 58.46 s before and 62.99 / 62.79 / 53.06 s after.
The workbench timings cover the single-file parsing service with a fresh
parser and include warning collection. Browser and warm-cache behavior have
separate controls.

Private evidence: `warnings-comparison.json`, `warnings-paired.py` and the
individual sample reports in the existing performance directory.
Three real parses overlapped at the warning collector, including two opens of
the same STEOM file. The complete and supporting payloads match the serial
references (`warnings-real-race.json`). The focused Workbench, wavefunction API
and coupled-cluster suite finished with 293 passed and one existing Windows
link-privilege skip (`warnings-regressions.txt`). Local checkpoint:
`checkpoint/performance-warning-scan-20261112`.

## MO coefficient row recognition

The MO page reader tries the existing AO expression first. Blank lines still
advance the page cursor. Other unmatched lines stay available to the block
reader, which owns MO index and spin headers. AO, index and spin patterns are
disjoint. The reader takes the coefficient capture offset once and uses it for
both fixed-width recovery and the printed label. Absent and empty coefficient
groups preserve their original offsets and missing-value diagnostics.

The tracked regression combines a Unicode blank, an AO row without a
coefficient group, a row with an empty group, and subsequent index and spin
headers. It checks exact source lines, labels, matrices and diagnostics.
An additional 1,000 deterministic synthetic histories reproduce the exact
serialized baseline MO results. They include repeated and invalid indices,
irregular AO rows, numeric errors, Unicode blanks and spin switches.

The paired benchmark uses fresh Windows Python processes and `34c86d2` as
baseline. Three alternating pairs use the 135 MB AsC output, and two pairs
each use real TDDFT, CASSCF and STEOM controls from D:. All 18 parses reproduce
complete canonical data, supporting warnings, summary and provenance. Both
AsC spin channels retain the complete 1,943 × 1,943 coefficient matrices.

| Output | Complete service median before / after | MO stage median before / after |
| --- | --- | --- |
| AsC unrestricted | 65.40 / 56.84 s (13.1% lower) | 22.24 / 19.45 s (12.6% lower) |
| RDB TDDFT | 6.83 / 6.43 s | 1.921 / 1.760 s |
| Neutral HHol CASSCF | 10.35 / 9.99 s | 2.097 / 1.893 s |
| F3CNO STEOM | 1.57 / 1.34 s | 0.395 / 0.317 s |

AsC elapsed samples are 65.09 / 66.30 / 65.40 s before and 59.18 / 56.84 /
49.07 s after. Peak process working-set medians are 654.68 and 654.77 MiB.
The benchmark times the normal service with exports disabled, records memory
before digest generation, and checks source sizes and modification times.
Host scheduling, CPU frequency and file caches are uncontrolled. The entire
service varies more than the isolated MO stage.

Private evidence is `ao-dispatch-comparison.json`, `ao-dispatch-paired.py`,
`ao-dispatch-differential.json` and the per-process reports under the existing
performance directory.

Three real service parses overlap before their first MO page, including two
opens of the same TDDFT output. All complete and supporting digests match their
serial controls (`ao-dispatch-real-race.json`). The first broad test run hit
host memory pressure and recorded 34 process/batch test failures with the
default admission reserve (`ao-dispatch-regressions.txt`). The broad rerun
uses a 256 MiB reserve in the test parent for tiny worker fixtures, with 591
passed and one existing Windows link-privilege skip. Once memory became
available, all 50 process and batch tests passed again with the ordinary
defaults (`ao-dispatch-worker-default-recheck.txt`). Production admission is
unchanged. Local checkpoint: `checkpoint/performance-ao-dispatch-20261112`.

## MO coefficient conversion and precision

Each validated numeric token is normalized once for float conversion. The
same mantissa and exponent then supply the underflow check and printed
precision. The underflow test uses the existing ASCII `[1-9]` rule on the
mantissa, and signed zero, exponent notation, decimal counts, diagnostics and
fixed-width alignment retain their previous semantics. Precision records only
accepted tokens. The positional and whitespace grammars are the existing
parser's.

The tracked regression mixes Unicode digits, literal signed zero, scientific
and fixed underflow, overflow markers and an exponent outside float64 range.
A deterministic comparison against `48268c8` checks 12,039 numeric rows with
exact IEEE-754 bits, precision, diagnostics and row alignment. It includes
malformed, missing and touching coefficients.

An isolated timing control replays the same first 24,000 actual AsC coefficient
rows through both loops in one process. Six alternating pairs time conversion,
precision and diagnostics after source capture. The medians are 158.89 / 126.01
ms, 20.7% lower. Every pair retains matching precision and diagnostics and
favors the shared normalization path (`mo-token-real-rows.json`).

The full-service comparison runs three alternating fresh-process pairs on
AsC and two pairs each on TDDFT, CASSCF and STEOM from D:. All 18 runs retain
complete canonical data, warning order, provenance and summary. Both AsC
spin matrices remain complete at 1,943 × 1,943.

| Output | Complete service median before / after | MO stage median before / after |
| --- | --- | --- |
| AsC unrestricted | 48.44 / 42.36 s | 14.75 / 13.00 s (11.9% lower) |
| RDB TDDFT | 8.04 / 8.10 s | 2.457 / 2.218 s |
| Neutral HHol CASSCF | 13.43 / 12.66 s | 3.113 / 2.403 s |
| F3CNO STEOM | 1.40 / 1.32 s | 0.317 / 0.293 s |

AsC wall samples are 44.97 / 54.07 / 48.44 s before and 42.36 / 42.23 /
62.08 s after. One complete AsC run is slower with the change. AsC peak
working-set medians are 654.51 and 654.64 MiB. Host load, CPU frequency and
file caches remain uncontrolled. The isolated row comparison quantifies the
conversion gain independently of the full-service variation.

Private evidence in the existing performance directory includes
`mo-token-comparison.json`, `mo-token-real-rows.json`,
`mo-token-differential.json` and the individual per-process samples.

Three real parses overlap at their first coefficient conversion, with two
opens of the same TDDFT source. The serial and concurrent complete data and
supporting digests match (`mo-token-real-race.json`). The focused parser,
wavefunction and Workbench suite passes 592 tests under ordinary defaults,
with the existing Windows symbolic-link privilege skip (`mo-token-regressions.txt`).
Local checkpoint: `checkpoint/performance-mo-token-20261112`.

## Next milestones

3. MO page assembly reduces large-file temporary memory. The shared collector
   reduces post-parse warning work over dense numeric payloads. Additional
   CPU work remains in large-file parser scans. Wavefunction section discovery
   and repeated header/state passes are candidates for a shared lexical index.
4. 4B3A named spectra, 4B3B global table paging and 4B3C complete object members
   are verified for correctness and transfer behavior. The production
   disclosure replay verifies the CASSCF paths above against `06f2ebd`.
   Broader CASSCF outputs, render scaling and initial Workbench startup remain
   candidates for separate controls.
   4B1/4B2 supply the server protocol/catalog activation ownership; 4A shares
   derived models and defers audit work. This is not completion of the speed goal.
5. 5A implements versioned live calculation reuse, input validation, deduplicated
   requests and explicit ownership. 5B1 supplies a standalone lossless archive;
   5B2 integrates idle result ownership, request/task leases and source-validated
   session-only disk reuse. 5C still requires portable identity/session recovery;
   allocator, derived-view and unsupported-plugin memory need further controls.
6. 6A/6B provide isolated, memory-admitted file processes and shared interface
   dispatch with actual API/race controls. Refine workload/admission estimates
   with broader sources; keep per-file plugins sequential. Subscriber-aware
   cancellation and safe inline interruption remain unfinished.
7. Shared worker services for costly browser analysis/search/sort, virtualized
   rendering and retained/paused scene resources, guided by measured traces.
8. Sixteen specialist renderers are lazy and the local launcher pins its
   frontend build. Initial shared bundle size and version-aware static asset
   caching remain open for further controls.

Preserve scientific data, source/block/root/spin/atom identity, units, precision,
complete exports and existing output reservations at every stage. Test source
mutation, duplicate opens, A/B/A selections, cancellation/completion, worker
failure and concurrent publication as the relevant mechanisms are introduced.
