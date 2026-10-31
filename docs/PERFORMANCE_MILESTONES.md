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

## Next milestones

4. Scoped result/table transport, inexpensive capability/navigation queries and
   shared derived-model reuse. Profile the browser on large real payloads.
5. Bounded, versioned canonical result cache, source-change validation,
   deduplicated in-flight requests, explicit ownership and session recovery.
6. Isolated, memory-budgeted workers across independent files. Keep plugins
   sharing mutable context sequential until dependencies/inputs are explicit.
7. Shared worker services for costly browser analysis/search/sort, virtualized
   rendering and retained/paused scene resources, guided by measured traces.
8. Lazy specialist/plugin code and version-aware static asset caching.

Preserve scientific data, source/block/root/spin/atom identity, units, precision,
complete exports and existing output reservations at every stage. Test source
mutation, duplicate opens, A/B/A selections, cancellation/completion, worker
failure and concurrent publication as the relevant mechanisms are introduced.
