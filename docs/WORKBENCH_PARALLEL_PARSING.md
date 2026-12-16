# Bounded parallel file parsing

Milestone 6A adds an opt-in `ProcessRunner` to `parse_orca_file`. It runs a new
eligible calculation in a spawned process, with one sequential parser/plugin
plan inside that process. `ResultCache` remains in the parent. Reopening an
unchanged file, including simultaneous duplicate requests, does not start
another parser process or repeat scientific preparation.

Milestone 6B connects both interfaces to the same `BatchRunner`. Their outer
background queue handles one batch at a time. Within it, up to two independent
eligible files can parse in processes. Pending task submission is bounded to
the configured slots. Results/comparison inputs keep original file order even
when completion notifications arrive out of order.

The default dispatcher requires at least two distinct resolved sources of at
least 3 MiB before using processes. Single-file, duplicate-only, small-file,
unversioned and unserializable plans keep the inline sequential path. The size
threshold is conservative, based on the smallest measured real fixture; it is
not a universal predictor of parser cost. An eligible mixed batch still uses
memory reservations, which can serialize large files. Worker count one keeps
the original inline batch path.

## One interpretation, captured inputs

Inline and process paths call the same `extract_calculation` service. The child
uses the captured parser type, ordered section/plugin objects, options and
family plan. Family lookup uses an extraction-scoped context, without replacing
global registries or affecting another parent thread. Runtime registry revision
checks remain in the parent, including A/B/A reconfiguration during extraction.

Only explicitly versioned, serializable plans use processes. Local or main-script
parser classes and unserializable plans keep the ordinary inline path. Normal
autodiscovered modules with importable classes/functions need no method-specific
worker implementation. Unversioned extensions still parse with reuse disabled.
Unsupported plans keep sequential fallback; legacy plugins are never silently
executed in several dispatch threads.

Web intake snapshots typed options, selected sections and export flags before
queueing. Opaque legacy configuration objects keep their identity and uncached
sequential behavior. A frozen batch plan guards each eligible job: registry,
options or factory changes reject pending work instead of falling back to legacy
parsing inside parallel dispatch threads. The factory is captured before optional
progress observers run. Terminal publication uses the dispatch lifetime guard,
preventing shutdown from resurrecting a pending job. Submission/close is atomic;
queued jobs finish explicitly and rejected submissions leave no ghost jobs.

The child receives the primary content fingerprint admitted by the parent and
pins the same working directory. It records and validates all consumed companion
dependencies through `SourceInputs`. The parent adopts those observations without
allowing replacement of its original primary identity, then revalidates complete
dependencies before publication. Same-size/restored-mtime primary and companion
changes remain detectable. Source validation is not a filesystem transaction.

The child prepares data, summary, warnings and provenance once. It serializes an
internal transport payload into an exclusive temporary directory and exits before
the parent materializes the canonical owner. Transport does not rerun scientific
analysis. Export writers remain in the parent with independent job options and
existing output-name reservations. Raw ORCA files are read-only. Only generated
internal payloads are unpickled; this service never unpickles a user input.

## Admission and memory

`ProcessLimits` defaults to two workers, a 4 GiB worker budget, a 1 GiB system
reserve and 50 ms resource checks. Admission reserves
`min(budget, 256 MiB + 48 * source_file_bytes)` per build. This is a conservative
starting estimate, not a scientific expansion model for arbitrary plugins.
Files reserving the complete budget run alone even with two configured workers.

The parent checks available memory before dispatch and receipt, monitors worker
RSS and aggregate active-worker RSS, and terminates an observed overrun. These
are sampled checks, not kernel-enforced memory limits or a guarantee that a short
peak cannot exceed the allowance. Configuration must be informed by real-file
measurements. Parent retained results affect available-memory admission but are
not included in the active-worker RSS budget. This does not bound total retained
Workbench job history or implement session recovery.

Each process handles one calculation and exits, returning its heap to the OS.
Native numerical thread pools inside it are limited to one thread, preventing
each file process from also claiming all native threads. Startup, scientific
preparation, temporary serialization and parent receipt have separate counters;
the service elapsed time includes them plus input validation and cleanup.

## Failure and lifetime

Worker errors, unexpected exits and monitored memory failures remove the parent
in-flight request and allow an explicit later retry. No automatic retry repeats
extraction. Existing partial-module reporting is preserved, but such results are
not eligible for later reuse. The child has no export responsibility, so a worker
crash cannot leave half-written user exports.

`close()` shuts down all this runner's builds, including queued admission, and
terminates active processes. This is whole-runner shutdown, not per-job
cancellation of shared extraction. Per-job cancellation would need subscriber
ownership so one duplicate caller cannot destroy work another still needs.
Completed canonical results remain owned by their jobs. Temporary payloads and
process handles are cleaned after each attempt. Generated-directory deletion
checks its resolved parent against the runner's explicit temporary root.
Inline fallback retains the legacy non-preemptive parser. Shutdown guards its
late job publication; per-job interruption still needs a separate owner.

## Tests and controls

`tests/test_workbench_process_runner.py` exercises real process extraction,
complete inline/process equality, an importable extension, independent-file
overlap, duplicate deduplication, companion and primary edits, registry A/B/A,
explicit recovery after crash/module failure, concurrent export reservations,
twenty repeated active/queued shutdown races, setup failures, memory overruns and
family-plan scoping. Initial controls caught Windows pipe-closure signaling and
the need to join a process even when it already reports not alive; both were
corrected before the real-output controls.
Further repeated shutdown observations found a Windows-listed PID with a
confirmed termination exit code and a successful independent native wait.
Tests verify actual exit and process creation identity; PID-list disappearance
alone is not a reliable liveness test during Windows kernel-handle cleanup.

`tools/benchmark_workbench_processes.py` uses fresh clients per mode/trial and
rotated, sequential inline/one-process/two-process controls. Source checks and
transport are included; full-data verification follows timing and warm opens
assert identical parent owners with no extra worker starts. RSS is sampled for
the client process tree, which may double-count shared pages and miss short
peaks. OS caches and unrelated host load remain uncontrolled. Detailed memory
sampling has measurable overhead; timing controls must distinguish that from
the ordinary service cost. This measures the backend service, excluding browser,
network, HTTP encoding and scientific view rendering.

See [PERFORMANCE_MILESTONES.md](PERFORMANCE_MILESTONES.md) for accepted controls,
remaining limitations and the next integration step.

## Launch configuration

The modern launcher accepts `--parse-workers` (default 2; 1 keeps inline serial
processing), `--parse-memory-mib` (default 4096) and `--parse-reserve-mib`
(default 1024). The GUI keeps its existing appearance and module controls. Web
server lifespan and Tk close both stop their dispatcher; the previous running
8788 instance is preserved and picks up these changes only on a fresh launch.

The actual API benchmark posts batches, polls metadata every 100 ms and verifies
full results outside timing. Before/after roots run in fresh clients in rotated
order; separate speed/memory modes avoid tree-sampler timing contamination.
All exports are disabled, with an external private output directory specified.
