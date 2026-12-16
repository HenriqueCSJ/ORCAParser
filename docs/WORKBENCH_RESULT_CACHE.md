# Live calculation ownership and reuse

Milestone 5A gives each Workbench store one `ResultCache`. Reopening the same
unchanged calculation reuses its complete parsed data, warning scan, summary
preparation, provenance text, table layout/query cache and supporting snapshots.
Every job still owns its ID, revision, progress, mutable summary, warnings list,
parser/configuration facade, export choices and reserved output paths. It does
not copy the scientific data. Published calculation data is read-only by
contract; writers and projections must not modify it.

The web and Tk interfaces use this service automatically. A direct service
caller can pass one long-lived `ResultCache` to `parse_orca_file`; omitting it
preserves the previous uncached behavior. This changes neither the wire schemas
nor the parser's default command-line behavior. Scientific extraction and
spectral interpretation remain owned by their existing modules.

## Binary file access

The [binary plugin](BINARY_READER.md) has a separate SQLite summary index and
a bounded in-memory session pool. They are independent of the parsed-output
cache described here. The index keys include the reader version, paths and
options. File identity, size and timestamps validate the entry. A changed
density container, index, parent GBW or matching output invalidates the
interactive selection. Request a fresh summary before reuse. Open mappings can
hold completed files against writes on Windows.

## Identity and freshness

An eligible calculation key includes the schema, opening working directory,
literal source path, parser identity, ordered active section/plugin identities
and versions, family identities/versions, registry revisions and typed option values.
Options are captured before extraction. Unsupported or cyclic option values
bypass reuse. Equivalent section aliases resolve to the same active plan.
Integer/bool/string, tuple/list, signed zero and dictionary order stay distinct.

Every opening hashes the actual primary-file bytes, even with unchanged size
and timestamps. Content dependencies are hashed again before reuse/publication;
file existence/type/size and directory-pattern observations are also checked.
Primary content is checked last. Resolved targets distinguish retargeted links.
Stable content with changed modification time may reuse the original result.
Source content or relevant companion changes select a new calculation; restoring
an earlier complete input version can reuse that version while it is still owned.

File reads are bracketed by size, identity, target and timestamp checks. Detected
changes during extraction reject publication and allow a later retry. The
working directory is pinned for relative reads; a change during the operation
rejects the job before exports can be redirected. Registry changes, including an
A/B/A replacement, reject an in-flight result for that job. There is no lock on
the external calculation directory: validation detects observed changes, not
an atomic filesystem snapshot or a guarantee that a source cannot change after
the last check. Existing opened jobs remain immutable snapshots of their inputs.

## Plugin contract

`ParserSectionPlugin.cache_version` and `CalculationFamilyPlugin.cache_version`
default to `None`. If any active section or registered calculation family has
no version, the service parses normally without result reuse. Discovery is
unchanged; an unversioned extension is never silently assumed deterministic.
Built-in sections declare their own versions after routing external reads
through the input owner. The density analysis section uses version `"2"` to
include saved GBW discovery. Built-in calculation families declare a version
and their classification and label hooks consume parser-owned inputs only.
Family hooks with their own external dependencies must leave reuse disabled.

To opt in, declare a nonempty version string and satisfy these requirements:

- Extraction is deterministic from the declared output, captured options,
  working-directory context, earlier parser context and recorded external reads.
- Use the bound `BaseModule.source_inputs` for external IO when it is present.
  Preserve the ordinary IO path when it is `None` for uncached callers.
- Do not mutate returned input lines or published calculation data. Keep job
  progress, export state and UI state outside the calculation.
- Bump the version when interpretation or input dependencies change; register
  replacement plugins through the registry rather than mutating live classes.
- A plugin depending on untracked clocks, environment, network responses or
  mutable global state must leave reuse disabled.

The bound owner offers `read_bytes`, `read_text`, `read_lines`, `exists`,
`is_file`, `info` and `glob`. Text uses universal newlines and UTF-8 replacement
by default. Repeated reads of a companion use frozen bytes/text; missing files
and empty glob results count as dependencies. Glob results preserve native
iteration order, leaving any sorting to the scientific owner. `info` exposes
only existence, regular-file status and byte size. Density inventory therefore
does not hash or load potentially enormous cube contents. Scan frame counting
and extraction share the same companion read. Release input buffers after
publication without clearing lists a plugin intentionally retained as data.

## Concurrency and lifetime

One pending `Future` owns extraction for an eligible primary/context identity.
Other requests wait outside the cache lock and revalidate the complete result.
Parsing, hashing and derived-view construction do not hold the metadata lock.
Failures remove the pending entry and permit retries. If one parser module
raises an exception, existing partial-result reporting is preserved, but that
calculation is not retained for reuse; a later opening retries extraction.
Derived views have their own deduplication owner and retry behavior. A late
result with the exact same
complete input version reuses the existing owner rather than replacing it.

Completed entries are weak references, including separate still-owned companion
versions. The cache retains no additional complete calculation after all jobs
and callers release it. Per-job table catalogs retain their own revisions and
anchors while sharing the immutable source layout and bounded query cache.

This is live reuse, not disk persistence or a bound on all Workbench memory.
The store still retains its job history. Bounded retained-job residency and
session recovery remain later parts of milestone 5. File parsing still has one
background worker per interface; parser modules run sequentially. Future
independent-file processes must coordinate through the parent calculation owner
and preserve job/export reservations, failures, cancellation and memory limits.

## Validation and measurement

`tests/test_workbench_result_cache.py` exercises content/companion/version
changes, duplicate requests, shared failures/retries, weak ownership,
independent job exports/configuration, complete API views and registry races.
The native Windows symlink test skips when link creation is unavailable; a
deterministic resolved-target test covers the identity rule separately.

`tools/benchmark_workbench_result_cache.py` accepts a private manifest of
`{"case": "name", "path": "absolute output path"}` records. Run the same driver
against before/after source roots, retaining the first result during reopens.
Service time and supporting/catalog time are separate. Complete data digests,
object ownership and zero repeated extraction/preparation walks are checked
after timing. Raw source-line object sizes are logical retention diagnostics,
not process RSS. Reports and D: inputs stay outside the repository. See
[PERFORMANCE_MILESTONES.md](PERFORMANCE_MILESTONES.md) for measured results and
the remaining scope.
