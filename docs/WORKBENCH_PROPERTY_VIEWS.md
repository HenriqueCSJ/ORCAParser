# Workbench property transport

Milestone 4B1 supplies the server protocol. The frontend still uses its complete
response until 4B2 adopts the catalog and scoped loading. Parser plugins remain
the owners of scientific values; these projections never calculate quantities.

## Negotiation and compatibility

`GET /api/jobs/{job_id}/properties` without options retains the complete legacy
response, including the existing hidden/retained section policy. It does not
build the catalog. `view=full` is equivalent.

New clients first send `X-Workbench-View: catalog` on that same URL. A compatible
server returns `schema: orca-workbench/property-catalog.v1`. An older server can
ignore the header and return the complete legacy response; clients must detect
that response and use it directly. `view=catalog` is also supported. Conflicting
header/query views return 400. Unknown or incompatible parameters return 400.

The catalog contains:

- `revision`: the job's monotonically increasing result publication number.
- `job`: metadata/summary captured atomically from that same publication.
- `property_keys`: all available visible sections in complete-response order.
- `sections`: each key, its `object`/`array`/`scalar` kind, and object field names.
- `tables`: stable descriptors with no row values.
- Existing `retained_backend_sections` and `retained_backend_note` metadata.

Queued/failed jobs have an empty inventory and their actual status in `job`.
The ordinary job endpoint also supplies `result_revision` for activation guards.
Pending job catalogs are not cached, so progress remains current.

## Sections and tables

Use `view=scope&revision=R&keys=scf&keys=geometry` for complete requested sections.
`keys` alone implies `scope`. Keys are deduplicated and returned in canonical
order. Omitting `keys` in an explicit scoped request returns every visible
section. Hidden, missing and unavailable keys return 400. The response has
`schema: orca-workbench/property-scope.v1`, `revision`, `property_keys`,
`properties` and the existing retained-section metadata. Section contents,
including all nested tables/matrices and printed text, are complete.

Use `view=table&revision=R&table=ID&offset=0&limit=200` for a table page; `table`
alone implies this view. URL-encode the table ID. Unknown IDs return 404.
Offsets are nonnegative; limits are 1–10000, default 200. Invalid ranges return
422. An offset beyond the last row returns an empty page with the same metadata.

Table responses have `schema: orca-workbench/property-table.v1`, `revision`,
`table` (the complete descriptor), `offset`, `limit`, `total_rows`, `rows` and
`source_rows`. Each row retains every original column/value; absent fields stay
absent. Offset counts filtered object records. `source_rows` gives each record's
zero-based position in the original array, including gaps from non-record items.

Each descriptor contains `id`, `propertyKey`, `path`, `segments`, `columns`,
`row_count`, and `all_rows_are_objects`. Resolve `segments` from the property
root; do not split `path` on dots, since plugin keys can contain dots. Titles
remain a client formatting concern using the shared title formatter.

## Identity, ownership and races

Scope/table requests require a revision; missing revisions return 400. A stale
revision, or a scoped request without a parsed result, returns 409. Reload the
catalog before retrying. Catalog requests can optionally check a revision.
Complete legacy responses are unversioned; use scoped requests for revision
checks. Each valid response is coherent with one publication, even if another
publication occurs while HTTP encoding finishes. Clients must also guard their
own job activation/selection generation and ignore late responses.

Only `StoredJob.finish()` publishes results, increments revisions and invalidates
the per-job catalog. Published data is read-only. A short metadata lock captures
the result/revision/job anchor; a separate per-job lock deduplicates catalog
builds outside the metadata lock. Replacement during a build discards it and
prepares the current result. Failed builds remain retryable. Known stale
requests are rejected before building an unused catalog. Progress polling and
other jobs remain independent of the build lock.

Table discovery exactly follows the shared browser collector: depth-first object
members; arrays contribute their object records without recursion into arrays;
columns are the union in first-seen order. Object ancestor cycles are skipped;
aliases at different paths remain distinct tables. JSON key spelling and
JavaScript numeric-key enumeration are respected. IDs use the complete traversal
ordinal (`propertyKey:path:ordinal`), not the current scope/page ordinal.
Serialization and cache rehydration must preserve nonnumeric object member order
to retain existing table/column identities. Sorting canonical JSON is suitable
for value comparisons, not for reconstructing an ordered live response.

## Reproduction

`tools/benchmark_workbench_property_views.py` replays previously verified real
canonical/response fixtures against an arbitrary source root. It measures
complete TestClient responses, separates the first catalog build from warm
requests, rotates endpoint order, checks full and per-section equality and
optionally writes all reconstructed tables outside Git. It never reparses ORCA
files or runs scientific calculations. Section timings represent that section,
not all dependencies of a complete instrument.

`web/tests/workbench-property-transport.cjs` compares those reconstructed tables
with the actual shared browser collector: IDs, order, columns, every row/value,
source positions and counts. `tests/test_workbench_property_views.py` covers
protocol validation, precision, mixed/nested arrays, plugin keys, reuse, retry
and forced concurrent replacement. Scientific artifact approval is separate
from these software correctness checks.
